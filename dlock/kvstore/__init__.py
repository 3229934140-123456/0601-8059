"""键值存储引擎

支持 MVCC（多版本并发控制）、事务、以及与租约的关联。

MVCC 设计：
- 每个键保留多个版本，按修改 revision 排序
- 读操作可以读取历史版本，实现快照读
- 写操作创建新版本，不阻塞读
- 压缩机制定期清理旧版本

事务设计：
- 支持比较-交换 (Compare-And-Swap) 原子操作
- 支持条件事务：条件满足则执行操作，否则回滚
- 所有事务操作通过 Raft 复制保证一致性
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class EventType(str, Enum):
    """Watch 事件类型"""
    PUT = "PUT"
    DELETE = "DELETE"
    EXPIRE = "EXPIRE"


@dataclass
class KeyValue:
    """键值对（存储层内部表示）"""
    key: str
    value: bytes
    create_revision: int
    mod_revision: int
    version: int
    lease_id: Optional[int] = None


@dataclass
class Event:
    """Watch 事件"""
    type: EventType
    kv: KeyValue
    prev_kv: Optional[KeyValue] = None


@dataclass
class Compare:
    """事务比较条件"""
    key: str
    target: str  # "version", "mod_revision", "create_revision", "value"
    result: str  # "equal", "not_equal", "greater", "less"
    value: Any


@dataclass
class Op:
    """事务操作"""
    op_type: str  # "put", "get", "delete", "txn"
    key: str
    value: Optional[bytes] = None
    lease_id: Optional[int] = None
    prev_kv: bool = False


@dataclass
class TxnRequest:
    """事务请求"""
    compares: List[Compare]
    success_ops: List[Op]
    failure_ops: List[Op]


@dataclass
class TxnResponse:
    """事务响应"""
    succeeded: bool
    results: List[Any]


class MVCCStore:
    """MVCC 键值存储引擎

    核心设计原则：
    1. 每个写操作产生一个新的全局递增 revision
    2. 每个键保留多个版本，每个版本对应一个 revision
    3. 读操作可以指定 revision 读取历史版本
    4. 支持通过租约关联实现键的自动过期
    """

    def __init__(self):
        # 主存储: key -> sorted list of (revision, KeyValue)
        self._store: Dict[str, List[Tuple[int, KeyValue]]] = {}
        # 版本索引: revision -> (key, KeyValue)
        self._revision_index: Dict[int, Tuple[str, KeyValue]] = {}
        # 当前全局 revision
        self._current_revision = 0
        # 租约关联: lease_id -> set of keys
        self._lease_keys: Dict[int, Set[str]] = {}
        # 锁
        self._lock = threading.RLock()
        # Watch 管理器（外部注入）
        self._watch_manager: Optional[Any] = None

    def set_watch_manager(self, watch_manager: Any):
        """设置 Watch 管理器"""
        self._watch_manager = watch_manager

    def _next_revision(self) -> int:
        """生成下一个全局 revision"""
        self._current_revision += 1
        return self._current_revision

    def get(
        self,
        key: str,
        revision: Optional[int] = None,
    ) -> Optional[KeyValue]:
        """获取键的值

        Args:
            key: 键
            revision: 指定读取的版本，None 表示最新版本
        """
        with self._lock:
            versions = self._store.get(key)
            if not versions:
                return None

            if revision is None:
                return versions[-1][1]

            # 检查最老的版本是否都比请求的 revision 新
            # 如果是，说明该 revision 已被压缩，返回 None
            if versions[0][0] > revision:
                return None

            # 二分查找最接近但不超过指定 revision 的版本
            left, right = 0, len(versions) - 1
            result = None
            while left <= right:
                mid = (left + right) // 2
                rev, kv = versions[mid]
                if rev <= revision:
                    result = kv
                    left = mid + 1
                else:
                    right = mid - 1

            return result

    def get_range(
        self,
        start_key: str,
        end_key: str,
        revision: Optional[int] = None,
    ) -> List[KeyValue]:
        """范围查询 [start_key, end_key)"""
        with self._lock:
            results = []
            for key in sorted(self._store.keys()):
                if start_key <= key < end_key:
                    kv = self.get(key, revision)
                    if kv:
                        results.append(kv)
            return results

    def put(
        self,
        key: str,
        value: bytes,
        lease_id: Optional[int] = None,
        prev_kv: bool = False,
    ) -> Tuple[Optional[KeyValue], int]:
        """写入键值对

        核心保证：
        - 写入产生新的 revision，确保全局有序
        - 如果键关联了旧租约，先解除关联
        - 触发 Watch 通知

        Returns:
            (prev_kv, new_revision)
        """
        with self._lock:
            revision = self._next_revision()
            versions = self._store.get(key, [])
            prev_version = versions[-1][1] if versions else None

            if prev_version:
                # 解除旧租约关联
                if prev_version.lease_id is not None:
                    self._remove_lease_key(prev_version.lease_id, key)

                new_kv = KeyValue(
                    key=key,
                    value=value,
                    create_revision=prev_version.create_revision,
                    mod_revision=revision,
                    version=prev_version.version + 1,
                    lease_id=lease_id,
                )
            else:
                new_kv = KeyValue(
                    key=key,
                    value=value,
                    create_revision=revision,
                    mod_revision=revision,
                    version=1,
                    lease_id=lease_id,
                )

            versions.append((revision, new_kv))
            self._store[key] = versions
            self._revision_index[revision] = (key, new_kv)

            # 关联新租约
            if lease_id is not None:
                self._add_lease_key(lease_id, key)

            # 触发 Watch 事件
            if self._watch_manager:
                event = Event(
                    type=EventType.PUT,
                    kv=new_kv,
                    prev_kv=prev_version,  # 始终保存 prev_kv，Watch 分发时过滤
                )
                self._watch_manager.notify(key, event, revision)

            return (prev_version if prev_kv else None, revision)

    def delete(
        self,
        key: str,
        prev_kv: bool = False,
    ) -> Tuple[Optional[KeyValue], int]:
        """删除键

        Returns:
            (prev_kv, new_revision)
        """
        with self._lock:
            versions = self._store.get(key)
            if not versions:
                return (None, self._current_revision)

            revision = self._next_revision()
            prev_version = versions[-1][1]

            # 解除租约关联
            if prev_version.lease_id is not None:
                self._remove_lease_key(prev_version.lease_id, key)

            # 删除存储
            del self._store[key]

            # 记录删除墓碑（可选，用于 watch）
            tombstone = KeyValue(
                key=key,
                value=b"",
                create_revision=prev_version.create_revision,
                mod_revision=revision,
                version=0,
                lease_id=None,
            )
            self._revision_index[revision] = (key, tombstone)

            # 触发 Watch 事件
            if self._watch_manager:
                event = Event(
                    type=EventType.DELETE,
                    kv=tombstone,
                    prev_kv=prev_version,  # 始终保存 prev_kv，Watch 分发时过滤
                )
                self._watch_manager.notify(key, event, revision)

            return (prev_version if prev_kv else None, revision)

    def delete_range(
        self,
        start_key: str,
        end_key: str,
        prev_kv: bool = False,
    ) -> Tuple[List[KeyValue], int]:
        """范围删除"""
        with self._lock:
            deleted = []
            last_revision = self._current_revision
            for key in list(self._store.keys()):
                if start_key <= key < end_key:
                    prev, rev = self.delete(key, prev_kv)
                    if prev:
                        deleted.append(prev)
                    last_revision = rev
            return (deleted, last_revision)

    def expire_key(self, key: str) -> int:
        """因租约过期删除键（内部使用）

        与 delete 的区别：触发 EXPIRE 事件而非 DELETE 事件
        """
        with self._lock:
            versions = self._store.get(key)
            if not versions:
                return self._current_revision

            revision = self._next_revision()
            prev_version = versions[-1][1]

            del self._store[key]

            tombstone = KeyValue(
                key=key,
                value=b"",
                create_revision=prev_version.create_revision,
                mod_revision=revision,
                version=0,
                lease_id=None,
            )
            self._revision_index[revision] = (key, tombstone)

            if self._watch_manager:
                event = Event(
                    type=EventType.EXPIRE,
                    kv=tombstone,
                    prev_kv=prev_version,
                )
                self._watch_manager.notify(key, event, revision)

            return revision

    def _add_lease_key(self, lease_id: int, key: str):
        """添加租约-键关联"""
        if lease_id not in self._lease_keys:
            self._lease_keys[lease_id] = set()
        self._lease_keys[lease_id].add(key)

    def _remove_lease_key(self, lease_id: int, key: str):
        """移除租约-键关联"""
        if lease_id in self._lease_keys:
            self._lease_keys[lease_id].discard(key)
            if not self._lease_keys[lease_id]:
                del self._lease_keys[lease_id]

    def get_lease_keys(self, lease_id: int) -> Set[str]:
        """获取租约关联的所有键"""
        with self._lock:
            return set(self._lease_keys.get(lease_id, set()))

    def remove_lease(self, lease_id: int) -> List[str]:
        """移除租约及其关联的所有键（租约过期时调用）

        这是租约过期机制的关键：
        - 租约过期时，通过此方法删除所有关联键
        - 每个键触发 EXPIRE 事件通知 Watcher
        - 返回被删除的键列表
        """
        with self._lock:
            keys = list(self._lease_keys.get(lease_id, set()))
            for key in keys:
                self.expire_key(key)
            if lease_id in self._lease_keys:
                del self._lease_keys[lease_id]
            return keys

    def txn(self, txn: TxnRequest) -> TxnResponse:
        """执行事务

        事务执行流程：
        1. 评估所有比较条件
        2. 如果全部满足，执行 success_ops
        3. 否则执行 failure_ops
        4. 所有操作在单个 Raft 条目中原子执行

        这是实现分布式锁的关键原语：
        - 锁获取：比较 key 不存在，然后 put 带租约的键
        - 锁释放：比较当前持有者是自己，然后 delete 键
        """
        with self._lock:
            # 评估比较条件
            succeeded = self._evaluate_compares(txn.compares)

            # 执行对应操作
            ops = txn.success_ops if succeeded else txn.failure_ops
            results = []
            for op in ops:
                result = self._execute_op(op)
                results.append(result)

            return TxnResponse(succeeded=succeeded, results=results)

    def _evaluate_compares(self, compares: List[Compare]) -> bool:
        """评估比较条件"""
        for cmp in compares:
            kv = self.get(cmp.key)

            if cmp.target == "version":
                actual = kv.version if kv else 0
            elif cmp.target == "mod_revision":
                actual = kv.mod_revision if kv else 0
            elif cmp.target == "create_revision":
                actual = kv.create_revision if kv else 0
            elif cmp.target == "value":
                actual = kv.value if kv else None
            else:
                return False

            expected = cmp.value

            if cmp.result == "equal":
                if actual != expected:
                    return False
            elif cmp.result == "not_equal":
                if actual == expected:
                    return False
            elif cmp.result == "greater":
                if not (actual > expected if actual is not None and expected is not None else False):
                    return False
            elif cmp.result == "less":
                if not (actual < expected if actual is not None and expected is not None else False):
                    return False
            else:
                return False

        return True

    def _execute_op(self, op: Op) -> Any:
        """执行单个操作"""
        if op.op_type == "put":
            return self.put(op.key, op.value or b"", op.lease_id, op.prev_kv)
        elif op.op_type == "get":
            return self.get(op.key)
        elif op.op_type == "delete":
            return self.delete(op.key, op.prev_kv)
        elif op.op_type == "txn":
            return None  # 嵌套事务暂不支持
        return None

    def compact(self, min_revision: int):
        """压缩清理旧版本

        保留 >= min_revision 的版本，删除更早的版本
        """
        with self._lock:
            for key in list(self._store.keys()):
                versions = self._store[key]
                # 如果最老的版本都 >= min_revision，不需要处理
                if versions[0][0] >= min_revision:
                    continue

                # 找到第一个 >= min_revision 的版本
                keep_from = len(versions)  # 默认删除所有
                for i, (rev, _) in enumerate(versions):
                    if rev >= min_revision:
                        keep_from = i
                        break

                if keep_from == 0:
                    # 所有版本都 >= min_revision（已在开头检查过，不会到这里）
                    continue
                elif keep_from < len(versions):
                    # 保留部分版本
                    self._store[key] = versions[keep_from:]
                else:
                    # 所有版本都 < min_revision，删除整个键
                    del self._store[key]

            # 清理 revision 索引
            for rev in list(self._revision_index.keys()):
                if rev < min_revision:
                    del self._revision_index[rev]

    def get_current_revision(self) -> int:
        """获取当前全局 revision"""
        with self._lock:
            return self._current_revision
