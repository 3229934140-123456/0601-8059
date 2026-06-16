"""租约管理器

实现基于心跳的租约机制，是分布式锁自动释放的核心。

核心设计原理：
1. 客户端创建租约时指定 TTL（Time-To-Live）
2. 客户端必须定期发送心跳（LeaseKeepAlive）续期
3. 如果客户端崩溃或网络中断，心跳停止，租约过期
4. 租约过期后，所有关联的键（包括锁）自动删除
5. 这保证了持锁者崩溃后锁能自动释放，避免死锁

与 Raft 的结合：
- 所有租约操作（创建、续期、撤销）都通过 Raft 复制
- 过期检查在 Leader 上执行，但过期删除操作也通过 Raft 复制
- 这保证了租约状态在所有节点上一致
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Set


@dataclass
class Lease:
    """租约表示"""
    lease_id: int
    ttl: int  # 秒
    remaining_ttl: int  # 剩余秒数
    grant_time: float  # 授予时间戳
    expire_time: float  # 过期时间戳
    keys: Set[str] = field(default_factory=set)


class LeaseManager:
    """租约管理器

    核心机制：
    1. 租约创建：分配唯一 ID，设置过期时间
    2. 心跳续期：客户端定期发送 KeepAlive，重置过期时间
    3. 过期检查：后台线程定期扫描，发现过期租约
    4. 过期清理：删除过期租约关联的所有键

    防死锁保证：
    - 如果持锁进程崩溃，心跳停止，租约会在 TTL 时间内过期
    - 锁作为绑定到租约的键，租约过期时自动删除
    - 锁释放后，其他客户端可以重新获取
    """

    def __init__(
        self,
        kv_store: Any,
        raft_submit: Callable[[Dict[str, Any]], Any],
        check_interval: float = 1.0,
    ):
        self._kv_store = kv_store
        self._raft_submit = raft_submit
        self._check_interval = check_interval

        # 活跃租约: lease_id -> Lease
        self._leases: Dict[int, Lease] = {}
        # 租约 ID 计数器
        self._next_lease_id = 1

        self._lock = threading.RLock()
        self._running = False

        # 用于在状态机中应用租约操作
        self._apply_callbacks = {
            "lease_grant": self._apply_lease_grant,
            "lease_revoke": self._apply_lease_revoke,
            "lease_keep_alive": self._apply_lease_keep_alive,
            "lease_expire": self._apply_lease_expire,
        }

    def start(self):
        """启动租约管理器"""
        self._running = True
        threading.Thread(target=self._expiration_checker, daemon=True).start()

    def stop(self):
        """停止租约管理器"""
        self._running = False

    def _expiration_checker(self):
        """定期检查过期租约

        重要：只有 Leader 应该主动发起过期检查
        过期删除操作通过 Raft 提交，保证所有节点一致
        """
        while self._running:
            time.sleep(self._check_interval)
            try:
                self._check_expired_leases()
            except Exception:
                pass

    def _check_expired_leases(self):
        """检查并处理过期租约

        关键保证：
        - 过期检查是本地行为，但过期删除必须通过 Raft 复制
        - 这样即使 Leader 崩溃，新 Leader 也会重新检查并处理
        - 避免了"幽灵租约"（一个节点认为已过期，另一个认为还在）
        """
        now = time.time()
        expired_ids = []

        with self._lock:
            for lease_id, lease in self._leases.items():
                if now >= lease.expire_time:
                    expired_ids.append(lease_id)

        # 提交过期删除操作（通过 Raft）
        for lease_id in expired_ids:
            try:
                self._raft_submit({
                    "type": "lease_expire",
                    "lease_id": lease_id,
                })
            except Exception:
                # 如果不是 Leader 或提交失败，下次循环重试
                pass

    def grant(self, ttl: int) -> Lease:
        """创建租约（通过 Raft 复制）"""
        command = {
            "type": "lease_grant",
            "ttl": ttl,
            "lease_id": self._next_lease_id,
        }
        return self._raft_submit(command)

    def _apply_lease_grant(self, command: Dict[str, Any]) -> Lease:
        """在状态机中应用租约创建"""
        ttl = command["ttl"]
        lease_id = command["lease_id"]
        now = time.time()

        with self._lock:
            # 确保 ID 不重复且递增
            if lease_id >= self._next_lease_id:
                self._next_lease_id = lease_id + 1

            lease = Lease(
                lease_id=lease_id,
                ttl=ttl,
                remaining_ttl=ttl,
                grant_time=now,
                expire_time=now + ttl,
            )
            self._leases[lease_id] = lease
            return lease

    def revoke(self, lease_id: int) -> bool:
        """撤销租约（通过 Raft 复制）"""
        command = {
            "type": "lease_revoke",
            "lease_id": lease_id,
        }
        return self._raft_submit(command)

    def _apply_lease_revoke(self, command: Dict[str, Any]) -> bool:
        """在状态机中应用租约撤销"""
        lease_id = command["lease_id"]

        with self._lock:
            if lease_id not in self._leases:
                return False

            lease = self._leases.pop(lease_id)

        # 删除租约关联的所有键
        self._kv_store.remove_lease(lease_id)
        return True

    def keep_alive(self, lease_id: int) -> Optional[int]:
        """租约心跳续期（通过 Raft 复制）

        客户端必须定期调用此方法保持租约有效
        返回剩余 TTL，如果租约不存在返回 None
        """
        command = {
            "type": "lease_keep_alive",
            "lease_id": lease_id,
        }
        try:
            return self._raft_submit(command)
        except Exception:
            return None

    def _apply_lease_keep_alive(self, command: Dict[str, Any]) -> Optional[int]:
        """在状态机中应用租约续期"""
        lease_id = command["lease_id"]

        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return None

            # 重置过期时间
            lease.expire_time = time.time() + lease.ttl
            lease.remaining_ttl = lease.ttl
            return lease.remaining_ttl

    def _apply_lease_expire(self, command: Dict[str, Any]) -> bool:
        """在状态机中应用租约过期

        这是自动释放锁的关键步骤：
        1. 租约过期后，此操作通过 Raft 复制到所有节点
        2. 删除租约对象
        3. 通过 KV 存储删除所有关联键（包括锁）
        4. KV 存储会触发 EXPIRE 事件通知所有 Watcher
        """
        lease_id = command["lease_id"]

        with self._lock:
            if lease_id not in self._leases:
                return False

            lease = self._leases.pop(lease_id)

        # 删除所有关联键（这会自动释放锁）
        deleted_keys = self._kv_store.remove_lease(lease_id)
        return True

    def get_lease(self, lease_id: int) -> Optional[Lease]:
        """获取租约信息"""
        with self._lock:
            return self._leases.get(lease_id)

    def time_to_live(self, lease_id: int) -> Optional[int]:
        """获取租约剩余 TTL"""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return None
            remaining = lease.expire_time - time.time()
            return max(0, int(remaining))

    def attach_key(self, lease_id: int, key: str) -> bool:
        """将键关联到租约（KV 存储调用此方法）

        当键绑定到租约时，租约过期会自动删除该键
        这是锁自动释放的关键关联
        """
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return False
            lease.keys.add(key)
            return True

    def detach_key(self, lease_id: int, key: str):
        """解除键与租约的关联（KV 存储调用此方法）"""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease:
                lease.keys.discard(key)

    def apply_command(self, command: Dict[str, Any]) -> Any:
        """应用 Raft 提交的命令到状态机"""
        cmd_type = command.get("type")
        callback = self._apply_callbacks.get(cmd_type)
        if callback:
            return callback(command)
        return None

    def list_leases(self) -> Dict[int, Lease]:
        """列出所有租约（用于调试）"""
        with self._lock:
            return dict(self._leases)
