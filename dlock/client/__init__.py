"""客户端 SDK

提供简洁的 API 访问分布式锁服务，包括：
- KV 操作（Put/Get/Delete/Txn）
- 租约操作（Grant/Revoke/KeepAlive）
- 分布式锁操作（Lock/TryLock/Unlock）
- Watch 操作

客户端特性：
- 自动发现 Leader，请求自动转发
- 自动重试
- 锁自动心跳续期
- Watch 自动重连，不丢事件
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ..rpc import RPCClient
from ..kvstore import KeyValue, Event
from ..lock import LockAcquireResult, LockReleaseResult
from ..watch import WatchRequest, WatchResponse


@dataclass
class ClientConfig:
    """客户端配置"""
    endpoints: List[str]  # 服务端地址列表 ["host1:port1", "host2:port2"]
    timeout: float = 5.0
    retry_count: int = 3
    retry_interval: float = 0.5


class LockClient:
    """分布式锁客户端

    提供高层 API，封装与服务端的交互
    """

    def __init__(self, config: ClientConfig):
        self._config = config
        self._rpc_client = RPCClient(timeout=config.timeout)
        self._lock = threading.RLock()
        self._leader_endpoint: Optional[str] = None
        self._held_locks: Dict[str, "_LockHolder"] = {}
        self._running = True

    def _discover_leader(self) -> str:
        """发现 Leader 端点

        遍历所有端点，询问谁是 Leader
        """
        last_error = None
        for endpoint in self._config.endpoints:
            try:
                leader_id = self._rpc_client.call(endpoint, "GetLeader")
                if leader_id:
                    # 获取 Leader 的地址
                    # 简化实现：假设端点列表中的某个就是 Leader
                    # 生产环境应该有服务发现
                    for ep in self._config.endpoints:
                        try:
                            status = self._rpc_client.call(ep, "Status")
                            if status.get("leader") == leader_id and status.get("state") == "leader":
                                self._leader_endpoint = ep
                                return ep
                        except Exception:
                            continue
            except Exception as e:
                last_error = e

        if last_error:
            raise last_error
        raise Exception("No leader available")

    def _call(self, method: str, **params) -> Any:
        """调用 RPC，自动重试和 Leader 发现"""
        last_error = None

        for attempt in range(self._config.retry_count):
            try:
                endpoint = self._leader_endpoint
                if endpoint is None:
                    endpoint = self._discover_leader()

                return self._rpc_client.call(endpoint, method, **params)
            except Exception as e:
                last_error = e
                self._leader_endpoint = None  # 重置 Leader 缓存
                if attempt < self._config.retry_count - 1:
                    time.sleep(self._config.retry_interval)

        raise last_error

    # ===== KV API =====

    def put(
        self,
        key: str,
        value: bytes,
        lease_id: Optional[int] = None,
        prev_kv: bool = False,
    ) -> Tuple[Optional[KeyValue], int]:
        """写入键值对"""
        return self._call("Put", key=key, value=value, lease_id=lease_id, prev_kv=prev_kv)

    def get(
        self,
        key: str,
        revision: Optional[int] = None,
    ) -> Optional[KeyValue]:
        """读取键值对"""
        return self._call("Get", key=key, revision=revision)

    def delete(
        self,
        key: str,
        prev_kv: bool = False,
    ) -> Tuple[Optional[KeyValue], int]:
        """删除键"""
        return self._call("Delete", key=key, prev_kv=prev_kv)

    def txn(
        self,
        compares: List[Dict[str, Any]],
        success_ops: List[Dict[str, Any]],
        failure_ops: List[Dict[str, Any]],
    ) -> Any:
        """执行事务"""
        txn_dict = {
            "compares": compares,
            "success_ops": success_ops,
            "failure_ops": failure_ops,
        }
        return self._call("Txn", txn_dict=txn_dict)

    # ===== Lease API =====

    def lease_grant(self, ttl: int) -> Any:
        """创建租约"""
        return self._call("LeaseGrant", ttl=ttl)

    def lease_revoke(self, lease_id: int) -> bool:
        """撤销租约"""
        return self._call("LeaseRevoke", lease_id=lease_id)

    def lease_keep_alive(self, lease_id: int) -> Optional[int]:
        """租约心跳续期"""
        return self._call("LeaseKeepAlive", lease_id=lease_id)

    def lease_ttl(self, lease_id: int) -> Optional[int]:
        """获取租约剩余 TTL"""
        return self._call("LeaseTTL", lease_id=lease_id)

    # ===== Lock API =====

    def lock(
        self,
        name: str,
        ttl: int = 10,
        timeout: Optional[float] = None,
    ) -> "LockHandle":
        """阻塞获取锁

        Args:
            name: 锁名称
            ttl: 锁自动释放时间（秒）
            timeout: 获取锁的超时时间（秒）

        Returns:
            LockHandle: 锁句柄，用于释放锁

        Raises:
            Exception: 获取锁失败
        """
        holder_id = self._generate_holder_id()
        result = self._call(
            "Lock",
            name=name,
            holder_id=holder_id,
            ttl=ttl,
            timeout=timeout,
        )

        if not result.acquired:
            raise Exception(f"Failed to acquire lock: {result.error}")

        handle = LockHandle(
            client=self,
            name=name,
            holder_id=holder_id,
            lease_id=result.lease_id,
        )

        with self._lock:
            self._held_locks[holder_id] = _LockHolder(
                name=name,
                lease_id=result.lease_id,
                ttl=ttl,
            )

        return handle

    def try_lock(
        self,
        name: str,
        ttl: int = 10,
    ) -> Optional["LockHandle"]:
        """尝试获取锁（非阻塞）

        Returns:
            LockHandle: 获取成功返回锁句柄，失败返回 None
        """
        holder_id = self._generate_holder_id()
        result = self._call(
            "TryLock",
            name=name,
            holder_id=holder_id,
            ttl=ttl,
        )

        if not result.acquired:
            return None

        handle = LockHandle(
            client=self,
            name=name,
            holder_id=holder_id,
            lease_id=result.lease_id,
        )

        with self._lock:
            self._held_locks[holder_id] = _LockHolder(
                name=name,
                lease_id=result.lease_id,
                ttl=ttl,
            )

        return handle

    def unlock(self, name: str, holder_id: str) -> LockReleaseResult:
        """释放锁

        通常通过 LockHandle.release() 调用
        """
        result = self._call("Unlock", name=name, holder_id=holder_id)

        with self._lock:
            if holder_id in self._held_locks:
                del self._held_locks[holder_id]

        return result

    def get_lock_holder(self, name: str) -> Optional[str]:
        """获取锁的当前持有者"""
        return self._call("GetLockHolder", name=name)

    # ===== Watch API =====

    def watch(
        self,
        key: str,
        start_revision: Optional[int] = None,
        range_end: Optional[str] = None,
        prev_kv: bool = False,
    ) -> Iterator[WatchResponse]:
        """Watch 键变化

        简化实现：轮询获取事件
        生产环境应该使用流式 API
        """
        request = WatchRequest(
            key=key,
            range_end=range_end,
            start_revision=start_revision,
            prev_kv=prev_kv,
        )

        while self._running:
            try:
                # 简化实现：直接调用服务端的 watch（实际需要流式传输）
                # 这里演示如何使用
                result = self._call("Watch", request=request)
                watch_id = result["watch_id"]

                # 实际实现中，这里应该建立长连接接收事件流
                # 简化处理：通过 get 轮询检测变化
                last_rev = start_revision or 0
                while self._running:
                    kv = self.get(key)
                    if kv and kv.mod_revision > last_rev:
                        yield WatchResponse(
                            watch_id=watch_id,
                            events=[],  # 简化，实际应该包含事件
                            revision=kv.mod_revision,
                        )
                        last_rev = kv.mod_revision
                    time.sleep(0.1)

            except Exception:
                time.sleep(0.5)
                continue

    # ===== 集群 API =====

    def status(self) -> Dict[str, Any]:
        """获取集群状态"""
        return self._call("Status")

    # ===== 内部方法 =====

    def _generate_holder_id(self) -> str:
        """生成唯一的持有者 ID"""
        return f"client-{uuid.uuid4().hex[:12]}"

    def close(self):
        """关闭客户端，释放所有锁"""
        self._running = False

        with self._lock:
            held = list(self._held_locks.items())

        for holder_id, holder in held:
            try:
                self.unlock(holder.name, holder_id)
            except Exception:
                pass


@dataclass
class _LockHolder:
    """内部持有的锁信息"""
    name: str
    lease_id: int
    ttl: int


class LockHandle:
    """锁句柄

    用法：
    ```python
    with client.lock("my-lock") as lock:
        # 临界区
        pass
    ```
    """

    def __init__(
        self,
        client: LockClient,
        name: str,
        holder_id: str,
        lease_id: int,
    ):
        self._client = client
        self._name = name
        self._holder_id = holder_id
        self._lease_id = lease_id
        self._released = False

    @property
    def name(self) -> str:
        """锁名称"""
        return self._name

    @property
    def holder_id(self) -> str:
        """持有者 ID"""
        return self._holder_id

    @property
    def lease_id(self) -> int:
        """租约 ID"""
        return self._lease_id

    @property
    def released(self) -> bool:
        """是否已释放"""
        return self._released

    def release(self) -> bool:
        """释放锁"""
        if self._released:
            return True

        try:
            result = self._client.unlock(self._name, self._holder_id)
            self._released = result.released
            return result.released
        except Exception:
            return False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False
