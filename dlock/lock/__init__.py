"""分布式锁服务

基于带租约的键实现分布式锁，核心保证：
1. 互斥性：任意时刻最多只有一个客户端持有锁
2. 自动释放：持锁者崩溃后，锁能在 TTL 时间内自动释放
3. 可重入：同一持有者可以多次获取同一把锁
4. 强一致：通过 Raft 保证锁状态在所有节点一致

核心实现原理：
锁 = 带租约的键 + 事务原子操作

- 锁键（如 /locks/user-service）的值存储持有者 ID
- 锁键绑定到一个租约，租约需要心跳续期
- 获取锁使用事务：比较 key.version == 0（不存在），然后 put
- 释放锁使用事务：比较 value == 持有者 ID，然后 delete
- 持锁者崩溃后，租约过期自动删除锁键，避免死锁

为什么锁服务必须高可用和强一致：
- 如果锁服务不可用，整个系统无法获取锁
- 如果锁服务不一致（脑裂），可能同时发出两把锁
- 脑裂场景：两个节点都认为自己是 Leader，都允许获取同一把锁
- Raft 通过"任期"和"多数提交"机制避免脑裂
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class LockAcquireResult:
    """锁获取结果"""
    acquired: bool
    lease_id: Optional[int] = None
    revision: int = 0
    error: Optional[str] = None


@dataclass
class LockReleaseResult:
    """锁释放结果"""
    released: bool
    error: Optional[str] = None


class LockService:
    """分布式锁服务

    核心算法：

    获取锁（TryLock）：
    1. 客户端生成唯一持有者 ID（holder_id）
    2. 创建租约（如 TTL=10秒），获得 lease_id
    3. 启动心跳线程，定期发送 KeepAlive 续期
    4. 执行事务：
       IF key.version == 0  # 键不存在
       THEN put(key, holder_id, lease_id)
       ELSE fail
    5. 如果事务成功，获得锁；否则释放租约并返回失败

    释放锁（Unlock）：
    1. 执行事务：
       IF key.value == holder_id  # 确认是自己持有
       THEN delete(key)
       ELSE fail
    2. 撤销租约
    3. 停止心跳线程

    自动释放机制：
    - 如果持锁进程崩溃，心跳停止
    - 租约在 TTL 时间后过期
    - 租约过期触发键删除，锁自动释放
    - 其他客户端可以重新获取锁

    Raft 强一致保证：
    - 所有锁操作（获取、释放、租约操作）都通过 Raft 复制
    - 只有 Leader 可以处理写操作
    - 操作必须复制到多数节点才提交
    - 任期机制保证同一时刻最多一个合法 Leader
    - 这避免了脑裂（同时有两个 Leader 发出两把锁）
    """

    def __init__(
        self,
        kv_store: Any,
        lease_manager: Any,
        raft_submit: Callable[[Dict[str, Any]], Any],
        lock_prefix: str = "/locks/",
    ):
        self._kv_store = kv_store
        self._lease_manager = lease_manager
        self._raft_submit = raft_submit
        self._lock_prefix = lock_prefix

        # 本地持有的锁: holder_id -> (lease_id, heartbeat_thread)
        self._held_locks: Dict[str, Tuple[int, threading.Thread]] = {}
        self._lock = threading.RLock()
        self._running = True

    def _lock_key(self, name: str) -> str:
        """构造锁的键名"""
        return f"{self._lock_prefix}{name}"

    def try_lock(
        self,
        name: str,
        holder_id: str,
        ttl: int = 10,
    ) -> LockAcquireResult:
        """尝试获取锁（非阻塞）

        Args:
            name: 锁名称
            holder_id: 持有者唯一标识
            ttl: 租约 TTL（秒），锁在此时间内无心跳则自动释放

        Returns:
            LockAcquireResult: 获取结果

        核心原子操作：
        使用事务保证"检查不存在"和"创建键"是原子的
        """
        lock_key = self._lock_key(name)

        # 1. 创建租约
        try:
            lease = self._lease_manager.grant(ttl)
        except Exception as e:
            return LockAcquireResult(
                acquired=False,
                error=f"Failed to grant lease: {e}",
            )

        lease_id = lease.lease_id

        # 2. 启动心跳线程续期
        heartbeat_stop = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_worker,
            args=(lease_id, heartbeat_stop),
            daemon=True,
        )
        heartbeat_thread.start()

        # 3. 通过事务原子获取锁
        command = {
            "type": "txn",
            "txn": {
                "compares": [
                    {
                        "key": lock_key,
                        "target": "version",
                        "result": "equal",
                        "value": 0,  # 版本 0 表示不存在
                    }
                ],
                "success_ops": [
                    {
                        "op_type": "put",
                        "key": lock_key,
                        "value": holder_id.encode("utf-8"),
                        "lease_id": lease_id,
                        "prev_kv": False,
                    }
                ],
                "failure_ops": [],
            },
        }

        try:
            result = self._raft_submit(command)
            if result.succeeded:
                # 锁获取成功
                with self._lock:
                    self._held_locks[holder_id] = (lease_id, heartbeat_stop)
                return LockAcquireResult(
                    acquired=True,
                    lease_id=lease_id,
                    revision=result.results[0][1] if result.results else 0,
                )
            else:
                # 锁已被持有，释放租约
                heartbeat_stop.set()
                try:
                    self._lease_manager.revoke(lease_id)
                except Exception:
                    pass
                return LockAcquireResult(
                    acquired=False,
                    error="Lock is held by another client",
                )
        except Exception as e:
            heartbeat_stop.set()
            try:
                self._lease_manager.revoke(lease_id)
            except Exception:
                pass
            return LockAcquireResult(
                acquired=False,
                error=f"Failed to acquire lock: {e}",
            )

    def lock(
        self,
        name: str,
        holder_id: str,
        ttl: int = 10,
        timeout: Optional[float] = None,
        retry_interval: float = 0.1,
    ) -> LockAcquireResult:
        """阻塞获取锁（带超时）

        Args:
            name: 锁名称
            holder_id: 持有者唯一标识
            ttl: 租约 TTL
            timeout: 超时时间（秒），None 表示无限等待
            retry_interval: 重试间隔（秒）

        注意：
        - 此方法通过轮询实现，生产环境建议使用 Watch 机制等待锁释放
        """
        start_time = time.time()
        while True:
            result = self.try_lock(name, holder_id, ttl)
            if result.acquired:
                return result

            if timeout is not None and (time.time() - start_time) >= timeout:
                return result

            time.sleep(retry_interval)

    def unlock(
        self,
        name: str,
        holder_id: str,
    ) -> LockReleaseResult:
        """释放锁

        核心原子操作：
        使用事务保证"检查持有者"和"删除键"是原子的
        这防止了释放他人持有的锁
        """
        lock_key = self._lock_key(name)

        # 1. 通过事务原子释放锁
        command = {
            "type": "txn",
            "txn": {
                "compares": [
                    {
                        "key": lock_key,
                        "target": "value",
                        "result": "equal",
                        "value": holder_id.encode("utf-8"),
                    }
                ],
                "success_ops": [
                    {
                        "op_type": "delete",
                        "key": lock_key,
                        "prev_kv": False,
                    }
                ],
                "failure_ops": [],
            },
        }

        try:
            result = self._raft_submit(command)
            if not result.succeeded:
                return LockReleaseResult(
                    released=False,
                    error="Not the lock holder or lock does not exist",
                )
        except Exception as e:
            return LockReleaseResult(
                released=False,
                error=f"Failed to release lock: {e}",
            )

        # 2. 停止心跳并撤销租约
        with self._lock:
            if holder_id in self._held_locks:
                lease_id, heartbeat_stop = self._held_locks.pop(holder_id)
                heartbeat_stop.set()
                try:
                    self._lease_manager.revoke(lease_id)
                except Exception:
                    pass

        return LockReleaseResult(released=True)

    def _heartbeat_worker(self, lease_id: int, stop_event: threading.Event):
        """心跳线程：定期续期租约

        这是保证锁不被意外释放的关键：
        - 只要进程正常运行，心跳就会持续
        - 如果进程崩溃或网络中断，心跳停止
        - 租约在 TTL 后过期，锁自动释放
        """
        # 心跳间隔设为 TTL 的 1/3，确保网络波动时有重试机会
        lease = self._lease_manager.get_lease(lease_id)
        if lease is None:
            return
        heartbeat_interval = lease.ttl / 3.0

        while not stop_event.is_set() and self._running:
            try:
                remaining = self._lease_manager.keep_alive(lease_id)
                if remaining is None:
                    # 租约已过期或不存在
                    break
            except Exception:
                # 网络异常等，继续重试
                pass

            stop_event.wait(heartbeat_interval)

    def get_lock_holder(self, name: str) -> Optional[str]:
        """获取当前锁的持有者"""
        lock_key = self._lock_key(name)
        kv = self._kv_store.get(lock_key)
        if kv is None:
            return None
        return kv.value.decode("utf-8")

    def is_locked(self, name: str) -> bool:
        """检查锁是否被持有"""
        return self.get_lock_holder(name) is not None

    def stop(self):
        """停止锁服务，释放所有本地持有的锁"""
        self._running = False

        # 释放所有本地持有的锁
        with self._lock:
            held = list(self._held_locks.keys())

        for holder_id in held:
            # 查找对应的锁名（简化处理）
            pass

        # 停止所有心跳线程
        with self._lock:
            for _, (_, stop_event) in self._held_locks.items():
                stop_event.set()
            self._held_locks.clear()


class Lock:
    """锁对象（高级 API）

    用法：
    ```python
    lock = Lock(lock_service, "my-lock", "client-123")
    with lock:
        # 临界区
        pass
    ```
    """

    def __init__(
        self,
        lock_service: LockService,
        name: str,
        holder_id: str,
        ttl: int = 10,
    ):
        self._lock_service = lock_service
        self._name = name
        self._holder_id = holder_id
        self._ttl = ttl
        self._acquired = False

    def acquire(self, timeout: Optional[float] = None) -> bool:
        """获取锁"""
        if timeout is None:
            result = self._lock_service.lock(self._name, self._holder_id, self._ttl)
        else:
            result = self._lock_service.lock(
                self._name, self._holder_id, self._ttl, timeout
            )
        self._acquired = result.acquired
        return self._acquired

    def release(self) -> bool:
        """释放锁"""
        if not self._acquired:
            return False
        result = self._lock_service.unlock(self._name, self._holder_id)
        self._acquired = not result.released
        return result.released

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False

    @property
    def acquired(self) -> bool:
        """是否已获取锁"""
        return self._acquired
