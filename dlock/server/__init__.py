"""服务端入口

整合所有模块：
1. Raft 一致性协议
2. KV 存储（MVCC）
3. 租约管理器
4. 分布式锁服务
5. Watch 通知
6. RPC 网络层

状态机设计：
Raft 提交的命令通过 apply_command 分发到各子系统
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..raft import RaftNode, NodeState
from ..kvstore import MVCCStore, EventType, Event, TxnRequest, TxnResponse, Compare, Op
from ..lease import LeaseManager, Lease
from ..lock import LockService, LockAcquireResult, LockReleaseResult
from ..watch import WatchManager, WatchRequest, WatchResponse
from ..rpc import RPCServer, Network


class StateMachine:
    """状态机：将 Raft 命令分发到各子系统"""

    def __init__(
        self,
        kv_store: MVCCStore,
        lease_manager: LeaseManager,
    ):
        self._kv_store = kv_store
        self._lease_manager = lease_manager

    def apply(self, command: Dict[str, Any]) -> Any:
        """应用命令到状态机

        所有修改操作都通过此方法应用，保证原子性和一致性
        """
        cmd_type = command.get("type")

        if cmd_type == "put":
            return self._kv_store.put(
                key=command["key"],
                value=command["value"],
                lease_id=command.get("lease_id"),
                prev_kv=command.get("prev_kv", False),
            )

        elif cmd_type == "delete":
            return self._kv_store.delete(
                key=command["key"],
                prev_kv=command.get("prev_kv", False),
            )

        elif cmd_type == "txn":
            txn = TxnRequest(
                compares=[Compare(**c) for c in command["txn"]["compares"]],
                success_ops=[Op(**op) for op in command["txn"]["success_ops"]],
                failure_ops=[Op(**op) for op in command["txn"]["failure_ops"]],
            )
            return self._kv_store.txn(txn)

        elif cmd_type == "lease_grant":
            return self._lease_manager.apply_command(command)

        elif cmd_type == "lease_revoke":
            return self._lease_manager.apply_command(command)

        elif cmd_type == "lease_keep_alive":
            return self._lease_manager.apply_command(command)

        elif cmd_type == "lease_expire":
            return self._lease_manager.apply_command(command)

        elif cmd_type == "compact":
            return self._kv_store.compact(command["min_revision"])

        elif cmd_type == "noop":
            # Leader 上任后的空操作，用于提交之前任期的日志
            return None

        return None


class LockServer:
    """分布式锁服务端

    整合所有子系统，提供完整的分布式锁服务

    高可用和强一致保证：
    1. Raft 多副本复制，Leader 单点写入
    2. 多数节点提交才成功，保证数据不丢
    3. 任期机制避免脑裂，同一时刻最多一个 Leader
    4. 所有状态变更通过 Raft 日志复制，各节点状态一致

    为什么锁服务必须强一致：
    - 如果锁服务不一致（脑裂），可能同时有两个节点认为自己是 Leader
    - 两个 Leader 都可以处理"获取锁"请求
    - 结果就是同一把锁被发给两个客户端，违反互斥性
    - Raft 通过以下机制避免这种情况：
      * 每个任期最多一个 Leader（选举安全）
      * 候选人必须包含所有已提交日志（Leader 完整性）
      * 日志必须复制到多数节点才提交（状态机安全）
    """

    def __init__(
        self,
        node_id: str,
        peer_ids: List[str],
        node_addresses: Dict[str, str],
        listen_host: str = "127.0.0.1",
        listen_port: int = 8000,
    ):
        self.node_id = node_id
        self.peer_ids = peer_ids
        self.all_node_ids = [node_id] + peer_ids

        # 初始化各子系统
        self.kv_store = MVCCStore()
        self.watch_manager = WatchManager(self.kv_store)
        self.kv_store.set_watch_manager(self.watch_manager)

        # 状态机
        self.state_machine = StateMachine(self.kv_store, None)  # lease_manager 稍后设置

        # Raft
        self.raft = RaftNode(
            node_id=node_id,
            peers=self.all_node_ids,
            state_machine_apply=self.state_machine.apply,
        )

        # 租约管理器
        self.lease_manager = LeaseManager(
            kv_store=self.kv_store,
            raft_submit=self.raft.submit_command,
        )
        self.state_machine._lease_manager = self.lease_manager

        # 锁服务
        self.lock_service = LockService(
            kv_store=self.kv_store,
            lease_manager=self.lease_manager,
            raft_submit=self.raft.submit_command,
        )

        # 网络层
        self.network = Network(node_addresses)
        self.raft.send_rpc = self._raft_rpc_handler

        # RPC 服务端
        self.rpc_server = RPCServer(listen_host, listen_port)
        self._register_rpc_handlers()

        self._running = False

    def _raft_rpc_handler(self, node_id: str, method: str, request: Any) -> Any:
        """Raft 内部 RPC 处理"""
        return self.network.send_rpc(node_id, method, request)

    def _register_rpc_handlers(self):
        """注册所有 RPC 处理方法"""

        # Raft 内部 RPC
        self.rpc_server.register(
            "RequestVote",
            lambda request: self.raft.handle_request_vote(request),
        )
        self.rpc_server.register(
            "AppendEntries",
            lambda request: self.raft.handle_append_entries(request),
        )

        # KV API
        self.rpc_server.register("Put", self._rpc_put)
        self.rpc_server.register("Get", self._rpc_get)
        self.rpc_server.register("Delete", self._rpc_delete)
        self.rpc_server.register("Txn", self._rpc_txn)

        # Lease API
        self.rpc_server.register("LeaseGrant", self._rpc_lease_grant)
        self.rpc_server.register("LeaseRevoke", self._rpc_lease_revoke)
        self.rpc_server.register("LeaseKeepAlive", self._rpc_lease_keep_alive)
        self.rpc_server.register("LeaseTTL", self._rpc_lease_ttl)

        # Lock API
        self.rpc_server.register("Lock", self._rpc_lock)
        self.rpc_server.register("TryLock", self._rpc_trylock)
        self.rpc_server.register("Unlock", self._rpc_unlock)
        self.rpc_server.register("GetLockHolder", self._rpc_get_lock_holder)

        # Watch API
        self.rpc_server.register("Watch", self._rpc_watch)

        # 集群状态 API
        self.rpc_server.register("Status", self._rpc_status)
        self.rpc_server.register("GetLeader", self._rpc_get_leader)

    # ===== RPC 处理方法 =====

    def _rpc_put(self, key: str, value: bytes, lease_id: Optional[int] = None, prev_kv: bool = False):
        command = {
            "type": "put",
            "key": key,
            "value": value,
            "lease_id": lease_id,
            "prev_kv": prev_kv,
        }
        return self.raft.submit_command(command)

    def _rpc_get(self, key: str, revision: Optional[int] = None):
        # 读操作可以直接从本地状态机读取（Leader 也可以）
        # 生产环境需要实现线性读（ReadIndex）保证强一致
        if self.raft.get_state() != NodeState.LEADER:
            leader = self.raft.get_leader()
            if leader:
                return self.network.send_rpc(leader, "Get", key=key, revision=revision)
            raise Exception("No leader available")
        return self.kv_store.get(key, revision)

    def _rpc_delete(self, key: str, prev_kv: bool = False):
        command = {
            "type": "delete",
            "key": key,
            "prev_kv": prev_kv,
        }
        return self.raft.submit_command(command)

    def _rpc_txn(self, txn_dict: Dict[str, Any]):
        command = {
            "type": "txn",
            "txn": txn_dict,
        }
        return self.raft.submit_command(command)

    def _rpc_lease_grant(self, ttl: int):
        return self.lease_manager.grant(ttl)

    def _rpc_lease_revoke(self, lease_id: int):
        return self.lease_manager.revoke(lease_id)

    def _rpc_lease_keep_alive(self, lease_id: int):
        return self.lease_manager.keep_alive(lease_id)

    def _rpc_lease_ttl(self, lease_id: int):
        return self.lease_manager.time_to_live(lease_id)

    def _rpc_lock(self, name: str, holder_id: str, ttl: int = 10, timeout: Optional[float] = None):
        return self.lock_service.lock(name, holder_id, ttl, timeout)

    def _rpc_trylock(self, name: str, holder_id: str, ttl: int = 10):
        return self.lock_service.try_lock(name, holder_id, ttl)

    def _rpc_unlock(self, name: str, holder_id: str):
        return self.lock_service.unlock(name, holder_id)

    def _rpc_get_lock_holder(self, name: str):
        return self.lock_service.get_lock_holder(name)

    def _rpc_watch(self, request: WatchRequest):
        # 注意：Watch 是长连接，简化实现中只返回 watch_id
        # 生产环境需要使用 HTTP/2 或 WebSocket 流式推送
        watch_id, _ = self.watch_manager.watch(request)
        return {"watch_id": watch_id}

    def _rpc_status(self):
        return {
            "node_id": self.node_id,
            "state": self.raft.get_state().value,
            "term": self.raft.get_term(),
            "leader": self.raft.get_leader(),
            "commit_index": self.raft.commit_index,
            "last_applied": self.raft.last_applied,
            "revision": self.kv_store.get_current_revision(),
            "watcher_count": self.watch_manager.get_watcher_count(),
            "lease_count": len(self.lease_manager.list_leases()),
        }

    def _rpc_get_leader(self):
        return self.raft.get_leader()

    # ===== 生命周期管理 =====

    def start(self):
        """启动服务"""
        self._running = True
        self.raft.start()
        self.lease_manager.start()
        self.rpc_server.start()

    def stop(self):
        """停止服务"""
        self._running = False
        self.lock_service.stop()
        self.lease_manager.stop()
        self.watch_manager.stop()
        self.raft.stop()
        self.rpc_server.stop()

    def is_leader(self) -> bool:
        """检查当前节点是否是 Leader"""
        return self.raft.get_state() == NodeState.LEADER

    def get_leader(self) -> Optional[str]:
        """获取当前 Leader ID"""
        return self.raft.get_leader()

    def wait_for_leader(self, timeout: float = 10.0) -> Optional[str]:
        """等待 Leader 选举完成"""
        start = time.time()
        while time.time() - start < timeout:
            leader = self.raft.get_leader()
            if leader:
                return leader
            time.sleep(0.1)
        return None


class LockCluster:
    """多节点集群管理（用于测试和部署）

    简化的集群启动器，用于启动多节点 Raft 集群
    """

    def __init__(
        self,
        node_count: int = 3,
        base_port: int = 8000,
    ):
        self.node_count = node_count
        self.base_port = base_port

        self.nodes: Dict[str, LockServer] = {}
        self.node_addresses: Dict[str, str] = {}

        # 生成节点信息
        for i in range(node_count):
            node_id = f"node{i}"
            port = base_port + i
            self.node_addresses[node_id] = f"127.0.0.1:{port}"

        # 创建节点
        for i in range(node_count):
            node_id = f"node{i}"
            peer_ids = [f"node{j}" for j in range(node_count) if j != i]
            node = LockServer(
                node_id=node_id,
                peer_ids=peer_ids,
                node_addresses=self.node_addresses,
                listen_host="127.0.0.1",
                listen_port=self.base_port + i,
            )
            self.nodes[node_id] = node

    def start(self):
        """启动所有节点"""
        for node in self.nodes.values():
            node.start()

        # 等待 Leader 选举
        time.sleep(0.5)
        for node in self.nodes.values():
            if node.wait_for_leader(timeout=5):
                break

    def stop(self):
        """停止所有节点"""
        for node in self.nodes.values():
            node.stop()

    def get_leader(self) -> Optional[LockServer]:
        """获取 Leader 节点"""
        for node in self.nodes.values():
            if node.is_leader():
                return node
        return None

    def get_node(self, node_id: str) -> Optional[LockServer]:
        """根据 ID 获取节点"""
        return self.nodes.get(node_id)
