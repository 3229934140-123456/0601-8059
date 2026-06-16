"""测试套件

测试所有核心功能：
1. KV 存储（MVCC、事务）
2. 租约管理器（心跳、过期）
3. Raft 协议（选举、日志复制、一致性）
4. 分布式锁（获取、释放、自动过期）
5. Watch 机制（通知、不丢事件）
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threading
import time
import unittest
from typing import List

from dlock.kvstore import MVCCStore, Compare, Op, TxnRequest, EventType
from dlock.lease import LeaseManager
from dlock.raft import RaftNode, NodeState, LogEntry
from dlock.lock import LockService, Lock
from dlock.watch import WatchManager, WatchRequest
from dlock.server import LockCluster


class TestMVCCStore(unittest.TestCase):
    """MVCC 存储测试"""

    def setUp(self):
        self.store = MVCCStore()

    def test_put_and_get(self):
        """测试基本的写入和读取"""
        prev, rev = self.store.put("/test/key", b"value1")
        self.assertIsNone(prev)
        self.assertEqual(rev, 1)

        kv = self.store.get("/test/key")
        self.assertIsNotNone(kv)
        self.assertEqual(kv.key, "/test/key")
        self.assertEqual(kv.value, b"value1")
        self.assertEqual(kv.version, 1)
        self.assertEqual(kv.create_revision, 1)
        self.assertEqual(kv.mod_revision, 1)

    def test_version_increment(self):
        """测试版本号递增"""
        self.store.put("/test/key", b"v1")
        self.store.put("/test/key", b"v2")
        self.store.put("/test/key", b"v3")

        kv = self.store.get("/test/key")
        self.assertEqual(kv.version, 3)
        self.assertEqual(kv.value, b"v3")

    def test_get_by_revision(self):
        """测试按 revision 读取历史版本"""
        _, rev1 = self.store.put("/test/key", b"v1")
        _, rev2 = self.store.put("/test/key", b"v2")
        _, rev3 = self.store.put("/test/key", b"v3")

        kv1 = self.store.get("/test/key", rev1)
        self.assertEqual(kv1.value, b"v1")

        kv2 = self.store.get("/test/key", rev2)
        self.assertEqual(kv2.value, b"v2")

        kv3 = self.store.get("/test/key", rev3)
        self.assertEqual(kv3.value, b"v3")

        kv_latest = self.store.get("/test/key")
        self.assertEqual(kv_latest.value, b"v3")

    def test_delete(self):
        """测试删除"""
        self.store.put("/test/key", b"value")
        prev, _ = self.store.delete("/test/key")

        kv = self.store.get("/test/key")
        self.assertIsNone(kv)

    def test_delete_nonexistent(self):
        """测试删除不存在的键"""
        prev, rev = self.store.delete("/test/nonexistent")
        self.assertIsNone(prev)
        # revision 不应该增加
        self.assertEqual(rev, 0)

    def test_transaction_success(self):
        """测试事务 - 条件满足"""
        txn = TxnRequest(
            compares=[
                Compare("/test/key", "version", "equal", 0)
            ],
            success_ops=[
                Op("put", "/test/key", b"success")
            ],
            failure_ops=[
                Op("put", "/test/key", b"failure")
            ],
        )

        result = self.store.txn(txn)
        self.assertTrue(result.succeeded)

        kv = self.store.get("/test/key")
        self.assertEqual(kv.value, b"success")

    def test_transaction_failure(self):
        """测试事务 - 条件不满足"""
        self.store.put("/test/key", b"existing")

        txn = TxnRequest(
            compares=[
                Compare("/test/key", "version", "equal", 0)
            ],
            success_ops=[
                Op("put", "/test/key", b"success")
            ],
            failure_ops=[
                Op("put", "/test/key", b"failure")
            ],
        )

        result = self.store.txn(txn)
        self.assertFalse(result.succeeded)

        kv = self.store.get("/test/key")
        self.assertEqual(kv.value, b"failure")

    def test_compare_value(self):
        """测试比较值的事务"""
        self.store.put("/test/key", b"expected")

        txn = TxnRequest(
            compares=[
                Compare("/test/key", "value", "equal", b"expected")
            ],
            success_ops=[
                Op("delete", "/test/key")
            ],
            failure_ops=[],
        )

        result = self.store.txn(txn)
        self.assertTrue(result.succeeded)

        kv = self.store.get("/test/key")
        self.assertIsNone(kv)

    def test_compact(self):
        """测试压缩"""
        for i in range(10):
            self.store.put(f"/test/key{i}", f"value{i}".encode())

        current_rev = self.store.get_current_revision()
        self.assertEqual(current_rev, 10)

        # 压缩掉前 5 个版本
        self.store.compact(6)

        # 版本 1-5 应该被压缩
        for i in range(5):
            kv = self.store.get(f"/test/key{i}", revision=i + 1)
            self.assertIsNone(kv)

        # 版本 6-10 应该保留
        for i in range(5, 10):
            kv = self.store.get(f"/test/key{i}", revision=i + 1)
            self.assertIsNotNone(kv)


class TestLeaseManager(unittest.TestCase):
    """租约管理器测试"""

    def setUp(self):
        self.store = MVCCStore()
        self.commands = []

        def mock_submit(command):
            # 直接应用命令，模拟 Raft 提交
            result = self.lease_manager.apply_command(command)
            return result

        self.lease_manager = LeaseManager(
            kv_store=self.store,
            raft_submit=mock_submit,
            check_interval=0.1,
        )

    def test_lease_grant(self):
        """测试创建租约"""
        lease = self.lease_manager.grant(ttl=10)
        self.assertIsNotNone(lease)
        self.assertEqual(lease.ttl, 10)
        self.assertEqual(lease.remaining_ttl, 10)
        self.assertGreater(lease.lease_id, 0)

    def test_lease_revoke(self):
        """测试撤销租约"""
        lease = self.lease_manager.grant(ttl=10)
        lease_id = lease.lease_id

        # 关联一个键
        self.store.put("/test/key", b"value", lease_id=lease_id)

        # 撤销租约
        result = self.lease_manager.revoke(lease_id)
        self.assertTrue(result)

        # 租约应该不存在了
        lease = self.lease_manager.get_lease(lease_id)
        self.assertIsNone(lease)

        # 关联的键应该被删除
        kv = self.store.get("/test/key")
        self.assertIsNone(kv)

    def test_lease_keep_alive(self):
        """测试租约续期"""
        lease = self.lease_manager.grant(ttl=10)
        lease_id = lease.lease_id

        # 等待一段时间
        time.sleep(0.1)

        # 续期
        remaining = self.lease_manager.keep_alive(lease_id)
        self.assertEqual(remaining, 10)  # 续期后重置为 TTL

    def test_lease_expire(self):
        """测试租约自动过期"""
        self.lease_manager.start()

        lease = self.lease_manager.grant(ttl=1)  # 1秒 TTL
        lease_id = lease.lease_id

        # 关联一个键
        self.store.put("/test/expire", b"value", lease_id=lease_id)

        # 等待过期
        time.sleep(1.5)

        # 手动触发过期检查（模拟 Raft 提交）
        self.lease_manager.apply_command({
            "type": "lease_expire",
            "lease_id": lease_id,
        })

        # 租约应该过期了
        lease = self.lease_manager.get_lease(lease_id)
        self.assertIsNone(lease)

        # 键应该被删除
        kv = self.store.get("/test/expire")
        self.assertIsNone(kv)

        self.lease_manager.stop()

    def test_lease_ttl(self):
        """测试获取剩余 TTL"""
        lease = self.lease_manager.grant(ttl=10)
        lease_id = lease.lease_id

        ttl = self.lease_manager.time_to_live(lease_id)
        self.assertGreater(ttl, 0)
        self.assertLessEqual(ttl, 10)

        # 不存在的租约
        ttl = self.lease_manager.time_to_live(9999)
        self.assertIsNone(ttl)


class TestRaftNode(unittest.TestCase):
    """Raft 节点测试"""

    def setUp(self):
        self.applied_commands = []

        def apply_func(command):
            self.applied_commands.append(command)
            return command

        self.node1 = RaftNode(
            node_id="node1",
            peers=["node1", "node2", "node3"],
            state_machine_apply=apply_func,
            election_timeout_min=100e-3,
            election_timeout_max=200e-3,
            heartbeat_interval=20e-3,
        )
        self.node2 = RaftNode(
            node_id="node2",
            peers=["node1", "node2", "node3"],
            state_machine_apply=apply_func,
            election_timeout_min=100e-3,
            election_timeout_max=200e-3,
            heartbeat_interval=20e-3,
        )
        self.node3 = RaftNode(
            node_id="node3",
            peers=["node1", "node2", "node3"],
            state_machine_apply=apply_func,
            election_timeout_min=100e-3,
            election_timeout_max=200e-3,
            heartbeat_interval=20e-3,
        )

        # 设置 RPC 通信
        self.nodes = {
            "node1": self.node1,
            "node2": self.node2,
            "node3": self.node3,
        }

        def make_send_rpc(node):
            def send_rpc(peer_id, method, request):
                peer = self.nodes[peer_id]
                if method == "RequestVote":
                    return peer.handle_request_vote(request)
                elif method == "AppendEntries":
                    return peer.handle_append_entries(request)
            return send_rpc

        self.node1.send_rpc = make_send_rpc(self.node1)
        self.node2.send_rpc = make_send_rpc(self.node2)
        self.node3.send_rpc = make_send_rpc(self.node3)

    def test_initial_state(self):
        """测试初始状态"""
        for node in [self.node1, self.node2, self.node3]:
            self.assertEqual(node.get_state(), NodeState.FOLLOWER)
            self.assertIsNone(node.get_leader())
            self.assertEqual(node.get_term(), 0)

    def test_leader_election(self):
        """测试 Leader 选举"""
        self.node1.start()
        self.node2.start()
        self.node3.start()

        # 等待选举完成
        time.sleep(0.5)

        # 检查是否有 Leader
        leaders = [n for n in [self.node1, self.node2, self.node3]
                   if n.get_state() == NodeState.LEADER]
        self.assertEqual(len(leaders), 1, f"应该只有一个 Leader，实际有 {len(leaders)} 个")

        leader = leaders[0]
        leader_id = leader.get_leader()

        # 检查所有节点是否都知道 Leader
        for node in [self.node1, self.node2, self.node3]:
            self.assertEqual(node.get_leader(), leader_id)

        self.node1.stop()
        self.node2.stop()
        self.node3.stop()

    def test_log_replication(self):
        """测试日志复制"""
        self.node1.start()
        self.node2.start()
        self.node3.start()

        # 等待选举
        time.sleep(0.5)

        # 找到 Leader
        leader = None
        for n in [self.node1, self.node2, self.node3]:
            if n.get_state() == NodeState.LEADER:
                leader = n
                break
        self.assertIsNotNone(leader)

        # 提交命令
        command = {"type": "put", "key": "/test", "value": b"data"}
        result = leader.submit_command(command, timeout=2.0)

        # 等待复制
        time.sleep(0.2)

        # 检查所有节点的日志
        for node in [self.node1, self.node2, self.node3]:
            # 检查是否有该日志条目
            found = False
            for entry in node.log:
                if entry.command == command:
                    found = True
                    self.assertGreaterEqual(node.commit_index, entry.index)
                    break
            self.assertTrue(found, f"节点 {node.node_id} 缺少日志条目")

        self.node1.stop()
        self.node2.stop()
        self.node3.stop()

    def test_term_increase(self):
        """测试任期号递增"""
        self.node1.start()
        self.node2.start()
        self.node3.start()

        # 等待选举
        time.sleep(0.3)

        # 初始任期应该 >= 1
        for node in [self.node1, self.node2, self.node3]:
            self.assertGreaterEqual(node.get_term(), 1)

        self.node1.stop()
        self.node2.stop()
        self.node3.stop()


class TestLockService(unittest.TestCase):
    """分布式锁服务测试"""

    def setUp(self):
        self.store = MVCCStore()
        self.watch_manager = WatchManager(self.store)
        self.store.set_watch_manager(self.watch_manager)

        self.lease_manager = None

        def mock_submit(command):
            cmd_type = command.get("type")
            if cmd_type in ["lease_grant", "lease_revoke", "lease_keep_alive", "lease_expire"]:
                return self.lease_manager.apply_command(command)
            elif cmd_type == "txn":
                from dlock.kvstore import TxnRequest, Compare, Op
                txn = TxnRequest(
                    compares=[Compare(**c) for c in command["txn"]["compares"]],
                    success_ops=[Op(**op) for op in command["txn"]["success_ops"]],
                    failure_ops=[Op(**op) for op in command["txn"]["failure_ops"]],
                )
                return self.store.txn(txn)
            return None

        self.lease_manager = LeaseManager(
            kv_store=self.store,
            raft_submit=mock_submit,
            check_interval=0.1,
        )

        self.lock_service = LockService(
            kv_store=self.store,
            lease_manager=self.lease_manager,
            raft_submit=mock_submit,
        )

    def test_try_lock_success(self):
        """测试成功获取锁"""
        result = self.lock_service.try_lock("test-lock", "client-1", ttl=10)
        self.assertTrue(result.acquired)
        self.assertIsNotNone(result.lease_id)
        self.assertGreater(result.revision, 0)

        # 检查锁是否存在
        holder = self.lock_service.get_lock_holder("test-lock")
        self.assertEqual(holder, "client-1")

    def test_try_lock_failure(self):
        """测试锁被持有时获取失败"""
        # 客户端1获取锁
        result1 = self.lock_service.try_lock("test-lock", "client-1", ttl=10)
        self.assertTrue(result1.acquired)

        # 客户端2尝试获取锁，应该失败
        result2 = self.lock_service.try_lock("test-lock", "client-2", ttl=10)
        self.assertFalse(result2.acquired)
        self.assertIsNotNone(result2.error)

        # 持有者仍然是客户端1
        holder = self.lock_service.get_lock_holder("test-lock")
        self.assertEqual(holder, "client-1")

    def test_unlock(self):
        """测试释放锁"""
        # 获取锁
        result = self.lock_service.try_lock("test-lock", "client-1", ttl=10)
        self.assertTrue(result.acquired)

        # 释放锁
        release_result = self.lock_service.unlock("test-lock", "client-1")
        self.assertTrue(release_result.released)

        # 锁应该不存在了
        holder = self.lock_service.get_lock_holder("test-lock")
        self.assertIsNone(holder)

    def test_unlock_wrong_holder(self):
        """测试非持有者无法释放锁"""
        # 客户端1获取锁
        self.lock_service.try_lock("test-lock", "client-1", ttl=10)

        # 客户端2尝试释放，应该失败
        release_result = self.lock_service.unlock("test-lock", "client-2")
        self.assertFalse(release_result.released)
        self.assertIsNotNone(release_result.error)

        # 锁仍然被客户端1持有
        holder = self.lock_service.get_lock_holder("test-lock")
        self.assertEqual(holder, "client-1")

    def test_lock_with_timeout(self):
        """测试带超时的阻塞锁"""
        # 客户端1获取锁
        self.lock_service.try_lock("test-lock", "client-1", ttl=1)

        # 客户端2尝试获取，设置超时0.5秒
        start = time.time()
        result = self.lock_service.lock("test-lock", "client-2", ttl=10, timeout=0.5)
        elapsed = time.time() - start

        # 应该超时失败
        self.assertFalse(result.acquired)
        self.assertGreaterEqual(elapsed, 0.4)

    def test_lock_context_manager(self):
        """测试锁的上下文管理器"""
        lock = Lock(self.lock_service, "test-lock", "client-1", ttl=10)

        with lock:
            self.assertTrue(lock.acquired)
            holder = self.lock_service.get_lock_holder("test-lock")
            self.assertEqual(holder, "client-1")

        # 退出上下文后应该释放
        self.assertFalse(lock.acquired)
        holder = self.lock_service.get_lock_holder("test-lock")
        self.assertIsNone(holder)

    def test_auto_release_after_crash(self):
        """测试持锁者崩溃后自动释放"""
        self.lease_manager.start()

        # 客户端1获取锁，TTL=1秒
        result = self.lock_service.try_lock("test-lock", "client-1", ttl=1)
        self.assertTrue(result.acquired)

        # 模拟客户端崩溃：停止锁服务的心跳（通过stop）
        self.lock_service._running = False
        # 等待所有心跳线程停止
        time.sleep(0.5)

        # 手动触发租约过期
        time.sleep(1.0)
        lease_id = result.lease_id
        self.lease_manager.apply_command({
            "type": "lease_expire",
            "lease_id": lease_id,
        })

        # 锁应该自动释放
        holder = self.lock_service.get_lock_holder("test-lock")
        self.assertIsNone(holder)

        # 客户端2可以获取锁
        result2 = self.lock_service.try_lock("test-lock", "client-2", ttl=10)
        self.assertTrue(result2.acquired)

        self.lease_manager.stop()

    def test_concurrent_locks(self):
        """测试并发锁竞争"""
        results = []
        lock_name = "concurrent-lock"

        def worker(client_id):
            handle = self.lock_service.try_lock(lock_name, f"client-{client_id}", ttl=10)
            if handle.acquired:
                time.sleep(0.05)
                self.lock_service.unlock(lock_name, f"client-{client_id}")
                results.append(client_id)

        threads = []
        for i in range(5):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # 至少应该有一些成功获取锁
        self.assertGreater(len(results), 0)


class TestWatchManager(unittest.TestCase):
    """Watch 管理器测试"""

    def setUp(self):
        self.store = MVCCStore()
        self.watch_manager = WatchManager(self.store, max_queue_size=100)
        self.store.set_watch_manager(self.watch_manager)

    def test_watch_put_event(self):
        """测试 Watch PUT 事件"""
        request = WatchRequest(key="/test/key")
        watch_id, iterator = self.watch_manager.watch(request)

        events_received = []

        def collect_events():
            for resp in iterator:
                if resp.canceled:
                    break
                events_received.extend(resp.events)

        thread = threading.Thread(target=collect_events, daemon=True)
        thread.start()
        time.sleep(0.1)

        # 触发事件
        self.store.put("/test/key", b"value1")
        time.sleep(0.1)

        # 取消 Watch
        self.watch_manager.cancel(watch_id)
        thread.join(timeout=1.0)

        # 检查事件
        self.assertEqual(len(events_received), 1)
        self.assertEqual(events_received[0].type, EventType.PUT)
        self.assertEqual(events_received[0].kv.key, "/test/key")
        self.assertEqual(events_received[0].kv.value, b"value1")

    def test_watch_delete_event(self):
        """测试 Watch DELETE 事件"""
        self.store.put("/test/key", b"value")

        request = WatchRequest(key="/test/key")
        watch_id, iterator = self.watch_manager.watch(request)

        events_received = []

        def collect_events():
            for resp in iterator:
                if resp.canceled:
                    break
                events_received.extend(resp.events)

        thread = threading.Thread(target=collect_events, daemon=True)
        thread.start()
        time.sleep(0.1)

        # 删除触发事件
        self.store.delete("/test/key")
        time.sleep(0.1)

        self.watch_manager.cancel(watch_id)
        thread.join(timeout=1.0)

        self.assertEqual(len(events_received), 1)
        self.assertEqual(events_received[0].type, EventType.DELETE)

    def test_watch_with_prev_kv(self):
        """测试 Watch 返回 prev_kv"""
        self.store.put("/test/key", b"old")

        request = WatchRequest(key="/test/key", prev_kv=True)
        watch_id, iterator = self.watch_manager.watch(request)

        events_received = []

        def collect_events():
            for resp in iterator:
                if resp.canceled:
                    break
                events_received.extend(resp.events)

        thread = threading.Thread(target=collect_events, daemon=True)
        thread.start()
        time.sleep(0.1)

        self.store.put("/test/key", b"new")
        time.sleep(0.1)

        self.watch_manager.cancel(watch_id)
        thread.join(timeout=1.0)

        self.assertEqual(len(events_received), 1)
        self.assertIsNotNone(events_received[0].prev_kv)
        self.assertEqual(events_received[0].prev_kv.value, b"old")
        self.assertEqual(events_received[0].kv.value, b"new")

    def test_watch_replay_history(self):
        """测试 Watch 历史回放"""
        # 先写入一些数据
        self.store.put("/test/key", b"v1")
        self.store.put("/test/key", b"v2")
        rev2 = self.store.get_current_revision()
        self.store.put("/test/key", b"v3")

        # 从 rev2 开始 Watch
        request = WatchRequest(key="/test/key", start_revision=rev2)
        watch_id, iterator = self.watch_manager.watch(request)

        events_received = []

        def collect_events():
            for resp in iterator:
                if resp.canceled:
                    break
                events_received.extend(resp.events)

        thread = threading.Thread(target=collect_events, daemon=True)
        thread.start()
        time.sleep(0.2)

        self.watch_manager.cancel(watch_id)
        thread.join(timeout=1.0)

        # 应该收到 v2 和 v3 两个事件
        self.assertGreaterEqual(len(events_received), 2)

    def test_watch_range(self):
        """测试范围 Watch"""
        request = WatchRequest(key="/test/", range_end="/test\xff")
        watch_id, iterator = self.watch_manager.watch(request)

        events_received = []

        def collect_events():
            for resp in iterator:
                if resp.canceled:
                    break
                events_received.extend(resp.events)

        thread = threading.Thread(target=collect_events, daemon=True)
        thread.start()
        time.sleep(0.1)

        # 写入范围内的键
        self.store.put("/test/key1", b"v1")
        self.store.put("/test/key2", b"v2")
        # 写入范围外的键
        self.store.put("/other/key", b"v3")
        time.sleep(0.1)

        self.watch_manager.cancel(watch_id)
        thread.join(timeout=1.0)

        # 应该只收到范围内的两个事件
        self.assertEqual(len(events_received), 2)
        event_keys = {e.kv.key for e in events_received}
        self.assertIn("/test/key1", event_keys)
        self.assertIn("/test/key2", event_keys)
        self.assertNotIn("/other/key", event_keys)

    def test_no_event_loss(self):
        """测试不丢事件（模拟客户端断开重连）"""
        # 写入一些数据
        self.store.put("/test/key", b"v1")
        self.store.put("/test/key", b"v2")
        last_rev = self.store.get_current_revision()

        # 模拟客户端断开，期间发生更多修改
        self.store.put("/test/key", b"v3")
        self.store.put("/test/key", b"v4")

        # 客户端重连，从 last_rev + 1 开始
        request = WatchRequest(key="/test/key", start_revision=last_rev + 1)
        watch_id, iterator = self.watch_manager.watch(request)

        events_received = []

        def collect_events():
            for resp in iterator:
                if resp.canceled:
                    break
                events_received.extend(resp.events)

        thread = threading.Thread(target=collect_events, daemon=True)
        thread.start()
        time.sleep(0.2)

        self.watch_manager.cancel(watch_id)
        thread.join(timeout=1.0)

        # 应该收到 v3 和 v4，没有丢失
        self.assertEqual(len(events_received), 2)
        self.assertEqual(events_received[0].kv.value, b"v3")
        self.assertEqual(events_received[1].kv.value, b"v4")

    def tearDown(self):
        self.watch_manager.stop()


class TestLockCluster(unittest.TestCase):
    """多节点集群集成测试"""

    def test_3node_cluster(self):
        """测试 3 节点集群"""
        cluster = LockCluster(node_count=3, base_port=9100)

        try:
            cluster.start()
            time.sleep(1.0)

            # 检查是否有 Leader
            leader = cluster.get_leader()
            self.assertIsNotNone(leader, "集群应该选举出 Leader")

            # 检查所有节点状态
            for node_id, node in cluster.nodes.items():
                status = node._rpc_status()
                self.assertIn(status["state"], ["leader", "follower"])
                self.assertGreaterEqual(status["term"], 1)

            # 通过 Leader 写入（必须通过 Raft 提交才能复制）
            command = {"type": "put", "key": "/cluster/test", "value": b"value"}
            result = leader.raft.submit_command(command, timeout=2.0)
            self.assertIsNotNone(result)

            # 检查数据是否复制到所有节点
            time.sleep(0.2)
            for node_id, node in cluster.nodes.items():
                kv = node.kv_store.get("/cluster/test")
                self.assertIsNotNone(kv, f"节点 {node_id} 应该有数据")
                self.assertEqual(kv.value, b"value")

        finally:
            cluster.stop()

    def test_leader_failover(self):
        """测试 Leader 故障转移"""
        cluster = LockCluster(node_count=3, base_port=9200)

        try:
            cluster.start()
            time.sleep(1.0)

            original_leader = cluster.get_leader()
            self.assertIsNotNone(original_leader)
            original_leader_id = original_leader.node_id

            # 写入一些数据（必须通过 Raft 提交才能复制）
            for i in range(5):
                command = {"type": "put", "key": f"/failover/key{i}", "value": f"value{i}".encode()}
                original_leader.raft.submit_command(command, timeout=2.0)

            time.sleep(0.2)

            # 停止原 Leader
            original_leader.stop()
            time.sleep(0.5)

            # 等待新 Leader 选举
            time.sleep(2.0)

            new_leader = None
            for node_id, node in cluster.nodes.items():
                if node_id != original_leader_id and node.is_leader():
                    new_leader = node
                    break

            self.assertIsNotNone(new_leader, "应该选举出新的 Leader")
            self.assertNotEqual(new_leader.node_id, original_leader_id)

            # 检查新 Leader 是否有所有数据
            for i in range(5):
                kv = new_leader.kv_store.get(f"/failover/key{i}")
                self.assertIsNotNone(kv)
                self.assertEqual(kv.value, f"value{i}".encode())

            # 通过新 Leader 写入新数据（必须通过 Raft 提交）
            command = {"type": "put", "key": "/failover/new", "value": b"new-value"}
            new_leader.raft.submit_command(command, timeout=2.0)
            time.sleep(0.2)

            # 检查存活节点是否有新数据
            for node_id, node in cluster.nodes.items():
                if node_id != original_leader_id:
                    kv = node.kv_store.get("/failover/new")
                    self.assertIsNotNone(kv, f"节点 {node_id} 应该有新数据")

        finally:
            cluster.stop()


def run_tests():
    """运行所有测试"""
    print("=" * 70)
    print("分布式锁服务 - 测试套件")
    print("=" * 70)
    print()

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # 添加测试用例
    suite.addTests(loader.loadTestsFromTestCase(TestMVCCStore))
    suite.addTests(loader.loadTestsFromTestCase(TestLeaseManager))
    suite.addTests(loader.loadTestsFromTestCase(TestRaftNode))
    suite.addTests(loader.loadTestsFromTestCase(TestLockService))
    suite.addTests(loader.loadTestsFromTestCase(TestWatchManager))
    suite.addTests(loader.loadTestsFromTestCase(TestLockCluster))

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print()
    print("=" * 70)
    print(f"测试结果: {result.testsRun} 运行, "
          f"{len(result.failures)} 失败, "
          f"{len(result.errors)} 错误")

    if result.failures:
        print("\n失败的测试:")
        for test, traceback in result.failures:
            print(f"  - {test}")
            print(f"    {traceback.split(chr(10))[0]}")

    if result.errors:
        print("\n错误的测试:")
        for test, traceback in result.errors:
            print(f"  - {test}")
            print(f"    {traceback.split(chr(10))[0]}")

    print("=" * 70)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
