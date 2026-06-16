"""使用示例

演示分布式锁服务的各种功能：
1. 启动 3 节点 Raft 集群
2. 基本 KV 操作
3. 租约机制
4. 分布式锁的获取与释放
5. 自动释放机制（持锁者崩溃）
6. Watch 通知机制
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threading
import time
from typing import List

from dlock.server import LockCluster, LockServer
from dlock.client import LockClient, ClientConfig
from dlock.lock import Lock


def example_1_basic_cluster():
    """示例 1: 启动 3 节点集群并进行基本 KV 操作"""
    print("=" * 60)
    print("示例 1: 3 节点 Raft 集群 + 基本 KV 操作")
    print("=" * 60)

    # 启动 3 节点集群
    print("\n1. 启动 3 节点 Raft 集群...")
    cluster = LockCluster(node_count=3, base_port=8100)
    cluster.start()
    time.sleep(1)

    # 获取 Leader
    leader = cluster.get_leader()
    if leader is None:
        print("  错误: 没有选举出 Leader")
        cluster.stop()
        return

    print(f"  Leader: {leader.node_id}")
    print(f"  集群节点: {list(cluster.nodes.keys())}")

    # 创建客户端
    config = ClientConfig(endpoints=[
        "127.0.0.1:8100",
        "127.0.0.1:8101",
        "127.0.0.1:8102",
    ])
    client = LockClient(config)

    # 基本 KV 操作
    print("\n2. 基本 KV 操作...")
    print("  写入 key1 = value1")
    result = client.put("/test/key1", b"value1")
    print(f"  写入成功, revision: {result[1]}")

    print("  读取 key1")
    kv = client.get("/test/key1")
    if kv:
        print(f"  读取成功: {kv.key} = {kv.value.decode()}, version: {kv.version}")

    print("  修改 key1 = value2")
    result = client.put("/test/key1", b"value2")
    print(f"  修改成功, revision: {result[1]}")

    print("  再次读取 key1")
    kv = client.get("/test/key1")
    if kv:
        print(f"  读取成功: {kv.key} = {kv.value.decode()}, version: {kv.version}")

    print("  删除 key1")
    result = client.delete("/test/key1")
    print(f"  删除成功, revision: {result[1]}")

    # 检查所有节点状态
    print("\n3. 检查各节点状态...")
    for node_id, node in cluster.nodes.items():
        status = node._rpc_status()
        print(f"  {node_id}: state={status['state']}, term={status['term']}, "
              f"revision={status['revision']}")

    client.close()
    cluster.stop()
    print("\n  ✓ 示例 1 完成\n")


def example_2_distributed_lock():
    """示例 2: 分布式锁的获取与释放"""
    print("=" * 60)
    print("示例 2: 分布式锁 - 互斥访问")
    print("=" * 60)

    # 启动集群
    print("\n1. 启动集群...")
    cluster = LockCluster(node_count=3, base_port=8200)
    cluster.start()
    time.sleep(1)

    config = ClientConfig(endpoints=[
        "127.0.0.1:8200",
        "127.0.0.1:8201",
        "127.0.0.1:8202",
    ])

    # 共享资源
    shared_counter = [0]
    lock_name = "counter-lock"

    def worker(client_id: int, iterations: int):
        """工作线程：获取锁 -> 增加计数 -> 释放锁"""
        client = LockClient(config)
        for i in range(iterations):
            # 方式 1: 使用 try_lock
            handle = client.try_lock(lock_name, ttl=5)
            if handle:
                try:
                    # 临界区
                    current = shared_counter[0]
                    time.sleep(0.01)  # 模拟耗时操作
                    shared_counter[0] = current + 1
                    print(f"  客户端 {client_id}: 第 {i+1} 次获取锁, counter = {shared_counter[0]}")
                finally:
                    handle.release()
            else:
                # 方式 2: 使用阻塞 lock
                with client.lock(lock_name, ttl=5) as handle:
                    current = shared_counter[0]
                    time.sleep(0.01)
                    shared_counter[0] = current + 1
                    print(f"  客户端 {client_id}: 第 {i+1} 次(阻塞)获取锁, counter = {shared_counter[0]}")
        client.close()

    print("\n2. 启动 3 个客户端并发竞争锁...")
    print("  预期：counter 最终值 = 3 客户端 × 5 次 = 15")

    threads = []
    for i in range(3):
        t = threading.Thread(target=worker, args=(i, 5))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(f"\n3. 最终结果: counter = {shared_counter[0]}")
    if shared_counter[0] == 15:
        print("  ✓ 锁的互斥性保证正确！")
    else:
        print(f"  ✗ 结果不正确，预期 15，实际 {shared_counter[0]}")

    cluster.stop()
    print("\n  ✓ 示例 2 完成\n")


def example_3_lease_auto_expire():
    """示例 3: 租约自动过期 - 持锁者崩溃后锁自动释放"""
    print("=" * 60)
    print("示例 3: 租约自动过期 - 避免死锁")
    print("=" * 60)

    # 启动集群
    print("\n1. 启动集群...")
    cluster = LockCluster(node_count=3, base_port=8300)
    cluster.start()
    time.sleep(1)

    config = ClientConfig(endpoints=[
        "127.0.0.1:8300",
        "127.0.0.1:8301",
        "127.0.0.1:8302",
    ])

    lock_name = "expire-demo-lock"
    ttl = 3  # 3 秒 TTL

    # 客户端 1 获取锁，然后"崩溃"
    print(f"\n2. 客户端 1 获取锁（TTL = {ttl} 秒）...")
    client1 = LockClient(config)
    handle1 = client1.try_lock(lock_name, ttl=ttl)
    if handle1:
        print(f"  ✓ 客户端 1 获取锁成功, lease_id = {handle1.lease_id}")
        holder = client1.get_lock_holder(lock_name)
        print(f"  当前锁持有者: {holder}")
    else:
        print("  ✗ 客户端 1 获取锁失败")
        cluster.stop()
        return

    # 客户端 1 "崩溃" - 不释放锁，也不发送心跳
    print("\n3. 客户端 1 '崩溃'（停止心跳，不释放锁）...")
    print("  模拟方式：关闭客户端，不再发送心跳续期")
    client1.close()  # 关闭客户端，停止心跳
    del client1

    # 客户端 2 尝试获取锁
    print(f"\n4. 客户端 2 尝试获取锁...")
    print(f"  预期：锁在 {ttl} 秒内自动释放，客户端 2 可以获取")

    client2 = LockClient(config)
    start_time = time.time()
    acquired = False

    while time.time() - start_time < ttl + 2:
        handle2 = client2.try_lock(lock_name, ttl=ttl)
        if handle2:
            acquired = True
            elapsed = time.time() - start_time
            print(f"  ✓ 客户端 2 在 {elapsed:.2f} 秒后获取到锁")
            print(f"    lease_id = {handle2.lease_id}")
            holder = client2.get_lock_holder(lock_name)
            print(f"    当前锁持有者: {holder}")
            handle2.release()
            break
        else:
            holder = client2.get_lock_holder(lock_name)
            remaining = ttl - (time.time() - start_time)
            print(f"  锁仍被持有: {holder}, 预计还需 {max(0, remaining):.1f} 秒释放")
            time.sleep(0.5)

    if not acquired:
        print("  ✗ 锁未自动释放！死锁发生")
    else:
        print("\n  原理说明：")
        print("  1. 锁绑定到一个租约（Lease），租约有 TTL")
        print("  2. 持锁客户端必须定期发送心跳续期租约")
        print("  3. 客户端崩溃后，心跳停止，租约过期")
        print("  4. 租约过期后，绑定的锁键自动删除")
        print("  5. 其他客户端可以重新获取锁，避免死锁")

    client2.close()
    cluster.stop()
    print("\n  ✓ 示例 3 完成\n")


def example_4_raft_consistency():
    """示例 4: Raft 一致性保证 - 防止脑裂"""
    print("=" * 60)
    print("示例 4: Raft 一致性 - 防止脑裂和双写")
    print("=" * 60)

    # 启动集群
    print("\n1. 启动 3 节点集群...")
    cluster = LockCluster(node_count=3, base_port=8400)
    cluster.start()
    time.sleep(1)

    leader = cluster.get_leader()
    if leader is None:
        print("  错误: 没有 Leader")
        cluster.stop()
        return

    original_leader_id = leader.node_id
    print(f"  初始 Leader: {original_leader_id}")

    # 写入一些数据
    print("\n2. 写入测试数据...")
    config = ClientConfig(endpoints=[
        "127.0.0.1:8400",
        "127.0.0.1:8401",
        "127.0.0.1:8402",
    ])
    client = LockClient(config)

    for i in range(5):
        key = f"/data/key{i}"
        value = f"value{i}".encode()
        result = client.put(key, value)
        print(f"  写入 {key} = {value.decode()}, revision = {result[1]}")

    # 检查所有节点的数据一致性
    print("\n3. 检查各节点数据一致性...")
    for node_id, node in cluster.nodes.items():
        print(f"\n  {node_id} 状态:")
        for i in range(5):
            key = f"/data/key{i}"
            kv = node.kv_store.get(key)
            if kv:
                print(f"    {key} = {kv.value.decode()}, mod_revision = {kv.mod_revision}")

    # 模拟 Leader 网络分区
    print(f"\n4. 模拟 Leader ({original_leader_id}) 网络分区...")
    print("  (简化模拟：停止 Leader 的 Raft 消息处理)")

    # 简化：直接关闭原 Leader
    original_leader = cluster.get_node(original_leader_id)
    original_leader.stop()

    # 等待新 Leader 选举
    print("\n5. 等待新 Leader 选举...")
    time.sleep(1)

    new_leader = None
    for node_id, node in cluster.nodes.items():
        if node_id != original_leader_id and node.is_leader():
            new_leader = node
            break

    if new_leader is None:
        # 等待更长时间
        time.sleep(2)
        for node_id, node in cluster.nodes.items():
            if node_id != original_leader_id and node.is_leader():
                new_leader = node
                break

    if new_leader:
        print(f"  ✓ 新 Leader 选举成功: {new_leader.node_id}")
    else:
        print("  ✗ 没有选举出新 Leader")
        cluster.stop()
        return

    # 新 Leader 写入
    print("\n6. 通过新 Leader 写入数据...")
    new_client = LockClient(config)
    for i in range(5, 8):
        key = f"/data/key{i}"
        value = f"value{i}".encode()
        result = new_client.put(key, value)
        print(f"  写入 {key} = {value.decode()}, revision = {result[1]}")

    # 检查存活节点的数据
    print("\n7. 检查存活节点数据...")
    for node_id, node in cluster.nodes.items():
        if node_id == original_leader_id:
            continue
        print(f"\n  {node_id} 数据:")
        for i in range(8):
            key = f"/data/key{i}"
            kv = node.kv_store.get(key)
            if kv:
                print(f"    {key} = {kv.value.decode()}, mod_revision = {kv.mod_revision}")

    print("\n  原理说明：")
    print("  1. Raft 保证同一任期最多一个 Leader（选举安全）")
    print("  2. 写操作必须复制到多数节点才提交")
    print("  3. 原 Leader 分区后，无法联系多数节点，无法提交新写操作")
    print("  4. 存活节点选举新 Leader，任期号递增")
    print("  5. 旧 Leader 恢复后，发现更高任期，自动降级为 Follower")
    print("  6. 这样保证不会同时有两个 Leader 接受写操作（脑裂）")
    print("  7. 因此分布式锁不会同时发给两个客户端")

    new_client.close()
    client.close()
    cluster.stop()
    print("\n  ✓ 示例 4 完成\n")


def example_5_watch_notification():
    """示例 5: Watch 通知机制"""
    print("=" * 60)
    print("示例 5: Watch 通知 - 键变化实时通知")
    print("=" * 60)

    # 启动集群
    print("\n1. 启动集群...")
    cluster = LockCluster(node_count=3, base_port=8500)
    cluster.start()
    time.sleep(1)

    leader = cluster.get_leader()
    if not leader:
        print("  错误: 没有 Leader")
        cluster.stop()
        return

    print(f"  Leader: {leader.node_id}")

    # Watch 线程
    watch_key = "/watch/test"
    events_received = []

    def watch_worker():
        """Watch 工作线程"""
        # 直接使用服务端的 WatchManager（简化）
        from dlock.watch import WatchRequest

        request = WatchRequest(
            key=watch_key,
            start_revision=leader.kv_store.get_current_revision() + 1,
            prev_kv=True,
        )

        watch_id, iterator = leader.watch_manager.watch(request)
        print(f"\n  Watcher 启动, watch_id = {watch_id}")

        try:
            for resp in iterator:
                if resp.canceled:
                    print(f"  Watcher {watch_id} 已取消")
                    break
                for event in resp.events:
                    events_received.append(event)
                    prev = f" (prev: {event.prev_kv.value.decode()})" if event.prev_kv else ""
                    print(f"  收到事件: {event.type} {event.kv.key} = {event.kv.value.decode()}{prev}")
        except Exception as e:
            print(f"  Watcher 错误: {e}")

    print("\n2. 启动 Watcher 监听键变化...")
    watch_thread = threading.Thread(target=watch_worker, daemon=True)
    watch_thread.start()
    time.sleep(0.5)

    # 修改键，触发 Watch 事件
    print("\n3. 修改键，触发 Watch 事件...")

    print("  写入 key = value1")
    leader.kv_store.put(watch_key, b"value1")
    time.sleep(0.1)

    print("  修改 key = value2")
    leader.kv_store.put(watch_key, b"value2")
    time.sleep(0.1)

    print("  修改 key = value3")
    leader.kv_store.put(watch_key, b"value3")
    time.sleep(0.1)

    print("  删除 key")
    leader.kv_store.delete(watch_key)
    time.sleep(0.1)

    time.sleep(0.5)

    print(f"\n4. 共收到 {len(events_received)} 个事件")
    print("\n  原理说明：")
    print("  1. 每个 Watcher 有独立的事件队列，互不影响")
    print("  2. 事件按全局 revision 顺序发送，保证有序")
    print("  3. 客户端可以指定 start_revision 回放历史事件")
    print("  4. 客户端断开重连后，可以从上次收到的 revision + 1 继续")
    print("  5. 这样保证事件不丢，即使中间短暂断开")

    cluster.stop()
    print("\n  ✓ 示例 5 完成\n")


def main():
    """运行所有示例"""
    print("\n" + "=" * 60)
    print("分布式锁服务 - 完整示例演示")
    print("=" * 60)

    try:
        example_1_basic_cluster()
        example_2_distributed_lock()
        example_3_lease_auto_expire()
        example_4_raft_consistency()
        example_5_watch_notification()

        print("=" * 60)
        print("所有示例运行完成！")
        print("=" * 60)
    except KeyboardInterrupt:
        print("\n\n用户中断")
    except Exception as e:
        print(f"\n\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
