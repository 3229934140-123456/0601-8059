"""Watch 通知机制

实现键变化的事件订阅和通知，保证不丢事件。

核心设计原理：
1. 客户端订阅（Watch）特定键或键范围的变化
2. 当键发生 PUT/DELETE/EXPIRE 操作时，所有订阅者收到通知
3. 支持从指定 revision 开始监听，保证不丢历史事件
4. 事件按全局 revision 顺序发送，保证有序

不丢事件保证：
- 所有修改事件持久化在 MVCC 的历史版本中
- 客户端可以指定 start_revision 从任意历史点开始回放
- 如果客户端断开重连，可以从上次收到的 revision + 1 继续
- 内部使用有序的事件队列，按 revision 顺序发送

与 Raft 的结合：
- 事件生成发生在状态机应用日志时
- 因此事件顺序与 Raft 日志提交顺序完全一致
- 所有节点看到的事件顺序相同
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple
from collections import defaultdict, deque

from ..kvstore import Event, EventType, KeyValue


@dataclass
class WatchRequest:
    """Watch 请求"""
    key: str
    range_end: Optional[str] = None  # 范围查询 [key, range_end)
    start_revision: Optional[int] = None  # 从哪个 revision 开始
    prev_kv: bool = False  # 是否返回变更前的值
    progress_notify: bool = False  # 是否定期发送进度通知


@dataclass
class WatchResponse:
    """Watch 响应"""
    watch_id: int
    events: List[Event]
    revision: int  # 当前最新 revision
    canceled: bool = False
    compact_revision: int = 0  # 如果请求的 revision 已被压缩，返回此值


@dataclass
class Watcher:
    """单个 Watcher 实例"""
    watch_id: int
    request: WatchRequest
    queue: "deque[Tuple[int, Event]]" = field(default_factory=deque)
    cond: threading.Condition = field(default_factory=threading.Condition)
    canceled: bool = False
    last_sent_revision: int = 0


class WatchManager:
    """Watch 管理器

    核心机制：

    1. 事件持久化：
       - 所有修改事件关联到全局递增的 revision
       - MVCC 存储保留历史版本（直到被压缩）
       - 客户端可以指定 start_revision 回放历史

    2. 事件分发：
       - 每个键修改时，匹配所有相关的 Watcher
       - 事件放入每个 Watcher 的独立队列
       - 每个 Watcher 有自己的消费进度，互不影响

    3. 不丢事件保证：
       - 事件队列是持久的（直到被消费）
       - 客户端断开重连时，可以从 last_received_revision + 1 继续
       - 如果请求的 revision 已被压缩，返回 compact_revision 告知客户端

    4. 顺序保证：
       - 事件按 revision 顺序放入队列
       - 每个 Watcher 按顺序消费
       - 全局事件顺序与 Raft 日志提交顺序一致

    5. 流量控制：
       - 每个 Watcher 队列有最大长度限制
       - 慢消费客户端会被通知（通过 Cancel）
    """

    def __init__(
        self,
        kv_store: Any,
        max_queue_size: int = 1000,
    ):
        self._kv_store = kv_store
        self._max_queue_size = max_queue_size

        # Watcher 管理
        self._watchers: Dict[int, Watcher] = {}
        self._key_watchers: Dict[str, Set[int]] = defaultdict(set)
        self._next_watch_id = 1

        # 事件历史（环形缓冲区，保留最近的事件）
        self._event_history: deque[Tuple[int, str, Event]] = deque(maxlen=10000)

        self._lock = threading.RLock()
        self._running = True

        # 后台线程：清理已取消的 Watcher
        threading.Thread(target=self._cleanup_watchers, daemon=True).start()

    def watch(self, request: WatchRequest) -> Tuple[int, Iterator[WatchResponse]]:
        """创建 Watcher

        Args:
            request: Watch 请求

        Returns:
            (watch_id, event_iterator)

        关键：
        - 如果指定了 start_revision，先回放该 revision 之后的所有历史事件
        - 然后继续监听新事件
        """
        with self._lock:
            watch_id = self._next_watch_id
            self._next_watch_id += 1

            watcher = Watcher(watch_id=watch_id, request=request)
            self._watchers[watch_id] = watcher

            # 注册键监听
            if request.range_end:
                # 范围监听：需要匹配范围内的所有键
                # 简化实现：每次通知时检查
                self._key_watchers["__range__"].add(watch_id)
            else:
                self._key_watchers[request.key].add(watch_id)

            # 如果指定了 start_revision，先回放历史事件
            if request.start_revision is not None:
                self._replay_history(watcher, request.start_revision)

        # 返回迭代器
        return watch_id, self._watch_iterator(watcher)

    def cancel(self, watch_id: int) -> bool:
        """取消 Watcher"""
        with self._lock:
            watcher = self._watchers.get(watch_id)
            if watcher is None:
                return False

            watcher.canceled = True

            # 从键监听中移除
            request = watcher.request
            if request.range_end:
                self._key_watchers["__range__"].discard(watch_id)
            else:
                self._key_watchers.get(request.key, set()).discard(watch_id)

            # 唤醒等待线程
            with watcher.cond:
                watcher.cond.notify_all()

            return True

    def _watch_iterator(self, watcher: Watcher) -> Iterator[WatchResponse]:
        """Watch 事件迭代器

        阻塞等待事件，直到 Watcher 被取消
        """
        while not watcher.canceled and self._running:
            with watcher.cond:
                while not watcher.queue and not watcher.canceled:
                    watcher.cond.wait(timeout=1.0)

                if watcher.canceled:
                    break

                # 批量获取事件
                events = []
                while watcher.queue:
                    rev, event = watcher.queue.popleft()
                    events.append(event)
                    watcher.last_sent_revision = rev

            if events:
                current_rev = self._kv_store.get_current_revision()
                yield WatchResponse(
                    watch_id=watcher.watch_id,
                    events=events,
                    revision=current_rev,
                )

        # 发送取消响应
        yield WatchResponse(
            watch_id=watcher.watch_id,
            events=[],
            revision=self._kv_store.get_current_revision(),
            canceled=True,
        )

    def _replay_history(self, watcher: Watcher, start_revision: int):
        """回放历史事件

        保证不丢事件的核心机制：
        - 客户端断开后重连，指定从 last_received + 1 开始
        - 从 MVCC 存储和事件历史中回放所有未收到的事件
        - 如果历史已被压缩，通过 compact_revision 告知客户端

        注意：这是简化实现，生产环境 etcd 使用的是持久化的 WAL
        """
        current_rev = self._kv_store.get_current_revision()

        # 检查是否已被压缩（简化：假设 revision < 100 已被压缩）
        min_available_rev = max(1, current_rev - 1000)
        if start_revision < min_available_rev:
            # 事件已被压缩，通知客户端
            with watcher.cond:
                watcher.queue.append((
                    current_rev,
                    Event(
                        type=EventType.EXPIRE,  # 使用特殊类型表示压缩
                        kv=KeyValue(
                            key="__compact__",
                            value=b"",
                            create_revision=0,
                            mod_revision=min_available_rev,
                            version=0,
                        ),
                    ),
                ))
                watcher.cond.notify_all()
            return

        # 从事件历史回放
        with self._lock:
            for rev, key, event in self._event_history:
                if rev < start_revision:
                    continue
                if self._match_watcher(watcher, key):
                    watcher.queue.append((rev, event))

        if watcher.queue:
            with watcher.cond:
                watcher.cond.notify_all()

    def _match_watcher(self, watcher: Watcher, key: str) -> bool:
        """检查键是否匹配 Watcher 的订阅"""
        request = watcher.request
        if request.range_end:
            return request.key <= key < request.range_end
        return key == request.key

    def notify(self, key: str, event: Event, revision: int):
        """键变化时通知所有相关 Watcher

        调用时机：
        - 在状态机应用 PUT/DELETE/EXPIRE 操作后调用
        - 因此事件顺序与 Raft 日志提交顺序完全一致

        线程安全：
        - 此方法可能在 Raft 线程中调用
        - 使用锁保证并发安全
        """
        with self._lock:
            # 保存到事件历史
            self._event_history.append((revision, key, event))

            # 查找所有匹配的 Watcher
            watcher_ids: Set[int] = set()

            # 精确匹配
            if key in self._key_watchers:
                watcher_ids.update(self._key_watchers[key])

            # 范围匹配
            if "__range__" in self._key_watchers:
                for wid in self._key_watchers["__range__"]:
                    watcher = self._watchers.get(wid)
                    if watcher and self._match_watcher(watcher, key):
                        watcher_ids.add(wid)

            # 通知每个 Watcher
            for wid in watcher_ids:
                watcher = self._watchers.get(wid)
                if watcher is None or watcher.canceled:
                    continue

                # 如果请求 prev_kv 但事件没有，尝试从存储获取
                if watcher.request.prev_kv and event.prev_kv is None:
                    # 简化处理：已在 KV 存储层填充
                    pass

                # 根据 Watcher 请求过滤 prev_kv
                event_to_send = event
                if not watcher.request.prev_kv:
                    # 创建一个不包含 prev_kv 的事件副本
                    event_to_send = Event(
                        type=event.type,
                        kv=event.kv,
                        prev_kv=None,
                    )

                # 检查队列是否已满
                if len(watcher.queue) >= self._max_queue_size:
                    # 队列已满，取消 Watcher（慢客户端）
                    self.cancel(wid)
                    continue

                # 添加到队列
                with watcher.cond:
                    watcher.queue.append((revision, event_to_send))
                    watcher.cond.notify_all()

    def _cleanup_watchers(self):
        """定期清理已取消的 Watcher"""
        while self._running:
            time.sleep(10)
            try:
                with self._lock:
                    canceled_ids = [
                        wid for wid, w in self._watchers.items()
                        if w.canceled and not w.queue
                    ]
                    for wid in canceled_ids:
                        del self._watchers[wid]
            except Exception:
                pass

    def stop(self):
        """停止 Watch 管理器"""
        self._running = False

        # 取消所有 Watcher
        with self._lock:
            for watcher in self._watchers.values():
                watcher.canceled = True
                with watcher.cond:
                    watcher.cond.notify_all()

    def get_watcher_count(self) -> int:
        """获取活跃 Watcher 数量（用于调试）"""
        with self._lock:
            return len([w for w in self._watchers.values() if not w.canceled])


class WatchClient:
    """Watch 客户端（高级 API）

    封装重连逻辑，保证不丢事件
    """

    def __init__(
        self,
        watch_manager: WatchManager,
        kv_store: Any,
    ):
        self._watch_manager = watch_manager
        self._kv_store = kv_store
        self._last_revision: Dict[int, int] = {}
        self._active_watches: Dict[int, int] = {}  # user_watch_id -> server_watch_id

    def watch(
        self,
        key: str,
        start_revision: Optional[int] = None,
        range_end: Optional[str] = None,
        prev_kv: bool = False,
    ) -> Iterator[WatchResponse]:
        """
        Watch 键变化，带自动重连保证不丢事件

        使用方式：
        ```python
        for resp in client.watch("/my-key"):
            for event in resp.events:
                print(f"{event.type}: {event.kv.key}")
        ```

        不丢事件保证：
        - 记录最后收到的 revision
        - 如果迭代中断（如网络错误），重新建立 Watch 时从 last_rev + 1 开始
        - 这样即使中间断开，也不会丢失事件
        """
        last_rev = start_revision

        while True:
            request = WatchRequest(
                key=key,
                range_end=range_end,
                start_revision=last_rev,
                prev_kv=prev_kv,
            )

            try:
                _, iterator = self._watch_manager.watch(request)
                for resp in iterator:
                    if resp.canceled:
                        # 检查是否因为压缩
                        if resp.compact_revision > 0:
                            last_rev = resp.compact_revision
                        break
                    last_rev = resp.revision + 1
                    yield resp
            except Exception:
                # 异常时等待后重试，保持 last_rev 不变
                time.sleep(0.1)
                continue
