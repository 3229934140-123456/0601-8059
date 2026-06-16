"""Raft 一致性协议核心模块

实现 Raft 算法的核心机制：
- 领导者选举 (Leader Election)
- 日志复制 (Log Replication)
- 安全性 (Safety)
- 状态机应用 (State Machine Application)

Raft 保证在任何时刻最多只有一个合法 Leader，
所有写操作必须经过 Leader 并复制到多数节点后才提交。
"""

from __future__ import annotations

import threading
import time
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from collections import deque


class NodeState(str, Enum):
    """Raft 节点状态"""
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass
class LogEntry:
    """Raft 日志条目"""
    term: int
    index: int
    command: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)


@dataclass
class VoteRequest:
    """请求投票 RPC"""
    term: int
    candidate_id: str
    last_log_index: int
    last_log_term: int


@dataclass
class VoteResponse:
    """投票响应"""
    term: int
    vote_granted: bool


@dataclass
class AppendEntriesRequest:
    """附加日志 RPC（也用作心跳）"""
    term: int
    leader_id: str
    prev_log_index: int
    prev_log_term: int
    entries: List[LogEntry]
    leader_commit: int


@dataclass
class AppendEntriesResponse:
    """附加日志响应"""
    term: int
    success: bool
    match_index: int


class RaftNode:
    """Raft 节点实现

    核心保证：
    1. 选举安全：一个任期最多一个 Leader
    2. Leader 只追加：Leader 只追加日志，不覆盖或删除
    3. 日志匹配：相同索引和任期的日志条目内容相同
    4. Leader 完整性：已提交的条目在所有未来 Leader 中存在
    5. 状态机安全：节点按相同顺序应用相同日志条目
    """

    def __init__(
        self,
        node_id: str,
        peers: List[str],
        state_machine_apply: Callable[[Dict[str, Any]], Any],
        election_timeout_min: float = 150e-3,
        election_timeout_max: float = 300e-3,
        heartbeat_interval: float = 50e-3,
    ):
        self.node_id = node_id
        self.peers = [p for p in peers if p != node_id]
        self.state_machine_apply = state_machine_apply

        # 超时配置
        self.election_timeout_min = election_timeout_min
        self.election_timeout_max = election_timeout_max
        self.heartbeat_interval = heartbeat_interval

        # 持久化状态
        self.current_term = 0
        self.voted_for: Optional[str] = None
        self.log: List[LogEntry] = [LogEntry(term=0, index=0, command={})]  # 哨兵条目

        # 易失状态
        self.commit_index = 0
        self.last_applied = 0

        # Leader 状态（选举后重置）
        self.next_index: Dict[str, int] = {}
        self.match_index: Dict[str, int] = {}

        # 运行时状态
        self.state = NodeState.FOLLOWER
        self.leader_id: Optional[str] = None
        self.election_timer: Optional[float] = None
        self.votes_received: Set[str] = set()

        # 网络层（外部设置）
        self.send_rpc: Optional[Callable[[str, str, Any], Any]] = None

        # 锁
        self.lock = threading.RLock()
        self.running = False

        # 待提交的客户端请求
        self.pending_requests: Dict[int, "threading.Event"] = {}
        self.apply_results: Dict[int, Any] = {}

        # 重置选举定时器
        self._reset_election_timer()

    def start(self):
        """启动节点"""
        self.running = True
        threading.Thread(target=self._run_election_timer, daemon=True).start()
        if self.state == NodeState.LEADER:
            threading.Thread(target=self._run_heartbeat, daemon=True).start()

    def stop(self):
        """停止节点"""
        self.running = False

    def _reset_election_timer(self):
        """重置选举定时器为随机超时值"""
        timeout = random.uniform(self.election_timeout_min, self.election_timeout_max)
        self.election_timer = time.time() + timeout

    def _run_election_timer(self):
        """选举定时器循环"""
        while self.running:
            time.sleep(10e-3)
            with self.lock:
                if self.state != NodeState.LEADER and time.time() > self.election_timer:
                    self._start_election()

    def _start_election(self):
        """开始新一轮选举"""
        self.current_term += 1
        self.state = NodeState.CANDIDATE
        self.voted_for = self.node_id
        self.votes_received = {self.node_id}
        self._reset_election_timer()

        last_log = self.log[-1]
        request = VoteRequest(
            term=self.current_term,
            candidate_id=self.node_id,
            last_log_index=last_log.index,
            last_log_term=last_log.term,
        )

        # 并行请求投票
        for peer in self.peers:
            threading.Thread(
                target=self._request_vote,
                args=(peer, request),
                daemon=True,
            ).start()

    def _request_vote(self, peer: str, request: VoteRequest):
        """向单个节点请求投票"""
        try:
            if self.send_rpc is None:
                return
            response = self.send_rpc(peer, "RequestVote", request)
            self._handle_vote_response(response)
        except Exception:
            pass

    def handle_request_vote(self, request: VoteRequest) -> VoteResponse:
        """处理投票请求"""
        with self.lock:
            if request.term < self.current_term:
                return VoteResponse(term=self.current_term, vote_granted=False)

            if request.term > self.current_term:
                self.current_term = request.term
                self.voted_for = None
                self.state = NodeState.FOLLOWER

            last_log = self.log[-1]
            log_ok = (
                request.last_log_term > last_log.term
                or (request.last_log_term == last_log.term and request.last_log_index >= last_log.index)
            )

            if (self.voted_for is None or self.voted_for == request.candidate_id) and log_ok:
                self.voted_for = request.candidate_id
                self._reset_election_timer()
                return VoteResponse(term=self.current_term, vote_granted=True)

            return VoteResponse(term=self.current_term, vote_granted=False)

    def _handle_vote_response(self, response: VoteResponse):
        """处理投票响应"""
        with self.lock:
            if self.state != NodeState.CANDIDATE:
                return

            if response.term > self.current_term:
                self.current_term = response.term
                self.voted_for = None
                self.state = NodeState.FOLLOWER
                self._reset_election_timer()
                return

            if response.term != self.current_term or not response.vote_granted:
                return

            self.votes_received.add(response.term)  # 标记已投票

            # 获得多数票，成为 Leader
            if len(self.votes_received) > (len(self.peers) + 1) // 2:
                self._become_leader()

    def _become_leader(self):
        """成为 Leader"""
        self.state = NodeState.LEADER
        self.leader_id = self.node_id

        last_log_index = self.log[-1].index
        for peer in self.peers:
            self.next_index[peer] = last_log_index + 1
            self.match_index[peer] = 0

        threading.Thread(target=self._run_heartbeat, daemon=True).start()

    def _run_heartbeat(self):
        """Leader 心跳循环"""
        while self.running and self.state == NodeState.LEADER:
            self._send_heartbeats()
            time.sleep(self.heartbeat_interval)

    def _send_heartbeats(self):
        """向所有 Follower 发送心跳（空 AppendEntries）"""
        with self.lock:
            term = self.current_term

        for peer in self.peers:
            threading.Thread(
                target=self._replicate_log_to,
                args=(peer,),
                daemon=True,
            ).start()

    def handle_append_entries(self, request: AppendEntriesRequest) -> AppendEntriesResponse:
        """处理 AppendEntries 请求"""
        with self.lock:
            if request.term < self.current_term:
                return AppendEntriesResponse(
                    term=self.current_term,
                    success=False,
                    match_index=0,
                )

            if request.term > self.current_term:
                self.current_term = request.term
                self.voted_for = None

            self.state = NodeState.FOLLOWER
            self.leader_id = request.leader_id
            self._reset_election_timer()

            # 检查前一个日志条目是否匹配
            if request.prev_log_index > 0:
                if request.prev_log_index >= len(self.log):
                    return AppendEntriesResponse(
                        term=self.current_term,
                        success=False,
                        match_index=0,
                    )
                if self.log[request.prev_log_index].term != request.prev_log_term:
                    return AppendEntriesResponse(
                        term=self.current_term,
                        success=False,
                        match_index=request.prev_log_index - 1,
                    )

            # 追加日志条目（去重）
            for entry in request.entries:
                if entry.index < len(self.log):
                    if self.log[entry.index].term != entry.term:
                        self.log = self.log[: entry.index]
                        self.log.append(entry)
                else:
                    self.log.append(entry)

            # 更新 commit_index
            if request.leader_commit > self.commit_index:
                self.commit_index = min(request.leader_commit, self.log[-1].index)
                self._apply_committed()

            last_index = self.log[-1].index if self.log else 0
            return AppendEntriesResponse(
                term=self.current_term,
                success=True,
                match_index=last_index,
            )

    def _replicate_log_to(self, peer: str):
        """向指定节点复制日志"""
        with self.lock:
            if self.state != NodeState.LEADER:
                return

            next_idx = self.next_index.get(peer, 1)
            prev_log_index = next_idx - 1
            prev_log_term = self.log[prev_log_index].term if prev_log_index >= 0 else 0

            entries = [e for e in self.log if e.index >= next_idx]
            request = AppendEntriesRequest(
                term=self.current_term,
                leader_id=self.node_id,
                prev_log_index=prev_log_index,
                prev_log_term=prev_log_term,
                entries=entries,
                leader_commit=self.commit_index,
            )

        try:
            if self.send_rpc is None:
                return
            response = self.send_rpc(peer, "AppendEntries", request)
            self._handle_append_response(peer, response)
        except Exception:
            pass

    def _handle_append_response(self, peer: str, response: AppendEntriesResponse):
        """处理 AppendEntries 响应"""
        with self.lock:
            if self.state != NodeState.LEADER:
                return

            if response.term > self.current_term:
                self.current_term = response.term
                self.voted_for = None
                self.state = NodeState.FOLLOWER
                self._reset_election_timer()
                return

            if response.term != self.current_term:
                return

            if response.success:
                self.match_index[peer] = response.match_index
                self.next_index[peer] = response.match_index + 1
                self._update_commit_index()
            else:
                self.next_index[peer] = max(1, self.next_index.get(peer, 1) - 1)
                threading.Thread(
                    target=self._replicate_log_to,
                    args=(peer,),
                    daemon=True,
                ).start()

    def _update_commit_index(self):
        """更新 commit_index：找到多数节点已复制的最高日志索引"""
        if self.state != NodeState.LEADER:
            return

        for n in range(self.log[-1].index, self.commit_index, -1):
            if n >= len(self.log):
                continue
            if self.log[n].term != self.current_term:
                continue

            count = 1  # Leader 自己
            for peer in self.peers:
                if self.match_index.get(peer, 0) >= n:
                    count += 1

            if count > (len(self.peers) + 1) // 2:
                self.commit_index = n
                self._apply_committed()
                break

    def _apply_committed(self):
        """应用已提交的日志到状态机"""
        while self.last_applied < self.commit_index:
            self.last_applied += 1
            entry = self.log[self.last_applied]
            try:
                result = self.state_machine_apply(entry.command)
                if self.last_applied in self.pending_requests:
                    self.apply_results[self.last_applied] = result
                    self.pending_requests[self.last_applied].set()
            except Exception as e:
                if self.last_applied in self.pending_requests:
                    self.apply_results[self.last_applied] = e
                    self.pending_requests[self.last_applied].set()

    def submit_command(self, command: Dict[str, Any], timeout: float = 5.0) -> Any:
        """提交命令到 Raft（仅 Leader 可接受）

        这是 Raft 强一致性保证的关键入口：
        - 命令首先追加到 Leader 本地日志
        - 然后复制到多数节点
        - 最后应用到状态机并返回结果
        """
        with self.lock:
            if self.state != NodeState.LEADER:
                raise RuntimeError(f"Not leader, current leader: {self.leader_id}")

            new_index = len(self.log)
            new_entry = LogEntry(
                term=self.current_term,
                index=new_index,
                command=command,
            )
            self.log.append(new_entry)
            self.match_index[self.node_id] = new_index

            event = threading.Event()
            self.pending_requests[new_index] = event

        # 立即触发日志复制
        for peer in self.peers:
            threading.Thread(
                target=self._replicate_log_to,
                args=(peer,),
                daemon=True,
            ).start()

        # 等待提交
        if not event.wait(timeout=timeout):
            with self.lock:
                self.pending_requests.pop(new_index, None)
                self.apply_results.pop(new_index, None)
            raise TimeoutError("Command timed out waiting for commit")

        with self.lock:
            result = self.apply_results.pop(new_index, None)
            self.pending_requests.pop(new_index, None)

        if isinstance(result, Exception):
            raise result
        return result

    def get_leader(self) -> Optional[str]:
        """获取当前 Leader ID"""
        with self.lock:
            return self.leader_id

    def get_state(self) -> NodeState:
        """获取当前节点状态"""
        with self.lock:
            return self.state

    def get_term(self) -> int:
        """获取当前任期"""
        with self.lock:
            return self.current_term
