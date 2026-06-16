"""RPC 网络层

实现节点间的通信，包括：
1. Raft 内部 RPC（RequestVote、AppendEntries）
2. 客户端 API RPC（KV、Lease、Lock、Watch）

使用 HTTP + JSON 作为传输协议，简单易调试。
生产环境建议使用 gRPC 或其他高性能 RPC 框架。
"""

from __future__ import annotations

import json
import pickle
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse, parse_qs


class RPCHandler(BaseHTTPRequestHandler):
    """RPC 请求处理器"""

    def do_POST(self):
        """处理 POST 请求"""
        try:
            # 读取请求体
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            request = pickle.loads(body)

            # 分发处理
            method = request.get("method")
            params = request.get("params", {})

            handler = self.server.rpc_handlers.get(method)
            if handler is None:
                response = {"error": f"Unknown method: {method}"}
            else:
                try:
                    result = handler(**params)
                    response = {"result": result}
                except Exception as e:
                    response = {"error": str(e)}

            # 发送响应
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            body = pickle.dumps(response)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        except Exception as e:
            self.send_response(500)
            self.send_header("Content-Type", "text/plain")
            body = str(e).encode("utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format, *args):
        """禁用默认日志"""
        pass


class RPCServer:
    """RPC 服务器"""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.rpc_handlers: Dict[str, Callable] = {}
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def register(self, method: str, handler: Callable):
        """注册 RPC 方法"""
        self.rpc_handlers[method] = handler

    def start(self):
        """启动服务器"""
        server = HTTPServer((self.host, self.port), RPCHandler)
        server.rpc_handlers = self.rpc_handlers
        self._server = server

        self._thread = threading.Thread(
            target=server.serve_forever,
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        """停止服务器"""
        if self._server:
            self._server.shutdown()
        if self._thread:
            self._thread.join(timeout=2)


class RPCClient:
    """RPC 客户端"""

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    def call(self, address: str, method: str, **params) -> Any:
        """调用远程 RPC 方法"""
        import urllib.request

        url = f"http://{address}/rpc"
        request_data = pickle.dumps({
            "method": method,
            "params": params,
        })

        req = urllib.request.Request(
            url,
            data=request_data,
            method="POST",
        )
        req.add_header("Content-Type", "application/octet-stream")

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read()
            response = pickle.loads(body)

        if "error" in response:
            raise Exception(response["error"])
        return response["result"]


class Network:
    """网络层：管理节点间通信

    封装 RPC 客户端，提供节点间通信的统一接口
    """

    def __init__(self, node_addresses: Dict[str, str]):
        """
        Args:
            node_addresses: {node_id: "host:port"}
        """
        self._node_addresses = node_addresses
        self._rpc_client = RPCClient()
        self._lock = threading.RLock()

    def update_address(self, node_id: str, address: str):
        """更新节点地址"""
        with self._lock:
            self._node_addresses[node_id] = address

    def send_rpc(self, node_id: str, method: str, request: Any) -> Any:
        """向指定节点发送 RPC

        Args:
            node_id: 目标节点 ID
            method: RPC 方法名
            request: 请求对象

        Returns:
            响应对象

        Raises:
            Exception: 通信失败或远程错误
        """
        with self._lock:
            address = self._node_addresses.get(node_id)

        if address is None:
            raise Exception(f"Unknown node: {node_id}")

        return self._rpc_client.call(address, method, request=request)

    def get_address(self, node_id: str) -> Optional[str]:
        """获取节点地址"""
        with self._lock:
            return self._node_addresses.get(node_id)

    def get_all_addresses(self) -> Dict[str, str]:
        """获取所有节点地址"""
        with self._lock:
            return dict(self._node_addresses)
