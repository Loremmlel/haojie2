"""仅监听本机的 JSON 控制接口及单文件页面。"""

from contextlib import closing
import errno
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import socket
import webbrowser
from urllib.parse import urlsplit, parse_qs

from ..runtime.config import TRAINING_VERSION
from .controller import Controller
from .settings import defaults, schema

SERVICE = "haojie.training"


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def server(controller, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value, content_type="application/json; charset=utf-8"):
            data = (
                value
                if isinstance(value, bytes)
                else json.dumps(value, ensure_ascii=False, allow_nan=False).encode(
                    "utf-8"
                )
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == "/":
                    self.reply(
                        200,
                        Path(__file__).with_name("index.html").read_bytes(),
                        "text/html; charset=utf-8",
                    )
                elif url.path == "/api/state":
                    since = int(parse_qs(url.query).get("since", [0])[0])
                    self.reply(200, controller.snapshot(since))
                elif url.path == "/api/schema":
                    self.reply(
                        200,
                        dict(
                            service=SERVICE,
                            root=str(controller.root),
                            defaults=defaults(),
                            training_version=TRAINING_VERSION,
                            fields=schema(),
                        ),
                    )
                else:
                    self.reply(404, {"error": "页面不存在"})
            except (ValueError, OSError) as error:
                self.reply(400, {"error": str(error)})

        def do_POST(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            allowed = {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }
            if (
                host not in allowed
                or origin not in (None, "http://" + host)
                or self.headers.get("X-Haojie-Control") != "1"
            ):
                self.reply(403, {"error": "控制请求须来自本机控制台"})
                return
            try:
                if (
                    self.path != "/api/control"
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError("无效的控制请求")
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536:
                    raise ValueError("请求大小无效")
                data = json.loads(self.rfile.read(size))
                result = controller.control(**data)
                self.reply(200, result)
            except (ValueError, TypeError, KeyError, OSError) as error:
                self.reply(400, {"error": str(error)})

    return LocalServer(("127.0.0.1", port), Handler)


def _open_existing(port, root):
    # 只查询本机接口，不跟随重定向，也不向正在运行的控制台发送任何控制命令。
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=2)) as connection:
            connection.request("GET", "/api/schema")
            response = connection.getresponse()
            schema_info = json.loads(response.read(1 << 20)) if response.status == 200 else None
    except (OSError, HTTPException, ValueError):
        schema_info = None
    if not isinstance(schema_info, dict) or "training_version" not in schema_info:
        raise SystemExit(f"本机端口 {port} 已占用，未能确认是浩劫训练台。")
    version = schema_info["training_version"]
    if version != TRAINING_VERSION or schema_info.get("service") != SERVICE:
        raise SystemExit(
            f"端口 {port} 的服务报告 {version}，与本机 {TRAINING_VERSION} 训练台的版本或接口不匹配。"
            "如为旧训练台，请在原窗口保存停止训练并退出旧服务，再启动新版。"
        )
    folder = schema_info.get("root")
    if not isinstance(folder, str) or os.path.normcase(folder) != os.path.normcase(str(root)):
        raise SystemExit(f"本机端口 {port} 对应其他训练目录，请为当前目录选择不同端口。")
    webbrowser.open(f"http://127.0.0.1:{port}")


def serve(root, port, *, open_browser=False):
    def interrupt(*_):
        raise KeyboardInterrupt

    with closing(Controller(root)) as controller:
        try:
            http = server(controller, port)
        except OSError as error:
            # Windows 独占监听被占用时可能返回 WSAEACCES。
            if not open_browser or not port or (
                error.errno != errno.EADDRINUSE and getattr(error, "winerror", None) not in (10013, 10048)
            ):
                raise
            return _open_existing(port, controller.root)
        with http:
            signal.signal(signal.SIGTERM, interrupt)
            url = f"http://127.0.0.1:{http.server_port}"
            print(f"浩劫训练台：{url}  ·  {controller.root}", flush=True)
            if open_browser:
                webbrowser.open(url)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass
