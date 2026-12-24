"""仅监听本机的 JSON 控制接口及单文件页面。"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import socket
from urllib.parse import urlsplit, parse_qs

from ..runtime.config import TRAINING_VERSION
from .controller import Controller
from .settings import defaults, schema

# 仅放行 Google Colab 内核端口代理（google.colab.kernel.proxyPort）生成的 HTTPS 来源。
COLAB_PROXY_ORIGIN = re.compile(
    r"^https://[a-z0-9-]+(?:\.[a-z0-9-]+)*\.colab\.googleusercontent\.com(?::\d+)?$"
)


def _allowed_control_origin(host, origin, port, *, colab_proxy):
    local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if host in local_hosts and origin in (None, "http://" + host):
        return True
    if colab_proxy and origin and COLAB_PROXY_ORIGIN.fullmatch(origin):
        proxy_host = urlsplit(origin).netloc
        return host in local_hosts or host == proxy_host
    return False


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def server(controller, port, *, colab_proxy=False):
    frame_ancestors = (
        "frame-ancestors 'self' https://colab.research.google.com https://*.googleusercontent.com"
        if colab_proxy
        else "frame-ancestors 'none'"
    )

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
                f"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; {frame_ancestors}",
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
                    schema_defaults = (
                        controller.default_config()
                        if hasattr(controller, "default_config")
                        else defaults()
                    )
                    self.reply(
                        200,
                        dict(
                            defaults=schema_defaults,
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
            if (
                not _allowed_control_origin(
                    host, origin, self.server.server_port, colab_proxy=colab_proxy
                )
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


def serve(
    root,
    port,
    *,
    colab_proxy=False,
    backup_root=None,
    backup_interval=30.0,
    default_overrides=None,
):
    controller = Controller(
        root,
        default_overrides=default_overrides,
        backup_root=backup_root,
        backup_interval=backup_interval,
    )
    http = server(controller, port, colab_proxy=colab_proxy)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    suffix = "  ·  Colab代理已启用" if colab_proxy else ""
    if controller.backup_root is not None:
        suffix += f"  ·  异步备份 {controller.backup_root}"
    print(
        f"浩劫训练台：http://127.0.0.1:{http.server_port}  ·  {controller.root}{suffix}",
        flush=True,
    )
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()
        controller.close()
