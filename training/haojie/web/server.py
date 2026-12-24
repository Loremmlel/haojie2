"""仅监听本机的 JSON 控制接口及单文件页面。"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
from urllib.parse import urlsplit, parse_qs

from ..runtime.config import TRAINING_VERSION
from ..runtime.presets import preset_catalog
from .controller import Controller
from .settings import defaults, schema

# 仅放行 Google Colab 内核端口代理（google.colab.kernel.proxyPort）生成的 HTTPS 来源：
# 覆盖 *-colab.googleusercontent.com / *-colab.usercontent.goog、
# *.colab.googleusercontent.com / *.colab.usercontent.goog / *.colab.dev / *.colab.google / *.colab.research.google.com。
COLAB_PROXY_ORIGIN = re.compile(
    r"^https://(?:"
    r"[a-z0-9-]+-colab\.(?:googleusercontent\.com|usercontent\.goog)"
    r"|[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:"
    r"colab\.googleusercontent\.com"
    r"|colab\.usercontent\.goog"
    r"|colab\.dev"
    r"|colab\.google"
    r"|colab\.research\.google\.com"
    r")"
    r")(?::\d+)?$"
)
MAX_CONTROL_BODY = 65536


def _normalize_https_origin(value):
    parts = urlsplit((value or "").strip())
    if parts.scheme.lower() != "https" or not parts.netloc:
        raise ValueError(f"额外允许的来源须为合法 HTTPS 地址：{value}")
    return f"https://{parts.netloc.lower()}"


def _is_trusted_proxy_origin(origin, *, colab_proxy, allowed_origins):
    if not origin:
        return False
    if origin in allowed_origins:
        return True
    return bool(colab_proxy and COLAB_PROXY_ORIGIN.fullmatch(origin))


def _allowed_control_origin(host, origin, port, *, colab_proxy, allowed_origins=()):
    host_norm = (host or "").strip().lower()
    origin_norm = origin.strip().lower() if isinstance(origin, str) else None
    local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if host_norm in local_hosts and origin_norm in (None, "http://" + host_norm):
        return True
    if not colab_proxy and not allowed_origins:
        return False
    if origin_norm is None:
        return bool(
            host_norm
            and _is_trusted_proxy_origin(
                f"https://{host_norm}",
                colab_proxy=colab_proxy,
                allowed_origins=allowed_origins,
            )
        )
    if not _is_trusted_proxy_origin(
        origin_norm, colab_proxy=colab_proxy, allowed_origins=allowed_origins
    ):
        return False
    # Origin 为浏览器受保护请求头且已通过严格 HTTPS 代理域名白名单，
    # 不再因反向代理内部改写 Host 头而误拒。
    return True


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def server(controller, port, *, colab_proxy=False, allowed_origins=()):
    trusted_origins = frozenset(_normalize_https_origin(item) for item in allowed_origins)
    frame_ancestors = (
        "frame-ancestors 'self' https://colab.research.google.com https://*.googleusercontent.com https://*.usercontent.goog https://*.colab.dev https://*.colab.google"
        if (colab_proxy or trusted_origins)
        else "frame-ancestors 'none'"
    )

    class Handler(BaseHTTPRequestHandler):
        # 启用 HTTP/1.1 以正确响应反向代理发出的 Expect: 100-continue，配合 Connection: close 避免连接复用竞态。
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *_):
            pass

        def _read_body(self, max_bytes=MAX_CONTROL_BODY):
            transfer = self.headers.get("Transfer-Encoding", "").lower()
            if "chunked" in transfer:
                chunks = bytearray()
                while True:
                    line = self.rfile.readline(128)
                    if not line:
                        raise ValueError("请求体意外中断")
                    try:
                        chunk_size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise ValueError("分块请求格式无效") from None
                    if chunk_size < 0 or len(chunks) + chunk_size > max_bytes:
                        raise ValueError("请求大小无效")
                    if chunk_size == 0:
                        while True:
                            trailer = self.rfile.readline(256)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) != chunk_size:
                        raise ValueError("请求体意外中断")
                    chunks.extend(chunk)
                    crlf = self.rfile.read(2)
                    if crlf != b"\r\n":
                        raise ValueError("分块请求格式无效")
                if not chunks:
                    raise ValueError("请求大小无效")
                return bytes(chunks)
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise ValueError("请求大小无效") from None
            if not 0 < size <= max_bytes:
                raise ValueError("请求大小无效")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("请求体意外中断")
            return body

        def _drain_small_body(self):
            # 在返回 403 前排空小体积请求体，避免提前关套接字触发 TCP RST 导致反向代理卡死超时。
            try:
                transfer = self.headers.get("Transfer-Encoding", "").lower()
                if "chunked" in transfer:
                    self._read_body(MAX_CONTROL_BODY)
                    return
                size = int(self.headers.get("Content-Length", 0))
                if 0 < size <= MAX_CONTROL_BODY:
                    self.rfile.read(size)
            except (ValueError, OSError):
                pass

        def reply(self, status, value, content_type="application/json; charset=utf-8"):
            data = (
                value
                if isinstance(value, bytes)
                else json.dumps(value, ensure_ascii=False, allow_nan=False).encode(
                    "utf-8"
                )
            )
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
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
                    catalog = (
                        controller.preset_catalog()
                        if hasattr(controller, "preset_catalog")
                        else preset_catalog()
                    )
                    self.reply(
                        200,
                        dict(
                            defaults=schema_defaults,
                            training_version=TRAINING_VERSION,
                            fields=schema(),
                            auto_adapt_hardware=bool(
                                getattr(controller, "auto_adapt_hardware", False)
                            ),
                            **catalog,
                        ),
                    )
                else:
                    self.reply(404, {"error": "页面不存在"})
            except (ValueError, OSError) as error:
                self.reply(400, {"error": str(error)})

        def do_POST(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            has_control_header = self.headers.get("X-Haojie-Control") == "1"
            if (
                not _allowed_control_origin(
                    host,
                    origin,
                    self.server.server_port,
                    colab_proxy=colab_proxy,
                    allowed_origins=trusted_origins,
                )
                or not has_control_header
            ):
                self._drain_small_body()
                detail = "控制请求须来自本机控制台"
                if colab_proxy or trusted_origins:
                    print(
                        f"[web-403] host={host!r} origin={origin!r} control_header={has_control_header}",
                        file=sys.stderr,
                        flush=True,
                    )
                    detail += (
                        f"（host={host or '-'}, origin={origin or '-'}, "
                        f"control={int(has_control_header)}）"
                    )
                self.reply(403, {"error": detail})
                return
            try:
                if (
                    self.path != "/api/control"
                    or self.headers.get_content_type() != "application/json"
                ):
                    self._drain_small_body()
                    raise ValueError("无效的控制请求")
                raw = self._read_body(MAX_CONTROL_BODY)
                data = json.loads(raw)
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
    allowed_origins=(),
    backup_root=None,
    backup_interval=30.0,
    default_overrides=None,
    auto_adapt_hardware=False,
):
    controller = Controller(
        root,
        default_overrides=default_overrides,
        backup_root=backup_root,
        backup_interval=backup_interval,
        auto_adapt_hardware=auto_adapt_hardware,
    )
    http = server(
        controller,
        port,
        colab_proxy=colab_proxy,
        allowed_origins=allowed_origins,
    )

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
