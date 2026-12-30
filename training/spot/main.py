"""单次核对 Cloud TPU 与训练意图。定时调用方不持有训练数据或 TPU 凭据。"""

import argparse
from dataclasses import dataclass
from decimal import Decimal
import json
import logging
import os
from pathlib import Path
import re
import shlex
import time
from uuid import uuid4


# Cloud Billing 的单芯片 v6e Spot SKU。按公开价排序，同价时优先存档所在区域。
ZONES = {
    "us-south1-ai1b": "6A77-B7ED-18AD",
    "us-central1-b": "9A7C-D787-1EFD",
    "us-east1-d": "9A7C-D787-1EFD",
    "us-east5-a": "7270-1ACC-32F4",
    "us-east5-b": "7270-1ACC-32F4",
}
# v5e public North American zones. Pricing SKU coverage verified against Billing API.
V5_ZONES = {
    "us-central1-a": "A9FF-6143-F24B",
    "us-west1-c": "A9FF-6143-F24B",
    "us-south1-a": "8382-A5B0-C94F",
    "us-west4-a": "462B-8A80-23FF",
}
TPU_API = "https://tpu.googleapis.com/v2/"
PRICE_API = "https://cloudbilling.googleapis.com/v2beta/skus/"


@dataclass(frozen=True)
class Settings:
    project: str
    bucket: str
    account: str
    node: str = "haojie-tpu"
    run: str = "haojie-28m-colab"
    environment: str = "archive/v5e-20261227.tar.zst"
    release: str = "archive/colab-tpu-v6e-20261228-pipeline.tar.gz"
    v5e_ceiling: Decimal = Decimal("0")

    @classmethod
    def from_env(cls):
        project = os.environ["HAOJIE_PROJECT"]
        return cls(
            project,
            os.environ.get("HAOJIE_BUCKET", project + "-haojie"),
            os.environ.get("HAOJIE_TPU_ACCOUNT", f"haojie-tpu@{project}.iam.gserviceaccount.com"),
            os.environ.get("HAOJIE_NODE", cls.node),
            os.environ.get("HAOJIE_RUN", cls.run),
            os.environ.get("HAOJIE_ENVIRONMENT", cls.environment),
            os.environ.get("HAOJIE_RELEASE", cls.release),
            Decimal(os.environ.get("HAOJIE_V5E_CEILING", "0")),
        )

    def __post_init__(self):
        if not self.v5e_ceiling.is_finite() or self.v5e_ceiling < 0:
            raise ValueError("invalid v5e ceiling")
        for value in (self.project, self.node, self.bucket, self.run):
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
                raise ValueError("项目、节点、桶或训练名无效")
        for key in (self.environment, self.release):
            if not re.fullmatch(r"archive/[A-Za-z0-9][A-Za-z0-9_.-]*", key):
                raise ValueError("环境和训练包必须是同一桶内 archive 下的版本化对象")
        if not re.fullmatch(
            r"[a-z][a-z0-9-]+@" + re.escape(self.project) + r"\.iam\.gserviceaccount\.com", self.account
        ):
            raise ValueError("请使用本项目的专用 TPU 服务账号")

    @property
    def key(self):
        return f"control/{self.project}/{self.node}.json"


def hourly_price(data):
    """未知计价单位、多阶价格与缺失价格都不当作零价。"""
    prices = data["skuPrices"]
    if len(prices) != 1 or data["currencyCode"] != "USD":
        raise ValueError("需要单一的美元公开价")
    rate = prices[0]["rate"]
    unit = rate["unitInfo"]
    if unit["unit"] != "h" or Decimal(unit["unitQuantity"]["value"]) != 1:
        raise ValueError("SKU 计价单位不是一小时")
    (tier,) = rate["tiers"]
    price = tier["listPrice"]
    cost = Decimal(price.get("units", 0)) + Decimal(price.get("nanos", 0)) / 10**9
    if (
        price["currencyCode"] != "USD"
        or Decimal(tier["startAmount"]["value"]) != 0
        or not cost.is_finite()
        or cost <= 0
    ):
        raise ValueError("SKU 公开价无效")
    return cost


def node_spec(cfg, ticket, artifacts, zone=None):
    bucket = f"gs://{cfg.bucket}"
    args = [f"{bucket}/{key}#{generation}" for key, generation in artifacts]
    args.extend([f"{bucket}/runs", cfg.run])
    script = Path(__file__).with_name("startup.sh").read_text(encoding="utf-8")
    v5 = zone in V5_ZONES
    if v5:
        script = script.replace("--save-seconds 300", "--save-seconds 90")
    return {
        "acceleratorType": "v5litepod-1" if v5 else "v6e-1",
        "runtimeVersion": "v5e-ubuntu-2204" if v5 else "v6e-ubuntu-2204",
        "schedulingConfig": {"spot": True},
        "networkConfig": {"enableExternalIps": True},
        "serviceAccount": {
            "email": cfg.account,
            "scope": ["https://www.googleapis.com/auth/cloud-platform"],
        },
        "labels": {"haojie-ticket": ticket},
        "metadata": {
            "block-project-ssh-keys": "TRUE",
            "enable-guest-attributes": "TRUE",
            "startup-script": script.replace("@BOOT_ARGS@", shlex.join(args)),
        },
    }


class Conflict(Exception):
    """另一调用已更新意图，当前调用必须退出。"""


class Cloud:
    def __init__(self, cfg, credentials=None):
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
        from google.cloud import storage

        if credentials is None:
            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        self.cfg = cfg
        self.http = AuthorizedSession(credentials)
        self.bucket = storage.Client(project=cfg.project, credentials=credentials).bucket(cfg.bucket)

    def read(self, key):
        obj = self.bucket.get_blob(key, timeout=10)
        if obj is None:
            return {}, 0
        return json.loads(obj.download_as_bytes(if_generation_match=obj.generation, timeout=10)), int(
            obj.generation
        )

    def write(self, state, generation):
        from google.api_core.exceptions import PreconditionFailed

        obj = self.bucket.blob(self.cfg.key)
        try:
            obj.upload_from_string(
                json.dumps(state, allow_nan=False),
                content_type="application/json",
                if_generation_match=generation,
                timeout=10,
            )
        except PreconditionFailed as exc:
            raise Conflict from exc
        return int(obj.generation)

    def get(self, url, **params):
        response = self.http.get(url, params=params, timeout=12)
        response.raise_for_status()
        return response.json()

    def nodes(self):
        # 节点名在不同区可以重复。必须读完项目级分页，无法确认的区也不能略过。
        url = TPU_API + f"projects/{self.cfg.project}/locations/-/nodes"
        token = None
        matches = []
        while True:
            page = self.get(
                url,
                pageToken=token,
                fields="nodes(name,state,acceleratorType,schedulingConfig,labels,health,createTime),nextPageToken,unreachable",
            )
            if page.get("unreachable"):
                raise RuntimeError("部分可用区无法检查")
            for node in page.get("nodes", []):
                if node["name"].split("/")[-1] == self.cfg.node:
                    matches.append(node)
            token = page.get("nextPageToken")
            if not token:
                return matches

    def preempted(self, original):
        # 项目内实测，Spot 回收用内部删除事件，人工删除走公开的 DeleteNode。
        zone, since = original["zone"], original["since"]
        if zone not in (ZONES | V5_ZONES) or not re.fullmatch(r"[0-9T:.Z-]+", since):
            raise ValueError("原机区域或创建时间无效")
        path = f"/locations/{zone}/nodes/{self.cfg.node}"
        response = self.http.post(
            "https://logging.googleapis.com/v2/entries:list",
            json={
                "resourceNames": [f"projects/{self.cfg.project}"],
                "filter": (
                    f'timestamp >= "{since}" AND log_id("cloudaudit.googleapis.com/activity") '
                    'AND protoPayload.methodName="google.internal.cloud.tpu.v1internal.TpuInternal.DeleteNode" '
                    f'AND protoPayload.resourceName =~ "^projects/[^/]+{path}$" '
                    "AND NOT protoPayload.status.code > 0"
                ),
                "orderBy": "timestamp desc",
                "pageSize": 1,
            },
            timeout=15,
        )
        response.raise_for_status()
        return bool(response.json().get("entries"))

    def prices(self):
        zones = ZONES | (V5_ZONES if self.cfg.v5e_ceiling else {})
        rates = {
            sku: hourly_price(self.get(PRICE_API + sku + "/price", currencyCode="USD"))
            for sku in dict.fromkeys(zones.values())
        }
        return {zone: rates[sku] for zone, sku in zones.items()}

    def backup_age(self):
        head = self.bucket.get_blob(f"runs/{self.cfg.run}/latest.json", timeout=10)
        return max(0, int(time.time() - head.updated.timestamp())) if head else None

    def inputs(self):
        root = f"runs/{self.cfg.run}/"
        head, _ = self.read(root + "latest.json")
        snapshots = head.get("snapshots")
        if (
            head.get("format") != "haojie-gcs-v1"
            or not isinstance(snapshots, list)
            or not 1 <= len(snapshots) <= 2
            or not all(isinstance(x, str) and re.fullmatch("[a-f0-9]{32}", x) for x in snapshots)
            or not isinstance(head.get("models"), dict)
        ):
            raise RuntimeError("缺少可恢复的云端训练")
        refs = [root + f"snapshots/{snapshots[0]}.zip"]
        for name, version in head["models"].items():
            if not re.fullmatch(r"model-\d+\.pt", name) or not re.fullmatch("[a-f0-9]{32}", version):
                raise ValueError("历史模型标识无效")
            refs.append(root + f"models/{version}/{name}")
        pins = []
        for key in [self.cfg.environment, self.cfg.release, *refs]:
            blob = self.bucket.get_blob(key, timeout=10)
            if blob is None or not blob.size:
                raise RuntimeError(f"缺失训练依赖 {key}")
            if key.startswith("archive/"):
                pins.append((key, int(blob.generation)))
        return pins

    def create(self, zone, spec):
        # 一个检查最多一次 POST。网络应答不确定时，保留申请记录，禁止跨区重试。
        url = TPU_API + f"projects/{self.cfg.project}/locations/{zone}/nodes"
        response = self.http.post(
            url, params={"nodeId": self.cfg.node}, json=spec, timeout=20, allow_redirects=False
        )
        response.raise_for_status()
        return response.json()["name"]


def check(cloud, *, apply=False):
    cfg = cloud.cfg
    state, generation = cloud.read(cfg.key)
    if state and state["run"] != cfg.run:
        raise ValueError("控制对象已经绑定其他训练")
    if apply:
        return decide(cloud, state, generation)
    # 只读查询同时显示开关、剩余次数和准备情况，避免把节点健康误读为补机已启用。
    preview = dict(
        enabled=state.get("enabled", False),
        expires=state.get("expires"),
        remaining=state.get("remaining", 0),
        ceiling=state.get("ceiling"),
        v5e_ceiling=str(cfg.v5e_ceiling),
        pending=state.get("pending"),
        inputs=cloud.inputs(),
        prices=cloud.prices(),
    )
    if state.get("original"):
        preview["preempted"] = cloud.preempted(state["original"])
    return dict(decide(cloud, state, generation, preview=preview), **preview)


def decide(cloud, state, generation, *, preview=None):
    cfg = cloud.cfg
    apply = preview is None
    if apply and state.get("enabled") is not True and not state.get("pending"):
        return dict(status="paused")
    nodes = cloud.nodes()
    pending = state.get("pending")
    if len(nodes) > 1:
        return dict(status="multiple-nodes", nodes=[n["name"] for n in nodes])
    if nodes:
        (node,) = nodes
        if (
            apply
            and pending
            and node["state"] == "READY"
            and ((node.get("labels") or {}).get("haojie-ticket") == pending["ticket"])
        ):
            cloud.write(dict(state, pending=None, cursor=0), generation)
        result = dict(
            status="occupied", node=node["name"], state=node["state"], health=node.get("health"),
            accelerator=node.get("acceleratorType")
        )
        if node["state"] == "READY":
            # 健康的 TPU 也可能早已停训。只报告存档滞后，不删机、不切区另起写者。
            age = cloud.backup_age()
            result["backup_age_seconds"] = age
            if age is None or age >= 900:
                result["status"] = "stale-backup"
        return result
    if pending:
        zone, op = pending["zone"], pending.get("operation")
        if not op:
            return dict(status="unconfirmed", zone=zone)
        prefix = f"projects/{cfg.project}/locations/{zone}/operations/"
        if not op.startswith(prefix) or not re.fullmatch(r"[\w-]+", op[len(prefix) :]):
            raise ValueError("非法 TPU 操作编号")
        result = cloud.get(TPU_API + op)
        if not result.get("done"):
            return dict(status="creating", zone=zone)
        error = result.get("error")
        if error and error.get("code") != 8:
            return dict(status="blocked", operation=op, code=error.get("code"))
        # 容量不足不计入开机次数。即使操作已完成也留到下次重新查全部区。
        if apply:
            cloud.write(
                dict(state, pending=None, remaining=state["remaining"] + int(bool(error))), generation
            )
        return dict(status="no-capacity" if error else "completed", zone=zone)
    if state.get("enabled") is not True:
        return dict(status="paused")
    if state["remaining"] <= 0 or (state["expires"] is not None and time.time() >= state["expires"]):
        return dict(status="limit")
    if state.get("original") and not (
        cloud.preempted(state["original"]) if apply else preview["preempted"]
    ):
        return dict(status="awaiting-preemption")
    prices = cloud.prices() if apply else preview["prices"]
    zones = [
        z for z in sorted(prices, key=prices.get)
        if prices[z] <= (cfg.v5e_ceiling if z in V5_ZONES else Decimal(state["ceiling"]))
    ]
    if not zones:
        return dict(status="over-price")
    index = state["cursor"] % len(zones)
    zone = zones[index]
    accelerator = "v5litepod-1" if zone in V5_ZONES else "v6e-1"
    if not apply:
        return dict(status="would-create", zone=zone, usd=str(prices[zone]), accelerator=accelerator)
    ticket = uuid4().hex
    spec = node_spec(cfg, ticket, cloud.inputs(), zone)
    if state["expires"] is not None and time.time() >= state["expires"]:
        return dict(status="limit")
    claim = dict(zone=zone, ticket=ticket, accelerator=accelerator)
    reserved = dict(state, pending=claim, remaining=state["remaining"] - 1, cursor=index + 1)
    generation = cloud.write(reserved, generation)
    operation = cloud.create(zone, spec)
    try:
        cloud.write(dict(reserved, pending=dict(claim, operation=operation)), generation)
    except Conflict:
        # 暂停可以与创建应答交错。仅为同一次申请补回操作号，不重启已暂停的训练。
        current, generation = cloud.read(cfg.key)
        if current.get("pending") == claim:
            cloud.write(dict(current, pending=dict(claim, operation=operation)), generation)
    return dict(status="requested", zone=zone, operation=operation, usd=str(prices[zone]), accelerator=accelerator)


def application(environ, start_response):
    # 仅由 Cloud Run IAM 验证过的调用者触发。请求体不提供项目、训练命令或资源参数。
    status = "200 OK"
    path = environ["PATH_INFO"]
    if environ["REQUEST_METHOD"] != "POST" or path not in ("/check", "/status"):
        status, result = "404 Not Found", {"status": "not-found"}
    else:
        try:
            result = check(Cloud(Settings.from_env()), apply=path == "/check")
            print(json.dumps({"action": path, **result}, default=str), flush=True)
            if result["status"] in ("unconfirmed", "blocked", "multiple-nodes", "stale-backup"):
                logging.warning("补机需要检查：%s", result)
        except Conflict:
            result = dict(status="concurrent-change")
        except Exception as exc:
            logging.error("单次检查失败：%s", type(exc).__name__)
            status, result = "503 Service Unavailable", {"status": "check-failed"}
    body = json.dumps(result, default=str).encode()
    start_response(status, [("Content-Type", "application/json")])
    return [body]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="只读核对节点、依赖和价格")
    sub.add_parser("check", help="按已授权意图执行一次检查")
    sub.add_parser("pause", help="暂停后续补机，保留在途操作和现有实例")
    arm = sub.add_parser("arm", help="限定补机窗口和次数，不会直接申请机器")
    window = arm.add_mutually_exclusive_group(required=True)
    window.add_argument("--hours", type=int)
    window.add_argument(
        "--after-preemption", action="store_true", help="仅当当前 v6e Spot 被平台回收时补一台"
    )
    arm.add_argument("--starts", type=int, required=True)
    arm.add_argument("--ceiling", type=Decimal, default=Decimal("0.60"))
    args = parser.parse_args()
    cfg = Settings.from_env()
    cloud = Cloud(cfg)
    if args.command == "status":
        result = check(cloud)
    elif args.command == "check":
        result = check(cloud, apply=True)
    else:
        state, generation = cloud.read(cfg.key)
        if state and state["run"] != cfg.run:
            parser.error("当前控制对象已绑定其他训练")
        if args.command == "arm":
            if (
                (args.hours is not None and args.hours < 1)
                or args.starts < 1
                or not args.ceiling.is_finite()
                or args.ceiling <= 0
            ):
                parser.error("时长、次数和每小时限价必须为正数")
            if state.get("pending"):
                parser.error("请先核实尚未确认的申请，不允许直接重置")
            state = dict(
                run=cfg.run,
                enabled=True,
                remaining=args.starts,
                ceiling=str(args.ceiling),
                expires=int(time.time()) + args.hours * 3600 if args.hours else None,
                cursor=0,
            )
            if args.after_preemption:
                nodes = cloud.nodes()
                if (
                    args.starts != 1
                    or len(nodes) != 1
                    or nodes[0]["state"] != "READY"
                    or nodes[0]["acceleratorType"] not in ("v6e-1", "v5litepod-1")
                    or not nodes[0].get("schedulingConfig", {}).get("spot")
                ):
                    parser.error("需要唯一就绪的 v6e-1 Spot 且只允许一次补机")
                original = dict(zone=nodes[0]["name"].split("/")[3], since=nodes[0]["createTime"])
                if cloud.preempted(original):
                    parser.error("当前节点已出现回收事件，请核实节点状态")
                state["original"] = original
        else:
            state.update(run=cfg.run, enabled=False)
        cloud.write(state, generation)
        result = state
    print(json.dumps(result, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
