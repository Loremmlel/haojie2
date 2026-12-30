"""补机控制只连内存中的节点、操作和有代号的对象，测试不申请云资源。"""

from copy import deepcopy
from decimal import Decimal
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from training.spot import main as spot


CFG = spot.Settings(
    "sample-project", "sample-haojie", "haojie-tpu@sample-project.iam.gserviceaccount.com"
)
NODE = "projects/sample-project/locations/us-east1-d/nodes/haojie-tpu"


class FakeCloud:
    cfg = CFG

    def __init__(self):
        self.state = dict(
            run=CFG.run, enabled=True, ceiling="0.60", expires=10**10, remaining=2, cursor=0
        )
        self.generation = 1
        self.nodes = Mock(return_value=[])
        self.backup_age = Mock(return_value=45)
        self.prices = Mock(
            return_value=dict(zip(spot.ZONES, map(Decimal, ["0.43", ".57", ".57", "1.62", "1.62"])))
        )
        self.inputs = Mock(return_value=[(CFG.environment, 12), (CFG.release, 54)])
        self.get = Mock(return_value={})
        self.created = []

    def read(self, key):
        assert key == self.cfg.key
        return deepcopy(self.state), self.generation

    def write(self, state, generation):
        if generation != self.generation:
            raise spot.Conflict
        self.generation += 1
        self.state = deepcopy(state)
        return self.generation

    def create(self, zone, spec):
        assert spec["labels"]["haojie-ticket"] == self.state["pending"]["ticket"]
        self.created.append((zone, spec))
        return f"projects/{self.cfg.project}/locations/{zone}/operations/operation-123"


class SpotTests(unittest.TestCase):
    def setUp(self):
        self.cloud = FakeCloud()

    def apply(self):
        return spot.check(self.cloud, apply=True)["status"]

    def test_default_paused_and_read_only(self):
        c = self.cloud
        self.assertEqual(spot.check(c)["status"], "would-create")
        c.state = {}
        self.assertEqual(self.apply(), "paused")
        c.nodes.return_value = [dict(name=NODE, state="READY", health="HEALTHY")]
        result = spot.check(c)
        self.assertEqual(result["status"], "occupied")
        self.assertFalse(result["enabled"])
        self.assertEqual((c.generation, c.created), (1, []))

    def test_limit_price_or_missing_backup_never_reserves(self):
        c = self.cloud
        for update, expected in [
            (dict(remaining=0), "limit"),
            (dict(remaining=2, expires=1), "limit"),
            (dict(expires=10**10, ceiling=".4"), "over-price"),
        ]:
            c.state.update(update)
            self.assertEqual(self.apply(), expected)
        c.state["ceiling"] = ".60"
        c.inputs.side_effect = RuntimeError("存档缺失")
        with self.assertRaisesRegex(RuntimeError, "存档缺失"):
            self.apply()
        c.prices.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.apply()
        self.assertEqual((c.generation, c.created), (1, []))

    def test_existing_or_deleting_nodes_block_new_starts(self):
        for status in ("CREATING", "READY", "DELETING", "PREEMPTED", "STOPPED"):
            self.cloud.nodes.return_value = [dict(name=NODE, state=status)]
            self.assertEqual(self.apply(), "occupied")
        self.cloud.nodes.return_value *= 2
        self.assertEqual(self.apply(), "multiple-nodes")
        self.cloud.prices.assert_not_called()
        self.assertFalse(self.cloud.created)

    def test_backup_is_old_even_if_hardware_is_healthy(self):
        c = self.cloud
        c.nodes.return_value = [dict(name=NODE, state="READY", health="HEALTHY")]
        for age in (None, 900, 4000):
            c.backup_age.return_value = age
            self.assertEqual(self.apply(), "stale-backup")
        self.assertFalse(c.created)

    def test_capacity_rotation_and_confirmation(self):
        c = self.cloud
        for zone in ["us-south1-ai1b", "us-central1-b", "us-east1-d", "us-south1-ai1b"]:
            self.assertEqual(self.apply(), "requested")
            self.assertEqual(c.created[-1][0], zone)
            self.assertEqual(c.state["remaining"], 1)
            c.get.return_value = {"done": False}
            self.assertEqual(self.apply(), "creating")
            c.get.return_value = {"done": True, "error": {"code": 8}}
            self.assertEqual(self.apply(), "no-capacity")
            self.assertEqual(c.state["remaining"], 2)
        self.assertEqual(len(c.created), 4)
        self.assertEqual(self.apply(), "requested")
        spec = c.created[-1][1]
        self.assertEqual(spec["acceleratorType"], "v6e-1")
        self.assertEqual(spec["schedulingConfig"], {"spot": True})
        self.assertEqual(spec["serviceAccount"]["email"], CFG.account)
        script = spec["metadata"]["startup-script"]
        for text in (
            CFG.environment + "#12",
            CFG.release + "#54",
            "--resume",
            "--device tpu",
            "--hardware-preset auto",
            "--save-seconds 300 --backup-interval 10",
            "gs://sample-haojie/runs",
            CFG.run,
        ):
            self.assertIn(text, script)
        self.assertNotIn("--clear-stop", script)
        c.nodes.return_value = [dict(name=NODE, state="READY", labels=spec["labels"])]
        self.assertEqual(self.apply(), "occupied")
        self.assertIsNone(c.state["pending"])
        self.assertEqual(c.state["remaining"], 1)

    def test_uncertain_reply_and_permission_errors_do_not_start_twice(self):
        c = self.cloud
        c.create = Mock(side_effect=TimeoutError)
        with self.assertRaises(TimeoutError):
            self.apply()
        self.assertEqual(self.apply(), "unconfirmed")
        c.nodes.return_value = [dict(name=NODE, state="READY", labels=None)]
        self.assertEqual(self.apply(), "occupied")
        self.assertIsNotNone(c.state["pending"])
        c.nodes.return_value[0]["labels"] = {"haojie-ticket": c.state["pending"]["ticket"]}
        self.assertEqual(self.apply(), "occupied")
        self.assertIsNone(c.state["pending"])
        c.create.assert_called_once()
        self.cloud = FakeCloud()
        self.assertEqual(self.apply(), "requested")
        self.cloud.get.return_value = {"done": True, "error": {"code": 7}}
        self.assertEqual(self.apply(), "blocked")
        self.assertEqual(self.apply(), "blocked")
        self.assertEqual(len(self.cloud.created), 1)

    def test_race_between_two_callers_and_pause_during_post(self):
        c = self.cloud

        def race():
            c.inputs.side_effect = None
            self.assertEqual(self.apply(), "requested")
            return c.inputs.return_value

        c.inputs.side_effect = race
        with self.assertRaises(spot.Conflict):
            self.apply()
        self.assertEqual(len(c.created), 1)

        c = self.cloud = FakeCloud()

        def pause(zone, spec):
            c.write(dict(c.state, enabled=False), c.generation)
            return FakeCloud.create(c, zone, spec)

        c.create = pause
        self.assertEqual(self.apply(), "requested")
        self.assertFalse(c.state["enabled"])
        self.assertEqual(self.apply(), "creating")
        c.get.return_value = {"done": True}
        self.assertEqual(self.apply(), "completed")
        self.assertEqual(self.apply(), "paused")
        self.assertEqual(len(c.created), 1)

    def test_http_only_uses_server_settings(self):
        start = Mock()

        def request(method="POST", path="/check"):
            data = dict(REQUEST_METHOD=method, PATH_INFO=path, QUERY_STRING="starts=900&zone=other")
            return json.loads(b"".join(spot.application(data, start)))["status"]

        with (
            patch.object(spot.Settings, "from_env", return_value=CFG),
            patch.object(spot, "Cloud", return_value=self.cloud),
        ):
            self.assertEqual(request("GET"), "not-found")
            self.assertEqual(request(path="/arm"), "not-found")
            self.assertEqual(request(path="/status"), "would-create")
            self.assertEqual(self.cloud.generation, 1)
            self.assertEqual(request(), "requested")
            self.assertEqual(request(), "creating")
            self.assertEqual(self.cloud.state["remaining"], 1)
            self.assertEqual(self.cloud.created[0][0], "us-south1-ai1b")

    def test_only_replenish_the_original_after_a_platform_event(self):
        c = self.cloud
        c.state = {}
        c.nodes.return_value = [
            dict(
                name=NODE,
                state="READY",
                acceleratorType="v6e-1",
                schedulingConfig={"spot": True},
                createTime="2026-12-27T12:50:11Z",
            )
        ]
        c.preempted = Mock(return_value=False)
        with (
            patch("sys.argv", ["spot", "arm", "--after-preemption", "--starts", "1"]),
            patch.object(spot, "Cloud", return_value=c),
            patch.object(spot.Settings, "from_env", return_value=CFG),
            patch("builtins.print"),
        ):
            spot.main()
        self.assertEqual(c.state["original"], dict(zone="us-east1-d", since="2026-12-27T12:50:11Z"))
        self.assertEqual(self.apply(), "occupied")
        c.nodes.return_value = []
        self.assertEqual(self.apply(), "awaiting-preemption")
        self.assertFalse(c.created)
        c.preempted.return_value = True
        self.assertEqual(self.apply(), "requested")
        c.get.return_value = dict(done=True)
        self.assertEqual(self.apply(), "completed")
        self.assertEqual(self.apply(), "limit")
        self.assertEqual(len(c.created), 1)

    def test_local_arm_and_pause_do_not_create_or_discard_inflight(self):
        c = self.cloud
        c.state = {}

        def command(*args):
            with (
                patch("sys.argv", ["spot", *args]),
                patch.object(spot, "Cloud", return_value=c),
                patch.object(spot.Settings, "from_env", return_value=CFG),
                patch("builtins.print"),
                patch("sys.stderr"),
            ):
                spot.main()

        with self.assertRaises(SystemExit):
            command("arm", "--hours", "2", "--starts", "0")
        with patch.object(spot.time, "time", return_value=100):
            command("arm", "--hours", "3", "--starts", "4")
            self.assertEqual(c.state["expires"], 10900)
            self.assertEqual(c.state["ceiling"], "0.60")
            command("status")
            self.assertFalse(c.created)
            command("check")
        claim = c.state["pending"]
        command("pause")
        self.assertFalse(c.state["enabled"])
        self.assertEqual(c.state["pending"], claim)
        with self.assertRaises(SystemExit):
            command("arm", "--hours", "3", "--starts", "4")
        self.assertEqual(len(c.created), 1)


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.api = spot.Cloud.__new__(spot.Cloud)
        self.api.cfg = CFG

    def test_pagination_and_incomplete_scan(self):
        first = {"nodes": [{"name": NODE + "-unrelated"}], "nextPageToken": "page-2"}
        self.api.get = Mock(side_effect=[first, {"nodes": [{"name": NODE}]}, {"unreachable": ["zone"]}])
        self.assertEqual(self.api.nodes(), [{"name": NODE}])
        self.assertEqual(self.api.get.call_args.kwargs["pageToken"], "page-2")
        with self.assertRaises(RuntimeError):
            self.api.nodes()

    def test_create_node_uses_fixed_project_and_disallows_redirects(self):
        self.api.http = Mock()
        self.api.http.post.return_value.json.return_value = {"name": "op-1"}
        spec = {"acceleratorType": "v6e-1", "schedulingConfig": {"spot": True}}
        self.assertEqual(self.api.create("us-east1-d", spec), "op-1")
        self.api.http.post.assert_called_once_with(
            spot.TPU_API + NODE.rsplit("/", 1)[0],
            params={"nodeId": CFG.node},
            json=spec,
            timeout=20,
            allow_redirects=False,
        )

    def test_manifest_and_artifacts(self):
        head = dict(format="haojie-gcs-v1", snapshots=["a" * 32], models={"model-00000001.pt": "b" * 32})
        self.api.read = Mock(return_value=(head, 7))
        self.api.bucket = Mock()
        blob = self.api.bucket.get_blob
        blob.return_value = SimpleNamespace(generation=5, size=230)
        self.assertEqual(self.api.inputs(), [(CFG.environment, 5), (CFG.release, 5)])
        self.assertTrue(blob.call_args.args[0].endswith("b" * 32 + "/model-00000001.pt"))
        blob.side_effect = [blob.return_value] * 3 + [None]
        with self.assertRaisesRegex(RuntimeError, "model-00000001.pt"):
            self.api.inputs()
        head["snapshots"].append("../bad")
        with self.assertRaises(RuntimeError):
            self.api.inputs()

    def test_public_price_must_be_positive_usd_per_chip_hour(self):
        rate = dict(
            unitInfo=dict(unit="h", unitQuantity=dict(value="1")),
            tiers=[
                dict(startAmount=dict(value="0"), listPrice=dict(currencyCode="USD", nanos=573957000))
            ],
        )
        data = dict(currencyCode="USD", skuPrices=[dict(rate=rate)])
        self.assertEqual(spot.hourly_price(data), Decimal("0.573957"))
        rate["unitInfo"]["unit"] = "s"
        with self.assertRaises(ValueError):
            spot.hourly_price(data)
        rate["unitInfo"]["unit"] = "h"
        rate["tiers"][0]["listPrice"]["nanos"] = 0
        with self.assertRaises(ValueError):
            spot.hourly_price(data)

from dataclasses import replace as dc_replace

class DualTests(unittest.TestCase):
    def test_dual_rotation_and_cap(self):
        c=FakeCloud();c.cfg=dc_replace(c.cfg,v5e_ceiling=Decimal(".40"))
        c.prices.return_value={"us-central1-a":Decimal(".377295"),"us-west1-c":Decimal(".377295"),"us-south1-a":Decimal(".8496"),"us-west4-a":Decimal(".624793"),"us-central1-b":Decimal(".631353"),"us-south1-ai1b":Decimal(".414931")}
        c.state["ceiling"]=".65"
        for expected in ("us-central1-a","us-west1-c","us-south1-ai1b","us-central1-b"):
            result=spot.check(c,apply=True)
            self.assertEqual(result["zone"],expected)
            node=c.created[-1][1]
            self.assertEqual(node["acceleratorType"],"v5litepod-1" if expected in spot.V5_ZONES else "v6e-1")
            self.assertEqual(node["runtimeVersion"],"v5e-ubuntu-2204" if expected in spot.V5_ZONES else "v6e-ubuntu-2204")
            self.assertIn("--save-seconds 90" if expected in spot.V5_ZONES else "--save-seconds 300",node["metadata"]["startup-script"])
            self.assertEqual(node["schedulingConfig"],{"spot":True})
            self.assertEqual(c.state["remaining"],1)
            c.get.return_value={"done":True,"error":{"code":8}}
            self.assertEqual(spot.check(c,apply=True)["status"],"no-capacity")
            self.assertEqual(c.state["remaining"],2)
    def test_no_dual_launch(self):
        c=FakeCloud();c.cfg=dc_replace(c.cfg,v5e_ceiling=Decimal(".40"))
        c.nodes.return_value=[dict(name=NODE,state="READY",acceleratorType="v5litepod-1")]
        self.assertEqual(spot.check(c,apply=True)["status"],"occupied");self.assertEqual(c.created,[])

