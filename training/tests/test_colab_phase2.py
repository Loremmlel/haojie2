"""Colab 阶段 2：固定 27.24M 模型、多头价值池化、双层逐单位头与跨版本检查点单测。"""

import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

from training.haojie.evaluation import average_recent_weights, read_weights
from training.haojie.model import ModelConfig, Network
from training.haojie.native import FrozenHead, RELATION_WIDTH
from training.haojie.runtime.compute import Compute, validate_checkpoint_state, validate_weights
from training.haojie.runtime.config import Config, default_qkv_grad_limit
from training.haojie.runtime.storage import Weights
from training.haojie.runtime.trainer import Trainer
from training.haojie.web.settings import validate

REPO_ROOT = Path(__file__).resolve().parents[2]
_LAUNCH_SPEC = importlib.util.spec_from_file_location(
    "colab_launch_p2", REPO_ROOT / "training" / "colab" / "launch.py"
)
colab_launch = importlib.util.module_from_spec(_LAUNCH_SPEC)
sys.modules["colab_launch_p2"] = colab_launch
_LAUNCH_SPEC.loader.exec_module(colab_launch)


def _tiny_v94_config():
    return ModelConfig(
        width=32,
        layers=2,
        heads=4,
        expansion=4,
        relation_width=64,
        value_width=64,
        value_heads=4,
        aux_width=32,
        unit_width=16,
    )


class Phase2ModelTests(unittest.TestCase):
    def test_28m_fixed_preset_exact_parameter_count_and_marker(self):
        cfg = ModelConfig(**colab_launch.MODEL_28M_PRESET)
        with torch.device("meta"):
            net = Network(cfg)
        desc = net.description()
        self.assertEqual(desc["parameters"], 27_242_770)
        self.assertEqual(desc["format"], "entity-wdl-v9.4")
        self.assertIn("architecture_v94", net.state_dict())
        self.assertNotIn("architecture_v93", net.state_dict())
        # v9.3 默认头保持旧标记和格式，确保主线与旧测试零回归。
        with torch.device("meta"):
            v93 = Network(ModelConfig())
        self.assertEqual(v93.description()["parameters"], 5_164_898)
        self.assertEqual(v93.description()["format"], "entity-wdl-v9.3")
        self.assertIn("architecture_v93", v93.state_dict())

    def test_multihead_value_pooling_and_two_layer_unit_future_forward_backward(self):
        cfg = _tiny_v94_config()
        net = Network(cfg, dtype=torch.float32)
        b, n, m = 2, 6, 2
        states = torch.zeros((b, n, 128), dtype=torch.float32)
        mask = torch.ones((b, n), dtype=torch.bool)
        records = torch.zeros((b, m, 128), dtype=torch.float32)
        rmask = torch.ones((b, m), dtype=torch.bool)
        owners = torch.zeros((b, m), dtype=torch.long)
        sids = torch.zeros((b, n, 3), dtype=torch.long)
        rids = torch.zeros((b, m, 3), dtype=torch.long)
        rels = torch.zeros((b, n, n, RELATION_WIDTH), dtype=torch.float32)
        # 样本 0 有两个特征不同的存活友方单位；样本 1 没有任何存活单位（测试全掩码边界）。
        sids[0, 3:5, 0] = 2
        states[0, 3:5, 2] = 1.0
        states[0, 3, 12] = 0.2
        states[0, 4, 12] = 0.7
        states[0, 3:5, 14] = 0.5
        inputs = (states, mask, records, rmask, owners, sids, rids, rels)

        (x, _), logits, aux = net.encode(*inputs)
        pooled = net.value_features(x, states, mask, sids)
        self.assertEqual(pooled.shape, (b, cfg.width * 4))
        # 样本 1 无存活单位，多头聚焦读出切片应严格为零且有限。
        self.assertTrue(torch.isfinite(pooled).all())
        self.assertEqual(pooled[1, cfg.width * 3 :].count_nonzero().item(), 0)

        unit_pred = net.unit_future(x)
        self.assertEqual(unit_pred.shape, (b, n, 2))
        (logits.sum() + aux.sum() + unit_pred.sum()).backward()
        self.assertGreater(net.live_query.weight.grad.abs().sum().item(), 0)
        self.assertGreater(net.unit_future[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(net.unit_future[2].weight.grad.abs().sum().item(), 0)

        net.eval()
        with torch.inference_mode():
            _, v_full, wdl_full = net.evaluate(*inputs)
            v_fast, wdl_fast = net.evaluate_values(*inputs)
        torch.testing.assert_close(v_fast, v_full)
        torch.testing.assert_close(wdl_fast, wdl_full)
        # Rust 策略头导出尺寸保持完全一致（不触碰 Rust 策略 ABI）。
        head = FrozenHead(1, net.policy_weights())
        self.assertEqual(head.version, 1)

    def test_qkv_grad_limit_scales_only_above_256(self):
        self.assertEqual(default_qkv_grad_limit(32), 0.05)
        self.assertEqual(default_qkv_grad_limit(256), 0.05)
        self.assertAlmostEqual(default_qkv_grad_limit(512), 0.05 * math.sqrt(2.0))
        c = Compute()
        c.config = Config(device="cpu", width=512, layers=1, heads=16)
        c.initialize_network("cpu")
        self.assertAlmostEqual(
            c.model.blocks[0].qkv_grad_limit, 0.05 * math.sqrt(2.0)
        )
        self.assertIsNone(c.model.blocks[0].qkv_grad_limit if False else None)

    def test_v94_checkpoint_weights_prepare_and_average_roundtrip(self):
        cfg = Config(
            device="cpu",
            workers=1,
            games_per_worker=1,
            width=32,
            layers=2,
            heads=4,
            expansion=4,
            relation_width=64,
            value_width=64,
            value_heads=4,
            aux_width=32,
            unit_width=16,
            evaluation_seconds=0,
        )
        cfg.validate()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            trainer = Trainer(directory, cfg)
            c = Compute()
            c.config = cfg
            c.initialize_network("cpu")
            model_state = {k: v.detach().cpu() for k, v in c.model.state_dict().items()}
            validate_weights(model_state)
            payload = dict(
                model=model_state,
                optimizer=c.optimizer_snapshot(),
                weights={},
                torch_rng=torch.get_rng_state(),
                cuda_rng=None,
            )
            validate_checkpoint_state(payload)

            # Weights.prepare 正常接受同构 v9.4，拒绝 v9.3 错配权重。
            w_store = Weights(directory / "models", {1: model_state}, history=[])
            flat = w_store.prepare(1, c.model)
            self.assertGreater(flat.numel(), 0)
            v93_state = Network(ModelConfig(width=32, layers=2, heads=4)).state_dict()
            w_bad = Weights(directory / "models", {2: v93_state}, history=[])
            with self.assertRaisesRegex(ValueError, "布局"):
                w_bad.prepare(2, c.model)

            # 保存完整 checkpoint 并校验 resume 与 average_recent_weights。
            (directory / "models").mkdir(exist_ok=True)
            torch.save(model_state, directory / "models" / "model-00000001.pt")
            trainer.pool.add(1, 0)
            trainer.stats["updates"] = 2
            trainer.published = 2
            ckpt = trainer.checkpoint_snapshot({}, payload)
            trainer.write_checkpoint(ckpt)

            reloaded = read_weights(directory / "checkpoint.pt")
            self.assertIn("architecture_v94", reloaded)
            resumed = Trainer(directory, {}, resume=True)
            self.assertEqual(resumed.config.value_heads, 4)
            self.assertEqual(resumed.config.unit_width, 16)
            self.assertEqual(resumed.config.relation_width, 64)

            # 修改架构字段续训必须报错拒绝。
            with self.assertRaisesRegex(ValueError, "架构"):
                Trainer(directory, {"value_heads": 2}, resume=True)

            avg_path = directory / "avg.pt"
            versions = average_recent_weights(directory, avg_path, count=2)
            self.assertEqual(versions, [1, 2])
            avg_net = Network.from_weights(read_weights(avg_path), "cpu")
            self.assertEqual(avg_net.config, _tiny_v94_config())

    def test_web_settings_and_colab_launcher_28m_preset(self):
        validated = validate(colab_launch.MODEL_28M_PRESET)
        self.assertEqual(validated["value_heads"], 4)
        self.assertEqual(validated["unit_width"], 128)
        with self.assertRaises(ValueError):
            validate({"width": 30, "value_heads": 4})

        # 新开训自动带 28M 参数，--resume 不注入架构参数，显式 extra 覆盖生效。
        fresh_cmd = colab_launch.build_command(
            "python", Path("/tmp/w"), {"workers": 10}, resume=False, extra=[]
        )
        self.assertIn("--width", fresh_cmd)
        self.assertEqual(fresh_cmd[fresh_cmd.index("--width") + 1], "512")
        self.assertEqual(fresh_cmd[fresh_cmd.index("--value-heads") + 1], "4")

        override_cmd = colab_launch.build_command(
            "python",
            Path("/tmp/w"),
            {"workers": 10},
            resume=False,
            extra=["--width", "384"],
        )
        self.assertEqual(override_cmd.count("--width"), 1)
        self.assertEqual(override_cmd[override_cmd.index("--width") + 1], "384")

        resume_cmd = colab_launch.build_command(
            "python", Path("/tmp/w"), {"workers": 10}, resume=True, extra=[]
        )
        self.assertIn("--resume", resume_cmd)
        self.assertNotIn("--width", resume_cmd)
        self.assertNotIn("--value-heads", resume_cmd)


if __name__ == "__main__":
    unittest.main()
