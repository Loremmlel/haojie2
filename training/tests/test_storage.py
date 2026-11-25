"""内存回放、历史权重和 v3 恢复点的完整生命周期验收。"""

import gc
import os
import tempfile
import unittest
import weakref
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from training.haojie.runtime.config import Config
from training.haojie.runtime.gpu import Executor
from training.haojie.model import ModelConfig, Network
from training.haojie.transfer import export_run
from training.haojie.runtime.storage import GameBuffer, Replay, atomic_json
from training.haojie.runtime.trainer import Trainer
from training.tests.helpers import equal_tree
from training.tests.test_training import bundle


def sample(writer, step=1, winner=None):
    writer.sample(
        bundle(),
        [(np.zeros((2, 704), np.float32), np.array([0.25, 0.75], np.float32), 1.0)],
        1,
        step,
        0,
    )
    writer.transition(
        {"ply": step, "winner": winner, "metrics": [step / 10] * 4}, {"type": "end"}
    )
    return writer.flush()


class StorageTests(unittest.TestCase):
    def test_mixed_action_widths_and_legacy_replay_keep_integer_references(self):
        writer = GameBuffer(dict(id=1, seed=19, opponent="self"))
        states = bundle()
        states[0][0, 6] = 0.123456
        choices = [np.zeros((2, w), np.float32) for w in (48, 704)]
        for options in choices:
            options[1, 42] = 513
        choices[1][1, -1] = 7
        writer.sample(
            states,
            [(options, np.array([0, 1], np.float32), 1.0) for options in choices],
            1,
            1,
            0,
        )
        writer.transition(
            {"ply": 1, "winner": None, "metrics": [0] * 4}, {"type": "end"}
        )
        game = writer.flush()
        saved = game["chunks"][0]
        self.assertEqual(saved["states"].dtype, np.uint16)
        dense = dict(saved)
        dense.pop("option_widths")
        dense.pop("option_values")
        dense["states"] = states[0]
        dense["records"] = states[1]
        dense["relations"] = states[3].reshape(-1, 8)
        dense["options"] = np.concatenate(
            [np.pad(choices[0], ((0, 0), (0, 656))), choices[1]]
        )
        for chunk in (saved, dense):
            row = Replay(games=[{**game, "chunks": [chunk]}]).batch(
                1, np.random.default_rng(7)
            )[0]
            expected = torch.from_numpy(states[0]).bfloat16()
            torch.testing.assert_close(
                torch.from_numpy(row[0][0]).bfloat16(), expected, rtol=0, atol=0
            )
            self.assertEqual([options[1, 42] for options, _, _ in row[1]], [513, 513])
            self.assertEqual(row[1][1][0][1, -1], 7)

    def test_atomic_status_retries_windows_reader_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            atomic_json(path, 1)
            original = os.replace
            locked = PermissionError("目标被读者占用")
            locked.winerror = 5
            attempts = []

            def replace(source, target):
                attempts.append(path.read_text(encoding="utf-8"))
                if len(attempts) == 1:
                    raise locked
                original(source, target)

            with patch(
                "training.haojie.runtime.storage.os.replace", side_effect=replace
            ):
                atomic_json(path, 2)
            self.assertEqual(attempts, ["1", "1"])
            self.assertEqual(path.read_text(encoding="utf-8"), "2")

    def test_v4_handoff_preserves_saved_evidence_and_separates_unsaved_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            directory = parent / "源运行"
            config = Config(device="cpu", recipe="comparison", warmup_games=0)
            trainer = Trainer(
                directory,
                config,
                initial_weights=Network(ModelConfig(width=32)).state_dict(),
            )
            ledger = directory / "comparison-trials.jsonl"
            ledger.write_bytes(b'{"game":1}\n')
            trainer.checkpoint({})
            with ledger.open("ab") as stream:
                stream.write(b'{"game":2}\n')
            archive = parent / "handoff.zip"
            info = export_run(directory, archive)
            self.assertEqual((info["recipe"], info["history"]), ("comparison", [0]))
            with zipfile.ZipFile(archive) as handoff:
                self.assertEqual(handoff.read("run/" + ledger.name), b'{"game":1}\n')
                self.assertIn("run/models/model-00000000.pt", handoff.namelist())
                self.assertIn(
                    "native/engine/src/learning/search/comparison.rs",
                    handoff.namelist(),
                )
            restored = Trainer(directory, config, resume=True)
            self.assertEqual(restored.game()["actor_version"], 0)
            self.assertEqual(ledger.read_bytes(), b'{"game":1}\n')
            (tail,) = directory.glob("comparison-trials-after-save-*.jsonl")
            self.assertEqual(tail.read_bytes(), b'{"game":2}\n')

    def test_legacy_replay_load_and_compact_checkpoint_preserve_learning_state(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.set_num_threads(1)
            trainer = Trainer(directory, Config(device="cpu", warmup_games=0))
            writer = GameBuffer(trainer.game())
            for step in range(1, 65):
                trainer.event({"type": "data", "data": sample(writer, step)})
            trainer.learn()
            payload = trainer.checkpoint_snapshot({})
            payload.pop("replay_saved")
            payload["replay"] = trainer.replay.games
            for chunk in payload["replay"][0]["chunks"]:
                del chunk["teacher_prefixes"]
            payload["credit"] = trainer.credit
            path = Path(directory) / "checkpoint.pt"
            # 旧版包含题库的 v3 仍可读取；下次保存写出轻量恢复点。
            torch.save(payload, path)
            legacy = Trainer(directory, trainer.config, resume=True)
            equal_tree(legacy.replay.games, payload["replay"])
            legacy.checkpoint({})
            restored = Trainer(directory, trainer.config, resume=True)
            self.assertEqual(restored.replay.games, [])
            self.assertEqual(restored.credit, 0)
            self.assertEqual(restored.stats, legacy.stats)
            torch.testing.assert_close(
                restored.model.state_dict(), legacy.model.state_dict(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                restored.optimizer.state_dict(),
                legacy.optimizer.state_dict(),
                rtol=0,
                atol=0,
            )
            equal_tree(restored.rng.bit_generator.state, legacy.rng.bit_generator.state)
            torch.testing.assert_close(
                restored.remote_torch_rng, legacy.remote_torch_rng, rtol=0, atol=0
            )
            self.assertGreater(legacy.replay.bytes, 0)
            equal_tree(
                legacy.replay.batch(8, np.random.default_rng(23)),
                trainer.replay.batch(8, np.random.default_rng(23)),
            )

    def test_checkpoint_freezes_small_state_without_retaining_replay_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(directory, Config(device="cpu", warmup_games=0))
            writer = GameBuffer(trainer.game())
            trainer.event({"type": "data", "data": sample(writer)})
            workers = {
                0: [
                    {
                        "lane": 0,
                        "game": writer.game,
                        "buffer": writer.data,
                        "root_version": 0,
                    }
                ]
            }
            payload = trainer.checkpoint_snapshot(workers)
            self.assertEqual(payload["replay"], [])
            saved = payload["workers"][0][0]["buffer"]
            self.assertEqual(saved["chunks"], [])
            self.assertEqual(saved["bytes"], 0)
            array = weakref.ref(writer.data["chunks"][0]["states"])
            model_key = next(iter(payload["model"]))
            original = payload["model"][model_key].clone()
            sample(writer, 3, 1)
            trainer.replay.capacity = 1
            trainer.replay.add(sample(GameBuffer({"id": 1, "opponent": "self"})))
            trainer.stats["commands"] = 99
            with torch.no_grad():
                trainer.model.state_dict()[model_key].add_(1)
            self.assertEqual(saved["metadata"]["steps"], 1)
            self.assertIsNone(saved["metadata"]["winner"])
            self.assertEqual(len(saved["chunks"]), 0)
            self.assertEqual(writer.data["chunks"], [])
            gc.collect()
            self.assertIsNone(array())
            self.assertEqual(payload["stats"]["commands"], 0)
            torch.testing.assert_close(payload["model"][model_key], original)
            trainer.write_checkpoint(payload)
            restored = Trainer(directory, trainer.config, resume=True)
            equal_tree(restored.replay.games, payload["replay"])
            self.assertEqual(
                restored.saved_workers[0][0]["buffer"]["metadata"]["steps"], 1
            )
            torch.testing.assert_close(restored.model.state_dict()[model_key], original)

    def test_memory_sampling_and_releases_evicted_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = Replay(capacity=2)
            for number in range(2):
                game = {"id": number, "opponent": "self"}
                writer = GameBuffer(game)
                for step in (1, 3):
                    replay.add(sample(writer, step, 1 if step == 3 else None))
            rng = np.random.default_rng(82)
            with patch(
                "numpy.load", side_effect=AssertionError("内存采样不读文件")
            ), patch.object(
                Path, "read_text", side_effect=AssertionError("元数据不读文件")
            ):
                actual = replay.batch(32, rng)
            self.assertEqual(len(actual), 32)
            self.assertTrue(all(row[2] == 1 and row[3] == 1 for row in actual))
            self.assertEqual(list(Path(directory).iterdir()), [])
            del actual
            first = replay.games[0]
            array = weakref.ref(first["chunks"][0]["states"])
            replay.add(sample(GameBuffer({"id": 2, "opponent": "self"})))
            gc.collect()
            self.assertIsNone(array())
            self.assertEqual(first["chunks"], [])
            limit = replay.games[-1]["bytes"]
            bounded = Replay(games=replay.games, max_bytes=limit)
            self.assertEqual(bounded.bytes, limit)
            self.assertEqual(len(bounded.games), 1)
            with self.assertRaisesRegex(ValueError, "单个回放片段"):
                Replay(games=bounded.games, max_bytes=1)

    def test_only_history_files_and_frozen_root_survive_cache_eviction(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(directory, Config(device="cpu", warmup_games=0))
            executor = Executor(
                directory,
                trainer.config,
                {
                    "model": trainer.model.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": None,
                    "stats": trainer.stats,
                    "published": 0,
                    "history": [],
                    "weights": trainer.weights.states,
                },
            )
            self.assertEqual(list(trainer.models.iterdir()), [])
            original = executor.inference_model(0).value[2].weight.detach().clone()
            executor.resolve((0, 0), {"root": (1, 0), "model": "current"})
            for version in range(1, 5):
                with torch.no_grad():
                    executor.model.value[2].weight.add_(0.125)
                executor.publish(version)
                executor.inference_model(version)
            self.assertEqual(set(executor.weights.states), {0, 4})
            torch.testing.assert_close(
                executor.inference_model(0).value[2].weight, original, rtol=0, atol=0
            )
            executor.weights.archive(0)
            self.assertEqual(
                [p.name for p in trainer.models.iterdir()], ["model-00000000.pt"]
            )
            executor.release((0, 0))
            executor.weights.cache_bytes = 1
            executor.prune_models()
            self.assertNotIn(0, executor.weights.states)
            executor.inference_models.clear()
            torch.testing.assert_close(
                executor.inference_model(0).value[2].weight, original, rtol=0, atol=0
            )
            self.assertEqual(set(executor.snapshot()["weights"]), {4})
            self.assertTrue(
                all(v.dtype == torch.bfloat16 for v in executor.weights.get(4).values())
            )
            # 真实自对弈可同时保留二十个旧根；发布新版后仍应命中原模型实例。
            versions = range(5, 25)
            for version in versions:
                executor.publish(version)
                executor.resolve(
                    (0, version), {"root": (version, 0), "model": "current"}
                )
            executor.inference_models.clear()
            frozen = {v: executor.inference_model(v) for v in versions}
            executor.publish(25)
            for version, network in frozen.items():
                self.assertIs(executor.inference_model(version), network)

    def test_v3_atomic_save_cleanup_and_reject_other_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(device="cpu", warmup_games=0, workers=1, games_per_worker=1)
            trainer = Trainer(directory, config)
            writer = GameBuffer({"id": 0, "opponent": "self"})
            trainer.event({"type": "data", "data": sample(writer, 3, 1)})
            trainer.pool.add(0, 64)
            trainer.archive(0)
            trainer.checkpoint({})
            torch.save(trainer.model.state_dict(), trainer.models / "model-00000099.pt")
            marker = Path(directory) / "user-note.txt"
            marker.write_text("保留用户文件", encoding="utf-8")
            restored = Trainer(directory, config, resume=True)
            restored.credit += 1
            restored.stats["updates"] = 1
            expected = restored.replay.batch(8, np.random.default_rng(23))
            with patch(
                "training.haojie.runtime.trainer.torch.save",
                side_effect=OSError("模拟保存失败"),
            ):
                with self.assertRaises(OSError):
                    restored.checkpoint({})
            self.assertEqual(
                torch.load(Path(directory) / "checkpoint.pt", weights_only=False)[
                    "stats"
                ]["updates"],
                0,
            )
            restored.checkpoint({})
            self.assertEqual(
                sorted(p.name for p in trainer.models.iterdir()), ["model-00000000.pt"]
            )
            self.assertEqual(marker.read_text(encoding="utf-8"), "保留用户文件")
            resumed = Trainer(directory, config, resume=True)
            equal_tree(resumed.replay.batch(8, np.random.default_rng(23)), expected)
            self.assertEqual(resumed.credit, 0)
            self.assertEqual(restored.credit, 1)
            self.assertEqual(resumed.stats["updates"], 1)
            self.assertEqual(
                resumed.rng.bit_generator.state, restored.rng.bit_generator.state
            )
            torch.save({"format": "unsupported"}, Path(directory) / "checkpoint.pt")
            with self.assertRaisesRegex(ValueError, "只接受"):
                Trainer(directory, config, resume=True)

    def test_active_buffer_rebuild_preserves_timeline_and_credits_only_new_samples(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            config = Config(device="cpu", warmup_games=0, workers=1, games_per_worker=1)
            trainer = Trainer(directory, config)
            writer = GameBuffer(trainer.game())
            trainer.event({"type": "data", "data": sample(writer)})
            workers = {
                0: [
                    {
                        "lane": 0,
                        "game": writer.game,
                        "root_version": 0,
                        "buffer": writer.data,
                    }
                ]
            }
            trainer.checkpoint(workers)
            restored = Trainer(directory, config, resume=True)
            data = restored.saved_workers[0][0]["buffer"]
            self.assertEqual(restored.replay.games, [])
            self.assertEqual(restored.credit, 0)
            restored.event({"type": "data", "data": data})
            self.assertEqual(restored.credit, 0)
            continued = GameBuffer(data["metadata"]["game"], data)
            restored.event({"type": "data", "data": sample(continued, 2)})
            self.assertEqual(restored.credit, 4)
            self.assertEqual(restored.stats["samples"], 2)
            self.assertEqual(len(data["metadata"]["timeline"]), 2)
            batch = restored.replay.batch(1, np.random.default_rng(1))
            self.assertEqual(len(batch), 1)
            self.assertEqual(int(data["chunks"][0]["steps"][0]), 1)
            self.assertEqual(
                {p.name for p in Path(directory).iterdir()}, {"models", "checkpoint.pt"}
            )


if __name__ == "__main__":
    unittest.main()
