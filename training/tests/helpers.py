from collections import Counter

import numpy as np
import torch

from training.haojie.model import ModelConfig, Network
from training.haojie.native import RELATION_WIDTH
from training.haojie.runtime.compute import Compute
from training.haojie.runtime.config import Config


def tiny_config(width=16, layers=1, heads=4, expansion=2):
    return ModelConfig(width=width, layers=layers, heads=heads, expansion=expansion)


def legacy_inputs(weights, version="architecture_v9"):
    if version == "architecture_v93":
        return {version if k == Network.architecture_key else k: v for k, v in weights.items()}
    sizes = {"action.weight": 26, "local_policy.action.weight": 26, "relations.0.weight": 8}
    return {version if k == Network.architecture_key else k: v[:, :sizes[k]] if k in sizes else v
            for k, v in weights.items() if k not in Network.additions
            and not (version == "architecture_v9" and k.startswith("local_policy."))}


def empty_bundle(n=3):
    return (
        np.zeros((n, 128), np.float32),
        np.zeros((0, 128), np.float32),
        np.zeros(0, np.int32),
        np.zeros((n, n, RELATION_WIDTH), np.float32),
        np.zeros((n, 3), np.int32),
        np.zeros((0, 3), np.int32),
    )


def make_compute(weights=None, device="cpu", width=32, layers=1):
    compute = Compute()
    compute.config = Config(device=device)
    compute.stats = Counter()
    if weights is None:
        weights = Network(tiny_config(width=width, layers=layers)).state_dict()
    compute.initialize_network(device, weights)
    return compute


def tiny_snapshot():
    compute = make_compute(width=16)
    return dict(model=compute.model.state_dict(), optimizer=compute.optimizer_snapshot(),
                weights={}, torch_rng=torch.get_rng_state(), cuda_rng=None)


def tiny_trainer_config(**overrides):
    defaults = dict(
        width=16, layers=1, heads=4,
        device="cpu",
        workers=1,
        games_per_worker=1,
        simulations=1,
        slow_search_fraction=1,
        chunk_commands=1,
        evaluation_seconds=0,
        history_evaluation_games=0,
    )
    defaults.update(overrides)
    return Config(**defaults)


def equal_tree(actual, expected, path="root", *, exact=False):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(expected, np.ndarray):
        if not exact and path.endswith((".targets", ".weights")):
            np.testing.assert_allclose(
                actual, expected, rtol=1e-6, atol=1e-7, err_msg=path
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f"{path}: 字段不同")
        for key in expected:
            equal_tree(actual[key], expected[key], f"{path}.{key}", exact=exact)
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise AssertionError(f"{path}: 长度不同")
        for index, (left, right) in enumerate(zip(actual, expected)):
            equal_tree(left, right, f"{path}.{index}", exact=exact)
    elif actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")
