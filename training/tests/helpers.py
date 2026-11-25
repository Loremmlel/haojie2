import numpy as np


def equal_tree(actual, expected, path="root"):
    if isinstance(expected, np.ndarray):
        if path.endswith((".targets", ".weights")):
            np.testing.assert_allclose(
                actual, expected, rtol=1e-6, atol=1e-7, err_msg=path
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f"{path}: 字段不同")
        for key in expected:
            equal_tree(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise AssertionError(f"{path}: 长度不同")
        for index, (left, right) in enumerate(zip(actual, expected)):
            equal_tree(left, right, f"{path}.{index}")
    elif actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")
