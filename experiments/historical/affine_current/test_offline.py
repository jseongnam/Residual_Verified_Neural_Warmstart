#!/usr/bin/env python3
"""Offline tests that do not require the original PyTorch/server data."""
import tempfile
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run_affine_baseline as target


def fake_archive(success, nf, nd):
    n = len(success)
    return {
        "equation_id": np.arange(n, dtype=np.uint64),
        "success": np.asarray(success, dtype=bool),
        "nf_total_accounted": np.asarray(nf, dtype=float),
        "nd_requested": np.asarray(nd, dtype=float),
    }


def main():
    inp = {
        "spec": {
            "affine_a": np.asarray([2.0, -0.5, 1.0], dtype=np.float32),
            "affine_b": np.asarray([-7.0, -1.0, -1000.0], dtype=np.float32),
        },
        "center": np.zeros(3),
    }
    assert target.operational_affine_center(inp, 0, False, 64.0) == 3.5
    assert target.operational_affine_center(inp, 0, True, 64.0) == 4.0
    assert target.operational_affine_center(inp, 1, False, 64.0) == -2.0
    assert target.operational_affine_center(inp, 2, True, 64.0) == 64.0

    a = fake_archive([1, 1, 0, 0], [4, 5, 6, 7], [2, 3, 4, 5])
    b = fake_archive([1, 0, 1, 0], [3, 5, 4, 8], [1, 3, 2, 6])
    row = target.paired_comparison(a, b, "a", "b", repeats=200, seed=42)
    assert row["A_only_success"] == 1
    assert row["B_only_success"] == 1
    assert row["success_rate_difference"] == 0.0
    assert row["nf_total_difference"] == -0.5
    assert row["nd_difference"] == -0.5

    adjusted = target.holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
    print("offline tests passed")


if __name__ == "__main__":
    main()
