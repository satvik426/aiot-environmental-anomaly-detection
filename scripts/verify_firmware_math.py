"""
Verify that the exported Q16 fixed-point integer parameters in firmware/model_int8.h
match the Python Int8 inference path used in scripts/run_pipeline.py.
"""

from pathlib import Path
import re
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from run_pipeline import build_dataset, SEED

ROOT = Path(__file__).resolve().parent.parent
HEADER = (ROOT / "firmware" / "model_int8.h").read_text(encoding="utf-8")


def parse_array(name, dtype):
    m = re.search(rf"{name}\[[^\]]*\]\s*=\s*\{{([^}}]+)\}}", HEADER)
    vals = [dtype(x.strip().rstrip("f")) for x in m.group(1).split(",")]
    return np.array(vals, dtype=dtype)


def parse_scalar(name, dtype):
    m = re.search(rf"{name}\s*=\s*([^;]+);", HEADER)
    return dtype(m.group(1).strip().rstrip("f"))


def main():
    X, y, groups, _ = build_dataset(num_sessions=8)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    _, test_idx = next(gss.split(X, y, groups))
    X_test, y_test = X[test_idx], y[test_idx]

    mean = parse_array("FEAT_MEAN_Q", np.float32)
    std = parse_array("FEAT_STD_Q", np.float32)
    in_scale = parse_scalar("INPUT_SCALE", float)
    m1_q16 = parse_scalar("M1_Q16", int)
    m2_q16 = parse_scalar("M2_Q16", int)

    W1 = parse_array("W1_INT8", np.int32).reshape(9, 24)
    B1 = parse_array("B1_INT32", np.int32)
    W2 = parse_array("W2_INT8", np.int32).reshape(24, 12)
    B2 = parse_array("B2_INT32", np.int32)
    W3 = parse_array("W3_INT8", np.int32).reshape(12, 3)
    B3 = parse_array("B3_INT32", np.int32)

    preds = []
    for row in X_test:
        norm = (row - mean) / std
        q_in = np.clip(np.round(norm / in_scale), -127, 127).astype(np.int32)

        acc1 = np.maximum(0, q_in @ W1 + B1)
        q_a1 = np.clip((acc1.astype(np.int64) * m1_q16 + 32768) >> 16, 0, 127).astype(np.int32)

        acc2 = np.maximum(0, q_a1 @ W2 + B2)
        q_a2 = np.clip((acc2.astype(np.int64) * m2_q16 + 32768) >> 16, 0, 127).astype(np.int32)

        acc3 = q_a2 @ W3 + B3
        preds.append(int(np.argmax(acc3)))

    acc = accuracy_score(y_test, preds)
    print(f"Verified Q16 fixed-point header accuracy on {len(y_test)} unseen samples: {acc:.4f}")
    assert acc >= 0.95, f"Unexpectedly low fixed-point accuracy: {acc}"


if __name__ == "__main__":
    main()
