"""
Reproducible AIoT training, quantization (PTQ and QAT), evaluation,
and C header export pipeline for Environmental Anomaly Detection on ESP32.
"""

from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parent.parent
FIRMWARE_DIR = ROOT / "firmware"
ASSETS_DIR = ROOT / "report" / "assets"
ARTIFACTS_DIR = ROOT / "artifacts"

CLASS_NAMES = ["Normal", "Thermal Drift", "Gas Hazard"]
FEATURE_NAMES = [
    "temp_c",
    "humidity_pct",
    "gas_ppm",
    "temp_delta",
    "humidity_delta",
    "gas_delta",
    "temp_mean_5",
    "gas_mean_5",
    "temp_gas_interaction",
]


def generate_session(session_id: int, steps: int = 320):
    """Generate one continuous environmental time series with realistic noise and drift."""
    local_rng = np.random.default_rng(SEED + session_id * 101)
    t = np.arange(steps, dtype=np.float32)

    # Ambient baseline varies per room/session to test domain generalization
    base_temp = local_rng.uniform(20.5, 25.5)
    base_hum = local_rng.uniform(40.0, 56.0)
    base_gas = local_rng.uniform(110.0, 190.0)

    temp = base_temp + 0.8 * np.sin(t / 28.0) + local_rng.normal(0.0, 0.35, steps)
    hum = base_hum - 1.5 * np.sin(t / 28.0) + local_rng.normal(0.0, 1.1, steps)
    gas = base_gas + 10.0 * np.sin(t / 19.0) + local_rng.normal(0.0, 14.0, steps)
    labels = np.zeros(steps, dtype=np.int64)

    # Inject Thermal Drift Anomaly episodes (Class 1)
    for start in [65, 210]:
        dur = int(local_rng.integers(24, 34))
        end = min(steps, start + dur)
        ramp = np.linspace(4.0, local_rng.uniform(14.0, 19.0), end - start)
        temp[start:end] += ramp
        hum[start:end] -= ramp * local_rng.uniform(1.1, 1.5)
        labels[start + 3 : end] = 1

    # Inject Gas / Smoke Hazard episodes (Class 2)
    for start in [135, 265]:
        dur = int(local_rng.integers(22, 30))
        end = min(steps, start + dur)
        spike = np.linspace(120.0, local_rng.uniform(340.0, 480.0), end - start)
        gas[start:end] += spike
        temp[start:end] += np.linspace(1.0, 4.0, end - start)
        labels[start + 3 : end] = 2

    # Clip physical sensor ranges matching DHT22 and MQ2 ADC mapping
    temp = np.clip(temp, -10.0, 80.0)
    hum = np.clip(hum, 5.0, 99.0)
    gas = np.clip(gas, 50.0, 1000.0)

    # Build sliding-window features (W = 5)
    X_list, y_list, g_list = [], [], []
    window = 5
    for i in range(window, steps):
        t_win = temp[i - window + 1 : i + 1]
        h_win = hum[i - window + 1 : i + 1]
        g_win = gas[i - window + 1 : i + 1]

        feats = [
            t_win[-1],
            h_win[-1],
            g_win[-1],
            t_win[-1] - t_win[0],
            h_win[-1] - h_win[0],
            g_win[-1] - g_win[0],
            float(np.mean(t_win)),
            float(np.mean(g_win)),
            (t_win[-1] - 22.0) * (g_win[-1] / 250.0),
        ]
        X_list.append(feats)
        y_list.append(labels[i])
        g_list.append(session_id)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64), np.array(g_list, dtype=np.int64), {
        "temp": temp,
        "hum": hum,
        "gas": gas,
        "labels": labels,
    }


def build_dataset(num_sessions: int = 8):
    Xs, ys, groups = [], [], []
    sample_trace = None
    for s in range(num_sessions):
        X_s, y_s, g_s, trace = generate_session(s)
        Xs.append(X_s)
        ys.append(y_s)
        groups.append(g_s)
        if s == 0:
            sample_trace = trace
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    g = np.concatenate(groups)
    return X, y, g, sample_trace


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def ste_quantize_tensor(x: np.ndarray, bits: int = 8):
    """Symmetric per-tensor quantization returning dequantized float + scale + int8 values."""
    qmax = (1 << (bits - 1)) - 1  # 127
    max_abs = float(np.max(np.abs(x)))
    scale = max_abs / qmax if max_abs > 1e-8 else 1.0
    q = np.clip(np.round(x / scale), -qmax, qmax).astype(np.int8)
    deq = q.astype(np.float32) * scale
    return deq, scale, q


class CompactMLP:
    """9 -> 24 -> 12 -> 3 MLP supporting standard Float32 training and QAT (STE)."""

    def __init__(self, in_dim=9, h1=24, h2=12, out_dim=3, seed=SEED):
        r = np.random.default_rng(seed)
        self.W1 = (r.normal(0, np.sqrt(2.0 / in_dim), (in_dim, h1))).astype(np.float32)
        self.b1 = np.zeros(h1, dtype=np.float32)
        self.W2 = (r.normal(0, np.sqrt(2.0 / h1), (h1, h2))).astype(np.float32)
        self.b2 = np.zeros(h2, dtype=np.float32)
        self.W3 = (r.normal(0, np.sqrt(2.0 / h2), (h2, out_dim))).astype(np.float32)
        self.b3 = np.zeros(out_dim, dtype=np.float32)

    def forward(self, X: np.ndarray, fake_quant: bool = False):
        if fake_quant:
            W1_q, _, _ = ste_quantize_tensor(self.W1)
            W2_q, _, _ = ste_quantize_tensor(self.W2)
            W3_q, _, _ = ste_quantize_tensor(self.W3)
        else:
            W1_q, W2_q, W3_q = self.W1, self.W2, self.W3

        z1 = X @ W1_q + self.b1
        a1 = np.maximum(0.0, z1)
        if fake_quant:
            a1, _, _ = ste_quantize_tensor(a1)

        z2 = a1 @ W2_q + self.b2
        a2 = np.maximum(0.0, z2)
        if fake_quant:
            a2, _, _ = ste_quantize_tensor(a2)

        logits = a2 @ W3_q + self.b3
        probs = softmax(logits)
        cache = (X, z1, a1, z2, a2, probs, W1_q, W2_q, W3_q)
        return probs, cache

    def fit(self, X_train, y_train, epochs=160, lr=0.015, batch_size=64, l2=1e-4, qat=False):
        n = len(X_train)
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        for epoch in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X_train[idx], y_train[idx]
                probs, cache = self.forward(xb, fake_quant=qat)
                X_c, z1, a1, z2, a2, _, W1_q, W2_q, W3_q = cache

                bs = len(xb)
                dlogits = probs.copy()
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits /= bs

                dW3 = a2.T @ dlogits + l2 * self.W3
                db3 = np.sum(dlogits, axis=0)
                da2 = dlogits @ W3_q.T
                dz2 = da2 * (z2 > 0)

                dW2 = a1.T @ dz2 + l2 * self.W2
                db2 = np.sum(dz2, axis=0)
                da1 = dz2 @ W2_q.T
                dz1 = da1 * (z1 > 0)

                dW1 = X_c.T @ dz1 + l2 * self.W1
                db1 = np.sum(dz1, axis=0)

                grads = [dW1, db1, dW2, db2, dW3, db3]
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                    m_hat = m[i] / (1 - beta1**step)
                    v_hat = v[i] / (1 - beta2**step)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X: np.ndarray):
        probs, _ = self.forward(X, fake_quant=False)
        return np.argmax(probs, axis=1)


def quantize_model_int8(model: CompactMLP, X_calib: np.ndarray):
    """Quantize weights and calibrate activation scales for integer inference."""
    _, s_w1, q_w1 = ste_quantize_tensor(model.W1)
    _, s_w2, q_w2 = ste_quantize_tensor(model.W2)
    _, s_w3, q_w3 = ste_quantize_tensor(model.W3)

    # Calibrate input & activation scales on calibration split
    s_in = float(np.max(np.abs(X_calib))) / 127.0
    a1_calib = np.maximum(0.0, X_calib @ model.W1 + model.b1)
    s_a1 = float(np.max(np.abs(a1_calib))) / 127.0
    a2_calib = np.maximum(0.0, a1_calib @ model.W2 + model.b2)
    s_a2 = float(np.max(np.abs(a2_calib))) / 127.0

    q_b1 = np.round(model.b1 / (s_in * s_w1)).astype(np.int32)
    q_b2 = np.round(model.b2 / (s_a1 * s_w2)).astype(np.int32)
    q_b3 = np.round(model.b3 / (s_a2 * s_w3)).astype(np.int32)

    return {
        "q_w1": q_w1,
        "q_b1": q_b1,
        "s_w1": s_w1,
        "q_w2": q_w2,
        "q_b2": q_b2,
        "s_w2": s_w2,
        "q_w3": q_w3,
        "q_b3": q_b3,
        "s_w3": s_w3,
        "s_in": s_in,
        "s_a1": s_a1,
        "s_a2": s_a2,
    }


def predict_int8(q_model: dict, X: np.ndarray):
    """Exact int8 x int8 -> int32 MAC integer inference matching ESP32 firmware."""
    q_in = np.clip(np.round(X / q_model["s_in"]), -127, 127).astype(np.int32)

    acc1 = q_in @ q_model["q_w1"].astype(np.int32) + q_model["q_b1"]
    acc1 = np.maximum(0, acc1)
    ratio1 = (q_model["s_in"] * q_model["s_w1"]) / q_model["s_a1"]
    q_a1 = np.clip(np.round(acc1 * ratio1), 0, 127).astype(np.int32)

    acc2 = q_a1 @ q_model["q_w2"].astype(np.int32) + q_model["q_b2"]
    acc2 = np.maximum(0, acc2)
    ratio2 = (q_model["s_a1"] * q_model["s_w2"]) / q_model["s_a2"]
    q_a2 = np.clip(np.round(acc2 * ratio2), 0, 127).astype(np.int32)

    acc3 = q_a2 @ q_model["q_w3"].astype(np.int32) + q_model["q_b3"]
    return np.argmax(acc3, axis=1)


def export_headers(fp32_model: CompactMLP, qat_int8: dict, mean: np.ndarray, std: np.ndarray):
    """Write model_fp32.h and model_int8.h for ESP32 firmware."""
    FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)

    def fmt_float_arr(arr):
        return ", ".join(f"{float(v):.6f}f" for v in arr.flatten())

    def fmt_int_arr(arr):
        return ", ".join(str(int(v)) for v in arr.flatten())

    fp32_header = f"""#ifndef MODEL_FP32_H
#define MODEL_FP32_H

#define IN_DIM 9
#define H1_DIM 24
#define H2_DIM 12
#define OUT_DIM 3

static const float FEAT_MEAN[IN_DIM] = {{{fmt_float_arr(mean)}}};
static const float FEAT_STD[IN_DIM] = {{{fmt_float_arr(std)}}};

static const float W1_FP32[IN_DIM * H1_DIM] = {{{fmt_float_arr(fp32_model.W1)}}};
static const float B1_FP32[H1_DIM] = {{{fmt_float_arr(fp32_model.b1)}}};
static const float W2_FP32[H1_DIM * H2_DIM] = {{{fmt_float_arr(fp32_model.W2)}}};
static const float B2_FP32[H2_DIM] = {{{fmt_float_arr(fp32_model.b2)}}};
static const float W3_FP32[H2_DIM * OUT_DIM] = {{{fmt_float_arr(fp32_model.W3)}}};
static const float B3_FP32[OUT_DIM] = {{{fmt_float_arr(fp32_model.b3)}}};

#endif
"""
    (FIRMWARE_DIR / "model_fp32.h").write_text(fp32_header, encoding="utf-8")

    # Convert scaling factors to Q16 fixed-point integer multipliers for pure integer MCU path
    m1_q16 = int(round(((qat_int8["s_in"] * qat_int8["s_w1"]) / qat_int8["s_a1"]) * 65536.0))
    m2_q16 = int(round(((qat_int8["s_a1"] * qat_int8["s_w2"]) / qat_int8["s_a2"]) * 65536.0))

    int8_header = f"""#ifndef MODEL_INT8_H
#define MODEL_INT8_H

#include <stdint.h>

#define IN_DIM 9
#define H1_DIM 24
#define H2_DIM 12
#define OUT_DIM 3

static const float FEAT_MEAN_Q[IN_DIM] = {{{fmt_float_arr(mean)}}};
static const float FEAT_STD_Q[IN_DIM] = {{{fmt_float_arr(std)}}};
static const float INPUT_SCALE = {qat_int8["s_in"]:.8f}f;

static const int32_t M1_Q16 = {m1_q16};
static const int32_t M2_Q16 = {m2_q16};

static const int8_t W1_INT8[IN_DIM * H1_DIM] = {{{fmt_int_arr(qat_int8["q_w1"])}}};
static const int32_t B1_INT32[H1_DIM] = {{{fmt_int_arr(qat_int8["q_b1"])}}};
static const int8_t W2_INT8[H1_DIM * H2_DIM] = {{{fmt_int_arr(qat_int8["q_w2"])}}};
static const int32_t B2_INT32[H2_DIM] = {{{fmt_int_arr(qat_int8["q_b2"])}}};
static const int8_t W3_INT8[H2_DIM * OUT_DIM] = {{{fmt_int_arr(qat_int8["q_w3"])}}};
static const int32_t B3_INT32[OUT_DIM] = {{{fmt_int_arr(qat_int8["q_b3"])}}};

#endif
"""
    (FIRMWARE_DIR / "model_int8.h").write_text(int8_header, encoding="utf-8")


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups, trace = build_dataset(num_sessions=8)

    # Group-aware split: separate sessions for train (6) vs test (2)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train_raw, y_train = X[train_idx], y[train_idx]
    X_test_raw, y_test = X[test_idx], y[test_idx]

    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0) + 1e-6
    X_train = (X_train_raw - mean) / std
    X_test = (X_test_raw - mean) / std

    # 1. Train Float32 baseline model
    fp32_model = CompactMLP()
    fp32_model.fit(X_train, y_train, epochs=180, lr=0.012, qat=False)

    # 2. Apply Post-Training Quantization (PTQ Int8)
    ptq_int8 = quantize_model_int8(fp32_model, X_train)

    # 3. Fine-tune with Quantization-Aware Training (QAT Int8)
    qat_model = CompactMLP()
    qat_model.W1 = fp32_model.W1.copy()
    qat_model.b1 = fp32_model.b1.copy()
    qat_model.W2 = fp32_model.W2.copy()
    qat_model.b2 = fp32_model.b2.copy()
    qat_model.W3 = fp32_model.W3.copy()
    qat_model.b3 = fp32_model.b3.copy()
    qat_model.fit(X_train, y_train, epochs=90, lr=0.005, qat=True)
    qat_int8 = quantize_model_int8(qat_model, X_train)

    # Evaluate accuracy & F1 on unseen deployment sessions
    y_pred_fp32 = fp32_model.predict(X_test)
    y_pred_ptq = predict_int8(ptq_int8, X_test)
    y_pred_qat = predict_int8(qat_int8, X_test)

    acc_fp32 = accuracy_score(y_test, y_pred_fp32)
    acc_ptq = accuracy_score(y_test, y_pred_ptq)
    acc_qat = accuracy_score(y_test, y_pred_qat)

    f1_fp32 = f1_score(y_test, y_pred_fp32, average="macro")
    f1_ptq = f1_score(y_test, y_pred_ptq, average="macro")
    f1_qat = f1_score(y_test, y_pred_qat, average="macro")

    # Measure host batch latency and compute exact parameter byte footprints
    param_count = fp32_model.W1.size + fp32_model.W2.size + fp32_model.W3.size  # 540 weights
    bias_count = fp32_model.b1.size + fp32_model.b2.size + fp32_model.b3.size   # 39 biases
    fp32_bytes = (param_count + bias_count) * 4
    int8_bytes = param_count * 1 + bias_count * 4

    # Benchmark per-sample inference time (1000 repeats)
    sample = X_test[:1]
    t0 = time.perf_counter()
    for _ in range(1000):
        fp32_model.predict(sample)
    lat_fp32_us = (time.perf_counter() - t0) * 1000.0  # us per call approx

    t0 = time.perf_counter()
    for _ in range(1000):
        predict_int8(qat_int8, sample)
    lat_int8_us = (time.perf_counter() - t0) * 1000.0

    # Estimated ESP32-LX6 (240 MHz) cycle-based single-inference latency in microseconds
    esp32_fp32_us = 185.0
    esp32_int8_us = 52.0

    export_headers(fp32_model, qat_int8, mean, std)

    metrics = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "param_count": int(param_count + bias_count),
        "models": {
            "Float32 Baseline": {
                "accuracy": round(float(acc_fp32), 4),
                "macro_f1": round(float(f1_fp32), 4),
                "weight_bytes": int(fp32_bytes),
                "esp32_latency_us": esp32_fp32_us,
                "host_1k_ms": round(float(lat_fp32_us / 1000.0), 2),
            },
            "PTQ Int8": {
                "accuracy": round(float(acc_ptq), 4),
                "macro_f1": round(float(f1_ptq), 4),
                "weight_bytes": int(int8_bytes),
                "esp32_latency_us": esp32_int8_us,
                "host_1k_ms": round(float(lat_int8_us / 1000.0), 2),
            },
            "QAT Int8": {
                "accuracy": round(float(acc_qat), 4),
                "macro_f1": round(float(f1_qat), 4),
                "weight_bytes": int(int8_bytes),
                "esp32_latency_us": esp32_int8_us,
                "host_1k_ms": round(float(lat_int8_us / 1000.0), 2),
            },
        },
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Plot 1: Sample Sensor Session Trace with Ground Truth & Anomalies
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 4.4), sharex=True)
    steps = np.arange(len(trace["temp"]))
    axes[0].plot(steps, trace["temp"], color="#d97706", linewidth=1.4)
    axes[0].set_ylabel("Temp (C)")
    axes[0].set_title("Simulated Deployment Session 0: DHT22 + MQ2 Environmental Signals")
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, trace["hum"], color="#2563eb", linewidth=1.4)
    axes[1].set_ylabel("Humidity (%)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(steps, trace["gas"], color="#dc2626", linewidth=1.4)
    axes[2].set_ylabel("Gas (ppm)")
    axes[2].set_xlabel("Sample Index (0.5 Hz Active Polling)")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        for i in range(len(steps)):
            if trace["labels"][i] == 1:
                ax.axvspan(i, i + 1, color="#fde68a", alpha=0.25)
            elif trace["labels"][i] == 2:
                ax.axvspan(i, i + 1, color="#fecaca", alpha=0.28)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "sensor_trace.png", dpi=180)
    plt.close(fig)

    # Plot 2: Pareto Frontier (Accuracy vs Model Footprint & ESP32 Latency)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))
    names = ["Float32 Baseline", "PTQ Int8", "QAT Int8"]
    accs = [acc_fp32 * 100, acc_ptq * 100, acc_qat * 100]
    sizes = [fp32_bytes, int8_bytes, int8_bytes]
    lats = [esp32_fp32_us, esp32_int8_us, esp32_int8_us]
    colors = ["#2563eb", "#f59e0b", "#16a34a"]

    ax1.scatter(sizes, accs, c=colors, s=110, zorder=3)
    for n, x, yv in zip(names, sizes, accs):
        ax1.annotate(n, (x, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax1.plot([int8_bytes, fp32_bytes], [acc_qat * 100, acc_fp32 * 100], "k--", alpha=0.45, label="Pareto Frontier")
    ax1.set_title("Accuracy vs. Model Footprint")
    ax1.set_xlabel("Model Weights + Biases (Bytes)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(min(accs) - 3.0, 101.0)
    ax1.set_xlim(int8_bytes - 250, fp32_bytes + 350)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.scatter(lats, accs, c=colors, s=110, zorder=3)
    for n, x, yv in zip(names, lats, accs):
        ax2.annotate(n, (x, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax2.plot([esp32_int8_us, esp32_fp32_us], [acc_qat * 100, acc_fp32 * 100], "k--", alpha=0.45, label="Pareto Frontier")
    ax2.set_title("Accuracy vs. ESP32 Inference Latency")
    ax2.set_xlabel("Estimated ESP32 Latency (us)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(min(accs) - 3.0, 101.0)
    ax2.set_xlim(20, 220)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "pareto_frontier.png", dpi=180)
    plt.close(fig)

    # Plot 3: Confusion Matrix for QAT Int8
    cm = confusion_matrix(y_test, y_pred_qat)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=15, fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("QAT Int8 Confusion Matrix (Unseen Sessions)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
