"""
Train & Quantize Compact INT8 Neural GUI-JEPA Policy (Agent 4: model-prep)
==========================================================================
Outputs gui_jepa_int8.bin matching C++ Int8GuiJepaPolicy::deserialize():
  magic "KRPJ" (0x4A50524B), version 1, hidden_dim, num_actions,
  gate(min_score, min_margin, max_norm_entropy, temperature),
  w1 int8 [hidden*128], s1 f32[hidden], b1 f32[hidden],
  w2 int8 [num_actions*hidden], s2 f32[num_actions], b2 f32[num_actions]

Training is pure NumPy (no torch required) on synthetic screen/goal pairs
plus optional JSON dataset ({"goal":..., "labels":[...], "target": idx}).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct

import numpy as np

D = 128
SYNONYM_MAP = {
    "wireless": ("wi-fi", "wifi", "connections", "network"),
    "internet": ("wi-fi", "wifi", "connections", "network"),
    "wifi": ("wi-fi", "connections", "wireless"),
    "preferences": ("settings", "options", "config"),
    "configure": ("settings", "options"),
    "enable": ("toggle", "on", "turn"),
    "turn": ("toggle", "on", "off"),
    "activate": ("toggle", "on"),
    "open": ("launch", "start", "app"),
    "delete": ("remove", "erase", "trash"),
    "pay": ("payment", "confirm", "checkout"),
}


def encode_features(text: str) -> np.ndarray:
    v = np.zeros(D, dtype=np.float32)
    low = text.lower()
    tokens = []
    cur = ""
    for ch in low:
        if ch.isalnum():
            cur += ch
        else:
            if cur:
                tokens.append(cur)
                cur = ""
    if cur:
        tokens.append(cur)
    for tok in tokens:
        h = 2166136261
        for b in tok.encode("utf-8"):
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
        v[h % D] += -1.0 if ((h >> 8) & 1) else 1.0
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                hg = 2166136261
                for b in tok[i:i + 3].encode("utf-8"):
                    hg ^= b
                    hg = (hg * 16777619) & 0xFFFFFFFF
                v[hg % D] += -1.0 if ((hg >> 8) & 1) else 1.0
    n = float(np.linalg.norm(v)) + 1e-8
    return v / n


def make_synthetic_dataset(n_goals: int = 80, seed: int = 2026):
    rng = np.random.default_rng(seed)
    goals_pool = [
        ("Enable Wi-Fi", ["Wi-Fi", "Bluetooth", "Battery", "Display", "Sound"]),
        ("Open Settings", ["Settings", "Camera", "Gallery", "Messages", "Phone"]),
        ("Turn on Bluetooth", ["Bluetooth", "Wi-Fi", "Location", "Hotspot", "Airplane mode"]),
        ("Configure wireless internet", ["Wi-Fi", "Mobile data", "VPN", "Bluetooth", "Display"]),
        ("Launch Camera", ["Camera", "Gallery", "Files", "Clock", "Calculator"]),
        ("Check battery", ["Battery", "Storage", "Display", "Sound", "Network"]),
        ("Delete message", ["Delete", "Archive", "Reply", "Forward", "Cancel"]),
        ("Confirm payment", ["Confirm payment", "Cancel", "Back", "Help", "Details"]),
        ("Turn off airplane mode", ["Airplane mode", "Wi-Fi", "Bluetooth", "Hotspot", "Location"]),
        ("Change display brightness", ["Display", "Brightness", "Sound", "Battery", "Wi-Fi"]),
    ]
    data = []
    for _ in range(n_goals):
        goal, labels = goals_pool[int(rng.integers(0, len(goals_pool)))]
        labels = list(labels)
        rng.shuffle(labels)
        target = int(labels.index(labels[0]))  # placeholder replaced below
        # pick label best matching goal via feature cosine
        g = encode_features(goal)
        sims = [float(np.dot(g, encode_features(l))) for l in labels]
        target = int(np.argmax(sims))
        data.append((goal, labels, target))
    return data


def train_mlp(data, hidden_dim: int = 96, epochs: int = 120, lr: float = 0.05, seed: int = 7):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, 0.08, size=(hidden_dim, D)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = rng.normal(0, 0.08, size=(hidden_dim,)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    # Build regression pairs: label features -> cosine similarity with goal
    X, Y = [], []
    for goal, labels, _ in data:
        g = encode_features(goal)
        for l in labels:
            lf = encode_features(l)
            X.append(lf)
            Y.append(float(np.dot(g, lf)))
    X = np.stack(X)
    Y = np.array(Y, dtype=np.float32)[:, None]
    for epoch in range(epochs):
        z1 = X @ w1.T + b1
        h = np.maximum(z1, 0.0)
        pred = (h @ w2)[:, None] + b2.reshape(1, 1)
        err = pred - Y
        loss = float(np.mean(err ** 2))
        d_pred = 2.0 * err / len(X)
        d_w2 = (h.T @ d_pred).reshape(hidden_dim)
        d_b2 = d_pred.sum(axis=0).reshape(1)
        d_h = d_pred @ w2.reshape(1, -1)
        d_z1 = d_h * (z1 > 0)
        d_w1 = d_z1.T @ X
        d_b1 = d_z1.sum(axis=0)
        w2 -= lr * d_w2
        b2 -= lr * d_b2
        w1 -= lr * d_w1
        b1 -= lr * d_b1
        if epoch == epochs - 1:
            print(f"[train] epochs={epochs} final_mse={loss:.5f}")
    return w1, b1, w2, b2


def quantize_row_int8(mat: np.ndarray):
    max_abs = np.maximum(np.max(np.abs(mat), axis=-1), 1e-6)
    scales = (max_abs / 127.0).astype(np.float32)
    q = np.clip(np.rint(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def calibrate_gate(data, w1, b1, w2, b2, hidden_dim, num_actions):
    # Evaluate margins/entropy on synthetic dataset; choose thresholds preserving >=70% zero-token
    margins, entropies, scores = [], [], []
    for goal, labels, target in data:
        g = encode_features(goal)
        sc = []
        for l in labels:
            lf = encode_features(l)
            dot = float(np.dot(g, lf))
            z1 = w1 @ lf + b1
            h = np.maximum(z1, 0.0)
            neural = float(h @ w2 + b2[0])
            sc.append(0.7 * dot + 0.3 * neural)
        sc = np.array(sc, dtype=np.float32)
        mx = sc.max()
        ex = np.exp(sc - mx)
        p = ex / ex.sum()
        ent = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
        max_ent = math.log(len(sc)) if len(sc) > 1 else 1.0
        srt = np.sort(sc)
        margin = float(srt[-1] - srt[-2]) if len(sc) > 1 else 1.0
        margins.append(margin); entropies.append(ent / max_ent if max_ent > 1e-6 else 0.0); scores.append(float(mx))
    margins = np.array(margins); entropies = np.array(entropies); scores = np.array(scores)
    # Threshold at 30th percentile of margin, 70th percentile of entropy (keeps ~70% Tier-1)
    min_margin = float(np.percentile(margins, 30))
    max_h = float(np.percentile(entropies, 70))
    min_score = float(np.percentile(scores, 5))
    return min_score, min_margin, max_h, 1.0


def serialize_policy(hidden_dim, num_actions, gate, w1q, s1, b1, w2q, s2, b2) -> bytes:
    out = bytearray()
    out += struct.pack("<IIII", 0x4A50524B, 1, hidden_dim, num_actions)
    out += struct.pack("<ffff", *gate)
    out += w1q.astype(np.int8).tobytes()
    out += s1.astype(np.float32).tobytes()
    out += b1.astype(np.float32).tobytes()
    out += w2q.astype(np.int8).tobytes()
    out += s2.astype(np.float32).tobytes()
    out += b2.astype(np.float32).tobytes()
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="prep/fixtures/gui_jepa_int8.bin")
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--actions", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--dataset", default=None, help="Optional JSON list of {goal, labels, target}")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = make_synthetic_dataset(seed=args.seed)

    w1, b1, w2, b2 = train_mlp(data, args.hidden, args.epochs, seed=args.seed)
    w1q, s1 = quantize_row_int8(w1)
    # w2 in C++ is [num_actions, hidden]; row 0 is the scalar scoring head.
    w2_full = np.zeros((args.actions, args.hidden), dtype=np.float32)
    w2_full[0] = w2
    w2q, s2 = quantize_row_int8(w2_full)
    gate = calibrate_gate(data, w1, b1, w2, b2, args.hidden, args.actions)
    blob = serialize_policy(args.hidden, args.actions, gate, w1q, s1, b1, w2q, s2, b2)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(blob)
    print(f"[OK] Trained INT8 GUI-JEPA: hidden={args.hidden} actions={args.actions} "
          f"size={len(blob):,} bytes gate=(min_score={gate[0]:.3f}, min_margin={gate[1]:.3f}, max_H={gate[2]:.3f}) -> {args.out}")


if __name__ == "__main__":
    main()
