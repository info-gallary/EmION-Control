#!/usr/bin/env python3
"""Export the real EmAD Mission-1 1D-CNN to ONNX + build the ESA replay file.

Inputs (from the EmAD repo, Git LFS objects):
  EmAD/cnn1d_anomaly.pt          trained 1D-CNN state_dict (Mission 1)
  EmAD/preprocessed_dataset.csv  ESA Mission 1, 21,600 rows x 275 features

Outputs:
  <out>/emad_cnn1d_m1.onnx  input [1, 275, 50] -> logits [1, 6]; ONNX metadata
                            carries class names / nominal classes / window so
                            the Pi agent can turn logits into an anomaly score.
  <out>/emad_replay.npz     rows 0..REPLAY_ROWS of the ESA telemetry (float16)
                            with true labels and window-end indices for the
                            nominal track and the Thermal-anomaly track.

The CNN class below is copied verbatim from EmAD/train_cnn1d.py (that file
imports sklearn/seaborn at module level, which we do not need here).

Usage (from EmION-Control/):
  python scripts/export_emad_real.py --emad ../EmAD --out models
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WINDOW = 50
CLASS_NAMES = ["Normal", "Communication", "Power", "Thermal",
               "Software", "Rare-Event", "Comm-Gap", "Unknown"]
NOMINAL = [0, 5]          # Normal + Rare Nominal Event (EmAD class table)
REPLAY_ROWS = 2000        # Normal 0-450, Thermal 451-883, Normal 884-1242, Rare-Event after
STEP = 3                  # rows advanced per agent telemetry tick


class Res1D(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        p = k // 2
        self.n = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=p, bias=False), nn.BatchNorm1d(ch), nn.GELU(),
            nn.Conv1d(ch, ch, k, padding=p, bias=False), nn.BatchNorm1d(ch))
        self.a = nn.GELU()

    def forward(self, x):
        return self.a(x + self.n(x))


class CNN1D(nn.Module):
    def __init__(self, nf, nc, dr=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(nf, 64, 7, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU())
        self.s1 = nn.Sequential(Res1D(64), Res1D(64))
        self.d1 = nn.Sequential(nn.Conv1d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(128), nn.GELU())
        self.s2 = nn.Sequential(Res1D(128), Res1D(128))
        self.d2 = nn.Sequential(nn.Conv1d(128, 256, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(256), nn.GELU())
        self.s3 = nn.Sequential(Res1D(256), Res1D(256))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.GELU(), nn.Dropout(dr), nn.Linear(128, nc))

    def forward(self, x):
        x = self.stem(x); x = self.d1(self.s1(x)); x = self.d2(self.s2(x)); x = self.s3(x)
        return self.head(self.pool(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emad", default="../EmAD", help="path to the EmAD repo")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    emad, out = Path(args.emad), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- model -------------------------------------------------------------
    state = torch.load(emad / "cnn1d_anomaly.pt", map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    nf = state["stem.0.weight"].shape[1]
    nc = state["head.4.weight"].shape[0]
    model = CNN1D(nf, nc)
    model.load_state_dict(state)
    model.eval()
    onnx_path = out / "emad_cnn1d_m1.onnx"
    torch.onnx.export(model, torch.zeros(1, nf, WINDOW), str(onnx_path),
                      input_names=["window"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    import onnx
    m = onnx.load(str(onnx_path))
    meta = {"emad_model": "EmAD 1D-CNN (ESA Mission 1)",
            "emad_classes": json.dumps(CLASS_NAMES[:nc]),
            "emad_nominal": json.dumps(NOMINAL),
            "emad_window": str(WINDOW), "emad_n_features": str(nf)}
    for k, v in meta.items():
        e = m.metadata_props.add(); e.key, e.value = k, v
    onnx.save(m, str(onnx_path))
    print(f"exported {onnx_path}  ({onnx_path.stat().st_size/1e6:.1f} MB, "
          f"{nf} features x {WINDOW} steps -> {nc} classes)")

    # ---- replay data -------------------------------------------------------
    import pandas as pd
    df = pd.read_csv(emad / "preprocessed_dataset.csv", index_col="timestamp",
                     nrows=REPLAY_ROWS)
    fc = [c for c in df.columns if c not in ("label", "class_name")]
    assert len(fc) == nf, (len(fc), nf)
    X = df[fc].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)
    nominal_ends, anomaly_ends = [], []
    for e in range(WINDOW - 1, len(y)):
        seg = y[e - WINDOW + 1:e + 1]
        if np.isin(seg, NOMINAL).all():
            nominal_ends.append(e)
        elif (~np.isin(seg, NOMINAL)).all():
            anomaly_ends.append(e)
    np.savez_compressed(out / "emad_replay.npz", X=X.astype(np.float16), y=y.astype(np.int8),
                        nominal_ends=np.array(nominal_ends, np.int32),
                        anomaly_ends=np.array(anomaly_ends, np.int32),
                        class_names=np.array(CLASS_NAMES[:nc]), window=WINDOW, step=STEP)
    print(f"replay {out/'emad_replay.npz'}: {len(y)} ESA rows, "
          f"{len(nominal_ends)} nominal windows, {len(anomaly_ends)} anomaly windows")

    # ---- sanity check with onnxruntime ------------------------------------
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    def score(e):
        w = X[e - WINDOW + 1:e + 1].T[None].astype(np.float32)
        lg = sess.run(None, {"window": w})[0][0]
        p = np.exp(lg - lg.max()); p /= p.sum()
        return 1 - p[[i for i in NOMINAL if i < nc]].sum()
    for name, ends in (("nominal", nominal_ends[::STEP]), ("thermal", anomaly_ends[::STEP])):
        sc = np.array([score(e) for e in ends])
        print(f"  {name:8s} windows={len(sc):4d}  mean score={sc.mean():.3f}  "
              f">=0.6: {np.mean(sc >= 0.6)*100:5.1f}%  >=0.85: {np.mean(sc >= 0.85)*100:5.1f}%")


if __name__ == "__main__":
    main()
