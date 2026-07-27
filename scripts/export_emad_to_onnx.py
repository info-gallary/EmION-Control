#!/usr/bin/env python3
"""Export an EmAD PyTorch checkpoint (or a demo model) to ONNX for the swarm.

Two modes:

1. --demo  : builds and exports a small anomaly-scoring MLP over the agent's
             6 telemetry features (cpu, mem, temp, disk, net_err, auth_fail).
             Needs only `pip install torch`. Perfect for end-to-end demos of
             upload -> signed push -> on-Pi verification -> activation.

2. --checkpoint path/to/model.pt --model-class <import.path.ClassName>
           : loads an EmAD checkpoint (github.com/info-gallary/EmAD, e.g.
             the 1D-CNN or hybrid CNN-VAE) and exports it. You must have the
             EmAD repo on PYTHONPATH so the class can be imported, and pass
             --input-shape matching its expected window, e.g. 1,6,128.

Run where PyTorch is installed (laptop / Jetson) — the RPi5 only ever needs
onnxruntime, never torch.

Examples:
    python scripts/export_emad_to_onnx.py --demo -o models/demo_v1.onnx
    python scripts/export_emad_to_onnx.py --checkpoint EmAD/models/cnn1d_m1.pt \
        --model-class models.cnn1d.CNN1DClassifier --input-shape 1,6,128 \
        -o models/emad_cnn1d_v1.onnx
"""

import argparse
import importlib
from pathlib import Path


def build_demo_model():
    import torch.nn as nn

    class TelemetryScorer(nn.Module):
        """Tiny MLP: 6 normalized telemetry features -> anomaly score 0..1."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(6, 16), nn.ReLU(),
                nn.Linear(16, 8), nn.ReLU(),
                nn.Linear(8, 1), nn.Sigmoid(),
            )

        def forward(self, x):
            return self.net(x)

    m = TelemetryScorer()
    # bias the untrained net so that high feature values => high score,
    # making the demo behave sensibly without a training run
    import torch
    with torch.no_grad():
        m.net[0].weight.abs_()
        m.net[2].weight.abs_()
        m.net[4].weight.abs_()
    return m, (1, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="export a demo telemetry scorer")
    ap.add_argument("--checkpoint", help="EmAD .pt checkpoint path")
    ap.add_argument("--model-class", help="import path of the model class, e.g. models.cnn1d.CNN1D")
    ap.add_argument("--input-shape", default="1,6", help="comma-separated, e.g. 1,6,128")
    ap.add_argument("-o", "--output", default="models/model_v1.onnx")
    args = ap.parse_args()

    import torch

    if args.demo:
        model, shape = build_demo_model()
    else:
        if not (args.checkpoint and args.model_class):
            ap.error("--checkpoint and --model-class are required without --demo")
        shape = tuple(int(x) for x in args.input_shape.split(","))
        mod_path, cls_name = args.model_class.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod_path), cls_name)
        model = cls()
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state))

    model.eval()
    dummy = torch.zeros(*shape)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy, str(out), input_names=["input"],
                      output_names=["score"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}})
    print(f"exported {out} (input shape {shape})")
    print("Upload it in the GUI (Model distribution) and push it to the swarm.")


if __name__ == "__main__":
    main()
