#!/usr/bin/env python3
"""Export the EmRL contact-attention PPO actor to ONNX for the Ground Station.

The GS then needs only onnxruntime + numpy (no torch) to run the real EmRL
policy. Output: logits over K+2 actions (K contacts, hold, drop); the action
mask is applied by control_center/emrl_router.py.

Usage (from EmION-Control/):
  python scripts/export_emrl_to_onnx.py --emrl ../EmRL \
      --checkpoint checkpoints/final/emrl_main_k16.pt --out models/emrl_actor_k16.onnx
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emrl", default="../EmRL")
    ap.add_argument("--checkpoint", default="checkpoints/final/emrl_main_k16.pt")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out", default="models/emrl_actor_k16.onnx")
    args = ap.parse_args()

    emrl = Path(args.emrl).resolve()
    sys.path.insert(0, str(emrl / "src" / "agents"))
    from networks import CAPPONetwork, GLOBAL_FEATURES, CONTACT_FEATURES  # noqa: E402

    ckpt = torch.load(emrl / args.checkpoint, map_location="cpu", weights_only=False)
    net = CAPPONetwork()
    net.load_state_dict(ckpt["network_state"])
    net.eval()

    class ActorLogits(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.actor = n.actor

        def forward(self, obs):
            g, c = self.actor.backbone(obs)
            contact = (g.unsqueeze(1) @ c.transpose(1, 2)).squeeze(1) / self.actor.scale
            return torch.cat([contact, self.actor.extra_head(g)], dim=-1)

    wrap = ActorLogits(net).eval()
    obs_dim = GLOBAL_FEATURES + args.k * CONTACT_FEATURES
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, obs_dim)
    torch.onnx.export(wrap, dummy, str(out), input_names=["obs"], output_names=["logits"],
                      opset_version=17, dynamo=False)

    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = wrap(dummy).numpy()
    got = sess.run(None, {"obs": dummy.numpy()})[0]
    print(f"exported {out} (obs {obs_dim} -> {args.k + 2} logits), "
          f"max |torch - onnx| = {np.abs(ref - got).max():.2e}")


if __name__ == "__main__":
    main()
