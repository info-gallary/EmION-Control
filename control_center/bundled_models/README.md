# Bundled models (installed automatically on the GS's first start)

| file | what | made by |
|---|---|---|
| `emad_cnn1d_m1.onnx` | EmAD 1D-CNN anomaly detector, ESA Mission 1 (275 features × 50 window, 6 classes), registered as `emad-m1-v1` and deployed to every satellite | `scripts/export_emad_real.py` from EmAD `cnn1d_anomaly.pt` |
| `emad_replay.npz` | ESA Mission-1 telemetry replay (nominal + thermal-anomaly segments) the satellites stream through EmAD | `scripts/export_emad_real.py` from EmAD `preprocessed_dataset.csv` |
| `emrl_actor_k16.onnx` | EmRL contact-attention PPO actor (K = 16), the GS routing policy | `scripts/export_emrl_to_onnx.py` from EmRL `checkpoints/final/emrl_main_k16.pt` |
| `emrl_tle_ft_k16.onnx` | EmRL fine-tuned on real TLE contact plans (optional: `EMION_EMRL_MODEL=emrl_tle_ft_k16.onnx`) | same script, TLE fine-tune checkpoint |

`control_center/bootstrap.py` copies these into `models/` and registers EmAD when `models/`
has no active model yet. Models uploaded later through the Ops console take precedence.
