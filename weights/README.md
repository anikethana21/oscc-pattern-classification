# Model Weights Directory

Trained `.pt` model checkpoints (`>100 MB` each) are excluded from standard Git pushes (`.gitignore`), while live training outputs reside in:

- **Model 127.1 (40X, Best Ep 1 / ES Ep 3, 94.14% Test Acc):**
  `models/127.1_dual_scale_val_loss/outputs_model127_1_40X/weights/model127_1_40X_best.pt`
- **Model 127.1 (20X, Best Ep 8 / ES Ep 10, 92.08% Test Acc):**
  `models/127.1_dual_scale_val_loss/outputs_model127_1_20X/weights/model127_1_20X_best.pt`
- **Model 128 Dual-Native (40X 94.76% / 20X 91.14% Fused Test Acc):**
  `models/128_dual_scale_token_film/outputs_model128_dual_native/weights/model128_dual_native_best.pt`

Use `inference/export_model.py` to export TorchScript bundles (`weights/*.ts`) or copy checkpoints locally into `weights/`.
