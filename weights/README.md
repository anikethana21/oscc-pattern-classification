# Model Weights Directory

Trained `.pt` model checkpoints (`~719–737 MB` each, exceeding GitHub's `100 MB` standard file limit) are published as **GitHub Release assets** under tag **`v2.0-flagship-weights`** and reside locally at:

| Model key | Filename | Local Checkpoint Path | Metrics |
|---|---|---|---|
| `127_2_40x` | `model127_2_40X_best.pt` | `models/127.2_dual_scale_p3/outputs_model127_2_40X/weights/model127_2_40X_best.pt` | 95.52% Test Acc · 90.33% Macro-F1 |
| `127_2_20x` | `model127_2_20X_best.pt` | `models/127.2_dual_scale_p3/outputs_model127_2_20X/weights/model127_2_20X_best.pt` | 91.69% Test Acc · 82.02% Macro-F1 |
| `128_dual_native` | `model128_dual_native_best.pt` | `models/128_dual_scale_token_film/outputs_model128_dual_native/weights/model128_dual_native_best.pt` | 94.76% (40X) / 91.14% (20X) Test Acc |
| `127_1_40x` | `model127_1_40X_best.pt` | `models/127.1_dual_scale_val_loss/outputs_model127_1_40X/weights/model127_1_40X_best.pt` | 94.14% Test Acc · 86.45% Macro-F1 |
| `127_1_20x` | `model127_1_20X_best.pt` | `models/127.1_dual_scale_val_loss/outputs_model127_1_20X/weights/model127_1_20X_best.pt` | 92.08% Test Acc · 83.53% Macro-F1 |

Download the `.pt` assets directly from the GitHub Releases page (`https://github.com/anikethana21/oscc-pattern-classification/releases/tag/v2.0-flagship-weights`) or use `inference/export_model.py` to export TorchScript bundles (`weights/*.ts`).
