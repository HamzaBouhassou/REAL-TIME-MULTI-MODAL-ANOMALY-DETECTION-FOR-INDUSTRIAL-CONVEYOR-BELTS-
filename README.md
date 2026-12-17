# GPC Smart Detection — Real-Time Multi-Modal Anomaly Detection for Industrial Conveyor Belts

Master's thesis project — **Hamza Bouhassou**, M.Sc. Artificial Intelligence & Data Science, Istanbul Aydin University (2026).

A real-time cyber-physical system for monitoring industrial conveyor belts. Four detection pillars are combined by a rule-based **Fusion Decision Engine** to validate alerts and cut false alarms:

| Pillar | Module | What it does |
|---|---|---|
| **Kinematic** | `pipeline_gpc.py` | Farneback dense optical flow — motion analysis / belt jam detection |
| **Spatial** | `wtconv_sd.py`, `pipeline_gpc.py` | YOLOv11s + WTConv + Scale Dynamic Loss (SD Loss) — belt tears, material accumulation, spillage, surface damage |
| **Latent** | `vae_gpc.py` | Conv-VAE unsupervised anomaly detection (reconstruction error + latent covariance shift) |
| **Semantic** | `pipeline_gpc.py` | BLIP-2 vision-language reasoning — human-readable diagnostic reports |

The result is fused into a single alert decision with a severity level (`JAM_CRITICAL`, `KNOWN_DEFECT`, `POTENTIAL_ANOMALY`, `NORMAL`).

## Key result

- **YOLOv11s + WTConv + SD Loss:** mAP@0.5 **0.933 at 36.9 FPS**, **+3.3% over the baseline** (confirmed by ablation study).
- Real-time FastAPI dashboard with 3D belt view, live MJPEG stream, alert log, and email / Telegram / SMS / push notifications.

## Repository structure

```
appv2/
  server_gpc.py        FastAPI server + real-time dashboard (http://127.0.0.1:8000)
  pipeline_gpc.py      Orchestrates the 4 pillars + fusion decision engine
  vae_gpc.py           Conv-VAE latent anomaly detector
  wtconv_sd.py         WTConv + Scale Dynamic Loss blocks (YOLO11s variant)
  notifier_gpc.py      Email / Telegram / SMS / push notifications
  powerbi_export.py    Session recorder + Power BI table export
  powerbi_push.py      Power BI push-dataset helper
  dashboard_3d.html    3D dashboard UI (Three.js)
  report_template.html Printable diagnostic report template
  vendor/three.min.js  Offline Three.js bundle
  train_wtconv_sd.py   Train the WTConv + SD Loss detector
  train_vae_gpc.py     Train the Conv-VAE
  make_dataset.py      Build YOLO dataset from annotated frames
  eval_variants.py     Ablation evaluation (base / sd / both)
  bench_yolo.py        Inference benchmark
  analyze_tears.py     Tear analysis script
  test_blip.py         BLIP-2 smoke test
  setup_sms.py / setup_powerbi.py / test_notifications.py   Channel setup helpers
  fill_config_from_old.py   Config migration helper
  config_gpc.example.json   Template — copy to config_gpc.json and fill in
  models/              Ablation CSVs, VAE evaluation CSV, calibration JSON
  results/             events.csv, frames.csv, summary.json for 3 demo runs
docs/
  GPC_Thesis_Bouhassou.pdf   Master's thesis
  figures/                   Thesis & result figures (PNG)
```

## Getting started

```bash
python -m venv .venv
# Windows:       .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Model weights** are not stored in git (size). Download from the **Releases** tab of this repository and place them in `appv2/models/`:

   | File | Size | Role |
   |---|---|---|
   | `sd.pt` | ~18 MB | YOLOv11s + WTConv + SD Loss (default detector) |
   | `base.pt` | ~18 MB | Baseline YOLO (ablation) |
   | `both.pt` | ~19 MB | Full variant (ablation) |
   | `vae_gpc.pt` | ~111 MB | Conv-VAE weights |

2. Copy the config template and fill in your own notification channels (all disabled by default):

   ```bash
   cp appv2/config_gpc.example.json appv2/config_gpc.json
   ```

   `config_gpc.json` is git-ignored — never commit real credentials.

3. Put a conveyor video (`.mp4`) in `static_files/` at the repository root, then start the server:

   ```bash
   cd appv2
   python -m uvicorn server_gpc:app --port 8000
   ```

   Open <http://127.0.0.1:8000>.

CLI pipeline (optional, writes to `results/<video-name>/`):

```bash
cd appv2
python pipeline_gpc.py --video ..\static_files\demo.mp4 --yolo models/sd.pt --vae models/vae_gpc.pt
```

## Data and weights notes

- The real cement-plant videos and the labelled dataset are **not published** (industrial confidentiality). Two sample runs (frame/event CSVs + summary JSON) are included in `appv2/results/`; figures are in `docs/figures/`.
- Large model weights (`*.pt`) are attached to **GitHub Releases**. The real notification credentials live only in a local `config_gpc.json`, which is excluded via `.gitignore`.

## Publication

Bouhassou H., Yilmaz R. (2026). *Enhanced Conveyor Belt Defect Detection Using YOLOv11s with WTConv and Scale Dynamic Loss.*
International Research Journal of Modernization in Engineering, Technology and Science (IRJMETS), Vol. 08, Issue 06.
DOI: [10.56726/IRJMETS99823](https://doi.org/10.56726/IRJMETS99823)

## Thesis

[`docs/GPC_Thesis_Bouhassou.pdf`](docs/GPC_Thesis_Bouhassou.pdf) — *Real-Time Multi-Modal Anomaly Detection for Industrial Conveyor Belts*, Istanbul Aydin University, 2026.

## Author

Hamza Bouhassou — [GitHub](https://github.com/HamzaBouhassou) · [LinkedIn](https://www.linkedin.com/in/hamza-bouhassou-3923a6219)
