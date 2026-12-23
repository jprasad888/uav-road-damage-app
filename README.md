# UAV Road Damage Detector (Flask app)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/jprasad888/uav-road-damage-app?quickstart=1)

MSc Data Science project, University of Roehampton (R Jyothi Prasad).
A small web app that finds six types of road damage in **top-down drone images**
(LC longitudinal crack, TC transverse crack, OC oblique crack, AC alligator crack, RP repair, PH pothole)
using an **RT-DETR-L** model fine-tuned on **UAV-PDD2023** (Yan & Zhang, 2023, CC BY 4.0).

> **What it is for:** a research prototype that helps a person decide which drone images to inspect first.
> Validation mAP@0.5 is about 0.31 and it misses most potholes. It is **not** a replacement for a road engineer.

```
browser  --HTTP POST image-->  Flask route (app.py)  -->  inference module (inference.py)  -->  RT-DETR-L model (model/best.pt)
         <--HTML / JSON-------                       <--  detections + confidence + annotated image
```

## Folder layout

| Path | What it is |
|---|---|
| `app.py` | Flask routes: `/` (upload form), `/predict` (HTML result), `/api/predict` (JSON), `/sample/<name>`, `/health` |
| `inference.py` | Loads the model once; decodes and validates images; runs prediction; draws boxes |
| `model/best.pt` | Fine-tuned RT-DETR-L weights exported from Colab (GitHub Release [v1.0](https://github.com/jprasad888/uav-road-damage-app/releases/tag/v1.0)) |
| `model/model_config.json` | Architecture, class codes and names, input size 640, confidence threshold 0.25, validation scores, versions |
| `model/labels.txt` | Class index → code → name |
| `templates/` | HTML pages |
| `static/samples/` | Example images (3 unseen web images and 1 validation image) and their licences (`SOURCES.md`) |
| `tests/test_app.py` | Automatic tests (valid and invalid inputs) |
| `scripts/cpu_timing.py` | Times one prediction on your CPU |
| `Start UAV Detector.bat`, `start_app.ps1`, `stop_app.ps1` | Windows one-click setup / start / stop (creates the Desktop shortcuts) |
| `static/icons/` | Icons used by the Desktop shortcuts |

## Run it in the browser with GitHub Codespaces (nothing to install)

On the repository page click **Code → Codespaces → Create codespace on main**.
The first start installs everything and downloads the model (about 5 minutes); then the app starts by itself
and opens in a new browser tab. If the tab does not open, go to the **Ports** tab and click the globe icon next to port 5000.
Stop the Codespace when you are done (**Code → Codespaces → … → Stop codespace**) to save your free hours.

## One-click run (Windows)

1. Clone or download this repository, e.g. `git clone https://github.com/jprasad888/uav-road-damage-app.git`
   (or *Code → Download ZIP* and unzip it).
2. Double-click **`Start UAV Detector.bat`** in the project folder.

The first run sets everything up by itself (it finds Python 3.10–3.13, creates `.venv`, installs the packages,
downloads and checks the model, and puts two shortcuts on the Desktop), then opens the app in your browser.
After that, just double-click **UAV Road Damage Detector** on the Desktop. **Stop UAV Detector** shuts the server down.

## How to run it manually (Windows, macOS or Linux, Python 3.10–3.13)

```bash
git clone https://github.com/jprasad888/uav-road-damage-app.git
cd uav-road-damage-app
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Download the trained model (66 MB) into the `model/` folder (works in Windows PowerShell, macOS and Linux):

```bash
curl -L -o model/best.pt https://github.com/jprasad888/uav-road-damage-app/releases/download/v1.0/best.pt
```

Then:

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser, choose a drone image and click **Detect damage**,
or click one of the example images.

### Other commands

```bash
python -m pytest -q                                   # web tests with a fake model (fast)
REAL_MODEL=1 python -m pytest -q                      # same tests with the real model (Windows: set REAL_MODEL=1)
python scripts/cpu_timing.py static/samples/drone_val_example.jpg   # CPU time for one prediction
curl -F "image=@static/samples/drone_val_example.jpg" http://127.0.0.1:5000/api/predict   # JSON API
```

## Limits (please read)

* Trained on 237 drone photos taken at about 30 m over roads in Tianjin, China. Other heights, camera angles,
  countries and road surfaces have not been validated. Phone photos taken from the ground are out of scope.
* Images are resized to 640 px, so very small damage (most potholes) is often missed.
* Uploaded images are processed in memory and are not saved.

## Credits

Dataset: Yan, H. & Zhang, J. (2023) UAV-PDD2023, *Data in Brief* 51, 109692, CC BY 4.0.
Models: Ultralytics (YOLOv8 / RT-DETR implementation); Zhao, Y. et al. (2024) *DETRs Beat YOLOs on Real-time Object Detection*, CVPR.

## Project notebooks

| Notebook | What it contains |
|---|---|
| `notebooks/Milestone2_UAV_Road_Damage_Detection.ipynb` | Data exploration, grouped split, baselines, YOLOv8n / YOLOv8s / RT-DETR-L training, fine-tuning, validation results, patches and FP16 speed-up (section 9) |
| `notebooks/Milestone3_Export_and_Testing.ipynb` | Model export, Flask app, parity check, unseen and invalid inputs, CPU timing |
| `results/` | Validation comparison (same evaluator for every model) and the Milestone 3 test evidence as CSV files |
