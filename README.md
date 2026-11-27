# DriveGuard AI - Driver Drowsiness and Distraction Detection

Educational prototype: a webcam watches the driver for **closed eyes, yawning, and head looking
down/away**, plays an audio alert, and logs the incident. **Not a certified vehicle safety system.**

* Eye state: custom CNN and MobileNetV2 (transfer learning), both trained by you on the MRL Eye Dataset
* Face/landmarks: MediaPipe Face Mesh  *  Video + image processing: OpenCV
* Dashboard: Streamlit  *  Alerts: Pygame

## 1. Install (Windows PowerShell, Python 3.11)

```powershell
cd path\to\DriveGuard_AI
py -3.11 --version                    # must print Python 3.11.x
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1           # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt       # large download (TensorFlow); takes a few minutes
python selftest.py                    # checks every module; no dataset or webcam needed
```

`selftest.py` should end with `10/10 checks passed`.

## 2. Dataset

**MRL Eye Dataset** (open/closed eye images, 84,898 images, 37 people)
* Official page: https://mrl.cs.vsb.cz/eyedataset.html
* Kaggle mirror (free login): https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset
* Direct zip reported by other projects: http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip (not verified by us)
* Check the license/terms on the official page before redistributing or publishing.

Download, then extract so the images sit anywhere inside `data\eye_dataset\`, for example:

```
data\eye_dataset\mrlEyes_2018_01\s0001\s0001_00001_0_0_1_0_0_01.png
```

File-name format: `subject_imageId_gender_glasses_EYESTATE_reflections_lighting_sensor`
(eye state 0 = closed, 1 = open). The code splits train/val/test **by subject** so the same
person never appears in two splits (prevents data leakage). It uses a balanced subset
(default 3000 images per class for training) so training fits in one day.

If you use a different open/closed dataset, put images in folders whose names contain
`open` and `closed`; the code then falls back to a random split and prints a leakage warning.

**Yawning:** detected from mouth landmarks (mouth aspect ratio), so no yawn dataset is required.
Optional if you want to extend: YawDD (https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset,
free IEEE login, videos) - `data\yawning_dataset\` is reserved for it.

## 3. Train and evaluate

```powershell
python train_models.py
```

This prepares the dataset, trains the custom CNN and MobileNetV2, evaluates both on the held-out
test split, and writes everything to `models\`, `outputs\graphs\` and `outputs\reports\`.
MobileNetV2 downloads ImageNet weights on first use (internet needed).

Useful options: `--max-train-per-class 1500` (faster), `--epochs-custom 10`,
`--epochs-mobilenet 5`, `--fine-tune` (optional extra MobileNetV2 stage), `--skip-mobilenet`.

Step by step instead:
```powershell
python -m src.preprocessing      # data -> data\eye_dataset\eye_data_64.npz + sample plots
python -m src.custom_cnn         # -> models\custom_cnn.keras
python -m src.mobilenet_model    # -> models\mobilenetv2.keras
python -m src.evaluation         # -> metrics, confusion matrices, comparison table/graphs
```

All accuracy, precision, recall, F1, confusion matrices and timings are measured on YOUR run.

## 4. Run

Dashboard (recommended):
```powershell
streamlit run app.py
```
Open the Live Monitoring page and switch on **Start monitoring**. Allow camera access if Windows asks.

Standalone OpenCV window (`q`/Esc = quit, `c` = recalibrate head position):
```powershell
python -m src.drowsiness_detection --model "Custom CNN" --mode CNN
python -m src.drowsiness_detection --mode EAR        # works even before training
```

## 5. How the detection works

| Signal | Method | Default rule |
|---|---|---|
| Eye closure | CNN on both eye crops (and/or eye aspect ratio) | closed continuously >= 1.5 s |
| Yawning | mouth aspect ratio from MediaPipe landmarks | mouth wide open >= 1.2 s; 3 yawns in 2 min = warning |
| Distraction | head pose via solvePnP | pitch > 20 deg down or yaw > 25 deg, or no face, for >= 2 s |
| Potential drowsiness | combined | prolonged closure, repeated yawning, or head nodding down with eyes closing |

Majority-vote smoothing over the last 5 frames, a per-category alert cooldown (default 5 s),
and duration thresholds mean a single closed-eye frame never triggers an alarm.
The head pose is calibrated automatically during the first ~20 frames (look straight ahead) - use
the Calibrate button if you change posture.

Eye modes (Settings page): **CNN** (trained model), **EAR** (landmark ratio, no model needed),
**Hybrid** (both must agree = fewer false alarms).

## 6. Folder structure

```
DriveGuard_AI/
  app.py  train_models.py  selftest.py  requirements.txt  README.md
  config/settings.py                 all paths and default thresholds
  src/preprocessing.py custom_cnn.py mobilenet_model.py evaluation.py
      face_detection.py drowsiness_detection.py alerts.py
  data/eye_dataset/  data/yawning_dataset/
  models/            custom_cnn.keras, mobilenetv2.keras (created by training)
  outputs/graphs/ reports/ event_logs/
  assets/            alarm.wav, alert_yawn.wav, alert_distraction.wav
```

## 7. Common problems

| Problem | Fix |
|---|---|
| `Could not open webcam` | Close Zoom/Teams/Camera app; Windows Settings > Privacy > Camera > allow desktop apps; try `--camera 1` |
| `No labelled eye images found` | Extract the MRL zip inside `data\eye_dataset\` (see section 2) |
| `running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, reopen PowerShell |
| `No module named config/src` | Run commands from the `DriveGuard_AI` folder with the venv activated |
| MobileNetV2 weights download fails | Check internet/proxy; or train with `--skip-mobilenet` |
| No sound | Dashboard shows a warning; check Windows audio output. Alerts still appear on screen |
| Training is slow | Use `--max-train-per-class 1500 --epochs-custom 8 --epochs-mobilenet 4` |
| Too many / too few alerts | Tune thresholds on the Settings page; the defaults are untuned starting values |

## 8. Known limitations (please read)

* MRL images are **infrared**, close-up eye crops; a normal webcam gives colour, lower-resolution crops.
  CNN accuracy on your webcam can be noticeably lower than the test-set score. If the CNN is unreliable
  on your camera, use **Hybrid** or **EAR** mode, and report both honestly.
* Thresholds (EAR, MAR, head angles, durations) are starting values, not validated; glasses,
  lighting and camera angle all change them.
* Head pose uses a generic 3D face model, so angles are approximate (hence the calibration step).
* The system has not been evaluated on real driving data. It is a learning project.
