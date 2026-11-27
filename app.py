"""DriveGuard AI - Streamlit dashboard.   Run:  streamlit run app.py

The webcam is opened by Python/OpenCV on the SAME computer that runs Streamlit,
so this works locally (Windows will ask for camera permission) but not on a remote server.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # make `config` and `src` importable

import cv2
import pandas as pd
import streamlit as st

from config import settings
from src.alerts import AlertManager
from src.drowsiness_detection import (DrowsinessDetector, EventLogger, available_models,
                                      load_eye_model, open_camera)

st.set_page_config(page_title="DriveGuard AI", page_icon="🚗", layout="wide")
settings.ensure_directories()

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.status-card {padding: 14px 18px; border-radius: 12px; font-weight: 600; font-size: 1.15rem; color: white;}
.small-note {color: #6b7280; font-size: 0.85rem;}
</style>""", unsafe_allow_html=True)

if "cfg" not in st.session_state:
    st.session_state.cfg = settings.default_config()
    models = available_models()
    if models:
        st.session_state.cfg["model_name"] = models[0]
    else:
        st.session_state.cfg["eye_mode"] = "EAR"
if "baseline" not in st.session_state:
    st.session_state.baseline = None      # learned automatically in the first frames
if "recent_alerts" not in st.session_state:
    st.session_state.recent_alerts = []

PAGES = ["Home", "Live Monitoring", "Model Performance", "Incident History", "Settings"]
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption("Educational prototype. Not a certified vehicle safety system.")


@st.cache_resource(show_spinner="Loading model...")
def cached_model(name: str):
    return load_eye_model(name)


def read_events() -> pd.DataFrame:
    if settings.EVENT_LOG_PATH.exists():
        try:
            return pd.read_csv(settings.EVENT_LOG_PATH)
        except Exception:
            pass
    return pd.DataFrame(columns=["timestamp", "category", "duration_s", "alert_count", "eye_mode", "model"])


# ------------------------------------------------------------------ Home
def page_home():
    st.title("🚗 DriveGuard AI")
    st.subheader("Driver drowsiness and distraction detection")
    st.write("A webcam-based prototype that watches for **closed eyes**, **yawning** and "
             "**head looking down or away**, then plays an audio alert and records the event. "
             "Eye state is classified by a CNN you trained (custom CNN or MobileNetV2); "
             "face landmarks come from MediaPipe; OpenCV handles the video.")
    cfg = st.session_state.cfg
    models = available_models()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trained models found", len(models))
    c2.metric("Selected model", cfg["model_name"] if models else "None (EAR only)")
    c3.metric("Eye detection mode", cfg["eye_mode"])
    c4.metric("Logged incidents", len(read_events()))

    st.markdown("#### System status")
    status = pd.DataFrame([
        {"Component": "Custom CNN (models/custom_cnn.keras)", "Status": "Ready" if settings.CUSTOM_CNN_PATH.exists() else "Not trained yet"},
        {"Component": "MobileNetV2 (models/mobilenetv2.keras)", "Status": "Ready" if settings.MOBILENET_PATH.exists() else "Not trained yet"},
        {"Component": "Prepared eye dataset", "Status": "Ready" if settings.EYE_NPZ_PATH.exists() else "Not prepared yet"},
        {"Component": "Evaluation report", "Status": "Ready" if settings.METRICS_PATH.exists() else "Not generated yet"},
        {"Component": "Alert sounds (assets/)", "Status": "Ready" if settings.ALARM_PATH.exists() else "Created on first run"},
    ])
    st.dataframe(status, hide_index=True, use_container_width=True)
    if not models:
        st.info("No trained model yet. Live Monitoring still works in **EAR** mode (landmark-based). "
                "To train the CNNs run `python train_models.py` in PowerShell.")
    st.markdown("#### How it decides")
    st.markdown(
        "- **Eye closure:** continuous closed-eye time above the threshold (default 1.5 s). Blinks are ignored.\n"
        "- **Yawning:** mouth aspect ratio stays high for ~1.2 s; several yawns in two minutes raise a warning.\n"
        "- **Distraction:** head turned or tilted down (or face not visible) longer than the threshold.\n"
        "- **Potential drowsiness:** prolonged closure, repeated yawning, or nodding down with eyes closing.")


# ------------------------------------------------------------------ Live monitoring
def page_live():
    st.title("📹 Live Monitoring")
    cfg = st.session_state.cfg
    top = st.columns([1, 1, 3])
    run = top[0].toggle("Start monitoring", key="monitor_on")
    top[1].button("Calibrate head position", help="Sit upright, look at the road, then click.",
                  on_click=lambda: st.session_state.update(do_calibrate=True))
    top[2].markdown('<p class="small-note">Sit facing the camera in good light. Click '
                    '"Calibrate" once while looking straight ahead.</p>', unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    frame_ph = left.empty()
    status_ph = right.empty()
    m1, m2 = right.columns(2)
    eye_ph, yawn_ph = m1.empty(), m2.empty()
    m3, m4 = right.columns(2)
    head_ph, dur_ph = m3.empty(), m4.empty()
    alert_ph = right.empty()

    def render_alerts():
        recent = st.session_state.recent_alerts[-5:][::-1]
        alert_ph.markdown("**Recent alerts**\n\n" + ("\n".join(f"- {a}" for a in recent) if recent else "_None yet_"))

    render_alerts()
    if not run:
        frame_ph.info("Turn on **Start monitoring** to open the webcam.")
        return

    model = cached_model(cfg["model_name"]) if cfg["eye_mode"] != "EAR" else None
    try:
        cap = open_camera()
    except RuntimeError as exc:
        st.error(str(exc))
        return
    detector = DrowsinessDetector(cfg, model=model, logger=EventLogger(),
                                  alert_manager=AlertManager(cfg["sound_enabled"]))
    detector.baseline = st.session_state.baseline
    if detector.warning:
        st.warning(detector.warning)
    if cfg["sound_enabled"] and not detector.alerts.audio_ok:
        st.warning(f"Audio unavailable ({detector.alerts.audio_error}). Alerts are shown on screen only.")

    colors = {"Alert": "#16a34a", "No face detected": "#f59e0b",
              "Distracted": "#f59e0b", "Potential drowsiness": "#dc2626"}
    frame_no, failures = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    st.error("The webcam stopped returning frames.")
                    break
                continue
            failures = 0
            if st.session_state.pop("do_calibrate", False):
                detector.calibrate()
                st.session_state.baseline = None
            detector.update_config(st.session_state.cfg)
            annotated, s = detector.process_frame(frame)
            st.session_state.baseline = detector.baseline
            frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB",
                           use_column_width=True, output_format="JPEG")
            for a in s["alerts"]:
                st.session_state.recent_alerts.append(f"{time.strftime('%H:%M:%S')} - {a}")
                st.toast(f"⚠️ {a}")
            frame_no += 1
            if frame_no % 3 == 0 or s["alerts"]:
                status_ph.markdown(f'<div class="status-card" style="background:{colors.get(s["status"], "#16a34a")}">'
                                   f'{s["status"]}</div>', unsafe_allow_html=True)
                eye_ph.metric("Eye state", s["eye_state"], f'{s["closure_seconds"]:.1f}s closed')
                yawn_ph.metric("Yawning", "Yes" if s["mouth_open"] else "No", f'{s["yawn_count"]} yawn(s) in window')
                head_ph.metric("Head pose", s["head_status"])
                dur_ph.metric("Distraction time", f'{s["distraction_seconds"]:.1f}s')
                if s["alerts"]:
                    render_alerts()
    finally:
        cap.release()
        detector.close()


# ------------------------------------------------------------------ Model performance
def page_performance():
    st.title("📊 Model Performance")
    if not settings.METRICS_PATH.exists():
        st.info("No evaluation results yet. Train and evaluate the models with `python train_models.py`.")
        return
    metrics = json.loads(settings.METRICS_PATH.read_text())
    rows = []
    for name, r in metrics.items():
        rows.append({"Model": name, "Accuracy": r["accuracy"], "Precision (closed)": r["precision_closed"],
                     "Recall (closed)": r["recall_closed"], "F1 (closed)": r["f1_closed"],
                     "Training time (s)": r.get("train_time_s"),
                     "Predict ms/img (batch)": r["pred_ms_per_image_batch"],
                     "Predict ms/img (single)": r["pred_ms_single_image"], "Test images": r["n_test"]})
    df = pd.DataFrame(rows)
    st.subheader("Comparison (held-out test set)")
    st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns[1:5]} |
                                 {"Training time (s)": "{:.1f}", "Predict ms/img (batch)": "{:.2f}",
                                  "Predict ms/img (single)": "{:.2f}"}, na_rep="-"),
                 hide_index=True, use_container_width=True)
    st.caption("Precision/recall/F1 are for the Closed-eye class. These are real measurements from your own training run.")
    chart = settings.GRAPHS_DIR / "model_comparison.png"
    if chart.exists():
        st.image(str(chart), use_column_width=True)
    for name in metrics:
        slug = name.lower().replace(" ", "_")
        st.markdown(f"### {name}")
        c1, c2 = st.columns(2)
        cm = settings.GRAPHS_DIR / f"{slug}_confusion_matrix.png"
        tc = settings.GRAPHS_DIR / f"{slug}_training_curves.png"
        if cm.exists():
            c1.image(str(cm), caption="Confusion matrix")
        if tc.exists():
            c2.image(str(tc), caption="Accuracy and loss")
        rep = settings.REPORTS_DIR / f"{slug}_classification_report.txt"
        if rep.exists():
            with st.expander("Classification report"):
                st.code(rep.read_text())


# ------------------------------------------------------------------ Incident history
def page_history():
    st.title("🗂️ Incident History")
    df = read_events()
    if df.empty:
        st.info("No incidents recorded yet. Start monitoring to log events.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Total events", len(df))
    c2.metric("Total alerts played", int(df["alert_count"].sum()))
    c3.metric("Total event time (s)", f'{df["duration_s"].sum():.1f}')
    cats = st.multiselect("Filter by category", sorted(df["category"].unique()),
                          default=sorted(df["category"].unique()))
    view = df[df["category"].isin(cats)].sort_values("timestamp", ascending=False)
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.bar_chart(view.groupby("category").size())
    st.download_button("Download CSV report", view.to_csv(index=False).encode("utf-8"),
                       file_name="driveguard_incidents.csv", mime="text/csv")


# ------------------------------------------------------------------ Settings
def page_settings():
    st.title("⚙️ Settings")
    cfg = st.session_state.cfg
    models = available_models()
    st.caption("Changes apply immediately, also during monitoring. Defaults are starting values - tune them for your camera and lighting.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model and eye detection")
        options = models or list(settings.MODEL_PATHS)
        cfg["model_name"] = st.selectbox("Eye-state model", options,
                                         index=options.index(cfg["model_name"]) if cfg["model_name"] in options else 0)
        if not models:
            st.warning("No trained model found. Use EAR mode until you train one.")
        modes = ["CNN", "EAR", "Hybrid"] if models else ["EAR"]
        cfg["eye_mode"] = st.selectbox("Eye detection mode", modes,
                                       index=modes.index(cfg["eye_mode"]) if cfg["eye_mode"] in modes else 0,
                                       help="CNN = trained model. EAR = landmark ratio. Hybrid = both must agree.")
        cfg["cnn_open_threshold"] = st.slider("CNN: P(open) below this = closed", 0.1, 0.9, float(cfg["cnn_open_threshold"]), 0.05)
        cfg["ear_threshold"] = st.slider("EAR threshold (below = closed)", 0.10, 0.35, float(cfg["ear_threshold"]), 0.01)
        cfg["eye_closed_seconds"] = st.slider("Eye closure alert after (seconds)", 0.5, 5.0, float(cfg["eye_closed_seconds"]), 0.1)
        cfg["smoothing_window"] = st.slider("Smoothing window (frames)", 1, 15, int(cfg["smoothing_window"]))
    with c2:
        st.subheader("Yawning, distraction and alerts")
        cfg["yawn_mar_threshold"] = st.slider("Yawn: mouth aspect ratio above", 0.3, 1.0, float(cfg["yawn_mar_threshold"]), 0.05)
        cfg["yawn_min_seconds"] = st.slider("Yawn: mouth open at least (seconds)", 0.5, 4.0, float(cfg["yawn_min_seconds"]), 0.1)
        cfg["yawns_for_alert"] = st.slider("Yawns before warning", 1, 6, int(cfg["yawns_for_alert"]))
        cfg["distraction_seconds"] = st.slider("Distraction alert after (seconds)", 0.5, 6.0, float(cfg["distraction_seconds"]), 0.1)
        cfg["yaw_limit_deg"] = st.slider("Looking away: yaw limit (degrees)", 10, 60, int(cfg["yaw_limit_deg"]))
        cfg["pitch_limit_deg"] = st.slider("Looking down: pitch limit (degrees)", 10, 50, int(cfg["pitch_limit_deg"]))
        cfg["alert_cooldown_seconds"] = st.slider("Alert cooldown (seconds)", 1.0, 30.0, float(cfg["alert_cooldown_seconds"]), 0.5)
        cfg["sound_enabled"] = st.checkbox("Play alert sounds (applies next time monitoring starts)", value=cfg["sound_enabled"])
    if st.button("Reset to defaults"):
        st.session_state.cfg = settings.default_config()
        st.rerun()
    st.info("Monitoring controls (start/stop, calibrate) are on the **Live Monitoring** page.")


{"Home": page_home, "Live Monitoring": page_live, "Model Performance": page_performance,
 "Incident History": page_history, "Settings": page_settings}[page]()
