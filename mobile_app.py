
import streamlit as st
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import pandas as pd
from datetime import datetime
import os

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent
INCIDENT_DIR = BASE_DIR / "incidents"
HISTORY_FILE = INCIDENT_DIR / "scan_history.csv"

INCIDENT_DIR.mkdir(exist_ok=True)

MISSING_CLASSES = {
    "no_helmet",
    "no_vest",
    "no_gloves",
    "no_boots",
    "no_goggle"
}

st.set_page_config(
    page_title="SteelGuard AI",
    page_icon="🦺",
    layout="wide"
)

# ---------------- DATA FUNCTIONS ----------------

def load_history():
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame(
        columns=[
            "Timestamp",
            "Status",
            "Detected Objects",
            "Missing PPE",
            "Evidence"
        ]
    )


def save_history(record):
    history = load_history()

    updated = pd.concat(
        [history, pd.DataFrame([record])],
        ignore_index=True
    )

    updated.to_csv(HISTORY_FILE, index=False)


# ---------------- MODEL LOADING ----------------

models = list((BASE_DIR / "weights").rglob("best.pt"))

if not models:
    st.error("Trained AI model not found. Check your runs folder.")
    st.stop()


@st.cache_resource
def load_model(path):
    return YOLO(path)


try:
    model = load_model(str(models[0]))
except Exception as error:
    st.error(f"Could not load AI model: {error}")
    st.stop()


# ---------------- SIDEBAR ----------------

st.sidebar.title("🦺 SteelGuard AI")
st.sidebar.caption("Industrial PPE Safety Monitoring")

st.sidebar.success("AI Model: Online")

st.sidebar.markdown("---")
st.sidebar.markdown("**Detection Categories**")

for item in [
    "Helmet",
    "Safety Vest",
    "Gloves",
    "Safety Boots",
    "Goggles"
]:
    st.sidebar.write("• " + item)

st.sidebar.markdown("---")
st.sidebar.caption("AI-assisted safety monitoring prototype")


# ---------------- HEADER ----------------

st.title("🦺 SteelGuard AI")
st.subheader("Industrial PPE Safety Monitoring")

st.caption(
    "AI-powered detection of personal protective equipment "
    "and potential workplace safety violations."
)

st.success("AI model loaded successfully")

history = load_history()

if not history.empty:
    total_scans = len(history)
    violations = int((history["Status"] == "Potential Violation").sum())
    clear_scans = int((history["Status"] == "No Missing PPE Detected").sum())
    no_objects = int((history["Status"] == "No Objects Detected").sum())
else:
    total_scans = 0
    violations = 0
    clear_scans = 0
    no_objects = 0

valid_scans = clear_scans + violations
scan_rate = (
    (clear_scans / valid_scans) * 100
    if valid_scans else 0
)


# ---------------- NAVIGATION ----------------

dashboard_tab, detection_tab, history_tab, about_tab = st.tabs(
    [
        "📊 Dashboard",
        "🔍 PPE Detection",
        "🚨 Incident History",
        "ℹ️ About"
    ]
)


# ---------------- DASHBOARD ----------------

with dashboard_tab:

    st.subheader("Safety Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Scans", total_scans)
    c2.metric("Potential Violations", violations)
    c3.metric("Clear Scans", clear_scans)
    c4.metric("No-violation Scan Rate", f"{scan_rate:.1f}%")

    st.caption(
        "Scan rate is an image-level summary, not a verified "
        "worker compliance percentage."
    )

    st.markdown("---")
    st.subheader("PPE Monitoring Categories")

    categories = [
        ("Helmet", "helmet", "no_helmet"),
        ("Safety Vest", "vest", "no_vest"),
        ("Gloves", "gloves", "no_gloves"),
        ("Safety Boots", "boots", "no_boots"),
        ("Goggles", "goggles", "no_goggle")
    ]

    cols = st.columns(5)

    for col, (label, present, missing) in zip(cols, categories):
        with col:
            st.markdown(f"**{label}**")
            st.caption(f"Present: {present}")
            st.caption(f"Violation: {missing}")

    st.markdown("---")
    st.subheader("Recent Monitoring Activity")

    if not history.empty:
        st.dataframe(
            history.tail(8).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No monitoring scans recorded yet. Start by uploading a worker photograph.")


# ---------------- PPE DETECTION ----------------

with detection_tab:

    st.subheader("Worker PPE Detection")

    st.write(
        "Upload a worker photograph to analyse detected persons "
        "and personal protective equipment."
    )

    uploaded_file = st.file_uploader(
        "Choose worker photograph",
        type=["jpg", "jpeg", "png"],
        key="worker_upload"
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded worker photograph",
            use_container_width=True
        )

        if st.button("Run PPE Detection", type="primary"):

            with st.spinner("AI is analysing the photograph..."):

                results = model.predict(
                    source=image,
                    imgsz=416,
                    conf=0.35,
                    device="cpu",
                    verbose=False
                )

            result = results[0]
            annotated = result.plot()

            names = model.names
            detections = []

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                if isinstance(names, dict):
                    class_name = names.get(class_id, str(class_id))
                else:
                    class_name = names[class_id]

                detections.append({
                    "Object": class_name,
                    "Confidence": round(confidence, 3)
                })

            detected = pd.DataFrame(detections)

            missing = sorted({
                item["Object"]
                for item in detections
                if item["Object"] in MISSING_CLASSES
            })

            if missing:
                status = "Potential Violation"
                filename = (
                    "mobile_" +
                    datetime.now().strftime("%Y%m%d_%H%M%S_%f") +
                    ".jpg"
                )

                evidence_path = INCIDENT_DIR / filename

                Image.fromarray(annotated[:, :, ::-1]).save(evidence_path)

                evidence_name = filename

            elif not detected.empty:
                status = "No Missing PPE Detected"
                evidence_name = ""

            else:
                status = "No Objects Detected"
                evidence_name = ""

            save_history({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Status": status,
                "Detected Objects": ", ".join(
                    sorted(set(detected["Object"]))
                ) if not detected.empty else "None",
                "Missing PPE": ", ".join(missing) if missing else "None",
                "Evidence": evidence_name
            })

            st.markdown("---")
            st.subheader("Detection Results")

            st.image(
                annotated,
                caption="AI detection output",
                channels="BGR",
                use_container_width=True
            )

            if not detected.empty:

                st.markdown("#### Detected Objects and Confidence")

                st.dataframe(
                    detected,
                    use_container_width=True,
                    hide_index=True
                )

                st.metric("Objects Detected", len(detected))

            else:
                st.warning("No objects detected. Try another photograph.")

            if missing:

                st.error("⚠️ POTENTIAL PPE VIOLATION DETECTED!")

                for item in missing:
                    st.write(f"🔴 Missing PPE: {item}")

                st.info(f"Incident evidence saved: incidents/{evidence_name}")

                st.warning(
                    "Review the detection before treating it as a confirmed incident."
                )

            elif not detected.empty:

                st.success("No missing-PPE classes detected in this image.")

            st.caption(
                "Detection results are AI predictions and require human review."
            )

           


# ---------------- INCIDENT HISTORY ----------------

with history_tab:

    st.subheader("Incident Management")

    current_history = load_history()

    if not current_history.empty:

        violation_history = current_history[
            current_history["Status"] == "Potential Violation"
        ]

        st.metric("Recorded Potential Violations", len(violation_history))

        st.markdown("#### Incident Records")

        st.dataframe(
            violation_history.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")
        st.subheader("Saved Incident Evidence")

        image_files = sorted(
            INCIDENT_DIR.glob("*.jpg"),
            key=lambda path: path.stat().st_mtime,
            reverse=True
        )

        if image_files:

            for start in range(0, min(len(image_files), 6), 2):

                cols = st.columns(2)

                for col, path in zip(cols, image_files[start:start + 2]):

                    with col:
                        st.image(
                            str(path),
                            caption=path.name,
                            use_container_width=True
                        )

        else:
            st.info("No saved evidence photographs yet.")

    else:
        st.info("No incident records available. Run a PPE detection first.")


# ---------------- ABOUT ----------------

with about_tab:

    st.subheader("About SteelGuard AI")

    st.write(
        "SteelGuard AI is an AI-assisted industrial PPE monitoring "
        "prototype designed to identify workers, protective equipment "
        "and potential PPE violations from uploaded photographs."
    )

    st.markdown("#### System Capabilities")

    st.write("- YOLO-based object detection")
    st.write("- Person and PPE identification")
    st.write("- Missing-PPE class detection")
    st.write("- Confidence score reporting")
    st.write("- Potential violation warnings")
    st.write("- Incident evidence storage")
    st.write("- Scan history and monitoring dashboard")

    st.markdown("#### Important Limitations")

    st.warning(
        "This is a prototype, not a certified industrial safety system. "
        "Predictions may be incorrect or incomplete. Human verification "
        "and further real-world validation are required."
    )


# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "SteelGuard AI | AI-Assisted Industrial PPE Safety Monitoring | "
    "Final-Year B.Tech Project Prototype"
)
