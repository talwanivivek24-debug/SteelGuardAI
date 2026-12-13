# SteelGuard AI
### AI-Assisted Industrial PPE Safety Monitoring

**Project type:** Final-Year B.Tech Project

## Project Overview
SteelGuard AI is an AI-assisted PPE monitoring prototype that uses a trained YOLO object-detection model to identify workers, personal protective equipment and potential PPE violations from uploaded photographs.

## PPE Categories
- Safety helmet
- Safety vest
- Gloves
- Safety boots
- Safety goggles

## Main Features
- AI-based object detection
- Bounding boxes and confidence scores
- Potential missing-PPE violation warnings
- Incident evidence image storage
- Incident history dashboard
- Windows application launcher

## Technology Stack
- Python
- YOLO / Ultralytics
- Streamlit
- OpenCV
- Pandas
- Pillow

## How to Run
1. Install Python 3.11.
2. Install the packages listed in requirements.txt.
3. Ensure the trained model is present in the runs folder.
4. Run:

`python -m streamlit run mobile_app.py`

## Windows Launcher
The supplied SteelGuardAI.exe launches the Streamlit application using the project's existing Python virtual environment. It is not a standalone installer.

## Important Limitations
This is an academic prototype, not a certified industrial safety system. Predictions may be incorrect or incomplete and require human verification. Further testing with representative industrial images and real-world validation is necessary.

## Project Structure
- mobile_app.py — Main application
- launcher.py — Windows launcher source
- train.py — Model training script
- test_model.py — Model loading test
- live_detect.py — Webcam detection prototype
- runs/ — Trained model files
- incidents/ — Saved incident evidence
- dist/ — Windows executable
- requirements.txt — Python dependencies