# 🌙 NODDER: Driver Vigilance Console

A real-time driver drowsiness detector. It watches your face through a webcam, measures how open your eyes and mouth are and how your head moves, and a machine-learning model decides whether you look **alert** or **drowsy**. When it detects drowsiness, it raises an alarm.

> ⚠️ **Learning project, not a safety device.** The bundled starter model was trained on *simulated* data. Do not rely on it while driving.

<!-- Add a screenshot or GIF of the app here, e.g.: -->
<!-- ![NODDER demo](docs/demo.gif) -->

## Features

- **Live camera mode**: browser webcam stream, face tracking, and live scoring twice a second
- **Per-person calibration**: the first 5 seconds set your normal eye openness and head position
- **Alarm**: a sound plays and the video frame turns red when drowsiness is detected
- **Safety rule**: eyes shut for 1.5 s or more triggers the alarm instantly, regardless of the model
- **Explainable**: see the eye, mouth and head-pitch traces, plus every feature after scaling (what the classifier actually sees)
- **No camera? No problem**: explore the model with a signal simulator, manual feature dials, or a recorded CSV

## How it works

```
Webcam → MediaPipe face landmarks → EAR, MAR, head pitch/yaw/roll (per frame)
       → rolling 3-second window (45 frames @ 15 fps)
       → 19 window features (PERCLOS, closures, yawns, head nod, ...)
       → StandardScaler → Gradient Boosting classifier → P(drowsy)
       → smoothed score + eye-closure rule → ALERT / DROWSY
```

| Signal | Meaning |
|---|---|
| **EAR** (eye aspect ratio) | Drops towards 0 when the eyes close. Below 0.21 counts as closed |
| **MAR** (mouth aspect ratio) | Rises when the mouth opens wide. Above 0.50 counts as a yawn |
| **Head pitch** | Estimated with OpenCV `solvePnP`. A positive, growing value means the head is dropping (nodding off) |
| **PERCLOS** | Fraction of the window the eyes were closed |

## Tech stack

Python · Streamlit · streamlit-webrtc · MediaPipe · OpenCV · NumPy · scikit-learn · joblib

## Getting started

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the **Live camera** tab, press **START**, allow camera access, and look straight ahead with your eyes open for 5 seconds while it calibrates.

Browsers only allow the camera on `localhost` or HTTPS.

### Project structure

```
├── app.py                      # Streamlit app (UI, live camera, feature engineering)
├── drowsiness_model.joblib     # Saved scikit-learn pipeline
├── alarm.mp3                   # Alarm sound (replace with your own)
├── requirements.txt
└── README.md
```

### Customising

- **Alarm sound**: replace `alarm.mp3` with any mp3 of the same name and restart the app
- **Thresholds**: edit `EAR_THR`, `MAR_THR`, `ALARM_P` and `CLOSED_RULE_S` at the top of `app.py`
- **Your own model**: upload a `.pkl` / `.joblib` from the sidebar, or drop it next to `app.py`

## Limitations

- The starter model learned from simulated sessions, so real-world accuracy will be rough. Retraining on real recordings will improve it
- Needs good lighting and a clearly visible face; glasses, strong shadows or extreme head angles can reduce accuracy
- Only load model files you trust, because pickle/joblib files can run code when opened

## Acknowledgements

I would like to express my sincere gratitude to my trainers and mentors, **Shaheer Sir** and **Vinay Gogula**, for their continuous guidance, support, and valuable feedback throughout this learning journey.

I am also thankful to **Vishwanath Nyathani** (Founder & Managing Director), **Kalpana Katiki Reddy** (Co-Founder & CEO), and **Raghu Ram Aduri** (Data Science Program Manager) at **Innomatics Research Labs** for providing a supportive learning environment and opportunities to develop practical technical skills.

This project has been a valuable learning experience, helping me understand how different technologies work together to build real-world applications.

## License

Add a license of your choice (for example MIT) before publishing.
