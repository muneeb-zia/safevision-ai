# 👁️ SafeVision AI

SafeVision AI is a dual-mode intelligent safety monitoring system designed for real-time video analysis. It offers two primary operational modes:
1. **Construction Mode**: Focuses on Personal Protective Equipment (PPE) detection, identifying missing helmets or safety vests.
2. **Campus Mode**: Focuses on behavioral and security violations such as suspicious activities, weapons, or victims.

The application features a **FastAPI** backend for robust AI inference (powered by YOLO) and a **Streamlit** dashboard for monitoring violations, viewing analytics, and interacting with live and static feeds.

## 🚀 Features

- **Real-Time Detection**: Analyzes live webcam feeds to catch violations immediately.
- **Image Upload Analysis**: Scans uploaded construction or campus images for safety breaches.
- **Violation Logging**: Automatically logs all violations into an SQLite database alongside a snapshot of the feed.
- **Interactive Dashboard**: View key severity metrics, confidence distributions, and violation frequency filters.

## 💻 Local Setup Instructions

1. **Clone the repository** (if you haven't already):
   ```bash
   git clone https://github.com/your-username/safevision-ai.git
   cd safevision-ai
   ```

2. **Set up a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Add your models**:
   By default, this repository ignores large `.pt` model files. Make sure to download your trained YOLO weights (e.g., `safevision_v1.pt`, `yolov8n.pt`) and place them inside the `models/` directory or at the root, depending on your setup.

## 🏃 Running the Application

To run the system, you need to start both the API and the Dashboard concurrently in two separate terminal windows.

**Terminal 1: Start the Backend (FastAPI)**
```bash
# Make sure your virtual environment is active!
cd api
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2: Start the Frontend (Streamlit Dashboard)**
```bash
# Open a new terminal, navigate to the folder, and activate the virtual environment again!
cd dashboard
streamlit run app.py
```

---

