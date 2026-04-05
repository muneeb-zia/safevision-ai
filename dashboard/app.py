import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st
import requests
import base64
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from PIL import Image
import io

# ============================================================
# SAFEVISION AI — Streamlit Dashboard
# ============================================================

API_URL = "http://127.0.0.1:8000"

# Page config
st.set_page_config(
    page_title="SafeVision AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stApp { background-color: #0e1117; }
    
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border-radius: 12px;
        padding: 20px;
        border-left: 4px solid;
        margin: 8px 0;
    }
    .metric-card.critical { border-color: #ff4444; }
    .metric-card.high     { border-color: #ff8800; }
    .metric-card.normal   { border-color: #00cc88; }

    .violation-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
    .badge-critical { background: #ff4444; color: white; }
    .badge-high     { background: #ff8800; color: white; }
    .badge-low      { background: #00cc88; color: white; }

    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d4ff, #00ff88);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .header-sub {
        color: #888;
        font-size: 1rem;
        margin-top: 0;
    }
    div[data-testid="stSidebarContent"] {
        background-color: #1a1d2e;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ──────────────────────────────────────

def api_get(endpoint):
    """Make GET request to API"""
    try:
        response = requests.get(f"{API_URL}{endpoint}", timeout=5)
        return response.json()
    except Exception as e:
        return None


def api_post(endpoint, data=None, files=None):
    """Make POST request to API"""
    try:
        if files:
            response = requests.post(f"{API_URL}{endpoint}", files=files, timeout=10)
        else:
            response = requests.post(f"{API_URL}{endpoint}", json=data, timeout=5)
        return response.json()
    except Exception as e:
        return None


def b64_to_image(b64_string):
    """Convert base64 string to PIL Image"""
    img_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(img_bytes))


def check_api():
    """Check if API is running"""
    result = api_get("/")
    return result is not None


# ── Sidebar ───────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 👁️ SafeVision AI")
    st.markdown("---")

    # API Status
    api_ok = check_api()
    if api_ok:
        st.success("🟢 API Connected")
    else:
        st.error("🔴 API Offline — Run uvicorn first")

    st.markdown("---")

    # Mode selector
    st.markdown("### 🎛️ Detection Mode")
    mode = st.selectbox(
        "Select Mode",
        ["construction", "campus"],
        format_func=lambda x: "🏗️ Construction Site" if x == "construction" else "🎓 Campus Security"
    )

    if st.button("Apply Mode", use_container_width=True):
        result = api_post("/mode", {"mode": mode})
        if result:
            st.success(f"Mode set to {mode}")

    st.markdown("---")

    # Confidence threshold
    st.markdown("### 🎯 Confidence Threshold")
    confidence = st.slider("Min Confidence", 0.1, 0.95, 0.5, 0.05)
    if st.button("Apply Confidence", use_container_width=True):
        result = api_post("/confidence", {"confidence": confidence})
        if result:
            st.success(f"Confidence set to {confidence}")

    st.markdown("---")

    # Navigation
    st.markdown("### 📍 Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Dashboard", "📷 Live Detection", "🖼️ Image Detection", "📊 Analytics", "📋 Violation Log"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 🗑️ Database")
    if st.button("Clear All Violations", use_container_width=True, type="secondary"):
        api_post("/violations/clear")
        st.success("Cleared!")


# ── Main Content ──────────────────────────────────────────

# Header
st.markdown('<p class="header-title">SafeVision AI</p>', unsafe_allow_html=True)
st.markdown('<p class="header-sub">Dual-Mode Intelligent Safety Monitoring System</p>', unsafe_allow_html=True)
st.markdown("---")


# ══════════════════════════════════════════════
# PAGE: DASHBOARD (Home)
# ══════════════════════════════════════════════
if page == "🏠 Dashboard":
    stats = api_get("/violations/stats")

    if stats is None:
        st.error("Cannot connect to API. Make sure uvicorn is running.")
        st.stop()

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🚨 Total Violations",
            value=stats.get("total", 0),
        )
    with col2:
        last_24h = stats.get("last_24h", 0)
        st.metric(
            label="⏱️ Last 24 Hours",
            value=last_24h,
        )
    with col3:
        by_severity = {s["severity"]: s["count"] for s in stats.get("by_severity", [])}
        st.metric(
            label="🔴 Critical",
            value=by_severity.get("CRITICAL", 0),
        )
    with col4:
        st.metric(
            label="🟠 High",
            value=by_severity.get("HIGH", 0),
        )

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 📊 Violations by Type")
        by_type = stats.get("by_type", [])
        if by_type:
            df_type = pd.DataFrame(by_type)
            fig = px.bar(
                df_type,
                x="class_name",
                y="count",
                color="count",
                color_continuous_scale="Reds",
                template="plotly_dark",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No violations logged yet. Run a detection first!")

    with col_right:
        st.markdown("### 🎯 Violations by Severity")
        by_severity_list = stats.get("by_severity", [])
        if by_severity_list:
            df_sev = pd.DataFrame(by_severity_list)
            fig2 = px.pie(
                df_sev,
                names="severity",
                values="count",
                color="severity",
                color_discrete_map={
                    "CRITICAL": "#ff4444",
                    "HIGH": "#ff8800",
                    "LOW": "#00cc88",
                },
                template="plotly_dark",
            )
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No data yet.")

    # Mode breakdown
    st.markdown("### 🔀 Violations by Mode")
    by_mode = stats.get("by_mode", [])
    if by_mode:
        df_mode = pd.DataFrame(by_mode)
        fig3 = px.bar(
            df_mode,
            x="mode", y="count",
            color="mode",
            color_discrete_map={
                "construction": "#ff8800",
                "campus": "#00d4ff",
            },
            template="plotly_dark",
        )
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No mode data yet.")


# ══════════════════════════════════════════════
# PAGE: LIVE DETECTION
# ══════════════════════════════════════════════
elif page == "📷 Live Detection":
    st.markdown("### 📷 Live Webcam Detection")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Start Webcam", use_container_width=True, type="primary"):
            result = api_post("/webcam/start")
            if result:
                st.success("Webcam started!")
                st.session_state["webcam_running"] = True

    with col2:
        if st.button("⏹️ Stop Webcam", use_container_width=True):
            api_post("/webcam/stop")
            st.session_state["webcam_running"] = False
            st.info("Webcam stopped.")

    st.markdown("---")

    # Live feed display
    frame_placeholder = st.empty()
    violation_placeholder = st.empty()

    auto_refresh = st.checkbox("Auto Refresh (live feed)", value=True)

    if auto_refresh and st.session_state.get("webcam_running", False):
        while True:
            frame_data = api_get("/webcam/frame")
            if frame_data and "frame" in frame_data:
                img = b64_to_image(frame_data["frame"])
                frame_placeholder.image(img, channels="BGR", use_container_width=True)

                violations = frame_data.get("active_violations", [])
                if violations:
                    with violation_placeholder.container():
                        st.error(f"🚨 {len(violations)} Active Violation(s)!")
                        for v in violations:
                            st.markdown(f"**{v['severity']}** — {v['message']}")
                else:
                    violation_placeholder.success("✅ No violations detected")
            else:
                frame_placeholder.warning("No frame available. Start webcam first.")

            time.sleep(0.1)
    else:
        # Single frame fetch
        if st.button("📸 Fetch Single Frame"):
            frame_data = api_get("/webcam/frame")
            if frame_data and "frame" in frame_data:
                img = b64_to_image(frame_data["frame"])
                frame_placeholder.image(img, use_container_width=True)
            else:
                st.warning("Start webcam first!")


# ══════════════════════════════════════════════
# PAGE: IMAGE DETECTION
# ══════════════════════════════════════════════
elif page == "🖼️ Image Detection":
    st.markdown("### 🖼️ Upload Image for Detection")
    st.markdown("Upload any image to detect safety violations.")

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Upload a construction site or campus image"
    )

    if uploaded:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Original Image**")
            st.image(uploaded, use_container_width=True)

        if st.button("🔍 Run Detection", type="primary", use_container_width=True):
            with st.spinner("Running SafeVision AI..."):
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                result = api_post("/detect/image", files=files)

            if result:
                with col2:
                    st.markdown("**Annotated Result**")
                    img = b64_to_image(result["annotated_image"])
                    st.image(img, use_container_width=True)

                st.markdown("---")
                st.markdown(f"### 🚨 {result['violations_count']} Violation(s) Found")

                if result["violations"]:
                    for v in result["violations"]:
                        severity_color = "🔴" if v["severity"] == "CRITICAL" else "🟠"
                        st.markdown(
                            f"{severity_color} **{v['message']}** — "
                            f"Class: `{v['class_name']}` | "
                            f"Confidence: `{v['confidence']}`"
                        )
                else:
                    st.success("✅ No violations detected in this image!")
            else:
                st.error("Detection failed. Is the API running?")


# ══════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════
elif page == "📊 Analytics":
    st.markdown("### 📊 Violation Analytics")

    violations_data = api_get("/violations?limit=500")

    if violations_data and violations_data.get("violations"):
        df = pd.DataFrame(violations_data["violations"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour"] = df["timestamp"].dt.hour
        df["date"] = df["timestamp"].dt.date

        # Violations over time
        st.markdown("#### 📈 Violations Over Time")
        df_time = df.groupby("date").size().reset_index(name="count")
        fig = px.line(
            df_time, x="date", y="count",
            template="plotly_dark",
            markers=True,
            color_discrete_sequence=["#00d4ff"],
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # Violations by hour
        st.markdown("#### 🕐 Violations by Hour of Day")
        df_hour = df.groupby("hour").size().reset_index(name="count")
        fig2 = px.bar(
            df_hour, x="hour", y="count",
            template="plotly_dark",
            color_discrete_sequence=["#ff8800"],
        )
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

        # Confidence distribution
        st.markdown("#### 🎯 Detection Confidence Distribution")
        fig3 = px.histogram(
            df, x="confidence", nbins=20,
            template="plotly_dark",
            color_discrete_sequence=["#00ff88"],
        )
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

    else:
        st.info("No violation data yet. Run some detections first!")


# ══════════════════════════════════════════════
# PAGE: VIOLATION LOG
# ══════════════════════════════════════════════
elif page == "📋 Violation Log":
    st.markdown("### 📋 Violation History")

    violations_data = api_get("/violations?limit=200")

    if violations_data and violations_data.get("violations"):
        df = pd.DataFrame(violations_data["violations"])

        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            severity_filter = st.multiselect(
                "Filter by Severity",
                ["CRITICAL", "HIGH", "LOW"],
                default=["CRITICAL", "HIGH", "LOW"]
            )
        with col2:
            mode_filter = st.multiselect(
                "Filter by Mode",
                ["construction", "campus"],
                default=["construction", "campus"]
            )
        with col3:
            st.markdown(f"**Total Records:** {len(df)}")

        # Apply filters
        filtered_df = df[
            df["severity"].isin(severity_filter) &
            df["mode"].isin(mode_filter)
        ]

        # Display table
        display_cols = ["id", "timestamp", "mode", "class_name", "message", "severity", "confidence"]
        st.dataframe(
            filtered_df[display_cols].sort_values("id", ascending=False),
            use_container_width=True,
            height=500,
        )

        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name=f"safevision_violations_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No violations logged yet. Run a detection first!")