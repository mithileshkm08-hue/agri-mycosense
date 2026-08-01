import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go  # <-- ADD THIS LINE
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime

# ---------------------------------------------------------
# HELPER: LAYER 2 & LAYER 3 - VISUAL AI & BATCH GRADING ENGINE
# ---------------------------------------------------------
def run_visual_morphology_ai(sample_seed=42):
    np.random.seed(sample_seed)
    total_kernels = 100
    
    # Layer 2: Simulated OpenCV Morphological & Color Detection
    broken = np.random.randint(1, 8)
    shriveled = np.random.randint(0, 5)
    foreign_matter = np.random.randint(0, 3)
    
    healthy = total_kernels - (broken + shriveled + foreign_matter)
    
    # Formula: Defect Ratio = ((Broken + Shriveled + Foreign Matter) / Total Kernels) * 100
    defect_ratio = round(((broken + shriveled + foreign_matter) / total_kernels) * 100, 1)
    
    # Uniformity Index (UI %) calculation
    uniformity_index = round(max(50.0, 92.0 - (defect_ratio * 1.8) + np.random.uniform(-3, 3)), 1)
    
    # Layer 3: Final Output Grading Logic
    if defect_ratio < 5.0 and uniformity_index > 75.0:
        grade = "Grade 1 (Premium Seed Quality)"
        grade_desc = "Top export price"
        status_icon = "🟢"
    elif defect_ratio < 15.0:
        grade = "Grade 2 (Standard Milling Quality)"
        grade_desc = "Standard domestic flour mills"
        status_icon = "🟡"
    else:
        grade = "Grade 3 (Discounted / Feed Quality)"
        grade_desc = "Animal feed or ethanol production"
        status_icon = "🔴"
        
    return {
        "total": total_kernels,
        "healthy": healthy,
        "broken": broken,
        "shriveled": shriveled,
        "foreign_matter": foreign_matter,
        "defect_ratio": defect_ratio,
        "uniformity_index": uniformity_index,
        "grade": grade,
        "grade_desc": grade_desc,
        "status_icon": status_icon
    }


if "sack_grains" not in st.session_state:
    st.session_state.sack_grains = {
        "STACK-A4-BAG012": "Paddy / Rice",
        "STACK-A4-BAG011": "Wheat",
        "STACK-A4-BAG010": "Paddy / Rice",
        "STACK-A3-BAG005": "Maize / Corn",
        "STACK-A3-BAG004": "Barley"
    }
if "sack_grains" not in st.session_state:
    st.session_state.sack_grains = {
        "STACK-A4-BAG012": "Paddy / Rice",
        "STACK-A4-BAG011": "Wheat",
        "STACK-A4-BAG010": "Paddy / Rice",
        "STACK-A3-BAG005": "Maize / Corn",
        "STACK-A3-BAG004": "Barley"
    }

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Agri-MycoSense Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Dark Mode & Styling
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stMetric {
        background-color: #1E222D;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #2E3440;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# ML MODEL SETUP & INITIALIZATION
# ---------------------------------------------------------
@st.cache_resource
def train_dummy_ml_model():
    """Trains a quick Random Forest Classifier for simulation."""
    np.random.seed(42)
    # Features: [MQ135, MQ3, Temperature, Humidity]
    X_clean = np.random.normal(loc=[150, 100, 26, 45], scale=[20, 15, 2, 5], size=(200, 4))
    y_clean = np.zeros(200)

    X_rot = np.random.normal(loc=[450, 400, 32, 75], scale=[40, 35, 3, 8], size=(200, 4))
    y_rot = np.ones(200)

    X = np.vstack((X_clean, X_rot))
    y = np.hstack((y_clean, y_rot))

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model

clf = train_dummy_ml_model()

# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.image("https://img.icons8.com/color/96/wheat.png", width=60)
st.sidebar.title("Agri-MycoSense")
st.sidebar.subheader("Live Node Settings")
st.sidebar.markdown("---")
st.sidebar.subheader("📦 Assign Grain per Sack ID")

grain_options = ["Paddy / Rice", "Wheat", "Maize / Corn", "Barley"]

with st.sidebar.expander("Edit Sack Grain Assignments", expanded=True):
    for sack_id in list(st.session_state.sack_grains.keys()):
        st.session_state.sack_grains[sack_id] = st.selectbox(
            f"Grain for {sack_id}:",
            options=grain_options,
            index=grain_options.index(st.session_state.sack_grains[sack_id]),
            key=f"select_{sack_id}"
        )
# =========================================================


# =========================================================
# MAIN DASHBOARD PAGE CONTENT (Title, KPI Cards, Charts)
# =========================================================
st.title("Agri-MycoSense Dashboard")

grain_type = st.sidebar.selectbox("Select Grain Type", ["Wheat", "Paddy/Rice", "Maize (Corn)", "Barley"])
warehouse_id = st.sidebar.text_input("Warehouse Stack / Sack ID", "STACK-A4-BAG012")

st.sidebar.markdown("---")
st.sidebar.subheader("Simulate Probe Data")
mq135_input = st.sidebar.slider("MQ-135 (Air Quality/Gases - ppm)", 50, 800, 220)
mq3_input = st.sidebar.slider("MQ-3 (Alcohol/mVOCs - ppm)", 50, 800, 180)
temp_input = st.sidebar.slider("Temperature (°C)", 15.0, 45.0, 28.5)
humid_input = st.sidebar.slider("Relative Humidity (%)", 20.0, 95.0, 55.0)

# Run Inference
input_data = np.array([[mq135_input, mq3_input, temp_input, humid_input]])
rot_probability = clf.predict_proba(input_data)[0][1] * 100

# ---------------------------------------------------------
# HEADER SECTION
# ---------------------------------------------------------
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("🌾 Agri-MycoSense Storage Intelligence")
    st.caption(f"Real-time Fungal Rot Risk Detection • Target: **{grain_type}** ({warehouse_id})")

with col_head2:
    st.write("")
    if rot_probability > 70:
        st.error("🚨 HIGH ROT RISK DETECTED")
    elif rot_probability > 35:
        st.warning("⚠️ MODERATE RISK")
    else:
        st.success("✅ OPTIMAL CONDITION")

st.markdown("---")

# ---------------------------------------------------------
# METRICS OVERVIEW
# ---------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Fungal Risk Score", f"{rot_probability:.1f}%", delta=f"{rot_probability - 50:.1f}%", delta_color="inverse")
m2.metric("MQ-135 Gas", f"{mq135_input} ppm")
m3.metric("MQ-3 mVOCs", f"{mq3_input} ppm")
m4.metric("Temperature", f"{temp_input:.1f} °C")
m5.metric("Humidity", f"{humid_input:.1f} %")

st.markdown("###")

# ---------------------------------------------------------
# VISUALIZATIONS
# ---------------------------------------------------------
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📊 30-Second Sampling Response Curve")
    
    # Generate continuous curve based on input
    time_series = np.linspace(0, 30, 30)
    mq135_curve = mq135_input * (1 - np.exp(-time_series / 8)) + np.random.normal(0, 3, 30)
    mq3_curve = mq3_input * (1 - np.exp(-time_series / 8)) + np.random.normal(0, 2, 30)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_series, y=mq135_curve, mode='lines+markers', name='MQ-135 (Air Quality)', line=dict(color='#00D2FF', width=3)))
    fig.add_trace(go.Scatter(x=time_series, y=mq3_curve, mode='lines+markers', name='MQ-3 (mVOCs/Alcohol)', line=dict(color='#FF416C', width=3)))

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Sampling Time (seconds)",
        yaxis_title="Concentration (ppm)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("🎯 ML Risk Gauge")
    
    gauge_fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = rot_probability,
        domain = {'x': [0, 1], 'y': [0, 1]},
        gauge = {'axis': {'range': [0, 100]}}
    ))
    st.plotly_chart(gauge_fig, use_container_width=True)
# DISPLAY: VISUAL MORPHOLOGY AI & BATCH GRADING ENGINE
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📷 Layer 2 & 3: Visual Morphology AI & Batch Grading Engine")

visual_data = run_visual_morphology_ai(sample_seed=int(mq135_input) % 50 + 1)

col_g1, col_g2, col_g3 = st.columns([2, 1, 1])

with col_g1:
    st.metric(
        label="Commercial Batch Grade", 
        value=f"{visual_data['status_icon']} {visual_data['grade']}",
        delta=visual_data['grade_desc']
    )

with col_g2:
    st.metric(
        label="Defect Ratio (%)", 
        value=f"{visual_data['defect_ratio']}%", 
        delta="Target < 5%" if visual_data['defect_ratio'] < 5 else "High Defects", 
        delta_color="inverse" if visual_data['defect_ratio'] >= 5 else "normal"
    )

with col_g3:
    st.metric(
        label="Uniformity Index (UI %)", 
        value=f"{visual_data['uniformity_index']}%", 
        delta="Required > 75%" if visual_data['uniformity_index'] > 75 else "Low Uniformity",
        delta_color="normal" if visual_data['uniformity_index'] > 75 else "inverse"
    )

with st.expander("🔍 View Layer 2 OpenCV Parameters & ML Model Benchmark"):
    st.write("**OpenCV 8 Mathematical Parameters Extracted:**")
    
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        st.markdown("""
        1. **Area & Perimeter:** Overall grain size measurement.
        2. **Aspect Ratio ($\text{Length} \div \text{Width}$):** Normal ($\approx 1.8$), Shriveled ($\ge 2.4$), Broken ($\approx 1.2$).
        3. **Solidity ($\frac{\text{Grain Area}}{\text{Outer Shell Area}}$):** Smooth whole grains ($\approx 0.95$) vs cracked edges ($\le 0.75$).
        4. **Eccentricity:** Roundness vs. oval shape quantification.
        """)
    with f_col2:
        st.markdown("""
        5. **Hue ($H$):** Color discoloration from fungal mold or staining.
        6. **Saturation ($S$):** Severity of discoloration.
        7. **Value ($V$):** Detection of dark dirt or foreign seeds.
        8. **Kernel Count:** Sample tray particle segmentation.
        """)

    st.write("**Benchmarked ML Models:** XGBoost (Winner), SVM, Random Forest, MLP Neural Net, KNN.")

    breakdown_df = pd.DataFrame({
        "Category": ["Healthy Kernels", "Broken Kernels", "Shriveled Kernels", "Foreign Matter"],
        "Kernel Count": [visual_data["healthy"], visual_data["broken"], visual_data["shriveled"], visual_data["foreign_matter"]],
        "Percentage (%)": [
            f"{(visual_data['healthy']/visual_data['total'])*100:.1f}%",
            f"{(visual_data['broken']/visual_data['total'])*100:.1f}%",
            f"{(visual_data['shriveled']/visual_data['total'])*100:.1f}%",
            f"{(visual_data['foreign_matter']/visual_data['total'])*100:.1f}%"
        ]
    })
    st.dataframe(breakdown_df, use_container_width=True)
    # ---------------------------------------------------------
# HISTORICAL SCAN LOG TABLE WITH COMMERCIAL RATINGS
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📋 Recent Bag Scan Logs")

sack_ids = ["STACK-A4-BAG012", "STACK-A4-BAG011", "STACK-A4-BAG010", "STACK-A3-BAG005", "STACK-A3-BAG004"]

logs_df = pd.DataFrame({
    "Timestamp": [datetime.now().strftime("%Y-%m-%d %H:%M:%S") for _ in range(5)],
    "Sack ID": sack_ids,
    "Grain Type": [st.session_state.sack_grains.get(sid, "Paddy / Rice") for sid in sack_ids],
    "MQ-135": [mq135_input, 180, 210, 520, 140],
    "MQ-3": [mq3_input, 110, 130, 480, 90],
    "Temp (°C)": [temp_input, 27.2, 28.0, 33.1, 25.8],
    "Fungal Risk": [
        f"{rot_probability:.1f}% (" + ("HIGH" if rot_probability > 70 else ("MEDIUM" if rot_probability > 35 else "LOW")) + ")",
        "12.0% (LOW)", "18.5% (LOW)", "88.2% (HIGH)", "8.4% (LOW)"
    ],
    "Market Rating": [
        visual_data["grade"],
        "Grade 1 (Premium Seed Quality)",
        "Grade 1 (Premium Seed Quality)",
        "Grade 3 (Discounted / Feed Quality)",
        "Grade 2 (Standard Milling Quality)"
    ]
})

st.dataframe(logs_df, use_container_width=True)