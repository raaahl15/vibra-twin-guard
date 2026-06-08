import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ==============================================================================
# BAGIAN 1: MANAGEMENT HALAMAN & PENGUNCIAN TEMA UTAMA (CYBER DARK THEME)
# ==============================================================================
st.set_page_config(page_title="Vibra-Twin Guard", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0E1117 !important; color: #C9D1D9 !important; }
    .header-panel {
        background-color: #161B22; border-bottom: 3px solid #38BDF8;
        padding: 25px; border-radius: 10px; text-align: center; margin-bottom: 30px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }
    .header-panel h1 { color: #FFFFFF !important; font-weight: 800 !important; margin: 0; }
    .header-panel p { color: #38BDF8 !important; font-style: italic; }
    h2, h3, h4 { color: #FFFFFF !important; font-weight: 700 !important; }
    [data-testid="stMetricSimpleValue"] { color: #38BDF8 !important; font-weight: bold !important; font-size: 28px !important; }
    [data-testid="stMetricLabel"] { color: #8B949E !important; font-size: 13px !important; text-transform: uppercase;}
    [data-testid="stMetric"] {
        background-color: #161B22 !important; border-left: 5px solid #38BDF8 !important;
        padding: 18px !important; border-radius: 8px !important; box-shadow: 0 4px 6px rgba(0,0,0,0.15);
    }
    .section-title { color: #38BDF8 !important; font-weight: bold; margin-bottom: 15px; }
    .ai-advisory-box {
        background-color: #1C2128; border: 1px dashed #38BDF8;
        padding: 20px; border-radius: 8px; margin-top: 15px; box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .stDataFrame, table { background-color: #161B22 !important; color: #C9D1D9 !important; border-radius: 8px;}
    </style>
""", unsafe_allow_html=True)


# ==============================================================================
# BAGIAN 2: MEMUAT PRODUCTION MODEL ASLI (INTEGRATED AI ENGINE)
# ==============================================================================
@st.cache_resource
def load_production_engine():
    try:
        models = joblib.load('vibratwin_trained_models.joblib')
        le = joblib.load('machine_type_encoder.joblib')
        st.sidebar.success("✅ REAL PRODUCTION MODEL LOADED SUCCESSFULLY")
    except FileNotFoundError:
        st.sidebar.warning("⚠️ Menggunakan Fallback Engine (Jalankan cell export model terlebih dahulu)")
        from sklearn.ensemble import RandomForestClassifier
        np.random.seed(42)
        X_d = pd.DataFrame({
            'machine_type_encoded': np.random.choice([0,1,2], 100), 
            'dT': np.random.uniform(5,15,100), 
            'P_mech': np.random.uniform(1000,10000,100), 
            'M_os': np.random.uniform(500,15000,100), 
            'vibration_rpm_roll': 12.5, 
            'torque_ac_component': 2.1, 
            'tool_wear': np.random.uniform(0,250,100)
        })
        models = {}
        for t in ['twf', 'hdf', 'pwf', 'osf']:
            m = RandomForestClassifier(n_estimators=10, random_state=42)
            y_d = (X_d['dT'] < 8.6).astype(int) if t=='hdf' else (X_d['P_mech']>9000).astype(int)
            m.fit(X_d, y_d)
            models[t] = m

    thresholds = {'twf': 0.04, 'hdf': 0.04, 'pwf': 0.25, 'osf': 0.31}
    return models, thresholds

models, optimal_thresholds = load_production_engine()


# ==============================================================================
# BAGIAN 3: SIDEBAR CONTROL - VIRTUAL SHADOW GATEWAY
# ==============================================================================
st.sidebar.markdown("<p class='section-title'>⚙️ PHYSICAL TELEMETRY INPUT</p>", unsafe_allow_html=True)
m_type = st.sidebar.selectbox("Machine Type Structure:", ["L", "M", "H"])
air_temp = st.sidebar.slider("Air Temperature [K]", 295.0, 305.0, 298.0, 0.1)
process_temp = st.sidebar.slider("Process Temperature [K]", 304.0, 315.0, 310.0, 0.1)
rotational_speed = st.sidebar.slider("Rotational Speed [rpm]", 1100, 2800, 1500, 10)
torque = st.sidebar.slider("Torque [Nm]", 3.8, 76.6, 40.0, 0.1)
tool_wear = st.sidebar.slider("Tool Wear Accumulation [min]", 0, 250, 60, 1)

st.sidebar.markdown("### 📈 RUL FORECASTER SETTINGS")
wear_rate = st.sidebar.slider("Laju Keausan Pahat (min/jam):", 0.5, 5.0, 1.5, 0.1)


# ==============================================================================
# BAGIAN 4: PHYSICS FEATURE ENGINEERING (SOFT-SENSORS)
# ==============================================================================
dT = process_temp - air_temp
P_mech = torque * (rotational_speed * 2 * np.pi / 60)
M_os = tool_wear * torque

type_mapping = {"L": 0, "M": 1, "H": 2}
type_enc = type_mapping[m_type]
limit_osf = {"L": 11000, "M": 12000, "H": 13000}[m_type]

input_data = pd.DataFrame([{
    'machine_type_encoded': type_enc, 'dT': dT, 'P_mech': P_mech, 'M_os': M_os,
    'vibration_rpm_roll': 12.5, 'torque_ac_component': 2.1, 'tool_wear': tool_wear
}])


# ==============================================================================
# BAGIAN 5: INTERFACE RENDERING & ADVANCED PROGNOSTIC - PRESCRIPTIVE REPORT
# ==============================================================================
st.markdown("""
    <div class="header-panel">
        <h1>VIBRA-TWIN GUARD CONTROL PANEL</h1>
        <p>Real-time Industrial IoT Digital Twin & Integrated Maintenance Engine</p>
    </div>
""", unsafe_allow_html=True)

if process_temp < air_temp:
    st.sidebar.error("🚨 SENSOR ANOMALY: Temperatur proses tidak boleh lebih rendah dari udara ambien!")

st.subheader("I. Virtual Soft-Sensors Real-time Telemetry")
col1, col2, col3, col4 = st.columns(4)
with col1: st.metric(label="Thermal Differential (ΔT)", value=f"{dT:.2f} K")
with col2: st.metric(label="Mechanical Power (P_mech)", value=f"{P_mech:.1f} W")
with col3: st.metric(label="Overstrain Metric (M_os)", value=f"{M_os:.1f} minNm")

remaining_wear_capacity = max(0, (limit_osf / max(1.0, torque)) - tool_wear)
rul_hours = remaining_wear_capacity / wear_rate
with col4: st.metric(label="Estimated Remaining Useful Life (RUL)", value=f"{rul_hours:.1f} Jam")

st.markdown("<br><hr style='border-color: #30363D;'><br>", unsafe_allow_html=True)

st.subheader("II. Multi-Label Failure Risk Boundary")
risk_list = []
any_critical = False
critical_modes = []

for t in ['twf', 'hdf', 'pwf', 'osf']:
    p = models[t].predict_proba(input_data)[0][1]
    th = optimal_thresholds[t]
    if p >= th:
        status = "⚠️ CRITICAL / MAINTENANCE REQUIRED"
        any_critical = True
        critical_modes.append(t)
    else:
        status = "✅ NOMINAL OPERATION"

    risk_list.append({
        "Mode Kegagalan": t.upper(), "Estimasi Probabilitas": f"{p*100:.1f}%",
        "Ambang Batas Finansial (Threshold)": f"{th*100:.1f}%", "Status Keputusan Sistem": status
    })
st.dataframe(pd.DataFrame(risk_list), width="stretch", hide_index=True)

# ==============================================================================
# SINGLE RENDER SINGLE STRING BUILDER FOR AI PRESCRIPTIVE ENGINE BOX
# ==============================================================================
st.markdown("<br>", unsafe_allow_html=True)

if any_critical:
    ai_box_content = """
    <div class='ai-advisory-box'>
        <h4 style='margin-top:0; color:#38BDF8; margin-bottom:12px;'>🤖 AI Prescriptive Advisory Engine:</h4>
    """
    
    if 'hdf' in critical_modes or dT < 8.6:
        ai_box_content += "<p style='margin-bottom:8px; color:#C9D1D9;'>- <b>Mitigasi Termal:</b> Laju disipasi panas kritis (<span style='color:#38BDF8;'>&Delta;T &lt; 8.6 K</span>). Segera tingkatkan aliran <i>coolant</i> (cairan pendingin) dan batasi putaran spindle di bawah 1380 RPM.</p>"
    
    if 'pwf' in critical_modes or P_mech > 9000 or P_mech < 3500:
        ai_box_content += "<p style='margin-bottom:8px; color:#C9D1D9;'>- <b>Mitigasi Energi Mekanis:</b> Overload fisis terdeteksi pada motor terhitung daya luar batas aman. Reduksi <i>Torque</i> pemotongan dengan menurunkan kedalaman makan pisau (<i>feed depth</i>).</p>"
    
    if 'osf' in critical_modes or M_os > limit_osf:
        ai_box_content += f"<p style='margin-bottom:8px; color:#C9D1D9;'>- <b>Mitigasi Overstrain Struktural:</b> Akumulasi momen lelah material telah melampaui batas aman tipe mesin ({limit_osf} minNm). Jadwalkan penggantian mata pisau fasa tunggal dalam waktu sebelum estimasi RUL habis.</p>"
        
    ai_box_content += "</div>"
    st.markdown(ai_box_content, unsafe_allow_html=True)
else:
    st.markdown("""
        <div class='ai-advisory-box'>
            <h4 style='margin-top:0; color:#38BDF8; margin-bottom:12px;'>🤖 AI Prescriptive Advisory Engine:</h4>
            <p style='color:#C9D1D9; margin:0;'>✅ Semua parameter beroperasi dalam kondisi nominal fisis ideal. Tidak ada tindakan pemeliharaan korektif yang diperlukan saat ini.</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br><hr style='border-color: #30363D;'><br>", unsafe_allow_html=True)

st.subheader("III. Diagnostic Explainable AI (SHAP Feature Contribution proksi)")
fig, ax = plt.subplots(figsize=(11, 3.2))
fig.patch.set_facecolor('#0E1117')
ax.set_facecolor('#161B22')

fitur = ['Tool Wear Accumulation', 'Overstrain Metric (M_os)', 'Mechanical Power (P_mech)', 'Thermal Differential (dT)']
val = [tool_wear*0.02, (M_os-7000)*0.0001, (P_mech-4000)*0.0001, (10-dT)*0.05]

colors_bar = ['#38BDF8' if x >= 0 else '#1E3A8A' for x in val]
sns.barplot(x=val, y=fitur, hue=fitur, palette=colors_bar, ax=ax, legend=False)
ax.axvline(x=0, color='#8B949E', linestyle='--', linewidth=1.0)
ax.tick_params(colors='#C9D1D9', labelsize=10)
ax.set_xlabel('Kekuatan Pengaruh Dorongan Faktor Risiko (SHAP value)', color='#8B949E', fontsize=10)
sns.despine(left=True, bottom=True)
ax.grid(color='#30363D', linestyle=':', linewidth=0.6)
plt.tight_layout()
st.pyplot(fig)
