import os
import io
import json
import tempfile
import threading
from typing import Dict, Any, List

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import pyttsx3
from gtts import gTTS

from predictor import predict_review

# ==================================================
# 1. Page Configuration & Setup
# ==================================================
st.set_page_config(
    page_title="ReviewShield AI - Fake Review Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Threading lock for the pyttsx3 engine to ensure SAPI5 is accessed thread-safely
tts_lock = threading.Lock()

# Paths configuration
LOGO_PATH = "logo.png"
METRICS_PATH = "model/metrics.json"

# Initialize Session State
if "history" not in st.session_state:
    st.session_state.history = []
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "speech_text" not in st.session_state:
    st.session_state.speech_text = None
if "trigger_audio" not in st.session_state:
    st.session_state.trigger_audio = False

# ==================================================
# 2. Styling (Custom CSS)
# ==================================================
st.markdown(
    """
    <style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    /* Core fonts and styles */
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    /* App background */
    .stApp {
        background: radial-gradient(circle at top right, #111827, #070a13);
    }
    
    /* Style Streamlit containers with border=True as premium cards */
    div[data-testid="stVerticalBlockBorderLevel1"] {
        background: rgba(17, 24, 39, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        padding: 24px !important;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3) !important;
        backdrop-filter: blur(12px) !important;
        transition: transform 0.25s ease, border-color 0.25s ease !important;
    }
    div[data-testid="stVerticalBlockBorderLevel1"]:hover {
        transform: translateY(-2px) !important;
        border-color: rgba(56, 189, 248, 0.3) !important;
    }
    
    /* Metric stats styling */
    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        margin-top: 5px;
    }
    .metric-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #94a3b8;
    }
    
    /* Header Gradient styling */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 3rem;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #94a3b8;
        margin-bottom: 25px;
    }
    
    /* Colors and alert cards */
    .result-genuine {
        border-left: 6px solid #10b981;
        background: rgba(16, 185, 129, 0.08);
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 20px;
    }
    .result-fake {
        border-left: 6px solid #ef4444;
        background: rgba(239, 68, 68, 0.08);
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 20px;
    }
    
    .genuine-text {
        color: #10b981;
        font-weight: 700;
    }
    .fake-text {
        color: #ef4444;
        font-weight: 700;
    }
    
    /* Standard streamlit elements customization */
    .stTextArea>div>div>textarea {
        background-color: rgba(15, 23, 42, 0.6);
        color: #f1f5f9;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
    }
    .stTextArea>div>div>textarea:focus {
        border-color: #38bdf8;
        box-shadow: 0 0 0 1px #38bdf8;
    }
    
    /* Hide empty sidebar area completely if it renders on older streamlit versions */
    [data-testid="stSidebar"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==================================================
# 3. Helper Functions
# ==================================================
def load_metrics() -> Dict[str, Any]:
    """Loads metrics configuration from metrics.json."""
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def text_to_speech_bytes(text: str) -> bytes:
    """
    Converts string speech to audio bytes offline with pyttsx3,
    falling back to online gTTS if pyttsx3 raises error.
    """
    # 1. Offline Engine (Preferred)
    try:
        with tts_lock:
            engine = pyttsx3.init()
            # Set speed and volume characteristics
            engine.setProperty('rate', 145)
            engine.setProperty('volume', 1.0)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                temp_wav_path = f.name
            
            engine.save_to_file(text, temp_wav_path)
            engine.runAndWait()
            
            with open(temp_wav_path, "rb") as f_in:
                audio_data = f_in.read()
            
            # Clean up temp file
            if os.path.exists(temp_wav_path):
                os.unlink(temp_wav_path)
                
            return audio_data
    except Exception as pytts_err:
        # 2. Fallback to gTTS
        try:
            tts = gTTS(text=text, lang='en')
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            return fp.read()
        except Exception as gtts_err:
            st.error(f"TTS Speech Engines failed. Offline SAPI5: {str(pytts_err)} | Online gTTS: {str(gtts_err)}")
            return b""


def build_plotly_donut(prob_genuine: float, prob_fake: float) -> go.Figure:
    """Builds interactive Plotly Donut chart representing prediction probabilities."""
    fig = go.Figure(data=[go.Pie(
        labels=['Genuine', 'Fake'],
        values=[prob_genuine, prob_fake],
        hole=.55,
        marker=dict(colors=['#10B981', '#EF4444']),
        textinfo='percent+label',
        hoverinfo='label+percent',
        textfont=dict(size=14, color='#ffffff'),
        insidetextorientation='horizontal'
    )])
    fig.update_layout(
        showlegend=False,
        margin=dict(t=15, b=15, l=15, r=15),
        height=210,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f1f5f9', family='Plus Jakarta Sans')
    )
    return fig


def build_plotly_gauge(confidence: float, label: str) -> go.Figure:
    """Builds interactive Plotly Gauge indicating model confidence level."""
    color = '#10B981' if label == 'Genuine' else '#EF4444'
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Classifier Confidence", 'font': {'size': 15, 'color': '#94a3b8', 'family': 'Plus Jakarta Sans'}},
        number={'suffix': "%", 'font': {'color': '#ffffff', 'size': 32, 'family': 'Outfit'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#94a3b8', 'tickwidth': 1},
            'bar': {'color': color, 'thickness': 0.8},
            'bgcolor': 'rgba(30, 41, 59, 0.4)',
            'borderwidth': 1,
            'bordercolor': "rgba(255, 255, 255, 0.1)",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(255, 255, 255, 0.02)'},
                {'range': [50, 85], 'color': 'rgba(255, 255, 255, 0.05)'},
                {'range': [85, 100], 'color': 'rgba(255, 255, 255, 0.1)'}
            ]
        }
    ))
    fig.update_layout(
        margin=dict(t=35, b=10, l=15, r=15),
        height=210,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#f1f5f9', family='Plus Jakarta Sans')
    )
    return fig

# ==================================================
# 4. Header Section
# ==================================================
st.markdown("<h1 class='main-title' style='margin-top: 0px;'>ReviewShield AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Real-Time Fake & Deceptive Review Detection Engine</p>", unsafe_allow_html=True)


# ==================================================
# 5. Review Input Area
# ==================================================
with st.container(border=True):
    st.subheader("Analyze Review Content")

    # Bind text area to session state key to enable programmatic clearing
    review_input = st.text_area(
        "Paste the review content below:",
        height=150,
        key="review_text_area",
        placeholder="Write or copy-paste a product review here..."
    )

    # Layout buttons below input: Analyze Review, Clear Input, Auto-play Checkbox
    col_analyze, col_clear, col_opts = st.columns([1.5, 1.2, 2.5])

    with col_opts:
        auto_speak = st.checkbox("Auto-play Audio Result", value=True, help="Automatically read the analysis result out loud.")

    with col_analyze:
        analyze_clicked = st.button("🔍 Analyze Review", type="primary", use_container_width=True)

    with col_clear:
        def clear_inputs():
            st.session_state.review_text_area = ""
            st.session_state.prediction_result = None
            st.session_state.audio_bytes = None
            st.session_state.speech_text = None
            st.session_state.trigger_audio = False

        st.button("🧹 Clear Input", use_container_width=True, on_click=clear_inputs)

# Processing prediction
if analyze_clicked:
    # Clear previous result states
    st.session_state.prediction_result = None
    st.session_state.audio_bytes = None
    st.session_state.speech_text = None
    st.session_state.trigger_audio = False
    
    # 1. Validation checks
    if not review_input.strip():
        st.error("⚠️ Input is empty. Please enter a product review to analyze.")
    elif len(review_input.strip()) < 5:
        st.error("⚠️ The review is too short to analyze. Please provide a more detailed review (min 5 characters).")
    else:
        with st.spinner("Analyzing review semantics using Machine Learning..."):
            # 2. Get Prediction
            result = predict_review(review_input)
            
            if result.get("error"):
                st.error(f"❌ Analysis failed: {result['error']}")
            else:
                # 3. Store Results in Session State
                st.session_state.prediction_result = result
                
                # Format text for speech
                prediction_label = result["prediction"]
                confidence_int = int(round(result["confidence"]))
                speech_text = f"This review appears to be {prediction_label} with {confidence_int} percent confidence."
                st.session_state.speech_text = speech_text
                
                # 4. Generate Speech Bytes
                audio_bytes = text_to_speech_bytes(speech_text)
                st.session_state.audio_bytes = audio_bytes
                
                if auto_speak and audio_bytes:
                    st.session_state.trigger_audio = True
                
                # 5. Append to History
                st.session_state.history.insert(0, {
                    "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Review Content": review_input[:95] + "..." if len(review_input) > 95 else review_input,
                    "Prediction": result["prediction"],
                    "Confidence": f"{result['confidence']}%",
                    "Prob Genuine": f"{result['prob_genuine']}%",
                    "Prob Fake": f"{result['prob_fake']}%"
                })

# ==================================================
# 6. Render Results Dashboard
# ==================================================
if st.session_state.prediction_result:
    res = st.session_state.prediction_result
    pred = res["prediction"]
    conf = res["confidence"]
    prob_fake = res["prob_fake"]
    prob_genuine = res["prob_genuine"]
    
    st.markdown("---")
    st.subheader("Analysis Dashboard")
    
    # Grid Layout: Results, Donut, Gauge
    col_res, col_donut, col_gauge = st.columns([2, 1.5, 1.5])
    
    with col_res:
        with st.container(border=True):
            st.markdown("<h4 style='margin-top:0;'>Prediction Verdict</h4>", unsafe_allow_html=True)
            
            # Color specific formatting cards
            if pred == "Genuine":
                st.markdown(
                    f"""
                    <div class='result-genuine'>
                        <h3 style='margin:0;color:#10b981;'>Genuine Review detected</h3>
                        <p style='margin:5px 0 0 0;font-size:0.95rem;color:#f1f5f9;'>
                            This review exhibits organic phrasing, detailed contextual information, and typical user semantic distributions.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class='result-fake'>
                        <h3 style='margin:0;color:#ef4444;'>Fake / Deceptive review detected</h3>
                        <p style='margin:5px 0 0 0;font-size:0.95rem;color:#f1f5f9;'>
                            This review matches patterns typical of machine-generated, repetitive, or incentivized feedback.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            # Progress Bar Confidence
            st.write(f"Verification confidence: **{conf}%**")
            st.progress(conf / 100.0)
            
            # Audio speak controller
            if st.session_state.audio_bytes:
                if st.button("🔊 Speak Result", use_container_width=True):
                    st.session_state.trigger_audio = True
                    st.rerun()
        
    with col_donut:
        with st.container(border=True):
            st.markdown("<h4 style='margin-top:0;text-align:center;'>Class Probabilities</h4>", unsafe_allow_html=True)
            st.plotly_chart(build_plotly_donut(prob_genuine, prob_fake), use_container_width=True, config={'displayModeBar': False})
        
    with col_gauge:
        with st.container(border=True):
            st.markdown("<h4 style='margin-top:0;text-align:center;'>Model Confidence</h4>", unsafe_allow_html=True)
            st.plotly_chart(build_plotly_gauge(conf, pred), use_container_width=True, config={'displayModeBar': False})

    # Invisible auto-play audio player
    if st.session_state.get("trigger_audio", False) and st.session_state.audio_bytes:
        st.audio(st.session_state.audio_bytes, format="audio/wav", autoplay=True)
        st.session_state.trigger_audio = False

    # Detailed Probability Cards
    st.write("")
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        with st.container(border=True):
            st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("<div class='metric-label'>Genuine Probability</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='metric-value genuine-text'>{prob_genuine}%</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
    with col_c2:
        with st.container(border=True):
            st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("<div class='metric-label'>Fake / Deceptive Probability</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='metric-value fake-text'>{prob_fake}%</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ==================================================
# 7. Prediction History
# ==================================================
if st.session_state.history:
    st.markdown("---")
    st.subheader("Session Analysis History")
    
    # Styled history dataframe
    df_history = pd.DataFrame(st.session_state.history)
    
    # Color labeling helper for printing
    def highlight_preds(val: str) -> str:
        if val == "Genuine":
            return 'background-color: rgba(16, 185, 129, 0.15); color: #10b981; font-weight: bold;'
        elif val == "Fake":
            return 'background-color: rgba(239, 68, 68, 0.15); color: #ef4444; font-weight: bold;'
        return ''

    # Apply conditional colors
    styled_df = df_history.style.map(highlight_preds, subset=["Prediction"])
    
    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True
    )
    
    # Action buttons for history
    col_clear, col_hist_spacer = st.columns([1, 5])
    with col_clear:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.session_state.prediction_result = None
            st.session_state.audio_bytes = None
            st.session_state.speech_text = None
            st.session_state.trigger_audio = False
            st.rerun()

# Expander and footer removed as requested
