import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import librosa
import joblib
import os
import matplotlib.pyplot as plt
from keras.models import load_model

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Speech Emotion Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================
# THEME: DEEP NAVY + ROYAL BLUE + PURPLE
# =========================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: linear-gradient(
        135deg, #080F25, #101D3D, #17183D
    );
    color: #F1F5FF;
    caret-color: transparent !important;
}

.stApp * {
    caret-color: transparent !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stDecoration"] {
    background: #080F25 !important;
}

/* Reduce empty space at the top */
[data-testid="stAppViewBlockContainer"] {
    padding-top: 0rem !important;
    margin-top: 0rem !important;
}

[data-testid="stMainBlockContainer"] {
    padding-top: 0rem !important;
    margin-top: 0rem !important;
}
/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #0C1630;
    border-right: 1px solid #263D70;
}

/* PAGE SPACING */

.block-container {
    padding-top: 0rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* TEXT */

h1, h2, h3, p, label {
    color: #F1F5FF !important;
}

.dashboard-title {
    font-size: 32px;
    font-weight: 700;
    color: #FFFFFF;
}

.dashboard-subtitle {
    color: #A5B4D4;
    font-size: 14px;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(
        135deg,
        #142750,
        #20265A
    );
    border: 1px solid #344C89;
    padding: 22px;
    border-radius: 15px;
    min-height: 115px;
    box-shadow: 0 5px 20px rgba(0, 0, 0, 0.18);
}

.metric-label {
    color: #A5B4D4;
    font-size: 13px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 700;
    margin-top: 8px;
}

/* RESULT PANELS */

.panel {
    background: linear-gradient(
        145deg,
        #111F40,
        #191D49
    );
    border: 1px solid #344477;
    border-radius: 16px;
    padding: 22px;
}

/* BUTTON */

.stButton > button {
    width: 100%;
    background: linear-gradient(
        90deg,
        #315FEA,
        #7959D9
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 600;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #4778FF,
        #9875F5
    );
    color: white;
    border: none;
}

.stButton > button:disabled {
    background: linear-gradient(
        90deg,
        #315FEA,
        #7959D9
    );
    color: white;
    opacity: 0.75;
}

/* AUDIO UPLOADER */

[data-testid="stFileUploader"] {
    background-color: #121F40;
    border: 1px dashed #627BC1;
    border-radius: 12px;
    padding: 15px;
}

/* DIVIDERS */

hr {
    border-color: #2D416E;
}

/* CAPTIONS */

.stCaption, small {
    color: #A5B4D4 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD MODEL FILES
# =========================================

@st.cache_resource
def load_all_models():

    model = load_model("final_emotion_model.keras")
    scaler = joblib.load("scaler.pkl")
    le = joblib.load("label_encoder.pkl")

    return model, scaler, le


try:
    model, scaler, le = load_all_models()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =========================================
# FEATURE EXTRACTION
# =========================================

def extract_features(file_path):

    try:

        audio, sr = librosa.load(
            file_path,
            duration=5.0
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=40
        )

        return np.mean(mfcc.T, axis=0)

    except Exception as e:

        st.error(f"Feature extraction error: {e}")
        return None


# =========================================
# EMOTION PREDICTION
# =========================================

def predict_emotion(audio_path):

    features = extract_features(audio_path)

    if features is None:
        return None, None

    features = scaler.transform([features])

    prediction = model(
        features,
        training=False
    ).numpy()

    predicted_index = np.argmax(prediction)

    predicted_label = le.inverse_transform(
        [predicted_index]
    )[0]

    class_probs = prediction[0]

    confidence_scores = {
        le.classes_[i]: float(class_probs[i])
        for i in range(len(le.classes_))
    }

    return predicted_label, confidence_scores


# =========================================
# AUTOMATIC SCROLL FUNCTION
# =========================================

def scroll_to_results():

    components.html("""
    <script>
    const scrollResults = () => {
        try {
            const doc = window.parent.document;
            const target = doc.getElementById("analysis-results");

            if (target) {
                target.scrollIntoView({
                    behavior: "smooth",
                    block: "start"
                });
            }
        } catch (error) {
            console.log("Scroll error:", error);
        }
    };

    setTimeout(scrollResults, 500);
    setTimeout(scrollResults, 1200);
    setTimeout(scrollResults, 2000);
    </script>
    """, height=1)


# =========================================
# SIDEBAR
# =========================================

with st.sidebar:

    st.markdown("## 🎙️ Speech AI")

    st.caption("EMOTION INTELLIGENCE DASHBOARD")

    st.markdown("---")

    st.markdown("### 📊 Project Overview")

    st.write(
        "An AI-powered speech emotion detection "
        "system using deep learning."
    )

    st.markdown("---")

    st.markdown("### 🧠 Model Information")

    st.write("**Model:** Neural Network")
    st.write("**Algorithm:** Keras")
    st.write("**Features:** 40 MFCC")
    st.write("**Input:** WAV Audio")

    st.markdown("---")

    st.markdown("### 😊 Supported Emotions")

    for emotion_name in le.classes_:
        st.write(f"• {emotion_name.title()}")

    st.markdown("---")

    st.caption(
        "Built with Python + Streamlit + TensorFlow"
    )


# =========================================
# DASHBOARD HEADER
# =========================================

st.markdown(
    '<div class="dashboard-title">'
    'Speech Emotion Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'AI-powered voice emotion analysis and insights'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("")


# =========================================
# TOP METRIC CARDS
# =========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AI MODEL</div>
        <div class="metric-value">Deep Learning</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AUDIO FORMAT</div>
        <div class="metric-value">WAV Audio</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">SUPPORTED EMOTIONS</div>
        <div class="metric-value">{len(le.classes_)}</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("")
st.markdown("---")


# =========================================
# AUDIO UPLOAD SECTION
# =========================================

left, right = st.columns([1, 2], gap="large")

with left:

    st.markdown("### 🎧 Upload Audio")

    st.caption(
        "Upload a WAV file to analyze the speaker's emotion."
    )

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav"]
    )

    if uploaded_file is not None:

        st.audio(
            uploaded_file.getvalue(),
            format="audio/wav"
        )

        analyze = st.button(
            "🔍 Analyze Emotion",
            use_container_width=True
        )

    else:

        analyze = False

        st.info(
            "Please upload a WAV audio file to begin."
        )


# =========================================
# ANALYSIS AND RESULTS
# =========================================

if uploaded_file is not None and analyze:

    temp_path = "temp_audio.wav"

    try:

        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # LOADING SPINNER

        with st.spinner(
            "🎙️ Analyzing speech emotion... Please wait"
        ):

            emotion, scores = predict_emotion(temp_path)

        if emotion is not None:

            # RESULT ANCHOR

            st.markdown(
                '<div id="analysis-results"></div>',
                unsafe_allow_html=True
            )

            st.markdown("---")

            st.markdown(
                "## 📈 Emotion Analysis Results"
            )

            emoji_dict = {
                "neutral": "😐",
                "calm": "😌",
                "happy": "😊",
                "sad": "😢",
                "angry": "😠",
                "fearful": "😨",
                "disgust": "🤢",
                "surprised": "😲"
            }

            main_emoji = emoji_dict.get(
                emotion.lower(),
                "🎙️"
            )

            confidence = scores[emotion] * 100

            intensity = (
                "High" if confidence >= 75
                else "Moderate" if confidence >= 50
                else "Low"
            )

            # RESULT CARDS

            result1, result2, result3 = st.columns(3)

            with result1:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">
                        DETECTED EMOTION
                    </div>
                    <div class="metric-value">
                        {main_emoji} {emotion.title()}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with result2:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">
                        CONFIDENCE SCORE
                    </div>
                    <div class="metric-value">
                        {confidence:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with result3:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">
                        PREDICTION LEVEL
                    </div>
                    <div class="metric-value">
                        {intensity}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")

            # LINE GRAPH AND DETAILS

            chart_col, detail_col = st.columns(
                [2, 1],
                gap="large"
            )

            with chart_col:

                st.markdown(
                    '<div class="panel">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    "### 💜 Emotion Confidence Analysis"
                )

                st.caption(
                    "Confidence percentage across all detected emotion classes"
                )

                labels = list(scores.keys())

                values = [
                    scores[name] * 100
                    for name in labels
                ]

                fig, ax = plt.subplots(figsize=(9, 4))

                fig.patch.set_facecolor("#111F40")
                ax.set_facecolor("#111F40")

                x = np.arange(len(labels))

                ax.plot(
                    x,
                    values,
                    color="#A78BFA",
                    linewidth=3,
                    marker="o",
                    markersize=8,
                    markerfacecolor="#C4B5FD",
                    markeredgecolor="#FFFFFF",
                    markeredgewidth=1
                )

                ax.fill_between(
                    x,
                    values,
                    color="#8B5CF6",
                    alpha=0.22
                )

                ax.set_xticks(x)

                ax.set_xticklabels(
                    [name.title() for name in labels],
                    color="#CBD5E1"
                )

                ax.set_ylim(0, 100)

                ax.set_ylabel(
                    "Confidence (%)",
                    color="#A5B4D4"
                )

                ax.tick_params(
                    axis="y",
                    colors="#A5B4D4"
                )

                ax.grid(
                    axis="y",
                    color="#344C89",
                    alpha=0.5
                )

                for spine in ax.spines.values():
                    spine.set_visible(False)

                fig.tight_layout()

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

            with detail_col:

                st.markdown(
                    '<div class="panel">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    "### 🎯 Analysis Details"
                )

                st.markdown(
                    f"**Emotion:** {emotion.title()}"
                )

                st.markdown(
                    f"**Confidence:** {confidence:.2f}%"
                )

                st.markdown(
                    f"**Intensity:** {intensity}"
                )

                st.markdown("---")

                st.markdown("#### Emotion Scores")

                sorted_scores = sorted(
                    scores.items(),
                    key=lambda item: item[1],
                    reverse=True
                )

                for name, score in sorted_scores:

                    st.write(
                        f"**{name.title()}** — "
                        f"{score * 100:.2f}%"
                    )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

            st.success(
                f"Analysis completed! "
                f"Detected emotion: {emotion.title()}."
            )

            scroll_to_results()

        else:

            st.error(
                "Could not analyze the audio. Please try another WAV file."
            )

    except Exception as e:

        st.error(
            f"Error during analysis: {e}"
        )

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# =========================================
# FOOTER
# =========================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#A5B4D4;
        padding:10px;
    ">
        Speech Emotion Analyzer |
        Powered by AI and Deep Learning
    </div>
    """,
    unsafe_allow_html=True
)