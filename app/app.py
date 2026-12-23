import html
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", "src"), os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("SUMMARIC_MODEL_DIR", os.path.join(HERE, "model"))
DEMO = os.environ.get("SUMMARIC_DEMO") == "1" or not (
    os.path.isdir(MODEL_DIR) or "/" in MODEL_DIR
)

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;900&display=swap');
html, body, [class*="css"], .stApp {font-family:'Cairo',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;}
.stApp, [data-testid="stAppViewContainer"]{background:#0F100D;}
.block-container{max-width:1060px;padding-top:46px;padding-bottom:70px;}
#MainMenu, footer, header{visibility:hidden;}
.brand{font-size:13px;letter-spacing:.18em;text-transform:uppercase;color:#9CAF6B;font-weight:700;}
.brand span{color:#B8B6AC;font-weight:600;letter-spacing:.04em;text-transform:none;font-size:14px;margin-inline-start:12px;}
.rule{height:1px;background:rgba(255,255,255,.10);margin:20px 0 30px;}
.label{font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:#B8B6AC;font-weight:600;margin-bottom:10px;}
.stTextArea textarea{direction:rtl;text-align:right;font-size:17px !important;line-height:2.05 !important;color:#F2F1EC !important;
  background:#16180F !important;border:1px solid rgba(255,255,255,.12) !important;border-radius:10px !important;padding:18px 20px !important;}
.stTextArea textarea:focus{border-color:#9CAF6B !important;box-shadow:none !important;}
.stTextArea textarea::placeholder{color:#6F6E66 !important;}
div[data-baseweb="select"] > div{background:#16180F !important;border:1px solid rgba(255,255,255,.12) !important;
  border-radius:10px !important;color:#F2F1EC !important;}
div[data-baseweb="select"] span{color:#F2F1EC !important;}
div[data-baseweb="popover"] li{background:#16180F !important;color:#F2F1EC !important;}
.stSlider [data-baseweb="slider"] div[role="slider"]{background:#9CAF6B !important;border-color:#9CAF6B !important;}
.stSlider [data-baseweb="slider"] div[data-testid="stSliderTickBarMin"], .stSlider [data-baseweb="slider"] div[data-testid="stSliderTickBarMax"]{color:#B8B6AC !important;}
.stSlider [data-baseweb="slider"] > div > div > div{background:#6E7B45 !important;}
div.stButton > button{background:#6E7B45 !important;color:#F2F1EC !important;border:1px solid #6E7B45 !important;
  border-radius:10px !important;padding:13px 26px !important;font-weight:700 !important;font-size:15px !important;width:100%;}
div.stButton > button:hover{background:#7C8A4E !important;border-color:#7C8A4E !important;color:#F2F1EC !important;}
.out-label{font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:#9CAF6B;font-weight:700;
  margin:36px 0 0;padding-bottom:10px;border-bottom:1px solid rgba(156,175,107,.45);}
.out-card{background:#1A1C13;border:1px solid rgba(255,255,255,.10);border-radius:10px;padding:26px 28px;margin-top:14px;}
.out-text{direction:rtl;text-align:right;font-size:26px;font-weight:700;line-height:1.85;color:#F2F1EC;margin:0;}
.out-empty{color:#6F6E66;font-weight:600;font-size:22px;}
.note{font-size:12.5px;color:#B8B6AC;margin-top:12px;}
</style>"""


@st.cache_resource(show_spinner=False)
def get_model():
    if DEMO:
        return None
    from transformers import pipeline
    return pipeline("text2text-generation", model=MODEL_DIR, tokenizer=MODEL_DIR, device=-1)


def generate(text, max_new, beams):
    m = get_model()
    if m is None:
        w = re.sub(r"\s+", " ", text).strip().split()
        return " ".join(w[:15]) or "لا يوجد نص"
    return m(text, max_new_tokens=max_new, num_beams=beams, no_repeat_ngram_size=2,
             truncation=True)[0]["generated_text"].strip()


def examples():
    out = []
    try:
        with open(os.path.join(HERE, "sample_test.jsonl"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    except Exception:
        pass
    if not out:
        out = [{"text": "أعلنت وزارة الصحة اليوم عن تسجيل خمس حالات جديدة في المحافظة، وأوضحت أن الحالات "
                        "المسجلة لمخالطي حالة سابقة.", "headline": "الصحة تسجل خمس حالات جديدة"}]
    return out


EX = examples()
st.markdown(CSS, unsafe_allow_html=True)

st.markdown('<div class="brand">SumArabic<span>Headline generator</span></div>', unsafe_allow_html=True)
st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

if "text" not in st.session_state:
    st.session_state["text"] = EX[0]["text"]

s1, s2, _ = st.columns([1, 1, 2], gap="large")
with s1:
    length = st.selectbox("Max length", ["Short · 24 tokens", "Medium · 48 tokens"])
with s2:
    beams = st.slider("Beams", 1, 4, 2)
MAX_NEW = 24 if length.startswith("Short") else 48

st.markdown('<div class="label" style="margin-top:26px">Article text</div>', unsafe_allow_html=True)
text = st.text_area("Article text", key="text", height=200, label_visibility="collapsed")

if st.button("Generate headline"):
    if text.strip():
        with st.spinner("Generating"):
            st.session_state["out"] = generate(text, MAX_NEW, beams)

st.markdown('<div class="out-label">Headline</div>', unsafe_allow_html=True)
out = st.session_state.get("out", "")
if out:
    st.markdown(f'<div class="out-card"><p class="out-text">{html.escape(out)}</p></div>',
                unsafe_allow_html=True)
else:
    st.markdown('<div class="out-card"><p class="out-text out-empty">—</p></div>', unsafe_allow_html=True)

if DEMO:
    st.markdown('<div class="note">No model loaded: this run echoes the first 15 words of the input. '
                'Set SUMMARIC_MODEL_DIR to a checkpoint to generate.</div>', unsafe_allow_html=True)
