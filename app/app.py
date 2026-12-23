import html
import json
import sys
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
DEMO = os.environ.get("SUMMARIC_DEMO", "0") == "1"

st.set_page_config(page_title="ملخّص · SumArabic", page_icon="📰", layout="wide")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700;800&display=swap');
:root{--bg:#FAF5EE;--card:#FFFFFF;--ink:#2A2320;--muted:#8A7A6B;--accent:#B2542F;--line:#EDE3D8;}
html,body{font-family:'Cairo','Tajawal','Segoe UI',Tahoma,sans-serif;}
[data-testid="stAppViewContainer"],[data-testid="stSidebar"]{font-family:'Cairo','Tajawal','Segoe UI',Tahoma,sans-serif;}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] *{font-family:'Cairo','Tajawal','Segoe UI',Tahoma,sans-serif;}
.stButton button,.stTextArea textarea,.stTextInput input,.stSelectbox *,.stSlider *,.stTabs button{font-family:'Cairo','Tajawal','Segoe UI',Tahoma,sans-serif !important;}
.stApp{background:var(--bg);direction:rtl;text-align:right;color:var(--ink);}
[data-testid="stToolbar"],#MainMenu,footer{display:none;visibility:hidden;}
.block-container{max-width:1040px;padding-top:1.2rem;padding-bottom:4rem;}
.hero{background:linear-gradient(135deg,#FDF3EA 0%,#F7E8DA 55%,#F2DCC9 100%);border:1px solid var(--line);
  border-radius:22px;padding:30px 34px 26px;margin-bottom:22px;}
.hero h1{font-size:34px;font-weight:800;margin:0 0 6px;color:#3A2A20;}
.hero p{margin:0;color:#7A6656;font-size:15.5px;line-height:1.9;}
.hero .tag{display:inline-block;margin-top:14px;padding:5px 13px;border-radius:999px;background:#FFFFFFB0;
  border:1px solid #E7D6C6;color:#8A5A3C;font-size:12.5px;font-weight:600;}
.card-label{font-size:13px;font-weight:700;color:var(--muted);margin-bottom:10px;}
.summary-card{background:linear-gradient(180deg,#FFFFFF 0%,#FFFBF6 100%);border:1px solid #EBDCCB;
  border-right:6px solid var(--accent);border-radius:18px;padding:26px 28px;box-shadow:0 4px 18px rgba(120,70,40,.07);}
.summary-text{font-size:27px;font-weight:700;line-height:1.85;color:#2E2118;overflow-wrap:anywhere;margin:0;}
.summary-meta{margin-top:14px;font-size:12.5px;color:var(--muted);}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:16px;}
.metric{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 8px;text-align:center;min-width:0;}
.metric .k{font-size:12px;color:var(--muted);font-weight:600;}
.metric .v{font-size:22px;font-weight:800;color:var(--accent);line-height:1.4;}
.metric .s{font-size:11px;color:#A99887;}
.note{font-size:12.5px;color:var(--muted);line-height:1.9;margin-top:10px;}
.ref-card{background:#FFFFFF;border:1px dashed #DCC9B6;border-radius:14px;padding:16px 18px;margin-top:6px;}
.ref-card .t{font-size:12px;color:var(--muted);font-weight:600;margin-bottom:6px;}
.ref-card .v{font-size:19px;font-weight:700;color:#3A2A20;line-height:1.7;}
.stTextArea textarea{direction:rtl;text-align:right;font-size:16px !important;line-height:2 !important;
  background:#fff !important;border:1px solid #E6D8C9 !important;border-radius:14px !important;padding:16px 18px !important;}
.stTextInput input{direction:rtl;text-align:right;background:#fff !important;border:1px solid #E6D8C9 !important;
  border-radius:12px !important;padding:10px 14px !important;}
.stButton>button{font-family:'Cairo',sans-serif !important;border-radius:12px !important;font-weight:700 !important;
  padding:10px 22px !important;border:1px solid #E6D8C9 !important;background:#fff !important;color:#6E5B4B !important;}
.stButton>button[kind="primary"]{background:var(--accent) !important;color:#FFF7F1 !important;border:none !important;}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);}
.stTabs [aria-selected="true"]{color:var(--accent) !important;background:#FDF3EA;}
[data-testid="stSidebar"]{background:#F6EDE3;border-left:1px solid var(--line);direction:rtl;}
@media (max-width:640px){
  [data-testid="stSidebar"],[data-testid="collapsedControl"],[data-testid="stSidebarCollapsedControl"]{display:none !important;}
  .block-container{padding-left:14px !important;padding-right:14px !important;}
  .hero{padding:22px 18px;} .hero h1{font-size:26px;}
  .summary-card{padding:20px 18px;} .summary-text{font-size:21px;line-height:1.9;}
  .metric{padding:10px 6px;} .metric .v{font-size:18px;}
}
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


def rouge_cards(pred, ref):
    from eval_ar import score_pair
    s = score_pair(pred, ref, "whitespace")
    cells = "".join(
        f'<div class="metric"><div class="k">{l}</div><div class="v">{100 * s[k]["f"]:.1f}</div>'
        f'<div class="s">F1</div></div>'
        for k, l in (("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")))
    return f'<div class="metrics">{cells}</div>'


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
                        "المسجلة لمخالطي حالة سابقة.",
                "headline": "الصحة تسجل خمس حالات جديدة"}]
    return out


EX = examples()
st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("**إعدادات التوليد**")
    length = st.selectbox("طول العنوان", ["قصير (حتى ٢٤ رمزاً)", "متوسط (حتى ٤٨ رمزاً)"])
    beams = st.slider("عدد المسارات", 1, 4, 2)
    st.markdown("---")
    st.markdown('<div class="note">النموذج: AraBART (139M) مُدرَّب على ٢٠٠٠ زوج من SumArabic.<br>'
                'التقييم: ROUGE بنسخة عربية، على ٢٥٠ صف اختبار مجمّد.</div>', unsafe_allow_html=True)
MAX_NEW = 24 if length.startswith("قصير") else 48

st.markdown('<div class="hero"><h1>ملخّص</h1><p>توليد عنوان صحفي عربي من نص الخبر، بنموذج Transformer صغير '
            'مُدرَّب على SumArabic.</p><span class="tag">SumArabic · ٢٠٠٠ زوج تدريبي · ROUGE عربي</span></div>',
            unsafe_allow_html=True)

if "text" not in st.session_state:
    st.session_state["text"] = EX[0]["text"]
    st.session_state["ref"] = EX[0].get("headline", "")

t1, t2 = st.tabs(["التوليد", "التقييم على مثال اختباري"])

with t1:
    if DEMO:
        st.markdown('<div class="note">وضع المعاينة: مفيش موديل محمّل، والعنوان المعروض مقتطع من النص لاختبار الشكل فقط.</div>',
                    unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown('<div class="card-label">نص الخبر</div>', unsafe_allow_html=True)
        text = st.text_area("نص الخبر", key="text", height=250, label_visibility="collapsed")
        b1, b2 = st.columns(2)
        run = b1.button("ولّد العنوان", type="primary", use_container_width=True)
        if b2.button("جرّب مثالاً", use_container_width=True):
            import random as _r
            ex = _r.choice(EX)
            st.session_state["text"] = ex["text"]
            st.session_state["ref"] = ex.get("headline", "")
            st.rerun()
        ref = st.text_input("العنوان المرجعي (اختياري، لحساب ROUGE)", key="ref")
    with c2:
        if run and text.strip():
            with st.spinner("جارٍ التوليد…"):
                st.session_state["out"] = generate(text, MAX_NEW, beams)
            st.session_state["out_ref"] = ref
        st.markdown('<div class="card-label">العنوان المقترح</div>', unsafe_allow_html=True)
        out = st.session_state.get("out", "")
        if out:
            st.markdown(f'<div class="summary-card"><p class="summary-text">{html.escape(out)}</p>'
                        f'<div class="summary-meta">AraBART · {len(out.split())} كلمة · {len(out)} حرفاً</div></div>',
                        unsafe_allow_html=True)
            if st.session_state.get("out_ref", "").strip():
                st.markdown(rouge_cards(out, st.session_state["out_ref"]), unsafe_allow_html=True)
        else:
            st.markdown('<div class="summary-card"><p class="summary-text" style="color:#B7A695;font-size:19px">'
                        'العنوان سيظهر هنا بعد الضغط على «ولّد العنوان».</p></div>', unsafe_allow_html=True)

with t2:
    st.markdown('<div class="note">اختار صف من عينة الاختبار (٢٥٠ صف مجمّد)، والنموذج يولّد عنوان ليه، '
                'ونقيسه بالـ ROUGE مقابل العنوان المرجعي — ونقارنه كمان بأول ١٥ كلمة من النص.</div>',
                unsafe_allow_html=True)
    idx = st.selectbox("مثال اختباري", list(range(len(EX))),
                       format_func=lambda i: f"مثال {i + 1} — {EX[i]['headline'][:48]}")
    row = EX[idx]
    st.markdown(f'<div class="ref-card"><div class="t">نص الخبر</div><div class="v" style="font-size:16px;'
                f'font-weight:400;line-height:2">{html.escape(row["text"])}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ref-card"><div class="t">العنوان المرجعي (من الداتا)</div>'
                f'<div class="v">{html.escape(row["headline"])}</div></div>', unsafe_allow_html=True)
    if st.button("قيّم هذا المثال", type="primary"):
        with st.spinner("جارٍ التوليد والحساب…"):
            pred = generate(row["text"], MAX_NEW, beams)
            st.session_state["eval_pred"] = pred
    pred = st.session_state.get("eval_pred")
    if pred:
        st.markdown('<div class="card-label">العنوان المولّد</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-card"><p class="summary-text">{html.escape(pred)}</p>'
                    f'<div class="summary-meta">AraBART · {len(pred.split())} كلمة</div></div>',
                    unsafe_allow_html=True)
        st.markdown(rouge_cards(pred, row["headline"]), unsafe_allow_html=True)
        lead = " ".join(row["text"].split()[:15])
        from eval_ar import score_pair
        b = score_pair(lead, row["headline"], "whitespace")
        st.markdown(f'<div class="note">للمقارنة، أول ١٥ كلمة من النص كعنوان: ROUGE-1 '
                    f'{100 * b["rouge1"]["f"]:.1f} · ROUGE-L {100 * b["rougeL"]["f"]:.1f}. '
                    f'وعلى ٢٥٠ صف اختبار كاملين، الموديل بيكسب نسخ أول ١٥ كلمة: ROUGE-1 '
                    f'٣٧.٨٤ مقابل ٢٧.٠٤ (الأرقام كاملة في results/eval_results.json).</div>', unsafe_allow_html=True)
    st.markdown('<div class="note">الملخص المرجعي في الداتا هو عنوان المقال، والنص فقرة افتتاحية قصيرة، '
                'فالمهمة عملياً توليد عنوان — مش تلخيص مقال طويل.</div>', unsafe_allow_html=True)
