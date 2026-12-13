"""Streamlit app: Viral genome multi-class classifier (NLP k-mer + TF-IDF + trained model).

Loads the saved model.pkl and vectorizer.pkl; nothing is retrained at run time.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import clean_sequence, acgt_fraction  # same preprocessing as in training

BASE = Path(__file__).parent
MIN_BASES = 200          # below this we refuse to predict
RELIABLE_BASES = 2000    # below this we warn (short fragments are unreliable, see sidebar)
MIN_ACGT = 0.80          # at least 80% real A/C/G/T letters

st.set_page_config(page_title="Viral Genome Classifier", page_icon="🧬", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .hero {background: linear-gradient(135deg,#0b3d6e,#0072B2); color:#fff; padding:1.4rem 1.6rem; border-radius:14px; margin-bottom:1.2rem;}
    .hero h1 {color:#fff; margin:0 0 .3rem 0; font-size:1.9rem;}
    .hero p {margin:0; opacity:.92;}
    .result {border:2px solid #0072B2; border-radius:14px; padding:1.1rem 1.4rem; background:rgba(0,114,178,.08);}
    .result .lbl {font-size:.85rem; letter-spacing:.06em; text-transform:uppercase; opacity:.75;}
    .result .cls {font-size:2.2rem; font-weight:700; line-height:1.15;}
    .result .conf {font-size:1.05rem; opacity:.9;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained model...")
def load_artifacts():
    model = joblib.load(BASE / "model.pkl")
    vectorizer = joblib.load(BASE / "vectorizer.pkl")
    info = json.loads((BASE / "model_info.json").read_text())
    samples = json.loads((BASE / "sample_sequences.json").read_text())
    return model, vectorizer, info, samples


try:
    model, vectorizer, info, samples = load_artifacts()
except Exception as e:  # missing / incompatible files
    st.error(f"Could not load the trained model files: {e}")
    st.info("Make sure model.pkl, vectorizer.pkl, model_info.json and sample_sequences.json are next to app.py "
            "and that scikit-learn matches requirements.txt.")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {info['best_model']}")
    st.write(f"**Features:** TF-IDF of overlapping {info['k']}-mers ({info['vocabulary_size']:,} k-mers)")
    st.write(f"**Classes:** {', '.join(info['classes'])}")
    hm = info["holdout_metrics"]
    st.write(f"**Hold-out accuracy:** {hm['Accuracy']:.1%}  \n**Macro F1:** {hm['F1 (macro)']:.3f}")
    st.caption("Trained on "
               f"{info['train_records']} sequences, tested on {info['test_records']} unseen sequences "
               "(plus external Testdata files).")
    st.divider()
    st.subheader("Good to know")
    st.markdown(
        "- Best with a **full genome or long segment** (2,000+ bases).\n"
        "- Very short fragments (under ~1,000 bases) can be mis-classified.\n"
        "- The model knows only these six viruses; it cannot answer \"none of these\"."
    )

# ---------------------------------------------------------------- header
st.markdown(
    """<div class="hero"><h1>🧬 Viral Genome Sequence Classifier</h1>
    <p>NLP multi-class text classification: a DNA/RNA sequence is treated as text (k-mer "words" + TF-IDF) and
    classified as <b>SARS-CoV-1, MERS, SARS-CoV-2, Ebola, Dengue or Influenza</b>.</p></div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- input
if "seq_input" not in st.session_state:
    st.session_state.seq_input = ""


def set_example(name):
    st.session_state.seq_input = samples[name]["sequence"]


def clear_input():
    st.session_state.seq_input = ""


st.subheader("1. Enter a sequence")
st.caption("Paste a nucleotide sequence (plain text or FASTA), upload a .txt/.fasta file, or try an example "
           "(first 3,000 bases of a real sequence not used in training).")

cols = st.columns(len(samples))
for c, name in zip(cols, samples):
    c.button(name, on_click=set_example, args=(name,), width="stretch", key=f"ex_{name}")

uploaded = st.file_uploader("Or upload a sequence file", type=["txt", "fasta", "fa", "fna"])
if uploaded is not None:
    try:
        st.session_state.seq_input = uploaded.getvalue().decode("utf-8", errors="ignore")
    except Exception as e:
        st.error(f"Could not read the file: {e}")

st.text_area("Sequence", key="seq_input", height=180, placeholder="ATGGAGAGAATAAAAGAACTGAGAGATCTAATGTCGC...")

b1, b2, _ = st.columns([1, 1, 4])
predict = b1.button("Predict", type="primary", width="stretch")
b2.button("Clear", on_click=clear_input, width="stretch")

# ---------------------------------------------------------------- prediction
if predict:
    raw = st.session_state.seq_input
    if not raw.strip():
        st.warning("Please enter or upload a sequence first.")
    else:
        try:
            clean = clean_sequence(raw)
            frac = acgt_fraction(clean)
            if len(clean) < MIN_BASES:
                st.error(f"The sequence has only {len(clean)} valid letters; at least {MIN_BASES} are needed.")
            elif frac < MIN_ACGT:
                st.error(f"Only {frac:.0%} of the letters are A/C/G/T. This does not look like a DNA/RNA sequence.")
            else:
                X = vectorizer.transform([raw])  # vectorizer applies clean_sequence itself
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(X)[0]
                    kind = "Probability"
                else:  # not used by the saved model, kept for safety: scores are NOT probabilities
                    scores = model.decision_function(X)[0]
                    kind = "Decision score (not a probability)"
                classes = list(model.classes_)
                order = np.argsort(scores)[::-1]
                top = classes[order[0]]

                st.subheader("2. Result")
                left, right = st.columns([1, 1.4])
                with left:
                    conf_txt = f"Confidence: <b>{scores[order[0]]:.1%}</b>" if kind == "Probability" else f"{kind}: {scores[order[0]]:.2f}"
                    st.markdown(f'<div class="result"><div class="lbl">Predicted class</div>'
                                f'<div class="cls">{top}</div><div class="conf">{conf_txt}</div></div>',
                                unsafe_allow_html=True)
                    gc = (clean.count("G") + clean.count("C")) / len(clean)
                    st.write("")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Length", f"{len(clean):,}")
                    m2.metric("GC content", f"{gc:.1%}")
                    m3.metric("Valid A/C/G/T", f"{frac:.1%}")
                with right:
                    df = pd.DataFrame({"Class": [classes[i] for i in order], kind: [float(scores[i]) for i in order]})
                    st.bar_chart(df.set_index("Class"), horizontal=True, height=260)
                st.dataframe(df.style.format({kind: "{:.4f}" if kind == "Probability" else "{:.3f}"}),
                             hide_index=True, width="stretch")
                if kind == "Probability":
                    st.caption("Probabilities come from the model's predict_proba (Logistic Regression, softmax). They sum to 1.")

                if len(clean) < RELIABLE_BASES:
                    st.warning("This input is short. Short fragments are less reliable; treat the result with caution.")
                if scores[order[0]] < 0.60:
                    st.warning("Low confidence: the sequence may be partial, unusual, or from a virus outside these six classes.")
        except Exception as e:
            st.error(f"Something went wrong while predicting: {e}")

st.divider()
st.caption("Semester project: NLP multi-class text classification and deployment. Educational use only, not for diagnosis.")
