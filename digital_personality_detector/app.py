import streamlit as st
from sentence_transformers import SentenceTransformer
import joblib
import numpy as np
import matplotlib.pyplot as plt

traits = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

# ----------------- MODELS LOADING ----------------- #

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_trait_models():
    models = {}
    for trait in traits:
        models[trait] = joblib.load(f"models/{trait}_model.pkl")
    return models

embedder = load_embedder()
trait_models = load_trait_models()

def predict_personality(text: str):
    emb = embedder.encode([text])
    scores = {}
    for trait in traits:
        val = trait_models[trait].predict(emb)[0]
        # Clamp between 0 and 1
        val = max(0.0, min(1.0, float(val)))
        scores[trait] = val
    return scores

# ----------------- EXTRA LOGIC ----------------- #

def get_persona(scores):
    o = scores["openness"]
    c = scores["conscientiousness"]
    e = scores["extraversion"]
    a = scores["agreeableness"]
    n = scores["neuroticism"]

    if e > 0.7 and o > 0.6:
        return "🌍 Social Explorer", "You enjoy people, new places and fresh ideas."
    if o > 0.7 and e < 0.4:
        return "🧠 Deep Thinker", "You prefer ideas, reflection and imagination over crowds."
    if c > 0.7 and n < 0.5:
        return "📅 Calm Planner", "You stay organized and usually handle stress in a steady way."
    if a > 0.7 and e < 0.5:
        return "🤝 Supportive Friend", "You value harmony, kindness and helping others."
    if n > 0.7:
        return "🌧 Sensitive Soul", "You feel things deeply and may worry or overthink more than others."
    return "⚖️ Balanced Type", "Your traits look fairly balanced across different dimensions."

def summarize(scores):
    o = scores["openness"]
    c = scores["conscientiousness"]
    e = scores["extraversion"]
    a = scores["agreeableness"]
    n = scores["neuroticism"]

    parts = []

    if e > 0.65:
        parts.append("You get energy from people and social situations.")
    elif e < 0.35:
        parts.append("You recharge more in calm, low-noise environments.")

    if o > 0.65:
        parts.append("You enjoy experimenting, learning and trying new things.")
    elif o < 0.35:
        parts.append("You prefer familiar routines over big changes.")

    if c > 0.65:
        parts.append("You tend to plan, organize and follow through on tasks.")
    elif c < 0.35:
        parts.append("You may work better with flexible plans than strict schedules.")

    if a > 0.65:
        parts.append("You value harmony and usually try to be kind and cooperative.")
    elif a < 0.35:
        parts.append("You might be more direct and blunt in how you express yourself.")

    if n > 0.65:
        parts.append("You may experience stress or overthinking more often than others.")
    elif n < 0.35:
        parts.append("You generally stay calm and bounce back from problems quickly.")

    if not parts:
        parts.append("Your personality looks fairly balanced across traits.")

    return " ".join(parts)

def plot_radar(scores):
    labels = traits
    values = [scores[t] for t in traits]
    values += values[:1]  # close the loop

    angles = np.linspace(0, 2 * np.pi, len(labels) + 1)

    fig, ax = plt.subplots(subplot_kw=dict(polar=True))
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([l.title() for l in labels])
    ax.set_ylim(0, 1)

    return fig

# ----------------- UI ----------------- #

st.title("🧠 AI Digital Personality Detector")
st.write("Paste some text about yourself (or your chat style), and I’ll estimate your Big Five personality traits.")

default_text = "I like talking to people and I enjoy exploring new places."

user_text = st.text_area(
    "Write at least 2–3 sentences about yourself:",
    value=default_text,
    height=150
)

if st.button("Analyze Personality"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing..."):
            scores = predict_personality(user_text)
            persona_name, persona_desc = get_persona(scores)
            summary = summarize(scores)

        # Persona section
        st.subheader("Your Personality Type")
        st.markdown(f"### {persona_name}")
        st.write(persona_desc)
        st.write("---")

        # Radar chart
        st.subheader("Personality Radar Chart")
        fig = plot_radar(scores)
        st.pyplot(fig)
        st.write("---")

        # Scores section
        st.subheader("Personality Scores (0 → 1)")
        for trait, val in scores.items():
            st.write(f"**{trait.title()}**: {val:.2f}")
            st.progress(val)

        # Summary section
        st.subheader("Summary")
        st.write(summary)

        st.caption("Note: This is an AI-based estimate from your text, not a clinical or diagnostic test.")
