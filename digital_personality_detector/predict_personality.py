import joblib
from sentence_transformers import SentenceTransformer

traits = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

# Load Sentence Transformer
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load trait models
loaded_models = {
    trait: joblib.load(f"models/{trait}_model.pkl")
    for trait in traits
}

def predict(text):
    embedding = model.encode([text])
    results = {}

    for trait in traits:
        trait_score = loaded_models[trait].predict(embedding)[0]
        results[trait] = round(float(trait_score), 3)

    return results

# -------- TEST --------
if __name__ == "__main__":
    user_input = input("Enter a sample text about yourself:\n")
    output = predict(user_input)
    print("\n🧠 Personality Prediction Result:")
    for trait, score in output.items():
        print(f"{trait}: {score}")
