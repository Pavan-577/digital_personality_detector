import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import joblib

# Make sure models folder exists
os.makedirs("models", exist_ok=True)

# Load embeddings and dataset
X = np.load("data/text_embeddings.npy")
df = pd.read_csv("data/personality_data.csv")

# Traits to learn
traits = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
y = df[traits].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {}
rmse_scores = {}

# Train model for each trait
for i, trait in enumerate(traits):
    print(f"\nTraining model for: {trait}")

    model = Ridge(alpha=1.0)  # simple and effective model
    model.fit(X_train, y_train[:, i])

    # Test
    preds = model.predict(X_test)

    # Your sklearn version doesn't support squared=False
    # So we compute RMSE manually: RMSE = sqrt(MSE)
    mse = mean_squared_error(y_test[:, i], preds)
    rmse = mse ** 0.5
    rmse_scores[trait] = rmse

    # Save model
    model_path = f"models/{trait}_model.pkl"
    joblib.dump(model, model_path)
    print(f"{trait}: RMSE = {rmse:.4f} (saved to {model_path})")

print("\n✔ All models trained and saved successfully!")
print("RMSE scores:", rmse_scores)
