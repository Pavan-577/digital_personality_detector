
import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# Load dataset
df = pd.read_csv("data/personality_data.csv")

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert text → embeddings
embeddings = model.encode(df["text"].tolist(), show_progress_bar=True)

# Save result
np.save("data/text_embeddings.npy", embeddings)

print("\n🎉 SUCCESS! Embeddings saved to data/text_embeddings.npy")
print("Shape:", embeddings.shape)
