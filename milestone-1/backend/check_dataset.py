import os
import pandas as pd

# Correct dataset path
csv_path = os.path.join("data", "fer2013", "fer2013.csv")

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Dataset not found at {csv_path}")

# Load dataset
df = pd.read_csv(csv_path)

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("First 5 rows:")
print(df.head())
