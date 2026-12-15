
import pandas as pd
from pathlib import Path

# Lokasi dataset
DATASET = Path("dataset/ecustfd")

# Membaca metadata
annotations = pd.read_csv(DATASET / "annotations.csv")
portions = pd.read_csv(DATASET / "portions.csv")
food_types = pd.read_csv(DATASET / "food_types.csv")

# Menghitung jumlah citra
images = [
    file for file in (DATASET / "images").rglob("*")
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

print("=" * 50)
print("INFORMASI DATASET ECUSTFD")
print("=" * 50)

print("Jumlah citra:", len(images))
print("Jumlah anotasi:", len(annotations))
print("Jumlah data porsi:", len(portions))
print("Jumlah jenis makanan:", len(food_types))

# Eksplorasi annotations
print("\n=== ANNOTATIONS ===")
print("Kolom:", annotations.columns.tolist())
print(annotations.head().to_string(index=False))

# Eksplorasi portions
print("\n=== PORTIONS ===")
print("Kolom:", portions.columns.tolist())
print(portions.head().to_string(index=False))

# Eksplorasi food types
print("\n=== FOOD TYPES ===")
print("Kolom:", food_types.columns.tolist())
print(food_types.to_string(index=False))

# Memeriksa missing values
print("\n=== MISSING VALUES ===")

print("\nAnnotations:")
print(annotations.isnull().sum())

print("\nPortions:")
print(portions.isnull().sum())

print("\nFood Types:")
print(food_types.isnull().sum())
