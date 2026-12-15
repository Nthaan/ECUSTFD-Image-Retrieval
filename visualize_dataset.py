
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

DATASET = Path("dataset/ecustfd")
OUTPUT = Path("outputs/eda")

OUTPUT.mkdir(parents=True, exist_ok=True)

annotations = pd.read_csv(DATASET / "annotations.csv")
portions = pd.read_csv(DATASET / "portions.csv")
food_types = pd.read_csv(DATASET / "food_types.csv")

# Menghapus anotasi koin
food_annotations = annotations[
    annotations["name"].str.lower() != "coin"
].copy()

# Menghitung jumlah objek makanan per citra
object_counts = food_annotations.groupby("file").size()

print("Jumlah anotasi makanan:", len(food_annotations))
print("Jumlah anotasi koin:", len(annotations) - len(food_annotations))
print("Citra dengan satu makanan:", (object_counts == 1).sum())
print("Citra dengan lebih dari satu makanan:", (object_counts > 1).sum())

# Menggabungkan anotasi dengan metadata porsi
data = food_annotations.merge(
    portions,
    left_on="object_id",
    right_on="id",
    how="inner"
)

print("Jumlah data setelah merge:", len(data))

# ==========================================
# 1. Distribusi citra berdasarkan kategori
# ==========================================

distribution = (
    food_annotations.groupby("name")["file"]
    .nunique()
    .sort_values(ascending=True)
)

plt.figure(figsize=(10, 7))
distribution.plot(kind="barh", color="steelblue")
plt.title("Distribusi Citra Makanan ECUSTFD")
plt.xlabel("Jumlah Citra")
plt.ylabel("Kategori Makanan")
plt.tight_layout()
plt.savefig(OUTPUT / "food_distribution.png", dpi=300)
plt.show()

# ==========================================
# 2. Distribusi kalori per porsi
# ==========================================

plt.figure(figsize=(10, 5))
plt.hist(
    portions["calories"],
    bins=20,
    color="seagreen",
    edgecolor="black"
)

plt.title("Distribusi Kalori per Porsi")
plt.xlabel("Kalori (kcal)")
plt.ylabel("Jumlah Porsi")
plt.tight_layout()
plt.savefig(OUTPUT / "calorie_distribution.png", dpi=300)
plt.show()

# ==========================================
# 3. Kalori per 100 gram
# ==========================================

calorie_data = food_types.sort_values("kcal_per_100g")

plt.figure(figsize=(10, 7))
plt.barh(
    calorie_data["type"],
    calorie_data["kcal_per_100g"],
    color="coral"
)

plt.title("Kalori per 100 Gram Berdasarkan Jenis Makanan")
plt.xlabel("Kalori (kcal)")
plt.ylabel("Jenis Makanan")
plt.tight_layout()
plt.savefig(OUTPUT / "calorie_per_100g.png", dpi=300)
plt.show()

# ==========================================
# 4. Sampel citra makanan
# ==========================================

single_files = object_counts[object_counts == 1].index

samples = (
    data[data["file"].isin(single_files)]
    .drop_duplicates(subset="name")
    .sample(n=9, random_state=42)
)

fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for ax, (_, row) in zip(axes.flat, samples.iterrows()):

    image_path = DATASET / "images" / row["file"]

    image = Image.open(image_path).convert("RGB")

    ax.imshow(image)
    ax.set_title(
        f"{row['name'].capitalize()}\n"
        f"{row['calories']:.1f} kcal"
    )
    ax.axis("off")

plt.suptitle("Sampel Citra Makanan ECUSTFD")
plt.tight_layout()
plt.savefig(OUTPUT / "food_samples.png", dpi=300)
plt.show()

print("\nVisualisasi EDA selesai!")
print("Hasil disimpan di:", OUTPUT)

