import gc
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from retrieval_engine import RetrievalEngine


ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "outputs" / "application_test"
OUTPUT.mkdir(parents=True, exist_ok=True)


# Load query metadata
query = pd.read_csv(
    ROOT / "processed" / "query.csv"
)

annotations = pd.read_csv(
    ROOT / "dataset" / "ecustfd" / "annotations.csv"
)


# Select the same banana query
sample_queries = query.groupby("name").sample(
    n=1,
    random_state=42
)

sample = sample_queries[
    sample_queries["name"] == "banana"
].iloc[0]


# Load original query image
with Image.open(ROOT / sample["image_path"]) as img:
    original_image = img.convert("RGB")


# Get bounding box
bbox = annotations[
    (annotations["file"] == sample["file"]) &
    (annotations["object_id"] == sample["object_id"]) &
    (annotations["name"] == sample["name"])
]

assert len(bbox) == 1, "Bounding box tidak valid"

bbox = bbox.iloc[0]


# Crop query image
xmin = max(0, int(bbox["xmin"]))
ymin = max(0, int(bbox["ymin"]))

xmax = min(
    original_image.width,
    int(bbox["xmax"])
)

ymax = min(
    original_image.height,
    int(bbox["ymax"])
)

assert xmax > xmin and ymax > ymin

cropped_image = original_image.crop(
    (xmin, ymin, xmax, ymax)
)


# Testing configuration
backbones = [
    "ResNet50",
    "ResNet34",
    "MobileNetV2"
]

scenarios = {
    "Original": original_image,
    "Cropped": cropped_image
}

test_summary = []
all_results = []


print("\n=== QUERY INFORMATION ===")
print("File:", sample["file"])
print("Category:", sample["name"])
print("Reference calorie:", sample["calories"], "kcal")


# Test all six scenarios
for backbone in backbones:

    for scenario, image in scenarios.items():

        print("\n" + "=" * 60)
        print(f"{backbone} - {scenario}")
        print("=" * 60)

        engine = RetrievalEngine(
            backbone=backbone,
            scenario=scenario
        )

        # Image retrieval
        results = engine.retrieve(
            image,
            k=5
        )

        # Calculate calories
        calorie_info = engine.calculate_calories(
            results
        )

        # Validate retrieval results
        assert len(results) == 5

        assert np.isfinite(
            results["similarity"]
        ).all()

        assert results[
            "similarity"
        ].is_monotonic_decreasing

        # Validate original output images
        for _, row in results.iterrows():

            result_image = engine.get_result_image(row)

            with Image.open(
                ROOT / row["image_path"]
            ) as source_image:

                assert result_image.size == source_image.size

        # Calculate Precision@5
        precision_at_5 = (
            results["name"] == sample["name"]
        ).mean()

        print("\n=== TOP-5 RETRIEVAL ===")

        print(
            results[[
                "rank",
                "name",
                "calories",
                "similarity"
            ]].round(4).to_string(index=False)
        )

        print("\n=== CALORIE INFORMATION ===")

        print(
            "Top-1:",
            round(calorie_info["top1_calorie"], 2),
            "kcal"
        )

        print(
            "Mean:",
            round(calorie_info["mean_calorie"], 2),
            "kcal"
        )

        print(
            "Weighted:",
            round(calorie_info["weighted_calorie"], 2),
            "kcal"
        )

        print(
            "Precision@5:",
            f"{precision_at_5:.2%}"
        )

        # Save detailed retrieval results
        results["Backbone"] = backbone
        results["Scenario"] = scenario

        all_results.append(results)

        # Save test summary
        test_summary.append({
            "Backbone": backbone,
            "Scenario": scenario,
            "Feature Dimension": engine.feature_dim,
            "Precision@5": precision_at_5,
            "Top-1 Calorie": calorie_info["top1_calorie"],
            "Mean Calorie": calorie_info["mean_calorie"],
            "Weighted Calorie": calorie_info["weighted_calorie"],
            "Status": "Passed"
        })

        # Release model and GPU memory
        del engine

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Final summary
summary = pd.DataFrame(test_summary)

detailed_results = pd.concat(
    all_results,
    ignore_index=True
)

summary.to_csv(
    OUTPUT / "engine_test_summary.csv",
    index=False
)

detailed_results.to_csv(
    OUTPUT / "engine_test_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL TEST SUMMARY")
print("=" * 60)

print(
    summary.round(4).to_string(index=False)
)

print("\nAll retrieval tests completed successfully.")