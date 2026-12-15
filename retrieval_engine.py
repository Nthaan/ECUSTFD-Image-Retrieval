import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from torchvision import models, transforms


class RetrievalEngine:

    def __init__(
        self,
        backbone="ResNet50",
        scenario="Cropped"
    ):

        self.root = Path(__file__).resolve().parent

        self.backbone = backbone
        self.scenario = scenario

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        # Backbone configuration
        self.feature_dimensions = {
            "ResNet50": 2048,
            "ResNet34": 512,
            "MobileNetV2": 1280
        }

        if backbone not in self.feature_dimensions:
            raise ValueError("Backbone tidak valid")

        if scenario not in ["Original", "Cropped"]:
            raise ValueError("Skenario tidak valid")

        self.feature_dim = (
            self.feature_dimensions[backbone]
        )

        # Load database metadata
        self.database = pd.read_csv(
            self.root / "processed" / "database.csv"
        )

        # Load database features
        self.features_path = self.get_features_path()

        self.database_features = np.load(
            self.features_path
        ).astype(np.float32)

        # Validate database features
        expected_shape = (
            len(self.database),
            self.feature_dim
        )

        if self.database_features.shape != expected_shape:
            raise ValueError(
                f"Feature shape tidak sesuai. "
                f"Expected: {expected_shape}, "
                f"Actual: {self.database_features.shape}"
            )

        if not np.isfinite(self.database_features).all():
            raise ValueError("Database features tidak valid")

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Load CNN backbone
        self.model = self.load_model()

        self.model = self.model.to(self.device)
        self.model.eval()

        # Normalize database features
        norms = np.linalg.norm(
            self.database_features,
            axis=1,
            keepdims=True
        )

        if np.any(norms <= 1e-12):
            raise ValueError("Terdapat zero feature vector")

        self.database_features = (
            self.database_features / norms
        )

        print("\nRetrieval Engine Ready")
        print("Backbone:", self.backbone)
        print("Scenario:", self.scenario)
        print("Device:", self.device)
        print("Database:", len(self.database))
        print("Feature dimension:", self.feature_dim)


    def get_features_path(self):

        features_root = self.root / "features"

        scenario = self.scenario.lower()

        if self.backbone == "ResNet50":

            if self.scenario == "Original":

                path = (
                    features_root /
                    "database_features.npy"
                )

            else:

                path = (
                    features_root /
                    "cropped" /
                    "database_features.npy"
                )

        elif self.backbone == "ResNet34":

            path = (
                features_root /
                "resnet34" /
                f"{scenario}_database_features.npy"
            )

        else:

            path = (
                features_root /
                "mobilenet" /
                f"{scenario}_database_features.npy"
            )

        if not path.exists():

            raise FileNotFoundError(
                f"Feature file tidak ditemukan: {path}"
            )

        return path


    def load_model(self):

        if self.backbone == "ResNet50":

            model = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT
            )

            model.fc = nn.Identity()

        elif self.backbone == "ResNet34":

            model = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT
            )

            model.fc = nn.Identity()

        else:

            model = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.DEFAULT
            )

            model.classifier = nn.Identity()

        return model


    def extract_features(self, image):

        image = image.convert("RGB")

        tensor = self.transform(image)

        tensor = tensor.unsqueeze(0)

        tensor = tensor.to(self.device)

        with torch.inference_mode():

            features = self.model(tensor)

            features = F.normalize(
                features,
                p=2,
                dim=1
            )

        features = features.cpu().numpy()[0]

        if features.shape != (self.feature_dim,):

            raise ValueError(
                "Query feature dimension tidak sesuai"
            )

        if not np.isfinite(features).all():

            raise ValueError(
                "Query features tidak valid"
            )

        return features


    def retrieve(self, image, k=5):

        if not 1 <= k <= len(self.database):

            raise ValueError("Nilai Top-K tidak valid")

        # Extract query features
        query_features = self.extract_features(image)

        # Cosine similarity
        similarities = (
            self.database_features @ query_features
        )

        # Get Top-K indices
        top_indices = np.argsort(
            -similarities
        )[:k]

        # Retrieve metadata
        results = self.database.iloc[
            top_indices
        ].copy()

        results["similarity"] = similarities[
            top_indices
        ]

        results.insert(
            0,
            "rank",
            np.arange(1, k + 1)
        )

        return results.reset_index(drop=True)


    def calculate_calories(self, results):

        if results.empty:

            raise ValueError("Hasil retrieval kosong")

        calories = results[
            "calories"
        ].to_numpy(dtype=float)

        similarities = results[
            "similarity"
        ].to_numpy(dtype=float)

        # Top-1 calorie
        top1_calorie = calories[0]

        # Mean calorie
        mean_calorie = calories.mean()

        # Weighted calorie
        weights = np.clip(
            similarities,
            0,
            None
        )

        if weights.sum() > 0:

            weighted_calorie = np.average(
                calories,
                weights=weights
            )

        else:

            weighted_calorie = mean_calorie

        return {
            "category": results.iloc[0]["name"],
            "top1_calorie": float(top1_calorie),
            "mean_calorie": float(mean_calorie),
            "weighted_calorie": float(weighted_calorie),
            "average_similarity": float(
                similarities.mean()
            )
        }


    def get_result_image(self, row):

        image_path = self.root / row["image_path"]

        with Image.open(image_path) as img:

            image = img.convert("RGB")

        # Always return original image
        return image 