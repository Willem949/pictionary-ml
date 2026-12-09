import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io
import base64
import time
from typing import List, Dict, Tuple
from pathlib import Path
import os
from scipy.ndimage import gaussian_filter

RESAMPLE_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR


def preprocess_drawing_bitmap(img: np.ndarray, target_size: int = 64, threshold: float = 0.03,
                              min_margin: int = 2) -> np.ndarray:
    """
    Nettoie et redimensionne une image 2D (fond sombre, traits clairs) en (1, target_size, target_size).
    - Lissage léger pour atténuer l'aliasing
    - Recadrage sur le tracé avec marge
    - Padding carré + resize bilinéaire
    """
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    if img.ndim != 2:
        raise ValueError(f"preprocess_drawing_bitmap expects 2D array, got shape {img.shape}")

    img = gaussian_filter(img, sigma=0.3)

    mask = img > threshold
    if not mask.any():
        return np.zeros((1, target_size, target_size), dtype=np.float32)

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    margin = max(int(0.05 * max(img.shape)), min_margin)
    y0 = max(y0 - margin, 0)
    x0 = max(x0 - margin, 0)
    y1 = min(y1 + margin, img.shape[0] - 1)
    x1 = min(x1 + margin, img.shape[1] - 1)

    cropped = img[y0:y1+1, x0:x1+1]
    side = max(cropped.shape)

    square = np.zeros((side, side), dtype=np.float32)
    y_off = (side - cropped.shape[0]) // 2
    x_off = (side - cropped.shape[1]) // 2
    square[y_off:y_off+cropped.shape[0], x_off:x_off+cropped.shape[1]] = cropped

    if side != target_size:
        # Resize bilinéaire sans dépendre de scikit-image.
        square_img = Image.fromarray((square * 255).astype(np.uint8), mode='L')
        square = np.array(
            square_img.resize((target_size, target_size), RESAMPLE_BILINEAR),
            dtype=np.float32,
        ) / 255.0

    square = np.clip(square, 0.0, 1.0)
    return square[np.newaxis, ...]


class DrawingClassifier(nn.Module):
    """Architecture du modèle CNN pour la classification de dessins"""
    def __init__(self, num_classes):
        super(DrawingClassifier, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout(0.25)

        self.conv5 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout(0.25)

        # Après 3 maxpool de 2x2 sur 64x64: 64 -> 32 -> 16 -> 8
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        x = torch.relu(self.bn5(self.conv5(x)))
        x = torch.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.dropout3(x)

        x = x.view(-1, 128 * 8 * 8)
        x = torch.relu(self.fc1(x))
        x = self.dropout4(x)
        x = self.fc2(x)
        return x


class DrawingPredictor:
    def __init__(self, model_path: str, categories_path: str = None):
        self.model = None
        self.categories = []
        self.model_categories = []
        self.active_indices = None
        self.model_path = model_path
        self.categories_path = categories_path or os.path.join(os.path.dirname(model_path), "categories.txt")
        self.device = torch.device('cpu')  # Utiliser CPU pour l'inférence
        self.load_categories()
        self.load_model()

    @staticmethod
    def _infer_num_classes(state_dict: Dict[str, torch.Tensor]):
        """Infère le nombre de classes depuis la couche de sortie fc2."""
        fc2_weight = state_dict.get('fc2.weight')
        if fc2_weight is not None and hasattr(fc2_weight, "shape") and len(fc2_weight.shape) > 0:
            return int(fc2_weight.shape[0])
        return None

    def _configure_category_projection(self, num_model_classes: int):
        """
        Aligne les labels exposés avec les sorties du modèle.
        Si un sous-ensemble de catégories est fourni et présent dans le checkpoint,
        on projette les probabilités sur ce sous-ensemble.
        """
        requested_categories = [cat for cat in self.categories if cat]

        if self.model_categories and len(self.model_categories) == num_model_classes:
            if requested_categories:
                model_index = {cat: idx for idx, cat in enumerate(self.model_categories)}
                missing = [cat for cat in requested_categories if cat not in model_index]
                if not missing:
                    self.active_indices = [model_index[cat] for cat in requested_categories]
                    self.categories = requested_categories
                    if len(self.categories) < num_model_classes:
                        print(f"Using category subset: {len(self.categories)}/{num_model_classes} classes")
                    return
                print(
                    f"⚠️ Categories file contains labels absent from checkpoint ({missing[:5]}). "
                    "Falling back to checkpoint categories."
                )

            self.categories = self.model_categories
            self.active_indices = list(range(num_model_classes))
            print(f"Using checkpoint categories ({len(self.categories)} classes)")
            return

        # Sans métadonnées de catégories dans le checkpoint, on ne peut pas projeter
        # de manière sûre un sous-ensemble de labels.
        if requested_categories:
            if len(requested_categories) >= num_model_classes:
                if len(requested_categories) > num_model_classes:
                    print(
                        f"⚠️ Categories file has {len(requested_categories)} labels but model outputs "
                        f"{num_model_classes}. Truncating to the first {num_model_classes} labels."
                    )
                self.categories = requested_categories[:num_model_classes]
                self.active_indices = list(range(num_model_classes))
                return

            # Plus de sorties que de labels fournis: on complète avec des labels génériques.
            print(
                f"⚠️ Categories file has only {len(requested_categories)} labels but model outputs "
                f"{num_model_classes}. Padding missing labels with generic names."
            )
            padded = list(requested_categories)
            padded.extend(
                [f"class_{idx}" for idx in range(len(requested_categories), num_model_classes)]
            )
            self.categories = padded
            self.active_indices = list(range(num_model_classes))
            return

        self.categories = [f"class_{idx}" for idx in range(num_model_classes)]
        self.active_indices = list(range(num_model_classes))

    def load_model(self):
        """Charge le modèle PyTorch"""
        backend_root = Path(__file__).resolve().parent.parent
        project_root = backend_root.parent

        raw_candidates = [
            self.model_path,
            os.getenv("MODEL_PATH"),
            str(backend_root / "ml_model" / "saved_models" / "drawing_classifier_30.pth"),
            str(project_root / "ml_model" / "saved_models" / "drawing_classifier_30.pth"),
            "/app/ml_model/saved_models/drawing_classifier_30.pth",
            "/ml_model/saved_models/drawing_classifier_30.pth",
        ]

        candidates = []
        for candidate in raw_candidates:
            if candidate and candidate not in candidates:
                candidates.append(candidate)

        self.model = None

        for path in candidates:
            if not os.path.exists(path):
                continue

            try:
                print(f"Loading PyTorch model from {path}")
                try:
                    checkpoint = torch.load(path, map_location=self.device, weights_only=False)
                except TypeError:
                    # torch<2.1 compatibility (no weights_only argument).
                    checkpoint = torch.load(path, map_location=self.device)
                checkpoint_categories = []

                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    checkpoint_categories = checkpoint.get('categories') or []
                    num_classes = checkpoint.get('num_classes')
                else:
                    state_dict = checkpoint
                    num_classes = None

                inferred_num_classes = self._infer_num_classes(state_dict)
                if num_classes is None:
                    num_classes = inferred_num_classes
                if num_classes is None:
                    num_classes = len(self.categories) if self.categories else len(checkpoint_categories)

                if not num_classes or num_classes <= 0:
                    raise RuntimeError("Unable to infer number of classes from checkpoint")

                self.model = DrawingClassifier(num_classes=int(num_classes))
                try:
                    self.model.load_state_dict(state_dict, strict=True)
                except RuntimeError as e:
                    # Dernier recours: charger partiellement les poids compatibles.
                    print(f"⚠️  State dict mismatch ({e}); retrying with strict=False.")
                    safe_state = dict(state_dict)
                    if inferred_num_classes is not None and inferred_num_classes != int(num_classes):
                        safe_state.pop('fc2.weight', None)
                        safe_state.pop('fc2.bias', None)
                    missing, unexpected = self.model.load_state_dict(safe_state, strict=False)
                    print(f"    Missing keys: {missing}, Unexpected keys: {unexpected}")

                self.model.to(self.device)
                self.model.eval()
                self.model_categories = [cat.strip() for cat in checkpoint_categories if isinstance(cat, str) and cat.strip()]
                self._configure_category_projection(int(num_classes))
                print(f"✓ PyTorch model loaded successfully with {num_classes} classes")
                self.model_path = path
                return
            except Exception as e:
                print(f"Error loading model from {path}: {e}")
                self.model = None

        if self.model is None:
            print("❌ No valid model could be loaded. Check MODEL_PATH and saved models.")

    def load_categories(self):
        """Charge la liste des catégories"""
        if os.path.exists(self.categories_path):
            with open(self.categories_path, 'r') as f:
                self.categories = [line.strip() for line in f.readlines() if line.strip()]
            print(f"Loaded {len(self.categories)} categories")
        else:
            # Fallback avec les catégories par défaut
            self.categories = [
                "cat", "apple", "chair", "car", "guitar",
                "tree", "house", "hat", "basketball", "circle"
            ]
            print("Warning: Categories file not found, using default categories")

    def preprocess_image(self, image_data: str) -> torch.Tensor:
        """Prétraite l'image pour le modèle PyTorch

        Pipeline identique à l'entraînement:
        - Grayscale + inversion pour obtenir fond noir / trait blanc
        - Recadrage sur la zone dessinée + padding carré
        - Redimensionnement bilinéaire en 64x64
        """
        # Décoder l'image base64
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))

        # Convertir en RGB si nécessaire
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            image = background
        elif image.mode != 'RGB':
            image = image.convert('RGB')

        # Convertir en niveaux de gris
        image = image.convert('L')

        # Passage en array + inversion (Canvas blanc -> fond noir, trait blanc)
        img_array = 1.0 - (np.array(image).astype('float32') / 255.0)

        # Recadrage/padding/resize identique au training
        processed = preprocess_drawing_bitmap(img_array, target_size=64)
        img_tensor = torch.from_numpy(processed).unsqueeze(0).float()  # (1, 1, 64, 64)

        return img_tensor

    def predict(self, image_data: str, top_k: int = 5) -> Tuple[List[Dict[str, float]], float]:
        """Fait une prédiction sur un dessin"""
        if self.model is None:
            raise RuntimeError(f"Model not loaded. Check MODEL_PATH={self.model_path}")

        start_time = time.time()

        try:
            # Prétraiter l'image
            img_tensor = self.preprocess_image(image_data)
            img_tensor = img_tensor.to(self.device)

            # Faire la prédiction
            with torch.no_grad():
                outputs = self.model(img_tensor)
                # Appliquer softmax pour obtenir des probabilités
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                probabilities = probabilities.cpu().numpy()[0]

            if self.active_indices is not None:
                probabilities = probabilities[self.active_indices]
                total = float(probabilities.sum())
                if total > 0:
                    probabilities = probabilities / total

            # Obtenir les top_k prédictions
            k = min(top_k, len(probabilities))
            top_indices = np.argsort(probabilities)[-k:][::-1]

            results = []
            for idx in top_indices:
                category = self.categories[idx] if idx < len(self.categories) else f"unknown_{idx}"
                confidence = float(probabilities[idx])
                results.append({
                    "label": category,
                    "confidence": confidence
                })

            processing_time = time.time() - start_time

            return results, processing_time

        except Exception as e:
            print(f"Prediction error: {e}")
            # En cas d'erreur, retourner des résultats de démo
            demo_categories = self.categories[:top_k]
            results = []
            for i, cat in enumerate(demo_categories):
                results.append({
                    "label": cat,
                    "confidence": float(0.9 - (i * 0.15))
                })
            return results, 0.001
