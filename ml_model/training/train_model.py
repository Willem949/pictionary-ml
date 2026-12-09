import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import numpy as np
import os
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, gaussian_filter
import random
from pathlib import Path


GLOBAL_SEED = 42


def seed_everything(seed=GLOBAL_SEED):
    """Rend les runs reproductibles pour comparer les expérimentations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Importer les catégories depuis download_data.py
try:
    from download_data import ALL_CATEGORIES
    CATEGORIES = ALL_CATEGORIES
except ImportError: 
    # Fallback si l'import échoue
    CATEGORIES = [
        "airplane", "apple", "backpack", "banana", "bicycle", "book",
        "broom", "bowtie", "camera", "castle", "cactus", "chair",
        "clock", "crown", "diamond", "door", "eyeglasses", "fish",
        "flower", "guitar", "hamburger", "key", "ladder", "light bulb",
        "mountain", "pizza", "rainbow", "scissors", "snake", "umbrella"
    ]

    print("Warning: Could not import categories from download_data.py, using default list")


def preprocess_drawing_bitmap(img, target_size=64, threshold=0.03, min_margin=2):
    """
    Nettoie et redimensionne une image de dessin (fond sombre, traits clairs).
    - Suppression du bruit/aliasing léger avec un flou gaussien faible
    - Recadrage sur la zone dessinée avec marge
    - Passage en carré puis redimensionnement bilinéaire vers target_size
    """
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    if img.ndim != 2:
        raise ValueError(f"preprocess_drawing_bitmap expects 2D array, got shape {img.shape}")

    # Lissage léger pour atténuer l'aliasing issu du downscale du canvas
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
        scale = target_size / side
        square = zoom(square, scale, order=1)

    square = np.clip(square, 0.0, 1.0)
    return square[np.newaxis, ...]


def load_categories_list(categories_file):
    """Charge une liste de catégories (une par ligne)."""
    if not categories_file:
        return None

    if not os.path.exists(categories_file):
        raise FileNotFoundError(f"Categories file not found: {categories_file}")

    with open(categories_file, 'r', encoding='utf-8') as f:
        categories = [line.strip() for line in f if line.strip()]

    if len(categories) < 2:
        raise ValueError(f"Need at least 2 categories, got {len(categories)} from {categories_file}")

    return categories


class DrawingClassifier(nn.Module):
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

def load_data(data_dir, max_samples_per_class=5000, subset_size=10, selected_categories=None, rng=None):
    """
    Charge les données depuis les fichiers .npy

    Args:
        data_dir: Répertoire contenant les fichiers .npy
        max_samples_per_class: Nombre maximum d'échantillons par catégorie
        subset_size: Nombre de catégories à charger (None pour toutes)
        selected_categories: Liste explicite de catégories à charger (prioritaire)

    Returns:
        X, y, categories_loaded
    """
    # Sélectionner le subset de catégories
    rng = rng or np.random.default_rng(GLOBAL_SEED)
    if selected_categories is not None:
        categories_subset = selected_categories
    elif subset_size is None:
        categories_subset = CATEGORIES
    else:
        categories_subset = CATEGORIES[:subset_size]

    # Vérifier quels fichiers existent
    categories_available = []
    categories_missing = []

    for cat in categories_subset:
        filename = os.path.join(data_dir, f"{cat.replace(' ', '_')}.npy")
        if os.path.exists(filename):
            categories_available.append(cat)
        else:
            categories_missing.append(cat)

    # Afficher les avertissements pour les fichiers manquants
    if categories_missing:
        print(f"\n⚠️  WARNING: {len(categories_missing)} categories not found:")
        for cat in categories_missing[:5]:  # Afficher max 5
            print(f"   - {cat}")
        if len(categories_missing) > 5:
            print(f"   ... and {len(categories_missing) - 5} more")
        print()

    # Vérifier qu'on a au moins quelques catégories
    if len(categories_available) < 2:
        raise ValueError(
            f"Not enough data files found! Only {len(categories_available)} categories available.\n"
            f"Please run download_data.py first to download the dataset."
        )

    print(f"✓ Loading {len(categories_available)} categories with max {max_samples_per_class} samples each...")

    X = []
    y = []

    for idx, category in enumerate(tqdm(categories_available, desc="Loading data")):
        filename = os.path.join(data_dir, f"{category.replace(' ', '_')}.npy")

        try:
            data = np.load(filename)
            if len(data) > max_samples_per_class:
                sample_idx = rng.choice(len(data), size=max_samples_per_class, replace=False)
                data = data[sample_idx]

            X.append(data)
            y.extend([idx] * len(data))
        except Exception as e:
            print(f"\n⚠️  Error loading {category}: {e}")
            continue

    if len(X) == 0:
        raise ValueError("No data could be loaded!")

    X = np.concatenate(X, axis=0)
    y = np.array(y)

    # Normaliser + pipeline d'alignement (recentrage, padding carré, resize 64x64)
    X = X.reshape(-1, 28, 28).astype('float32') / 255.0
    processed = []
    for img in X:
        processed.append(preprocess_drawing_bitmap(img))
    X = np.stack(processed, axis=0)  # (N, 1, 64, 64)

    return X, y, categories_available


class AugmentedDrawingDataset(Dataset):
    """Dataset avec data augmentation pour les dessins"""
    def __init__(self, X, y, augment=True):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

        if augment:
            # Transformations pour data augmentation
            self.transform = transforms.Compose([
                transforms.RandomAffine(
                    degrees=12,  # rotation modérée
                    translate=(0.10, 0.10),  # translation limitée
                    scale=(0.90, 1.12),  # zoom léger
                    shear=4,  # déformation légère
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0.0
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.2, 0.8))],
                    p=0.12
                ),  # Simule le flou/aliasing du redimensionnement
                transforms.RandomApply(
                    [transforms.RandomAdjustSharpness(sharpness_factor=1.8)],
                    p=0.10
                ),  # Varie légèrement l'épaisseur/contraste des traits
            ])
        else:
            self.transform = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.augment and self.transform:
            x = self.transform(x)

        return x, y

def train_model(model, train_loader, val_loader, num_epochs=20, device='mps',
                model_dir='../saved_models', best_model_name='best_model.pth'):
    """
    Entraîne le modèle de classification de dessins.

    Args:
        model: Le modèle à entraîner
        train_loader: DataLoader pour l'entraînement
        val_loader: DataLoader pour la validation
        num_epochs: Nombre d'époques
        device: Device à utiliser (mps, cuda, cpu)
        model_dir: Répertoire pour sauvegarder les modèles

    Returns:
        train_losses, val_losses, train_accs, val_accs
    """
    # Label smoothing aide à limiter la sur-confiance des logits
    try:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    except TypeError:
        print("⚠️ label_smoothing unsupported in this PyTorch version, fallback to standard CrossEntropyLoss.")
        criterion = nn.CrossEntropyLoss()
    # AdamW plus conservateur: meilleure stabilité sur 30 classes
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.00002)

    best_val_loss = float('inf')
    patience = 8
    patience_counter = 0
    best_val_acc = 0.0

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    # Chemin pour sauvegarder le meilleur modèle
    best_model_path = os.path.join(model_dir, best_model_name)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss /= len(train_loader)
        train_acc = 100. * correct / total

        # Validation (top-1 + top-3 pour surveiller la séparabilité des classes)
        model.eval()
        val_loss = 0.0
        correct = 0
        top3_correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                top3 = outputs.topk(3, dim=1).indices
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                top3_correct += top3.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100. * correct / total
        val_top3_acc = 100. * top3_correct / total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val Top-3: {val_top3_acc:.2f}%"
        )

        scheduler.step()

        if (val_loss < best_val_loss) or (val_acc > best_val_acc):
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping")
                break

    return train_losses, val_losses, train_accs, val_accs, best_model_path

def plot_history(train_losses, val_losses, train_accs, val_accs, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_accs, label='Train Accuracy')
    ax1.plot(val_accs, label='Val Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.set_title('Model Accuracy')

    ax2.plot(train_losses, label='Train Loss')
    ax2.plot(val_losses, label='Val Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.set_title('Model Loss')

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history saved to {save_path}")

def main():
    """
    Fonction principale pour entraîner le modèle de classification de dessins.
    """
    script_dir = Path(__file__).resolve().parent
    ml_root_dir = script_dir.parent

    DATA_DIR = ml_root_dir / "data"
    MODEL_DIR = ml_root_dir / "saved_models"
    CATEGORIES_FILE = DATA_DIR / "categories.txt"
    MAX_SAMPLES_PER_CLASS = 15000
    SUBSET_SIZE = None
    OUTPUT_MODEL_NAME = "drawing_classifier_30.pth"
    OUTPUT_CATEGORIES_NAME = "categories.txt"
    BEST_MODEL_NAME = "best_model_30_distinct.pth"
    os.makedirs(str(MODEL_DIR), exist_ok=True)
    seed_everything(GLOBAL_SEED)

    print(f"Data directory: {DATA_DIR}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Categories file: {CATEGORIES_FILE}")

    # Détecter le meilleur device disponible
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"✓ Using device: {device}")

    # Charger les données
    print("\n" + "="*70)
    print("LOADING DATA")
    print("="*70)

    try:
        categories_override = load_categories_list(CATEGORIES_FILE) if CATEGORIES_FILE else None
        X, y, categories = load_data(
            str(DATA_DIR),
            max_samples_per_class=MAX_SAMPLES_PER_CLASS,
            subset_size=SUBSET_SIZE,
            selected_categories=categories_override,
            rng=np.random.default_rng(GLOBAL_SEED),
        )
        print(f"\n✓ Loaded {len(X)} samples across {len(categories)} categories")
        print(f"  Categories: {', '.join(categories)}")
        if CATEGORIES_FILE:
            print(f"  Categories source: {CATEGORIES_FILE}")
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease run the following command first:")
        print("  python download_data.py")
        return
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        return

    # Vérification de la distribution des données
    unique, counts = np.unique(y, return_counts=True)
    print(f"\n✓ Data distribution:")
    for cat_idx, count in zip(unique, counts):
        print(f"  - {categories[cat_idx]}: {count} samples")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n✓ Train set: {len(X_train)}, Test set: {len(X_test)}")

    # Créer les Datasets avec data augmentation
    train_dataset = AugmentedDrawingDataset(X_train, y_train, augment=True)
    val_dataset = AugmentedDrawingDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0)

    # Créer le modèle
    print("\n" + "="*70)
    print("CREATING MODEL")
    print("="*70)
    model = DrawingClassifier(num_classes=len(categories)).to(device)

    # Afficher le nombre de paramètres
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Model created with {num_params:,} trainable parameters")

    # Entraîner le modèle
    print("\n" + "="*70)
    print("TRAINING MODEL")
    print("="*70)
    train_losses, val_losses, train_accs, val_accs, best_model_path = train_model(
        model,
        train_loader,
        val_loader,
        num_epochs=40,
        device=device,
        model_dir=str(MODEL_DIR),
        best_model_name=BEST_MODEL_NAME
    )

    # Charger le meilleur modèle
    print(f"\n✓ Loading best model from {best_model_path}")
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    # Sauvegarder le modèle final
    model_path = MODEL_DIR / OUTPUT_MODEL_NAME
    torch.save({
        'model_state_dict': model.state_dict(),
        'categories': categories,
        'num_classes': len(categories),
    }, str(model_path))
    print(f"✓ Model saved to {model_path}")

    # Sauvegarder la liste des catégories
    categories_path = MODEL_DIR / OUTPUT_CATEGORIES_NAME
    with open(categories_path, 'w', encoding='utf-8') as f:
        for cat in categories:
            f.write(f"{cat}\n")
    print(f"✓ Categories saved to {categories_path}")

    # Tracer l'historique d'entraînement
    plot_history(train_losses, val_losses, train_accs, val_accs,
                 str(MODEL_DIR / "training_history.png"))

    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print(f"Final validation accuracy: {val_accs[-1]:.2f}%")
    print(f"Best validation loss: {min(val_losses):.4f}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
