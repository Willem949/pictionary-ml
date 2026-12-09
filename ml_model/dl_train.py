import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader, Dataset
from functools import lru_cache
from scipy.ndimage import zoom, gaussian_filter
from sklearn.metrics import confusion_matrix


def print_title(title):
    print('\n' + '=' * 60)
    print(title)
    print('=' * 60 + '\n')


def preprocess_drawing_bitmap(img: np.ndarray, target_size: int = 64, threshold: float = 0.05,
                              min_margin: int = 2) -> np.ndarray:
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
        scale = target_size / side
        square = zoom(square, scale, order=1)

    square = np.clip(square, 0.0, 1.0)
    return square[np.newaxis, ...]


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


@lru_cache(maxsize=8)
def _open_memmap(path):
    return np.load(path, mmap_mode='r')


class QuickDrawDataset(Dataset):
    def __init__(self, categories, data_dir='data', max_samples_per_class=3000, transform=None):
        self.categories = categories
        self.data_dir = data_dir
        self.max_samples_per_class = max_samples_per_class
        self.transform = transform
        self.class_files = []
        self.class_sizes = []
        self._dtypes = []
        self._shapes = []

        for idx, class_name in enumerate(categories):
            formatted_name = class_name.replace(' ', '%20')
            file_path = os.path.join(data_dir, f"{formatted_name}.npy")
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'rb') as f:
                        version = np.lib.format.read_magic(f)
                        if version[0] == 1:
                            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                        else:
                            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)

                    size = int(min(shape[0], self.max_samples_per_class))
                    self.class_files.append(file_path)
                    self.class_sizes.append(size)
                    self._dtypes.append(dtype)
                    self._shapes.append(shape)
                    print(f"Registered {file_path} with {size} samples (shape={shape})")
                except Exception as e:
                    print(f"Failed to read header for {file_path}: {e}")
            else:
                print(f"File not found: {file_path}")

        self.cum_sizes = np.cumsum(self.class_sizes).tolist() if self.class_sizes else []
        self.total_len = int(self.cum_sizes[-1]) if self.cum_sizes else 0

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.total_len:
            raise IndexError('Index out of range')

        class_idx = int(np.searchsorted(self.cum_sizes, idx, side='right'))
        start = self.cum_sizes[class_idx - 1] if class_idx > 0 else 0
        local_idx = int(idx - start)

        file_path = self.class_files[class_idx]
        arr = _open_memmap(file_path)
        sample = arr[local_idx].astype(np.float32).reshape(28, 28)
        sample = 1.0 - (sample / 255.0)
        processed = preprocess_drawing_bitmap(sample, target_size=64)
        tensor = torch.from_numpy(processed).float()

        if self.transform:
            tensor = self.transform(tensor)

        return tensor, class_idx


def main(categories_file='categories_20.txt', model_weights_path='model_allClasses_CNN_20.pth',
         data_dir='data', num_epochs=20, train=False, download=False):
    print_title('Loading Categories')
    if os.path.exists(categories_file):
        with open(categories_file, 'r') as f:
            categories = [line.strip() for line in f if line.strip()]
        categories = sorted(categories)
    else:
        categories = ['apple', 'book', 'cannon', 'crayon', 'eye', 'face', 'flower',
                      'nail', 'pear', 'piano', 'radio', 'spider', 'star', 'sun']
        print(f"{categories_file} not found. Using default categories.")

    label_dict = {idx: category for idx, category in enumerate(categories)}
    print('Categories:', categories)
    print('Label Dictionary:', label_dict)

    if download:
        print_title('Downloading QuickDraw Data (optional)')
        try:
            import urllib.request
            base_url = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'
            os.makedirs(data_dir, exist_ok=True)
            for class_name in categories:
                formatted_name = class_name.replace(' ', '%20')
                url = f"{base_url}{formatted_name}.npy"
                file_path = os.path.join(data_dir, f"{formatted_name}.npy")
                if not os.path.exists(file_path):
                    print(f"Downloading {url} to {file_path}")
                    urllib.request.urlretrieve(url, file_path)
                    print(f"Downloaded: {file_path}")
                else:
                    print(f"File already exists: {file_path}")
        except Exception as e:
            print('Download failed or urllib unavailable:', e)

    print_title('Register Dataset')
    dataset = QuickDrawDataset(categories, data_dir=data_dir, max_samples_per_class=3000)
    print(f"Dataset registered with {len(dataset)} total samples across {len(dataset.class_sizes)} classes")

    print_title('Prepare Model and Load/Train')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(categories)
    model = DrawingClassifier(num_classes=num_classes).to(device)

    if os.path.exists(model_weights_path) and not train:
        print(f"Loading model weights from {model_weights_path}")
        checkpoint = torch.load(model_weights_path, map_location=device)
        model = DrawingClassifier(num_classes=checkpoint.get('num_classes', num_classes)).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print('Model loaded.')
    elif train:
        print('Training requested. Starting training loop...')
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

        # Split dataset
        val_size = int(0.2 * len(dataset))
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0, collate_fn=None)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0, collate_fn=None)

        for epoch in range(1, num_epochs + 1):
            model.train()
            running_train_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                running_train_loss += loss.item()

            avg_train_loss = running_train_loss / max(1, len(train_loader))

            # Validation
            model.eval()
            running_val_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    logits = model(images)
                    loss = criterion(logits, labels)
                    running_val_loss += loss.item()
                    _, predicted = torch.max(logits, dim=1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            avg_val_loss = running_val_loss / max(1, len(val_loader))
            val_accuracy = correct / max(1, total) * 100
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%\n")

        # Save checkpoint
        torch.save({'model_state_dict': model.state_dict(), 'num_classes': num_classes}, model_weights_path)
        print(f"Model weights saved to {model_weights_path}")

    # Evaluation: compute confusion matrix on validation set
    print_title('Evaluation: Confusion Matrix & Confused Pairs')
    # Create a small validation split if one wasn't created above
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    _, val_dataset = random_split(dataset, [train_size, val_size])
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            logits = model(images)
            _, predicted = torch.max(logits, dim=1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    if len(all_labels) == 0:
        print('No validation predictions collected.')
        return

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    print('Confusion matrix computed (not displayed as image).')

    confused_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confused_pairs.append((categories[i], categories[j], int(cm[i, j])))
    confused_pairs.sort(key=lambda x: x[2], reverse=True)

    print_title('Confused Pairs (count > 10)')
    kept = 0
    for cat1, cat2, count in confused_pairs:
        if count > 10:
            print(f"{cat1} -> {cat2}: {count} times")
            kept += 1
    if kept == 0:
        print('No confused pairs with count > 10 found.')


# Configuration constants
CATEGORIES_FILE = 'data/categories_20.txt'
MODEL_WEIGHTS_PATH = 'saved_models/drawing_classifier_20.pth'
DATA_DIR = 'data'
NUM_EPOCHS = 20
TRAIN = True
DOWNLOAD = True


if __name__ == '__main__':
    main(categories_file=CATEGORIES_FILE,
         model_weights_path=MODEL_WEIGHTS_PATH,
         data_dir=DATA_DIR,
         num_epochs=NUM_EPOCHS,
         train=TRAIN,
         download=DOWNLOAD)
