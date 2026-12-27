from pathlib import Path
from collections import defaultdict
import json
import random
import time
import copy

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1


NEW_PROJECT = Path(__file__).resolve().parent
PROJECT_ROOT = NEW_PROJECT.parent

DATASET_ROOT = PROJECT_ROOT / "lfw"
SPLIT_FILE = PROJECT_ROOT / "project_data" / "identity_split.json"

OUTPUT_FOLDER = NEW_PROJECT / "artifacts"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

MODEL_FILE = OUTPUT_FOLDER / "inception_resnet_v1_model.pt"
GRAPH_FILE = OUTPUT_FOLDER / "inception_resnet_v1_training_loss.png"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

if not DATASET_ROOT.exists():
    raise FileNotFoundError(
        f"LFW folder not found: {DATASET_ROOT}\n"
        "Check that the lfw folder is beside NEW_RESNET_PROJECT."
    )

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"Identity split file not found: {SPLIT_FILE}\n"
        "Check that project_data/identity_split.json is inside NEW_RESNET_PROJECT."
    )


def find_identity_folder(root):
    possible_folders = [
        root,
        root / "lfw",
        root / "lfw-deepfunneled",
        root / "lfw_funneled",
    ]

    for folder in possible_folders:
        if not folder.is_dir():
            continue

        for person_folder in folder.iterdir():
            if person_folder.is_dir():
                if any(
                    file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
                    for file in person_folder.iterdir()
                ):
                    return folder

    raise FileNotFoundError(
        f"No person folders containing JPG images were found inside {root}."
    )


IDENTITY_FOLDER = find_identity_folder(DATASET_ROOT)

with open(SPLIT_FILE, "r", encoding="utf-8") as file:
    splits = json.load(file)

train_names = splits.get("train")
val_names = splits.get("val", splits.get("validation"))

if not train_names:
    raise ValueError("The split file has no training identities.")

if not val_names:
    raise ValueError("The split file has no validation identities.")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 160
EMBEDDING_SIZE = 128
MARGIN = 0.3
EPOCHS = 12
LEARNING_RATE = 0.0001

IDENTITIES_PER_BATCH = 4
IMAGES_PER_IDENTITY = 2

print("Device:", DEVICE)
print("Dataset folder:", IDENTITY_FOLDER)
print("Split file:", SPLIT_FILE)
print("Training identities in split:", len(train_names))
print("Validation identities in split:", len(val_names))


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


class FaceDataset(Dataset):
    def __init__(self, identity_names, transform):
        self.transform = transform
        self.samples = []
        self.images_by_identity = defaultdict(list)

        for person in sorted(identity_names):
            person_folder = IDENTITY_FOLDER / person

            if not person_folder.is_dir():
                continue

            image_paths = [
                path for path in person_folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ]

            if len(image_paths) < 2:
                continue

            for image_path in sorted(image_paths):
                index = len(self.samples)
                self.samples.append((image_path, person))
                self.images_by_identity[person].append(index)

        self.identities = list(self.images_by_identity.keys())
        self.identity_to_label = {
            person: label
            for label, person in enumerate(self.identities)
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, person = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        label = self.identity_to_label[person]
        return image, label


class BalancedBatchSampler(Sampler):
    def __init__(self, dataset, identities_per_batch, images_per_identity):
        self.dataset = dataset
        self.p = identities_per_batch
        self.k = images_per_identity
        self.identity_names = list(dataset.images_by_identity.keys())

        if len(self.identity_names) < self.p:
            raise ValueError(
                f"Only {len(self.identity_names)} identities have at least "
                f"two images. Reduce IDENTITIES_PER_BATCH from {self.p}."
            )

    def __iter__(self):
        names = self.identity_names.copy()
        random.shuffle(names)

        usable_count = (len(names) // self.p) * self.p

        for start in range(0, usable_count, self.p):
            selected_names = names[start:start + self.p]
            batch_indices = []

            for person in selected_names:
                available = self.dataset.images_by_identity[person]
                batch_indices.extend(random.sample(available, self.k))

            yield batch_indices

    def __len__(self):
        return len(self.identity_names) // self.p


train_dataset = FaceDataset(train_names, train_transform)
val_dataset = FaceDataset(val_names, val_transform)

print("Usable training identities:", len(train_dataset.identities))
print("Usable validation identities:", len(val_dataset.identities))
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

if len(train_dataset.identities) < IDENTITIES_PER_BATCH:
    raise ValueError(
        "Not enough training identities with 2+ images. "
        "Set IDENTITIES_PER_BATCH = 2 and try again."
    )

if len(val_dataset.identities) < 2:
    raise ValueError(
        "Validation needs at least two identities with 2+ images."
    )

val_p = min(4, len(val_dataset.identities))

train_loader = DataLoader(
    train_dataset,
    batch_sampler=BalancedBatchSampler(
        train_dataset,
        IDENTITIES_PER_BATCH,
        IMAGES_PER_IDENTITY
    ),
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_sampler=BalancedBatchSampler(
        val_dataset,
        val_p,
        IMAGES_PER_IDENTITY
    ),
    num_workers=0
)


class InceptionEmbedding(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = InceptionResnetV1(
            pretrained="vggface2",
            classify=False
        )

        self.embedding_layer = nn.Linear(512, EMBEDDING_SIZE)

    def forward(self, images):
        features = self.backbone(images)
        embeddings = self.embedding_layer(features)
        return F.normalize(embeddings, p=2, dim=1)


model = InceptionEmbedding().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)


def batch_hard_triplet_loss(embeddings, labels):
    distances = torch.cdist(embeddings, embeddings, p=2)

    same_identity = labels.unsqueeze(0) == labels.unsqueeze(1)
    different_identity = ~same_identity

    same_identity.fill_diagonal_(False)

    valid_rows = (
        same_identity.any(dim=1)
        & different_identity.any(dim=1)
    )

    if not valid_rows.any():
        return embeddings.sum() * 0.0

    hardest_positive = distances.masked_fill(
        ~same_identity, float("-inf")
    ).max(dim=1).values

    hardest_negative = distances.masked_fill(
        ~different_identity, float("inf")
    ).min(dim=1).values

    losses = F.relu(
        hardest_positive - hardest_negative + MARGIN
    )

    return losses[valid_rows].mean()


def run_epoch(loader, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    batch_count = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.set_grad_enabled(training):
            embeddings = model(images)
            loss = batch_hard_triplet_loss(embeddings, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        batch_count += 1

    if batch_count == 0:
        raise RuntimeError(
            "No batches were produced. Check the number of identities."
        )

    return total_loss / batch_count


history = {
    "train_loss": [],
    "val_loss": []
}

best_validation_loss = float("inf")

print("\nTraining started...")

for epoch in range(EPOCHS):
    start_time = time.time()

    train_loss = run_epoch(train_loader, training=True)
    val_loss = run_epoch(val_loader, training=False)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    elapsed = time.time() - start_time

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Time: {elapsed:.1f} seconds"
    )

    if val_loss < best_validation_loss:
        best_validation_loss = val_loss

        torch.save(
            {
                "architecture": "InceptionResnetV1",
                "pretrained": "vggface2",
                "state_dict": copy.deepcopy(model.state_dict()),
                "embedding_dim": EMBEDDING_SIZE,
                "image_size": IMAGE_SIZE,
                "normalization_mean": [0.5, 0.5, 0.5],
                "normalization_std": [0.5, 0.5, 0.5],
                "margin": MARGIN,
                "best_val_loss": best_validation_loss,
                "history": history,
            },
            MODEL_FILE
        )

print("\nTraining completed.")
print("Best validation loss:", round(best_validation_loss, 4))
print("Model saved:", MODEL_FILE)

plt.figure(figsize=(8, 5))
plt.plot(history["train_loss"], marker="o", label="Training Loss")
plt.plot(history["val_loss"], marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Triplet Loss")
plt.title("Inception-ResNet-v1 Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPH_FILE, dpi=150)
plt.show()

print("Graph saved:", GRAPH_FILE)
print("Original project files were not changed.")
