
from pathlib import Path
from io import BytesIO
import json
import time
import tempfile

import cv2
import numpy as np
import torch

from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from facenet_pytorch import InceptionResnetV1, MTCNN
from torchvision import transforms


# PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "inception_resnet_v1_model.pt"
GALLERY_PATH = BASE_DIR / "artifacts" / "gallery.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# INCEPTION RESNET MODEL
class FaceModel(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = InceptionResnetV1(
            pretrained=None,
            classify=False
        )

        self.embedding_layer = torch.nn.Linear(512, 128)

    def forward(self, x):
        x = self.backbone(x)
        x = self.embedding_layer(x)
        return torch.nn.functional.normalize(x, p=2, dim=1)


model = FaceModel().to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["state_dict"], strict=False)
model.eval()


# MTCNN FACE DETECTOR
detector = MTCNN(
    image_size=160,
    margin=0,
    keep_all=True,
    device=device,
    min_face_size=40
)


# IMAGE TRANSFORM
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


# FASTAPI
app = FastAPI(title="IDENTIQ - Inception ResNet")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# GALLERY
def load_gallery():
    if GALLERY_PATH.exists():
        with open(GALLERY_PATH, "r") as f:
            return json.load(f)
    return []


def save_gallery():
    GALLERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GALLERY_PATH, "w") as f:
        json.dump(gallery, f)


gallery = load_gallery()


# FACE DETECTION
def detect_faces(image):

    boxes, probabilities = detector.detect(image)

    if boxes is None:
        return []

    results = []

    for box, probability in zip(boxes, probabilities):

        if probability is None or probability < 0.90:
            continue

        x1, y1, x2, y2 = box

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(image.shape[1], int(x2))
        y2 = min(image.shape[0], int(y2))

        if x2 > x1 and y2 > y1:
            results.append((x1, y1, x2 - x1, y2 - y1))

    return results


# FACE EMBEDDING
def get_embedding(face):

    pil_image = Image.fromarray(face).convert("RGB")

    tensor = transform(pil_image)
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model(tensor)

    return embedding.cpu().numpy()[0]


# RECOGNITION
def recognize(image):

    start = time.time()
    faces = detect_faces(image)
    results = []

    for x, y, w, h in faces:

        face = image[y:y+h, x:x+w]
        embedding = get_embedding(face)

        best_score = -1
        best_name = "Unknown"

        for person in gallery:

            stored = np.array(person["embedding"])
            score = float(np.dot(embedding, stored))

            if score > best_score:
                best_score = score
                best_name = person["name"]

        threshold = 0.58

        if best_score < threshold:
            best_name = "Unknown"

        results.append({
            "name": best_name,
            "distance": round(1 - best_score, 4),
            "box": [x, y, w, h]
        })

    latency = (time.time() - start) * 1000

    return {
        "faces": results,
        "latency_ms": round(latency, 2),
        "fps": round(1000 / latency, 2) if latency else 0
    }


# HEALTH
@app.get("/health")
def health():
    return {
        "status": "running",
        "device": str(device)
    }


# GALLERY
@app.get("/gallery")
def show_gallery():
    return {
        "people": [person["name"] for person in gallery]
    }


# ENROLLMENT
@app.post("/enroll")
async def enroll(
    name: str = Form(...),
    files: list[UploadFile] = File(...)
):

    embeddings = []

    for file in files:

        try:
            data = await file.read()
            image = np.array(
                Image.open(BytesIO(data)).convert("RGB")
            )

            faces = detect_faces(image)

            if not faces:
                continue

            x, y, w, h = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            face = image[y:y+h, x:x+w]
            embeddings.append(get_embedding(face))

        except Exception as error:
            print("Photo skipped:", error)

    if not embeddings:
        return {"error": "No faces found in selected photos."}

    average = np.mean(embeddings, axis=0)
    average /= np.linalg.norm(average) + 1e-10

    gallery[:] = [
        person for person in gallery
        if person["name"] != name
    ]

    gallery.append({
        "name": name,
        "embedding": average.tolist()
    })

    save_gallery()

    return {
        "message": "Enrollment completed",
        "name": name,
        "images_used": len(embeddings)
    }


# IMAGE
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):

    image = np.array(
        Image.open(BytesIO(await file.read())).convert("RGB")
    )

    return recognize(image)


# VIDEO
@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(3)
):

    with tempfile.NamedTemporaryFile(
        suffix=".mp4", delete=False
    ) as temp:

        temp.write(await file.read())
        video_path = temp.name

    results = []
    frame_number = 0
    cap = cv2.VideoCapture(video_path)

    try:
        frame_skip = max(1, min(10, frame_skip))

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            if frame_number % frame_skip == 0:

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                result = recognize(rgb)

                results.append({
                    "frame": frame_number,
                    "faces": result["faces"],
                    "latency_ms": result["latency_ms"],
                    "fps": result["fps"]
                })

            frame_number += 1

    finally:
        cap.release()
        Path(video_path).unlink(missing_ok=True)

    return {
        "frames": results,
        "total_frames": frame_number
    }
