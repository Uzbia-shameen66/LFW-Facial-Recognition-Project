
from pathlib import Path
import json
import time

import cv2
import numpy as np
import torch
from torch import nn
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# PROJECT PATHS
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

MODEL_PATH = ART / "lfw_embedding_model.pt"
GALLERY_PATH = ART / "gallery.json"
THRESHOLD_PATH = ART / "threshold.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# DEVICE
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# LOAD MODEL
ckpt = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)


# MODEL
class EmbeddingNet(nn.Module):

    def __init__(self, d):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, d)
        )

    def forward(self, x):
        output = self.features(x)
        return nn.functional.normalize(output, p=2, dim=1)


model = EmbeddingNet(ckpt["embedding_dim"]).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()


# NORMALIZATION
mean = np.array(
    ckpt["normalization_mean"],
    dtype=np.float32
)

std = np.array(
    ckpt["normalization_std"],
    dtype=np.float32
)

std = np.maximum(std, 1e-8)


# THRESHOLD
# This is a starting value, not a guaranteed calibrated value.
if THRESHOLD_PATH.exists():
    threshold_data = json.loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )
    threshold = float(
        threshold_data["distance_threshold"]
    )
else:
    threshold = 0.23


# GALLERY
if GALLERY_PATH.exists():
    gallery = json.loads(
        GALLERY_PATH.read_text(encoding="utf-8")
    )
else:
    gallery = {}


# FACE DETECTOR
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if detector.empty():
    raise RuntimeError("Face detector could not load.")


# FACE DETECTION
def detect_faces(gray):

    boxes = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=9,
        minSize=(70, 70)
    )

    return [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h in boxes
    ]


# ENCODE FACE
def encode_face(rgb):

    image = Image.fromarray(rgb).resize(
        (ckpt["image_size"], ckpt["image_size"])
    )

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    array = (array - mean) / std

    tensor = torch.from_numpy(
        array.transpose(2, 0, 1)
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model(tensor).cpu().numpy()[0]

    return embedding.astype(np.float32)


# GET DISTANCE FROM ALL SAVED SAMPLES
def get_person_distance(embedding, saved_samples):

    samples = np.asarray(
        saved_samples,
        dtype=np.float32
    )

    # Support old gallery entries containing one centroid.
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)

    if samples.ndim != 2:
        return float("inf")

    distances = []

    for sample in samples:

        if sample.shape != embedding.shape:
            continue

        norm = np.linalg.norm(sample)

        if norm < 1e-12:
            continue

        sample = sample / norm

        distance = float(
            np.linalg.norm(embedding - sample)
        )

        if np.isfinite(distance):
            distances.append(distance)

    if not distances:
        return float("inf")

    return min(distances)


# PROCESS IMAGE
def process_frame(bgr):

    start = time.perf_counter()

    gray = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2GRAY
    )

    boxes = detect_faces(gray)

    results = []

    for (x, y, w, h) in boxes:

        crop = bgr[y:y+h, x:x+w]

        rgb = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB
        )

        embedding = encode_face(rgb)

        best_name = "Unknown"
        best_distance = float("inf")

        for name, saved_samples in gallery.items():

            distance = get_person_distance(
                embedding,
                saved_samples
            )

            if distance < best_distance:
                best_distance = distance
                best_name = name

        if best_distance <= threshold:
            final_name = best_name
            distance_value = round(best_distance, 4)
        else:
            final_name = "Unknown"

            if np.isfinite(best_distance):
                distance_value = round(best_distance, 4)
            else:
                distance_value = None

        results.append({
            "box": [x, y, w, h],
            "name": final_name,
            "distance": distance_value
        })

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    return {
        "faces": results,
        "latency_ms": round(elapsed, 2),
        "fps": round(1000 / max(elapsed, 1), 2)
    }


# FASTAPI
app = FastAPI(
    title="LFW Facial Recognition API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# HEALTH
@app.get("/health")
def health():

    return {
        "status": "ok",
        "device": DEVICE,
        "gallery_size": len(gallery)
    }


# GALLERY
@app.get("/gallery")
def get_gallery():

    return {
        "people": sorted(gallery.keys())
    }


# IMAGE RECOGNITION
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):

    data = await file.read()

    if not data:
        raise HTTPException(400, "Empty image file")

    array = cv2.imdecode(
        np.frombuffer(data, np.uint8),
        cv2.IMREAD_COLOR
    )

    if array is None:
        raise HTTPException(400, "Invalid image file")

    return process_frame(array)


# VIDEO RECOGNITION
@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    frame_skip: int = Form(3)
):

    frame_skip = max(
        1,
        min(int(frame_skip), 10)
    )

    data = await file.read()

    if not data:
        raise HTTPException(400, "Empty video file")

    temp = ART / "_uploaded_video.mp4"
    temp.write_bytes(data)

    cap = cv2.VideoCapture(str(temp))

    if not cap.isOpened():
        cap.release()
        temp.unlink(missing_ok=True)

        raise HTTPException(
            400,
            "Could not open video"
        )

    frames = []
    index = 0

    last = {
        "faces": [],
        "latency_ms": 0,
        "fps": 0
    }

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            if index % frame_skip == 0:
                last = process_frame(frame)

            frames.append({
                "frame": index,
                **last
            })

            index += 1

    finally:
        cap.release()
        temp.unlink(missing_ok=True)

    return {
        "frame_skip": frame_skip,
        "frames_processed": len(frames),
        "results": frames
    }


# ENROL PERSON
@app.post("/enroll")
async def enroll(
    name: str = Form(...),
    files: list[UploadFile] = File(...)
):

    name = " ".join(
        name.strip().split()
    )

    if not name:
        raise HTTPException(
            400,
            "Name is required"
        )

    if not files:
        raise HTTPException(
            400,
            "Upload images"
        )

    vectors = []

    for file in files:

        raw = await file.read()

        if not raw:
            continue

        array = cv2.imdecode(
            np.frombuffer(raw, np.uint8),
            cv2.IMREAD_COLOR
        )

        if array is None:
            continue

        gray = cv2.cvtColor(
            array,
            cv2.COLOR_BGR2GRAY
        )

        boxes = detect_faces(gray)

        if len(boxes) == 0:
            continue

        # Use the largest detected face.
        x, y, w, h = max(
            boxes,
            key=lambda box: box[2] * box[3]
        )

        crop = cv2.cvtColor(
            array[y:y+h, x:x+w],
            cv2.COLOR_BGR2RGB
        )

        vectors.append(
            encode_face(crop).tolist()
        )

    if not vectors:
        raise HTTPException(
            400,
            "No detectable face in uploaded images"
        )

    # SAVE EVERY EMBEDDING SEPARATELY
    gallery[name] = vectors

    GALLERY_PATH.write_text(
        json.dumps(gallery, indent=2),
        encoding="utf-8"
    )

    return {
        "enrolled": name,
        "samples": len(vectors),
        "gallery_size": len(gallery)
    }
