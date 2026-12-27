# End-to-End Facial Recognition System on LFW

## Overview
A PyTorch Siamese-style face embedding system trained with triplet loss on LFW, evaluated with verification and gallery identification, and served through FastAPI with an HTML/JavaScript frontend.

## Project structure
```text
.
├── A_Data_Exploration_and_Triplets.ipynb
├── B_Siamese_Training.ipynb
├── C_Separate_Testing_and_Evaluation.ipynb
├── D_FastAPI_Backend.ipynb
├── E_Web_Frontend.ipynb
├── F_Integration_Demo_Readiness.ipynb
├── artifacts/                 # generated; model/threshold/gallery
├── backend/main.py
├── frontend/index.html
├── requirements.txt
└── README.md
```

## Setup
Use Python 3.10 or 3.11 in a virtual environment:
```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

Set `DATASET_ROOT` in Module A to the local LFW directory.

## Run order
1. Run Module A to explore LFW and create the identity-disjoint splits.
2. Run Module B to train and save the embedding model.
3. Run Module C to evaluate verification and identification and save the threshold.
4. Run Module D to create the FastAPI backend.
5. Run Module E to create the frontend.
6. Run Module F to verify integration 

## Start application
```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
python -m http.server 5500 --directory frontend
```
Open http://127.0.0.1:5500.

