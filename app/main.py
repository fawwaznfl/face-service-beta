from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware 
from typing import List
import numpy as np
import os
from dotenv import load_dotenv
import logging

from app.face_engine import FaceEngine
from app.database import get_connection

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()
FACE_THRESHOLD = float(os.getenv("FACE_SIMILARITY_THRESHOLD", 0.6))

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:8000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_engine = FaceEngine()

# Health check
@app.get("/")
async def root():
    return {"status": "Face Service Running"}

# REGISTER WAJAH (3 FOTO)
@app.post("/api/v1/face/register")
async def register(
    pegawai_id: int = Form(...),
    files: List[UploadFile] = File(...)
):
    logger.info(f"Received registration request for pegawai_id: {pegawai_id}")
    logger.info(f"Number of files: {len(files)}")
    
    if len(files) != 3:
        return {
            "success": False,
            "message": "Harus upload tepat 3 foto"
        }

    embeddings = []

    for idx, file in enumerate(files):
        logger.info(f"Processing file {idx + 1}: {file.filename}")
        image_bytes = await file.read()
        emb = face_engine.get_embedding(image_bytes)

        if emb is None:
            logger.error(f"No face detected in file {idx + 1}")
            return {
                "success": False,
                "message": f"Pastikan foto {idx + 1} hanya ada 1 wajah yang jelas"
            }

        embeddings.append(emb)
        logger.info(f"File {idx + 1} processed successfully")

    # Mean embedding + normalize
    final_embedding = np.mean(embeddings, axis=0)
    final_embedding = final_embedding / np.linalg.norm(final_embedding)

    try:
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO face_embeddings (pegawai_id, embedding)
            VALUES (%s, %s)
            ON DUPLICATE KEY UPDATE embedding = VALUES(embedding)
            """,
            (pegawai_id, final_embedding.astype(np.float32).tobytes())
        )

        conn.commit()
        conn.close()
        
        logger.info(f"Successfully registered face for pegawai_id: {pegawai_id}")

        return {
            "success": True,
            "message": "Wajah berhasil diregistrasi",
            "pegawai_id": pegawai_id
        }
    except Exception as e:
        logger.error(f"Database error: {str(e)}")
        return {
            "success": False,
            "message": f"Database error: {str(e)}"
        }

# VERIFY / ABSENSI
@app.post("/api/v1/face/verify")
async def verify(file: UploadFile = File(...)):
    image_bytes = await file.read()
    embedding = face_engine.get_embedding(image_bytes)

    if embedding is None:
        return {
            "success": False,
            "message": "Wajah tidak terdeteksi"
        }

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT pegawai_id, embedding FROM face_embeddings")
    results = cursor.fetchall()

    if not results:
        conn.close()
        return {
            "success": False,
            "message": "Belum ada data wajah terdaftar"
        }

    best_match = None
    best_score = 0.0

    for pegawai_id, emb_bytes in results:
        db_emb = np.frombuffer(emb_bytes, dtype=np.float32)
        score = float(np.dot(embedding, db_emb))

        if score > best_score:
            best_score = score
            best_match = pegawai_id

    conn.close()

    if best_score >= FACE_THRESHOLD:
        return {
            "success": True,
            "pegawai_id": best_match,
            "score": best_score
        }

    return {
        "success": False,
        "message": "Wajah tidak dikenali",
        "score": best_score
    }

# CHECK FACE REGISTRATION
@app.get("/api/v1/face/check/{pegawai_id}")
async def check_face(pegawai_id: int):
    try:
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE pegawai_id = %s",
            (pegawai_id,)
        )
        count = cursor.fetchone()[0]

        conn.close()

        return {
            "success": True,
            "data": {
                "registered": count > 0
            }
        }
    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }
