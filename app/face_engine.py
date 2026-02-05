import cv2
import numpy as np
from insightface.app import FaceAnalysis

class FaceEngine:
    def __init__(self):
        self.app = FaceAnalysis(name="buffalo_l")
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def get_embedding(self, image_bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        faces = self.app.get(img)
        if len(faces) != 1:
            return None

        emb = faces[0].embedding
        emb = emb / np.linalg.norm(emb)  # NORMALIZE
        return emb
