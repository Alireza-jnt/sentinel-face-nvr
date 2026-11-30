from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from insightface.app import FaceAnalysis

from app.config import DET_SIZE, MODEL_PACK


class FaceEngine:
    def __init__(self, model_pack: str = MODEL_PACK, det_size: Tuple[int, int] = DET_SIZE):
        self.model_pack = model_pack
        self.det_size = det_size
        # اولویت با GPU در صورت وجود، و سوییچ خودکار به CPU
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.app = FaceAnalysis(name=self.model_pack, providers=providers)
        self.app.prepare(ctx_id=0, det_size=self.det_size)

    def detect_and_embed(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """تشخیص چهره‌ها و استخراج بردار نرمال‌سازی‌شده ۵۱۲ بعدی"""
        faces = self.app.get(frame)
        results = []
        for face in faces:
            if face.embedding is None:
                continue
            emb = np.asarray(face.embedding, dtype=np.float32)
            norm = np.linalg.norm(emb)
            if norm == 0:
                continue
            emb = emb / norm  # نرمال‌سازی L2 برای محاسبه سریع Cosine Similarity

            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            results.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "det_score": float(face.det_score),
                    "embedding": emb,
                }
            )
        return results

    @staticmethod
    def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """از آنجایی که هر دو بردار نرمال‌سازی شده‌اند، ضرب داخلی برابر Cosine Similarity است"""
        return float(np.dot(emb1, emb2))

    def match_face(
        self,
        embedding: np.ndarray,
        known_faces: List[Dict[str, Any]],
        threshold: float,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        if not known_faces:
            return None, 0.0

        best_match = None
        best_score = -1.0

        for person in known_faces:
            score = self.cosine_similarity(embedding, person["embedding"])
            if score > best_score:
                best_score = score
                best_match = person

        if best_match is not None and best_score >= threshold:
            return best_match, best_score

        return None, max(0.0, best_score)