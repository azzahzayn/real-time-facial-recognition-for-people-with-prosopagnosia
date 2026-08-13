import sqlite3
import numpy as np
import time
import logging
from typing import List, Optional, Tuple
from common.schemas import Embedding, DepthEmbedding, Identity
from modules.database.config import DatabaseConfig

logger = logging.getLogger("face_ar_system.database")


class IdentityRepository:
    def __init__(self, config: Optional[DatabaseConfig] = None):
        self.config = config or DatabaseConfig()
        self._conn = sqlite3.connect(self.config.db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        with self._conn:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS identities (
                    identity_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    identity_id TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    model_version TEXT NOT NULL,
                    pose_label TEXT,
                    FOREIGN KEY(identity_id) REFERENCES identities(identity_id) ON DELETE CASCADE
                )
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS depth_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    identity_id TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    model_version TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    FOREIGN KEY(identity_id) REFERENCES identities(identity_id) ON DELETE CASCADE
                )
            """)
            logger.info(f"SQLite database initialized at: {self.config.db_path}")

    def enroll_identity(
        self,
        identity_id: str,
        name: str,
        embeddings: List[Embedding],
        pose_labels: Optional[List[str]] = None,
        depth_embedding: Optional[DepthEmbedding] = None,
    ) -> None:
        """Enroll an identity with face embeddings and an optional depth feature embedding."""
        with self._conn:
            self._conn.execute("DELETE FROM identities WHERE identity_id = ?", (identity_id,))
            self._conn.execute("DELETE FROM embeddings WHERE identity_id = ?", (identity_id,))
            self._conn.execute("DELETE FROM depth_embeddings WHERE identity_id = ?", (identity_id,))

            self._conn.execute(
                "INSERT INTO identities (identity_id, name, created_at) VALUES (?, ?, ?)",
                (identity_id, name, time.time())
            )

            for idx, emb in enumerate(embeddings):
                pose = pose_labels[idx] if (pose_labels and idx < len(pose_labels)) else f"pose_{idx}"
                vector_bytes = emb.vector.astype(np.float32).tobytes()
                self._conn.execute(
                    "INSERT INTO embeddings (identity_id, vector, model_version, pose_label) VALUES (?, ?, ?, ?)",
                    (identity_id, vector_bytes, emb.model_version, pose)
                )

            if depth_embedding is not None:
                self._conn.execute(
                    "INSERT INTO depth_embeddings "
                    "(identity_id, vector, model_version, feature_version) VALUES (?, ?, ?, ?)",
                    (
                        identity_id,
                        depth_embedding.vector.astype(np.float32).tobytes(),
                        depth_embedding.model_version,
                        depth_embedding.feature_version,
                    )
                )

            logger.info(
                f"Enrolled identity: {name} ({identity_id}) with "
                f"{len(embeddings)} face embeddings and "
                f"{'1 depth embedding' if depth_embedding is not None else 'no depth embedding'}."
            )

    def delete_identity(self, identity_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM identities WHERE identity_id = ?", (identity_id,))
            self._conn.execute("DELETE FROM embeddings WHERE identity_id = ?", (identity_id,))
            self._conn.execute("DELETE FROM depth_embeddings WHERE identity_id = ?", (identity_id,))
            logger.info(f"Deleted identity: {identity_id}")

    @staticmethod
    def _face_similarity(db_matrix: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
        return np.dot(db_matrix, query_vec)

    @staticmethod
    def _depth_similarity(db_vec: np.ndarray, query_vec: np.ndarray) -> float:
        """Cosine similarity mapped from [-1, 1] to [0, 1]."""
        db_norm = np.linalg.norm(db_vec)
        query_norm = np.linalg.norm(query_vec)
        if db_norm <= 0 or query_norm <= 0:
            return 0.0
        cosine = float(np.dot(db_vec / db_norm, query_vec / query_norm))
        return float(np.clip((cosine + 1.0) / 2.0, 0.0, 1.0))

    def _get_depth_matches(self, query_depth: DepthEmbedding) -> dict:
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT d.identity_id, i.name, d.vector FROM depth_embeddings d "
            "JOIN identities i ON d.identity_id = i.identity_id "
            "WHERE d.model_version = ? AND d.feature_version = ?",
            (query_depth.model_version, query_depth.feature_version),
        )
        rows = cursor.fetchall()
        return {
            identity_id: (name, self._depth_similarity(np.frombuffer(vec, dtype=np.float32), query_depth.vector))
            for identity_id, name, vec in rows
        }

    def search_nearest(
        self,
        query_emb: Embedding,
        query_depth: Optional[DepthEmbedding] = None,
    ) -> Tuple[Optional[str], float]:
        """Match with ArcFace alone or fuse ArcFace + depth when depth is supplied."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT e.identity_id, i.name, e.vector FROM embeddings e "
            "JOIN identities i ON e.identity_id = i.identity_id "
            "WHERE e.model_version = ?",
            (query_emb.model_version,)
        )
        rows = cursor.fetchall()
        if not rows:
            return None, 0.0

        identity_ids, names, vectors = [], [], []
        for identity_id, name, vector_bytes in rows:
            vec = np.frombuffer(vector_bytes, dtype=np.float32)
            if vec.shape[0] == 512:
                identity_ids.append(identity_id)
                names.append(name)
                vectors.append(vec)
        if not vectors:
            return None, 0.0

        db_matrix = np.stack(vectors)
        query_vec = query_emb.vector.astype(np.float32)
        similarities = self._face_similarity(db_matrix, query_vec)

        unique_face = {}
        if self.config.match_strategy == "centroid":
            grouped = {}
            identity_names = {}
            for i, identity_id in enumerate(identity_ids):
                grouped.setdefault(identity_id, []).append(vectors[i])
                identity_names[identity_id] = names[i]
            for identity_id, vecs in grouped.items():
                centroid = np.mean(vecs, axis=0)
                norm = np.linalg.norm(centroid)
                if norm > 0:
                    centroid = centroid / norm
                unique_face[identity_id] = (identity_names[identity_id], float(np.dot(centroid, query_vec)))
        else:
            for i, identity_id in enumerate(identity_ids):
                score = float(similarities[i])
                if identity_id not in unique_face or score > unique_face[identity_id][1]:
                    unique_face[identity_id] = (names[i], score)

        # If no depth query is supplied, preserve the original face-only behavior
        # and original threshold semantics.
        if query_depth is None:
            best_identity = None
            best_face_score = 0.0
            for identity_id, (name, face_score) in unique_face.items():
                if face_score > best_face_score:
                    best_face_score = face_score
                    best_identity = name
            if best_face_score >= self.config.similarity_threshold:
                return best_identity, float(best_face_score)
            return None, float(best_face_score)

        depth_matches = self._get_depth_matches(query_depth)
        best_identity = None
        best_combined = 0.0
        for identity_id, (name, face_score_raw) in unique_face.items():
            # Keep a face gate so a poor face match cannot be rescued by depth alone.
            if face_score_raw < self.config.face_gate_threshold:
                logger.info(f"  - {name}: rejected by face gate ({face_score_raw:.4f})")
                continue

            if identity_id not in depth_matches:
                # Identities enrolled before multimodal support are not allowed to
                # silently participate in multimodal recognition. Re-enroll them.
                logger.info(f"  - {name}: no stored depth embedding; skipped for multimodal match")
                continue

            face_score = float(np.clip((face_score_raw + 1.0) / 2.0, 0.0, 1.0))
            depth_score = depth_matches[identity_id][1]
            combined = (
                self.config.face_weight * face_score
                + self.config.depth_weight * depth_score
            )
            logger.info(
                f"  - {name}: face={face_score:.4f}, depth={depth_score:.4f}, "
                f"combined={combined:.4f}"
            )

            if combined > best_combined:
                best_combined = combined
                best_identity = name

        if best_identity is not None and best_combined >= self.config.combined_similarity_threshold:
            return best_identity, float(best_combined)
        return None, float(best_combined)

    def get_all_identities(self) -> List[Identity]:
        cursor = self._conn.cursor()
        cursor.execute("SELECT identity_id, name FROM identities")
        id_rows = cursor.fetchall()
        identities = []
        for identity_id, name in id_rows:
            cursor.execute("SELECT vector, model_version FROM embeddings WHERE identity_id = ?", (identity_id,))
            emb_rows = cursor.fetchall()
            embs = [Embedding(vector=np.frombuffer(vec_bytes, dtype=np.float32), model_version=mv)
                    for vec_bytes, mv in emb_rows]
            cursor.execute(
                "SELECT vector, model_version, feature_version FROM depth_embeddings WHERE identity_id = ?",
                (identity_id,),
            )
            depth_row = cursor.fetchone()
            depth_emb = None
            if depth_row:
                vec_bytes, model_version, feature_version = depth_row
                depth_emb = DepthEmbedding(
                    vector=np.frombuffer(vec_bytes, dtype=np.float32),
                    model_version=model_version,
                    feature_version=feature_version,
                )
            identities.append(Identity(identity_id=identity_id, name=name, embeddings=embs, depth_embedding=depth_emb))
        return identities

    def close(self):
        if self._conn:
            self._conn.close()
