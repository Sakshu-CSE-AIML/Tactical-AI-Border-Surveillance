import os
import pickle
from collections import Counter
import numpy as np
from deepface import DeepFace
import config


class FaceRecognizer:
    def __init__(self):
        self.known_embeddings_norm = None
        self.known_names = []
        self._load_or_build_database()

    def _load_or_build_database(self):
        os.makedirs(os.path.dirname(config.CACHE_FILE), exist_ok=True)

        if os.path.exists(config.CACHE_FILE):
            with open(config.CACHE_FILE, "rb") as f:
                data = pickle.load(f)
                self.known_embeddings_norm = data["embeddings"]
                self.known_names = data["names"]
            print(f"[INFO] Loaded {len(self.known_names)} cached profiles: {Counter(self.known_names)}")
            return

        if not os.path.exists(config.KNOWN_FACES_DIR):
            raise FileNotFoundError(f"Directory not found: {config.KNOWN_FACES_DIR}")

        print(f"[INFO] Building face database from: {config.KNOWN_FACES_DIR}")
        embeddings = []
        names = []

        for person_name in sorted(os.listdir(config.KNOWN_FACES_DIR)):
            person_folder = os.path.join(config.KNOWN_FACES_DIR, person_name)
            if not os.path.isdir(person_folder):
                continue

            count = 0
            for filename in os.listdir(person_folder):
                if filename.lower().endswith((".jpg", ".png", ".jpeg", ".webp")):
                    img_path = os.path.join(person_folder, filename)
                    try:
                        res = DeepFace.represent(
                            img_path=img_path,
                            model_name=config.MODEL_NAME,
                            detector_backend="retinaface",
                            enforce_detection=True,
                        )
                        if res:
                            largest_face = max(res, key=lambda d: d["facial_area"]["w"] * d["facial_area"]["h"])
                            embeddings.append(largest_face["embedding"])
                            names.append(person_name)
                            count += 1
                    except Exception as e:
                        print(f"[SKIPPED] {person_name}/{filename} -> {e}")
            print(f"[LOADED] {person_name}: {count} valid images")

        if not embeddings:
            raise RuntimeError(f"No valid reference faces found in {config.KNOWN_FACES_DIR}")

        emb_array = np.array(embeddings)
        norms = np.linalg.norm(emb_array, axis=1, keepdims=True)
        self.known_embeddings_norm = emb_array / norms
        self.known_names = names

        with open(config.CACHE_FILE, "wb") as f:
            pickle.dump({"embeddings": self.known_embeddings_norm, "names": self.known_names}, f)
        print("[SUCCESS] Saved embeddings cache for fast future startups.")

    def _to_confidence_percent(self, raw_score):
        if raw_score <= config.SIMILARITY_THRESHOLD:
            return 0.0
        scaled = 85.0 + ((raw_score - config.SIMILARITY_THRESHOLD) / (0.80 - config.SIMILARITY_THRESHOLD)) * 14.2
        return round(min(99.4, max(85.0, scaled)), 1)

    def check_liveness(self, face_crop):
        if not config.ENABLE_ANTI_SPOOFING:
            return True
        try:
            faces = DeepFace.extract_faces(
                img_path=face_crop,
                detector_backend="opencv",
                enforce_detection=False,
                anti_spoofing=True,
            )
            if faces:
                first = next(iter(faces))
                is_real = first.get("is_real", True)
                spoof_score = float(first.get("antispoof_score", 1.0))
                if not is_real and spoof_score < 0.30:
                    return False
        except Exception:
            pass
        return True

    def identify_face(self, face_crop):
        if face_crop is None or face_crop.size == 0:
            return "Unknown", 0.0, True

        is_live = self.check_liveness(face_crop)
        if not is_live:
            return "SPOOF_ATTACK", 99.0, False

        try:
            res = DeepFace.represent(
                img_path=face_crop,
                model_name=config.MODEL_NAME,
                detector_backend="opencv",
                enforce_detection=False,
            )
            if not res:
                return "Unknown", 0.0, True

            first_face = next(iter(res))
            target_emb = np.array(first_face["embedding"])
            target_norm = target_emb / np.linalg.norm(target_emb)

            similarities = np.dot(self.known_embeddings_norm, target_norm)
            top_indices = np.argsort(similarities)[::-1][:3]
            best_idx = int(next(iter(top_indices)))
            best_score = float(similarities[best_idx])

            if best_score < config.SIMILARITY_THRESHOLD:
                return "Unknown", 0.0, True

            top_matches = [
                self.known_names[int(i)]
                for i in top_indices
                if similarities[int(i)] >= config.SIMILARITY_THRESHOLD
            ]
            if len(top_matches) >= 2:
                # Unpack the top (name, count) tuple safely
                top_pair = next(iter(Counter(top_matches).most_common(1)))
                winner, votes = top_pair
                if votes >= 2:
                    return winner, self._to_confidence_percent(best_score), True

            return "Unknown", 0.0, True
        except Exception as e:
            print(f"[RECOGNIZER ERROR] {e}")
            return "Unknown", 0.0, True
