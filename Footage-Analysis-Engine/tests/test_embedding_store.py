import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embedding_store import load_embeddings, match_embedding


class FakeRecognizer:
    def match(self, current, known, _metric):
        return 0.9 if np.array_equal(current, known) else 0.2


class EmbeddingStoreTests(unittest.TestCase):
    def test_loads_student_ids_and_embedding_vectors(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "embeddings.npz"
            np.savez_compressed(
                path,
                embeddings=np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
                student_ids=np.asarray(["student_001", "student_002"]),
                image_names=np.asarray(["student_001/a.jpg", "student_002/b.jpg"]),
            )

            student_ids, embeddings = load_embeddings(path)

        self.assertEqual(student_ids, ["student_001", "student_002"])
        self.assertEqual([embedding.shape for embedding in embeddings], [(1, 2), (1, 2)])

    def test_rejects_archive_arrays_with_mismatched_lengths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "embeddings.npz"
            np.savez_compressed(
                path,
                embeddings=np.asarray([[0.1, 0.2]], dtype=np.float32),
                student_ids=np.asarray(["student_001", "student_002"]),
                image_names=np.asarray(["student_001/a.jpg"]),
            )

            with self.assertRaisesRegex(ValueError, "student_ids"):
                load_embeddings(path)

    def test_matches_saved_embedding_to_its_student_id(self):
        student_id, score = match_embedding(
            np.asarray([0.3, 0.4]),
            ["student_001", "student_002"],
            [np.asarray([[0.1, 0.2]]), np.asarray([[0.3, 0.4]])],
            FakeRecognizer(),
            0.363,
        )

        self.assertEqual(student_id, "student_002")
        self.assertEqual(score, 0.9)

    def test_returns_unknown_below_threshold(self):
        student_id, score = match_embedding(
            np.asarray([0.8, 0.9]),
            ["student_001"],
            [np.asarray([[0.1, 0.2]])],
            FakeRecognizer(),
            0.363,
        )

        self.assertEqual(student_id, "UNKNOWN")
        self.assertEqual(score, 0.2)


if __name__ == "__main__":
    unittest.main()
