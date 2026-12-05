from pathlib import Path


ENGINE_DIR = Path(__file__).resolve().parent.parent
print(f"ENGINE_DIR: {ENGINE_DIR}")
SRC_DIR = ENGINE_DIR / "src"
print(f"ENGINE_DIR: {ENGINE_DIR}")
DATA_DIR = ENGINE_DIR / "data"
print(f"DATA_DIR: {DATA_DIR}")
MODELS_DIR = ENGINE_DIR / "models"
print(f"MODELS_DIR: {MODELS_DIR}")

STUDENTS_DIR = DATA_DIR / "students"
LEGACY_FACES_DIR = DATA_DIR / "friends"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npz"
ATTENDANCE_PATH = DATA_DIR / "attendance.csv"

DETECTOR_MODEL_PATH = MODELS_DIR / "yunet.onnx"
RECOGNIZER_MODEL_PATH = MODELS_DIR / "sface.onnx"
ANTISPOOF_MODEL_PATH = MODELS_DIR / "2.7_80x80_MiniFASNetV2.pth"

DEMO_TRAIN_IMAGE_PATH = DATA_DIR / "Photos" / "train" / "Ben Afflek" / "2.jpg"
DEMO_VALIDATION_IMAGE_PATH = DATA_DIR / "Photos" / "val" / "ben_afflek" / "2.jpg"
