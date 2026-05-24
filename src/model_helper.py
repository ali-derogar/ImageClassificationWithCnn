from __future__ import annotations

MODEL_PATH = "saved_models/model.pth"

CLASS_NAMES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

_model = None


def load_model():
    raise NotImplementedError(
        "Implement load_model(): load saved_models/model.pth with torch.load(). "
        "Run `python train.py` first to train and save the model."
    )


def predict(image_bytes: bytes) -> tuple[str, float]:
    global _model

    # if _model is None:
    #     _model = load_model()

    raise NotImplementedError(
        "Implement predict(): preprocess image_bytes, run CNN forward pass, "
        "return (CLASS_NAMES[class_index], probability)."
    )
