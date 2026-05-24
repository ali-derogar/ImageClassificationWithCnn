from .model_helper import predict

CONFIDENCE_THRESHOLD_PERCENT = 50


def classify_image(image_bytes: bytes) -> tuple[str, float]:
    class_name, probability = predict(image_bytes)
    confidence_percent = probability * 100
    return class_name, confidence_percent
