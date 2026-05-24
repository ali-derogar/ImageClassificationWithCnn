import sys
from pathlib import Path

from src.model import classify_image


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    if not image_path.is_file():
        print(f"Error: file not found: {image_path}")
        sys.exit(1)

    image_bytes = image_path.read_bytes()
    class_name, confidence = classify_image(image_bytes)

    print(f"Class: {class_name}")
    print(f"Confidence: {confidence:.2f}%")


if __name__ == "__main__":
    main()
