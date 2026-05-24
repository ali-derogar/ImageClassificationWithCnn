from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
import uvicorn

from src.model import classify_image

app = FastAPI(
    title="Image Classification API",
    description="Classifies images into CIFAR-10 categories using a CNN model.",
    version="1.0.0",
)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}


class Response(BaseModel):
    class_name: str = Field(
        ...,
        description="Predicted class label.",
        examples=["cat"],
    )
    confidence: float = Field(
        ...,
        description="Confidence score as a percentage (0-100).",
        ge=0,
        le=100,
    )


@app.post("/predict", response_model=Response)
async def predict(file: UploadFile = File(...)) -> Response:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPEG, PNG, or WebP.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        class_name, confidence = classify_image(image_bytes)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    return Response(class_name=class_name, confidence=round(confidence, 2))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
