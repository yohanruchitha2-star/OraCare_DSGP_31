
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from io import BytesIO

import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException
)

from starlette.concurrency import run_in_threadpool

from predict import predict_image, MODEL_NAME

app = FastAPI(
    title="Oral Cancer Classification Research API",
    description=(
        "Oral image classification for supervised "
        "research demonstrations only."
    ),
    version="3.0.0"
)


class ClassProbabilities(BaseModel):

    cancer: float = Field(ge=0, le=1)
    not_cancer: float = Field(ge=0, le=1)
    opmd: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):

    status: Literal["success"]

    predicted_class: Literal[
        "cancer",
        "not_cancer",
        "opmd"
    ]

    confidence: float = Field(ge=0, le=1)

    probabilities: ClassProbabilities

    model: str

    disclaimer: str


class ErrorResponse(BaseModel):

    detail: str


MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG"
}


def validate_image(contents, content_type):

    try:

        with Image.open(BytesIO(contents)) as image:

            if image.format != ALLOWED_TYPES[content_type]:

                raise HTTPException(
                    status_code=415,
                    detail="Image format does not match content type."
                )

            width, height = image.size

            if (
                width <= 0
                or height <= 0
                or width * height > MAX_IMAGE_PIXELS
            ):

                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image dimensions."
                )

            if getattr(image, "n_frames", 1) != 1:

                raise HTTPException(
                    status_code=400,
                    detail="Animated images are not supported."
                )

            image.verify()

        # Verify that image pixels can be decoded
        with Image.open(BytesIO(contents)) as image:
            image.load()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )


@app.get("/")
def home():

    return {
        "status": "running",
        "service": "Oral Cancer Classification Research API",
        "model": MODEL_NAME,
        "version": "3.0.0",
        "research_only": True
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "model": MODEL_NAME
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify an oral image",
    description=(
        "Accepts JPEG or PNG images up to 10 MB. "
        "Returns research classification scores. "
        "Not intended for medical diagnosis or "
        "patient-facing screening."
    ),
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid or corrupted image"
        },
        413: {
            "model": ErrorResponse,
            "description": "Image exceeds size limit"
        },
        415: {
            "model": ErrorResponse,
            "description": "Unsupported file format"
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal prediction error"
        }
    }
)
async def predict(file: UploadFile = File(...)):

    try:

        if file.content_type not in ALLOWED_TYPES:

            raise HTTPException(
                status_code=415,
                detail="Only JPEG and PNG images are supported."
            )

        contents = await file.read(MAX_FILE_SIZE + 1)

        if not contents:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(contents) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Image must not exceed 10 MB."
            )

        # Validate actual image contents
        await run_in_threadpool(
            validate_image,
            contents,
            file.content_type
        )

        suffix = (
            ".png"
            if file.content_type == "image/png"
            else ".jpg"
        )

        with TemporaryDirectory() as temp_dir:

            image_path = (
                Path(temp_dir) / f"upload{suffix}"
            )

            image_path.write_bytes(contents)

            result = await run_in_threadpool(
                predict_image,
                image_path
            )

        return result

    except HTTPException:
        raise

    except tf.errors.InvalidArgumentError:

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image."
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Image prediction failed."
        )

    finally:

        await file.close()
