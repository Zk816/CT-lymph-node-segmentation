from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import logging
import os

import torch

from .routes import router
from .dependencies import ModelManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def get_device() -> str:
    """Determine the best available device."""
    if os.getenv("USE_CUDA", "true").lower() != "true":
        return "cpu"

    if not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        return "cpu"

    # Use CUDA_DEVICE env var, default to cuda:0
    device_id = os.getenv("CUDA_DEVICE", "0")
    return f"cuda:{device_id}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logger.info("Starting up API server...")

    checkpoint_path = os.getenv("MODEL_CHECKPOINT_PATH")
    if not checkpoint_path:
        raise RuntimeError(
            "MODEL_CHECKPOINT_PATH environment variable is required. "
            "Set it to the path of your model weights file."
        )

    device = get_device()

    try:
        manager = ModelManager()
        manager.load_model(checkpoint_path, device)
        logger.info(f"Model loaded successfully on {device}")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down API server...")


# Create FastAPI app
app = FastAPI(
    title="CT Lymph Node Segmentation API",
    description="REST API for lymph node segmentation in CT scans using CST-UNet",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include router
app.include_router(router, prefix="/api/v1", tags=["inference"])

# Mount outputs directory for file downloads
outputs_dir = Path("/app/outputs") if Path("/app/outputs").exists() else Path("./outputs")
outputs_dir.mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(outputs_dir)), name="outputs")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "CT Lymph Node Segmentation API",
        "version": "1.0.0",
        "docs": "/docs"
    }