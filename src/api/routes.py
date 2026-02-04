from fastapi import APIRouter, Depends, HTTPException, status, Request
from pathlib import Path
import time
import logging

from .schemas import (
    PredictRequest, PredictResponse, HealthResponse, ModelInfoResponse
)
from .auth import verify_api_key
from .dependencies import get_model
from src.inference.predictor import CSTPredictor

logger = logging.getLogger(__name__)
router = APIRouter()


def path_to_url(request: Request, file_path: str) -> str:
    """Convert local file path to download URL."""
    if not file_path:
        return None
    filename = Path(file_path).name
    base_url = str(request.base_url).rstrip("/")
    return f"{base_url}/outputs/{filename}"

@router.post("/predict", response_model=PredictResponse)
async def predict(
    predict_request: PredictRequest,
    request: Request,
    api_key: str = Depends(verify_api_key),
    model_and_device: tuple = Depends(get_model)
):
    """Run inference on CT NIFTI file"""
    start_time = time.time()

    # Validate file path
    ct_path = Path(predict_request.ct_file_path)
    if not ct_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {predict_request.ct_file_path}"
        )

    if not ct_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Path is not a file: {predict_request.ct_file_path}"
        )

    if not (ct_path.name.endswith('.nii') or ct_path.name.endswith('.nii.gz')):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be .nii or .nii.gz format"
        )

    try:
        model, device = model_and_device

        # Run inference
        predictor = CSTPredictor(model=model, device=device)
        results = predictor.predict(
            ct_path=str(ct_path),
            threshold=predict_request.threshold,
            batch_size=predict_request.batch_size,
            num_slices=predict_request.num_slices,
            window=(predict_request.window_level, predict_request.window_width)
        )

        processing_time = time.time() - start_time

        # Convert dataclass to dict for Pydantic
        stats = results["statistics"]
        statistics_dict = {
            "voxel_count": stats.voxel_count,
            "volume_mm3": stats.volume_mm3,
            "volume_cm3": stats.volume_cm3,
            "num_slices": stats.num_slices,
            "slices_with_segmentation": stats.slices_with_segmentation
        }

        # Convert local paths to download URLs
        return PredictResponse(
            success=True,
            message="Inference completed successfully",
            statistics=statistics_dict,
            segmentation_mask_path=path_to_url(request, results["mask_path"]),
            probability_map_path=path_to_url(request, results["prob_path"]),
            visualization_png_path=path_to_url(request, results["viz_png_path"]),
            mesh_obj_path=path_to_url(request, results["mesh_obj_path"]),
            processing_time_seconds=processing_time
        )

    except Exception as e:
        logger.error(f"Inference error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {str(e)}"
        )

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    from .dependencies import ModelManager
    manager = ModelManager()

    return HealthResponse(
        status="healthy",
        model_loaded=manager.is_loaded,
        device=str(manager._device) if manager.is_loaded else "not_loaded"
    )

@router.get("/model/info", response_model=ModelInfoResponse)
async def model_info(
    api_key: str = Depends(verify_api_key),
    model_and_device: tuple = Depends(get_model)
):
    """Get model information"""
    model, device = model_and_device

    num_params = sum(p.numel() for p in model.parameters())

    return ModelInfoResponse(
        model_name="CST-UNet",
        num_parameters=num_params,
        architecture="Contextual Slice Transformer U-Net",
        configuration={
            "num_slices": 3,
            "base_channels": 32,
            "hidden_dim": 96,
            "transformer_layers": 2,
            "num_heads": 4,
        }
    )