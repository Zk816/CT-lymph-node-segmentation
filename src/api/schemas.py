from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class PredictRequest(BaseModel):
    """Request schema for prediction endpoint"""
    ct_file_path: str = Field(..., description="Absolute path to CT NIFTI file")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Segmentation threshold")
    batch_size: int = Field(default=8, ge=1, le=32, description="Inference batch size")
    num_slices: int = Field(default=3, description="Number of context slices (1, 3, or 5)")
    window_level: int = Field(default=40, description="CT window level")
    window_width: int = Field(default=400, description="CT window width")

class VolumeStatistics(BaseModel):
    """Volume statistics"""
    voxel_count: int
    volume_mm3: float
    volume_cm3: float
    num_slices: int
    slices_with_segmentation: int

class PredictResponse(BaseModel):
    """Response schema for prediction endpoint"""
    success: bool
    message: str
    statistics: Optional[VolumeStatistics] = None
    segmentation_mask_path: Optional[str] = Field(None, description="Download URL for segmentation mask (NIFTI)")
    probability_map_path: Optional[str] = Field(None, description="Download URL for probability map (NIFTI)")
    visualization_png_path: Optional[str] = Field(None, description="Download URL for 3D visualization (PNG)")
    mesh_obj_path: Optional[str] = Field(None, description="Download URL for 3D mesh (OBJ)")
    processing_time_seconds: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    device: str

class ModelInfoResponse(BaseModel):
    """Model information response"""
    model_name: str
    num_parameters: int
    architecture: str
    configuration: Dict[str, Any]