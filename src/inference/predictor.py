import torch
import numpy as np
import cv2
import SimpleITK as sitk
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import os
import logging

from .postprocessing import (
    save_segmentation_mask,
    save_probability_map,
    compute_volume_statistics
)
from .visualization import (
    generate_3d_visualization_png,
    generate_mesh_obj
)

logger = logging.getLogger(__name__)


class CTInferenceDataset(Dataset):
    """Dataset for CT inference"""
    def __init__(self, samples):
        self.samples = samples
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        tensor = torch.from_numpy(s["tensor"]).float() / 255.0
        tensor = (tensor - self.mean) / self.std
        crop_box = torch.tensor(s["crop_box"], dtype=torch.int32)
        orig_shape = torch.tensor(s["original_shape"], dtype=torch.int32)
        z_idx = torch.tensor(s["volume_index"], dtype=torch.int32)
        return tensor, z_idx, crop_box, orig_shape


class CSTPredictor:
    """CST-UNet predictor for medical image segmentation"""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.output_dir = Path("/app/outputs") if os.path.exists("/app/outputs") else Path("./outputs")
        self.output_dir.mkdir(exist_ok=True)

    @staticmethod
    def apply_window(arr, wl=40, ww=400):
        """Apply CT windowing"""
        mn, mx = wl - ww / 2, wl + ww / 2
        arr = np.clip(arr, mn, mx)
        return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)

    @staticmethod
    def find_body_center(ct_slice, threshold=-200):
        """Find approximate center of body in CT slice"""
        body_mask = ct_slice > threshold
        if not np.any(body_mask):
            return ct_slice.shape[1] // 2, ct_slice.shape[0] // 2
        coords = np.where(body_mask)
        return int(np.mean(coords[1])), int(np.mean(coords[0]))

    @staticmethod
    def smart_center_crop(ct_slice, crop_size=384):
        """Smart center crop around body"""
        h, w = ct_slice.shape
        center_x, center_y = CSTPredictor.find_body_center(ct_slice)
        half = crop_size // 2

        x1 = max(0, center_x - half)
        x2 = min(w, center_x + half)
        y1 = max(0, center_y - half)
        y2 = min(h, center_y + half)

        if x2 - x1 < crop_size:
            if x1 == 0:
                x2 = min(w, crop_size)
            else:
                x1 = max(0, w - crop_size)

        if y2 - y1 < crop_size:
            if y1 == 0:
                y2 = min(h, crop_size)
            else:
                y1 = max(0, h - crop_size)

        return x1, y1, x2, y2

    @staticmethod
    def collect_context_slices(ct_volume, z_idx, num_slices=3, crop_size=384):
        """Collect contextual slices around center slice"""
        half = num_slices // 2
        crop_box = CSTPredictor.smart_center_crop(ct_volume[z_idx], crop_size=crop_size)
        x1, y1, x2, y2 = crop_box
        slices = []

        for offset in range(-half, half + 1):
            idx = int(np.clip(z_idx + offset, 0, ct_volume.shape[0] - 1))
            slices.append(ct_volume[idx, y1:y2, x1:x2])

        return slices, crop_box

    @staticmethod
    def extract_sample(ct_volume, z_idx, num_slices=3, crop_size=384,
                       target_size=256, window=(40, 400)):
        """Extract and preprocess sample"""
        slices, crop_box = CSTPredictor.collect_context_slices(
            ct_volume, z_idx, num_slices=num_slices, crop_size=crop_size)

        wl, ww = window
        windowed = [CSTPredictor.apply_window(s, wl=wl, ww=ww) for s in slices]
        resized = [cv2.resize(s, (target_size, target_size),
                              interpolation=cv2.INTER_LINEAR) for s in windowed]
        stacked = np.stack(resized, axis=0)

        return stacked, crop_box

    def preprocess_volume(self, ct_path, num_slices=3, crop_size=384,
                          target_size=224, window=(40, 400)):
        """Preprocess entire NIFTI volume"""
        logger.info(f"Loading NIFTI file: {ct_path}")
        image = sitk.ReadImage(ct_path)
        ct_volume = sitk.GetArrayFromImage(image).astype(np.float32)
        spacing = image.GetSpacing()
        spacing = (spacing[2], spacing[1], spacing[0])

        logger.info(f"CT volume shape: {ct_volume.shape}, spacing: {spacing}")

        samples = []
        height, width = ct_volume.shape[1:]

        for z in range(ct_volume.shape[0]):
            stacked, crop_box = self.extract_sample(
                ct_volume, z, num_slices=num_slices,
                crop_size=crop_size, target_size=target_size, window=window
            )
            samples.append({
                "volume_index": z,
                "tensor": stacked,
                "crop_box": crop_box,
                "original_shape": (height, width),
            })

        logger.info(f"Preprocessed {len(samples)} slices")
        return {"ct_volume": ct_volume, "spacing": spacing, "samples": samples}

    def run_inference(self, samples, batch_size=8):
        """Run model on all samples and reconstruct volume"""
        dataset = CTInferenceDataset(samples)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

        num_slices = len(dataset)
        height, width = dataset.samples[0]["original_shape"]
        pred_volume = np.zeros((num_slices, height, width), dtype=np.float32)

        logger.info(f"Running inference on {num_slices} slices with batch size {batch_size}")

        self.model.eval()
        with torch.no_grad():
            for batch_idx, (images, z_indices, crop_boxes, _) in enumerate(loader):
                images = images.to(self.device, non_blocking=True)
                output = self.model(images)
                # Handle both single output (Swin UNet) and tuple outputs (CST UNet)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
                probs = torch.sigmoid(logits).cpu().numpy()

                for i in range(probs.shape[0]):
                    z = int(z_indices[i])
                    x1, y1, x2, y2 = crop_boxes[i].tolist()
                    prob_slice = probs[i, 0]
                    crop = cv2.resize(prob_slice, (x2 - x1, y2 - y1),
                                      interpolation=cv2.INTER_LINEAR)
                    pred_volume[z, y1:y2, x1:x2] = crop

                if (batch_idx + 1) % 10 == 0:
                    logger.info(f"Processed {(batch_idx + 1) * batch_size}/{num_slices} slices")

        logger.info("Inference completed")
        return pred_volume

    def predict(self, ct_path, threshold=0.5, batch_size=8, num_slices=3, window=(40, 400)):
        """End-to-end prediction pipeline"""
        # Preprocess
        prep = self.preprocess_volume(
            ct_path, num_slices=num_slices, crop_size=384,
            target_size=224, window=window
        )

        # Run inference
        pred_volume = self.run_inference(prep["samples"], batch_size=batch_size)

        # Generate binary mask
        pred_mask = (pred_volume >= threshold).astype(np.uint8)

        # Generate output filename base
        ct_filename = Path(ct_path).stem.replace(".nii", "")
        output_base = self.output_dir / ct_filename

        # Save segmentation mask
        mask_path = save_segmentation_mask(pred_mask, prep["spacing"], f"{output_base}_segmentation.nii.gz")
        logger.info(f"Saved segmentation mask: {mask_path}")

        # Save probability map
        prob_path = save_probability_map(pred_volume, prep["spacing"], f"{output_base}_probabilities.nii.gz")
        logger.info(f"Saved probability map: {prob_path}")

        # Compute statistics
        statistics = compute_volume_statistics(pred_mask, prep["spacing"])
        logger.info(f"Volume statistics: {statistics}")

        # Generate 3D visualization PNG
        viz_png_path = generate_3d_visualization_png(
            pred_volume, threshold, prep["spacing"], f"{output_base}_3d_visualization.png"
        )
        logger.info(f"Saved 3D visualization: {viz_png_path}")

        # Generate mesh OBJ file
        mesh_obj_path = generate_mesh_obj(
            pred_volume, threshold, prep["spacing"], f"{output_base}_mesh.obj"
        )
        logger.info(f"Saved mesh file: {mesh_obj_path}")

        return {
            "ct_volume": prep["ct_volume"],
            "pred_probs": pred_volume,
            "pred_mask": pred_mask,
            "spacing": prep["spacing"],
            "statistics": statistics,
            "mask_path": str(mask_path),
            "prob_path": str(prob_path),
            "viz_png_path": str(viz_png_path),
            "mesh_obj_path": str(mesh_obj_path)
        }