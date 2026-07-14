"""
LymphNodeDatasetV17 — node-centered 256×256 patches at native 0.5 mm/px.

Cropping:
  - Crops 256×256 directly at native resolution.
  - Positive slices: crop centered on the annotation centroid ± 8 px jitter.
  - Negative slices: crop centered at a random location within the prior bbox.

Augmentation:
  - Spatial: Scale(0.95–1.05) + HFlip + Rotate(±rotation_limit°, default ±10°)
    + GaussianBlur. Rotation is safe because lymph nodes are roughly round;
    the border mode is REPLICATE to avoid black-corner artefacts. Elastic
    deformation is deliberately omitted (it destroys the ~20 px node signal).
  - Photometric: gamma / intensity shift / Gaussian noise on CT channels only.
  - Copy-paste operates on the 256×256 crop.
"""

import functools
import random
from pathlib import Path
from typing import List, Dict

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# get_prior_crop_box (inlined — self-contained dataloader)
def get_prior_crop_box(prior: np.ndarray, pad_px: int = 30, seg=None) -> tuple:
    proj = prior.max(axis=0)
    ys, xs = np.where(proj > 0)
    H, W = prior.shape[1], prior.shape[2]
    if len(ys) == 0:
        return (0, H, 0, W)
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(H, int(ys.max()) + 1 + pad_px)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(W, int(xs.max()) + 1 + pad_px)
    if seg is not None:
        seg_proj = seg.max(axis=0)
        gs_y, gs_x = np.where(seg_proj > 0)
        if len(gs_y) > 0:
            y0 = min(y0, int(gs_y.min()))
            y1 = max(y1, int(gs_y.max()) + 1)
            x0 = min(x0, int(gs_x.min()))
            x1 = max(x1, int(gs_x.max()) + 1)
    return y0, y1, x0, x1


# Carina Z from the trachea mask, clipped to the aortic arch level.


# ---------------------------------------------------------------------------
# Per-worker volume cache (module-level for multiprocessing compatibility)
# ---------------------------------------------------------------------------

def _compute_carina_z(pc_dir: Path):
    """Return z_carina (VOI slice units) from TotalSegmentator prior_classes masks.

    Algorithm:
      1. Load trachea.npy — find slices with > 20 trachea voxels.
      2. Identify the longest contiguous run (split on gaps > 3 slices) to
         reject disconnected noise voxels below the bifurcation.
      3. z_carina = max Z of that run (inferior end of main trachea = carina).
      4. Sanity-clip to [z_aorta_arch - 10, z_aorta_arch + 40] using the
         topmost aorta slice as a proxy for the aortic arch level.
    Returns None if trachea mask is absent.
    """
    trachea_path = pc_dir / "trachea.npy"
    aorta_path   = pc_dir / "aorta.npy"
    if not trachea_path.exists():
        return None

    trachea = np.load(str(trachea_path), mmap_mode="r")
    active  = np.where(trachea.sum(axis=(1, 2)) > 20)[0]
    if len(active) == 0:
        return None

    # Split into contiguous runs (gap > 3 slices = disconnected noise)
    runs, cur = [], [active[0]]
    for z in active[1:]:
        if z - cur[-1] <= 3:
            cur.append(z)
        else:
            runs.append(cur); cur = [z]
    runs.append(cur)
    longest = max(runs, key=len)
    z_carina = float(max(longest))

    # Sanity clip using aortic arch level
    if aorta_path.exists():
        aorta = np.load(str(aorta_path), mmap_mode="r")
        aorta_slices = np.where(aorta.sum(axis=(1, 2)) > 50)[0]
        if len(aorta_slices) > 0:
            z_arch = float(aorta_slices.min())   # topmost aorta slice ≈ arch
            z_carina = float(np.clip(z_carina, z_arch - 10, z_arch + 40))

    return z_carina


def _build_centroid_weights(pos_list: list, sigma: float = 1.5) -> dict:
    """Gaussian weight per positive slice, peaked at each node-run centroid.

    Groups consecutive positive slices into runs (one run = one node crossing),
    then assigns weight = exp(-0.5*(dist/sigma)^2) relative to run centroid.
    Max weight per slice is 1.0 (centroid slice). Edge slices of a node get
    lower weight so the sampler prefers slices where the node is centred in Z.
    """
    if not pos_list:
        return {}
    runs, run = [], [pos_list[0]]
    for z in pos_list[1:]:
        if z == run[-1] + 1:
            run.append(z)
        else:
            runs.append(run); run = [z]
    runs.append(run)

    weights: dict = {}
    for run in runs:
        centroid = float(np.mean(run))
        for z in run:
            w = float(np.exp(-0.5 * ((z - centroid) / sigma) ** 2))
            weights[z] = max(weights.get(z, 0.0), w)

    max_w = max(weights.values()) if weights else 1.0
    return {z: w / max_w for z, w in weights.items()}


@functools.lru_cache(maxsize=8)
def _load_patient(ct_path: str, seg_path: str, prior_path: str, valid_path: str):
    ct    = np.load(ct_path,    mmap_mode="r")
    seg   = np.load(seg_path,   mmap_mode="r")
    prior = np.load(prior_path, mmap_mode="r")
    valid = np.load(valid_path, mmap_mode="r")
    return ct, seg, prior, valid


@functools.lru_cache(maxsize=4)
def _load_ct_voi(ct_voi_path: str):
    """Load full pre-corridor VOI (mmap). Used for zoom-out multi-scale channels."""
    return np.load(ct_voi_path, mmap_mode="r")


def _extract_zoom_crop(
    slice_2d: np.ndarray,
    cy: int, cx: int,
    size: int,
    H: int, W: int,
    pad_val: float = -1024.0,
) -> np.ndarray:
    """Extract size×size crop centred on (cy, cx) from a 2-D slice, padding if needed."""
    half = size // 2
    y0 = cy - half; y1 = cy + half
    x0 = cx - half; x1 = cx + half
    # Clip to valid range
    ys0 = max(0, y0); ys1 = min(H, y1)
    xs0 = max(0, x0); xs1 = min(W, x1)
    out = np.full((size, size), pad_val, dtype=np.float32)
    oy  = ys0 - y0   # offset inside output array
    ox  = xs0 - x0
    out[oy : oy + (ys1 - ys0), ox : ox + (xs1 - xs0)] = slice_2d[ys0:ys1, xs0:xs1]
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LymphNodeDatasetV17(Dataset):
    """
    Each item: (img_Nch, mask, valid_mask, tier)
      img_Nch:    (2*context+2, 256, 256) float32 [0, 1]   — CT slices + 1 prior
      mask:       (1, 256, 256) float32 {0, 1}
      valid_mask: (1, 256, 256) float32 {0, 1}
      tier:       scalar long (1=Tier1, 2=Tier2)
    """

    def __init__(
        self,
        records: List[Dict],
        config: Dict,
        training: bool = True,
    ):
        self.records  = records
        self.config   = config
        self.training = training

        pre  = config["preprocessing"]
        self.hu_min  = float(pre["hu_min"])
        self.hu_max  = float(pre["hu_max"])
        self.context = int(pre.get("context_slices", 3))
        self._ctx_stride = int(pre.get("context_stride", 1))

        # context_offsets: explicit list of per-slice Z offsets, e.g. [-6,-3,-1,0,1,3,6].
        # Overrides context_slices + context_stride when present.
        raw_offsets = pre.get("context_offsets", None)
        if raw_offsets is not None:
            self._ctx_offsets = [int(x) for x in raw_offsets]
            self._center_idx  = self._ctx_offsets.index(0)
        else:
            ctx    = self.context
            stride = self._ctx_stride
            self._ctx_offsets = [dz * stride for dz in range(-ctx, ctx + 1)]
            self._center_idx  = ctx

        # Multi-scale XY context: adds len(ctx_offsets) medium (2× zoom) + 1 coarse (full VOI)
        # channels alongside the existing fine (corridor) channels.
        self._multi_scale = bool(pre.get("multi_scale", False))
        self._corridor_centers: Dict[int, tuple] = {}   # pi → (cy_voi, cx_voi)
        if self._multi_scale:
            import json as _json
            print(f"  [dataset_v17] multi_scale=True — loading corridor centres for "
                  f"{len(records)} patients …", flush=True)
            for pi, rec in enumerate(records):
                meta_path = Path(rec["ct_path"]).parent / "metadata_v2.json"
                if meta_path.exists():
                    meta = _json.load(open(meta_path))
                    cc   = meta.get("corridor_crop", {})
                    cy   = (int(cc.get("y1", 0)) + int(cc.get("y2", 256))) // 2
                    cx   = (int(cc.get("x1", 0)) + int(cc.get("x2", 256))) // 2
                    self._corridor_centers[pi] = (cy, cx)
                else:
                    self._corridor_centers[pi] = (128, 128)  # fallback

        aug = config["augmentation"]
        self.crop_size = int(aug["random_crop_size"])   # 256 — direct, no 288→256
        self._centroid_jitter = 8                        # ±8px = ±4mm at 0.5mm/px

        # Build flat sample list and sampling weights
        self.samples: List = []   # (patient_idx, z, tier, is_positive)
        self.weights: List[float] = []
        fw = float(config["training"]["foreground_sample_weight"])

        for pi, rec in enumerate(records):
            pos_list = sorted(rec.get("positive_slices_voi", []))
            pos_set  = set(pos_list)
            tier     = int(rec["tier"])
            n_z      = int(rec["n_total_slices"])

            for z in range(n_z):
                is_pos = z in pos_set
                self.samples.append((pi, z, tier, is_pos))
                if tier == 2 and not is_pos:
                    self.weights.append(0.0)
                elif is_pos:
                    self.weights.append(fw)
                else:
                    self.weights.append(1.0)

        self.weights = np.array(self.weights, dtype=np.float32)

        # Precompute per-patient prior bounding boxes for negative patch placement.
        # Cheap: just loads the prior max-projection (no CT/seg loading).
        print(f"  [dataset_v17] precomputing prior boxes for {len(records)} patients …", flush=True)
        self._prior_boxes: Dict[int, tuple] = {}
        for pi, rec in enumerate(records):
            pr   = np.load(rec["prior_path"], mmap_mode="r")
            proj = pr.max(axis=0)                      # (H, W) union across Z
            ys, xs = np.where(proj > 0.5)
            H2, W2 = pr.shape[1], pr.shape[2]
            if len(ys):
                pad = int(pre.get("prior_crop_pad_px", 30))
                self._prior_boxes[pi] = (
                    max(0, int(ys.min()) - pad), min(H2, int(ys.max()) + 1 + pad),
                    max(0, int(xs.min()) - pad), min(W2, int(xs.max()) + 1 + pad),
                )
            else:
                self._prior_boxes[pi] = (0, H2, 0, W2)

        # Pre-build pool of (patient_idx, z) for all positive slices — copy-paste source
        self.pos_pool: List = [
            (pi, z) for pi, z, _, is_pos in self.samples if is_pos
        ]

        # Inject hu_range for photometric augmentation scaling
        self._aug_cfg = dict(aug)
        self._aug_cfg["_hu_range"] = float(self.hu_max - self.hu_min)

        # Z-position blend: alpha fraction of prior channel encodes normalized Z position
        self._z_pos_blend   = float(pre.get("z_pos_blend", 0.0))
        self._carina_blend  = bool(pre.get("carina_blend", False))
        # SDT prior: load pre-computed soft signed-distance-transform prior instead of binary
        self._use_sdt_prior = bool(pre.get("use_sdt_prior", False))

        # Carina-relative Z coordinate: precompute z_carina per patient from trachea mask.
        # Falls back to z_pos_blend if trachea mask absent.
        self._carina_z: Dict[int, float] = {}
        if self._carina_blend:
            print(f"  [dataset_v17] computing carina Z for {len(records)} patients …", flush=True)
            for pi, rec in enumerate(records):
                pc_dir = Path(rec["prior_path"]).parent / "prior_classes"
                z_c = _compute_carina_z(pc_dir)
                if z_c is not None:
                    self._carina_z[pi] = z_c

        # Per-case normalization: precompute per-patient soft-tissue mean/std
        self._per_case_norm = bool(pre.get("per_case_norm", False))
        if self._per_case_norm:
            print(f"  [dataset_v17] precomputing per-case norm stats for {len(records)} patients …", flush=True)
            self._norm_stats: Dict[int, tuple] = {}
            for pi, rec in enumerate(records):
                ct_vol = np.load(rec["ct_path"], mmap_mode="r").astype(np.float32)
                flat   = ct_vol.ravel()
                fg     = flat[(flat > -50.0) & (flat < 300.0)]
                if len(fg) > 500:
                    self._norm_stats[pi] = (float(fg.mean()), float(fg.std()))
                else:
                    self._norm_stats[pi] = (50.0, 80.0)

        # Spatial transforms: scale + center-crop + flip + rotation + blur.
        # NO elastic deformation (destroys 20px lymph node signal).
        # Rotation ±rotation_limit° is safe because nodes are roughly round.
        # additional_targets built dynamically for total channel count (fine + zoom-out).
        n_fine   = len(self._ctx_offsets)
        n_total  = (n_fine + n_fine + 1) if self._multi_scale else n_fine  # +medium +coarse
        add_targets = {f"s{i}": "image" for i in range(n_total) if i != self._center_idx}
        add_targets["prior"] = "mask"
        add_targets["valid"] = "mask"
        self._spatial_tf = A.Compose(
            [
                A.RandomScale(
                    scale_limit=float(aug.get("scale_limit", 0.05)),
                    p=float(aug.get("scale_prob", 0.5)),
                    interpolation=cv2.INTER_LINEAR,
                ),
                A.PadIfNeeded(
                    min_height=self.crop_size,
                    min_width=self.crop_size,
                    border_mode=cv2.BORDER_REPLICATE,
                    p=1.0,
                ),
                A.CenterCrop(self.crop_size, self.crop_size),
                A.HorizontalFlip(p=float(aug["hflip_prob"])),
                A.Rotate(
                    limit=int(aug.get("rotation_limit", 10)),
                    border_mode=cv2.BORDER_REPLICATE,
                    p=float(aug.get("rotation_prob", 0.3)),
                ),
                A.GaussianBlur(
                    blur_limit=(3, 5),
                    sigma_limit=(0.5, 1.0),
                    p=float(aug.get("blur_prob", 0.3)),
                ),
            ],
            additional_targets=add_targets,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        pi, z, tier, is_pos = self.samples[idx]
        rec = self.records[pi]
        prior_path = rec["prior_path"]
        if self._use_sdt_prior:
            sdt_path = prior_path.replace("prior_corridor.npy", "prior_sdt_corridor.npy")
            if Path(sdt_path).exists():
                prior_path = sdt_path
        ct, seg, prior, valid = _load_patient(
            rec["ct_path"], rec["seg_path"],
            prior_path, rec["valid_mask_path"],
        )

        Z = ct.shape[0]
        c = self.context
        hu_min, hu_max = self.hu_min, self.hu_max

        if self._per_case_norm:
            norm_mu, norm_sigma = self._norm_stats[pi]

        # Extract fine CT slices from corridor (native 0.5mm/px, 128mm FOV)
        slices: List[np.ndarray] = []
        for dz in self._ctx_offsets:
            zz = max(0, min(Z - 1, z + dz))
            sl = ct[zz].astype(np.float32)
            if self._per_case_norm:
                sl = np.clip((sl - norm_mu) / (norm_sigma + 1e-6), -3.0, 3.0)
                sl = (sl + 3.0) / 6.0
            else:
                sl = (np.clip(sl, hu_min, hu_max) - hu_min) / (hu_max - hu_min)
            slices.append(sl)   # (H, W) float32 [0, 1]

        prior_hw = prior[z].astype(np.float32)
        if self._carina_blend:
            z_carina = self._carina_z.get(pi)
            if z_carina is not None:
                z_rel     = float(np.clip((z - z_carina) / 30.0, -3.0, 3.0))
                z_rel_n   = (z_rel + 3.0) / 6.0          # → [0, 1]
            else:
                z_rel_n   = z / max(Z - 1, 1)             # fallback: plain z/Z
            prior_hw  = prior_hw * 0.65 + z_rel_n * 0.35
        elif self._z_pos_blend > 0:
            z_norm   = z / max(Z - 1, 1)
            prior_hw = prior_hw * (1.0 - self._z_pos_blend) + z_norm * self._z_pos_blend
        mask_hw  = seg[z].astype(np.float32)
        valid_hw = valid[z].astype(np.float32)

        if self.training:
            # Step 1: 256×256 node-centered crop at native resolution (fine channels only)
            slices, prior_hw, mask_hw, valid_hw = self._node_crop(
                slices, prior_hw, mask_hw, valid_hw, is_pos, pi
            )
            # Step 2: copy-paste on fine channels (disabled for MED_LYMPH)
            cp_prob  = float(self._aug_cfg.get("copy_paste_prob", 0.0))
            is_med   = self.records[pi]["patient_id"].startswith("MED_LYMPH")
            if cp_prob > 0 and not is_med and random.random() < cp_prob:
                slices, prior_hw, mask_hw, valid_hw = self._copy_paste(
                    slices, prior_hw, mask_hw, valid_hw, pi
                )
        else:
            slices, prior_hw, mask_hw, valid_hw = self._node_crop(
                slices, prior_hw, mask_hw, valid_hw, is_pos, pi
            )

        # Step 3: append zoom-out channels (medium 2× + coarse full-VOI)
        if self._multi_scale:
            ct_voi_path = str(rec["ct_path"]).replace("ct_voi_corridor.npy", "ct_voi.npy")
            ct_voi_arr  = _load_ct_voi(ct_voi_path)
            voi_H, voi_W = ct_voi_arr.shape[1], ct_voi_arr.shape[2]
            cy_voi, cx_voi = self._corridor_centers[pi]

            # Medium: same offsets as fine, 2× FOV (512×512 crop → resize 256×256)
            for dz in self._ctx_offsets:
                zz  = max(0, min(Z - 1, z + dz))
                raw = _extract_zoom_crop(
                    ct_voi_arr[zz].astype(np.float32), cy_voi, cx_voi, 512, voi_H, voi_W
                )
                if self._per_case_norm:
                    raw = np.clip((raw - norm_mu) / (norm_sigma + 1e-6), -3.0, 3.0)
                    raw = (raw + 3.0) / 6.0
                else:
                    raw = (np.clip(raw, hu_min, hu_max) - hu_min) / (hu_max - hu_min)
                slices.append(cv2.resize(raw, (256, 256), interpolation=cv2.INTER_LINEAR))

            # Coarse: full VOI slice at current z → resize 256×256
            zz  = max(0, min(Z - 1, z))
            raw = ct_voi_arr[zz].astype(np.float32)
            if self._per_case_norm:
                raw = np.clip((raw - norm_mu) / (norm_sigma + 1e-6), -3.0, 3.0)
                raw = (raw + 3.0) / 6.0
            else:
                raw = (np.clip(raw, hu_min, hu_max) - hu_min) / (hu_max - hu_min)
            slices.append(cv2.resize(raw, (256, 256), interpolation=cv2.INTER_LINEAR))

        # Step 4: geometric + photometric augmentation (applied to ALL slices together)
        if self.training:
            slices, prior_hw, mask_hw, valid_hw = self._augment(
                slices, prior_hw, mask_hw, valid_hw
            )

        # Stack: CT channels first, prior last → (N_ch, 256, 256)
        img = np.stack(slices + [prior_hw], axis=0).astype(np.float32)
        img_t    = torch.from_numpy(img)
        mask_t   = torch.from_numpy(mask_hw[None].astype(np.float32))
        valid_t  = torch.from_numpy(valid_hw[None].astype(np.float32))
        tier_t   = torch.tensor(tier, dtype=torch.long)

        return img_t, mask_t, valid_t, tier_t

    # ------------------------------------------------------------------
    # Node-centered 256×256 crop at native resolution
    # ------------------------------------------------------------------

    def _node_crop(self, slices, prior_hw, mask_hw, valid_hw, is_positive, pi):
        """
        Extract crop_size × crop_size crop at native 0.5mm/px.
          is_positive: center on annotation centroid ± centroid_jitter
          negative:    random location within prior bounding box
        Falls back to resize if VOI is smaller than crop_size (very rare).
        """
        ctx  = self._center_idx
        H, W = slices[ctx].shape
        crop = self.crop_size   # 256
        half = crop // 2

        if is_positive and mask_hw.sum() > 0:
            ys, xs = np.where(mask_hw > 0.5)
            cy = int(ys.mean()) + random.randint(-self._centroid_jitter, self._centroid_jitter)
            cx = int(xs.mean()) + random.randint(-self._centroid_jitter, self._centroid_jitter)
        else:
            y0p, y1p, x0p, x1p = self._prior_boxes[pi]
            cy = random.randint(
                min(y0p + half, H - half),
                max(y0p + half, min(y1p - half, H - half)),
            )
            cx = random.randint(
                min(x0p + half, W - half),
                max(x0p + half, min(x1p - half, W - half)),
            )

        # Clamp so crop stays inside image
        cy = max(half, min(H - half, cy))
        cx = max(half, min(W - half, cx))

        # Fallback: resize if VOI < 256px in either dimension (rare)
        if H < crop or W < crop:
            sz     = (crop, crop)
            s_out  = [cv2.resize(s, sz, interpolation=cv2.INTER_LINEAR).copy() for s in slices]
            pr_out = cv2.resize(prior_hw, sz, interpolation=cv2.INTER_NEAREST).copy()
            mk_out = cv2.resize(mask_hw,  sz, interpolation=cv2.INTER_NEAREST).copy()
            vl_out = cv2.resize(valid_hw, sz, interpolation=cv2.INTER_NEAREST).copy()
            return s_out, pr_out, mk_out, vl_out

        y0, y1 = cy - half, cy + half
        x0, x1 = cx - half, cx + half
        return (
            [s[y0:y1, x0:x1].copy() for s in slices],
            prior_hw[y0:y1, x0:x1].copy(),
            mask_hw [y0:y1, x0:x1].copy(),
            valid_hw[y0:y1, x0:x1].copy(),
        )

    # ------------------------------------------------------------------
    # Copy-paste augmentation: paste an LN from another patient
    # ------------------------------------------------------------------

    def _copy_paste(self, slices, prior_hw, mask_hw, valid_hw, cur_pi):
        """Paste a lymph node crop from a different patient into the current 256×256 crop."""
        ctx = self._center_idx
        H, W = slices[ctx].shape   # = 256, 256
        hu_min, hu_max = self.hu_min, self.hu_max
        per_case_norm = self._per_case_norm

        for _ in range(10):
            pi_src, z_src = random.choice(self.pos_pool)
            if pi_src == cur_pi:
                continue

            rec_src = self.records[pi_src]
            ct_src, seg_src, _, _ = _load_patient(
                rec_src["ct_path"], rec_src["seg_path"],
                rec_src["prior_path"], rec_src["valid_mask_path"],
            )
            seg_z = seg_src[z_src]
            if seg_z.sum() == 0:
                continue

            ys, xs = np.where(seg_z > 0)
            pad = 6
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(seg_z.shape[0], int(ys.max()) + pad + 1)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(seg_z.shape[1], int(xs.max()) + pad + 1)
            ch, cw = y1 - y0, x1 - x0
            if ch < 4 or cw < 4 or ch >= H or cw >= W:
                continue

            Z_src = ct_src.shape[0]
            ct_crops = []
            src_pi_idx = None
            if per_case_norm:
                for idx, rec in enumerate(self.records):
                    if rec["ct_path"] == rec_src["ct_path"]:
                        src_pi_idx = idx
                        break
                if src_pi_idx is None:
                    src_pi_idx = cur_pi
                src_mu, src_sigma = self._norm_stats[src_pi_idx]
            for dz in self._ctx_offsets:
                zz = max(0, min(Z_src - 1, z_src + dz))
                sl = ct_src[zz, y0:y1, x0:x1].astype(np.float32)
                if per_case_norm:
                    sl = np.clip((sl - src_mu) / (src_sigma + 1e-6), -3.0, 3.0)
                    sl = (sl + 3.0) / 6.0
                else:
                    sl = (np.clip(sl, hu_min, hu_max) - hu_min) / (hu_max - hu_min)
                ct_crops.append(sl)
            seg_crop   = seg_z[y0:y1, x0:x1].astype(np.float32)
            paste_mask = seg_crop > 0.5

            py_arr, px_arr = np.where(prior_hw > 0.5)
            if len(py_arr) > 0:
                sel = random.randint(0, len(py_arr) - 1)
                py  = max(0, min(H - ch, int(py_arr[sel]) - ch // 2))
                px  = max(0, min(W - cw, int(px_arr[sel]) - cw // 2))
            else:
                py = random.randint(0, H - ch)
                px = random.randint(0, W - cw)

            for i, ct_c in enumerate(ct_crops):
                roi = slices[i][py:py + ch, px:px + cw]
                slices[i][py:py + ch, px:px + cw] = np.where(paste_mask, ct_c, roi)

            mask_hw[py:py + ch, px:px + cw] = np.maximum(
                mask_hw[py:py + ch, px:px + cw], seg_crop
            )
            valid_hw[py:py + ch, px:px + cw] = np.maximum(
                valid_hw[py:py + ch, px:px + cw], seg_crop
            )
            return slices, prior_hw, mask_hw, valid_hw

        return slices, prior_hw, mask_hw, valid_hw

    # ------------------------------------------------------------------
    # Augmentation: scale + center-crop + flip + blur; photometric on CT
    # ------------------------------------------------------------------

    def _augment(self, slices, prior_hw, mask_hw, valid_hw):
        """Apply spatial+photometric augmentation. Input/output: 256×256."""
        ctx = self._center_idx
        aug_input = {
            "image": slices[ctx],
            "prior": prior_hw,
            "mask":  mask_hw,
            "valid": valid_hw,
        }
        for i in range(len(slices)):
            if i != ctx:
                aug_input[f"s{i}"] = slices[i]

        out = self._spatial_tf(**aug_input)

        slices_aug = []
        for i in range(len(slices)):
            slices_aug.append(out["image"] if i == ctx else out[f"s{i}"])
        prior_aug  = out["prior"].astype(np.float32)
        mask_aug   = out["mask"].astype(np.float32)
        valid_aug  = out["valid"].astype(np.float32)

        # Photometric on CT channels only
        cfg = self._aug_cfg
        for i in range(len(slices_aug)):
            slices_aug[i] = self._photometric(slices_aug[i].astype(np.float32), cfg)

        return slices_aug, prior_aug, mask_aug, valid_aug

    @staticmethod
    def _photometric(sl: np.ndarray, cfg: dict) -> np.ndarray:
        if random.random() < float(cfg["gamma_prob"]):
            lo, hi = cfg["gamma_range"]
            sl = np.clip(sl ** random.uniform(lo, hi), 0.0, 1.0)

        if random.random() < float(cfg["intensity_shift_prob"]):
            shift = random.uniform(-float(cfg["intensity_shift_hu"]),
                                    float(cfg["intensity_shift_hu"]))
            sl = np.clip(sl + shift / float(cfg.get("_hu_range", 300)), 0.0, 1.0)

        if random.random() < float(cfg["gaussian_noise_prob"]):
            sigma = random.uniform(0.0, float(cfg["gaussian_noise_sigma_hu"]))
            sl = np.clip(sl + np.random.randn(*sl.shape).astype(np.float32)
                         * sigma / float(cfg.get("_hu_range", 300)), 0.0, 1.0)

        return sl
