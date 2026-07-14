#!/usr/bin/env bash
# Quick smoke test — runs 2 epochs of CST training to verify the full pipeline works.
# Finishes in ~5 minutes. Does NOT produce a usable checkpoint.
#
# Usage:
#   bash scripts/smoke_test.sh
#   bash scripts/smoke_test.sh --gpus 1
#   bash scripts/smoke_test.sh --output-dir results/cst --name smoke

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPUS="0"
OUTPUT_DIR="results/cst"
NAME="smoke"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)       GPUS="$2";       shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --name)       NAME="$2";       shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

OUT="${OUTPUT_DIR}/${NAME}/fold_0"
echo "=== Smoke test: CST fold_0, 2 epochs, GPU ${GPUS} ==="
echo "Output: ${OUT}"
echo ""

CUDA_VISIBLE_DEVICES="${GPUS}" python - <<EOF
import yaml, json, sys, time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import torch

from src.models.cst import CST
from src.losses.combined import CombinedLossV5
from src.training.trainer import EMA, make_loader, train_epoch, validate_fast, resolve_val_prior, warmup_cosine_lr, save_ckpt

with open("configs/training/cst.yaml") as f:
    config = yaml.safe_load(f)

config["training"]["stage1_epochs"] = 2
config["training"]["patience"] = 2
config["training"]["val_interval"] = 1
config["training"]["warmup_epochs"] = 1

splits = "data/processed/ver2_new/cv_splits_ver2/fold_0"
with open(f"{splits}/train.json") as f:
    train_all = json.load(f)
with open(f"{splits}/val.json") as f:
    val_records = json.load(f)
tier1_train = [r for r in train_all if r["tier"] == 1]
print(f"Train: {len(tier1_train)} T1 | Val: {len(val_records)} T1", flush=True)

for rec in val_records:
    rec["_ct"]    = np.load(rec["ct_path"])
    rec["_seg"]   = np.load(rec["seg_path"]).astype(np.uint8)
    rec["_prior"] = resolve_val_prior(rec, config)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)

mcfg  = config["model"]
model = CST(
    num_slices         = int(mcfg["num_slices"]),
    base_channels      = int(mcfg["base_channels"]),
    hidden_dim         = int(mcfg["hidden_dim"]),
    transformer_layers = int(mcfg["transformer_layers"]),
    num_heads          = int(mcfg["num_heads"]),
).to(device)

print("Model: CST", flush=True)

loss_fn   = CombinedLossV5()
ema       = EMA(model, decay=float(config["training"]["ema_decay"]))
scaler    = torch.amp.GradScaler("cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
loader    = make_loader(tier1_train, config, training=True, num_workers=4, batch_size=16)

out_dir = Path("${OUT}")
out_dir.mkdir(parents=True, exist_ok=True)

print(f"=== Running 2 epochs ({len(loader)} steps/epoch) ===", flush=True)
t0 = time.time()
for epoch in range(2):
    lr   = warmup_cosine_lr(optimizer, epoch, 1, 2, 1e-4, 1e-6)
    loss = train_epoch(model, loader, optimizer, loss_fn, ema, scaler, device, 1, 1.0, epoch)

    ema.apply_shadow(model)
    dice, prec, rec = validate_fast(model, val_records, config, device)
    ema.restore(model)

    elapsed = int(time.time() - t0)
    print(f"[ep {epoch+1}/2] loss={loss:.4f}  dice={dice:.4f}  prec={prec:.3f}  rec={rec:.3f}  elapsed={elapsed//60}m{elapsed%60}s", flush=True)

save_ckpt(out_dir / "smoke_best.pth", 2, 1, model, ema, optimizer, dice, config)
print(f"", flush=True)
print(f"=== Smoke test PASSED ===", flush=True)
print(f"Checkpoint: ${OUT}/smoke_best.pth", flush=True)
EOF
