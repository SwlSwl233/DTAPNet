"""Train one DTAPNet backbone on patches sampled outside the packed holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.dtapnet import DTAPNet
from pack_data import noise_cube, read_pack


def patch_positions(shape, size, holdout):
    if size > min(shape[:2]):
        raise ValueError("patch is larger than the training cube")
    stride = max(1, size // 2)
    bottom, right = shape[0] - size, shape[1] - size
    rows = sorted(set(range(0, bottom + 1, stride)) | {bottom})
    cols = sorted(set(range(0, right + 1, stride)) | {right})
    if holdout is None:
        return [(y, x) for y in rows for x in cols]
    y0, x0, h, w = holdout
    # Include patches that abut a holdout edge even when the grid misses it.
    rows = sorted(set(rows) | {y for y in (y0 - size, y0 + h) if 0 <= y <= bottom})
    cols = sorted(set(cols) | {x for x in (x0 - size, x0 + w) if 0 <= x <= right})
    return [(y, x) for y in rows for x in cols
            if y + size <= y0 or y >= y0 + h or x + size <= x0 or x >= x0 + w]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=["unet", "resnet", "skip"], default="unet")
    parser.add_argument("--noise", choices=["gaussian", "band-gaussian", "salt-pepper"], default="band-gaussian")
    parser.add_argument("--level", type=float, default=25)
    parser.add_argument("--target", choices=["observed", "clean"], default="observed")
    parser.add_argument("--order", choices=["s-first", "x-first"], default="s-first")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=0.01)
    for name, value in {"stages": 10, "width": 16, "rank": 3, "sweeps": 3,
                        "steps": 500, "patch": 48, "batch": 1, "seed": 15, "threads": 2}.items():
        parser.add_argument(f"--{name}", type=int, default=value)
    args = parser.parse_args()
    if min(args.steps, args.patch, args.batch, args.threads) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("steps, patch, batch, threads, and learning rate must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    clean, holdout = read_pack(args.data)
    positions = patch_positions(clean.shape, args.patch, holdout)
    if not positions:
        parser.error("no training patches fit outside the holdout; reduce --patch")
    config = dict(bands=clean.shape[-1], stages=args.stages, width=args.width, rank=args.rank,
                  sweeps=args.sweeps, backbone=args.backbone, order=args.order)
    model = DTAPNet(**config).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        patches = np.stack([clean[y:y + args.patch, x:x + args.patch]
                            for y, x in (positions[i] for i in rng.integers(len(positions), size=args.batch))])
        noisy = np.stack([noise_cube(patch, args.noise, args.level, rng) for patch in patches])
        measured = torch.from_numpy(noisy).permute(0, 3, 1, 2).to(device)
        target = (torch.from_numpy(patches).permute(0, 3, 1, 2).to(device)
                  if args.target == "clean" else measured)
        optim.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(measured), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        losses.append(loss.item())
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}: MSE={losses[-1]:.6g}", flush=True)
    log = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               model=config, training_shape=list(clean.shape), holdout=holdout, loss=losses)
    torch.save({"config": config, "model": model.state_dict(), "holdout": holdout}, args.out / "model.pt")
    (args.out / "training.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
