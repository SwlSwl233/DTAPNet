"""Evaluate a trained DTAPNet on the Pavia University holdout only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity
import torch

from models.dtapnet import DTAPNet
from pack_data import noise_cube, read_pack, validate_crop


@torch.inference_mode()
def predict(model, observed, tile, overlap, device):
    height, width = observed.shape[:2]

    def evaluate(patch):
        value = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)))[None].to(device)
        restored = model(value)[0].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(restored).all():
            raise FloatingPointError("nonfinite inference output")
        return restored

    if tile == 0 or tile >= max(height, width):
        return evaluate(observed).clip(0, 1)
    step = tile - overlap

    def positions(length):
        end = max(length - tile, 0)
        return sorted(set(range(0, end + 1, step)) | {end})

    restored = np.zeros_like(observed)
    total_weight = np.zeros((height, width, 1), dtype=np.float32)
    for y in positions(height):
        for x in positions(width):
            region = np.s_[y:y + tile, x:x + tile]
            patch = evaluate(observed[region])
            a = np.hanning(patch.shape[0] + 2)[1:-1]
            b = np.hanning(patch.shape[1] + 2)[1:-1]
            weight = (a[:, None] * b[None, :]).astype(np.float32)[..., None]
            restored[region] += patch * weight
            total_weight[region] += weight
    return (restored / total_weight).clip(0, 1)


def metrics(reference, estimate):
    reference, estimate = reference.astype("float64"), estimate.astype("float64")
    mse = np.mean((reference - estimate) ** 2, axis=(0, 1))
    psnr = -10 * np.log10(np.maximum(mse, np.finfo(float).tiny))
    window = min(7, *reference.shape[:2])
    window -= 1 - window % 2
    ssim = ([structural_similarity(reference[:, :, i], estimate[:, :, i], data_range=1, win_size=window)
             for i in range(reference.shape[2])] if window >= 3 else None)
    dot = np.sum(reference * estimate, -1)
    norm_a, norm_b = np.linalg.norm(reference, axis=-1), np.linalg.norm(estimate, axis=-1)
    cosine = np.divide(dot, norm_a * norm_b, out=np.zeros_like(dot), where=(norm_a * norm_b) > 0)
    cosine[(norm_a == 0) & (norm_b == 0)] = 1
    means = reference.mean(axis=(0, 1))
    valid = means != 0
    return {"PSNR": float(psnr.mean()), "SSIM": float(np.mean(ssim)) if ssim is not None else None,
            "SAM_radians": float(np.arccos(np.clip(cosine, -1, 1)).mean()),
            "ERGAS": float(100 * np.sqrt(np.mean(mse[valid] / means[valid] ** 2))) if valid.any() else None,
            "PSNR_by_band": psnr.tolist(), "SSIM_by_band": ssim}


def display(out_dir, observed, estimate, clean, bands, pixel):
    cubes = [("Observed", observed), ("DTAPNet", estimate)]
    if clean is not None:
        cubes.insert(0, ("Reference", clean))
    fig, axes = plt.subplots(1, len(cubes), figsize=(4 * len(cubes), 4))
    for axis, (name, cube) in zip(axes, cubes):
        axis.imshow(cube[:, :, bands].clip(0, 1))
        axis.set_title(name)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "rgb.png", dpi=150)
    plt.close(fig)
    if pixel is not None:
        y, x = pixel
        fig, axis = plt.subplots()
        for name, cube in cubes:
            axis.plot(np.arange(1, cube.shape[-1] + 1), cube[y, x], label=name)
        axis.set(xlabel="Band", ylabel="Normalized intensity")
        axis.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "spectrum.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="packed Pavia University data")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--crop", nargs=4, type=int, metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"))
    parser.add_argument("--noise", choices=["gaussian", "band-gaussian", "salt-pepper"], default="band-gaussian")
    parser.add_argument("--level", type=float, default=25)
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--tile", type=int, default=96)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.tile < 0 or (args.tile and not 0 <= args.overlap < args.tile) or args.threads < 1:
        parser.error("require positive threads and either tile=0 or 0 <= overlap < tile")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    scene, holdout = read_pack(args.data)
    if scene.shape != (610, 340, 103):
        parser.error("expected the Pavia University cube with shape 610 x 340 x 103")
    crop = validate_crop(args.crop or holdout or (0, 0, 300, 300), scene.shape)
    if holdout is not None and crop != holdout:
        parser.error("--crop must match the saved holdout")
    y, x, h, w = crop
    reference = scene[y:y + h, x:x + w]
    noisy = noise_cube(reference, args.noise, args.level, np.random.default_rng(args.seed))
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = saved["config"]
    if config["bands"] != scene.shape[-1]:
        parser.error("checkpoint must have 103 input and output bands")
    if saved.get("holdout") is not None and tuple(saved["holdout"]) != crop:
        parser.error("test crop and training checkpoint holdout differ")
    model = DTAPNet(**config).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    estimate = predict(model, noisy, args.tile, args.overlap, device)
    args.out.mkdir(parents=True, exist_ok=True)
    noisy_clipped = noisy.clip(0, 1)
    report = {"dataset": "Pavia University", "crop": crop, "model": config,
              "noise": args.noise, "level": args.level, "seed": args.seed,
              "tile": args.tile, "overlap": args.overlap, "checkpoint": str(args.checkpoint),
              "observed": metrics(reference, noisy_clipped), "denoised": metrics(reference, estimate)}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    np.savez(args.out / "cubes.npz", reference=reference, observed=noisy, denoised=estimate)
    display(args.out, noisy_clipped, estimate, reference, [56, 26, 16],
            (174, 144) if h > 174 and w > 144 else None)
    print(f"Pavia University PSNR: {report['observed']['PSNR']:.4f} -> {report['denoised']['PSNR']:.4f} dB")


if __name__ == "__main__":
    main()
