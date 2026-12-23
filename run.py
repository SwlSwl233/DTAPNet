import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F

from model import DCPAM, DTAPNet


def load_array(path, key, ndim):
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        value = np.load(path, allow_pickle=False)
    else:
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                arrays = dict(archive)
        elif suffix == ".mat" and h5py.is_hdf5(path):
            with h5py.File(path) as handle:
                arrays = {k: v[...].T for k, v in handle.items() if isinstance(v, h5py.Dataset)}
        elif suffix == ".mat":
            arrays = loadmat(path)
        else:
            raise ValueError("use .npy, .npz or .mat inputs")
        candidates = {k: v for k, v in arrays.items() if not k.startswith("__") and np.ndim(v) == ndim}
        if key is None and len(candidates) != 1:
            raise ValueError(f"specify the array key for {path}; candidates: {list(candidates)}")
        value = candidates[key] if key is not None else next(iter(candidates.values()))
    if value.ndim != ndim or not all(value.shape) or not np.isfinite(value).all():
        raise ValueError(f"{path} must contain finite, nonempty {ndim}-D data")
    return value


def normalize(cube, layout):
    cube = np.array(cube, dtype=np.float32, copy=True)
    if layout == "chw":
        cube = cube.transpose(1, 2, 0)
    low = cube.min(axis=(0, 1), keepdims=True)
    span = cube.max(axis=(0, 1), keepdims=True) - low
    cube -= low
    cube /= np.where(span > 0, span, 1)
    return cube


def corrupt(cube, noise, level, rng):
    if noise == "salt-pepper":
        mask = rng.random(cube.shape)
        return np.where(mask < level / 2, 0, np.where(mask > 1 - level / 2, 1, cube)).astype("float32")
    sigma = rng.uniform(0, level, cube.shape[-1]) if noise == "band-gaussian" else level
    return (cube + rng.standard_normal(cube.shape, dtype=np.float32) * (sigma / 255)).astype("float32")


def tensor(cube, device):
    return torch.from_numpy(np.ascontiguousarray(cube.transpose(2, 0, 1))).to(device)


def fit(model, observed, target, args, device, rng, excluded=None, corrupt_training=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    height, width = observed.shape[:2]
    side = min(args.patch, height, width)
    loss_log = []
    model.train()
    for step in range(args.steps):
        inp, truth = [], []
        for _ in range(args.batch):
            for _ in range(10000):
                top, left = rng.integers(height - side + 1), rng.integers(width - side + 1)
                if excluded is None:
                    break
                y, x, h, w = excluded
                if top + side <= y or y + h <= top or left + side <= x or x + w <= left:
                    break
            else:
                raise ValueError("no training patch could be sampled outside the holdout; reduce --patch")
            window = np.s_[top:top+side, left:left+side]
            patch = observed[window]
            if corrupt_training:
                patch = corrupt(patch, args.noise, args.level, rng)
            inp.append(tensor(patch, device))
            truth.append(tensor(target[window] if args.supervised else patch, device))
        optimizer.zero_grad(set_to_none=True)
        output = model(torch.stack(inp))
        loss = F.mse_loss(output, torch.stack(truth))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step + 1}; reduce --lr")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_log.append(float(loss.detach()))
    return loss_log


@torch.inference_mode()
def infer(model, observed, tile, overlap, device, capture_attention):
    model.eval()
    height, width = observed.shape[:2]
    spatial = next((module.spatial for module in model.modules() if isinstance(module, DCPAM)), None)
    activations = []
    handle = None

    def capture(_module, _inputs, output):
        activations[:] = [output.sigmoid()]

    def predict(patch):
        prediction = model(tensor(patch, device)[None])[0].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(prediction).all():
            raise FloatingPointError("inference produced nonfinite values")
        if handle is None:
            return prediction, None
        attention = F.interpolate(activations[0], size=patch.shape[:2], mode="bilinear", align_corners=False)
        return prediction, attention[0].permute(1, 2, 0).cpu().numpy()

    if capture_attention and spatial is not None:
        handle = spatial.register_forward_hook(capture)
    try:
        if tile <= 0 or tile >= max(height, width):
            prediction, attention = predict(observed)
            return prediction.clip(0, 1), attention
        step = tile - overlap
        if not 0 <= overlap < tile:
            raise ValueError("require 0 <= overlap < tile")
        output = np.zeros_like(observed)
        weights = np.zeros((height, width, 1), dtype=np.float32)
        heatmap = np.zeros_like(weights) if handle is not None else None

        def starts(size):
            last = max(size - tile, 0)
            return sorted(set(range(0, last + 1, step)) | {last})

        for top in starts(height):
            for left in starts(width):
                region = np.s_[top:top+tile, left:left+tile]
                prediction, attention = predict(observed[region])
                y = np.hanning(len(prediction) + 2)[1:-1]
                x = np.hanning(prediction.shape[1] + 2)[1:-1]
                weight = (y[:, None] * x[None, :])[..., None].astype("float32")
                output[region] += weight * prediction
                weights[region] += weight
                if heatmap is not None:
                    heatmap[region] += weight * attention
        return (output / weights).clip(0, 1), heatmap / weights if heatmap is not None else None
    finally:
        if handle is not None:
            handle.remove()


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


def classification(cubes, labels, seed, fraction, out_dir):
    if labels.shape != next(iter(cubes.values())).shape[:2]:
        raise ValueError("label map must match the evaluated HSI's spatial shape")
    mask = labels > 0
    y = labels[mask]
    train, test = train_test_split(np.arange(y.size), train_size=fraction, random_state=seed, stratify=y)
    output = {}
    for name, cube in cubes.items():
        data = cube[mask]
        classifier = LinearDiscriminantAnalysis().fit(data[train], y[train])
        prediction = classifier.predict(data[test])
        output[name] = {"OA": accuracy_score(y[test], prediction), "kappa": cohen_kappa_score(y[test], prediction)}
        if name in ("observed", "denoised"):
            mapped = np.zeros(labels.shape, dtype=labels.dtype)
            mapped[mask] = classifier.predict(data)
            np.save(out_dir / f"classes_{name}.npy", mapped)
            plt.imsave(out_dir / f"classes_{name}.png", mapped, cmap="tab20", vmin=0, vmax=labels.max())
    np.savez(out_dir / "lda_split.npz", train=np.flatnonzero(mask)[train], test=np.flatnonzero(mask)[test])
    return output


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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["demo", "simulated", "real"])
    p.add_argument("--input")
    p.add_argument("--key")
    p.add_argument("--layout", choices=["hwc", "chw"], default="hwc")
    p.add_argument("--crop", type=int, nargs=4, metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"))
    p.add_argument("--train-cube")
    p.add_argument("--train-key")
    p.add_argument("--scene-holdout", action="store_true")
    p.add_argument("--supervised", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--attention-map", action="store_true")
    p.add_argument("--labels")
    p.add_argument("--baseline", action="append", nargs=2, default=[], metavar=("NAME", "NPY"))
    p.add_argument("--label-key")
    p.add_argument("--lda-train", type=float, default=0.1)
    p.add_argument("--noise", choices=["gaussian", "band-gaussian", "salt-pepper"], default="gaussian")
    p.add_argument("--level", type=float, default=50)
    p.add_argument("--backbone", choices=["unet", "skip", "resnet"], default="unet")
    p.add_argument("--prior-output", choices=["direct", "residual"], default="direct")
    p.add_argument("--order", choices=["s-first", "x-first"], default="s-first")
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--attention-at", nargs="+", type=int, help="one-based gate positions from deepest to shallowest")
    for field, default in {"stages": 10, "width": 16, "rank": 3, "sweeps": 3, "steps": 500,
                           "batch": 1, "patch": 48, "tile": 96, "overlap": 16, "seed": 15,
                           "threads": 2}.items():
        p.add_argument(f"--{field}", type=int, default=default)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bands", type=int, nargs=3)
    p.add_argument("--pixel", type=int, nargs=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if min(args.batch, args.patch, args.steps, args.threads) < 1 or args.lr <= 0:
        p.error("batch, patch, steps, threads and lr must be positive")
    gate_count = {"unet": 4, "skip": 2, "resnet": 1}[args.backbone]
    if args.attention_at and not all(1 <= gate <= gate_count for gate in args.attention_at):
        p.error("attention gate index is outside the selected prior")
    if args.mode != "demo" and not args.input:
        p.error("--input is required for dataset experiments")
    if args.level < 0 or (args.noise == "salt-pepper" and args.level > 1):
        p.error("invalid noise level; salt-pepper uses a density in [0,1]")
    if args.scene_holdout and (args.mode != "simulated" or not args.crop or args.train_cube):
        p.error("--scene-holdout needs simulated mode and --crop, without --train-cube")
    if args.supervised and (args.mode == "real" or not (args.train_cube or args.scene_holdout or args.mode == "demo")):
        p.error("--supervised needs a separate clean training region")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    if args.mode == "demo":
        y, x = np.mgrid[:24, :30].astype("float32")
        mix = np.linspace(0.2, 1, 5, dtype="float32")[None, None, :]
        scene = normalize((np.sin(x[..., None] / 5) * mix + np.cos(y[..., None] / 4) / mix), "hwc")
    else:
        scene = normalize(load_array(args.input, args.key, 3), args.layout)
    cube = scene
    if args.crop:
        y, x, h, w = args.crop
        if min(y, x) < 0 or min(h, w) < 1 or y + h > scene.shape[0] or x + w > scene.shape[1]:
            p.error("crop is outside the input cube")
        cube = scene[y:y+h, x:x+w]
    clean = cube if args.mode != "real" else None
    observed = corrupt(cube, args.noise, args.level, rng) if clean is not None else cube
    training_input, training_clean, training_source = observed, clean, "test-cube self-fit"
    if args.train_cube or args.scene_holdout:
        training_clean = (normalize(load_array(args.train_cube, args.train_key, 3), args.layout)
                          if args.train_cube else scene)
        if training_clean.shape[-1] != observed.shape[-1]:
            p.error("train and test must have the same number of bands")
        training_input = training_clean
        training_source = "separate cube" if args.train_cube else "nonoverlapping patches in scene"
    config = dict(bands=observed.shape[-1], stages=args.stages, width=args.width, rank=args.rank,
                  sweeps=args.sweeps, backbone=args.backbone, attention=not args.no_attention,
                  order=args.order, attention_at=args.attention_at, prior_output=args.prior_output)
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True) if args.checkpoint else None
    if saved:
        config = saved["config"]
        if config["bands"] != observed.shape[-1]:
            p.error("checkpoint band count differs from input")
    model = DTAPNet(**config).to(device)
    args.out.mkdir(parents=True, exist_ok=True)
    if saved:
        model.load_state_dict(saved["model"])
        losses = []
        training_source = "checkpoint"
    else:
        losses = fit(model, training_input, training_clean if args.supervised else training_input,
                     args, device, rng, excluded=args.crop if args.scene_holdout else None,
                     corrupt_training=clean is not None and bool(args.train_cube or args.scene_holdout))
        torch.save({"config": config, "model": model.state_dict()}, args.out / "model.pt")
    estimate, attention = infer(model, observed, args.tile, args.overlap, device, args.attention_map)
    if attention is not None:
        np.save(args.out / "attention.npy", attention[..., 0])
        plt.imsave(args.out / "attention.png", attention[..., 0], cmap="magma", vmin=0, vmax=1)
    np.save(args.out / "denoised.npy", estimate)
    np.save(args.out / "observed.npy", observed)
    report = {"arguments": vars(args), "model": config, "training_source": training_source, "loss": losses}
    if clean is not None:
        np.save(args.out / "reference.npy", clean)
        report.update(noisy=metrics(clean, observed.clip(0, 1)), denoised=metrics(clean, estimate))
    evaluations = {"observed": observed, "denoised": estimate}
    for name, path in args.baseline:
        if name in evaluations:
            p.error(f"duplicate or reserved baseline name: {name}")
        other = load_array(path, None, 3)
        if other.shape != estimate.shape or other.min() < 0 or other.max() > 1:
            p.error(f"{name} must match the normalized HWC evaluation cube")
        evaluations[name] = other
    if clean is not None and args.baseline:
        report["baselines"] = {name: metrics(clean, evaluations[name]) for name, _ in args.baseline}
    if args.labels:
        labels = load_array(args.labels, args.label_key, 2)
        if args.crop and labels.shape == scene.shape[:2]:
            labels = labels[y:y+h, x:x+w]
        report["classification"] = classification(evaluations, labels, args.seed, args.lda_train, args.out)
    if clean is not None:
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
        for axis, metric in zip(axes, ("PSNR", "SSIM")):
            for name in ("noisy", "denoised"):
                scores = report[name][f"{metric}_by_band"]
                if scores is not None:
                    axis.plot(np.arange(1, len(scores) + 1), scores, label=name)
            axis.set_ylabel(metric)
        axes[0].legend()
        axes[-1].set_xlabel("Band")
        fig.tight_layout()
        fig.savefig(args.out / "band_metrics.png", dpi=150)
        plt.close(fig)
    bands = np.asarray(args.bands) - 1 if args.bands else np.linspace(0, observed.shape[-1]-1, 3, dtype=int)
    if np.any(bands < 0) or np.any(bands >= observed.shape[-1]):
        p.error("--bands uses one-based in-range band indices")
    if args.pixel and not all(0 <= i < size for i, size in zip(args.pixel, observed.shape)):
        p.error("--pixel uses zero-based in-range coordinates")
    display(args.out, observed, estimate, clean, bands, args.pixel)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False), encoding="utf-8")
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
