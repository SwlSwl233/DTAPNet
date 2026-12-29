import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat, whosmat


def read_cube(path, key=None, layout="hwc"):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        cube = np.load(path, allow_pickle=False)
    elif suffix in (".npz", ".mat"):
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                keys = [name for name in archive.files if archive[name].ndim == 3] if key is None else [key]
                cube = archive[select_key(keys)]
        elif h5py.is_hdf5(path):
            with h5py.File(path) as archive:
                keys = [name for name, item in archive.items() if isinstance(item, h5py.Dataset)
                        and item.ndim == 3] if key is None else [key]
                cube = archive[select_key(keys)][...].T
        else:
            keys = [name for name, shape, _ in whosmat(path) if len(shape) == 3] if key is None else [key]
            name = select_key(keys)
            cube = loadmat(path, variable_names=[name])[name]
    else:
        raise ValueError("input must be .mat, .npy, or .npz")
    if cube.ndim != 3 or not all(cube.shape) or np.iscomplexobj(cube):
        raise ValueError("expected a nonempty real 3D cube")
    if layout == "chw":
        cube = cube.transpose(1, 2, 0)
    cube = np.array(cube, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(cube).all():
        raise ValueError("cube contains nonfinite values")
    minimum = cube.min(axis=(0, 1), keepdims=True)
    span = cube.max(axis=(0, 1), keepdims=True) - minimum
    cube -= minimum
    cube /= np.where(span > 0, span, 1)
    return cube


def select_key(keys):
    if len(keys) != 1:
        raise ValueError(f"specify --key; candidates: {keys}")
    return keys[0]


def validate_crop(crop, shape):
    y, x, h, w = map(int, crop)
    if min(y, x) < 0 or min(h, w) < 1 or y + h > shape[0] or x + w > shape[1]:
        raise ValueError("holdout is outside the cube")
    return y, x, h, w


def noise_cube(clean, kind, level, rng):
    if not np.isfinite(level) or level < 0 or (kind == "salt-pepper" and level > 1):
        raise ValueError("invalid noise level")
    if kind == "salt-pepper":
        draw = rng.random(clean.shape, dtype=np.float32)
        return np.where(draw < level / 2, 0, np.where(draw > 1 - level / 2, 1, clean))
    std = rng.uniform(0, level, clean.shape[-1]).astype(np.float32) if kind == "band-gaussian" else level
    return clean + rng.standard_normal(clean.shape, dtype=np.float32) * (std / 255)


def read_pack(path):
    with np.load(path, allow_pickle=False) as archive:
        clean = archive["cube"]
        stored = archive["holdout"]
    return clean, validate_crop(stored, clean.shape) if stored.size else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--key")
    parser.add_argument("--layout", choices=["hwc", "chw"], default="hwc")
    parser.add_argument("--holdout", nargs=4, type=int, metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz":
        parser.error("--out must end in .npz")
    cube = read_cube(args.input, args.key, args.layout)
    holdout = validate_crop(args.holdout, cube.shape) if args.holdout else ()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, cube=cube, holdout=np.asarray(holdout, dtype=np.int64))
    print(f"Packed {cube.shape} to {args.out}; holdout={holdout or None}")


if __name__ == "__main__":
    main()
