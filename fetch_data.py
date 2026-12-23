"""Download and validate the public Pavia University and Indian Pines cubes."""
import argparse
from pathlib import Path
import shutil
from urllib.request import urlopen

from scipy.io import whosmat


FILES = {
    "pavia": [("PaviaU.mat", "e/ee", "paviaU", (610, 340, 103))],
    "indian": [("Indian_pines_corrected.mat", "6/67", "indian_pines_corrected", (145, 145, 200)),
               ("Indian_pines_gt.mat", "c/c4", "indian_pines_gt", (145, 145))],
 }


def valid(path, key, shape):
    try:
        return (key, shape) in {(name, dims) for name, dims, _ in whosmat(path, appendmat=False)}
    except (OSError, ValueError, IndexError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=FILES)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, location, key, shape in FILES[args.dataset]:
        destination = args.out / filename
        if valid(destination, key, shape):
            print(f"Already validated {destination}")
            continue
        sources = (f"https://www.ehu.eus/ccwintco/uploads/{location}/{filename}",
                   f"https://huggingface.co/datasets/wefab/Hyperspectral_Image_Dataset/resolve/main/{filename}")
        errors = []
        temporary = destination.with_suffix(".part")
        for url in sources:
            try:
                with urlopen(url, timeout=60) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if not valid(temporary, key, shape):
                    raise ValueError(f"expected {key} with shape {shape}")
                temporary.replace(destination)
                print(f"{destination} <- {url}")
                break
            except (OSError, ValueError) as err:
                errors.append(f"{url}: {err}")
            finally:
                temporary.unlink(missing_ok=True)
        else:
            raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    main()
