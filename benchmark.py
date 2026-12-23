"""Batch runner for the DTAPNet paper's simulated, ablation and real scenes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


CASES = [(f"gaussian_{n}", "gaussian", n) for n in (25, 50, 75, 100)]
CASES += [("rand25", "band-gaussian", 25), ("rand50", "band-gaussian", 50),
          ("salt_pepper", "salt-pepper", 0.1)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=["ohs3d", "pavia", "ohs3c", "rank", "prior", "ohs2d", "indian"])
    p.add_argument("--input", required=True)
    p.add_argument("--key")
    p.add_argument("--crop", nargs=4, type=int)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--labels")
    p.add_argument("--label-key")
    p.add_argument("--out", type=Path, required=True)
    cli = sys.argv[1:]
    if "--" in cli:
        separator = cli.index("--")
        args, forwarded = p.parse_args(cli[:separator]), cli[separator + 1:]
    else:
        args, forwarded = p.parse_args(cli), []
    real = args.experiment in ("ohs2d", "indian")
    if args.experiment == "pavia" and args.crop is None:
        args.crop = [0, 0, 300, 300]
    if args.experiment in ("ohs3d", "rank", "prior") and args.crop is None:
        p.error("give the 500x500 holdout as --crop TOP LEFT HEIGHT WIDTH")
    if args.experiment == "rank":
        trials = [(f"rank_{n}", "gaussian", 50, ["--rank", str(n), "--attention-at", "2"]) for n in range(1, 8)]
    elif args.experiment == "prior":
        configurations = [(name, ["--backbone", name]) for name in ("unet", "skip", "resnet")]
        configurations.append(("unet_no_attention", ["--backbone", "unet", "--no-attention"]))
        trials = [(f"{name}_{level}", "gaussian", level, options)
                  for name, options in configurations for level in (50, 100)]
    elif real:
        trials = [("real", "gaussian", 0, [])]
    else:
        trials = [(name, noise, level, []) for name, noise, level in CASES]
    band_sets = {"ohs3d": (26, 16, 6), "pavia": (57, 27, 17), "ohs3c": (16, 10, 3),
                 "ohs2d": (14, 7, 2), "indian": (2, 2, 2)}
    pixels = {"ohs3d": (74, 474), "pavia": (174, 144), "ohs3c": (284, 234)}
    runner = Path(__file__).with_name("run.py")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, noise, level, specific in trials:
        destination = args.out / name
        command = [sys.executable, str(runner), "real" if real else "simulated",
                   "--input", args.input, "--out", str(destination), "--noise", noise, "--level", str(level)]
        for flag, value in (("--key", args.key), ("--labels", args.labels), ("--label-key", args.label_key)):
            if value:
                command.extend((flag, value))
        if args.crop:
            command.extend(("--crop", *map(str, args.crop)))
        if args.experiment in band_sets:
            command.extend(("--bands", *map(str, band_sets[args.experiment])))
        if args.experiment in pixels:
            command.extend(("--pixel", *map(str, pixels[args.experiment])))
        if args.checkpoint_dir:
            command.extend(("--checkpoint", str(args.checkpoint_dir / name / "model.pt")))
        elif args.experiment in ("ohs3d", "pavia", "rank", "prior"):
            command.append("--scene-holdout")
        subprocess.run(command + specific + forwarded, check=True)
        report = json.loads((destination / "report.json").read_text(encoding="utf-8"))
        methods = {"observed": report.get("noisy", {}), "DTAPNet": report.get("denoised", {}),
                   **report.get("baselines", {})}
        classifications = report.get("classification", {})
        for method, values in methods.items():
            scores = classifications.get("denoised" if method == "DTAPNet" else method, {})
            rows.append({"case": name, "method": method,
                         **{k: values.get(k) for k in ("PSNR", "SSIM", "SAM_radians", "ERGAS")},
                         **{k: scores.get(k) for k in ("OA", "kappa")}})
        for method, scores in classifications.items():
            if method not in ("observed", "denoised") and method not in methods:
                rows.append({"case": name, "method": method, **scores})
        with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["case", "method", "PSNR", "SSIM", "SAM_radians", "ERGAS", "OA", "kappa"])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
