"""同一シーンで各 seed につき CLI を 1 回起動し，CLTC + Uniform を基準に比較する．"""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLERS = ("cosine", "cltc_uniform", "atc5_t0_safe")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    # 同じ計測の GPU 時間を領域間・画像間で合算しない．
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        integrator = "nee_mis" if row["method"].startswith("nee_mis_") else "pt"
        sampler = row["method"][len(integrator) + 1:]
        ms = float(row["gpu_ms"])
        v = float(row["mean_sample_variance"])
        cost = v * ms / int(row["spp"])
        groups[integrator, row["image"], row["region"]][sampler].append(
            (float(row["mean_channel"]), v, ms, cost))

    # seed ごとに V * T / spp を計算してから平均し，手法間で平均の比をとる．
    result = []
    for (integrator, image, region), samples in sorted(groups.items()):
        means = {s: tuple(map(fmean, zip(*samples[s]))) for s in SAMPLERS}
        ref = means["cltc_uniform"]
        for sampler in SAMPLERS:
            mean, v, ms, cost = means[sampler]
            ratios = [x / y if y else None for x, y in zip((v, ms, cost), ref[1:])]
            result.append(dict(integrator=integrator, image=image, region=region,
                               sampler=sampler, seeds=len(samples[sampler]), mean_channel=mean,
                               variance=v, gpu_ms=ms, variance_ms_per_spp=cost,
                               variance_ratio=ratios[0], time_ratio=ratios[1], cost_ratio=ratios[2]))
            values = " ".join(f"{v:8.4f}" if v is not None else "      --" for v in ratios)
            print(f"{integrator:7} {image:8} {region:4} {sampler:12} {ms:9.3f} {values}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "configs/antinoos_compare.json")
    parser.add_argument("--exe", type=Path,
                        default=ROOT / "build/bin/Release/eon_path_tracer_cli/eon_path_tracer_cli.exe")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    if not args.exe.is_file():
        parser.error(f"Missing executable: {args.exe}")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**64 for s in args.seeds):
        parser.error("Seeds must be distinct unsigned 64-bit integers")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    renderer = config["renderer"]
    if renderer.get("spp", 50) < 2 and "target_gpu_ms" not in renderer:
        parser.error("Variance requires at least 2 spp")
    for model in config["scene"]["models"]:
        model["path"] = (args.config.parent / model["path"]).resolve().as_posix()
    config["output"]["path"] = "image.exr"
    run = ROOT / "output/eon_pt/benchmark" / f"{args.config.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    print(run, flush=True)
    rows = []
    for seed in args.seeds:
        directory = run / f"seed{seed}"
        directory.mkdir(parents=True)
        renderer.update(seed=seed, sampler="all")
        path = directory / "config.json"
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        subprocess.run([args.exe.resolve(), "--config", path], check=True)
        stats, = directory.glob("*_stats.csv")
        with stats.open(newline="", encoding="utf-8-sig") as file:
            rows.extend(csv.DictReader(file))
    write_csv(run / "raw.csv", rows)
    print("\nRatios vs CLTC + Uniform (V, T, V*T/spp)")
    print("method  image    area sampler         gpu_ms        V        T     cost")
    write_csv(run / "summary.csv", summarize(rows))


if __name__ == "__main__":
    main()
