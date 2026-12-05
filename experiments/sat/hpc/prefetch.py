#!/usr/bin/env python
"""Download what the runs of a task read offline: the pinned dataset, prepared the way the runs read it, and the
pinned model snapshot. Compute nodes have no internet access (and the job sets HF_HUB_OFFLINE=1), so this runs on a
login node before the first session that needs the task. Downloading is light work; nothing is trained.

    python experiments/sat/hpc/prefetch.py --cache-dir <cache> [--tasks t1,t2]
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

PATTERNS = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--tasks", default="t1,t2", type=lambda text: [part for part in text.split(",") if part])
    args = parser.parse_args(argv)
    from huggingface_hub import snapshot_download

    from ho_fl.config import SPECS
    from ho_fl.sat.config import SOURCES
    from ho_fl.sat.datasets import load_eurosat, load_humaid

    cache = args.cache_dir.resolve()
    for task in args.tasks:
        if task == "t1":
            identifier, revision = SPECS["qwen"][:2]
            path = snapshot_download(identifier, revision=revision, cache_dir=str(cache), allow_patterns=PATTERNS)
            data = load_humaid(cache)
        elif task == "t2":
            identifier, revision = SOURCES["vit"]
            path = snapshot_download(identifier, revision=revision, cache_dir=str(cache), allow_patterns=PATTERNS)
            data = load_eurosat(cache)
        elif task == "t3":
            # Only the parquet files: decoding 31,500 images is CPU work, done by the first RESISC45 run of a job.
            from huggingface_hub import hf_hub_download
            identifier, revision = SOURCES["resisc45"]
            for split in ("train", "validation", "test"):
                path = hf_hub_download(identifier, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=revision, cache_dir=str(cache))
                print(f"t3: {split} parquet at {path}", flush=True)
            continue
        else:
            raise SystemExit(f"unknown task {task}")
        sizes = {split: len(data[split]["labels"]) for split in ("train", "validation", "test")}
        print(f"{task}: model {identifier} at {revision[:12]} in {path}; data {data['meta']['sha256'][:12]} {sizes}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
