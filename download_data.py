"""Download LongBench evaluation data to lb_data_raw/data/.

Usage:
    python download_data.py
"""

import json
from pathlib import Path

TASKS = [
    "2wikimqa", "dureader", "gov_report", "hotpotqa", "lcc",
    "multifieldqa_en", "multifieldqa_zh", "multi_news", "musique",
    "narrativeqa", "passage_count", "passage_retrieval_en",
    "passage_retrieval_zh", "qasper", "repobench-p", "samsum",
    "trec", "triviaqa",
]


def main():
    from datasets import load_dataset

    out_dir = Path("lb_data_raw/data")
    out_dir.mkdir(parents=True, exist_ok=True)

    for task in TASKS:
        out_path = out_dir / f"{task}.jsonl"
        if out_path.exists():
            print(f"  {task}: already exists, skipping")
            continue
        print(f"  Downloading {task} ...", flush=True)
        ds = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
        with open(out_path, "w") as f:
            for item in ds:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"    -> {len(ds)} examples saved to {out_path}")


if __name__ == "__main__":
    main()
