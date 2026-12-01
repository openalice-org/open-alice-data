#!/usr/bin/env python3
"""All works of the researchers in the people file, by their CURRENT OpenAlex author ids, from the SweMetrics mirror.

Why: OpenAlex merges and re-attributes author profiles over time, so the author ids stored in our corpus can be older
than the profile that now owns a researcher's works (measured on R. Abreu: 352 works on the profile, about a third
visible through the ids in our corpus). Looking the works up by the current ids recovers them.

How: scan `openalex.main.works_authorships` in work_id slices (a range filter lets the server prune row groups, a
single unsliced scan hits the server's deadline) keeping the rows whose author_id is one of the researchers' ids
(corpus/data/author_facts.jsonl: the primary id plus every id fused into the person). Resumable: finished slices are
recorded in corpus/data/author_works_raw.done.json; a slice that fails is split in two, up to three times.

Output: corpus/data/author_works_raw.jsonl, one line per authorship {work_id, author_id, seq}.

    python swe_author_works.py [--slice 100000000] [--fresh]
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from swemetrics import SweMetricsError, query  # noqa: E402

DATA = HERE.parent / "corpus" / "data"
FACTS = DATA / "author_facts.jsonl"
RAW = DATA / "author_works_raw.jsonl"
DONE = DATA / "author_works_raw.done.json"
MAX_WORK_ID = 7_300_000_000


def author_ids() -> list[int]:
    ids = set()
    for line in open(FACTS, encoding="utf-8"):
        for a in json.loads(line)["ids"]:
            ids.add(int(a.rsplit("/A", 1)[1]))
    return sorted(ids)


def run_slice(lo: int, hi: int, lst: str, depth: int = 0) -> list[dict]:
    sql = (f"select work_id, author_id, seq from openalex.main.works_authorships "
           f"where work_id >= {lo} and work_id < {hi} and author_id in (select unnest({lst}))")
    try:
        return query(sql, timeout=290, retries=1)
    except SweMetricsError as e:
        if depth >= 3 or hi - lo < 2:
            raise
        print(f"    slice {lo}-{hi} failed ({str(e)[:60]}), splitting", flush=True)
        mid = (lo + hi) // 2
        return run_slice(lo, mid, lst, depth + 1) + run_slice(mid, hi, lst, depth + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", type=int, default=100_000_000)
    ap.add_argument("--fresh", action="store_true", help="ignore the done-file and start over")
    args = ap.parse_args()

    ids = author_ids()
    lst = "[" + ",".join(str(i) for i in ids) + "]"
    done = set() if args.fresh or not DONE.exists() else set(json.loads(DONE.read_text()))
    if args.fresh and RAW.exists():
        RAW.unlink()
    slices = [(lo, min(lo + args.slice, MAX_WORK_ID)) for lo in range(0, MAX_WORK_ID, args.slice)]
    print(f"{len(ids)} author ids, {len(slices)} slices ({len(done)} already done)", flush=True)
    t_all, total = time.time(), 0
    for n, (lo, hi) in enumerate(slices, 1):
        key = f"{lo}-{hi}"
        if key in done:
            continue
        t = time.time()
        rows = run_slice(lo, hi, lst)
        with open(RAW, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        done.add(key)
        DONE.write_text(json.dumps(sorted(done)), encoding="utf-8")
        total += len(rows)
        print(f"[{n}/{len(slices)}] work_id {lo:>10}-{hi:<10} {len(rows):>7} rows  {time.time() - t:5.1f}s  "
              f"(this run: {total} rows, {time.time() - t_all:.0f}s)", flush=True)
    print(f"done: {len(done)}/{len(slices)} slices", flush=True)


if __name__ == "__main__":
    main()
