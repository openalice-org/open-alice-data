#!/usr/bin/env python3
"""Field-weighted citation impact (FWCI) of every work in the corpus, from the SweMetrics mirror of OpenAlex.

The corpus records were fetched without `fwci` (91 of 97,503 have it), so the per-person paper shards could not
offer it. The mirror's `works` table has it for every work; this reads it for the works of corpus/people files:
slices of 10M work ids (a range filter lets the server prune row groups; wide ranges are erratic), asking only
for the ids that fall in each slice. Resumable (corpus/data/work_fwci.done.json), incremental across runs.

Output: corpus/data/work_fwci.jsonl, one line per work: {"work_id": 123, "fwci": 1.37 | null, "cited_by_count": 31}

    python swe_work_fwci.py [--works pipeline/data/all_people_works.jsonl] [--fresh]
"""

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from swemetrics import chunks, query  # noqa: E402

DATA = HERE.parent / "corpus" / "data"
OUT, DONE = DATA / "work_fwci.jsonl", DATA / "work_fwci.done.json"
SLICE = 10_000_000
ID_RE = re.compile(r'"id": ?"https://openalex.org/W(\d+)"')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--works", type=Path, default=HERE / "data" / "all_people_works.jsonl")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    ids = set()
    with open(args.works, encoding="utf-8") as f:
        for line in f:
            m = ID_RE.search(line)
            if m:
                ids.add(int(m.group(1)))
    by_slice = collections.defaultdict(list)
    for i in sorted(ids):
        by_slice[i // SLICE].append(i)
    if args.fresh and OUT.exists():
        OUT.unlink()
    done = set() if args.fresh or not DONE.exists() else set(json.loads(DONE.read_text()))
    todo = [s for s in sorted(by_slice) if s not in done]
    print(f"{len(ids)} works in {len(by_slice)} slices ({len(done)} done, {len(todo)} to do)", flush=True)
    t0, n_rows = time.time(), 0
    for k, s in enumerate(todo, 1):
        lo, hi = s * SLICE, (s + 1) * SLICE
        rows = []
        for part in chunks(by_slice[s], 5000):
            lst = "[" + ",".join(map(str, part)) + "]"
            rows += query(f"select work_id, fwci, cited_by_count from openalex.main.works where work_id >= {lo} and work_id < {hi} "
                          f"and work_id in (select unnest({lst}))", timeout=290, retries=2)
        with open(OUT, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"work_id": r["work_id"], "fwci": r["fwci"], "cited_by_count": r["cited_by_count"]}) + "\n")
        done.add(s)
        DONE.write_text(json.dumps(sorted(done)), encoding="utf-8")
        n_rows += len(rows)
        if k % 20 == 0 or k == len(todo):
            print(f"[{k}/{len(todo)}] {n_rows} rows, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n_rows} rows in {OUT}", flush=True)


if __name__ == "__main__":
    main()
