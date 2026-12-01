#!/usr/bin/env python3
"""Text net over the works of the researchers whose works count does not match OpenAlex (server-side).

The same 24 paper-level quantum term patterns as the SweMetrics text net (swepool_build.py), but anchored on the
researchers instead of on Nordic/Baltic countries: a work is a candidate when one of the researchers' CURRENT
OpenAlex author ids is on it AND its title, abstract or a keyword matches a pattern. The ids are the ones in
corpus/data/author_mismatch.json (people whose stored total differs from OpenAlex's works_count by more than 10 %,
or whose profile was merged away), taken from author_facts.jsonl so that ids fused into a person are included.

Slices of 10M work ids (the server prunes row groups by range; 100M slices were erratic). Resumable through
corpus/data/author_textnet_raw.done.json; a failing slice is split in two, up to three times.

Output: corpus/data/author_textnet_raw.jsonl, one candidate work per line (same columns as the text net).

    python swe_author_textnet.py [--slice 10000000] [--fresh]
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from swemetrics import SweMetricsError, query  # noqa: E402
from swepool_build import YEAR_MAX, YEAR_MIN, quantum_regex  # noqa: E402

DATA = HERE.parent / "corpus" / "data"
FACTS, MISMATCH = DATA / "author_facts.jsonl", DATA / "author_mismatch.json"
RAW, DONE = DATA / "author_textnet_raw.jsonl", DATA / "author_textnet_raw.done.json"
MAX_WORK_ID = 7_300_000_000


def author_ids() -> list[int]:
    mis = {m["id"] for m in json.loads(MISMATCH.read_text(encoding="utf-8"))["people"]}
    ids = set()
    for line in open(FACTS, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in mis:
            ids.update(int(a.rsplit("/A", 1)[1]) for a in r["ids"])
    return sorted(ids)


def sql(lo: int, hi: int, rx: str, lst: str) -> str:
    rng = lambda col: f"{col} >= {lo} and {col} < {hi}"  # noqa: E731
    return f"""
with mine as (
  select distinct work_id from openalex.main.works_authorships where {rng('work_id')} and author_id in (select unnest({lst}))
),
base as (
  select w.work_id, w.title, w.publication_year, w.type, w.language, w.is_retracted, w.cited_by_count,
         w.primary_topic_display_name as topic, w.primary_topic_field_display_name as field,
         w.primary_topic_domain_display_name as domain, ab.abstract,
         regexp_matches(coalesce(w.title, ''), '{rx}', 'i') as in_title,
         regexp_matches(coalesce(ab.abstract, ''), '{rx}', 'i') as in_abstract,
         exists (select 1 from openalex.main.works_keywords k where {rng('k.work_id')} and k.work_id = w.work_id
                 and regexp_matches(coalesce(k.display_name, ''), '{rx}', 'i')) as in_keywords
  from mine
  join openalex.main.works w on w.work_id = mine.work_id and {rng('w.work_id')}
  left join openalex.main.works_abstracts ab on ab.work_id = w.work_id and {rng('ab.work_id')}
  where w.publication_year between {YEAR_MIN} and {YEAR_MAX} and not coalesce(w.is_paratext, false)
)
select * from base where in_title or in_abstract or in_keywords
"""


def run_slice(lo: int, hi: int, rx: str, lst: str, depth: int = 0) -> list[dict]:
    try:
        return query(sql(lo, hi, rx, lst), timeout=290, retries=1)
    except SweMetricsError as e:
        if depth >= 3 or hi - lo < 2:
            raise
        print(f"    slice {lo}-{hi} failed ({str(e)[:60]}), splitting", flush=True)
        mid = (lo + hi) // 2
        return run_slice(lo, mid, rx, lst, depth + 1) + run_slice(mid, hi, rx, lst, depth + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", type=int, default=10_000_000)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    ids = author_ids()
    lst = "[" + ",".join(str(i) for i in ids) + "]"
    rx = quantum_regex()
    if args.fresh and RAW.exists():
        RAW.unlink()
    done = set() if args.fresh or not DONE.exists() else set(json.loads(DONE.read_text()))
    slices = [(lo, min(lo + args.slice, MAX_WORK_ID)) for lo in range(0, MAX_WORK_ID, args.slice)]
    print(f"{len(ids)} author ids, {len(slices)} slices ({len(done)} already done)", flush=True)
    t_all, total = time.time(), 0
    for n, (lo, hi) in enumerate(slices, 1):
        key = f"{lo}-{hi}"
        if key in done:
            continue
        t = time.time()
        rows = run_slice(lo, hi, rx, lst)
        with open(RAW, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done.add(key)
        DONE.write_text(json.dumps(sorted(done)), encoding="utf-8")
        total += len(rows)
        print(f"[{n}/{len(slices)}] work_id {lo:>10}-{hi:<10} {len(rows):>6} hits  {time.time() - t:5.1f}s  "
              f"(this run: {total} hits, {time.time() - t_all:.0f}s)", flush=True)
    print(f"done: {len(done)}/{len(slices)} slices, {total} hits", flush=True)


if __name__ == "__main__":
    main()
