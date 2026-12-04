#!/usr/bin/env python3
"""Researcher-level facts from the SweMetrics OpenAlex mirror, for every person in people_viz.json.

For each person (their id and every id fused into them, `merged_from`) this takes from the mirror's current
snapshot: the real OpenAlex works count, citations, h-index and i10, the last known institutions, and the
affiliation history (institution, country, years). OpenAlex merges and re-attributes author profiles over time,
so the ids in our corpus can be older than the profile that now owns the works; the facts are looked up by the
ids the people file carries and summed per person, with the primary profile kept separately.

Output: corpus/data/author_facts.jsonl, one line per person:
    {id, ids: [..], works_count, cited_by_count, h_index, i10_index, updated_date, snapshot_date,
     last_known_institutions: [{id, name, country, type}], affiliations: [{id, name, country, type, first, last}]}
`works_count` is the primary profile's count (profiles merged into it no longer exist in the mirror, or are
reported separately in `works_count_by_id`).

    python swe_author_facts.py [--people PATH] [--out PATH] [--limit N]
"""

import argparse
import collections
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from swemetrics import chunks, query  # noqa: E402

DEFAULT_PEOPLE = HERE.parent / "build" / "data" / "people_viz.json"
DEFAULT_OUT = HERE.parent / "corpus" / "data" / "author_facts.jsonl"
CHUNK = 4000


def num(aid: str) -> int:
    return int(aid.rsplit("/A", 1)[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", type=Path, default=DEFAULT_PEOPLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0, help="only the first N people (testing)")
    args = ap.parse_args()

    people = json.loads(args.people.read_text(encoding="utf-8"))["people"]
    if args.limit:
        people = people[: args.limit]
    ids_of = {p["id"]: [p["id"], *(p.get("merged_from") or [])] for p in people}
    all_ids = sorted({num(i) for ids in ids_of.values() for i in ids})
    print(f"{len(people)} people, {len(all_ids)} author ids", flush=True)

    t0 = time.time()
    base, lki, aff = {}, collections.defaultdict(list), collections.defaultdict(list)
    for n, part in enumerate(chunks(all_ids, CHUNK), 1):
        lst = "[" + ",".join(str(i) for i in part) + "]"
        for r in query(
            "select author_id, display_name, works_count, cited_by_count, summary_stats_h_index as h, "
            f"summary_stats_i10_index as i10, updated_date, snapshot_date from openalex.main.authors where author_id in {lst}", timeout=600):
            base[r["author_id"]] = r
        for r in query(
            "select author_id, institution_id, institution_display_name as name, country_code as country, institution_type as type "
            f"from openalex.main.authors_last_known_institutions where author_id in {lst}", timeout=600):
            lki[r["author_id"]].append({"id": f"https://openalex.org/I{r['institution_id']}", "name": r["name"], "country": r["country"], "type": r["type"]})
        for r in query(
            "select author_id, institution_id, institution_display_name as name, country_code as country, institution_type as type, years "
            f"from openalex.main.authors_affiliations where author_id in {lst}", timeout=600):
            ys = [y for y in (r["years"] or []) if y]
            aff[r["author_id"]].append({"id": f"https://openalex.org/I{r['institution_id']}", "name": r["name"], "country": r["country"], "type": r["type"],
                                        "first": min(ys) if ys else None, "last": max(ys) if ys else None})
        print(f"  chunk {n}/{-(-len(all_ids) // CHUNK)} done, {time.time() - t0:.0f}s", flush=True)

    tmp = args.out.with_suffix(".jsonl.tmp")
    missing = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for p in people:
            ids = ids_of[p["id"]]
            prim = base.get(num(p["id"]))
            if prim is None:
                missing += 1
            by_id = {i: base[num(i)]["works_count"] for i in ids if num(i) in base}
            f.write(json.dumps({
                "id": p["id"], "ids": ids,
                "works_count": prim["works_count"] if prim else None, "cited_by_count": prim["cited_by_count"] if prim else None,
                "h_index": prim["h"] if prim else None, "i10_index": prim["i10"] if prim else None,
                "updated_date": prim["updated_date"] if prim else None, "snapshot_date": prim["snapshot_date"] if prim else None,
                "works_count_by_id": by_id,
                "last_known_institutions": lki.get(num(p["id"]), []),
                "affiliations": sorted(aff.get(num(p["id"]), []), key=lambda a: (a["last"] or 0), reverse=True),
            }, ensure_ascii=False) + "\n")
    tmp.replace(args.out)
    print(f"wrote {args.out}: {len(people)} people; primary profile missing from the mirror for {missing}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
