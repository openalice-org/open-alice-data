#!/usr/bin/env python3
"""Add OpenAlex's own researcher-level facts to the people files (people_viz.json, people_taxonomy.json).

Source: corpus/data/author_facts.jsonl (swe_author_facts.py, the SweMetrics mirror of OpenAlex, one snapshot).
Fields added to every person that has facts (looked up by the person's id or any id fused into them):

    openalex_works_count      the real number of works on the OpenAlex profile (our own counts only cover the
                              quantum corpus, so this shows how much of a researcher's output is in scope)
    total_papers              REPLACED by the same number, so the app's "Total works" is the real total. The scores
                              derived from it earlier (quantum_share, x/y) are NOT recomputed: they keep the values
                              published with the old total
    current_institution       {id, name, country, type} the last known institution on the OpenAlex profile,
                              i.e. where the researcher is active NOW, which can differ from where the
                              papers were written (`institution` / `country` are left untouched: the app's maps use them)
    global_h_index            refreshed from the same snapshot (the old values came from a cache that never refreshed)

meta.openalex_facts records the snapshot date and how many people were matched.

    python apply_author_facts.py [--data DIR]       # default pipeline/data
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FACTS = HERE.parent / "corpus" / "data" / "author_facts.jsonl"


def load_facts() -> dict[str, dict]:
    by_id = {}
    for line in open(FACTS, encoding="utf-8"):
        r = json.loads(line)
        for aid in r["ids"]:
            by_id.setdefault(aid, r)
        by_id[r["id"]] = r  # the primary profile wins over a fused id
    return by_id


def annotate(path: Path, by_id: dict[str, dict]) -> tuple[int, int, str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    n = hit = 0
    snap = ""
    for p in d.get("people", []):
        n += 1
        r = next((by_id[a] for a in (p["id"], *(p.get("merged_from") or [])) if a in by_id), None)
        if r is None or r.get("works_count") is None:
            p["openalex_works_count"] = None
            p["current_institution"] = None
            continue
        hit += 1
        snap = snap or (r.get("snapshot_date") or "")[:10]
        p["openalex_works_count"] = r["works_count"]
        p["total_papers"] = r["works_count"]
        li = r["last_known_institutions"]
        p["current_institution"] = ({"id": li[0]["id"], "name": li[0]["name"], "country": li[0]["country"], "type": li[0]["type"]} if li else None)
        if r.get("h_index") is not None:
            p["global_h_index"] = r["h_index"]
    d.setdefault("meta", {})["openalex_facts"] = {"snapshot_date": snap, "people": n, "matched": hit,
                                                  "total_papers": "replaced by the OpenAlex works count; derived scores not recomputed"}
    path.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return n, hit, snap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    args = ap.parse_args()
    by_id = load_facts()
    for name in ("people_viz.json", "people_taxonomy.json"):
        n, hit, snap = annotate(args.data / name, by_id)
        print(f"{name}: {hit}/{n} people annotated (OpenAlex snapshot {snap})")


if __name__ == "__main__":
    main()
