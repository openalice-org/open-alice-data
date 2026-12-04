"""Author text net, validation: draw a blind sample for independent labelling.

The route under test: works by researchers whose OpenAlex works count did not match ours, found by the quantum text
patterns (swe_author_textnet.py), scored by the classifier and, in the uncertain band, by Eikos-4B.

Strata (shuffled together; the stratum is hidden from the labellers):
  author_clf        admitted by the classifier alone                                   50
  author_eikos      admitted after Eikos adjudicated the uncertain band                50
  author_hep        admitted, and the OpenAlex topic looks like particle / astro / nuclear physics (the worry:
                    "quantum chromodynamics" and similar terms pulling high-energy physics in)            40
  author_band_rej   uncertain-band works Eikos did NOT admit (a CORE rate here = quality lost)           30

Writes docs/validation/swe_author/batches/batch_NN.jsonl (50 items each) and sample_map.json. Run after `make swe-apply`.
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "corpus" / "data"
OUT = ROOT / "docs" / "validation" / "swe_author"
(OUT / "batches").mkdir(parents=True, exist_ok=True)
rnd = random.Random(20261201)

HEP = re.compile(r"particle|high[- ]energy|quark|higgs|collider|neutrino|nuclear|hadron|cosmic|dark matter|gravitation|astrophys|"
                 r"cosmolog|black hole|supersymm|standard model|lhc|detector|heavy[- ]ion", re.I)

pool = {}
for line in open(DATA / "swe_pool.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["sources"][0] == "author_textnet":
        pool[r["id"]] = r
dec = json.load(open(DATA / "swe_decisions.json"))

by = {"author_clf": [], "author_eikos": [], "author_hep": [], "author_band_rej": []}
for wid, w in pool.items():
    d = dec.get(wid)
    if d is None:
        continue
    hep = bool(HEP.search(w.get("topic") or ""))  # topic only: the field name "Physics and Astronomy" is on every physics work
    if d["admitted"] and hep:
        by["author_hep"].append(wid)
    elif d["admitted"] and d["stage"] == "classifier":
        by["author_clf"].append(wid)
    elif d["admitted"] and d["stage"] == "eikos":
        by["author_eikos"].append(wid)
    elif d["stage"] == "eikos":
        by["author_band_rej"].append(wid)
N = {"author_clf": 50, "author_eikos": 50, "author_hep": 40, "author_band_rej": 30}
print({k: (len(by[k]), N[k]) for k in N})
rows = [(s, wid) for s, n in N.items() for wid in rnd.sample(by[s], min(n, len(by[s])))]
rnd.shuffle(rows)
mp = {}
for k in range(0, len(rows), 50):
    with open(OUT / "batches" / f"batch_{k // 50 + 1:02d}.jsonl", "w", encoding="utf-8") as f:
        for j, (stratum, wid) in enumerate(rows[k:k + 50], k + 1):
            item = f"av_{j:04d}"
            w = pool[wid]
            mp[item] = {"stratum": stratum, "work_id": wid, "p_core": dec[wid]["p_core"], "topic": w.get("topic")}
            f.write(json.dumps({"item": item, "year": w["publication_year"], "title": w["display_name"],
                                "abstract": w["abstract"][:1400]}, ensure_ascii=False) + "\n")
(OUT / "sample_map.json").write_text(json.dumps(mp, indent=1))
print(f"wrote {len(rows)} items in {(len(rows) + 49) // 50} batches")
