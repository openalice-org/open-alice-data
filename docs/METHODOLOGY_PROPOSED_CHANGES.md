# Proposed changes to the methodology

This is a companion to [the methodology](METHODOLOGY.md), which describes how the open-alice data is built
today. A review of that methodology against the code and the data found several problems. The seven below change
what the map shows the most, roughly in order of impact: which papers count, where they are counted, who appears,
what they work on, whether opt-outs hold, and which papers are missing. Smaller items follow at the end. None has
been applied yet.

Every claim was checked against the code and the audit data in this repository, and item 2 also against live
OpenAlex. Paper titles are real examples from the audit sample; people's names are invented.

| # | Change | What goes wrong on the map today |
| ---: | --- | --- |
| 1 | Hold the rule-picked papers to the CORE standard | Only about 4 in 10 rule-picked papers are CORE |
| 2 | Count papers from every Nordic and Baltic institution | 7.8 % of the corpus counts toward no country, unevenly |
| 3 | Count researchers across institutions | People who moved are undercounted or missing |
| 4 | Fix the duplicate-author rule | Different people are merged into one |
| 5 | Add an "other" domain to the totals | Every paper is forced into computing, communication or sensing |
| 6 | Close the gaps in opt-outs | Opted-out people can still be named or identified |
| 7 | Check how many CORE papers fell out of reach | Up to about 2,100 may be missing |

Item 6 affects few people, but it concerns a promise the map makes to them. Its first half, taking opted-out names
out of co-author lists, is a small change to the opt-out step and should go first.

## 1. Hold the rule-picked papers to the CORE standard

The rescue pass and the SweMetrics search admit a paper only if their check labels it CORE. The 83,732 papers
picked by the rules never faced that check: a topic or keyword match was enough. In the audit, weighted by group
size, about 41 % (±6) of the rule-picked papers are CORE by Haiku's labels (45 % by Eikos's), and about a quarter
are NOT quantum research (21 % by Eikos's). These shares cover the 7 in 10 papers that have an abstract.

**Example.** Haiku and Eikos both labelled these NOT quantum research, yet they are in the corpus: *Silicon-Integrated
850-nm Hybrid-Cavity VCSEL* (a laser), *Soft-decision decoding of binary linear block codes using reduced
breadth-first search algorithms* (coding theory) and *Green Strategy to Reduced Nanographene Oxide through Microwave
Assisted Transformation of Cellulose* (materials chemistry).

**Why it matters.** Each of them counts as a quantum paper in the institution, country and researcher totals. A
reader comparing two institutions cannot tell how much of either total is quantum research in the strict sense.

**Proposal.** Run a CORE check over the rule-picked papers, with its own labelled sample as the SweMetrics search
has, and remove the papers labelled NOT. Then decide whether PERIPHERAL papers should count. Until then, publish
the CORE share next to the totals.

## 2. Count papers from every Nordic and Baltic institution

A paper counts toward an institution and a country only if it lists one of the 53 tracked institutions, matched
by exact OpenAlex id. A paper whose Nordic or Baltic authors all work elsewhere stays in the corpus but counts
toward no country, and its authors never reach the map. In the build before the SweMetrics search, this left out
6,865 of the 87,622 corpus papers (7.8 %). Papers that list an affiliated institute with its own OpenAlex id,
instead of the university itself, are missed the same way.

**Example.** VTT Technical Research Centre of Finland and the University of Oulu are not tracked. On live OpenAlex
in December 2026, 248 VTT papers and 421 Oulu papers with "quantum" in the title or abstract list no tracked
institution at all.

**Why it matters.** The gap differs by country, so it skews comparisons between them. Counting live OpenAlex papers
with "quantum" in the title or abstract, a rough stand-in for the corpus:

| Country | Papers with "quantum" | With no tracked institution |
| --- | ---: | ---: |
| Finland | 8,752 | 870 (9.9 %) |
| Norway | 4,480 | 359 (8.0 %) |
| Sweden | 18,612 | 1,410 (7.6 %) |
| Denmark | 11,027 | 179 (1.6 %) |

**Proposal.** Count each paper toward every Nordic or Baltic country on its author list. Match institutions
through OpenAlex's parent-child links, so affiliated institutes count for their university. Then add the untracked
institutions with the most quantum papers, such as VTT and the University of Oulu.

## 3. Count researchers across institutions

A researcher appears on the map only with at least 4 quantum papers at one institution. Papers at different
institutions are never added up, and when a researcher qualifies at two, the map keeps the record with more papers
and drops the other. Quantum share, the map's horizontal axis, divides those one-institution papers by everything
the person has published.

**Example.** Anna Berg wrote three quantum papers at KTH and three at Chalmers. She has six, but fewer than four at
each, so she does not appear on the map. A colleague with 10 quantum papers at KTH, 10 at Chalmers and 25 papers in
all is shown as 40 % quantum (10 of 25) instead of 80 % (20 of 25), and looks like a "tourist" rather than a
"resident".

**Why it matters.** Researchers who moved between tracked institutions are exactly the ones the map undercounts,
misplaces or misses.

**Proposal.** Add up each researcher's papers over all tracked institutions before applying the 4-paper rule,
merge their records instead of keeping one, and compute quantum share from the combined count.

## 4. Fix the duplicate-author rule

OpenAlex sometimes splits one researcher into several records, so the pipeline fuses records that look like the
same person. The main test is shared co-authors: a group of records is fused when the best-matching pair shares at
least 15 % of its combined co-authors. That catches one person split in two, but also two people who work side by
side. It also spreads: one overlapping pair is enough to fuse the whole group.

```mermaid
flowchart LR
    A["Record A"] ---|"share co-authors"| B["Record B"]
    B ---|"share co-authors"| C["Record C"]
    A -.-|"share no one"| C
    B --> F["A, B and C fused<br/>into one researcher"]
    classDef bad fill:#ffebe9,stroke:#cf222e,color:#1f2328
    class F bad
```

**Example.** Anna and Erik Berg work in the same lab and sign most papers together, so the rule marks them for
fusion. In the real data, 45 of the 136 groups marked for fusion carry the pipeline's own "different first
initials" warning, which the rule computes but ignores. At least ten are pairs like Anna and Erik; the largest
join up to 12 records, such as one group of eight Perssons with different first names. Records with two different
ORCIDs are never merged, but that only helps when both have one. A shared ORCID, strong evidence that two records
are the same person, is not used: only 19 of the 42 such groups are marked for fusion.

**Why it matters.** A wrong fusion merges two careers: paper counts, h-index and map position all become wrong, and
one of the two people disappears. A missed fusion shows one person twice.

**Proposal.** Require compatible first names, check every pair in a group instead of the best one, and treat a
shared ORCID as a match. Then hand-check 50 fusions to measure how often the rule is right.

## 5. Add an "other" domain to the totals

The domain mix of each institution and country puts every paper under computing, communication or sensing,
whichever is closest. There is no "none of these", although researcher profiles have one.

**Example.** *Random Pure Gaussian States and Hawking Radiation* and *Broken rotation symmetry in the fractional
quantum Hall system* are CORE papers about neither computing, communication nor sensing. Each is still counted
under one of them, and so are the PERIPHERAL and NOT papers from item 1.

**Why it matters.** More than half of the rule-picked papers are PERIPHERAL or NOT (item 1), and foundational
physics fits none of the three areas. An institution strong in foundational physics shows a mix of applications
it does not work on.

**Proposal.** Count papers whose closest match is the "other" description as "other / foundational" in
the institution and country totals. Then check the domain labels against about 200 independently labelled papers;
so far they have only been compared with a word-list heuristic.

## 6. Close the gaps in opt-outs

When a researcher opts out, their point, profile and paper list are removed, but two things still reveal them.
Their name stays in other researchers' lists of top co-authors. Their name on the papers themselves follows from
the papers being public, but a ranked list of who works with whom is a statement about the person. And the topic
tree, which shows topics with as few as 2 researchers, is computed before opt-outs and never updated.

**Example.** Erik Berg opted out. Anna Berg's profile still lists "Erik Berg, 31 shared papers" as her top
co-author. A small topic shows "2 researchers" while only Anna appears on the map, so colleagues in the field may
guess who left.

**Why it matters.** An opt-out is a request to stop being shown, and the map should honour it wherever it shows
people.

**Proposal.** Remove opted-out researchers from other people's top co-author lists, and add that to the checks that
block publication. Recompute the topic tree after opt-outs, or hide groups below a minimum size.

## 7. Check how many CORE papers fell out of reach

The rescue pass only re-examines papers that the build fetched and rejected. Papers the build no longer fetches at
all (section 4 of the methodology) are out of its reach, and some of them are CORE:

| Why the old paper is no longer fetched | CORE in the audit sample |
| --- | ---: |
| OpenAlex re-tagged its topic | 1 of 68 |
| Deleted or merged in OpenAlex | 8 of 16 |
| Its topic is no longer one of the build's topics | 5 of 24 |
| It lost its Nordic or Baltic country | 2 of 7 |

**Example.** *Sufficient condition for universal quantum computation using bosonic circuits* is CORE and was deleted
or merged in OpenAlex.

**Why it matters.** Scaled up, as many as 2,100 CORE papers (between 1,000 and 4,200) may be missing, about 1,170
of them deleted or merged. Many of those are probably a preprint merged into its published version, which may
already be in the corpus, so the real loss could be much smaller.

**Proposal.** Follow OpenAlex's merge redirects to see how many merged papers survive under a new id. This is
cheap and shows the real size of the loss. Then add the dropped topics back, so their papers go through the rules
and the rescue pass like any others.

## 8. Smaller items

These improve how the selection is measured or affect fewer people. Each is worth doing, but none changes the map
as much as items 1–7.

- **Patents outside Sweden.** A patent is kept when an inventor gives a Swedish address or the applicant is the
  researcher's institution, and "Sweden" is written into the code for all 53 institutions. Researchers outside
  Sweden lose patents filed by companies, while Swedish namesakes get through. The search keeps the first 25
  results per name and only then drops those before 2000, so older patents can push out recent ones.
  **Proposal.** Test against the institution's own country, and put the institution, country and years into the
  search itself.
- **Builder/thinker axis.** It counts words: "qubit" and "laser" are builder words, "entanglement" and "model" are
  thinker words, so a theorist writing about qubits drifts toward builder. "Abstract" is on the thinker list, and
  48 of the 500 audit abstracts begin with it. **Proposal.** Remove generic words and check the axis against
  50–100 researchers whose profile is known.
- **Quantum share set to 100 %.** When OpenAlex splits a person over several ids, or their total is missing, the
  code sets their share to 100 % and shows them as a full "resident". **Proposal.** Add up the totals of all the
  person's records, and show the share as unknown when the total is missing.
- **Recall with one labeller.** The rescue pass's recall divides papers counted with Haiku's labels by a pool
  counted with Eikos's, which disagree on 1 paper in 5. **Proposal.** Have Haiku label 50–100 papers from each
  group the pass rejected, about 300 in all. This also shows whether the cap of 6,000 or the 0.50 floor should move.
- **Classifier scores.** The estimate that 22 % of the band's CORE papers lie beyond the cap (methodology,
  section 6) assumes a score of 0.7 means a 7 in 10 chance. Eikos found 2,221 CORE papers in the 6,000 band
  papers it labelled, which fits only near the top of the pool estimate's range. **Proposal.** Compare predicted and observed rates on those 6,000, and
  raise the cap if the scores run low.
- **SweMetrics thresholds.** The stricter thresholds were chosen on the same 40-paper samples that measure them,
  and most of the misses in the recall estimate come from one CORE paper among 30 controls. **Proposal.** Draw a
  fresh sample under the current thresholds, with about 100 controls, and add new papers to it at each weekly run.

The code, the validation samples and their labels are in the open-alice-data repository.
