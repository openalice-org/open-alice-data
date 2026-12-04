# Methodology: how the open-alice data is built

The open-alice map shows quantum research in the Nordic and Baltic countries: who does it, where, on what, and
with whom. This note explains how the papers and researchers behind the map are selected, how the quality of that
selection was checked, and why the numbers change from one update to the next.

## 1. Overview

Everything starts from OpenAlex, an open database of research publications. Rules pick the quantum papers. A
second pass, the rescue pass, re-examines papers the rules rejected. A wider search through SweMetrics and Swepub,
the Swedish national publication index, adds papers that the OpenAlex search does not find. The researchers,
topics and totals on the map are all derived from the resulting set of papers.

```mermaid
flowchart TD
    OA[("OpenAlex")] --> RULES["Rule-based selection<br/>205,464 candidates"]
    RULES -->|"83,732 included"| CORPUS["Quantum corpus"]
    RULES -->|"excluded by the content rule"| RESCUE["Rescue pass"]
    RESCUE -->|"3,890 rescued"| CORPUS
    SM[("SweMetrics:<br/>OpenAlex copy and Swepub")] --> WIDE["Wider text search<br/>and the same kind of check"]
    WIDE -->|"admitted"| CORPUS
    CORPUS --> PEOPLE["Researchers, topics,<br/>domains and patents"]
    PEOPLE --> DEDUP["Duplicate author<br/>records fused"]
    DEDUP --> OPTOUT["Opt-outs removed"]
    OPTOUT --> MAP["open-alice map"]
    classDef source fill:#ddf4ff,stroke:#0969da,color:#1f2328
    classDef check fill:#fff8c5,stroke:#d4a72c,color:#1f2328
    classDef corpus fill:#dafbe1,stroke:#2da44e,color:#1f2328
    classDef out fill:#fbefff,stroke:#8250df,color:#1f2328
    class OA,SM source
    class RULES,RESCUE,WIDE check
    class CORPUS corpus
    class MAP out
```

## 2. What counts as quantum research

Throughout this note, a paper is labelled from its title and abstract as one of three classes:

- **CORE**: quantum physics or quantum technology is the central subject;
- **PERIPHERAL**: quantum mechanics is only a tool, as in quantum chemistry or quantum dots used as nanomaterials;
- **NOT**: not quantum research.

Language models assign these labels by following a written rubric. Eikos-4B, a small language model run locally,
does the labelling that the pipeline relies on. Two other language models, Haiku and Sonnet, label separate
samples as independent checks. No domain expert has validated the rubric.

## 3. How the data is built

### 3.1 Rule-based selection

The corpus covers works with at least one author in Sweden, Norway, Denmark, Iceland, Finland, Estonia, Latvia or
Lithuania, published 1950–2026. It uses each work's metadata (title, abstract, topics, keywords), never the full
text.

Works are fetched through 60 OpenAlex topics and 676 keywords derived from the explicitly quantum topics, which
gives 205,464 candidates. A work is included when it has an explicitly quantum topic or a high-confidence keyword.
Weaker matches also need a quantum term such as *quantum*, *qubit* or *entangl…*. For a lower-confidence keyword
the term must be in the title; for a broad topic, in the title, abstract or OpenAlex keywords. Non-English works and
non-papers (datasets, errata, editorials) are excluded.

Result: **83,732 works included**. Of the 121,732 excluded, 105,615 failed only the content rule; the rest failed
the language, work-type or Social Sciences checks.

### 3.2 Rescue pass

**Why it exists.** Between two builds, OpenAlex replaced its keyword field. Generic terms such as "Quantum
mechanics" became paper-specific phrases such as "effective Hamiltonian". Of the 13,709 works that the earlier
build included and this one fetches but excludes, 73 % (10,007) had their quantum term only in the old keywords.
A paper like *Josephson scanning tunneling microscopy* now gives the rule nothing to match. In the audit
(section 5), Haiku labelled about a quarter of these excluded works CORE (22 of 85 sampled).

**How it works.** The rescue pass reads the meaning of each paper's text instead of matching words, and admits
only CORE works:

1. **Pool.** The pool holds the 70,191 works excluded only by the content rule that have an abstract of at least
   200 characters. The 35,424 without one stay out, because there is too little text to judge.
2. **Embeddings.** A text model (bge-large-en-v1.5) turns each title and abstract into an embedding, a list of
   numbers that captures what the text is about. Papers on similar subjects get similar embeddings.
3. **Labelled sample.** Eikos labels 4,000 pool works: 2,000 drawn at random and 2,000 drawn from works with
   quantum-like vocabulary, so the sample holds enough CORE examples. Weights correct for that enrichment, and all
   estimates use the random 2,000 only. By Eikos's labels on that sample, 6.2 % of the pool is CORE, about 4,350
   works (95 % interval ±740).
4. **Classifier.** A logistic regression, a simple statistical model, learns from the labelled sample how likely a
   work is to be CORE given its embedding. On works it had not seen in training (5-fold cross-validation), it
   separates CORE from the rest with an AUC of 0.961 against Eikos's labels (0.5 is chance, 1 is perfect).
5. **Decision.** The classifier scores every work in the pool, and the score decides what happens next:

```mermaid
flowchart TD
    POOL["Pool: 70,191 excluded works<br/>with an abstract"] --> SCORE{"Classifier score<br/>(chance of being CORE)"}
    SCORE -->|"0.71 or more"| ADM1["Admitted: 2,071"]
    SCORE -->|"below 0.04"| DROP["Dropped: 54,422"]
    SCORE -->|"in between"| BAND["Uncertain band: 13,698"]
    BAND -->|"7,101 without an Eikos label"| OUT1["Excluded"]
    BAND -->|"6,597 with an Eikos label"| EIKOS{"Eikos says CORE<br/>with probability 0.50 or more?"}
    EIKOS -->|"yes"| ADM2["Admitted: 1,819"]
    EIKOS -->|"no: 4,778"| OUT2["Excluded"]
    classDef good fill:#dafbe1,stroke:#2da44e,color:#1f2328
    classDef bad fill:#ffebe9,stroke:#cf222e,color:#1f2328
    classDef maybe fill:#fff8c5,stroke:#d4a72c,color:#1f2328
    class ADM1,ADM2 good
    class DROP,OUT1,OUT2 bad
    class BAND maybe
```

The 0.71 cut-off is the lowest score at which 90 % of admitted works were CORE by Eikos's labels on held-out data
(0.91 on 46 works). The 0.04 cut-off keeps 95 % of the CORE works above it. Eikos labels the 6,000 band works
closest to 0.5, where the classifier is least sure; 597 more band works already had a label from the sample.

**Results.** 3,890 works were rescued, and the corpus grows from 83,732 to 87,622 works. As an independent check,
Haiku labelled 100 admitted works per route without knowing how they had been admitted:

| Route | Admitted | CORE (95 % interval) | NOT |
| --- | ---: | ---: | ---: |
| Classifier, score ≥ 0.71 | 2,071 | 87 % (79–92 %) | 4 % |
| Eikos CORE, probability ≥ 0.70 | 584 | 91 % (84–95 %) | 0 % |
| Eikos CORE, probability 0.50–0.70 | 1,199 | 73 % (64–81 %) | 2 % |

The Eikos rows cover the band works sent to Eikos; the other 36 Eikos admissions reuse labels from the sample.
Weighted over the three routes, Haiku labels about 83 % of the rescued works CORE and about 3 % NOT. Recall, the
share of the pool's CORE works that the pass finds, is roughly three quarters, with wide uncertainty. That figure
sets the Haiku-checked admissions against Eikos's estimate of 4,350 CORE works in the pool, so it mixes two
labellers.

### 3.3 SweMetrics and Swepub

The rule-based selection only sees works that OpenAlex tags with a quantum topic or keyword *and* with a Nordic or
Baltic country. SweMetrics, a database service that holds a full copy of OpenAlex and of Swepub, lets a wider
search find more. It looks for works whose title, abstract or keywords contain one of the corpus's 25 quantum
terms, from three sources:

- OpenAlex works with Nordic or Baltic authors;
- Swepub works whose OpenAlex record lacks the Nordic country or the quantum term;
- Swepub works with no OpenAlex record at all.

The first search gave 22,909 new candidates. They go through the same kind of check as the rescue pass, with a
classifier trained on these candidates and Eikos for the uncertain ones. Haiku labelled 40 admitted works per
route without knowing the route:

| Route | Admitted | CORE (95 % interval) |
| --- | ---: | ---: |
| Classifier, OpenAlex search | 483 | 68 % (52–80 %) |
| Eikos, OpenAlex search | 444 | 55 % (40–69 %) |
| Swepub, missed by the OpenAlex search | 506 | 88 % (74–95 %) |
| Swepub only | 1,011 | 88 % (74–95 %) |

At 68 % and 55 % CORE, the OpenAlex routes were too loose. They now need a classifier score of at least 0.85 or
an Eikos probability of at least 0.70; the Swepub routes keep their original thresholds. The counts above are from
that first run. Two control samples of rejected works put recall at roughly two thirds, a crude estimate.
Swepub-only works have no OpenAlex record, so they stay off the map until their authors are linked to
researchers. The search is repeated weekly for works newly added to the databases.

### 3.4 From papers to researchers

- **Researchers.** Authors with at least 4 quantum papers at one of 53 tracked institutions become researcher
  records, with paper counts, h-index (the largest h such that h of their papers have each been cited at least h
  times) and two map axes. The first axis is *quantum share*, how much of their output is quantum. The second is
  *builder/thinker*, applied versus theoretical, scored with word lists over titles and abstracts. Both axes are
  rule-based, with no language model.
- **Domains.** Each paper is scored for three application areas (computing, communication and sensing) by
  comparing its embedding with short reference descriptions of each area, plus one for "other". Institution and
  country totals count each paper under the closest of the three areas; researcher profiles also show the
  "other" share.
- **Duplicate authors.** OpenAlex sometimes splits one researcher over several author records. Records with the
  same surname are compared on name, publication years, affiliation, topics and keywords. They are fused when
  their co-author lists overlap enough: shared co-authors make up at least 15 % of their combined co-authors.
  Records with two different ORCIDs (a researcher's persistent identifier) are never fused.
- **Patents** come from the European Patent Office: a search for each researcher's name, kept when an inventor
  gives a Swedish address or when the applicant matches the researcher's institution.
- **Opt-outs.** A researcher can ask to be removed (GDPR, the EU data-protection law). They then lose their point
  on the map, their profile, their collaboration entry and their paper list. Their papers still count in the
  totals, and their name stays on papers they co-authored and in other researchers' lists of top co-authors.
  Matching uses OpenAlex ids or ORCID, never names, and publication is blocked if a removed researcher's ORCID is
  still present.

## 4. Why two builds differ

OpenAlex keeps changing, so a rebuild does not reproduce the corpus. The previously deployed corpus (78,769 works)
and this one (83,732) share 46,515 works.

The new build no longer fetches 18,545 of the old works:

- 68.5 %: OpenAlex re-tagged them;
- 15.8 %: their topic is not one this build fetches (a choice in this build, not an OpenAlex change);
- 12.6 %: deleted or merged in OpenAlex;
- 3.1 %: they lost their Nordic or Baltic country.

Another 13,709 old works were fetched but excluded, almost all because of the keyword change in 3.2.

On the map, measured before the SweMetrics search was added, distinct papers went from 78,526 to 80,757 (+2.8 %).
Institution paper counts correlate at 0.979 (Spearman rank correlation), and the ten largest institutions are the
same ten. Researchers changed most: 9,766 deployed against 9,116 now, and only 6,703 person ids appear in both the
deployed and the pre-rescue builds. The change sits mostly among researchers with few papers.

## 5. How quality was checked

500 works were sampled from three groups: 200 only in the old corpus, 200 only in the new one and 100 in both.
About 30 % of works in each group have no usable abstract and were left out, so the shares below describe works
with an abstract. The labellers did not know the group. Haiku and Eikos labelled all 500 from title and abstract, and
Sonnet labelled 50 as a cross-check.

| Group | CORE (Haiku / Eikos) | NOT (Haiku / Eikos) |
| --- | ---: | ---: |
| In both corpora | 51 % / 57 % | 11 % / 9 % |
| Only in the new corpus | 28 % / 30 % | 43 % / 36 % |
| Only in the old corpus | 19 % / 20 % | 56 % / 50 % |

Haiku and Eikos agree on 80.8 % of papers (Cohen's kappa 0.71, where 0 is chance and 1 is perfect agreement).
Most disagreements fall between PERIPHERAL and NOT (52 of 96). Old works lost to OpenAlex re-tagging were almost
never CORE (1 of 68 sampled). Old works lost to the keyword change were about a quarter CORE, and the rescue pass
targets those.

## 6. Limits

- The labels are language-model judgements from title and abstract, made with our own rubric, and no domain expert
  has validated them.
- Works without an abstract (35,424 of the content-rule exclusions) cannot be rescued.
- The rescue pass asks Eikos about only the 6,000 most uncertain works. By the classifier's own estimate, the rest
  of the uncertain band holds about 22 % of the band's CORE works.
- Patent counts under-report for researchers whose patents were never searched.
- OpenAlex changes over time, so rebuilding the data gives a different corpus (section 4).

The changes we propose, to these limits and to other problems found in review, are in
[METHODOLOGY_PROPOSED_CHANGES.md](METHODOLOGY_PROPOSED_CHANGES.md).

The code, the validation samples and their labels are in the open-alice-data repository; the README explains how
to run the pipeline.
