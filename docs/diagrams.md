# Diagrams

*Ported from [Whiteboard](https://claude.ai/artifact/CmaRFqT23AXhiV6n3t8dHB) and the timeline slide of the
[Slide deck](https://claude.ai/artifact/K3xh3B497NbN6uBqQUEcoy) on 27 December 2026. This file is the source of
truth; the artifact is a view of it.*

The whiteboard redrawn as Mermaid, which GitHub renders in place. Each diagram is a picture of a fact owned
elsewhere; follow the links for the reasoning and the numbers.

## Sovereignty ladder

Each step owns more of the model; the prototype phase works on steps 1 and 3 and reaches step 3 by April, while
step 2 can run alongside and must be done before an 8B run.

```mermaid
flowchart BT
    S1["1. Own the data and evaluation<br/>Romanian corpus pipeline, native benchmarks, regression checks"]
    S2["2. Own the adaptation<br/>Open EU base model adapted with our data, Apache 2.0"]
    S3["3. Own the tokenizer and training<br/>Own tokenizer; 150M to 1B trained from scratch"]
    S4["4. Own a foundation model<br/>Romanian-first, scaled as funding allows"]
    S1 --> S3
    S1 --> S2
    S2 -.->|"needed before an 8B run"| S4
    S3 -->|"chosen at the April gate"| S4
    classDef proto fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class S1,S3 proto
```

Blue: covered by the prototype phase. Step 4 waits for the April results
([strategy](strategy.md), [ADR 0006](adr/0006-prototype-mix-and-april-gate.md)).

## Roadmap and April gate

Five phases lead to one April decision between scaling from scratch, adapting a larger open model, or both.

```mermaid
flowchart LR
    P1["Team<br/>by 10 Jan"] --> P2["Strategy<br/>by 20 Jan"] --> P3["Resources<br/>by 31 Jan"]
    P3 --> P4["Prototype<br/>Feb–Mar"] --> P5["Validation<br/>April"]
    P5 --> G{"All four rules<br/>for A hold?"}
    G -->|"yes"| A["A. Scale from scratch<br/>3B, then about 8B"]
    G -->|"no: data or compute short"| B["B. Adapt a larger open model<br/>with our data and evaluation"]
    G -->|"yes, with people for both"| C["C. Both<br/>adapt for a release, scale as research"]
    classDef gate fill:#fef3c7,stroke:#d97706,color:#78350f
    class G gate
```

The four rules for A (proposals): on the native suite, the lower bound of the 95% paired-bootstrap interval
of the 1B minus Neurograf (560M and 1.5B, interpolated to our size) is above −3 points, scored after the final
decay; our tokenizer needs at least 20% fewer tokens than each of Llama 3, Gemma 3 and EuroLLM-9B on curated
Romanian (Wikipedia, legal text, books);
at least 30B Romanian tokens pass the quality bar; an allocation covers the run.
[ADR 0006](adr/0006-prototype-mix-and-april-gate.md) owns them.

## Prototype timeline

Six workstreams run in parallel from February and each ends April with a deliverable that feeds the gate.

```mermaid
gantt
    title Prototype phase, February to April 2027
    dateFormat YYYY-MM-DD
    axisFormat %b
    section Data
    Download, dedup, overlap        :d1, 2027-02-01, 2027-02-28
    Filter and freeze the mix       :d2, 2027-03-01, 2027-03-31
    Documented pipeline             :crit, d3, 2027-04-01, 2027-04-30
    section Tokenizer
    Train 64k, 96k, 128k            :t1, 2027-02-01, 2027-02-28
    Choose and freeze               :t2, 2027-03-01, 2027-03-31
    Released tokenizer              :crit, t3, 2027-04-01, 2027-04-30
    section Training
    Repository, 150M runs           :r1, 2027-02-01, 2027-02-28
    500M runs, launch 1B            :r2, 2027-03-01, 2027-03-31
    1B model trained                :crit, r3, 2027-04-01, 2027-04-30
    section Evaluation
    Harness, fresh questions        :e1, 2027-02-01, 2027-02-28
    Score the baselines             :e2, 2027-03-01, 2027-03-31
    Results table                   :crit, e3, 2027-04-01, 2027-04-30
    section Infrastructure
    Bridge GPUs, HPC draft          :i1, 2027-02-01, 2027-02-28
    Submit, scaling tests           :i2, 2027-03-01, 2027-03-31
    Next-stage compute plan         :crit, i3, 2027-04-01, 2027-04-30
    section Governance
    Licence register                :g1, 2027-02-01, 2027-02-28
    Data documentation              :g2, 2027-03-01, 2027-03-31
    Model card, data summary        :crit, g3, 2027-04-01, 2027-04-30
    section Decision
    April gate                      :milestone, gate, 2027-04-30, 0d
```

Highlighted bars are the April deliverables. Experiments, owners and costs are in the
[prototype plan](plan/prototype-2027.md).

## Data pipeline

Raw web and institutional text passes eight steps and ends as a frozen training mix.

```mermaid
flowchart TD
    SRC["Sources<br/>FineWeb-2, FuLG, CulturaX, HPLT<br/>plus legislation, court decisions, Parliament, Wikipedia"]
    X1["1. Extract<br/>web pages and PDFs; check diacritics survive"]
    X2["2. Identify language<br/>GlotLID, Romanian thresholds"]
    X3["3. Deduplicate across sources<br/>MinHash; record the overlap"]
    X4["4. Filter<br/>debris lines, then FineWeb-2 rules;<br/>diacritic rate as a signal"]
    X5["5. Score quality<br/>classifier, plus a lightly filtered slice"]
    X6["6. Decontaminate<br/>drop 13-word overlaps with test items"]
    X7["7. Remove personal data<br/>CNPs in court and admin text"]
    X8["8. Cap each domain<br/>at most 1% of the text"]
    MIX["Frozen prototype mix<br/>~20B tokens, ~40% Romanian<br/>rest English educational text, code, maths"]
    SRC --> X1 --> X2 --> X3 --> X4 --> X5 --> X6 --> X7 --> X8 --> MIX
```

Steps and their reasons: [ADR 0001](adr/0001-data-pipeline.md). Mix shares and licences:
[`configs/mix/prototype.yaml`](../configs/mix/prototype.yaml).

## System layers

Each layer feeds the next, from the corpus to a released model.

```mermaid
flowchart BT
    D["Data<br/>datatrove pipeline, every source and licence documented"]
    T["Tokenizer<br/>our byte-level BPE, case and every diacritic kept"]
    TR["Training<br/>Llama-style decoder; nanotron now,<br/>Megatron Core or TorchTitan at scale"]
    E["Evaluation<br/>one harness, native Romanian benchmarks, baselines"]
    SV["Serving and applications<br/>vLLM API, GGUF on-premises, RAG over Romanian sources"]
    D -->|"corpus"| T
    T -->|"tokens"| TR
    TR -->|"checkpoints"| E
    E -->|"released model"| SV
```

Decisions per layer: [data](adr/0001-data-pipeline.md), [tokenizer](adr/0002-tokenizer.md),
[training framework](adr/0004-training-framework.md), [evaluation](adr/0003-evaluation.md).

## Model size ladder

Each run decides the next: three prototype sizes to April, then two steps beyond 1B, each earned by the one
before.

```mermaid
flowchart LR
    M150["150M<br/>3B tokens<br/>~6 H100-hours<br/>first pick of tokenizer and mix"]
    M500["500M<br/>10B tokens<br/>~21 H100-hours<br/>confirms settings"]
    M1["1B: April prototype<br/>20B tokens<br/>~84 H100-hours"]
    M3["3B<br/>60B–300B tokens<br/>~760–3,800 H100-hours<br/>May–June 2027"]
    M8["About 8B<br/>160B–1T tokens<br/>~5,400–34,000 H100-hours<br/>second half of 2027"]
    M150 --> M500 --> M1
    M1 -->|"gate passed"| M3
    M3 -->|"curve predicts beating the adapted 8B"| M8
    classDef proto fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class M150,M500,M1 proto
```

Hours are estimates: 6 × parameters × tokens at 40% of an H100's peak (12% for 150M, which is
overhead-bound), before reruns. Sizes count non-embedding parameters; 150M to 1B tie their embeddings. Exact
figures and costs:
[`inventory/cost-estimates.csv`](inventory/cost-estimates.csv). Architecture and sizes:
[ADR 0005](adr/0005-architecture-and-size-ladder.md).

## Consortium

UTCN coordinates and applies to EuroHPC; candidate partners are grouped by role, and none has been contacted
about this initiative yet.

```mermaid
flowchart TD
    U(("UTCN<br/>coordination,<br/>EuroHPC applicant"))
    U -->|"data"| P1["Candidate: Politehnica Bucharest<br/>FuLG, LLMic"]
    U -->|"tokenizer and pretraining"| P2["Candidate: ELI-NP / IFIN-HH<br/>Neurograf"]
    U -->|"evaluation"| P3["Candidates: Univ. of Bucharest,<br/>Politehnica Timișoara, OpenLLM-Ro"]
    U -->|"infrastructure"| P4["EuroHPC application<br/>led by UTCN"]
    U -->|"governance and legal"| P5["Partner still to find"]
    U -->|"applications and pilots"| P6["Industry partners still to find"]
    classDef open fill:#f3f4f6,stroke:#9ca3af,stroke-dasharray:4 3,color:#374151
    class P5,P6 open
```

Details per partner: [`inventory/partners.csv`](inventory/partners.csv).

## Capabilities by size

A foundation model first, then each skill as the model grows.

```mermaid
flowchart LR
    C1["1B: proves the pipeline<br/>base model on Romanian and English suites<br/>simple chat version to test post-training"]
    C3["3B: Romanian assistant<br/>instructions, basic function calling,<br/>RAG over Romanian documents, simple code"]
    C8["About 8B: tools and coding<br/>multi-step tool use, reasoning variant,<br/>adapters for law, medicine, administration"]
    CY["Year 2: computer use<br/>needs vision and GUI trajectory data"]
    C1 --> C3 --> C8 --> CY
```

Stages, post-training data and reference scores: [strategy](strategy.md). The tokenizer already reserves the
special tokens for chat, tools and reasoning ([ADR 0002](adr/0002-tokenizer.md)).

## Where the numbers live

The whiteboard's "Key numbers" and "Tech stack" panels are not redrawn; their facts live here:

- Compute, H100-hours and costs per size: [`inventory/cost-estimates.csv`](inventory/cost-estimates.csv),
  generated by [`tools/costs.py`](../tools/costs.py)
- Romanian data available per source: [`inventory/data-sources.csv`](inventory/data-sources.csv)
- Compute options, funding and partners: [`inventory/`](inventory/README.md)
- Prototype experiment hours (360–560 H100-hours in total): [prototype plan](plan/prototype-2027.md)
- April gate thresholds: [ADR 0006](adr/0006-prototype-mix-and-april-gate.md)
- Settled tech stack, one record per choice: [`adr/`](adr/README.md)
- Options, evidence and sources: [decision log](decisions/log.md) and [sources](decisions/sources.md)

---

*Produced by pax@paxdynamics.com, independent researcher.*
