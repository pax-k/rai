# Diagrams

*Ported from [Whiteboard](https://claude.ai/artifact/CmaRFqT23AXhiV6n3t8dHB) and the timeline slide of the
[Slide deck](https://claude.ai/artifact/K3xh3B497NbN6uBqQUEcoy) on 27 December 2026. This file is the source of
truth; the artifact is a view of it.*

The whiteboard redrawn as Mermaid, which GitHub renders in place. Each diagram is a picture of a fact owned
elsewhere; follow the links for the reasoning and the numbers.

## End-to-end master blueprint (executive view)

The full journey from the current baseline (30 December 2026) through the April gate, 3B and 8B scale-up,
distillation/post-training, and Apache 2.0 public release. Canonical costs come from
[`inventory/cost-estimates.csv`](inventory/cost-estimates.csv); architecture and recipe gates come from
[ADR 0004](adr/0004-training-framework.md), [ADR 0005](adr/0005-architecture-and-size-ladder.md),
[ADR 0006](adr/0006-prototype-mix-and-april-gate.md), and [architecture-benchmark.md](architecture-benchmark.md).

```mermaid
flowchart TD
    subgraph S0["STAGE 0 · DONE BASELINE (YOU ARE HERE — 30 Dec 2026)"]
        DONE["F0–F2 scaffold, provenance & CI · D0/D2/S1 5-stage pipeline, para dedup & HTML/PDF extract<br/>T0/T1/X2 6 tokenizers gated + bpe-96k-ro70 provisionally frozen (5x 150M H100 runs; X3 running)<br/>M1–M6 nanotron + QK-norm + Qwen3ForCausalLM parity + cooldown/scaling fit + LM-head costs<br/>E0–E3/E8–E10 ro_bpb, 100 grammar pairs, diacritics probe, gate table, serving efficiency · R1–R3 + export/ · 520+ tests"]
    end

    subgraph S1["STAGE 1 · PARALLEL FOUNDATIONS: DATA, EVAL & INFRA (Jan–Feb 2027)"]
        direction LR
        D_TRK["Data & Licences (S1–S6, D1–D6) · CPU / Slurm<br/>S1 trafilatura + docling PDFs (diacritic check)<br/>S2/S3 institutional crawl (laws, M.Of., Parliament)<br/>S4 Exp 1 at scale: FineWeb-2 + HPLT + CulturaX + FuLG + FinePDFs-Edu<br/>D1 gold-set calibration · D2 para dedup · D4 quality classifier (≥30B Ro)<br/>D5 diacritic restoration (tagger vs ByT5, DER/WDER) · D6 extended PII · S5 non-Ro 1B · S6 licences"]
        E_TRK["Native Eval & Baselines (E3–E9, X7) · ~150–300 H100h ($375–$1.2k)<br/>E3 100 grammar minimal pairs · E4 GRILE, RoMath, WWTBM-Ro<br/>E5 ~200 private fresh questions · E6 OpenLLM-Ro + GMTW-Ro<br/>E7 decontamination ON (13-word + diacritic-folded) · E8 gen DER/WDER + ASCII probe<br/>X7 score Neurograf 560M/1.5B, RoBaseLM-S/M, LLMic-3B, EuroLLM-9B / Qwen3-8B"]
        I_TRK["Governance, CI & Compute (F2–F3, M5–M6)<br/>20 Jan strategy sign-off · 31 Jan bridge GPUs + EuroHPC app (UTCN)<br/>F2 CI + ruff + LICENSE/NOTICE · M5 cooldown scaling fit · M6 LM-head cost<br/>Feb: start native Romanian post-training seed collection"]
    end

    subgraph S2["STAGE 2 · PROTOTYPE EXPERIMENTS & 1B LADDER (Feb–Apr 2027 · Total 500–1,000 H100h / $1.25k–$4k typ.)"]
        direction TB
        EXP150["150M Ablations (12Lx1024d · 142M body / 240M tied · 3B tok · ~6h body / ~9–12h total per arm)<br/>X3 Ro share 30/40/50% (~18h) · X4 Diacritics keep/drop/restore 100% vs 85–90% natural (~18h)<br/>X9 Recipe: WSD decay→0 / 1-sqrt + --exclude-embed-wd (~12–18h) · X8 opt. Muon (~35h)"]
        TOK500["Milestone B · Final Tokenizer Freeze (T3 → R4) & 500M Confirmation (X5)<br/>Fix tokenizer/train.py quotas (~65% Ro w/ wiki+legal+FinePDFs-Edu, 20% En, 10% code, 5% math)<br/>X5 500M (20Lx1536d · 503M body / 651M tied · 10B tok · ~21h/run · 40–85h total · ≥1B unique Ro)<br/>Public tokenizer release R4"]
        RUN1B["Milestone C & D · 1B Prototype Run (X6 → E9 → R5–R7)<br/>22Lx2048d · 1.00B body / 1.20B tied · 20B tokens (~8B Ro; 90% main / 10% anneal)<br/>~84 H100h ($210–$336) + M5 cooldown branches · E9 paired-bootstrap table · 1B base + smoke chat"]
        EXP150 --> TOK500 --> RUN1B
    end

    G1{"GATE 1 · APRIL GATE (End Apr 2027 · ADR 0006)<br/>1. 1B native suite 95% bootstrap LB > -3 pts vs interp. Neurograf 560M–1.5B (post-decay)<br/>2. Tokenizer ≥20% fewer tokens vs Llama 3, Gemma 3, EuroLLM-9B on curated Ro<br/>3. ≥30B quality Ro tokens available<br/>4. Scale compute allocated"}

    subgraph S3["STAGE 3 · SCALE-UP FRAMEWORK, 3B MODEL & 8B CPT YARDSTICK (May–Jun 2027)"]
        direction LR
        U12_3B["From-Scratch 3B (U1, U2)<br/>U1 Port to Megatron Core (NVIDIA, uP ≥0.17) OR TorchTitan (AMD MI300X, FSDP2+FP8)<br/>U2 Pick 3b-deep (36x2048, 16Q/4KV, 3.01B tied) vs 3b-balanced (28x3072, 24Q/8KV, 3.11B tied)<br/>Enable z_loss=1e-4 · Pretrain 60B–300B tok (24B–120B Ro, ≤4 ep) · 760–3,800 H100h ($1.9k–$15.2k / EuroHPC)<br/>Mid-train: YaRN context 4k → 8k–32k+ + reasoning traces"]
        U3_CPT["8B CPT Yardstick (U3 · Mandatory before 8B; or Direction B main line)<br/>Adapt open ~8B base (Apertus-8B / EuroLLM-9B / Qwen3-8B) on our mix<br/>~100B tokens · ~3,400 H100h · Score base AND instruct in our harness"]
    end

    G2{"GATE 2 · 8B GO / NO-GO GATE (Mid-2027)<br/>1. Cooldown scaling curve (150M→500M→1B→3B) predicts beating U3 adapted 8B (base BPB + native suite)<br/>2. ≥40B–100B unique quality Ro tokens (≤4 epochs)<br/>3. EuroHPC AI for Science allocation secured (64–128 GPUs)"}

    subgraph S4["STAGE 4 · FLAGSHIP 8B FOUNDATION MODEL (H2 2027 · All tiers < 10^23 FLOP EU AI Act mark)"]
        RUN8B["8B Pretraining & Mid-Training (U2 · Qwen3ForCausalLM isomorphic · TP+PP · z_loss=1e-4)<br/>Pick 8b (32x4096, FFN 14336, 7.77B untied) vs 8b-deep (36x4096, FFN 12288, 7.73B untied) · 32Q/8KV<br/>Min: 160B tok (64B Ro) · 5,400 H100h ($21.6k–$43.2k)<br/>Mid: 375B tok (150B Ro · 8d @ 64 GPUs) · 12,600 H100h ($50.4k–$100.8k)<br/>Modern: 1T tok (400B Ro · 11d @ 128 GPUs · 4.8e22 FLOP) · 34,000 H100h ($136k–$272k; EuroHPC = $0 cash)<br/>Mid-train: YaRN 8k → 32k–64k (NoPE/SWA only if ≥64k–128k required) + top-tier anneal + reasoning traces<br/>Stability fallback: Peri-LN / Post-Norm only if spikes persist despite QK-norm + z_loss + uP"]
    end

    subgraph S5["STAGE 5 · DISTILLATION, POST-TRAINING, SAFETY & PUBLIC RELEASE (U4, R5–R8 · Per size: 1B / 3B / 8B)"]
        direction LR
        SYNTH["Native + Distilled Data (Licensed Teachers Only)<br/>Native Ro seeds + synthetic expansion & reasoning traces<br/>Approved Apache-2.0 / MIT teachers: Gemma 4, DeepSeek-R1, gpt-oss-120b<br/>NEVER Llama or Gemma ≤3 · Native-speaker review"]
        POST["Post-Training Stack (U4)<br/>1. SFT (Axolotl/TRL: Ro chat, tools, RAG, code)<br/>2. DPO + mandatory GMTW-Ro regression check<br/>3. RLVR / GRPO (verl: math, code tests, runnable tools, Ro grammar & diacritics → Reasoning)<br/>4. 8B Domain Adapters (Law, Medicine, Public Admin)"]
        REL["Safety, Domain Eval, Quantization & Release (rai-llm · Apache 2.0)<br/>Two-axis Safety x Utility (rai-eval-sec / ro_injection) + CNP memorisation probe<br/>Domain eval (RO-FIN-LLM pattern: closed-book vs RAG, legal citations, validity dates)<br/>Quantize FP8, AWQ int4, GGUF Q4–Q6 + post-quant diacritic check<br/>Release Base + Instruct + Reasoning (Qwen3ForCausalLM → vLLM, SGLang, llama.cpp)<br/>R5 datasheets + EU AI Act Art. 53 · R6 leaderboard · R7 step-n branches · R8 cleaned corpus"]
        SYNTH --> POST --> REL
    end

    Y2["Year 2 (Optional)<br/>Add vision encoder + GUI trajectories → Computer Use (OSWorld-Verified / WebVoyager)"]

    DONE --> D_TRK
    DONE --> E_TRK
    DONE --> I_TRK
    D_TRK --> EXP150
    E_TRK --> EXP150
    I_TRK --> EXP150
    D_TRK --> TOK500
    E_TRK --> RUN1B
    RUN1B --> G1
    G1 -->|"Pass (Dir A or C)"| U12_3B
    G1 -->|"Fail data/compute (Dir B) · or parallel (Dir C)"| U3_CPT
    U12_3B --> G2
    U3_CPT --> G2
    G2 -->|"Pass"| RUN8B
    G2 -->|"No-go: ship adapted 8B + 3B"| SYNTH
    U12_3B -.->|"3B Instruct + Reasoning"| SYNTH
    U3_CPT -.->|"Dir B release"| SYNTH
    RUN8B --> SYNTH
    REL -.-> Y2

    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef proto fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef gate fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef scale fill:#f3e8ff,stroke:#7c3aed,color:#3b0764
    classDef rel fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef opt fill:#f3f4f6,stroke:#9ca3af,stroke-dasharray:4 3,color:#374151
    class DONE done
    class D_TRK,E_TRK,I_TRK,EXP150,TOK500,RUN1B proto
    class G1,G2 gate
    class U12_3B,U3_CPT,RUN8B scale
    class SYNTH,POST,REL rel
    class Y2 opt
```

### Canonical budget, token, and compute summary

| Stage / Model | Non-emb / Total (96k) | Tokens (Ro share @ 40%) | Unique Ro Needed (≤4 ep) | H100-hours (body) | Cheap ($2.50/h) | Typical ($4/h) | Cluster ($8/h) | Funding Route |
|---|---|---|---|---:|---:|---:|---:|---|
| `150M` (single run) | 142M / 240M tied | 3B (1.2B Ro) | ~0.6B (2 passes) | ~6 (9–12 w/ LM head) | $15 | $24 | $48 | Bridge / Cloud |
| `500M` (single run) | 503M / 651M tied | 10B (4B Ro) | ≥1B | ~21 | $53 | $84 | $168 | Bridge / Cloud |
| `1B` (April prototype) | 1.00B / 1.20B tied | 20B (~8B Ro) | ≥2B (cleanest tier) | ~84 | $210 | $336 | $672 | Bridge / Cloud |
| **Whole prototype phase** | 150M–1B + baselines + reruns | — | ≥30B (April gate bar) | **500–1,000** | **$1,250–$2,500** | **$2,000–$4,000** | **$4,000–$8,000** | Bridge / Cloud |
| `3B` minimum | 2.81B / 3.01B–3.11B tied | 60B (24B Ro) | ≥6B | 760 | $1,900 | $3,040 | $6,080 | Credits / EuroHPC Dev |
| `3B` longer | 2.81B / 3.01B–3.11B tied | 300B (120B Ro) | ≥30B | 3,800 | $9,500 | $15,200 | $30,400 | EuroHPC Benchmark/Dev |
| `8B` CPT yardstick (`U3`) | ~8B open base | ~100B | ≥25B | ~3,400 | $8,500 | $13,600 | $27,200 | EuroHPC |
| `8B` minimum | 6.95B–6.98B / 7.73B–7.77B untied | 160B (64B Ro) | ≥16B | 5,400 | $13,500 | $21,600 | $43,200 | EuroHPC AI for Science |
| `8B` mid-length | 6.95B–6.98B / 7.73B–7.77B untied | 375B (150B Ro) | ≥40B | 12,600 | $31,500 | $50,400 | $100,800 | EuroHPC (8d @ 64 GPUs) |
| `8B` modern (`4.8e22` FLOP) | 6.95B–6.98B / 7.73B–7.77B untied | 1T (400B Ro) | ≥100B | 34,000 | $85,000 | $136,000 | $272,000 | EuroHPC (11d @ 128 GPUs) |

Exact figures are generated by [`tools/costs.py`](../tools/costs.py) into [`inventory/cost-estimates.csv`](inventory/cost-estimates.csv); real runs add 20–50% margin for restarts, cooldown branches, and evaluation.

## End-to-end dependency graph (granular per-ID view)

Every individual roadmap ID (`F0–F5`, `D0–D6`, `S1–S7`, `T0–T4`, `E0–E10`, `M1–M6`, `X1–X9`, `R1–R8`, `U1–U4`), milestone (`A–E`), and gate from [roadmap.md](roadmap.md).

```mermaid
flowchart TD
    subgraph P0["Phase 0 · Foundation"]
        F0["F0 Scaffold (done)"]
        F1["F1 Run provenance (done)"]
        F2["F2 CI, ruff, LICENSE/NOTICE (done)"]
        F3["F3 Typing & structured logging"]
        F4["F4 Mutation testing (opt)"]
        F5["F5 Spec Kit upkeep"]
        F0 --> F1 --> F3
        F2 --> F3
        F2 -.-> F4
    end

    subgraph P12["Phases 1–2 · Data Pipeline & Sources"]
        D0["D0 Pipeline core (done)"]
        S1["S1 HTML/PDF extract + diacritic check (done)"]
        S2["S2 Institutional crawl"]
        S3["S3 Institutional on + legal gate rerun"]
        D1["D1 Gold set & filter calibration"]
        D2["D2 Para dedup & legal boilerplate (done)"]
        D3["D3 Slurm cluster execution"]
        S4["S4 / X1 Exp 1 at scale (FineWeb-2, HPLT, CulturaX, FuLG, FinePDFs)"]
        D4["D4 Quality classifier & tiers (≥30B Ro)"]
        D5["D5 Diacritic restoration (tagger vs ByT5 · DER/WDER/SentAcc · MEID synth)"]
        D6["D6 Extended PII (IBAN/IDs)"]
        S5["S5 Non-Ro sources (150M done; 1B planned)"]
        S6["S6 Licence register (verified: true)"]
        S7["S7 Mix builder (150M done; 1B planned)"]
        S1 --> S2 --> S3
        S2 --> D2
        S2 --> D6 --> S3
        F1 --> D1 --> D4
        D1 --> D6
        F1 --> D3 --> S4 --> D4
        F1 --> D5
        S4 --> S7
        S5 --> S7
        D4 --> S7
    end

    subgraph P3["Phase 3 · Tokenizer"]
        T0["T0 6 candidates + gate (done)"]
        T1["T1 Close spec 001 (done)"]
        T2["T2 Vocab choice: X2 96k prov. → X5 confirm"]
        T3["T3 Freeze (prov. done; fix quotas before final)"]
        T4["T4 Unigram & affix diag (opt)"]
        D0 --> T0 --> T1 --> T3
        T2 --> T3
        T0 -.-> T4
    end

    subgraph P4["Phase 4 · Evaluation"]
        E0["E0 Runner & EN suites (done)"]
        E1["E1 Eval provenance & byte-norm MC (done)"]
        E2["E2 ro_bpb evaluator (done)"]
        E3["E3 100 grammar minimal pairs (done)"]
        E4["E4 GRILE, RoMath, WWTBM-Ro"]
        E5["E5 ~200 private fresh questions"]
        E6["E6 OpenLLM-Ro & GMTW-Ro"]
        E7["E7 Decontamination ON (13w + folded)"]
        E8["E8 Gen diacritics (DER/WDER + non-ambiguous ASCII probe) (done)"]
        E9["E9 Gate comparison & paired bootstrap (done)"]
        E10["E10 Serving efficiency & KV benchmark (done)"]
        F1 --> E1 --> E2
        E1 --> E10
        M1 --> E10
        E1 --> E3 --> E7
        E1 --> E4 --> E7
        E1 --> E5 --> E7
        E1 --> E6
        E1 --> E8
        D5 --> E8
        E4 --> E9
        E5 --> E9
    end

    subgraph P5["Phase 5 · Training Infra"]
        M1["M1 Shapes & nanotron+QK-norm (done)"]
        M2["M2 Tokenized shards (done)"]
        M3["M3 Launch & manifest (done)"]
        M4["M4 nanotron → Qwen3ForCausalLM parity (done)"]
        M5["M5 Cooldown branches & scaling fit (done)"]
        M6["M6 Output-layer FLOPs in costs.py (done)"]
        F1 --> M1 --> M2 --> M3
        M1 --> M4
        M1 --> M6
        M3 --> M5
        M4 --> M5
        E2 --> M5
    end

    MA{{"Milestone A · First 150M scored (done)"}}
    MB{{"Milestone B · Vocab frozen"}}
    MC{{"Milestone C · 1B mix frozen"}}
    MD{{"Milestone D · 1B trained & scored"}}
    ME{{"Milestone E · Public prototype released"}}

    subgraph P6["Phase 6 · Prototype Experiments"]
        X2["X2 Vocab at 150M → bpe-96k-ro70 (done)"]
        X3["X3 Ro share 30/40/50% at 150M (~18h)"]
        X4["X4 Diacritics keep/drop/restore 100% vs 85–90% (~18h)"]
        X9["X9 Recipe: WSD→0 / 1-sqrt + no-emb-WD (~12–18h)"]
        X8["X8 Muon vs AdamW (~35h, opt)"]
        X5["X5 500M confirmation (40–85h)"]
        X6["X6 1B prototype run, 20B tok (~84h)"]
        X7["X7 Baselines in harness (Neurograf, RoBaseLM-S/M, LLMic, EuroLLM · ~150–300h)"]
        MA --> X2 --> X5
        MA --> X3 --> X5
        MA --> X4 --> X5
        X2 --> X9 --> X5
        M3 -.-> X8
        D5 --> X4
        E8 --> X4
        S7 --> X3
        S7 --> X4
        S4 --> X5
        X5 --> T2
        T3 --> MB --> MC
        S7 --> MC
        E7 --> MC
        MC --> X6 --> MD
        X5 --> X6
        M5 --> X6
        E2 --> X7 --> MD
        E4 --> X7
        E5 --> X7
        E9 --> MD
    end

    M3 --> MA
    M4 --> MA
    E2 --> MA
    S5 --> MA

    subgraph P7["Phase 7 · Prototype Release"]
        R1["R1 Hub layout (done)"]
        R2["R2 Card generator (done)"]
        R3["R3 Publish & sync CLI (done)"]
        R4["R4 Tokenizer release (priv done; pub after B+S6)"]
        R5["R5 Data docs & EU AI Act summary"]
        R6["R6 Results & Ro task datasets"]
        R7["R7 1B base release + step-n branches"]
        R8["R8 Cleaned redistributable corpus"]
        R1 --> R3
        R2 --> R3
        T3 --> R4
        F2 --> R4
        S6 --> R4
        MC --> R5
        S6 --> R5 --> R8
        E9 --> R6
        X6 --> R7
        S6 --> R7
        R4 --> ME
        R5 --> ME
        R6 --> ME
        R7 --> ME
        R8 --> ME
    end

    G1{"APRIL GATE (ADR 0006)"}
    G2{"8B GO / NO-GO GATE"}

    subgraph P8["Phase 8 · Scale-Up, Post-Training & Flagship Release"]
        U1["U1 Framework port: Megatron Core (NV) or TorchTitan (AMD)"]
        U2_3B["U2 (3B) 3b-deep vs 3b-balanced (tied) · 60B–300B tok · YaRN mid-train"]
        U3["U3 8B CPT yardstick (~100B tok, ~3,400h · base + instruct)"]
        U2_8B["U2 (8B) 8b vs 8b-deep (untied) · 160B–1T tok · z_loss · YaRN mid-train"]
        U4["U4 Post-training & Distillation: Licensed teachers (Gemma 4, R1, gpt-oss-120b) → SFT → DPO (GMTW-Ro) → GRPO (verl) → Safety & RO-FIN-LLM Domain Eval → Quant → Release"]
        MD --> G1
        G1 -->|"Dir A / C"| U1 --> U2_3B --> G2
        G1 -->|"Dir B / C"| U3 --> G2
        G2 -->|"Curve beats U3 + ≥40–100B Ro + EuroHPC"| U2_8B --> U4
        U2_3B -.-> U4
        U3 -.-> U4
        E6 --> U4
    end

    classDef done fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef prog fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef ms fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef scale fill:#f3e8ff,stroke:#7c3aed,color:#3b0764
    classDef opt fill:#f3f4f6,stroke:#9ca3af,stroke-dasharray:4 3,color:#374151
    class F0,F1,F2,D0,D2,S1,T0,T1,E0,E1,E2,E3,E8,E9,E10,M1,M2,M3,M4,M5,M6,MA,X2,R1,R2,R3 done
    class F3,F5,S2,S3,S4,S5,S6,S7,D1,D3,D4,D5,D6,T2,T3,E4,E5,E6,E7,X3,X4,X5,X6,X7,X9,R4,R5,R6,R7,R8 prog
    class MB,MC,MD,ME,G1,G2 ms
    class U1,U2_3B,U3,U2_8B,U4 scale
    class F4,T4,X8 opt
```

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

Raw web and institutional text passes nine steps (including optional `D5` diacritic restoration, ablated in `X4`) and ends as a frozen training mix.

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
    X9["9. Diacritic restoration (D5 · tested in X4)<br/>fast tagger on ~21–27% nearly_diacritic_free slice<br/>(invariant: existing diacritics untouched; no cloned duplicates)"]
    MIX["Frozen prototype mix<br/>~20B tokens, ~40% Romanian<br/>rest English educational text, code, maths"]
    SRC --> X1 --> X2 --> X3 --> X4 --> X5 --> X6 --> X7 --> X8 --> X9 --> MIX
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
