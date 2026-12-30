# The Romanian LLM: the story so far

*Ported from [The Romanian LLM: the story so far](https://claude.ai/artifact/A8qrGv9paUCbrTQq9e5vsD) on 27 December 2026. This file is the source of truth; the artifact is a view of it.*

The plain-English version for newcomers. The full plan is in [strategy.md](strategy.md), the prototype
in [plan/prototype-2027.md](plan/prototype-2027.md), the end-to-end visual blueprints in
[diagrams.md](diagrams.md#end-to-end-master-blueprint-executive-view) and [blueprint.html](blueprint.html),
and every decision with its evidence in [decisions/log.md](decisions/log.md).

## What we are trying to do

The goal is a Romanian model that Romania owns: its data, its tokenizer, its training and, in the end,
its weights. Ownership matters because a model built abroad can change its licence, drop Romanian
support or stop being available at any time.

There are two ways to get a Romanian model. The quick way is to take a good open model, about 8 billion
parameters, and keep training it on Romanian text. This is called continued pretraining. The ambitious
way is to train a model from scratch, on our own data, with our own tokenizer.

We stopped treating these as rivals. Instead we describe four steps of ownership, a "sovereignty
ladder". Each step is useful on its own, and each one makes the next possible:

1. **Own the data and the evaluation.** A clean Romanian corpus with every source documented, and tests
   that measure Romanian well.
2. **Own the adaptation.** Continued pretraining of an open model. It gives a strong Romanian model
   quickly, and the yardstick our own models must beat before an 8B run.
3. **Own the tokenizer and the training.** Our own tokenizer, and small models trained from scratch.
4. **Own a foundation model.** A full-size model trained from scratch, with national or European compute.

The prototype phase, February to April, works on steps 1 and 3 and aims to reach step 3. Step 2 can run
alongside if people and GPUs allow, and must be done before an 8B run. Step 4 is decided at the April
gate, on evidence, not on hope.

## What the research found

The research found that Romania already has most of the pieces: open Romanian text, early Romanian
models and Romanian tests. What is missing is one team joining them up.

**There is plenty of Romanian text for a prototype.** Four large open web collections include Romanian
(details and licences in [inventory/data-sources.csv](inventory/data-sources.csv)):

| Source | Romanian size | Licence |
| --- | --- | --- |
| FuLG (`faur-ai/fulg`) | about 150B tokens (verified; 156B in the paper) | ODC-BY |
| HPLT | about 100B tokens (not yet verified) | to check |
| CulturaX | 39.6B tokens | mC4 and OSCAR terms |
| FineWeb-2 | 35.0B words (about 49.6B tokens) | ODC-By |

Added up, with FuLG's paper figure, that is about 345B tokens. But the four overlap heavily, because they all draw on the same web
crawls. After removing the copies, the real figure will be much smaller. Measuring it is one of the
first jobs. On top of the web, there is institutional text: laws, court decisions, Parliament
transcripts and Wikipedia.

**Romanian models already exist, and they are our baselines.** LLMic comes from Politehnica Bucharest,
the team behind FuLG. Neurograf comes from ELI-NP / IFIN-HH. OpenLLM-Ro has built Romanian versions of
open models and a set of Romanian tests. Any new model has to be measured against these.

**Romanian tests exist too.** GRILE tests grammar from national exams, RoMath tests maths, and WWTBM-Ro
tests general knowledge. GMTW-Ro tests whether a model follows instructions grounded in a text. Big
international models are rarely tested this way, and in their training data Romanian is a small share.

**A prototype is affordable.** A small model costs a few GPU-hours to train. The whole prototype phase
needs about 500 to 1,000 hours on an H100 GPU. That is a modest amount for a university, or for a
EuroHPC application.

## The legal position

The EU AI Act has rules for "general-purpose" models, based
on how much compute was used to train them. Continued pretraining of Apertus-8B would use only 0.67% of
that model's original compute. That is far below the one-third mark that EU guidance uses to decide when
changing a model makes you its provider. An 8B model trained from scratch on 375B tokens would use about
1.8 × 10²² operations, and even on 1T tokens about 4.8 × 10²². Both are below the 10²³ mark at which a
model is presumed to be general-purpose. Neither path triggers the heaviest obligations. This is our
reading of the rules, not legal advice.

## The tech stack, in plain words

A language model is built in five layers, plus a final step that makes it useful. Each one feeds the
next: clean text, then a way to cut it into pieces, then training, then testing, then serving it to
people. The diagram is in [diagrams.md](diagrams.md).

**1. Cleaning the data.** Raw web text is messy. A pipeline built with datatrove
([ADR 0001](adr/0001-data-pipeline.md)) takes it through eight steps:

1. Pull the text out of web pages (trafilatura) and PDFs (docling), checking that letters like ă, î, ș
   and ț survive.
2. Keep only Romanian, using a language detector called GlotLID.
3. Remove copies across all four sources, using a technique called MinHash.
4. Drop debris lines (menus, cookie notices, digit tables, link lists), then filter out junk with the
   same rules FineWeb-2 uses, tuned for Romanian.
5. Score each document's quality with a small classifier, keeping a lightly filtered slice for variety.
6. Remove any document that shares a 13-word passage with a test question, so test scores stay honest.
7. Remove personal data, above all CNPs (personal identification numbers) in court and administrative
   text.
8. Cap each website at 1% of the text, so a few large sites do not dominate.

The result is a frozen mix of about 20B tokens, about 40% Romanian. The rest is English educational
text, code and maths, which help a model reason ([configs/mix/prototype.yaml](../configs/mix/prototype.yaml),
[ADR 0006](adr/0006-prototype-mix-and-april-gate.md)).

**2. The tokenizer.** A model reads text as small pieces called tokens. A tokenizer built for English
cuts Romanian words into too many pieces, which makes training slower and the model weaker. We will
build our own, using byte-level BPE, the method most modern models use ([ADR 0002](adr/0002-tokenizer.md)).
We will test three vocabulary sizes: 64k, 96k and 128k, trained on a sample that is 45–50% Romanian,
the rest English educational text, code and maths. In the smallest test model the vocabulary takes up
most of the model, so the sizes are compared on models with the same core, and the winner is checked
again on a larger model. The choice is made for the 1B to 8B models we aim for, not for the smallest
one. We also plan to filter stray text in other languages and scripts out of the sample. It keeps upper and lower case and every diacritic.
It also fixes an old problem: ş and ţ written with a cedilla are turned into the correct comma-below ș
and ț. And it sets aside special tokens now, for chat, tool calls and reasoning, because a tokenizer is
hard to change once a model is trained on it. It passes if it needs at least 20% fewer tokens than each of
three other tokenizers (those of Llama 3, Gemma 3 and EuroLLM-9B) on carefully edited Romanian:
Wikipedia, legal text and books.

**3. The model and its training.** The model is a standard design, the one used by Llama and most open
models ([ADR 0005](adr/0005-architecture-and-size-ladder.md)). It has well-tested parts with names like
GQA, RoPE, RMSNorm, QK-norm and SwiGLU. Nothing exotic, so any failure points to the data or the
tokenizer, not the design. For the prototype we train with nanotron, which is small and easy to change;
nanochat was the alternative considered ([ADR 0004](adr/0004-training-framework.md)). At full scale we
would use Megatron Core on NVIDIA GPUs, or TorchTitan on AMD GPUs.

**4. Testing.** One shared test harness runs the Romanian tests ([ADR 0003](adr/0003-evaluation.md)):
GRILE, RoMath and WWTBM-Ro for every model, and GMTW-Ro once a model is tuned to follow instructions. We
also write fresh questions after the data is frozen, so we know the model has not seen them during
training. Every model, ours and the baselines, is tested the same way. Each comparison comes with a
range showing how sure we are, and a model is scored only once its training has fully wound down,
because scores taken midway jump around. The smallest models are too small to know many facts, so
they are judged on how well they predict Romanian text and on a short grammar test instead.

**5. Serving.** vLLM serves the model to applications. A GGUF version runs on an ordinary computer, for
institutions that cannot send data to the cloud.

**6. Making it useful.** A freshly trained model only continues text; it is a foundation. Each size then
gets an instruct version that follows requests, and later a reasoning version. The 3B is meant to be a
good Romanian assistant: answering questions, following instructions, using simple tools and working
over Romanian documents. The 8B adds coding help and multi-step tool use. Controlling a computer from
screenshots needs a model that can see, so it waits for a later year. Models like Gemma and Mistral
score higher on English, coding and agents because they train on 40 to 200 times more data or learn
from much larger models. Our aim is to be the best open model at each size for Romanian, and to report
the standard English benchmarks honestly next to theirs.

## The decisions, and why

Each decision below is a proposal for the team, and each comes with its reason. The thresholds are
starting points for discussion on 20 January 2027. The options weighed and the evidence are in
[decisions/log.md](decisions/log.md).

| Decision | Why |
| --- | --- |
| Climb the sovereignty ladder, instead of choosing between adapting and building | Each step is useful on its own, and nothing is wasted if we stop early |
| Use continued pretraining as a yardstick, not the goal | It shows quickly how good a Romanian model can be, so our own models have a fair target |
| Train our own tokenizer | Extending another model's tokenizer showed no gain, and our own one cuts Romanian into fewer pieces |
| Use a standard model design | Failures then point to the data or tokenizer, and the work transfers to larger models |
| Start small: 150M, then 500M, then 1B parameters | Each run costs little, and each one decides the settings for the next |
| Freeze the data mix before training, with every source and licence written down | Results can be repeated, and the model can be released openly without legal doubts |
| Test every model with one shared harness, plus fresh questions | Scores are comparable, and the model cannot have memorised the test |
| UTCN coordinates and applies for EuroHPC compute | One applicant is simpler, and the initiative started there |
| Decide on a full-size model only at the April gate | Large compute is committed on evidence, not on enthusiasm |

## The roadmap

The plan runs in five phases, from forming the team in January to testing a 1B-parameter prototype in
April. It ends in one decision: whether to build a full-size model from scratch. The diagram is in
[diagrams.md](diagrams.md#roadmap-and-april-gate).

1. **Team**, by 10 January 2027: team formed, repository and meetings set up.
2. **Strategy**, by 20 January: strategy agreed, including the gate thresholds.
3. **Resources**, by 31 January: inventory done, EuroHPC application drafted.
4. **Prototype**, February to March: 150M, then 500M, then 1B; tokenizer and mix tested.
5. **Validation**, April: the 1B model tested against the baselines.

The first three phases are about people and resources. The prototype phase is where models get trained.
The April gate turns its results into a decision.

The prototype is built up in three sizes. Each one is small enough to be cheap, and each one settles a
question before the next. A 150M model on 3B tokens takes about 6 H100-hours and makes a first choice of
tokenizer and data mix. A 500M model on 10B tokens takes about 21 and confirms those choices. The 1B model
on 20B tokens takes about 84 and is the one judged at the April gate. Before repeats, all the
experiments come to about 360 to 560 H100-hours; with repeats and testing, about 500 to 1,000. These are estimates, based on a standard formula and on
a GPU running at 40% of its peak speed (12% for the 150M model, which is too small to keep a GPU busy);
the exact figures are in
[inventory/cost-estimates.csv](inventory/cost-estimates.csv), and the experiments in
[plan/prototype-2027.md](plan/prototype-2027.md).

**At the April gate**, the 1B model is compared with Neurograf, a family of Romanian models trained from
scratch: its 560M and 1.5B models, tested in our harness and scaled to our model's size. We go on to a
full-size model from scratch (A) only if all four conditions hold: we can say with 95% confidence that
the 1B model is no more than 3 points behind that reference; the tokenizer needs at least 20% fewer
tokens than each of the three other tokenizers on carefully edited Romanian; there are at least 30B tokens of quality Romanian text; and compute is allocated.
Otherwise we adapt a larger open model (B), or do both side by side (C). Either way, the data, the tests
and the tokenizer stay ours. The bar is high on purpose: Neurograf trained on 131B Romanian tokens, our 1B on about 8B. The
thresholds are set in [ADR 0006](adr/0006-prototype-mix-and-april-gate.md).

**After April**, if the gate says yes, the model grows in two steps. A 3B model comes around May–June
2027, to check that the recipe still works as the model gets bigger. A model of about 8B comes in the
second half of 2027, the size that useful work like legal question-answering needs. The 8B step goes
ahead only if the smaller runs predict it will beat an 8B model adapted from an existing one. The
prediction uses short wind-down runs branched from the smaller models, so it is based on finished
models, not half-trained ones. The limit
here is Romanian text more than GPUs: an 8B model trained properly would read the Romanian data several
times over. The April gate asks for at least 30B quality Romanian tokens, which is enough for 3B; the 8B
step needs about 40B to 100B. Roughly, 3B takes about 760 to 3,800 H100-hours and 8B about 5,400 to
34,000, depending on how long each is trained.

**What it costs.** Renting one H100 GPU costs about $4 an hour at typical prices today. At that price,
the whole prototype phase costs about $2,000 to $4,000, roughly the price of a good laptop. A 3B model
costs about $3,000 to $15,000, depending on how long it is trained. An 8B model costs about $22,000 to
$136,000 at typical prices, and up to about $272,000 at the big-cluster rate it really needs. So the 8B model should be trained on free
EuroHPC time, not paid for in cash. Even so, the biggest cost of the whole project is people's time, not
GPUs.

## What we still need

The biggest gap is GPUs in February. A EuroHPC application takes time to be granted, but the prototype
is meant to start in February. Three ways to bridge that gap (options in
[inventory/compute.csv](inventory/compute.csv)):

- EuroHPC's Benchmark access, which is small and quick to get
- GPUs lent by a partner university or institute
- About $1,000 to $3,000 of rented cloud GPUs, enough for the first small runs

Without any of these, February stays at the smallest, 150M model until GPUs arrive.

**Partners.** We have a candidate for most roles, but nobody has been contacted yet (details in
[inventory/partners.csv](inventory/partners.csv)):

| Role | Candidate |
| --- | --- |
| Coordination and compute application | UTCN |
| Data | Politehnica Bucharest (FuLG, LLMic) |
| Tokenizer and pretraining | ELI-NP / IFIN-HH (Neurograf) |
| Evaluation | University of Bucharest, Politehnica Timișoara, OpenLLM-Ro |
| Governance and legal | still to find |
| Applications and pilots | industry partners, still to find |

**Open questions the prototype will answer:**

- How much Romanian text is left once copies across the four sources are removed?
- Is HPLT really about 100B tokens, and do CulturaX's and HPLT's licences allow release?
- Which vocabulary size works best: 64k, 96k or 128k?
- How much Romanian should the training mix hold? 40% is the starting point.

## What happens next

The next three steps follow the initiative's January dates.

- [ ] **By 10 January 2027:** share these documents with the team, contact the candidate partners and
  open the GitHub repository.
- [ ] **By 20 January 2027:** agree the strategy, including the April gate's four thresholds.
- [ ] **By 31 January 2027:** fill in the resource inventory (data, compute, funding and partners) and
  start the EuroHPC application.

If those land, the first 150M runs can start in February.

---

*Produced by pax@paxdynamics.com, independent researcher.*
