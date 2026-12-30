# ADR 0002: Own byte-level BPE tokenizer

Status: proposed (for 20 January 2027)

## Decision
Train our own **byte-level BPE** with Hugging Face `tokenizers`:

- Normaliser: Unicode NFC; cedilla ş/ţ/Ş/Ţ → comma-below ș/ț/Ș/Ț. Never lowercase, never strip diacritics.
  Cedilla marks stacked on a ş become comma-below marks too (`rai.text.normalize`), so the output stays NFC
  and normalising twice changes nothing; the tokenizer repeats NFC and the mapping twice, which gives the
  same text on real input and changes nothing on text the pipeline has normalised.
- Pre-tokeniser: Llama-3-style regex without English contractions; **digits split one by one**; then byte level.
- **128 special tokens with fixed IDs 0–127**, named now because a frozen tokenizer is hard to change
  (`src/rai/tokenization.py`, pinned by `tests/test_tokenizer.py`):
  - document: `<|begin_of_text|>`, `<|end_of_text|>`, `<|pad|>`
  - chat (ChatML): `<|im_start|>`, `<|im_end|>`; roles stay plain text
  - tools: `<tools>`, `</tools>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`
  - reasoning: `<think>`, `</think>`
  - code: fill-in-the-middle (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`),
    `<|repo_name|>`, `<|file_sep|>`
  - vision placeholders for year 2: `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`
  - `<|reserved_0|>` … `<|reserved_105|>` for anything unforeseen
- A chat template (`src/rai/chat_template.jinja`) ships with every tokenizer: ChatML with tool
  definitions, tool calls, tool responses and reasoning traces.
- Vocabulary chosen by experiment: 64k, 96k and 128k, trained on a sample with **45–50% Romanian**
  by characters.
- Candidates are compared at **equal non-embedding parameters** (the same model body, tied embeddings,
  ADR 0005), judged by bits per byte, which does not depend on the tokenizer, and by characters per
  token (`tokenizer/chars_per_token.py`). The 150M result is confirmed at 500M (experiment 5 in the
  [plan](../plan/prototype-2027.md)).
- The vocabulary is chosen for the target sizes (1B–8B), not for 150M. If 150M and 500M disagree,
  500M decides.
- **Tie-break:** among the candidates that pass the gate, take the **smallest vocabulary whose bits per
  byte is within noise of the best**: the 95% paired-bootstrap interval of the difference (resampling
  held-out documents, per domain) includes zero, or the difference is smaller than the spread between
  two seeds of the same run. A larger vocabulary has to earn its cost: the output layer is computed at
  every token, and going from 64k to 128k adds roughly 25–45% compute at 500M
  ([inventory](../inventory/README.md)).
- **Gate** (wording confirmed 28 December 2026, spec 001 T029)**:** at least 20% fewer tokens than **each** of Llama 3, Gemma 3 and EuroLLM-9B's tokenizer (the
  open multilingual baseline) on the curated set: held-out Wikipedia, legal text and books, pooled and
  weighted by tokens, measured with `tokenizer/chars_per_token.py`. All three domains must be present:
  if one is missing, every candidate fails. The 20% bar is on the point estimate of the reduction. The
  95% paired-bootstrap interval (over documents, 1,000 resamples) is reported, not gated. A candidate
  also fails if any held-out document, in any domain, does not round-trip, or if a domain loses any diacritic. A
  report built with `--max-docs`, other baselines or another bar is marked "not for the gate". Web
  text is reported separately and not gated. Neurograf's 80k tokenizer is reported as a reference, not
  a target. The report also scores the curated set with runs of spaces collapsed, reported and not
  gated: the legal text's space-aligned tables cost a tokenizer without whitespace-run tokens one token
  per space. With them collapsed, the candidates are within 2% of Neurograf on Romanian (64k is about 5%
  behind), so any claimed tokenizer lead over Neurograf is English and layout, not Romanian prose.
- **Legal text, for now:** until the institutional crawl exists, the curated set's legal text is
  Romanian Wikisource's legislation (constitutions, laws, EU treaties, the Chamber's rules; 132
  pages), and books are the rest of Wikisource, so no page counts twice. This is provisional: the
  institutional source replaces it when it lands, and the gate is rerun.

## Why
- Byte level means no character is ever unknown.
- Neurograf's 80k tokenizer reaches 4.33 characters per token on Romanian against 3.22 for Llama 3.
  Against the original Gemma tokenizer (Table 1's 256k row; Gemma 3's must be measured) it is only
  about 18% fewer tokens on lightly curated text (4.33 vs 3.56) and about 28%
  on heavily curated text (4.42 vs 3.17) ([Neurograf, Table 1](https://arxiv.org/abs/2610.13134)): even a
  Romanian-first tokenizer does not clear 20% against every baseline on every text, so the bar is
  measured on the curated set and Neurograf is a reference, not a target. An English vocabulary loses most on legal
  text and books: 61.8% and 58.8% of native efficiency, against 71.8% on web text
  ([Neurograf, Section 3.7](https://arxiv.org/abs/2610.13134)), hence the curated set.
- Diacritics cost bytes: Romanian takes 1.035 bytes per character in UTF-8, against 1.004 for English
  ([Neurograf, Section 3.2](https://arxiv.org/abs/2610.13134)), so normalisation (NFC, cedilla →
  comma-below) runs before tokenizer training.
- Compression gains shrink with vocabulary size: monolingual [RoBaseLM](https://doi.org/10.3390/ai7020061)
  goes from 1.47 to 1.40 tokens per word between 32k and 50k. Between 64k and 128k, downstream scores
  and embedding cost decide, not compression alone.
- LLMic's fertility (1.38 tokens per word) is not a comparison point: its tokenizer is uncased and
  strips diacritics.
- At 150M, embeddings dominate the model: Neurograf's untied 80k embeddings are about 77% of its 160M
  model ([Neurograf, Section 3.8](https://arxiv.org/abs/2610.13134)). Comparing vocabularies at equal
  total parameters would mostly measure the embedding share, so we hold the body fixed and confirm at 500M.
- Romanian needs about 1.8 times English's vocabulary in the low-frequency tail
  ([Neurograf, Table 7](https://arxiv.org/abs/2610.13134)) and matches English in characters per token
  only near 570k ([Neurograf, Section 3.3](https://arxiv.org/abs/2610.13134)): larger vocabularies keep
  paying off, which favours choosing for the target sizes.
- Extending a foreign tokenizer gave no downstream gain at 1B (Purason et al.).
- LLMic stripped case and diacritics and cannot write correct Romanian.
- Every capability added after pretraining (chat, tools, reasoning, code infilling) needs its markers.
  Reserving them now avoids resizing embeddings and retraining the tokenizer later. ChatML is the
  format most open tooling already supports.

## Open items
- **Provisional choice recorded (30 December 2026):** Experiment 2 at 150M (5 runs across 2 seeds; [reports/exp2/bpb.md](../../reports/exp2/bpb.md)) selected **`bpe-96k-ro70`** (`rule_branch: all_three`, `split: false`, `needs_team_ratification: false`), provisionally frozen in `tokenizer/frozen/bpe-96k-ro70/`. Note that the marginal 64k→128k compute overhead is ~+16% per token (+9.6% iso-data) at 500M and ~+11% (+4.8% iso-data) at 1B (the 25–45% figure above was total LM-head/body ratio). Experiment 5 at 500M will test at least the top-2 vocabularies (`96k` vs `128k`) before final freeze.
- **Before `final` / public tokenizer freeze (Experiment 5):** fix sequential source exhaustion in `tokenizer/train.py`. In the current `bpe-{64,96,128}k-ro70` candidates (`manifest.json`), reading `corpora/other_full/` in alphabetical order filled the 30% non-Romanian budget (`600M` chars) from `code` (`326.9M`, 16.3%) and `en_edu` (`272.5M`, 13.6%), leaving **`maths` at `0` chars (0.0%)**, while the 70% Romanian share came solely from `outputs/full/capped/` web text (**0% Wikipedia / legal / books**). Single-digit splitting makes these candidates sufficient for Experiment 2's provisional vocab-size screen (`maths` and `code` are scored as guardrails in `eval/bpb.py`), but before freezing the `final` public tokenizer (when S4 `ro_institutional` and ADR 0007 licence verification land), update `tokenizer/train.py` to enforce explicit per-source character quotas (target ~65% Romanian mixing web + wiki/legal/institutional/`finepdfs-edu`, ~20% English, ~10% code, ~5% maths/LaTeX) and re-run the compression gate.
- Done in [spec 001](../../specs/001-tokenizer-candidates/): the script and language filter on the
  tokenizer sample, and the 70% Romanian arm (`tokenizer/train.py --ro-share 0.7`).
- Done on 28 December 2026: the obsolete `bpe-64k`, `bpe-96k` and `bpe-128k`, which carried the
  earlier one-round normaliser, are deleted from `artifacts/tokenizers/`. The spec 001 candidates
  (`bpe-*-ro48`, `bpe-*-ro70`) carry the two-round normaliser (manifests record commit `6860cc1`).
- When pretraining data is tokenized, literal special-token strings in raw text (a web page that
  contains `<think>`) must be encoded as ordinary text, not as the special token.
- Optional: a Unigram arm with a suffix-alignment metric. In
  [TF3-RO](https://doi.org/10.48550/arXiv.2601.10410) Unigram gives about 11% longer sequences, and its
  better morphology rests on manual inspection only, so byte-level BPE stays the default.
- Optional diagnostic: at which vocabulary size inflectional and derivational affixes enter the
  vocabulary ([Neurograf, Section 3.5](https://arxiv.org/abs/2610.13134)).

## Reopen if
- The tie-break leaves two candidates apart on different domains (one better on web, the other on
  legal text or books): the team decides, weighing the curated domains first.
- The April gate's tokenizer criterion fails: at least 20% fewer tokens than each of Llama 3, Gemma 3
  and EuroLLM-9B's tokenizer on the curated set.
- The institutional crawl lands: legal text in the curated set moves from Wikisource legislation to
  the institutional source, and the gate is rerun on every candidate.
