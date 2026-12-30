# Evaluare independentă (Independent Audit & Verification)

Reproductibilitatea și verificarea externă sunt principii de bază ale proiectului **Rai**. Oricine poate audita independent atât **tokenizer-ul înghețat provizoriu** (`bpe-96k-ro70`), cât și **modelele antrenate**, folosind fie seturile publice din repo (`wiki`, `books`, `legal`), fie propriul corpus de test.

---

## 1. Resurse publice disponibile imediat

- **Cod sursă, teste și seturi publice (`wiki`, `books`, `legal`, CC BY-SA 4.0):** `https://github.com/pax-k/rai`
- **Tokenizer înghețat provizoriu (`bpe-96k-ro70`):** [`tokenizer/frozen/bpe-96k-ro70/`](../tokenizer/frozen/bpe-96k-ro70/) (și privat pe Hugging Face la `rai-llm/rai-tokenizer`)
- **Demo live client-side (100% în browser):** `https://huggingface.co/spaces/rai-llm/rai-tokenizer-demo`
- **Rezultate BPB brute, intervale de încredere și leaderboard:**
  - Dataset: `https://huggingface.co/datasets/rai-llm/rai-eval-results`
  - Leaderboard Space: `https://huggingface.co/spaces/rai-llm/ro-leaderboard`
  - Raport Experiment 2: [`reports/exp2/bpb.md`](../reports/exp2/bpb.md)

---

## 2. Acces pentru evaluatori externi

- **Tokenizer:** disponibil direct în repo la `tokenizer/frozen/bpe-96k-ro70/`. Pentru acces direct prin Hugging Face (`rai-llm/rai-tokenizer`), putem invita evaluatorul în organizația `rai-llm` cu rol `read` sau furniza un fine-grained token cu permisiune exclusivă `Read` pe acel repo.
- **Modele (`Qwen3ForCausalLM`):** checkpoint-urile convertite (cu paritate de logit-uri verificată față de antrenarea Nanotron) pot fi puse la dispoziție într-un repo privat Hugging Face pentru rulare în orice harness extern (`eval/bpb.py`, `lm-evaluation-harness`, sau un set privat al evaluatorului).

---

## 3. Verificarea tokenizer-ului (comenzi reproductibile)

### A. Clonare și verificare integritate (SHA-256, 128 special tokens, `AutoTokenizer`)

```bash
git clone https://github.com/pax-k/rai.git && cd rai
uv sync
uv run pytest tests/test_frozen_tokenizer.py -v
```

Verifică:
- hash-ul exact SHA-256 al `tokenizer.json` (`FROZEN_SHA256`),
- maparea fixă a celor 128 de tokeni speciali (`0..127`),
- `encode_raw` (șirurile literale precum `<think>` din text brut nu devin tokeni speciali),
- compatibilitatea `PreTrainedTokenizerFast` (Transformers 4.x/5.x, vLLM).

### B. Reproducerea compresiei pe seturile publice (`wiki`, `books`, `legal`)

Fără aprobare de repo-uri gated (folosind baseline-uri open):

```bash
uv run python tokenizer/chars_per_token.py \
  --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" "legal=eval/tokenizer/legal.jsonl" \
  --tokenizer "tokenizer/frozen/bpe-96k-ro70" \
  --baseline "utter-project/EuroLLM-9B" "Qwen/Qwen2.5-7B" "BSC-LT/salamandra-2b" \
  --markdown /tmp/audit_tokenizer.md

cat /tmp/audit_tokenizer.md
```

Cu cele 3 baseline-uri oficiale ale gate-ului (`meta-llama/Meta-Llama-3-8B`, `google/gemma-3-4b-pt`, `utter-project/EuroLLM-9B` — necesită `hf auth login` și acceptarea licențelor pe Hugging Face):

```bash
uv run python tokenizer/chars_per_token.py \
  --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" "legal=eval/tokenizer/legal.jsonl" \
  --tokenizer "tokenizer/frozen/bpe-96k-ro70" \
  --markdown /tmp/audit_gate.md

cat /tmp/audit_gate.md
```

### C. Evaluare pe un corpus propriu al evaluatorului (`.txt`, `.jsonl` sau `.parquet`)

```bash
uv run python tokenizer/chars_per_token.py \
  --domain "wiki=eval/tokenizer/wiki.jsonl" "books=eval/tokenizer/books.jsonl" "legal=eval/tokenizer/legal.jsonl" "evaluator=/cale/catre/corpus_propriu.txt" \
  --tokenizer "tokenizer/frozen/bpe-96k-ro70" \
  --baseline "utter-project/EuroLLM-9B" "Qwen/Qwen2.5-7B" \
  --markdown /tmp/audit_custom.md

cat /tmp/audit_custom.md
```

### D. Test independent în Python (fără scripturile din repo)

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("tokenizer/frozen/bpe-96k-ro70")  # sau "rai-llm/rai-tokenizer"
text = "Aşa şi aşa: ştiinţă, ţară, învățământ."
ids = tok.encode(text, add_special_tokens=False)
print(f"{len(ids)} tokeni | {len(text) / len(ids):.3f} chars/tok")
print("Decode:", tok.decode(ids))  # verifică normalizarea ş/ţ -> ș/ț și round-trip
```

---

## 4. Verificarea modelelor (BPB și comparație statistică)

Pentru un checkpoint convertit în format Hugging Face (`Qwen3ForCausalLM`):

```bash
# Scorare BPB (window=4096, stride=2048, fără prefix EOS)
uv run --extra eval python eval/bpb.py \
  --model <cale-sau-repo-hf> \
  --out /tmp/audit_bpb

# Reproducerea deciziei statistice (paired bootstrap 10.000 resamples + Holm-Bonferroni)
uv run python eval/compare_bpb.py \
  --arm bpe-64k-ro70=outputs/eval/150m-bpe-64k-ro70-s0/ro_bpb \
  --arm bpe-64k-ro70=outputs/eval/150m-bpe-64k-ro70-s1/ro_bpb \
  --arm bpe-96k-ro70=outputs/eval/150m-bpe-96k-ro70-s0/ro_bpb \
  --arm bpe-96k-ro70=outputs/eval/150m-bpe-96k-ro70-s1/ro_bpb \
  --arm bpe-128k-ro70=outputs/eval/150m-bpe-128k-ro70-s0/ro_bpb \
  --out /tmp/audit_compare
```

*(Seturile `web` și `en` din `artifacts/heldout/` rămân private pentru a preveni contaminarea viitoare; pentru evaluare externă completă, evaluatorul poate folosi seturile publice `wiki`/`books`/`legal` sau propriul set held-out.)*
