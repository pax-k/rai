# Notebooks

Thin Colab front-ends to the repository's scripts. The logic stays in the scripts and `src/rollm/`; each
notebook clones the repo, runs `uv sync --frozen` and calls the same commands as `README.md`.

| Notebook | Runtime | What |
|---|---|---|
| [smoke.ipynb](smoke.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pax-k/ro-llm/blob/main/notebooks/smoke.ipynb) | CPU | Offline smoke test: pipeline on the fixtures, tiny tokenizer, tests. Start here. |
| [eval_baseline.ipynb](eval_baseline.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pax-k/ro-llm/blob/main/notebooks/eval_baseline.ipynb) | GPU (T4 up to ~1.7B, L4 for 3B, A100 for 8B) | Scores a model with `eval/run.py`; `LIMIT` for quick checks. |

Colab suits evaluation, tokenizer work and onboarding. Training runs past toy size and full-corpus processing
go on the allocated cluster, not here.

- The setup cell checks out `REF` (default `main`); set it to a branch or commit to run other code.
- Hugging Face tokens come from a Colab secret named `HF_TOKEN`, never a cell.
- The Colab disk is wiped at the end of a session: use the Drive cell, or push results to the Hub.
- Commit notebooks without outputs (`tests/test_notebooks.py` checks). To clear them:

```bash
uvx nbstripout notebooks/*.ipynb
```
