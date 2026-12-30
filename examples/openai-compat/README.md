# OpenAI-Compatible Drop-In Examples

Because `packages/api` speaks the standard OpenAI wire protocol (`/v1/models`, `/v1/chat/completions`,
`/v1/completions`), existing OpenAI JS/Python clients work with only `base_url` and `api_key`.

## Run locally against the gateway

```bash
# Terminal 1: start local gateway + mock upstream (or point SERVE_CONFIG at your real engine)
pnpm dev:api

# Terminal 2 (Node — zero extra installs if using fetch, or install `openai`)
RAI_API_URL=http://127.0.0.1:8787/v1 RAI_MODEL=local-chat node examples/openai-compat/node-openai.mjs

# Terminal 2 (Python — requires `pip install openai` or `uv run --with openai`)
RAI_API_URL=http://127.0.0.1:8787/v1 RAI_MODEL=local-chat python examples/openai-compat/python_openai.py
```
