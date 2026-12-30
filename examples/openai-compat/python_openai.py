"""Drop-in usage with the official `openai` Python SDK (`pip install openai`)."""

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("RAI_API_URL", "http://127.0.0.1:8787/v1"),
    api_key=os.environ.get("RAI_API_KEY", "dev-local"),
)

model = os.environ.get("RAI_MODEL", "local-chat")

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Salut! Prezintă-te în limba română."}],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
