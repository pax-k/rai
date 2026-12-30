// Minimal server-side streaming example using @rai-llm/sdk.
// Run: RAI_API_URL=http://127.0.0.1:8787/v1 RAI_MODEL=local-chat npx tsx examples/server/stream-cli.ts
import { createRaiClient } from "@rai-llm/sdk";

const client = createRaiClient({
  baseUrl: process.env.RAI_API_URL ?? "http://127.0.0.1:8787/v1",
  apiKey: process.env.RAI_API_KEY,
});

const models = await client.models.list();
const modelId = process.env.RAI_MODEL ?? models.data[0]?.id;
if (!modelId) {
  throw new Error("No models available from gateway.");
}

const stream = await client.chat.completions.create({
  model: modelId,
  messages: [{ role: "user", content: "Explică pe scurt ce este tokenizarea BPE." }],
  stream: true,
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta.content ?? "");
}
process.stdout.write("\n");
