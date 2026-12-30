// Drop-in usage with the official `openai` npm package (`npm install openai`).
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.RAI_API_URL ?? "http://127.0.0.1:8787/v1",
  apiKey: process.env.RAI_API_KEY ?? "dev-local",
});

const model = process.env.RAI_MODEL ?? "local-chat";

const stream = await client.chat.completions.create({
  model,
  messages: [{ role: "user", content: "Salut! Prezintă-te în limba română." }],
  stream: true,
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
process.stdout.write("\n");
