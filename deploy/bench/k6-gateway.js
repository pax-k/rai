// k6 load test for @rai-llm/api (OpenAI-compatible gateway).
// Run:
//   BASE_URL=http://127.0.0.1:8787 API_KEY=rai_dev_change_me MODEL_ID=rai-150m-base k6 run deploy/bench/k6-gateway.js

import http from "k6/http";
import { check, sleep } from "k6";

const BASE_URL = (__ENV.BASE_URL || "http://127.0.0.1:8787").replace(/\/+$/, "");
const API_KEY = __ENV.API_KEY || "";
const MODEL_ID = __ENV.MODEL_ID || "rai-150m-base";
const MODE = __ENV.MODE || "completions"; // "completions" | "chat"

export const options = {
  scenarios: {
    steady_load: {
      executor: "constant-vus",
      vus: Number(__ENV.VUS || 5),
      duration: __ENV.DURATION || "30s",
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.02"],
    http_req_duration: ["p(95)<5000"],
  },
};

const PROMPTS = [
  "România este o țară situată în sud-estul Europei, iar capitala sa este",
  "Constituția României prevede că statul român este stat național, suveran și",
  "Învățământul superior și cercetarea științifică din București, Cluj-Napoca și Iași",
];

function authHeaders() {
  const headers = { "Content-Type": "application/json" };
  if (API_KEY) headers.Authorization = `Bearer ${API_KEY}`;
  return headers;
}

export default function () {
  const prompt = PROMPTS[__VU % PROMPTS.length];
  const headers = authHeaders();

  if (MODE === "chat") {
    const res = http.post(
      `${BASE_URL}/v1/chat/completions`,
      JSON.stringify({
        model: MODEL_ID,
        messages: [{ role: "user", content: prompt }],
        max_tokens: 64,
        temperature: 0.7,
        stream: false,
      }),
      { headers },
    );
    check(res, {
      "chat status 200": (r) => r.status === 200,
      "chat returns model alias": (r) => r.json("model") === MODEL_ID,
    });
  } else {
    const res = http.post(
      `${BASE_URL}/v1/completions`,
      JSON.stringify({
        model: MODEL_ID,
        prompt,
        max_tokens: 64,
        temperature: 0.7,
        stream: false,
      }),
      { headers },
    );
    check(res, {
      "completions status 200": (r) => r.status === 200,
      "completions returns model alias": (r) => r.json("model") === MODEL_ID,
    });
  }

  sleep(0.5);
}
