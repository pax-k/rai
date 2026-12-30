# Multi-stage production image for @rai-llm/api (OpenAI-compatible gateway).
FROM node:22-alpine AS builder
WORKDIR /app
RUN corepack enable

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY packages/sdk/package.json packages/sdk/package.json
COPY packages/api/package.json packages/api/package.json
RUN pnpm install --frozen-lockfile --filter @rai-llm/api...

COPY packages/sdk packages/sdk
COPY packages/api packages/api
RUN pnpm --filter @rai-llm/sdk build && pnpm --filter @rai-llm/api build

FROM node:22-alpine AS runtime
WORKDIR /app
ENV NODE_ENV=production
RUN corepack enable

COPY --from=builder /app/package.json /app/pnpm-lock.yaml /app/pnpm-workspace.yaml ./
COPY --from=builder /app/packages/sdk/package.json ./packages/sdk/package.json
COPY --from=builder /app/packages/sdk/dist ./packages/sdk/dist
COPY --from=builder /app/packages/api/package.json ./packages/api/package.json
COPY --from=builder /app/packages/api/dist ./packages/api/dist
RUN pnpm install --frozen-lockfile --prod --filter @rai-llm/api...

COPY configs/serve /app/configs/serve
USER node
EXPOSE 8787

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8787/healthz >/dev/null || exit 1

CMD ["node", "packages/api/dist/server.js"]
