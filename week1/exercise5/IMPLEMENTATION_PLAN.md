# W1-Ex5 implementation plan

## Goal

Build one runnable EASY-CHATGPT app under `week1/exercise5/`. A browser sends a multi-turn chat to FastAPI. FastAPI calls the configured OpenAI-compatible model and returns its answer, the request it actually sent, and the provider's token usage. The three milestones are independently runnable from the same page.

The exercise brief defines the deliverables. Lecture 3 figures 1–2 show the ordered message array and returned usage, figures 3–4 show image input, figures 5–6 show the proxy boundary and configurable upstream, and figure 7 shows streaming on the wire.

## Design decisions

- Serve the HTML, CSS, JavaScript, and `POST /api/chat` from one FastAPI service. Keep the active conversation in browser memory. The server owns the model configuration and system message.
- Use one request builder for all modes. Build the context view from the same outbound JSON body sent to the provider. A reply enters the request context when a later turn resends it.
- Expose Baseline, Advanced, and Best through the chat's mode selector. Use a single backend contract for text and image turns.
- Use OpenRouter for the first live run. In OpenCode select `openrouter/qwen/qwen3.8-flash`. In the app set `MODEL=qwen/qwen3.8-27b`. The base URL, key, and model are loaded from `.env` or the process environment.
- Package one Docker service with `docker-compose.yml`. Publish `localhost:6661` and bind Uvicorn to port `8000` inside the container.

## Build and verify in order

| Milestone | Work | Acceptance evidence |
|---|---|---|
| 1. Baseline | Implement the complete-response proxy, native browser chat, safe Markdown rendering, in-memory history, and request/usage panel. | Given a distinctive phrase on turn 1, a follow-up on turn 2 receives the previous user and assistant messages in order. The browser panel matches the outbound payload and shows the upstream usage values. Headings, lists, and fenced code render as formatted elements. |
| 2. Advanced | Read the upstream stream and write SSE incrementally. Relay context, answer text, final usage, and a terminal success or error. | A controlled upstream waits until the browser-facing response emits the first answer delta before it can send the remainder. Final counts match the provider payload, including a usage event without answer content. An interrupted response remains visibly incomplete. |
| 3. Best | Attach one bounded PNG, JPEG, or WebP image to a text question. Send both parts through the same proxy and show the attachment in context. | The upstream receives the exact image bytes and text in one user message. A real vision-capable model identifies a detail visible in a test image. A text-only follow-up still works and retains its conversation context. |
| 4. Reproducibility | Pin runtime dependencies, include a placeholder `.env.example`, exclude `.env` from Git and image context, and document local and Compose startup. | The README works from a clean clone. A separate machine uses its own `.env`, runs `docker compose up`, and reaches the same chat on port `6661`. |
| 5. Course hand-in | Keep milestone evidence, review every generated file in OpenCode, and preserve one real issue the student found and fixed. | The course repository contains this project and its run README. The student's individual Moodle `W1-Ex5` PDF gives the Artemis name, repo URL, live chat/context screenshot, actual OpenCode model and rationale, real correction, and one next-feature sentence. |

## Verification and handoff

- Run `python -m pytest` for the proxy contract, ordered context, genuine SSE forwarding, and attachment handling. Run `docker compose config --quiet` for Compose syntax. Use a browser for Markdown, streaming, layout, and the final screenshot.
- A controlled provider supplies repeatable payloads for local tests. It verifies the app's transport and UI behavior. The course key is needed for live OpenRouter calls, including the streamed usage and image path.
- Do the OpenCode steering and file-by-file review against the course model. Keep an issue record with the observed behavior, how it was found, the fix, and a repeatable check. The student writes the reflection in their own words.
- Before handing in, complete local startup, live-provider chat, streaming, and image tests, Compose startup, another-machine reproduction, the course repository upload, and the individual Moodle PDF.
