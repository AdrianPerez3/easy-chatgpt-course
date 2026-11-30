# EASY-CHATGPT

A small FastAPI chatbot for Week 1, Exercise 5. The browser sends the conversation to FastAPI, which calls an OpenAI-compatible provider. The context panel shows the request FastAPI sent and the token counts the provider returned. It compares input-token counts between consecutive completed turns when the provider reports both counts.

## Run with Docker Compose

From the course repository root, run these commands:

```sh
cd week1/exercise5
cp -n .env.example .env
```

Set `OPENAI_API_KEY` in `.env` to your course OpenRouter key. The example sets `OPENAI_ENDPOINT` to `https://openrouter.ai/api/v1` and `MODEL` to `qwen/qwen3.8-27b`. Use the provider's API base URL, including any prefix such as `/v1`. The app appends `/chat/completions`.

```sh
docker compose up
```

Open [http://localhost:6661](http://localhost:6661). Press Ctrl+C to stop. Run `docker compose up --build` after changing the source. Keep the real `.env` on your own machine.

## Run locally

From `week1/exercise5`, with Python 3.11 or newer and the same `.env` setup:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 6661
```

Open [http://localhost:6661](http://localhost:6661). For tests, run `python -m pytest` from a second shell with the virtual environment active. Tests use a controlled upstream and run without a provider key.

## Demonstrate the three milestones

| Mode | Try this |
|---|---|
| **Baseline** | Ask the assistant to remember a word. Follow up and ask it to include the word in a Markdown heading, list, and fenced code block. The answer arrives together and the context panel shows the messages and returned usage. |
| **Advanced** | Ask for a longer answer and watch the text appear in pieces. Token counts update when the upstream sends usage. |
| **Best** | Attach a PNG, JPEG, or WebP image up to 4 MiB and ask about something visible in it. Use a vision-capable configured model. The context panel shows the image part and the provider's prompt usage. |

The conversation is held in the browser tab. Start a new chat to clear it. The context panel describes the last sent request, and the current answer joins that message list on the next turn.

## Course workflow

Open this folder in OpenCode and connect the course OpenRouter account. Marc recommends `openrouter/qwen/qwen3.8-flash` as the coding model. Review the implementation with OpenCode and verify each milestone yourself. For each issue you catch, record what you observed, how you reproduced it, what you changed, and how you checked the fix.

Before submitting, reproduce the startup from a fresh clone, then ask Raimon or a classmate to follow the README on another machine. Capture your own browser screenshot with chat and context visible and write the individual reflection in your own words. See the [implementation plan](IMPLEMENTATION_PLAN.md) for the acceptance checklist.

The frontend ships the pinned [markdown-it](https://github.com/markdown-it/markdown-it) 14.1.1 browser build with its MIT license and HTML rendering disabled.
