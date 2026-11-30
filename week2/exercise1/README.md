# EASY-ASSISTANT

Week 2, Exercise 1 extends the [Week 1 chat app](../../week1/exercise5/README.md) with reusable assistants. Each assistant stores a name, a system prompt, a prompt template, and one replaceable UTF-8 text document. The app reuses the FastAPI backend, browser chat, OpenAI-compatible provider, streaming, and model request inspector from Week 1.

The app fills `{context}` with the full document and `{user_input}` with the current question. The model receives the assistant’s system prompt, the prior conversation, and the newly filled message. The request inspector shows the filled message and provider-reported `prompt_tokens`. The entire document contributes to that count on each assistant turn. Selecting normal chat restores the Week 1 flow.

OpenCode with Qwen3.8 Flash reviewed the integration and added upload preflight, keyboard controls, network error messages, a whole-turn history limit, and mobile layout refinements. Local Ollama with `qwen3:1.7b` answers the assistant’s questions.

## Run with Docker Desktop

Start Ollama on the host and pull the model. Run `ollama serve` in a separate terminal if Ollama is installed as a CLI and its server is stopped.

```sh
ollama pull qwen3:1.7b
cd week2/exercise1
docker compose up --build
```

Open [http://127.0.0.1:6662](http://127.0.0.1:6662). Compose uses Ollama at `http://host.docker.internal:11434/v1` with a dummy `ollama` key. The defaults work without a `.env` file. To change the host port, run `APP_PORT=6663 docker compose up --build` and open port 6663.

Assistants and document contents persist in the `assistants-data` named volume at `/app/data/assistants.json`. Stopping the service or running `docker compose down` preserves the volume. `docker compose down -v` deletes it.

## Run natively

Run these commands from `week2/exercise1` with Ollama running on the host and `qwen3:1.7b` installed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
OPENAI_ENDPOINT=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama MODEL=qwen3:1.7b \
  ASSISTANTS_FILE=data/assistants.json \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 6662
```

Open [http://127.0.0.1:6662](http://127.0.0.1:6662). From the same directory with the virtual environment active, run `python -m pytest -q` for the app tests. They use a controlled upstream.

## Try an assistant

1. Open **New assistant**. Enter `Luma Crane support` as the name and `Answer using only the attached document. If it does not contain the answer, say so plainly. Keep replies to one sentence.` as the system prompt. Use this prompt template, then select **Create assistant**.

   ```text
   Document:
   {context}

   Question:
   {user_input}
   ```

2. Select the assistant, choose [luma-crane.txt](examples/luma-crane.txt) in the **Document** field, and select **Attach document**. Confirm that `luma-crane.txt` appears as the active file.
3. Ask `What is the warranty period for the Luma Crane?` The document gives **37 months**. Check **Last model request** for the assistant’s system prompt, the full document, the question, and the provider’s `prompt_tokens` count.
4. Ask `What does it cost?` The document gives no price. Inspect **Request JSON** to confirm that the earlier question appears verbatim and that only the current question is filled into the template.
5. Switch to normal chat and send a message. This starts a fresh transcript with the default system prompt.

In a live browser run with `qwen3:1.7b`, the warranty answer was **37 months** at **79 prompt tokens**. The follow-up said the price was absent from the document at **108 prompt tokens**. The browser's request inspector matched the two requests sent by the backend.

## Official course demos

Both official demos ran at course commit `1bb4236` on native macOS with local Ollama and `qwen3:1.7b`. [Single-file RAG demo](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-02/demos/01-single-file-rag) · [Context Explorer RAG demo](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-02/demos/02-context-explorer-rag)

The required single-file demo reported these provider counts in one conversation.

| Question topic | Answer from that run | `prompt_tokens` |
| --- | --- | ---: |
| Acme Robotics headquarters | Girona, Catalonia | 237 |
| Pallet Pup battery life | Nine hours | 270 |
| Acme Robotics annual revenue | The document provided no figure | 304 |
