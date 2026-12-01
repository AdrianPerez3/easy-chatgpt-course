# EASY-RAG

Week 2 final project. EASY-RAG extends the [Exercise 1 assistant](../exercise1/README.md) with multi-document ingestion and semantic retrieval.
The two apps can run side by side for the prompt-token comparison.

## Run locally

Install Python 3.12 and [uv](https://docs.astral.sh/uv/). Start Ollama and pull
the two course models.

```sh
ollama serve
```

In a second terminal:

```sh
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
cd week2/easy-rag
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 6663
```

Open [EASY-RAG](http://127.0.0.1:6663). Both models run locally without a paid
API key. To use Docker Desktop, run `docker compose up --build` from the same
directory. Compose maps the service to localhost and reaches Ollama on the
host through `host.docker.internal`.

## Try the app

1. Create a document assistant. Keep the two placeholders in its
   prompt template. The default system prompt asks the model to answer from
   the supplied documents and acknowledge missing information.
2. Select the three files in [examples](examples), then choose **Ingest
   documents**. You can append more documents later. The accepted formats are
   UTF-8 TXT, Markdown and text-layer PDF, up to 2 MiB per file and eight files
   per upload.
3. Ask *How many minutes can a visitor book the Aster Lantern Archive light
   table at a time?* The PDF gives **47 minutes**. Check the original link,
   chunk number, cosine similarity, and token usage beside the reply. Expand a
   source to inspect the exact text. **Last model request** shows the prompt
   sent to the model.
4. Ask *How do I feed a sourdough starter?* With the demo retrieval settings,
   no chunk qualifies. The app displays a refusal and a **No model call**
   message.
5. Restart the server. Select the same assistant and ask the first question
   again to check that the documents and collection persist.

## How it works

MarkItDown extracts Markdown from each upload. EASY-RAG saves the original
and converted files and publishes their links under `/static/documents/`
once indexing completes. The course collections manager embeds character
windows with `nomic-embed-text` and stores them in a persistent cosine
collection for the selected assistant. Each chunk has its original and
Markdown URLs, title, zero-based position, strategy, ingestion date, and
generated document ID.

Each turn queries the collection with the latest question. The app inserts
the retained chunks and their provenance into `{context}`, puts the raw
question in `{user_input}`, and retains prior questions and answers in their
bare form. The answer panel displays the same chunks sent in that request,
and the token counts come from Ollama. With zero hits, the app replies
locally. An unavailable embedding endpoint gives a separate retrieval
error. Source similarity measures relatedness, and a related passage can
still lack the requested fact.

| Setting | Default | Purpose |
| --- | --- | --- |
| `RAG_CHUNK_SIZE` | `800` | Characters in each new window |
| `RAG_CHUNK_OVERLAP` | `100` | Characters repeated at the boundary |
| `RAG_TOP_K` | `3` | Maximum chunks included in a prompt |
| `RAG_THRESHOLD` | `0.4912` | Minimum cosine similarity |
| `RAG_DATA_DIR` | `data` | Assistant JSON, original and Markdown files, and collections |
| `OPENAI_ENDPOINT` | `http://127.0.0.1:11434/v1` | Ollama’s OpenAI-compatible base URL |
| `MODEL` | `qwen3:1.7b` | Chat model |

Set overrides in the launch environment and restart the app. K and the
threshold apply at query time. Chunk settings apply to new uploads. The
embedding model is fixed so indexing and retrieval use the same space.

Run `uv run --locked python -m pytest -q`. The app tests use the real
collection library and MarkItDown, with controlled embedding and completion
responses. They exercise append, isolation, resume from persisted data,
source URLs, streaming, partial indexing, and refusal.

## Credits

The initial implementation was generated with OpenCode and Qwen3 Coder Next,
then reviewed, corrected, and tested against the project brief. The supplied
[collections-manager](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-02/collections-manager)
by Marc Alier i Forment, Universitat Politècnica de Catalunya, is included as
an unmodified path dependency at `vendor/collections-manager`. It is licensed
under CC BY-NC-SA 4.0. The dependency includes its original license and
copyright notice.
