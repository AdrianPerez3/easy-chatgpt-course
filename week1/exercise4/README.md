# Exercise 4 · Call a local model from code

`call.py` uses the OpenAI Python SDK. `call.sh` uses curl to send the same messages and temperature to the same Chat Completions endpoint. Their local defaults point to Ollama at `http://127.0.0.1:11434/v1`, with `ministral-3:14b` as the model and `ollama` as the dummy key.

To test both clients, vary the `TEMPERATURE` setting between `0.0` and `1.5` with the primary model fixed. Then change only `MODEL` and run the same client at the baseline temperature. A local `.env` is optional for manual use. The collector writes its own configuration in a temporary working directory and uses the local endpoint and dummy key.

From this directory, run the two exercises' evidence capture in macOS Terminal:

```sh
uv run --no-project --with openai --with python-dotenv python collect.py
```

The collector starts a local Ollama server if needed, pulls `ministral-3:14b` and `qwen3:1.7b` if missing, and records the verbatim answers and client outputs. The first download may take several minutes. To use the smaller Ministral tag, append `--primary ministral-3:8b`. To reuse two installed tags, pass `--primary` and `--alternate` explicitly. Output defaults to `~/Desktop/Week1-exercises-1-4-evidence.json`.

## Observed run

Both clients reached `ministral-3:14b` on an Apple M4 Max with 64 GB unified memory and Ollama 0.16.2. Each baseline response used 18 prompt tokens and 10 completion tokens, and both returned `stop`. The three trials at temperature `0.0` returned identical text. All three at `1.5` differed, with 10, 21, and 12 completion tokens. The same curl client reached `qwen3:1.7b` after only the model setting changed. The endpoint, messages, and temperature used for the baseline curl call stayed the same. [Evidence](evidence.json)

Starter credit is in both clients. [Course exercise](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-01/ex-04-call-the-llm)
