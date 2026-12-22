# Week 3 · Exercise 2 · The Token Bill

I measured what the model reads before choosing a tool, then set up a separate comparison for the cost of posting a forum reply. The two parts use different metrics.

## Part 1 · First input only

| Fresh conversation | First input tokens | What happened |
|---|---:|---|
| Plain loop, France | 206 | Paris. No tool request. |
| One MCP tool, Pallet Pup | 98 | Requested `get_robot_spec`, received 2.4 m/s and answered after a second request. |
| One MCP tool, France | 93 | Paris without a lookup. |
| Six MCP tools, France | 468 | Paris without a lookup. |

I used the locally installed Ministral 3 14B Instruct GGUF, the optional CPU backend below and greedy decoding. I repeated the run with identical results. [Sanitized readings](evidence/part1.txt) include an extra control. I counted the input token IDs actually passed to inference. The adapter exposes this count as `usage.prompt_tokens`. These numbers are specific to this rendering of the prompts. A different tokenizer, default system prompt or serialization can change them.

The baseline from demo 02 already includes a system message and two direct tool schemas. Subtracting 206 from 98 mixes different prompts and tools. The MCP client gives the model the registry before it decides whether to call anything. A no-tools control with the same France message took 10 tokens. The first tool added 83. The other five added 375. For ten similar servers and fifty single-request turns, my estimate is (468 − 10) × 10 × 50 = **229,000 extra input tokens**. This assumes independent per-server overhead. A shared wrapper can reduce it. The robot's second prompt was 151 tokens and included the result.

### Run with an OpenAI-compatible endpoint

Python 3.11 and the dependencies in `requirements.txt` are sufficient. Run from this directory. The default local command expects Ollama and the existing [8K model](../straw-house/Modelfile) from exercise 1.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run-local.sh
python3 report.py part1.json
```

For another compatible backend, configure `MODEL`, `OPENAI_BASE_URL` and your credential in the local environment, then run `python3 part1.py`. Use a model with tool calling. The script starts a fresh server for each MCP condition. It preserves the first request from demo 02 and stops before dispatching any SQL or network commands. It checks the MCP call, lookup result and final answer, and rejects unexpected calls in the two France runs. Use `python3 -m unittest -v` for offline checks.

### Reproduce the measured CPU run on Apple silicon

Ollama could not initialize Metal in my test environment. The separate `cpu_backend/` directory contains the fallback used for these numbers. It uses the installed model's GGUF vocabulary and merges, ByteLevel pre-tokenization, explicit control tokens and compact JSON. It runs the model directly with PyTorch and Accelerate. It never adds an automatic system message. It does not claim numerical equivalence with the Ollama server. The only supported weights are the exact local `ministral-3:14b` blob checked by `inspect_model.py`. Model weights, compiled libraries and credentials stay local.

With that model installed, Apple's command line tools and the environment above, run

```sh
python3 -m pip install numpy==2.3.5 tokenizers==0.22.2 torch==2.12.0
clang -dynamiclib -O3 -ffast-math -mcpu=native -fblocks -DACCELERATE_NEW_LAPACK -framework Accelerate cpu_backend/unpack.c -o cpu_backend/unpack.dylib
VECLIB_MAXIMUM_THREADS=1 python3 -m cpu_backend.run_cpu
python3 report.py cpu-part1.json
```

## Part 2 · All calls, one verified reply per route

These instructions prepare the comparison. The live forum runs and their totals are still pending. The report program produces a marked draft until the two posts and reconciled usage are supplied.

1. Confirm the exercise discussion and the parent post. The forum, discussion and post have different IDs. Check the account and reply capability in advance. A general introduction thread is unsuitable. Keep sign-in details out of the model context.
2. Start a [LiteLLM proxy](https://docs.litellm.ai/docs/proxy/quick_start) bound to localhost. The handout's example uses `uv tool install "litellm[proxy]"` and `litellm --host 127.0.0.1 --port 4000 --model openrouter/openai/gpt-4.1-mini` with a configured provider. A course endpoint also works. Confirm the proxy reports input and output usage with a separate non-posting request. Keep that test out of both runs.
3. Use a fresh session of the [minimal CLI agent](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-03/demos/04-minimal-cli-agent). Set `OPENAI_BASE_URL=http://127.0.0.1:4000/v1` and choose the model served by the proxy. Copy [the reply skill](skills/forum-reply/skill.md) into that demo's `skills/forum-reply/skill.md`. Approve the exact reply command. The [Moodle CLI](https://github.com/Lamb-Project/moodle-cli/blob/b5652e47c78c4eda1dda684f4c564f30d5256997/src/moodle_cli/cli/forum.py) distinguishes reply from starting a discussion. Verify the posted text and save the permalink.
4. Start a separate MCP-capable agent with the same model and proxy, and [Playwright MCP](https://github.com/microsoft/playwright-mcp) via `npx -y @playwright/mcp@latest`. Use a dedicated signed-in browser session. Ask it to reach the same thread and reply exactly once with `hello from my browser agent`. Confirm the text, author and permalink. Never retry a write before checking the thread.
5. Collect every request in the two measured intervals, including follow-ups, any billed retries and the final responses. Keep background model calls out of both sessions. Reconcile the entries with LiteLLM. Count total tokens once per response. Keep raw logs, personal data and post URLs private.

Create a local `part2.json` with `cli_link` and `browser_link` pointing to two distinct Moodle permalinks ending in `/mod/forum/discuss.php?d=NUMBER#pNUMBER`. Include a `requests` array with one object per proxy reading. Each object needs a unique `id`, `route` (`cli` or `browser`), `model`, integer `prompt_tokens` and `completion_tokens`. The optional `total_tokens` must match their sum. Set `verified` to true only after checking both comments yourself. The script checks structure and arithmetic, it cannot authenticate to verify the posts.

Run `python3 report.py cpu-part1.json --part2 part2.json` to generate the one-page report with browser tokens divided by CLI tokens. Review the interpretation against the actual run before submitting the PDF to Moodle. If using the endpoint measurements, substitute `part1.json`.

## Sources and license

Adapted by Adrian Perez Anguita from [demo 02](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-03/demos/02-give-the-llm-hands) and [demo 03](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-03/demos/03-mcp-server-minimal) by Marc Alier i Forment, Universitat Politècnica de Catalunya, 2026. Changes include measurement, checks, the optional tools, CPU inference, the skill and the report. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The model and third-party packages retain their own licenses.
