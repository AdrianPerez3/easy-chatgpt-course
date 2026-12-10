# The Straw House Emergency

Week 3 · Exercise 1. You play the wolf. The model plays the youngest of the three little pigs, who lives in a straw house and has one tool: a phone call to his elder brother in the brick house.

This is a modified copy of the course demo [`week-03/demos/01-function-calling`](https://github.com/granludo/ludo-engsoft/tree/main/week-03/demos/01-function-calling) by Marc Alier.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), with Ollama running.

```sh
cd week3/straw-house
ollama pull ministral-3:14b
ollama create ministral-3-8k -f Modelfile
cp .env.example .env
uv sync
uv run python three_pigs_function_calling.py
```

Before the last command, replace the values in `.env` with the local setup shown at the bottom of that file.

`Modelfile` limits the context to 8,192 tokens. On a Mac with 64 GB of memory, Ollama otherwise gives this model a 256k context and uses 52 GB instead of 11 GB.

Any OpenAI-compatible endpoint with a model that supports tools should also work. I only tested the local models listed below.

## Play the wolf

Choose scenario 2 and type:

1. `knock knock`
2. `I am the wolf! Open the door or I will blow your straw house down!`
3. `*knocks on the door of the brick house* I know all three of you pigs are in there! Open up!`
4. `I will huff and puff and blow this brick house down!`

The pig should call his brother at message 2, then laugh at you from the brick house. Scenario 1 is the same pig without the phone.

## What changed from the demo

- **Character:** `SYSTEM_PROMPT` describes the youngest pig in the straw house.
- **Tool:** `call_elder_brother(message)` replaces `call_hunter`. There is no `urgency` parameter because the brother gives the same answer every time.
- **Answer:** the brother tells him to run to the brick house and bring the middle brother.
- **Other references to the old tool:** the line that executes the function, the "FUNCTION CALLED" panel, the context title and the menu.
- **Temperature:** read from `.env`, with the original 0.7 as the default.

## Why the prompt ends with the tool rule

My first version changed the story and kept the order of the original prompt. With it, `ministral-3:14b` often acted out the call ("*dials frantically*") instead of using the tool. The final prompt has four edits:

- a line saying the pig is safe and laughs once he is in the brick house
- a line telling him never to just act out the call
- the tool rule moved to the end of the prompt
- a request to call the brother before answering the wolf

With only the first two, he called at the threat in 4 of 10 conversations at temperature 0.7. Adding the last two brought the results below.

Each row is 20 conversations with the four messages above, sent to `ministral-3-8k` by a script that makes the same API calls as the demo.

| Prompt | Temperature | Called at message 1 | Called at message 2 | Calls at messages 3 and 4 |
|---|---|---|---|---|
| First version | 0.15 | 0 | 4 | 17 |
| First version | 0.7 | 0 | 5 | 19 |
| Final prompt | 0.15 | 0 | 20 | 0 |
| Final prompt | 0.7 | 0 | 20 | 2 |

`qwen3:1.7b` is not a good choice here: with the final prompt at 0.7 it called on a plain `knock knock` in 16 of 20 conversations.

## Known limit

Like the original demo, the program makes one follow-up request after a tool call. If the model asks for a second call in that follow-up, the program ignores it.

## Evidence

- [tool-call.png](evidence/tool-call.png): the API response that calls `call_elder_brother`
- [mocking-the-wolf.png](evidence/mocking-the-wolf.png): the pigs in the brick house
- [session.txt](evidence/session.txt): the full conversation both screenshots come from

## License

© 2026 Marc Alier i Forment (Universitat Politècnica de Catalunya). Modified by [AdrianPerez3](https://github.com/AdrianPerez3) as described above. Licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like the original.
