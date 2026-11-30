# Exercise 3 · Explore a local model

Run `ollama run ministral-3:14b` on the Mac. The brief also permits `ministral-3:8b` or `mistral` if the recommended model cannot run. Record the exact tag and Ollama version. Start a fresh conversation for each numbered prompt below.

1. **Direct instruction.** Explain in exactly two bullet points how to keep a laptop battery healthy. Start each bullet with a verb.
2. **Few-shot rule.** `dax` becomes `XAD-3`. `spro` becomes `ORPS-4`. Using the same rule, what does `brine` become? Reply with only the transformed string.
3. **Format.** Return only a valid JSON object with one key named `celsius` whose numeric value is the Celsius equivalent of 68 °F. Use no Markdown.
4. **Language.** En español, explica en una sola frase por qué el cielo se ve azul durante el día.
5. **Code.** Write a Python function `is_even(n)` that returns a bool. Output only the function code.
6. **Verifiable arithmetic.** Calculate 37,421 × 28,963. Reply with only the decimal integer.

Check the few-shot answer against `ENIRB-5`, the JSON by parsing it and checking the value `20`, and the integer against `37421 * 28963`. Run the small function with both even and odd inputs after reviewing its code. Save the exact answers and explain capability, surprise, and failure with examples from the actual run.

The local evidence collector in `../exercise4/collect.py` saves the six exchanges and the Exercise 4 calls in one JSON file.

## Observed run

The six fresh prompts ran on an Apple M4 Max with 64 GB of unified memory, using Ollama 0.16.2 and `ministral-3:14b`. [Evidence](evidence.json)

- The model returned two verb-led bullets and explained Rayleigh scattering in one Spanish sentence. The returned `is_even` function passed checks on `-2`, `-1`, `0`, `4`, and `5`. Markdown fences violated the code-only instruction.
- The JSON parsed and used the requested key. Its value was `19.44` even though `(68 − 32) × 5 ÷ 9` equals `20`. Format compliance gave no assurance about the calculation.
- The few-shot answer `XRNE-5` retained the length suffix and missed the reverse-uppercase rule, which gives `ENIRB-5`. The arithmetic answer `1084329603` also differed from `37421 × 28963 = 1083824423`.
