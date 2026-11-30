# Exercise 1 · Tokenize, locally

GPT‑2 encoded the demo sentence “The model never sees the letters in strawberry.” in **9 tokens**. Counting the printed pieces gives `The | Ġmodel | Ġnever | Ġsees | Ġthe | Ġletters | Ġin | Ġstrawberry | .`, where `Ġ` represents a preceding space.

## English and Spanish

> At the station, the morning rain had stopped. We checked the map and walked to the museum along a quiet street.

> En la estación, ya había parado la lluvia de la mañana. Consultamos el mapa y caminamos hasta el museo por una calle tranquila.

GPT‑2 used **24 tokens in English** and **46 in Spanish**. The penalty for this pair is (46 − 24) / 24 = **+91.7%**. For example, GPT‑2 splits `estación` into three pieces, while `station` is one piece in the English paragraph. The unmodified course paragraph gave 38 English tokens and 63 Spanish tokens, or +65.8%, so the measured penalty varies with the passage.

## Code inputs

| Input | GPT‑2 tokens | BERT uncased tokens | Observation |
| --- | ---: | ---: | --- |
| Python function | 26 | 22 | GPT‑2 encodes indentation and line breaks and merges the opening triple quote, while BERT skips the whitespace and splits the quote run. |
| JSON blob | 36 | 45 | GPT‑2 merges repeated JSON punctuation such as `{"` and `":`, while BERT's pre-tokenizer separates the punctuation characters. |
| Regex-heavy line | 41 | 44 | GPT‑2 groups adjacent symbols in spans such as `([` and `?)`, while BERT separates those symbols before WordPiece segmentation. |
| Whitespace-heavy | 20 | 5 | GPT‑2 encodes the blank lines, tabs and run of spaces, while BERT yields only the pieces `x`, `=`, `1`, `return` and `x`. |

## Reproduce

```sh
uv sync --locked
uv run --locked python ex_01_tokenise.py
uv run --locked python inspect_tokens.py
```

The count excludes added special tokens. The [stock output](evidence/stock.txt), [Spanish run](evidence/spanish.txt), and [token pieces with source offsets](evidence/token-splits.jsonl) were captured locally on Python 3.11.9 and Tokenizers 0.22.2. Transformers 4.57.6 and 5.11.0 produced byte-for-byte identical output for both runs and the split inspection. The course lock pins Transformers 5.10.2, which was unavailable in the local cache.

The sandbox could not resolve Hugging Face, so both installed Transformers versions loaded the tokenizers from local vocabulary files. GPT‑2’s vocabulary and merge list matched OpenAI’s published SHA‑256 hashes, and the BERT vocabulary matched the Hub’s `vocab.txt` Git blob `fb140275c155a9c7c5a3b3e0e77a9e839594a938`. [GPT‑2 asset hashes](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py), [BERT vocabulary](https://huggingface.co/google-bert/bert-base-uncased/blob/main/vocab.txt)

The tokenizer script is from course commit `1bb4236b792bf5816e2b12588b3765295e5ab734` with both paragraphs replaced by the passage above. [Course source](https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-01/ex-01-tokenise)
