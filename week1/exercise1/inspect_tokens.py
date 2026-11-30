"""Print token pieces and source spans for the course exercise."""

import json

from transformers import AutoTokenizer

from ex_01_tokenise import CODE_SAMPLES, PARAGRAPH_EN, PARAGRAPH_MINE, TOKENIZER_A, TOKENIZER_B


def inspect(tokenizer, name, label, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    pieces = tokenizer.convert_ids_to_tokens(ids)
    assert ids == tokenizer.encode(text, add_special_tokens=False)
    print(json.dumps({
        "input": label,
        "text": text,
        "tokenizer": name,
        "count": len(ids),
        "pieces": pieces,
        "offsets": encoded["offset_mapping"],
    }, ensure_ascii=False))


def main():
    tokenizer_a = AutoTokenizer.from_pretrained(TOKENIZER_A)
    tokenizer_b = AutoTokenizer.from_pretrained(TOKENIZER_B)
    inspect(tokenizer_a, TOKENIZER_A, "demo", "The model never sees the letters in strawberry.")
    inspect(tokenizer_a, TOKENIZER_A, "English", PARAGRAPH_EN)
    inspect(tokenizer_a, TOKENIZER_A, "Spanish", PARAGRAPH_MINE)
    for label, sample in CODE_SAMPLES.items():
        inspect(tokenizer_a, TOKENIZER_A, label, sample)
        inspect(tokenizer_b, TOKENIZER_B, label, sample)


if __name__ == "__main__":
    main()
