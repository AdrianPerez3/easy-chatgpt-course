"""Call a local inference backend through the course loop, without a network or API key."""

import asyncio
import json
from types import SimpleNamespace
from openai.types.chat import ChatCompletionMessage
from openai.types.completion_usage import CompletionUsage
from .cpu import generate, encode_messages, tokenizer
import part1


class Local:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, model, messages, tools=None, temperature=None):
        # All conditions use greedy decoding, including demo 02.
        ids = encode_messages(messages, tools)
        out = generate(ids)
        text = tokenizer.decode(out)
        print("Decoded:", text, flush=True)
        if 9 in out:
            start = out.index(9)
            split = out.index(32, start)
            name = tokenizer.decode(out[start + 1 : split]).strip()
            args = tokenizer.decode(out[split + 1 :]).strip()
            json.loads(args)
            msg = ChatCompletionMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    dict(
                        id="cpu_call",
                        type="function",
                        function=dict(name=name, arguments=args),
                    )
                ],
            )
        else:
            msg = ChatCompletionMessage(role="assistant", content=text)
        count = len(out) + 1  # Include the generated end-of-sequence token.
        usage = CompletionUsage(
            prompt_tokens=len(ids),
            completion_tokens=count,
            total_tokens=len(ids) + count,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


if __name__ == "__main__":
    part1.MODEL = "Ministral 3 14B Instruct Q4_K_M (CPU)"
    results = asyncio.run(part1.measure(Local()))
    results["backend"] = (
        "Direct local inference, greedy decoding, GGUF BPE, no default system prompt. Count the input IDs passed into the first forward pass."
    )
    print(json.dumps(results, indent=2))
    with open("cpu-part1.json", "w") as stream:
        json.dump(results, stream, indent=2)
