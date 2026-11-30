# Adapted from the course starter by Marc Alier i Forment (UPC), CC BY-NC-SA 4.0.
# https://github.com/granludo/ludo-engsoft/tree/1bb4236b792bf5816e2b12588b3765295e5ab734/week-01/ex-04-call-the-llm
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    client = OpenAI(
        base_url=os.environ.get("OPENAI_ENDPOINT", "http://127.0.0.1:11434/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
        timeout=120,
        max_retries=0,
    )
    response = client.chat.completions.create(
        model=os.environ.get("MODEL", "ministral-3:14b"),
        messages=[
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello in one sentence."},
        ],
        temperature=float(os.environ.get("TEMPERATURE", "0.7")),
    )
    choice = response.choices[0]
    print(choice.message.content)
    print("---")
    print("usage        :", response.usage.model_dump_json(exclude_none=True))
    print("finish_reason:", choice.finish_reason)


if __name__ == "__main__":
    main()
