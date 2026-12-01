import json
from collections.abc import AsyncIterator

import httpx


class ProviderError(Exception):
    """An upstream problem with a message safe to display in the app."""

    def __init__(self, message: str, *, received_response: bool = False):
        super().__init__(message)
        self.received_response = received_response


def check_status(response: httpx.Response) -> None:
    messages = {
        401: "The model provider rejected the API key.",
        402: "The model provider reports insufficient credit.",
        403: "The model provider refused access to this request.",
        429: "The model provider is rate limiting requests. Try again shortly.",
    }
    if not response.is_success:
        raise ProviderError(
            messages.get(
                response.status_code, "The model provider rejected the request."
            ),
            received_response=True,
        )


def decode_payload(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise ProviderError(
            "The model provider returned invalid JSON.", received_response=True
        ) from error
    if not isinstance(data, dict) or data.get("error"):
        raise ProviderError(
            "The model provider could not complete the request.", received_response=True
        )
    return data


def get_usage(data: dict) -> dict | None:
    usage = data.get("usage")
    if isinstance(usage, dict):
        return usage
    return None


def choice_content(data: dict, field: str) -> str | None:
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        part = choices[0].get(field)
        if isinstance(part, dict) and isinstance(part.get("content"), str):
            return part["content"]
    return None


async def sse_data(response: httpx.Response) -> AsyncIterator[str]:
    lines = []
    async for line in response.aiter_lines():
        if not line and lines:
            yield "\n".join(lines)
            lines.clear()
        elif line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))


def event(name: str, payload: dict) -> bytes:
    return (
        f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
    )


class ChatProvider:
    def __init__(
        self,
        endpoint: str,
        credential: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.endpoint = endpoint
        self.headers = {"Authorization": f"Bearer {credential}"} if credential else {}
        self.transport = transport

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers=self.headers,
            transport=self.transport,
            timeout=httpx.Timeout(60.0, connect=10.0),
        )

    async def complete(self, request: dict) -> dict:
        try:
            async with self.client() as client:
                response = await client.post(self.endpoint, json=request)
            check_status(response)
            data = decode_payload(response.text)
            answer = choice_content(data, "message")
            if not answer or not answer.strip():
                raise ProviderError(
                    "The model provider returned an empty answer.",
                    received_response=True,
                )
            return {"answer": answer, "request": request, "usage": get_usage(data)}
        except httpx.RequestError as error:
            raise ProviderError(
                "Could not reach the model provider. Check the endpoint and try again."
            ) from error

    async def stream(
        self, request: dict, *, sources: list[dict] | None = None
    ) -> AsyncIterator[bytes]:
        try:
            async with self.client() as client:
                async with client.stream(
                    "POST", self.endpoint, json=request
                ) as response:
                    context = {"request": request}
                    if sources is not None:
                        context["sources"] = sources
                    yield event("context", context)
                    check_status(response)
                    has_text = False
                    async for raw in sse_data(response):
                        if raw == "[DONE]":
                            if not has_text:
                                raise ProviderError(
                                    "The model provider returned an empty answer."
                                )
                            yield event("done", {})
                            return
                        data = decode_payload(raw)
                        text = choice_content(data, "delta")
                        if text:
                            has_text = True
                            yield event("delta", {"text": text})
                        usage = get_usage(data)
                        if usage is not None:
                            yield event("usage", {"usage": usage})
                    raise ProviderError(
                        "The model stream ended before completion. Try again."
                    )
        except ProviderError as error:
            yield event("error", {"message": str(error)})
        except httpx.RequestError:
            yield event(
                "error",
                {"message": "The connection to the model provider failed. Try again."},
            )
