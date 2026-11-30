import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from app.main import Settings, create_app


TEST_KEY = "test-provider-credential"
MODEL = "test/vision-model"
SETTINGS = Settings(
    base_url="https://provider.invalid/v1", api_key=TEST_KEY, model=MODEL
)
MESSAGES = [
    {"role": "user", "content": "The team color is amber."},
    {"role": "assistant", "content": "Got it."},
    {"role": "user", "content": "What is our team color?"},
]
USAGE = {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52}
PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def completion(answer):
    return httpx.Response(
        200,
        json={
            "object": "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": USAGE,
        },
    )


def test_baseline_returns_answer_actual_request_and_provider_usage():
    requests = []
    answer = "# Team color\n\n- Amber"

    def upstream(request):
        assert request.method == "POST"
        assert request.url == "https://provider.invalid/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {TEST_KEY}"
        requests.append(json.loads(request.content))
        return completion(answer)

    app = create_app(SETTINGS, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", json={"messages": MESSAGES, "stream": False}
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert len(requests) == 1
    payload = requests[0]
    system, *history = payload["messages"]
    assert system["role"] == "system"
    assert system["content"].strip()
    assert history == MESSAGES
    assert payload["model"] == MODEL
    assert payload.get("stream", False) is False
    assert response.json() == {"answer": answer, "request": payload, "usage": USAGE}
    assert TEST_KEY not in response.text


def test_vision_sends_text_and_image_in_the_same_user_turn():
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "What color is this image?"},
            {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
        ],
    }
    requests = []

    def upstream(request):
        requests.append(json.loads(request.content))
        return completion("Red.")

    app = create_app(SETTINGS, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", json={"messages": [message], "stream": False}
        )

    assert response.status_code == 200
    assert len(requests) == 1
    assert requests[0]["messages"][1:] == [message]
    assert response.json() == {"answer": "Red.", "request": requests[0], "usage": USAGE}


def upstream_event(*, delta=None, usage=None):
    choices = (
        [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": None}]
    )
    event = {"object": "chat.completion.chunk", "model": MODEL, "choices": choices}
    if usage is not None:
        event["usage"] = usage
    return f"data: {json.dumps(event)}\n\n".encode()


def read_events(response):
    events = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        if "event" in fields:
            events.append((fields["event"].strip(), json.loads(fields["data"])))
    return events


def test_stream_releases_visible_delta_before_upstream_finishes():
    first_delta_forwarded = asyncio.Event()
    requests = []

    class GatedUpstream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield upstream_event(delta={"reasoning": "provider-internal-reasoning"})
            yield upstream_event(delta={"content": "The color is "})
            try:
                await asyncio.wait_for(first_delta_forwarded.wait(), timeout=3)
            except TimeoutError:
                raise AssertionError(
                    "Expected the first visible SSE delta before upstream completion"
                ) from None
            yield upstream_event(delta={"content": "amber."})
            yield upstream_event(usage=USAGE)
            yield b"data: [DONE]\n\n"

    def upstream(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=GatedUpstream()
        )

    app = create_app(SETTINGS, transport=httpx.MockTransport(upstream))

    async def observe_send(scope, receive, send):
        sent = bytearray()

        async def forward(message):
            await send(message)
            if message["type"] == "http.response.body":
                sent.extend(message.get("body", b""))
                if b"event: delta" in sent and b"The color is " in sent:
                    first_delta_forwarded.set()

        await app(scope, receive, forward)

    with TestClient(observe_send) as client:
        response = client.post("/api/chat", json={"messages": MESSAGES, "stream": True})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert len(requests) == 1
    assert requests[0]["stream"] is True
    assert requests[0]["messages"][1:] == MESSAGES
    assert read_events(response) == [
        ("context", {"request": requests[0]}),
        ("delta", {"text": "The color is "}),
        ("delta", {"text": "amber."}),
        ("usage", {"usage": USAGE}),
        ("done", {}),
    ]
    assert "provider-internal-reasoning" not in response.text
    assert TEST_KEY not in response.text


def test_upstream_failure_becomes_a_sanitized_gateway_error():
    internal_detail = f"Provider failure diagnostics for credential {TEST_KEY}"

    def upstream(request):
        return httpx.Response(429, json={"error": {"message": internal_detail}})

    app = create_app(SETTINGS, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", json={"messages": MESSAGES, "stream": False}
        )

    assert response.status_code == 502
    assert response.json()["detail"]
    assert response.json()["request"]["messages"][1:] == MESSAGES
    assert TEST_KEY not in response.text
    assert "Provider failure diagnostics" not in response.text


def test_long_provider_answer_can_be_sent_back_on_next_turn():
    long_answer = "x" * 12001
    payloads = []

    def upstream(request):
        payloads.append(json.loads(request.content))
        return completion(long_answer if len(payloads) == 1 else "Continued.")

    app = create_app(SETTINGS, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        first = client.post("/api/chat", json={"messages": MESSAGES[:1]})
        assert first.json()["answer"] == long_answer
        follow_up = [
            MESSAGES[0],
            {"role": "assistant", "content": long_answer},
            MESSAGES[2],
        ]
        second = client.post("/api/chat", json={"messages": follow_up})

    assert second.status_code == 200
    assert payloads[1]["messages"][1:] == follow_up


def test_bad_provider_port_fails_before_both_request_modes():
    config = Settings(base_url="http://127.0.0.1:invalid/v1", api_key="", model=MODEL)
    app = create_app(config)
    with TestClient(app, raise_server_exceptions=False) as client:
        for streaming in (False, True):
            result = client.post(
                "/api/chat", json={"messages": MESSAGES, "stream": streaming}
            )
            assert result.status_code == 503
            assert "OPENAI_ENDPOINT" in result.json()["detail"]


def test_interrupted_stream_reports_error_without_claiming_completion():
    class InterruptedUpstream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield upstream_event(delta={"content": "Partial reply"})
            raise httpx.ReadError(f"Provider interrupted using credential {TEST_KEY}")

    def upstream(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=InterruptedUpstream(),
        )

    app = create_app(SETTINGS, transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"messages": MESSAGES, "stream": True})

    assert response.status_code == 200
    context, delta, error = read_events(response)
    assert context[0] == "context"
    assert delta == ("delta", {"text": "Partial reply"})
    assert error[0] == "error"
    assert error[1]["message"]
    assert "Provider interrupted using credential" not in response.text
    assert TEST_KEY not in response.text
