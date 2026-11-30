import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import Settings, create_app


SETTINGS = Settings(
    base_url="https://provider.invalid/v1", api_key="", model="test/model"
)
ASSISTANT = {
    "name": "Trail guide",
    "system_prompt": "Answer from the trail notes.",
    "prompt_template": "Notes:\n{context}\nQuestion: {user_input}",
}
FIRST_USAGE = {"prompt_tokens": 43, "completion_tokens": 8, "total_tokens": 51}
SECOND_USAGE = {"prompt_tokens": 71, "completion_tokens": 5, "total_tokens": 76}


@pytest.fixture
def provider_requests():
    return []


@pytest.fixture
def transport(provider_requests):
    def upstream(request):
        assert request.method == "POST"
        assert request.url == "https://provider.invalid/v1/chat/completions"
        payload = json.loads(request.content)
        provider_requests.append(payload)
        if payload["stream"]:
            delta = {"choices": [{"delta": {"content": "Take the north trail."}}]}
            usage = {"choices": [], "usage": SECOND_USAGE}
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=(
                    f"data: {json.dumps(delta)}\n\n"
                    f"data: {json.dumps(usage)}\n\n"
                    "data: [DONE]\n\n"
                ),
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Use the bridge."}}
                ],
                "usage": FIRST_USAGE,
            },
        )

    return httpx.MockTransport(upstream)


@pytest.fixture
def client(tmp_path, transport):
    app = create_app(
        SETTINGS, transport=transport, data_path=tmp_path / "assistants.json"
    )
    with TestClient(app) as test_client:
        yield test_client


def create_assistant(client, **overrides):
    response = client.post("/api/assistants", json={**ASSISTANT, **overrides})
    assert response.status_code == 201, response.text
    return response.json()


def attach(client, assistant_id, filename, content):
    return client.put(
        f"/api/assistants/{assistant_id}/document",
        params={"filename": filename},
        content=content,
        headers={"content-type": "text/plain; charset=utf-8"},
    )


def turn(role, content):
    return {"role": role, "content": content}


def chat(client, assistant_id, messages, *, stream=False):
    return client.post(
        "/api/chat",
        json={"assistant_id": assistant_id, "messages": messages, "stream": stream},
    )


def test_create_and_list_assistant(client):
    empty = client.get("/api/assistants")
    assert empty.status_code == 200
    assert empty.json() == {"assistants": []}

    created = create_assistant(client)

    assert isinstance(created["id"], str) and created["id"]
    assert created == {"id": created["id"], **ASSISTANT, "document_filename": None}
    listed = client.get("/api/assistants")
    assert listed.status_code == 200
    assert listed.json() == {"assistants": [created]}


@pytest.mark.parametrize(
    "template",
    ["Notes: {context}", "Question: {user_input}"],
    ids=["missing-user-input", "missing-context"],
)
def test_rejects_template_missing_required_placeholder(
    client, provider_requests, template
):
    response = client.post(
        "/api/assistants", json={**ASSISTANT, "prompt_template": template}
    )

    assert 400 <= response.status_code < 500
    assert response.json()["detail"]
    assert client.get("/api/assistants").json() == {"assistants": []}
    assert provider_requests == []


@pytest.mark.parametrize(
    "content",
    [b"", b" \t\n", b"Notes: \xff"],
    ids=["empty", "whitespace", "invalid-utf8"],
)
def test_rejects_invalid_text_attachment_without_replacing_document(
    client, provider_requests, content
):
    created = create_assistant(client)
    saved = {**created, "document_filename": "notes.txt"}
    valid = attach(client, created["id"], "notes.txt", "Café by the trail.\n")
    assert valid.status_code == 200, valid.text
    assert valid.json() == saved

    invalid = attach(client, created["id"], "replacement.txt", content)

    assert 400 <= invalid.status_code < 500
    assert invalid.json()["detail"]
    assert client.get("/api/assistants").json() == {"assistants": [saved]}
    assert provider_requests == []


def test_rejects_oversized_text_attachment(client, provider_requests):
    created = create_assistant(client)

    response = attach(client, created["id"], "large.txt", b"a" * (8 * 1024 * 1024))

    assert 400 <= response.status_code < 500
    assert response.json()["detail"]
    assert client.get("/api/assistants").json() == {"assistants": [created]}
    assert provider_requests == []


def test_each_assistant_chat_sends_full_document_with_bare_history(
    client, provider_requests
):
    assistant_id = create_assistant(client)["id"]
    document = "Café access: bridge.\nMarker: {user_input}.\nEnd of notes.\n"
    assert attach(client, assistant_id, "notes.txt", document).status_code == 200
    first_turn = turn("user", "Where is access {context}?")
    second_turn = turn("user", "Which trail passes {context} and {user_input}?")

    first = chat(client, assistant_id, [first_turn])
    prior_turns = [first_turn, turn("assistant", "Use the bridge.")]
    second = chat(client, assistant_id, [*prior_turns, second_turn], stream=True)

    assert first.status_code == second.status_code == 200
    assert len(provider_requests) == 2
    first_payload, second_payload = provider_requests
    assert first_payload["model"] == second_payload["model"] == "test/model"
    assert first_payload["stream"] is False
    assert second_payload["stream"] is True
    assert second_payload["stream_options"] == {"include_usage": True}
    system = turn("system", "Answer from the trail notes.")
    assert first_payload["messages"] == [
        system,
        turn(
            "user",
            "Notes:\nCafé access: bridge.\nMarker: {user_input}.\nEnd of notes.\n"
            "\nQuestion: Where is access {context}?",
        ),
    ]
    assert second_payload["messages"] == [
        system,
        *prior_turns,
        turn(
            "user",
            "Notes:\nCafé access: bridge.\nMarker: {user_input}.\nEnd of notes.\n"
            "\nQuestion: Which trail passes {context} and {user_input}?",
        ),
    ]
    assert first.json() == {
        "answer": "Use the bridge.",
        "request": first_payload,
        "usage": FIRST_USAGE,
    }
    assert second.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in second.text.replace("\r\n", "\n").strip().split("\n\n"):
        event, data = block.splitlines()
        events.append(
            (event.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        )
    assert events == [
        ("context", {"request": second_payload}),
        ("delta", {"text": "Take the north trail."}),
        ("usage", {"usage": SECOND_USAGE}),
        ("done", {}),
    ]


def test_assistant_and_document_survive_app_recreation(
    tmp_path, transport, provider_requests
):
    data_path = tmp_path / "assistants.json"
    app = create_app(SETTINGS, transport=transport, data_path=data_path)
    with TestClient(app) as client:
        created = create_assistant(client)
        assistant_id = created["id"]
        attached = attach(client, assistant_id, "notes.txt", "Café at kilometer 8.\n")
        assert attached.status_code == 200, attached.text

    assert data_path.is_file()
    recreated = create_app(SETTINGS, transport=transport, data_path=data_path)
    with TestClient(recreated) as client:
        listing = client.get("/api/assistants")
        assert listing.status_code == 200
        assert listing.json() == {
            "assistants": [{**created, "document_filename": "notes.txt"}]
        }
        response = chat(client, assistant_id, [turn("user", "Where is the café?")])

    assert response.status_code == 200, response.text
    assert len(provider_requests) == 1
    assert provider_requests[0]["messages"] == [
        turn("system", "Answer from the trail notes."),
        turn("user", "Notes:\nCafé at kilometer 8.\n\nQuestion: Where is the café?"),
    ]


def test_replacing_document_only_changes_selected_assistant(client, provider_requests):
    trail = create_assistant(client)
    harbor = create_assistant(
        client,
        name="Harbor guide",
        system_prompt="Answer from the harbor log.",
        prompt_template="Log: {context}\nAsk: {user_input}",
    )
    assert trail["id"] != harbor["id"]
    assert attach(client, trail["id"], "trail.txt", "Bridge open.").status_code == 200
    assert attach(client, harbor["id"], "harbor.txt", "Dock open.").status_code == 200
    replacement = attach(client, trail["id"], "updated.txt", "Bridge closed.")
    assert replacement.status_code == 200, replacement.text
    assert replacement.json() == {**trail, "document_filename": "updated.txt"}

    question = [turn("user", "Can I cross?")]
    assert chat(client, trail["id"], question).status_code == 200
    assert chat(client, harbor["id"], question).status_code == 200

    assert [payload["messages"] for payload in provider_requests] == [
        [
            turn("system", "Answer from the trail notes."),
            turn("user", "Notes:\nBridge closed.\nQuestion: Can I cross?"),
        ],
        [
            turn("system", "Answer from the harbor log."),
            turn("user", "Log: Dock open.\nAsk: Can I cross?"),
        ],
    ]


def test_unknown_assistant_rejects_upload(client, provider_requests):
    response = attach(
        client, "00000000-0000-4000-8000-000000000000", "notes.txt", "Bridge open."
    )

    assert response.status_code == 404
    assert response.json()["detail"]
    assert client.get("/api/assistants").json() == {"assistants": []}
    assert provider_requests == []


@pytest.mark.parametrize("stream", [False, True], ids=["baseline", "streaming"])
def test_invalid_assistant_chat_is_rejected_before_upstream(
    client, provider_requests, stream
):
    assistant_id = create_assistant(client)["id"]
    question = [turn("user", "Where is the bridge?")]

    unknown = chat(
        client, "00000000-0000-4000-8000-000000000000", question, stream=stream
    )
    unattached = chat(client, assistant_id, question, stream=stream)
    assert attach(client, assistant_id, "notes.txt", "Bridge open.").status_code == 200
    malformed = chat(client, assistant_id, [], stream=stream)

    assert unknown.status_code == 404
    assert unknown.json()["detail"]
    assert unattached.status_code == 409
    assert unattached.json()["detail"]
    assert 400 <= malformed.status_code < 500
    assert malformed.json()["detail"]
    assert provider_requests == []
