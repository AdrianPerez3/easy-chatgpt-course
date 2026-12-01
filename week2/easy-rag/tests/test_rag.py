"""Offline acceptance checks through EASY-RAG's HTTP routes."""

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient


SETTINGS = {
    'base_url': 'https://provider.invalid/v1',
    'api_key': 'test-local-only',
    'model': 'qwen3:1.7b',
}
ASSISTANT = {
    'name': 'Luma Crane support',
    'system_prompt': 'Answer from the supplied context only.',
    'prompt_template': 'Reference:\n{context}\n\nQuestion: {user_input}',
}
CRANE = b'# Luma Crane maintenance\n\nThe Luma Crane service code is TERN-537.\n'
PRIVATE_CRANE = b'# Luma Crane executive notes\n\nThe Luma Crane service code is MOTH-812.\n'
WARRANTY = b'# Luma Crane warranty\n\nThe Luma Crane warranty lasts 37 months.\n'
FERRY_FACT = 'Horizon ferry boards at gate 14.'
CRANE_QUESTION = 'Which maintenance passphrase opens the crane service panel? {context}'
FERRY_QUESTION = 'Where do I board the Horizon ferry?'
WARRANTY_QUESTION = 'How long are repairs covered under the Luma Crane warranty?'
UNANSWERABLE = 'How do I feed a sourdough starter?'
CRANE_ANSWER = 'The service code is TERN-537.'
FERRY_ANSWER = 'Board the Horizon ferry at gate 14.'
WARRANTY_ANSWER = 'The warranty lasts 37 months.'
USAGE = {'prompt_tokens': 73, 'completion_tokens': 9, 'total_tokens': 82}


def text_pdf(sentence):
    stream = f'BT /F1 14 Tf 50 700 Td ({sentence}) Tj ET\n'.encode('ascii')
    objects = (
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] '
        b'/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        f'<< /Length {len(stream)} >>\nstream\n'.encode('ascii') + stream + b'endstream',
    )
    pdf = bytearray(b'%PDF-1.4\n')
    offsets = []
    for number, content in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f'{number} 0 obj\n'.encode('ascii') + content + b'\nendobj\n')
    xref = len(pdf)
    pdf.extend(b'xref\n0 6\n0000000000 65535 f \n')
    for offset in offsets:
        pdf.extend(f'{offset:010d} 00000 n \n'.encode('ascii'))
    pdf.extend(f'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode('ascii'))
    return bytes(pdf)


FERRY = text_pdf(FERRY_FACT)


@dataclass
class Provider:
    embedded: list = field(default_factory=list)
    requested: list = field(default_factory=list)

    def embed(self, texts):
        self.embedded.append(list(texts))
        return [self.vector(text) for text in texts]

    @staticmethod
    def vector(text):
        if text == CRANE_QUESTION or 'TERN-537' in text or 'MOTH-812' in text:
            return [1.0, 0.0, 0.0, 0.0]
        if text == FERRY_QUESTION or FERRY_FACT in text:
            return [0.0, 1.0, 0.0, 0.0]
        if text == WARRANTY_QUESTION or '37 months' in text:
            return [0.0, 0.0, 1.0, 0.0]
        assert text == UNANSWERABLE, f'Unexpected embedding input {text!r}'
        return [0.0, 0.0, 0.0, 1.0]

    def respond(self, request):
        assert request.method == 'POST'
        assert request.url == 'https://provider.invalid/v1/chat/completions'
        payload = json.loads(request.content)
        self.requested.append(payload)
        current = payload['messages'][-1]['content']
        answers = {
            'TERN-537': CRANE_ANSWER,
            'MOTH-812': 'The service code is MOTH-812.',
            FERRY_FACT: FERRY_ANSWER,
            '37 months': WARRANTY_ANSWER,
        }
        matches = [answer for fact, answer in answers.items() if fact in current]
        assert len(matches) == 1, f'Expected one supported answer in {current!r}'
        answer = matches[0]
        if not payload['stream']:
            return httpx.Response(200, json={
                'choices': [{'message': {'content': answer}}],
                'usage': USAGE,
            })
        events = (
            {'choices': [{'delta': {'content': answer}}]},
            {'choices': [], 'usage': USAGE},
        )
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)
        return httpx.Response(
            200,
            headers={'content-type': 'text/event-stream'},
            text=stream + 'data: [DONE]\n\n',
        )


def app_client(data_path, provider, **overrides):
    from app.main import Settings, create_app

    settings = Settings(**SETTINGS, **overrides)
    return TestClient(create_app(
        settings,
        data_path=data_path,
        transport=httpx.MockTransport(provider.respond),
        embedding_function=provider.embed,
    ))


def create_assistant(client, name=ASSISTANT['name']):
    response = client.post('/api/assistants', json={**ASSISTANT, 'name': name})
    assert response.status_code == 201, response.text
    return response.json()['id']


def upload(client, assistant_id, *files):
    response = client.post(
        f'/api/assistants/{assistant_id}/documents',
        files=[('files', file) for file in files],
    )
    assert response.status_code == 201, response.text
    return response.json()


def assistant_documents(client, assistant_id):
    response = client.get('/api/assistants')
    assert response.status_code == 200, response.text
    return next(row['documents'] for row in response.json()['assistants'] if row['id'] == assistant_id)


def turn(role, content):
    return {'role': role, 'content': content}


def chat(client, assistant_id, question, *, history=(), stream=False):
    response = client.post('/api/chat', json={
        'assistant_id': assistant_id,
        'messages': [*history, turn('user', question)],
        'stream': stream,
    })
    assert response.status_code == 200, response.text
    return response


def sse_events(response):
    assert response.headers['content-type'].startswith('text/event-stream')
    events = []
    for block in response.text.replace('\r\n', '\n').strip().split('\n\n'):
        event, data = block.splitlines()
        assert event.startswith('event: '), block
        assert data.startswith('data: '), block
        events.append((event.removeprefix('event: '), json.loads(data.removeprefix('data: '))))
    assert events[-1][0] == 'done'
    assert all(name != 'error' for name, _ in events), events
    return events


def assert_artifact(client, document, original, converted_text):
    assert document['doc_url'].startswith('/static/')
    assert document['md_url'].startswith('/static/')
    assert document['doc_url'] != document['md_url']
    original_response = client.get(document['doc_url'])
    assert original_response.status_code == 200
    assert original_response.content == original
    converted_response = client.get(document['md_url'])
    assert converted_response.status_code == 200
    assert converted_text in converted_response.text


def assert_source(client, source, document, original, converted_text):
    assert source['source'] == document['id']
    assert source['title'] == document['title']
    assert source['doc_url'] == document['doc_url']
    assert source['md_url'] == document['md_url']
    assert source['chunk_number'] == 0
    assert source['chunking_strategy'] == document['chunking_strategy']
    assert source['ingested_at'] == document['ingested_at']
    assert source['similarity'] == pytest.approx(1.0)
    assert converted_text in source['chunk']
    assert_artifact(client, source, original, converted_text)


def test_multi_file_upload_appends_and_survives_fresh_process(tmp_path):
    data_path = tmp_path / 'assistants.json'
    provider = Provider()
    with app_client(data_path, provider) as client:
        assistant_id = create_assistant(client)
        upload(
            client,
            assistant_id,
            ('notes.md', CRANE, 'text/markdown'),
            ('ferry.pdf', FERRY, 'application/pdf'),
        )
        upload(client, assistant_id, ('notes.md', WARRANTY, 'text/markdown'))
        documents = assistant_documents(client, assistant_id)
        assert sorted(row['filename'] for row in documents) == ['ferry.pdf', 'notes.md', 'notes.md']
        assert len({row['id'] for row in documents}) == 3
        assert len({row['doc_url'] for row in documents}) == 3
        assert len({row['md_url'] for row in documents}) == 3
        for document in documents:
            assert document['title'].strip()
            assert document['chunking_strategy'].strip()
            assert document['chunk_count'] == 1
            assert date.fromisoformat(document['ingested_at'][:10])
        assert provider.requested == []
    result = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).resolve()), str(data_path), assistant_id],
        capture_output=True,
        env={
            **os.environ,
            'PYTHONPATH': os.pathsep.join(filter(None, (os.getcwd(), os.environ.get('PYTHONPATH')))),
        },
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f'{result.stdout}\n{result.stderr}'


def assert_after_restart(data_path, assistant_id):
    provider = Provider()
    with app_client(data_path, provider) as client:
        documents = assistant_documents(client, assistant_id)
        assert sorted(row['filename'] for row in documents) == ['ferry.pdf', 'notes.md', 'notes.md']
        docs_by_url = {row['doc_url']: row for row in documents}
        cases = (
            (CRANE_QUESTION, CRANE_ANSWER, CRANE, 'TERN-537'),
            (FERRY_QUESTION, FERRY_ANSWER, FERRY, FERRY_FACT),
            (WARRANTY_QUESTION, WARRANTY_ANSWER, WARRANTY, '37 months'),
        )
        for question, answer, original, passage in cases:
            result = chat(client, assistant_id, question).json()
            assert result['answer'] == answer
            assert result['usage'] == USAGE
            [source] = result['sources']
            assert_source(client, source, docs_by_url[source['doc_url']], original, passage)
        assert provider.embedded == [[question] for question, *_ in cases]


def test_retrieval_uses_latest_bare_turn_and_keeps_assistants_isolated(tmp_path):
    provider = Provider()
    with app_client(tmp_path / 'assistants.json', provider) as client:
        public_id = create_assistant(client)
        private_id = create_assistant(client, name='Executive notes')
        upload(
            client,
            public_id,
            ('notes.md', CRANE, 'text/markdown'),
            ('ferry.pdf', FERRY, 'application/pdf'),
        )
        upload(client, private_id, ('notes.md', PRIVATE_CRANE, 'text/markdown'))
        public = {row['filename']: row for row in assistant_documents(client, public_id)}
        original, ferry = public['notes.md'], public['ferry.pdf']
        [private] = assistant_documents(client, private_id)
        assert private['doc_url'] != original['doc_url']
        provider.embedded.clear()

        first = chat(client, public_id, CRANE_QUESTION).json()
        assert first['answer'] == CRANE_ANSWER
        assert first['usage'] == USAGE
        [first_source] = first['sources']
        assert_source(client, first_source, original, CRANE, 'TERN-537')
        first_request = provider.requested[0]
        assert first['request'] == first_request
        assert first_request['messages'][0] == turn('system', ASSISTANT['system_prompt'])
        assert 'TERN-537' in first_request['messages'][-1]['content']
        assert first_request['messages'][-1]['content'].endswith(CRANE_QUESTION)
        assert 'MOTH-812' not in first_request['messages'][-1]['content']
        assert FERRY_FACT not in first_request['messages'][-1]['content']

        history = [turn('user', CRANE_QUESTION), turn('assistant', CRANE_ANSWER)]
        events = sse_events(chat(client, public_id, FERRY_QUESTION, history=history, stream=True))
        context = next(data for name, data in events if name == 'context')
        [second_source] = context['sources']
        assert_source(client, second_source, ferry, FERRY, FERRY_FACT)
        assert ''.join(data['text'] for name, data in events if name == 'delta') == FERRY_ANSWER
        assert [data['usage'] for name, data in events if name == 'usage'] == [USAGE]
        second_request = provider.requested[1]
        assert context['request'] == second_request
        assert second_request['stream_options'] == {'include_usage': True}
        assert second_request['messages'][1:-1] == history
        assert FERRY_FACT in second_request['messages'][-1]['content']
        assert second_request['messages'][-1]['content'].endswith(FERRY_QUESTION)
        assert 'TERN-537' not in second_request['messages'][-1]['content']

        other = chat(client, private_id, CRANE_QUESTION).json()
        assert other['answer'] == 'The service code is MOTH-812.'
        [other_source] = other['sources']
        assert_source(client, other_source, private, PRIVATE_CRANE, 'MOTH-812')
        assert provider.embedded == [[CRANE_QUESTION], [FERRY_QUESTION], [CRANE_QUESTION]]
        assert len(provider.requested) == 3


@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
def test_no_hit_is_honest_refusal_without_chat_completion(tmp_path, stream):
    provider = Provider()
    with app_client(tmp_path / 'assistants.json', provider) as client:
        assistant_id = create_assistant(client)
        upload(client, assistant_id, ('notes.md', CRANE, 'text/markdown'))
        provider.embedded.clear()
        response = chat(client, assistant_id, UNANSWERABLE, stream=stream)
    refusal = r"don['’]t know|do not know|cannot answer|could not find"
    if stream:
        events = sse_events(response)
        context = next(data for name, data in events if name == 'context')
        assert context['sources'] == []
        assert context['request'] is None
        assert all(data.get('usage') is None for name, data in events if name == 'usage')
        answer = ''.join(data['text'] for name, data in events if name == 'delta')
    else:
        body = response.json()
        assert body['sources'] == []
        assert body['request'] is None
        assert body['usage'] is None
        answer = body['answer']
    assert re.search(refusal, answer, re.IGNORECASE), answer
    assert provider.embedded == [[UNANSWERABLE]]
    assert provider.requested == []


def test_failed_second_chunk_is_hidden_without_starving_committed_match(tmp_path):
    first_pending = 'PRIVATE-PENDING-FACT'.ljust(100, '!')
    second_pending = 'FAIL-COLLECTION-INSERT'
    committed = b'Code TERN-537.'

    class RejectSecondChunk(Provider):
        def vector(self, text):
            if text == first_pending:
                return [1.0, 0.0, 0.0, 0.0]
            if text == second_pending:
                raise RuntimeError('Controlled second chunk embedding failure')
            if text == committed.decode():
                return [0.8, 0.6, 0.0, 0.0]
            return super().vector(text)

    provider = RejectSecondChunk()
    with app_client(
        tmp_path / 'assistants.json', provider, chunk_size=100, chunk_overlap=0, top_k=1,
    ) as client:
        assistant_id = create_assistant(client)
        upload(client, assistant_id, ('notes.txt', committed, 'text/plain'))
        [published] = assistant_documents(client, assistant_id)
        payload = (first_pending + second_pending).encode()
        failed = client.post(
            f'/api/assistants/{assistant_id}/documents',
            files=[('files', ('notes.txt', payload, 'text/plain'))],
        )
        assert failed.status_code == 503, failed.text
        assert 'could not be indexed' in failed.json()['detail'].lower()
        assert provider.embedded[-2:] == [[first_pending], [second_pending]]
        assert assistant_documents(client, assistant_id) == [published]
        assert_artifact(client, published, committed, 'TERN-537')
        assert sorted(path.name for path in (tmp_path / 'documents' / assistant_id).iterdir()) == [published['id']]

        response = chat(client, assistant_id, CRANE_QUESTION).json()
        [source] = response['sources']
        assert response['answer'] == CRANE_ANSWER
        assert source['source'] == published['id']
        assert source['similarity'] == pytest.approx(0.8)
        assert first_pending not in provider.requested[0]['messages'][-1]['content']


def test_malformed_pdf_and_collection_storage_failure_are_distinguished(tmp_path):
    provider = Provider()
    with app_client(tmp_path / 'assistants.json', provider) as client:
        assistant_id = create_assistant(client)
        url = f'/api/assistants/{assistant_id}/documents'
        malformed = client.post(url, files=[
            ('files', ('malformed.pdf', b'%PDF-1.4 malformed document.', 'application/pdf')),
        ])
        assert malformed.status_code == 422, malformed.text
        assert 'convert' in malformed.json()['detail'].lower()
        assert provider.embedded == []

        (tmp_path / 'collections').write_text('Cannot initialize a directory at this path.')
        unavailable = client.post(url, files=[('files', ('ferry.pdf', FERRY, 'application/pdf'))])
        assert unavailable.status_code == 503, unavailable.text
        assert 'could not be indexed' in unavailable.json()['detail'].lower()
        assert assistant_documents(client, assistant_id) == []
        assert list((tmp_path / 'documents' / assistant_id).iterdir()) == []
        assert provider.embedded == []
        assert provider.requested == []


if __name__ == '__main__':
    assert_after_restart(Path(sys.argv[1]), sys.argv[2])
