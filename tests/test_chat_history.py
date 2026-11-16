"""Persistence/deletion behavior, using isolated temporary files, never real chats."""

from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.chat_store import ChatStore
from app.main import create_app
from tests.test_api import FakeHarness


def messages():
    user_id, answer_id = str(uuid4()), str(uuid4())
    return [
        {"id": user_id, "role": "user", "content": "History test: café / 症状", "status": "complete"},
        {"id": answer_id, "role": "assistant", "content": "Saved response.", "status": "complete", "reply_to": user_id},
    ]


@pytest.fixture
def saved_api(tmp_path):
    with TestClient(create_app(FakeHarness(), ChatStore(tmp_path))) as client:
        yield client, tmp_path


def save(client, chat_id, records, revision=0):
    return client.put(f"/api/chats/{chat_id}", json={"expected_revision": revision, "messages": records})


def test_history_survives_a_new_application_instance(saved_api):
    client, directory = saved_api
    chat_id = str(uuid4())
    records = messages()
    first = save(client, chat_id, records)
    assert first.status_code == 200
    assert first.json()["revision"] == 1
    with TestClient(create_app(FakeHarness(), ChatStore(directory))) as restarted:
        loaded = restarted.get(f"/api/chats/{chat_id}").json()
        assert [message["content"] for message in loaded["messages"]] == [message["content"] for message in records]
        assert restarted.get("/api/chats").json()["chats"][0]["id"] == chat_id


def test_stale_save_cannot_overwrite_a_newer_edit(saved_api):
    client, _ = saved_api
    chat_id = str(uuid4())
    records = messages()
    save(client, chat_id, records)
    records[1]["content"] = "Newer version"
    assert save(client, chat_id, records, revision=1).status_code == 200
    stale = messages()
    assert save(client, chat_id, stale, revision=1).status_code == 409
    assert client.get(f"/api/chats/{chat_id}").json()["messages"][1]["content"] == "Newer version"


def test_delete_chat_removes_content_and_blocks_delayed_recreation(saved_api):
    client, directory = saved_api
    chat_id = str(uuid4())
    records = messages()
    save(client, chat_id, records)
    assert client.delete(f"/api/chats/{chat_id}?revision=1").status_code == 200
    assert client.get(f"/api/chats/{chat_id}").status_code == 404
    assert client.get("/api/chats").json() == {"chats": []}
    assert not (directory / f"{chat_id}.json").exists()
    assert save(client, chat_id, records, revision=1).status_code == 409
    # Also protect a browser whose very first save succeeded but its response was lost.
    assert save(client, chat_id, records, revision=0).status_code == 409
    assert "History test" not in (directory / f"{chat_id}.deleted").read_text()


def test_delete_one_message_keeps_the_other_and_survives_reload(saved_api):
    client, _ = saved_api
    chat_id = str(uuid4())
    records = messages()
    save(client, chat_id, records)
    response = client.delete(f"/api/chats/{chat_id}/messages/{records[0]['id']}?revision=1")
    assert response.status_code == 200
    assert response.json()["revision"] == 2
    remaining = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert len(remaining) == 1 and remaining[0]["id"] == records[1]["id"]
    assert client.delete(f"/api/chats/{chat_id}/messages/{records[1]['id']}?revision=1").status_code == 409


def test_pending_reply_can_be_saved_without_inventing_response_text(saved_api):
    client, _ = saved_api
    chat_id = str(uuid4())
    records = messages()
    records[1].update(content="", status="pending")
    response = save(client, chat_id, records)
    assert response.status_code == 200
    assert client.get(f"/api/chats/{chat_id}").json()["messages"][1]["status"] == "pending"


@pytest.mark.parametrize("method", ["put", "delete"])
def test_foreign_browser_origin_cannot_change_saved_chats(saved_api, method):
    client, _ = saved_api
    chat_id = str(uuid4())
    records = messages()
    save(client, chat_id, records)
    if method == "put":
        response = client.put(f"/api/chats/{chat_id}", json={"expected_revision": 1, "messages": []}, headers={"Origin": "https://example.com"})
    else:
        response = client.delete(f"/api/chats/{chat_id}?revision=1", headers={"Origin": "https://example.com"})
    assert response.status_code == 403
    assert len(client.get(f"/api/chats/{chat_id}").json()["messages"]) == 2


def test_duplicate_message_ids_are_rejected(saved_api):
    client, _ = saved_api
    records = messages()
    records[1]["id"] = records[0]["id"]
    assert save(client, str(uuid4()), records).status_code == 422


def test_invalid_chat_id_cannot_be_used_as_a_file_path(saved_api):
    client, _ = saved_api
    assert save(client, "not-a-uuid", messages()).status_code == 422


def test_saved_reply_retains_versions_and_topic_decision_for_debugging(saved_api):
    client, _ = saved_api
    chat_id = str(uuid4())
    records = messages()
    metadata = {'system_prompt_version':'chatemt-research-v5', 'scope_prompt_version':'chatemt-scope-v2', 'scope':'medical', 'response_source':'model'}
    records[1].update(metadata)
    assert save(client, chat_id, records).status_code == 200
    restored = client.get(f'/api/chats/{chat_id}').json()['messages'][1]
    assert {key:restored[key] for key in metadata} == metadata
