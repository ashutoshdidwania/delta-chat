"""FastAPI integration tests — upload → compare → report → chat."""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

from delta_chat.api.app import create_app
from delta_chat.config.container import build_container
from delta_chat.config.settings import Settings
from delta_chat.domain.chat import LLMResponse
from delta_chat.observability.setup import wrap_llm
from delta_chat.ports.llm import LLMProvider, LLMProviderName
from delta_chat.services.chat.grounded import UNSUPPORTED_MESSAGE


class StubLLM(LLMProvider):
    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.OPENAI

    @property
    def default_model(self) -> str:
        return "stub"

    def complete(self, messages, **kwargs):  # noqa: ANN001
        return LLMResponse(
            content=f"{UNSUPPORTED_MESSAGE}",
            model=self.default_model,
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            estimated_cost_usd=0.0,
        )


def _pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "uploads",
        traces_dir=tmp_path / "traces",
        embedding_backend="hashing",
        embedding_dimensions=32,
        openai_api_key="sk-test",
    )
    container = build_container(settings)
    container.llm = wrap_llm(StubLLM(), tracer=container.tracer, metrics=container.metrics)
    app = create_app(settings=settings, container=container)
    with TestClient(app) as test_client:
        yield test_client


def test_openapi_and_docs_available(client: TestClient) -> None:
    docs = client.get("/docs")
    assert docs.status_code == 200
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/upload" in paths
    assert "/compare" in paths
    assert "/chat" in paths
    assert "/report/{report_id}" in paths


def test_health(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_upload_compare_report_chat_flow(client: TestClient, tmp_path: Path) -> None:
    base = client.post(
        "/upload",
        files={"file": ("base.pdf", _pdf_bytes("Pump P-101 NOTE: check oil"), "application/pdf")},
        data={"revision_label": "A"},
        headers={"X-Request-ID": "test-corr-upload-flow"},
    )
    assert base.status_code == 201, base.text
    assert base.headers.get("X-Request-ID") == "test-corr-upload-flow"
    assert "X-Response-Time-ms" in base.headers
    base_pid = base.json()["pid"]

    revised = client.post(
        "/upload",
        files={
            "file": (
                "rev.pdf",
                _pdf_bytes("Pump P-101 NOTE: check oil level"),
                "application/pdf",
            )
        },
        data={"revision_label": "B"},
    )
    assert revised.status_code == 201
    revised_pid = revised.json()["pid"]

    compare = client.post(
        "/compare",
        json={"base_pid": base_pid, "revised_pid": revised_pid},
        headers={"X-Request-ID": "test-corr-compare-flow"},
    )
    assert compare.status_code == 201, compare.text
    body = compare.json()
    assert body["comparison_id"]
    assert body["report_id"]
    assert "counts" in body
    assert body["links"]["report"].startswith("/report/")

    # Trace file written for the compare request
    trace_file = tmp_path / "traces" / "test-corr-compare-flow.json"
    assert trace_file.exists(), list((tmp_path / "traces").glob("*"))
    trace = json.loads(trace_file.read_text())
    stage_names = [s["name"] for s in trace["spans"]]
    assert "pipeline.compare" in stage_names
    assert "delta.align" in stage_names
    assert "delta.compute" in stage_names
    assert "report.render" in stage_names
    assert "retrieval.index" in stage_names

    report = client.get(f"/report/{body['report_id']}")
    assert report.status_code == 200
    report_body = report.json()
    assert report_body["markdown"]
    assert report_body["json_payload"]
    assert report_body["comparison_id"] == body["comparison_id"]

    report_md = client.get(f"/report/{body['report_id']}", params={"format": "markdown"})
    assert report_md.status_code == 200
    assert "text/markdown" in report_md.headers["content-type"]
    assert report_md.text.startswith("#")
    assert "Document Delta Report" in report_md.text

    report_json = client.get(f"/report/{body['report_id']}", params={"format": "json"})
    assert report_json.status_code == 200
    assert "application/json" in report_json.headers["content-type"]
    payload = report_json.json()
    assert "markdown" not in payload  # raw report JSON, not the API envelope
    assert payload.get("report_id") == body["report_id"] or "schema_version" in payload

    chat = client.post(
        "/chat",
        json={
            "comparison_id": body["comparison_id"],
            "question": "What changed about the oil note?",
        },
    )
    assert chat.status_code == 200, chat.text
    chat_body = chat.json()
    assert chat_body["answer"] == UNSUPPORTED_MESSAGE
    assert chat_body["grounded"] is False


def test_compare_unknown_pid(client: TestClient) -> None:
    res = client.post(
        "/compare",
        json={"base_pid": "missing-a", "revised_pid": "missing-b"},
    )
    assert res.status_code == 404


def test_chat_unknown_comparison(client: TestClient) -> None:
    res = client.post(
        "/chat",
        json={"comparison_id": "cmp-does-not-exist", "question": "hello"},
    )
    assert res.status_code == 404


def test_upload_rejects_empty_file(client: TestClient) -> None:
    res = client.post(
        "/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert res.status_code == 400
