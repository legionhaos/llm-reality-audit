from __future__ import annotations

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from typer.testing import CliRunner

from scripts.audit import app
from scripts.config import AuditConfig, load_env_file
from scripts.models import ProfileType, ProtocolType
from tests.test_suites_mock import _genuine_chat_handler


def test_config_profiles_and_budget_resolution(tmp_path: Path):
    env_p = tmp_path / ".env"
    env_p.write_text(
        'LLM_AUDIT_BASE_URL=https://relay.example.com/v1\n'
        'LLM_AUDIT_API_KEY="sk-env-secret"\n'
        'LLM_AUDIT_MODEL=gpt-5\n',
        encoding="utf-8",
    )
    loaded = load_env_file(env_p)
    assert loaded["LLM_AUDIT_MODEL"] == "gpt-5"

    cfg = AuditConfig(
        base_url="https://relay.example.com/v1",
        api_key="sk-123",
        model="gpt-5",
        profile=ProfileType.CODEX,
        headers={"X-Custom": "abc"},
    )
    eff = cfg.effective_headers()
    assert eff["User-Agent"].startswith("codex_cli_rs/")
    assert eff["originator"] == "codex_cli_rs"
    assert eff["X-Custom"] == "abc"
    assert cfg.resolved_suites() == ["forensics", "fingerprint", "tools"]

    cfg_ctx = cfg.model_copy(update={"max_context": 64000})
    assert cfg_ctx.resolved_suites() == ["forensics", "fingerprint", "tools", "context"]

    cfg_full = cfg.model_copy(update={"full": True})
    assert cfg_full.resolved_suites() == ["forensics", "fingerprint", "tools", "coding", "reasoning", "context"]
    assert cfg_full.resolved_max_context() == 128000


def test_cli_end_to_end_with_local_http_server(tmp_path: Path):
    seen_headers: list[dict[str, str]] = []
    valid_cipher_bytes = bytes(range(48))
    valid_cipher_b64 = base64.b64encode(valid_cipher_bytes).decode()

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})

            if self.path == "/v1/responses":
                body = json.loads(raw_body.decode())
                inp = json.dumps(body.get("input", ""))
                # Reject tampered ciphertext
                for item in body.get("input", []) if isinstance(body.get("input"), list) else []:
                    if isinstance(item, dict) and item.get("type") == "reasoning":
                        if item.get("encrypted_content") != valid_cipher_b64:
                            self.send_response(400)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(json.dumps({"error": "Invalid encrypted_content"}).encode())
                            return

                if "Reply with: OK" in inp:
                    out_payload = {
                        "id": "resp_probe",
                        "object": "response",
                        "model": "gpt-5",
                        "status": "completed",
                        "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}],
                        "usage": {"input_tokens": 10, "output_tokens": 2},
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(out_payload).encode())
                    return

            if self.path == "/v1/chat/completions":
                import httpx
                req = httpx.Request("POST", f"http://localhost{self.path}", content=raw_body)
                resp = _genuine_chat_handler(req)
                self.send_response(resp.status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp.content)
                return

            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"not found"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        runner = CliRunner()
        out_dir = tmp_path / "results"
        res = runner.invoke(
            app,
            [
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--api-key",
                "sk-supersecret-99998888",
                "--model",
                "gpt-5",
                "--protocol",
                "openai_chat",
                "--profile",
                "codex",
                "--header",
                "X-Proxy-Audit: true",
                "--no-stream",
                "--output-dir",
                str(out_dir),
            ],
        )
        assert res.exit_code == 0, res.output
        assert "GENUINE / LIKELY AUTHENTIC" in res.output

        run_dirs = list(out_dir.glob("gpt-5_*"))
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]

        raw_jsonl = (run_dir / "raw.jsonl").read_text(encoding="utf-8")
        assert "sk-supersecret-99998888" not in raw_jsonl
        assert "sk-s...8888" in raw_jsonl
        assert len(raw_jsonl.strip().splitlines()) >= 10

        report_md = (run_dir / "report.md").read_text(encoding="utf-8")
        assert "GENUINE / LIKELY AUTHENTIC" in report_md
        assert "forensics" in report_md
        assert "fingerprint" in report_md
        assert "tools" in report_md
        assert "context" not in report_md.split("## Suite Scorecard")[1].split("## Red Flags")[0]

        report_json = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        assert report_json["verdict"] == "GENUINE / LIKELY AUTHENTIC"
        assert report_json["budget_safe"] is True

        # Verify profile + custom header actually hit the wire
        assert any(
            h.get("user-agent", "").startswith("codex_cli_rs/") and h.get("x-proxy-audit") == "true"
            for h in seen_headers
        )
    finally:
        server.shutdown()
        server.server_close()


def test_cli_protocol_auto_detects_chat_over_http(tmp_path: Path):
    class AutoHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            if self.path == "/v1/chat/completions":
                import httpx
                req = httpx.Request("POST", f"http://localhost{self.path}", content=raw_body)
                resp = _genuine_chat_handler(req)
                self.send_response(resp.status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp.content)
                return
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"not found"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), AutoHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        runner = CliRunner()
        out_dir = tmp_path / "results_auto"
        res = runner.invoke(
            app,
            [
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--api-key",
                "sk-auto-test",
                "--model",
                "gpt-5",
                "--protocol",
                "auto",
                "--no-stream",
                "--suite",
                "forensics",
                "--output-dir",
                str(out_dir),
            ],
        )
        assert res.exit_code == 0, res.output
        assert "openai_chat" in res.output
        report_json = json.loads(next(out_dir.glob("gpt-5_*/report.json")).read_text(encoding="utf-8"))
        assert report_json["protocol"] == "openai_chat"
        assert report_json["verdict"] == "GENUINE / LIKELY AUTHENTIC"
    finally:
        server.shutdown()
        server.server_close()
