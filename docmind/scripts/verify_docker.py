"""Step 5 Docker verification script: run container with JWT auth, check health/upload/chat, verify volume persistence."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import httpx

BASE_URL = "http://127.0.0.1:8001"
FIXTURE_PDF = Path("tests/fixtures/sample_report.pdf")
RESULTS_PATH = Path("verification/docker_results.json")
VOLUME_NAME = "docmind_verify_data"


def run_cmd(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=check)


def wait_for_health(timeout_s: int = 180) -> dict:
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/health", timeout=3.0)
            if r.status_code == 200:
                return r.json()
            last_err = f"HTTP {r.status_code}: {r.text}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2)
    raise RuntimeError(f"Container /health did not become ready within {timeout_s}s: {last_err}")


def login(client: httpx.Client, username: str, password: str) -> dict[str, str]:
    res = client.post("/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def main() -> int:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for cname in ("docmind-verify-1", "docmind-verify-2"):
        run_cmd(["docker", "rm", "-f", cname], check=False)
    run_cmd(["docker", "volume", "rm", "-f", VOLUME_NAME], check=False)
    run_cmd(["docker", "volume", "create", VOLUME_NAME])

    results: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image": "docmind",
        "volume": VOLUME_NAME,
    }

    try:
        # Container 1: fresh start, model download, login + upload + chat
        run_cmd(
            [
                "docker",
                "run",
                "-d",
                "--name",
                "docmind-verify-1",
                "-p",
                "8001:8000",
                "--env-file",
                ".env",
                "-v",
                f"{VOLUME_NAME}:/app/data",
                "docmind",
            ]
        )
        health1 = wait_for_health(timeout_s=240)
        logs1 = run_cmd(["docker", "logs", "docmind-verify-1"]).stdout
        results["container_1_health"] = health1
        results["model_loaded_in_container"] = "Loaded embedding model BAAI/bge-small-en-v1.5" in logs1

        with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
            headers = login(client, "acme-admin", "AcmeAdmin!2026")
            with FIXTURE_PDF.open("rb") as f:
                up = client.post(
                    "/documents/upload",
                    headers=headers,
                    files=[("files", ("sample_report.pdf", f, "application/pdf"))],
                )
            assert up.status_code == 200, up.text
            results["upload"] = up.json()
            doc_id = up.json()["documents"][0]["doc_id"]

            chat1 = client.post(
                "/chat",
                headers=headers,
                json={"question": "What is the total annual revenue?"},
            )
            assert chat1.status_code == 200, chat1.text
            results["chat_before_restart"] = chat1.json()
            assert "2,450,000" in chat1.json()["answer"] and chat1.json()["sources"]

        run_cmd(["docker", "rm", "-f", "docmind-verify-1"])

        # Container 2: new container mounted to SAME volume -> verify persistence & tenant isolation
        run_cmd(
            [
                "docker",
                "run",
                "-d",
                "--name",
                "docmind-verify-2",
                "-p",
                "8001:8000",
                "--env-file",
                ".env",
                "-v",
                f"{VOLUME_NAME}:/app/data",
                "docmind",
            ]
        )
        health2 = wait_for_health(timeout_s=240)
        results["container_2_health"] = health2

        with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
            acme_headers = login(client, "acme-admin", "AcmeAdmin!2026")
            globex_headers = login(client, "globex-admin", "GlobexAdmin!2026")

            docs_after = client.get("/documents", headers=acme_headers)
            assert docs_after.status_code == 200
            assert docs_after.json()["total"] == 1
            assert docs_after.json()["documents"][0]["doc_id"] == doc_id

            # Globex sees 0 documents
            globex_docs = client.get("/documents", headers=globex_headers)
            assert globex_docs.status_code == 200 and globex_docs.json()["total"] == 0

            chat2 = client.post(
                "/chat",
                headers=acme_headers,
                json={"question": "What are the known system limitations?"},
            )
            assert chat2.status_code == 200, chat2.text
            results["chat_after_restart_persisted"] = chat2.json()
            assert chat2.json()["sources"], "Expected persisted Chroma vectors after container restart"

        results["persistence_verified"] = True
        RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))
        return 0
    finally:
        for cname in ("docmind-verify-1", "docmind-verify-2"):
            run_cmd(["docker", "rm", "-f", cname], check=False)
        run_cmd(["docker", "volume", "rm", "-f", VOLUME_NAME], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
