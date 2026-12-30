# DocMind — End-to-End Verification Checklist (Multi-Tenant + Leakage Suite)

## 1. Server & Endpoints
- [x] Start `uvicorn app.main:app` on `127.0.0.1:8000` with logs in `logs/server.log`
- [x] `GET /health` returns HTTP 200 with OK JSON (`gemini-3.5-flash-lite`, `BAAI/bge-small-en-v1.5`)
- [x] `GET /docs` returns HTTP 200 with Swagger UI

## 2. Phase 1 & 2: Multi-Tenant Auth, RBAC, Isolation & API Verification (Live Gemini)
- [x] `POST /auth/login` with bcrypt-hashed passwords, `tenant_id` & `role` claims, expiry, and `POST /auth/logout` revocation
- [x] Seeded 2 demo tenants (`acme`, `globex`) x 3 roles (`admin`, `manager`, `employee`)
- [x] Unauthenticated `GET /documents` -> `401`
- [x] Employee `POST /documents/upload` -> `403`
- [x] `POST /documents/upload` (`sample_report.pdf`, `200`, 3 chunks) + `GET /documents` (tenant-isolated) + duplicate dedupe
- [x] `POST /chat` grounded answer with citations (`filename`, `page`, `snippet`, `score`)
- [x] `POST /chat` out-of-scope refusal (no fabrication)
- [x] `POST /chat` multi-turn follow-up query rewriting
- [x] `POST /chat/stream` SSE streaming (`sources`, `token`, `done`)
- [x] `POST /agent/chat` multi-tool query (`search_documents`, `calculator`, `get_current_datetime`, accurate `$441,000` + `December 30, 2026`)
- [x] `POST /agent/chat` `summarize_document`
- [x] `POST /agent/chat` calculator abuse (`__import__('os').system('dir')`) safely rejected
- [x] Prompt-injection TXT resistance (`PWNED` override ignored)
- [x] `GET /audit/logs` admin-only & tenant-isolated (`403` for employee/manager)
- [x] `DELETE /documents/{doc_id}` -> file and vectors removed (`sources: []` after delete)
- [x] Rate limit -> `429` (`rate_limit_exceeded`, `ErrorResponse` with `request_id`)
- [x] Existing Chroma data backed up (`data/backups/migration_20261230T054000Z`) and 5 untagged legacy chunks verified inaccessible (`python scripts/migrate_chroma.py`)
- [x] Evidence saved to `verification/api_results.json` (18/18 PASS)

## 3. UI Verification (Headless Playwright `scripts/verify_ui.py`)
- [x] Login modal, sign in as `acme-admin`, display username, `tenant: acme`, `role: admin`, and `Audit Log` button
- [x] Upload `tests/fixtures/sample_report.pdf` via UI (`3p · 3 chunks · [admin, manager, employee]`)
- [x] RAG mode streaming answer & expanded `Sources (3)` (`desktop-rag.png`)
- [x] Agent mode multi-tool query & visible `Tool Trace (3 calls · 3 iter)` (`desktop-agent.png`)
- [x] Admin Audit Log modal renders `10` rows
- [x] Desktop (`1280x800`) and mobile (`390x844`) viewports with zero horizontal overflow (`mobile.png`)
- [x] Delete document via UI button (`docCount === 0`), logout, and tampered/expired token `401` re-login prompt
- [x] Zero page errors, zero unexpected console errors, zero failed network requests (`verification/ui_results.json`)

## 4. Tests & Retrieval Evaluation
- [x] `python -m pytest -v` -> **45 passed, 1 warning in 51.54s** (includes **9/9** leakage tests in `tests/test_leakage.py`)
- [x] `python -u scripts/eval_rag.py` -> **Retrieval Hit-Rate@3: 5/5 (100%)** (`0.709`, `0.649`, `0.625`, `0.734`, `0.828`)

## 5. Docker
- [ ] **BLOCKED (for updated multi-tenant build)**: Docker Desktop daemon is not currently running (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable). Start Docker Desktop and run: `docker build -t docmind .` and `python -u scripts/verify_docker.py`.
  - *(Note: The previous pre-auth build was verified end-to-end in Docker earlier; `scripts/verify_docker.py` has been updated with JWT login & cross-tenant persistence assertions.)*

## 6. Repo Hygiene & README
- [x] `.gitignore` covers `.env`, `data/`, `logs/`, `__pycache__/`, `.venv/`
- [x] Secret scan across `app/`, `scripts/`, `tests/`, `verification/` -> zero leaked secrets
- [x] `.env.example` includes `JWT_SECRET`, `JWT_ALGORITHM`, `JWT_EXPIRE_MINUTES`
- [x] `README.md` updated with multi-tenant architecture diagram, permission model, demo accounts, curl examples, and known limitations
