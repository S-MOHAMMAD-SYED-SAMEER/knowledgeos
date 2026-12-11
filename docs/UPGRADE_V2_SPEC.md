# KnowledgeOS v2: Career Upgrade Spec

**For:** Claude Code (VS Code extension), working in `Documents\PRJs\knowledgeos\`.
**Owner:** Sameer. He reviews every step and must be able to explain every file afterwards.
**Goal:** turn KnowledgeOS from a well-tested local project into something that looks like enterprise AI work: a **live link**, **user login**, a **LangGraph agent**, and an **evaluation on a public dataset**. Hiring managers should be able to click it and see it working.

---

## 0. What already exists (don't rebuild)

Checked on 10 Dec 2026:
- FastAPI app (`app/`), PostgreSQL + pgvector, Alembic migrations
- Hybrid search (full-text + pgvector, RRF), local cross-encoder reranker, citation validation, abstention
- Docker + `docker-compose.yml` + `docker-compose.demo.yml` (keyless demo mode)
- GitHub Actions CI with 4 jobs (`test`, `windows`, `docker-build`, `audit`)
- Rate limiting (`app/api/rate_limit.py`) and cost/timing tracking (`app/observability/`)
- Evaluation on 52 questions over a 30-chunk, 10-document fixture corpus: Recall@5 0.9444, MRR 0.9081 (gold-v2, with reranker); 32 of 33 answers passed the citation check

**Missing, and what this spec adds:**
1. A live deployment (no public instance today)
2. Login / per-user access
3. An agent workflow (LangGraph is a common keyword in job posts)
4. An evaluation on a public dataset (today's corpus and questions were written for the project)

---

## 1. Rules for Claude Code

- Work in small steps. After each phase: run the full test suite, update `README.md` and `docs/`, and show Sameer a short summary of what changed and why, in plain English.
- Never commit secrets. `.env` stays git-ignored, and API keys only go in environment variables or AWS secrets.
- Keep the keyless demo mode working. The live site must run without spending money on model calls unless a logged-in user asks a real question.
- Keep CI green, including "CI must pass with no API keys set".
- Write down every decision with a reason in `docs/DECISIONS.md`, because Sameer will be asked "why did you choose X?" in interviews.
- Before anything that costs money or creates a cloud account or resource, stop and tell Sameer the exact cost and the step. He does sign-ups and payments himself.

---

## 2. Phases

### Phase 1: Deploy it live on AWS (most important)
- **Target:** one small EC2 instance running `docker compose` (app + Postgres/pgvector), HTTPS through Caddy, and a domain or the instance's public DNS.
- **Size:** the embedding model and cross-encoder need memory. Measure RAM use locally first (`docker stats`), then pick the smallest instance that fits with headroom. Tell Sameer the monthly cost from the AWS pricing page and whether his account's free credits cover it.
- **Deploy script:** `scripts/deploy_aws.md`, a step-by-step runbook Sameer can follow, plus any small scripts.
- **Health:** `/health` and `/ready` must pass on the live URL.
- **Demo by default:** the public page opens in demo mode. Real-model answers only for logged-in users (Phase 2), with the existing rate limiter.
- **Done when:** a stranger can open the link and try the demo, and the README shows the live link and how it's deployed.

### Phase 2: Login and per-user access
- Simple email + password login with hashed passwords and JWT sessions, or magic-link if it's simpler and safe. One admin role that can upload documents; normal users can only ask questions.
- Per-user rate limits and a per-user query log (question, answer status, latency, cost), using the existing observability code.
- Tests for: wrong password, expired token, user cannot upload, admin can upload, rate limit per user.
- **Done when:** the live site has a login, and the README explains the roles.

### Phase 3: LangGraph agent layer
- Add a LangGraph graph around the existing pipeline. Don't rewrite retrieval:
  `rewrite question → retrieve → rerank → answer → check citations → (pass) return | (fail once) retry with feedback | (fail twice or no evidence) abstain with a "send to a person" option`
- The citation check stays deterministic Python. The graph only orchestrates.
- Add a trace view per question: which nodes ran, how long each took, and why it abstained. Store it with the query log.
- Tests for each branch: pass first time, retry then pass, retry then abstain, no evidence.
- **Done when:** the README has a diagram of the graph, and the results table shows whether the agent changed grounded-answer rates (same 52 questions, honest numbers even if there's no improvement).

### Phase 4: Evaluation on a public dataset
- Choose a small, well-known public retrieval benchmark with documents and labelled relevant passages (for example a BEIR subset such as SciFact or FiQA). Check its licence and use a slice small enough to run on a laptop.
- Report Recall@5, MRR and nDCG@10 for: keyword only, vector only, hybrid, and hybrid + reranker.
- Keep the old fixture results too, with both clearly labelled.
- **Done when:** `docs/EVAL.md` has a public-benchmark section and the README results table has a new row.

### Phase 5: Show it
- Update the portfolio case study (`case-study-knowledgeos.html`) with the live link, the architecture diagram and the new numbers.
- Record a 60–90 second demo video with full synced subtitles (log in, ask a question, see citations, see an abstention, show the trace).
- Update the resume's KnowledgeOS lines (Sameer approves the wording).
- One LinkedIn post with this project's own video.

---

## 3. Suggested order and time

| Phase | Rough effort | Why this order |
|---|---|---|
| 1. Live on AWS | 1–2 days | A clickable link helps every application right away |
| 2. Login | 1 day | Needed before real-model answers go public |
| 3. LangGraph | 1–2 days | A keyword in many GenAI job posts |
| 4. Public eval | 1 day | Fixes the "synthetic data only" weakness |
| 5. Show it | 1 day | Turns the work into interview material |

---

## 4. First prompt to paste into Claude Code

```
Read docs/UPGRADE_V2_SPEC.md and the README. We're starting Phase 1 only.
First, without changing any code: measure how much RAM the app needs when it runs with docker compose (app + database, with the embedding model and reranker loaded), list what must change to run it on one AWS EC2 instance behind HTTPS, and give me the cheapest instance size that fits with headroom, with its monthly cost from the AWS pricing page.
Then propose the step-by-step plan for Phase 1 and wait for my OK before editing anything.
Explain everything in simple English, because I need to understand each step for interviews.
```
