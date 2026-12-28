# Job targets — LinkedIn applications

Maintained by the `linkedin-job-apply` skill (`skills/linkedin-job-apply/SKILL.md`).
Every row is a posting fetched from LinkedIn in this workspace — no invented
listings. Refresh the applicant count and the closed flag on each visit; never
delete a row, change its `status` so the history stays readable.

Status values: `to-apply` -> `drafted` -> `submitted` -> `interview` /
`rejected` / `closed`.

## Selected targets (fetched 2026-12-28)

All three cards carried the badge "Rekrutterer aktivt" (actively recruiting) at
fetch time.

| # | Company | Title | Location | Posted | Applicants (at fetch) | Status |
|---|---|---|---|---|---|---|
| 1 | Danfoss | AI Developer, Agents | København | 2026-12-21 | 71 | to-apply |
| 2 | GN Group (GN Store Nord) | AI Developer – Agentic & Generative AI, Digital, Data & IT (DDI) | Ballerup | 2026-12-24 | 147 | to-apply |
| 3 | Tryg | AI Engineer – Claims AI, Nordic AI Hub | Ballerup (also Malmö/Stockholm) | 2026-12-22 | 100 | to-apply |

### 1. Danfoss — AI Developer, Agents

- URL: https://dk.linkedin.com/jobs/view/ai-developer-agents-at-danfoss-4504595277
- State at fetch: open, no ATS host named in the description (LinkedIn apply).
- Match keywords (copy these into the CV bullets):
  LLM-powered agents, multi-step AI workflows, RAG, LangChain / LangGraph /
  AutoGen, vector databases, embedding models, OpenAI / Azure OpenAI,
  open-weight models, prompt engineering, evaluation, guardrails, Databricks,
  Python, 2–5 years.
- Note: same role also posted for Odense — jobid 4504580920.

### 2. GN Group — AI Developer, Agentic & Generative AI (DDI)

- URL: https://dk.linkedin.com/jobs/view/ai-developer-%E2%80%93-agentic-generative-ai-digital-data-it-ddi-at-gn-group-4495430121
- State at fetch: open, no ATS host named in the description (LinkedIn apply).
- Deadline: **8 January 2027**; applications assessed continuously.
- Match keywords: multi-step agentic workflows, autonomous agents,
  generative AI, ML pipelines, retrieval, evaluation frameworks, Python,
  AI/LLM orchestration frameworks, MCP (Model Context Protocol), Azure,
  CI/CD, LLMOps/MLOps, 2–5 years.
- Note: CV **without a photo** (stated in the posting). Hiring manager
  Thomas Grønfeldt Senger (+45 27 79 99 47), unavailable 23 Dec – 3 Jan.

### 3. Tryg — AI Engineer, Claims AI (Nordic AI Hub)

- URL: https://dk.linkedin.com/jobs/view/ai-engineer-claims-ai-nordic-ai-hub-at-tryg-4505180262
- State at fetch: open, no ATS host named in the description (LinkedIn apply).
- Deadline: **17 January 2027**; interviews run continuously.
- Match keywords: Python services and APIs, document pipelines (OCR,
  classification, chunking, embeddings, indexing), vector and hybrid
  retrieval, grounded LLM and agent workflows, MCP, FastAPI, event-driven
  processing (Kafka), evaluation / regression checks / tracing
  (OpenTelemetry, Phoenix), containerized services, Databricks, PySpark,
  MLflow, Git, automated testing, CI/CD.
- Note: CV **without a photo** (stated in the posting). Contact Peter Brinch,
  Team Lead, AI Claims (+45 22 24 85 53). Applications only through the
  recruitment system, not by email. Background check for final candidates.
- Badge on the search card at fetch: "Rekrutterer aktivt" (actively
  recruiting).

## Verification log

| Date | Target | Closed flag | Applicants |
|---|---|---|---|
| 2026-12-28 | Danfoss — AI Developer, Agents | open (age: 1 uge siden) | 71 |
| 2026-12-28 | GN Group — AI Developer, Agentic & Generative AI | open (age: 4 dage siden) | 147 |
| 2026-12-28 | Tryg — AI Engineer, Claims AI | open (age: 6 dage siden) | 100 |

Re-check before applying:

```powershell
python skills/linkedin-job-apply/search_jobs.py detail "<linkedin-job-url>"
```

A 404 or the text "No longer accepting applications" means the row moves to
`status = closed`.

## Sourcing

Search that produced the shortlist (guest API, 2 pages, Denmark):

```powershell
python skills/linkedin-job-apply/search_jobs.py search --keywords "AI Engineer" --pages 2
```

Backup pool — live postings from the same search, not yet opened in detail.
Published dates and badges are as returned on 2026-12-28:

| Company | Title | Location | Posted | Badge | URL |
|---|---|---|---|---|---|
| Movia | AI-udvikler til Movia | København og omegn | 2026-12-21 | — | https://dk.linkedin.com/jobs/view/ai-udvikler-til-movia-at-trafikselskabet-movia-4503114651 |
| Columbus | Senior AI Engineer - Center of Excellence | København | 2026-12-17 | Rekrutterer aktivt | https://dk.linkedin.com/jobs/view/senior-ai-engineer-center-of-excellence-at-columbus-4466447217 |
| Twoday | Senior AI/ML Engineer | Københavns Kommune | 2026-12-12 | Rekrutterer aktivt | https://dk.linkedin.com/jobs/view/senior-ai-ml-engineer-at-twoday-4462528306 |
| BEUMER Group | Robotics Vision & AI Engineer | Aarhus | 2026-12-18 | Rekrutterer aktivt | https://dk.linkedin.com/jobs/view/robotics-vision-ai-engineer-at-beumer-group-4497327075 |
| Energinet | AI Engineer: Byg AI-løsninger som understøtter Danmarks energiinfrastruktur | Fredericia | 2026-12-08 | — | https://dk.linkedin.com/jobs/view/ai-engineer-byg-ai-l%C3%B8sninger-som-underst%C3%B8tter-danmarks-energiinfrastruktur-at-energinet-4500003267 |
| Spaak Technologies | Senior AI / LLM Engineer | København | 2026-11-30 | — | https://dk.linkedin.com/jobs/view/senior-ai-llm-engineer-at-spaak-technologies-4496210936 |
| Avallone | Software Engineer (AI) | Københavns Kommune | 2026-11-27 | — | https://dk.linkedin.com/jobs/view/software-engineer-ai-at-avallone-4495346276 |
| Corti | Senior Machine Learning Engineer | København | 2026-11-16 | — | https://dk.linkedin.com/jobs/view/senior-machine-learning-engineer-at-corti-4490108186 |
| spektr | AI Engineer | København | 2026-11-13 | — | https://dk.linkedin.com/jobs/view/ai-engineer-at-spektr-4499841962 |

Rows above are ordered newest first. A card's "posted" date is the date the
search API returns, not the application deadline — open the detail page before
treating a pool row as live.

Named in earlier searches but dropped from this table because their link was
not captured and no row may exist without one: KPMG Denmark, Danfoss Odense,
Mimica, Veo Technologies, MFT Energy, Sumary, Koda Tech. Re-run the search to
bring them back with URLs.

