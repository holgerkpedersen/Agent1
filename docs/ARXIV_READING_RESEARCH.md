# Research — Reading arXiv AI papers in Agent1

Goal: find improvements that let Agent1 read AI-related documents on
<https://arxiv.org>. Every claim about this repo below was checked against
the code; every arXiv fact was checked with a live request from this
machine.

External material is treated as UNTRUSTED input (decision #004) and is used
for framing only.

## 1. Current state — what the agent can and cannot do

| Question | Verified answer | Evidence |
|---|---|---|
| Any arXiv support? | None. The string `arxiv` does not occur in any workspace `.py` file. | `search` for `arxiv`, `*.py` → no files |
| Can it read a PDF? | No. `read_file` opens files with `encoding="utf-8"`, so a PDF fails with `UnicodeDecodeError` and returns `"Error reading file: ..."`. `.pdf` appears only in SKIP lists. | `agent_core/agent.py:1133-1157`, `agent_core/file_searcher.py:82`, `agent_core/commands/analyze_cmd.py:98` |
| Can it fetch a URL? | No, by design. `web_search` returns DuckDuckGo snippets only. | `agent_core/tools/web_search.py:1-8` ("Query-only: no arbitrary URL fetching (decision #006 — protects local services from SSRF)") |
| Is web content trusted? | No. Results carry the `[UNTRUSTED WEB CONTENT]` marker. | `agent_core/tools/web_search.py:48` (`UNTRUSTED_MARKER`), `:120` (prepended to every block), decisions #004 and #005 |
| Per-call read cap | 500 lines. | `agent_core/agent.py:1845` `_MAX_READ_LINES = 500` |

Consequence: the agent can *find* a paper (title, URL, snippet) but it
cannot *read* one. That is the whole gap.

## 2. Libraries present in this environment

Checked with `importlib.util.find_spec`:

- Present: `fitz` / `pymupdf`, `pdfplumber`, `pypdf`, `bs4`, `httpx`,
  `requests`.
- Absent: `feedparser`, `lxml`, `arxiv`, `trafilatura`, `markitdown`.

So a reader needs **no new dependency**. `pymupdf` extracts text from an
in-memory byte stream; the Atom XML of the API can be parsed with
`xml.etree.ElementTree` from the standard library.

## 3. Measured arXiv routes (live requests, paper 2402.08954)

| Route | Result | Size | Text yield |
|---|---|---|---|
| `http://export.arxiv.org/api/query?...` | 200, Atom XML, keyless | 3,583 B for `max_results=1` | metadata only |
| `https://arxiv.org/abs/<id>` | 200, `text/html` | 41,283 B | abstract page |
| `https://arxiv.org/html/<id>v1` | 200, `text/html` | 81,799 B | **23,794 chars** clean text from `<article>` |
| `https://arxiv.org/pdf/<id>` | 200, application/pdf | 799,887 B | 22,865 chars, 9 pages via `pymupdf` |

Two findings matter:

1. **The HTML route is the cheapest good route.** Clean `<article>` text
   (23.8k chars) costs 82 KB, versus 800 KB for the PDF. It is also
   structured (sections, MathML) and needs no PDF parser.
2. **Neither route fits one `read` call.** 23.8k chars is roughly 500+ lines
   of prose; the read cap is 500 lines (`agent_core/agent.py:1845`). A paper
   must be returned as a **paged** document, exactly like `read` pages a
   source file.

Caveat: the HTML version exists only for papers submitted in TeX/LaTeX
(arXiv HTML Papers project, `arxiv.org/abs/2402.08954`). Older papers need
the PDF fallback.

## 4. Access rules — do not get the agent rate-limited

Measured live from this machine:

- `https://arxiv.org/robots.txt`, `User-agent: *`: **`Crawl-delay: 15`**;
  `Allow: /archive`, `/year`, `/list`, `/abs`, `/pdf`, `/html`, `/catchup`;
  `Disallow:` `/e-print`, `/src`, `/ps`, `/dvi`, `/ftp`, and notably
  **`/api` and `/search`**. The header says: "Indiscriminate automated
  downloads from this site are not permitted". Other agents (Googlebot,
  bingbot, Applebot) get `Crawl-delay: 1` — a generic agent does not.
- `https://export.arxiv.org/robots.txt`: **`Disallow: /`** — the API host
  blocks crawlers entirely, so the API must only be called as the documented
  programmatic interface, never crawled.
- API Terms of Use (info.arxiv.org/help/api/tou.html): "When using the legacy
  APIs (including OAI-PMH, RSS, and the arXiv API), make **no more than one
  request every three seconds**, and limit requests to a single connection at
  a time."

Design rule that follows:

1. **One request per tool call**, and a **3 s minimum** between API calls,
   enforced with a monotonic clock in the tool — not left to the model.
2. **Result cap ≤ 10** (`web_search` uses the same cap:
   `MAX_RESULTS_LIMIT = 10`, `agent_core/tools/web_search.py:42`).
3. **No listing crawls, no pagination loops.** The API call is a single
   query; a paper is fetched by id.
4. **Do not call `/api` on `arxiv.org`** (disallowed there) — use
   `export.arxiv.org/api/query` only, and only as a keyless single query.
5. **Local text cache** so a re-read costs no request at all.

Note the tension: `Crawl-delay: 15` applies to crawlers, the API ToU's 3 s
applies to the API. A conservative implementation honours **15 s between
HTML/PDF page fetches** and 3 s between API queries.

## 5. Proposed improvement — one read-only tool: `arxiv`

A single tool with two modes keeps the surface small and stays inside
decision #006 (no arbitrary URL fetch): the host is **hard-coded to
`arxiv.org` / `export.arxiv.org`**, the model never passes a URL.

```
arxiv(mode="search", query="...", max_results=5)
  -> title, arXiv id, authors, date, categories, abstract  (from Atom API)

arxiv(mode="read", id="2402.08954", offset=1, limit=400)
  -> paged plain text of the paper, HTML first, PDF fallback
```

Why this shape:

- **Hard-coded host** = no SSRF surface, so #006 is respected rather than
  weakened. The model cannot point it at `localhost` or an internal service.
- **Paging with `offset`/`limit`** mirrors `read` (`agent_core/handlers/nlp_tools.py:1011`),
  so the existing read-streak and loop guards still apply.
- **`search` then `read`** matches how the agent already works
  (`web_search` then `read`), so no new prompting pattern is needed.
- **Return text under the `[UNTRUSTED WEB CONTENT]` marker** (decision #005).
  A paper is attacker-controlled text: an abstract must never trigger a
  sensitive tool call.
- **Local cache**: write the extracted text once under `.docs/arxiv/<id>.txt`
  so a second `read` of the same paper costs no request. This also respects
  the 3 s rule and the rate limit.

Cost of the cheapest useful answer: 1 API call (3.5 KB) for search, 1 HTML
GET (82 KB) for reading, instead of 800 KB per PDF.

## 6. Wiring checklist — every place `web_search` appears

A new tool must be added at all of these, or it will be invisible to the
model, blocked in plan mode, or missing from a subagent:

| Place | Line |
|---|---|
| tool schema (description + parameters) — **source of truth** | `agent_core/tool_schemas.py:675` |
| `NLP_TOOL_NAMES` (derived from the schema list) | `agent_core/tool_schemas.py:1052` |
| handler map (`"web_search": lambda a: ...`) | `agent_core/handlers/nlp_tools.py:612` |
| handler function | `agent_core/handlers/nlp_tools.py:1671` (`_nlp_web_search`) |
| agent import + method + exported name list | `agent_core/agent.py:258`, `:1066`, `:2039` |
| plan-mode allowlist (read-only tool) | `agent_core/modes.py:50` |
| researcher role `tools_allowed` | `agent_core/subagent_roles.py:177` |
| speculate branch allowlist | `agent_core/commands/speculate_cmd.py:57` |
| display strings ("searching …") | `agent_core/llm/tool_loop.py:2742`, `:2767` |
| read-only fanout fallback set | `agent_core/llm/tool_loop.py:142` |
| plan-verifier tool-tag regex | `agent_core/commands/plan_verifier.py:338` |
| fabricated-output tool-tag regex | `agent_core/commands/speculate_cmd.py:173` |
| provider alias map | `agent_core/llm/opencode_provider.py:437` |

The tool is read-only (plus a cache file), so it belongs in
`PLAN_MODE_TOOLS` next to `web_search`.

Three existing tests enforce this parity, so a missed spot fails loudly
rather than silently:

- `tests/test_agent_improvements.py:40` — handler table == `NLP_TOOL_NAMES`
- `tests/test_mcp_nlp_bridge.py:172` — no missing/extra handlers
- `tests/test_tool_schema_budget.py:90` — `NLP_TOOL_NAMES` == schema names

Note: `build/lib/agent_core/` holds a **stale copy** of these files (it shows
the same lines). Edit only `agent_core/`, or the grep will report each hit
twice.

## 7. Ranked recommendations

1. **`arxiv` tool, HTML-first, PDF fallback, paged** — the single change that
   closes the gap. No new dependency (`pymupdf` is installed).
2. **Extend `read` to accept `.pdf`** — small, general win: any local PDF
   becomes readable through the existing path instead of returning
   `Error reading file: 'utf-8' codec can't decode ...`. Extract text, then
   page it with the current offset/limit logic.
3. **Local text cache** under `.docs/arxiv/<id>.txt` — repeat reads cost no
   request; keeps the 3 s API rule easy to honour.
4. **Give the `researcher` role the new tool** (`agent_core/subagent_roles.py:177`).
   Its prompt already says "cite the source URL for every fact"; today it
   can only see snippets.
5. **Section-aware chunking** (intro / method / results / conclusion) so the
   model can jump to "the results section" instead of paging blindly. Do this
   only after (1) proves useful.

## 8. Limits and risks

- **Untrusted content is the main risk.** A paper can contain text that
  looks like an instruction. The `[UNTRUSTED WEB CONTENT]` marker plus
  decision #005 ("prevent automatic execution of sensitive tools based
  solely on web content") must be applied to paper text too, not only to
  snippets.
- **Rate limits.** One request per call, 3 s minimum between API calls, no
  listing crawls. A failure must be reported as a normal tool error, never
  retried in a loop.
- **PDF extraction quality.** Two-column layouts and equations extract as
  noisy text. The HTML route avoids this for TeX submissions; for scanned
  PDFs no text is available and the tool should say so instead of returning
  garbage.
- **No full-text search over many papers.** This proposal reads one paper at
  a time; it is not a corpus index. That is deliberate — a corpus would
  break the rate-limit rules.

## 9. Suggested next step

Implement recommendation (1) as a single read-only tool, plus (2) as a small
`read` improvement, with pytest coverage that mocks the HTTP layer (no live
network in tests): paging, HTML→text, PDF fallback, the untrusted marker,
the 3 s throttle, and the error path when neither HTML nor PDF is available.
