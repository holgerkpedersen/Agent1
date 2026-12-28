---
name: linkedin-job-apply
description: Find LinkedIn job postings and apply to them — guest-API search, posting detail and apply-link extraction, CV tailoring, and the application ledger in this workspace
when_to_use: applying for jobs on LinkedIn, a job application or cover letter, finding job postings to apply for, checking whether a LinkedIn job posting is still open
tags: [jobs, linkedin, apply, career, playwright]
---

# LinkedIn Job Apply

Workflow for the request "find N jobs and apply for them" in this workspace.
Two phases: **discovery** (public guest API, no login) and **application**
(login required). Never invent a posting — every row must come from a real
fetch, with its URL.

## 0. The rules that keep this safe

- **No fabricated listings.** A job you did not fetch this session does not
  exist. Record the LinkedIn URL for every target.
- **Never auto-submit.** Filling and submitting an application is an
  irreversible external action with the user's identity. Draft, show the
  user the field values, get a yes, then click submit.
- **Never read or copy the user's Chrome profile** (`Cookies`, `Login Data`).
  A logged-in session uses a throwaway `user_data_dir` (see the `playwright`
  skill, section 4) with the *user* typing their own credentials.
- **Rate limits are real.** The guest API answers `429` after ~3 fast
  requests. Sleep 8-12 s between fetches and retry; do not hammer it.

## 1. Discovery — the guest job search API (no login)

`skills/linkedin-job-apply/search_jobs.py` wraps both endpoints below.
Run it instead of hand-rolling one-liners (PowerShell mangles Python quotes):

```powershell
python skills/linkedin-job-apply/search_jobs.py search --keywords "AI Engineer" --pages 2
python skills/linkedin-job-apply/search_jobs.py detail <linkedin-job-url>
python skills/linkedin-job-apply/search_jobs.py search --keywords "Python developer" --json
```

The two endpoints it uses. Both want a browser `User-Agent` — the default
`Python-urllib` agent gets an empty body.

| Purpose | URL |
|---|---|
| Search (10 cards/page) | `https://dk.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search?keywords=...&location=Denmark&start=0` |
| Detail | `https://dk.linkedin.com/jobs/view/<slug>-<jobid>` |

Search cards carry: `base-search-card__title` (title),
`hidden-nested-link` (company), `job-search-card__location` (location) and a
`datetime="YYYY-MM-DD"` (posted date). The detail page carries
`show-more-less-html__markup` (description HTML), the posting age, the
applicant count from `num-applicants__caption`, and the apply anchor
(`public_jobs_apply-link-offsite`).

**A 404 on the detail URL means the posting is closed.** Also treat the
literal string "No longer accepting applications" as closed. Check every
target this way right before applying — postings die between search and
submit.

## 2. The apply link is behind a login

On the public page the apply anchor is NOT the real target. It is a
signup redirect:

```
https://www.linkedin.com/signup/cold-join?source=jobs_registration&session_redirect=<job-url>
```

Two ways to a real application:

1. **External ATS** — many postings name their own portal in the description
   text (e.g. `axon-networks.hire.trakstar.com`). Grep the description for
   `.hire.trakstar.com`, `greenhouse.io`, `lever.co`, `smartrecruiters.com`,
   `workday` and apply there directly; no LinkedIn login needed.
2. **Easy Apply** — needs a signed-in LinkedIn session. Launch Playwright
   with a throwaway persistent profile, `headless=False`, let the USER log
   in (poll for the logged-in URL, save `storage_state`), then drive the
   Easy Apply dialog.

Easy Apply dialog order: contact info -> resume upload -> screening questions
-> review -> submit. Stop at **review** and hand the user the summary.

## 3. Application content

Per target, produce and keep alongside the ledger:

- 3-5 bullet CV summary re-written against the posting's own keywords
  (take the words straight out of the description — ATS filters match them).
- A short cover note (120-200 words): which of their requirements the
  candidate hits, with one concrete proof point each.
- The screening-question answers that will be asked (years of experience,
  salary expectation, right to work, notice period). Ask the user rather
  than guessing salary or notice period.

## 4. The ledger

`docs/job-targets.md` holds the current target list (company, title, URL,
posted date, applicant count, status). Update the status column as things
move: `to-apply` -> `drafted` -> `submitted` -> `rejected`/`interview`.

Rules for the ledger:

- One row per posting, LinkedIn URL in every row.
- Refresh the applicant count and the closed flag on each visit.
- Never delete a row — set its status, so the history stays readable.

## 5. Run order for "find 3 jobs and apply"

1. `search_jobs.py search` on 2-4 keyword variants; union by URL.
2. Drop closed postings (`detail` returns 404 or the closed string).
3. Rank: posted within ~3 weeks, Denmark/Copenhagen, and the description
   matching the candidate's stack.
4. `detail` the top 3-5, write them into `docs/job-targets.md`.
5. Draft the per-job CV bullets + cover note; show the user.
6. On a yes, follow the apply-link path from section 2.
