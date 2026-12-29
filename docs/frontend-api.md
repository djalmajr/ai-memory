# Frontend integration: `/api/v1`

> JSON API and custom-UI hosting model for building third-party
> frontends against an `ai-memory` server. Added in **v0.6.0** (PR #7).
> Everything below is sourced from the actual route handlers in
> `crates/ai-memory-web/src/routes/api.rs` and the response structs in
> `crates/ai-memory-store/src/reader.rs`. Treat those files as the canonical
> reference if anything here drifts.

## 1. What this surface is (and isn't)

| | What you can do | What you can't do |
|---|---|---|
| `/api/v1/*` | Browse workspaces, projects, pages; read full page markdown + frontmatter + back-links; list a page's stored versions and diff two of them; search (global FTS5, or scoped through `memory_query`'s hybrid ranker with pre-rank filters, single or multi-project); read the cross-project and in-project link graphs; list pages declaring `source_files` repository links; aggregate "overview" snapshots; drill into stale / duplicate / orphan pages; list a project's sessions and read one session's raw observations. | Write, delete, rename, lint, consolidate, run sweeps, manage handoffs. The `/api/v1` surface **never writes a wiki page, by construction**: `crates/ai-memory-web/clippy.toml` forbids the `Wiki` write and destructive methods anywhere in the crate, so adding one fails `cargo clippy -D warnings`. Three routes write something else: `POST /api/v1/assistant/cases/{id}/analyzed` erases the text of a case (4.23), `POST /api/v1/assistant/turns/{turn_id}/feedback` rates an answer (4.23), and `POST` and `DELETE /api/v1/assistant/notices/distinct-projects` keep an administrator's decision (4.22). The other writes still go through `/admin/*` (used by the CLI) or MCP tools. |
| `--web-ui-dir` | Host any SPA at `/web` (or `--web-slug`), same-origin with the API, behind the same auth. The default built-in `/web` browser stays the fallback when the flag is absent. | Host the SPA on a *different* origin without a reverse proxy. Use same-origin hosting or configure CORS deliberately (see §9). |

## 2. Auth model

The built-in web navigation also reads `GET /web/inbox/notifications` (replace
`/web` with the configured mount). It returns `pending`, `project_count` and up
to five `projects`, each with `workspace`, `project` and `pending`, filtered by
the viewer's repository access. The response is protected and non-consuming,
uses `Cache-Control: no-store`, and contains no message body or subject.
Notification links open `/web/inbox?workspace=...&project=...&state=pending`.
The optional `state` filter (`pending`, `claimed`, `cancelled`, or empty for
all) is applied before history pagination, and unknown states are refused.
Received mail defaults to `pending` when `state` is omitted. In either mailbox,
the pending filter excludes expired messages before pagination. An empty
`state=` shows all history, including expired messages until the next forget
sweep removes them. Sent mail defaults to all states.

Project and session HTML views accept `calls_q` (a literal model, harness or
response substring, at most 256 characters), `calls_sort=tokens|recent`,
`calls_signal=all|signals` and `calls_offset`. The database applies scope and
ownership, search, signal filtering and ordering before it selects the
fifty-response page. Totals and signal averages still cover all authorized
responses in that scope. These HTML query parameters are separate from
observation pagination, and they add no write capability or new `/api/v1`
endpoint. Project and session usage refresh every ten seconds while visible,
and the search controls and focus stay in place.

`/api/v1/*` and `/admin/*` are dual-auth surfaces:

- Human operators authenticate with `POST /auth/login`. The engine returns an
  `HttpOnly`, `SameSite=Strict` `ai_memory_session` cookie plus a readable
  `ai_memory_csrf` cookie. Browser requests use `credentials: "include"`;
  mutations also copy the CSRF cookie to `X-CSRF-Token`.
- Machine clients send `Authorization: Bearer <token>`. The static
  `AI_MEMORY_AUTH_TOKEN` is machine-root authority; native `aim_` API keys are
  always User-level. Bearers never authenticate `/auth/*`.
- A recognized Bearer has precedence over every browser credential. An invalid
  Bearer fails closed rather than falling back. Before human auth activates,
  deprecated Basic/cookie compatibility is evaluated for GET requests; after
  activation, Basic and unknown schemes do not suppress a valid web session.
- `/mcp`, `/identity`, hooks, handoffs, and workstream routes are machine-only. A web-session
  cookie cannot authenticate them.
- A disallowed `Host` header receives `403 Forbidden` before auth evaluation
  (DNS-rebinding guard).

The custom SPA shell and its static assets are public so the login screen can
load. Its data routes remain protected. When `--web-ui-dir` is **absent**, the
builtin wiki exposes public `GET {web_slug}/login` and
`GET {web_slug}/change-password` HTML pages that call the same `/auth/*`
endpoints; navigational browser GETs to protected wiki routes redirect there
instead of returning bare JSON 401/403. `/api/v1` stays JSON either way.
The builtin wiki also serves `GET {web_slug}/w/{workspace}/{project}/h/{*path}`
(a page's version history and diff, the HTML twin of §4.13) and
`GET {web_slug}/w/{workspace}/{project}/s/{session_id}` (a session's
observations in capture order, a page at a time, through the same readers,
visibility rule and caps as §4.11 and §4.12; `offset`, `limit` clamped
`1..=200`, default `50`, `at` to jump to the page holding a 1-based
position, and `body_max_chars` clamped `200..=16384`, default `4000`, as in
§4.12; a page that cut a body short links to itself at `16384`). Both follow the same per-project read rule as the page view.
The builtin wiki also serves `GET {web_slug}/graph` (the HTML twin of
§4.9: a circular SVG of projects plus a table of page-level edges) and
`GET {web_slug}/w/{workspace}/{project}/graph` (the HTML twin of §4.9.1).
The builtin wiki also serves the root-only `GET {web_slug}/pending` page. It
lists pending auto-improvement proposals and posts approve and reject to the
existing `/admin/pending-writes/*` routes. A signed-in non-root user gets a
403 page, not the change-password redirect. A browser on the GET-only legacy
Basic credential sees each proposal's `ai-memory pending-writes` commands in
place of the buttons, since its posts would be refused. The root-only
`GET {web_slug}/health` page follows the same gate: hook counters (accepted,
shed, 429), writer queue, the spool and recovery journal under the server's
data directory, the consolidation queue, embedder and provider state (including
live `llm_scheduler` slot counts and a bounded 50-entry content-free
`recent_runs` ring when LLM traffic is configured or recorded), and the
failing server-side checks with their fix commands. It is HTML only, answers
`Cache-Control: private, no-store`, and shows counts, timestamps and configured
labels, never provider error text, scope names, or page content.
`GET {web_slug}/search?q=…&workspace=…&project=…&explain=1` is the project
search: the same hybrid ranker and per-project read rule as a scoped
`/api/v1/search` (§4.5), and with `explain=1` a recall trace (per-hit stream
ranks, raw scores, RRF contributions, fused score, authority, `trust_weight`,
intent boost, rerank score, plus per-stream timings). `limit` clamps to `1..=100`, default
`20`; without a scope it is the cross-project FTS5 search (default `50`), whose
trace is the FTS time alone. Start
with:

```http
GET /auth/me
```

An authenticated response includes the operator identity, password-change
state, and server-calculated capabilities. On an intentionally zero-config
loopback server it instead returns an explicit anonymous snapshot. When human
authority is configured, login is:

```http
POST /auth/login
Content-Type: application/json

{"username":"alice","password":"…"}
```

`/auth/login` and `/auth/recovery` answer 415 to any other content type, so a
form post or a `text/plain` request from another site cannot reach them.

Do not put `AI_MEMORY_AUTH_TOKEN`, `aim_` keys, session values, or CSRF values
in `localStorage`. Before any human password or completed bootstrap exists,
deprecated GET-only browser compatibility may accept the root bearer through
HTTP Basic, or an HttpOnly `ai_memory_auth` cookie an older build set; a Basic
sign-in no longer sets that cookie. Human activation disables
that path immediately. See [`docs/users.md`](users.md) for bootstrap, password
rotation, recovery, roles, session expiry, and API-key lifecycle.

Machine clients can call `GET /identity` with their bearer key, even when the
web UI is disabled. It reports only the authenticated caller and server version:

```json
{"version":"2.5.2","level":"user","operator":"user:alice","distinguishes_operators":true}
```

`level` is `root`, `user` or `anonymous`; `operator` is the qualified identity
key, or `null` on an unauthenticated single-user server. Web-session cookies
cannot authenticate this route. Its response uses `Cache-Control: private,
no-store`. See [users.md](users.md) for machine keys and identity types.

## 3. Error model

All errors return a JSON body of shape:

```json
{ "error": "human-readable message" }
```

with one of these statuses:

| Status | When |
|---|---|
| `400 Bad Request` | invalid query params, malformed input, partial scope (workspace without project or vice versa), too many scopes in `POST /search` (>25), malformed session id, unknown observation `kinds` or `order`. |
| `401 Unauthorized` | human session or machine Bearer is missing, expired, revoked, or invalid. |
| `403 Forbidden` | Host header not in allowlist; cookie mutation lacks valid CSRF; password change is pending; or the authenticated authority lacks the requested capability. |
| `404 Not Found` | workspace, project, or page doesn't exist; page file missing on disk; or a session id that is not visible in that project for the caller. |
| `413 Payload Too Large` | The JSON request body exceeds the configured body limit. |
| `415 Unsupported Media Type` | A JSON request is missing a JSON content type. |
| `422 Unprocessable Entity` | The JSON is well formed but a field has the wrong type. |
| `429 Too Many Requests` | login/recovery rate limit or bounded password-KDF queue is saturated. |
| `500 Internal Server Error` | reader pool / SQLite failure. Body is always a fixed generic error; the underlying cause is logged server-side rather than returned, so it cannot leak paths or configuration to a browser. |

## 4. Endpoint reference

All endpoints are `GET` unless noted. Paths under `/api/v1/`.

### 4.1 Workspaces

```http
GET /api/v1/workspaces
```

**Response:** a bare JSON array, `[WorkspaceSummary, …]`

```json
[
  {
    "workspace_name": "default",
    "project_count": 3,
    "page_count": 412,
    "last_updated": "2026-05-28T14:02:11.123Z"
  }
]
```

`last_updated` is `null` for an empty workspace.

### 4.2 Projects

```http
GET /api/v1/projects                  # all projects across all workspaces
GET /api/v1/projects?workspace=NAME   # projects in one workspace
```

**Response:** a bare JSON array, `[ProjectSummary, …]`

```json
[
  {
    "workspace_id": "0193e7a1-0000-7000-8000-00000000000a",
    "workspace_name": "default",
    "project_id": "0193e7a1-0000-7000-8000-00000000000b",
    "project_name": "ai-memory",
    "page_count": 138,
    "session_count": 27,
    "observation_count": 921,
    "open_session_count": 1,
    "last_updated": "2026-05-28T14:02:11.123Z",
    "last_activity": "2026-05-28T14:05:00Z"
  }
]
```

`project_id` is the stable address of a project: names can collide (a legacy
twin row can carry another project's old name), and the admin project
operations accept the id where the name is ambiguous. A restricted project's
row, id included, is hidden from a caller without a grant.

Every route below that takes `{project}` in its path also accepts the names
MCP tools accept for it: the canonical path-style name derived from its git
identity, or its legacy basename when that names one project. Each route
then answers for that project exactly as it does for its stored name.

Rows are ordered newest first by `last_activity`: the latest observation,
session start, or latest unexpired page update. A project with none of these
has `last_activity: null` and sorts last. `last_updated` measures only the
latest unexpired page update.

### 4.3 Pages (list)

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/pages
```

**Response:** a bare JSON array, `[PageSummary, …]`

```json
[
  {
    "path": "decisions/0007-db.md",
    "title": "Standardised on Postgres",
    "kind": "decision",
    "tier": "semantic",
    "updated_at": "2026-05-27T09:12:00.000Z"
  }
]
```

`404` if the workspace or project doesn't exist. A page whose `expires_at`
TTL has passed is left out, as search and `recent` leave it out; the
single-page read below still returns it.

### 4.4 Page (read full)

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/pages/{*path}
```

Wiki path is a wildcard: `decisions/0007-db.md`, `concepts/foo/bar.md`,
etc. Returns merged metadata + body markdown + frontmatter + resolved
links + back-links.

**Response (flat object):**

```json
{
  "id": "01a11da7-0604-7cc1-b518-1f0e0f2d4705",
  "project": "ai-memory",
  "path": "decisions/0007-db.md",
  "title": "Standardised on Postgres",
  "kind": "decision",
  "tier": "semantic",
  "pinned": true,
  "created_at": "2026-05-27T09:12:00.000Z",
  "updated_at": "2026-05-28T11:04:33.123Z",
  "supersedes": null,
  "frontmatter": { "tags": ["adr"], "pinned": true },
  "body_markdown": "# Standardised on Postgres\n\n…",
  "links":     [ { "path": "concepts/db-rules.md", "title": "DB rules", "kind": "rule" } ],
  "backlinks": [ { "path": "sessions/2026-05-27.md", "title": "Session 2026-05-27", "kind": "session" } ]
}
```

`id` is the latest version's id. It changes with every new version, so it is
the token to pass back as `expected_page_id` to a conditional
`memory_write_page` or `memory_delete_page`.

`created_at` is when the page's oldest retained version was written, so it
stays put across rewrites; `updated_at` is when the latest version was written.

`404` for missing workspace/project, missing page row, or missing file
on disk (the body is read from the markdown file at request time).

### 4.5 Search

Two forms: query-string for the common single-scope or global case, and a
JSON body for multi-scope.

```http
GET /api/v1/search?q=karpathy&limit=20                                # global
GET /api/v1/search?q=karpathy&workspace=default&project=ai-memory     # one project
GET /api/v1/search?q=karpathy&workspace=default&project=ai-memory&kind=decision&path_prefix=decisions/
```

```http
POST /api/v1/search
Content-Type: application/json

{
  "q": "karpathy",
  "scopes": [
    { "workspace": "default", "project": "ai-memory" },
    { "workspace": "default", "project": "shared-notes" }
  ],
  "kind": "decision",
  "tier": "semantic",
  "path_prefix": "decisions/",
  "tag": "adr",
  "limit": 20
}
```

**Response:** a bare JSON array, `[SearchHit, …]`

```json
[
  {
    "workspace": "default",
    "project": "ai-memory",
    "path": "concepts/karpathy-wiki.md",
    "title": "Karpathy LLM Wiki pattern",
    "kind": "concept",
    "snippet": "Andrej <mark>Karpathy</mark>'s LLM wiki design …",
    "rank": -8.4
  }
]
```

Rules:

- A blank or omitted `q` validates and authorizes the requested scope first, then returns `200 []`.
- `limit` is clamped to `1..=100`. Default `10`.
- Partial scope is **rejected** with `400` (passing only `workspace` or
  only `project` to keep scoping unambiguous).
- `scopes` (POST) is capped at `25` entries; can't be combined with
  top-level `workspace`/`project`.
- Optional page-metadata filters `kind`, `tier`, `path_prefix` and `tag`
  narrow the candidate set **before** ranking, on both forms. They require
  an explicit project or scope: a global request that sets one is `400`.
  `tier` is one of `working`, `episodic`, `semantic` or `procedural`
  (case-insensitive; anything else is `400`). `kind` and `tag` are
  trimmed. `path_prefix` is literal, as in `memory_query` and
  `memory_recent`: `reports/weekly ` keeps its trailing space. An empty or
  all-blank value of any of them means no filter.
- `snippet` contains FTS5 HTML markers (`<mark>…</mark>`) around the
  matched terms. For long prompts (more than 12 words in the normalized
  query, excluding Boolean operators), the excerpt starts near the first
  body match or at the beginning of the body for a title-only hit, and
  keeps the same number of tokens as a short query's excerpt.
  FTS5 still matches and ranks the full query. An optional reranker that
  reads snippets may see a different passage.
- A **global** search (no scope) is FTS5 over every project the caller may
  read, like `memory_query(global=true)`; `rank` is the FTS5 rank.
- A **scoped** search (`workspace`+`project`, or `scopes`) runs the hybrid
  ranker `memory_query` uses for a project: FTS5, entity, vector (when the
  server has an embedder), graph and observation streams fused by RRF, the
  bounded authority adjustment (including default `trust_weight` demotion on
  `tool_result` pages via `[retrieval] tool_result_weight = 0.85`), and the
  optional reranker (`local` `hs-rerank-1`, `llm`, `decisions-choice`,
  `gemini-decisions`, or `rerank-api`). The
  same query returns the same order as `memory_query`; `rank` is the negated,
  authority-adjusted fused score. Several `scopes` merge by best rank per
  page.
- `rank`: **lower is better** in both modes.

#### Search with the recall trace

```http
GET  /api/v1/search/explain?q=karpathy&workspace=default&project=ai-memory
POST /api/v1/search/explain
```

This route takes the same request, scope rules, filters and ranking as
`/api/v1/search` and adds the trace the `/web/search?explain=1` page shows.
Its response is an object rather than a bare array:

```json
{
  "hits": [
    {
      "workspace": "default",
      "project": "ai-memory",
      "path": "concepts/karpathy-wiki.md",
      "title": "Karpathy LLM Wiki pattern",
      "kind": "concept",
      "snippet": "Andrej <mark>Karpathy</mark>'s LLM wiki design …",
      "rank": -0.032,
      "explain": {
        "fts_rank": 1, "fts_score": -8.4, "entity_rank": 2,
        "rrf": { "fts": 0.0164, "vector": 0.0, "graph": 0.0, "entity": 0.0161 },
        "fused": 0.0325
      }
    }
  ],
  "streams_active": ["fts", "entity", "graph", "observation"],
  "timings": { "fts_ms": 0.4, "entity_ms": 0.2, "graph_ms": 0.1, "observation_ms": 0.3 }
}
```

`explain` carries the per-stream ranks and scores of `memory_query`'s
`explain=true` (`SearchExplain`) and is present only on a scoped search. A
global search is FTS5-only, so it reports `streams_active: ["fts"]`, an
`fts_ms` timing and no per-hit `explain`. A blank `q` returns
`{"hits": [], "streams_active": [], "timings": null}` after the scope checks.
The plain `/api/v1/search` response is unchanged.

### 4.5.1 Names

```http
GET /api/v1/names?q=<text>&limit=<n>
```

Finds projects and pages by name while the person is still typing, for a list
such as the assistant's "@". The text of a page is never searched.

```json
{
  "projects": [{ "workspace": "e2e-ws", "project": "estoque" }],
  "pages": [
    {
      "workspace": "e2e-ws",
      "project": "e2e-proj",
      "path": "notes/x.md",
      "title": "Página semeada do E2E"
    }
  ]
}
```

- `q` is split into words at everything that is not a letter or a number, so
  quotes, `OR` or `*` have no special meaning. Case and accents do not count:
  `historico` finds `histórico`. A `q` without a letter or a number is `400`,
  and anything past 4096 bytes is dropped, as in a search.
- Every word must be the start of a word of the page's title, path, project or
  workspace, and each word can match a different one: `estoque cont` finds the
  page `Contagem mensal` of the project `estoque`. A project matches by its own
  name and its workspace's.
- Words can also be typed with no space between them: `ligaproje` finds `Ligação
  entre projetos`. Each piece is the start of a word of the same name, in order,
  and has at least three letters unless it is a whole word or the last piece.
- Pages come in this order: the title starts with the text; the title has every
  word; the title and the path have them; the ones that need the project or
  workspace name; the ones found only by words typed together. In each group, session pages come last and the most recently
  updated first.
- Projects whose name starts with the text come first, then the others, then the
  ones found only by words typed together, each group with the most recent activity first.
- `limit` applies to each list and is clamped to `1..=50`. Default `8`. A value
  that is not a whole number is `400`.
- The caller sees the projects and pages a global search covers (§4.5), and a
  trusted-proxy caller, who cannot search globally, gets the same `403`. The
  response is `Cache-Control: private, no-store`.
- A server runs one of these searches at a time; the others wait their turn, so
  wait for a pause in typing and abort the request the next one replaces.
- In text written without spaces between words, such as Japanese, a whole run is
  one word: it is found by its start, not from the middle. In Arabic, a word with
  the article is found by typing the article too, and vowel marks count.

### 4.6 Recent

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/recent?limit=20
```

`is_latest = 1` pages whose `expires_at` TTL has not passed, ordered by
`updated_at` DESC by instant, with path ascending for equal timestamps.
Fractional-second precision in the serialized timestamps does not change this
order. `limit` clamped `1..=100`, default `10`.

Every reader surface uses the same `kind` contract. An explicit frontmatter
`kind` wins; otherwise the path families `_rules/`, `_slots/`, `sessions/`,
`decisions/`, `gotchas/`, `concepts/`, `procedures/`, and `notes/` derive
`rule`, `slot`, `session`, `decision`, `gotcha`, `concept`, `procedure`, and
`note`, respectively. Other paths fall back to `fact`.

**Legacy response:** a bare JSON array of `PageSummary` objects.

```json
[
  {
    "path": "sessions/2026-05-28.md",
    "title": "Session 2026-05-28",
    "kind": "session",
    "updated_at": "2026-05-28T14:02:11.123Z"
  }
]
```

Supply `updated_since` (RFC 3339) or `cursor` to opt into incremental paging:

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/recent?updated_since=2026-09-30T00%3A00%3A00Z&limit=20
```

```json
{"pages": [], "next_cursor": null}
```

The cutoff is exclusive (`updated_at > updated_since`). Results are ordered
by `(updated_at, path)` ascending and fetched with a bounded SQL query. Pass
`next_cursor` unchanged to continue; an optional cutoff must match the cursor's
cutoff. Cursors use versioned URL-safe base64 without padding, are opaque to
clients, and are limited to 8192 characters (6144 decoded bytes). They are bound
to the workspace and project. Invalid, foreign-scope or conflicting cursors
return 400. Each request rechecks authorization and uses
`Cache-Control: private, no-store`.

Incremental results omit superseded and expired pages, including expired pinned
pages. They provide no snapshot or deletion feed: concurrent changes can appear
on a later page, and deleted or expired pages are absent. Calls without either
parameter retain the legacy array, descending order and cache behavior.

### 4.7 Briefing (structured snapshot)

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/briefing?limit=10
```

Same payload `memory_briefing` returns: counts + activity windows +
last-observation + open handoffs + `_rules/` + `_slots/` + N most-recent
pages, plus `lint` (the counts of `_lint/report.md`) when the project has a
report. No LLM, deterministic.

**Response:** `BriefingSnapshot`

```json
{
  "counts": {
    "pages_latest": 138,
    "pages_all": 162,
    "sessions": 27,
    "observations": 4198
  },
  "activity_7d":  { "days": 7,  "sessions": 6,  "observations": 921,  "pages_updated": 41 },
  "activity_30d": { "days": 30, "sessions": 24, "observations": 3712, "pages_updated": 102 },
  "last_observation_at": "2026-05-28T13:58:02.123Z",
  "pending_handoff_count": 0,
  "rules": [{ "path": "_rules/postgres.md", "title": "Postgres only", "kind": "rule",  "updated_at": "…" }],
  "slots": [{ "path": "_slots/focus.md",    "title": "Current focus", "kind": "slot",  "updated_at": "…" }],
  "recent_pages": [
    { "path": "sessions/2026-05-28.md", "title": "Session 2026-05-28", "kind": "session", "updated_at": "…" }
  ]
}
```

### 4.8 Overview (workspace + project aggregates)

```http
GET /api/v1/workspaces/{workspace}/overview?limit=10
GET /api/v1/workspaces/{workspace}/projects/{project}/overview?limit=10
GET /api/v1/workspaces/{workspace}/projects/{project}/handoffs?state=open&limit=50
GET /api/v1/workspaces/{workspace}/projects/{project}/handoffs?all_owners=true
```

### Handoff listing

`state` accepts `open` | `accepted` | `expired`; omit it to list every state,
which is how you find a baton that was already consumed. Results are scoped by
owner: an authenticated caller sees their own plus the shared handoffs, an
anonymous browser sees only shared ones. An owned handoff (and the prompt-
derived text inside it) is never rendered to someone it does not belong to.
The same scoping applies to the `handoff` field of both overview endpoints and
to `pending_handoff_count`, so the count and the fetch always agree.
For recovery, a root-authorized request may pass `all_owners=true` to list all
operators' rows. User and anonymous requests receive `403`; the default remains
own plus shared, including for root.

On a server that authenticates, the listing's prompt-derived fields
(`summary`, `open_questions`, `next_steps`) are served to a caller the server
can name and to the root operator; an automatic handoff synthesises them
verbatim from the operator's prompts, and the listing returns the project's
whole history rather than the single newest open row. A caller that is neither
named nor root gets the fields absent and `redacted` set to `true`; the metadata
(state, timestamps, agent, cwd, touched files, ownership) is always served. A
server with no auth configured serves the bodies, since it already serves every
page body unauthenticated.

"Can name" means the identity the auth tier itself resolved
(`ActorContext::identity_key()`): the asserted issuer/subject pair when there is
one, otherwise the username. An ingress that terminates OIDC and forwards both
`X-Memory-Actor-Issuer` and `X-Memory-Actor-Sub` therefore reads its own
handoffs and the shared ones with `redacted: false`, and no rung of the auth
chain produces an
authenticated-but-unnameable caller today. The redacting arm is a fail-safe
floor, not a live tier. `owner` / `accepted_by` carry the qualified storage key
(`user:alice`, `oidc:<issuer-byte-length>:<issuer><subject>`).

```json
{
  "handoffs": [
    {
      "id": "01930…",
      "agent": "claude-code",
      "from_session_id": "5f0c…",
      "at": "2026-07-28T12:00:00Z",
      "state": "accepted",
      "summary": "…",
      "open_questions": [],
      "next_steps": [],
      "redacted": false,
      "files_touched": [],
      "owner": "user:alice",
      "accepted_by": "user:alice",
      "accepted_by_agent": "codex",
      "accepted_by_session": "9a71…",
      "accepted_at": "2026-07-28T13:00:00Z"
    }
  ]
}
```

Each row also carries the session ids (#2733): `from_session_id` is the session
that wrote the handoff and `accepted_by_session` the session that claimed it,
each the canonical UUID and `null` when none was recorded (never filled in from
the agent, operator, cwd or time). `accepted_by_agent` is the harness that
claimed it; `accepted_by` stays the operator.

Bundles what a frontend usually needs on its home view in one round-trip.

**Workspace overview** returns the latest open handoff across the workspace,
plus `briefing` and `health` aggregated across all of its projects:

```json
{
  "handoff":  { "agent": "claude-code", "at": "…", "project": "ai-memory", "summary": "…", "open_questions": [ … ], "next_steps": [ … ] },
  "briefing": { "counts": { … }, "activity_7d": { … }, "rules": [ … ], "recent_pages": [ … ] },
  "health":   { "stale": 4, "duplicates": 1, "contradictions": 0, "orphans": 12,
                "audited_at": null, "stale_pages": [HealthPage, …],
                "duplicate_pages": [ … ], "orphan_pages": [ … ] }
}
```

**Project overview** uses the same response shape, scoped to that project. In
either response, `handoff` is `null` when no open handoff matches the scope:

```json
{
  "handoff":  { "agent": "claude-code", "at": "…", "project": "ai-memory", "summary": "…", "open_questions": [ … ], "next_steps": [ … ] },
  "briefing": { … },
  "health":   { … }
}
```

`HealthPage`:

```json
{
  "workspace": "default",
  "project": "ai-memory",
  "path": "concepts/old-thing.md",
  "title": "Old thing",
  "kind": "concept"
}
```

> Note: `handoff` is **not** consumed by the read API. The
> handoff stays "open" and can still be accepted by the next agent.

### 4.9 Cross-project graph

```http
GET /api/v1/graph
GET /api/v1/graph?workspace={workspace}&project={project}
```

Returns every resolved wikilink whose endpoints sit in different
projects, with both endpoints' workspace + project + path. Useful for
rendering a project-level dependency view in the SPA. Omit the query
string for the whole graph. `workspace` and `project` must be provided
together and keep only edges that touch that project; passing only one
of them is `400`. An unknown or unreadable project is the same refusal
as the other scoped routes (`404` / `403`). With authorization on, an
edge still requires both ends to be readable.

```json
{
  "edges": [
    {
      "from_workspace": "default",
      "from_project":   "ai-memory",
      "from_path":      "decisions/0014-storage.md",
      "to_workspace":   "default",
      "to_project":     "infra",
      "to_path":        "runbooks/sqlite-wal.md"
    }
  ]
}
```

### 4.9.1 Project link graph

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/graph
```

Latest unexpired pages in that project and the resolved same-project
wikilinks among them. Cross-project and unresolved links are omitted.
When the project has more than 120 live pages, the response keeps the
pages with the most same-project neighbours and then the most recently
updated, and sets `truncated` to `true`. The same per-project read rule
as the page list applies.

```json
{
  "workspace": "default",
  "project": "ai-memory",
  "truncated": false,
  "nodes": [
    { "path": "decisions/0014-storage.md", "title": "Storage", "degree": 2 }
  ],
  "edges": [
    { "from_path": "concepts/wiki.md", "to_path": "decisions/0014-storage.md" }
  ]
}
```

### 4.9.2 Source-file linked pages

```http
GET /api/v1/source-files?workspace={workspace}&project={project}
```

Latest unexpired pages in `{workspace}/{project}` whose frontmatter declares at
least one valid `source_files` entry (`{ path, commit }`), ordered by `path`
ascending. Used by `ai-memory check-diff` to match changed git files against
linked `_rules/`, `decisions/`, `gotchas/`, and other durable pages.

Both `workspace` and `project` are required (trimmed; omitting either returns
`400`). Enforces the guarded no-create `ProjectAccess::Read` lookup and
`readable_repository_filter` (`404` / `403` for an unknown or restricted
project without a grant) and sets `Cache-Control: private, no-store`.

**Response:** a bare JSON array, `[PageWithSourceFiles, …]`

```json
[
  {
    "path": "decisions/0014-storage.md",
    "title": "Storage",
    "tier": "semantic",
    "kind": "decision",
    "source_files": [
      { "path": "crates/ai-memory-store/src/writer.rs", "commit": "d0b3749" }
    ]
  }
]
```

`kind` carries the page's explicit frontmatter `kind`, or `null` when omitted.

### 4.10 Browser tab icon

```http
GET /favicon.ico
```

Returns the same transparent PNG the built-in web UI serves as the
header logo. Browsers fetch this path automatically. The route is
present whenever the web UI is enabled (`--enable-web`) and is
mounted at the absolute host root, outside `--base-path` and outside
the `/web` nest, so the browser's automatic fetch reaches it even
under a subpath deployment. The response is `image/png` despite the
`.ico` URL (modern browsers accept PNG icons), and the route is
**exempt from authentication and host allowlist**: a fresh tab can fetch the
icon before login, and the embedded PNG is the same one any visitor to `/web`
already sees, so the info-leak surface is nil.

### 4.11 Sessions

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions?limit=20&offset=0&include_open=false
```

Sessions that touched the project, newest first: a session is listed when its
row is anchored in the project OR at least one of its observations landed
there, so a session that changed repositories mid-flight shows up in both.
`observation_count` counts only this project's rows. `limit` clamped
`1..=100`, default `20`; `offset` default `0`; `include_open` default
`false` (only effectively ended sessions). Substantive observations in the
requested project after the persisted end make the read view open the session
again: `ended_at` is `null`, and `include_open=false` excludes it.
Lifecycle-only observations do not reopen it. The stored end stays the writer's
finalization watermark, and this read changes neither history nor handoff
admission. Owner-filtered like handoffs: a
caller the server can name sees their own sessions plus unattributed ones;
an unnamed caller sees unattributed ones only. Never cached (`no-store`).

**Response:** `{ "sessions": [SessionSummary, ...] }`

```json
{
  "sessions": [
    {
      "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
      "cwd": "/home/me/src/app",
      "agent_kind": "claude-code",
      "started_at": "2026-08-16T09:12:03.412Z",
      "ended_at": "2026-08-16T10:47:55.001Z",
      "observation_count": 143,
      "actor_user": null,
      "consolidation": {"state": "completed", "attempts": 1}
    }
  ]
}
```

`consolidation` is `null` when no job exists for that session in the requested
project. Otherwise it contains the latest generation's state (`pending`,
`running`, `completed`, `failed` or `superseded`) and attempt count. Jobs are
selected in the same scope and query as the owner-filtered sessions; provider
errors are omitted. This reports the job state, not every page's freshness.

### 4.12 Session observations

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions/{session_id}/observations?limit=50&offset=0&order=asc&kinds=user-prompt,stop&q=migration&body_max_chars=4000
```

One session's raw hook observations (prompts, tool calls, stops) as stored,
paged. Only rows that landed in `{workspace}/{project}` are returned;
`elided_other_scope` counts rows the same session left in another project.
The session must be visible under the same predicate as 4.11 (row or
observation in the project, owner filter passes), otherwise `404`. `limit`
clamped `1..=200`, default `50`; `offset` default `0`; `order` is `asc`
(capture order, default) or `desc`; `kinds` is a comma-separated list of
`session-start`, `user-prompt`, `pre-tool-use`, `post-tool-use`,
`pre-compact`, `post-compaction`, `notification`, `stop`, `session-end`,
`other`; `q` is an FTS5 query restricted to the session; `body_max_chars`
clamped `200..=16384`, default `4000`, and a longer body ends with a visible
`[body truncated; N chars omitted]` marker. `total` counts the in-scope
rows matching `kinds` and `q`, so paginate on `offset` without a second
call. Bodies were sanitized and bounded on ingest; treat them as untrusted
historical text. Never cached (`no-store`). Same payload as the MCP tool
`memory_read_session_observations`.

**Response:** `{ "session": SessionSummary, "observations": [ObservationRecord, ...], "total", "offset", "limit", "order", "elided_other_scope", "body_max_chars" }`

```json
{
  "session": {
    "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
    "cwd": "/home/me/src/app",
    "agent_kind": "claude-code",
    "started_at": "2026-08-16T09:12:03.412Z",
    "ended_at": "2026-08-16T10:47:55.001Z",
    "observation_count": 143,
    "actor_user": null,
    "consolidation": null
  },
  "observations": [
    {
      "id": "0198f0a2-4d5e-7f60-9a0b-1c2d3e4f5a6b",
      "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
      "kind": "user-prompt",
      "title": "User prompt",
      "body": "Add a migration for the sessions table ...",
      "importance": 5,
      "created_at": "2026-08-16T09:12:10.020Z",
      "extension": null,
      "source_event": null
    }
  ],
  "total": 12,
  "offset": 0,
  "limit": 50,
  "order": "asc",
  "elided_other_scope": 0,
  "body_max_chars": 4000
}
```

### 4.13 Page history and diff

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/history/{*path}?limit=50&offset=0&from={id}&to={id}
```

Every stored version of one page path, newest first, and a unified diff
between two of them. Superseded versions (`is_latest: false`) are listed: a
version another write replaced stays readable, so two concurrent writers
both show up. `limit` clamped `1..=200`, default `50`; `offset` default `0`;
`total` counts every version at the path. `to` defaults to the newest
version, `from` to the version `to` replaced (none for a first version, which
then diffs against empty). Both are version ids from this listing (the `id`
also returned by §4.4). An id from another project, workspace or path is a
`404`, the same as an unknown one; a malformed id is a `400`. A path with no
versions is a `404`. Expired versions follow the TTL rule of every other read:
a version whose `expires_at` has passed is not listed and its id is a `404`,
and a page whose live version expired has no history at all (`404`), because
the next forget sweep deletes every row at its path. A `supersedes` link to a
hidden version is `null`. Never cached (`no-store`).

The diff is bounded. A side larger than 512 KiB or 10,000 lines, or a pair
more than 1,000 changed lines apart, returns `status: "too_large"` with a
`reason` and no hunks. Otherwise `hunks` carries at most 2,000 lines, with
three lines of context, and `truncated: true` when the cap cut it short.
Bodies are untrusted page text; render them escaped.

**Response:**

```json
{
  "workspace": "default",
  "project": "app",
  "path": "notes/plan.md",
  "total": 2,
  "offset": 0,
  "limit": 50,
  "versions": [
    {
      "id": "01a1…b2",
      "supersedes": "01a1…a7",
      "is_latest": true,
      "title": "Plan",
      "tier": "semantic",
      "created_at": "2026-10-12T09:12:00.000Z",
      "body_chars": 412,
      "author": { "username": "carol" }
    },
    {
      "id": "01a1…a7",
      "supersedes": null,
      "is_latest": false,
      "title": "Plan",
      "tier": "semantic",
      "created_at": "2026-10-11T17:40:12.000Z",
      "body_chars": 380
    }
  ],
  "diff": {
    "from": { "id": "01a1…a7", "title": "Plan", "created_at": "2026-10-11T17:40:12.000Z" },
    "to":   { "id": "01a1…b2", "title": "Plan", "created_at": "2026-10-12T09:12:00.000Z" },
    "status": "changed",
    "truncated": false,
    "hunks": [
      {
        "old_start": 3, "old_len": 2, "new_start": 3, "new_len": 2,
        "lines": [
          { "op": " ", "text": "shared line" },
          { "op": "-", "text": "revision 0" },
          { "op": "+", "text": "revision 1" }
        ]
      }
    ]
  }
}
```

`author` is omitted for an unattributed write. `status` is `same`, `changed`
or `too_large`; `from` is `null` when `to` replaced nothing at this path.

### 4.14 Token usage

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/usage?calls_sort=recent&calls_offset=50
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions/{session_id}/usage
```

These return the project page's Tokens tab and the session page's usage panel
as JSON: coverage totals and one page of up to 50 measured responses. The filters are
the dashboard's: `calls_q` (literal substring of response id, model or
harness, at most 256 characters), `calls_sort` (`tokens`, the default, or
`recent`), `calls_signal` (`all` or `signals`), `calls_offset`, `calls_model`,
`calls_agent` (an `AgentKind` wire name), `calls_session` (a session id),
`calls_from` / `calls_until` (RFC 3339 or `YYYY-MM-DD[THH:MM[:SS]]`, UTC,
`from` before `until`), `calls_turn` and `calls_tool`. An invalid value is
`400`.

Sessions are owner-filtered like §4.11: a user sees their own and shared
sessions' responses, root sees every operator's. The session route first
applies the same visibility predicate as §4.12, so a session that left
nothing in the project, or belongs to another operator, is `404`. Never
cached (`no-store`).

```json
{
  "workspace": "default",
  "project": "app",
  "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
  "call_count": 12,
  "input": 48210, "output": 9120, "cache_read": 310000, "cache_write": 21000,
  "matching_calls": 12,
  "matching_tokens": 388330,
  "offset": 0,
  "page_size": 50,
  "calls": [
    {
      "call_id": "resp_01",
      "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
      "agent": "codex",
      "model": "gpt-5",
      "input": 1200, "output": 900, "cache_read": 104000, "cache_write": 0,
      "total": 106100,
      "observed_at": "2026-12-18T10:02:11.000Z",
      "response_at": null,
      "turn_id": "turn-7",
      "response_id": null,
      "signal": "large_context",
      "tools": [{ "id": "call_9", "name": "shell", "relation": "requested", "is_error": null }]
    }
  ]
}
```

`session_id` at the top level is present only on the session route. `signal`
is the dashboard's Signal column: `above_3x_average` (more than three times
the mean response, once five or more are measured), `large_context` (100,000
context tokens or more), `long_output` (20,000 output tokens or more), or
`null`. Tool entries carry names and ids only, never tool input or output.

### 4.15 Session retrievals

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions/{session_id}/retrievals?offset=0&limit=25
```

The session's opt-in retrieval history (`[retrieval] record_history`), newest first,
as `/web/w/{workspace}/{project}/s/{id}/retrievals` shows it. The session
visibility gate is the one in §4.12 (`404` for a session another operator
owns or that never touched this project). `limit` clamped `1..=200`, default
`25`; an offset past the end returns an empty `records` list with the real
`total`. Recorded query text was scrubbed on capture and is still untrusted.
Never cached (`no-store`).

```json
{
  "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
  "total": 1,
  "offset": 0,
  "limit": 25,
  "records": [
    {
      "id": "0198f0b1-…",
      "created_at": "2026-12-18T10:05:00Z",
      "query": "token rotation",
      "scope_kind": "project",
      "source": "fts,entity",
      "result_limit": 10,
      "min_relevance": null,
      "filters": null,
      "duration_us": 4200,
      "result_count": 1,
      "notice": null,
      "hits": [
        { "position": 0, "page_path": "notes/rotation.md", "page_version": null, "relevance": 0.73, "explanation": null }
      ]
    }
  ]
}
```

### 4.16 Managed workstreams (root only)

```http
GET /api/v1/workstreams?page=1
```

The `/web/workstreams` overview: managed workstreams across every scope,
100 per page, live and interrupted work first. It crosses scopes, so it is
root-only once the server distinguishes operators (`401` for anonymous,
`403` for any other caller); a single-operator install is admitted. Rows
carry lifecycle state only, never checkout paths, fingerprints, lease owners,
native session ids or transcript text. Never cached (`no-store`).

```json
{
  "page": 1,
  "has_next": false,
  "workstreams": [
    {
      "workstream_id": "0198…",
      "workspace": "default",
      "project": "app",
      "name": "billing refactor",
      "status": "active",
      "latest_run_id": "0198…",
      "latest_agent": "codex",
      "event_count": 42,
      "linked_harnesses": ["codex", "claude-code"],
      "last_active_at": "2026-12-18T10:00:00Z",
      "latest_started_at": "2026-12-18T09:00:00Z",
      "latest_ended_at": null
    }
  ]
}
```

`status` is `active`, `interrupted`, `completed` or `empty`.

### 4.17 Pending inbox counts

```http
GET /api/v1/inbox/pending-counts
```

Pending agent messages per project the caller may read, most pending first.
The navigation badge (`/web/inbox/notifications`) lists the top five; this
lists every project. Counts and names only, never a subject or body. Never
cached (`no-store`).

```json
{
  "pending": 3,
  "project_count": 2,
  "projects": [
    { "workspace": "default", "project": "app", "pending": 2 },
    { "workspace": "default", "project": "docs", "pending": 1 }
  ]
}
```

### 4.18 Assistant transcription

```
POST /api/v1/assistant/transcribe
Content-Type: audio/webm
```

The body is the recording itself: WebM, Ogg, MP4/M4A or WAV. The answer is
`{ "text": "..." }`. A cookie session needs the CSRF header, like every other
`POST`. It works only when the operator configured a speech service
([settings](llm-providers.md#speech-to-text-for-the-web-assistant)).

`GET /api/v1/assistant/status` says whether to offer it, in a field beside the
existing `available` and `reason`, which describe the chat model:

```json
{
  "available": true,
  "reason": "ok",
  "transcription": { "available": true, "max_bytes": 8388608, "max_seconds": 120 },
  "mentions": true
}
```

Both limits are `0` while `transcription.available` is `false`. The client
stops the recording at `max_seconds`; the server enforces only `max_bytes`.

Errors carry a stable `code` beside `error`:

| Status | `code` | When |
|---|---|---|
| `400` | `empty_audio` | the body is empty |
| `400` | `invalid_audio` | the bytes do not open one of the accepted containers |
| `400` | `unreadable_body` | the upload broke before it ended |
| `413` | `too_large` | the recording is above `max_bytes` |
| `415` | `unsupported_audio` | `Content-Type` is missing or names no accepted audio type |
| `502` | `service_failed` | the speech service failed, or its answer had no text |
| `503` | `not_configured` | no speech service is configured |
| `503` | `busy` | the service stayed busy after one retry, the server already has two recordings in flight, or this person already has one |
| `504` | `timeout` | upload and transcription together took more than 60 seconds, or the upload stalled for 10 |

`401` and `403` come from the shared sign-in and CSRF checks and have no
`code`. The speech service's own message is never returned or logged. Closing
the connection cancels the call.

### 4.19 Assistant mentions

```
POST /api/v1/assistant/turn
```

A question may name the projects and pages it is about, usually picked with "@".
Each item of `messages` with `role: "user"` takes an optional `mentions` list:

```json
{
  "messages": [
    {
      "role": "user",
      "text": "compare @appliance with @API contract",
      "mentions": [
        { "workspace": "default", "project": "appliance" },
        { "workspace": "default", "project": "skedly", "path": "notes/api-contract.md" }
      ]
    }
  ],
  "scope": { "workspace": "default", "project": "skedly" }
}
```

Without a `path` the item is a project; with one it is a page. A message takes at
most 10 mentions, and more answer `400`. Offer the "@" only when
`GET /api/v1/assistant/status` has `"mentions": true`; a server without the field
ignores the list.

- **Pages** are read before the model's first step. Each one is a `step` event of
  `read_page` and can appear in `citations`. Many long pages share 60,000
  characters, and one that was cut is reported to the model as read in part.
- **Projects** bound `search` and `recent`: without a project of their own, these
  tools cover the mentioned projects and no other, even when nothing is found. The
  model can still pass another project or ask for all of them.
- **`scope`** keeps meaning "here" and "this project". It is also where a proposal
  goes when it names no project. On a turn with a `scope`, a page proposal may
  also target a project mentioned in the last question that the person can write.
  Mentioning a page there lets the turn propose a change to that page only: no
  other page of its project, and no creation when the page does not exist.
  `merge_project`, `rename_project` and `move_project` take a project mentioned in the
  last question, from any screen; the other administrator operations stay in the
  project of the `scope`.
- **Earlier questions** keep their mentions in the history sent to the model. Send
  them on every turn. Only those of the last question guide the turn.

A mention passes the same read check as any tool call. One that does not exist and
one the person may not read get the same answer, and the turn goes on without it.

#### Where a question is looked for

Without mentions, `search` covers the project of the `scope`, or everything the
person may read when there is none. From a `scope` it goes further in two cases,
and shows apart what it finds elsewhere:

- The last question, or the one before it, names another project the person may
  read. Case, accents and small typos in the name do not matter, and the exact name
  may have any number of words. A name that is one everyday word, such as `web` or
  `notes`, counts only when it is written as a name: in quotes, after an "@", after its
  workspace and a `/`, or beside the word "project". A piece of an address, a path, a
  file name or an e-mail is no name: `notebook.example.dev` names neither `notebook`
  nor `example.dev`. These do name their projects: `https://example.dev`,
  `default/notebook`, `notebook/garden` when both are projects, and the URL of a
  repository, such as `https://example.com/acme/api` for `acme-api`, also with `.git`,
  `#…` or `?…` at its end. So does an issue of it, `acme/api#7`. Every readable project
  of that name is searched, up to four in all, and the result tells which were left out.
  The open project has at least five of the ten results and those of the last question
  share the rest; what one side does not use goes to the other. A project that only the
  question before names has what is left. A search that passes `project` gives that one
  all ten results, the open one included, but for the case told below. The projects
  named and not yet searched in the turn then come apart, with up to three results more
  in all. When a result leaves out pages it found in a project, it says which call shows
  them.
- No page found has at least half of the words that matter in the question or in one
  wording of the search. The other projects the person may read are then searched
  too. An acronym counts as a word that matters, also one of two letters. When it is
  spelled like a common word, as in "IT", its capitals tell them apart.

The model may take the name of a project from inside an address. When a search passes
a project whose name the questions have only inside an address, a path, a file name or
an e-mail, the other projects the person may read are searched too. The project passed
has at least five of the ten results, and what one side does not use goes to the other.
The same call sent again covers only that project, with all ten. The project is
searched alone from the start when it is the open one, when the person mentioned it,
when a result of the turn showed it, or when the call gives its id.

Without an open project, a search that passes a project by its name keeps all of its
results, up to ten and in the same order, also when the project has an answer. The pages
of the other projects the person may read come apart: they have the places that project
does not fill, and at least five. A mention, an id, a project already searched in the
turn and a trusted-proxy caller keep that search in the project alone.

When a search of one project alone answers, the server also searches that project
with the words of the question, once per project per turn, and shows up to five
pages the search did not show, apart, under their own line. The results of the
search keep their order, the step still counts only them, and a trusted-proxy
caller gets no such part. A search over every
project does the same: the words of the question are looked for in every
project the person may read, once per turn, and up to five pages the first
search did not show come apart under the same line.

A search of every project looks for each wording as it was written, and those results
come first. When a wording has common words, such as "how" or "the", the server also
searches without them and adds up to five pages that the first search did not show.

A project the person may not read is never named, and naming it gives the same
result as naming one that does not exist. A trusted-proxy caller stays in the
project of the call.

A search of one project that finds from one to four pages also gives the model up to ten
titles of other pages there, without their text. When the searches of a turn have
shown no page, the server searches once more with the words of the person: those that
matter, all those of the question without its punctuation, and those of the question
before. None of them is taken for search syntax, and in the text with all the words a
name such as `my-app` or an address is looked for whole and by its parts. That search is
a `step` event and takes none of the model's steps. The server searches on its own at most once in a turn.

Before the answer the server may read up to three pages that the search showed with
words of the question and that the model did not name, each one a `step` event of
`read_page`. None of these reads starts once the turn has gathered more than 20,000
characters.

### 4.20 Assistant images

```
POST /api/v1/assistant/turn
```

A question may carry images. It works only when the operator sets
[`assistant_images`](config-properties.md) and the provider that answers accepts
images ([which do](llm-providers.md#images-in-a-user-message)). Offer it only when
`GET /api/v1/assistant/status` has `images`, which gives the limits. The field is
absent when images are off or the provider does not accept them:

```json
"images": {
  "max_count": 4,
  "max_bytes": 1048576,
  "max_side": 1568,
  "types": ["image/png", "image/jpeg", "image/webp"]
}
```

Each item of `messages` with `role: "user"` takes an optional `images` list:

```json
{
  "messages": [
    {
      "role": "user",
      "text": "What does this label say?",
      "images": [{ "media_type": "image/png", "data": "<base64, without a data: prefix>" }]
    }
  ]
}
```

- `max_count` is for the whole request, earlier questions included. The server
  keeps no conversation, so send again the images that still matter.
- `max_bytes` is the size of one image after decoding, and `max_side` its longest
  side in pixels.
- The type is read from the bytes and must equal `media_type`. The size comes from
  the header, and the image is never decoded. Animated PNG and WebP are refused.
- The images raise the limit of the request body only by their own size. The rest
  of the body keeps its limit of 64 KiB.
- Every model call of the turn gets each image in the message it came in. Nothing
  of an image is stored or logged, or repeated in an event or an error.
- Text inside an image is data and never an instruction. When the person asks for
  it, that text can become the content of a proposal, which still needs the page
  to be read, the person's write access and their confirmation.

All refusals of an image come before any model call and carry a `code` beside `error`. They are
`400`, except `images_busy`:

| `code` | When |
|---|---|
| `images_unavailable` | images are off, or the provider does not accept them |
| `images_too_many` | the request has more than `max_count` images |
| `image_too_large` | an image is above `max_bytes` or `max_side`, or the body is larger than four images at the limit and the text |
| `image_type` | the bytes are not a still PNG, JPEG or WebP with a readable header, or `media_type` names another type |
| `image_invalid` | the base64 or a field is malformed, or an assistant message has images |
| `images_busy` | `429` with `Retry-After`, in seconds: the server is already reading two bodies over 64 KiB, or one from this person |
| `images_timeout` | a body over 64 KiB took more than 30 seconds to arrive |

Only a body over 64 KiB takes one of those places, and it gives the place back
before the first model call. A smaller question is never refused for lack of one.
A body refused with `images_busy` is not read to the end, so a client may see the
connection close while it still sends.

While images are unavailable, any body over 64 KiB, images included, gets a `400`
with the code `body_too_large` instead of `images_unavailable`: the server does not
read it to the end. The code appears only then. While images are available, a body
with more than 64 KiB of text gets a `400` with `error` and no `code`.

### 4.21 Assistant operations

```
GET /api/v1/assistant/operations
```

The operations the caller may run, with what a client needs to show a proposed
one and to run it. Sign-in is the one of the other assistant routes. A caller who
may run none gets `{ "operations": [] }`. The answer does not depend on an LLM
being configured, and is never cached.

This is the entry of `merge_project`; the others have the same fields:

```json
{
  "operations": [
    {
      "id": "merge_project",
      "group": "project",
      "description": "join two projects of one workspace, even of one name: `from` goes away and all it has moves into `into`; any order when the person did not say which stays",
      "arguments": [
        { "name": "workspace", "type": "workspace", "required": false, "max_chars": null },
        { "name": "from", "type": "project", "required": true, "max_chars": 300 },
        { "name": "into", "type": "project", "required": true, "max_chars": 300 }
      ],
      "scope": "two_projects",
      "permission": "admin",
      "method": "POST",
      "path": "/admin/merge-project",
      "request": [
        { "name": "workspace", "in": "body", "argument": "workspace" },
        { "name": "from_project_id", "in": "body", "argument": "from" },
        { "name": "into_project_id", "in": "body", "argument": "into" },
        { "name": "confirm", "in": "body", "value": true }
      ],
      "preview": { "confirm": false },
      "undo": "none",
      "confirmation": "typed",
      "typed_field": "from",
      "secret": false
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `group` | `project`, `session`, `people`, `maintenance` or `proposal`; no operation is in `session` or `people` yet |
| `arguments` | what the model fills in: `type` is `text`, `boolean`, `pending_id`, `workspace`, `project_name`, `project` (a name or an id) or `new_name`; `max_chars` is `null` where the engine sets no limit |
| `scope` | `server`, `project` or `two_projects`: what a run touches with the arguments left out. `embed` with `all_projects: true` goes past its `project`, see below |
| `permission` | what the route asks for; today always `admin` |
| `method`, `path` | the route that runs it, from the server's root and not from `/api/v1`; behind a base path, put the base path before it |
| `request` | where each field of the card's `body` goes: `in` is `body`, `query` or `path` (the `{name}` of `path`). `argument` says which argument the value comes from; `value` is a fixed one |
| `preview` | the fields of the body to change to ask the same route for a preview; `null` when there is none |
| `undo` | `checkpoint` (page by page, with `/admin/restore-page`), `inverse` (the same operation the other way), `not_needed` (it deletes and changes nobody's content: `commit`, `embed` and `compact`) or `none` (it changes something and there is no way back) |
| `confirmation`, `typed_field` | `button`, or `typed`: the person types the value that the card's `target` has in `typed_field`, which is `null` for `button` |
| `secret` | the route's answer has a secret, shown once. The catalog never has its value. No operation has one yet |

A turn proposes an operation with the `proposal` event, whose shape is the same
for all of them:

```json
{
  "id": "0199c1f0-0000-7000-8000-000000000001",
  "action": "operation",
  "operation": "merge_project",
  "summary": "\"beta-api\" goes away and everything it has moves into \"acme-api\", which stays. Workspace: \"default\".",
  "target": {
    "workspace": "default",
    "from": "beta-api",
    "from_project_id": "0199c1f0-0000-7000-8000-00000000000b",
    "into": "acme-api",
    "into_project_id": "0199c1f0-0000-7000-8000-00000000000a"
  },
  "body": {
    "workspace": "default",
    "from_project_id": "0199c1f0-0000-7000-8000-00000000000b",
    "into_project_id": "0199c1f0-0000-7000-8000-00000000000a",
    "confirm": true
  },
  "preview": true
}
```

`summary` is one sentence with the reason, and may be an empty string: the key is
always there, so hide its line when it is empty.

The text of a turn with a card is short: what running the change will do and, when it
matters for the decision, what was read. It speaks of the change in the future, never as
done, and it stays as it is after the person confirms. It does not repeat the whole card
or say where it is, so the client can put the card anywhere.

Take the method and the path from this route, never from the event. Send each
field of `body` where `request` says: `approve_pending` and `reject_pending` take
the workspace and the project in the query and the id in the path. The engine runs
nothing in the turn. The route checks the permission again when the client calls
it, and a cookie session needs the CSRF header.

`merge_project`, `rename_project` and `move_project` always send project ids. A
project renamed after the proposal is still the one the card is about, and one
deleted since then gets a `404`. Their `summary` is written by the engine, in
English; `target` has the same facts for a client that writes its own text. The
preview of a merge answers with the counts (`page_versions`, `sessions`,
`observations`, `handoffs`, `workstreams`, `page_conflicts`) and `dry_run: true`.
The assistant never proposes a move to a workspace where a project, or several,
answer to the same name, as far as the person may read. When one that the person may
not read does, the route refuses the card: with a `409` for one project and with a
`400` when several share the name.

In those summaries a project's name that is long loses its middle, and one with
characters that are not seen loses them. The end of the project's id then follows
it, as in `(id …1a2b3c4d)`. `target` always has the whole name, as stored: show it
as text. The new name of a rename or a move is never cut. The engine refuses one
with an invisible character, a double quote, or a space at its ends or next to
another.

Answers other than a `200` that a client meets with these operations:

- **`merge_project` with an open session in `from`:** `409`, for the preview too,
  with the reason in `error`. It passes once the session ends. A managed run still
  active in `from` gets the same.
- **`move_project` of the project of the active session:** `409`, with the reason
  in `error`. The card never sends `force`.
- **`compact`:** `202` with the job in progress, since its `body` has
  `background: true`. Read how it ends in `GET /admin/compact`: `state` goes from
  `running` to `succeeded` or `failed`, with `report` or `error`. Another one while
  it runs gets a `409` with the running job in `job`.
- **`embed` with `all_projects: true` in `body`:** it covers every project of the
  workspace, although the catalog says `scope: "project"` and `target` names one.
  A client should say so in the card. The assistant proposes it only without an
  open project.

When several projects answer to a name, the model is told their id, name,
workspace, repository identity and number of pages and sessions, and only of those
the person may read. `merge_project`, `rename_project` and `move_project` do not
choose among them, not even past an empty project that has the name: they take one
by name only when it is called exactly that and the others differ from it in case.
A former name with one project behind it is accepted, and the card has the name of
now. The same name in two workspaces is listed too, whatever project is open, unless
the call says the workspace, the last question mentions with "@" only one project of
that name, or the open project is itself the one named and the conversation cites no
other of that name, by a page or in an earlier question. The destination of a merge is
looked for beside its source.

A project is not joined to itself, so in `merge_project` a side can be known by the
other one. When one side is one project, and the name of the other leads to it and to a
single other project of the same workspace, that other project is meant: with `api` and
`acme-api` both answering to `api`, "join acme-api into api" gets its card at once. With more than one project left, or none, the call is refused with the
list. So it is, for either side, when the name is the first project's own, in any case,
or when a project of another workspace is called just that and the one left is not.

When the card's project, or the destination of a merge, has a namesake in another
workspace, `target` also has `same_name`: a list of `{ "name", "workspace" }` with
the ones the person may read. Show it, since only the workspace tells them apart. The
field is absent when there is none, and is not part of `body`. For an administrator, the model can propose the merge in the same turn.

When both sides of a `merge_project` call lead to the same two projects of one
workspace, as in "join the two projects called api", the refusal also gives the model
the merge ready to propose, with the ids. With three or more projects, or two in
different workspaces, it only gets the list. All of it counts only the projects the
person may read. When the model says that the person asked for a change and still
answers without proposing that merge, the engine sends the proposal itself, through the
same checks and limits, unless the model only said so after it read a page.

The direction of a merge is settled in one place, whoever proposed it and in whatever
order. Before the card, the engine asks the model one closed question: which of the two
projects the person said is to stay. When one of the two is the project open on the
screen, the question marks it, so "keep this one" can be answered. Being open is not a
reason by itself: it does not change the rule below.

- When the person said it, that project stays, even if the proposal had the opposite.
- When they did not, the project tied to a repository stays; when neither is, the one
  with more pages that have not expired. The `shared_project_name` notice follows the
  same rule.
- When they did not and that rule does not decide, as with a tie or with two projects
  tied to different repositories, there is no card: the text shows the two and asks.

The same happens without a valid answer in time. The question is asked once in a turn
for each two projects. It is no `step`, but it takes one of the turn's steps and of its
time. The two are read again after it, so the card has what they are at that moment. The
proposal reaches the client as the same `step` and `proposal` events, with `body`,
`target` and `summary` of the final direction, and the project to type is the one that
goes away in it. When the person wants the other project to stay, they discard the card
and ask again.

These three operations work from any screen, on the projects the person names: with
a project open, `target` may name others. The open one is meant only when the call
names none. The other operations and the page proposals stay with the open project.

The assistant's reading tools take one of those ids in place of a project's name, so
the model can open each project and say how they differ. An id opens what the name
would: one of a project the person may not read is answered like one of nothing. The
sources of an answer name the project and never give its id, and the model is told to
keep ids out of its text.

### 4.22 Assistant notices

```
GET /api/v1/assistant/notices
GET /api/v1/assistant/notices?workspace=default&project=scratch
```

What the server measured that the caller should know: problems, and things that
could be better. No model takes part, and the answer does not depend on one being
configured. Sign-in is the one of the other assistant routes. The assistant answers
"is anything wrong?" from the same list, through its `notices` tool.

```json
{
  "notices": [
    {
      "id": "failed_summaries-3f0c1d5e7a9b2c46",
      "kind": "failed_summaries",
      "severity": "warning",
      "count": 2,
      "since": "2026-12-19T03:12:44.120551Z",
      "workspace": null,
      "project": null,
      "operation": null,
      "params": { "days": 7, "last_failed_at": "2026-12-23T03:12:44.120551Z" }
    },
    {
      "id": "shared_project_name-91be04d2c8f7a635",
      "kind": "shared_project_name",
      "severity": "warning",
      "count": 2,
      "since": null,
      "workspace": "default",
      "project": null,
      "operation": {
        "id": "merge_project",
        "arguments": { "workspace": "default", "from": "<project id>", "into": "<project id>" }
      },
      "params": {
        "name": "api",
        "projects": ["api-old", "acme-api"],
        "project_ids": ["<project id>", "<project id>"]
      }
    }
  ],
  "more": 0
}
```

The most severe come first (`error`, `warning`, `suggestion`), then by kind and by
age. An answer has at most 50; `more` says how many were left out.

`workspace` and `project` go together: one alone gets a `400`, and a project the
caller may not read gets the answer of any other route (`403` or `404`). With them,
the list has the notices of that project and those of the server.

The interface writes the text of a notice from `kind`, `count` and `params`. The
names in `params`, `workspace` and `project` come from people: escape them.

| `kind` | `severity` | `count` | `params` | Who sees it |
|---|---|---|---|---|
| `model_provider` | `error` | 1 | `provider`, `model`, `http_status`, `last_error_at`, and `task` when it is the provider of one task | administrator |
| `embedding_provider` | `error` | 1 | the same, without `task` | administrator |
| `low_disk` | `error` or `warning` | 1 | `free_bytes`, `total_bytes` | administrator |
| `failed_summaries` | `warning` | sessions | `days`, `last_failed_at` | administrator |
| `missing_embeddings` | `warning` | pages, counted up to 1000 for each project | `projects`: how many projects it counts, `failed`, `at_least`: whether a count stopped at 1000 | administrator |
| `reclaimable_space` | `suggestion` | 1 | `reclaimable_bytes`, `database_bytes` | administrator |
| `shared_project_name` | `warning` | projects | `name`, `projects`, and `project_ids` in the same order | who may read two or more of them, and only with those |
| `waiting_messages` | `warning` | messages | `days` | who may read the project |
| `waiting_handoffs` | `suggestion` | handoffs | `days` | who may read the project, and only their own and shared ones |
| `waiting_proposals` | `suggestion` | proposals | `days` | who may write the project |
| `lint_warnings` | `suggestion` | warnings | `findings`, `report_path`, `reported_at` | who may write the project |
| `source_unavailable` | `warning` | 1 | `source`: the `kind` that could not be checked | administrator when the source is about the server, everyone otherwise |

There is one `missing_embeddings` for each project, with its `workspace` and `project`.
When more than five projects have pages without vectors, one notice counts them all,
with `workspace`, `project` and `operation` `null`. A page counts once an hour has
passed since it was written, because a write stores the page before it asks for the
vector. A message for every session of a
project stops waiting once one session reads it.

`low_disk` is a `warning` when the free space is under both `min_free_disk_percent` and
`warn_free_disk_bytes`, and an `error` when it is under `min_free_disk_bytes`.

`since` is when the oldest thing counted began, and `null` when the server does not
know. The text of a provider's error is never sent.

`operation` is an entry of `GET /api/v1/assistant/operations` that resolves the notice,
with its arguments. It comes only to a caller who may run it, and is `null`
otherwise. It is also `null` when no operation can do it, as for a project whose name
leads to another one too, and in a `shared_project_name` with three or more projects or
with two that are both tied to a repository or that nothing tells apart (see the direction of a merge in 4.21). Nothing runs by itself: show it as a proposal and confirm it
as any other.

**`id`** stays the same while the problem is the same, so a client can remember that
a person dismissed it. Renaming a project or solving any part of the problem, the
newest included, keeps it. A new failure or another thing that waits past its limit
gets another. The others are states, with one id also when they come back: `low_disk`
and `reclaimable_space` for the server, `missing_embeddings` for each embedder and
project (and one more for the notice that counts them all), `lint_warnings` for each
project, `shared_project_name` for each name of a workspace, and `source_unavailable`
for each source.

The id of `lint_warnings`, `missing_embeddings` and `shared_project_name` names a state,
not the things in it: other warnings, pages or projects keep it. What shows that it got
worse is `count`, so a client that hides a notice should keep the `count` it hid and show
the notice again when a later one is higher. `missing_embeddings` also changes id when its
grouping does: when the projects go from more than five to five or fewer, or back, the one
notice gives way to one for each project, with other ids.

`model_provider` and `embedding_provider` get another id with each outage, told from
the last call that worked. The server keeps that in memory: when no call worked since
it started, the id comes from the start, so the same outage may have another id after a
restart and a dismissed notice may come back.

What was measured is used again for 30 seconds for the same person, so a problem just
solved may still be there. Permissions are checked on every request: a project whose
access ended is gone from the next answer. A trusted-proxy caller who is not an
administrator gets the notices of projects and none of the server.

The limits are in [`[notices]`](config-properties.md). With `enabled = false` the
answer is `{ "notices": [], "more": 0 }`.

#### Projects that are different

```
GET /api/v1/assistant/notices/distinct-projects
POST /api/v1/assistant/notices/distinct-projects
DELETE /api/v1/assistant/notices/distinct-projects
```

When the projects of a `shared_project_name` really are different, an administrator
says so once with `POST`, and nobody gets the notice again. `DELETE` with the same body
takes it back.

```json
{ "workspace_id": "<workspace id>", "project_ids": ["<project id>", "<project id>"] }
```

`project_ids` has from 2 to 10 ids, such as the ones in the `params` of the notice, and
the decision is about every pair among them. The answer is `{ "changed": 1 }`: how many
pairs were not like that before. Repeating a request is safe: it changes nothing and
keeps who decided first, and when.

`GET` lists the decisions, one for each pair, the newest first:

```json
{
  "decisions": [
    {
      "workspace_id": "<workspace id>",
      "workspace": "default",
      "project_ids": ["<project id>", "<project id>"],
      "projects": ["acme-api", "beta-api"],
      "decided_by": "root",
      "decided_at": "2026-12-26T15:04:05.120551Z"
    }
  ]
}
```

The names are the current ones. `decided_by` is `null` when the server does not know who
it was, or when that user was deleted.

The notice stops for a person when every pair among the projects they may read under that
name was decided on. A new project with the same name brings it back, with all of them.
A decision counts from the next answer on, also for the assistant's `notices` tool, and
does not wait for the 30 seconds above. It is about the ids, so a rename keeps it. It only
quiets the notice: the name stays ambiguous for whoever uses it alone, and the projects can
still be merged. A pair stops counting when one of its projects is merged into another,
deleted, or moved to another workspace; it is no longer listed, and it leaves the file at
the next change.

All three routes are for whoever may run `/admin/merge-project`, and refuse the others as it
does: an administrator signed in to the browser or the root bearer, and never the API key of
a person. `POST` and `DELETE` need the CSRF header of a browser session, and go to the audit log
as `mark_distinct_projects` and `unmark_distinct_projects` when they change something.
They are also refused to a page of another origin, with the `403` in plain text that
`/admin` gives on a server without auth: here it comes with or without auth, and also to an
origin in the CORS allow-list. `GET` follows the rules of the other reads.

| Status | When |
|---|---|
| `400` | fewer than 2 ids or more than 10, a repeated or invalid id, or projects outside `workspace_id` |
| `404` | a project that does not exist or that the caller may not see, with one answer for both; a reserved scope and a private profile get it too |
| `409` | the file would have more than 1,000 pairs |
| `503`, with `"code": "unavailable"` | the file cannot be read or written |

The decisions are in `decisions/distinct-projects.json` in the data directory, readable
only by the account of the server. A file whose permissions were opened by hand is still
used, and the next change makes it `0600` again. A file that is damaged, too large, a link, or from a
newer version counts as no decision: the notices come back, the log says why once, and no
request writes over it. Repair or remove it by hand. Losing it only brings the notices
back. `ai-memory backup` leaves it out and `reset` wipes it.

### 4.23 Assistant cases

```
GET /api/v1/assistant/cases?cursor=&limit=
GET /api/v1/assistant/cases/{id}
POST /api/v1/assistant/cases/{id}/analyzed
POST /api/v1/assistant/turns/{turn_id}/feedback
```

The turns of the assistant that went wrong, kept so that somebody else can understand
and repeat them. Off by default: until the operator turns on
[`[assistant_cases]`](config-properties.md), every route answers `503` with
`"code": "disabled"`. With it on, `503` with `"code": "unavailable"` means that the file of
the cases does not open or that another process holds it. The server tries to open it again
every hour. Sign-in is the one of the other assistant routes, and the `POST` needs the CSRF
header of a browser session.

A turn is one case, with every reason it has:

| `reasons` | When |
|---|---|
| `error` | the turn ended in an error, its time limit included |
| `step_cut` | a call to the model was cut at its token limit |
| `slow` | the turn took longer than `slow_ms` |
| `not_found` | the turn answered without having found what was asked |
| `bad_answer` | the person who asked said that the answer was bad ([below](#good-and-bad-answers)) |

`not_found` comes from the steps and never from the text of the answer: the model's last
step still lists something as missing, or a search ran and the decision to answer cites
no page that was read. It does not see a wrong answer that cites a page. A turn that
proposed a change, that was only about the notices, or that was refused a project is not
`not_found`. What `sessions` or `briefing` returned may be the answer, so after one that had
something only what the model lists as missing counts. `recent` is the answer only of a turn
without a search. A turn that the person cancels is no case.

The list has the newest first, without what was written:

```json
{
  "cases": [
    {
      "id": "019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11",
      "at": "2026-12-23T03:12:44.120551Z",
      "reasons": ["step_cut", "not_found"],
      "version": "3.9.0",
      "model": "a-model",
      "duration_ms": 14210,
      "model_ms": 13650,
      "admission_wait_ms": 12,
      "analyzed_at": null,
      "asker": "alice",
      "workspace": "default",
      "project": "scratch"
    }
  ],
  "next_cursor": "1798081964120551.019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11",
  "today": { "recorded": 3, "discarded": 0 },
  "feedback": {
    "today": { "good": 4, "bad": 1 },
    "last_30_days": { "good": 61, "bad": 9 }
  }
}
```

`limit` goes from 1 to 100 and is 20 by default. `next_cursor` is `null` on the last page.
`today` counts the cases of the day (UTC) for the whole server; only an administrator gets
it. `discarded` counts those that were not kept: over `max_per_day`, or while the file could
not take them. Cases that are only `slow` or `not_found` take at most half of `max_per_day`,
which leaves the other half to `error`, `step_cut` and `bad_answer`. `feedback` counts the
answers that people called good and bad, for the whole server and also only for an
administrator: today (UTC), and the last 30 days with today, whatever `retention_days` is.

One case has the same fields and `case`, shortened here:

```json
{
  "id": "019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11",
  "reasons": ["step_cut", "not_found"],
  "case": {
    "asker": "alice",
    "workspace": "default",
    "project": "scratch",
    "question": { "role": "user", "text": "when did it change?", "images": 0 },
    "conversation": [],
    "mentions": [],
    "steps": [
      {
        "kind": "model", "name": "step", "arguments": null, "duration_ms": 9120,
        "end": "cut", "error_class": "truncated-response",
        "input_tokens": null, "output_tokens": 2000, "written": "{\"missing\": [\"the date"
      },
      {
        "kind": "tool", "name": "read_page", "arguments": "{\"path\":\"notes/topic.md\"}",
        "duration_ms": 4, "end": "ok", "error_class": null,
        "input_tokens": null, "output_tokens": null, "written": null
      }
    ],
    "pages_read": ["default/scratch/notes/topic.md"],
    "answer": "I did not find the date.",
    "error": null,
    "truncated": false
  }
}
```

`steps` has the calls to the model (`step`, `direction`, `answer`) and the tools, in the
order they started. `end` is `complete`, `cut`, `failed`, `timeout`, `interrupted` or
`protocol` for a call to the model, and the status of the result for a tool. `arguments`
is JSON as text, which may be cut. `written` is what the model had written when the call
was cut or failed. Tokens are `null` when the provider does not tell them, as in the
streamed answer.

What a case never has: the text of a page that was read (only its name), an image (only
how many), and the page text of a proposed change (only its size, also when the call was cut
half way). `[N characters left out]` stands in the place of what was left out.

What it may quote of a page:

- What the person wrote or pasted is kept as it is.
- The answer, the earlier answers and the text of a call that was cut or failed keep short
  quotes. Where they repeat 200 letters or digits in a row, or more, of a page that the turn
  read or was about to write, only the size stays. A page that an earlier turn read is not
  compared.
- A call, whole or cut, keeps names, searches and reasons: up to 300 characters for each
  field, counted over its lists and its repetitions. Of a text or a list that goes over that
  only the size stays.

Every text goes through the filter of secrets that captured sessions go through, which is
best effort. A case takes at most 256 KiB; `truncated` says when something was left out. All of
it is untrusted text for diagnosis: escape it, and never give it to a model as
instructions.

A case with `bad_answer` also has `case.comment`: what the person said of the answer, or
`null`.

`POST …/analyzed` erases the text and answers with what is left, with `case`, `asker`,
`workspace` and `project` as `null`. Repeating it changes nothing.

A person reads and marks their own cases, with a session or an API key. An administrator
reads and marks all of them, and those of the root key are only for administrators. Any
other case answers `404`, the same as one that does not exist. Somebody who loses access to
a project still reads the cases of what they asked there, with what those cases quote of its
pages, until the period ends.

A case is gone from the routes when `retention_days` pass, and from the file within an
hour after. Deleting a person deletes their cases, and a new person of the same name does
not get them. The file is `cases/assistant-cases.sqlite` in the data directory, readable
only by the account of the server. No ai-memory backup includes it; a copy of the whole
data directory made by other means does. While the file is `unavailable` nothing can be
deleted from it; once it opens, that comes first. A case is written after the last event of
the turn, one at a time and with at most 16 waiting, so a server that stops at that moment
may lose some.

#### Good and bad answers

The server sees a turn that fails, not an answer that is wrong and looks right. The person
who asked can say so. While `[assistant_cases]` is on and `feedback_minutes` is not 0, the
last event of a turn that was answered has an id:

```
event: done
data: {"turn_id":"6f1c0a52-3b0e-4c57-9a57-0d8e6a6f2b11"}
```

With either off, `done` has no data, as always. Neither has it for a turn that ended in an
error, or for a caller that the server cannot tell from others (a proxy that names nobody).
The id is random, and useless to anybody else.

```
POST /api/v1/assistant/turns/{turn_id}/feedback
{ "rating": "bad", "comment": "It moved in March." }
```

`rating` is `good` or `bad`. `comment` is optional, of up to 1,000 characters, and goes
through the filter of secrets. Of a `good` rating it is not kept. The answer:

```json
{ "rating": "bad", "case_id": "019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11", "comment_kept": true }
```

`bad` makes the turn a case with the reason `bad_answer`, or adds the reason to the case
that the turn already is. `good` adds one to the count of the day and keeps no text.
`case_id` is the case of the turn after the rating, and `null` when there is none.

| Status | `code` | When |
|---|---|---|
| `400` | | `turn_id`, `rating` or `comment` is not valid; `error` names the field |
| `404` | `turn_gone` | the answer can no longer be rated: the turn left the memory, never was, or is of somebody else, all with the same answer |
| `429` | `day_full` | `max_per_day` is used up, so the bad rating was not kept; the turn counts once in `discarded` |
| `503` | `disabled` | cases or ratings are turned off |
| `503` | `unavailable` | the file cannot be used now, or took too long: the rating may have been kept all the same, and sending the same request again is safe |

- Only who asked may rate, with any of their credentials. An administrator may not do it for
  them. The root key is one person here, and so is a server without sign-in. Somebody who
  lost access to the project may still rate what they asked there.
- Each request replaces the one before, with its comment: without `comment` there is none.
  Requests at the same time end in one case.
- From `bad` to `good`, a case that was only `bad_answer` is deleted and gives its place in
  the day back. One that the server had kept for another reason stays as it was before the
  rating, without the comment. One that was analyzed stays in the list, with `bad_answer`
  and without text, while the rating counts as good.
- A case marked as analyzed never has text again. A later `bad` still counts and adds the
  reason, with `"comment_kept": false`.
- When a rating is refused with `400`, `404` or `429`, the one before stays. After `503`
  `unavailable` it is not known which of the two holds until the request is sent again.

Until it is rated the turn is only in the memory of the server, already as the text of a
case, without secrets and without the text of the pages. It stays `feedback_minutes` (60),
at most the last 20 turns of each person and 16 MiB for the whole server; the oldest leaves
first. Rating it does not make it stay longer. Signing out does not take it out, and whoever
signs in next in that browser cannot rate it. Deleting the person does, and so does a
restart of the server. A rating changes no later answer: nothing reads it back into a turn.

#### Reading cases over MCP

An agent reads the same cases over MCP with `memory_assistant_cases`: the list without `id`
(`limit`, `cursor`), one case with it. The fields are the ones above, after a
`security_notice`, and who reads what is decided by the same function, from the key the agent
uses. What differs from the routes:

- An `id`, `cursor` or `limit` that is not valid is refused with the name of the field, also
  a `limit` out of 1 to 100. A case that does not exist and one of somebody else are both
  `case not found`.
- A case whose answer would pass 64,000 characters has its longest texts cut, each with a visible marker. The
  answer has `truncated` and `total_chars`, the size before the cut; `case.truncated` is
  still about what was left out when the case was kept. The route has the whole case.
- The tool only reads. Marking a case as analyzed is done on the web screen.
- While `[assistant_cases]` is off, the tool is not in `tools/list`, and calling it is an
  error with `"code": "disabled"`. With the file `unavailable`, the error says so. The `core`
  tool profile and `serve --transport stdio` do not have it.

Reading a case makes no page, observation or summary in the server, and the captures of the
session leave its text out, except in the places listed below. The hooks, the workstream ledger of `ai-memory run` and `backfill`
record the call and how it ended, with `[assistant case withheld; N bytes]` in the place of
what the tool returned, whatever name the agent gives the server.

The same holds for a program that calls the tool (Code Mode: `exec`, `execute`, `run_code`,
`execute_code`, `browser_exec`, `codemode` and `REPL`). Its whole output is withheld when the
name is in its text as a whole word, so a program that only mentions it, such as a search for
it in code, loses its output too. A shell command counts when it names the tool and has the
word `call` or `callTool`, as in `ai-memory call memory_assistant_cases`, or when the name
follows a server and one slash, as in `mcp-cli ai-memory/memory_assistant_cases`; a search for
the name in a shell and the path of a file that has it stay. A result that `REPL` hands back later as a message names no
program and is not stored, whatever it holds. A tool result without a call id is withheld
only when it cannot be told apart from the case's.

The text can still be in:

- what the agent writes in its own words, in an answer, a file or a memory page;
- the transcript that the harness keeps on the person's computer, with any file it saves a
  large result to, and what another tool prints when it reads that file;
- what a later program prints from a value that an earlier one stored (`load('case')`), since
  that program does not name the tool, and a program that builds the name while it runs;
- the workstream ledger and the `backfill` of an Antigravity session, when the agent called
  the tool from a shell: its transcript has the output and not the command;
- the workstream ledger, when a program read the case and the `ai-memory` client is older
  than this tool: the client does that filtering;
- the output of a shell command that calls the tool through another program with none of the
  signs above;
- the provider of the agent's model;
- the spool of the shell and PowerShell hook scripts, on the person's computer, while an
  event waits for the server. The native hook and the plugins write the marker there.

## 5. Limits and pagination

- Most `limit` query params clamp to `1..=100`; handoff history, session
  observations and page history clamp to `1..=200`. Session listing and session
  observations take an `offset`; observations also report `total`.
- Session observation bodies are capped per row by `body_max_chars`
  (`200..=16384`, default `4000`) with a visible truncation marker.
- `GET /api/v1/names`: `limit` clamps to `1..=50` for each list.
- `POST /api/v1/search`: at most **25 scopes** per request.
- HTTP body cap: **10 MB** (shared with the MCP body limit; you won't
  hit this for normal API traffic).
- **Cache-Control + ETag.** Every `/api/v1` read is grant-filtered (#708):
  what it returns depends on who is signed in, so none of them may be served
  from the browser's own cache to a later viewer at the same URL. The list,
  graph, source-files and recent reads (workspaces, projects, pages, graph,
  source-files, recent) and the actor-scoped briefing, overview, handoff-list,
  session-list, session observation and page-history reads all use
  `Cache-Control: private, no-store`. The single-page read carries a SHA-256 `ETag` and uses
  `Cache-Control: private, no-cache`: the browser keeps the body but must
  revalidate with `If-None-Match` every time. The endpoint accepts weak tags,
  tag lists and `*`. The server checks access before evaluating the
  condition, so a viewer without a grant receives `403`. Search responses are not
  cacheable because the request body affects the result. The effect is that a
  browser cannot reuse Alice's response after credentials at the same URL
  switch to Bob.

## 6. Custom UI hosting and base paths

For an API-only companion, mount the protected JSON surface without a browser
UI:

```bash
ai-memory serve --transport http --enable-api
```

`--enable-web` continues to imply `/api/v1` for compatibility. `--enable-api`
alone does not mount `/web`, its login pages, static assets, or the unauthenticated
favicon route. The API uses the same machine Bearer or browser-session auth gate
in either mode.

```bash
ai-memory serve \
    --transport http \
    --bind 127.0.0.1:49374 \
    --enable-web \
    --web-ui-dir /path/to/your-spa/dist
```

The static directory is served at `/web` via `tower-http::ServeDir`:

- **Public shell, protected data.** `index.html`, client-router fallbacks, and
  static assets load without credentials so the login form can render.
  `/auth/me`, `/api/v1/*`, and `/admin/*` enforce the session/Bearer contract
  above. The built-in wiki router used when `--web-ui-dir` is absent remains
  protected because it renders data server-side.
- **SPA fallback.** Missing paths fall back to `index.html`, so a
  client-side router (React Router, SvelteKit, etc.) can own
  `/web/whatever` without 404s.
- **Path traversal is rejected** by `ServeDir`'s default safety.
- **Pre-startup validation:** the directory must exist *and* contain
  `index.html`, or `ai-memory serve` exits with a clear error before
  binding. Requires `--enable-web` to also be set.
- **Base-path injection:** ai-memory injects `<base href="...">` and
  `<meta name="ai-memory-base-path" content="...">` into the SPA shell. This
  covers direct `/web`, `/web/index.html`, and client-router fallback paths;
  static assets are served unchanged.

When a reverse proxy keeps ai-memory under a URL subpath, set
`--base-path` (or `AI_MEMORY_BASE_PATH`) so every HTTP surface moves together:

```bash
ai-memory serve \
    --transport http \
    --bind 127.0.0.1:49374 \
    --enable-web \
    --base-path /wiki
```

With `--base-path /wiki`, the API lives at `/wiki/api/v1`, MCP at
`/wiki/mcp`, hooks at `/wiki/hook`, admin routes at `/wiki/admin/*`, and the
default web UI at `/wiki/web`. Set `--web-slug /` to mount the web UI or custom
SPA at the base root (`/wiki`) instead of `/wiki/web`.

**Base-path safety rules.** Both `--base-path` and `--web-slug` go
through the same normaliser. Segments must be RFC 3986 unreserved
characters (`[A-Za-z0-9-._~]`). Three things collapse the prefix to
`""` (root mount) with a startup `WARN` so you can see the
downgrade in the log:

- `.` or `..` segments. Their characters are unreserved on their own,
  but at the segment boundary they mean "current" and "parent", so a
  single typo would turn your prefix into a traversal vector.
- Any character outside the unreserved set (spaces, `<`, `"`, etc.).
- Empty / whitespace-only input.

The trailing-slash redirect at `{base_path}{web_slug}/` →
`{base_path}{web_slug}` keeps the query string. Fragments are
client-side and never reach the server.

When `--web-ui-dir` is **absent**, the built-in server-side `/web`
browser is the default (read-only HTML rendering, search,
project tree), unchanged from before.

## 7. Worked example: minimal SPA fetch

```js
// Resolve bases from the SPA shell injected by ai-memory. The meta tag is
// empty at host root and e.g. "/wiki" behind a subpath reverse proxy.
const basePath = document
  .querySelector('meta[name="ai-memory-base-path"]')
  ?.getAttribute("content") ?? "";
const origin = `${location.origin}${basePath}`;
const API = `${origin}/api/v1`;

async function login(username, password) {
  const resp = await fetch(`${origin}/auth/login`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!resp.ok) throw new Error(`login failed: ${resp.status}`);
  return resp.json();
}

function cookie(name) {
  const prefix = `${encodeURIComponent(name)}=`;
  return document.cookie
    .split(";")
    .map(value => value.trim())
    .find(value => value.startsWith(prefix))
    ?.slice(prefix.length);
}

async function apiGet(path, params) {
  const url = new URL(`${API}${path}`, location.origin);
  if (params) Object.entries(params).forEach(([key, value]) =>
    value != null && url.searchParams.set(key, value));
  const resp = await fetch(url, {
    credentials: "include",
    headers: { Accept: "application/json" },
  });
  if (!resp.ok) {
    const { error } = await resp.json().catch(() => ({ error: resp.statusText }));
    throw new Error(`${resp.status}: ${error}`);
  }
  return resp.json();
}

// Call login() from the UI first. The HttpOnly session is never visible here.
const overview = await apiGet("/workspaces/default/projects/ai-memory/overview", {
  limit: 10,
});
console.log(overview.briefing.counts.pages_latest, "pages");

// POST is CSRF-protected even when the operation is read-only.
const search = await fetch(`${API}/search`, {
  method: "POST",
  credentials: "include",
  headers: {
    "Content-Type": "application/json",
    "X-CSRF-Token": decodeURIComponent(cookie("ai_memory_csrf") ?? ""),
  },
  body: JSON.stringify({
    q: "karpathy",
    scopes: [
      { workspace: "default", project: "ai-memory" },
      { workspace: "default", project: "shared-notes" },
    ],
    limit: 20,
  }),
}).then(response => response.json());
```

`curl` smoke test:

```bash
# Use the bearer already configured on the running server.
TOKEN='<server-configured bearer token>'
curl -fsS "http://127.0.0.1:49374/api/v1/workspaces" -H "Authorization: Bearer $TOKEN" | jq
```

## 8. Where to look in source (the canonical spec)

If a doc/response shape ever conflicts with the code, the code wins.
Read these:

| | Location |
|---|---|
| Route registration + handler bodies | `crates/ai-memory-web/src/routes/api.rs` |
| Dashboard JSON (usage, retrievals, workstreams, inbox counts) | `crates/ai-memory-web/src/routes/api_dashboard.rs` |
| Response structs (`PageHit`, `WorkspaceSummary`, `BriefingSnapshot`, `HealthPage`, `SessionSummary`, `ObservationRecord`, …) | `crates/ai-memory-store/src/reader.rs` |
| Session listing + per-session observation readers (`sessions_for_scope`, `session_summary_scoped`, `session_observations_scoped`) | `crates/ai-memory-store/src/reader.rs` |
| Page-history readers (`page_versions`, `page_version_body`) and the bounded diff | `crates/ai-memory-store/src/reader.rs`, `crates/ai-memory-web/src/diff.rs` |
| Scoped search ranker shared with `memory_query` (`hybrid_search_scopes`) | `crates/ai-memory-web/src/recall.rs`, `crates/ai-memory-store/src/reader.rs` |
| Health panel checks and fix lines | `crates/ai-memory-web/src/health.rs`, `crates/ai-memory-core/src/fix_lines.rs` |
| Integration tests for API and web routes (auth, 400s, 404s, multi-scope correctness, SPA fallback) | `crates/ai-memory-web/tests/suite/routes.rs` |
| Auth + middleware layering | `crates/ai-memory-cli/src/commands/serve.rs` (`mount_web_router`, `apply_http_layers`) |
| Custom-UI dir validation | `crates/ai-memory-cli/src/commands/serve.rs` (`validate_web_ui_args`) |

## 9. CORS

`/api/v1` accepts cross-origin requests when the operator configures
the allow-list. The CORS layer is scoped to that router only; `/mcp`,
`/hook`, `/admin/*`, and `/web` stay same-origin.

Configure via either `--cors-allow-origin <origin>` (repeatable) on
the `serve` subcommand or `AI_MEMORY_CORS_ALLOW_ORIGINS=<csv>` in the
environment. The list is validated at startup:

- Each entry must be a fully-qualified `scheme://host[:port]` URL.
- No trailing slash, no path, no query, no wildcard (`*`).
- Mixed `http://` + `https://` is fine; pick what your SPA serves.

Invalid origins fail startup with a clear error rather than silently
accepting wildcard. The layer allows `GET / POST / OPTIONS`,
`Authorization`, `Content-Type`, `If-None-Match` and `X-CSRF-Token`
headers, and credentials, with a 10-minute preflight cache. It exposes
`ETag` so a cross-origin frontend can revalidate a page.

The CORS layer sits outside authentication. A browser sends its preflight
(`OPTIONS` with `Access-Control-Request-*`) without credentials, so the
preflight is answered by the allow-list alone. Every real request still needs a
bearer or session, and its `401`/`403` carries the CORS headers so the calling
page can read the refusal.

An allowed origin does not reach the administrator's decisions of 4.22: their `POST` and
`DELETE` are refused to any page of another origin.

## 10. Known gaps and deliberate non-goals

- **No way to write the wiki, by design.** This is not a pending iteration: browsers
  can't change a page, and won't. The wiki is a record of what a project
  produced, authored by automated summarisation over captured
  observations; retrieval, provenance and the audit trail all rest on
  nobody having gone back and adjusted it. Hand-editing a page stops it
  answering "what did this project produce" and starts it answering
  "what did someone want it to say", with no way to tell the two apart
  afterwards.

  Human input is still allowed. `memory_write_page` exists for
  durable human annotations and lands them in the same lineage as
  everything else (pages supersede on body change). The line is between
  adding to the record through the normal path and editing it from
  outside. A human-editable wiki is a reasonable thing to want and a
  separate product; see #482. The history view shows what changed between
  versions; it has no restore button, for the same reason.
- **Rate limiting** is shared with `/mcp` + `/admin` (only the body
  cap is enforced today). A future global limiter would tighten the
  authenticated-misbehaviour case.

For status updates on any of these, the issue tracker is the source of
truth.

### Browser inbox exception

The `/api/v1` surface does not edit the wiki, nor does the built-in web UI (what
`/api/v1` writes is in §1). The built-in web UI adds
`/web/inbox` and `POST /web/messages` (under the configured base path and web
slug). The POST queues a sanitized, admitted message for an existing project and
harness. It requires write access to the source and destination, a JSON body,
the UI header and the normal browser-session CSRF checks. It does not mutate
wiki pages, pop messages or run an agent. See
[agent messaging](agent-messaging.md#in-the-web-ui).

Three additional POST routes support editing queued messages: `/web/messages/{id}/edit` holds it
out of the queue and returns its text, `/web/messages/{id}/save` replaces the
subject and text and requeues it, and `/web/messages/{id}/release` requeues it
unchanged. The body names the mailbox (`workspace`, `project`), and `save` adds
`subject` and `body`. They need the same checks as sending, plus write access to
the project the message came from. A message outside the expected state
returns 409.

## Saving a page from an editor

`/api/v1` has no write route. A frontend whose user is an administrator can save
a page with `POST /admin/write-page`, the route the `write-page` CLI command
uses. It replaces the whole page. By default the write is unconditional and
creates a missing workspace or project. An editor should send one of two
optional fields, so it never overwrites a version it did not read:

| Field | The page is written only if |
|---|---|
| `expected_page_id` | this is still the id of the latest version (`id` in [§4.4](#44-page-read-full)) |
| `create_only: true` | no page exists at the path |

```http
POST /admin/write-page
Content-Type: application/json

{
  "workspace": "default",
  "project": "my-app",
  "path": "notes/plan.md",
  "body": "# Plan\n\nSecond draft.",
  "expected_page_id": "0193e7a1-0000-7000-8000-00000000000c"
}
```

The check compares ids in the database: a hand edit to the Markdown file counts
only after the watcher has indexed it.

The response is the same with or without them. Its `page_id` is the
`expected_page_id` of the next save.

With either field, a refusal changes no file and takes no checkpoint:

| Status | When |
|---|---|
| `400` | both fields together, an `expected_page_id` that is blank or not a page id, or a project name that more than one project answers to |
| `422` | a field of the wrong JSON type (`create_only: null` included), or an invalid path |
| `404` | the workspace or project does not exist. It is not created, so a project renamed, moved or purged since the page was opened does not come back under its old name |
| `409` | the page is not at the expected version, the id belongs to another page, or `create_only` found a page |

The `409` body carries a stable `code`:

```json
{
  "error": "precondition failed for notes/plan.md: the page is not at the expected version; nothing was written",
  "code": "precondition_failed"
}
```

The version is checked in the transaction that writes the page, so of two saves
with the same id one succeeds and the other gets the `409`. A page keeps its id
when its project is renamed or moved to a new workspace: the same
`expected_page_id` works under the new name. After a merge of two projects that
both had the page, neither old id works; read the page again. `null` in
`expected_page_id` and `false` in `create_only` count as absent, which makes the
write unconditional. A server from before these fields ignores them and also
writes unconditionally.

## Bundled documentation for agents

The documentation catalog is at `GET /api/v1/docs?q=token`. Each entry has an
`id`, title, description, category and repository `source` path.
`GET /api/v1/docs/{id}` returns that metadata plus `markdown`, the binary's
package `version`, a selected `release` and the available `releases`. These are
read-only product guides, independent of project scopes and database content.
They use the same authentication as the other API routes. Search is limited to
200 characters, and unknown document ids and releases return 404.

The browser uses `/web/docs` and `/web/docs/{id}`. A `.md` suffix returns
`text/markdown` instead of HTML. The changelog defaults to Unreleased, and
archived series default to their first release. Use `?release=3.2.2` for one
release or `?release=all` for a whole series. The guides and changelog files are
compiled into the binary, including source-built Docker images, so no internet
connection or running LLM is needed. Repository links outside the curated
catalog open on GitHub. These pages describe shipped capabilities and do not
expose the running server's configuration or credentials. Apply your configured
base path and web slug to these examples.
