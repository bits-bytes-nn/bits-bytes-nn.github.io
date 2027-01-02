# Hand-Written Post Rubric (`write-post-1.0`)

Standalone rubric for hand-written **Insights** and **Tech Guides** in this blog.
Common criteria `A–F` intentionally preserve the letter scheme of
`scholar-lens/eval/ARTIFACT_RUBRIC.md` for cross-repo comparability while
replacing paper-only requirements (such as verbatim source-table copying) with
criteria fitted to hand-written engineering essays and technical guides.

- **Version:** `write-post-1.0`
- **Scale:** `0` to `10` (integers or `0.5` steps). Length is never rewarded;
  padding and filler lower `A` and `B`.

| Score | Anchor |
|-------|--------|
| `10` | Publication-grade reference quality; no substantive defect |
| `9` | Strong, crisp, deeply grounded; at most 1–2 tiny polish items |
| `8` | Solid and publishable; minor clarity, pacing, or phrasing rough edges only |
| `7` | Noticeable defect (translationese habit, shallow unpacking, weak flow, or cramped paragraph) — **fails gate** |
| `<= 6` | Structural flaw, ungrounded claim, or unreadable section — **major issue** |

## Gate target (computed deterministically by `scripts/validate_judge.rb`)

A round passes (`pass: true`) **if and only if all 7 conditions hold**:

1. Mean score across all active criteria `>= 8.5`
2. Every active criterion `>= 8.0`
3. Criterion `F` (No hallucination & source grounding) `>= 9.0`
4. `major_issues` is empty (`0` major issues)
5. `checklist.repeated` is empty (across all applicable `evals/human-fixes.yml` `enforcement: judge` items)
6. Zero unresolved Step 2 fact-check verdicts (`WRONG`, `NOT_FOUND`, `SCOPE`)
7. Zero Step 1 `precheck.rb` hard failures (emoji, body H1, URL parity, `<ol>` continuity, Excalidraw JSON hygiene, KO/EN twin parity)

### Major vs Minor Issue Definition

- **Major issue (blocks publication):** any factual error or unsupported scope
  expansion (`WRONG`/`NOT_FOUND`/`SCOPE`), any repeated `human-fixes.yml`
  regression, any criterion `< 8.0` (or `F < 9.0`), a broken narrative dependency
  (using syntax/models/tables before teaching them), a summary table that
  replaces needed prose explanation, a dense patchwork paragraph that cannot be
  understood on first read, or a visually defective diagram (clipping, overlap,
  broken font).
- **Minor issue (non-blocking if all criteria `>= 8.0`):** isolated phrasing
  polish, mild word-choice improvement, or optional extra context where the
  existing explanation is already accurate and clear.

---

## Common Criteria (`A–F`)

### A. Structure & Shape
- Follows `docs/writing.md` "Shape": reader-question-driven H2 outline, concise
  `## TL;DR` (<= 5 bullets) with no redundant intro/abstract after it, claim-based
  H2 headings (noun phrases, not `~다` sentences), one-line point opening each
  major section.
- Facts are stated once fully and back-referenced by content (never brittle
  section numbers). Length matches conceptual difficulty without padding.
- Note: Jekyll markup, front matter, math syntax, and broken links are verified
  deterministically by `script/lint-posts.rb` and `precheck.rb` — do not duplicate
  them here.

### B. Natural Korean & Prose Discipline
- Natural `입니다체` that a Korean engineer would write for colleagues, matching
  `docs/writing.md` "Natural Korean" and `references/style.md`.
- Every unnatural sentence is quoted with its line number and a concrete rewrite
  in `unnatural_sentences`.
- **Caps:**
  - Any repeated AI tell (chains of `X가 아니라 Y`, abstract-subject + catch-all
    verb, coined metaphor, noun-frame clutter) -> cap at `7.5`.
  - Misleading literal academic calques left unexplained (`폐포`, `재화`,
    `절제 비교`) or parenthetical stuffing (3+ glosses/caveats crammed into
    single sentences, nested parentheses, 400–500+ char patchwork walls) -> cap
    at `7.0`.

### C. Cohesion & Teach-Before-Use Progression
- Sections and paragraphs connect smoothly with unambiguous antecedents
  (no dangling `"그"`, `"이"`, or references orphaned by prior cuts).
- Strict **teach-before-use order**: unfamiliar standards, notation, query or
  policy syntax, and graph/protocol models are explained *before* code snippets
  or benchmark tables rely on them.
- In a multi-part series, titles, internal links, chapter pointers, and shared
  running-example IDs/counts stay synchronized across parts.

### D. Clarity & Practical Context
- Written for a capable software/backend engineer who knows transformers and
  production systems, not a domain specialist.
- Explains every non-obvious standard/org, metric, math symbol, and syntax with
  a crisp first-use explanation or reading legend.
- Explains *why* simpler familiar baselines fall short before introducing a
  heavier mechanism, and addresses real operational tradeoffs (latency, cost,
  schema evolution, permissions, failure modes).

### E. Tables, Figures & Visual QA
- Synthesized multi-source comparison tables are encouraged (unlike verbatim
  paper-summary tables), provided every cell is source-grounded with explicit
  units/scope and the table summarizes prose rather than replacing it.
- Diagrams are used only where visual structure clarifies a mechanism or
  cross-product comparison, with proper source/license credit lines on external
  figures and visual QA confirmation (no clipping, border collision, arrow
  overlap, or font fallback) on rendered PNGs.

### F. No Hallucination & Source Grounding (Gate `>= 9.0`)
- Every number, API name, limit, default, pricing detail, and benchmark carries
  its exact model/variant/setting/scope and matches Step 2 verified primary
  sources (`ledger.md` + `sources/`).
- No invented formulas, code behaviors, or measurements; writer's own synthetic
  examples and field observations are clearly labelled as such.
- Announced/preview features are distinguished from shipped GA capabilities;
  volatile product facts carry explicit check dates; open-source projects are
  cited by release version rather than raw commit hashes.
- **Deductions:** `-2.0` per unverified/contradicted factual claim or overstated
  spec guarantee; any unresolved Step 2 `WRONG`/`NOT_FOUND`/`SCOPE` caps `F`
  at `<= 7.0`.

---

## Type-Specific Criteria

### Insights (`I1`, `I2`)

#### I1. Thesis & Closing Judgment
- A single falsifiable thesis appears in `## TL;DR`, every major section advances
  or stress-tests that thesis, and the post closes with the writer's concrete
  engineering judgment (what works in practice, what benchmarks hide, and when
  to choose or skip the approach — never a generic summary of sources).

#### I2. Technical Depth & Pedagogical Unpacking
- Guards against **over-compression**: every non-trivial architectural family,
  logical profile, protocol tier, or comparison-table axis is unpacked in prose
  covering *why it exists*, *how it executes*, and *what happens on a concrete
  running example*.
- Editing or tightening never guts per-approach mechanics, formulas, or
  experimental context just to shrink word count. **Cap at `7.0`** if a key
  comparison table drops unexplained categories into terse cells without prose
  walkthroughs.

### Tech Guides (`T1`, `T2`, `T3`)

#### T1. Runnable & Version-Verified Practice
- Code, CLI commands, and configuration snippets are complete enough to follow,
  pinned to stated release versions, and verified (syntax-checked or executed
  where feasible, with verification scope stated honestly).

#### T2. Internals & Design Tradeoffs
- Explains *how* the system works under the hood (control/data plane, failure
  modes, scaling boundaries) rather than parroting vendor marketing docs.

#### T3. Production Integration & Operations
- Covers real-world deployment concerns: auth/IAM boundaries, observability,
  quotas/limits, cost drivers, upgrades/migrations, and safe rollback/fallback.
