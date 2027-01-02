# Evaluating changes to this skill

Changes to `write-post` (workflow, prose/diagram rules, `rubric.md`, `precheck.rb`,
`validate_judge.rb`, or `human-fixes.yml`) are verified across three tiers from
zero-cost deterministic checks up to controlled live A/B runs.

## Tier 0 — Deterministic CI & Fixture Suite (Free, < 2s)

Runs automatically in CI via `bundle exec ruby test/run_all.rb` (and locally via
the individual test files):

- `scripts/test_precheck.rb`: parser edge cases, lexicon regex validation,
  antithesis chains, Korean sentence/metric accuracy, hard structural gates
  (emoji, H1, URL parity, `<ol>` continuity, Excalidraw JSON, KO↔EN twin parity),
  and CLI execution.
- `scripts/test_eval_assets.rb`: validates `evals/human-fixes.yml` schema and
  commit provenance (shallow-clone safe in CI), `scripts/prose-patterns.yml`
  regex compilation, `references/rubric.md` criterion alignment, `scripts/validate_judge.rb`
  pass/fail overrides, and seeded golden/defect fixtures in `evals/fixtures/`.

Any change to `precheck.rb`, `prose-patterns.yml`, `validate_judge.rb`, or
`human-fixes.yml` must also be replayed against the real `_posts/*.md` corpus to
confirm zero unexpected false-positive hard failures before merging.

## Tier 1 — Rubric & Judge Calibration (Low cost, on rubric/prompt edits)

Run whenever `references/rubric.md`, `references/evaluation.md`, or
`evals/human-fixes.yml` changes meaningfully:

1. Run Step 1 (`precheck.rb --json`) and a fresh Step 4 judge session on a clean
   short fixture and a defect-injected fixture (e.g., seeded with
   `table-as-explanation-overcompression`, `dated-product-facts`, and
   `parenthetical-stuffing-and-patchwork`) inside a scratch directory
   (`mktemp -d "$HOME/.cache/write-post-eval.XXXX"`).
2. Pass the judge JSON through `scripts/validate_judge.rb`.
3. Confirm the defect fixture fails deterministically (`computed_pass: false`,
   catching seeded `human-fixes` IDs) and the clean fixture passes (`computed_pass: true`).
4. Trash the scratch directory when finished.

## Tier 2 — Controlled Live E2E Skill A/B Benchmark (On demand, owner approval required)

Run before adopting major workflow or prompting rewrites. Generation and judging
cost model calls, so ask the owner before starting. Create `items.yml` and
`results.md` inside `evals/` on the first Tier 2 run.

1. **Fixed items (`evals/items.yml`):** Pick 2–3 representative topics (e.g., 1
   Insights, 1 Tech Guide) with frozen source snapshots or pinned primary URLs:
   ```yaml
   items:
     - id: example-insight
       post_type: Insights
       topic: "..."
       sources:
         - https://...
   ```
2. **Generation:** In a scratch directory under `$HOME/.cache/`, extract the
   baseline skill (`git archive <base-ref> .claude/skills/write-post | tar -x -C <scratch>`)
   and generate 1 draft per version per item from identical saved sources for
   screening (generate a 2nd matched replicate `old-2 vs new-2` on any item with
   a split vote or for high-stakes default changes). Run Tier 0 `lint-posts.rb`
   and `precheck.rb --json` on every draft first.
3. **Blinding:** Copy each matched pair (`old-k`, `new-k`) to `X.md` and `Y.md`
   in random order and record the mapping in `blind-mapping.json` (hidden from
   judges).
4. **Judging:** Run 3 independent judge sessions per pair on a model different
   from the writer (when supported). Each judge scores both drafts using
   `references/rubric.md` + `references/evaluation.md` Step 4, validates both
   with `validate_judge.rb`, and records a preference (`X` or `Y`).
5. **Decision & Veto Aggregation:**
   - **Item win:** `>= 2/3` judges prefer the new version.
   - **Criterion `F` veto:** `>= 2/3` judges score the new version lower on `F`,
     or the new version leaves unresolved Step 2 `WRONG`/`NOT_FOUND`/`SCOPE` errors.
   - **`human-fixes.yml` veto:** the new version has strictly more
     majority-agreed (`>= 2/3` judges) `checklist.repeated` IDs than the baseline.
   - Adopt only when the new version wins more items than it loses and triggers
     no veto.
6. **Record (`evals/results.md`):** Append the date, skill commits compared,
   items, writer/judge models, Tier 0 gate diffs, unblinded votes, cost, and
   adopt/reject decision.
