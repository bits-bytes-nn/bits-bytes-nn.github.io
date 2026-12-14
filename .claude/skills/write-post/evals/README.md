# Evaluating changes to this skill

A change to the skill (a rule, a check, the workflow) is judged by the posts it
produces, the way scholar-lens judges a change to its generator
(`eval/JUDGE.md` in a scholar-lens checkout, section 0; the checkout is
optional, at `$SCHOLAR_LENS` or `../scholar-lens` beside this repository).

1. **Items.** Pick two or three topics the blog would publish, with their
   sources fixed in advance, and keep them in `items.yml` (topic, post type,
   source URLs). Use the same items for every comparison.
2. **Generation.** Write each item twice with the old skill (`git archive <ref>
   .claude/skills/write-post | tar -x -C <scratch>`; before this skill was
   tracked, the baseline is the copy that was in use) and twice with the new one, in fresh
   sessions, from the same saved sources. Two runs per version show how much
   a post varies from run to run, so a difference can be told from noise.
3. **Blinding.** Copy each pair to `X.md` and `Y.md` in a random order and
   record the order in `blind-mapping.json`, which the judges do not see.
4. **Judging.** Three independent judge sessions per pair, on a model other
   than the writer. Each scores both posts with `references/evaluation.md`
   step 4, runs step 1 (`scripts/precheck.rb`) on both, and states a preference.
5. **Decision.** The new version wins an item when at least two of the three
   judges prefer it. It is adopted when it wins more items than it loses and no
   item gets worse on criterion F (no hallucination) or on `human-fixes.yml`.

Generation and judging cost model calls; ask the owner before a run. Record
each run's items, the skill commits compared, the judge model, the cost and
the result in `results.md`.
