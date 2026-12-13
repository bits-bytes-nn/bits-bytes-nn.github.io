# im-not-ai lexicon (vendored)

`lexicon.json` is the word and phrase lexicon of
[epoko77-ai/im-not-ai](https://github.com/epoko77-ai/im-not-ai)
(`skills/humanize-korean/references/lexicon.json`), MIT license (see `LICENSE`),
at commit `06e8c3d63007343b04bc2640420b551dce3d27c0` (lexicon v1.5, 2026-12-09).

Each entry is an expression that Korean readers judged unnatural in model-written
Korean, with a detection regex, exclusions, and per-genre guidance on when to
change it, when to keep it and how. `../../scripts/precheck.rb` reads it and uses
the `논문` genre's guidance for paper posts and the `보고서` (report) genre's
for the rest.

To update, fetch the file at a newer commit, record the commit here, and rerun
`ruby ../../scripts/test_precheck.rb`:

    gh api "repos/epoko77-ai/im-not-ai/contents/skills/humanize-korean/references/lexicon.json?ref=<sha>" \
      -H 'Accept: application/vnd.github.raw' > lexicon.json
