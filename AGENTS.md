# AGENTS.md

Instructions for coding agents working in this repository; `CLAUDE.md` imports
this file.

Jekyll-based tech blog. Use the `/write-post` skill for the writing workflow.

## Content

Primary language is Korean. The English translation, if any, lives at `<slug>-en.md`.

## Files

- Post: `_posts/YYYY-MM-DD-slug.md`
- Post images and diagrams: flat in `assets/images/`, referenced by absolute path
  (`/assets/images/<name>.png`). Some older posts use `assets/<slug>/`; new posts don't.
  A paper's arXiv figure is stored there as `<slug>-<n>.<ext>`, never hotlinked (the lint checks).
- Cover images: the one `_data/post_conventions.yml` assigns — the type's when it
  has one (`insights.jpg` for Insights), else the topic's (e.g. `language-models.jpg`).

## Frontmatter

```yaml
---
layout: post
title: "<Post Title>"
subtitle: "<one-line pitch>"                    # required on paper posts; renders under the title
date: YYYY-MM-DD HH:MM:SS
modified: YYYY-MM-DD                            # optional: the day a published post was last corrected
paper_author: "<Org>"                           # the paper's org, not people; omit for non-paper posts
paper_doi: "10.48550/arXiv.<id>"                # optional, paper posts only; the venue DOI when not on arXiv
seo_title: "<shorter title>"                    # required when title + its title_suffix (" 논문 리뷰") > 70 chars; for <title>
description: >-                                 # optional; see below
  <search snippet, ~150 chars>
categories: ["<Category>", "<Subcategory>"]
tags: ["<Tag-1>", "<Tag-2>", ...]
cover: /assets/images/<topic>.(jpg|png)
use_math: true                                  # only when the post has equations (MathJax)
lang: ko                                        # with translation_id (ko | en)
translation_id: <shared-slug>                   # on both posts of a translation pair (-en)
---
```

- `categories[0]`: one of `Paper Summaries`, `Paper Reviews`, `Paper Surveys`, `Tech Guides`, `Insights`.
- `categories[1]`: subcategory fitting the post, from `topics` in `_data/post_conventions.yml` (with its cover image) — add one there when none fits; `script/lint-posts.rb` rejects any other value. The two levels together drive the output path.
- `tags`: free-form, hyphen-separated (e.g. `Grouped-Query-Attention`). Two
  layers: the post's specific contributions, plus a controlled topic tag from
  `tags.controlled` in `_data/post_conventions.yml` **when one fits** (the one
  copy of the list; retired names are under `tags.aliases`). Specific-only tags
  leave `_plugins/related_posts.rb` with no shared tag, so the post ships with no
  "Related reading" block; that beats a topic tag the post is not about. Reuse
  an existing tag before coining one.
- `cover`: as under Files above; the lint rejects any other image. Its credit
  goes in `_data/covers.yml` (shown under the hero; `script/validate-site.sh`
  checks). A topic added without an image in the spec takes any existing file.
- `date:`: the paper's publication date for paper posts, else the posting date. The
  file-name date is always the posting date; `_plugins/posted_date.rb` makes it
  `posted_at`, which orders every listing and is the "Published" date (a paper
  post also shows `date:` as "Paper").
- No `author:` key: it would read as this post's author; the paper's org goes in `paper_author`.
- `subtitle`: a line distinct from the title; on a paper post, the English title
  in Korean (`Gemma 3 기술 보고서`), and the lint requires it. Do **not** put it in the body as
  an H1 — the layout renders the title already, so a leading `# ...` yields two
  `<h1>`s and leaks into the search snippet.
- `description`: the search/social/RSS snippet. Omit it and
  `_plugins/post_description.rb` derives one from the first prose paragraph;
  write it by hand when that paragraph is a pull quote or a disclosure note.
  Must be unique site-wide — `script/validate-site.sh` fails the build otherwise.

## Math

Write all math as `$$...$$`, inline and display; never single `$` or `\\(...\\)`.
Display `$$` lines need a blank line before and after, in lists too. Inside `$$`,
write `_` unescaped and `\lvert ... \rvert` for a bar. `script/lint-posts.rb`
checks all of these (the bar only in tables, where `\|` breaks too: write `\lVert`) and that a post with `$$` sets
`use_math: true`; the reasons are in docs/writing.md, "Math".

## Build gates

Run every gate in `docs/operations.md`, "Checks before pushing": the one list,
in CI's order (tests, node tests, lint, build, htmlproofer, validate-site,
shellcheck and actionlint, gitleaks).

A local build shows no citation counts unless `bundle exec ruby
script/fetch-citations.rb` ran first (CI runs it); the browser fetches them.

`test/` unit-tests `_plugins/`, the scripts and `_config.yml`. Anything changed in
`_plugins/` affects every page, so add a case before changing behaviour.

Run htmlproofer through `script/htmlproofer.sh <site>` with CI's flags; it
handles a base path itself (a project site is checked as Pages serves it). Every
link must be https: htmlproofer rejects `http://` even with external checks off.

Build to a separate destination. A `jekyll serve` left running watches the tree
and rewrites `_site/` behind you — with `site.url` forced to `localhost:4000` and
the `_config.yml` it started with — which makes checks report phantom failures.

Output: `<destination>/<category>/<subcategory>/YYYY/MM/DD/<slug>.html`

## scholar-lens

scholar-lens generates paper reviews, summaries, surveys and tech guides here and keeps a copy of
`_data/post_conventions.yml`; its drift check fails when the two differ.

- Changing `post_conventions.yml`: list the changed keys in the PR description.
- New `script/lint-posts.rb` rule: put the rule and its pass/fail examples in the
  PR description. A rule that is data (word lists, macros) goes in the spec.
- MathJax macro added or removed in `head.html`: update `math.defined_macros`.
- A merged post's URL goes in `script/published-urls.txt` (`bundle exec ruby
  script/check-plugin-output.rb <site_dir> --record`); `validate-site.sh` fails
  when a listed URL is no longer built.
- Never rename a post's file (slug) or its images (`<slug>-<n>.png`): scholar-lens
  finds the post by slug to update it, and the URL changes.
- A hand fix to a generated post: list the post and items in the PR description,
  with the source value for factual or math errors ("paper 272/122/199, post
  27/21/22"). Regenerating the paper overwrites the fix.
