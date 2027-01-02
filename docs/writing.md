# Writing a post

How a post gets here, what its front matter means, and the rules the lint holds
it to. The checks themselves are in [operations.md](operations.md); how the site
turns a post into pages is in [architecture.md](architecture.md).

- [Where posts come from](#where-posts-come-from)
- [Front matter](#front-matter)
- [Dates](#dates)
- [The search snippet: description](#the-search-snippet-description)
- [Categories, URLs and covers](#categories-urls-and-covers)
- [Tags](#tags)
- [Translations](#translations)
- [Math](#math)
- [Images and diagrams](#images-and-diagrams)
- [Prose](#prose)
- [What the lint catches](#what-the-lint-catches)

## Where posts come from

*This site's workflow. A fork writes its posts any way it likes; scholar-lens
and the skill are optional (see [setup.md](setup.md#optional-features)).*

- **Generated posts**: [scholar-lens](https://github.com/bits-bytes-nn/scholar-lens)
  writes paper reviews, paper summaries, paper surveys and tech guides and opens
  them as pull requests. The PR runs the same gates as any other change; check
  the rendered post in a local build before merging.
- **Hand-written posts** (Insights, and any other post) are written directly or
  with the `/write-post` skill (`.claude/skills/write-post/`), which runs
  research → outline → draft → checks → proofread and holds the post to
  [Prose](#prose) below.

Two rules exist because scholar-lens finds a generated post by its slug to
update it:

- **Never rename a post's file or its images** (`<slug>-<n>.png`). The URL is
  built from the file name, slugified (runs of hyphens collapse:
  `deepseek-r1--incentivizing…` is served at `deepseek-r1-incentivizing….html`).
- **A hand fix to a generated post** is overwritten when the paper is
  regenerated. List the post and each fix in the PR description, with the
  source value for factual or math errors ("paper 272/122/199, post 27/21/22"),
  so the generator can be corrected.

After a post merges, record its URL (see
[operations.md](operations.md#published-urls)).

## Front matter

A post is `_posts/YYYY-MM-DD-slug.md`, Korean by default. A **paper post** is a
Paper Reviews or Paper Summaries post (the types with `paper: true` in the
conventions): it reviews one paper, so it has `paper_author` and a required
`subtitle`. Paper Surveys walk through several papers and are not paper posts.
Every post starts with:

```yaml
---
layout: post
title: "<Post Title>"
subtitle: "<one-line pitch>"       # paper posts: required, not the title; else optional
date: YYYY-MM-DD HH:MM:SS          # paper posts: the paper's date; else the posting date
modified: YYYY-MM-DD               # optional: the day it was last corrected after going up
paper_author: "<Org>"              # the paper's org, not people; paper posts only
paper_doi: "10.48550/arXiv.<id>"   # optional, paper posts only: the citation count in the meta panel (docs/architecture.md)
seo_title: "<shorter title>"       # required when the title plus its title_suffix is over 70 (seo_title_max_length)
description: >-                    # optional, plain text; see below
  <search snippet, ~150 chars>
categories: ["<Type>", "<Topic>"]
tags: ["<Tag-1>", "<Tag-2>"]
cover: /assets/images/<topic>.(jpg|png)   # the type's or topic's image; see below
use_math: true                     # only if the post has equations (loads MathJax)
lang: ko                           # required with translation_id (ko | en)
translation_id: <shared-slug>      # on both posts of a ko/en pair
---
```

- **`subtitle`** renders under the title. On a paper post it is the paper's
  title in Korean (`Gemma 3 기술 보고서`), and must differ from `title`.
- **No H1 in the body.** The layout renders the title; a leading `# Title`
  makes two `<h1>`s and leaks into the search snippet.
- **No `author:`.** It would read as this post's author, which is always the
  site's. The paper's organisation goes in `paper_author` and shows as
  "Paper by …".
- **`<title>`.** A paper post's `<title>` is its title (or `seo_title`) plus
  its type's `title_suffix` ("논문 리뷰" / "논문 요약", in the conventions), the
  words a Korean reader searches with. English twins and social cards keep the
  plain title. When the title with the suffix is over `seo_title_max_length`
  (70 characters) it needs a shorter `seo_title`, which the lint holds to the
  same limit, suffix included: search results cut a longer one, suffix first.
  It must also reach `seo_title_min_length` (12): "GEPA" alone
  says nothing in a results list, "GEPA: Reflective Prompt Evolution" does.
  Cut it before the subtitle or reword it; a title cut off mid-phrase ("… for
  Multi-Stage Language") reads as broken.
- **`cover`** is not free: see [covers](#categories-urls-and-covers).

## Dates

The file name's date is the day the post went up. `date:` is that day too,
except on paper posts, where it is the paper's publication date.

`date:` builds the URL, so it never changes once published. Everything else
goes by the posting day: `_plugins/posted_date.rb` sets `posted_at` (the
file-name day when it is later than `date:`, else `date:`), which orders the
home page, section pages, `/tags/`, `/categories/`, search results,
previous/next links and the feed, and is the "Published" date on the page, in
the feed and in the structured data. A paper post also shows its `date:` as
"Paper".

**`modified:`** is the day a published post was last corrected or regenerated
(a fixed link, a rewritten section, a new `seo_title`; not a typo), a day after
the one it went up. It moves the post's
`<lastmod>` in the sitemap, `dateModified` in the structured data and the
feed's `<updated>`, which is what tells search engines to recrawl it; it does
not move the post in any listing. Set it in the PR that makes the change, to
that day; the lint holds it to a date between the posting day and tomorrow (a time
zone's slack), and
one on the posting day itself changes nothing.
scholar-lens sets it when it replaces a published post.

Posts that went up on one day keep `date:` order among themselves. A paper
post's `posted_at` is midnight UTC of its file-name day, so on a shared day it
sorts below a guide or Insights post that has a time.

## The search snippet: description

`description:` is what Google shows under the link, what social cards quote,
and the feed's `<summary>`. Omit it and `_plugins/post_description.rb` derives
one from the first prose paragraph, which is usually fine. Write it by hand
when that paragraph is a pull quote or a disclosure note (most Insights posts).

It must be unique across the site and longer than the page title;
`script/validate-site.sh` fails otherwise. It ships as plain text, so the lint rejects `$$`, `*emphasis*`,
backticks, links and tags in it.

## Categories, URLs and covers

Categories are two levels:

- **`categories[0]`, the type:** `Paper Reviews`, `Paper Summaries`,
  `Paper Surveys`, `Tech Guides` or `Insights`. It picks the nav tab. The Paper
  Reviews page groups its posts by topic; the others list them flat. Each shows
  an empty-state line while it has none.
- **`categories[1]`, the topic:** one of `topics` in
  [`_data/post_conventions.yml`](../_data/post_conventions.yml). The lint
  rejects anything else.

Jekyll slugifies both and adds the date to build the path:

```
categories: ["Paper Reviews", "Language-Models"] + date: 2025-01-23
        ↓
/paper-reviews/language-models/2025/01/23/<slug>.html
```

So **changing a published post's categories or date changes its URL** and
breaks inbound links and search results. If it cannot be avoided, add the old
URL to the post's front matter, `redirect_from: [/old/path/slug.html]`;
`validate-site.sh` fails while a published URL is not built, and names it.

**Link to another post** by its root-relative URL, copied from the built site
(`[DeepSeek-V3](/paper-reviews/language-models/2024/12/27/deepseek-v3-technical-report.html)`).
Posts use no Liquid (the lint rejects a tag outside `{% raw %}`), so
`{% post_url %}` is rejected too.

**Covers.** The cover is fixed by the conventions: the type's image when it has
one (`insights.jpg` for Insights), else the topic's. To add a topic:

1. Add it under `topics` in `_data/post_conventions.yml` with its image path
   (list the change in the PR; scholar-lens keeps a copy of this file).
2. Put the image in `assets/images/`, exactly 1920px wide, and run
   `script/cover-variants.sh assets/images/<name>.jpg` (macOS: it uses `sips`
   and `jpegtran`, plus `cwebp`) for the 960 and 1280px JPEG copies and the WebP
   versions smaller screens and most browsers get. A test
   fails without them or when the original is not 1920px wide.
3. Credit it in `_data/covers.yml` (title, credit, url, and `license` with
   `license_url` when it has one). The page prints the credit under the hero;
   the unit tests and `validate-site.sh` fail without it.

## Tags

Tags are free-form and hyphenated, and come in two layers:

- **Specific tags** name the post's own contribution
  (`Fine-Grained-Expert-Segmentation`). Precise, but they connect nothing.
- **A controlled topic tag** from `tags.controlled` in
  `_data/post_conventions.yml`, when one fits. "Related reading" needs a shared
  tag, so a post with only specific tags ships without it; that is better than
  a topic tag the post is not about, which suggests unrelated posts.

Add the topic tag that fits; don't swap it for the specific ones. Reuse an existing tag
before coining one: three names for one idea leave every post with a tag no
other post shares. When two tags turn out to be one, keep one and move the
other to `tags.aliases`; the lint then rejects the retired name. One tag has one
spelling across posts: the lint names a post that writes it in another case
(`Efficient-attention`). Renaming a tag changes its `/tags/#…` anchor. Pages show
a tag with spaces for its hyphens (`_plugins/label.rb`), and search finds it
spelled either way.

When a post shows no "Related reading", fix its tags, not the ranking in
`_plugins/related_posts.rb`: loosened to match on categories alone, it would
recommend unrelated posts that merely share a topic.

## Translations

A translation lives at `<slug>-<lang>.md` with that `lang` (here an English
twin, `<slug>-en.md` with `lang: en`); the original, in the site's language,
gets `lang: ko`, and both get the same `translation_id`: the original's slug
(its file name without the date). The languages are `languages` in
`_data/post_conventions.yml`, the site's first and at most one other. The lint
checks the pair and the name. Only the original appears in listings; the twin is linked from its
language switcher, the sitemap, the feed and search, and `hreflang` points
search engines at each. The switcher's label and the other words that follow a
post's language are in `_data/i18n.yml`, one entry per language.

## Math

Write `$$…$$` for inline and display math alike, and set `use_math: true`.

- **Never single `$…$`.** kramdown does not treat it as math, so its Markdown
  pass turns `_` and `*` inside into `<em>`/`<strong>` before MathJax runs:
  `$a*b*c$` becomes `$a<em>b</em>c$`. With `$$`, kramdown passes the contents
  through untouched. Prose dollar signs (`$10M`) are fine; inside math, write a
  literal dollar as `\$`.
- Display `$$` lines need a blank line before and after, in lists too.
- Inside `$$`, write `_` unescaped. In a table, write `\lvert … \rvert` (or
  `\mid`) for a bar and `\lVert … \rVert` for a norm: kramdown splits a cell at
  `|`, even `\|`.
- Only the macros in `_includes/head.html` exist (`math.defined_macros` in the
  conventions lists them).

## Images and diagrams

- Images and diagrams go flat in `assets/images/`, referenced by a
  root-relative path (`/assets/images/<name>.png`); link another page the same
  way (`/about/`). On a site with a base path (a project site),
  `_plugins/base_path_links.rb` prefixes `baseurl` to those links in the
  built page; here it has none. Some older posts use `assets/<slug>/`.
- Every image needs real alt text; the build rejects an empty one. The alt also
  becomes the lightbox caption.
- A figure from someone else needs a visible credit line under it, with the
  license and a link when the license asks for one (CC BY does), as an italic
  line right under the image — `*그림: ...*` in Korean posts and `*Figure: ...*`
  in English twins:
  - Korean: `*그림: Yao et al., [Tree of Thoughts](https://arxiv.org/abs/2305.10601) (2023), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*`
  - English: `*Figure: Yao et al., [Tree of Thoughts](https://arxiv.org/abs/2305.10601) (2023), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*`
  For your own drawing after someone else's, say so (`*Yao et al.(2022)을 바탕으로 재작도.*` / `*Redrawn after Yao et al., 2022.*`).
- A paper's figure from arXiv (or a figure cropped from a CC BY / openly
  licensed paper PDF) is stored locally rather than hotlinked: save it as
  `/assets/images/<slug>-<n>.<ext>`, the name scholar-lens gives it (the lint
  rejects an arXiv image URL). An arXiv link rots when a revision renumbers the
  figures, and a remote image gets no width/height, so the page jumps as it
  loads. Any other site's proprietary image stays a link to its owner's URL.
- Diagrams are drawn in Excalidraw (`.excalidraw` beside the PNG; the sources
  are excluded from the site); `script/render-diagrams.sh` renders
  them. A cloud architecture diagram is drawn in draw.io with the
  providers' official icons and English labels (`.drawio` beside the PNG).
  Write Excalidraw labels strictly in English with Excalifont (`fontFamily: 5`,
  no Hangul) and ASCII arrows (`->`): Excalifont has no `→` or Hangul glyphs,
  and one missing glyph sets the whole label in a fallback font. Always render
  Excalidraw PNGs with `script/render-diagrams.sh <name>` (which rewrites the
  SVG font reference to system-installed `Excalifont.ttf`); direct
  `excalidraw-to-png` PNG output drops woff2 fonts in Resvg. Only when
  `Excalifont.ttf` is unavailable, export with
  `excalidraw-to-png <name>.excalidraw out.svg --svg` (embedding woff2) and
  screenshot the SVG in Chrome at 2x. `docs/diagrams/` are rendered that way;
  the script covers `assets/images/` only. Visually inspect every rendered PNG
  at high resolution to catch text clipping, border overlap or arrow collisions
  before committing.

## Prose

*This site's editorial rules. The lint applies the two patterns in `prose` of
`_data/post_conventions.yml`; a fork can change them or remove the key, which
turns the rule off.*

Every post, hand-written or generated, is written in natural Korean that a
Korean engineer would write for colleagues. It should not read as a
translation or as model output. The reader is a working engineer, architect
or tech lead who knows software well and knows the transformer, but not
necessarily the post's subject.

No emoji anywhere in a post, headings included; a table cell may hold a
status mark (✓). The examples below are adapted from edits made to
published posts.

### Shape

These apply to hand-written posts (Insights and hand-written guides). A
generated post takes the shape of its type from scholar-lens's rubric; a
paper summary's TL;DR is a short paragraph, for example.

- Build the outline from the reader's questions, not from the source's table
  of contents. `## TL;DR` comes first, in five bullets or fewer. Put no
  abstract or introduction section after it, and no `#` heading in the body
  (the layout renders the title).
- Give a major section a heading that states its claim, as a noun phrase
  ("정책보다 먼저 무너지는 보상 모델"), not a sentence ending in 다. Open the
  section with a one-line point. Use plain topic headings only for the
  references and appendices.
- Explain a mechanism in this order: the problem (and why simpler familiar
  baselines fall short), the design choice against its alternatives and why,
  then the formula or code, then a small worked example with numbers. When one
  example runs through the whole post (one app in a guide, one case in an
  essay), each part has something concrete to point at.
- Write for a working software/backend engineer, not a niche domain specialist.
  Follow **teach-before-use order**: never drop unfamiliar query, policy, or
  config syntax, equations, or forward-referenced benchmark tables before
  teaching the reader how to read them. At first use, explain every non-obvious
  standard/org, evaluation metric, math symbol, and unfamiliar syntax in plain
  prose or a short reading legend — and show a **concrete consequence
  walkthrough** (input → execution → what breaks vs what works) instead of
  stating abstract rules alone.
- **Avoid parenthetical stuffing and patchwork ("괄호 폭탄·덧대기 금지").**
  Keep one core idea per sentence (aim for at most one short parenthetical per
  sentence, zero nested parentheses, and 2–4 sentences per paragraph). Move 4+
  numbers, edge-case limits, billing dimensions, or multi-way tradeoffs out of
  run-on prose into clean tables or short `> 참고:`/`> 주의:` callouts. When
  repeated edits leave a section cramped or disjointed, re-outline and rewrite
  it cleanly from scratch rather than bolting caveats onto existing sentences.
- Keep body external URLs and `## 참고문헌` (`## References`) in exact 1:1
  parity (excluding code blocks, image asset URLs, and license links), and cite
  open-source software by release version (`v0.4.0`) rather than raw commit
  hashes in prose. Across a multi-part series, synchronize target `title:` link
  anchors, chapter pointers, and shared example IDs/counts.
- Say a fact once, fully, and point back to it later by its content ("앞에서
  본 캐시 무효화"), not by its position ("앞 절", "3.2절").
- Link another post where the text already makes the connection, with the
  target post's title as the anchor text, not a product name or "여기".
- End with the writer's judgement: what works in practice, what the numbers
  do not show (variants, baselines, judges), and when to use it. Do not
  restate the source's conclusion or future work.
- **Avoid over-compression ("과압축 금지 — 표는 설명의 대체재가 아니다").**
  Concise writing cuts filler, repetition and translationese — never the
  mechanism, intuition or worked examples. Summary tables organize comparisons
  already explained in prose; never drop unfamiliar architectural families,
  logical profiles or protocol terms into 8-word table cells without unpacking
  why each exists, how it works and how the running example behaves under each.
  When editing an existing technical guide or paper survey, do not silently gut
  per-paper walkthroughs, formulas or experimental context just to shrink word
  count.
- Fit length to difficulty. Shorten what a competent reader already knows and
  spend words on the hard steps. There is no word target, and padding is a
  defect.

### Facts

- Give each number its model, variant, setting and scope, and say whether it
  is absolute or relative. Convert B/M/T exactly into 억/만/조 (7B is 70억).
- Invent no formula, code, example or algorithm the sources do not have. An
  example of your own is labelled as yours and kept apart from results.
- Quotation marks hold only real sentences from a named source. A person is
  introduced once with why their word carries weight.
- A claim the sources do not support is cut, or labelled "추정" or "업계
  관측". A product fact carries the date it was checked.
- Declare an interest in a disclosure line before the TL;DR.

### Natural Korean

Write in 입니다체, including table cells written as sentences (a cell that
is a noun phrase stays one). Keep the subject visible and vary the shape of
your sentences. Keep established English terms and product names as they
are. Write a general technical term in Korean with the English at its first
use, and use the official Korean translation when the vendor has one. Each
pattern below is a translation or model habit, with a rewrite:

- Wording Korean writers rarely use: an abstract noun cast as the actor of a
  vivid verb, a coined metaphor, a misleading textbook calque whose everyday
  Korean meaning clashes (e.g., `폐포(closure)` → `간접 상하위 관계까지 펼친
  계층 추론(closure)`, `재화(reification)` → `관계를 별도 노드로 격상해 속성을
  붙이는 기법(reification)`, `절제 비교` → `통제 비교(ablation)`), or a word
  picked to decorate. "논문이 그 대가를 재 놓았습니다" → "연구진이 성능이
  얼마나 떨어지는지 쟀습니다";
  "해법이 가장 덜 굳은 문제입니다" → "아직 정답이 없는 문제입니다";
  "품질에는 측정된 함정이 있습니다" → "품질을 측정해 보면 여러 문제가
  드러납니다"; "함께 딛고 선" → "공유하는". The test: would a Korean
  engineer say it to a colleague? If not, make the real actor the subject
  and use the plain verb. A word that is the field's term (레이어, 궤적 in
  RL) stays.
- An abstract subject with a catch-all verb, which is English `X shows Y`:
  "~의 등장은 ~을 보여줍니다", "이는 ~을 의미합니다" → the actor as subject,
  or "~에 따르면 ~입니다".
- Signposting and stock verdicts: "짚고 가겠습니다", "~을 가르는 것은",
  "핵심은 ~입니다", "이유는 단순합니다" → say the point.
- A noun frame instead of a verb: "답을 사실에 맞게 제약하는 방식입니다" →
  "답이 그 사실을 벗어나지 못하게 합니다"; "나온 것입니다" → "나왔습니다".
- A double particle or a calque: "파이프라인에서 에이전트로의 이동으로" →
  "파이프라인에서 에이전트로 넘어가면서"; "~에 있어서" → "~에서". "~를
  통해" is ordinary Korean; only a run of it is a habit.
- A passive that hides who acts: "다른 조건이 요구됩니다" → "X는 조건이
  다릅니다". A double passive ("보여지는", "되어진") is a grammar error:
  "보이는", "된".
- An English default verb: 가지다, 수행하다, 역할을 하다 → the verb that
  says what happens. "할 수 있습니다" only for a real possibility.
- A chain of negation antitheses ("X가 아니라 Y", "A인가, B인가") in
  neighbouring sentences: keep one and state the rest. One alone is
  ordinary Korean.
- A dash as the universal joint: "편집자입니다 — 즉 …" → two sentences, or a
  clause ("편집자로, …"). Dashes are fine in moderation.
- Bold as decoration. Bold is for a term at its definition or the one line a
  skimming reader must not miss, not for every key phrase.
- Intensifiers and filler connectives ("결정적으로", "극적으로", "이러한",
  "결국") → cut them, or give the number: "비용이 극적으로 줄었습니다" →
  "비용이 10분의 1 아래로 줄었습니다". A "즉" that restates the previous
  sentence is ordinary Korean and stays.
- A comma after a connective ending ("낮아지면서, 사라졌고,"): Korean
  writers rarely put one there. Drop it, or end the sentence. Keep it after
  a long clause, where the subject changes, or where it prevents a misreading.
- The same sentence mould repeated, such as each figure introduced the same
  way, or every paragraph opening with the same word.

Do not overcorrect. Cutting a subject, a needed particle or a degree adverb
turns prose into notes, which is a defect too. An edit for style never
changes a name, number, quotation, code, date or the strength of a claim.

`script/lint-posts.rb` checks the unambiguous forms of two of these (the
double passive, "에 있어서는") and a sentence ending in a colon (see the next
section). The write-post skill's `scripts/precheck.rb` lists
the rest that a machine can find: expressions from a lexicon of unnatural
Korean, chains of antitheses, and counts beside the other posts.

## What the lint catches

`ruby script/lint-posts.rb` names the line and the fix for each finding. Besides
the front-matter rules above, the ones easiest to trip are each a page that
renders wrong with every other gate green:

- `{{ … }}` or `{% … %}` in the body (a prompt template, GitHub Actions'
  `${{ … }}`): posts are rendered as Liquid first. Wrap it in
  `{% raw %}…{% endraw %}`.
- A model token such as `<think>` or `<s>` outside code, in the body, title or
  subtitle: the browser drops it as an unknown tag. Write it in `code`.
- Math written `\\(…\\)` or between single `$`s (`$x_i$`, `$a*b$`, `$T$`; a
  price like `$10M` passes), `\_` inside `$$`, a display
  `$$` without blank lines, or `$$` without `use_math: true`.
- A code fence with more than a language after the marker, or one never closed.
- A curly quote opening a string in code (`print(’x’)`), as text copied out of
  a PDF has it.
- An empty section: a heading followed directly by another of its level or
  above (a contents entry that leads nowhere).
- A file name that does not start with a date (`YYYY-MM-DD-`), or a `date:` after it.
- A hand-written `<a class="glightbox">` whose `href` is not its image's `src`:
  the lightbox opens the page in an iframe the site refuses.
- An ar5iv link: ar5iv answers a lost figure with a placeholder and HTTP 200.

Markup that would run code in a reader's browser (`<script>`, `<style>`, an
`onclick=`, a `javascript:` or `data:` link) fails the build rather than the
lint: `_plugins/safe_post_html.rb` checks the HTML kramdown produced.

Two prose rules are style, the same in scholar-lens (the patterns are `prose`
in the conventions): no translationese without a natural reading ("보여지는",
"에 있어서는", "학습함에 있어"), and no sentence ending in a colon ("다음과
같습니다:"). Headings, quotations, tables, alt text, code and the reference
list are exempt.

The full rule list is the script and `test/test_lint_posts.rb`; each rule's
comment names the defect it prevents.
