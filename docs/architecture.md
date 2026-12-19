# Architecture

How the blog is built and why it is built that way, for whoever edits a template,
a plugin or a stylesheet, or debugs a build. Writing posts is in
[writing.md](writing.md); checks, deploys and Search Console in
[operations.md](operations.md).

- [In one paragraph](#in-one-paragraph)
- [Stack](#stack)
- [Repository layout](#repository-layout)
- [Build pipeline](#build-pipeline)
- [Plugins](#plugins)
- [URLs, navigation and listings](#urls-navigation-and-listings)
- [Head, feed and sitemap](#head-feed-and-sitemap)
- [Search](#search)
- [Styles](#styles)
- [Math](#math)
- [Validation](#validation)
- [Pitfalls](#pitfalls)
- [Known limits](#known-limits)

## In one paragraph

A static site: Markdown posts plus Liquid templates, built by Jekyll into plain
HTML once per deploy and served as files by GitHub Pages. There is no server and
no database. Everything dynamic (theme toggle, search, image zoom, refreshing
the citation counts the build printed) runs in the reader's browser.

## Stack

| Area | Choice | Why |
|---|---|---|
| Generator | Jekyll 4.4 (`Gemfile.lock`), kramdown with GFM input | Ruby plugins in `_plugins/` are needed, and the sandboxed `github-pages` gem forbids them, so local builds and CI run Jekyll directly |
| Gems | `jekyll-paginate`, `jekyll-sitemap`, `jekyll-redirect-from` | home pagination, `sitemap.xml` and `robots.txt`, redirect stubs. The feed is the site's own `feed.xml` |
| Code highlighting | Rouge, at build time | no highlighting script in the browser; theme in `_sass/_syntax.scss` |
| Math | MathJax 3, loaded only on posts with `use_math: true` | about 1 MB the other pages never fetch |
| Styles | Sass (`_sass/`), plain CSS layout (no framework) | theme colours as CSS custom properties; Dart Sass modules (`@use`) via `jekyll-sass-converter` 3.x |
| JavaScript | plain JS: `js/main.js` everywhere, `js/search.js` on `/search/`, `js/citations.js` on posts with a `paper_doi` | no framework; icons are inline SVG (`_includes/icon.html`), so no icon font |
| Third-party scripts | GLightbox and MathJax (jsDelivr), Google Fonts, Google Analytics | the two libraries are version-pinned with SRI hashes; Fonts and Analytics change per request and cannot be |
| Hosting | GitHub Pages via GitHub Actions | see [operations.md](operations.md#ci-and-deploy) |

## Repository layout

```
_posts/              posts: YYYY-MM-DD-slug.md, translations as -<lang>.md (-en)
_layouts/            default → post / page; redirect (old-URL stubs)
_includes/           head, header, footer, nav_links, cover, category-posts,
                     language_switcher, related_posts, page_divider, icon (inline SVG)
_plugins/            build-time Ruby, one concern per file (see Plugins)
_sass/               _layout, _post, _tags, _search, _syntax, _dark, base/ (tokens, mixins)
_data/               post_conventions.yml (the conventions, shared with
                     scholar-lens), covers.yml (cover credits and licenses),
                     i18n.yml (the words that follow a post's language),
                     citation_ids.yml (Semantic Scholar records); citations.json
                     is fetched before the build, not in Git
css/ js/             main.scss; main.js, search.js, citations.js
assets/images/       covers (+ -960/-1280 JPEG and WebP copies), figures, diagrams
feed.xml search.json the Atom feed and the search index, as Liquid pages
script/              lint-posts.rb, validate-site.sh, check-plugin-output.rb,
                     published-urls.txt, cover-variants.sh, render-diagrams.sh,
                     fetch-citations.rb, report-health.sh, htmlproofer.sh,
                     external-links-ignore.txt
citations.json       the counts the build printed, published for the next build
test/                minitest for _plugins/, the scripts and _config.yml (fixtures/
                     a minimal built site); js/ node tests for the browser scripts
.claude/skills/      the write-post skill (its precheck tests run with test/)
AGENTS.md CLAUDE.md  the instructions for coding agents; CLAUDE.md imports AGENTS.md
docs/                these documents and their diagrams
.github/             workflows (deploy, workflow lint, secret scan, external links,
                     Dependabot auto-merge), Dependabot
```

Top-level pages: `index.html` (home), the five section pages
(`paper-reviews.md` and so on), `categories.html`, `tags.html`, `search.md`,
`about.md` and `404.html`. `README*`, `LICENSE`, `NOTICE.md`,
`CONTRIBUTING.md`, `docs/`, `script/` and `test/` are excluded from the site.

## Build pipeline

![Build pipeline](diagrams/build-pipeline.png)

1. **Read.** Jekyll reads `_config.yml`, `_data/`, the pages and `_posts/`.
   Front matter decides each post's URL and its template variables.
2. **`:post_read` hooks**, in the order the files load (by name, except that
   `related_posts.rb` requires `translations.rb`): `citations.rb` sets each
   paper post's Semantic Scholar id and fetched count; `legacy_urls.rb` adds
   each old URL to `redirect_from`; `posted_date.rb` sets `posted_at` and
   `last_modified_at`; `translations.rb` marks the
   English twin of a pair `hidden` and links each post of a pair to the other
   (`page.translation`). None reads what another sets; a hook that must would
   need the order made explicit.
3. **Generators**: pagination, the sitemap and the redirect stubs
   (`_layouts/redirect.html`).
4. **`:pre_render` hooks**: `post_description.rb` fills in each post's
   `description`; `related_posts.rb` picks "Related reading" and the
   previous/next posts.
5. **Render.** kramdown turns Markdown into HTML (Rouge highlights code);
   the `:post_convert` hooks, by file name, rewrite and check it:
   `base_path_links.rb` prefixes the base path to root-relative URLs, and
   `safe_post_html.rb` fails the build if the HTML holds markup that runs
   code; then Liquid wraps it: `_layouts/default.html` (head, header, footer) around
   `post.html` or `page.html`, with fragments from `_includes/`.
6. **`:post_render` hooks** rewrite the finished HTML of every page, in the
   order the files load: `image_dimensions.rb` (`width` and `height` from the
   image files), `lazy_images.rb` (`loading="lazy"`) and
   `scrollable_tables.rb` (a scroll box per table).
7. **Write** to `_site/<category>/<topic>/YYYY/MM/DD/<slug>.html`.

`_site/`, `.jekyll-cache/` and `.sass-cache/` are build output, ignored by git
and safe to delete.

## Plugins

| Plugin | Kind | Does |
|---|---|---|
| `posted_date.rb` | `:post_read`, and a `Document#<=>` override | `posted_at` = the file-name day when later than `date:`, else `date:`. Posts compare by it, so `site.posts`, `site.tags`, `site.categories`, pagination and everything iterating them are in posting order. Sets `last_modified_at` to a later file-name day, or a later `modified:` |
| `legacy_urls.rb` | `:post_read` | adds the old URL (`/paper%20reviews/…`) of each post dated before `legacy_urls_before` in `_config.yml` (2026-10-11 here) to `redirect_from`; off when that key is unset |
| `citations.rb` | `:post_read` | sets `citation_id` (the Semantic Scholar id) on each post with a `paper_doi`, unless `_data/citation_ids.yml` maps it to `null`, and `citation` from `_data/citations.json`; fails the build on a bad `citation_ids.yml` entry (see [Citation counts](#search)) |
| `translations.rb` | `:post_read`, `listed` filter | sets `page.translation` (the other post of a pair, for the language switcher and `hreflang`) and hides the twin from every listing; `listed` drops hidden posts |
| `post_description.rb` | `:pre_render`, filter | derives `description` from the first prose paragraph |
| `related_posts.rb` | `:pre_render` | ranks related posts by shared tags (weights at the top of the file) and sets the previous/next post in posting order, same language, never the twin |
| `post_toc.rb` | filter | the post's table of contents: its `h2`s, each with its `h3`s when there are fewer than five `h2`s; empty under three entries. `post.html` renders it, so it is there before any script and without one. Up to `OPEN_MAX` links (20) it is open on a wide screen and closed on a phone; a longer list starts closed on every width (`toc_links`, `toc_open`) |
| `label.rb` | filter | a tag or category as shown: hyphens to spaces. Every page that shows one, and `search.json`, use it |
| `reading_time.rb` | filter | reading time for mixed Korean and English, of the prose only: code blocks (`<pre>`) and math (`search_index.rb`'s delimiters) are not counted |
| `search_index.rb` | filter | `plain_text` for `search.json` (see [Search](#search)) |
| `safe_post_html.rb` | `:post_convert` | fails the build when a post's converted body holds an active element (`<script>`, `<style>`, `<form>`, …), an event handler, or a URL scheme other than http(s), mailto and tel |
| `base_path_links.rb` | `:post_convert` | prefixes `baseurl` to root-relative `href`/`src`/`srcset`/`poster` URLs in a post's or page's own content (a project site); nothing without a base path |
| `lazy_images.rb` | `:post_render` | `loading="lazy"` and `decoding="async"` on images without a `loading` |
| `image_dimensions.rb` | `:post_render` | `width`/`height` on local PNG, JPEG and SVG images |
| `scrollable_tables.rb` | `:post_render` | wraps each table in a scroll container |

Each plugin keeps its logic in plain module methods and registers its hooks or
filters behind `defined?(Jekyll::Hooks)` or `defined?(Liquid::Template)`, so
`test/` can load it without a site.

## URLs, navigation and listings

![Categories and date to URL](diagrams/category-url-mapping.png)

- **Permalink:** `/:slugified_categories/:year/:month/:day/:title:output_ext`,
  where the date is `date:` and `:title` is the file-name slug, slugified (runs of
  hyphens collapse). `slugify` is
  also what anchors use, so `/categories/#paper-reviews` matches the URL
  segment.
- **Old URLs.** The permalink once used plain `:categories`, which kept spaces
  (`/paper%20reviews/…`). `legacy_urls.rb` adds those paths to `redirect_from`,
  and jekyll-redirect-from writes a stub at each from `_layouts/redirect.html`:
  an instant meta refresh and a script redirect, plus a canonical to the new URL. GitHub Pages cannot
  send a 301; Google reads the instant refresh as one. The layout drops the
  gem's `noindex`: beside it Google dropped the old URLs without following them.
- **Navigation is data.** `_includes/nav_links.html` lists every page with
  `main_nav: true`, by `nav_order`: About, Summaries, Reviews, Surveys, Tech
  Guides, Insights, Search. A tab is labelled `nav_title` if set, else `title`;
  the short "Summaries"/"Reviews"/"Surveys" keep the 48em bar on one line. When
  it wraps anyway, `main.js` (and an inline script in `default.html` before first
  paint) passes the real header height as `--nav-height`, so the content and
  anchor offsets move down with it. The five type pages keep their tab even
  when empty. `/categories/` and `/tags/` are not in the bar; post metadata
  links to them, and `footer_nav: true` puts them in the footer's site map.
- **One language for the site's own words.** Posts are Korean or English
  (`lang`); labels, navigation and the site's title and description are in
  `site.ui_lang`. The layouts put `lang="{{ site.ui_lang }}"` on the containers
  of that text (header, footer, post meta, TOC heading, previous/next, share),
  and a post title inside one carries its own `lang`, so a screen reader
  switches voice for each. What follows a post's language instead (the
  language switcher's label, `og:locale`, and the labels a screen reader says
  for the image viewer and for tables, code and formulas that scroll) is in
  `_data/i18n.yml`, keyed by language code. `js/main.js` has front matter so
  that Jekyll writes those strings into it; `head.html` writes the formula
  labels into the MathJax setup.
- **Listings.** Every type page lists through `_includes/category-posts.html`,
  which starts from `site.categories['<Type>']` and shows an empty-state line
  when there is none. The Paper Reviews page passes `by_topic=true` and is
  grouped by topic (filtering by type first: grouping by topic across types
  would pull in, say, an Insights post on the same topic); the other four list
  flat. `/categories/` lists every post under its type and its topic, in the order
  `_data/post_conventions.yml` gives them. Every listing goes through `| listed`, which drops the
  hidden twin of a pair; jekyll-paginate skips `hidden` itself. Anchors on both
  sides use `slugify`.

## Head, feed and sitemap

`_includes/head.html` builds every page's head:

- `<title>`, meta description, Open Graph and Twitter cards, and a canonical
  link. A page with `sitemap: false` (search, 404) gets `robots noindex` instead
  of a canonical.
- JSON-LD: `BlogPosting` on posts (`datePublished` is `posted_at`), `WebSite` on
  the home page. Values taken from post content are written with `<` escaped,
  so a `</script>` in text cannot end the block.
- `hreflang` for translation pairs; on both posts, `x-default` points at the
  post in `x_default`'s language (`_data/i18n.yml`; English here).
- `og:locale` from the page language's `locale` in `_data/i18n.yml`.
- The saved theme, applied before first paint by an inline script.
- The web fonts (`fonts_css` in `_config.yml`, Google Fonts here), loaded
  without blocking the first paint (`media="print" onload`), with
  metric-matched local fallbacks ([Styles](#styles)).

`feed.xml` is the site's Atom feed: jekyll-feed 0.18's template cut to what the
site uses, iterating `site.posts`, so entries are in posting order and dated by
`posted_at`. `site.feed.posts_limit` and `excerpt_only` in `_config.yml` feed
it. `site.description` is the home page's description, the feed's subtitle and
the footer line; the feed marks it and the title with `site.ui_lang`.

`jekyll-sitemap` writes `sitemap.xml` (`<lastmod>` from `last_modified_at`) and,
since the repo has none, a `robots.txt` naming it.

## Search

There is no server, so search runs in the browser over an index built with the
site.

- **`search.json`** lists every post as `{title, subtitle, url, date, lang,
  translation, category, tags, content}`, where `content` is the whole post as plain text.
  Matching is substring matching without stemming, so a word missing from the
  index can never be found; indexing whole posts is what makes Korean recall
  work. The cost is size, linear in the number of posts (several MB, about a
  third of that gzipped; `curl -so /dev/null -w '%{size_download}' <site>/search.json`).
- **`plain_text`** (`_plugins/search_index.rb`) strips tags *before* decoding
  entities (the other order turns an escaped `&lt;script&gt;` into a tag), puts a
  space at block boundaries so `<p>끝</p><p>시작</p>` stays two words, and strips
  math delimiters but keeps the TeX.
- **`js/search.js`** does the matching and ranking itself (no library). It
  fetches the index the first time the visitor focuses or types in the box, not
  with the page, and runs any query typed while it downloads. It shows "Loading
  the search index…", and "Search could not load" on failure. It keeps the query
  in the address bar (`?q=`), so a search can be linked, and runs it on load.
- A post matches when every query word is in its title, subtitle (the line
  under the title: a paper post's title in Korean, a one-line pitch on
  others), tags, category or body (not its date). A one-character word or a
  two-digit number ("3", "13") matches only between non-alphanumerics, so
  "llama 3" no longer scores or marks the 3 in "13B"; it still matches every
  post with a standalone 3 ("3개"). Other words match anywhere.
  A form with the short word glued on is found by its whole token: "qwen3",
  "12b", not "qwen 3" or "12 b".
  Matches rank by where the words are (`WEIGHTS`: title or subtitle, then tags, category,
  body, with a little for how often the body has them), then newest first. A
  translation pair counts once (`translation`): the post in the site's language
  when both match, at the better score. The results follow every keystroke,
  a Korean syllable still being composed included; the status is spoken
  (`aria-live`) only once the syllable is done. A query is kept in `?q=` even
  when a result is clicked straight after typing. The status gives the real total;
  10 results show, and "Show 10 more" adds the next ones and moves focus to the
  first of them.
- Each result's title, subtitle and excerpt carry its post's `lang`; the excerpt is cut
  around the match (choosing the window that holds the most distinct query
  words, snapping to a space within 12 characters). Everything is escaped, and
  the only tags added are `<mark>`s.
- `_config.yml` cannot configure the search: it is browser JavaScript. Change
  `search.json` or `js/search.js`.

**Citation counts** on posts with a `paper_doi` come from Semantic Scholar.
Before each build, `script/fetch-citations.rb` asks for every paper in one
batch request and writes `_data/citations.json` (not in Git); the build prints
each count on its post (`_plugins/citations.rb`), and CI runs once a day to
refresh them; GitHub starts a scheduled run hours late and now and then skips
one. The count is in the HTML, so it shows without JavaScript.
`js/citations.js` shows the newer of the build's count and its `localStorage`
one, and asks Semantic Scholar itself only when the build's is two days old
and the browser has not asked for a day (`decide`, tested in
`test/js/citations.test.js`). The API answers 429 often, to a batch too and
with a key, so the script retries with backoff. A failed fetch, or
an answer that counts none of the papers, keeps the counts the live site published last (`/citations.json`) when it can
read them; with none, it warns and builds without them.
A failed browser request keeps the count shown, or hides the field. A zero hides it too: Semantic Scholar returns 0 for a paper's
duplicate records.

A paper is looked up as `arXiv:<id>` for an arXiv DOI and `DOI:<doi>` otherwise,
unless `_data/citation_ids.yml` names its record (paperId): for a paper missing
under its arXiv ID, or one that leads to a duplicate; `null` there marks a
paper the API does not have, which is then not asked for or shown. It is keyed by
`paper_doi`, so a regenerated post keeps it. `SEMANTIC_SCHOLAR_API_KEY`, a
repository secret, is sent when set. OpenAlex was not used because it counts
the preprint and the published version separately, well under the real total.

## Styles

`css/main.scss` imports, in cascade order: `base/` → `_layout` → `_post` →
`_tags` → `_search` → `_syntax` → `_dark`. It is the site's only stylesheet.

- **Colours** that differ by theme are CSS custom properties in
  `base/_tokens.scss`, one palette for `:root` and one for
  `html[data-theme="dark"]` (the header toggle sets it; the site does not follow
  the OS setting). Rules read `var(--color-…)`, so a new component needs no dark
  rule. `_dark.scss` holds only what is more than a colour swap.
- **Other tokens** (fonts, breakpoints, the type scale, colours the same in
  both themes) are Sass variables in `base/_variables.scss`; the `container`
  mixin and `type-scale()` are in `base/_mixins.scss`.
- **`_syntax.scss` is hand-tuned**: Monokai's comment and keyword colours were
  raised to clear 4.5:1 on the code background (values in its header). Running
  `rougify` over it undoes that.
- **Use the tokens** (`$action-color`, `$medium-gray`, `$transition-*`,
  `$shadow-*`) rather than literals.
- **No Sass in inline `<style>`**: Jekyll doesn't compile it there, so
  `$base-spacing` ships as text. Page styles go in a partial.
- **Dark mode is opt-in**, never from the OS setting: the header toggle sets
  `data-theme="dark"` on `<html>`, saved in `localStorage` and followed by other
  open tabs. `_dark.scss` overrides the surfaces that carry colour. `theme-color`
  is a meta tag, so the inline head script and `main.js` set it.
- **The phone menu** is closed in the markup and opened by `main.js`; without
  JavaScript a `<noscript>` style shows it open and hides the button.
- **Fonts.** Source Sans/Serif Pro for Latin, Noto Sans/Serif KR for Hangul, at
  the weights the CSS uses (serif only 700). Until they arrive, Latin text is
  set in Arial/Georgia faces scaled to the web fonts' width and line metrics
  (`base/_typography.scss`), so the swap barely moves the page.
- **Hero covers** are a `<picture>` behind the scrim (`_includes/cover.html`):
  WebP and JPEG at 960, 1280 and 1920px, with `sizes` matching the width each
  hero draws them at, so phones download a smaller file. Print hides them.
- **Accessibility**: a visible `:focus-visible` ring on every control, a
  `prefers-reduced-motion` block that removes transitions and smooth scrolling,
  forced-colors rules for MathJax's stretched brackets and the logo, and
  `aria-expanded`/`aria-current` kept in sync by `main.js`.

## Math

![Math rendering](diagrams/math-rendering.png)

kramdown's only math delimiter is `$$`. It passes the contents through untouched
as `\(…\)` (inline) or `\[…\]` (display), and MathJax, configured in `head.html`,
renders them in the browser. Single `$` is not math to kramdown, so Markdown
emphasis runs over it first (the rules are in
[writing.md](writing.md#math)). MathJax reads only `\(…\)` and `\[…\]`, not
`$` or `$$`, so two prices on a line (`$1.2B … $250M`) do not become a
formula, and `processEscapes` lets `\$` print a dollar inside math.

`head.html` defines the extra macros (`\llbracket`, `\rrbracket`, `\textsc`);
`math.defined_macros` in the conventions must list the same names, which a test
checks.

## Validation

Five layers, each catching what the others cannot:

1. **Unit tests** (`test/`): plugin functions, the lint, the output checks
   (on `test/fixtures/site-min/`) and `_config.yml`, without a site;
   `test/js/` tests the search script's matching and ranking and the citation
   script's choice of when to ask, in node (`node --test 'test/js/*.test.js'`,
   no packages).
2. **Source lint** (`script/lint-posts.rb`): front matter against
   `_data/post_conventions.yml`, plus Markdown defects the built HTML no longer
   shows (broken tables, unsafe math, text read as Liquid or HTML, bad fences).
3. **The build** itself: `safe_post_html.rb` fails it on post markup that runs
   code (see Plugins), including `javascript:` links.
4. **htmlproofer**: internal links, images, anchors, https, alt text.
5. **`script/validate-site.sh`** on the build runs `script/check-plugin-output.rb`,
   which reads the posts with Jekyll and walks every built page as a parsed
   DOM: sitemap, feed and robots.txt; one `h1` and no skipped heading levels;
   a description (measured as decoded text) and a canonical, or noindex, on
   every page, none shared; one parseable BlogPosting JSON-LD per post with its
   fields; listings that link posts; redirect stubs pointing at their post;
   posted order on the home pages and in the feed; the exact related and
   previous/next links the plugins chose; cover credits; unique ids; no
   authoring files shipped; and every recorded URL, and every post URL in the
   live sitemap, still built. A check must find what it checks, so markup it
   no longer recognises fails instead of passing. A site with no posts yet (a
   new fork) passes the lint and this check with a notice, and a category page
   with no post yet may list none.

`_config.yml` sets `future: true`, so a post dated later in the day still builds
in a morning merge, and `strict_filters`, so an unknown Liquid filter fails the
build.

## Pitfalls

- **Dark text on the dark page**: `body { color: $base-font-color }` outranks
  the dark rules on `<html>`, so `_dark.scss` sets body and heading colours
  explicitly.
- **A category or tag anchor doesn't jump**: the link and the heading `id` must
  both use `slugify`. htmlproofer cannot catch it when nothing links to the
  anchor.
- **Search finds nothing for a word deep in a post**: the index must hold the
  full text, not an excerpt.
- **A new listing shows a translation twice**: it skipped `| listed`;
  `check-plugin-output.rb` fails it.
- **Paper posts sorted by paper date again**: `posted_date.rb`'s `Document#<=>`
  override did not load; the home and feed order checks fail.

## Known limits

- **Search ranking is by field, not relevance.** A title hit outranks a body
  hit, but there is no term weighting (a word every post has counts like a rare
  one) and no phrase matching.
- **Korean compound words** split by spaces match only as written: substring
  matching has no morphology. A real fix is a different search engine.
- **The index grows with every post.** It loads only when search is used; split
  it or move search server-side if it outgrows that.
- **Citation counts age when the daily run stops.** GitHub turns off a
  scheduled workflow after 60 days without a commit; the counts in the pages
  then age, and readers' browsers ask Semantic Scholar once a day. Merged
  Dependabot updates keep the repository active; a daily build that fails or
  stops firing otherwise is reported by the weekly check (docs/operations.md,
  "Site health issues"). A paper
  Semantic Scholar's API does not have (Gemini 1.0, today) shows no count.
- **Two languages at most.** A translation is a pair: `translations.rb` links
  each post to one counterpart, and the switcher and `hreflang` name just the
  two. `script/lint-posts.rb` fails a `languages` list longer than the site's
  language plus one; more would need a group of twins per post.
- **Excerpts can show TeX** (`\theta`) when the match falls inside math.
- **Long posts stay slow in mobile lab tests.** Lighthouse's throttled phone
  puts LCP at 5–6 s on the longest posts (DeepSeek-V3, the Strands guide) even
  though the cover itself loads in about 0.1 s: the rest is render delay from
  laying out 8,000+ DOM nodes and running MathJax.
- **Hangul has no metric-matched fallback**, since the fallback font differs
  per OS, so Korean text still shifts slightly when Noto arrives.
