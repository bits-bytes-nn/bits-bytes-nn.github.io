# Make it your own blog

How to turn a fork of this repository into your own site. The engine (layouts,
plugins, checks, workflows) is MIT; the posts, diagrams, post images, profile,
logo and header images are this site's and are not yours to reuse except under
the terms in [NOTICE.md](../NOTICE.md). The steps below replace all of them.

- [GitHub Pages](#github-pages)
- [_config.yml](#_configyml)
- [Files to delete or empty](#files-to-delete-or-empty)
- [The conventions and the language data](#the-conventions-and-the-language-data)
- [Covers](#covers)
- [Optional features](#optional-features)
- [Where the words live](#where-the-words-live)
- [Check it](#check-it)

## GitHub Pages

1. Fork the repository, or copy it into a new one.
2. **Settings → Pages → Source: GitHub Actions.** `.github/workflows/jekyll.yml`
   builds, checks and deploys on every push to `main`; nothing deploys from a
   branch.
3. **A user site** (`<you>.github.io`, served at the root): name the repository
   `<you>.github.io` and set `url: https://<you>.github.io`, `baseurl: ''`.
   **A project site** (served under `/<repo>`): keep any name, set
   `url: https://<you>.github.io` and `baseurl: /<repo>` (a leading slash,
   no trailing one). CI passes the base path Pages reports
   (`configure-pages`) to the build either way.
4. **Actions:** GitHub turns workflows off in a fork until you enable them
   (Actions tab), and scheduled ones (the daily build, the weekly link check)
   stay off until then.
5. **Issues** are off in a fork by default. The scheduled runs open a "Site
   health" issue when something breaks (docs/operations.md, "Site health
   issues"); with issues off they print a notice in the run instead. Turn
   issues on to be notified.

## _config.yml

| Key | Set it to |
|---|---|
| `title`, `subtitle`, `description` | your site's name, tagline and one-line description (the feed's subtitle and the footer line) |
| `email`, `author` | your contact address and name (the footer, the feed's `<author>`, JSON-LD) |
| `url`, `baseurl` | your site's origin, no trailing slash, and its base path (above): `''`, or `/<repo>` with a leading slash and no trailing one |
| `lang` | the language of your posts, the first of `languages` in the conventions |
| `ui_lang` | the language of the site's own words (navigation, labels); may differ from `lang`. The pages written in it (the five section pages, `about.md`, `search.md`, `categories.html`, `tags.html`, `404.html`) say `lang: en` in their front matter, which Jekyll cannot fill from config: change them with it |
| `timezone` | keep `UTC` unless you build your URLs another way: post URLs carry the date |
| `permalink` | keep it ending in `:output_ext`: CI's live-sitemap check takes the sitemap's URLs that end in `.html` to be posts ([operations.md](operations.md#published-urls)), so post URLs without it are not checked there (and, once any is recorded, the check fails finding none) |
| `ga_tracking_id` | your Google Analytics id, or delete the key for no analytics |
| `privacy_url` | the page that says what analytics collects, as a site path (`/about/#privacy` here; the base path is added for you, so no full URL); delete it with `ga_tracking_id`, or the footer links a section your About page may not have |
| `social` | your own links; an entry without `url` is a share button only |
| `cover`, `logo`, `protocols.fb_image` | your header image, logo and default social card image |
| `fonts_css` | your web-font stylesheet, or delete it to use the local fallback faces. New families also go in `$base-font-family` / `$heading-font-family` in `_sass/base/_variables.scss` (and their metric-matched fallbacks in `_sass/base/_typography.scss`); the preconnect hints appear only for a Google Fonts URL |
| `legacy_urls_before` | **delete it.** This site once published posts under `/paper%20reviews/…`; a new site has no old URLs to redirect |
| `exclude`, `defaults` | drop the `google*.html` / `naver*.html` entries under `defaults` when you delete those files |

## Files to delete or empty

- `_posts/`: every post. The lint and the output check pass on an empty
  `_posts/` with a notice, so the site builds before your first post.
- Post images: everything in `assets/images/` that is not a cover you keep
  (see [Covers](#covers)), the per-post folders `assets/<date>-<slug>/`, and
  their `.excalidraw` / `.drawio` sources.
- `google*.html` and `naver*.html` at the root: this site's Search Console and
  Naver ownership tokens. Verify your own property instead.
- `script/published-urls.txt`: delete every line after the header comments.
  It lists the URLs this site has published; left in, the output check fails
  on each and says so. Then record your own after each post has deployed
  (`bundle exec ruby script/check-plugin-output.rb _site --record`, see
  [operations.md](operations.md#published-urls)), not before: recorded while
  the live sitemap lists no post yet, it fails CI. Recording is also
  what arms the live-sitemap check: until the list holds a URL, a live sitemap
  with no posts passes (a new site has none).
- `_data/citation_ids.yml`: delete every entry, keep the comments. The build
  fails on an entry no post's `paper_doi` gives.
- `citations.json` stays (a template); its published counts are your own after
  the first deploy.
- `about.md`: the body, `description` and profile image reference. If you keep
  analytics, keep a "Privacy" section and `privacy_url`.
- Images: `assets/my-profile.png`, `assets/my_logo.png`, and the header
  `assets/my_header_image*` (`.jpg`, `.webp`, the `-960`/`-1280` copies and
  `_full.jpg`, the READMEs' banner). A header image must be 1920px wide with its
  copies (`script/cover-variants.sh`), or a unit test fails.
- `assets/icons/`: your favicon and touch icons, and `name` / `short_name` in
  `manifest.json`.
- The section pages (`paper-reviews.md`, `paper-summaries.md`,
  `paper-surveys.md`, `tech-guides.md`, `insights.md`), `categories.html`,
  `tags.html`, `search.md` and `404.html`: their `description`s and empty-state
  lines. `index.html`: its `description` (Korean here).
- `README.md`, `README.ko.md`: your own. `NOTICE.md` too, but keep its Font
  Awesome section while `_includes/icon.html` ships those icons, and its
  ESA/Webb section while you keep those covers: both licenses require the
  attribution.
- `script/external-links-ignore.txt`: delete this site's hosts (keep the
  header comments); add your own only for a host that fails every script.

## The conventions and the language data

`_data/post_conventions.yml` is the one list of what a post's front matter may
use; `script/lint-posts.rb` holds every post to it. Only `types` and `topics`
are required; a rule whose key is missing is skipped.

- `types`: the first category (the section). `paper: true` makes a type a paper
  post (`paper_author`, `paper_doi`, the citation count); `cover` gives every
  post of the type one image; `title_suffix` adds words to the `<title>` in a
  language. A section page per type lists it through
  `_includes/category-posts.html`; add or remove those pages with the types.
- `topics`: the second category, with the cover each uses.
- `tags`: `controlled` topic tags, `aliases` (retired names), and
  `lowercase_words` inside a tag. All optional.
- `prose`: this site's two Korean phrasing rules, as regular expressions.
  Change or delete them.
- `languages`: the post languages, the site's (`lang`) first, and **at most
  one other**: a translation is a pair, and the language switcher and
  `hreflang` link a post to one twin, so the lint fails on a third language. A
  translation is `<slug>-<lang>.md` with that `lang` and the original's slug as
  both posts' `translation_id`; a post's `lang`, when set, must be listed. One
  language (an English-only site: `languages: [en]`, `lang: en`): list just
  it, and no post may be a translation.
- `seo_title_max_length` / `seo_title_min_length`, `forbidden_keys`,
  `math.defined_macros` (the MathJax macros `_includes/head.html` defines).

`_data/i18n.yml` holds the words that follow a post's language, one entry per
language in `languages`: `locale` (og:locale), `read_in` (the language
switcher's label, in that language) and the screen-reader labels. `x_default`
names the language whose post of a pair `hreflang="x-default"` points at;
delete it for none.

## Covers

Every post shows a cover: its type's, else its topic's
(`_data/post_conventions.yml`). For each cover image:

1. Put a 1920px-wide image in `assets/images/` and run
   `script/cover-variants.sh assets/images/<name>.jpg` for the 960 and 1280px
   JPEG and WebP copies. The script is macOS only (`sips`, plus `jpegtran` and
   `cwebp`). Elsewhere, make the same files with ImageMagick, for each width
   of 960 and 1280:
   `magick <name>.jpg -resize 960x -quality 85 -interlace JPEG <name>-960.jpg`,
   and `cwebp -q 82 -resize 960 0 <name>.jpg -o <name>-960.webp` (height 0 keeps
   the ratio; without `-resize` for `<name>.webp`).
2. Credit it in `_data/covers.yml`: `title`, `credit` and `url` are required and
   printed under the hero; `license` (and `license_url`, to link it) are printed
   when set.

The ESA/Webb images here are CC BY 4.0, so you may keep them with their
credits; their entries already carry the license.

## Optional features

- **Paper posts and citation counts.** A post of a `paper: true` type with a
  `paper_doi` gets its Semantic Scholar citation count, fetched before every
  build (`script/fetch-citations.rb`) and refreshed by the daily scheduled run
  of `jekyll.yml`. Without paper posts, or with only ones that
  `_data/citation_ids.yml` maps to `null`, the fetch step prints a notice and
  does nothing. To stop the daily build, delete the `schedule:` trigger in
  `jekyll.yml` (and the "daily build" check in `external-links.yml`, which
  expects one). An API key is optional (docs/operations.md, "Citation counts").
- **Translations.** Leave `languages` at one entry and post no translations;
  the switcher and `hreflang` appear only on a pair.
- **scholar-lens** generates this site's paper posts as pull requests and keeps
  a copy of `_data/post_conventions.yml`. You don't need it; the "scholar-lens"
  sections of docs/operations.md and docs/writing.md are this site's.
- **The write-post skill** (`.claude/skills/write-post/`) drafts this site's
  Korean posts with Claude Code. Delete it, or adapt it; it reads the
  scholar-lens checkout only if one exists (`$SCHOLAR_LENS`, else
  `../scholar-lens`).
- **The weekly link check** (`external-links.yml`) reads the site's origin from
  `url` and the hosts to skip from `script/external-links-ignore.txt`.
- **The secret scan** (`secret-scan.yml`) runs as is on a fork owned by a
  user account. One owned by an organization needs a free gitleaks license
  saved as the repository secret `GITLEAKS_LICENSE`, or the job fails every
  run; get one from gitleaks.io, or delete the workflow. A PR from someone
  else's fork gets no secrets, so its scan fails there even with the license.
- **Dependabot auto-merge** needs "Allow auto-merge" in the repository settings
  and a branch protection rule (or ruleset) on `main` that requires the status
  checks (at least `build` from `jekyll.yml`): without required checks, GitHub
  merges an auto-merge PR at once, before CI has run. Delete
  `.github/workflows/dependabot-auto-merge.yml` to review every update.

## Where the words live

- The site's own words (navigation, footer, labels): the templates in
  `_includes/` and `_layouts/`, in `ui_lang`.
- The words that change with a post's language: `_data/i18n.yml`.
- Section names and their descriptions: the section pages' front matter, which
  also marks each page's language (`lang: en`, the `ui_lang` here).
- A `<title>`'s suffix on a paper post: `title_suffix` in the conventions.
- The date format everywhere: `date_format` in `_config.yml`.

## Check it

Run the gates in [operations.md](operations.md#checks-before-pushing) before you
push. They work for a project site as written: `script/htmlproofer.sh` checks
the build under `baseurl`, as Pages serves it, so a link that leaves the base
path out fails there. In a post, write links and images root-relative as on a
user site (`/assets/images/x.png`, `/about/`): `_plugins/base_path_links.rb`
adds `baseurl` to them (in `href`, `src`, `srcset` and `poster`, written
lowercase and quoted, as Markdown and plain HTML usually are). To link
another project on the same host (`/<other-repo>/…`), write its full URL:
a root-relative one would get your base path. In a template, prepend
`site.baseurl` yourself. On a
site with no posts, the lint and `validate-site.sh` print a notice and pass;
a section page with no posts shows its empty-state line.
