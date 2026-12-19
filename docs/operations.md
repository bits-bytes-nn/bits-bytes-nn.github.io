# Operations

Checking a change, how it deploys, recovering when it doesn't, and keeping the
site visible in search. For writing posts see [writing.md](writing.md); for how
the build works see [architecture.md](architecture.md).

- [Checks before pushing](#checks-before-pushing)
- [CI and deploy](#ci-and-deploy)
- [Site health issues](#site-health-issues)
- [When a deploy fails](#when-a-deploy-fails)
- [Published URLs](#published-urls)
- [scholar-lens](#scholar-lens)
- [Search Console](#search-console)
- [Troubleshooting](#troubleshooting)

## Checks before pushing

The gates CI runs, in its order; this is the one list of them. Build to a
throwaway directory, not `_site/` (see [Troubleshooting](#troubleshooting)):

```bash
bundle exec ruby test/run_all.rb                            # plugins, scripts and config, unit-tested
node --test 'test/js/*.test.js'                             # js/search.js and js/citations.js logic
ruby script/lint-posts.rb                                   # post sources follow the conventions
bundle exec jekyll build --strict-front-matter \
  --destination /tmp/site-verify                            # builds clean
script/htmlproofer.sh /tmp/site-verify --disable-external \
  --allow-hash-href --no-ignore-empty-alt                   # internal links, images, anchors, https, alt text
script/validate-site.sh /tmp/site-verify                    # sitemap, feed, metadata, JSON-LD, plugin output
shellcheck script/*.sh && actionlint .github/workflows/*.yml   # workflow-lint.yml
gitleaks git --redact .                                     # secret-scan.yml: no secret in any commit
```

- `test/` covers the pure logic in `_plugins/` (one file per plugin), the
  scripts, `_config.yml` and the write-post skill's precheck; the plugins guard their Jekyll registrations behind
  `defined?`, so the tests load them without a site. **A change in `_plugins/` changes every page**, so add a test case first.
- `script/htmlproofer.sh` checks the site the way Pages serves it. For a site
  built under a base path (a project site; `BASE_PATH` when set, else
  `baseurl` in `_config.yml`) it copies the build to `<tmp>/<base path>/` and
  checks that, so a link without the base path fails as it would 404 live. For
  a user site like this one it checks the build in place. Build with a
  `--baseurl` other than the config's? Pass the same value as `BASE_PATH` to
  it and to `validate-site.sh`.
- CI also fetches the citation counts before the build (see
  [Citation counts](#citation-counts)), passes the Pages base path as
  `BASE_PATH`, and sets `CHECK_LIVE_SITEMAP=1` (see
  [Published URLs](#published-urls)).
- `validate-site.sh` runs `script/check-plugin-output.rb`, which parses every
  built page and holds the output to the rules its header lists; each check
  must find what it checks (a JSON-LD block, a post link), so an edit that
  makes it find nothing fails rather than passing. Its tests run it on
  `test/fixtures/site-min/`.

## CI and deploy

| Workflow | Runs on | Does |
|---|---|---|
| `jekyll.yml` | PRs to `main`, pushes to `main`, daily 20:41 UTC, manual | tests → node tests → lint → citation counts → production build → htmlproofer → validate-site; on `main` only, deploys to GitHub Pages (the daily run refreshes the citation counts). A scheduled run reports to a [health issue](#site-health-issues) |
| `workflow-lint.yml` | PRs and pushes to `main`, manual | actionlint and shellcheck |
| `secret-scan.yml` | PRs and pushes to `main`, Mondays, manual | gitleaks over a PR's commits (its first 30) or a push's; the Monday and manual runs scan every commit (not a merge's own changes) |
| `external-links.yml` | Mondays, manual | htmlproofer with external links on (a failing check runs once more a minute later), and that the daily build succeeded in the last three days; reports to a health issue, blocks nothing |
| Dependabot | weekly, a release at least 3 days old | PRs for GitHub Actions and gems |
| `dependabot-auto-merge.yml` | Dependabot PRs | turns on auto-merge for a grouped minor or patch update, which merges once the required checks pass; majors and security updates wait for review. Needs "Allow auto-merge" in the repository settings |

- The production build (`JEKYLL_ENV=production`) is the only one that loads
  Google Analytics.
- Permissions are per job: the workflow default is `contents: read`, and only
  `deploy` holds Pages write and the OIDC token. Actions are pinned to commit
  SHAs.
- `jekyll.yml` runs are grouped per ref: a new commit cancels the PR's previous
  run, and a started `main` run always finishes. `workflow-lint.yml` cancels
  any superseded run, and `secret-scan.yml` a superseded PR run (a push's run
  scans only its own commits, so each one finishes); `external-links.yml` queues a
  second run behind the first, so the two never report at once.
- `external-links.yml` ignores 403/429/999 (bot walls and rate limits), the
  site's own origin (`url` in `_config.yml`), and the hosts listed in
  `script/external-links-ignore.txt`, which fail any scripted request while
  working in a browser; the file says why for each.

## Citation counts

`script/fetch-citations.rb` runs in every `jekyll.yml` run, before the build
(how it works: docs/architecture.md, "Citation counts").

- **A run's warnings** ("Citation counts" annotations) say when Semantic
  Scholar did not answer and which counts were kept, or which papers have no
  count. They block nothing. A 429 now and then is normal, key or not.
- **An API key**, for a higher rate limit: request one from Semantic Scholar
  and save it as the repository secret `SEMANTIC_SCHOLAR_API_KEY`. A key the
  API refuses is an error: an annotation, the run summary and, on a scheduled
  run, a [health issue](#site-health-issues). The run then asks without the
  key; renew or delete the secret.
- **Counts kept from the live site** for more than 7 days, because every
  fetch failed, are an error the same way.
- **A paper with no count, or the wrong one**: find its record on
  semanticscholar.org and add `<paper_doi>: <paperId>` to
  `_data/citation_ids.yml`. Check the paperId answers first
  (`https://api.semanticscholar.org/graph/v1/paper/<paperId>?fields=citationCount`):
  some records on the website are not in the API. For a paper the API lacks
  altogether, `<paper_doi>: null` stops the build and the browser asking.
- **Counts in a local build**: run `bundle exec ruby script/fetch-citations.rb`
  before `jekyll build`; `_data/citations.json` is not in Git. A run that gets
  no answer writes the live site's counts instead, or, offline, leaves the
  file as it was.
- **The daily run stopped**: GitHub turns every schedule off after 60 days
  without a commit to `main`; merged Dependabot updates are what keep it
  active. Turn both workflows back on under Actions. A daily build that fails
  or stops firing while the repository is active is reported by the weekly
  check (no successful scheduled build in three days).

## Site health issues

A scheduled or manual run has nobody watching it, so its last job
(`script/report-health.sh`) keeps one issue open per workflow while something
is wrong: "Site health: daily build" when the build or deploy failed or the
citation fetch reported an error, and "Site health: weekly checks" when a link
is dead or the daily build has not succeeded in three days. A repeat adds a
comment with the run's link; the next healthy run closes the issue. Push and PR
runs never open one; they fail where someone sees them. In a repository with
issues turned off (a fork, by default) the job skips with a notice in the run.

An update `dependabot-auto-merge.yml` merges starts no push run (GitHub starts
no workflow for its own token's events), so it deploys with the next daily
build.

To work one: open the run linked in the latest comment, fix the cause (a dead
link in a post, a renewed secret), and let the next scheduled run close it, or
run the workflow manually (Actions → Run workflow), which reports too.

## When a deploy fails

GitHub Pages keeps serving the last good deploy, so a failure leaves the live
site unchanged and `main` red.

1. Open the failed run in Actions. It is almost always htmlproofer or
   validate-site, and the log names the link, image or page.
2. Fix it in a PR; merging deploys.
3. For a failure that was not the change's fault (a runner or Pages outage),
   re-run the job, or run the workflow manually on `main` (Actions → "Build
   and deploy Jekyll site to GitHub Pages" → Run workflow).

## Published URLs

Every URL a post has been published under is in `script/published-urls.txt`,
and `check-plugin-output.rb` (in `validate-site.sh`) fails when one is no longer built (a renamed post, a
changed date or category, a lost redirect stub). CI also checks every post URL in
the live `sitemap.xml` (`CHECK_LIVE_SITEMAP` in `jekyll.yml`), so a post is
protected from its first deploy even if nobody records it; when the live
sitemap cannot be fetched, that part is skipped with a warning.

A new fork starts with this site's list: empty it down to its header (the
lines before the first URL) and set `url` in `_config.yml` to the fork's own
site, or the check fails on every one of this site's posts and says so.

Record new URLs to the list after a post merges, and again after a move (the
new URL alongside the old one in `redirect_from`). `--record` reads the posts
through Jekyll, so no build is needed (the site directory argument is required
but unused, and need not exist), and prints what it added:

```bash
bundle exec ruby script/check-plugin-output.rb _site --record
```

The live-sitemap check takes a sitemap URL ending in `.html` to be a post's
(`permalink` ends in `:output_ext` in `_config.yml`), so a listing page such as
`/page/7/`, which goes when posts do, is not held to it.

### Retiring a post

A deployed post cannot simply be deleted: its URL is in the list and in the
live sitemap, so every CI run fails, and the deploy that would drop it from
the sitemap never happens. Redirect it instead. Delete the post and add its URL
(and any `redirect_from` it had) to `redirect_from` on the page that replaces
it. Prefer a hand-written page, such as its section page
(`paper-reviews.md`), to another post:

```yaml
redirect_from:
  - /paper-reviews/language-models/2024/01/05/old-post.html
```

The stub keeps the URL built, so its entry stays in the list, and inbound links
and search results land on the replacement rather than a 404. A
scholar-lens post is a poor target: regenerating it rewrites its front matter
and can drop the `redirect_from`, and the check then fails on the retired URL.
If you do point it at one, check `redirect_from` after every regeneration.

## scholar-lens

*This site's operations: a fork without scholar-lens skips this section (see
[setup.md](setup.md#optional-features)).*

scholar-lens generates paper reviews, summaries, surveys and tech guides as PRs
here, and keeps a copy of `_data/post_conventions.yml`; its CI fails when the
parsed data of the two differs (a comment-only change does not trip it).

- Changing `post_conventions.yml`: list the changed keys in the PR description,
  then update scholar-lens's `assets/post_conventions.yml` to match.
- A new `script/lint-posts.rb` rule: put the rule and its pass/fail examples in
  the PR description. A rule that is data (word lists, macros) goes in the spec.
- A MathJax macro added to or removed from `head.html`: update
  `math.defined_macros`.
- A hand fix to a generated post: see [writing.md](writing.md#where-posts-come-from).

## Search Console

*This site's operations. A fork verifies its own property and deletes this
site's verification files (see [setup.md](setup.md#files-to-delete-or-empty)).*

The property is the URL prefix `https://bits-bytes-nn.github.io/`, verified by
the `google*.html` file at the site root (`naver*.html` does the same for
Naver). **Don't add either to `exclude` in `_config.yml`**: they must ship at
the root, and excluding them silently drops ownership (crawling and indexing
carry on). `defaults` in `_config.yml` keeps them out of the sitemap. Two sitemaps are submitted:
`sitemap.xml` and `feed.xml` (Google reads an Atom feed as a sitemap; it lists
the newest posts).

**Check a post with URL Inspection**, not with the sitemap rows:

- *URL is unknown to Google* with *No referring sitemaps detected*: Google has
  found the URL neither in a sitemap nor through a link. Use **Request
  indexing**. The quota is about ten a day; start with the posts people search
  for.
- *Excluded by 'noindex' tag* on a URL that should rank: a page or redirect stub
  carries `noindex`. Only pages kept out of the sitemap (search, 404) should, and
  `check-plugin-output.rb` fails a post or stub that does.
- Old `/paper%20reviews/…` URLs are redirect stubs (instant refresh plus
  canonical, no `noindex`). Google reads an instant refresh as a permanent
  redirect, so a recrawled stub should move to "Page with redirect".

**If a sitemap row says "Couldn't fetch"**, check the file first:

```bash
curl -sI  https://bits-bytes-nn.github.io/sitemap.xml   # expect 200, application/xml
curl -sS  https://bits-bytes-nn.github.io/sitemap.xml -o /tmp/s.xml && \
  ruby -rrexml/document -e 'REXML::Document.new(File.read("/tmp/s.xml")); puts "well-formed"'
curl -sS  https://bits-bytes-nn.github.io/robots.txt     # names the sitemap
```

If it passes, and URL Inspection's live test on the sitemap says "URL is
available to Google", no change to the file will help. The status means Google
has not fetched it yet: its scheduling, common on `*.github.io` properties.
Resubmit after a large URL change and rely on Request indexing meanwhile. The
only change reported to get it fetched is a custom domain verified as a Domain
property, which moves every URL and is a decision of its own.

## Troubleshooting

- **A check reports something impossible: look for a running `jekyll serve`
  first** (`ps aux | grep '[j]ekyll serve'`). It rewrites `_site/` behind you,
  forces `site.url` to `http://localhost:4000` (every sitemap URL looks wrong),
  and keeps the `_config.yml` it started with, so later `exclude` entries don't
  apply. Building to another destination avoids all three.
- **`_config.yml` changes don't show locally:** restart `jekyll serve`.
- **Sass prints a deprecation warning after a gem update:** Dart Sass
  (`sass-embedded`) warns about a feature releases before it removes it, and
  the build otherwise prints none. Migrate the source as the warning's link
  describes rather than silencing it in `_config.yml`.
- **Search Console lost ownership:** the verification files were excluded or
  removed (see [Search Console](#search-console)).
- **Diagram text renders in a plain font:** see
  [writing.md](writing.md#images-and-diagrams).
- More build-level traps (dark-mode text, anchors, Sass in inline `<style>`) are
  in [architecture.md](architecture.md#pitfalls).
