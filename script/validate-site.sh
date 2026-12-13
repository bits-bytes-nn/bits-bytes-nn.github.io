#!/usr/bin/env bash
#
# Post-build checks on _site/ that htmlproofer does not cover.
#
# htmlproofer validates links, images and HTML structure. It says nothing about
# whether the site is *discoverable* (sitemap, feed, descriptions, titles,
# canonicals, JSON-LD) or whether each _plugins/ hook left its mark. All of that
# is script/check-plugin-output.rb, one walk over the parsed pages; its header
# lists the checks. The config-only invariants (timezone, author) are unit
# tests: test/test_config.rb.
#
# Usage: script/validate-site.sh [site_dir]   (default: _site)
# BASE_PATH and CHECK_LIVE_SITEMAP pass through to the Ruby check.

set -euo pipefail

SITE="${1:-_site}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "$SITE" ]; then
  echo "no such directory: $SITE" >&2
  exit 1
fi
SITE=$(cd "$SITE" && pwd) # the check runs from $ROOT

echo "Validating $SITE"
cd "$ROOT"
exec bundle exec ruby script/check-plugin-output.rb "$SITE"
