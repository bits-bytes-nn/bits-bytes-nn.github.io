#!/usr/bin/env bash
# htmlproofer on a built site, with the base path stripped from its links.
#
#   script/htmlproofer.sh <site_dir> [htmlproofer flags...]
#
# A project site (served under /<repo>) builds every internal link as
# /<repo>/..., which htmlproofer looks for under <site_dir>/<repo>/ and does
# not find. This adds --swap-urls "^<base path>:" for the base path the site
# was built with: BASE_PATH when set (CI's Pages base path), else `baseurl` in
# _config.yml. With none (a user site, like this one) it adds nothing.
set -euo pipefail

site="${1:?usage: htmlproofer.sh <site_dir> [htmlproofer flags...]}"
shift
site="$(cd "$site" && pwd)" # htmlproofer runs from the repository root
root="$(cd "$(dirname "$0")/.." && pwd)"

if [ -n "${BASE_PATH+set}" ]; then
  base="$BASE_PATH"
else
  base="$(cd "$root" && ruby -rdate -ryaml -e 'print YAML.safe_load_file("_config.yml", permitted_classes: [Date])["baseurl"].to_s')"
fi
base="${base%/}"

swap=()
if [ -n "$base" ]; then
  swap=(--swap-urls "^$(ruby -e 'print Regexp.escape(ARGV[0])' "$base"):")
fi
cd "$root"
exec bundle exec htmlproofer "$site" "$@" ${swap[@]+"${swap[@]}"}
