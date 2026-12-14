#!/usr/bin/env bash
# htmlproofer on a built site, served the way Pages serves it.
#
#   script/htmlproofer.sh <site_dir> [htmlproofer flags...]
#
# A project site (served under /<repo>) builds every internal link as
# /<repo>/.... htmlproofer resolves a root-relative link against the directory
# it checks, so this copies the site to <tmp>/<repo>/ and checks <tmp>: a link
# with the base path finds its file, and one without it (/about/, which 404s
# on Pages) fails, as it would live. The base path is BASE_PATH when set (CI's
# Pages base path), else `baseurl` in _config.yml. With none (a user site,
# like this one) the site is checked where it is.
set -euo pipefail

site="${1:?usage: htmlproofer.sh <site_dir> [htmlproofer flags...]}"
shift
site="$(cd "$site" && pwd)" # htmlproofer runs from the repository root
root="$(cd "$(dirname "$0")/.." && pwd)"

if [ -n "${BASE_PATH+set}" ]; then
  base="$BASE_PATH"
else
  base="$(cd "$root" && ruby -rdate -ryaml -e 'print YAML.safe_load_file("_config.yml", permitted_classes: [Date], aliases: true)["baseurl"].to_s')"
fi
# "/repo", whether written "repo", "/repo" or "/repo/".
base="${base%/}"
if [ -n "$base" ] && [ "${base#/}" = "$base" ]; then
  base="/$base"
fi

cd "$root"
if [ -z "$base" ]; then
  exec bundle exec htmlproofer "$site" "$@"
fi

served="$(mktemp -d)"
trap 'rm -rf "$served"' EXIT
mkdir -p "$served$(dirname "$base")"
cp -R "$site" "$served$base"
bundle exec htmlproofer "$served" "$@"
