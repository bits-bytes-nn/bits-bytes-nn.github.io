#!/usr/bin/env bash
# Keeps one open issue per scheduled workflow while it is unhealthy, so a
# problem reaches the owner as a notification rather than waiting in a green
# run's annotations. Run as a workflow's last job, on scheduled runs.
#
#   script/report-health.sh <name> <problem or empty>
#
# A problem opens "Site health: <name>", or comments on it when it is already
# open; none closes it with a comment. Needs GH_TOKEN (issues: write),
# GH_REPO and RUN_URL. A repository with issues turned off skips with a notice.
set -euo pipefail

name="${1:?usage: report-health.sh <name> <problem or empty>}"
problem="${2-}"
title="Site health: $name"
: "${RUN_URL:?RUN_URL is not set}"
: "${GH_REPO:?GH_REPO is not set}"

# A repository with issues turned off (a fork, by default) has nowhere to
# report: say so in the run instead of failing it. Assigned first, so a failed
# request ends the job (set -e) rather than reading as "turned off".
has_issues="$(gh api "repos/$GH_REPO" --jq .has_issues)"
if [ "$has_issues" = false ]; then
  echo "::notice title=Site health::issues are turned off in $GH_REPO, so \"$title\" is not reported${problem:+: $problem}"
  exit 0
fi

# Exact title match: the search is fuzzy.
open_issue="$(gh issue list --state open --search "in:title \"$title\"" --json number,title \
  --jq "map(select(.title == \"$title\")) | first | .number // empty")"

if [ -n "$problem" ]; then
  body="$problem"$'\n\n'"Run: $RUN_URL"
  if [ -n "$open_issue" ]; then
    gh issue comment "$open_issue" --body "$body"
  else
    gh issue create --title "$title" --body "$body"
  fi
elif [ -n "$open_issue" ]; then
  gh issue close "$open_issue" --comment "Healthy again: $RUN_URL"
fi
