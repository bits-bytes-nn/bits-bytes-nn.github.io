# frozen_string_literal: true
#
# script/report-health.sh against a stub `gh` on PATH, which logs its
# arguments and answers from the environment: what it opens, comments on or
# closes, and when it reports nothing.

require "minitest/autorun"
require "json"
require "open3"
require "tmpdir"

class TestReportHealth < Minitest::Test
  SCRIPT = File.expand_path("../script/report-health.sh", __dir__)
  TITLE = "Site health: daily build"

  # STUB_HAS_ISSUES: the `gh api` answer, or "fail" for a failed request.
  # STUB_ISSUES: the open issues `gh issue list` finds, as JSON; the stub
  # applies the script's own --jq filter to them (with jq), so the exact-title
  # match is what is tested, not a canned number.
  STUB = <<~'SH'
    #!/usr/bin/env bash
    echo "$*" >> "$STUB_LOG"
    case "$1 $2" in
      "api repos/"*) [ "$STUB_HAS_ISSUES" = fail ] && { echo "HTTP 502" >&2; exit 1; }; echo "$STUB_HAS_ISSUES" ;;
      "issue list")
        filter=""
        while [ $# -gt 0 ]; do [ "$1" = --jq ] && filter="$2"; shift; done
        [ -n "$filter" ] || { echo "no --jq filter" >&2; exit 2; }
        printf '%s' "$STUB_ISSUES" | jq -r "$filter" ;;
    esac
  SH

  def report(problem, has_issues: "true", open: [])
    skip "jq is not installed" unless system("command -v jq >/dev/null")
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "gh"), STUB)
      File.chmod(0o755, File.join(dir, "gh"))
      log = File.join(dir, "log")
      File.write(log, "")
      env = { "PATH" => "#{dir}:#{ENV.fetch("PATH")}", "STUB_LOG" => log, "STUB_HAS_ISSUES" => has_issues,
              "STUB_ISSUES" => JSON.generate(open), "GH_REPO" => "o/r", "RUN_URL" => "https://example.org/run" }
      out, status = Open3.capture2e(env, "bash", SCRIPT, "daily build", problem)
      [status.exitstatus, out, File.readlines(log, chomp: true)]
    end
  end

  def called?(calls, prefix) = calls.any? { |c| c.start_with?(prefix) }

  def test_a_problem_opens_an_issue_or_comments_on_the_open_one
    status, out, calls = report("broke")
    assert_equal 0, status, out
    assert called?(calls, "issue create --title #{TITLE}"), calls.inspect
    # Only the exact title counts: the search is fuzzy, and finds look-alikes.
    status, out, calls = report("broke", open: [{ number: 3, title: "#{TITLE} (old)" }, { number: 7, title: TITLE }])
    assert_equal 0, status, out
    assert called?(calls, "issue comment 7"), calls.inspect
    refute called?(calls, "issue create"), calls.inspect
  end

  def test_healthy_closes_the_open_issue_and_otherwise_does_nothing
    status, out, calls = report("", open: [{ number: 7, title: TITLE }])
    assert_equal 0, status, out
    assert called?(calls, "issue close 7"), calls.inspect
    status, _, calls = report("", open: [{ number: 3, title: "Site health: weekly checks" }])
    assert_equal 0, status
    refute called?(calls, "issue close"), calls.inspect
    refute called?(calls, "issue create"), calls.inspect
  end

  # A fork: issues turned off, so a notice and no issue call.
  def test_issues_turned_off_is_a_notice
    status, out, calls = report("broke", has_issues: "false")
    assert_equal 0, status
    assert_match(/::notice.*issues are turned off in o\/r/, out)
    assert called?(calls, "api repos/o/r"), calls.inspect
    refute called?(calls, "issue"), calls.inspect
  end

  # A failed request is not "turned off": the job fails where someone sees it.
  def test_a_failed_api_request_fails_the_job
    status, out, calls = report("broke", has_issues: "fail")
    refute_equal 0, status
    refute_match(/::notice/, out)
    assert called?(calls, "api repos/o/r --jq .has_issues"), calls.inspect
    refute called?(calls, "issue"), calls.inspect
  end
end
