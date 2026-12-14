# frozen_string_literal: true
#
# script/report-health.sh against a stub `gh` on PATH, which logs its
# arguments and answers from the environment: what it opens, comments on or
# closes, and when it reports nothing.

require "minitest/autorun"
require "open3"
require "tmpdir"

class TestReportHealth < Minitest::Test
  SCRIPT = File.expand_path("../script/report-health.sh", __dir__)

  # STUB_HAS_ISSUES: the `gh api` answer, or "fail" for a failed request;
  # STUB_OPEN: the open issue's number, or empty.
  STUB = <<~SH
    #!/usr/bin/env bash
    echo "$*" >> "$STUB_LOG"
    case "$1 $2" in
      "api repos/"*) [ "$STUB_HAS_ISSUES" = fail ] && { echo "HTTP 502" >&2; exit 1; }; echo "$STUB_HAS_ISSUES" ;;
      "issue list") echo "${STUB_OPEN-}" ;;
    esac
  SH

  def report(problem, has_issues: "true", open: "")
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "gh"), STUB)
      File.chmod(0o755, File.join(dir, "gh"))
      log = File.join(dir, "log")
      File.write(log, "")
      env = { "PATH" => "#{dir}:#{ENV.fetch("PATH")}", "STUB_LOG" => log, "STUB_HAS_ISSUES" => has_issues,
              "STUB_OPEN" => open, "GH_REPO" => "o/r", "RUN_URL" => "https://example.org/run" }
      out, status = Open3.capture2e(env, "bash", SCRIPT, "daily build", problem)
      [status.exitstatus, out, File.readlines(log, chomp: true)]
    end
  end

  def test_a_problem_opens_an_issue_or_comments_on_the_open_one
    _, _, calls = report("broke")
    assert(calls.any? { |c| c.start_with?("issue create --title Site health: daily build") }, calls.inspect)
    _, _, calls = report("broke", open: "7")
    assert(calls.any? { |c| c.start_with?("issue comment 7") }, calls.inspect)
  end

  def test_healthy_closes_the_open_issue_and_otherwise_does_nothing
    assert(report("", open: "7")[2].any? { |c| c.start_with?("issue close 7") })
    refute(report("")[2].any? { |c| c.start_with?("issue close", "issue create") })
  end

  # A fork: issues turned off, so a notice and no issue call.
  def test_issues_turned_off_is_a_notice
    status, out, calls = report("broke", has_issues: "false")
    assert_equal 0, status
    assert_match(/::notice.*issues are turned off in o\/r/, out)
    refute(calls.any? { |c| c.start_with?("issue") })
  end

  # A failed request is not "turned off": the job fails where someone sees it.
  def test_a_failed_api_request_fails_the_job
    status, out, calls = report("broke", has_issues: "fail")
    refute_equal 0, status
    refute_match(/::notice/, out)
    refute(calls.any? { |c| c.start_with?("issue") })
  end
end
