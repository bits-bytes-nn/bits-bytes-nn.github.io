# frozen_string_literal: true
#
# script/htmlproofer.sh, run from a copy beside a test _config.yml with a stub
# `bundle` on PATH that prints its arguments and what the checked directory
# holds: the site itself on a user site, and a copy under the base path (from
# BASE_PATH or `baseurl`), removed afterwards, on a project site.

require "minitest/autorun"
require "open3"
require "tmpdir"
require "fileutils"

class TestHtmlprooferWrapper < Minitest::Test
  SCRIPT = File.expand_path("../script/htmlproofer.sh", __dir__)
  # Arguments, one per line, then "files:" and every file under the checked
  # directory, relative to it; exits with STUB_STATUS.
  STUB = <<~'SH'
    #!/usr/bin/env bash
    printf '%s\n' "$@"
    echo "files:"
    (cd "$3" && find . -type f | sort)
    exit "${STUB_STATUS:-0}"
  SH

  Run = Struct.new(:status, :args, :checked, :files, :out)

  def proof(baseurl, env = {})
    Dir.mktmpdir do |dir|
      %w[script site/about bin].each { |d| FileUtils.mkdir_p(File.join(dir, d)) }
      FileUtils.cp(SCRIPT, File.join(dir, "script"))
      File.write(File.join(dir, "site/about/index.html"), "<html></html>")
      File.write(File.join(dir, "_config.yml"), "baseurl: #{baseurl.inspect}\nday: 2026-10-11\nbase: &b x\nalias: *b\n")
      File.write(File.join(dir, "bin/bundle"), STUB)
      File.chmod(0o755, File.join(dir, "bin/bundle"))
      out, status = Open3.capture2e({ "PATH" => "#{dir}/bin:#{ENV.fetch("PATH")}" }.merge(env),
                                    "bash", File.join(dir, "script/htmlproofer.sh"), File.join(dir, "site"), "--disable-external")
      lines = out.lines(chomp: true)
      args, files = lines.slice_after("files:").to_a
      assert_equal %w[exec htmlproofer], args.first(2), out
      checked = args[2]
      refute File.exist?(checked), "the copy at #{checked} was not removed" unless File.realpath(File.dirname(checked)) == File.realpath(dir)
      Run.new(status.exitstatus, args[3..-2], checked, files.to_a, out)
    end
  end

  # A user site (this one): checked in place, flags as given.
  def test_a_user_site_is_checked_where_it_is
    run = proof("")
    assert_equal 0, run.status, run.out
    assert_equal ["--disable-external"], run.args
    assert_equal "site", File.basename(run.checked)
    assert_equal ["./about/index.html"], run.files
  end

  # A project site: the copy sits under the base path, so /myblog/about/ finds
  # its file and an unprefixed /about/ does not. No --swap-urls.
  def test_a_project_site_is_checked_under_its_base_path
    %w[/myblog /myblog/ myblog myblog/ /my.blog].each do |base|
      run = proof(base)
      assert_equal 0, run.status, run.out
      assert_equal ["--disable-external"], run.args
      assert_equal ["./#{base.delete("/")}/about/index.html"], run.files, base
    end
    assert_equal ["./a/b/about/index.html"], proof("/a/b").files
  end

  # CI passes the Pages base path; it wins over the config, empty included.
  def test_base_path_overrides_the_config
    assert_equal ["./repo/about/index.html"], proof("", "BASE_PATH" => "/repo").files
    assert_equal ["./repo/about/index.html"], proof("", "BASE_PATH" => "repo/").files
    assert_equal ["./about/index.html"], proof("/myblog", "BASE_PATH" => "").files
  end

  # htmlproofer's failure is the script's, and the copy is still removed.
  def test_a_failure_is_passed_on
    assert_equal 1, proof("/myblog", "STUB_STATUS" => "1").status
    assert_equal 1, proof("", "STUB_STATUS" => "1").status
  end
end
