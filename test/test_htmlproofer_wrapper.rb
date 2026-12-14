# frozen_string_literal: true
#
# script/htmlproofer.sh, run from a copy beside a test _config.yml with a stub
# `bundle` on PATH that prints the arguments it was given: the base path it
# strips, from BASE_PATH or `baseurl`, and none on a user site.

require "minitest/autorun"
require "open3"
require "tmpdir"
require "fileutils"

class TestHtmlprooferWrapper < Minitest::Test
  SCRIPT = File.expand_path("../script/htmlproofer.sh", __dir__)

  def proof(baseurl, env = {})
    Dir.mktmpdir do |dir|
      FileUtils.mkdir_p(File.join(dir, "script"))
      FileUtils.mkdir_p(File.join(dir, "site"))
      FileUtils.mkdir_p(File.join(dir, "bin"))
      FileUtils.cp(SCRIPT, File.join(dir, "script"))
      File.write(File.join(dir, "_config.yml"), "baseurl: #{baseurl.inspect}\nlegacy: 2026-10-11\n")
      File.write(File.join(dir, "bin/bundle"), "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
      File.chmod(0o755, File.join(dir, "bin/bundle"))
      out, status = Open3.capture2e({ "PATH" => "#{dir}/bin:#{ENV.fetch("PATH")}" }.merge(env),
                                    "bash", File.join(dir, "script/htmlproofer.sh"), File.join(dir, "site"), "--disable-external")
      assert status.success?, out
      args = out.lines(chomp: true)
      assert_equal %w[exec htmlproofer], args.first(2)
      assert_equal File.realpath(File.join(dir, "site")), File.realpath(args[2])
      args.drop(3)
    end
  end

  def test_a_user_site_gets_no_swap
    assert_equal ["--disable-external"], proof("")
  end

  def test_a_project_site_strips_its_baseurl
    assert_equal ["--disable-external", "--swap-urls", "^/myblog:"], proof("/myblog")
    assert_equal ["--disable-external", "--swap-urls", "^/myblog:"], proof("/myblog/")
  end

  # CI passes the Pages base path; it wins over the config, empty included.
  def test_base_path_overrides_the_config
    assert_equal ["--disable-external", "--swap-urls", "^/repo:"], proof("", "BASE_PATH" => "/repo")
    assert_equal ["--disable-external"], proof("/myblog", "BASE_PATH" => "")
  end

  def test_a_base_path_is_escaped_as_a_pattern
    assert_equal ["--disable-external", "--swap-urls", "^/my\\.blog:"], proof("/my.blog")
  end
end
