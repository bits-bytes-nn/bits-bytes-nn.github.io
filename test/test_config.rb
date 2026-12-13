# frozen_string_literal: true
#
# The _config.yml invariants nothing in the built site shows.

require "minitest/autorun"
require "yaml"

class TestConfig < Minitest::Test
  CONFIG = YAML.safe_load_file(File.expand_path("../_config.yml", __dir__))

  # Post permalinks embed :year/:month/:day and front-matter dates carry no
  # offset, so an unset `timezone` resolves them in the build machine's
  # timezone: a build from KST instead of CI's UTC moves afternoon-dated posts
  # a day.
  def test_pins_a_timezone
    refute_empty CONFIG["timezone"].to_s.strip, "_config.yml sets no timezone; post URLs depend on the build machine"
  end

  # feed.xml takes each entry's <author> from the site's `author`; posts may
  # not set their own (forbidden_keys, script/lint-posts.rb).
  def test_names_the_author
    refute_empty CONFIG["author"].to_s.strip, "_config.yml sets no author:, so every feed entry ships an empty <author>"
  end

  # A post without `lang` is in the site's language; the conventions (and the
  # lint's title_suffix) take it to be the first of `languages`.
  def test_site_language_is_the_conventions_first
    spec = YAML.safe_load_file(File.expand_path("../_data/post_conventions.yml", __dir__))
    assert_equal spec["languages"].first, CONFIG["lang"]
  end

  # The sitemap, robots.txt and canonical checks hold URLs to `url`.
  def test_url_is_an_https_origin
    assert_match %r{\Ahttps://[^/\s]+\z}, CONFIG["url"].to_s, "_config.yml url: must be https://host, no trailing slash"
  end
end
