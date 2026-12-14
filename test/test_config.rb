# frozen_string_literal: true
#
# The _config.yml invariants nothing in the built site shows.

require "minitest/autorun"
require "yaml"

class TestConfig < Minitest::Test
  CONFIG = YAML.safe_load_file(File.expand_path("../_config.yml", __dir__))
  SPEC = YAML.safe_load_file(File.expand_path("../_data/post_conventions.yml", __dir__))

  # Post permalinks embed :year/:month/:day and front-matter dates carry no
  # offset, so an unset `timezone` resolves them in the build machine's
  # timezone: a build in UTC+9 instead of CI's UTC moves afternoon-dated posts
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
    langs = Array(SPEC["languages"])
    assert_equal langs.first, CONFIG["lang"] unless langs.empty?
  end

  # head.html, the language switcher and js/main.js read these for a page in
  # each listed language (and the site's); a missing one ships an empty label.
  I18N_KEYS = %w[locale read_in image_viewer code_block table equation inline_equation].freeze
  COUNTED_KEYS = %w[code_block table equation inline_equation].freeze

  def test_every_language_has_its_words
    file = File.expand_path("../_data/i18n.yml", __dir__)
    assert File.file?(file), "_data/i18n.yml is missing; it holds the words for each language in languages"
    i18n = YAML.safe_load_file(file)
    assert_kind_of Hash, i18n, "_data/i18n.yml is empty; give each language in languages its words"
    (Array(SPEC["languages"]) | [CONFIG["lang"]]).each do |lang|
      words = i18n[lang]
      assert_kind_of Hash, words, "_data/i18n.yml has no entry for #{lang}"
      missing = I18N_KEYS.reject { |k| words[k].is_a?(String) && !words[k].strip.empty? }
      assert_empty missing, "_data/i18n.yml #{lang}: missing #{missing.join(", ")}"
      # The labels of numbered boxes: js/main.js and head.html put the number at {n}.
      unnumbered = COUNTED_KEYS.reject { |k| words[k].include?("{n}") }
      assert_empty unnumbered, "_data/i18n.yml #{lang}: #{unnumbered.join(", ")} need {n} where the number goes"
    end
    x = i18n["x_default"]
    assert_includes Array(SPEC["languages"]), x, "_data/i18n.yml x_default #{x} is not in languages" if x
  end

  # The sitemap, robots.txt and canonical checks hold URLs to `url`.
  def test_url_is_an_https_origin
    assert_match %r{\Ahttps://[^/\s]+\z}, CONFIG["url"].to_s, "_config.yml url: must be https://host, no trailing slash"
  end
end
