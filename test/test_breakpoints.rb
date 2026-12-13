# frozen_string_literal: true
#
# The tablet breakpoint is $tablet in _sass/base/_variables.scss. Markup the
# stylesheet cannot reach writes it as a literal: an image's `sizes`, an
# inline <noscript> style, and the matchMedia calls that set the first paint
# (the contents' and the menu's state). Each must be $tablet, as
# `min-width: $tablet` or `max-width: $tablet - 1`, or the two disagree
# between 767 and 768 pixels.

require "minitest/autorun"

class TestBreakpoints < Minitest::Test
  ROOT = File.expand_path("..", __dir__)
  # GLightbox's own breakpoint, not the site's.
  OWN = ["js/main.js", /var narrow = window\.matchMedia\('\(max-width: 768px\)'\)/].freeze

  def tablet
    File.read(File.join(ROOT, "_sass/base/_variables.scss"))[/^\$tablet:\s*(\d+)px/, 1].to_i
  end

  def test_every_literal_breakpoint_is_tablet
    files = Dir[File.join(ROOT, "{_includes,_layouts,js}/**/*.{html,js}")] + Dir[File.join(ROOT, "*.{html,md}")]
    found = files.flat_map do |file|
      File.readlines(file).each_with_index.flat_map do |line, i|
        next [] if file.end_with?(OWN[0]) && line.match?(OWN[1])

        line.scan(/\((min|max)-width:\s*(\d+)px\)/).map { |kind, px| [file.delete_prefix("#{ROOT}/"), i + 1, kind, px.to_i] }
      end
    end
    refute_empty found, "no breakpoints found: the pattern no longer matches the markup"
    found.each do |file, line, kind, px|
      want = kind == "min" ? tablet : tablet - 1
      assert_equal want, px, "#{file}:#{line}: (#{kind}-width: #{px}px) is not $tablet (#{tablet}px)"
    end
  end
end
