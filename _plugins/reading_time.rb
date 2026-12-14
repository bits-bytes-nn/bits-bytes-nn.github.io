# frozen_string_literal: true
#
# Liquid filter: {{ content | reading_time }} → estimated minutes (integer).
#
# Mixed Korean/English aware. Jekyll's built-in number_of_words counts each CJK
# glyph as a word, which wildly overcounts Korean posts (a 22k-char post came out
# at 116 min). Here CJK characters are read at ~500/min and Latin words at
# ~220/min, then summed — matching realistic reading speeds for this blog.
#
# Only prose counts. A code block (<pre>) is skimmed, not read word by word, and
# TeX is not words: `\mathbb{E}_{x \sim D}` scanned as six of them put DPO at
# 70 minutes for about 57 of prose. Math is found by search_index.rb's
# delimiters, the one place that knows how kramdown leaves them.
require_relative "search_index"

module ReadingTimeFilter
  CJK = /[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]/.freeze
  CODE_BLOCK = %r{<pre\b[^>]*>.*?</pre>}mi.freeze

  def reading_time(input)
    text = input.to_s.gsub(CODE_BLOCK, " ").gsub(/<[^>]+>/, " ")
    text = text.gsub(SearchIndex::DISPLAY_MATH, " ").gsub(SearchIndex::INLINE_MATH, " ")
    cjk_chars = text.scan(CJK).length
    latin_words = text.gsub(CJK, " ").scan(/[A-Za-z0-9]+/).length
    minutes = (cjk_chars / 500.0) + (latin_words / 220.0)
    [minutes.ceil, 1].max
  end
end

# Guarded so test/ can require this file without Liquid loaded.
Liquid::Template.register_filter(ReadingTimeFilter) if defined?(Liquid::Template)
