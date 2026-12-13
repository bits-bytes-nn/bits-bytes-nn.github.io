# frozen_string_literal: true
#
# Liquid filter: {{ tag | label }} → the tag or category as a reader sees it.
#
# Tags and categories are written with hyphens (`Grouped-Query-Attention`), as
# their URLs, anchors and the post conventions use them, and shown with spaces.
# Every page that shows one, and search.json, uses this one rule.
module LabelFilter
  def label(input)
    input.to_s.tr("-", " ")
  end
end

# Guarded so test/ can require this file without Liquid loaded.
Liquid::Template.register_filter(LabelFilter) if defined?(Liquid::Template)
