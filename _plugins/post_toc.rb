# frozen_string_literal: true
#
# Liquid filter: {{ content | post_toc }} → the post's table of contents, one
# { "id", "text", "num", "children" } per <h2 id> in the rendered body. When
# the h2s alone list fewer than SHORT entries, the h3s come too, as each h2's
# `children`: a long post in two to four parts (RAPTOR's two, Llama 2's three
# over 47 h3s) still gets a contents list worth opening. Empty when there are
# fewer than MIN entries in all: too short to need one, and _layouts/post.html
# shows none.
#
# Built at build time, so the list is in the first paint (filled by a script it
# would push the article down) and there without JavaScript.
#
# `text` stays HTML (tags stripped, entities kept), so a heading that names a
# tag ("&lt;think&gt; 토큰") renders as written. `num` is the item's number, or
# nil when most headings number themselves ("1. 배경"), which would otherwise
# read "2 1. 배경". A lone "1. …" among plain headings keeps the numbers.
module PostTocFilter
  HEADING = %r{<h([23])\b[^>]*\sid="([^"]+)"[^>]*>(.*?)</h\1>}m.freeze
  SELF_NUMBERED = /\A\s*\d+[.)]\s/.freeze
  MIN = 3
  SHORT = 5
  # The most links a list starts open with on a wide screen (a phone starts
  # every one closed). Open, the list is between the header and the article:
  # Llama 2's 50 pushed the article 1,500px down. Of the 43 posts the h2-only
  # lists run 3 to 17 links (QLoRA) and the ones with h3s 21 to 50, so 20
  # keeps the first open, a glance at the sections, and closes the second.
  OPEN_MAX = 20

  def post_toc(html)
    heads = html.to_s.scan(HEADING).map { |level, id, inner| [level.to_i, id, inner.gsub(/<[^>]+>/, "").strip] }
    top = heads.select { |level, _, _| level == 2 }
    heads = top if top.size >= SHORT
    # An h3 before the first h2 has no section to sit under: list it as one.
    first_h2 = heads.index { |level, _, _| level == 2 } || heads.size
    heads = heads.each_with_index.map { |(level, id, text), i| [i < first_h2 ? 2 : level, id, text] }
    # Numbers count h2s only: with h3s among them, "1 … 14" would number sections
    # and their parts alike, so the list goes unnumbered and the h3s indented.
    unnumbered = heads.count { |_, _, text| text.match?(SELF_NUMBERED) } > heads.size / 2.0 ||
                 heads.any? { |level, _, _| level == 3 }
    return [] if heads.size < MIN

    heads.each_with_index.each_with_object([]) do |((level, id, text), i), toc|
      entry = { "id" => id, "text" => text, "num" => (unnumbered ? nil : i + 1), "children" => [] }
      level == 3 ? toc.last["children"] << entry : toc << entry
    end
  end

  # {{ toc | toc_links }}: the links in a post_toc list, its entries and theirs.
  def toc_links(toc)
    Array(toc).sum { |entry| 1 + Array(entry["children"]).size }
  end

  # {{ toc | toc_open }}: whether the list starts open on a wide screen.
  def toc_open(toc)
    toc_links(toc) <= OPEN_MAX
  end
end

# Guarded so test/ can require this file without Liquid loaded.
Liquid::Template.register_filter(PostTocFilter) if defined?(Liquid::Template)
