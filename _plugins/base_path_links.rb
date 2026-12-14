# frozen_string_literal: true
#
# Puts the site's base path in front of root-relative links and images in a
# post's or page's own content, so `![x](/assets/images/x.png)` and
# `[about](/about/)` work on a project site served under /<repo>.
#
# A post cannot write `{{ site.baseurl }}` (the lint forbids Liquid in a
# body), so it writes /assets/... and /about/ as on a user site; templates
# prepend site.baseurl themselves and are not touched (this runs on the
# converted content, before the layout). With no base path (a user site, like
# this one) the content is left as it is, byte for byte.
module BasePathLinks
  # A tag; quoted values may hold ">" (alt="A -> B"). Code is escaped by then
  # (&lt;a href=…), so an example in a code block is no tag.
  TAG = /<[a-zA-Z](?:[^<>"']|"[^"]*"|'[^']*')*>/
  # Every quoted attribute in turn, so text inside one value (alt="src='/x'")
  # is never read as another attribute. The URL ones, lowercase and quoted as
  # kramdown writes them, are rewritten.
  ATTRIBUTE = /(\s([a-zA-Z][\w:-]*)=)(["'])(.*?)\3/m
  URL_ATTRIBUTES = %w[href src poster].freeze

  # `html` with `baseurl` ("/repo") before each root-relative URL in those
  # attributes that does not already start with it. Tag by tag, so every
  # attribute of a tag is seen (an <img> with both src and srcset).
  def self.apply(html, baseurl)
    base = baseurl.to_s.chomp("/")
    return html if base.empty? || html.nil?

    html.gsub(TAG) do |tag|
      tag.gsub(ATTRIBUTE) do
        attr, name, quote, value = Regexp.last_match.captures
        value = srcset(value, base) if name == "srcset"
        value = prefix(value, base) if URL_ATTRIBUTES.include?(name)
        "#{attr}#{quote}#{value}#{quote}"
      end
    end
  end

  # One URL: root-relative (one leading `/`) and not already under `base`
  # (`/repo`, `/repo/…`, `/repo?…`, `/repo#…`).
  def self.prefix(url, base)
    return url unless url.start_with?("/") && !url.start_with?("//")
    return url if url.match?(/\A#{Regexp.escape(base)}(?:[\/?#]|\z)/)

    "#{base}#{url}"
  end

  # A srcset: comma-separated candidates, each a URL and an optional descriptor.
  def self.srcset(value, base)
    value.gsub(/(\A|,)(\s*)([^\s,]+)/) { "#{Regexp.last_match(1)}#{Regexp.last_match(2)}#{prefix(Regexp.last_match(3), base)}" }
  end
end

# Guarded so test/ can require this file without Jekyll loaded. :post_convert
# sees the content as HTML, before the layout wraps it, so only what the post
# or page wrote is changed.
if defined?(Jekyll::Hooks)
  Jekyll::Hooks.register [:posts, :pages], :post_convert do |doc|
    next unless doc.output_ext == ".html"

    doc.content = BasePathLinks.apply(doc.content, doc.site.baseurl)
  end
end
