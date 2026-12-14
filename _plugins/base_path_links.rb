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
  # An href= or src= inside a tag, whose value starts with one `/`. Code is
  # escaped by then (&lt;a href=…), so an example in a code block is no tag.
  ATTRIBUTE = %r{(<[a-zA-Z][^<>]*?\s(?:href|src)=)(["'])(/(?!/)[^"']*)\2}

  # `html` with `baseurl` ("/repo") before each root-relative href and src
  # that does not already start with it.
  def self.apply(html, baseurl)
    base = baseurl.to_s.chomp("/")
    return html if base.empty? || html.nil?

    html.gsub(ATTRIBUTE) do
      tag, quote, path = Regexp.last_match.captures
      path == base || path.start_with?("#{base}/") ? Regexp.last_match(0) : "#{tag}#{quote}#{base}#{path}#{quote}"
    end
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
