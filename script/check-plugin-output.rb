# frozen_string_literal: true
#
# The post-build checks htmlproofer does not cover, in one walk over the built
# site with every page parsed (Nokogiri). script/validate-site.sh runs this.
#
#   site files  sitemap.xml and feed.xml parse from byte 0, the sitemap lists
#               only absolute URLs under the site, robots.txt names it, and no
#               authoring source ships
#   every page  one h1, no skipped heading level, a description longer than
#               the title and unique, a unique title, a canonical or noindex,
#               no repeated id, JSON-LD that parses, no translation twin listed
#   posts       what each _plugins/ hook adds: a description not the site's,
#               published and modified times, citation field, previous/next
#               and Related reading (the links the plugin ranks, not just the
#               block), image sizes and loading, table wrappers; one
#               BlogPosting JSON-LD block with its fields, the cover credit,
#               block HTML kramdown parsed, no noindex, the contents open (and
#               marked data-wide-open) only when short
#   listings    the home pages, category, tag and topic pages each link posts,
#               the home pages and the feed in posted order, search.json holds
#               every post, every published URL is still built, and each
#               redirect stub points at its post without noindex
#
# test/ covers the plugins' functions, not the Jekyll hooks that apply them, and
# with a hook gone the build still passes. Jekyll itself reads the posts here,
# so which posts exist (published, future, folders, slug) is its answer, not a
# second guess from the file names. Each check counts what it found, so a
# selector that stops matching fails instead of passing on nothing.
#
# Usage: bundle exec ruby script/check-plugin-output.rb <site_dir> [--record]
# Prints one line per problem, naming the page and the rule; exits 1 when there
# is any. --record adds every post's URL and redirect stub to
# script/published-urls.txt instead, and prints what it added.
# CHECK_LIVE_SITEMAP=1 also checks every post URL in the live sitemap (the
# site's `url` and base path, /sitemap.xml). BASE_PATH is the base path the
# site was built with.

require "json"
require "nokogiri"
require "set"

# The checks, as functions of parsed pages and what Jekyll says they should
# hold, so test/test_check_plugin_output.rb can run each one on a fixture.
module SiteChecks
  module_function

  JSON_LD = 'script[type="application/ld+json"]'
  BLOG_POSTING_FIELDS = %w[headline url datePublished dateModified description image inLanguage].freeze
  AUTHORING = %w[.excalidraw .drawio .sh .rb .md .map].freeze
  # Block tags kramdown leaves open when it cannot parse them (see post_problems).
  BLOCK_TAGS = %w[blockquote center details div figcaption figure section span summary].freeze

  # What one post page should carry, from Jekyll's reading of the post.
  # url: absolute; no_record: _data/citation_ids.yml says Semantic Scholar has
  # no record of the paper_doi, so no citation field; adjacent: { "prev" => path or nil, "next" => ... };
  # related: paths; cover: the _data/covers.yml entry or :uncredited;
  # sized: ->(src) { a local image whose size the build could read };
  # x_default: the url of the pair's post in _data/i18n.yml's x_default
  # language, or nil for no x-default; site_description: the site's
  # description as head.html prints it for a page with none of its own.
  Post = Struct.new(:name, :url, :posted, :modified, :citation_id, :citation, :paper_doi,
                    :no_record, :adjacent, :related, :cover_name, :cover, :source, :sized,
                    :title, :lang, :twin, :x_default, :site_description, keyword_init: true)

  def parse(html)
    Nokogiri::HTML5(html, max_errors: 0)
  end

  # A Jekyll-rendered page: not a verification file (plain text in .html) and
  # not a redirect stub, which no reader stays on.
  def rendered?(html, doc)
    html.match?(/<!DOCTYPE html>/i) && !redirect?(doc)
  end

  def redirect?(doc)
    !refresh(doc).nil?
  end

  def refresh(doc)
    doc.css("meta[http-equiv]").find { |m| m["http-equiv"].casecmp?("refresh") }
  end

  def noindex?(doc)
    doc.css('meta[name="robots"]').any? { |m| m["content"].to_s.include?("noindex") }
  end

  # A link's target as an unescaped site path ("/a/b.html"), or nil when it
  # leads off the site. `url` and `baseurl` are the site's. Under a base path
  # (a project site), a root-relative link without it leads off the site too:
  # Pages answers it with a 404.
  def site_path(href, url, baseurl)
    path = href.to_s.strip.sub(/[?#].*\z/m, "")
    path = path.delete_prefix(url) if !url.to_s.empty? && path.start_with?("#{url}/")
    return nil unless path.start_with?("/") && !path.start_with?("//")

    base = baseurl.to_s.chomp("/") # as _plugins/base_path_links.rb reads it
    unless base.empty?
      return nil unless path.start_with?("#{base}/")

      path = path.delete_prefix(base)
    end
    unescape(path)
  end

  def unescape(path)
    path.b.gsub(/%(\h\h)/) { Regexp.last_match(1).hex.chr }.force_encoding(Encoding::UTF_8)
  end

  # [block, parsed JSON or nil] for every JSON-LD block, whatever other
  # attributes its tag carries. A "</script>" inside a value ends the block, so
  # what is left does not parse.
  def json_ld(doc)
    doc.css(JSON_LD).map do |node|
      [node, JSON.parse(node.text)]
    rescue JSON::ParserError
      [node, nil]
    end
  end

  # The rules every rendered page is held to. Returns [problems, facts]; facts
  # (description, title) feed the site-wide uniqueness checks.
  def page_problems(rel, doc)
    problems = []
    # The layout renders the title as the page's h1. A post that also opens
    # with "# Title", or uses "#" for its own sections, adds more.
    h1 = doc.css("h1").size
    problems << "#{rel}: #{h1} <h1> elements, not exactly one" unless h1 == 1

    # A heading outline that jumps h2 -> h4 breaks screen-reader navigation. The
    # usual cause is a "### TL;DR" above the "##" sections it precedes.
    prev = nil
    doc.css("h1, h2, h3, h4, h5, h6").each do |h|
      lvl = h.name[1].to_i
      problems << "#{rel}: heading outline skips h#{prev} -> h#{lvl} at \"#{h.text.strip[0, 40]}\"" if prev && lvl > prev + 1
      prev = lvl
    end

    desc = doc.at_css('meta[name="description"]')&.[]("content").to_s.strip
    title = (doc.at_css("head > title") || doc.at_css("title"))&.text.to_s.strip
    problems << "#{rel}: empty meta description" if desc.empty?
    problems << "#{rel}: empty <title>" if title.empty?
    # A description no longer than the page's own title cannot be adding
    # information, e.g. a subtitle that only translates the title ("Qwen3
    # Technical Report" -> "Qwen3 기술 보고서"). Each such restatement is unique,
    # so the duplicate check cannot see it. Measured in decoded characters.
    if !desc.empty? && desc.length <= title.length
      problems << "#{rel}: meta description (#{desc.length} chars) is no longer than its <title> (#{title.length}): #{desc.inspect}"
    end
    # A noindex page (head.html: one kept out of the sitemap) has no canonical.
    if !doc.at_css('link[rel="canonical"]') && !noindex?(doc)
      problems << "#{rel}: neither rel=canonical nor noindex"
    end

    # One id per page: a tag spelled two ways (Grouped-query- / Grouped-Query-)
    # makes two tag sections with one id, and the anchor jumps to the first.
    ids = doc.xpath("//*[@id][not(ancestor::pre) and not(ancestor::code)]").map { |n| n["id"] }
    ids.tally.each { |id, n| problems << "#{rel}: id \"#{id}\" is used #{n} times" if n > 1 }

    json_ld(doc).each { |_, data| problems << "#{rel}: its JSON-LD does not parse" if data.nil? }
    [problems, { description: desc, title: title }]
  end

  # Values (descriptions, titles) shared by more than one page. `facts` maps a
  # page to its value; blank values are reported elsewhere.
  def duplicates(facts, what)
    facts.reject { |_, v| v.empty? }.group_by { |_, v| v }.filter_map do |value, pages|
      next if pages.size < 2

      "#{what} used on #{pages.size} pages (#{pages.map(&:first).join(", ")}): #{value[0, 90].inspect}"
    end
  end

  # A translation pair is one article, so the listings show only the original
  # (_plugins/translations.rb). A listing that skips the `listed` filter shows
  # the English twin again. `twins` are site paths. Not for post pages: a post's
  # previous/next may name a twin.
  def twin_problems(rel, doc, twins, url, baseurl)
    linked = doc.css("a[href]").filter_map { |a| site_path(a["href"], url, baseurl) }.to_set
    (twins & linked).sort.map { |t| "#{rel}: lists the translation #{t}" }
  end

  # How many posts a listing page must link: none when the site has no listed
  # post yet, or when the page lists one category (_includes/category-posts.html)
  # that has none; else at least one. `listed_categories` are the categories
  # of the listed posts.
  def listing_min(content, listed_categories)
    category = content[/category-posts\.html\s+category="([^"]+)"/, 1]
    listed_categories.empty? || (category && !listed_categories.include?(category)) ? 0 : 1
  end

  # A listing page must link posts; a selector or filter that drops them all
  # leaves an empty page that still builds. `posts` are site paths. Returns
  # [problems, links found].
  def listing_problems(rel, doc, posts, min, url, baseurl)
    found = doc.css("a[href]").filter_map { |a| site_path(a["href"], url, baseurl) }.select { |p| posts.include?(p) }.uniq
    problems = found.size < min ? ["#{rel}: links #{found.size} posts, expected at least #{min}"] : []
    [problems, found.size]
  end

  # What a post's page must carry; `post` is a Post.
  def post_problems(doc, post, url, baseurl)
    name = post.name
    problems = []
    path = ->(href) { site_path(href, url, baseurl) }
    # head.html marks a page noindex when it is out of the sitemap; a post never is.
    problems << "#{name}: the page says noindex" if noindex?(doc)

    # head.html: the title, or seo_title, and the type's title_suffix.
    shown = doc.at_css("head title")&.text.to_s
    problems << "#{name}: <title> #{shown.inspect}, expected #{post.title.inspect}" if post.title && shown != post.title

    # post.html: the contents start open on a wide screen only when short
    # (post_toc.rb's OPEN_MAX links); open, a long list pushes the article a
    # screen down.
    if (toc = doc.at_css("details#post-toc")) && defined?(PostTocFilter)
      links = toc.css("a").size
      want = links <= PostTocFilter::OPEN_MAX
      if toc.key?("open") != want
        problems << "#{name}: contents (#{links} links) start #{want ? "closed" : "open"}; " \
                    "post_toc.rb opens them up to #{PostTocFilter::OPEN_MAX}"
      end
      # The phone script closes, and on widening reopens, only a list marked
      # data-wide-open; on any other it would leave a short list open on a
      # phone or reopen a long one.
      if toc.key?("data-wide-open") != toc.key?("open")
        problems << "#{name}: contents #{toc.key?("open") ? "open without" : "closed with"} data-wide-open"
      end
    end

    # post_description.rb gives every post its own; the site's in its place
    # means the hook did not run (the uniqueness check names only the pairs).
    desc = doc.at_css('meta[name="description"]')&.[]("content").to_s.strip
    if !post.site_description.to_s.empty? && desc == post.site_description
      problems << "#{name}: meta description is the site's; did _plugins/post_description.rb run?"
    end

    # Social cards need absolute image URLs; a relative one shows no image.
    %w[property="og:image" name="twitter:image"].each do |attr|
      image = doc.at_css("meta[#{attr}]")&.[]("content").to_s
      problems << "#{name}: meta #{attr} #{image.inspect} is not an absolute URL on #{url}" unless image.start_with?("#{url}/")
    end

    # translations.rb: a pair names each other in hreflang (x-default the one
    # in _data/i18n.yml's x_default language) and links the twin from the
    # language switcher.
    if (twin = post.twin)
      alternates = doc.css('link[rel="alternate"][hreflang]').to_h { |l| [l["hreflang"], l["href"]] }
      want = { post.lang => post.url, twin[:lang] => twin[:url] }
      want["x-default"] = post.x_default if post.x_default
      problems << "#{name}: hreflang #{alternates.inspect}, expected #{want.inspect}" unless alternates == want
      switch = doc.css(%(a[rel="alternate"][hreflang="#{twin[:lang]}"])).map { |a| path.call(a["href"]) }
      problems << "#{name}: no language-switcher link to its #{twin[:lang]} twin" unless switch.include?(twin[:path])
    end

    # head.html: exactly one schema.org BlogPosting, with what rich results need.
    blocks = json_ld(doc)
    postings = blocks.select { |_, d| d.is_a?(Hash) && d["@type"] == "BlogPosting" }
    if blocks.size != 1 || postings.size != 1
      problems << "#{name}: #{blocks.size} JSON-LD block(s), #{postings.size} parseable BlogPosting; expected exactly one"
    else
      data = postings.first[1]
      missing = BLOG_POSTING_FIELDS.select { |k| data[k].to_s.strip.empty? }
      missing += %w[author publisher].select { |k| !data[k].is_a?(Hash) || data[k]["name"].to_s.strip.empty? }
      missing << "mainEntityOfPage" unless data.dig("mainEntityOfPage", "@id") == post.url
      problems << "#{name}: JSON-LD BlogPosting lacks #{missing.join(", ")}" if missing.any?
      problems << "#{name}: JSON-LD url #{data["url"].inspect}, not #{post.url}" if data["url"] && data["url"] != post.url
      problems.concat(date_problems(name, "JSON-LD datePublished", data["datePublished"], post.posted, exact: true))
      problems.concat(date_problems(name, "JSON-LD dateModified", data["dateModified"], post.modified)) if post.modified
      if post.paper_doi && data.dig("about", "identifier") != post.paper_doi
        problems << "#{name}: JSON-LD about.identifier is not the paper_doi #{post.paper_doi}"
      end
    end

    # posted_date.rb: published on the file-name day, and a modified time no
    # earlier than a later file-name date.
    meta = ->(prop) { doc.at_css(%(meta[property="article:#{prop}"]))&.[]("content") }
    problems.concat(date_problems(name, "published time", meta.call("published_time"), post.posted, exact: true))
    problems.concat(date_problems(name, "modified time", meta.call("modified_time"), post.modified)) if post.modified

    # citations.rb: the field js/citations.js fills, shown with the count the
    # build fetched, or hidden without one.
    if (id = post.citation_id)
      field = doc.css("div.post-citations").find { |n| n["data-citation-id"] == id }
      cited = post.citation
      if !field
        problems << "#{name}: no citation field for #{id}"
      elsif cited
        shown = field["data-count"] == cited["count"].to_s && !field.key?("hidden") &&
                field.css("a").any? { |a| a.text.strip == cited["shown"].to_s }
        problems << "#{name}: the citation field does not show #{cited["shown"]}" unless shown
      elsif !field.key?("hidden")
        problems << "#{name}: the citation field has no count but is not hidden"
      end
    elsif post.paper_doi && !post.no_record
      problems << "#{name}: a paper_doi but no citation_id"
    end

    # related_posts.rb: previous/next links in the post's language, and Related
    # reading, the posts it ranks, in its order.
    post.adjacent.each do |dir, want|
      got = doc.css("nav.post-nav a.post-nav-link.#{dir}").map { |a| path.call(a["href"]) }
      next if got == [want].compact

      problems << "#{name}: #{dir} link #{got.inspect}, expected #{[want].compact.inspect}"
    end
    related = doc.css("nav.related-posts a.related-posts-link").map { |a| path.call(a["href"]) }
    problems << "#{name}: Related reading links #{related.inspect}, expected #{post.related.inspect}" unless related == post.related

    imgs = doc.css("img")
    # lazy_images.rb
    problems << "#{name}: an image without loading=" if imgs.any? { |i| !i.key?("loading") }
    # image_dimensions.rb: every local image whose header it can read.
    unsized = imgs.find { |i| !(i.key?("width") && i.key?("height")) && i["src"].to_s.start_with?("/") && post.sized.call(i["src"]) }
    problems << "#{name}: no width=/height= on #{unsized["src"]}" if unsized
    # scrollable_tables.rb
    loose = doc.css("table").count { |t| t.ancestors(".table-container").empty? }
    problems << "#{name}: #{loose} table(s) outside a scroll container" if loose.positive?

    # Not a hook: the cover's credit, which its CC BY license wants visible, and
    # which the layout leaves out without a word when _data/covers.yml lacks it.
    if post.cover == :uncredited
      problems << "#{name}: no title, credit and url for #{post.cover_name} in _data/covers.yml"
    elsif post.cover
      credit = doc.at_css("p.cover-credit")
      unless credit && credit.css("a").any? { |a| a["href"] == post.cover["url"] } && credit.text.include?(post.cover["credit"])
        problems << "#{name}: the cover credit (#{post.cover["credit"]}, #{post.cover["url"]}) is not on the page"
      end
    end

    # Not a hook: block HTML kramdown could not parse (a one-line <div>…</div>,
    # a <summary> without markdown="span") ships its closing tag as text and
    # leaves the element open over the rest of the post. A closing tag the
    # author escaped on purpose (\</div\> or &lt;/div&gt;, outside code) is text too.
    article = doc.at_css("article.post-content")
    if article.nil?
      problems << "#{name}: no <article class=\"post-content\">"
    else
      prose = article.xpath(".//text()[not(ancestor::pre or ancestor::code or ancestor::script)]").map(&:text).join
      source = post.source.to_s.gsub(/^\s*(`{3,}|~{3,}).*?^\s*\1/m, "").gsub(/(`+)[^\n]*?\1/, "")
      broken = BLOCK_TAGS.find do |tag|
        prose.scan("</#{tag}>").size > source.scan(%r{\\</#{tag}\\?>|&lt;/#{tag}&gt;}).size
      end
      problems << "#{name}: </#{broken}> shows as text; put block HTML tags on their own lines" if broken
    end
    problems
  end

  def date_problems(name, what, value, want, exact: false)
    got = begin
      value && Date.parse(value.to_s)
    rescue Date::Error
      nil
    end
    return [] if got && (exact ? got == want.to_date : got >= want.to_date)

    ["#{name}: #{what} #{value.inspect}, posted #{want.to_date}"]
  end

  # _layouts/redirect.html: a stub with noindex is dropped, not followed, and
  # one that points elsewhere moves the post's ranking there. `target` is the
  # post's site path.
  def stub_problems(name, from, doc, target, url, baseurl)
    problems = []
    problems << "#{name}: the stub at #{from} says noindex" if noindex?(doc)
    refresh = refresh(doc)&.[]("content").to_s[/url=(.+)\z/i, 1]
    canonical = doc.at_css('link[rel="canonical"]')&.[]("href")
    unless [refresh, canonical].all? { |h| site_path(h, url, baseurl) == target }
      problems << "#{name}: the stub at #{from} does not redirect to #{target}"
    end
    problems
  end

  # The post URLs (.html, without the base path: `permalink` ends in
  # :output_ext, docs/setup.md) a live sitemap lists, and its
  # problem: none listed although the site has published posts before
  # (`recorded`, script/published-urls.txt), which means the sitemap or this
  # reading of it broke. A site that never published a post (a new fork) has
  # none to list, before its first post or on the deploy that adds it.
  # Posts only: a listing page such as /page/7/ goes when posts do, and no
  # redirect_from could bring it back.
  def live_sitemap(body, baseurl, sitemap, recorded)
    live = body.scan(%r{<loc>https?://[^/<]+([^<]*\.html)</loc>}).flatten.map { |p| p.delete_prefix(baseurl) }
    [live, live.empty? && recorded.any? ? ["#{sitemap}: no post URLs in it"] : []]
  end

  # Files outside the page walk. `base` is the site's url and base path.
  def site_file_problems(site_dir, base)
    problems = []
    # A byte before the declaration (BOM, stray newline from front matter)
    # makes strict parsers reject the whole document.
    xml = {}
    %w[sitemap.xml feed.xml].each do |rel|
      file = File.join(site_dir, rel)
      body = File.file?(file) ? File.binread(file) : nil
      if body.nil?
        problems << "#{rel} is missing"
      elsif !body.start_with?("<?xml")
        problems << "#{rel} does not start with '<?xml' (BOM or leading whitespace?)"
      else
        begin
          xml[rel] = Nokogiri::XML(body, &:strict)
        rescue Nokogiri::XML::SyntaxError => e
          problems << "#{rel} is not well-formed XML: #{e.message.lines.first.strip}"
        end
      end
    end

    if (sitemap = xml["sitemap.xml"])
      locs = sitemap.xpath("//*[local-name()='loc']").map { |n| n.text.strip }
      problems << "sitemap.xml lists no URLs" if locs.empty?
      locs.grep(/%20/).each { |u| problems << "sitemap.xml: #{u} has an escaped space (unslugified category?)" }
      locs.reject { |u| u.start_with?("#{base}/") }.each { |u| problems << "sitemap.xml: #{u} is outside #{base}/" }
    end

    # jekyll-sitemap writes robots.txt whenever the source has none, so it
    # always names the sitemap at the configured url. A hand-written one replaces that.
    robots = File.join(site_dir, "robots.txt")
    if File.file?(robots)
      lines = File.readlines(robots, chomp: true).map(&:strip)
      problems << "robots.txt disallows the whole site" if lines.any? { |l| l.match?(%r{\ADisallow:\s*/\z}) }
      problems << "robots.txt does not name #{base}/sitemap.xml" unless lines.include?("Sitemap: #{base}/sitemap.xml")
    else
      problems << "robots.txt is missing"
    end

    # A .md without front matter is copied as-is, so a stray authoring note would ship.
    Dir.glob("**/*", base: site_dir).sort.each do |rel|
      problems << "/#{rel}: an authoring source in the published output" if AUTHORING.include?(File.extname(rel)) && File.file?(File.join(site_dir, rel))
    end
    [problems, xml]
  end

  def main(argv)
    require "jekyll"
    require_relative "lint-posts" # PostLint.title_suffix, the <title> rule
    site_dir = File.expand_path(argv.fetch(0))
    root = File.expand_path("..", __dir__)
    # The base path the site was built with (CI passes the Pages one), or its
    # links and image paths would match nothing here.
    overrides = { "source" => root, "destination" => site_dir, "quiet" => true }
    overrides["baseurl"] = ENV["BASE_PATH"] if ENV["BASE_PATH"]
    site = Jekyll::Site.new(Jekyll.configuration(overrides))
    site.reset
    site.read
    posts = site.posts.docs
    # A new site before its first post: the checks run on the pages there are.
    puts "Notice: no posts read from #{root}/_posts; checking the pages alone." if posts.empty?

    url = site.config["url"].to_s
    baseurl = site.baseurl.to_s
    abort "_config.yml sets no url" if url.empty?
    site_lang = site.config["lang"]
    lang = ->(post) { post.data["lang"] || site_lang }
    # Where Jekyll writes a URL: a directory one to index.html, a bare one to .html.
    built = lambda do |u|
      file = u.end_with?("/") ? "#{u}index.html" : File.extname(u).empty? ? "#{u}.html" : u
      File.join(site_dir, Jekyll::URL.unescape_path(file))
    end
    problems = []

    # A post's URL comes from its `date:` and categories, so an edit to either
    # moves it, and legacy_urls.rb's stub moves with it: both indexed URLs then
    # 404. Every URL listed here must still be built, as a page or a redirect
    # stub; the stubs of the pre-slug URLs are all on it.
    published = File.join(root, "script/published-urls.txt")
    listed = File.file?(published) ? File.readlines(published, chomp: true).grep(%r{\A/}) : []
    if argv.include?("--record")
      urls = posts.flat_map { |p| [p.url] + Array(p.data["redirect_from"]).map { |u| Jekyll::URL.escape_path(u) } }
      File.write(published, File.read(published).lines.grep_v(%r{\A/}).join + (listed | urls).sort.join("\n") + "\n")
      puts((urls - listed).sort.map { |u| "recorded #{u}" })
      return 0
    end
    # Only the checks read the build; --record above does not need one.
    abort "no such directory: #{site_dir}" unless File.directory?(site_dir)
    # The live sitemap too, in CI (CHECK_LIVE_SITEMAP): a post merged without
    # --record is protected from its first deploy on. A network failure skips
    # it with a warning (a GitHub annotation in CI), so a blip cannot block a
    # deploy; the list above still applies. A sitemap that answers but lists no
    # post fails.
    if ENV["CHECK_LIVE_SITEMAP"] == "1"
      require "net/http"
      require "openssl"
      sitemap = "#{url}#{baseurl}/sitemap.xml"
      begin
        uri = URI(sitemap)
        response = Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == "https", open_timeout: 15, read_timeout: 15) { |http| http.get(uri.request_uri) }
        raise IOError, "HTTP #{response.code}" unless response.is_a?(Net::HTTPSuccess)

        live, found = live_sitemap(response.body, baseurl, sitemap, listed)
        problems.concat(found)
        listed |= live
      rescue IOError, SystemCallError, SocketError, Timeout::Error, Net::ProtocolError, Net::HTTPBadResponse,
             Net::HTTPHeaderSyntaxError, Zlib::Error, OpenSSL::SSL::SSLError => e
        warn "::warning::#{sitemap} not checked (#{e.message})"
      end
    end
    gone = listed.reject { |u| File.file?(built.call(u)) }
    gone.each do |u|
      problems << "#{u}: published but no longer built; add it to redirect_from on the post that moved, or on " \
                  "the post or page replacing a retired one (docs/operations.md, \"Published URLs\")"
    end
    if gone.any?
      problems << "If these are another site's posts (a new fork): set url in _config.yml to your own site and " \
                  "empty script/published-urls.txt down to its header (docs/setup.md)."
    end

    file_problems, xml = site_file_problems(site_dir, "#{url}#{baseurl}")
    problems.concat(file_problems)

    # What each post should show, from Jekyll's reading and the plugins' own
    # functions (loaded from _plugins/ by site.read).
    metas = posts.map { |p| RelatedPosts.meta(p, site_lang) }
    ordered = posts.sort.map { |p| RelatedPosts.meta(p, site_lang) }
    rel_of = ->(post) { Jekyll::URL.unescape_path(post.url) }
    no_record = (site.data["citation_ids"] || {}).select { |_, id| id.nil? }.keys
    spec = site.data["post_conventions"]
    x_default = site.data.dig("i18n", "x_default")
    by_pair = posts.select { |p| p.data["translation_id"] }.group_by { |p| p.data["translation_id"] }
    # head.html's fallback: `page.description | default: site.description | shorten_meta`.
    site_description = PostDescription.truncate(site.config["description"].to_s.strip, PostDescription::META_LIMIT)
    expected = posts.to_h do |post|
      name = File.basename(post.path)
      older, newer = RelatedPosts.adjacent(RelatedPosts.meta(post, site_lang), ordered)
      cover = post.data["cover"]
      source = cover && site.data.dig("covers", cover)
      twin = by_pair[post.data["translation_id"]]&.find { |o| o != post }
      x_post = twin && [post, twin].find { |p| x_default && lang.call(p) == x_default }
      credited = source.is_a?(Hash) && %w[title credit url].all? { |k| !source[k].to_s.strip.empty? }
      [rel_of.call(post), Post.new(
        name: name, url: "#{url}#{baseurl}#{post.url}",
        posted: Date.parse(name[0, 10]), modified: PostedDate.last_modified(name, post.date, post.data["modified"])&.to_date,
        citation_id: post.data["citation_id"], citation: post.data["citation"], paper_doi: post.data["paper_doi"],
        no_record: no_record.include?(post.data["paper_doi"]),
        adjacent: { "prev" => older && Jekyll::URL.unescape_path(older[:id]), "next" => newer && Jekyll::URL.unescape_path(newer[:id]) },
        related: RelatedPosts.rank(RelatedPosts.meta(post, site_lang), metas).map { |u| Jekyll::URL.unescape_path(u) },
        cover_name: cover, cover: cover && (credited ? source : :uncredited), source: post.content,
        title: "#{post.data["seo_title"] || post.data["title"]}#{(s = PostLint.title_suffix(post.data, spec)) && " #{s}"}",
        lang: lang.call(post),
        twin: twin && { lang: lang.call(twin), url: "#{url}#{baseurl}#{twin.url}", path: rel_of.call(twin) },
        x_default: x_post && "#{url}#{baseurl}#{x_post.url}",
        site_description: site_description,
        sized: lambda do |src|
          file = ImageDimensions.source_file(src, root, baseurl)
          File.file?(file) && !ImageDimensions.read(File.binread(file)).nil?
        end
      )]
    end
    post_paths = expected.keys.to_set
    # Twins come from front matter, so a missing hook cannot hide them from the check.
    twins = posts.select { |p| p.data["translation_id"] && lang.call(p) != site_lang }.map(&rel_of).to_set

    # The listing pages: every page that lists posts through `listed` or the
    # paginator, and the paginator's later pages (listing_min: how many each
    # must link).
    listed_categories = posts.reject { |p| twins.include?(rel_of.call(p)) }.flat_map { |p| p.data["categories"].to_a }.to_set
    listings = site.pages.filter_map do |page|
      next unless page.content.match?(/\|\s*listed\b|category-posts\.html|paginator\./)

      [Jekyll::URL.unescape_path(page.url.sub(%r{/index\.html\z}, "/")), listing_min(page.content, listed_categories)]
    end.to_h
    Dir.glob("page/*/index.html", base: site_dir).each { |f| listings["/#{f.delete_suffix("index.html")}"] = 1 }
    problems << "no listing pages found (home, category, tag pages)" unless listings.key?("/")

    descriptions = {}
    titles = {}
    seen_posts = Set.new
    pages = 0
    link_count = 0
    Dir.glob("**/*.html", base: site_dir).sort.each do |file|
      rel = "/#{file}"
      html = File.read(File.join(site_dir, file), encoding: "UTF-8")
      doc = parse(html)
      next unless rendered?(html, doc)

      pages += 1
      page, facts = page_problems(rel, doc)
      problems.concat(page)
      descriptions[rel] = facts[:description]
      titles[rel] = facts[:title]
      if (post = expected[rel])
        seen_posts << rel
        problems.concat(post_problems(doc, post, url, baseurl))
      else
        problems.concat(twin_problems(rel, doc, twins, url, baseurl))
      end
      key = rel.sub(%r{/index\.html\z}, "/")
      next unless listings.key?(key)

      found, count = listing_problems(rel, doc, post_paths, listings[key], url, baseurl)
      problems.concat(found)
      link_count += count
      listings[key] = :seen
    end
    problems << "no rendered pages found in #{site_dir}" if pages.zero?
    listings.each { |key, state| problems << "#{key}: a listing page that was not built" unless state == :seen }
    (post_paths - seen_posts).sort.each { |rel| problems << "#{expected[rel].name}: not built at #{rel}" }
    problems.concat(duplicates(descriptions, "meta description"))
    problems.concat(duplicates(titles, "<title>"))

    stubs = 0
    posts.each do |post|
      Array(post.data["redirect_from"]).each do |from|
        stub = built.call(Jekyll::URL.escape_path(from))
        next unless File.file?(stub) # a missing stub: the published-URL check

        stubs += 1
        problems.concat(stub_problems(File.basename(post.path), from, parse(File.read(stub, encoding: "UTF-8")), rel_of.call(post), url, baseurl))
      end
    end

    # posted_date.rb's order: the home pages and the feed (feed.xml) list posts
    # by the day each went up, not by `date:`, which on a paper post is the
    # paper's. Ties fall back to `date:` then path, as Document#<=> does.
    newest_first = posts.sort_by { |p| [PostedDate.posted_at(File.basename(p.path), p.date), p.date, p.path] }.reverse
    home_order = newest_first.reject { |p| p.data["hidden"] }.map { |p| rel_of.call(p) }
    home = Dir.glob(File.join(site_dir, "{index.html,page/*/index.html}")).sort_by { |f| f[%r{page/(\d+)/}, 1].to_i }
    on_home = home.flat_map { |f| parse(File.read(f, encoding: "UTF-8")).css("a.post-link").map { |a| site_path(a["href"], url, baseurl) } }
    problems << "the home pages list #{on_home.size} posts, not the #{home_order.size} listed ones in posted order" unless on_home == home_order
    if (feed = xml["feed.xml"])
      limit = site.config.dig("feed", "posts_limit") || posts.size
      in_feed = feed.xpath("//*[local-name()='entry']/*[local-name()='link'][@rel='alternate']/@href").map { |h| site_path(h.value, url, baseurl) }
      problems << "feed.xml lists #{in_feed.size} posts, not the newest #{[limit, posts.size].min} in posted order" unless in_feed == newest_first.first(limit).map(&rel_of)
    end

    # search.json, with search_index.rb's plain_text: an index that does not
    # parse leaves js/search.js finding nothing, and saying nothing either.
    index = begin
      JSON.parse(File.read(File.join(site_dir, "search.json")))
    rescue SystemCallError, JSON::ParserError
      nil
    end
    unless index.is_a?(Array) && index.size == posts.size && index.all? { |e| e["url"] && !e["content"].to_s.strip.empty? }
      problems << "search.json is not a list of every post with its url and text"
    end

    puts problems
    return 1 if problems.any?

    puts "All checks passed: #{pages} pages, #{seen_posts.size} posts, #{listings.size} listings " \
         "(#{link_count} post links), #{stubs} redirect stubs."
    0
  end
end

exit SiteChecks.main(ARGV) if $PROGRAM_NAME == __FILE__
