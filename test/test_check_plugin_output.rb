# frozen_string_literal: true
#
# Unit tests for script/check-plugin-output.rb's checks, run on the pages in
# test/fixtures/site-min/ and on copies of them broken one way each. The
# fixture passes every check; each failure case must fail, including the ones
# a string match would pass on nothing (a JSON-LD tag with another attribute,
# no JSON-LD at all, a Related reading block that links the wrong posts).

require "minitest/autorun"
require "date"
require "fileutils"
require "tmpdir"
require_relative "../_plugins/post_toc"
require_relative "../script/check-plugin-output"

class TestCheckPluginOutput < Minitest::Test
  SITE = File.join(__dir__, "fixtures/site-min")
  URL = "https://example.org"
  POST_URL = "#{URL}/posts/a-post.html".freeze

  def html(rel) = File.read(File.join(SITE, rel), encoding: "UTF-8")
  def doc(source) = SiteChecks.parse(source)

  def expected(**changes)
    SiteChecks::Post.new(
      name: "2026-01-02-a-post.md", url: POST_URL, posted: Date.new(2026, 1, 2), modified: Date.new(2026, 2, 3),
      citation_id: "arXiv:0000.00001", citation: { "count" => 12, "shown" => "12" },
      paper_doi: "10.48550/arXiv.0000.00001", no_record: false,
      adjacent: { "prev" => "/posts/b-post.html", "next" => nil }, related: ["/posts/c-post.html"],
      cover_name: "/assets/images/cover.jpg", cover: { "title" => "Cover", "credit" => "Jane Doe", "url" => "https://example.org/cover" },
      source: "Text with an escaped \\</div\\> on purpose.", sized: ->(_) { true },
      title: "A Post 논문 리뷰", lang: "ko",
      twin: { lang: "en", url: "#{URL}/posts/a-post-en.html", path: "/posts/a-post-en.html" },
      x_default: "#{URL}/posts/a-post-en.html", **changes
    )
  end

  def post_problems(source = html("posts/a-post.html"), **changes)
    SiteChecks.post_problems(doc(source), expected(**changes), URL, "")
  end

  def page_problems(source, rel = "/page.html") = SiteChecks.page_problems(rel, doc(source)).first

  def post_with(old, new)
    source = html("posts/a-post.html")
    assert_includes source, old, "fixture changed; the case no longer breaks anything"
    source.sub(old, new)
  end

  # --- the fixture passes ---------------------------------------------------

  def test_fixture_pages_pass
    assert_empty page_problems(html("index.html"), "/index.html")
    assert_empty page_problems(html("posts/a-post.html"))
    assert_empty post_problems
  end

  def test_fixture_site_files_pass
    assert_empty SiteChecks.site_file_problems(SITE, URL).first
  end

  def test_stub_passes_and_is_not_a_rendered_page
    stub = html("posts/old-stub.html")
    refute SiteChecks.rendered?(stub, doc(stub))
    assert SiteChecks.rendered?(html("index.html"), doc(html("index.html")))
    assert_empty SiteChecks.stub_problems("p.md", "/old", doc(stub), "/posts/a-post.html", URL, "")
  end

  # Both halves of a stub: the refresh and the canonical name the post.
  def test_a_stub_pointing_elsewhere_fails
    stub = html("posts/old-stub.html")
    canonical = stub.sub(%r{(<link rel="canonical" href=")[^"]*}, '\\1https://example.org/posts/other.html')
    refute_equal stub, canonical, "fixture changed; the case no longer breaks anything"
    assert_match(/does not redirect/, SiteChecks.stub_problems("p.md", "/old", doc(canonical), "/posts/a-post.html", URL, "").join)
  end

  # --- JSON-LD ----------------------------------------------------------------

  def test_json_ld_with_another_attribute_is_still_read
    tagged = post_with('<script type="application/ld+json">', '<script type="application/ld+json" data-v="1">')
    assert_empty post_problems(tagged)
    broken = tagged.sub('"headline": "A Post",', '"headline": "A Post"')
    assert_match(/JSON-LD does not parse/, page_problems(broken).join)
    assert_match(/0 parseable BlogPosting/, post_problems(broken).join)
  end

  def test_a_post_without_json_ld_fails
    none = post_with(%r{<script type="application/ld\+json">.*?</script>}m.match(html("posts/a-post.html"))[0], "")
    assert_match(/0 JSON-LD block\(s\)/, post_problems(none).join)
  end

  def test_two_blocks_or_another_type_fail
    block = %r{<script type="application/ld\+json">.*?</script>}m.match(html("posts/a-post.html"))[0]
    assert_match(/2 JSON-LD block/, post_problems(post_with(block, block * 2)).join)
    assert_match(/0 parseable BlogPosting/, post_problems(post_with('"BlogPosting"', '"Article"')).join)
  end

  def test_a_script_end_inside_a_value_breaks_the_block
    assert_match(/does not parse/, page_problems(post_with('"headline": "A Post"', '"headline": "A </script> Post"')).join)
  end

  def test_required_fields_and_their_values
    assert_match(/lacks headline/, post_problems(post_with('"headline": "A Post",', "")).join)
    assert_match(/lacks author/, post_problems(post_with('"author": { "@type": "Person", "name": "Author" },', "")).join)
    assert_match(/lacks mainEntityOfPage/, post_problems(post_with('"@id": "https://example.org/posts/a-post.html"', '"@id": "x"')).join)
    assert_match(/JSON-LD url/, post_problems(post_with('"url": "https://example.org/posts/a-post.html"', '"url": "https://example.org/x.html"')).join)
    assert_match(/JSON-LD datePublished/, post_problems(post_with('"datePublished": "2026-01-02', '"datePublished": "2025-01-02')).join)
    assert_match(/about.identifier/, post_problems(paper_doi: "10.48550/arXiv.9999.99999").join)
  end

  # --- every page -------------------------------------------------------------

  def test_h1_count_and_outline
    assert_match(/0 <h1>/, page_problems(html("index.html").sub("<h1>Example Blog</h1>", "")).join)
    assert_match(/2 <h1>/, page_problems(html("index.html").sub("</body>", "<h1>Again</h1></body>")).join)
    assert_match(/skips h1 -> h3/, page_problems(html("index.html").sub('<h2 id="topics">Topics</h2>', "<h3>Topics</h3>")).join)
  end

  def test_description_canonical_and_title
    index = html("index.html")
    assert_match(/empty meta description/, page_problems(index.sub(/<meta name="description"[^>]*>/, "")).join)
    assert_match(/neither rel=canonical nor noindex/, page_problems(index.sub(/<link rel="canonical"[^>]*>/, "")).join)
    assert_empty page_problems(index.sub(/<link rel="canonical"[^>]*>/, '<meta name="robots" content="noindex">'))
    assert_match(/empty <title>/, page_problems(index.sub("<title>Example Blog</title>", "")).join)
  end

  # "&amp;" is one character to a reader: measured escaped, this description
  # (26 bytes of markup) looked longer than its 22-character title.
  def test_description_length_is_measured_decoded
    page = html("index.html").sub("<title>Example Blog</title>", "<title>Cats and dogs together</title>")
                             .sub(/content="Notes[^"]*"/, 'content="Cats &amp; dogs &amp; more"')
    assert_match(/\(18 chars\) is no longer than its <title> \(22\)/, page_problems(page).join)
  end

  def test_duplicate_ids_outside_code
    assert_match(/id "topics" is used 2 times/, page_problems(html("index.html").sub("</body>", '<p id="topics"></p></body>')).join)
    # The fixture post repeats "intro" inside <pre><code>, which does not count.
    assert_empty page_problems(html("posts/a-post.html"))
  end

  def test_duplicates_across_pages
    found = SiteChecks.duplicates({ "/a" => "same", "/b" => "same", "/c" => "other", "/d" => "" }, "<title>")
    assert_equal 1, found.size
    assert_match %r{<title> used on 2 pages \(/a, /b\)}, found.first
  end

  # --- listings and twins -----------------------------------------------------

  def test_listing_must_link_posts
    posts = Set["/posts/a-post.html"]
    assert_equal [[], 1], SiteChecks.listing_problems("/index.html", doc(html("index.html")), posts, 1, URL, "")
    empty = html("index.html").sub(%r{<a class="post-link".*?</a>}, "")
    problems, count = SiteChecks.listing_problems("/index.html", doc(empty), posts, 1, URL, "")
    assert_equal 0, count
    assert_match(/links 0 posts, expected at least 1/, problems.join)
  end

  # Every category page lists through category-posts.html, so one whose
  # category has no post yet may link none; a site with no post at all (a new
  # fork) holds no listing to a post.
  def test_how_many_posts_a_listing_must_link
    call = '{% include category-posts.html category="Paper Reviews" by_topic=true %}'
    assert_equal 1, SiteChecks.listing_min(call, Set["Paper Reviews", "Agentic-AI"])
    assert_equal 0, SiteChecks.listing_min(call, Set["Insights"])
    assert_equal 1, SiteChecks.listing_min("{% for post in paginator.posts %}", Set["Insights"])
    assert_equal 0, SiteChecks.listing_min("{% for post in paginator.posts %}", Set[])
  end

  def test_twin_links_in_every_form_are_found
    twins = Set["/posts/a-post.html"]
    ["/posts/a-post.html", "#{URL}/posts/a-post.html", "/posts/a%2Dpost.html#top"].each do |href|
      page = html("index.html").sub('href="/posts/a-post.html"', %(href="#{href}"))
      assert_match(/lists the translation/, SiteChecks.twin_problems("/index.html", doc(page), twins, URL, "").join, href)
    end
    assert_empty SiteChecks.twin_problems("/index.html", doc(html("index.html")), Set["/posts/other.html"], URL, "")
  end

  def test_site_path_under_a_base_path
    assert_equal "/p.html", SiteChecks.site_path("/blog/p.html", URL, "/blog")
    assert_equal "/p.html", SiteChecks.site_path("#{URL}/blog/p.html?x=1", URL, "/blog")
    assert_equal "/paper reviews/p.html", SiteChecks.site_path("/paper%20reviews/p.html", URL, "")
    assert_nil SiteChecks.site_path("https://other.org/p.html", URL, "")
    assert_nil SiteChecks.site_path("//cdn.org/p.html", URL, "")
    # Under a base path, a link without it 404s on Pages.
    assert_nil SiteChecks.site_path("/p.html", URL, "/blog")
    assert_nil SiteChecks.site_path("#{URL}/p.html", URL, "/blog")
    assert_equal "/p.html", SiteChecks.site_path("/p.html", URL, "")
    assert_equal "/p.html", SiteChecks.site_path("/blog/p.html", URL, "/blog/")
  end

  # --- post hooks -------------------------------------------------------------

  def test_related_reading_links_the_ranked_posts
    assert_match(/Related reading links \["\/posts\/c-post.html"\], expected \["\/posts\/d-post.html"\]/,
                 post_problems(related: ["/posts/d-post.html"]).join)
    gone = post_with(%r{<nav class="related-posts">.*?</nav>}m.match(html("posts/a-post.html"))[0], "")
    assert_match(/Related reading links \[\]/, post_problems(gone).join)
    assert_empty post_problems(gone, related: [])
  end

  def test_previous_and_next_links
    assert_match(/prev link \["\/posts\/b-post.html"\], expected \["\/posts\/x.html"\]/,
                 post_problems(adjacent: { "prev" => "/posts/x.html", "next" => nil }).join)
    assert_match(/next link \[\], expected/, post_problems(adjacent: { "prev" => "/posts/b-post.html", "next" => "/posts/n.html" }).join)
  end

  def test_noindex_and_published_times
    assert_match(/says noindex/, post_problems(post_with("max-image-preview:large", "noindex")).join)
    assert_match(/published time/, post_problems(post_with('published_time" content="2026-01-02', 'published_time" content="2026-01-03')).join)
    assert_match(/modified time/, post_problems(modified: Date.new(2026, 3, 1)).join)
  end

  # post.html opens the contents only when short (post_toc.rb's OPEN_MAX).
  def test_contents_start_open_only_when_short
    list = lambda do |n, open, mark = open|
      %(<details id="post-toc" class="post-toc"#{" open" if open}#{" data-wide-open" if mark}><summary>Contents</summary><ul>#{%(<li><a href="#s">S</a></li>) * n}</ul></details>)
    end
    with = ->(details) { post_with('<article class="post-content">', "#{details}<article class=\"post-content\">") }
    max = PostTocFilter::OPEN_MAX
    assert_empty post_problems(with.call(list.call(max, true)))
    assert_empty post_problems(with.call(list.call(max + 1, false)))
    assert_match(/contents \(#{max + 1} links\) start open/, post_problems(with.call(list.call(max + 1, true))).join)
    assert_match(/contents \(3 links\) start closed/, post_problems(with.call(list.call(3, false))).join)
    # data-wide-open exactly when open: the phone script acts on that mark.
    assert_match(/contents open without data-wide-open/, post_problems(with.call(list.call(3, true, false))).join)
    assert_match(/contents closed with data-wide-open/, post_problems(with.call(list.call(max + 1, false, true))).join)
  end

  # head.html falls back to the site's description, so a post_description.rb
  # that stopped running leaves every post with it.
  def test_a_post_with_the_sites_description_fails
    site = "Notes on papers and the systems around them, with the details kept."
    assert_empty post_problems(site_description: site)
    fallback = post_with('content="What the post covers, in more words than its title has."', %(content="#{site}"))
    assert_match(/meta description is the site's/, post_problems(fallback, site_description: site).join)
    assert_empty post_problems(fallback, site_description: "")
  end

  # head.html's <title> rule, the social card images, and translations.rb's
  # hreflang pair and language switcher: each removed in one case.
  def test_title_social_images_and_translation_links
    assert_match(/<title> "A Post", expected "A Post 논문 리뷰"/, post_problems(post_with("<title>A Post 논문 리뷰</title>", "<title>A Post</title>")).join)
    relative = post_with('og:image" content="https://example.org/assets', 'og:image" content="/assets')
    assert_match(/og:image.* is not an absolute URL/, post_problems(relative).join)
    no_hreflang = post_with(%r{<link rel="alternate" hreflang="en"[^>]*>}.match(html("posts/a-post.html"))[0], "")
    assert_match(/hreflang .*expected/, post_problems(no_hreflang).join)
    no_switch = post_with(%r{<nav class="language-switcher".*?</nav>}m.match(html("posts/a-post.html"))[0], "")
    assert_match(/no language-switcher link to its en twin/, post_problems(no_switch).join)
    assert_empty post_problems(post_with(%r{<link rel="alternate" hreflang=.*x-default[^>]*>}m.match(html("posts/a-post.html"))[0], "")
                                 .sub(%r{<nav class="language-switcher".*?</nav>}m, ""), twin: nil)
  end

  # x-default follows _data/i18n.yml's x_default: a pair with no post in that
  # language has none, and an x-default that names the other post fails.
  def test_x_default_is_the_configured_languages_post
    x_link = %r{<link rel="alternate" hreflang="x-default"[^>]*>}.match(html("posts/a-post.html"))[0]
    assert_empty post_problems(post_with(x_link, ""), x_default: nil)
    assert_match(/hreflang .*expected/, post_problems(x_default: nil).join)
    assert_match(/hreflang .*expected/, post_problems(x_default: POST_URL).join)
  end

  def test_citation_field
    assert_match(/does not show 13/, post_problems(citation: { "count" => 13, "shown" => "13" }).join)
    assert_match(/no count but is not hidden/, post_problems(citation: nil).join)
    assert_empty post_problems(post_with('data-count="12">', 'data-count="12" hidden>'), citation: nil)
    assert_match(/no citation field/, post_problems(citation_id: "arXiv:1111.11111").join)
    assert_match(/a paper_doi but no citation_id/, post_problems(citation_id: nil).join)
    assert_empty post_problems(citation_id: nil, no_record: true)
  end

  def test_images_tables_and_cover
    assert_match(/without loading=/, post_problems(post_with(' loading="lazy"', "")).join)
    assert_match(%r{no width=/height= on /assets/images/a.png}, post_problems(post_with(' width="10"', "")).join)
    assert_empty post_problems(post_with(' width="10"', ""), sized: ->(_) { false })
    assert_match(/1 table\(s\) outside/, post_problems(post_with('<div class="table-container">', "<div>")).join)
    assert_match(/cover credit .* is not on the page/, post_problems(post_with("Jane Doe", "Someone")).join)
    assert_match(/no title, credit and url/, post_problems(cover: :uncredited).join)
  end

  def test_block_html_shown_as_text
    assert_match(%r{</div> shows as text}, post_problems(source: "no escapes").join)
    assert_match(/no <article/, post_problems(post_with('<article class="post-content">', "<article>")).join)
  end

  def test_stub_with_noindex_or_another_target
    stub = html("posts/old-stub.html")
    assert_match(/says noindex/, SiteChecks.stub_problems("p.md", "/old", doc(stub.sub("<h1>", '<meta name="robots" content="noindex"><h1>')), "/posts/a-post.html", URL, "").join)
    assert_match(/does not redirect/, SiteChecks.stub_problems("p.md", "/old", doc(stub), "/posts/other.html", URL, "").join)
  end

  # --- site files -------------------------------------------------------------

  # CHECK_LIVE_SITEMAP: the live sitemap's post URLs join the recorded ones. One
  # with none fails only on a site that has published posts; a new fork's
  # sitemap lists pages alone, also on the deploy that adds its first post.
  def test_live_sitemap_posts
    sitemap = "#{URL}/blog/sitemap.xml"
    body = "<urlset><url><loc>#{URL}/blog/about/</loc></url><url><loc>#{URL}/blog/posts/a-post.html</loc></url></urlset>"
    assert_equal [["/posts/a-post.html"], []], SiteChecks.live_sitemap(body, "/blog", sitemap, ["/posts/a-post.html"])
    pages = "<urlset><url><loc>#{URL}/blog/about/</loc></url></urlset>"
    assert_equal [[], []], SiteChecks.live_sitemap(pages, "/blog", sitemap, [])
    assert_equal [[], ["#{sitemap}: no post URLs in it"]], SiteChecks.live_sitemap(pages, "/blog", sitemap, ["/posts/a-post.html"])
  end

  def test_site_file_failures
    Dir.mktmpdir do |dir|
      FileUtils.cp_r("#{SITE}/.", dir)
      write = ->(rel, body) { File.write(File.join(dir, rel), body) }
      write.call("sitemap.xml", "\uFEFF#{File.read(File.join(SITE, "sitemap.xml"))}")
      write.call("feed.xml", "<?xml version=\"1.0\"?><feed><entry></feed>")
      write.call("robots.txt", "User-agent: *\nDisallow: /\n")
      write.call("notes.md", "draft")
      found = SiteChecks.site_file_problems(dir, URL).first.join("\n")
      assert_match(/sitemap.xml does not start with '<\?xml'/, found)
      assert_match(/feed.xml is not well-formed XML/, found)
      assert_match(/robots.txt disallows the whole site/, found)
      assert_match(%r{robots.txt does not name https://example.org/sitemap.xml}, found)
      assert_match(%r{/notes.md: an authoring source}, found)

      write.call("sitemap.xml", %(<?xml version="1.0"?><urlset><url><loc>https://other.org/a%20b.html</loc></url></urlset>))
      found = SiteChecks.site_file_problems(dir, URL).first.join("\n")
      assert_match(/escaped space/, found)
      assert_match(%r{outside https://example.org/}, found)
      write.call("sitemap.xml", %(<?xml version="1.0"?><urlset></urlset>))
      assert_match(/lists no URLs/, SiteChecks.site_file_problems(dir, URL).first.join)
      File.delete(File.join(dir, "robots.txt"))
      assert_match(/robots.txt is missing/, SiteChecks.site_file_problems(dir, URL).first.join)
    end
  end
end
