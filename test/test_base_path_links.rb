# frozen_string_literal: true
#
# Unit tests for _plugins/base_path_links.rb.

require "minitest/autorun"
require_relative "../_plugins/base_path_links"

class TestBasePathLinks < Minitest::Test
  HTML = %(<p><a href="/about/">about</a> <img src="/assets/images/x.png" alt="x"></p>)

  # A user site (this one): the content comes back as it was, the same object.
  def test_no_base_path_changes_nothing
    assert_same HTML, BasePathLinks.apply(HTML, "")
    assert_same HTML, BasePathLinks.apply(HTML, nil)
  end

  def test_root_relative_links_and_images_get_the_base_path
    assert_equal %(<p><a href="/myblog/about/">about</a> <img src="/myblog/assets/images/x.png" alt="x"></p>),
                 BasePathLinks.apply(HTML, "/myblog")
    assert_equal %(<a class="glightbox" href='/myblog/a.png'>), BasePathLinks.apply(%(<a class="glightbox" href='/a.png'>), "/myblog/")
    assert_equal %(<a href="/myblog/">home</a>), BasePathLinks.apply(%(<a href="/">home</a>), "/myblog")
  end

  def test_other_links_are_left_alone
    [%(<a href="/myblog/about/">), %(<a href="/myblog">), %(<a href="https://example.org/x">), %(<img src="//cdn.org/x.png">),
     %(<a href="#sec">), %(<a href="x.html">), %(<a href="mailto:a@b.c">)].each do |html|
      assert_equal html, BasePathLinks.apply(html, "/myblog"), html
    end
  end

  # Already under the base path, in every form a URL can end it in.
  def test_the_base_path_itself_is_already_prefixed
    %w[/myblog /myblog/ /myblog?q=1 /myblog#top /myblog/a.html].each do |url|
      assert_equal %(<a href="#{url}">), BasePathLinks.apply(%(<a href="#{url}">), "/myblog"), url
    end
    # A sibling whose name only starts with the base path is not under it.
    assert_equal %(<a href="/myblog/myblogger/">), BasePathLinks.apply(%(<a href="/myblogger/">), "/myblog")
  end

  def test_srcset_poster_and_every_attribute_of_a_tag
    assert_equal %(<img src="/b/x.png" srcset="/b/x-960.png 960w, /b/x.png 1920w,https://o.org/y.png 2x" alt="x">),
                 BasePathLinks.apply(%(<img src="/x.png" srcset="/x-960.png 960w, /x.png 1920w,https://o.org/y.png 2x" alt="x">), "/b")
    assert_equal %(<video poster="/b/p.jpg" controls src="/b/v.mp4"></video>),
                 BasePathLinks.apply(%(<video poster="/p.jpg" controls src="/v.mp4"></video>), "/b")
    # Text inside another value is not an attribute, and may hold ">".
    assert_equal %(<img alt="A -> src='/x'" src="/b/y.png">), BasePathLinks.apply(%(<img alt="A -> src='/x'" src="/y.png">), "/b")
  end

  # A tag shown as an example is escaped text by now, not a tag.
  def test_code_is_not_rewritten
    code = %(<pre><code>&lt;a href="/about/"&gt;</code></pre><p>a href="/x" in prose</p>)
    assert_equal code, BasePathLinks.apply(code, "/myblog")
  end
end
