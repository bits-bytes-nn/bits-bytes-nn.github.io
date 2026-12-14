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

  # A tag shown as an example is escaped text by now, not a tag.
  def test_code_is_not_rewritten
    code = %(<pre><code>&lt;a href="/about/"&gt;</code></pre><p>a href="/x" in prose</p>)
    assert_equal code, BasePathLinks.apply(code, "/myblog")
  end
end
