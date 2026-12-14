# frozen_string_literal: true
#
# Unit tests for _plugins/post_toc.rb.

require "minitest/autorun"
require_relative "../_plugins/post_toc"

class TestPostToc < Minitest::Test
  def toc(html)
    Object.new.extend(PostTocFilter).post_toc(html)
  end

  def test_one_entry_per_h2_with_an_id
    html = %(<h2 id="a">One</h2><p>x</p><h3 id="b">Sub</h3><h2>No id</h2><h2 data-id="d">Data</h2><h2 id="c" class="k">Two</h2><h2 id="e">Three</h2><h2 id="f">Four</h2><h2 id="g">Five</h2>)
    assert_equal [{ "id" => "a", "text" => "One", "num" => 1, "children" => [] },
                  { "id" => "c", "text" => "Two", "num" => 2, "children" => [] },
                  { "id" => "e", "text" => "Three", "num" => 3, "children" => [] },
                  { "id" => "f", "text" => "Four", "num" => 4, "children" => [] },
                  { "id" => "g", "text" => "Five", "num" => 5, "children" => [] }], toc(html)
  end

  # RAPTOR, LLaMA and GraphRAG: two h2s, each with many h3s.
  def test_too_few_h2s_bring_in_the_h3s_unnumbered
    html = %(<h2 id="a">Part 1</h2><h3 id="a1">One</h3><h3 id="a2">Two</h3><h2 id="b">Part 2</h2><h3 id="b1">Three</h3><h4 id="x">No</h4>)
    entries = toc(html)
    assert_equal %w[a b], entries.map { |e| e["id"] }
    assert_equal [%w[a1 a2], %w[b1]], entries.map { |e| e["children"].map { |c| c["id"] } }
    assert((entries + entries.flat_map { |e| e["children"] }).all? { |e| e["num"].nil? })
  end

  # Llama 2: three h2s over 47 h3s listed three entries. A list of h2s that
  # short brings in the h3s however many h2s there are.
  def test_a_short_h2_list_brings_in_the_h3s
    h2s = %w[a b c d].map { |id| %(<h2 id="#{id}">#{id}</h2><h3 id="#{id}1">#{id}1</h3>) }
    entries = toc(h2s.join)
    assert_equal %w[a b c d], entries.map { |e| e["id"] }
    assert_equal [%w[a1], %w[b1], %w[c1], %w[d1]], entries.map { |e| e["children"].map { |c| c["id"] } }
  end

  # A list of SHORT h2s or more is a contents list already (QLoRA: 17 h2s, 18
  # h3s); the h3s would only lengthen it.
  def test_enough_h2s_keep_the_h3s_out
    html = %w[a b c d e].map { |id| %(<h2 id="#{id}">#{id}</h2><h3 id="#{id}1">#{id}1</h3>) }.join
    entries = toc(html)
    assert_equal %w[a b c d e], entries.map { |e| e["id"] }
    assert(entries.all? { |e| e["children"].empty? && e["num"] })
  end

  def test_a_short_h2_list_without_h3s_stays_numbered
    entries = toc(%(<h2 id="a">A</h2><h2 id="b">B</h2><h2 id="c">C</h2>))
    assert_equal [1, 2, 3], entries.map { |e| e["num"] }
  end

  def test_an_h3_before_any_h2_is_listed_as_a_section
    entries = toc(%(<h3 id="p">Preface</h3><h2 id="a">A</h2><h3 id="a1">A1</h3>))
    assert_equal %w[p a], entries.map { |e| e["id"] }
    assert_equal [[], %w[a1]], entries.map { |e| e["children"].map { |c| c["id"] } }
  end

  def test_two_h2s_and_no_h3s_stay_too_short_to_show
    assert_equal [], toc(%(<h2 id="a">A</h2><h2 id="b">B</h2>))
  end

  def test_tags_are_stripped_and_entities_kept
    assert_equal "The &lt;think&gt; token", toc(%(<h2 id="t">The <code>&lt;think&gt;</code> token</h2><h2 id="u">U</h2><h2 id="v">V</h2>)).first["text"]
  end

  def test_self_numbered_headings_get_no_number
    assert_nil toc(%(<h2 id="a">1. 배경</h2><h2 id="b">2. 방법</h2><h2 id="c">결론</h2>)).first["num"]
    assert_equal 1, toc(%(<h2 id="a">배경</h2><h2 id="b">방법</h2><h2 id="c">결론</h2>)).first["num"]
    assert_equal 1, toc(%(<h2 id="a">1. 배경</h2><h2 id="b">방법</h2><h2 id="c">결론</h2>)).first["num"]
  end

  # Open, Llama 2's 50 links pushed its article from 1119px to 2639px on a
  # desktop. Up to OPEN_MAX links (every h2-only list, QLoRA's 17 the longest)
  # it starts open; a longer one, any list with h3s in it so far, closed.
  def test_how_many_links_and_whether_it_starts_open
    filter = Object.new.extend(PostTocFilter)
    h2s = ->(n) { (1..n).map { |i| %(<h2 id="s#{i}">S#{i}</h2>) }.join }
    short = toc(h2s.call(PostTocFilter::OPEN_MAX))
    assert_equal PostTocFilter::OPEN_MAX, filter.toc_links(short)
    assert filter.toc_open(short)
    long = toc(h2s.call(PostTocFilter::OPEN_MAX + 1))
    refute filter.toc_open(long)
    nested = toc(%w[a b].map { |id| %(<h2 id="#{id}">#{id}</h2>) + (1..10).map { |i| %(<h3 id="#{id}#{i}">x</h3>) }.join }.join)
    assert_equal 22, filter.toc_links(nested)
    refute filter.toc_open(nested)
    assert_equal 0, filter.toc_links([])
  end

  def test_no_headings
    assert_equal [], toc("<p>Text</p>")
  end
end
