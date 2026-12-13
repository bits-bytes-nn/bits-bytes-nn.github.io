# frozen_string_literal: true

# ruby .claude/skills/write-post/scripts/test_precheck.rb
require "minitest/autorun"
require "tmpdir"
require_relative "precheck"

class TestPrecheck < Minitest::Test
  FM = "---\nlayout: post\ntitle: \"T\"\ncategories: [\"Insights\", \"Agentic-AI\"]\n---\n"
  PAPER_FM = FM.sub("Insights", "Paper Reviews")

  def metrics(body, fm = FM) = Precheck.analyse(fm + body).metrics

  def test_counts_prose_but_not_code_math_tables_quotes_or_inline_code
    m = metrics(<<~MD)
      본문입니다 — 하나. **굵게** 씁니다. `a — **b**` 코드입니다.

      ```
      code — **x**
      ```

        ~~~
        indented — **fence**
        ~~~

      $$a — b$$

      | 표 — 칸 |
      > 인용 — 문장입니다.
    MD
    assert_in_delta 1000.0 / m["words"], m["dash"]
    assert_in_delta 1000.0 / m["words"], m["bold"]
  end

  def test_an_html_tag_is_dropped_but_a_comparison_is_not
    t = Precheck.prose("값은 p < .05 입니다. 다음 문장도 셉니다.\n<figure\n  class=\"x\">\n</figure>\n")
    assert_includes t, "다음 문장도 셉니다"
    assert_equal 4, t.count("\n")
  end

  def test_pattern_groups_come_from_the_yaml
    m = metrics("이것은 방식입니다. 결국 그렇습니다.\n")
    assert_operator m["noun_frame"], :>, 0
    assert_operator m["connective"], :>, 0
    assert_equal 0.0, m["calque"]
  end

  def test_a_decimal_point_does_not_end_a_sentence
    m = metrics("점수는 3.5점입니다, 그리고 오릅니다. 둘째 문장입니다.\n")
    assert_equal 2, m["sentences"]
    assert_in_delta 50.0, m["comma_sentences_pct"]
  end

  def test_repeated_openings_count_korean_sentences
    m = metrics("이 모델은 빠릅니다. 이 모델은 작습니다. 그 결과가 좋습니다.\n")
    assert_equal 3, m["sentences"]
    assert_in_delta 200.0 / 3, m["top_opening_pct"]
  end

  def test_hard_failures_real_emoji_and_body_h1_but_not_table_marks_or_code
    clean = FM + "```\n# comment\n```\n  ```\n# also code\n  ```\n## 절\n| 항목 | ✓ | ✔ |\n화살표 ↔ 입니다.\n`🚀` 코드입니다.\n"
    assert_empty Precheck.hard_failures(clean)
    fails = Precheck.hard_failures(FM + "# 제목\n좋습니다 🚀\n")
    assert_equal 2, fails.size
    assert_match(/line 6: a `#` heading/, fails.join)
    assert_match(/line 7: emoji/, fails.join)
  end

  # Line numbers count the file's lines, through blank lines, headings, tables,
  # removed code and multi-line HTML.
  def test_lexicon_hits_carry_the_file_line
    text = FM + "\n첫 줄입니다.\n\n## 절\n\n| a | b |\n\n```\n코드\n```\n<figure\n class=\"x\">\n</figure>\n이 결과는 핵심을 짚습니다.\n"
    hit = Precheck.analyse(text).hits.find { |e, _, _| e.headword == "짚다" }
    refute_nil hit
    assert_equal text.lines.index { |l| l.include?("짚습니다") } + 1, hit[1]
  end

  def test_the_genre_follows_the_post_type
    assert_equal "보고서", Precheck.genre(FM)
    assert_equal "논문", Precheck.genre(PAPER_FM)
  end

  # Through Precheck.lexicon itself: every regex compiles, skip_genres is
  # honoured, the guidance is the genre's, and each entry passes the lexicon's
  # own positive and negative examples as precheck matches them.
  def test_the_lexicon_as_precheck_loads_it
    raw = JSON.parse(File.read(Precheck::LEXICON_PATH))["entries"]
    %w[보고서 논문].each do |g|
      entries = Precheck.lexicon(g)
      assert_equal raw.count { |e| !Array(e["skip_genres"]).include?(g) }, entries.size, g
      raw_by_id = raw.to_h { |e| [e["id"], e] }
      failures = entries.flat_map do |e|
        r = raw_by_id[e.id]
        assert_equal r.dig("how", g), e.how
        hit = ->(s) { !Precheck.lexicon_hits([[1, s]], [e]).empty? }
        Array(r["test_detect_pos"]).reject(&hit).map { |s| "#{e.id} misses: #{s}" } +
          Array(r["test_detect_neg"]).select(&hit).map { |s| "#{e.id} wrongly hits: #{s}" }
      end
      assert_empty failures, g
    end
  end

  def test_only_the_change_tier_counts_toward_the_lexicon_metric
    m = metrics("이 모델은 레이어가 많습니다. 이 결과는 핵심을 짚습니다.\n")
    assert_in_delta 1000.0 / m["words"], m["lexicon_change"]
  end

  def test_antithesis_chains_need_two_close_together
    one = Precheck.analyse(FM + "속도가 아니라 비용입니다. 다음 문장입니다. 또 다른 문장입니다. 넷째입니다. 다섯째입니다.\n")
    assert_empty one.chains
    two = Precheck.analyse(FM + "속도가 아니라 비용입니다. 다음 문장입니다.\n도구가 아니라 습관입니다.\n")
    assert_equal 1, two.chains.size
    assert_equal [6, 7], two.chains.first.map(&:first)
  end

  def test_report_compares_with_the_same_type_and_skips_english_and_itself
    Dir.mktmpdir do |d|
      plain = "그 값은 작습니다. " * 60
      dashy = "그 값은 — 작습니다. " * 60
      3.times { |i| File.write(File.join(d, "2026-01-0#{i + 1}-i.md"), FM + plain) }
      2.times { |i| File.write(File.join(d, "2026-01-1#{i + 1}-p.md"), PAPER_FM + dashy) }
      File.write(File.join(d, "2026-01-08-x.md"), FM.sub("---\n", "---\nlang: en\n") + dashy)
      File.write(File.join(d, "2026-01-09-x-en.md"), FM + dashy)
      draft = File.join(d, "2026-02-01-draft.md")
      File.write(draft, FM + dashy)
      r = Precheck.report(draft, Dir[File.join(d, "*.md")])
      assert_equal [3, 5], [r["same"], r["all"]]
      _, mine, same, all = r["rows"].assoc("dash")
      assert_operator mine, :>, 0
      assert_equal 0.0, same
      assert_equal 0.0, all
    end
  end
end
