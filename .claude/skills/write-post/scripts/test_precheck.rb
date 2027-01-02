# frozen_string_literal: true

# ruby .claude/skills/write-post/scripts/test_precheck.rb
require "fileutils"
require "json"
require "minitest/autorun"
require "open3"
require "tmpdir"
require_relative "precheck"

class TestPrecheck < Minitest::Test
  FM = "---\nlayout: post\ntitle: \"T\"\ncategories: [\"Insights\", \"Agentic-AI\"]\n---\n"
  PAPER_FM = FM.sub("Insights", "Paper Reviews")
  SCRIPT = File.expand_path("precheck.rb", __dir__)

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

  def test_prose_patterns_regex_precision_and_no_double_counting
    # False positives must NOT trigger: 궁극적으로, 경로의, 미래형 -ㄹ 것입니다
    fp = metrics("궁극적으로 경로의 비용이 줄어들 것입니다. 앞으로의 워크플로의 변화도 도움이 될 것입니다.\n")
    assert_equal 0.0, fp["connective"]
    assert_equal 0.0, fp["calque"]
    assert_equal 0.0, fp["noun_frame"]

    # True positives MUST trigger
    tp = metrics("속도가 극적으로 빨라졌습니다. 새 모델로의 전환이 핵심인 것입니다.\n")
    assert_operator tp["connective"], :>, 0
    assert_operator tp["calque"], :>, 0
    assert_operator tp["noun_frame"], :>, 0

    # Antithesis must NOT be double-counted in staging
    anti = metrics("속도가 아니라 비용입니다. 크기가 아니라 구조입니다.\n")
    assert_operator anti["antithesis"], :>, 0
    assert_equal 0.0, anti["staging"]
  end

  def test_a_decimal_point_does_not_end_a_sentence
    m = metrics("점수는 3.5점입니다, 그리고 오릅니다. 둘째 문장입니다.\n")
    assert_equal 2, m["sentences"]
    assert_in_delta 50.0, m["comma_sentences_pct"]
  end

  def test_sentences_and_korean_sentence_handle_abbreviations_citations_and_bold_endings
    body = <<~MD
      Smith et al. 연구는 성능을 높였습니다([Paper](https://example.org/p)).
      **핵심 결론은 비용이 줄어든다는 점입니다.**
      1. 첫 번째 항목입니다.
      2. 두 번째 항목입니다.
    MD
    m = metrics(body)
    assert_equal 4, m["sentences"]
  end

  def test_list_markers_and_bold_prefixes_do_not_corrupt_top_opening_pct
    body = <<~MD
      - **`Local`:** 첫 항목입니다.
      - **`Global`:** 둘째 항목입니다.
      - 셋째 항목입니다.
      - 넷째 항목입니다.
    MD
    m = metrics(body)
    assert_equal 4, m["sentences"]
    assert_in_delta 25.0, m["top_opening_pct"]
  end

  def test_repeated_openings_count_korean_sentences
    m = metrics("이 모델은 빠릅니다. 이 모델은 작습니다. 그 결과가 좋습니다.\n")
    assert_equal 3, m["sentences"]
    assert_in_delta 200.0 / 3, m["top_opening_pct"]
  end

  def test_hard_failures_emoji_keycap_flag_indented_h1_and_table_status_only
    clean = FM + "```\n# comment\n```\n  ```\n# also code\n  ```\n## 절\n| 항목 | ✅ | ❌ | ⚠️ |\n화살표 ↔ 입니다.\n`🚀` 코드입니다.\n<!-- 🚀 숨김 -->\n"
    assert_empty Precheck.hard_failures(clean)

    fails = Precheck.hard_failures(FM + "  # 들여쓴 제목\n좋습니다 🚀 1️⃣ 🇰🇷\n| 표 | 🚀 |\n")
    assert_equal 5, fails.size
    assert_match(/a `#` heading/, fails.join("\n"))
    assert_match(/emoji 🚀/, fails.join("\n"))
    assert_match(/emoji 1️⃣/, fails.join("\n"))
    assert_match(/emoji 🇰🇷/, fails.join("\n"))
  end

  def test_parser_handles_bom_crlf_block_yaml_fences_html_comments_and_attrs
    raw = "\uFEFF---\r\nlayout: post\r\ntitle: \"T\"\r\ncategories:\r\n  - Paper Reviews\r\n  - Agentic-AI\r\n---\r\n" \
          "````markdown\r\n```python\r\nx = '🚀'\r\n```\r\n````\r\n" \
          "> ```python\r\n> # 🚀 quoted fence\r\n> ```\r\n" \
          "인라인 ``a ` 🚀 — **x**` b`` 입니다.\r\n" \
          "<a class=\"glightbox\" data-glightbox=\"description: A -> B — **bold**\">링크</a>\r\n" \
          "--- \r\n" \
          "실제 본문입니다.\r\n"
    assert_equal "Paper Reviews", Precheck.post_type(raw)
    assert_equal "논문", Precheck.genre(raw)
    assert_empty Precheck.hard_failures(raw)
    m = Precheck.analyse(raw).metrics
    assert_equal 0.0, m["dash"]
    assert_equal 0.0, m["bold"]
  end

  def test_url_parity_hard_failure_and_exclusions
    clean = FM + <<~MD
      본문은 [문서 A](https://docs.aws.amazon.com/a)와 [위키](https://en.wikipedia.org/wiki/Closure_(computer_science))를 봅니다.
      ![그림](https://raw.githubusercontent.com/org/repo/main/fig.png "Figure 1")
      *그림: [저장소](https://github.com/org/repo), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), [MIT](https://opensource.org/licenses/MIT).*

      <!--
      ## 참고문헌
      - [주석 링크](https://docs.aws.amazon.com/commented)
      -->

      ```turtle
      @prefix ex: <https://example.com/ns#> .
      ```

      ## 참고문헌

      - [문서 A](https://docs.aws.amazon.com/a)
      - [위키](https://en.wikipedia.org/wiki/Closure_(computer_science))
      - [저장소](https://github.com/org/repo)
    MD
    assert_empty Precheck.hard_failures(clean)

    broken = FM + <<~MD
      본문은 [문서 A](https://docs.aws.amazon.com/a)와 [빠진 B](https://docs.aws.amazon.com/b)를 봅니다.

      ## 참고문헌

      - [문서 A](https://docs.aws.amazon.com/a)
      - [고아 C](https://docs.aws.amazon.com/c)
    MD
    fails = Precheck.hard_failures(broken)
    assert_equal 2, fails.size
    assert_match(/body URL\(s\) missing from References/, fails[0])
    assert_match(/References URL\(s\) not cited in body/, fails[1])
  end

  def test_ol_continuity_matches_kramdown_gfm_indentation_and_wrapping
    clean = FM + <<~MD
      1. 첫째 항목이
      다음 줄로 이어집니다.
      - 하위 불릿도 빈 줄 없이 이어집니다.

      2. 둘째입니다.

         ```python
         x = 1
         ```

      3. 셋째입니다.
    MD
    assert_empty Precheck.hard_failures(clean)

    # Unindented fence breaks <ol>
    broken_unindented = FM + <<~MD
      1. 첫째입니다.
      2. 둘째입니다.

      ```python
      x = 1
      ```

      3. 셋째입니다.
    MD
    fails1 = Precheck.hard_failures(broken_unindented)
    assert_equal 1, fails1.size
    assert_match(/ordered list resumes at `3\.`/, fails1.first)

    # 2-space indented fence after blank line ALSO breaks <ol> in Kramdown (needs >= 3 spaces for `1. `)
    broken_2sp = FM + <<~MD
      1. 첫째입니다.

        ```python
        x = 1
        ```

      2. 둘째입니다.
    MD
    fails2 = Precheck.hard_failures(broken_2sp)
    assert_equal 1, fails2.size
    assert_match(/ordered list resumes at `2\.`/, fails2.first)

    # No-blank-line fence/blockquote stays in single <ol> in Kramdown GFM
    tight = FM + <<~MD
      1. 첫째입니다.
      ```python
      x = 1
      ```
      2. 둘째입니다.
      > 인용
      3. 셋째입니다.
    MD
    assert_empty Precheck.hard_failures(tight)

    # Unindented HTML comment after blank line splits <ol> in Kramdown GFM
    comment_split = FM + <<~MD
      1. 첫째입니다.

      <!-- 주석 -->

      2. 둘째입니다.
    MD
    fails3 = Precheck.hard_failures(comment_split)
    assert_equal 1, fails3.size
    assert_match(/ordered list resumes at `2\.`/, fails3.first)
  end

  def test_excalidraw_json_checks_font_hangul_arrows_and_non_ascii_advisory
    Dir.mktmpdir do |root|
      File.write(File.join(root, "_config.yml"), "title: test\n")
      img_dir = File.join(root, "assets", "images")
      FileUtils.mkdir_p(img_dir)

      File.write(File.join(img_dir, "ok.excalidraw"), JSON.generate(
        elements: [
          { type: "text", fontFamily: 5, text: "A -> B", isDeleted: false },
          { type: "text", fontFamily: 5, text: "— Lütke", isDeleted: false },
          { type: "text", fontFamily: 1, text: "삭제됨", isDeleted: true }
        ]
      ))
      File.write(File.join(img_dir, "bad.excalidraw"), JSON.generate(
        elements: [
          { type: "text", fontFamily: 1, text: "Plain font", isDeleted: false },
          { type: "text", fontFamily: 5, text: "한글 → 금지", isDeleted: false }
        ]
      ))

      ok_post = FM + "![ok](/assets/images/ok.png)\n"
      assert_empty Precheck.hard_failures(ok_post, repo_root: root)
      adv = Precheck.advisories(ok_post, repo_root: root)
      assert_equal 1, adv.size
      assert_match(/non-ASCII glyph/, adv.first)

      bad_post = FM + "![bad](/assets/images/bad.png)\n"
      fails = Precheck.hard_failures(bad_post, repo_root: root)
      assert_equal 2, fails.size
      assert_match(/fontFamily: 5/, fails.join("\n"))
      assert_match(/Hangul\/unsupported arrow/, fails.join("\n"))

      # Non-object JSON or malformed elements must return hard failure, never crash
      %w[null [] {"elements":[null]}].each_with_index do |payload, idx|
        File.write(File.join(img_dir, "weird#{idx}.excalidraw"), payload)
        p_text = FM + "![w](/assets/images/weird#{idx}.PNG)\n"
        res = Precheck.hard_failures(p_text, repo_root: root)
        if idx < 2
          assert_equal 1, res.size
          assert_match(/invalid Excalidraw schema/, res.first)
        else
          assert_empty res
        end
      end
    end
  end

  def test_twin_parity_checks_english_twin_without_aborting
    Dir.mktmpdir do |d|
      ko = File.join(d, "2026-12-20-sample.md")
      en = File.join(d, "2026-12-20-sample-en.md")
      File.write(ko, <<~MD)
        ---
        layout: post
        title: "샘플"
        categories: ["Insights", "Agentic-AI"]
        lang: ko
        translation_id: sample
        ---
        ## 첫 절
        ![a](/assets/images/a.png)
        [Doc](https://docs.aws.amazon.com/a)
      MD
      File.write(en, <<~MD)
        ---
        layout: post
        title: "Sample"
        categories: ["Insights", "Agentic-AI"]
        lang: en
        translation_id: sample
        ---
        ## First section
        ## Extra section
        ![a](/assets/images/a.svg)
        [Doc](https://docs.aws.amazon.com/b)
      MD
      r = Precheck.report(en, Dir[File.join(d, "*.md")])
      assert r["korean_prose_skipped"]
      assert_equal 3, r["hard"].size
      assert_match(/H2 count mismatch/, r["hard"].join("\n"))
      assert_match(/image path mismatch/, r["hard"].join("\n"))
      assert_match(/external URL mismatch/, r["hard"].join("\n"))

      # Symmetric twin parity even if KO omits explicit `lang: ko`
      File.write(ko, File.read(ko).sub("lang: ko\n", ""))
      r_ko = Precheck.report(ko, Dir[File.join(d, "*.md")])
      assert_equal 3, r_ko["hard"].size
    end
  end

  def test_advisories_nested_parens_and_raw_commit_hash
    body = "이 기능은 commit a1b2c3d 기준이며 설정(예: 제한(5분))이 필요합니다.\n"
    adv = Precheck.advisories(FM + body)
    assert_equal 2, adv.size
    assert_match(/nested parentheses/, adv.join("\n"))
    assert_match(/raw commit hash `a1b2c3d`/, adv.join("\n"))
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

  def test_antithesis_chain_span_exact_boundary
    # Distance = 4 sentences (> CHAIN_SPAN 3) -> NOT a chain
    far = Precheck.analyse(FM + "속도가 아니라 비용입니다. 둘째입니다. 셋째입니다. 넷째입니다. 도구가 아니라 습관입니다.\n")
    assert_empty far.chains

    # Distance = 3 sentences (== CHAIN_SPAN 3) -> IS a chain
    edge = Precheck.analyse(FM + "속도가 아니라 비용입니다. 둘째입니다. 셋째입니다. 도구가 아니라 습관입니다.\n")
    assert_equal 1, edge.chains.size
  end

  def test_median_handles_empty_odd_and_even
    assert_nil Precheck.median([])
    assert_equal 2, Precheck.median([3, 1, 2])
    assert_in_delta 2.5, Precheck.median([4, 1, 3, 2])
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

  def test_cli_human_and_json_modes_exit_codes_and_english_post
    Dir.mktmpdir do |d|
      ok_ko = File.join(d, "2026-12-20-ok.md")
      ok_en = File.join(d, "2026-12-20-ok-en.md")
      bad_ko = File.join(d, "2026-12-20-bad.md")
      File.write(ok_ko, FM + "깔끔한 한국어 문장입니다.\n")
      File.write(ok_en, FM.sub("---\n", "---\nlang: en\n") + "Clean English prose.\n")
      File.write(bad_ko, FM + "# 금지된 본문 제목\n")

      out, _err, st = Open3.capture3("ruby", SCRIPT, "--json", ok_ko)
      assert st.success?, out
      parsed = JSON.parse(out)
      assert_equal true, parsed["pass"]
      assert_equal false, parsed["korean_prose_skipped"]

      out_en, _err_en, st_en = Open3.capture3("ruby", SCRIPT, "--json", ok_en)
      assert st_en.success?, out_en
      assert_equal true, JSON.parse(out_en)["korean_prose_skipped"]

      out_bad, _err_bad, st_bad = Open3.capture3("ruby", SCRIPT, "--json", bad_ko)
      refute st_bad.success?
      assert_equal false, JSON.parse(out_bad)["pass"]
    end
  end
end
