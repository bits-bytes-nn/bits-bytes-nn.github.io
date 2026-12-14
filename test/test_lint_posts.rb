# frozen_string_literal: true
#
# Unit tests for script/lint-posts.rb. Each case is a defect that shipped in a
# post here, cut down to the lines that show it.

require "minitest/autorun"
require "tmpdir"
require "fileutils"
require_relative "../script/lint-posts"
require_relative "../_plugins/image_dimensions"

class TestLintPosts < Minitest::Test
  # The rules run on a fixed spec, so they test the same whatever the site's
  # own spec lists; the site's is held to its own consistency at the end.
  SPEC = PostLint.spec(File.expand_path("fixtures/post_conventions.yml", __dir__))
  SITE_SPEC = PostLint.spec

  FRONT = <<~YAML
    layout: post
    title: "Mistral 7B"
    subtitle: "GQA와 슬라이딩 윈도우 어텐션으로 효율을 높인 7B 언어 모델"
    paper_author: "Mistral AI"
    categories: ["Paper Reviews", "Language-Models"]
    tags: ["Sliding-Window-Attention", "Efficient-Attention"]
    cover: /assets/images/language-models.jpg
    use_math: true
  YAML

  def lint(body = "Text.\n", front: FRONT, path: "_posts/2025-02-27-mistral-7b.md", spec: SPEC)
    PostLint.check(PostLint.parse(path, "---\n#{front}---\n#{body}"), spec)
  end

  def assert_finding(pattern, findings)
    assert findings.any? { |f| f.match?(pattern) }, "expected #{pattern.inspect} in #{findings.inspect}"
  end

  def test_a_conforming_post_passes
    assert_equal [], lint("Intro.\n\n$$W_0 x$$\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
  end

  def test_rejects_author_and_a_person_list_as_paper_author
    found = lint(front: FRONT.sub('paper_author: "Mistral AI"', 'author: "Preston Rasmussen et al."'))
    assert_finding(/key `author`/, found)
    assert_finding(/key `last_modified_at`/, lint(front: "#{FRONT}last_modified_at: 2026-01-01\n"))
    assert_finding(/paper_author must name/, found)
    assert_finding(/paper_author must name/, lint(front: FRONT.sub('"Mistral AI"', '"Rasmussen et al."')))
  end

  def test_an_insights_post_takes_the_type_cover
    # Language-Models has its own image; the type's still wins.
    front = FRONT.sub('"Paper Reviews", "Language-Models"', '"Insights", "Language-Models"').sub("paper_author: \"Mistral AI\"\n", "")
    assert_equal [], lint(front: front.sub("language-models.jpg", "insights.jpg"))
    assert_finding(/cover for Insights/, lint(front: front))
  end

  def test_a_topic_without_an_image_takes_any_existing_one
    # A topic added without an image stays legal; any file in the repo will do
    # (here an image the tests ship, so no site image is assumed).
    spec = SPEC.merge("topics" => SPEC["topics"].merge("Agentic-AI" => nil))
    front = FRONT.sub('"Paper Reviews", "Language-Models"', '"Tech Guides", "Agentic-AI"').sub("paper_author: \"Mistral AI\"\n", "")
    assert_equal [], lint(front: front.sub("/assets/images/language-models.jpg", "/test/fixtures/cover.png"), spec: spec)
    assert_finding(/does not exist/, lint(front: front.sub("language-models.jpg", "nope.jpg"), spec: spec))
  end

  def test_a_paper_post_needs_a_subtitle_other_than_its_title
    assert_finding(/need a subtitle/, lint(front: FRONT.sub(/^subtitle: .*\n/, "")))
    assert_finding(/need a subtitle/, lint(front: FRONT.sub(/^subtitle: .*$/, 'subtitle: "Mistral 7B"')))
    insights = FRONT.sub('"Paper Reviews"', '"Insights"').gsub(/^(subtitle|paper_author): .*\n/, "").sub("language-models.jpg", "insights.jpg")
    assert_equal [], lint(front: insights)
  end

  def test_every_spec_cover_has_a_credit
    # Their license wants the credit visible; _layouts/post.html prints it from here.
    credits = YAML.load_file(File.expand_path("../_data/covers.yml", __dir__))
    covers = SITE_SPEC["types"].values.filter_map { |t| t.to_h["cover"] } + SITE_SPEC["topics"].values.compact
    assert_equal [], covers.uniq - credits.keys, "add title, credit and url for these covers to _data/covers.yml"
  end

  # _includes/cover.html offers these copies by name and labels the original 1920w.
  def test_every_cover_has_its_phone_and_tablet_copies
    config = YAML.load_file(File.join(PostLint::ROOT, "_config.yml"))
    covers = SITE_SPEC["types"].values.filter_map { |t| t.to_h["cover"] } + SITE_SPEC["topics"].values.compact + [config["cover"]]
    covers.uniq.each do |cover|
      file = File.join(PostLint::ROOT, cover)
      assert_equal 1920, ImageDimensions.read(File.binread(file))&.first, "#{cover} is not 1920px wide"
      [960, 1280].each do |width|
        copy = file.sub(/(\.\w+)\z/, "-#{width}\\1")
        hint = "#{copy}: run script/cover-variants.sh #{cover.delete_prefix('/')}"
        assert File.file?(copy), hint
        assert_equal width, ImageDimensions.read(File.binread(copy))&.first, hint
      end
      ["", "-960", "-1280"].each do |suffix|
        webp = file.sub(/\.\w+\z/, "#{suffix}.webp")
        hint = "#{webp}: run script/cover-variants.sh #{cover.delete_prefix('/')}"
        assert File.file?(webp), hint
        assert File.binread(webp, 12).to_s.match?(/\ARIFF....WEBP/m), hint
      end
    end
  end

  def test_rejects_an_unknown_topic_and_a_wrong_cover
    assert_finding(/categories must be/, lint(front: FRONT.sub("Language-Models", "Training-&-Inference-Optimization")))
    assert_finding(/cover for Paper Reviews/, lint(front: FRONT.sub("language-models.jpg", "default.jpg")))
  end

  def test_a_post_needs_tags_but_not_a_controlled_one
    assert_finding(/no tags/, lint(front: FRONT.sub(/^tags:.*$/, "tags: []")))
    found = lint(front: FRONT.sub('"Efficient-Attention"', '"Multi-Token-Prediction"'))
    refute found.any? { |f| f.include?("tag") }, found.inspect
  end

  def test_tags_need_current_well_formed_names
    found = lint(front: FRONT.sub('"Efficient-Attention"', '"Sparse-Mixture-of-Experts", "Public-Dataset-Only Training", "Community-Detection-For-RAG"'))
    assert_finding(/retired; use Mixture-of-Experts/, found)
    assert_finding(/joined by hyphens/, found)
    assert_finding(/should have for/, found)
  end

  def test_a_translation_is_named_after_its_original
    front = "#{FRONT}lang: en\ntranslation_id: claude-code-source-map-leak-analysis\n"
    assert_finding(/names this post claude-code-source-map-leak-analysis-en/, lint(front: front, path: "_posts/2026-03-31-claude-code-architecture-analysis.md"))
    assert_equal [], lint(front: front, path: "_posts/2026-03-31-claude-code-source-map-leak-analysis-en.md")
    assert_finding(/must set lang/, lint(front: "#{FRONT}translation_id: mistral-7b\n"))
    assert_finding(/must set lang/, lint(front: "#{FRONT}translation_id: mistral-7b\nlang: kr\n"))
  end

  def test_math_escapes_currency_and_display_spacing
    assert_finding(/literal underscore/, lint("$$ e\\_i \\in \\mathcal{E}\\_e $$ text\n"))
    assert_equal [], lint("$$\\text{patch\\_embedding} = W x$$ text\n")
    assert_equal [], lint("$$\\mathrm{top\\_k} = 40$$ text\n")
    assert_finding(/Korean inside/, lint("가격을 $$2로 가정할 때 총 비용이 $$5.576M입니다.\n"))
    assert_finding(/blank line before and after/, lint("Intro\n$$y = mx$$\n"))
  end

  def test_tables_with_a_flattened_two_row_header
    sub_header = "| 모델 | AIME 2024 | |\n|---|---|---|\n| | pass@1 | cons@64 |\n| R1 | 79.8 | 86.7 |\n"
    found = lint(sub_header)
    assert_finding(/empty cell/, found)
    assert_finding(/second header row/, found)
    assert_finding(/first cell is empty/, lint("| | A | B |\n|---|---|---|\n| x | 1 | 2 |\n"))
    assert_finding(/row has 5 cells, the header 3/, lint("| 모델 | A | B |\n|---|---|---|\n| V3 | 1 | 2 | 3 | 4 |\n"))
    assert_finding(/row has 4 cells, the header 3/, lint("| 모델 | A | B |\n|---|---|---|\n| V3 | 1 | 2 | 3 |\n"))
  end

  # A blank first cell over numbers is a data row (a sub-row of the one above).
  def test_a_numeric_row_with_a_blank_first_cell_is_data
    assert_equal [], lint("| 모델 | A |\n|---|---|\n| | 85.2 |\n")
  end

  def test_pipes_inside_code_and_math_are_not_cell_breaks
    assert_equal [], lint("| Flag | Tool |\n|---|---|\n| `A` \\|\\| `B` | `$$\\lvert x \\rvert$$` |\n")
  end

  def test_paper_author_has_no_tags
    assert_finding(/paper_author has a tag/, lint(front: FRONT.sub('"Mistral AI"', '"<img src=x onerror=alert(1)>"')))
    assert_finding(/title has a tag/, lint(front: FRONT.sub('"Mistral 7B"', '"<!-- x"')))
  end

  def test_no_ar5iv_links
    assert_finding(/ar5iv link/, lint("![그림](https://ar5iv.labs.arxiv.org//html/2310.06825/assets/x1.png)\n"))
    assert_equal [], lint("[논문](https://arxiv.org/html/2401.04088v1)\n")
  end

  def test_a_body_h1_outside_code
    assert_finding(/H1 in the body/, lint("# Title again\n"))
    # A blank line after the front matter still counts toward the line number.
    assert_equal ["12: H1 in the body; the layout renders the title"], lint("\n# Title again\n")
    assert_equal [], lint("```bash\n# a comment\n```\n")
  end

  # kramdown folds a tight display equation into the paragraph, list item or not.
  def test_display_math_needs_blank_lines_even_when_indented
    assert_finding(/blank line before and after/, lint("• 기존 멀티헤드 어텐션:\n   $$y = mx$$\n\nNext.\n"))
    assert_equal [], lint("Intro.\n\n$$y = mx$$\n{: .eq}\n")
  end

  def test_a_multi_line_display_block_is_checked_inside_and_around
    assert_finding(/literal underscore/, lint("Intro.\n\n$$\ne\\_i = 1\n$$\n\nTail.\n"))
    assert_finding(/blank line before/, lint("Intro\n$$\nx\n$$\n\nTail.\n"))
    assert_finding(/blank line after/, lint("Intro.\n\n$$\nx\n$$\nTail.\n"))
    assert_equal [], lint("Intro.\n\n$$\nx_i\n$$\n\nTail.\n")
    # Content on the opening and closing lines, as cases environments are written.
    assert_equal [], lint("Intro.\n\n$$y = \\begin{cases}\n1 & x > 0 \\\\\n0\n\\end{cases}$$\n\nTail.\n")
    assert_finding(/literal underscore/, lint("Intro.\n\n$$y = \\begin{cases}\ne\\_i\n\\end{cases}$$\n\nTail.\n"))
    assert_finding(/unbalanced/, lint("가격은 $$5입니다.\n\n다음 문단.\n"))
    # Two stray $$ in two paragraphs do not pair up.
    assert_equal 2, lint("가격은 $$5입니다.\n\n비용은 $$3입니다.\n").grep(/unbalanced/).size
    assert_equal [], lint("식 $$a +\n\\frac{1}{b}$$ 입니다.\n")
    assert_equal [], lint("> 인용\n>\n> $$\n> a = b\n> $$\n>\n> 끝\n")
    assert_finding(/blank line before and after/, lint("> 문장\n> $$x=1$$\n> 문장\n"))
    assert_finding(/never closed/, lint("Intro.\n\n$$a$$ and $$b\n# Title again\n"))
    # Two spans on a line are inline math, whatever the line starts with.
    assert_equal [], lint("Intro\n$$x$$는 $$y$$보다 큽니다.\n")
  end

  def test_a_non_html_tag_renders_as_nothing
    assert_finding(/<think> is read as HTML/, lint("답변은 <think> 태그로 감쌉니다.\n"))
    assert_equal [], lint("Write ``$$`` to open math, and `` `<think>` `` in prose.\n")
    assert_finding(/<s> is read as HTML/, lint("문장 앞에 <s>를 붙입니다.\n"))
    assert_finding(/<input> is read as HTML/, lint("질문은 <input>에 넣습니다.\n"))
    assert_equal [], lint("모델은 \\<think> 로 시작합니다.\n")
    assert_finding(/<img> is read as HTML/, lint("이미지 자리에 <img> 토큰이 들어갑니다.\n"))
    assert_equal [], lint("<svg width=\"10\"><rect width=\"1\"/><path d=\"M0\"/></svg>\n")
    assert_equal [], lint("<center><svg width=\"1\"></svg></center> <script src=\"https://gist.github.com/x.js\"></script>\n")
    # Math is stripped first: <y> inside $$...$$ is TeX, not a tag.
    assert_equal [], lint("For $$x<y>z$$ and x<y z we sum.\n")
    assert_equal [], lint("답변은 `<think>` 또는 \\<think\\> 태그, <br> 줄바꿈, <https://a.b> 링크.\n")
  end

  def test_fences_kramdown_does_not_read_as_fences
    assert_finding(/info has a space/, lint("```python title=\"a.py\"\nx\n```\n"))
    assert_finding(/never closed/, lint("````md\nx\n```\n"))
  end

  def test_fences_close_only_on_their_own_marker
    assert_equal [], lint("````md\n```\n# not a heading\n```\n````\n")
    assert_equal [], lint("~~~\n```\n# not a heading\n~~~\n")
    assert_finding(/H1 in the body/, lint("```\ncode\n```\n# Title again\n"))
  end

  def test_math_outside_double_dollars
    assert_finding(/write \$\$/, lint("별표(\\\\(*\\\\))는 \\\\(\\phi^{*}\\\\)입니다.\n"))
    assert_finding(/write \$\$/, lint("Intro.\n\n\\\\[ y = x \\\\]\n\nTail.\n"))
    assert_finding(/single `\$`/, lint("/\\pi_{\\text{ref}}$를 초기화합니다.\n"))
    assert_finding(/single `\$`/, lint("정책 $\\pi$를 초기화합니다.\n"))
    # A line break inside display math, a price, and code are not the defect.
    assert_equal [], lint("Intro.\n\n$$a \\\\[4pt] b$$\n\nTail.\n")
    assert_equal [], lint("It cost $10.2B and `\\\\(x\\\\)` is how not to write it.\n")
  end

  # The docs' own example rendered as `$a<em>b</em>c$` with every gate green.
  def test_a_formula_between_single_dollars
    ["$a*b*c$를 봅니다.\n", "식 $x_i + y_i$입니다.\n", "시간 $T$ 동안.\n", "$y=mx$\n"].each do |body|
      assert_finding(/between single `\$`s/, lint(body))
    end
    ["$10M과 $5M을 씁니다.\n", "비용은 $X와 $Y 사이입니다.\n", "Write `$a*b$` like this.\n", "식 $$x_i$$ 입니다.\n", "가격은 \\$a_b\\$ 입니다.\n"].each do |body|
      assert_equal [], lint(body), body
    end
  end

  def test_text_inside_math_and_code_spans_is_left_alone
    assert_equal [], lint("`$$x\\_y$$` is how not to write it.\n")
    assert_equal [], lint("Inline $$\\text{a \\textbf{가} b}$$ here.\n")
  end

  def test_tag_edge_cases
    # YAML reads a bare 2024 as an Integer; it is checked as text, not a crash.
    assert_equal [], lint(front: FRONT.sub('"Sliding-Window-Attention"', '2024'))
    assert_equal [], lint(front: FRONT.sub('"Sliding-Window-Attention"', '"Opt-In"'))
    assert_equal [], lint(front: FRONT.sub('"Sliding-Window-Attention"', '"Leiden-Algorithm-for-Text"'))
  end

  # YAML 1.1 reads a bare `on` as true, which would drop it from the list.
  def test_spec_word_lists_are_strings
    assert SPEC["tags"]["lowercase_words"].all?(String)
    assert Array(SITE_SPEC.dig("tags", "lowercase_words")).all?(String)
    assert_finding(/should have on/, lint(front: FRONT.sub('"Sliding-Window-Attention"', '"Attention-On-Demand"')))
  end

  # scholar-lens warns on any other macro, so the list must name what head.html defines.
  def test_spec_macros_are_the_ones_mathjax_defines
    head = File.read(File.join(PostLint::ROOT, "_includes/head.html"))
    defined = head[/macros: \{(.*?)\n\s*\}/m, 1].scan(/^\s*(\w+):/).flatten
    assert_equal Array(SITE_SPEC.dig("math", "defined_macros")).sort, defined.sort
  end

  def test_math_needs_use_math
    without = FRONT.sub("use_math: true\n", "")
    assert_finding(/no use_math/, lint("식 $$x$$입니다.\n", front: without))
    assert_finding(/no use_math/, lint("백틱(`` ` ``)입니다.\n\n식 $$x$$입니다.\n\n`a.yml`\n", front: without))
    assert_equal [], lint("```bash\necho $$\n```\n", front: without)
  end

  # kramdown splits a table cell at | even inside $$, and reads \| as |.
  def test_a_bar_inside_math_in_a_table
    assert_finding(/inside \$\$ in a table/, lint("| a | b |\n|---|---|\n| $$p(y|x)$$ | 2 |\n"))
    assert_finding(/inside \$\$ in a table/, lint("| $$p(y|x)$$ | b |\n|---|---|\n| 1 | 2 |\n"))
    assert_finding(/inside \$\$ in a table/, lint("| a | b |\n|---|---|\n| $$\\|\\theta\\|$$ | 2 |\n"))
    assert_equal [], lint("| Syntax | Example |\n|---|---|\n| `$$` | $$\\lvert x \\rvert$$ |\n")
  end

  def test_a_translation_is_a_pair
    ko = PostLint.parse("_posts/2026-01-01-x.md", "---\n#{FRONT}translation_id: x\nlang: ko\n---\nText.\n")
    en = PostLint.parse("_posts/2026-01-01-x-en.md", "---\n#{FRONT}translation_id: x\nlang: en\n---\nText.\n")
    bare_en = PostLint.parse("_posts/2026-01-01-x-en.md", "---\n#{FRONT}---\nText.\n")
    assert_empty PostLint.pairs([ko, en], SPEC)
    assert_match(/one post in each of ko, en/, PostLint.pairs([ko, bare_en], SPEC)[ko.path].first)
    other_ko = PostLint.parse("_posts/2026-02-01-y.md", "---\n#{FRONT}translation_id: x\nlang: ko\n---\nText.\n")
    assert_match(/one post in each of ko, en/, PostLint.pairs([ko, other_ko], SPEC)[ko.path].first)
    assert_match(/must set translation_id/, PostLint.pairs([ko, bare_en], SPEC)[bare_en.path].first)
  end

  def test_a_lightbox_link_opens_its_image
    assert_finding(/not its image/, lint(%(<a href="https://arxiv.org/abs/1" class="glightbox">\n<img src="/assets/images/a.png" alt="a" />\n</a>\n)))
    assert_equal [], lint(%(<a href="/assets/images/a.png" class="glightbox">\n<img src="/assets/images/a.png" alt="a" />\n</a>\n))
    assert_finding(/not its image/, lint(%(<a class='glightbox wide' href='https://a.b/page'><img src='/assets/images/a.png' alt='a'></a>\n)))
    assert_finding(/not its image/, lint(%(<a href="https://a.b" class="glightbox" data-glightbox="title: A -> B"><img src="/x.png" alt="a > b"></a>\n)))
    assert_finding(/not its image/, lint(%(<a href="https://a.b" class="glightbox"><img alt="A -> B" src="/x.png"></a>\n)))
    assert_finding(/not its image/, lint(%(<a href="https://a.b" class="glightbox"><IMG SRC="/x.png" alt="x"></a>\n)))
    # After a fence the finding still names its own line.
    found = lint(%(```\nx\n```\n<a href="https://a.b" class="glightbox"><img src="/x.png" alt="x"></a>\n))
    assert_match(/\A14: /, found.first)
    assert_equal [], lint(%(```html\n<a href="https://a.b" class="glightbox"><img src="/x.png" alt="x"></a>\n```\n))
  end

  def test_liquid_in_the_body_needs_raw
    assert_finding(/Liquid tag/, lint("```text\nQuestion: {{ question }}\n```\n"))
    assert_equal [], lint("{% raw %}\n```text\nQuestion: {{ question }}\n```\n{% endraw %}\n")
    assert_finding(/Liquid tag/, lint("`{% raw %}{{ q }}{% endraw %}`와 `{{ context }}`\n"))
    assert_equal [], lint("`{% raw %}{{ q }}{% endraw %}`\n")
    assert_equal [], lint("`{%- raw -%}{{ q }}{%endraw%}`\n")
    assert_equal [], lint("`{{ q }}`\n", front: "#{FRONT}render_with_liquid: false\n")
  end

  def test_dates_and_file_names
    assert_finding(/after the file name/, lint(front: "#{FRONT}date: 2025-03-01 12:00:00\n"))
    assert_finding(/after the file name/, lint(front: "#{FRONT}date: 2025-02-28\n"))
    assert_finding(/after the file name/, lint(front: "#{FRONT}date: \"2025-03-01 12:00:00\"\n"))
    assert_finding(/after the file name/, lint(front: "#{FRONT}date: 2025-02-27 20:00:00 -0800\n"))
    assert_equal [], lint(front: "#{FRONT}date: 2025-02-28 01:00:00 +0900\n")
    assert_equal [], lint(front: "#{FRONT}date: 2023-10-10 17:54:58\n")
    assert_finding(/YYYY-MM-DD-/, lint(path: "_posts/mistral-7b.md"))
  end

  def test_description_is_plain_text
    assert_finding(/plain text/, lint(front: "#{FRONT}description: \"비용은 $$O(n)$$입니다\"\n"))
    assert_finding(/plain text/, lint(front: "#{FRONT}description: \"R1은 <think> 블록을 씁니다\"\n"))
    assert_finding(/plain text/, lint(front: "#{FRONT}description: \"*강조*된 `코드`와 [링크](https://a.b)\"\n"))
    assert_finding(/plain text/, lint(front: "#{FRONT}description: \"{{ question }} 자리\"\n"))
    assert_equal [], lint(front: "#{FRONT}description: \"Mixtral 8*7B와 C++ [1]\"\n")
  end

  def test_title_and_subtitle_have_no_tags
    assert_finding(/\A1: title has a tag/, lint(front: FRONT.sub('"Mistral 7B"', '"Reasoning with <think> Tokens"')))
    assert_finding(/subtitle has a tag/, lint(front: FRONT.sub(/^subtitle: .*$/, 'subtitle: "<s> 토큰"')))
    assert_equal [], lint(front: FRONT.sub('"Mistral 7B"', '"Mistral 7B < 13B"'))
  end

  def test_front_matter_starts_on_line_one
    assert_raises(ArgumentError) { PostLint.parse("_posts/2025-02-27-x.md", "\n---\n#{FRONT}---\nText.\n") }
    assert_equal "Mistral 7B", PostLint.parse("_posts/2025-02-27-x.md", "\uFEFF---\n#{FRONT}---\nText.\n").data["title"]
  end

  def test_paper_author_is_one_string_without_et_al
    assert_equal [], lint(front: FRONT.sub('"Mistral AI"', '"Google DeepMind, Google Research, Stanford"'))
    assert_finding(/paper_author/, lint(front: FRONT.sub('"Mistral AI"', '["A", "B"]')))
  end

  # Five paper posts shipped these (DeepSeek LLM, DeepSeekMath, Llama 3, Gemini, Mistral).
  def test_translationese_and_a_colon_ending_in_prose
    assert_finding(/translationese "보여지"/, lint("그림에서 보여지는 곡선입니다.\n"))
    assert_finding(/translationese "에 있어서는"/, lint("추론에 있어서는 그렇습니다.\n"))
    assert_finding(/translationese "함에 있어"/, lint("학습함에 있어 중요합니다.\n"))
    assert_finding(/ends in a colon/, lint("다음과 같이 작동합니다:\n\n1. 하나\n"))
    # A bare "에 있어서", and a colon in a heading, a quote, a table, code or the references.
    assert_equal [], lint("이 점에 있어서 중요합니다.\n")
    assert_equal [], lint("## 정리합니다: 요약\n\n> 그는 말했다: 아니다\n\n\"이렇다: 저렇다\"라고 합니다.\n\n`a다:b`\n")
    assert_equal [], lint("| 바다: 깊이 | 1 |\n|---|---|\n| 2 | 3 |\n")
    assert_equal [], lint("- 항목\n\n  | 같습니다: | 2 |\n  |---|---|\n  | 3 | 4 |\n\n![정리합니다: 그림](/a.png)\n")
    assert_equal [], lint("### References\n\n* 보여지는 것들: 논문\n")
  end

  # scholar-lens quotes a prompt as a fenced block inside "> ".
  def test_a_fence_inside_a_blockquote_is_code
    assert_equal [], lint("> ```text\n> 답을 <think> 안에 쓰세요: 그다음 답합니다\n> ```\n")
    assert_equal [], lint("> ```html\n> <a class=\"glightbox\" href=\"/p\"><img src=\"/a.png\"></a>\n> ```\n")
    assert_finding(/<think> is read as HTML/, lint("> 답을 <think> 안에 씁니다.\n"))
    # A quoted fence in a Markdown example is part of the example.
    assert_equal [], lint("```markdown\n> ```python\n> <think>\n> ```\n<think>\n```\n")
    assert_finding(/code fence never closed/, lint("앞 문단입니다.\n\n> ```text\n> <think>\n"))
    # The blockquote ends at the blank line, and the fence with it.
    found = lint("> ```text\n> 인용입니다.\n\n<think> 뒤 문단입니다.\n\n```python\nx\n```\n")
    assert_finding(/code fence never closed/, found)
    assert_finding(/<think> is read as HTML/, found)
  end

  def test_paper_doi_is_a_bare_doi_on_paper_posts_only
    with_doi = ->(doi) { FRONT.sub("paper_author: \"Mistral AI\"\n", "\\0paper_doi: #{doi}\n") }
    assert_equal [], lint(front: with_doi.call('"10.48550/arXiv.2310.06825"'))
    assert_equal [], lint(front: with_doi.call('"10.18653/v1/2024.acl-long.1"'))
    ['"https://doi.org/10.48550/arXiv.2310.06825"', '"arXiv:2310.06825"', '""', "10.48550", '"10.1000/a?b"', '"10.1000/a#b"'].each do |doi|
      assert_finding(/paper_doi is a bare DOI/, lint(front: with_doi.call(doi)))
    end
    assert_finding(/carries an arXiv version/, lint(front: with_doi.call('"10.48550/arXiv.2310.06825v2"')))
    guide = with_doi.call('"10.48550/arXiv.2310.06825"').sub('"Paper Reviews", "Language-Models"', '"Tech Guides", "Agentic-AI"')
    assert_finding(/paper_doi is for Paper Reviews and Paper Summaries posts/, lint(front: guide))
    assert_finding(/paper_author is for Paper Reviews and Paper Summaries posts/, lint(front: guide))
    survey = FRONT.sub('"Paper Reviews"', '"Paper Surveys"').sub("paper_author: \"Mistral AI\"\n", "")
    assert_equal [], lint(front: survey)
  end

  def test_an_arxiv_figure_must_be_stored
    assert_finding(%r{3: an arXiv figure is linked, not stored; save it as /assets/images/mistral-7b-<n>},
                   lint("Text.\n\n![Fig](https://arxiv.org/html/2310.06825v1/x1.png)\n"))
    assert_finding(/arXiv figure/, lint(%(<img src="https://www.arxiv.org/x.png" alt="a">\n)))
    assert_equal [], lint("![Fig](/assets/images/mistral-7b-1.png)\n")
    assert_equal [], lint("![Diagram](https://d2908q01vomqb2.cloudfront.net/x.png)\n") # its owner's
    assert_equal [], lint("See [the paper](https://arxiv.org/abs/2310.06825).\n")      # a link, not an image
    assert_equal [], lint("```markdown\n![Fig](https://arxiv.org/html/x.png)\n```\n")  # an example
  end

  def test_a_long_title_needs_a_short_seo_title
    long = "A" * (SPEC["seo_title_max_length"] + 1)
    assert_finding(/title plus "논문 리뷰" is over \d+ characters; add a shorter seo_title/,
                   lint(front: FRONT.sub('title: "Mistral 7B"', %(title: "#{long}"))))
    assert_equal [], lint(front: FRONT.sub('title: "Mistral 7B"', %(title: "#{long}"\nseo_title: "Mistral 7B, briefly")))
    assert_finding(/seo_title plus "논문 리뷰" is over/, lint(front: "#{FRONT}seo_title: \"#{long}\"\n"))
  end

  def test_a_seo_title_names_more_than_the_paper
    assert_finding(/seo_title is under \d+ characters/, lint(front: "#{FRONT}seo_title: \"GEPA\"\n"))
    assert_equal [], lint(front: "#{FRONT}seo_title: \"Mistral 7B: a small model\"\n")
    # Measured as the page shows it, runs of spaces as one.
    assert_finding(/seo_title is under/, lint(front: "#{FRONT}seo_title: \"GEPA        x\"\n"))
  end

  def test_a_tag_has_one_spelling_across_posts
    tagged = ->(name, tag) { PostLint.parse("_posts/2026-01-01-#{name}.md", "---\n#{FRONT.sub(/^tags: .*$/, %(tags: ["#{tag}"]))}---\nText.\n") }
    a, b, c = tagged.("a", "Efficient-Attention"), tagged.("b", "Efficient-Attention"), tagged.("c", "Efficient-attention")
    found = PostLint.tag_spellings([a, b, c])
    assert_equal [c.path], found.keys
    assert_match(/Efficient-attention is spelled Efficient-Attention elsewhere/, found[c.path].first)
    assert_empty PostLint.tag_spellings([a, b])
  end

  # The command line: what counts as a post, and the checks across posts only
  # on a whole run.
  def test_run_finds_the_posts_jekyll_reads
    Dir.mktmpdir do |dir|
      posts = File.join(dir, "_posts")
      FileUtils.mkdir_p(File.join(posts, "_drafts"))
      good = "---\n#{FRONT}---\nText.\n"
      { "2025-02-27-mistral-7b.md" => good, "2025-02-27-mistral-7b.md~" => good, ".hidden.md" => good,
        "_drafts/2025-01-01-x.md" => good, "2025-03-01-notes.txt" => "x" }.each do |name, text|
        File.write(File.join(posts, name), text)
      end
      paths = PostLint.paths(posts)
      assert_equal %w[2025-02-27-mistral-7b.md 2025-03-01-notes.txt], paths.map { |p| p.delete_prefix("#{posts}/") }
      found = PostLint.run(paths, SPEC, whole: true)
      assert_equal ["1: a post is a .md file"], found[paths.last]
    end
  end

  def test_run_on_named_files_skips_the_checks_across_posts
    Dir.mktmpdir do |dir|
      path = File.join(dir, "2026-01-01-x-en.md")
      File.write(path, "---\n#{FRONT}---\nText.\n")
      refute_empty PostLint.run([path], SPEC, whole: true)[path].grep(/translation_id/)
      assert_empty PostLint.run([path], SPEC, whole: false)[path].grep(/translation_id/)
    end
  end

  def test_a_curly_quote_does_not_open_a_string_in_code
    assert_finding(/curly quote opens a string/, lint("```python\nprint(’Best score:’, x)\n```\n"))
    assert_finding(/curly quote opens a string/, lint("```python\nf(target=’t5-large’)\n```\n"))
    assert_equal [], lint("```python\nprint('ok')  # the user’s default\n```\n")
    assert_equal [], lint("인용(“예시”)입니다.\n") # prose
  end

  def test_a_section_is_not_empty
    assert_finding(/1: an empty section/, lint("## LightRAG\n\n## 서론\n\nText.\n"))
    assert_finding(/an empty section/, lint("## A\n\n### B\n\n### C\n\nText.\n"))
    assert_equal [], lint("## A\n\n### B\n\nText.\n")          # a part, then text
    assert_equal [], lint("## A\n\n```ruby\nx\n```\n\n## B\n\nText.\n")
    assert_equal [], lint("## A\n\n$$x$$\n\n## B\n\nText.\n")
  end

  def test_modified_is_a_day_after_the_post_went_up
    path = "_posts/2025-02-27-mistral-7b.md"
    assert_equal [], lint(front: "#{FRONT}modified: 2026-12-13\n", path: path)
    assert_finding(/modified: must be a date/, lint(front: "#{FRONT}modified: \"2026-12-13\"\n", path: path))
    assert_finding(/is before the file name's 2025-02-27/, lint(front: "#{FRONT}modified: 2025-01-01\n", path: path))
    assert_finding(/in the future/, lint(front: "#{FRONT}modified: #{Date.today + 30}\n", path: path))
  end

  # The limit is the <title>'s: head.html adds the type's title_suffix for the
  # post's language (" 논문 리뷰" on a Korean review), and an English twin
  # gets none.
  def test_the_title_limit_counts_the_title_suffix
    near = "A" * (SPEC["seo_title_max_length"] - 3)
    titled = FRONT.sub('title: "Mistral 7B"', %(title: "#{near}"))
    assert_finding(/title plus "논문 리뷰" is over/, lint(front: titled))
    assert_equal [], lint(front: "#{titled}lang: en\ntranslation_id: mistral-7b\n", path: "_posts/2025-02-27-mistral-7b-en.md")
    assert_finding(/seo_title plus "논문 리뷰" is over/, lint(front: "#{FRONT}seo_title: \"#{near}\"\n"))
  end

  # A translation's file-name suffix is its language, whichever the spec lists;
  # the site's own language (the first) takes none.
  def test_a_translation_takes_its_languages_suffix
    spec = SPEC.merge("languages" => %w[en ja])
    assert_equal [], lint(front: "#{FRONT}lang: ja\ntranslation_id: x\n", path: "_posts/2026-01-01-x-ja.md", spec: spec)
    assert_equal [], lint(front: "#{FRONT}lang: en\ntranslation_id: x\n", path: "_posts/2026-01-01-x.md", spec: spec)
    assert_finding(/names this post x-ja\.md/, lint(front: "#{FRONT}lang: ja\ntranslation_id: x\n", path: "_posts/2026-01-01-x.md", spec: spec))
    ja = PostLint.parse("_posts/2026-01-01-y-ja.md", "---\n#{FRONT}---\nText.\n")
    assert_match(/an -ja post must set translation_id/, PostLint.pairs([ja], spec)[ja.path].first)
  end

  # A forked site's spec may leave out what it does not use: the rule whose
  # data is missing is skipped, not an error.
  def test_optional_spec_keys_skip_their_rules
    spec = SPEC.slice("types", "topics")
    assert_equal [], lint("이 방법은 보여지는 결과다: 끝.\n", front: FRONT.sub('"Efficient-Attention"', '"Sparse-Mixture-of-Experts", "Community-Detection-For-RAG"'), spec: spec)
    assert_equal [], lint(front: "#{FRONT}author: x\n", spec: spec)
    assert_finding(/this site lists no `languages`, so no post may be a translation/, lint(front: "#{FRONT}translation_id: x\nlang: ko\n", spec: spec))
    assert_equal [], lint(front: "#{FRONT}lang: fr\n", spec: spec)
  end

  # One language (docs/setup.md: an English-only site): a translation_id post
  # passed, its pair "complete" in the one language, with no twin to switch to.
  def test_a_one_language_site_has_no_translations
    spec = SPEC.merge("languages" => ["ko"])
    assert_equal [], lint(front: "#{FRONT}lang: ko\n", spec: spec)
    # One finding per post, across posts too: two posts sharing the id are not
    # also told they are half a pair.
    Dir.mktmpdir do |dir|
      paths = %w[x y].map do |slug|
        File.join(dir, "2026-01-01-#{slug}.md").tap { |p| File.write(p, "---\n#{FRONT}translation_id: x\nlang: ko\n---\nText.\n") }
      end
      found = PostLint.run(paths, spec, whole: true)
      paths.each do |p|
        assert_equal ["1: this site lists one language (ko), so no post may be a translation"], found[p]
      end
    end
  end

  # The site's language and at most one translation language: a third gets a
  # switcher to one twin and hreflang alternates that do not point back.
  def test_at_most_two_languages
    assert_empty PostLint.spec_problems(SPEC)
    assert_empty PostLint.spec_problems(SPEC.merge("languages" => %w[en]))
    three = SPEC.merge("languages" => %w[ko en ja])
    assert_match(/languages lists 3 \(ko, en, ja\); a site has its own language and at most one translation language/, PostLint.spec_problems(three).first)
    Dir.mktmpdir do |dir|
      status = nil
      _, err = capture_io { status = PostLint.main([], spec: three, posts_dir: dir) }
      assert_equal 1, status
      assert_match(%r{_data/post_conventions.yml: languages lists 3}, err)
    end
  end

  # A post's `lang` is one the site lists; unset is the site's own.
  def test_lang_is_a_listed_language
    assert_equal [], lint(front: "#{FRONT}lang: en\n")
    assert_finding(/lang fr is not in the conventions' languages \(ko, en\)/, lint(front: "#{FRONT}lang: fr\n"))
  end

  # A new site, before its first post, passes with a notice.
  def test_no_posts_is_a_notice_not_a_failure
    Dir.mktmpdir do |dir|
      status = nil
      out, = capture_io { status = PostLint.main([], spec: SPEC, posts_dir: File.join(dir, "_posts")) }
      assert_equal 0, status
      assert_match(/no posts under .*; nothing to check/, out)
    end
  end
end
