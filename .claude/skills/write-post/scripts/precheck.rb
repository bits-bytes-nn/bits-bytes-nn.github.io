#!/usr/bin/env ruby
# frozen_string_literal: true

# The write-post skill's mechanical prose and structural gate. It runs before
# any LLM judge: what a machine can verify deterministically, it verifies here.
# See docs/writing.md "Prose" and references/evaluation.md Step 1.
#
#   ruby .claude/skills/write-post/scripts/precheck.rb [--json] POST [CORPUS_GLOB]
#
# It checks two layers:
# 1. Language-agnostic structural checks (run on Korean posts and English twins):
#    - hard failures (exit 1):
#      * emojis outside code (tables exempt status marks ✅❌⚠️ only);
#      * ATX `#` H1 heading in the body;
#      * body vs `## 참고문헌`/`## References` external URL 1:1 parity
#        (scoped to posts with an H2 references section; excludes code,
#        image asset URLs, license URLs, and example.com/org);
#      * broken ordered-list continuity (top-level `N.` with N >= 2 after a
#        non-list unindented block, which Kramdown resets to `1.`);
#      * referenced Excalidraw JSON hygiene (`fontFamily: 5`, no Hangul,
#        no arrows/checkmarks/emojis missing from Excalifont);
#      * KO<->EN twin structural parity (H2 count, image paths, external URLs)
#        when a `translation_id` sibling exists in the same directory;
#    - advisories (exit 0):
#      * nested parentheses (`depth > 1`) in prose sentences;
#      * raw git commit hashes cited in prose;
#      * other non-ASCII glyphs in referenced Excalidraw diagrams.
# 2. Korean prose checks (skipped on `lang: en` / `-en.md` twins):
#    - im-not-ai lexicon matches with genre-specific change/keep guidance;
#    - antithesis chains ("X가 아니라 Y") within CHAIN_SPAN sentences;
#    - counts per 1,000 words beside medians of same-type and all Korean posts.
#
# Rules the site lint already holds (sentence ending in colon, math, front
# matter) stay in script/lint-posts.rb.

require "date"
require "json"
require "yaml"

module Precheck
  RAW_PATTERNS = YAML.safe_load_file(File.join(__dir__, "prose-patterns.yml"))
  PATTERNS = RAW_PATTERNS.transform_values { |list| list.map { |p| [p, Regexp.new(p)] } }.freeze
  LEXICON_PATH = File.join(__dir__, "..", "third_party", "im-not-ai", "lexicon.json")

  # Emoji sequences: regional-indicator flag pairs, keycap sequences, standard
  # emoji presentation, or extended pictographs with emoji variation selector.
  EMOJI = /\p{Regional_Indicator}{2}|[#*0-9]\u{FE0F}?\u{20E3}|\p{Emoji_Presentation}|\p{Extended_Pictographic}\u{FE0F}/
  TABLE_STATUS_EMOJI = /\A(?:✅|❌|⚠️?)\z/
  EXCALIDRAW_BAD_GLYPH = /[\p{Hangul}→←↑↓↔⇒⇐✓✔✕✖✗✘]/
  ANTITHESIS = /(?:이|가|것이|게) 아니라|(?:인가|인지), [^,.]{1,30}(?:인가|인지)/
  CHAIN_SPAN = 3 # sentences: two antitheses this close read as one mould
  MIN_SENTENCES = 50 # a shorter post says little about a type's habits

  HTML_TAG = %r{</?[A-Za-z](?:[^>"']|"[^"]*"|'[^']*')*>}m
  CODE_SPAN = /(`+)[^\n]*?\1/
  MD_IMAGE = /!\[[^\]]*\]\((?:[^()\s]+|\([^()\s]*\))*(?:\s+(?:"[^"]*"|'[^']*'))?\)/
  IMG_TAG = /<img\b(?:[^>"']|"[^"]*"|'[^']*')*>/im
  URL_RE = %r{https?://(?:[^\s<>"'`()\p{Hangul}]|\([^\s<>"'`()\p{Hangul}]*\))+}
  LICENSE_URL_RE = %r{creativecommons\.org/licenses/|arxiv\.org/licenses/|apache\.org/licenses/|opensource\.org/licenses/|spdx\.org/licenses/|/LICENSE(?:[.-][\w.]+)?(?:\z|[?#])|/blob/[^/]+/LICENSE}i
  PLACEHOLDER_URL_RE = %r{\Ahttps?://(?:www\.)?example\.(?:com|org|net)(?:/|\z)}i
  REFERENCES_H2 = /^## (?:참고문헌|References)[ \t]*\r?$/
  ABBREV_SPLIT = /(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bDr\.)(?<!\bProf\.)(?<!\bFig\.)(?<!\bEq\.)(?<!\bSec\.)(?<!\bNo\.)(?<!\bVol\.)(?:(?<=[.!?])|(?<=[.!?]["”'’)\]]))\s+/
  RAW_COMMIT_RE = /(?:\bcommit\s+|\()([0-9a-f]{7,40})(?:\)|\b)/

  Entry = Struct.new(:id, :headword, :tier, :detect, :exclude, :change_when, :keep_when, :how)
  Parsed = Struct.new(:fm, :body, :offset)

  def self.parse(text)
    clean = text.delete_prefix("\uFEFF")
    m = clean.match(/\A---[ \t]*\r?\n(.*?\r?\n)---[ \t]*\r?(?:\n|\z)/m)
    return Parsed.new({}, clean, 1) unless m

    fm = begin
      loaded = YAML.safe_load(m[1], permitted_classes: [Time, Date])
      loaded.is_a?(Hash) ? loaded : {}
    rescue Psych::SyntaxError
      {}
    end
    body = clean[m.end(0)..] || ""
    offset = clean[0, m.end(0)].count("\n") + 1
    Parsed.new(fm, body, offset)
  end

  def self.post_type(text)
    parsed = parse(text)
    cats = parsed.fm["categories"]
    return cats.first.to_s if cats.is_a?(Array) && !cats.empty?

    text[/^categories:\s*\[\s*["']([^"']+)["']/, 1].to_s
  end

  # The lexicon's genre closest to the post type: a paper post reads as a 논문
  # explainer, everything else (Insights, Tech Guides) as a 보고서.
  def self.genre(text) = post_type(text).start_with?("Paper") ? "논문" : "보고서"

  # The entries for a genre, minus those the lexicon skips for it. A regex Ruby
  # cannot compile is reported on stderr and left out; the test requires none.
  def self.lexicon(genre, path = LEXICON_PATH)
    @lexicon ||= {}
    @lexicon[[genre, path]] ||= JSON.parse(File.read(path))["entries"].filter_map do |e|
      next if Array(e["skip_genres"]).include?(genre)

      begin
        ex = e["regex_detect_exclude"] || e["regex_exclude"]
        Entry.new(e["id"], e["headword"], e["tier"], Regexp.new(e["regex_detect"] || e["regex"]),
                  ex && !ex.empty? ? Regexp.new(ex) : nil,
                  e.dig("change_when", genre), e.dig("keep_when", genre), e.dig("how", genre))
      rescue RegexpError => err
        warn "precheck: lexicon #{e['id']} skipped: #{err.message}"
        nil
      end
    end
  end

  module_function

  # [body, number of the body's first line in the file].
  def split(text)
    p = Precheck.parse(text)
    [p.body, p.offset]
  end

  # Blank a span but keep its newlines, so line numbers survive.
  def blank(str) = str.gsub(/[^\n]/, "")

  def strip_html_comments(str)
    str.gsub(/<!--.*?-->/m) { |m| blank(m) }
  end

  # Stateful fence tracker matching script/lint-posts.rb: supports 3+ backticks
  # or tildes, indented or blockquoted fences, and requires a closing fence of
  # at least the opening length with no info string. Preserves line numbers.
  def without_code(body)
    in_fence = false
    fence_char = nil
    fence_len = 0
    fence_quote = 0
    out = body.lines.map do |line|
      stripped = line.chomp
      if !in_fence
        if (m = stripped.match(/\A((?:[ \t]*>[ \t]*)*)[ \t]*(`{3,}|~{3,})([^\n]*)\z/))
          quote_depth = m[1].count(">")
          marker = m[2]
          info = m[3]
          # Backtick fence info strings cannot contain backticks (CommonMark)
          unless marker[0] == "`" && info.include?("`")
            in_fence = true
            fence_char = marker[0]
            fence_len = marker.length
            fence_quote = quote_depth
            next line.end_with?("\n") ? "\n" : ""
          end
        end
        line.gsub(CODE_SPAN, " ")
      else
        if (m = stripped.match(/\A((?:[ \t]*>[ \t]*)*)[ \t]*(#{Regexp.escape(fence_char)}{#{fence_len},})[ \t]*\z/)) &&
           m[1].count(">") == fence_quote
          in_fence = false
        end
        line.end_with?("\n") ? "\n" : ""
      end
    end
    out.join
  end

  # Split body into [main_body, refs_body_or_nil, refs_line_offset_or_nil] at a
  # top-level `## 참고문헌` or `## References` heading (outside code & comments).
  def split_references(body)
    no_code = strip_html_comments(without_code(body))
    lines = body.lines
    idx = no_code.lines.index { |l| l.match?(REFERENCES_H2) }
    return [body, nil, nil] unless idx

    [lines[0...idx].join, lines[(idx + 1)..].join, idx + 2]
  end

  # The prose a reader reads as running text: no code, HTML comments, math, HTML
  # tags, horizontal rules, headings, tables, quotations, reference list, image
  # alt text, list markers, or link targets. Line for line with the body.
  def prose(body)
    main, = split_references(body)
    strip_html_comments(without_code(main))
      .gsub(/\$\$.*?\$\$/m) { |m| " #{blank(m)}" }
      .gsub(HTML_TAG) { |m| " #{blank(m)}" }
      .gsub(/^[ \t]*(?:[-*_][ \t]*){3,}$/, "")
      .gsub(/^[ \t]*(\||>|#).*$/, "")
      .gsub(/^[ \t]*(?:[-*+]|\d+\.)[ \t]+/, "")
      .gsub(MD_IMAGE, " ")
      .gsub(/\]\((?:[^()\s]+|\([^()\s]*\))*(?:\s+(?:"[^"]*"|'[^']*'))?\)/, "]")
  end

  # [line, sentence] pairs. A sentence ends at . ! or ? (and a closing quote or
  # bracket) followed by space, guarding decimals and common abbreviations.
  def sentences(prose, offset = 1)
    prose.lines.each_with_index.flat_map do |line, i|
      line.split(ABBREV_SPLIT).map(&:strip).reject(&:empty?).map { |s| [offset + i, s] }
    end
  end

  def korean_sentence?(s)
    s.gsub(/\*+/, "").match?(/(?:다|요)(?:\s*\([^)\n]+\))?[.!?]["”'’)\]]*\z/)
  end

  def opening_word(sentence)
    cleaned = sentence.gsub(/\*\*|__/, "").sub(/\A[\s:•\-–—"'“”‘’(\[]+/, "")
    cleaned.split.first
  end

  # True when `ch` is a precomposed Hangul syllable ending with ㄹ-batchim
  # (used for prospective future tense `-ㄹ/-을 것입니다`, e.g. 할/될/있을).
  def rieul_batchim?(ch)
    return false unless ch && ch.length == 1

    cp = ch.ord
    cp >= 0xAC00 && cp <= 0xD7A3 && ((cp - 0xAC00) % 28 == 8)
  end

  def count_pattern(text, raw, regex)
    return text.scan(regex).size unless raw == "것입니다"

    count = 0
    text.scan(/(\S)?\s*것입니다/) do |prev|
      count += 1 unless rieul_batchim?(prev[0])
    end
    count
  end

  # [entry, line, sentence] for each lexicon expression.
  def lexicon_hits(sents, entries)
    sents.flat_map do |line, s|
      entries.select { |e| s.match?(e.detect) && !(e.exclude && s.match?(e.exclude)) }
             .map { |e| [e, line, s] }
    end
  end

  # Runs of antitheses no more than CHAIN_SPAN sentences apart, as arrays of
  # [line, sentence]. A single one is ordinary Korean; a run is the mould.
  def antithesis_chains(sents)
    marked = sents.each_with_index.select { |(_, s), _| s.match?(ANTITHESIS) }
    marked.slice_when { |(_, a), (_, b)| b - a > CHAIN_SPAN }
          .select { |run| run.size >= 2 }
          .map { |run| run.map(&:first) }
  end

  def clean_url(url)
    u = url.dup
    # Strip trailing sentence punctuation, preserving balanced ')' in Wikipedia URLs.
    loop do
      if u.end_with?(")") && u.count(")") > u.count("(")
        u.chop!
      elsif u.match?(/[.,;:!?\]>'"]\z/)
        u.chop!
      else
        break
      end
    end
    u
  end

  def extract_external_urls(segment)
    cleaned = strip_html_comments(without_code(segment))
                .gsub(MD_IMAGE, " ")
                .gsub(IMG_TAG, " ")
    urls = cleaned.scan(URL_RE).map { |u| clean_url(u) }
    urls.reject { |u| u.match?(LICENSE_URL_RE) || u.match?(PLACEHOLDER_URL_RE) }.uniq
  end

  def url_parity_failures(body)
    main, refs, = split_references(body)
    return [] unless refs

    body_urls = extract_external_urls(main)
    ref_urls = extract_external_urls(refs)
    body_only = body_urls - ref_urls
    refs_only = ref_urls - body_urls
    out = []
    unless body_only.empty?
      sample = body_only.first(3).join(", ")
      out << "url-parity: #{body_only.size} body URL(s) missing from References (e.g. #{sample})"
    end
    unless refs_only.empty?
      sample = refs_only.first(3).join(", ")
      out << "url-parity: #{refs_only.size} References URL(s) not cited in body (e.g. #{sample})"
    end
    out
  end

  def leading_indent(line)
    indent = 0
    line.each_char do |ch|
      if ch == " "
        indent += 1
      elsif ch == "\t"
        indent += 4
      else
        break
      end
    end
    indent
  end

  # Pure-Markdown ordered-list continuity check aligned with Kramdown GFM (zero
  # external gem dependency): tracks marker width `min_indent` and blank-line
  # state `saw_blank`. Without a blank line, wrapped continuation lines and
  # nested bullets (`- `, `* `, `+ `) stay inside the `<ol>`. After a blank
  # line, Kramdown requires leading indentation >= `min_indent` (e.g. 3 spaces
  # for `1. `, 4 for `10. `, or a tab) to keep blocks inside the list item;
  # under-indented blocks/fences close `<ol>` and reset the next `N.` to `1.`.
  def ol_continuity_failures(body, offset)
    out = []
    in_fence = false
    in_comment = false
    fence_char = nil
    fence_len = 0
    fence_quote = 0
    prev_block = :other
    saw_blank = false
    min_indent = 3

    body.lines.each_with_index do |line, i|
      stripped = line.chomp
      if in_comment
        in_comment = false if stripped.include?("-->")
        next
      end

      if !in_fence
        if stripped.match?(/\A[ \t]*<!--/)
          indent = leading_indent(stripped)
          if prev_block == :ol && saw_blank && indent < min_indent
            prev_block = :other
            saw_blank = false
          end
          in_comment = true unless stripped.include?("-->")
          next
        end

        if (m = stripped.match(/\A((?:[ \t]*>[ \t]*)*)[ \t]*(`{3,}|~{3,})([^\n]*)\z/))
          marker = m[2]
          unless marker[0] == "`" && m[3].include?("`")
            in_fence = true
            fence_char = marker[0]
            fence_len = marker.length
            fence_quote = m[1].count(">")
            indent = leading_indent(stripped)
            if prev_block == :ol && saw_blank && (fence_quote > 0 || indent < min_indent)
              prev_block = :other
              saw_blank = false
            end
            next
          end
        end

        if stripped.strip.empty?
          saw_blank = true if prev_block == :ol
          next
        end

        indent = leading_indent(stripped)
        if (m = stripped.match(/\A(\d+\.\s+)/))
          num = m[1].to_i
          if num >= 2 && prev_block != :ol
            out << "line #{offset + i}: ordered list resumes at `#{num}.` after a non-list block (Kramdown resets to 1; indent intervening blocks inside the list item)"
          end
          prev_block = :ol
          saw_blank = false
          min_indent = m[1].length
        elsif prev_block == :ol
          if indent >= min_indent
            # Properly indented continuation block stays inside the list item.
            saw_blank = false
          elsif !saw_blank
            # Without a blank line, Kramdown GFM keeps continuation lines,
            # bullets, blockquotes, and fences inside the current `<li>`.
          else
            # After a blank line, any line indented less than marker width closes `<ol>`.
            prev_block = :other
            saw_blank = false
          end
        else
          prev_block = :other
        end
      else
        if (m = stripped.match(/\A((?:[ \t]*>[ \t]*)*)[ \t]*(#{Regexp.escape(fence_char)}{#{fence_len},})[ \t]*\z/)) &&
           m[1].count(">") == fence_quote
          in_fence = false
        end
      end
    end
    out
  end

  def find_repo_root(path)
    return nil unless path

    dir = File.expand_path(File.dirname(path))
    6.times do
      return dir if File.directory?(File.join(dir, "assets", "images")) && File.file?(File.join(dir, "_config.yml"))

      parent = File.dirname(dir)
      break if parent == dir

      dir = parent
    end
    nil
  end

  def referenced_images(body)
    strip_html_comments(without_code(body))
      .scan(%r{/assets/images/[^\s)"'<>]+\.(?:png|jpe?g|webp|svg)}i)
      .uniq
      .sort
  end

  def excalidraw_checks(body, repo_root)
    hard = []
    advisory = []
    return [hard, advisory] unless repo_root

    referenced_images(body).each do |img_path|
      next unless img_path.match?(/\.png\z/i)

      excal_rel = img_path.sub(/\A\//, "").sub(/\.png\z/i, ".excalidraw")
      excal_abs = File.join(repo_root, excal_rel)
      next unless File.file?(excal_abs)

      data = JSON.parse(File.read(excal_abs))
      unless data.is_a?(Hash) && data["elements"].is_a?(Array)
        hard << "excalidraw #{excal_rel}: invalid Excalidraw schema (expected JSON object with `elements` array)"
        next
      end
      texts = data["elements"].select { |e| e.is_a?(Hash) && e["type"] == "text" && !e["isDeleted"] }
      bad_font = texts.select { |e| e["fontFamily"] != 5 }
      hard << "excalidraw #{excal_rel}: #{bad_font.size} text element(s) not using Excalifont (fontFamily: 5)" unless bad_font.empty?

      bad_glyphs = texts.select { |e| e["text"].to_s.match?(EXCALIDRAW_BAD_GLYPH) || e["text"].to_s.match?(EMOJI) }
      unless bad_glyphs.empty?
        sample = bad_glyphs.first["text"].to_s.tr("\n", " ")[0, 40]
        hard << "excalidraw #{excal_rel}: Hangul/unsupported arrow/emoji in label (#{sample.inspect})"
      end

      other_non_ascii = texts.select do |e|
        t = e["text"].to_s
        !t.ascii_only? && !t.match?(EXCALIDRAW_BAD_GLYPH) && !t.match?(EMOJI)
      end
      unless other_non_ascii.empty?
        sample = other_non_ascii.first["text"].to_s.tr("\n", " ")[0, 40]
        advisory << "excalidraw #{excal_rel}: non-ASCII glyph in label (#{sample.inspect}); visually verify Excalifont rendering"
      end
    rescue JSON::ParserError => err
      hard << "excalidraw #{excal_rel}: invalid JSON (#{err.message})"
    end
    [hard, advisory]
  end

  def find_twin_path(path, parsed)
    return nil unless path

    tid = parsed.fm["translation_id"].to_s
    return nil if tid.empty?

    lang = parsed.fm["lang"].to_s
    lang = "ko" if lang.empty?

    dir = File.dirname(path)
    return nil unless File.directory?(dir)

    Dir.glob("*.md", base: dir).each do |name|
      cand = File.join(dir, name)
      next if File.expand_path(cand) == File.expand_path(path)

      cp = Precheck.parse(File.read(cand))
      cand_lang = cp.fm["lang"].to_s
      cand_lang = "ko" if cand_lang.empty?
      return cand if cp.fm["translation_id"].to_s == tid && cand_lang != lang
    end
    nil
  end

  def twin_parity_failures(path, parsed)
    twin_path = find_twin_path(path, parsed)
    return [] unless twin_path

    twin = Precheck.parse(File.read(twin_path))
    out = []
    my_h2 = strip_html_comments(without_code(parsed.body)).scan(/^## /).size
    tw_h2 = strip_html_comments(without_code(twin.body)).scan(/^## /).size
    out << "twin-parity (#{File.basename(twin_path)}): H2 count mismatch (this=#{my_h2}, twin=#{tw_h2})" if my_h2 != tw_h2

    my_imgs = referenced_images(parsed.body)
    tw_imgs = referenced_images(twin.body)
    if my_imgs != tw_imgs
      out << "twin-parity (#{File.basename(twin_path)}): image path mismatch " \
             "(only here: #{(my_imgs - tw_imgs).join(', ')}; only twin: #{(tw_imgs - my_imgs).join(', ')})"
    end

    my_urls = extract_external_urls(parsed.body).sort
    tw_urls = extract_external_urls(twin.body).sort
    if my_urls != tw_urls
      out << "twin-parity (#{File.basename(twin_path)}): external URL mismatch " \
             "(only here: #{(my_urls - tw_urls).size}, only twin: #{(tw_urls - my_urls).size})"
    end
    out
  end

  def max_paren_depth(str)
    depth = 0
    max_d = 0
    str.each_char do |ch|
      if ch == "("
        depth += 1
        max_d = depth if depth > max_d
      elsif ch == ")" && depth > 0
        depth -= 1
      end
    end
    max_d
  end

  def nested_paren_advisories(sents)
    sents.filter_map do |line, s|
      next unless max_paren_depth(s) > 1

      "line #{line}: nested parentheses: #{s[0, 100]}"
    end
  end

  def raw_commit_advisories(prose_text, offset)
    prose_text.lines.each_with_index.flat_map do |line, i|
      line.scan(RAW_COMMIT_RE).filter_map do |m|
        sha = m[0]
        # Require at least one digit and one hex letter to avoid matching English words or pure numbers.
        next unless sha.match?(/[0-9]/) && sha.match?(/[a-f]/)

        "line #{offset + i}: raw commit hash `#{sha}` in prose (prefer release version)"
      end
    end
  end

  Analysis = Struct.new(:metrics, :hits, :chains, :type)

  def analyse(text, corpus_only: false)
    p = Precheck.parse(text)
    t = prose(p.body)
    words = [t.split.size, 1].max
    per_k = ->(n) { 1000.0 * n / words }
    sents = sentences(t, p.offset)
    ko = sents.map(&:last).select { |s| korean_sentence?(s) }
    pct = ->(n) { ko.empty? ? 0.0 : 100.0 * n / ko.size }

    entries = Precheck.lexicon(Precheck.genre(text))
    entries = entries.select { |e| e.tier == "change" } if corpus_only
    hits = lexicon_hits(sents, entries)
    openings = ko.filter_map { |s| opening_word(s) }.tally.values.max || 0

    m = {
      "words" => words,
      "sentences" => ko.size,
      "h2" => strip_html_comments(without_code(p.body)).scan(/^## /).size,
      "dash" => per_k.(t.scan("—").size),
      "bold" => per_k.(t.scan(/(?<!\*)\*\*[^*\n]+\*\*(?!\*)/).size),
      "antithesis" => per_k.(t.scan(ANTITHESIS).size),
      "lexicon_change" => per_k.(hits.count { |e, _, _| e.tier == "change" }),
      "comma_sentences_pct" => pct.(ko.count { |s| s.include?(",") }),
      "top_opening_pct" => pct.(openings),
    }
    PATTERNS.each { |group, list| m[group] = per_k.(list.sum { |raw, re| count_pattern(t, raw, re) }) }
    chains = corpus_only ? [] : antithesis_chains(sents)
    Analysis.new(m, hits, chains, Precheck.post_type(text))
  end

  def hard_failures(text, path: nil, repo_root: nil)
    p = Precheck.parse(text)
    cleaned = strip_html_comments(without_code(p.body))
    out = cleaned.lines.each_with_index.flat_map do |line, i|
      errs = []
      in_table = line.match?(/^[ \t]*\|/)
      line.scan(EMOJI).each do |c|
        next if in_table && c.match?(TABLE_STATUS_EMOJI)

        errs << "line #{p.offset + i}: emoji #{c} (U+#{c.ord.to_s(16).upcase})"
      end
      errs << "line #{p.offset + i}: a `#` heading in the body: #{line.strip}" if line.match?(/\A {0,3}# \S/)
      errs
    end
    out.concat(url_parity_failures(p.body))
    out.concat(ol_continuity_failures(p.body, p.offset))
    root = repo_root || find_repo_root(path)
    excal_hard, = excalidraw_checks(p.body, root)
    out.concat(excal_hard)
    out.concat(twin_parity_failures(path, p)) if path
    out
  end

  def advisories(text, path: nil, repo_root: nil)
    p = Precheck.parse(text)
    t = prose(p.body)
    sents = sentences(t, p.offset)
    out = []
    out.concat(nested_paren_advisories(sents))
    out.concat(raw_commit_advisories(t, p.offset))
    root = repo_root || find_repo_root(path)
    _, excal_adv = excalidraw_checks(p.body, root)
    out.concat(excal_adv)
    out
  end

  def korean?(path, text)
    return false if path.end_with?("-en.md")

    Precheck.parse(text).fm["lang"].to_s != "en"
  end

  def median(vals)
    return nil if vals.empty?

    s = vals.sort
    s.size.odd? ? s[s.size / 2] : (s[s.size / 2 - 1] + s[s.size / 2]) / 2.0
  end

  COMPARED = (%w[dash bold antithesis lexicon_change comma_sentences_pct top_opening_pct] + PATTERNS.keys).freeze

  def report(post, corpus_paths, repo_root: nil)
    text = File.read(post)
    is_ko = korean?(post, text)
    hard = hard_failures(text, path: post, repo_root: repo_root)
    adv = advisories(text, path: post, repo_root: repo_root)
    p = Precheck.parse(text)

    unless is_ko
      words = [prose(p.body).split.size, 1].max
      h2 = strip_html_comments(without_code(p.body)).scan(/^## /).size
      return {
        "post" => post, "type" => Precheck.post_type(text), "genre" => "en",
        "korean_prose_skipped" => true,
        "info" => { "words" => words, "sentences" => 0, "h2" => h2 },
        "same" => 0, "all" => 0, "rows" => [], "hits" => [], "chains" => [],
        "hard" => hard, "advisories" => adv
      }
    end

    mine = analyse(text)
    corpus = corpus_paths.reject { |cp| File.expand_path(cp) == File.expand_path(post) }
                         .map { |cp| [cp, File.read(cp)] }
                         .select { |cp, t| korean?(cp, t) }
                         .map { |_, t| analyse(t, corpus_only: true) }
                         .select { |a| a.metrics["sentences"] >= MIN_SENTENCES }
    same = corpus.select { |a| a.type == mine.type }
    rows = COMPARED.map do |k|
      [k, mine.metrics[k], median(same.map { |a| a.metrics[k] }), median(corpus.map { |a| a.metrics[k] })]
    end
    {
      "post" => post, "type" => mine.type, "genre" => Precheck.genre(text),
      "korean_prose_skipped" => false,
      "info" => mine.metrics.slice("words", "sentences", "h2"), "same" => same.size, "all" => corpus.size,
      "rows" => rows, "hits" => mine.hits, "chains" => mine.chains, "hard" => hard, "advisories" => adv
    }
  end

  def to_json_payload(r)
    {
      "post" => r["post"],
      "type" => r["type"],
      "genre" => r["genre"],
      "korean_prose_skipped" => r["korean_prose_skipped"],
      "info" => r["info"],
      "hard_failures" => r["hard"],
      "advisories" => r["advisories"],
      "antithesis_chains" => r["chains"].map { |run| { "lines" => run.map(&:first).uniq, "sample" => run.first.last[0, 100] } },
      "lexicon_hits" => r["hits"].group_by(&:first).map do |e, hs|
        { "id" => e.id, "headword" => e.headword, "tier" => e.tier, "count" => hs.size, "lines" => hs.map { |h| h[1] }.uniq }
      end,
      "metrics" => r["rows"].to_h { |k, v, same, all| [k, { "draft" => v.round(2), "same_median" => same&.round(2), "all_median" => all&.round(2) }] },
      "pass" => r["hard"].empty?
    }
  end

  def print_report(r, io = $stdout)
    i = r["info"]
    if r["korean_prose_skipped"]
      io.puts "#{r['post']}: #{i['words']} words, #{i['h2']} H2 (#{r['type']}, non-Korean: structural checks only)"
    else
      io.puts "#{r['post']}: #{i['words']} words, #{i['sentences']} Korean sentences, #{i['h2']} H2 " \
              "(#{r['type']}, lexicon genre #{r['genre']})"
    end
    r["hard"].each { |h| io.puts "  FAIL #{h}" }
    r["advisories"].each { |a| io.puts "  NOTE #{a}" }
    return if r["korean_prose_skipped"]

    print_chains(r["chains"], io)
    print_hits(r["hits"], io)
    io.puts "\n  counts per 1,000 words (*_pct: % of sentences); medians are context, not targets"
    io.puts format("  %-22s %8s %14s %10s", "", "draft", "#{r['type'][0, 9]} (#{r['same']})", "all (#{r['all']})")
    r["rows"].each do |k, v, same, all|
      io.puts format("  %-22s %8.1f %14s %10s", k, v, same ? format("%.1f", same) : "-", all ? format("%.1f", all) : "-")
    end
  end

  def print_chains(chains, io)
    return if chains.empty?

    io.puts "\n  antithesis chains (#{chains.size}); keep one per chain and state the rest directly:"
    chains.each do |run|
      io.puts "  - lines #{run.map(&:first).uniq.join(', ')}: #{run.first.last[0, 90]}"
    end
  end

  # One block per expression: where it occurs and the lexicon's guidance.
  def print_hits(hits, io)
    return if hits.empty?

    io.puts "\n  lexicon expressions (#{hits.size}); change only where the guidance says so:"
    hits.group_by(&:first).sort_by { |_, hs| -hs.size }.each do |e, hs|
      io.puts "  - #{e.headword} [#{e.tier}] x#{hs.size}: lines #{hs.map { |h| h[1] }.uniq.first(8).join(', ')}"
      io.puts "      e.g. #{hs.first[2][0, 100]}"
      io.puts "      change when: #{e.change_when}" if e.change_when
      io.puts "      keep when:   #{e.keep_when}" if e.keep_when
      io.puts "      how:         #{e.how}" if e.how
    end
  end
end

if $PROGRAM_NAME == __FILE__
  json_mode = false
  args = ARGV.dup
  if args.first == "--json"
    json_mode = true
    args.shift
  end
  post = args[0] or abort "usage: precheck.rb [--json] POST [CORPUS_GLOB]"
  abort "precheck: no such file: #{post}" unless File.file?(post)

  corpus_paths = if args[1]
                   Dir.glob(args[1])
                 else
                   dir = File.dirname(post)
                   Dir.glob("*.md", base: dir).map { |f| File.join(dir, f) }
                 end
  r = Precheck.report(post, corpus_paths)
  if json_mode
    puts JSON.pretty_generate(Precheck.to_json_payload(r))
  else
    Precheck.print_report(r)
    warn "precheck: no other Korean posts match corpus; pass a corpus glob as the second argument" if !r["korean_prose_skipped"] && r["all"].zero?
  end
  exit(r["hard"].empty? ? 0 : 1)
end
