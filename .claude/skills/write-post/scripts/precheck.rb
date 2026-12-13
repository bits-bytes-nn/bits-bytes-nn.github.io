#!/usr/bin/env ruby
# frozen_string_literal: true

# The write-post skill's mechanical prose check. It runs before any judge: what
# a machine can count, it counts. See docs/writing.md "Prose".
#
#   ruby .claude/skills/write-post/scripts/precheck.rb _posts/<date>-<slug>.md [CORPUS_GLOB]
#
# It prints three things:
# - hard failures (exit 1): an emoji outside code and tables, or a `#`
#   heading in the body;
# - where to reread: expressions from the im-not-ai lexicon (../third_party),
#   phrases Korean readers judged unnatural in model-written Korean, each with
#   its guidance on when to change it and when to keep it; and chains of
#   negation antitheses ("X가 아니라 Y") in neighbouring sentences, the
#   strongest measured signal of model-written Korean in that project;
# - counts per 1,000 words beside the medians of the other Korean posts of the
#   same type and of all of them. These are context, not targets: no post here
#   is a clean human baseline (most are generated), so nothing is flagged on a
#   number.
#
# Rules the lint already holds (a sentence ending in a colon, math, front
# matter) stay in script/lint-posts.rb.

require "json"
require "yaml"

module Precheck
  PATTERNS = YAML.safe_load_file(File.join(__dir__, "prose-patterns.yml"))
  LEXICON_PATH = File.join(__dir__, "..", "third_party", "im-not-ai", "lexicon.json")
  # A character shown as an emoji: one with emoji presentation, or a symbol
  # followed by the emoji variation selector. Arrows and check marks are text.
  EMOJI = /\p{Emoji_Presentation}|\p{Extended_Pictographic}\u{FE0F}/
  ANTITHESIS = /(?:이|가|것이|게) 아니라|(?:인가|인지), [^,.]{1,30}(?:인가|인지)/
  CHAIN_SPAN = 3 # sentences: two antitheses this close read as one mould
  MIN_SENTENCES = 50 # a shorter post says little about a type's habits

  Entry = Struct.new(:id, :headword, :tier, :detect, :exclude, :change_when, :keep_when, :how)

  def self.post_type(text) = text[/^categories:\s*\[\s*"([^"]+)"/, 1].to_s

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
    parts = text.split(/^---[ \t]*$/, 3)
    return [text, 1] unless parts.size == 3 && parts[0].strip.empty?
    [parts[2], parts[0].count("\n") + parts[1].count("\n") + 1]
  end

  # Blank a span but keep its newlines, so line numbers survive.
  def blank(str) = str.gsub(/[^\n]/, "")

  # The body without code: fenced blocks (indented ones too) and inline code.
  def without_code(body)
    body.gsub(/^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*/m) { |m| blank(m) }
        .gsub(/`[^`\n]*`/, " ")
  end

  # The prose a reader reads as running text: no code, math, HTML tags,
  # headings, tables or quotations (quotations keep their own wording), and
  # link targets dropped. Line for line with the body.
  def prose(body)
    without_code(body)
      .gsub(/\$\$.*?\$\$/m) { |m| " #{blank(m)}" }
      .gsub(%r{</?[A-Za-z][^>]*>}m) { |m| " #{blank(m)}" }
      .gsub(/^[ \t]*(\||>|#).*$/, "")
      .gsub(/\]\([^)]*\)/, "]")
  end

  # [line, sentence] pairs. A sentence ends at . ! or ? (and a closing quote or
  # bracket) followed by space, so a decimal point never splits one.
  def sentences(prose, offset = 1)
    prose.lines.each_with_index.flat_map do |line, i|
      line.split(/(?:(?<=[.!?])|(?<=[.!?]["”'’)\]]))\s+/).map(&:strip).reject(&:empty?).map { |s| [offset + i, s] }
    end
  end

  def korean_sentence?(s) = s.match?(/(?:다|요)[.!?]["”'’)\]]*\z/)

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

  Analysis = Struct.new(:metrics, :hits, :chains, :type)

  def analyse(text)
    b, offset = split(text)
    t = prose(b)
    words = [t.split.size, 1].max
    per_k = ->(n) { 1000.0 * n / words }
    sents = sentences(t, offset)
    ko = sents.map(&:last).select { |s| korean_sentence?(s) }
    pct = ->(n) { ko.empty? ? 0.0 : 100.0 * n / ko.size }
    hits = lexicon_hits(sents, Precheck.lexicon(Precheck.genre(text)))
    m = {
      "words" => words,
      "sentences" => ko.size,
      "h2" => without_code(b).scan(/^## /).size,
      "dash" => per_k.(t.scan("—").size),
      "bold" => per_k.(t.scan("**").size / 2),
      "antithesis" => per_k.(t.scan(ANTITHESIS).size),
      # The lexicon's "change" tier only: its "conditional" entries are often
      # the right word in a technical post (레이어, 궤적).
      "lexicon_change" => per_k.(hits.count { |e, _, _| e.tier == "change" }),
      "comma_sentences_pct" => pct.(ko.count { |s| s.include?(",") }),
      "top_opening_pct" => pct.(ko.map { |s| s.split.first }.tally.values.max || 0),
    }
    PATTERNS.each { |group, phrases| m[group] = per_k.(phrases.sum { |p| t.scan(p).size }) }
    Analysis.new(m, hits, antithesis_chains(sents), Precheck.post_type(text))
  end

  def hard_failures(text)
    b, offset = split(text)
    without_code(b).lines.each_with_index.flat_map do |line, i|
      out = []
      unless line.match?(/^[ \t]*\|/) # a table's check marks are data
        line.scan(EMOJI).each { |c| out << "line #{offset + i}: emoji #{c} (U+#{c.ord.to_s(16).upcase})" }
      end
      out << "line #{offset + i}: a `#` heading in the body: #{line.strip}" if line.start_with?("# ")
      out
    end
  end

  def korean?(path, text) = !path.end_with?("-en.md") && text !~ /^lang:\s*en\s*$/

  def median(vals)
    return nil if vals.empty?
    s = vals.sort
    s.size.odd? ? s[s.size / 2] : (s[s.size / 2 - 1] + s[s.size / 2]) / 2.0
  end

  COMPARED = (%w[dash bold antithesis lexicon_change comma_sentences_pct top_opening_pct] + PATTERNS.keys).freeze

  def report(post, corpus_paths)
    text = File.read(post)
    mine = analyse(text)
    corpus = corpus_paths.reject { |p| File.expand_path(p) == File.expand_path(post) }
                         .map { |p| [p, File.read(p)] }
                         .select { |p, t| korean?(p, t) }
                         .map { |_, t| analyse(t) }
                         .select { |a| a.metrics["sentences"] >= MIN_SENTENCES }
    same = corpus.select { |a| a.type == mine.type }
    rows = COMPARED.map do |k|
      [k, mine.metrics[k], median(same.map { |a| a.metrics[k] }), median(corpus.map { |a| a.metrics[k] })]
    end
    { "post" => post, "type" => mine.type, "genre" => Precheck.genre(text),
      "info" => mine.metrics.slice("words", "sentences", "h2"), "same" => same.size, "all" => corpus.size,
      "rows" => rows, "hits" => mine.hits, "chains" => mine.chains, "hard" => hard_failures(text) }
  end

  def print_report(r, io = $stdout)
    i = r["info"]
    io.puts "#{r['post']}: #{i['words']} words, #{i['sentences']} Korean sentences, #{i['h2']} H2 " \
            "(#{r['type']}, lexicon genre #{r['genre']})"
    r["hard"].each { |h| io.puts "  FAIL #{h}" }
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
  post = ARGV[0] or abort "usage: precheck.rb POST [CORPUS_GLOB]"
  abort "precheck: no such file: #{post}" unless File.file?(post)
  abort "precheck: #{post} is not a Korean post; the checks are for Korean prose" unless Precheck.korean?(post, File.read(post))
  glob = ARGV[1] || File.join(File.dirname(post), "*.md")
  r = Precheck.report(post, Dir[glob])
  Precheck.print_report(r)
  warn "precheck: no other Korean posts match #{glob}; pass the posts' glob as the second argument" if r["all"].zero?
  exit(r["hard"].empty? ? 0 : 1)
end
