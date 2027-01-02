#!/usr/bin/env ruby
# frozen_string_literal: true

# Deterministic validator and pass-gate computer for write-post Step 4 judge
# outputs. Eliminates LLM self-computed `pass` drift by validating JSON schemas,
# checking human-fixes.yml coverage, and computing `computed_pass` from numeric
# rubric gates, Step 2 fact-check results, and Step 1 precheck JSON.
#
#   ruby .claude/skills/write-post/scripts/validate_judge.rb \
#     --judge step4-judge.json \
#     [--facts step2-facts.json] \
#     [--precheck step1-precheck.json] \
#     [--fixes .claude/skills/write-post/evals/human-fixes.yml] \
#     [--series]

require "json"
require "optparse"
require "yaml"

module JudgeValidator
  DEFAULT_FIXES = File.join(__dir__, "..", "evals", "human-fixes.yml")
  COMMON_CRITERIA = %w[A B C D E F].freeze
  TYPE_CRITERIA = {
    "Insights" => %w[I1 I2].freeze,
    "Tech Guides" => %w[T1 T2 T3].freeze
  }.freeze
  VAGUE_FIX_RE = /\A(?:더\s*자세히|자세히\s*설명|보완\s*필요|보강|more\s+detail|expand|clarify|improve)\.?\z/i
  VALID_VERDICTS = %w[VERIFIED PARAPHRASE SCOPE WRONG NOT_FOUND UNVERIFIED].freeze
  UNRESOLVED_VERDICTS = %w[WRONG NOT_FOUND SCOPE].freeze
  NOT_PROVIDED = Object.new.freeze

  module_function

  def load_fixes(fixes_path)
    data = YAML.safe_load_file(fixes_path)
    unless data.is_a?(Hash) && data["checks"].is_a?(Array)
      return [nil, "invalid fixes YAML in #{fixes_path} (expected mapping with `checks` array)"]
    end

    [data, nil]
  rescue Psych::SyntaxError => err
    [nil, "invalid YAML in #{fixes_path}: #{err.message}"]
  end

  def applicable_judge_fix_ids(fixes_path, is_series: false, is_korean: true, data: nil)
    parsed = data || YAML.safe_load_file(fixes_path)
    Array(parsed["checks"]).select do |c|
      next false unless c.is_a?(Hash) && c["enforcement"] == "judge"

      scope = c["scope"].to_s
      next false if scope == "series" && !is_series
      next false if scope == "korean" && !is_korean
      next false if scope == "translation"

      true
    end.map { |c| c["id"] }
  end

  def validate(judge:, facts: NOT_PROVIDED, precheck: NOT_PROVIDED, fixes_path: DEFAULT_FIXES, is_series: false, is_korean: true)
    schema_errors = []
    gate_failures = []
    warnings = []

    unless judge.is_a?(Hash)
      return { "valid" => false, "schema_errors" => ["judge JSON must be an object"], "gate_failures" => [], "warnings" => [], "computed_pass" => false }
    end

    # 1. Meta validation
    meta = judge["meta"]
    unless meta.is_a?(Hash)
      schema_errors << "missing `meta` object"
      meta = {}
    end
    post_type = meta["post_type"].to_s
    unless TYPE_CRITERIA.key?(post_type)
      schema_errors << "meta.post_type must be one of #{TYPE_CRITERIA.keys.join(', ')} (got #{post_type.inspect})"
    end
    %w[writer_model judge_model rubric_version].each do |k|
      schema_errors << "meta.#{k} is required" if meta[k].to_s.strip.empty?
    end
    round = meta["round"]
    schema_errors << "meta.round must be a positive integer" unless round.is_a?(Integer) && round >= 1
    if !meta["writer_model"].to_s.empty? && meta["writer_model"] == meta["judge_model"]
      warnings << "same-model judging bias: writer_model == judge_model (#{meta['judge_model']})"
    end

    # 2. Scores validation
    expected_keys = COMMON_CRITERIA + (TYPE_CRITERIA[post_type] || [])
    scores = judge["scores"]
    score_values = {}
    if !scores.is_a?(Hash)
      schema_errors << "missing `scores` object"
    else
      expected_keys.each do |k|
        entry = scores[k]
        if !entry.is_a?(Hash)
          schema_errors << "scores.#{k} is missing"
          next
        end
        val = entry["score"]
        if !val.is_a?(Numeric) || val < 0 || val > 10
          schema_errors << "scores.#{k}.score must be a number in 0..10 (got #{val.inspect})"
        else
          score_values[k] = val.to_f
        end
        schema_errors << "scores.#{k}.reason must be a non-empty string" if entry["reason"].to_s.strip.empty?
      end
    end

    # 3. Checklist validation
    checklist = judge["checklist"]
    repeated_ids = []
    if !checklist.is_a?(Hash)
      schema_errors << "missing `checklist` object"
    else
      seen = {}
      %w[repeated avoided na].each do |bucket|
        items = checklist[bucket]
        unless items.is_a?(Array)
          schema_errors << "checklist.#{bucket} must be an array"
          next
        end
        items.each_with_index do |item, idx|
          if !item.is_a?(Hash) || item["id"].to_s.strip.empty? || item["evidence"].to_s.strip.empty?
            schema_errors << "checklist.#{bucket}[#{idx}] must be an object with non-empty `id` and `evidence`"
            next
          end
          id = item["id"]
          schema_errors << "checklist duplicate id `#{id}` across buckets" if seen[id]
          seen[id] = bucket
          if bucket == "repeated"
            repeated_ids << id
            schema_errors << "checklist.repeated[#{idx}] (`#{id}`) must include integer `line`" unless item["line"].is_a?(Integer) && item["line"] >= 1
          end
        end
      end

      if File.file?(fixes_path)
        fixes_data, fixes_err = load_fixes(fixes_path)
        if fixes_err
          schema_errors << fixes_err
        else
          expected_ids = applicable_judge_fix_ids(fixes_path, is_series: is_series, is_korean: is_korean, data: fixes_data)
          missing_ids = expected_ids - seen.keys
          schema_errors << "checklist missing applicable human-fixes IDs: #{missing_ids.join(', ')}" unless missing_ids.empty?
        end
      else
        schema_errors << "fixes file not found: #{fixes_path}"
      end
    end

    # 4. Major issues & fixes validation
    major_issues = judge["major_issues"]
    if !major_issues.is_a?(Array)
      schema_errors << "missing `major_issues` array"
      major_issues = []
    else
      major_issues.each_with_index do |mi, idx|
        unless mi.is_a?(Hash) && !mi["criterion"].to_s.strip.empty? && !mi["description"].to_s.strip.empty? && !mi["fix"].to_s.strip.empty?
          schema_errors << "major_issues[#{idx}] requires `criterion`, `description`, and `fix`"
          next
        end
        schema_errors << "major_issues[#{idx}].fix is too vague (#{mi['fix'].inspect})" if mi["fix"].to_s.strip.match?(VAGUE_FIX_RE)
      end
    end

    fixes = judge["fixes"]
    if fixes.is_a?(Hash)
      fixes.each do |k, v|
        schema_errors << "fixes.#{k} is too vague (#{v.inspect})" if v.to_s.strip.match?(VAGUE_FIX_RE)
      end
    end

    # 5. Deterministic Gate Evaluation
    raw_mean = score_values.empty? ? 0.0 : (score_values.values.sum / score_values.size)
    mean_score = raw_mean.round(2)
    gate_failures << "mean score #{raw_mean.round(4)} < 8.5" if !score_values.empty? && raw_mean < 8.5
    score_values.each do |k, v|
      next if k == "F"

      gate_failures << "criterion #{k} score #{v} < 8.0" if v < 8.0
    end
    gate_failures << "criterion F score #{score_values['F']} < 9.0" if score_values["F"] && score_values["F"] < 9.0
    gate_failures << "#{major_issues.size} major issue(s) remain" unless major_issues.empty?
    gate_failures << "repeated human-fixes: #{repeated_ids.join(', ')}" unless repeated_ids.empty?

    # 6. Step 2 Fact-check integration
    unresolved_facts = 0
    unless facts.equal?(NOT_PROVIDED)
      if !facts.is_a?(Array)
        schema_errors << "facts JSON must be an array"
      else
        facts.each_with_index do |f, idx|
          unless f.is_a?(Hash) && VALID_VERDICTS.include?(f["verdict"].to_s)
            schema_errors << "facts[#{idx}] must be an object with valid `verdict` (#{VALID_VERDICTS.join('|')})"
            next
          end
          unless f["resolved"].nil? || f["resolved"] == true || f["resolved"] == false
            schema_errors << "facts[#{idx}].resolved must be boolean true or false (got #{f['resolved'].inspect})"
          end
          unresolved_facts += 1 if UNRESOLVED_VERDICTS.include?(f["verdict"].to_s) && f["resolved"] != true
        end
        gate_failures << "#{unresolved_facts} unresolved Step 2 fact-check verdict(s) (WRONG/NOT_FOUND/SCOPE)" if unresolved_facts > 0
      end
    end

    # 7. Step 1 Precheck integration
    precheck_hard = 0
    unless precheck.equal?(NOT_PROVIDED)
      if !precheck.is_a?(Hash) || !precheck["hard_failures"].is_a?(Array)
        schema_errors << "precheck JSON must be an object with `hard_failures` array"
      else
        precheck_hard = precheck["hard_failures"].size
        gate_failures << "#{precheck_hard} Step 1 precheck hard failure(s)" if precheck_hard > 0
      end
    end

    computed_pass = schema_errors.empty? && gate_failures.empty?
    if judge["pass"] == true && !computed_pass
      warnings << "judge self-reported `pass: true` overridden to `false` by deterministic gate"
    end

    {
      "valid" => schema_errors.empty?,
      "mean_score" => mean_score,
      "unresolved_facts" => unresolved_facts,
      "precheck_hard_failures" => precheck_hard,
      "major_issue_count" => major_issues.size,
      "repeated_fixes" => repeated_ids,
      "schema_errors" => schema_errors,
      "gate_failures" => gate_failures,
      "warnings" => warnings,
      "computed_pass" => computed_pass
    }
  end
end

if $PROGRAM_NAME == __FILE__
  opts = { fixes_path: JudgeValidator::DEFAULT_FIXES, is_series: false, is_korean: true }
  OptionParser.new do |o|
    o.banner = "usage: validate_judge.rb --judge FILE [--facts FILE] [--precheck FILE] [--fixes FILE] [--series] [--non-korean]"
    o.on("--judge FILE", "Step 4 judge JSON") { |v| opts[:judge] = v }
    o.on("--facts FILE", "Step 2 fact-check JSON") { |v| opts[:facts] = v }
    o.on("--precheck FILE", "Step 1 precheck --json output") { |v| opts[:precheck] = v }
    o.on("--fixes FILE", "human-fixes.yml path") { |v| opts[:fixes_path] = v }
    o.on("--series", "Include series-scoped human-fixes checks") { opts[:is_series] = true }
    o.on("--non-korean", "Skip Korean-only human-fixes checks") { opts[:is_korean] = false }
  end.parse!

  unless opts[:judge]
    warn "validate_judge: --judge FILE is required"
    exit(2)
  end

  load_json = lambda do |path|
    unless File.file?(path)
      warn "validate_judge: no such file: #{path}"
      exit(2)
    end
    JSON.parse(File.read(path))
  rescue JSON::ParserError => err
    warn "validate_judge: invalid JSON in #{path}: #{err.message}"
    exit(2)
  end

  result = JudgeValidator.validate(
    judge: load_json.call(opts[:judge]),
    facts: opts[:facts] ? load_json.call(opts[:facts]) : JudgeValidator::NOT_PROVIDED,
    precheck: opts[:precheck] ? load_json.call(opts[:precheck]) : JudgeValidator::NOT_PROVIDED,
    fixes_path: opts[:fixes_path],
    is_series: opts[:is_series],
    is_korean: opts[:is_korean]
  )
  puts JSON.pretty_generate(result)
  exit(2) unless result["valid"]
  exit(result["computed_pass"] ? 0 : 1)
end
