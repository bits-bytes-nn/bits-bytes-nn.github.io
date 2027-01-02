# frozen_string_literal: true

# ruby .claude/skills/write-post/scripts/test_eval_assets.rb
# Automatically discovered by test/run_all.rb (CI-safe: zero network, zero
# sibling repo dependency, shallow-clone aware).

require "json"
require "minitest/autorun"
require "open3"
require "tmpdir"
require "yaml"
require_relative "precheck"
require_relative "validate_judge"

class TestWritePostEvalAssets < Minitest::Test
  SKILL_DIR = File.expand_path("..", __dir__)
  FIXES_PATH = File.join(SKILL_DIR, "evals", "human-fixes.yml")
  PATTERNS_PATH = File.join(SKILL_DIR, "scripts", "prose-patterns.yml")
  RUBRIC_PATH = File.join(SKILL_DIR, "references", "rubric.md")
  EVAL_DOC_PATH = File.join(SKILL_DIR, "references", "evaluation.md")
  FIXTURES_DIR = File.join(SKILL_DIR, "evals", "fixtures")
  PRECHECK_SCRIPT = File.join(SKILL_DIR, "scripts", "precheck.rb")
  VALIDATOR_SCRIPT = File.join(SKILL_DIR, "scripts", "validate_judge.rb")

  ALLOWED_CATEGORIES = %w[fact pedagogy flow prose translation visual].freeze
  ALLOWED_SCOPES = %w[all korean series translation diagrams references].freeze
  ALLOWED_ENFORCEMENTS = %w[deterministic judge visual].freeze

  def build_valid_judge(post_type: "Insights", is_series: false, overrides: {})
    criteria = JudgeValidator::COMMON_CRITERIA + JudgeValidator::TYPE_CRITERIA.fetch(post_type)
    scores = criteria.to_h { |k| [k, { "score" => (k == "F" ? 9.5 : 8.8), "reason" => "verified in draft" }] }
    ids = JudgeValidator.applicable_judge_fix_ids(FIXES_PATH, is_series: is_series)
    checklist = {
      "repeated" => [],
      "avoided" => ids.map { |id| { "id" => id, "evidence" => "checked cleanly" } },
      "na" => []
    }
    base = {
      "meta" => {
        "post_type" => post_type,
        "round" => 1,
        "writer_model" => "model-writer",
        "judge_model" => "model-judge",
        "rubric_version" => "write-post-1.0"
      },
      "scores" => scores,
      "major_issues" => [],
      "unnatural_sentences" => [],
      "checklist" => checklist,
      "fixes" => {},
      "pass" => true
    }
    base.merge(overrides)
  end

  def test_human_fixes_schema_and_provenance
    data = YAML.safe_load_file(FIXES_PATH)
    assert_equal 2, data["version"]
    checks = data["checks"]
    assert_kind_of Array, checks
    refute_empty checks

    ids = checks.map { |c| c["id"] }
    assert_equal ids.uniq, ids, "duplicate IDs in human-fixes.yml"

    shallow_out, _err, shallow_st = Open3.capture3("git", "-C", SKILL_DIR, "rev-parse", "--is-shallow-repository")
    can_check_commits = shallow_st.success? && shallow_out.strip == "false"

    checks.each do |c|
      assert_match(/\A[a-z0-9]+(?:-[a-z0-9]+)*\z/, c["id"].to_s)
      assert_includes ALLOWED_CATEGORIES, c["category"], c["id"]
      assert_includes ALLOWED_SCOPES, c["scope"], c["id"]
      assert_includes ALLOWED_ENFORCEMENTS, c["enforcement"], c["id"]
      refute_empty c["check"].to_s.strip, c["id"]

      src = c["source"].to_s
      assert_match(/\A[0-9a-f]{7,40}\z/, src, "human-fixes `#{c['id']}` source must be a real commit SHA, got #{src.inspect}")
      if can_check_commits
        _, _, st = Open3.capture3("git", "-C", SKILL_DIR, "cat-file", "-e", "#{src}^{commit}")
        assert st.success?, "human-fixes `#{c['id']}` commit #{src} not found in git history"
      end
    end
  end

  def test_prose_patterns_compile_and_have_no_dead_or_duplicate_entries
    patterns = YAML.safe_load_file(PATTERNS_PATH)
    patterns.each do |group, list|
      assert_kind_of Array, list, group
      list.each { |p| Regexp.new(p) }
    end
    refute_includes patterns["staging"], "이 아니라"
    refute_includes patterns["staging"], "가 아니라"
    refute_includes patterns["passive"], "되어진"
    refute_includes patterns["passive"], "보여지"
  end

  def test_standalone_rubric_and_evaluation_docs_have_no_git_fetch
    rubric = File.read(RUBRIC_PATH)
    assert_includes rubric, "write-post-1.0"
    %w[A B C D E F I1 I2 T1 T2 T3].each do |crit|
      assert_match(/###?#? #{crit}\./, rubric, "rubric.md missing criterion #{crit}")
    end
    refute_match(/git\s+-C.*fetch/, rubric)

    eval_doc = File.read(EVAL_DOC_PATH)
    refute_match(/git\s+-C.*fetch/, eval_doc)
    assert_includes eval_doc, "references/rubric.md"
    assert_includes eval_doc, "validate_judge.rb"
  end

  def test_validate_judge_passes_clean_insights_and_tech_guide
    %w[Insights Tech\ Guides].each do |pt|
      res = JudgeValidator.validate(
        judge: build_valid_judge(post_type: pt),
        facts: [{ "claim" => "x", "line" => 10, "verdict" => "VERIFIED", "resolved" => false }],
        precheck: { "hard_failures" => [] }
      )
      assert res["valid"], res["schema_errors"].join("; ")
      assert res["computed_pass"], res["gate_failures"].join("; ")
    end
  end

  def test_validate_judge_overrides_false_llm_pass_on_all_gate_conditions
    # 1. Low criterion F (< 9.0)
    j1 = build_valid_judge
    j1["scores"]["F"]["score"] = 8.5
    r1 = JudgeValidator.validate(judge: j1)
    refute r1["computed_pass"]
    assert_match(/criterion F/, r1["gate_failures"].join)
    assert_match(/overridden/, r1["warnings"].join)

    # 2. Low mean (< 8.5) even when all >= 8.0 and F >= 9.0
    j2 = build_valid_judge
    j2["scores"].each { |k, v| v["score"] = (k == "F" ? 9.0 : 8.0) }
    r2 = JudgeValidator.validate(judge: j2)
    refute r2["computed_pass"]
    assert_match(/mean score/, r2["gate_failures"].join)

    # 3. Repeated human-fixes item
    j3 = build_valid_judge
    first_id = j3["checklist"]["avoided"].shift["id"]
    j3["checklist"]["repeated"] << { "id" => first_id, "line" => 15, "evidence" => "found regression" }
    r3 = JudgeValidator.validate(judge: j3)
    refute r3["computed_pass"]
    assert_equal [first_id], r3["repeated_fixes"]

    # 4. Unresolved Step 2 fact verdict (including string "false" fail-closed!)
    r4 = JudgeValidator.validate(
      judge: build_valid_judge,
      facts: [{ "claim" => "wrong num", "line" => 12, "verdict" => "WRONG", "resolved" => "false" }]
    )
    refute r4["valid"]
    refute r4["computed_pass"]
    assert_equal 1, r4["unresolved_facts"]
    assert_match(/must be boolean/, r4["schema_errors"].join)

    # 5. Unrounded mean just below 8.5 (8.49625 rounds to 8.50) must still fail & print exact < 8.5 value
    j_edge = build_valid_judge
    j_edge["scores"].each { |k, v| v["score"] = (k == "F" ? 9.0 : 8.424285714285714) }
    r_edge = JudgeValidator.validate(judge: j_edge)
    refute r_edge["computed_pass"]
    assert_match(/mean score 8\.4963 < 8\.5/, r_edge["gate_failures"].join)

    # 6. Nonexistent --fixes file must fail closed (never silently skip checklist)
    r_nofix = JudgeValidator.validate(judge: build_valid_judge, fixes_path: "/nonexistent/human-fixes.yml")
    refute r_nofix["valid"]
    refute r_nofix["computed_pass"]
    assert_match(/fixes file not found/, r_nofix["schema_errors"].join)

    # 7. Explicit nil / false facts or precheck must fail closed (never silently skip)
    r_nil_facts = JudgeValidator.validate(judge: build_valid_judge, facts: nil)
    refute r_nil_facts["valid"]
    refute r_nil_facts["computed_pass"]
    assert_match(/facts JSON must be an array/, r_nil_facts["schema_errors"].join)

    r_false_pre = JudgeValidator.validate(judge: build_valid_judge, precheck: false)
    refute r_false_pre["valid"]
    refute r_false_pre["computed_pass"]
    assert_match(/precheck JSON must be an object/, r_false_pre["schema_errors"].join)

    # 8. Step 1 precheck hard failure
    r5 = JudgeValidator.validate(
      judge: build_valid_judge,
      precheck: { "hard_failures" => ["url-parity: 1 body URL(s) missing"] }
    )
    refute r5["computed_pass"]
    assert_equal 1, r5["precheck_hard_failures"]
  end

  def test_validate_judge_rejects_schema_violations_and_vague_fixes
    bad = build_valid_judge
    bad["checklist"]["avoided"].pop
    bad["fixes"] = { "B" => "더 자세히" }
    res = JudgeValidator.validate(judge: bad)
    refute res["valid"]
    refute res["computed_pass"]
    assert_match(/missing applicable human-fixes IDs/, res["schema_errors"].join("\n"))
    assert_match(/too vague/, res["schema_errors"].join("\n"))

    # --series requires series-cross-post-consistency
    series_missing = build_valid_judge(is_series: false)
    res_series = JudgeValidator.validate(judge: series_missing, is_series: true)
    refute res_series["valid"]
    assert_match(/series-cross-post-consistency/, res_series["schema_errors"].join)
  end

  def test_validate_judge_cli_exit_codes
    Dir.mktmpdir do |d|
      j_ok = File.join(d, "ok.json")
      j_fail = File.join(d, "fail.json")
      j_bad = File.join(d, "bad.json")
      File.write(j_ok, JSON.generate(build_valid_judge))
      fail_payload = build_valid_judge
      fail_payload["major_issues"] = [{ "criterion" => "I2", "line" => 20, "description" => "unexplained table", "fix" => "Add prose walkthrough for each row" }]
      File.write(j_fail, JSON.generate(fail_payload))
      File.write(j_bad, JSON.generate({ "meta" => {} }))

      _, _, st_ok = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_ok)
      assert_equal 0, st_ok.exitstatus

      _, _, st_fail = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_fail)
      assert_equal 1, st_fail.exitstatus

      _, _, st_bad = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_bad)
      assert_equal 2, st_bad.exitstatus

      # Invalid JSON / missing file also exits 2 (distinct from gate-fail exit 1)
      j_corrupt = File.join(d, "corrupt.json")
      File.write(j_corrupt, "{bad json")
      _, _, st_corrupt = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_corrupt)
      assert_equal 2, st_corrupt.exitstatus

      _, _, st_missing = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", File.join(d, "missing.json"))
      assert_equal 2, st_missing.exitstatus

      # null/false --facts and --precheck files and malformed/empty --fixes YAML exit 2
      null_json = File.join(d, "null.json")
      File.write(null_json, "null")
      _, _, st_nf = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_ok, "--facts", null_json)
      assert_equal 2, st_nf.exitstatus
      _, _, st_np = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_ok, "--precheck", null_json)
      assert_equal 2, st_np.exitstatus

      bad_yml = File.join(d, "bad.yml")
      empty_yml = File.join(d, "empty.yml")
      File.write(bad_yml, ": : : [broken")
      File.write(empty_yml, "")
      out_by, _, st_by = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_ok, "--fixes", bad_yml)
      assert_equal 2, st_by.exitstatus
      assert_equal false, JSON.parse(out_by)["valid"]
      out_ey, _, st_ey = Open3.capture3("ruby", VALIDATOR_SCRIPT, "--judge", j_ok, "--fixes", empty_yml)
      assert_equal 2, st_ey.exitstatus
      assert_equal false, JSON.parse(out_ey)["valid"]
    end
  end

  def test_seeded_eval_fixtures_end_to_end_with_precheck
    clean = File.join(FIXTURES_DIR, "clean-insight.md")
    defect = File.join(FIXTURES_DIR, "defect-structural.md")

    out_ok, _err_ok, st_ok = Open3.capture3("ruby", PRECHECK_SCRIPT, "--json", clean)
    assert st_ok.success?, out_ok
    ok_json = JSON.parse(out_ok)
    assert_equal true, ok_json["pass"]
    assert_empty ok_json["hard_failures"]

    out_bad, _err_bad, st_bad = Open3.capture3("ruby", PRECHECK_SCRIPT, "--json", defect)
    refute st_bad.success?
    bad_json = JSON.parse(out_bad)
    assert_equal false, bad_json["pass"]
    hard_str = bad_json["hard_failures"].join("\n")
    adv_str = bad_json["advisories"].join("\n")
    assert_match(/body URL\(s\) missing from References/, hard_str)
    assert_match(/References URL\(s\) not cited in body/, hard_str)
    assert_match(/ordered list resumes at `2\.`/, hard_str)
    assert_match(/nested parentheses/, adv_str)
    assert_match(/raw commit hash `a1b2c3d`/, adv_str)
  end
end
