# frozen_string_literal: true
#
# Unit tests for _plugins/label.rb: how a tag or category is shown.

require "minitest/autorun"
require_relative "../_plugins/label"

class TestLabel < Minitest::Test
  def setup
    @filter = Object.new.extend(LabelFilter)
  end

  def test_hyphens_become_spaces
    assert_equal "Grouped Query Attention", @filter.label("Grouped-Query-Attention")
    assert_equal "Paper Reviews, Agentic AI", @filter.label("Paper Reviews, Agentic-AI")
  end

  def test_nil_is_empty
    assert_equal "", @filter.label(nil)
  end
end
