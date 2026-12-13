# frozen_string_literal: true
#
# Runs every unit test here and in the skills: `bundle exec ruby test/run_all.rb`
#
# The plugins guard their Jekyll and Liquid registrations behind `defined?`, so
# their logic loads without a site; the bundle supplies minitest and nokogiri.

# The write-post skill's precheck has its tests beside it.
Dir[File.join(__dir__, "test_*.rb"), File.join(__dir__, "../.claude/skills/*/scripts/test_*.rb")].sort.each { |f| require f }
