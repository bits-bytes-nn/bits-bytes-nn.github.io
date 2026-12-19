# frozen_string_literal: true
#
# Fetches every paper post's citation count from Semantic Scholar in one batch
# request and writes _data/citations.json, which the build prints into each
# post (_plugins/citations.rb) and publishes as /citations.json. Run before
# `jekyll build`; CI does on every run (PRs, pushes and the daily one).
#
# The keyless API shares one rate limit worldwide and answers 429 often, to a
# batch too, so the request is retried with backoff, within DEADLINE. When it
# still fails, the counts the live site published last are kept instead, when
# they can be read. With neither, it warns and the site builds without counts;
# the browser then asks for them (js/citations.js).
# SEMANTIC_SCHOLAR_API_KEY, when set, is sent as the API key; a key the API
# refuses is reported as an error and the request is made again without it,
# so a lapsed secret never holds up a deploy.
#
# Usage: bundle exec ruby script/fetch-citations.rb

require "json"
require "net/http"
require "time"

module CitationFetch
  API = URI("https://api.semanticscholar.org/graph/v1/paper/batch?fields=citationCount")
  WAITS = [5, 10, 20, 40].freeze # seconds before each retry, unless the API asks for longer
  TIMEOUTS = { open_timeout: 10, ssl_timeout: 10, read_timeout: 30, write_timeout: 10, max_retries: 0 }.freeze
  TRY = TIMEOUTS.values_at(:open_timeout, :ssl_timeout, :read_timeout, :write_timeout).sum # one try's longest
  DEADLINE = 240 # the batch ends by then; with the fallback's one try, about 5 minutes at worst
  STALE = 7 * 24 * 60 * 60 # published counts older than this are reported as an error

  class KeyRefused < StandardError; end

  # The seams test/test_fetch_citations.rb replaces. `Citations` comes from
  # _plugins/citations.rb, which Jekyll loads (and the tests require).
  class << self
    attr_writer :http, :pause, :clock

    def http = @http ||= ->(uri, req) { Net::HTTP.start(uri.host, uri.port, use_ssl: uri.scheme == "https", **TIMEOUTS) { |h| h.request(req) } }
    def pause = @pause ||= ->(seconds) { sleep seconds }
    def clock = @clock ||= -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) }
  end

  # The Semantic Scholar ids to ask for, from posts' `data` (Jekyll's, after
  # _plugins/citations.rb): nil when there is nothing to fetch, because no post
  # gives a paper_doi or each one's is in `no_record` (mapped to null in
  # _data/citation_ids.yml: not asked for). Raises when the other paper posts
  # carry no id, which means the plugin did not run.
  def self.ids(posts, no_record = [])
    return nil if posts.none? { |post| post.data["paper_doi"] && !no_record.include?(post.data["paper_doi"]) }

    ids = posts.filter_map { |post| post.data["citation_id"] }.uniq
    raise ArgumentError, "no post has a citation_id; is _plugins/citations.rb loaded?" if ids.empty?

    ids
  end

  # The batch answer's body, or nil once every try has failed or `stop` (a
  # clock time; DEADLINE from now by default) is near. Raises KeyRefused when
  # the API refuses the key.
  def self.fetch(ids, key: "", stop: clock.call + DEADLINE)
    req = Net::HTTP::Post.new(API, "Content-Type" => "application/json")
    req["x-api-key"] = key unless key.empty?
    req.body = JSON.generate("ids" => ids)
    (WAITS + [nil]).each do |wait|
      return nil if clock.call + TRY > stop # no try that could run past it
      begin
        response = http.call(API, req)
        return response.body if response.is_a?(Net::HTTPSuccess)
        status = response.code
        raise KeyRefused, status if !key.empty? && %w[401 403].include?(status)
        # Another 4xx is this request's fault; asking again will not help.
        if status.start_with?("4") && status != "429"
          warn("fetch-citations: #{status} #{response.body.to_s.lines.first.to_s.strip[0, 200]}")
          return nil
        end
        retry_after = response["Retry-After"].to_i
      rescue KeyRefused
        raise
      rescue StandardError => e # best effort: whatever went wrong, the build goes on
        status = e.class.name
        retry_after = 0
      end
      return nil unless wait
      wait = retry_after.clamp(wait, WAITS.max) if retry_after.positive?
      return nil if clock.call + wait + TRY > stop
      warn("fetch-citations: #{status}, retrying in #{wait}s")
      pause.call(wait)
    end
  end

  # What the live site published last, or nil: a Hash with `fetched_at` and
  # `papers`, as this script writes it.
  def self.published(url)
    uri = URI(url)
    response = http.call(uri, Net::HTTP::Get.new(uri))
    data = response.is_a?(Net::HTTPSuccess) ? JSON.parse(response.body) : nil
    data if data.is_a?(Hash) && data["papers"].is_a?(Hash) && data["fetched_at"].is_a?(String)
  rescue StandardError
    nil
  end

  # Fetches the counts for `ids` and writes them to `out`, or, failing that,
  # the counts `published_url` holds. Calls `note.(message, level)` for each
  # warning or error. Returns what it wrote, or nil.
  def self.run(ids, out:, published_url:, key: "", note: method(:note), now: Time.now)
    stop = clock.call + DEADLINE # one deadline for both tries below
    begin
      answer = fetch(ids, key: key, stop: stop)
    rescue KeyRefused => e
      note.("Semantic Scholar refused SEMANTIC_SCHOLAR_API_KEY (#{e.message}); renew the secret. Asking without it", "error")
      answer = fetch(ids, stop: stop)
    end
    papers = nil
    if answer
      begin
        papers = Citations.entries(ids, JSON.parse(answer))
      rescue JSON::ParserError, ArgumentError => e
        note.("unusable answer from Semantic Scholar (#{e.message.lines.first.strip})", "warning")
      end
    end
    # Not one paper counted, while the live site shows counts, is an outage:
    # writing it would wipe them with a fresh fetched_at, which the staleness
    # check never flags. A site whose papers have no counts yet writes it.
    pub = published(published_url) if papers.nil? || papers.empty?
    if papers&.empty? && pub && !pub["papers"].empty?
      note.("Semantic Scholar counted none of the #{ids.size} papers", "warning")
      papers = nil
    end

    if papers
      data = { "fetched_at" => now.utc.iso8601, "papers" => papers.sort.to_h }
      puts "fetch-citations: #{papers.size} of #{ids.size} papers counted"
      missing = ids - papers.keys
      note.("no count for #{missing.join(", ")} (not found, or 0: see _data/citation_ids.yml)", "warning") unless missing.empty?
    elsif (data = pub)
      age = now - (Time.iso8601(data["fetched_at"]) rescue Time.at(0))
      note.("no usable answer from Semantic Scholar; kept the published counts of #{data["fetched_at"]}",
            age > STALE ? "error" : "warning")
    else
      note.("no usable answer from Semantic Scholar and no published counts; #{File.basename(out)} is not updated", "warning")
      return nil
    end
    File.write(out, JSON.pretty_generate(data) + "\n")
    data
  end

  # A warning or error: an annotation in CI. An error is also written to the
  # run's summary and to the step's `error` output, which a scheduled run
  # reports as an issue (script/report-health.sh).
  def self.note(message, level = "warning")
    warn(ENV["GITHUB_ACTIONS"] ? "::#{level} title=Citation counts::#{message}" : "fetch-citations: #{message}")
    return unless level == "error"

    { "GITHUB_STEP_SUMMARY" => "**Citation counts:** #{message}\n",
      "GITHUB_OUTPUT" => "error=Citation counts: #{message.tr("\n", " ")}\n" }.each do |var, line|
      File.write(ENV[var], line, mode: "a") unless ENV[var].to_s.empty?
    end
  end
end

if $PROGRAM_NAME == __FILE__
  require "jekyll"
  $stdout.sync = true
  root = File.expand_path("..", __dir__)
  out = File.join(root, "_data/citations.json")

  # Jekyll reads the posts, so `citation_id` is the plugin's answer, the same
  # one the build prints for the browser.
  site = Jekyll::Site.new(Jekyll.configuration("source" => root, "quiet" => true))
  site.reset
  site.read
  ids = begin
    no_record = (site.data["citation_ids"] || {}).select { |_, id| id.nil? }.keys
    CitationFetch.ids(site.posts.docs, no_record)
  rescue ArgumentError => e
    abort "fetch-citations: #{e.message}"
  end
  # A site without paper posts (a fork that writes none), or whose papers
  # Semantic Scholar has none of, has nothing to ask for.
  if ids.nil?
    puts "Notice: no post gives a paper_doi Semantic Scholar has (_data/citation_ids.yml); no citation counts to fetch."
    exit 0
  end

  url = "#{site.config["url"]}#{ENV.fetch("BASE_PATH", site.baseurl)}/citations.json"
  CitationFetch.run(ids, out: out, published_url: url, key: ENV["SEMANTIC_SCHOLAR_API_KEY"].to_s)
end
