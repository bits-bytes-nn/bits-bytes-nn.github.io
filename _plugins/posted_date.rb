# frozen_string_literal: true
#
# Gives every post `posted_at`, the day it went up here, and orders the posts by
# it. Sets `last_modified_at` to the later of that day (when it is later than
# `date:`) and `modified:`, the day a post was last corrected or regenerated
# after it went up.
#
# A paper post's `date:` is the paper's publication date, and it builds the URL;
# the file name carries the day the post went up here. Listings, "Published",
# the JSON-LD, <lastmod> and the feed go by that day, not the paper's.
#
# The layouts show and date a post by `posted_at`; the post page also shows
# `date:` as the paper's date. jekyll-sitemap and feed.xml read
# `last_modified_at`. Posts never set it themselves (forbidden_keys in
# _data/post_conventions.yml); they set `modified:`.
require "date"

module PostedDate
  # `basename` is the post's file name; `date` its front-matter Time. Returns
  # the file-name date as a UTC Time when it is a later day, else nil.
  def self.later_file_day(basename, date)
    posted = Date.strptime(basename.to_s[0, 10], "%Y-%m-%d")
    Time.utc(posted.year, posted.month, posted.day) if posted > date.to_date
  rescue ArgumentError
    nil
  end

  # The post's modified time: the latest of the later file-name day and
  # `modified` (a Date, from front matter), as a UTC Time; nil with neither.
  # A `modified:` on the posting day itself changes nothing: as midnight it
  # would read as earlier than a post published later that day.
  def self.last_modified(basename, date, modified = nil)
    posted = posted_at(basename, date)
    # The lint holds `modified:` to a date; anything else is not one here.
    edited = Time.utc(modified.year, modified.month, modified.day) if modified.is_a?(Date) && modified > posted.to_date
    [later_file_day(basename, date), edited].compact.max
  end

  # The day the post went up: the later file-name date, else `date:` itself.
  def self.posted_at(basename, date)
    later_file_day(basename, date) || date
  end

  # Jekyll orders posts with Document#<=>, by `date:`: site.posts, site.tags,
  # site.categories and jekyll-paginate's home pages all come from it. Posts
  # compare by `posted_at` first; anything without one, as before.
  module Order
    def <=>(other)
      mine = data["posted_at"]
      theirs = other.respond_to?(:data) ? other.data["posted_at"] : nil
      cmp = mine && theirs ? mine <=> theirs : nil
      cmp.nil? || cmp.zero? ? super : cmp
    end
  end
end

# Guarded so test/ can require this file without Jekyll loaded.
if defined?(Jekyll::Hooks)
  Jekyll::Document.prepend(PostedDate::Order)

  Jekyll::Hooks.register :site, :post_read do |site|
    site.posts.docs.each do |post|
      basename = File.basename(post.path)
      post.data["posted_at"] = PostedDate.posted_at(basename, post.date)
      modified = PostedDate.last_modified(basename, post.date, post.data["modified"])
      post.data["last_modified_at"] = modified if modified
    end
  end
end
