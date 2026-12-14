---
layout: page
title: Search
permalink: /search/
description: >-
  Full-text search across every post on this blog — by title, body, category,
  or tag.
main_nav: true
nav_order: 7
lang: en
# An empty shell until JavaScript runs, so there is nothing here for a search
# engine to index: out of the sitemap, and head.html marks it noindex.
sitemap: false
---

<div id="search-container">
  <input type="search" id="search-input" data-index="{{ '/search.json' | prepend: site.baseurl }}" data-site-lang="{{ site.lang }}" placeholder="Search titles, text and tags…"
         autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Search posts" lang="{{ site.ui_lang }}">
  {%- comment -%}
    A linked ?q= goes into the box before the first paint, not when the
    deferred js/search.js runs: the results box is a screen tall once the box
    holds a query (_sass/_search.scss), and growing after the paint is a shift.
  {%- endcomment %}
  <script>(function () { var q = new URLSearchParams(location.search).get('q'); if (q) document.getElementById('search-input').value = q; })();</script>
  <p id="search-status" class="search-status" role="status" aria-live="polite" lang="{{ site.ui_lang }}"></p>
  <noscript><p class="search-status">Search runs in the browser and needs JavaScript.</p></noscript>
  <div id="results-container"></div>
</div>

<script src="{{ '/js/search.js' | prepend: site.baseurl }}" defer></script>
