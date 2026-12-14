---
lang: en
layout: page
title: Paper Reviews
permalink: /paper-reviews/
description: >-
  Deep teardowns of key AI/ML papers — LLMs, multimodal, fine-tuning, RAG — down
  to their design decisions and trade-offs, grouped by topic.
main_nav: true
nav_title: Reviews
nav_order: 3
---

<p class="desc"><em>{{ page.description }}</em></p>

{%- comment -%} Grouped by topic; the other category pages list by date. {%- endcomment -%}
{% include category-posts.html category="Paper Reviews" by_topic=true empty="Reviews are on the way — check back soon." %}
