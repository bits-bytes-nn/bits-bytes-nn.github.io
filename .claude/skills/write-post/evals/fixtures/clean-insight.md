---
layout: post
title: "컨텍스트 캐싱의 동작 원리와 실무 설계 기준"
subtitle: "프롬프트 접두사 일치 조건과 비용 절감 한계"
date: 2026-12-20 09:00:00
categories: ["Insights", "Agentic-AI"]
tags: ["Prompt-Caching", "Context-Engineering"]
cover: /assets/images/insights.jpg
---

## TL;DR

- 프롬프트 캐싱은 입력 토큰의 앞부분이 바이트 단위로 일치할 때 중간 계산 상태를 재사용하는 기법입니다.
- 시스템 프롬프트와 도구 정의를 앞쪽에 고정하면 반복 호출의 지연과 비용을 줄일 수 있습니다.

## 접두사 일치가 깨지는 지점

캐시 적중 여부는 입력 앞부분의 불변 구간 길이에 달려 있습니다. [Anthropic Prompt Caching 문서](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)는 2026년 12월 기준으로 캐시 접두사 앞쪽에 가변 타임스탬프를 넣으면 뒤쪽 토큰까지 전부 재계산된다고 설명합니다.

1. 시스템 프롬프트와 고정 도구 스키마를 맨 앞에 배치합니다.

   ```json
   {"role": "system", "content": "static instructions"}
   ```

2. 사용자 질문과 검색 결과처럼 매번 바뀌는 입력은 가장 뒤에 둡니다.

## 참고문헌

- [Anthropic Prompt Caching 문서](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
