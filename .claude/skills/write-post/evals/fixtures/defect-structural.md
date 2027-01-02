---
layout: post
title: "구조 결함 탐지용 테스트 픽스처"
date: 2026-12-20 09:00:00
categories: ["Insights", "Agentic-AI"]
tags: ["Context-Engineering"]
cover: /assets/images/insights.jpg
---

## TL;DR

- 본문 외부 링크 누락, 끊긴 번호 목록, 중첩 괄호, 원시 커밋 해시를 검증하는 픽스처입니다.

## 의도적 구조 결함 구간

이 문장은 [공식 문서](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)와 [누락된 링크](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html)를 인용합니다. 구현은 commit a1b2c3d 기준으로 확인했으며 복잡한 설정(예: 캐시 만료(TTL 5분 기준))을 사용합니다.

1. 첫 번째 단계입니다.

```python
print("unindented block breaks ordered list")
```

2. 두 번째 단계가 들여쓰기 없는 코드 블록 뒤에 이어집니다.

## 참고문헌

- [공식 문서](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
- [본문에 없는 고아 링크](https://modelcontextprotocol.io/specification/2025-11-25)
