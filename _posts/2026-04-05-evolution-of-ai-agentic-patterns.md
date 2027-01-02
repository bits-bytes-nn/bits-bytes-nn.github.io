---
layout: post
title: "프롬프트에서 하네스까지 — AI 에이전틱 패턴 4년의 기록"
subtitle: "엔지니어링의 엄밀함은 사라지지 않는다 — 이동할 뿐이다. AI 에이전틱 패턴 4년의 기록"
description: >-
  엔지니어링의 엄밀함은 사라지지 않았습니다, 이동했을 뿐입니다. 프롬프트에서 컨텍스트로,
  컨텍스트에서 하네스로 패러다임이 세 번 바뀐 2022-2026년을 각 시대가 왜 실패했는지로 추적합니다.
date: 2026-04-05 12:00:00
modified: 2026-12-15
categories: ["Insights", "Agentic-AI"]
tags: ["Prompt-Engineering", "Context-Engineering", "Harness-Engineering", "Agentic-Patterns", "LLM-Architecture", "Vibe-Coding", "Agentic-AI"]
cover: /assets/images/insights.jpg
use_math: false
lang: ko
translation_id: evolution-of-ai-agentic-patterns
---

> "가장 핫한 새 프로그래밍 언어는 영어입니다." — Andrej Karpathy, 2023.
> 3년 뒤, 그 말은 절반만 맞았습니다.

## TL;DR

- 2022년부터 2026년 사이 AI 개발 패러다임은 Prompt Engineering에서 Context Engineering, 다시 Harness Engineering으로 세 번 바뀌었습니다.
- 전환을 이끈 직접적인 이유는 매번 이전 패러다임이 약속한 결과를 실무에서 지켜내지 못했기 때문입니다.
- 엔지니어링의 엄밀함은 사라지지 않았고 프롬프트에서 컨텍스트로, 다시 하네스로 자리를 옮겼습니다(Chad Fowler의 "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)").
- 2026년 실무에서 핵심 지표로 떠오른 것은 [KV-cache hit rate](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)(모델이 이전 계산을 재활용하는 비율)와 하네스 복잡도입니다.
- 이 글은 단순한 기술 서베이보다 부검 보고서에 가깝게, 각 시대가 어디서 실패했는지를 따라갑니다.

---

## 1. 왜 지금 이 연대기인가

2025년 6월 셋째 주, X(구 트위터)의 AI 타임라인에서 갑자기 "Context engineering"이라는 용어가 화두로 떠올랐습니다. 6월 19일 Shopify CEO Tobi Lütke가 [포스트를 올렸고](https://x.com/tobi/status/1935533422589399127), 일주일도 안 돼 Andrej Karpathy, Andrew Ng과 수백 명의 엔지니어가 호응했습니다. 며칠 만에 "prompt engineering"이라는 표현은 타임라인에서 빠르게 자취를 감췄습니다. 업계 전체가 하루아침에 "우리가 그동안 무엇에 매달려 있었지?"라고 되묻는 분위기였습니다.

이런 급선회는 처음이 아니었고 불과 4년 사이에 벌써 세 번째였습니다.

[Epsilla](https://www.epsilla.com/blogs/harness-engineering-evolution-prompt-context-autonomous-agents)의 비유가 이 4년을 잘 요약합니다. 2022년에는 완벽한 이메일 작성법을 연구했고, 2025년에는 받은편지함 관리법을 배웠으며, 2026년에는 이메일 시스템 자체를 설계하고 있습니다.

- **Prompt Engineering (2022-2024)**: "어떤 말을 해야 하는가?" 모델에 보내는 지시문의 품질이 성패를 결정한다고 믿었습니다.
- **Context Engineering (2025)**: "어떤 정보를 넣어야 하는가?" 프롬프트 문구보다 컨텍스트 윈도우에 무엇을 채울지가 더 중요하다는 사실을 깨달았습니다.
- **Harness Engineering (2026)**: "어떤 시스템을 만들어야 하는가?" 컨텍스트를 소비하고 제어하는 전체 시스템 설계가 본질이라는 점을 인정했습니다.

이 글이 주장하려는 바는 하나입니다. **엔지니어링의 엄밀함은 사라지지 않고 이동했습니다.** Ruby 커뮤니티의 원로이자 Honeycomb CTO인 Chad Fowler가 "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)"에서 지적했듯이 소프트웨어 역사에서 이런 전환은 반복돼 왔습니다. XP 운동이 설계 문서 대신 테스트 코드를 내세웠을 때나 동적 언어가 컴파일러의 타입 검사 없이 배포하겠다고 했을 때, 기존 진영은 매번 "엄밀함을 포기하는 일"이라고 비판했습니다. 하지만 매번 틀렸습니다. 엄밀함은 사라진 게 아니라 더 높은 추상화 수준으로 이동했습니다. 설계 문서에서 자동화된 테스트로, 컴파일러 검사에서 런타임 테스트 스위트로 옮겨 간 것입니다. 지금도 "AI에 코드를 맡기면 엔지니어링의 엄밀함이 사라진다"는 우려가 나오지만, 엄밀함은 코드 작성에서 컨텍스트 설계로, 다시 시스템 아키텍처로 자리를 옮기고 있습니다.

이 이동은 모두 이전 시대의 실패에서 시작됐습니다. 각 시대가 어디서 막혔는지 차례로 살펴보겠습니다.

<a href="/assets/images/three-era-timeline.png" class="glightbox" data-gallery="post-images" data-glightbox="title: AI 에이전틱 패턴의 진화 타임라인">
  <img src="/assets/images/three-era-timeline.png" alt="AI 에이전틱 패턴의 진화 타임라인 — Prompt → Context → Harness Engineering" />
</a>

---

## 2. 프롬프트 엔지니어링의 시대 (2022-2024)

### 2.1 서막: GitHub Copilot이 문을 열다

프롬프트 엔지니어링 시대의 문을 연 도구는 ChatGPT보다 5개월 먼저 나왔습니다.

2022년 6월 GitHub Copilot이 월 10달러 요금으로 정식 출시됐습니다. 최초의 상업용 AI 코딩 어시스턴트였습니다. OpenAI Codex(GPT-3 기반)를 엔진으로 삼아 에디터에서 코드를 작성할 때 다음 줄을 제안하는 "고스트 텍스트(ghost text)" 자동완성이 주 기능이었습니다.

초반 반응은 엇갈렸습니다. "복붙 도우미", "스택오버플로우 자동화"라는 냉소도 나왔지만 실제로 써 본 개발자들의 평가는 달랐습니다. GitHub 자체 조사에서 개발자의 88%가 생산성 향상을 체감했고 반복적인 코드 작성 시간이 절반으로 줄었습니다. 2024년 초 기준 사용자는 2,000만 명을 넘겼고 유료 구독자 470만 명, Fortune 100 기업의 90%가 도입하며 약 42%의 시장 점유율을 기록했습니다.

이후 3년간 Copilot이 거쳐 온 변화는 이 글에서 다룰 세 시대의 축소판입니다.

| 시기    | Copilot 버전         | 핵심 변화                                            | 대응하는 시대                                       |
| ------- | -------------------- | ---------------------------------------------------- | --------------------------------------------------- |
| 2022.06 | 초기 자동완성        | 현재 파일의 코드 기반으로 다음 줄 제안               | **프롬프트 시대**. 코드 자체가 프롬프트 역할        |
| 2023.11 | Copilot Chat (GPT-4) | 대화형 코드 질의, 설명, 리팩토링                     | **프롬프트에서 컨텍스트로** 전환 시작               |
| 2025.02 | Agent Mode           | 멀티파일 편집, 터미널 실행, 린트-수정 자동 루프      | **하네스 시대**. 에이전트가 도구를 루프 안에서 사용 |
| 2025.05 | Coding Agent         | Issue 할당 → 클라우드 환경 → 코드 → 테스트 → PR 생성 | **하네스 시대 심화**. 완전 자율 워크플로우          |

2022년 초기 Copilot은 순수한 프롬프트 엔지니어링의 산물이었습니다. 모델에 "현재 파일의 코드"라는 암묵적 프롬프트를 전달하고 다음 토큰을 예측하게 했습니다. 컨텍스트는 현재 파일 하나뿐이었고 하네스도 없었지만 2022년 기준으로는 그것만으로도 충분히 유용했습니다.

### 2.2 ChatGPT와 "영어가 곧 프로그래밍 언어다"

5개월 뒤인 2022년 11월 30일 ChatGPT가 공개됐습니다. 5일 만에 사용자 100만 명, 두 달 만에 1억 명을 넘겼습니다. 개발자들의 X 타임라인도 하룻밤 사이에 달라졌습니다. "이걸로 무엇을 만들 수 있는가"보다 "모델에 어떻게 말해야 원하는 답을 얻는가"가 주된 화두였습니다. 모든 문제가 지시문을 쓰는 문제로 보였습니다.

전 Tesla AI 디렉터이자 OpenAI 창립 멤버인 Andrej Karpathy는 이 전환을 "[Software 3.0](https://www.latent.space/p/s3)"이라고 불렀습니다. Software 1.0이 사람이 작성한 코드, 2.0이 신경망의 가중치라면 3.0은 자연어 지시문 자체가 프로그램이 되는 패러다임입니다. 프로그래밍을 배우는 데 10년 걸리던 일을 영어 한 문장으로 풀 수 있다는 기대는 매력적이었습니다. Copilot이 코드 작성을 돕는 도구였다면 ChatGPT는 코드를 이해하고 대화하는 상대에 가까웠습니다. 두 도구가 잇따라 나오면서 프롬프트 엔지니어링이라는 분야가 빠르게 커졌습니다.

### 2.3 학문적 토대: 추론을 프롬프트로 유도하다

Copilot과 ChatGPT가 실전에서 가능성을 보여 주는 사이, 학계에서는 "어떻게 질문해야 모델이 더 잘 추론하는가"라는 문제에 집중했고 중요한 기법들이 잇따라 나왔습니다.

**Chain-of-Thought (CoT) 프롬프팅**([Wei et al., 2022](https://arxiv.org/abs/2201.11903)). 2022년 1월 Google Brain 팀이 발표한 이 논문이 프롬프트 엔지니어링의 출발점 가운데 하나입니다. 아이디어는 단순합니다. 모델에 답만 바로 요구하지 않고 "단계별로 생각하라(Let's think step by step)"고 지시합니다. 수학 문제에 적용하면 차이가 분명합니다.

- **일반 프롬프트**: "카페에 손님 23명이 있습니다. 점심에 6명이 더 왔고, 오후에 5명이 갔습니다. 손님은 몇 명입니까?" → 모델: "25" (오답)
- **CoT 프롬프트**: 같은 문제 + "단계별로 생각해 봅시다" → 모델: "처음 23명. 6명이 옴 → 23 + 6 = 29명. 5명이 감 → 29 - 5 = **24명**" (정답)

GSM8K(초등학교 수학) 벤치마크에서 PaLM 540B의 정확도가 17.9%에서 58.1%로 올랐습니다. 중간 추론 과정을 쓰게 했을 뿐인데 산술·상식·상징 추론 성능이 크게 개선됐습니다. 프롬프트 한 줄의 효과가 수치로 입증된 사례였습니다.

![Chain-of-Thought 프롬프팅: 일반 프롬프트(좌)와 CoT 프롬프트(우)의 차이 — Wei et al., 2022](/assets/images/evolution-of-ai-agentic-patterns-arxiv-x1.png)

**ReAct: 추론과 행동의 결합**([Yao et al., 2022](https://arxiv.org/abs/2210.03629)). 같은 해 10월 프린스턴대와 Google 연구진은 한 걸음 더 나아갔습니다. CoT가 생각만 이어 가는 패턴이었다면 ReAct는 생각(Thought)과 행동(Action)을 번갈아 실행합니다. 모델이 스스로 위키피디아를 검색하고 결과를 관찰(Observation)한 뒤 다시 추론하는 루프입니다.

```
Thought: 이 질문에 답하려면 X에 대해 알아야 합니다.
Action: Search[X]
Observation: X는 ...입니다.
Thought: 이제 Y와 비교하면...
Action: Search[Y]
...
```

![ReAct 패턴: 추론만 하는 루프, 행동만 하는 루프(LM과 환경), 그리고 둘을 하나의 LM에서 잇는 ReAct](/assets/images/evolution-of-ai-agentic-patterns-react.png)

*Yao et al., 2022의 그림을 바탕으로 다시 그렸습니다.*

성과는 두 가지였습니다. 첫째, 외부 도구를 호출해 모르는 사실을 검색하므로 환각이 줄어듭니다. 둘째, 추론 과정이 기록에 남아 왜 그런 답이 나왔는지 추적할 수 있습니다. ALFWorld 벤치마크에서 34% 절대 향상, WebShop에서 10% 향상을 기록했습니다. **현대 AI 에이전트의 원형이 여기서 나왔습니다.** Claude Code, Cursor Agent, GitHub Copilot Coding Agent 모두 이 Thought-Action-Observation 루프의 변형입니다.

하지만 이 접근을 더 확장하려 하자 한계가 드러나기 시작했습니다.

**Tree-of-Thought**([Yao et al., 2023](https://arxiv.org/abs/2305.10601)). 2023년에는 추론의 깊이뿐 아니라 너비까지 넓히려는 시도가 나왔습니다.

![Tree-of-Thought: 일직선(CoT) 대비 트리 탐색 기반 추론](/assets/images/evolution-of-ai-agentic-patterns-tree-of-thoughts.png)

*그림: Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601)(2023), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

CoT가 일직선으로 추론한다면 Tree-of-Thought는 여러 추론 후보를 동시에 탐색하고 막다른 길에 닿으면 되돌아갑니다(백트래킹). 체스에서 여러 수를 미리 읽어 보는 원리와 같습니다. 아이디어는 흥미로웠지만 비용이 급증했습니다. 문제 하나를 푸는 데 수십 번의 API 호출이 필요합니다. 논문의 "Future Work"에서는 비용을 한 줄 주의사항으로 지나가지만 프로덕션 환경에서는 곧바로 예산 문제로 이어집니다.

**Self-Refine과 Reflexion**([Madaan et al., 2023](https://arxiv.org/abs/2303.17651), [Shinn et al., 2023](https://arxiv.org/abs/2303.11366)). 사람이 초안을 고치듯 모델이 자기 출력을 비평하고 수정하게 하는 기법도 제안됐습니다. Self-Refine은 생성→피드백→수정 루프를, Reflexion은 실패 경험을 자연어로 기록해 다음 시도에 활용하는 언어적 강화학습(verbal reinforcement learning)을 제안했습니다. 그러나 피드백의 품질이 모델 자신의 능력에 묶여 있다는 근본 한계가 있었습니다. 실력이 부족한 학생이 자기 답안지를 채점하는 상황과 같습니다. 이 문제는 3년 뒤인 2026년 Anthropic의 3-에이전트 아키텍처에서 다시 다뤄지며 "채점은 별도 주체가 맡아야 한다"는 결론으로 이어집니다.

### 2.4 Andrew Ng의 4대 에이전틱 디자인 패턴

2024년 3월 Stanford 교수이자 Coursera 공동 설립자, 전 Google Brain·Baidu AI 수장인 Andrew Ng이 Sequoia AI Ascent 무대에서 [4가지 에이전틱 디자인 패턴](https://www.deeplearning.ai/the-batch/how-agents-can-improve-llm-performance/)을 발표했습니다. 앞선 연구들을 실무 프레임워크로 정리한 분류였습니다.

![Andrew Ng의 4가지 에이전틱 디자인 패턴 — Sequoia AI Ascent, 2024.03](https://miro.medium.com/v2/resize:fit:720/format:webp/1*wjqLo8i3WSZqX5VX_uchQg.png)

**Reflection (반성).** 모델이 자기 출력을 검토하고 수정합니다. Self-Refine과 같은 원리이지만 Ng은 이를 가장 안정적이고 예측 가능한 패턴으로 꼽았습니다. 코드를 생성한 뒤 "이 코드에 버그가 있는지 검토하라"고 다시 요청하는 단순한 기법인데도 효과가 뚜렷합니다. 같은 모델에 "시니어 코드 리뷰어 관점에서 검토하라"처럼 다른 역할을 부여해 품질을 끌어올립니다.

**Tool Use (도구 사용).** ReAct의 실전 적용 형태입니다. 모델이 웹 검색, 코드 실행, 데이터베이스 쿼리, 계산기 같은 외부 도구를 호출합니다. 도구를 언제 쓸지를 모델이 스스로 판단해 "현재 환율이 필요하다 → 환율 API 호출 → 결과를 계산에 사용" 흐름을 실행합니다. 단순 챗봇과 에이전트를 구분하는 기준이기도 합니다.

**Planning (계획).** 복잡한 과제를 하위 단계로 나눕니다. "웹사이트를 만들어라"라는 요청을 "1) 요구사항 분석 2) 디자인 3) 프론트엔드 구현 4) 백엔드 구현 5) 테스트 6) 배포"로 분해합니다. 강력하지만 가장 불안정한 패턴이기도 합니다. Ng의 표현대로 "디테일에 악마가 있다(the devil is in the details)"는 말이 어울릴 만큼, 계획은 그럴듯하게 세워도 실제 실행 단계에서 무너지는 사례가 많았습니다.

**Multi-Agent Collaboration (다중 에이전트 협업).** 전문화된 에이전트들이 역할을 나눠 협업합니다. 코더 에이전트, 리뷰어 에이전트, 테스터 에이전트가 각자 영역을 맡아 결과를 주고받습니다. 2024년 시점에는 가장 초기 단계였지만 확장 여지가 가장 컸습니다.

Ng의 주된 관찰은 "GPT-3.5에 에이전틱 워크플로우를 씌우면 특정 벤치마크에서 GPT-4 제로샷보다 낫다"는 것이었습니다. 모델을 업그레이드하지 않고 감싸는 패턴만 바꿔도 성능이 뛰어오른다는 결과는 프롬프트 엔지니어링의 정점이자, 모델 바깥의 시스템이 중요하다는 첫 신호이기도 했습니다. 다만 2024년 초에는 이 시사점을 시스템 설계 전체로 확장하는 움직임이 아직 본격화되지 않았습니다.

이 패턴들은 같은 해 12월 Anthropic의 "[Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)"에서 한층 체계적으로 정리됩니다. Anthropic은 흐름이 미리 정해진 파이프라인인 **워크플로우**(예: 코드 생성 → 리뷰 → 테스트)와 LLM이 다음 행동을 스스로 정하는 **에이전트**를 구분했습니다. 둘 중 하나가 일방적으로 우월하지 않으며, 가능한 한 단순하게 시작하라는 것이 Anthropic의 권고였습니다. 워크플로우로 해결되는 일에 에이전트를 쓸 필요가 없고, 에이전트가 필요할 때도 무거운 프레임워크보다 기본 패턴의 조합으로 충분하다는 판단이었습니다.

### 2.5 한계: 프롬프트의 벽에 부딪히다

이 패턴들을 프로덕션에 적용하면 곧 한계가 드러납니다.

어느 팀이 코딩 에이전트의 프롬프트를 3주 동안 다듬었다고 가정해 봅시다. "기존 코딩 컨벤션을 따라라", "테스트를 작성하라", "사용하지 않는 import를 남기지 마라" 같은 지침을 계속 덧붙였고, 작은 과제에서는 잘 동작했습니다. 그런데 프로젝트가 커지자 에이전트가 이미 존재하는 유틸리티 함수를 무시하고 새로 구현하기 시작했습니다. 프롬프트에 "기존 코드를 재사용하라"고 아무리 강조해도 컨텍스트 윈도우에 그 유틸리티 파일이 들어 있지 않으면 에이전트는 함수의 존재 자체를 모릅니다. 프롬프트 문구가 부족해서가 아니라 에이전트가 참조할 정보가 빠졌기 때문입니다. 문제는 프롬프트 자체보다 프롬프트가 소비하는 컨텍스트에 있었습니다.

Vagrant와 Terraform의 창시자이자 HashiCorp 공동 설립자인 Mitchell Hashimoto는 이런 관행을 "[Blind Prompting](https://mitchellh.com/writing/prompt-engineering-vs-blind-prompting)"이라 불렀습니다. 엄격한 측정이나 테스트 없이 시행착오에만 기대어 프롬프트를 고치는 방식입니다. 프롬프트를 조금 바꾸고 출력을 눈으로 훑어본 뒤 "이번에는 괜찮아 보인다"고 넘기는 작업은 소프트웨어 엔지니어링보다 연금술에 가까웠습니다.

근본 원인은 구조적입니다. LLM은 비결정론적(non-deterministic)이어서 같은 입력에도 매번 다른 출력이 나올 수 있습니다. "Please" 한 단어를 붙였더니 성능이 올랐다는 보고가 있는가 하면, 줄바꿈 하나에 결과가 크게 달라지기도 합니다. [CodeRabbit의 2025년 분석](https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report)에 따르면 AI가 공동 작성한 코드에서 주요 이슈는 1.7배, 성능 비효율은 8배 더 많이 발생했습니다.

엄밀함을 두어야 할 자리는 프롬프트 문장 자체가 아니라 프롬프트가 소비하는 컨텍스트 전체였습니다. 하지만 업계가 그 결론에 닿기 전, 한 차례 더 시행착오를 겪게 됩니다.

---

## 3. AI 코딩 도구의 폭발과 바이브 코딩의 숙취 (2024-2025 초)

### 3.1 Cursor: "컨텍스트를 이해하는" 에디터의 등장

Copilot이 현재 파일만 보는 자동완성이었다면 2023년 3월에 등장한 **Cursor**는 접근 자체를 바꿨습니다. MIT 출신 창업자 네 명(Michael Truell, Sualeh Asif, Arvid Lunnemark, Aman Sanger)이 만든 이 VS Code 포크(기존 프로젝트의 코드를 복사해 독립적으로 발전시킨 에디터)는 AI가 코드를 이해하는 범위를 근본적으로 넓혔습니다.

![Cursor의 AI 코드 에디터 아키텍처](https://substackcdn.com/image/fetch/w_1456,c_limit,f_webp,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F0a8360f2-297e-4cb0-a502-f35532070821_918x1040.png)

가장 큰 차이는 컨텍스트 범위입니다.

| 차원              | GitHub Copilot (초기) | Cursor                                          |
| ----------------- | --------------------- | ----------------------------------------------- |
| **컨텍스트 범위** | 현재 파일             | 전체 코드베이스                                 |
| **인덱싱**        | 없음                  | RAG + AST 기반 시맨틱 검색                      |
| **참조 시스템**   | 없음                  | `@file`, `@codebase`, `@Docs`, `@PR`, `@commit` |
| **편집 단위**     | 단일 줄/블록          | 멀티파일 동시 편집 (Composer)                   |
| **에이전트 모드** | 없음 (2025년 추가)    | Agent Mode (터미널, 파일 시스템 접근)           |
| **모델 선택**     | GPT 계열              | GPT-4o, Claude 3.5 Sonnet, Gemini 등 선택 가능  |

Cursor가 코드베이스를 색인하는 [구조](https://blog.sshh.io/p/how-cursor-ai-ide-works)는 실용적입니다. 프로젝트의 모든 파일을 재귀적으로 스캔하고 **AST**(Abstract Syntax Tree, 코드의 구조를 트리 형태로 표현한 자료구조)를 파싱해 함수, 클래스, 변수 등 주요 심볼을 추출합니다. 이 심볼들을 벡터 임베딩으로 변환해 시맨틱 검색(의미 기반 검색)이 가능하게 만들며, 파일 이름은 난독화하고 코드 청크는 암호화해 보안을 유지합니다.

초기 Cursor는 채팅 기반 코드 편집이 중심이었지만 2024년 하반기에 **Composer 모드**가 추가되면서 작업 단위가 크게 달라졌습니다. `CMD+SHIFT+I`로 열리는 세 패널(진행 상황/파일/채팅)에서 자연어로 "사용자 인증 시스템을 추가해줘"라고 지시하면 여러 파일을 동시에 생성하고 수정합니다. 단일 파일 편집을 넘어 프로젝트 단위의 변경이 가능해졌습니다. 2025년에 출시된 Cursor 2.0에서는 여기에 **혼합 전문가 모델**(mixture-of-experts, 모델 안에 전문화된 하위 네트워크를 여러 개 두고 입력에 따라 필요한 일부만 활성화하는 구조)과 강화학습이 더해졌고 최대 8개의 에이전트를 Git worktree 격리 환경에서 동시에 실행할 수 있게 됐습니다. 대부분의 작업은 초당 약 250토큰 속도로 30초 안에 완료됩니다.

성장 속도도 기존 SaaS 기업 기록을 갈아치웠습니다. 2025년 기준 [12억 달러 ARR](https://fortune.com/2026/03/21/cursor-ceo-michael-truell-ai-coding-claude-anthropic-venture-capital/)과 [293억 달러 기업가치](https://cursor.com/blog/series-d)를 기록했고 Shopify, Vercel, Linear 같은 주요 기술 기업이 도입했습니다.

### 3.2 AI 코딩 도구의 캄브리아 대폭발

Cursor의 성공 이후 AI 코딩 도구가 짧은 기간에 쏟아져 나왔습니다.

**Devin (Cognition Labs, 2024.03).** "최초의 AI 소프트웨어 엔지니어"를 내세우며 앱을 처음부터 끝까지 개발하고 배포한다고 홍보했습니다. 홍보 영상에서는 Upwork 프리랜서 작업을 처리하는 모습을 보여 줬지만 YouTuber Carl Brown이 분석한 결과 주요 부분이 과장된 것으로 드러났습니다. Answer.AI 연구진의 독립 테스트에서도 20개 과제 중 3개만 성공했습니다. 그럼에도 Cognition은 2025년 7월 Windsurf를 2.5억 달러에 인수하고 9월에는 102억 달러 기업가치를 인정받았습니다. 과대광고와 실제 성능 사이의 큰 괴리가 이 시기의 특징이었습니다.

**Windsurf (구 Codeium).** AI 자동완성 확장 프로그램으로 출발해 2024년 말 풀 AI IDE로 방향을 바꿨습니다. "Cascade"라는 에이전틱 어시스턴트를 앞세워 8,200만 달러 ARR을 달성했으나, CEO가 24억 달러 규모의 라이선싱 계약과 함께 Google로 합류한 뒤 Cognition에 인수됐습니다.

**그 외 도구들.** 프라이버시를 강조한 오픈소스 Cursor 대안인 Void Editor, 2.5억 달러 투자를 유치한 엔터프라이즈 특화 도구 Augment Code, 코드 검색 기반의 Sourcegraph Cody, 터미널 기반 오픈소스 페어 프로그래머 Aider, VS Code 자율 코딩 확장인 Cline 등이 잇따라 등장했습니다.

2024년에서 2025년 사이 스타 1,000개 이상을 받은 AI 에이전트 프레임워크 GitHub 저장소는 14개에서 89개로 535% 늘었습니다. [GitHub의 2024 설문](https://github.blog/news-insights/octoverse/octoverse-2024/)에서는 개발자의 92%가 AI 코딩 도구를 쓰고 있다고 답했습니다.

### 3.3 바이브 코딩: 프롬프트 엔지니어링의 논리적 극한

도구들이 빠르게 확산되던 2025년 2월, Karpathy가 [X에 글을 올렸습니다](https://x.com/karpathy/status/1886192184808149383).

> "Cursor가 제안한 모든 변경사항을 그냥 전부 수락했습니다... diff도 거의 안 봅니다. 코드가 제가 완전히 읽을 수 있는 수준을 넘어서 자라났습니다."

여기에 "[Vibe coding](https://x.com/karpathy/status/1886192184808149383)"이라는 이름이 붙었습니다. 코드를 직접 읽지 않고 에러 메시지만 복사해 붙여 넣으며 동작할 때까지 반복하는 개발 방식입니다. 영어로 지시하면 코드가 나오니 코드를 이해할 필요가 없다는 프롬프트 엔지니어링의 극단적 귀결이었습니다.

Karpathy 본인은 이를 "주말 프로젝트에서나" 쓸 만한 방식으로 소개했지만 업계는 그 단서를 건너뛰었습니다. Y Combinator Winter 2025 배치 기업의 25%가 코드베이스의 95%를 AI로 생성했다고 밝혔고, [Collins 사전](https://blog.collinsdictionary.com/language-lovers/collins-word-of-the-year-2025-ai-meets-authenticity-as-society-shifts/)은 이를 2025 올해의 단어로 선정했습니다.

그러나 후유증은 예상보다 빨리 찾아왔습니다.

2025년 9월 [Fast Company](https://www.fastcompany.com/91398622/the-vibe-coding-hangover-is-upon-us)가 "The Vibe Coding Hangover"를 보도했습니다. 3개월 전 AI로 빠르게 만든 MVP로 투자를 받고 고객이 들어오기 시작하자 버그 리포트가 쌓였지만, 정작 코드를 수정하려고 열어 보니 작성한 사람조차 코드를 읽은 적이 없어 아무도 이해하지 못하는 상황이 벌어진 겁니다. [CodeRabbit 데이터](https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report)에서 AI 생성 코드의 주요 이슈는 1.7배 많았고, [Veracode의 2025 보고서](https://www.veracode.com/state-of-software-security-report)에서는 보안 취약점 비율이 45%에 달했습니다. 데모에서는 잘 돌아가던 앱이 프로덕션에서 무너지기 시작했습니다.

Django 웹 프레임워크 공동 창시자이자 AI 도구 블로거인 Simon Willison은 [이 경계를 분명히 구분했습니다](https://simonwillison.net/2025/May/1/not-vibe-coding/).

> "LLM이 모든 코드를 작성했더라도, 당신이 리뷰하고 테스트했다면 그건 vibe coding이 아닙니다."

문제의 본질은 코드를 누가 썼느냐가 아니라 엄밀함이 어디에 남아 있느냐였습니다.

앞에서 소개한 Chad Fowler의 "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)"가 이 상황을 잘 설명합니다. 엄밀함은 사라지지 않고 이동한다는 전제 아래 Fowler는 세 가지 원칙을 제시합니다.

- **반드시 지켜야 하는 규칙은 코드로 강제합니다.** "이 함수는 양수만 받는다"는 내용을 주석으로만 남기는 것은 엄밀함이 아니며, 타입 시스템이나 assertion으로 기계가 검증하게 만들어야 합니다.
- **실패는 즉각적이고 명확하게 드러나야 합니다.** 조용히 넘어가는 에러는 나중에 더 큰 장애로 돌아오므로 잘못된 순간 바로 실패를 노출해야 합니다.
- **엔지니어의 업무가 달라집니다.** 코드를 직접 타이핑하는 일에서 의도를 명세하고 결과를 검증하는 일로 중심이 옮겨 갑니다.

Vibe coding은 이 세 원칙을 모두 비껴갔습니다. 규칙은 코드 대신 머릿속에만 있었고 실패는 조용히 묻혔으며 엔지니어는 검증을 생략했습니다. 프롬프트 엔지니어링이 극단까지 밀려나면서 엄밀함이 설 자리를 잃어버린 상태였습니다. 그렇다면 엄밀함은 어디로 옮겨 가야 했을까요?

---

## 4. 컨텍스트 엔지니어링의 시대 (2025 중반~)

### 4.1 기원: 2025년 6월의 일주일

2025년 6월로 돌아가 보겠습니다. 6월 19일 Shopify CEO Tobi Lütke가 [X에 글을 올렸습니다](https://x.com/tobi/status/1935533422589399127).

> "'프롬프트 엔지니어링'보다 '컨텍스트 엔지니어링'이라는 용어가 훨씬 마음에 듭니다. 핵심 역량을 더 잘 설명하거든요. LLM이 과제를 그럴듯하게 풀 수 있도록 모든 컨텍스트를 제공하는 기술."

이 짧은 글 하나가 업계의 어휘를 바꿨습니다. 일주일 뒤 Karpathy도 [동의하는 글을 남겼습니다](https://x.com/karpathy/status/1937902205765607626).

> "컨텍스트 엔지니어링은 다음 단계에 딱 필요한 정보로 컨텍스트 윈도우를 채우는 섬세한 기술이자 과학입니다."

Karpathy는 여기서 컨텍스트 엔지니어링조차 새로운 소프트웨어의 "두꺼운 계층(thick layer)" 중 작은 일부일 뿐이라고 덧붙였습니다. 이 "두꺼운 계층"이라는 표현은 8개월 뒤 하네스 엔지니어링이라는 이름으로 구체화됩니다.

단순한 유행어 교체가 아니라 문제 정의 자체가 "어떤 말을 해야 하는가"에서 "어떤 정보를 넣어야 하는가"로 옮겨 갔습니다.

### 4.2 LLM-as-OS: Karpathy의 운영체제 비유

이 전환을 가장 분명하게 설명하는 틀이 Karpathy의 [LLM-as-OS 비유](https://x.com/karpathy/status/1707437820045062561)입니다. LLM을 현대 컴퓨팅의 커널에 대응시켜 보는 관점입니다.

| 기존 OS 구성요소  | 역할               | LLM OS 대응                  | 비고                    |
| ----------------- | ------------------ | ---------------------------- | ----------------------- |
| **커널**          | 시스템 리소스 관리 | LLM 추론 엔진                | 문제 해결의 중추        |
| **RAM**           | 작업 기억 장치     | 컨텍스트 윈도우              | 토큰 단위로 관리        |
| **파일 시스템**   | 영구 저장소        | RAG / 벡터 DB                | 필요한 정보만 검색·주입 |
| **시스템 호출**   | 하드웨어 제어      | Tool Call / API              | 외부 세계와의 상호작용  |
| **프로세스 관리** | 멀티태스킹         | 멀티 에이전트 오케스트레이션 | 에이전트 간 협업·격리   |

이 비유는 프롬프트의 위치를 분명히 보여 줍니다. 프롬프트는 OS에 입력하는 명령어 한 줄이고, 실제 성능을 좌우하는 것은 RAM(컨텍스트 윈도우)에 어떤 정보를 올려두는가입니다. `ls` 명령어를 아무리 정확히 입력해도 필요한 파일이 마운트되지 않은 디스크에 있으면 소용없습니다.

Anthropic은 2025년 9월 "[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)"에서 이를 "프롬프트 엔지니어링의 자연스러운 진화"로 정리했습니다. 컨텍스트 윈도우를 채우는 다섯 가지 요소(시스템 프롬프트, 사용자 입력, 대화 히스토리, 도구 결과, 검색된 지식)의 배합을 최적화하는 기술이라는 정의입니다. 엄밀함의 중심이 프롬프트에서 컨텍스트로 이동한 지점이었습니다.

### 4.3 핵심 원칙: 엄밀함이 도착한 곳

컨텍스트 엔지니어링은 정보를 무작정 많이 넣는 작업이 아닙니다. 그랬다면 "context stuffing"으로 불렸을 테고, 실제로 초기에는 많은 팀이 그 실수를 저질렀습니다. RAG 파이프라인에서 검색된 문서 10개를 통째로 컨텍스트에 밀어 넣고, 토큰이 부족하면 윈도우 크기를 늘리다 그래도 안 되면 모델을 탓하는 식이었습니다.

[Google ADK](https://developers.googleblog.com/architecting-efficient-context-aware-multi-agent-framework-for-production/)의 설계 철학은 이 접근의 문제점을 분명히 드러냅니다. 컨텍스트는 원시 데이터 덤프가 아니라 "풍부한 상태 시스템 위의 컴파일된 뷰(compiled view over a richer stateful system)"여야 합니다. 데이터베이스 전체를 RAM에 올리면 OS가 느려지는 것과 같습니다.

#### Anthropic의 4대 전략: Write / Select / Compress / Isolate

![Anthropic의 컨텍스트 엔지니어링 프레임워크 — Write, Select, Compress, Isolate](https://www.anthropic.com/_next/image?url=https%3A%2F%2Fwww-cdn.anthropic.com%2Fimages%2F4zrzovbb%2Fwebsite%2Ffaa261102e46c7f090a2402a49000ffae18c5dd6-2292x1290.png&w=3840&q=75)

[Anthropic의 가이드](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)는 컨텍스트 큐레이션을 네 가지 전략으로 나눕니다. 고객 지원 에이전트를 예로 들어 각 전략이 어떻게 쓰이는지 보겠습니다.

- **Write (작성)**: 시스템 프롬프트를 "고객 지원 에이전트입니다. 환불 정책은 30일입니다. 기술 문제는 티켓을 생성하세요"처럼 명확하고 구조화된 형태로 작성합니다. 말할 내용만큼이나 정보를 어떻게 구조화할지가 중요합니다.
- **Select (선택)**: 고객이 "주문 취소"를 요청하면 전체 FAQ 대신 취소·환불 문서만 골라 컨텍스트에 넣습니다. 컨텍스트가 길어질수록 중간에 배치된 정보의 정확도가 급격히 떨어지는 "[Lost-in-the-Middle](https://arxiv.org/abs/2307.03172)" 현상을 피하려면 양보다 **신호 대 잡음비(Signal-to-Noise Ratio)**를 높여야 합니다.
- **Compress (압축)**: 고객과 20턴 대화를 나눴다면 초반 15턴을 "고객이 제품 X의 환불을 요청, 영수증 확인 완료, 배송비 문의 중"으로 요약합니다. Anthropic에 따르면 잘 설계된 압축은 정보 보존율 80% 이상을 유지하면서 토큰 사용량을 크게 줄입니다.
- **Isolate (격리)**: 고객이 기술 문제를 보고하면 진단 서브에이전트에 별도로 위임해 메인 대화 컨텍스트에 로그 분석 데이터가 넘치지 않도록 분리합니다.

#### Google ADK의 컨텍스트 스택 아키텍처

[Google ADK](https://developers.googleblog.com/architecting-efficient-context-aware-multi-agent-framework-for-production/)는 이 원칙을 세 가지 설계 규칙으로 구체화했습니다.

1. **저장과 표현의 분리.** 데이터베이스의 원본 테이블과 뷰(view)를 나누는 구조와 같습니다. 전체 대화 히스토리, 사용자 정보, 과거 도구 결과는 세션(Session)에 원본 그대로 보관하고, 매 턴마다 모델 API에 보내는 토큰은 그 시점에 필요한 정보만 골라 조립한 "작업 컨텍스트(Working Context)"로 구성합니다. 원본을 건드리지 않고 매번 최적화된 뷰를 새로 생성합니다.
2. **명시적 변환 파이프라인.** 뷰를 만들 때 문자열을 즉흥적으로 이어 붙이지 않습니다. "시스템 프롬프트 삽입 → 관련 히스토리 선별 → 도구 결과 요약 → 토큰 예산 확인"처럼 이름이 붙은 단계를 정해진 순서로 실행하는 재현 가능한 파이프라인으로 컨텍스트를 조립합니다.
3. **기본 스코핑.** 서브에이전트에 작업을 위임할 때 전체 대화를 통째로 넘기지 않고, 해당 파일과 직접 관련된 컨텍스트만 전달합니다. 최소 권한 원칙(least privilege)을 컨텍스트에 적용한 설계입니다.

이 원칙에 따라 Google ADK는 컨텍스트 윈도우를 두 영역으로 나눕니다.

- **안정 접두어 (Stable Prefix)**: 시스템 프롬프트, 에이전트 정체성, 도구 정의, 장기 요약처럼 자주 변하지 않는 내용을 앞쪽에 배치합니다.
- **동적 접미어 (Variable Suffix)**: 최신 사용자 입력, 새로운 도구 출력처럼 매 턴 바뀌는 내용을 뒤쪽에 배치합니다.

이 배치가 중요한 이유는 **KV-cache** 때문입니다.

#### KV-cache: 프로덕션의 핵심 메트릭

[Manus 팀](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)은 에이전트 프레임워크를 네 번이나 갈아엎었습니다. 첫 번째 버전은 프롬프트 최적화에 집중했고, 두 번째는 에이전트 아키텍처를 바꿨으며, 세 번째는 도구 체계를 재설계했습니다. 네 번째에 이르러서야 진짜 병목이 컨텍스트 관리에 있다는 결론에 도달했습니다.

이 팀이 프로덕션 에이전트의 "가장 중요한 단일 메트릭"으로 꼽은 지표는 **KV-cache hit rate**입니다.

LLM API에 프롬프트를 보내면 모델은 각 토큰의 어텐션 키(Key)와 값(Value)을 계산합니다. 이 연산은 비용이 크지만, 이전 요청의 프롬프트 접두어(prefix)가 현재 요청과 일치하면 그 구간은 다시 계산하지 않고 캐시된 결과를 재사용할 수 있습니다. Claude Sonnet 기준 캐시 히트 시 비용이 10분의 1로 줄어듭니다. 에이전트가 30턴을 도는 동안 매번 시스템 프롬프트를 새로 계산하는 것과 캐시를 활용하는 것의 비용 차이는 매우 큽니다.

<a href="/assets/images/kv-cache-mechanism.png" class="glightbox" data-gallery="post-images" data-glightbox="title: KV-cache 작동 원리 — 안정 접두어가 비용을 결정한다">
  <img src="/assets/images/kv-cache-mechanism.png" alt="KV-cache 작동 원리 — 안정 접두어가 비용을 결정한다" />
</a>

문제는 컨텍스트 접두어의 토큰 하나만 바뀌어도 그 뒤의 캐시가 전부 무효화된다는 점입니다. Google ADK가 "안정 접두어"를 앞쪽에 고정하라고 권고한 이유도 여기 있습니다. 프로덕션에서는 프롬프트 문구를 계속 손질하는 것보다 접두어를 안정적으로 유지하는 일이 더 중요합니다. 2년 동안 프롬프트를 다듬어 왔는데, 정작 프로덕션 운영에서는 프롬프트를 건드리지 않는 편이 비용과 지연 면에서 유리했습니다.

Manus 팀은 이 경험에서 다섯 가지 실전 원칙을 정리했습니다.

1. **KV-cache 최적화와 접두어 안정성 최우선.** 시스템 프롬프트와 도구 정의는 가능한 한 고정합니다.
2. **실행 중 도구 목록 변경 금지.** 도구를 동적으로 추가하거나 제거하면 접두어에 포함된 도구 정의가 바뀌어 캐시가 깨집니다. 대신 사용 가능한 도구를 상태에 따라 활성·비활성으로 전환합니다.
3. **통제된 다양성.** 같은 입력에 같은 행동만 반복해 루프에 빠지는 일을 막으려면, 접두어 안정성을 해치지 않는 범위에서 응답 포맷이나 표현을 조금씩 변주해(예: JSON 키 순서 변경, 표현 바꾸기) 모델이 다른 시도를 하도록 유도합니다.
4. **프로덕션 우선 반복.** 모델을 파인튜닝(fine-tuning)하는 것보다 컨텍스트 엔지니어링으로 개선하는 편이 반복 속도가 훨씬 빠르며 몇 시간 안에 배포할 수 있습니다.
5. **모델 교체에 독립적인 하네스 유지.** 컨텍스트 관리 시스템을 특정 모델에 종속시키지 않고, Claude에서 GPT로, GPT에서 Gemini로 모델을 바꿔도 하네스가 그대로 동작하도록 설계합니다.

[HumanLayer의 12-Factor Agents](https://github.com/humanlayer/12-factor-agents) 역시 Heroku의 [12-Factor Apps](https://12factor.net/)(클라우드 네이티브 앱 설계 원칙)를 본떠 프로덕션 에이전트 원칙을 정리했습니다. 컨텍스트 엔지니어링과 직결되는 세 가지 원칙은 이렇습니다.

- **컨텍스트 윈도우의 실질적 한계를 인정합니다.** "40% 이상 차면 dumb zone"이라는 경험칙처럼 컨텍스트가 40%를 넘어가면 모델의 지시 따르기(instruction following) 능력이 눈에 띄게 떨어집니다. 정보를 많이 채울수록 좋다는 직관과 반대입니다.
- **자연어 대신 구조화된 출력을 사용합니다.** 에이전트 간 통신이나 도구 결과에 JSON 같은 구조화된 형식을 쓰면 파싱 오류를 크게 줄일 수 있습니다.
- **Human-in-the-loop를 설계 단계부터 넣습니다.** 나중에 사람 승인 기능을 덧붙이는 대신, 처음부터 사람이 개입할 지점을 아키텍처에 포함해야 합니다.

### 4.4 에이전틱 인프라

#### MCP: 도구 연결의 표준이 되다

컨텍스트 엔지니어링의 가장 기본이 되는 인프라는 Anthropic이 2024년 11월 발표한 개방형 프로토콜 **[MCP(Model Context Protocol)](https://modelcontextprotocol.io/)**입니다. LLM이 외부 도구 및 데이터 소스와 통신하는 방식을 표준화합니다.

![MCP(Model Context Protocol) 아키텍처](https://mintcdn.com/mcp/bEUxYpZqie0DsluH/images/mcp-simple-diagram.png?w=1100&fit=max&auto=format&n=bEUxYpZqie0DsluH&q=85&s=341b88d6308188ab06bf05748c80a494)

MCP 이전에는 Slack API, GitHub API, 데이터베이스, 파일 시스템 등 에이전트가 연동할 도구마다 별도의 통합 코드를 작성해야 했습니다. USB 이전에 프린터, 키보드, 마우스가 제각각 다른 포트를 쓰던 상황과 비슷합니다. MCP는 AI 에이전트 생태계의 USB 표준에 해당합니다. 도구 쪽에서 MCP 서버를 한 번 만들어 두면 MCP를 지원하는 모든 AI 클라이언트(Claude, ChatGPT, Cursor, VS Code 등)가 같은 방식으로 연결할 수 있습니다.

확산 속도는 빨랐습니다. 2025년 3월 OpenAI가 Agents SDK와 ChatGPT에 MCP를 도입했고 4월에는 Google DeepMind가 Gemini 지원을 발표했습니다. 12월에는 Anthropic이 MCP를 Linux Foundation 산하 [Agentic AI Foundation](https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation)에 기부하면서 Anthropic·OpenAI·Google·Microsoft가 공동 거버넌스에 참여했습니다. 1년 만에 월간 SDK 다운로드 9,700만 건 이상, 커뮤니티 서버 10,000개 이상이 운영되는 산업 표준으로 자리 잡았습니다.

MCP가 컨텍스트 엔지니어링에서 중요한 이유는 도구 결과가 컨텍스트 윈도우의 주요 구성 요소이기 때문입니다. 도구 연결이 표준화되면 결과 형식도 예측 가능해지고 컨텍스트 구성이 안정됩니다. Google 역시 2025년 4월 [A2A(Agent-to-Agent Protocol)](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/)를 발표해 에이전트 간 통신 표준화를 추진하고 있습니다. MCP가 "에이전트 ↔ 도구"의 세로축이라면 A2A는 "에이전트 ↔ 에이전트"의 가로축입니다.

#### 에이전트의 분해와 협업: 스킬, 서브에이전트, 스웜

에이전트가 복잡해지면서 단일 대형 에이전트 대신 작고 전문화된 단위를 조합하는 패턴이 자리 잡았습니다.

**스킬(Skills)**은 에이전트가 실행할 수 있는 재사용 가능한 능력 단위입니다. 도구(tool)가 "검색 API 호출" 같은 단일 기능이라면 스킬은 "관련 문서를 검색해 요약한 뒤 사용자에게 제시한다"는 일련의 작업 흐름을 묶은 모듈입니다. 여기서 중요한 설계가 **지연 로딩(lazy loading)**입니다. 에이전트가 수십 개의 스킬을 보유하더라도 모든 상세 정의를 컨텍스트에 미리 올려두면 토큰 낭비가 큽니다. 대신 스킬 목록(이름과 한 줄 설명)만 안정 접두어에 두고 에이전트가 특정 스킬을 호출할 때만 상세 정의를 동적 접미어 쪽에 불러옵니다. 접두어(스킬 목록)가 고정되므로 KV-cache가 유지되고, 상세 정의는 도구 결과처럼 뒤쪽에 유연하게 붙습니다. Google ADK의 Stable Prefix / Variable Suffix 패턴이 그대로 적용되는 구조입니다.

**서브에이전트(Sub-agent)**는 메인 에이전트가 특정 작업을 위임하는 하위 에이전트로, 앞서 다룬 "Isolate(격리)" 전략의 구현체입니다. 코딩 에이전트가 디버깅 요청을 받으면 디버깅 전문 서브에이전트에 해당 파일과 에러 로그만 넘겨 메인 에이전트의 컨텍스트 윈도우를 깨끗하게 유지합니다.

**스웜(Swarm)**은 OpenAI가 2024년 10월 공개한 [실험적 프레임워크](https://github.com/openai/swarm)에서 제안한 오케스트레이션 패턴입니다. 루틴(routine)과 핸드오프(handoff)를 중심으로 중앙 오케스트레이터 없이 에이전트들이 자율적으로 작업을 넘깁니다. 예를 들어 일반 상담 에이전트가 대화를 시작해 환불 문의는 환불 전문 에이전트에, 기술 문제는 기술 지원 에이전트에 차례로 핸드오프합니다. 이 패턴은 이후 OpenAI Agents SDK로 발전해 프로덕션에서 쓸 수 있는 형태가 됐습니다.

#### Context Hub: 에이전트의 기억상실증을 치료하다

코딩 에이전트에 "Stripe API로 결제를 구현해줘"라고 요청하면 에이전트는 훈련 시점에 학습한 Stripe API를 사용합니다. 그 API가 6개월 전 버전이라 엔드포인트가 바뀌었거나 새 필수 파라미터가 추가됐다면 코드는 컴파일되더라도 실행 시 404 오류를 냅니다. Karpathy는 이를 "전향성 기억상실증(anterograde amnesia)"에 비유했습니다. LLM은 훈련 이후의 새 정보를 축적하지 못하고 매 대화마다 훈련 시점의 지식에만 의존해 동작하기 때문입니다.

Andrew Ng의 [Context Hub](https://github.com/andrewyng/context-hub)는 이 문제를 직접 다룹니다. 에이전트가 코드를 생성하기 전에 `chub get stripe --lang python` 같은 CLI 명령으로 최신 API 문서를 실시간 조회해 컨텍스트에 주입합니다. 설계 원칙은 세 가지입니다.

- **큐레이션된 문서.** 웹 검색 결과를 그대로 넣지 않고 API별로 사람이 검증한 문서를 제공해 노이즈를 줄입니다. 68개 API 문서로 시작해 커뮤니티가 계속 확장하고 있습니다.
- **스택 특화.** `--lang py`나 `--lang js` 플래그로 에이전트가 쓰는 언어에 맞는 문서만 가져와 토큰 낭비를 줄입니다.
- **어노테이션 지속성.** 에이전트가 문서에 남긴 메모(annotation)가 세션 간에 유지됩니다. "이 엔드포인트는 rate limit이 빡빡하니 배치로 처리하라"는 교훈이 다음 세션에도 남습니다.

RAG(검색 증강 생성)의 실무적 진화 형태입니다. 기존 RAG가 관련 문서를 검색해 넣는 데 초점을 맞췄다면 Context Hub는 검증된 최신 문서를 체계적으로 관리하고 주입합니다.

#### 메모리: 세션을 넘어서

컨텍스트 윈도우는 작업 기억(working memory)에 해당하므로 에이전트가 세션 간에 기억을 유지하려면 별도의 메모리 시스템이 필요합니다. 매 대화마다 단기 기억으로만 동작하는 한계("Agent Drift")를 외부 메모리로 보완합니다.

대표적인 구현은 파일 기반 메모리(CLAUDE.md, 프로젝트 노트), 벡터 DB(시맨틱 유사도 기반 검색), 구조화된 메모리(세션 간 전달되는 JSON 상태)입니다. Claude와 ChatGPT 모두 대화 간 기억 기능을 도입했습니다. Anthropic은 오래된 대화를 단계적으로 요약해 새 컨텍스트에 주입하는 "컨텍스트 컴팩션(compaction)" 전략을 택했습니다. 실전에서는 오래된 메시지를 통째로 제거하는 가장 저렴한 단계부터 개별 도구 결과의 선택적 압축, 전체 요약까지 비용과 정보 손실의 균형을 맞추는 다단계 압축 파이프라인으로 구현합니다.

### 4.5 그래도 부족했다 — 컨텍스트의 벽

컨텍스트 엔지니어링은 분명한 진전이었지만 프로덕션에서 에이전트를 운영해 본 팀들은 곧 세 가지 벽에 부딪혔습니다.

**첫째, 단일 턴의 한계입니다.** 컨텍스트 엔지니어링 기법 대부분은 "이번 API 호출에 무엇을 넣을 것인가"에 집중합니다. 하지만 에이전트는 한 턴으로 끝나지 않고 수십 번 연쇄적으로 결정하고 도구를 실행하며 결과를 해석합니다. 15번째 턴에서 3번째 턴의 도구 결과가 필요한데 이미 압축돼 사라졌다거나, 컨텍스트를 잘 구성해도 이를 소비하는 실행 루프 자체가 잘못 설계됐다면 원인은 컨텍스트보다 시스템 설계에 있습니다.

**둘째, 에러 복구의 부재입니다.** 도구 호출이 실패하거나 모델이 환각을 일으키고 비용이 폭주할 때 실행 중 예외를 처리할 장치가 따로 필요합니다. 프로덕션 에이전트에는 비용 인식 에러 복구(무료 옵션 먼저 시도하고 저비용, 고비용 순으로 전환), 수확 체감 감지(같은 실수를 반복하면 루프 중단), 서킷 브레이커(연속 실패가 감지되면 자동 차단) 같은 메커니즘이 필요하며, 이는 컨텍스트 엔지니어링의 범위를 넘어섭니다.

**셋째, 보안입니다.** 에이전트가 외부 입력을 처리하면서 민감한 데이터에 접근하고 상태까지 변경할 수 있으면 프롬프트 인젝션(입력에 악의적 지시를 숨기는 공격) 한 번으로 내부 데이터가 유출될 수 있습니다. Simon Willison은 이를 "[Lethal Trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)"라 불렀으며 뒤의 'Lethal Trifecta와 2인 규칙'에서 자세히 다룹니다. 컨텍스트 엔지니어링은 무엇을 넣을지 다루지만 무엇을 막을지는 다루지 않습니다.

컨텍스트를 아무리 잘 구성해도 이를 소비하는 시스템 설계가 허술하면 에이전트는 실패합니다. 컨텍스트는 필요조건이었을 뿐 충분조건이 아니었습니다. 엄밀함이 다시 이동할 차례였습니다.

---

## 5. 하네스 엔지니어링의 시대 (2026~)

### 5.1 기원: 2026년 2월의 동시 발견

2026년 2월 Mitchell Hashimoto가 "[My AI Adoption Journey](https://mitchellh.com/writing/my-ai-adoption-journey)"를 발표했습니다. AI 회의론에서 출발해 실질적인 성과를 내기까지의 과정을 기록한 글이었습니다. 그가 도달한 결론은 분명합니다.

> **에이전트가 실수할 때마다, 그 실수가 구조적으로 다시 발생할 수 없도록 시스템을 변경한다.**

프롬프트 문구만 수정하지 않고 에이전트를 둘러싼 규칙, 도구, 제약, 피드백 루프 자체를 바꿉니다. "harness engineering"이라는 용어는 여기서 출발했습니다.

그로부터 2주 만에 [OpenAI](https://openai.com/index/harness-engineering/), ThoughtWorks의 수석 기술 컨설턴트인 [Martin Fowler와 Birgitta Böckeler](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html), Wharton 경영대학원 교수인 [Ethan Mollick](https://www.oneusefulthing.org/p/a-guide-to-which-ai-to-use-in-the)이 서로 독립적으로 같은 결론을 내놓았습니다. 사전에 조율한 발표가 아니었습니다. 모두가 같은 한계에 부딪히고 있었기 때문에 나온 동시 발견(multiple discovery)이었습니다.

Fowler와 Böckeler는 이를 한 줄 공식으로 정리했습니다.

> **에이전트 = 모델 + 하네스**

하네스는 "에이전트에서 모델을 뺀 나머지 전부"를 뜻합니다. Hugging Face 기술 리드인 [Philipp Schmid](https://www.philschmid.de/agent-harness-2026)는 이를 OS 비유로 확장해 모델은 CPU(연산 능력), 하네스는 운영체제(컨텍스트 큐레이션, 도구 관리, 권한 제어, 에러 복구)라고 설명했습니다. Mollick은 말(horse) 비유를 들어 "하네스는 말의 힘을 수레나 쟁기에 연결하는 장치"라고 표현했습니다. 말이 아무리 힘세더라도 고삐와 안장과 굴레가 없으면 밭을 갈 수 없습니다.

Simon Willison의 에이전트 정의도 같은 맥락에 있습니다. "에이전트란 목표를 달성하기 위해 루프 안에서 도구를 실행하는 LLM입니다." 이 정의에서 중심은 루프이고, 그 루프를 제어하는 장치가 하네스입니다.

### 5.2 하네스의 해부학: 네 사분면

"하네스"라는 이름이 거창해 보일 수 있지만 실체는 에이전트의 실수를 예방하고 교정하는 장치들의 묶음입니다. Fowler와 Böckeler가 이를 [2×2 분류 체계](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html)로 정리했습니다.

| 구분           | **피드포워드 (사전 유도)**                                      | **피드백 (사후 교정)**                                      |
| -------------- | --------------------------------------------------------------- | ----------------------------------------------------------- |
| **결정론적**   | **가이드(Guides)**: AGENTS.md, `.cursorrules`, 코딩 컨벤션      | **연산적(Computational)**: 컴파일러, 타입 체커, 린터        |
| **비결정론적** | **시스템 프롬프트/지시문**: 역할 정의, 행동 제약, few-shot 예시 | **추론적(Inferential)**: LLM-as-a-judge, 의미론적 코드 리뷰 |

각 사분면이 어떤 실패를 막는지 살펴보겠습니다.

**좌상단: 가이드 (결정론적 피드포워드).** 에이전트가 처음부터 잘못된 방향으로 가지 않도록 유도합니다. `AGENTS.md` 파일에 "React보다 Vanilla JS를 써라"라고 적어 두면 에이전트가 코드를 생성할 때 이 지침을 참조합니다. 프로젝트별로 "이 프로젝트에서는 Tailwind CSS를 사용한다", "타입은 항상 명시적으로 선언한다" 같은 규칙을 담는 Cursor의 `.cursorrules`도 여기에 해당합니다. 비용은 거의 들지 않지만 강제성이 없어 에이전트가 지침을 무시할 수 있습니다.

**우상단: 연산적 피드백 (결정론적 피드백).** 가이드를 무시한 결과를 기계적으로 잡아냅니다. 컴파일러 에러, 린터 경고, 타입 체커, 정적 분석이 여기에 속합니다. 에이전트가 잘못된 코드를 작성하면 컴파일 에러를 받아 스스로 수정합니다. OpenAI Codex 팀이 특히 강조한 계층으로, 사람 리뷰어 대신 커스텀 린터가 아키텍처 규칙을 강제합니다.

**좌하단: 시스템 프롬프트 (비결정론적 피드포워드).** 결정론적 규칙으로 적기 어려운 뉘앙스를 다룹니다. "사용자에게 공손하게 대하라", "확실하지 않으면 확인을 구하라", "보안에 민감한 작업은 반드시 승인을 받아라" 같은 행동 지침입니다.

**우하단: 추론적 피드백 (비결정론적 피드백).** 컴파일은 되지만 의미적으로 틀린 경우를 잡습니다. 다른 LLM이 코드를 리뷰하거나 생성 결과의 품질을 평가하며, Anthropic의 Evaluator 에이전트가 대표 사례입니다.

프로덕션 하네스는 이 네 사분면을 계층적으로 조합해 심층 방어(defense in depth)를 구성합니다. 앞에서 다룬 12-Factor Agents의 표현대로, "프로덕션에서 성공하는 대부분의 'AI 에이전트'는 마법적인 자율 존재가 아니라, LLM 기능이 핵심 지점에 삽입된 잘 설계된 전통적 소프트웨어"입니다.

### 5.3 실전: 세 개의 사례

실제 팀과 커뮤니티에서 하네스 엔지니어링을 적용한 사례 세 가지를 살펴보겠습니다.

**Anthropic의 3-에이전트 아키텍처.** Anthropic 팀은 장시간 실행되는 에이전트를 실험하면서 반복적인 문제에 부딪혔습니다. 에이전트에 웹앱 구현을 맡기면 30분 뒤 동작하는 결과물이 나오지만 버튼이 겹치고 API가 엉뚱한 데이터를 반환하는데도 에이전트는 "완료"를 보고했습니다. 2026년 3월 "[Harness Design for Long-Running Application Development](https://www.anthropic.com/engineering/harness-design-long-running-apps)"에서 공개한 원인은 단순했습니다. **에이전트는 자기 작업을 정확히 평가하지 못합니다.** 학생이 자기 시험지를 채점할 수 없는 것과 같습니다.

그래서 생성자와 판별자가 서로 경쟁하며 품질을 높이는 GAN(Generative Adversarial Network)에서 아이디어를 얻어 에이전트를 셋으로 나눴습니다.

![Anthropic의 3-에이전트 하네스 아키텍처 — Planner, Generator, Evaluator의 GAN 스타일 피드백 루프](https://cdn.sanity.io/images/4zrzovbb/website/3bde53c9578d74f6e05c3e515e20b910c5a8c20a-4584x4584.png)

- **Planner**: 짧은 프롬프트를 상세한 제품 스펙으로 확장합니다. 구현 세부를 과도하게 지정하면 하나의 잘못된 결정이 연쇄 오류(캐스케이딩 에러)로 번진다는 관찰에 따라 상위 설계와 범위에 집중합니다.
- **Generator**: React, Vite, FastAPI, SQLite 스택으로 한 번에 한 기능씩 구현하고 각 스프린트를 자체 점검한 뒤 QA에 넘깁니다. 스프린트 단위로 작업해 컨텍스트를 주기적으로 초기화합니다.
- **Evaluator**: Playwright(브라우저 자동화 프레임워크)로 E2E 테스트를 실행합니다. UI 기능, API 엔드포인트, 데이터베이스 상태를 제품 깊이, 기능성, 비주얼 디자인, 코드 품질 기준으로 채점하고, 기준에 못 미치면 구체적인 피드백을 붙여 Generator에 돌려보냅니다.

비용은 단독 실행(20분, 9달러)에 비해 풀 하네스가 6시간에 200달러로 22배 늘었습니다. 하지만 결과물의 완성도 차이가 크고, 사람이 사후에 수정하는 비용을 시스템이 사전에 검증하는 비용으로 옮긴 구조입니다.

**OpenAI Codex 실험.** OpenAI가 "[Harness Engineering](https://openai.com/index/harness-engineering/)"에서 공개한 실험 규모는 인상적입니다. 처음 3명에서 7명으로 늘어난 엔지니어 팀이 5개월 동안 수동으로 코드를 한 줄도 작성하지 않고 약 100만 줄의 코드와 약 1,500개의 PR을 생성했습니다. 수동 개발 대비 약 10배 속도였습니다.

엔지니어들이 코드를 직접 쓰지 않는 대신 집중한 일은 **코드가 안정적으로 생성되는 환경을 설계하는 작업**이었습니다. 이 팀이 구축한 장치는 세 가지입니다.

1. **저장소 지식의 시스템화.** 에이전트가 같은 실수를 되풀이하는 원인을 추적해 보니 Slack에서 합의한 아키텍처 결정이나 시니어 개발자 머릿속의 설계 원칙이 에이전트에 보이지 않았습니다. 팀은 모든 원칙과 설계 결정을 저장소 안의 마크다운과 코드로 문서화했습니다. "에이전트에게 보이지 않는 지식은 존재하지 않는 것과 같다"는 원칙이었습니다.
2. **기계적 강제성.** 문서에 규칙을 적어 두는 것만으로는 에이전트가 지침을 건너뛰는 일을 막지 못했습니다. 커스텀 린터와 구조적 테스트로 아키텍처 규칙을 강제해 에이전트가 린터를 통과하도록 스스로 코드를 고치게 만들었습니다. 사람의 수동 리뷰를 기계적 검증으로 대체한 설계입니다.
3. **점진적 공개.** 초기에 방대한 문서를 한꺼번에 주입하자 에이전트가 노이즈 속에서 필요한 정보를 찾지 못했습니다. 팀은 1,000페이지짜리 매뉴얼을 쏟아붓는 대신 에이전트에 지도(map)를 주어 필요한 문서를 스스로 찾아가게 했습니다.

![OpenAI Codex 하네스의 관찰성(observability) 스택 — 에이전트 실행 전체를 추적·제어하는 시스템](https://images.ctfassets.net/kftzwdyauwt9/4Xr18TZ5G4Bh8zIgsTFIVK/f7ae689ddd8c31664e39d809b0973425/OAI_Harness_engineering_Giving_Codex_a_full_observability_stack_desktop-light__1_.svg)

세 원칙을 요약하면 **실수가 나면 에이전트를 탓하지 않고 하네스를 고친다**는 뜻이며, Hashimoto의 결론과 정확히 일치합니다.

**Ralph 패턴: 밤새 돌아가는 에이전트.** 앞선 두 사례가 기업에서 하네스 설계를 보여 줬다면 커뮤니티에서 나온 [Ralph](https://github.com/snarktank/ralph)는 하네스 위에서 에이전트를 자율 실행하는 방법을 보여 줬습니다. Geoffrey Huntley가 제안한 이 패턴은 PRD(Product Requirements Document, 제품 요구사항 문서)를 작성하고 Claude Code나 Amp 같은 AI 코딩 도구를 루프 안에서 반복 실행해 PRD 항목을 모두 마칠 때까지 돌립니다.

주목할 부분은 컨텍스트 관리입니다. 매 반복마다 에이전트를 깨끗한 컨텍스트로 새로 시작해 컨텍스트 오염과 비대화를 막습니다. 대신 작업 상태는 git 히스토리, `progress.txt`, `prd.json` 같은 파일 시스템에 저장합니다.

컴파일, 테스트, 린트처럼 검증을 자동화할수록 Ralph의 자율 실행 안정성이 높아집니다. Fowler의 2×2 분류에서 "연산적 피드백" 사분면이 중심이 됩니다. 공개 2개월 만에 GitHub 스타 12,000개를 넘기며 개발자가 자리를 비운 동안 에이전트가 작업을 이어 가는 하네스 엔지니어링의 대표 커뮤니티 사례가 됐습니다.

### 5.4 보안: Lethal Trifecta와 2인 규칙

하네스 엔지니어링에서 보안은 필수 요소이며, Willison의 "[Lethal Trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)"가 기준 프레임워크로 쓰입니다.

![Lethal Trifecta — 세 가지가 동시에 존재하면 보안 사고는 필연이다](https://www.promptfoo.dev/img/blog/lethal-trifecta/lethal-trifecta-venn.png)

에이전트가 아래 세 조건을 동시에 갖추면 보안 사고 위험이 급격히 커집니다.

1. **신뢰할 수 없는 입력 처리** (외부 웹, 이메일, 사용자 입력)
2. **민감한 시스템·데이터 접근** (개인정보, 내부 API, 데이터베이스)
3. **상태 변경 능력** (이메일 발송, 파일 삭제, API 호출)

[Meta AI의 "Rule of Two"](https://ai.meta.com/blog/practical-ai-agent-security/)는 Chromium 브라우저 보안 정책에서 개념을 빌려 이를 실천 규칙으로 옮겼습니다. 에이전트에는 이 세 조건 중 최대 두 가지만 동시에 허용하고, 세 가지가 모두 필요하면 반드시 사람 승인(human-in-the-loop)을 거쳐야 합니다.

구체적인 조합은 세 가지입니다.

- 외부 데이터 읽기(1)와 민감 정보 처리(2)를 함께 허용하면 상태 변경(3)을 막고 반드시 사람의 승인을 거칩니다.
- 외부 데이터 읽기(1)와 상태 변경(3)이 필요하면 민감 정보 접근(2)을 차단하고 샌드박스에서만 실행합니다.
- 민감 정보 처리(2)와 상태 변경(3)을 함께 쓴다면 외부 입력(1)을 차단하고 내부 데이터만 처리합니다.

이 가드레일은 기능을 줄이는 제약이 아니라 프로덕션 신뢰성을 지키기 위한 필수 장치입니다. 하네스가 없는 에이전트는 데모에서는 그럴듯해 보여도 프로덕션에서는 심각한 보안 사고로 이어질 수 있습니다.

---

## 6. 세 시대의 부검 보고서

### 6.1 종합 비교

| 차원              | Prompt Engineering        | Context Engineering               | Harness Engineering               |
| ----------------- | ------------------------- | --------------------------------- | --------------------------------- |
| **시대**          | 2022-2024                 | 2025                              | 2026~                             |
| **핵심 질문**     | "어떤 말을 해야 하나?"    | "어떤 정보를 넣어야 하나?"        | "어떤 시스템을 만들어야 하나?"    |
| **은유**          | 이메일 작성               | 받은편지함 관리                   | 이메일 시스템 설계                |
| **OS 비유**       | 명령어 한 줄              | RAM 관리                          | 운영체제 전체                     |
| **핵심 메트릭**   | 응답 품질 (주관적)        | KV-cache hit rate                 | 태스크 완료율, 비용/태스크        |
| **실패 모드**     | Blind prompting, 비결정론 | 컨텍스트 오염, Lost-in-the-Middle | 오케스트레이션 버그, 보안 사고    |
| **엄밀함의 위치** | 프롬프트 텍스트           | 컨텍스트 윈도우 구성              | 전체 시스템 아키텍처              |
| **대표 도구**     | ChatGPT, 초기 Copilot     | Cursor Composer, RAG 파이프라인   | Claude Code, Copilot Coding Agent |
| **필요 역량**     | 언어 감각 + 도메인 지식   | 정보 아키텍처                     | 시스템 설계 + 보안                |

### 6.2 교훈: 엄밀함의 이동 경로

이 표를 세로로 읽으면 기술의 변천이 보이고, 가로로 읽으면 각 시대의 한계가 드러납니다. 더 중요한 구조는 대각선에 있습니다. **각 시대는 이전 시대를 대체하지 않고 포함(subsume)합니다.**

하네스 엔지니어링 안에 컨텍스트 엔지니어링이 있고, 그 안에 프롬프트 엔지니어링이 들어 있습니다. 좋은 하네스에는 여전히 좋은 컨텍스트가 필요하고, 좋은 컨텍스트에는 여전히 명확한 프롬프트가 필요합니다. "프롬프트 엔지니어링이 끝났다"는 의견도 자주 보이지만, 실제로는 사라진 게 아니라 더 큰 시스템의 하위 모듈로 편입됐습니다.

Fowler와 Böckeler가 [강조한 조건](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html)이 하나 더 있습니다. 하네스는 **쉽게 뜯어낼 수 있어야(rippable)** 합니다. 모델이 발전하면 하네스에 넣어 둔 보정 로직 가운데 상당수가 불필요해집니다. Claude 5.0이 나오면 Claude 4.5를 위해 만든 에러 복구 로직의 절반이 쓸모없어질 수 있습니다. 따라서 하네스 설계에서는 무엇을 추가할지만큼이나 무엇을 쉽게 제거할 수 있게 만들지가 중요합니다. 과도한 엔지니어링은 모델이 업데이트됐을 때 오히려 걸림돌이 됩니다.

### 6.3 전망: 엄밀함의 다음 정류장

지난 4년의 흐름이 이어진다면 엄밀함은 앞으로도 한 번 더 이동하게 됩니다. 이미 몇 가지 방향이 드러나고 있습니다.

**Guardian Agent.** 에이전트가 코드를 배포하려는 순간 다른 에이전트가 실시간으로 "이 변경은 규제 준수 범위를 벗어난다"고 제동을 거는 구조입니다. Anthropic의 Evaluator가 그 초기 형태에 해당하며, 머지않아 독립된 인프라 계층으로 분리될 가능성이 큽니다. 엄밀함이 실행에서 감시로 옮겨 가는 흐름입니다.

**평가 엔지니어링.** "behavior beats benchmarks"라는 표현이 널리 쓰이고 있습니다. MMLU 점수보다 에이전트가 실제 업무를 얼마나 완수하는지, 실패했을 때 얼마나 안정적으로 복구하는지가 더 중요해졌습니다. 특히 어려운 과제는 **검증 불가능한(non-verifiable) 보상**입니다. 코드 컴파일 여부는 기계가 판정하지만 "이 글이 잘 읽히는가", "이 디자인이 완성도 높은가"는 규칙으로 채점하기 어렵습니다. LLM-as-a-judge(LLM이 다른 LLM의 출력을 평가하는 방식)가 대안으로 쓰이지만 평가자 자체의 편향 문제는 남아 있습니다. 이제 "어떻게 평가할 것인가" 자체가 독립된 엔지니어링 영역이 됐습니다. 실제로 이 글 역시 평가 에이전트가 8개 기준으로 점수를 매기고 80점 미만이면 피드백을 반영해 다시 작성하는 루프를 거쳐 다듬었습니다.

**지식 엔진.** 현재의 컨텍스트 엔지니어링은 "이번 턴에 무엇을 넣을 것인가"에 초점을 맞춥니다. 하지만 실제 소프트웨어 프로젝트에는 코드만으로 알 수 없는 맥락이 많습니다. "왜 이 아키텍처를 선택했는가", "6개월 전에 시도했다가 철회한 이유는 무엇인가", "이 모듈의 원래 설계 의도는 무엇인가" 같은 지식은 코드에 직접 남지 않지만 변경 판단에 꼭 필요합니다.

지식 엔진은 이 공백을 메우려 합니다. 현재 코드와 비슷한 조각을 찾는 벡터 검색을 넘어 **코드 그래프**(함수 간 호출 관계와 의존성 구조), **커밋 히스토리**(코드의 변화 이유), **메모리 시스템**(과거 세션에서 축적한 교훈)을 결합합니다. Andrew Ng의 Context Hub가 최신 API 문서라는 한 축을 풀었다면, 지식 엔진은 프로젝트의 전체 역사와 설계 의도를 에이전트에 제공해 단순 수정이 아닌 맥락 기반의 변경을 가능하게 합니다.

Willison은 이미 "[Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/)"라는 이름으로 이 기법들을 체계화하고 있습니다. 흩어져 있던 실무 관행이 하나의 엔지니어링 분야로 정립되는 과정입니다. 2023년에 "prompt engineering"이 익숙한 용어가 됐듯 2027년쯤이면 "harness engineering"도 당연한 어휘가 될 테고, 그때쯤 또 다른 이름이 등장할 것입니다.

2023년에 Karpathy는 "가장 핫한 새 프로그래밍 언어는 영어"라고 말했습니다. 3년 뒤, 실무에서 가장 중요한 엔지니어링 과제는 영어를 넘어 컨텍스트 윈도우의 구조, 에이전트 루프의 상태 머신, 보안 가드레일의 계층화를 다루고 있습니다. 자연어 지시는 여전히 중요하지만 이제는 시스템 전체가 아니라 시스템의 한 구성 요소입니다.

Chad Fowler의 통찰이 이 글의 결론을 잘 요약합니다. 엄밀함은 사라지지 않고 피드백과 현실에 더 가까운 곳으로 이동합니다. 코드를 직접 쓰는 역할에서 컨텍스트를 큐레이션하는 역할로, 다시 에이전트가 동작하는 환경을 설계하는 역할로 추상화 수준이 올라가고 있습니다.

중요한 질문은 엄밀함이 이동하는지 여부가 아닙니다. 이미 확인된 흐름인 만큼, 이번에는 그 이동을 얼마나 빨리 알아차리고 시스템을 바꿀 수 있는지가 관건입니다.

---

## 참고문헌

1. Mitchell Hashimoto, "[My AI Adoption Journey](https://mitchellh.com/writing/my-ai-adoption-journey)", 2026.02
2. Andrej Karpathy, "[Software in the Age of AI](https://www.latent.space/p/s3)" (YC 키노트), 2025.06
3. Andrej Karpathy, "[Context Engineering](https://x.com/karpathy/status/1937902205765607626)" (X 포스트), 2025.06.25
4. Andrew Ng, "[4 Agentic Design Patterns](https://www.deeplearning.ai/the-batch/how-agents-can-improve-llm-performance/)" (Sequoia AI Ascent + The Batch), 2024.03
5. Simon Willison, "[Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/)", 2026.02
6. Simon Willison, "[The Lethal Trifecta for AI Agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)", 2025.06
7. Martin Fowler (Birgitta Böckeler), "[Harness Engineering](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html)", 2026.02
8. Philipp Schmid, "[The Importance of Agent Harness in 2026](https://www.philschmid.de/agent-harness-2026)", 2026.01
9. Ethan Mollick, "[Models, Apps, and Harnesses](https://www.oneusefulthing.org/p/a-guide-to-which-ai-to-use-in-the)", 2026.02
10. Tobi Lütke, "[Context Engineering](https://x.com/tobi/status/1935533422589399127)" (X 포스트), 2025.06.19
11. Chad Fowler, "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)", 2026.01
12. Anthropic, "[Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)", 2024.12
13. Anthropic, "[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)", 2025.09
14. Anthropic, "[Harness Design for Long-Running Application Development](https://www.anthropic.com/engineering/harness-design-long-running-apps)", 2026.03
15. OpenAI, "[Harness Engineering: Leveraging Codex in an Agent-First World](https://openai.com/index/harness-engineering/)", 2026.02
16. Google, "[Architecting Efficient Context-Aware Multi-Agent Framework](https://developers.googleblog.com/architecting-efficient-context-aware-multi-agent-framework-for-production/)", 2025.12
17. Manus, "[Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)", 2025
18. HumanLayer, "[12-Factor Agents](https://github.com/humanlayer/12-factor-agents)", 2025
19. Meta AI, "[Agents Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/)", 2025
20. Andrew Ng, "[Context Hub](https://github.com/andrewyng/context-hub)", 2026.03
21. Wei et al., "[Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903)", 2022
22. Yao et al., "[ReAct: Synergizing Reasoning and Acting in LLMs](https://arxiv.org/abs/2210.03629)", 2022
23. Yao et al., "[Tree of Thoughts](https://arxiv.org/abs/2305.10601)", 2023
24. Madaan et al., "[Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)", 2023
25. Shinn et al., "[Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)", 2023
26. Epsilla, "[The Third Evolution: From Prompt to Context to Harness Engineering](https://www.epsilla.com/blogs/harness-engineering-evolution-prompt-context-autonomous-agents)", 2026
27. CodeRabbit, "[State of AI vs Human Code Generation Report](https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report)", 2025
28. Fast Company, "[The Vibe Coding Hangover](https://www.fastcompany.com/91398622/the-vibe-coding-hangover-is-upon-us)", 2025.09
29. Collins Dictionary, "[Word of the Year 2025: Vibe Coding](https://blog.collinsdictionary.com/language-lovers/collins-word-of-the-year-2025-ai-meets-authenticity-as-society-shifts/)", 2025
30. Veracode, "[State of Software Security 2025](https://www.veracode.com/state-of-software-security-report)", 2025
31. GitHub, "[Octoverse 2024](https://github.blog/news-insights/octoverse/octoverse-2024/)", 2024
32. Cursor, "[Series D Announcement](https://cursor.com/blog/series-d)", 2025.11
33. Fortune, "[Cursor at a Crossroads](https://fortune.com/2026/03/21/cursor-ceo-michael-truell-ai-coding-claude-anthropic-venture-capital/)", 2026.03
34. sshh, "[How Cursor AI IDE Works](https://blog.sshh.io/p/how-cursor-ai-ide-works)", 2025
35. Anthropic, "[Model Context Protocol](https://modelcontextprotocol.io/)", 2024.11
36. Google, "[Announcing the Agent2Agent Protocol (A2A)](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/)", 2025.04
37. OpenAI, "[Swarm: Multi-Agent Orchestration Framework](https://github.com/openai/swarm)", 2024.10
38. Geoffrey Huntley, "[Ralph: Autonomous AI Agent Loop](https://github.com/snarktank/ralph)", 2026
39. Mitchell Hashimoto, "[Prompt Engineering vs. Blind Prompting](https://mitchellh.com/writing/prompt-engineering-vs-blind-prompting)", 2025
40. Andrej Karpathy, "[Vibe Coding](https://x.com/karpathy/status/1886192184808149383)" (X 포스트), 2025.02.02
41. Simon Willison, "[Not all AI-assisted programming is vibe coding](https://simonwillison.net/2025/May/1/not-vibe-coding/)", 2025.05.01
42. Andrej Karpathy, "[LLM OS](https://x.com/karpathy/status/1707437820045062561)" (X 포스트), 2023.09.28
43. Liu et al., "[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)", 2023
44. Heroku, "[The Twelve-Factor App](https://12factor.net/)", 2011
45. Anthropic, "[Donating the Model Context Protocol and establishing the Agentic AI Foundation](https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation)", 2025.12
