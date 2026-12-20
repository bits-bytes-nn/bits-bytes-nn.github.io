---
layout: post
title: "Amazon Bedrock AgentCore 기술 가이드: Runtime과 Harness부터 Identity, Gateway, Memory까지"
subtitle: "모듈마다 무엇을 하고 어떻게 돌아가며, 플랫폼이 보장하는 것과 팀이 설계할 것은 무엇인가"
seo_title: "Amazon Bedrock AgentCore 기술 가이드: 동작 원리와 모범 사례"
description: >-
  Amazon Bedrock AgentCore의 Runtime V2 스냅숏, Harness 루프, Identity WAT, Gateway·Cedar Policy, Memory 파이프라인과 서울 리전 운영 기준을 한 흐름으로 정리합니다.
date: 2026-04-12 12:00:00
modified: 2026-12-20
categories: ["Tech Guides", "Agentic-AI"]
tags: ["AgentCore", "Amazon-Bedrock", "Agentic-AI", "AgentCore-Runtime", "AgentCore-Harness", "Model-Context-Protocol", "Cedar-Policy", "Agent-Identity", "Agent-Memory"]
cover: /assets/images/agentic-ai.jpg
redirect_from:
  - /insights/agentic-ai/2026/04/12/agentcore-harness-engineering-analysis.html
  - /tech-guides/agentic-ai/2026/10/23/strands-agents-sdk-the-agent-loop-hooks-and-production-controls.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있으며, 이 글의 해석과 평가는 AWS의 공식 입장이 아닌 개인 의견입니다. 이 글의 모든 제품 기능과 리전·정책 사실은 2026년 12월 기준입니다.*

## TL;DR

- Amazon Bedrock AgentCore는 모델 호출 루프 바깥의 운영 인프라(세션 격리, 신원, 도구 관문, 결정론적 정책, 기억, 관찰·평가)를 독립 모듈로 제공합니다. 핵심 설계 원칙은 **확률적으로 흔들리는 LLM 프롬프트가 아니라, 인프라 경계에서 격리·신원·인가·지출 한도를 결정론적으로 잠그는 것**입니다.
- **Runtime**은 `/invocations`와 `/ping` 계약만 맞추면 프레임워크에 관계없이 세션별 경량 가상 머신(microVM)을 띄웁니다. 새 런타임 기본값인 V2는 초기화 직후 상태를 불변 스냅숏으로 찍어 Copy-on-Write(CoW)로 복원하므로, 난수·시각·세션 키(`SourceSid`)가 필요한 SDK 클라이언트는 반드시 요청 핸들러 안에서 생성해야 합니다.
- **Harness**는 Runtime V2 위에서 Strands 기반 관리형 루프를 설정만으로 돌립니다. 기본 모델·문맥 정리 전략을 명시해 고정하고, `allowedTools: ["*"]`를 피하며, 신뢰할 수 없는 호출자의 입력(`model`, `skills`, `tools`)은 앱에서 걸러야 합니다.
- 플랫폼 보장은 각 모듈의 전제 조건 안에서만 작동합니다. 세션 고정은 V2 microVM에서만 켜지고, 토큰 볼트 접근은 IAM으로 제공자 범위를 좁혀야 하며, Policy는 Gateway를 지나는 호출만 평가하므로 Runtime 직접 호출 경로도 함께 닫아야 합니다.
- 2026년 12월 기준 서울 리전에서는 Registry, Web Search, Payments, Managed KB를 제외한 모든 모듈을 쓸 수 있습니다(단, Policy 내 Bedrock Guardrails 검사 미지원 및 Memory·Evaluations의 교차 리전 추론 조정 필요).

## 1. 큰 그림: 모듈 지도, 실행 방식 선택, 그리고 요청 하나의 흐름

로컬 노트북에서 LLM에 도구 두세 개를 붙여 에이전트 프로토타입을 돌리는 일은 반나절이면 끝납니다. 하지만 이 에이전트를 사내 직원이나 고객 앞에 올리면 전혀 다른 운영 문제가 한꺼번에 밀려옵니다.

- 사용자 A의 대화 파일이나 파이썬 실행 결과가 사용자 B와 섞이지 않게 어떻게 격리할 것인가
- 직원마다 다른 사내 환불 API나 Google Drive 토큰을 모델에 노출하지 않고 어떻게 꺼내 쓸 것인가
- 모델이 프롬프트 주입에 속아 2,000달러짜리 환불 API를 호출하지 않게 어디서 결정론적으로 막을 것인가
- 이전 대화 기억을 다음 세션으로 넘기고, 운영 중 품질이 떨어졌을 때 어떻게 추적해 개선할 것인가

Amazon Bedrock AgentCore는 이 에이전트 루프 바깥의 운영 인프라를 독립 모듈로 나눠 제공합니다([AgentCore 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)). 전체를 한꺼번에 도입할 필요 없이, 이미 운영 중인 EKS·ECS 환경에 Memory나 Code Interpreter, Evaluations처럼 부족한 모듈만 골라 붙일 수도 있습니다.

### 13개(+2 커넥터) 모듈을 역할별 비유로 정리하기

| 묶음 | 모듈 | 한 줄 비유 | 핵심 역할 |
|---|---|---|---|
| **실행** | Runtime | 세션마다 새로 여는 1회용 격리 작업실 | 프레임워크 무관 컨테이너를 세션별 microVM·EC2에서 실행 |
| **실행** | Harness | 설정만으로 굴러가는 자동 운전 루프 | Runtime V2 위에서 모델·도구·메모리·훅을 관리형 루프로 실행 |
| **신원** | Identity | 출입증 확인 + 외부 서비스 열쇠 금고 | 인바운드 인증, 워크로드 신원, 외부 OAuth·API 키 보관(토큰 볼트) |
| **도구 관문·정책** | Gateway | 모든 도구가 지나가는 단일 출입구 | Lambda·API·MCP 서버·모델을 가상 MCP·HTTP 엔드포인트로 통합 |
| **도구 관문·정책** | Policy | 출입구 옆의 결정론적 검문소 | Gateway 도구 호출을 Cedar·Dogwood 정책으로 기본 거부 평가 |
| **상태** | Memory | 단기 대화 메모장 + 비동기 장기 기억 정리 | 불변 대화 이벤트 저장과 전략 기반 장기 기억 추출·검색 |
| **작업대·검색** | Code Interpreter, Browser | 격리된 코드·브라우저 전용 작업대 | 세션별 코드 샌드박스와 클라우드 브라우저 |
| **작업대·검색** | Web Search, Managed KB | 관리형 외부·사내 검색 창구 | Gateway 내장 커넥터 및 검색 API([커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connectors.html)) |
| **관찰·개선** | Observability, Evaluations, Optimization | 비행 블랙박스 + 자동 채점 + A/B 실험실 | OpenTelemetry 스팬 수집, 자동 채점, 추천·구성 번들 A/B 테스트 |
| **확장 거버넌스** | Registry, Payments | 사내 승인 카탈로그 + 인프라 법인카드 한도 | 승인된 에이전트·도구 관리와 즉시 격리, x402·MPP 지출 한도 강제 |

처음 등장하는 핵심 약어 셋을 먼저 정리합니다. **MCP(Model Context Protocol)**는 에이전트와 외부 도구를 잇는 개방형 프로토콜입니다. **Cedar**는 AWS가 공개한 오픈소스 권한 정책 언어이고, **Dogwood**는 Cedar 문법을 유지하면서 세션 내 시간 선후 조건(`when temporal`)과 가드레일 조건을 더한 확장 언어입니다([Policy 핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html)). 새 프로젝트 스캐폴딩과 배포에는 `@aws/agentcore` CLI([시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html))를, 인프라 코드(IaC)에는 CloudFormation과 안정판 CDK L2(`aws-cdk-lib/aws-bedrockagentcore`)를 씁니다.

### 실행 방식 선택: Harness vs Runtime vs 직접 운영(EKS·ECS·Lambda)

아키텍처 설계에서 가장 먼저 내릴 결정은 "에이전트를 어디에 올릴 것인가"입니다. 구형 Amazon Bedrock Agents가 정해진 프롬프트 템플릿과 액션 그룹 틀 안에서 움직였다면, AgentCore는 **관리형 루프(Harness)**와 **자유로운 컨테이너 실행(Runtime)** 두 선택지를 모두 열어 두고 기존 컨테이너 인프라와의 혼합도 허용합니다([Harness와 Runtime 비교](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html)).

| 비교 축 | AgentCore Harness | AgentCore Runtime | 직접 운영 (EKS · ECS · Lambda) |
|---|---|---|---|
| **에이전트 루프 제어** | Strands 기반 관리형(설정·훅으로 제어) | 완전 자유(Strands·LangGraph·직접 루프) | 완전 자유 |
| **세션 격리** | 세션별 전용 Firecracker microVM(V2) | 세션별 microVM(V1/V2) 또는 EC2 Instances | 팀이 파드·컨테이너 격리 및 정리 직접 설계 |
| **양방향 스트리밍·그래프 분기** | 미지원 | 직접 구현 가능 | 직접 구현 가능 |
| **배포·스냅숏 시간** | 업데이트마다 약 4분 스냅숏 빌드 | V2 수 분 스냅숏 빌드 / Instances 프로비저닝 | 팀 CI/CD 파이프라인에 따름 |
| **장기 세션·GPU** | 최대 8시간 | microVM 8시간 / Instances 14일·GPU | 제약 없음 |
| **이식성·락인** | `export harness` 시 일부 모듈 수작업 재연결 | 표준 HTTP/MCP 컨테이너라 이식성 높음 | 멀티 클라우드 이식성 최고 |
| **운영 부담** | 가장 낮음(모델·메모리·훅 설정 위주) | 중간(앱 코드 관리, 세션 인프라는 위임) | 높음(세션 수명·격리·신원·관문 직접 구축) |

단일 모델이 도구를 골라 쓰는 에이전트는 Harness로 빠르게 시작하되 기본값을 고정하는 편이 효율적입니다. 커스텀 프레임워크, 분기가 복잡한 그래프 워크플로, 음성 같은 양방향 스트리밍이 필요하면 Runtime에 올립니다. 이미 EKS·ECS에 성숙한 세션 격리와 API 게이트웨이가 있다면 Runtime 없이 Memory·Browser·Code Interpreter·Evaluations만 골라 붙이는 편이 전환 비용이 낮습니다.

### 공통 시나리오: `order_support`의 요청 하나가 지나는 7단계

이 글 전체에서는 사내 주문 지원 에이전트(`order_support`)와 환불 백엔드(`RefundTool`) 하나의 시나리오로 모든 모듈을 관통합니다. 로그인한 직원이 사내 웹 앱에서 *"지난주 환불 요청을 정리해 줘"*라고 물었을 때 벌어지는 7단계 흐름입니다.

<a href="/assets/images/agentcore-request-path.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: order_support 요청 하나가 AgentCore를 지나는 7단계 경로">
  <img src="/assets/images/agentcore-request-path.png" alt="요청 하나가 지나는 7단계 경로. 클라이언트가 JWT를 담아 Runtime을 부르면 인바운드 인증, 세션 microVM 배정(V2는 스냅숏 복원과 사용자 고정), 워크로드 액세스 토큰 발급을 거쳐 에이전트 코드에 넘긴다. 에이전트 루프(직접 작성 또는 Harness)는 Memory에서 장기 기억을 읽고 Gateway로 도구를 부르며, Gateway는 인바운드 인증, Dogwood·Cedar Policy 평가, 아웃바운드 자격 증명을 거쳐 타깃 API를 호출한다. 대화는 Memory 이벤트로 기록되고 ADOT 추적은 CloudWatch를 거쳐 Evaluations가 채점한다." />
</a>

1. **인바운드 인증**: 사내 웹 앱이 신원 제공자(IdP)에서 받은 JWT를 `Authorization` 헤더에 담아 Runtime 엔드포인트로 HTTPS 요청을 보냅니다. Runtime은 등록된 discovery URL, 허용 audience, 허용 client 기준으로 서명과 만료를 검증합니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)). OAuth(JWT) 런타임은 AWS SDK `InvokeAgentRuntime`이 아니라 HTTPS로 직접 호출합니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html)).
2. **세션 배정과 고정**: Runtime은 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id` 헤더로 같은 세션 요청을 같은 microVM에 보냅니다. V2에서는 미리 찍은 스냅숏을 복원하고 JWT의 `iss`·`sub` 사용자에게 세션을 고정해, 다른 직원이 같은 세션 ID를 탈취해 보내도 차단합니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)).
3. **워크로드 액세스 토큰(WAT) 발급**: Runtime이 에이전트 신원(워크로드 신원)과 직원 신원을 묶어 `GetWorkloadAccessTokenForJWT`를 호출하고, 발급받은 불투명 토큰을 헤더로 에이전트 코드에 넘깁니다([WAT](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).
4. **에이전트 루프 실행**: 에이전트는 실행 역할로 Bedrock 모델을 부르고 Memory에서 이 직원의 이전 맥락을 검색합니다. 직접 짠 루프(Strands 등)나 관리형 Harness가 이 단계를 돌립니다.
5. **Gateway와 Policy 통과**: 모델이 `RefundTool___get_refunds` 도구를 고르면 에이전트는 Gateway MCP 엔드포인트로 `tools/call`을 보냅니다. Gateway는 인바운드 인증 뒤 Dogwood·Cedar 정책 엔진으로 기본 거부 평가를 수행하고([Policy 평가 흐름](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html)), 통과하면 아웃바운드 자격 증명을 붙여 실제 환불 API를 호출합니다.
6. **대화 기록**: 이번 대화 턴을 Memory에 불변 이벤트로 저장합니다. 사실·선호·요약을 뽑는 장기 기억 추출은 그 뒤 백그라운드에서 비동기로 진행됩니다([Memory 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html)).
7. **스트리밍 응답과 추적**: 답변은 SSE(Server-Sent Events)로 돌아오고, 컨테이너에 계측한 ADOT(AWS Distro for OpenTelemetry)가 스팬을 CloudWatch에 기록하면 Evaluations가 이를 채점합니다([Observability 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html)).

실무에서 모듈을 엮을 때 가장 자주 헷갈리는 부분이 **여섯 가지 식별자**입니다. 역할이 서로 다르므로 설계 초기에 매핑을 고정해 두어야 합니다.

| 식별자 | 소유 모듈 | 역할과 주의점 |
|---|---|---|
| `runtimeSessionId` (33–256자) | Runtime · Harness | 같은 microVM을 재사용하는 세션 키. V2에서는 첫 호출 사용자에게 고정 |
| `actorId` | Memory | 기억 주체 식별자. 반드시 검증된 JWT의 `sub` 등에서 추출(기본값 폴백 금지) |
| `Workload Identity` | Identity | 계정·리전 내 에이전트·게이트웨이 고유 신원. 사용자 신원과 결합해 WAT 발급 |
| `x-amzn-bedrock-agentcore-policy-session-id` | Gateway Policy | Dogwood 시간 정책(`when temporal`)이 선행 도구 응답을 추적하는 세션 키 |
| `Namespace` | Memory | 장기 기억의 논리 경로(`/users/{actorId}/preferences/` 등). IAM 조건 키와 연동 |
| `Trace ID` / `Span ID` / W3C `baggage` | Observability · A/B | 요청 1회와 개별 도구 호출을 묶고, Gateway A/B 실험 변형을 에이전트에 전파 |

## 2. 실행 계층: Runtime V2의 격리, 스냅숏 Copy-on-Write 원리, 세션 수명주기

Runtime의 핵심은 단순한 서비스 계약입니다. 어떤 프레임워크나 모델을 쓰든 컨테이너가 정해진 포트에서 `/invocations`와 `/ping`에 응답하면, AgentCore가 세션마다 격리된 실행 환경을 띄워 줍니다([Runtime 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html)).

### 컴퓨트 유형과 플랫폼 세대: V1, V2, Instances

Runtime 아래에는 세션마다 전용 Firecracker microVM을 띄우는 **microVMs**와, 14일 장기 세션·GPU(`g5`, `g6e`, `g7`, `inf2` 등)·다중 에이전트 파일 공유가 필요할 때 고객 계정의 EC2 관리형 인스턴스를 쓰는 **Instances** 두 컴퓨트 유형이 있습니다([컴퓨트 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-compute-how-it-works.html); [Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)).

런타임 코드를 배포할 때마다 올라가는 불변 배포 번호(1, 2, 3...)와 달리, **V1·V2는 microVM을 기동하는 플랫폼 세대**입니다. 2026년 11월부터 서울을 포함한 주요 리전에서 새 런타임은 기본으로 V2로 생성됩니다([V2 기본 전환 발표](https://aws.amazon.com/about-aws/whats-new/2026/11/new-agentcore-runtime-default/)).

| 항목 | microVMs V1 | microVMs V2 (기본값) | Instances |
|---|---|---|---|
| **세션 시작 방식** | 사전 기동 풀 또는 이미지 콜드 부팅 | 배포 시 찍은 불변 스냅숏에서 CoW 즉시 복원 | 첫 호출 시 EC2 프로비저닝 |
| **배포·업데이트 소요** | 수 초 | 수 분(스냅숏 빌드) | 인스턴스 구성에 따름 |
| **최대 세션 수명 / 이미지** | 8시간 / 2 GB | 8시간 / 10 GB | 14일 / EBS 영속 볼륨 |
| **CPU 아키텍처** | ARM64 | ARM64(기본), x86_64(서울 포함, 생성 후 변경 불가) | x86_64, ARM64 |
| **세션 고정 · 워밍업 훅** | 미지원 | 기본 켜짐 · 지원 | 미지원 |

### Firecracker V2 스냅숏과 Copy-on-Write(CoW) 복원 원리

V2가 무거운 파이썬 라이브러리와 에이전트 런타임을 몇 초 만에 띄우는 비결은 **배포 시점의 상태 동결**입니다. 런타임을 만들거나 업데이트하면 AgentCore가 컨테이너를 한 번 띄워 먼저 `GET /ping`이 `2xx Healthy`를 반환할 때까지 기다린 뒤, `POST /warmup`(`memory`) → **VM 메모리·CPU 레지스터·열린 파일 디스크립터 스냅숏 저장** → `POST /warmup`(`disk`) 순서로 워밍업 훅(`@app.warmup(WarmupType.MEMORY/DISK)`, 메모리·디스크 합계 120초 한도, [라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-hooks.html))을 완료해 `READY`로 전환합니다. 이후 새 세션이 들어오면 이 불변 스냅숏 위에 세션별 쓰기 델타만 얹는 Copy-on-Write(CoW) 방식으로 즉시 복원합니다([V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html)).

여기서 핵심 인과를 이해해야 합니다. 복원된 세션 A와 세션 B는 실행 중 쓴 메모리를 공유하지 않으므로 런타임 격리 자체는 서로 섞이지 않습니다. **문제는 공유가 아니라 "동일한 동결 초기값의 복제"**입니다. 스냅숏을 찍기 전에 이미 만들어진 상태는 모든 세션이 똑같은 복사본으로 물려받기 때문에 다섯 가지 버그가 발생할 수 있습니다.

<a href="/assets/images/agentcore-v2-snapshot-cow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Runtime V2 Firecracker 스냅숏과 Copy-on-Write 복원 원리">
  <img src="/assets/images/agentcore-v2-snapshot-cow.png" alt="Runtime V2 스냅숏과 Copy-on-Write 복원 도식. 배포 시 컨테이너가 부팅돼 먼저 GET /ping Healthy를 통과한 뒤 memory 워밍업, VM 불변 스냅숏 동결, disk 워밍업을 거쳐 READY가 되고, 세션 A와 세션 B는 같은 스냅숏에서 CoW로 복원되되 실행 중 쓰기는 격리된다. 오른쪽 상자는 모듈 전역·워밍업 단계에 두어도 안전한 상태(모델 가중치, 읽기 전용 파일, 세션 키 없는 클라이언트)와 핸들러 안에서 새로 만들어야 하는 상태(SourceSid 필요 S3 클라이언트, 난수, 시각, 동적 도구 목록)의 황금 분할을 정리한다." />
</a>

1. **난수 충돌**: 스냅숏 전에 시드된 `random`·`Math.random()`은 모든 세션에서 같은 수열을 냅니다. 토큰·비밀값은 핸들러 안에서 `secrets`·`os.urandom()`으로 만들고, 컨테이너 이미지에는 복원 뒤 자동 재시드하는 AWS-LC나 snapshot-safe OpenSSL을 설치합니다.
2. **얼어붙은 시각**: 모듈 임포트 시점에 잰 시각과 `time.monotonic()` 기준점은 스냅숏 시점에 멈춰 있으므로 경과 시간 측정은 핸들러 안에서 시작합니다.
3. **세션 키가 빠진 AWS 클라이언트**: V2는 세션 자격 증명에 `aws:AgentCoreRuntimeSourceSid`(세션 ID)와 `aws:AgentCoreRuntimeSourceArn` 컨텍스트 키를 붙여 줍니다. 모듈 전역에서 `boto3.client("s3")`를 만들면 스냅숏 시점 자격 증명을 재사용해 이 키가 빠지므로, 세션별 S3 폴더를 제한하는 정책을 쓴다면 핸들러 안에서 새 `boto3.Session().client("s3")`를 만들어야 합니다.
4. **고정 출발 포트 충돌**: 스냅숏 때 열려 있던 소켓이 복원 뒤에도 포트를 점유해 새 바인딩이 실패합니다.
5. **오래된 도구 목록과 브라우저 TLS 상태**: Gateway 도구 목록이나 헤드리스 브라우저는 스냅숏 전에 캐시·기동하지 말고 세션 안에서 조회·생성합니다.

```python
import boto3
from strands import Agent
from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()
bedrock = boto3.client("bedrock-runtime")  # 세션 키 불필요: 스냅숏 전에 만들어 재사용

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
    app.run()  # 컨테이너 환경(DOCKER_CONTAINER 환경 변수 또는 /.dockerenv)에서 0.0.0.0 바인딩
```

### 세션 수명주기, 앱 계약, 그리고 VPC 핵심 요건

컨테이너는 프로토콜별 기본 포트(HTTP·AG-UI `8080`, MCP `8000`, A2A `9000`)를 `0.0.0.0`에 열어야 합니다([서비스 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html)). `/ping` 헬스 체크는 `Healthy` 또는 작업 중임을 뜻하는 `HealthyBusy`를 돌려주며, 응답 후 백그라운드 작업이 남으면 `app.add_async_task()`와 `app.complete_async_task()`로 상태를 알립니다([장기 실행 가이드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html)). 특히 `/ping`의 `time_of_last_update`에 매번 현재 시각을 넣으면 플랫폼이 상태가 계속 바뀌는 것으로 오인해 유휴 타임아웃을 발동하지 못하므로, 상태가 실제로 전환될 때만 갱신해야 합니다. 컨테이너가 4xx·5xx를 반환하면 호출자는 HTTP 424 `RuntimeClientError`를 받으므로 실제 원인은 CloudWatch 로그에서 확인합니다.

<a href="/assets/images/agentcore-runtime-session.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Runtime 세션의 Active·Idle·Stopped 상태 전이">
  <img src="/assets/images/agentcore-runtime-session.png" alt="Runtime 세션 상태 전이 도식. 첫 호출로 Active가 되고 유휴 시 Idle로 전환되며, idleRuntimeSessionTimeout(기본 900초) 초과, maxLifetime(기본 28800초) 도달, StopRuntimeSession 호출, 헬스 체크 실패 시 Stopped로 종료된다. 같은 세션 ID로 재호출하면 V2는 스냅숏에서 새 microVM을 복원하고, 세션 스토리지·EFS·S3 Files는 종료 뒤에도 유지된다." />
</a>

세션이 Stopped가 되면 메모리와 로컬 디스크가 지워집니다. 파일을 이어 쓰려면 세션 스토리지(프리뷰, 1 GB), VPC 모드의 EFS·S3 Files, 또는 V2 전용 S3 버킷 마운트를 붙이고([파일 시스템](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-filesystem-configurations.html)), 대화 상태는 Memory에 둡니다. 운영 배포 시에는 제어 플레인(`bedrock-agentcore-control`)에서 `prod` 같은 커스텀 엔드포인트를 특정 숫자 버전(`"2"`)에 고정해 두고 검증 후 `"3"`으로 옮겨 무중단 전환과 즉시 롤백을 구성합니다([버전과 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html)).

사내 DB나 사설 API에 접근하려면 `networkMode: "VPC"`를 지정합니다([VPC 구성](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)). 실무에서 반드시 맞출 요건은 네 가지입니다. ① 서울 리전은 허용 AZ(`apne2-az1`, `apne2-az2`, `apne2-az3`)의 2개 이상 사설 서브넷을 지정할 것, ② 인터넷 없는 VPC라면 ECR·S3 게이트웨이·CloudWatch Logs와 함께 AgentCore 인터페이스 엔드포인트 3종(`bedrock-agentcore`, `bedrock-agentcore-control`, `bedrock-agentcore.gateway`)을 둘 것([인터페이스 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/vpc-interface-endpoints.html)), ③ OAuth(JWT) 호출은 IAM 주체가 아니므로 엔드포인트 정책 Principal을 `*`로 열어 둘 것, ④ 2026년 6월 30일부터 필수인 `metadataConfiguration.requireMMDSV2: true`와 최소 권한 실행 역할을 적용할 것([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)).

## 3. 관리형 루프: Harness 내부 상태 머신과 운영 가드레일

주문 지원 에이전트(`order_support`)가 단일 모델로 도구를 골라 쓰는 구조라면, 컨테이너와 Strands 루프를 직접 유지하는 대신 **AgentCore Harness**에 맡길 수 있습니다([Harness 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html)). Harness는 Runtime V2 microVM 위에서 Strands 기반 에이전트 루프를 설정 필드만으로 구동하며 서울 리전에서도 쓸 수 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).

### 관리형 루프 상태 머신, 라이프사이클 훅, 인라인 사람 승인

Harness 내부는 다섯 단계 상태 머신으로 순환합니다. 요청이 들어오면 `before_invocation` 훅을 거쳐 문맥 정리(`truncation`)와 스킬 지연 로딩(메타데이터 먼저 적재, 필요 시 본문 로딩, [스킬](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-skills.html))을 준비한 뒤 모델을 부릅니다. Bedrock 모델은 프롬프트 캐싱이 자동 적용되고, OpenAI·Gemini·LiteLLM 제공자도 설정으로 연결할 수 있습니다([모델과 지침](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-models.html)).

<a href="/assets/images/agentcore-harness-loop.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore Harness 관리형 루프 상태 머신과 4개 라이프사이클 훅, 인라인 승인 흐름">
  <img src="/assets/images/agentcore-harness-loop.png" alt="AgentCore Harness 상태 머신 도식. InvokeHarness 요청이 Hook 1(before_invocation), 문맥 정리와 스킬 지연 로딩, 모델 호출 루프를 거친다. 모델이 도구를 요청하면 경로 A(내장·Gateway·원격 MCP·Browser·Code Interpreter·Connections)는 Hook 2(before_tool_call), 실행, Hook 3(after_tool_call)을 거쳐 루프로 돌아가고, 경로 B(inline_function)는 Hook 2 실행 뒤 stopReason: tool_use로 스트림을 멈춰 클라이언트가 사람 승인을 받아 같은 세션 ID로 toolResult를 보내면 Hook 3을 거쳐 재개한다. 종료 시 Hook 4(after_invocation)가 호출된다." />
</a>

도구 호출은 두 갈래로 나뉘며, 양쪽 모두 `before_tool_call`(동기 Lambda `deny` 시 해당 호출만 건너뛰고 루프 계속)과 `after_tool_call`(`deny` 시 결과를 남기고 `hook_stopped`로 즉시 중단) 훅을 거칩니다([라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-lifecycle-hooks.html)). 내장 도구·Gateway·원격 MCP·Browser·Code Interpreter·Connections는 Harness가 직접 실행합니다. 반대로 환불 승인(`@approve_refund`)처럼 사람의 확인이 필요한 동작은 `inline_function`으로 선언합니다. 모델이 이 함수를 고르면 `before_tool_call` 실행 뒤 스트림이 `stopReason: tool_use`로 멈추고, 클라이언트가 승인 UI를 띄워 결과를 받은 뒤 같은 `runtimeSessionId`로 `toolResult` 블록을 보내면 `after_tool_call`을 거쳐 루프가 이어집니다. 호출자가 임의로 `toolUse` 블록을 끼워 보내는 위조 요청은 Harness 서버가 거부합니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).

### 운영에서 반드시 고정할 설정과 네 가지 보안 경계

Harness를 프로덕션에 올릴 때 기본값을 비워 두면 생성 경로에 따라 모델(`agentcore harness create`/API 기본 `global.anthropic.claude-opus-5` vs `agentcore add harness` CLI 템플릿 `global.anthropic.claude-sonnet-5-5`)과 문맥 정리 전략(`summarization` vs `sliding_window`)이 달라지며, 반복 한도(`maxIterations=75`)와 타임아웃(`timeoutSeconds=3600`)도 넓게 열립니다. 또한 `allowedTools`를 비우거나 `["*"]`로 두면 `shell`·`write`·`edit`까지 모두 열리고 내장 도구 정의만으로 요청마다 입력 토큰 약 3,000개가 추가됩니다([도구](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html)). 아래처럼 모델·도구·문맥·한도를 명시해 고정해야 합니다.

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
        {"type": "inline_function", "name": "approve_refund",
         "config": {"inlineFunction": {
             "description": "Ask a human to approve a refund.",
             "inputSchema": {"type": "object",
                             "properties": {"orderId": {"type": "string"}},
                             "required": ["orderId"]}}}},
    ],
    allowedTools=["read", "@refunds", "@approve_refund"],
    truncation={"strategy": "sliding_window",
                "config": {"slidingWindow": {"messagesCount": 30}}},
    maxIterations=30,
    timeoutSeconds=900,
)
```

운영 보안에서 놓치기 쉬운 경계가 네 가지 있습니다. ① `allowedTools`는 모델이 부르는 도구만 막고 별도 셸 API(`InvokeAgentRuntimeCommand`)는 막지 못하므로 IAM에서 따로 제외해야 합니다. ② `InvokeHarness`는 요청 스키마만 검사하므로, 신뢰할 수 없는 호출자 입력에서 `model`(`additionalParams`·`modelId`·`apiBase`), `skills`(임의 S3·Git 경로), `tools`(원격 MCP SSRF) 세 필드는 반드시 앱 계층이 차단해야 합니다. ③ SigV4 호출에서는 사용자 신원이 하위 도구로 전파되지 않으므로 사용자별 OAuth·OBO 토큰 교환은 JWT 인증에서만 성립합니다. ④ `memory`를 비우면 관리형 Memory가 자동 생성돼 `DeleteHarness` 시 함께 삭제되므로([Harness 메모리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html)), 장기 운영이라면 별도 Memory ARN을 연결합니다.

나중에 커스텀 루프가 필요해지면 `agentcore export harness`로 Strands 기반 Runtime 프로젝트로 내보낼 수 있습니다([코드로 내보내기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html)). 다만 Gateway·Browser·Code Interpreter·AWS 스킬·관리형 Memory는 수작업 재연결 목록(`EXPORT_NOTES.md`)으로 남고 경로(path) 스킬을 쓴 Harness는 내보내기가 거부되므로, 초기 선택 시 이식성 범위도 함께 감안해야 합니다.

## 4. 신원과 신뢰 경계: Identity(WAT, M2M · OBO · 3LO)

`order_support` 에이전트가 직원을 대신해 사내 환불 API나 Google Drive 문서를 읽을 때 공용 API 키를 박아 두면 모든 직원이 남의 문서를 보게 됩니다. AgentCore Identity는 **인바운드 인증**(누가 에이전트를 불렀는가)과 **아웃바운드 인증**(확인된 `에이전트 × 사용자` 조합의 외부 OAuth 토큰·API 키를 꺼내는 토큰 볼트) 두 축으로 이 문제를 풉니다([Identity 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity.html)).

### 왜 JWT를 받았는데도 WAT(워크로드 액세스 토큰)로 한 번 더 감싸는가

인바운드 JWT가 들어오면 Runtime이 서명과 만료를 검증한 뒤 `iss`·`sub`와 에이전트의 **워크로드 신원**을 하나로 묶어 AWS가 서명한 불투명 토큰인 **WAT(Workload Access Token)**를 발급해 요청 헤더로 넘깁니다([WAT](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).

이렇게 중간 토큰을 두는 이유는 **이중 바인딩과 위조 차단**입니다. 첫째, 서비스에 연결된 워크로드 신원은 에이전트 코드가 직접 WAT를 찍어 내려 하면 오류로 막히므로, 실행 역할만 탈취해도 다른 직원의 WAT를 위조할 수 없습니다. 둘째, 토큰 볼트가 `에이전트 신원 + 사용자 신원` 쌍으로 토큰을 격리하므로 다른 에이전트가 같은 사용자의 토큰을 가로채 재사용할 수 없습니다.

<a href="/assets/images/agentcore-identity-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 사용자 JWT에서 WAT를 거쳐 아웃바운드 OAuth 토큰을 받는 흐름">
  <img src="/assets/images/agentcore-identity-flow.png" alt="사용자 JWT에서 아웃바운드 OAuth 토큰까지의 흐름. Runtime이 JWT를 검증해 WAT를 발급하면 SDK 데코레이터가 GetResourceOauth2Token을 호출한다. IAM이 워크로드 신원과 제공자 ARN 조합을 검사한 뒤 토큰 볼트가 토큰을 돌려주고, 없으면 authorizationUrl을 전달해 5초 간격으로 최대 600초 폴링하며 사용자 동의와 CompleteResourceTokenAuth 완료를 기다린다." />
</a>

### M2M · OBO · 3LO 선택 기준과 3LO 세션 바인딩

에이전트 코드는 `@requires_access_token`(OAuth2), `@requires_api_key`(API 키), `@requires_iam_access_token`(AWS STS 웹 신원 JWT) 데코레이터로 자격 증명을 받습니다. 세 가지 OAuth 흐름의 선택 기준은 명확합니다.

| `auth_flow` | OAuth 방식 | 언제 고르는가 | 전제 조건 |
|---|---|---|---|
| `M2M` | 클라이언트 자격 증명(2LO) | 사용자 개입 없는 서버 간·배치 권한 호출 | 서비스 계정 자격 증명 |
| `ON_BEHALF_OF_TOKEN_EXCHANGE` | OBO 토큰 교환([OBO](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/on-behalf-of-token-exchange.html)) | 사내 SSO 환경에서 추가 동의 없이 하위 서비스 토큰 발급 | JWT 인바운드 필수(SigV4 불가), IdP 토큰 교환 지원 |
| `USER_FEDERATION` | 인가 코드 그랜트(3LO) | Google Drive·Slack 등 외부 SaaS에 사용자의 명시적 동의 필요 | 앱 HTTPS 콜백(세션 바인딩) 또는 JWT Gateway Consent Portal |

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

3LO에서 핵심 보안 장치는 **세션 바인딩**입니다([세션 바인딩](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html)). 만약 직원 A가 받은 인가 URL을 실수로 직원 B에게 전달하고 B가 동의하면, A의 에이전트가 B의 Google Drive에 접근하는 교차 사용자 피싱이 발생합니다. AgentCore Identity는 동의 직후 브라우저를 앱의 등록된 HTTPS 콜백으로 돌려보내고, 앱이 **현재 로그인한 사용자 == 인가를 시작한 사용자**를 확인한 뒤 `CompleteResourceTokenAuth`를 불러야만 토큰을 볼트에 저장합니다.

### 반드시 잠가야 할 두 가지 IAM 경계

토큰 볼트는 에이전트+사용자 조합을 격리하지만, **같은 AWS 계정 안에서 어느 에이전트가 어느 자격 증명 제공자를 호출할 수 있는지는 플랫폼이 자동으로 묶지 않습니다**([제공자 접근 범위](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html)). 실행 역할에 `GetResourceOauth2Token`을 `*`로 열어 두면 `order_support` 에이전트가 재무 팀용 제공자까지 호출할 수 있으므로, 아래처럼 워크로드 신원과 제공자 ARN을 명시해야 합니다.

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

둘째, SigV4 호출에서 문자열 헤더로 사용자를 넘기는 `GetWorkloadAccessTokenForUserId`·`InvokeAgentRuntimeForUser` 경로는 플랫폼이 사용자 ID를 검증하지 않습니다. JWT 인바운드를 쓰는 환경이라면 이 두 액션을 명시적으로 Deny해야 합니다. 또한 AWS 서비스 내부 호출에서 에이전트를 구분해야 한다면 V2·Instances 프리뷰인 IAM 에이전트·워크로드 신원(`aws:OriginIdentity/Subject` 및 CloudTrail `userIdentity.onBehalfOf`, [에이전트·워크로드 신원](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agent-workload-identity.html))을 검토합니다.

## 5. 도구 관문과 결정론적 통제: Gateway, Policy(Cedar·Dogwood), 관리형 검색

에이전트에 Lambda, 사내 REST API, 외부 MCP 서버가 늘어날수록 인증·재시도·권한 분기가 에이전트 코드 안에 뒤엉킵니다. **Gateway**는 이 백엔드들을 가상 MCP·HTTP 엔드포인트 하나로 묶고, **Policy**는 그 출입구를 지나는 호출마다 Dogwood·Cedar 정책으로 허용 여부를 판정합니다.

<a href="/assets/images/agentcore-gateway-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Gateway를 지나는 도구 호출의 순서와 인터셉터 우회 경로">
  <img src="/assets/images/agentcore-gateway-flow.png" alt="Gateway 도구 호출 순서. 에이전트 요청이 인바운드 인증, REQUEST 인터셉터, Dogwood·Cedar 정책 엔진, 프로토콜 변환과 아웃바운드 인증을 거쳐 MCP·HTTP·추론 타깃에 닿고, 응답은 RESPONSE 인터셉터를 지나 돌아온다. REQUEST 인터셉터가 transformedGatewayResponse를 반환하면 정책 엔진과 타깃 호출을 건너뛴다." />
</a>

### MCP 가상화(Projection) 원리와 인터셉터 주의점

Gateway의 핵심 가치는 **프로토콜 투영(Projection)**입니다. Lambda 함수 스키마, API Gateway REST, OpenAPI 명세, Smithy 모델, 원격 MCP 서버, 내장 커넥터를 모두 `${target_name}___${tool_name}` 이름 규칙의 단일 가상 MCP 서버(`tools/list`, `tools/call`)로 통합합니다([지원 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-supported-targets.html)). 덕분에 에이전트는 스트리밍 HTTP MCP 클라이언트 하나만 붙이면 되고, 도구가 수백 개로 늘어나면 시맨틱 검색(`x_amz_bedrock_agentcore_search`, 분당 25건 고정 한도 vs `tools/call` 2,000 TPS)으로 필요한 도구만 골라 옵니다([시맨틱 검색](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-semantic-search.html)). HTTP 타깃(Runtime 에이전트·A2A·패스스루)과 추론 타깃(Bedrock·OpenAI·Anthropic 라우팅)도 같은 관문에 얹을 수 있습니다.

아웃바운드 인증은 서비스 역할, 호출자 IAM(FAS), OAuth(2LO·3LO·토큰 교환), API 키, JWT-SVID(프리뷰)를 타깃 유형에 맞게 지원합니다([아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-outbound-auth.html)). 이때 운영에서 꼭 챙길 경계가 셋 있습니다. ① `REQUEST` 인터셉터 Lambda가 `transformedGatewayResponse`를 직접 돌려주면 **정책 엔진과 타깃 호출을 모두 건너뛰므로** 인터셉터 코드도 정책과 같은 수준으로 감사해야 합니다([인터셉터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors.html)). ② Runtime을 Gateway 뒤 HTTP 타깃으로 묶었다면 Runtime이 지정된 Gateway 호출만 받도록 잠가 직접 호출 우회를 막아야 합니다([Runtime 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-http-runtime.html)). ③ 사용자 지정 속도 제한(`CreateGatewayRateLimit`)은 일시 오류 시 통과(fail open)한다는 점을 감안합니다.

### 왜 프롬프트 가드레일이 아니라 인프라 계층 Policy(Cedar·Dogwood)인가

"시스템 프롬프트에 '1,000달러 이상 환불은 승인 없이 실행하지 마'라고 적어 두면 안 되나?"라는 질문이 자주 나옵니다. 세 방어 계층의 성격을 비교하면 답이 분명해집니다.

| 방어 계층 | 평가 방식 | 프롬프트 주입 내성 | 강점과 한계 |
|---|---|---|---|
| **시스템 프롬프트 지시** | 확률적(LLM 판단) | 취약 | 구현은 즉각적이나 문맥 오염 시 우회 가능 |
| **모델 입출력 가드레일** | 분류기·규칙(콘텐츠 검사) | 중간 | 유해 표현·PII 차단에는 강하나, 도구 인수 수치·선행 승인 순서 보장은 불가 |
| **Gateway Policy (Cedar·Dogwood)** | **결정론적(모델 바깥 인가)** | **높음** | 기본 거부(`default-deny`)·`forbid` 우선·자동 추론 검증으로 생성 시점에 버그 정책 차단 |

Policy는 Gateway를 지나는 도구 호출을 `principal`(JWT `sub` 또는 IAM 주체), `action`(`RefundTool___process_refund`), `resource`(Gateway ARN), `context`(도구 인수 `context.input.amount`) 네 요소로 바꿔 평가합니다([Policy 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html)). 특히 Dogwood의 시간 조건(`when temporal`)은 모델이 "승인을 받았다고 기억하는지"가 아니라 **인프라 이벤트 로그에 선행 도구의 실제 허용 응답이 기록됐는지**를 검증합니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html)).

Cedar·Dogwood에서는 여러 `permit` 정책이 논리합(OR)으로 평가되고 `forbid`가 항상 `permit`보다 우선합니다. 따라서 "승인 기록 존재"와 "금액 1,000달러 미만" 두 조건을 모두 만족해야 통과시키려면 `permit` 둘을 나란히 두면 안 됩니다(미승인 500달러 환불이나 승인된 5,000달러 환불이 각각 한쪽 `permit`으로 통과함). 또한 Dogwood 시간 정책은 Gateway를 경유해 실행된 도구의 응답 이력을 참조하므로, 클라이언트에서 실행되는 Harness `inline_function`과 달리 승인 동작 자체도 Gateway 도구(`RefundTool___approve_refund`)로 노출돼야 합니다. 아래처럼 ① 선행 승인 도구 자체를 기본 거부에서 열어 주는 `permit`, ② 1시간 내 승인 응답이 기록된 경우에만 `process_refund`를 여는 `permit when temporal`, ③ 1,000달러 이상은 무조건 막는 `forbid` 세 정책을 조합합니다.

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

운영 적용 시에는 반드시 `LOG_ONLY` 모드로 로그를 먼저 검증한 뒤 `ENFORCE`/`ACTIVE`로 전환합니다([시행 모드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-enforcement-modes.html)). 실무에서 가장 조심할 IAM 권한은 `bedrock-agentcore:UpdateGateway`입니다. 이 권한만 있으면 `ENFORCE`를 `LOG_ONLY`로 끄거나 정책 엔진을 떼어 낼 수 있으므로 극소수 관리자 역할로 묶어야 합니다. 또한 시간 정책은 매 요청에 `x-amzn-bedrock-agentcore-policy-session-id` 헤더와 Gateway 실행 역할의 `bedrock-agentcore:GetWorkloadAccessToken` 권한이 필요하며, MCP `prompts`/`resources`는 Policy 평가 대상이 아니고 Runtime HTTP 타깃은 단일 action으로만 평가하므로 에이전트 내부 도구 호출은 별도 MCP Gateway 정책으로 잡아야 합니다.

### 관리형 검색 커넥터: Web Search와 Managed KB(서울 미지원)

Gateway 내장 커넥터로 붙는 **Web Search**([Web Search Tool](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html))와 **Managed KB**([Managed KB 커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-managed-kb.html))는 AWS가 색인과 RAG 파이프라인을 대신 운영합니다(2026년 12월 기준 서울 미지원; 도쿄·싱가포르·미국 리전 활용).

두 커넥터의 보안 경계는 명확합니다. Web Search에서는 관리자가 타깃에 설정한 도메인 허용·차단 목록을 에이전트 요청 필터가 넓힐 수 없으므로 금지 도메인은 반드시 타깃 수준에 둡니다. Managed KB의 문서 ACL 필터는 **전달받은 `userContext` 이메일을 그대로 믿고 거르므로 유일한 보안 경계가 아닙니다**([ACL 인식 검색](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-acl.html)). `userContext`는 모델이 채우게 두지 말고 인증된 호출 애플리케이션 코드가 직접 주입해야 합니다.

## 6. 상태와 기억: Memory의 3단계 비동기 파이프라인과 격리 설계

직원이 *"아까 조회한 #35476 주문, 늘 하던 대로 요약표 형식으로 뽑아 줘"*라고 물었을 때, "아까 조회한 #35476"은 지금 대화의 **단기 기억**이고 "늘 하던 대로 요약표 형식"은 과거 대화에서 뽑아 둔 **장기 기억**입니다.

AgentCore Memory(서울 지원)는 원본 대화를 불변 이벤트(`CreateEvent`)로 저장하는 단기 기억과, 설정해 둔 전략(strategy)에 따라 백그라운드 LLM이 사실·선호·요약·교훈을 추출하는 장기 기억 레코드 두 층으로 움직입니다([메모리 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-strategies.html)).

<a href="/assets/images/agentcore-memory-pipeline.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore Memory 단기 이벤트에서 비동기 장기 기억 추출까지의 파이프라인">
  <img src="/assets/images/agentcore-memory-pipeline.png" alt="AgentCore Memory 파이프라인 도식. 1단계 단기 이벤트(conversational, JSON, blob) 또는 IngestData가 들어오면, 전략이 1개 이상 설정된 경우에만 비동기 백그라운드 파이프라인(2단계 Extraction, 3단계 Consolidation, 4단계 Episodic Reflection)이 돈다. 결과는 네임스페이스별 장기 저장소에 기록되고, 다음 턴에서 단기 기억은 get_last_k_turns로 즉시 읽고 장기 기억은 RetrieveMemoryRecords로 시맨틱 검색한다." />
</a>

### 단기 기억에서 3단계 비동기 장기 추출까지

단기 이벤트는 `actorId`와 `sessionId`로 묶이며 수정할 수 없습니다(`conversational`, `JSON`, 단기 전용 `blob` 세 유형). 과금 체계에 **이벤트당 최소 12 KB 바닥**이 있으므로, 짧은 메시지마다 호출하지 말고 **턴 단위로 묶어 저장하면 비용을 크게 줄일 수 있습니다**(예: 2 KB 100만 건 대신 10 KB 20만 건으로 묶으면 이벤트 과금량이 5분의 1로 감소, [요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 단기 저장·분기가 필요 없는 배치 적재라면 `IngestData`로 단기 저장소를 건너뛰어 추출 파이프라인에 바로 넣을 수 있고, 생성된 장기 레코드 변경은 선택적으로 Kinesis 스트림으로 내보낼 수 있습니다.

장기 기억은 전략이 하나 이상 설정됐을 때만 백그라운드에서 세 단계를 거쳐 만들어집니다([내장 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-strategies.html)).

1. **추출(Extraction)**: 대화형·JSON 이벤트에서 후보 사실·선호·요약을 뽑습니다(`blob`과 `extractionMode="SKIP"`은 제외되며, 시맨틱 전략은 `TOOL` 페이로드를 건너뜁니다).
2. **통합(Consolidation)**: 새로 뽑은 후보를 기존 레코드와 대조해 신규 생성, 중복 병합, 충돌 갱신을 수행합니다. `extractionConfig` 오류가 있어도 `CreateEvent` 자체는 성공하므로 추출 실패는 CloudWatch vended logs에서 감시해야 합니다.
3. **에피소드·성찰(Episodes & Reflection, 에피소드 전략 전용)**: 단일 세션 안에서 완료된 에피소드를 자동 감지해 XML(`<situation>`, `<intent>`, `<assessment>`, `<justification>`)로 기록하고, 여러 에피소드를 가로질러 재사용할 교훈(reflection)을 합성합니다.

| 내장 전략 | 추출 대상 | 기본 범위 | 실무 쓰임새 |
|---|---|---|---|
| **시맨틱(Semantic)** | 개별 사실(JSON) | 액터 단위 | 주문·고객·프로젝트 사실 기억(`TOOL` 결과 제외) |
| **사용자 선호(User Preference)** | 말투·형식·취향 | 액터 단위 | "요약표 먼저, 경어체" 같은 개인화 선호 |
| **요약(Summary)** | 세션 대화 요약 | 세션 단위 | 긴 상담 세션의 빠른 재진입 맥락 |
| **에피소드(Episodic)** | 에피소드(XML) + 교차 성찰 | 단일 세션(에피소드) · 교차 세션(성찰) | 반복 문제 해결 패턴과 성공·실패 교훈 축적 |

비동기 추출에는 완료 SLA가 보장되지 않으므로 방금 나눈 말은 반드시 단기 기억(`get_last_k_turns`)에서 읽어야 합니다. 전략은 내장, 내장+재정의(모델·프롬프트 교체, 서울 내 추론 유지 시 필수), 자체 관리(SNS·S3 위임) 중 고릅니다. 장기 레코드는 기본 무제한 보관이라 `recordExpiryDurationDays`(최소 31일, [레코드 TTL](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-record-ttl.html))를 지정하고, 선택적으로 KMS CMK로 저장 데이터를 암호화하되 불필요한 민감 정보는 이벤트 메타데이터에 넣지 않는 편이 안전합니다. 사용자가 이전 질문을 수정해 다른 대화를 탐색할 때는 `branch`(`rootEventId`)로 불변 이벤트 줄을 분기할 수 있습니다([이벤트 분기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html#short-term-event-branching)).

### `order_support` 네임스페이스 연동과 두 가지 주요 보안 함정

Strands Agents에서는 `AgentCoreMemorySessionManager`가 이벤트 저장과 장기 기억 검색·주입을 자동 처리합니다. 이때 검색 경로 키는 실제 메모리에 선언한 `namespaceTemplates` 및 `GetMemory` 출력값과 정확히 맞춰야 합니다.

```python
from strands import Agent
from bedrock_agentcore.memory.integrations.strands.config import (
    AgentCoreMemoryConfig, RetrievalConfig,
)
from bedrock_agentcore.memory.integrations.strands.session_manager import (
    AgentCoreMemorySessionManager,
)

def build_order_support_agent(session_id: str, verified_actor_id: str):
    # 메모리에 선언한 네임스페이스 템플릿과 정확히 일치시킴
    retrieval_config = {
        f"/users/{verified_actor_id}/preferences/": RetrievalConfig(top_k=3, relevance_score=0.5),
        f"/summaries/{verified_actor_id}/{session_id}/": RetrievalConfig(top_k=3, relevance_score=0.5),
    }
    session_manager = AgentCoreMemorySessionManager(
        AgentCoreMemoryConfig(
            memory_id=ORDER_SUPPORT_MEMORY_ID,
            session_id=session_id,
            actor_id=verified_actor_id,  # 반드시 검증된 JWT sub 등에서 추출
            retrieval_config=retrieval_config,
        ),
        region_name="ap-northeast-2",
    )
    return Agent(model=load_model(), session_manager=session_manager,
                 system_prompt="You help support staff look up and summarize refunds.")
```

Memory 운영에서 절대 놓치면 안 되는 보안 함정이 둘 있습니다.

1. **`default-user` 공유 함정**: SDK `RequestContext`에는 `user_id` 속성이 없으므로 `getattr(context, 'user_id', 'default-user')` 패턴을 그대로 쓰면 모든 직원이 하나의 기억을 공유합니다. 반드시 검증된 JWT에서 `actor_id`를 꺼내 넣어야 합니다.
2. **IAM `Null` 네임스페이스 우회**: Memory는 요청에 네임스페이스가 있을 때만 `bedrock-agentcore:namespace` 조건 키를 넣습니다. `StringLike` Deny만 걸면 네임스페이스를 생략한 요청이 그대로 통과하므로, `Null: true` 조건 Deny를 반드시 병행해야 합니다. 저장 전 프롬프트 주입·오염 정제 역시 팀 책임입니다([모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/best-practices.html)).

## 7. 격리 작업대, 품질 폐쇄 루프, 그리고 조직 확장 모듈

### 격리 실행 작업대: Code Interpreter와 Browser

`order_support`가 환불 내역 CSV를 파이썬으로 집계하거나 API가 없는 사내 레거시 웹 화면을 확인해야 할 때 쓰는 두 관리형 작업대(모두 서울 지원)입니다. 둘 다 세션별 microVM을 띄워 부팅부터 종료까지 vCPU·메모리 사용량(I/O 대기 CPU 무료; Code Interpreter 메모리는 누적 피크 기준)으로 과금되므로 다 쓴 세션은 명시적으로 종료해야 합니다.

- **Code Interpreter (`SANDBOX`의 네트워크 한계)**: Python·JavaScript·TypeScript를 세션별 2 vCPU·8 GB 환경에서 실행합니다([개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html)). 핵심 보안 사실은 `SANDBOX` 모드가 완전한 에어갭이 아니라는 점입니다. 2026년 3월 Cloud Security Alliance 연구 노트([CSA 연구 노트](https://labs.cloudsecurityalliance.org/research/csa-research-note-ai-sandbox-dns-exfiltration-bedrock-langsm))는 S3 작업용 외부 DNS 질의 경로로 CSV 프롬프트 주입 데이터를 유출할 수 있음을 보였고, 이후 AWS도 문서를 "제한된 외부 네트워크 접근"으로 수정했습니다. 따라서 민감 데이터 분석이나 EFS·S3 Files 마운트는 반드시 `VPC` 모드에서 DNS·송신 필터와 함께 써야 합니다([VPC 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html)).
- **Browser (Playwright CDP, Live View, 남는 데이터)**: SigV4 서명 Chrome DevTools Protocol(CDP) WebSocket과 OS 수준 좌표 조작(`InvokeBrowser`)을 제공합니다([세션 관리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-managing-sessions.html)). 에이전트가 보지 않아야 할 로그인 화면은 AWS DCV 기반 **Live View**에서 자동화를 잠시 끄고 사람이 직접 입력합니다([라이브 뷰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-dcv-integration.html)). 세션 종료 후에도 남는 세션 녹화(S3), 인증 쿠키가 담긴 브라우저 프로필, 프록시 비밀(Secrets Manager)은 별도로 접근 권한을 좁히고, 방문 도메인 제한은 Chromium 엔터프라이즈 `managed` 정책으로 강제합니다([엔터프라이즈 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-enterprise-policies.html)). 또한 SDK로 직접 호출하는 Code Interpreter와 Browser는 Gateway Policy를 거치지 않으므로 IAM·VPC·엔터프라이즈 정책으로 경계를 잡습니다.

### 품질 개선 폐쇄 루프: Observability → Evaluations → Optimization

운영 중 *"어제보다 환불 요약표 누락이 늘었는데 왜 그럴까?"*라는 질문에 답하려면 세 모듈을 하나의 폐쇄 루프로 엮어야 합니다. 모든 출발점은 CloudWatch에 쌓인 OpenTelemetry 스팬(`세션 → 트레이스 → 스팬` 3단 계층)입니다([Observability 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html)).

<a href="/assets/images/agentcore-quality-loop.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Observability에서 Evaluations, Optimization과 Gateway A/B 테스트까지의 폐쇄 품질 루프">
  <img src="/assets/images/agentcore-quality-loop.png" alt="품질 개선 폐쇄 루프 도식. 1단계 Observability(ADOT 스팬, Transaction Search, 전용 로그 그룹)에서 2단계 Evaluations(내장·사용자 정의·코드·서드파티 평가기), 3단계 Insights와 추천(FailureAnalysis로 실패 패턴 군집화), 4단계 불변 구성 번들(BeforeModelCallEvent로 재배포 없이 교체), 5단계 Gateway A/B 테스트(W3C baggage 분할, p<0.05 유의성 검증, 승자 전환)로 이어지고 결과가 다시 1단계로 순환한다." />
</a>

`order_support` 사례로 다섯 단계를 따라가면 의존성이 한눈에 들어옵니다.

1. **관찰 기반 확보(선행 조건)**: 계정당 한 번 CloudWatch Transaction Search(트레이스 1% 인덱싱 무료)를 켜고, 컨테이너에 ADOT(`opentelemetry-instrument`)를 넣어 에이전트 전용 로그 그룹(`/aws/bedrock-agentcore/runtimes/<agent_id>-<endpoint_name>`)에 스팬을 쌓습니다([구성 안내](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)). 이 두 설정이 빠지면 온라인 평가와 A/B 테스트가 작동하지 않습니다.
2. **자동 채점(Evaluations)**: Strands·LangGraph·일반 OTel 스팬을 통합 포맷으로 받아 **내장 평가기**(13종 + Skill 2종 + 무-LLM Trajectory 3종 + `Builtin.FailureAnalysis`), **사용자 정의 LLM 평가기**, **결정론적 코드 Lambda 평가기**, **서드파티(DeepEval·AutoEval)**로 채점합니다([Evaluations 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html)). 실행은 실시간 샘플링 **온라인**, CI·장애 조사용 **온디맨드**, 기준선 회귀용 **배치** 세 방식입니다. 서울 리전에서 LLM 기반 내장 평가기와 Insights 추론은 **전역 교차 리전 추론(Global CRIS)**으로 처리되므로(무-LLM Trajectory 3종 제외), 추론을 국내에 묶어야 한다면 사용자 정의 평가기를 써야 합니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-cross-region-inference.html)).
3. **실패 군집화와 추천**: Agent Insight Store를 켜고 `Builtin.FailureAnalysis`를 걸면 실패 트레이스를 자동 군집화하고, 현재 프롬프트·도구 설명과 표본 트레이스를 분석해 개선안을 제안합니다(LLM 생성이므로 사람 검토 필수, [최적화 동작 방식](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-how-it-works.html)).
4. **구성 번들(재배포 없는 교체)**: 프롬프트·모델 ID·도구 설명을 불변 스냅숏으로 버전 관리합니다. 에이전트는 다음 코드처럼 Strands `BeforeModelCallEvent` 훅에서 Gateway가 W3C baggage로 넘긴 번들을 읽어 갈아 끼우므로 컨테이너를 다시 빌드할 필요가 없습니다([번들 A/B 예제](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-config-bundle.html)).
5. **Gateway A/B 테스트와 승자 전환**: Gateway가 세션 ID 기준으로 대조군·처리군 트래픽을 나누고, Optimization A/B 테스트가 온라인 평가 점수를 집계해 변화량과 `p < 0.05` 통계적 유의성을 계산하면 실험을 종료하고 검증된 승자로 트래픽을 전환합니다([A/B 테스트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing.html)). Gateway가 트래픽을 나누므로 Runtime 직접 호출은 실험에 잡히지 않는다는 점에 주의합니다.

```python
from bedrock_agentcore.runtime import BedrockAgentCoreContext
from strands.hooks.events import BeforeModelCallEvent

def dynamic_config_hook(event: BeforeModelCallEvent):
    # Gateway가 W3C baggage로 넘긴 A/B 실험 구성 번들 조회
    config = BedrockAgentCoreContext.get_config_bundle()
    event.agent.system_prompt = config.get("system_prompt", DEFAULT_ORDER_SUPPORT_PROMPT)

agent.hooks.add_callback(BeforeModelCallEvent, dynamic_config_hook)
```

### 조직 확장 모듈 요약: AWS Agent Registry와 AgentCore Payments(서울 미지원)

조직에 에이전트가 수십 개로 늘어나거나 에이전트가 직접 결제를 수행해야 할 때 등장하는 두 선택 모듈입니다(2026년 12월 기준 서울 미지원).

- **AWS Agent Registry**([개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-concepts.html)): 사내 `AGENT`·`MCP`·`SKILL`·`CUSTOM`·`WEB_BOT` 자산을 `DRAFT → PENDING_APPROVAL → APPROVED → DEPRECATED` 승인 절차로 관리하고, 승인된 리비전만 검색·MCP 엔드포인트에 노출합니다. Runtime·Gateway·라벨이 붙은 EKS Deployment 등을 자동 탐지하며, 이상 행동이 포착되면 `QuarantineRegisteredWorkload` 한 번으로 어느 계정이든 새 호출을 차단하고 실행 중 세션을 멈추는 **즉시 격리(킬 스위치)**가 강점입니다(아시아 태평양은 도쿄·시드니 제공).
- **AgentCore Payments**([Payments 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments.html)): x402·MPP 프로토콜(유료 API의 `402 Payment Required` 응답을 지갑 서명 증명으로 결제)과 Amazon Pay·Stripe·PayPal 에이전틱 커머스 수납을 처리합니다. 핵심 철학 역시 **인프라 강제**입니다. 모든 결제는 만료 시간과 `maxSpendAmount`가 걸린 결제 세션 안에서만 일어나고, 한도에 닿으면 모델 판단과 무관하게 인프라가 거절합니다(지갑 키는 외부 제공자가 보관하며 에이전트는 충전 API에 접근 불가; 자원 구매는 싱가포르·시드니 포함 12개 리전, 에이전틱 커머스 수납은 미국·유럽 5개 리전 제공으로 APAC 미지원).

## 8. 한국 프로덕션 적용 체크리스트: 서울 리전, 비용 드라이버, 보안, 7단계 도입

### 서울 리전 지원 현황과 추론 국외 반출 방지 4개 조정점

2026년 12월 기준 [AgentCore 지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)의 서울(`ap-northeast-2`) 현황입니다.

| 모듈 | 서울 지원 | 서울 운영 시 핵심 유의점 |
|---|---|---|
| **Runtime (V1/V2 ARM·x86, Instances)** | 제공 | 새 런타임 기본 V2, VPC 허용 AZ `apne2-az1~az3` |
| **Harness** | 제공 | 기본 모델이 `global.` 프로파일이므로 서울 고정 시 모델 ID 명시 |
| **Identity, Gateway** | 제공 | 시맨틱 도구 검색 포함 |
| **Policy** | 제공 | `when guardrails`에서 Bedrock Guardrails 미지원(서드파티만), 자연어 정책 생성은 APAC 타 리전 처리 가능 |
| **Memory** | 제공 | 내장 추출이 APAC 교차 리전 추론 라우팅 가능([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html)) |
| **Code Interpreter, Browser** | 제공 | 민감 데이터는 `VPC` 모드 권장 |
| **Observability, Evaluations, Optimization** | 제공 | 내장 평가기·Insights는 전역 CRIS(비용 가시성 프리뷰는 미국 3개 리전만) |
| **Web Search, Managed KB, Registry, Payments** | 미제공 | 도쿄(Web Search·Managed KB·Registry), 싱가포르·시드니(Payments) 멀티 리전 구성 필요 |

데이터 저장뿐 아니라 **추론 프롬프트와 출력까지 서울 리전 안에 묶어야 하는 규제 환경**이라면 네 곳을 함께 조정합니다. ① Evaluations는 사용자 정의 평가기 사용 + Insights 끄기, ② Memory는 내장+재정의 전략으로 서울 처리 모델 직접 지정(Harness는 별도 Memory ARN 연결), ③ Policy는 자연어 생성 대신 Cedar·Dogwood 직접 작성, ④ Harness·에이전트 호출은 `global.` 대신 서울 처리가 확인된 모델 ID 명시([전역 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)).

### 통합 비용 드라이버: 예산 감각 잡기

세부 소수점 단가보다 **어떤 구조가 비용을 키우고 줄이는지**를 이해하는 편이 예산 설계에 훨씬 유용합니다([AgentCore 요금](https://aws.amazon.com/bedrock/agentcore/pricing/)).

| 모듈 | 과금 단위 | 실무 비용 드라이버와 절감 레버 |
|---|---|---|
| **Runtime V2 / Code Interpreter / Browser** | vCPU-시간, GB-시간(초 단위) | I/O 대기 중 CPU 미과금, V2는 120초 유휴 메모리 회수. 꾸준한 트래픽은 확약 기준선(`minimumMemoryInMiB`) 할인; 세션형 도구는 명시적 종료 필수 |
| **Runtime Instances** | EC2 시간 + 관리 수수료 | EC2 부분에 Savings Plans·용량 예약 적용 가능(수수료는 미적용) |
| **Harness** | 별도 요금 없음 | 하위 모듈 요금만 부과. 단 `allowedTools: ["*"]`의 ~3,000토큰 오버헤드 주의 |
| **Gateway + Policy** | 호출·검색·색인 / 인가 요청 수 | **Policy 인가 단가가 Gateway 호출료의 5배**(1,000건 기준 호출 $0.005 + 인가 $0.025 = $0.03) |
| **Identity** | 토큰·API 키 요청 수 | Runtime·Gateway 경유는 무료, 외부 직접 호출만 과금 |
| **Memory** | 수집·조회 GB, 장기 레코드·검색 | 단기 이벤트 **12 KB 최소 과금 바닥** → 턴 단위 묶음 저장으로 과금량 대폭 절감(예: 2 KB→10 KB 묶음 시 5분의 1); 장기 레코드 TTL 설정 필수 |
| **Observability · Evaluations · Optimization** | CloudWatch + 평가 오케스트레이션 + 심판 토큰 | Insights·추천·A/B 오케스트레이션 무료. **Evaluations 오케스트레이션 1,000건당 $0.50** + 심판 모델 토큰 + 1% 초과 Transaction Search·도구 페이로드 로그가 주 비용 |

대부분의 프로덕션 에이전트에서는 microVM 컴퓨트 요금보다 **LLM 입출력 토큰, VPC NAT·PrivateLink 엔드포인트, 도구 페이로드가 실리는 CloudWatch Logs, 타 리전 데이터 전송비**가 총비용의 훨씬 큰 비중을 차지합니다.

### 플랫폼 보장 vs 팀 설계 경계와 7단계 도입 로드맵

<a href="/assets/images/agentcore-harness-mapping.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 요청 경로 단계별 플랫폼 보장과 팀 설계 책임의 경계">
  <img src="/assets/images/agentcore-harness-mapping.png" alt="요청 경로 단계별로 플랫폼 보장과 한계를 정리한 표 도식. 인바운드·세션 격리, WAT·토큰 볼트, Gateway Policy 기본 거부, Memory 추출, Observability·Evaluations, Payments 세션 한도 각각에서 플랫폼이 보장하는 범위와 팀이 직접 설정·잠가야 할 책임을 나란히 대비한다." />
</a>

| 점검 영역 | 플랫폼이 보장하는 범위 | 팀이 직접 설계·잠글 영역 |
|---|---|---|
| **세션·실행 역할** | 세션별 microVM 격리, V2 사용자 세션 고정, MMDSv2 | microVM 전체 공유 전제 최소 권한 역할, V1/Instances/SigV4의 사용자-세션 매핑 |
| **신원·토큰 볼트** | Runtime 경유 WAT 발급, 에이전트+사용자 단위 볼트 격리 | 워크로드–제공자 IAM ARN 스코핑, 미검증 `UserId` API 명시적 Deny |
| **관문·정책** | Gateway `tools/call` 기본 거부·`forbid` 우선·자동 추론 검증 | Runtime의 Gateway 전용 호출 잠금, `UpdateGateway` 권한 극소화, 인터셉터 감사 |
| **기억·샌드박스** | 네임스페이스 조건 키·CMK 지원, 세션 격리 | `actorId` JWT 추출, `Null` 네임스페이스 Deny, 장기 TTL, Code Interpreter `VPC` 모드 |
| **관찰·평가** | OTel 스팬 수집, 온라인·배치 평가, A/B 통계 판정 | Transaction Search·전용 로그 그룹, 로그 접근 통제, 서울 추론 거버넌스 조정 |

모듈 간 의존성(평가·A/B 테스트가 전용 로그 그룹과 Gateway에 의존)에 맞춘 가장 안전한 도입 순서는 다음 7단계입니다.

1. **실행 방식 결정**: 단일 모델·도구 루프는 Harness(모델·문맥·`allowedTools` 고정)를, 커스텀 프레임워크·그래프 워크플로·양방향 스트리밍은 Runtime을 고릅니다.
2. **CLI 배포와 최소 권한 감사**: `agentcore build`로 합성된 CDK 템플릿을 검토해 실행 역할을 최소 권한으로 교체합니다.
3. **관찰 먼저 켜기**: Transaction Search를 활성화하고 에이전트 전용 로그 그룹에 스팬이 쌓이는지 확인합니다.
4. **신원 고정**: JWT 인바운드(discovery URL·audience·client)를 설정하고 외부 자격 증명을 Identity 제공자로 옮긴 뒤 워크로드–제공자 IAM 범위를 좁힙니다.
5. **Gateway + Policy 구축**: 엔진과 정책 모두 `LOG_ONLY`로 검증한 뒤 `ENFORCE`/`ACTIVE`로 전환하고 Runtime은 Gateway 전용 호출로 잠급니다.
6. **Memory 구성**: 전략을 명시하고 장기 레코드 만료 기간(최소 31일)과 `Null` 네임스페이스 Deny를 추가합니다.
7. **평가·실험 루프 가동**: 배치 평가 기준선을 잡은 뒤 온라인 평가 샘플링을 켜고, 프롬프트·모델 변경마다 구성 번들 A/B 테스트로 검증합니다.

모든 팀이 AgentCore 전체를 한꺼번에 들일 필요는 없습니다. 이미 EKS·ECS 위에 자체 세션 격리와 게이트웨이를 운영 중이라면 Memory, Browser, Code Interpreter, Evaluations처럼 부족한 모듈만 골라 붙이는 편이 합리적입니다. 반대로 AWS 위에서 에이전트 운영 인프라를 처음 세운다면 서울 리전에서 Runtime(또는 Harness)·Identity·Gateway와 Policy·Memory·Observability를 핵심 축으로 잡고, Web Search·Managed KB·Registry·Payments가 필수라면 설계 초기부터 도쿄·싱가포르 멀티 리전 경계를 함께 설계해 두어야 뒤늦은 재작업을 막을 수 있습니다.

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
