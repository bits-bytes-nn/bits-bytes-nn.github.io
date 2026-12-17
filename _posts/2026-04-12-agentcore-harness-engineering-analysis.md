---
layout: post
title: "Amazon Bedrock AgentCore 기술 가이드: Runtime과 Harness부터 Identity, Gateway, Memory까지"
subtitle: "모듈마다 무엇을 하고 어떻게 돌아가며, 플랫폼이 보장하는 것과 팀이 설계할 것은 무엇인가"
seo_title: "Amazon Bedrock AgentCore 기술 가이드: 동작 원리와 모범 사례"
description: >-
  Amazon Bedrock AgentCore의 Runtime, Harness, Identity, Gateway와 Policy, Memory, 도구 모듈을 문서와 SDK 코드로
  쉽게 풀어 사용법과 내부 동작, 서울 리전과 비용, 모범 사례를 정리합니다.
date: 2026-04-12 12:00:00
modified: 2026-12-16
categories: ["Tech Guides", "Agentic-AI"]
tags: ["AgentCore", "Amazon-Bedrock", "Agentic-AI", "AgentCore-Runtime", "AgentCore-Harness", "Model-Context-Protocol", "Cedar-Policy", "Agent-Identity", "Agent-Memory"]
cover: /assets/images/agentic-ai.jpg
redirect_from:
  - /insights/agentic-ai/2026/04/12/agentcore-harness-engineering-analysis.html
  - /tech-guides/agentic-ai/2026/10/23/strands-agents-sdk-the-agent-loop-hooks-and-production-controls.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있으며, 이 글의 해석과 평가는 AWS의 공식 입장이 아닌 개인 의견입니다.*

## TL;DR

- Amazon Bedrock AgentCore는 모델 호출 루프 바깥에 필요한 운영 인프라(세션 격리, 신원, 도구 관문, 정책, 기억, 관찰·평가)를 독립 모듈로 나눠 제공합니다. 핵심은 "플랫폼이 자동으로 막아 주는 경계"와 "팀이 직접 설정·설계해야 할 영역"을 구분해 조합하는 데 있으며, 2026년 6월 GA된 Harness를 쓰면 에이전트 루프 자체도 관리형으로 맡길 수 있습니다.
- Runtime은 포트·경로(`/invocations`, `/ping`)·헬스 체크 계약만 맞추면 프레임워크에 상관없이 세션별 microVM(경량 가상 머신)을 띄워 줍니다. 2026년 11월부터 새 런타임의 기본값인 플랫폼 V2는 초기화 직후 스냅숏을 복원해 세션을 시작하므로, 난수·시각·세션 자격 증명을 쓰는 SDK 클라이언트는 반드시 요청 핸들러 안에서 만들어야 합니다.
- Harness는 설정 필드만으로 모델·도구·메모리를 연결합니다. 다만 서비스 기본 모델·프롬프트·문맥 정리 전략은 예고 없이 바뀔 수 있고 `allowedTools: ["*"]`는 셸과 파일 쓰기 도구까지 열므로, 운영에서는 값을 명시해 고정하고 신뢰하지 않는 호출자의 `InvokeHarness` 입력(`additionalParams`, `skills`, `tools`)은 앱에서 걸러야 합니다.
- 플랫폼의 보안 보장은 각 모듈의 전제 조건 안에서만 작동합니다. 세션 고정은 V2 microVM에서만 켜지고, 토큰 볼트는 에이전트·사용자 조합을 격리하지만 같은 계정에서 어느 에이전트가 어느 자격 증명 제공자를 부를지는 IAM으로 좁혀야 합니다. Policy는 Gateway를 지나는 호출만 평가하므로 런타임 직접 호출 경로도 함께 닫아야 합니다.
- 2026년 12월 기준 서울 리전에서는 Registry, Web Search, Payments, Managed KB를 뺀 모든 모듈을 쓸 수 있으며, Policy 안의 Bedrock Guardrails 검사만 빠져 있습니다. 어느 리전이든 최소 권한 역할, 정책, 평가 기준은 팀이 직접 설계해야 합니다.

## 1. 왜 에이전트 인프라가 따로 필요한가: 모듈 지도와 요청 하나의 흐름

로컬 노트북에서 LLM에 도구 두세 개를 붙여 에이전트 프로토타입을 돌리는 일은 반나절이면 끝납니다. 그런데 이 에이전트를 사내 직원이나 고객 앞에 올리려 하면 완전히 다른 문제들이 한꺼번에 쏟아집니다.

- 사용자 A의 대화 파일이나 파이썬 실행 결과가 사용자 B와 섞이지 않게 어떻게 격리할 것인가
- 직원마다 다른 Google Drive나 사내 환불 API 토큰을 모델에 노출하지 않고 어떻게 꺼내 쓸 것인가
- 모델이 프롬프트 주입에 속아 2,000달러짜리 환불 API를 함부로 호출하지 않게 어디서 막을 것인가
- 어제 나눈 대화 기억을 다음 세션으로 넘기고, 운영 중 품질이 떨어졌을 때 어떻게 추적해 고칠 것인가

Amazon Bedrock AgentCore는 바로 이 에이전트 루프 바깥의 운영 인프라를 서로 독립된 모듈로 나눠 제공하는 AWS 서비스 묶음입니다. 모듈을 한꺼번에 다 들일 필요 없이, 이미 운영 중인 인프라에 부족한 모듈 하나만 골라 붙일 수도 있습니다([AgentCore 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)).

2025년 7월 16일 프리뷰([What's New, 2025-07](https://aws.amazon.com/about-aws/whats-new/2025/07/amazon-bedrock-agentcore-preview/)), 2025년 10월 13일 아홉 개 리전 GA([What's New, 2025-10](https://aws.amazon.com/about-aws/whats-new/2025/10/amazon-bedrock-agentcore-available/))로 출발해 2026년 1월부터 서울 리전에 Runtime·내장 도구·Observability가 들어왔습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). 관리형 에이전트 루프인 Harness는 2026년 4월 프리뷰를 거쳐 6월 18일 GA가 됐습니다([Harness GA 블로그](https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-agentcore-harness-is-now-generally-available-go-from-idea-to-production-grade-agent-in-minutes/)). 이 글의 모든 제품 사실은 2026년 12월 기준입니다.

### 13개(+2개 커넥터) 모듈을 한 줄 비유로 이해하기

개발자 가이드가 나열하는 13개 서비스에 Gateway 내장 커넥터(Web Search, Managed KB)를 더해 역할별로 묶었습니다. 처음 읽을 때는 세부 API 이름보다 각 묶음의 일상 비유부터 익혀 두시면 됩니다.

| 묶음 | 모듈 | 한 줄 비유 | 하는 일과 호출 형태 |
|---|---|---|---|
| **실행** | Runtime | 세션마다 새로 여는 1회용 격리 작업실 | 에이전트·도구 코드를 세션별 microVM이나 EC2 인스턴스에서 실행 (`InvokeAgentRuntime`) |
| **실행** | Harness | 설정만 적어 두면 굴러가는 자동 운전 루프 | 모델·도구·지침 설정만으로 도는 관리형 에이전트 루프 (`CreateHarness`, `InvokeHarness`) |
| **신원** | Identity | 직원 출입증 확인 + 외부 서비스 열쇠 금고 | 인바운드 인증, 워크로드 신원, 외부 OAuth 토큰·API 키 보관(자격 증명 제공자, 토큰 볼트) |
| **도구 관문·정책** | Gateway | 모든 도구가 지나가는 단일 출입구 | API·Lambda·MCP 서버·모델을 가상 MCP·HTTP 엔드포인트로 통합 |
| **도구 관문·정책** | Policy | 출입구 옆의 엄격한 검문소 | Gateway를 지나는 도구 호출을 Cedar·Dogwood 정책으로 기본 거부 평가 |
| **상태** | Memory | 단기 대화 메모장 + 비동기 장기 기억 정리 | 대화 이벤트 저장(`CreateEvent`)과 장기 기억 추출·검색(`RetrieveMemoryRecords`) |
| **실행·검색 도구** | Code Interpreter, Browser | 격리된 코드·브라우저 전용 작업대 | 세션별 격리 코드 샌드박스와 클라우드 브라우저 |
| **실행·검색 도구** | Web Search, Managed KB | 관리형 외부·사내 검색 창구 | Gateway 내장 커넥터 및 `InvokeWebSearch` API |
| **관찰·개선** | Observability, Evaluations, Optimization | 비행 블랙박스 + 자동 채점 + A/B 실험실 | OpenTelemetry(분산 추적·지표 수집 개방형 표준) 스팬, LLM 채점, 추천·A/B 테스트 |
| **카탈로그·결제** | Registry, Payments | 사내 승인 앱스토어 + 인프라 법인카드 한도 | 승인된 에이전트·도구 카탈로그, HTTP 402 소액 결제(x402·MPP)와 커머스 수납 |

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/agentcore_all_components_final.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore 구성 요소 전체 지도">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/agentcore_all_components_final.png" alt="Amazon Bedrock AgentCore 전체 구성 요소. 위에는 어떤 프레임워크, 모델, 프로토콜이든 붙일 수 있는 에이전트와 도구 층이 있고, 아래의 AgentCore 자원은 Build(Browser, Code Interpreter, Gateway, Identity, Memory, Policy, Payments, Registry), Deploy(Runtime), Assess(Observability, Evaluations, Optimization) 세 묶음으로 나뉜다.">
</a>
*그림: AWS, [Overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html).*

표에 처음 등장한 주요 용어와 약어를 짧게 풀어 두겠습니다. MCP(Model Context Protocol)는 에이전트와 외부 도구를 잇는 개방형 프로토콜입니다. Cedar는 AWS가 만든 오픈 소스 권한 정책 언어이고, Dogwood는 Cedar 문법을 그대로 호환하면서 세션 내 시간 조건과 가드레일 조건을 더한 확장 언어입니다([Policy 핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html)). x402와 MPP(Machine Payments Protocol)는 에이전트가 유료 API나 콘텐츠 값을 소액 결제할 때 쓰는 개방형 프로토콜입니다.

Web Search와 Managed KB는 Gateway의 내장 커넥터로 붙으며([Gateway 커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connectors.html)), Web Search는 2026년 11월부터 `InvokeWebSearch` API로 직접 호출할 수도 있습니다([What's New, 2026-11](https://aws.amazon.com/about-aws/whats-new/2026/11/amazon-bedrock-agentcore-web-search-api/)). AWS 개요 그림에는 Harness와 두 커넥터가 빠져 있어 위 표에 함께 담았고, 이 글도 표의 순서대로 각 모듈을 살펴봅니다.

### 만드는 두 가지 길과 현재 권장 도구

에이전트를 개발하는 길은 크게 두 가지입니다([AgentCore 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html)).

- **관리형 Harness**: YAML이나 API 설정에 모델, 지침, 도구, 메모리를 적으면 AgentCore가 루프를 직접 돌립니다.
- **코드 기반 에이전트**: Strands Agents(AWS가 공개한 오픈 소스 에이전트 프레임워크), LangChain, Vercel AI SDK 같은 프레임워크로 루프를 직접 작성해 Runtime에 올립니다.

두 방식 모두 [AgentCore CLI](https://github.com/aws/agentcore-cli)(npm `@aws/agentcore`)로 프로젝트를 만들고 배포합니다. 예전 튜토리얼에 자주 나오던 `bedrock-agentcore-starter-toolkit` 저장소는 보관(archived) 처리돼 README 첫 줄에 폐기(deprecated) 안내가 붙었으므로 새 프로젝트는 CLI를 씁니다([README](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/README.md#L1-L7)).

앱 코드에서는 AgentCore SDK(Python, TypeScript, 2026년 12월부터 Rust)나 일반 AWS SDK를 씁니다. 인프라 코드(IaC)는 CloudFormation과 CDK L2 구성(`aws-cdk-lib/aws-bedrockagentcore`)을 지원합니다. L2 구성은 2026년 5월 안정판이 됐고, 마지막까지 alpha였던 Policy 모듈도 2026년 9월(`aws-cdk-lib` 2.269.0) 안정판에 합류했습니다([CDK 변경 기록](https://github.com/aws/aws-cdk/blob/v2.269.0/CHANGELOG.v2.md)). 기존 alpha 패키지는 2026년 11월(`2.278.0-alpha.0`) 폐기 표시가 붙었습니다([npm `@aws-cdk/aws-bedrock-agentcore-alpha`](https://www.npmjs.com/package/@aws-cdk/aws-bedrock-agentcore-alpha)).

### 이 글의 공통 시나리오: "지난주 환불 요청 정리해 줘"가 지나가는 7단계

각 모듈을 따로 외우면 연결 고리가 잘 안 보입니다. 이 글 전체에서는 하나의 현실적인 예제인 사내 주문 지원 에이전트(`order_support`)를 따라갑니다. 로그인한 직원이 사내 웹 앱에서 "지난주 환불 요청을 정리해 줘"라고 물었을 때, Runtime 위 에이전트와 Gateway 뒤의 `RefundTool` API 사이에서 실제로 벌어지는 7단계 흐름입니다.

<a href="/assets/images/agentcore-request-path.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 요청 하나가 AgentCore를 지나는 경로">
  <img src="/assets/images/agentcore-request-path.png" alt="요청 하나가 지나는 경로. 클라이언트가 JWT를 담아 Runtime을 부르면 Runtime이 인바운드 인증, 세션 microVM 배정(V2는 스냅숏 복원과 사용자 고정), 워크로드 액세스 토큰 발급을 차례로 하고 에이전트 코드에 넘긴다. 에이전트 루프(직접 작성하거나 Harness로 관리형 실행)는 Memory에서 장기 기억을 읽고 Gateway로 도구를 부르며, Gateway는 인바운드 인증, Dogwood·Cedar Policy 평가, 아웃바운드 자격 증명을 거쳐 타깃 API를 호출한다. 대화는 Memory 이벤트로 기록되고 ADOT 추적은 CloudWatch를 거쳐 Evaluations가 채점한다. 파란 상자는 플랫폼이 실행하는 단계, 주황 상자는 팀의 코드와 설정이 정하는 단계다.">
</a>

1. **인바운드 인증**: 사내 웹 앱은 직원이 IdP(신원 제공자)에서 받은 JWT(JSON Web Token)를 `Authorization` 헤더에 실어 Runtime 엔드포인트로 HTTPS 요청을 보냅니다. Runtime은 미리 등록한 discovery URL(IdP 공개 설정 주소), 허용 audience(토큰 수신 대상 식별자), 허용 client 기준으로 서명과 만료를 검증합니다([Runtime 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)). 참고로 OAuth(JWT)로 설정한 런타임은 AWS SDK의 `InvokeAgentRuntime`이 아니라 HTTPS로 직접 호출해야 합니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html)).
2. **세션 배정과 고정**: Runtime은 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id` 헤더를 보고 같은 세션의 요청을 같은 microVM으로 보냅니다. 처음 보는 세션 ID면 새 microVM을 띄우는데, 플랫폼 V2에서는 미리 찍어 둔 스냅숏을 복원하고 JWT의 `iss`·`sub` 사용자에게 세션을 고정해 다른 직원이 같은 세션 ID를 훔쳐 보내면 곧바로 거부합니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)).
3. **워크로드 액세스 토큰 발급**: Runtime은 에이전트 신원(워크로드 신원)과 직원 신원을 묶어 `GetWorkloadAccessTokenForJWT`를 부르고, 발급받은 토큰을 요청 헤더에 넣어 에이전트 코드에 넘깁니다([워크로드 액세스 토큰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)). 에이전트 코드는 이 토큰을 스스로 찍어 낼 수 없습니다.
4. **에이전트 루프 실행**: 에이전트 코드는 실행 역할 자격 증명으로 Bedrock 모델을 부르고, Memory에서 이 직원의 이전 맥락을 검색해 프롬프트에 넣습니다. 루프를 직접 짰다면 Strands 등이, Harness를 쓴다면 AgentCore가 이 단계를 돌립니다.
5. **Gateway와 Policy 통과**: 모델이 환불 조회 도구를 고르면 에이전트는 Gateway의 MCP 엔드포인트로 `tools/call`을 보냅니다. Gateway는 인바운드 인증을 마친 뒤 `RefundTool___get_refunds` 같은 행위와 인자를 Dogwood·Cedar 정책 엔진으로 넘깁니다. 허용 정책이 없으면 기본 거부로 막고([Policy 평가 흐름](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html)), 통과하면 아웃바운드 자격 증명을 붙여 실제 환불 API를 부릅니다.
6. **대화 기록**: 이번 대화 턴을 Memory에 이벤트로 저장합니다. 사실·선호·요약을 뽑는 장기 기억 추출은 그 뒤 백그라운드에서 비동기로 일어납니다([Memory 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html)).
7. **스트리밍 응답과 추적**: 답변은 SSE(Server-Sent Events, 서버에서 클라이언트로 흘려보내는 단방향 스트림)로 돌아옵니다. 컨테이너에 ADOT(AWS Distro for OpenTelemetry)를 계측해 두면(CLI 템플릿은 기본 포함) Runtime이 넣어 주는 환경 변수에 따라 스팬이 CloudWatch로 쌓이고([Observability 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html)), Evaluations가 이를 채점합니다.

조금 더 강한 통제가 필요하면 Gateway를 Runtime 앞에 세울 수도 있습니다. Gateway가 Runtime을 HTTP 타깃으로 받으면 에이전트 호출 자체에도 Policy와 인터셉터가 걸립니다. 다만 호출자가 Runtime 주소로 직접 요청하면 Gateway 검사를 전부 건너뛰게 되므로, 이 구성을 쓸 때는 Runtime이 지정된 Gateway에서 온 호출만 받도록 잠가야 합니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)).

위 7단계에서 플랫폼이 자동으로 검사하는 곳은 인바운드 토큰 검증, V2 세션 고정, 토큰 볼트 조회, Gateway 정책 평가 네 지점입니다. 나머지 안전은 팀의 설정과 코드에 달려 있습니다. microVM이 세션끼리는 철저히 격리하지만, 같은 microVM 안에 들어온 코드는 메타데이터 서비스(MMDS, MicroVM Metadata Service, EC2 IMDS에 해당)로 실행 역할 자격 증명을 읽을 수 있으므로 실행 역할의 권한 범위가 곧 그 세션 전체의 권한입니다.

## 2. Runtime: 세션마다 1회용 격리 작업실, 코드가 지킬 계약은 포트와 헬스 체크

주문 지원 에이전트(`order_support`)를 처음 배포할 때 가장 먼저 만나는 모듈이 Runtime입니다. Runtime의 장점은 간결한 계약입니다. 어떤 에이전트 프레임워크나 모델을 쓰든 상관없이, 컨테이너가 정해진 포트에서 `/invocations`와 `/ping`에만 응답하면 세션마다 격리된 실행 환경을 띄워 줍니다([Runtime 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html)).

### 컴퓨트 유형과 플랫폼 버전: V1, V2, Instances의 차이

Runtime 아래에는 두 가지 컴퓨트 유형이 있습니다([컴퓨트 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-compute-how-it-works.html)). 기본인 microVMs는 세션마다 CPU·메모리·디스크가 분리된 전용 Firecracker microVM을 띄우고 세션이 끝나면 메모리를 지우며 종료합니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html), [Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)). Instances(2026년 8월 출시)는 14일 장기 세션이나 GPU가 필요할 때 고객 계정의 EC2 관리형 인스턴스에서 에이전트를 돌립니다.

여기서 자주 헷갈리는 용어가 플랫폼 버전(V1 vs V2)과 런타임 버전(1, 2, 3...)입니다. 런타임 버전은 코드를 업데이트할 때마다 올라가는 불변 배포 번호이고, 플랫폼 버전은 microVM을 기동하는 엔진 세대입니다. 문서에서 첫 런타임 버전도 "Version 1 (V1)"이라 적어 혼동하기 쉬우니 구분해서 봐야 합니다.

| 항목 | V1 | V2 (2026-11부터 새 런타임 기본값) | Instances |
|---|---|---|---|
| 세션 시작 방식 | 사전 기동 풀(여유 시), 비면 이미지부터 기동 | 미리 준비한 스냅숏에서 즉시 복원 | 세션 첫 호출 시 EC2 인스턴스 프로비저닝 |
| 생성·업데이트 소요 | 수 초 | 수 분(스냅숏 빌드) | 문서에 별도 명시 없음 |
| 최대 세션 수명 | 8시간 | 8시간 | 14일 |
| 컨테이너 이미지 한도 | 2 GB | 10 GB | 문서에 별도 명시 없음 |
| CPU 아키텍처 | ARM64 | ARM64(기본), x86_64(상용 14개·중국 포함 16개 리전, 서울 포함) | x86_64, ARM64 |
| 세션 고정(Pinning) | 없음 | 기본 켜짐 | 없음 |
| 빌드 워밍업 훅 | 없음 | 지원 | 없음 |

*근거: [microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html), [Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html), [할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html).*

2026년 11월 12일부터 서울을 포함한 주요 리전에서 새 런타임은 기본으로 V2로 생성됩니다([What's New, 2026-11-12](https://aws.amazon.com/about-aws/whats-new/2026/11/new-agentcore-runtime-default/)). V2가 없는 캘리포니아 북부·하이데라바드·GovCloud(US-West)에서는 V1으로 만들어지며(릴리스 노트는 GovCloud만 언급), 기존 런타임은 버전을 유지하고 새 런타임을 V1으로 두려면 `platformVersion: "V1"`을 명시합니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). V2의 x86_64 지원은 2026년 11월 추가됐고, CPU 아키텍처는 생성 후 바꿀 수 없으므로 처음에 정해야 합니다([CPU 아키텍처](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html#runtime-cpu-architecture)).

### 앱 계약: 포트, 경로, 헬스 체크와 Python SDK 내부

컨테이너는 `0.0.0.0`에서 프로토콜별 포트를 열어야 합니다([서비스 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html), [HTTP 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html)).

| 프로토콜 | 기본 포트 | 경로 | 메시지 형식 |
|---|---|---|---|
| HTTP | 8080 | `POST /invocations`, `/ws`, `GET /ping` | JSON·SSE, WebSocket |
| MCP | 8000 | `/mcp` | JSON-RPC |
| A2A | 9000 | `/`, 에이전트 카드 `/.well-known/agent-card.json` | JSON-RPC 2.0 |
| AG-UI | 8080 | `/invocations`(SSE), `/ws` | 이벤트 스트림 |

A2A(Agent-to-Agent)는 에이전트 간 탐색·통신 프로토콜이고, AG-UI(Agent-to-User Interface)는 텍스트·추론·도구 호출 이벤트를 프런트엔드로 스트리밍하는 프로토콜입니다. microVMs에서는 `protocolConfiguration`으로 포트를 8000–12000 범위 안에서, POST 경로도 바꿀 수 있지만 `/ws`는 고정이며 1144·4317–4318·8443 같은 예약 포트는 쓸 수 없습니다([호출 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-configure-invocation.html)). MCP `2026-07-28` 버전은 무상태라 `Mcp-Session-Id`가 빠졌으므로 Runtime이 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id`를 쓰며, 하위 호환으로 둘 다 오면 `Mcp-Session-Id`를 우선합니다([MCP 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-mcp-protocol-contract.html)).

`/ping` 헬스 체크에서 실무 장애로 자주 이어지는 규칙이 하나 있습니다. `/ping`은 `{"status": "Healthy"}` 또는 `"HealthyBusy"`를 돌려주며, `HealthyBusy`인 동안은 유휴 타임아웃이 걸리지 않습니다. 이때 선택 필드 `time_of_last_update`에는 상태가 실제로 바뀐 시각만 넣어야 합니다. 매번 현재 시각을 넣어 응답하면 플랫폼이 상태가 계속 변하는 것으로 오인해 유휴 타임아웃을 끝내 발동하지 않고, 세션이 최대 수명(8시간)까지 남아 세션 할당량과 비용을 소진할 수 있습니다.

Python SDK(`BedrockAgentCoreApp`)를 쓰면 이 HTTP 계약을 몇 줄로 맞출 수 있습니다. 아래는 AgentCore CLI의 Strands 템플릿([main.py](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/main.py#L1-L65))에서 진입점만 추린 코드입니다.

```python
from strands import Agent
from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()

@app.entrypoint
async def invoke(payload, context):
    session_id = getattr(context, "session_id", None) or "default-session"
    prompt, actor_id = parse_payload(payload)  # 페이로드에서 프롬프트와 사용자 ID 추출
    agent = _get_agent(session_id, actor_id)   # Agent(model=..., tools=..., session_manager=...)
    async for event in agent.stream_async(prompt):
        yield event

if __name__ == "__main__":
    app.run()
```

이 코드에서 Runtime은 모델 루프 내부에 전혀 개입하지 않으며, Strands 대신 LangGraph나 직접 짠 루프를 넣어도 계약은 똑같습니다. SDK 코드(`bedrock-agentcore` 1.30.0, 커밋 `be21280`)를 열어 보면 운영 중 알아 두어야 할 내부 동작 다섯 가지가 보입니다.

- `POST /invocations`, `GET /ping`, `/ws`를 Starlette 라우트로 등록해 uvicorn으로 띄우고([app.py#L316-L320](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L316-L320), [#L23-L31](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L23-L31)), 핸들러가 제너레이터면 자동으로 SSE(`text/event-stream`, `data: <json>`)로 변환합니다([#L870-L877](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L870-L877), [#L1289-L1300](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L1289-L1300)).
- 비동기 핸들러는 별도 작업 이벤트 루프에서, 동기 핸들러는 스레드 풀에서 돌립니다([app.py#L1172-L1197](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L1172-L1197)). [장기 실행 가이드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html)는 블로킹 작업이 `/ping`까지 막을 수 있다고 경고하는데, 실제 SDK에서는 `/ping`은 별도 루프라 안 막히지만 같은 세션의 다른 비동기 요청이 막히므로 블로킹 호출은 스레드로 넘겨야 합니다.
- `/ping`은 진행 중인 비동기 작업이 있으면 자동으로 `HealthyBusy`를 내고 상태 변경 시에만 `time_of_last_update`를 갱신합니다([app.py#L577-L601](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L577-L601)). 응답 후 백그라운드 작업을 이어 갈 때는 아래처럼 작업 시작·완료를 SDK에 알립니다(SDK에는 `async_task` 데코레이터도 있으나 문서 안내는 아래 두 메서드와 `@app.ping`입니다, [app.py#L547-L575](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L547-L575)).

```python
task_id = app.add_async_task("data_processing")
# ... 백그라운드 작업 ...
app.complete_async_task(task_id)
```

- **커스텀 Dockerfile 함정**: Python SDK의 `app.run()`은 `/.dockerenv` 파일이나 `DOCKER_CONTAINER` 환경 변수가 있을 때만 `0.0.0.0`에 바인딩하고, 둘 다 없으면 `127.0.0.1`에 묶입니다([app.py#L987-L1009](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L987-L1009)). TypeScript SDK는 기본이 `0.0.0.0`입니다([app.ts#L136-L142](https://github.com/aws/bedrock-agentcore-sdk-typescript/blob/2366cf8c0d59071ad285006a333cbf8f4debfcb8/src/runtime/app.ts#L136-L142)).
- **헤더 전달과 오류 코드**: 세션 ID(`X-Amzn-Bedrock-AgentCore-Runtime-Session-Id`)와 워크로드 액세스 토큰(`WorkloadAccessToken` 또는 `X-Amz-Bedrock-AgentCore-Identity-WAT`)은 컨텍스트로 들어가며, `x-amzn-` 헤더는 `X-Amzn-Bedrock-AgentCore-Runtime-Custom-` 접두사가 붙은 것만 코드로 넘어옵니다([app.py#L687-L710](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L687-L710), [models.py#L256-L278](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/models.py#L256-L278)). 컨테이너가 4xx·5xx를 돌려주면 호출자는 HTTP 424 `RuntimeClientError`를 받으므로 원인은 CloudWatch 로그에서 찾습니다.

### 세션 수명주기와 V2 세션 고정

세션은 첫 호출의 `runtimeSessionId`(33–256자, 비우면 자동 생성, [API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html))로 시작하며, `InvokeAgentRuntime`과 셸 명령 API `InvokeAgentRuntimeCommand`가 같은 컨테이너와 파일 시스템을 공유합니다.

<a href="/assets/images/agentcore-runtime-session.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Runtime 세션의 상태 전이">
  <img src="/assets/images/agentcore-runtime-session.png" alt="Runtime 세션 상태 전이. 첫 호출로 Active가 되고, 일이 끝나면 Idle, 새 호출이 오면 다시 Active가 된다. 유휴 시간이 idleRuntimeSessionTimeout(기본 900초)을 넘으면 Idle에서, maxLifetime(기본 28800초) 도달, StopRuntimeSession 호출, 헬스 체크 실패면 Active나 Idle에서 Stopped로 간다. Stopped 세션을 같은 ID로 다시 부르면 새 microVM에서 Active가 되고 V2에서는 스냅숏에서 복원한다. 세션 스토리지, 직접 붙인 EFS와 S3 Files, 세션 ID는 Stopped 뒤에도 남는다.">
</a>

세션은 처리 중인 Active, 대기 중인 Idle, microVM이 종료된 Stopped 세 상태를 오갑니다. 유휴 시간이 `idleRuntimeSessionTimeout`(기본 900초, 60–28800초)을 넘거나 수명이 `maxLifetime`(기본 28800초)에 닿거나 `StopRuntimeSession`·헬스 체크 실패가 발생하면 Stopped가 됩니다([수명주기 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html)).

Stopped 세션을 같은 ID로 다시 부르면 새 microVM에서 살아나지만 메모리와 로컬 디스크는 사라집니다. 파일을 이어 쓰려면 세션 스토리지(프리뷰, 세션당 1 GB, 14일 유휴 시 만료, 버전 업데이트 시 초기화), EFS(Amazon Elastic File System), S3 버킷과 양방향 동기화되는 S3 Files, 또는 S3 버킷 마운트(V2)를 붙이고([파일 시스템 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-filesystem-configurations.html)), 구조화된 대화 상태는 Memory에 둡니다. 세션 생성·정리 순간에 겹친 요청은 409 `RetryableConflictException`이 나므로 짧은 지수 백오프로 재시도합니다.

보안에서 중요한 기능은 V2 microVM에서 기본 켜짐인 세션 고정(session pinning)입니다. 세션을 처음 연 사용자와 다른 사용자(또는 다른 인증 방식)가 같은 세션 ID로 들어오면 `AccessDeniedException`으로 차단합니다([세션 고정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html#runtime-session-pinning)).

| 인바운드 인증 | 세션이 기억하는 사용자 신원 |
|---|---|
| JWT bearer 토큰 | 검증된 토큰의 `iss`와 `sub` 조합(발급자가 다르면 다른 사용자) |
| SigV4(AWS IAM 요청 서명) + `X-Amzn-Bedrock-AgentCore-Runtime-User-Id` 헤더 | 헤더 값 |
| SigV4만 | 없음(고정 안 됨) |

V1과 Instances에는 세션 고정이 없으므로, 백엔드가 사용자-세션 대응과 추측 불가한 세션 ID 관리를 직접 맡아야 합니다. 또한 V2는 세션별 실행 역할 자격 증명에 `aws:AgentCoreRuntimeSourceSid`(세션 ID)와 `aws:AgentCoreRuntimeSourceArn`(런타임 ARN) 컨텍스트 키를 붙여 줍니다. 역할 하나로 세션마다 자기 S3 폴더만 쓰게 제한할 때 유용합니다(단, 자격 증명이 어느 세션에서 발급됐는지만 증명하며 요청이 그 microVM 안에서 나갔다는 보장은 아닙니다).

```json
{
  "Effect": "Allow",
  "Action": ["s3:GetObject", "s3:PutObject"],
  "Resource": "arn:aws:s3:::amzn-s3-demo-bucket/sessions/${aws:AgentCoreRuntimeSourceSid}/*"
}
```

### V2 스냅숏 기동이 코드에 요구하는 다섯 가지 규칙

V2가 빠른 이유는 복사기처럼 초기화 직후 상태를 통째로 찍어 두기 때문입니다. 런타임을 만들거나 업데이트할 때 에이전트를 한 번 띄워 `/ping`이 처음 통과한 순간의 메모리·파일·프로세스를 스냅숏으로 저장하고, 이후 모든 세션이 그 스냅숏을 복원해 시작합니다([V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html)). 그래서 생성·업데이트에 수 분이 걸리고(`CREATING`/`UPDATING` → `READY` 폴링 필요), 스냅숏은 엔드포인트가 가리키는 버전마다 유지됩니다.

무거운 모델이나 파일 적재를 스냅숏에 미리 담아 두려면 빌드 워밍업 훅을 씁니다. `/ping`은 서버가 뜨자마자 통과시키고, `@app.warmup(WarmupType.MEMORY)`에서 객체를 적재하고 `@app.warmup(WarmupType.DISK)`에서 첫 읽기 파일을 미리 읽어 둡니다(두 단계 합쳐 120초 제한, [라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-hooks.html)). 공식 문서의 헤드리스 브라우저 예제에서 훅을 켰을 때 100개 새 세션의 첫 응답이 중앙값 5.4초→3.0초, 90번째 백분위수 28.7초→3.5초로 줄었습니다.

스냅숏 이전에 만든 상태는 모든 세션이 똑같이 물려받습니다. 여기서 다섯 가지 대표적인 버그가 생깁니다.

1. **난수 충돌**: 스냅숏 전에 초기화된 Python `random`이나 JS `Math.random()`은 모든 세션에서 같은 수열을 냅니다. 비밀값·토큰은 핸들러 안에서 `secrets`나 `os.urandom()`으로 만들고, 복원 뒤 다시 시드하는 AWS-LC나 snapshot-safe OpenSSL을 씁니다(CLI 템플릿은 이미 `openssl-snapsafe-libs` 적용, [Dockerfile.template#L1-L8](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/Dockerfile.template#L1-L8)). 헤드리스 브라우저도 TLS 난수가 복제되므로 세션마다 새로 띄워야 합니다.
2. **멈춘 시각**: 스냅숏 전에 잰 시각과 `time.monotonic()`은 복원 시점에 얼어 있으므로 경과 시간 기준점은 핸들러 안에서 잡습니다.
3. **세션 키가 빠진 AWS 클라이언트**: 모듈 전역에서 `boto3.client("s3")`를 만들면 스냅숏 시점의 자격 증명을 그대로 재사용하므로 `aws:AgentCoreRuntimeSourceSid`가 빠집니다. 세션 컨텍스트 키가 필요한 클라이언트는 핸들러 안에서 새 `boto3.Session().client(...)`로 만들어야 합니다.
4. **고정 출발 포트 충돌**: 스냅숏 때 열려 있던 소켓이 복원 뒤에도 포트를 잡아 새 바인딩이 실패합니다.
5. **오래된 도구 목록**: Gateway 도구 목록처럼 동적으로 바뀌는 데이터를 스냅숏 전에 캐시하면 모든 세션이 옛 목록을 씁니다.

아래 FastAPI 예제는 모듈 전역에 두어도 되는 클라이언트(`bedrock-runtime`)와 핸들러 안에서 새 세션으로 만들어야 하는 클라이언트(`s3`)의 차이를 보여 줍니다([V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html)).

```python
import boto3
from fastapi import FastAPI, Request

app = FastAPI()
bedrock = boto3.client("bedrock-runtime")  # 세션 키 불필요: 스냅숏 전에 만들어 재사용

@app.post("/invocations")
async def invoke(request: Request):
    session_id = request.headers["X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"]
    s3 = boto3.Session().client("s3")      # 세션 키 필요: 핸들러 안에서 새 Session 생성
    state = s3.get_object(Bucket="amzn-s3-demo-source-bucket",
                          Key=f"sessions/{session_id}/state.json")
    # 응답 반환과 /ping 라우트 생략
```

### 자원과 과금, Instances, 배포와 VPC

V2에서 자원 설정(`resourceConfigurations`)을 생략하면 세션당 2 vCPU·8 GB 한도 안에서 실제 쓴 만큼 초 단위로 과금됩니다. 반대로 `minimumMemoryInMiB`로 확약 기준선(committed baseline)을 두면 세션이 끝날 때까지 기준선 요금을 내는 대신 단가가 낮아지고 기준선의 4배까지 순간 확장됩니다([자원 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html#runtime-v2-resource-configurations)).

| `minimumMemoryInMiB` | 기준선 | 순간 최대 | 디스크 |
|---|---|---|---|
| 1024 | 1 GB, 0.25 vCPU | 4 GB, 1 vCPU | 10 GB |
| 2048 | 2 GB, 0.5 vCPU | 8 GB, 2 vCPU | 10 GB |
| 4096 | 4 GB, 1 vCPU | 16 GB, 4 vCPU | 16 GB |
| 8192 | 8 GB, 2 vCPU | 32 GB, 8 vCPU | 32 GB |

I/O 대기 중 쓰지 않은 CPU에는 요금이 없고, 메모리는 최소 128 MB 단위로 매기며 V2는 120초 유휴 메모리를 회수합니다([가격](https://aws.amazon.com/bedrock/agentcore/pricing/)). 2026-12-16 기준 V2 단가는 ARM이 vCPU 시간당 0.1276달러·GB 시간당 0.0169달러(확약 기준선 0.0997·0.0132달러), x86이 0.1505달러·0.0199달러(기준선 0.1176·0.0156달러)입니다. 처음엔 사용량 요금으로 시작해 `CPUUsed-vCPUHours`와 `MemoryUsed-GBHours`를 보고 기준선을 정하되, 런타임 업데이트 시 `resourceConfigurations`를 빼면 사용량 요금으로 초기화되니 매번 같은 값을 넣어야 합니다.

Instances는 14일 장기 세션, GPU(`g5`, `g6e`, `g7`, `inf2` 등), 여러 에이전트 간 파일 시스템 공유(`STANDARD` 모드 20개, `PRIVILEGED` 모드 1개)가 필요할 때 씁니다. VPC 모드만 지원하며 세션이 멈춰도 EBS 볼륨이 남아 재연결되고, EC2 요금(Savings Plans·ODCR(온디맨드 용량 예약) 적용 가능)에 AgentCore 관리 수수료(할인 미적용)가 더해집니다. 서울 리전도 2026년 11월 지원 대상에 포함됐습니다.

배포는 AgentCore CLI(Node.js 20.12 이상)가 `agentcore/agentcore.json`을 `@aws/agentcore-cdk` 스택으로 합성해 올리며, 빌드 유형은 `CodeZip`(압축 250 MB·해제 750 MB), `Container`(CodeBuild), `ContainerLocal` 세 가지입니다([CLI 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html), [cdk-stack.ts](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/cdk/lib/cdk-stack.ts#L1-L20), [runtimeBuild.ts](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/core/project/runtimeBuild.ts#L56-L61)).

`CodeZip` Python 3.10·3.11은 2026년 6월 30일 지원이 끝나 8월 31일부터 업데이트가 막혔으므로 새 프로젝트는 3.12–3.14를 씁니다(폐기된 starter toolkit은 기본값이 `PYTHON_3_11`이었음, [지원 런타임](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-code-deploy-supported-runtimes.html), [launch.py](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/src/bedrock_agentcore_starter_toolkit/operations/runtime/launch.py#L1222-L1266)).

```bash
npm install -g @aws/agentcore
agentcore create --name MyProject --template agent-python-strands
cd MyProject
agentcore dev --mode browser     # 로컬 실행 및 Agent Inspector
agentcore deploy
agentcore invoke --runtime agent --payload '{"prompt":"Hello, what can you do?"}'
```

API로 직접 V2 런타임과 운영 엔드포인트(`prod`)를 만들 때는 제어 플레인 `bedrock-agentcore-control`을 씁니다. 런타임을 업데이트하면 `DEFAULT` 엔드포인트만 새 버전으로 자동 이동하고, 직접 만든 엔드포인트는 `update_agent_runtime_endpoint`로 명시해 옮길 때만 바뀌어 안전한 배포·롤백이 됩니다([버전과 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html), [CreateAgentRuntimeEndpoint](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntimeEndpoint.html), [UpdateAgentRuntimeEndpoint](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_UpdateAgentRuntimeEndpoint.html)). 엔드포인트 이름에는 하이픈을 쓸 수 없고 버전은 `"2"`, `"3"` 같은 숫자 문자열입니다(문서 예제의 클라이언트·이름 불일치는 부록 참조).

```python
import boto3

control = boto3.client("bedrock-agentcore-control", region_name="us-west-2")
created = control.create_agent_runtime(
    agentRuntimeName="my_agent",
    roleArn="arn:aws:iam::111122223333:role/AgentExecutionRole",
    agentRuntimeArtifact={"containerConfiguration": {
        "containerUri": "111122223333.dkr.ecr.us-west-2.amazonaws.com/my-agent:latest"}},
    networkConfiguration={"networkMode": "PUBLIC"},
    platformVersion="V2",
    resourceConfigurations=[{"minimumMemoryInMiB": 4096}],
)
agent_runtime_id = created["agentRuntimeId"]  # READY 전환 및 버전 배포 뒤 엔드포인트 연결

# 운영 엔드포인트를 검증된 버전 2에 고정하고, 필요 시 버전 3으로 전환·롤백
control.create_agent_runtime_endpoint(
    agentRuntimeId=agent_runtime_id, name="prod", agentRuntimeVersion="2")
control.update_agent_runtime_endpoint(
    agentRuntimeId=agent_runtime_id, endpointName="prod", agentRuntimeVersion="3")
```

사내 RDS나 사설 API에 닿아야 하면 `networkConfiguration`을 `VPC` 모드로 지정합니다(`subnets`·`securityGroups` 각 1–16개, [VpcConfig](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_VpcConfig.html), [VPC 문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)).

```python
control.create_agent_runtime(
    agentRuntimeName="my_agent",
    roleArn="arn:aws:iam::111122223333:role/AgentExecutionRole",
    agentRuntimeArtifact={"containerConfiguration": {
        "containerUri": "111122223333.dkr.ecr.us-west-2.amazonaws.com/my-agent:latest"}},
    networkConfiguration={
        "networkMode": "VPC",
        "networkModeConfig": {
            "subnets": ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"],
            "securityGroups": ["sg-0123456789abcdef0"]}},
    platformVersion="V2",
)
```

VPC 모드에서는 `AWSServiceRoleForBedrockAgentCoreNetwork`가 서브넷에 ENI를 만듭니다. 실무에서 자주 막히는 네 가지 요건이 있습니다.

- **허용 AZ ID 확인**: 서울은 `apne2-az1`, `apne2-az2`, `apne2-az3`만 허용되므로 `aws ec2 describe-subnets`로 AZ ID를 먼저 확인하고 두 개 이상 AZ의 사설 서브넷을 넣습니다.
- **인터넷 없는 VPC의 필수 엔드포인트**: ENI는 사설 IP만 받으므로 인터넷이 필요하면 NAT 게이트웨이가 있는 사설 서브넷을 씁니다. 인터넷이 없다면 ECR(`ecr.dkr`, `ecr.api`), 무료 S3 게이트웨이(컨테이너 이미지 레이어용, NAT가 있어도 권장), CloudWatch Logs(`logs`)와 함께 AgentCore 인터페이스 엔드포인트 세 종(`bedrock-agentcore` 데이터 플레인, `bedrock-agentcore-control` 제어 플레인, `bedrock-agentcore.gateway` Gateway)을 둡니다([인터페이스 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/vpc-interface-endpoints.html)).
- **OAuth 엔드포인트 정책과 Gateway VPC 송신**: 인터페이스 엔드포인트 정책은 IAM 주체만 구분하므로 JWT 호출을 받으려면 Principal을 `*`로 두어야 합니다. 반대로 Gateway가 VPC 안의 사설 API를 부르려면 별도의 VPC Lattice 기반 `privateEndpoint`를 설정합니다([Gateway VPC 송신](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-vpc-egress.html)).
- **VPC 강제와 버전 전환**: 네트워크 설정 변경 시 새 런타임 버전이 생기므로 커스텀 엔드포인트를 옮겨야 하며, VPC 전용 런타임만 허용하려면 IAM 거부 정책에 `bedrock-agentcore:subnets`, `bedrock-agentcore:securityGroups` 조건 키를 씁니다([VPC 조건 키](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/security-vpc-condition.html)).

### 운영 할당량과 보안 기본값

| 항목 | 기본값 | 조정 |
|---|---|---|
| 동기 요청 타임아웃 / 페이로드 | 15분 / 100 MB | 불가 |
| 스트리밍 최대 시간 / 비동기 작업 | 60분 / 8시간(microVMs)·14일(Instances) | 불가 |
| 세션당 동시 연결(V2) / 환경 변수 합계 | 150 + vCPU당 50 / 4 KB | 불가 |
| 계정당 활성 세션 | 5,000(버지니아·오리건), 2,500(그 외) | 가능 |
| 새 세션 생성 속도 / 데이터 플레인 전체 | 계정당 25 TPS / 1,000 TPS | 가능 |

새 세션 생성 25 TPS는 계정의 모든 엔드포인트가 공유하므로 동시 접속이 몰리는 서비스는 미리 증설해야 합니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)). 429 `ThrottlingException`과 409 `RetryableConflictException`은 특히 HTTPS로 직접 부르는 JWT 런타임에서 앱이 직접 지수 백오프로 재시도해야 합니다([에이전트 호출](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-invoke-agent.html)).

보안 기본값으로는 네 가지를 바로 적용합니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)). ① 2026년 6월 30일부터 필수인 `metadataConfiguration.requireMMDSV2: true` 설정과 최소 권한 실행 역할, ② 진입점에서 사용자 입력의 `toolUse` 블록 차단(Runtime은 서버 측에서 이를 거르지 않아 모델 판단 없이 도구가 실행될 수 있음, [Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)), ③ 실행 역할 신뢰 정책에 `aws:SourceArn`·`aws:SourceAccount` 조건 추가(혼동된 대리인 방지), ④ Gateway를 앞세웠다면 Runtime을 Gateway 전용 호출로 잠그기([인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)).

## 3. Harness: 설정 파일만으로 돌리는 관리형 에이전트 루프

앞에서 본 Runtime만 직접 쓰면 에이전트 루프 코드를 팀이 직접 짜고 컨테이너를 관리해야 합니다. 그런데 주문 지원 에이전트(`order_support`)처럼 모델 하나가 Gateway 도구와 메모리를 골라 쓰는 표준 단일 에이전트라면 어떨까요? Harness는 이 에이전트 루프 자체를 AgentCore가 관리형으로 돌려 주는 서비스입니다([Harness](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html)).

### 내부 구조: Runtime 위에서 도는 Strands Harness

Harness는 완전히 별개의 컴퓨트 인프라가 아니라, Runtime의 Firecracker microVM 위에서 Strands Agents(2026년 11월부터 Strands Harness) 루프를 대신 실행합니다([Harness 운영](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-operations.html), [strands-agents/harness-sdk](https://github.com/strands-agents/harness-sdk/tree/400131228d93204a2130cadc3789884414cbec9c)).

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/harness-architecture.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Harness가 묶는 AgentCore 기능">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/harness-architecture.png" alt="AgentCore Harness 구조. CreateHarness와 InvokeHarness로 다루는 Harness가 모델(Bedrock, Anthropic·OpenAI·Gemini 직접 API, LiteLLM), 도구(MCP 서버, Gateway와 Policy, Browser, Code Interpreter, 웹 검색, 인라인 함수), 메모리(단기·장기, 기본 관리형 또는 직접 가져온 메모리), 스킬(AWS 스킬, Git, S3, 컨테이너 내장)을 묶는다. 그 아래에 Firecracker microVM과 세션 스토리지·S3 Files·EFS를 쓰는 Runtime, 인바운드·아웃바운드 인증의 Identity, CloudWatch 추적·로그·지표의 Observability, 평가기·A/B 테스트·추천의 Evaluations와 Optimization 층이 있다.">
</a>
*그림: AWS, [AgentCore harness](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html).*

- **자동 프로비저닝**: Harness를 만들면 관리형 Runtime과 `DEFAULT` 엔드포인트가 함께 뜨고(CloudTrail에도 `AWS::BedrockAgentCore::Runtime`으로 기록), 메모리 설정을 비우면 관리형 Memory도 자동 생성됩니다.
- **추가 요금 없음**: Harness 자체 요금은 없고 밑에서 소비하는 Runtime·Memory·도구 요금만 냅니다. 할당량도 Runtime 기준을 따릅니다.
- **서울 리전 지원**: 캘리포니아 북부·밀라노·스페인·말레이시아·하이데라바드·태국·중국 2개 리전을 빼면 지원되며 서울에서도 쓸 수 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).

### 주문 지원 에이전트를 Harness로 띄우고 호출하기

CLI에서는 `agentcore create --name MyResearchAgent`만으로 기본 Harness 프로젝트가 생깁니다([Harness 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-get-started.html)).

```bash
agentcore create --name MyResearchAgent
cd MyResearchAgent
agentcore deploy
agentcore invoke --harness MyResearchAgent --session-id "$(uuidgen)" \
  --prompt 'Research three tropical vacation options under USD $3,000.'
```

운영 환경에서는 관리형 기본값이 예고 없이 바뀌는 일을 막기 위해 `CreateHarness`에서 모델·프롬프트·허용 도구·문맥 정리 전략을 명시해 고정합니다. 아래는 주문 지원 에이전트에 Gateway 환불 조회 도구(`refunds`)와 사람 승인용 인라인 함수(`approve_refund`)를 붙인 예시입니다.

```python
import boto3

control = boto3.client("bedrock-agentcore-control", region_name="ap-northeast-2")
control.create_harness(
    harnessName="order_support",
    executionRoleArn="arn:aws:iam::123456789012:role/OrderSupportHarnessRole",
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

호출은 데이터 플레인 `invoke_harness`로 보냅니다(`runtimeSessionId` 33자 이상). 스트림은 `contentBlockDelta` 외에 `messageStop`의 `stopReason`(`end_turn`, `max_iterations_exceeded`, `timeout_exceeded`, `max_output_tokens_exceeded`, `hook_stopped`, `tool_use`)을 꼭 확인해야 합니다. 모델이 `approve_refund` 같은 인라인 함수를 고르면 스트림이 `stopReason: tool_use`로 멈추므로, 클라이언트가 승인 처리를 마친 뒤 같은 세션 ID로 `toolResult` 블록을 담아 다시 호출해야 대화가 이어집니다.

```python
client = boto3.client("bedrock-agentcore", region_name="ap-northeast-2")
response = client.invoke_harness(
    harnessArn=HARNESS_ARN,
    runtimeSessionId=SESSION_ID,
    messages=[{"role": "user", "content": [{"text": "지난주 환불 요청을 정리해 줘"}]}],
)
for event in response["stream"]:
    if "contentBlockDelta" in event:
        print(event["contentBlockDelta"]["delta"].get("text", ""), end="")
```

### 꼭 고정해야 할 두 가지: 관리형 기본값과 `allowedTools`

Harness를 운영에 올릴 때 가장 흔히 겪는 실수는 "기본값이 늘 같겠지"라고 믿고 필드를 비워 두는 일입니다.

- **생성 경로마다 다른 모델·문맥 기본값**: API나 `agentcore harness create`에서 모델을 비우면 서비스 기본값 Claude Opus 5(`global.anthropic.claude-opus-5`)가 들어가지만, `agentcore add harness`는 `harness.yaml`에 Claude Sonnet 5.5(`global.anthropic.claude-sonnet-5-5`)를 적습니다. 문맥 정리(`truncation`)도 API 기본값은 오래된 턴 요약(`summaryRatio: 0.3`, `preserveRecentMessages: 10`)인 반면 CLI 템플릿은 `sliding_window`입니다([harness.yaml#L76-L92](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/harness/harness.yaml#L76-L92)).
- **모델 제공자 설정과 자동 프롬프트 캐싱**: 모델 설정은 `bedrockModelConfig`, `openAiModelConfig`, `geminiModelConfig`, `liteLlmModelConfig` 넷이며(Anthropic 직접 API 전용 키는 없고 LiteLLM 경유, 외부 API 키는 Identity 토큰 볼트 ARN 참조, [모델과 지침](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-models.html)), `converse_stream`을 쓰는 Bedrock 모델 가운데 프롬프트 캐싱을 지원하는 모델에는 캐싱이 자동 적용되고 `responses`/`chat_completions` 형식은 Amazon Bedrock Mantle 엔드포인트로 갑니다. 같은 세션 안에서도 호출마다 모델을 바꿀 수 있습니다.
- **`allowedTools: ["*"]`의 위험과 토큰 비용**: `allowedTools`를 비우거나 `["*"]`로 두면 설정 도구 전부와 권장 내장 도구(`shell`, `write`, `edit`, `retrieve_context`, `subagent` 등)가 모두 열리며, 내장 도구 정의만으로 요청마다 입력 토큰 약 3,000개가 추가됩니다([도구](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html)). 위 예제처럼 내장 도구는 일반 이름(`read`), 직접 설정한 도구는 `@이름`(`@refunds`, `@approve_refund`)으로 하나씩 열어야 합니다. 또한 `allowedTools`는 모델이 부르는 도구만 막고, 별도 셸 API인 `InvokeAgentRuntimeCommand`는 막지 못하므로 IAM 권한을 따로 빼야 합니다.

Harness가 받는 외부 도구 유형은 `remote_mcp`, `agentcore_gateway`(웹 검색 포함), 콘솔 기반 `Connections`(프리뷰, [연결](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/connections.html)), `agentcore_browser`, `agentcore_code_interpreter`, `inline_function` 여섯 가지입니다. 반대로 호출자가 마지막 메시지에 임의로 `toolUse` 블록을 끼워 보내면 Harness 서버가 거부해 무단 도구 실행을 차단합니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).

### 메모리, 스킬, 한도, 라이프사이클 훅

- **메모리와 스킬**: `memory`를 비우면 SEMANTIC·SUMMARIZATION 전략, 30일 보존, `actorId` 네임스페이스의 관리형 Memory가 자동 생성됩니다(추출 모델 선택 불가, `DeleteHarness` 시 함께 삭제, [Harness 메모리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html)). 끄려면 `memory: { disabled: {} }`, 기존 Memory를 붙이려면 `agentCoreMemoryConfiguration`에 ARN을 넣습니다. 스킬은 마크다운과 스크립트 묶음으로 `awsSkills`, Git, S3, 컨테이너 경로(path)에서 메타데이터만 먼저 읽고 필요 시 본문을 적재합니다([스킬](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-skills.html)). 추가 패키지가 필요하면 `environmentArtifact`에 ECR 이미지를, 파일 영속화는 세션 스토리지·EFS·S3 Files(뒤 둘은 VPC 모드 필수)를 씁니다.
- **한도와 훅**: 폭주 방지 기본 한도는 `maxIterations` 75, `timeoutSeconds` 3600, `maxTokens` 미지정(API 참조 간 차이는 부록 참조), `idleRuntimeSessionTimeout` 900초, `maxLifetime` 28800초입니다(앞 셋만 `invoke_harness`에서 덮어쓰기 가능, [Harness 운영](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-operations.html)). 라이프사이클 훅(2026년 9월, Harness당 최대 20개, 호출 시 덮어쓰기 불가)은 네 시점에 Lambda·SNS·EventBridge를 부르며, 동기 Lambda가 `deny`를 돌려주면 흐름을 직접 제어합니다([라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-lifecycle-hooks.html)).

| 훅 이벤트 | 동기 Lambda가 `deny`를 돌려주면 |
|---|---|
| `before_invocation` | 에이전트 실행 전 즉시 중단 (`hook_stopped`) |
| `before_tool_call` | 해당 도구 호출만 건너뛰고 루프 계속 |
| `after_tool_call` | 결과는 남기고 즉시 중단 (`hook_stopped`) |
| `after_invocation` | 결정만 스트림에 보고(이미 나간 출력은 취소 불가) |

V2 기반이라 `CreateHarness`·`UpdateHarness`·엔드포인트 버전 전환마다 약 4분의 스냅숏 빌드가 돌고([버전 관리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-versioning.html)), 세션당 대화형 셸(`InvokeAgentRuntimeCommandShell`)은 최대 10개 동시 연결과 256 KB 재연결 버퍼를 지원합니다([대화형 셸](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-command-shell.html)).

### 보안 경계, 코드 내보내기, 그리고 Runtime과의 선택 기준

`InvokeHarness`에는 `bedrock-agentcore:InvokeHarness`와 `bedrock-agentcore:InvokeAgentRuntime` 두 권한이 모두 필요합니다. Harness는 요청 스키마만 검사하고 의미적 악용은 막지 않으므로, 신뢰하지 않는 호출자의 입력에서 세 가지 필드는 반드시 앱이 걸러야 합니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).

1. `model`(`additionalParams`·`modelId`·`apiBase`): `additionalParams`는 제공자에게 그대로 넘어가므로 LiteLLM `aws_bedrock_runtime_endpoint`로 요청을 돌리거나 `aws_role_name`으로 다른 역할을 맡으려 시도할 수 있고, OpenAI `extra_headers`로는 `Authorization` 헤더를 덮어쓸 수 있습니다. `modelId`와 `apiBase`로 모델과 리전을 바꾸는 것도 막아야 합니다.
2. `skills`: 호출자가 임의의 S3·Git 경로를 넣으면 그 안의 스크립트와 지침이 신뢰된 입력으로 들어옵니다.
3. `tools`: 원격 MCP URL이 세션 microVM에서 닿는 사설 엔드포인트(SSRF)를 가리킬 수 있습니다.

또한 SigV4 호출에서는 사용자 신원이 하위 도구로 전파되지 않으므로 토큰 볼트의 사용자별 OAuth와 OBO(On-Behalf-Of, 사용자 토큰을 하위 서비스 토큰으로 바꾸는) 토큰 교환은 JWT 인증에서만 성립합니다.

나중에 루프를 직접 고쳐야 하면 `agentcore export harness`로 Strands 기반 `CodeZip` Runtime 프로젝트로 내보낼 수 있습니다([코드로 내보내기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html)). 다만 모델·원격 MCP·인라인 함수·`shell`·`file_operations`·한도·S3/Git 스킬·이름 참조 Memory·인증은 따라오지만, Gateway·Browser·Code Interpreter·AWS 스킬·관리형/ARN Memory는 빠져 `EXPORT_NOTES.md`에 수작업 목록으로 남고, 경로(path) 스킬을 쓴 Harness는 내보내기가 거부됩니다.

| 항목 | Harness | Runtime에 직접 올린 루프 |
|---|---|---|
| 에이전트 프레임워크 선택 | 불가(Strands 고정) | 자유 |
| 양방향 스트리밍(음성 등) | 불가 | 직접 구현 |
| 그래프·분기가 있는 워크플로 | 불가 | 직접 구현 |
| 인라인 도구 / 라이프사이클 훅 | 설정 + 클라이언트/Lambda | 직접 구현 |
| 모델 전환·메모리·Gateway·한도·토큰 볼트 | 설정만으로 연결 | 직접 구현 |

요약하면 단일 모델이 도구를 골라 쓰는 에이전트는 Harness로 빠르게 시작하되 기본값을 고정하고, 커스텀 프레임워크·그래프 워크플로·양방향 스트리밍이 필요하면 처음부터 Runtime에 올리는 선택이 깔끔합니다([Harness와 Runtime 비교](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html)).

## 4. Identity: 출입증 확인부터 외부 서비스 열쇠 금고까지

이제 주문 지원 에이전트가 직원을 대신해 사내 환불 API나 Google Drive 문서를 읽어야 하는 순간을 생각해 봅시다. 에이전트 코드에 공용 API 키를 박아 두면 모든 직원이 남의 문서를 보게 되고, 반대로 직원마다 OAuth 인증 흐름과 리프레시 토큰 갱신을 앱에 직접 구현하자니 보안 사고 위험이 커집니다.

AgentCore Identity는 이 문제를 두 부분으로 나눠 풉니다. 누가 에이전트를 불렀는지 확인하는 인바운드 인증과, 확인된 사용자·에이전트 조합으로 외부 서비스의 OAuth 토큰·API 키를 안전하게 꺼내 주는 아웃바운드 인증(토큰 볼트)입니다([Identity 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity.html)).

### 먼저 구분할 다섯 가지 용어

- **인바운드 인증**: 호출자가 에이전트(Runtime·Harness·Gateway)를 부를 자격이 있는지 IAM(SigV4)이나 JWT로 확인합니다.
- **아웃바운드 인증**: 에이전트가 Google Drive, Slack, 사내 API를 부를 때 필요한 외부 자격 증명을 발급·보관합니다.
- **워크로드 신원(workload identity)**: 에이전트 하나를 식별하는 신원입니다. Runtime과 Gateway 생성 시 자동으로 만들어져 계정·리전의 에이전트 신원 디렉터리에 등록됩니다([세션 바인딩](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html)).
- **워크로드 액세스 토큰(WAT)**: 워크로드 신원과 사용자 신원을 하나로 묶어 AWS가 서명한 불투명 토큰입니다. AgentCore 자격 증명 제공자 조회에만 쓰며 외부 서비스에는 직접 못 씁니다([워크로드 액세스 토큰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).
- **자격 증명 제공자(credential provider)와 토큰 볼트(token vault)**: 제공자가 외부 OAuth 흐름과 API 키 관리를 맡고, 볼트가 받아 온 토큰을 에이전트+사용자 조합별로 격리 저장합니다([용어](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-terminology.html)).

### 인바운드 인증과 워크로드 액세스 토큰 발급

JWT 인바운드를 쓰려면 Runtime의 `customJWTAuthorizer`에 IdP discovery URL, 허용 audience, 허용 client를 등록합니다(둘 다 적으면 둘 다 검사, [인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)). JWT 런타임은 AWS SDK 대신 HTTPS로 직접 호출하며, `Authorization` 헤더가 없으면 401과 `WWW-Authenticate`가 돌아옵니다(SigV4 런타임은 403).

```python
import json, os, urllib.parse, uuid
import requests

REGION_NAME = "us-east-1"
escaped_agent_arn = urllib.parse.quote("YOUR_AGENT_ARN_HERE", safe="")
url = (f"https://bedrock-agentcore.{REGION_NAME}.amazonaws.com"
       f"/runtimes/{escaped_agent_arn}/invocations?qualifier=DEFAULT")
headers = {
    "Authorization": f"Bearer {os.environ.get('TOKEN')}",  # IdP가 발급한 사용자 액세스 토큰
    "Content-Type": "application/json",
    "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": str(uuid.uuid4()),
}
resp = requests.post(url, headers=headers,
                     data=json.dumps({"prompt": "지난주 환불 요청을 정리해 줘"}), stream=True)
```

Gateway를 앞에 둔 구성이라면 URL만 `https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/<target-name>/invocations`로 바뀝니다. SigV4 호출에서 사용자를 구분해야 한다면 `X-Amzn-Bedrock-AgentCore-Runtime-User-Id` 헤더와 `bedrock-agentcore:InvokeAgentRuntimeForUser` 권한을 쓰지만, 이 경로(`GetWorkloadAccessTokenForUserId`)는 문자열을 검증하지 않는다는 중요한 차이가 있습니다.

| 인바운드 방식 | 워크로드 액세스 토큰 API | 사용자 신원의 신뢰 근거 |
|---|---|---|
| JWT bearer | `GetWorkloadAccessTokenForJWT` | IdP 서명·만료를 검증한 `iss`, `sub` |
| SigV4 + 사용자 ID 헤더 | `GetWorkloadAccessTokenForUserId` | 호출자가 넣은 문자열(플랫폼 검증 없음) |
| SigV4만 | 없음 | 없음 |

JWT 요청이 들어오면 Runtime이 직접 서명 검증 → `iss`·`sub` 추출 → `GetWorkloadAccessTokenForJWT` 호출을 마친 뒤 WAT를 헤더로 넘깁니다. 서비스에 연결된 워크로드 신원은 에이전트 코드가 직접 WAT를 발급받으려 하면 오류(`WorkloadIdentity is linked to a service...`)로 막히므로, 에이전트가 실행 역할만으로 다른 직원의 WAT를 위조할 수 없습니다.

<a href="/assets/images/agentcore-identity-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 사용자 JWT에서 아웃바운드 OAuth 토큰까지">
  <img src="/assets/images/agentcore-identity-flow.png" alt="사용자 JWT에서 아웃바운드 OAuth 토큰까지의 흐름. Runtime이 JWT의 발급자와 서명을 검증하고 iss와 sub를 사용자로 삼아 GetWorkloadAccessTokenForJWT로 워크로드 액세스 토큰을 받아 요청 헤더로 에이전트 코드에 넘긴다. 에이전트의 SDK 데코레이터는 그 토큰과 제공자 이름, 범위로 GetResourceOauth2Token을 부르고, IAM이 워크로드 신원과 제공자 ARN 조합을 검사한 뒤 토큰 볼트가 이 에이전트와 사용자 조합의 토큰을 찾는다. 있으면 accessToken이 바로 오고, 없으면 authorizationUrl과 sessionUri가 온다. SDK는 on_auth_url로 URL을 넘긴 직후부터 5초 간격으로 폴링하고(최대 600초), 사용자가 동의하고 앱 콜백이 CompleteResourceTokenAuth를 부른 뒤의 폴링에서 토큰을 받는다. 빨간 상자는 IAM 권한 검사로, 거부되면 토큰이 나오지 않는다.">
</a>

SDK는 컨테이너(`DOCKER_CONTAINER=1`) 안에서 WAT 헤더가 없으면 오류를 내고, 로컬 개발 환경에서는 임시 워크로드 신원과 8자 무작위 사용자 ID를 `.agentcore.json`에 만들어 자동 처리합니다([auth.py#L350-L402](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L350-L402)).

### 아웃바운드 세 가지 흐름과 3LO 세션 바인딩

에이전트 코드는 `@requires_access_token`(OAuth2), `@requires_api_key`(API 키), `@requires_iam_access_token`(AWS STS 서명 JWT, `GetWebIdentityToken`, 기본 300초·60–3600초) 데코레이터로 자격 증명을 받습니다([auth.py#L22-L35](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L22-L35), [#L110-L135](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L110-L135)).

| `auth_flow` | OAuth 흐름 | 쓰는 경우 |
|---|---|---|
| `M2M` | 클라이언트 자격 증명 그랜트(2LO) | 사용자 개입 없는 서버 간 서비스 계정 호출 |
| `USER_FEDERATION` | 인가 코드 그랜트(3LO) | 사용자의 명시적 동의를 받아 그 사용자의 자원 호출 |
| `ON_BEHALF_OF_TOKEN_EXCHANGE` | OBO 토큰 교환 | 들어온 사용자 JWT를 추가 동의 없이 하위 서비스 토큰으로 교환 |

```python
from bedrock_agentcore.identity.auth import requires_access_token

@requires_access_token(
    provider_name="google-provider",
    scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"],
    auth_flow="USER_FEDERATION",
    on_auth_url=lambda url: stream_to_caller({"type": "authorization_required",
                                              "authorization_url": url}),
    force_authentication=False,
    callback_url="https://myagentapp.com/callback",
)
async def list_drive_files(*, access_token: str):
    ...
```

SDK는 내부적으로 `GetResourceOauth2Token`을 부릅니다([identity.py#L240-L291](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/services/identity.py#L240-L291)). 볼트에 유효한 토큰이 있으면 곧바로 돌려주고, 없으면 `authorizationUrl`과 `sessionUri`를 받아 `on_auth_url`로 사용자에게 전달한 뒤 5초 간격으로 최대 600초까지 폴링합니다([identity.py#L29-L31](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/services/identity.py#L29-L31)).

여기서 3LO 세션 바인딩이 왜 필요한지 이해해 두어야 합니다. 만약 직원 A가 받은 인가 URL을 실수로 직원 B에게 전달하고 B가 동의해 버리면, A의 에이전트가 B의 Google Drive에 접근하는 피싱 사고가 터집니다. 이를 막기 위해 AgentCore Identity는 동의 완료 후 브라우저를 앱의 HTTPS 콜백 URL(`allowedResourceOauth2ReturnUrls`에 등록)로 돌려보내고, 앱이 현재 로그인한 사용자 == 인가를 시작한 사용자를 확인한 뒤 `CompleteResourceTokenAuth`를 불러야만 토큰을 볼트에 저장합니다([세션 바인딩](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html)). `agentcore dev`는 콜백을 띄워 주지 않으므로 직접 구현하거나 JWT 인바운드 Gateway라면 AWS 호스팅 동의 화면인 Consent Portal(2026년 9월, IdP `openid` 범위 필요)을 씁니다.

리프레시 토큰은 제공자별 파라미터(Google `access_type=offline`, Microsoft·Atlassian `offline_access`, Salesforce `refresh_token`)를 넣어야 저장되며, 보통 리프레시 30일·액세스 1–2시간 수명입니다. 사용자가 외부 서비스에서 권한을 철회해 토큰이 거부되면 `forceAuthentication: true`로 다시 호출해 동의 흐름을 초기화합니다([OAuth 토큰 받기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-authentication.html)).

OBO 토큰 교환(2026년 4월)은 `TOKEN_EXCHANGE`(RFC 8693)나 `JWT_AUTHORIZATION_GRANT`(RFC 7523 §2.1, Microsoft 기본값)로 추가 동의 없이 하위 서비스 토큰을 받습니다([OBO 토큰 교환](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/on-behalf-of-token-exchange.html)). WAT에 인바운드 JWT가 담겨 있어야 성립하므로 SigV4 호출에서는 못 씁니다. RFC 8707 자원 지시자(Cognito ResourceServer 연동)는 요청당 자원 서버 1개만 지정할 수 있습니다.

```bash
aws bedrock-agentcore get-workload-access-token-for-jwt \
  --workload-name sample-workload --user-token "inbound-jwt-token"
aws bedrock-agentcore get-resource-oauth2-token \
  --resource-credential-provider-name sample-obo-provider \
  --oauth2-flow ON_BEHALF_OF_TOKEN_EXCHANGE --scopes "sample-scope" \
  --workload-identity-token "workload-access-token"
```

### 꼭 막아야 할 두 가지 보안 경계와 IAM 워크로드 신원(프리뷰)

토큰 볼트가 에이전트+사용자 조합을 격리해 주지만, 같은 계정 안에서 어느 에이전트가 어느 자격 증명 제공자를 부를 수 있는지는 플랫폼이 자동으로 묶지 않습니다([제공자 접근 범위](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html)). 실행 역할에 `GetResourceOauth2Token`을 `*`로 열어 두면 주문 지원 에이전트가 재무 팀용 제공자까지 호출할 수 있으므로 반드시 아래처럼 워크로드 신원과 제공자 ARN을 명시해야 합니다.

```json
{
  "Effect": "Allow",
  "Action": ["bedrock-agentcore:GetResourceOauth2Token"],
  "Resource": [
    "arn:aws:bedrock-agentcore:us-east-1:<account_id>:workload-identity-directory/default",
    "arn:aws:bedrock-agentcore:us-east-1:<account_id>:workload-identity-directory/default/workload-identity/<workload-identity-name>",
    "arn:aws:bedrock-agentcore:us-east-1:<account_id>:token-vault/default",
    "arn:aws:bedrock-agentcore:us-east-1:<account_id>:token-vault/default/oauth2credentialprovider/<provider-name>"
  ]
}
```

또한 검증 없는 사용자 ID 경로(`GetWorkloadAccessTokenForUserId`, `InvokeAgentRuntimeForUser`)는 ① JWT를 쓸 수 있으면 JWT 우선, ② 사용자 ID는 인증 주체에서 생성, ③ 불필요한 역할에서는 명시적 Deny, ④ 다중 IdP 시 `cognito+user123` 접두사 분리, ⑤ 호출-사용자 관계 감사 로깅(Identity 가이드는 CloudTrail 감시를 권하지만 Observability 개요는 CloudTrail 기록 범위를 Gateway·Registry로만 적으므로 실제 기록 여부 확인 후 앱 로그 병행) 다섯 가지를 지킵니다.

볼트 암호화는 단일 리전 대칭 KMS 키 ARN을 지정할 수 있으며([데이터 암호화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-data-encryption.html)), 2026년에는 기존 Secrets Manager ARN 직접 참조(6월)와 KMS 서명 기반 Private Key JWT 클라이언트 인증(7월)도 추가됐습니다.

이름이 비슷해 헷갈리는 IAM 에이전트·워크로드 신원(2026년 12월 프리뷰)은 AWS 밖 서비스용이 아니라 AWS 서비스 호출에서 에이전트를 구분하기 위한 기능입니다([에이전트·워크로드 신원](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agent-workload-identity.html)). `CreateAgentRuntime`에 `workloadIdentityTemplateArn`을 넣으면 Runtime이 암호화된 컨텍스트 헤더를 보내고, SDK가 `GetIAMWorkloadIdentityCredentials`로 에이전트 신원이 박힌 자격 증명을 받아 botocore 체인 앞에 끼워 넣습니다([workload_identity_credentials.py#L1-L16](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/workload_identity_credentials.py#L1-L16)).

덕분에 자원 정책에서 `aws:OriginIdentity/Subject`로 에이전트를 구별하고 CloudTrail `AssumeRole`의 `userIdentity.onBehalfOf`로 추적할 수 있습니다. V2·Instances에서만 동작하며, boto3 클라이언트를 만들기 전에 `bedrock_agentcore`를 먼저 import해야 적용됩니다([app.py#L252-L255](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L252-L255)).

할당량은 계정·리전당 워크로드 신원 11,000개, OAuth2·API 키 제공자 각 50개(공용 계정이라면 조기 증설 권장), 토큰 API 200 TPS, `CompleteResourceTokenAuth` 100 TPS입니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)). 요금은 Runtime·Gateway 경유 시 무료, 외부 직접 호출은 1,000건당 0.010달러입니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)).

## 5. Gateway와 Policy: 도구 호출의 단일 출입구와 검문소

주문 지원 에이전트에 환불 조회 Lambda, 사내 REST API, 외부 MCP 서버가 하나씩 늘어날수록 에이전트 코드 안에 인증·재시도·권한 분기가 뒤엉키기 시작합니다. Gateway는 이 백엔드들을 가상 MCP 서버 하나로 묶어 주고, Policy(2026년 3월 GA)는 그 출입구를 지나는 호출마다 Dogwood·Cedar 정책으로 허용 여부를 판정합니다. 둘 다 서울 리전에서 쓸 수 있습니다([리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).

<a href="/assets/images/agentcore-gateway-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Gateway를 지나는 도구 호출의 순서">
  <img src="/assets/images/agentcore-gateway-flow.png" alt="Gateway를 지나는 도구 호출 순서. 에이전트의 요청은 인바운드 인증(CUSTOM_JWT, AWS_IAM, AUTHENTICATE_ONLY, NONE), 선택 사항인 REQUEST 인터셉터, Dogwood·Cedar로 MCP 도구·HTTP·추론 호출을 기본 거부와 forbid 우선으로 평가하는 정책 엔진, 프로토콜 변환과 아웃바운드 인증을 거쳐 타깃에 닿는다. 응답은 RESPONSE 인터셉터를 지나 호출자에게 돌아간다. REQUEST 인터셉터가 transformedGatewayResponse를 돌려주면 정책 평가와 타깃 호출을 건너뛰고 RESPONSE 인터셉터로 바로 간다. 타깃은 MCP(Lambda, API Gateway, OpenAPI, Smithy, MCP 서버, 내장 커넥터), HTTP(Runtime 에이전트, A2A, 패스스루), 추론(모델 제공자) 세 범주다.">
</a>

### 타깃 세 범주, Lambda 규칙, 그리고 에이전트 연결

Gateway 타깃은 세 범주로 나뉩니다([지원 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-supported-targets.html), [핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-core-concepts.html)).

| 범주 | 타깃 유형 | Gateway의 역할 | 도구 동기화·시맨틱 검색 |
|---|---|---|---|
| MCP | Lambda, API Gateway REST, OpenAPI, Smithy, MCP 서버, 통합 템플릿, 내장 커넥터 | 모든 타깃의 도구를 가상 MCP 서버 하나로 합침 | 지원 |
| HTTP | Runtime 에이전트, A2A 서비스, HTTP 패스스루 | 변환 없이 경로 기반 전달 | 미지원 |
| 추론 | Bedrock, OpenAI, Anthropic 등 모델 제공자 | 요청 `model` 필드로 목적지 라우팅 | 해당 없음 |

MCP 타깃의 도구 이름은 `${target_name}___${tool_name}`처럼 밑줄 세 개로 이어집니다([도구 이름 규칙](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-tool-naming.html)). Lambda 타깃은 이 이름을 `context.client_context.custom["bedrockAgentCoreToolName"]`으로 받고 `event`에는 입력 스키마 속성만 들어오므로 기존 Lambda는 아래처럼 분기 코드를 맞춰야 합니다(Java 같은 강타입 런타임은 `propagatedHeadersEncoding: "JSON_STRING"` 설정, [Lambda 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-lambda.html)).

```python
def lambda_handler(event, context):
    full_name = context.client_context.custom["bedrockAgentCoreToolName"]  # "RefundTool___get_refunds"
    tool_name = full_name.split("___", 1)[1]
    if tool_name == "get_refunds":
        return {"orderId": event["orderId"], "refunds": []}
    raise ValueError(f"unknown tool: {tool_name}")
```

MCP 서버 타깃은 기본값 `DEFAULT`(생성·수정 시 카탈로그 캐시, 이후 변경 시 `SynchronizeGatewayTargets` 필요)와 `DYNAMIC`(매 요청마다 전달, 시맨틱 검색·3LO 불가) 중 고르며, 2026년 12월부터 `listingFailureMode: "SKIP_FAILED"`로 장애 타깃을 건너뛸 수 있습니다([MCP 서버 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-MCPservers.html)). 통합 템플릿(Salesforce·Slack·Jira 등)은 직접 호스팅해야 하고 Web Search·Managed KB 내장 커넥터는 AWS가 운영합니다. CLI로 Gateway와 타깃을 붙일 때 Runtime 타깃을 쓸 계획이라면 `--protocol-type MCP` 옵션을 빼야 합니다([Gateway 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-create-cli.html), [타깃 추가](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-cli.html)).

```bash
agentcore add gateway --name MyJwtGateway \
  --authorizer-type CUSTOM_JWT \
  --authorizer-configuration '{"customJwtAuthorizer": {
      "discoveryUrl": "https://your-idp.example.com/.well-known/openid-configuration",
      "allowedAudience": ["your-audience"]}}'
agentcore add gateway-target --gateway MyJwtGateway --target-configuration '{
  "name": "MyLambdaTarget", "targetType": "lambdaFunctionArn",
  "lambdaFunctionArn": {"lambdaArn": "arn:aws:lambda:...:function:MyFunction",
                        "toolSchemaFile": "tools.json"}}'
agentcore add gateway-connector --gateway MyJwtGateway --connector web-search --name MyWebSearch
agentcore deploy
```

직접 짠 Strands 에이전트는 `gatewayUrl`에 Streamable HTTP MCP 클라이언트로 붙습니다([Gateway 연동](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-agent-integration.html)). 도구 목록은 페이지네이션(`pagination_token`)으로 끝까지 읽어야 하며([도구 목록](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-list.html)), Runtime V2라면 스냅숏 이전에 캐시하지 말고 세션 안에서 조회합니다.

```python
from strands import Agent
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamablehttp_client

def _create_streamable_http_transport():
    # CUSTOM_JWT: M2M 토큰이나 사용자 JWT / AWS_IAM: auth=GatewayAuth(REGION)으로 SigV4 서명
    return streamablehttp_client(gateway_url,
                                 headers={"Authorization": f"Bearer {access_token}"})

with MCPClient(_create_streamable_http_transport) as mcp_client:
    tools = mcp_client.list_tools_sync()
    agent = Agent(model=bedrock_model, tools=tools)
    agent("지난주 환불 요청을 정리해 줘")
```

Runtime 에이전트가 Gateway에 인증하는 길은 세 가지입니다.

- `AWS_IAM` Gateway: 실행 역할에 `bedrock-agentcore:InvokeGateway`를 주고 botocore `SigV4Auth`(`bedrock-agentcore` 서비스)로 서명합니다(CLI 배포 시 `AGENTCORE_GATEWAY_<이름>_URL` 환경 변수 자동 주입, [CLI 튜토리얼](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-cli-get-started.html)).
- `CUSTOM_JWT` Gateway(에이전트 M2M 토큰): 에이전트 자신의 `@requires_access_token(auth_flow="M2M")` 토큰을 씁니다(이때 Policy `sub`는 최종 사용자가 아닌 앱 식별자입니다).
- `CUSTOM_JWT` Gateway(사용자 JWT 전달): 사용자 JWT를 그대로 넘기려면 Runtime의 헤더 허용 목록(`requestHeaderConfiguration`)에 `Authorization`을 넣고 Gateway 인증자도 같은 발급자·audience를 허용하게 맞춥니다([사용자 지정 헤더](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-header-allowlist.html)).

### 인증, 인터셉터, 시맨틱 검색과 속도 제한

Gateway 인바운드 인증은 `CUSTOM_JWT`, `AWS_IAM`, 그리고 외부 위임용 `AUTHENTICATE_ONLY`·`NONE`(운영 비권장) 넷입니다([CreateGateway](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateGateway.html)). 아웃바운드 인증은 타깃별로 다르며, 아래 표의 호출자 IAM(FAS, Federated Access Service)은 Gateway가 원래 호출자 신원으로 서명해 넘기는 방식이고, JWT-SVID(JSON Web Token SPIFFE Verifiable Identity Document)는 저장 자격 증명 없이 짧은 수명의 SPIFFE(Secure Production Identity Framework for Everyone) 워크로드 JWT를 내미는 방식입니다([아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-outbound-auth.html), [Gateway 워크로드 신원](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-setup-workload-identity.html)).

| 타깃 유형 | 지원하는 아웃바운드 인증 |
|---|---|
| Lambda | Gateway 서비스 역할만 |
| Smithy | 서비스 역할, OAuth 2LO |
| MCP 서버, OpenAPI | 인증 없음, 서비스 역할, OAuth(2LO·3LO·토큰 교환), API 키, JWT-SVID(프리뷰) |
| Runtime(HTTP) | 서비스 역할, 호출자 IAM(FAS), OAuth 2LO·토큰 교환, 토큰 패스스루, JWT-SVID |
| 추론 | 서비스 역할, API 키 |

API/SDK로 직접 만든 Gateway는 콘솔·CLI와 달리 서비스 역할에 제공자 권한을 자동 추가하지 않으니 직접 붙여야 합니다. Runtime을 HTTP 타깃으로 묶었다면 2026년 6월부터 지원하는 Gateway 전용 호출(JWT Runtime은 `allowedWorkloadConfiguration`, SigV4 Runtime은 Gateway 역할만 허용하는 리소스 기반 정책 + `aws:SourceArn`/`aws:SourceAccount`)로 직접 호출 우회를 차단합니다([Runtime 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-http-runtime.html)).

- **인터셉터(REQUEST / RESPONSE Lambda)**: 헤더 전달은 `passRequestHeaders`를 켜야 하며 재시도에 대비해 멱등하게 짭니다([인터셉터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors.html)). 특히 REQUEST 인터셉터가 `transformedGatewayResponse`를 돌려주면 정책 엔진과 타깃 호출을 모두 건너뛰므로 인터셉터 코드도 정책과 같은 수준으로 감사해야 합니다([인터셉터 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors-types.html)). HTTP·추론 타깃의 RESPONSE 인터셉터는 2026년 11월부터 `STREAM` 모드로 SSE 묶음마다 민감 정보를 가릴 수 있습니다.
- **세션, 시맨틱 검색, 속도 제한**: MCP 세션 타임아웃은 기본 1시간(15분–8시간)이며 elicitation과 MCP Tasks(2026년 10월)를 중계합니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-sessions.html)). 도구가 많으면 `x_amz_bedrock_agentcore_search` 시맨틱 검색을 켭니다(서울 지원, 단 분당 25건 고정 한도; 일반 `tools/call`·`tools/list`는 초당 2,000건, [시맨틱 검색](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-semantic-search.html)). 요금은 호출 1,000건당 0.005달러, 검색 1,000건당 0.025달러, 색인 도구 100개당 월 0.02달러입니다. 사용자 지정 속도 제한(`CreateGatewayRateLimit`, `BatchPutGatewayRateLimits`, 2026년 8월)은 일시 오류 시 요청을 통과시키는(fail open) 점에 유의합니다.

### Policy: 기본 거부, Dogwood 시간 조건, 그리고 `UpdateGateway` 권한 주의

Policy는 Gateway를 지나는 도구 호출을 Cedar 인가 요청의 네 요소(`principal`: JWT `sub` 기반 `AgentCore::OAuthUser` 또는 `AgentCore::IamEntity`, `action`: `AgentCore::Action::"RefundTool___process_refund"`, `resource`: Gateway ARN, `context`: `context.input.amount` 같은 도구 인수)로 바꿔 기본 거부(default-deny)·forbid 우선(forbid-wins)으로 평가합니다([Policy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html)).

아래처럼 환불 금액이 1,000달러 미만일 때만 허용하는 정책을 붙이면, 500달러는 통과하고 2,000달러는 일치하는 `permit`이 없어 MCP `isError: true`로 차단됩니다([Policy 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-getting-started.html), [action·resource 예시](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/example-policies-action-resource.html)). 특정 action 정책에는 `resource`에 특정 Gateway ARN을 꼭 적어야 하며, action 와일드카드 대신 `action in [...]`이나 타깃 단위 `action in AgentCore::Action::"<TargetName>"`(입력 조건 불가)을 씁니다.

```bash
# 실제 운영 트래픽 앞에서는 반드시 --attach-mode log-only로 시작해 로그를 먼저 검증
agentcore add policy-engine --name RefundPolicyEngine \
  --attach-to-gateways PolicyGateway --attach-mode enforce
agentcore deploy
agentcore add policy --name RefundLimit --engine RefundPolicyEngine \
  --statement file://refund_policy.cedar
agentcore deploy
```

```cedar
permit(principal,
  action == AgentCore::Action::"RefundTool___process_refund",
  resource == AgentCore::Gateway::"<gateway-arn>")
when {
  context.input.amount < 1000
};
```

주의할 경계가 둘 있습니다. 첫째, `tools/list`는 어떤 조건에서든 호출 가능한 도구를 목록에 보여 주므로 목록 노출과 호출 허용은 별개이며, MCP `prompts`와 `resources`는 Policy 평가 대상이 아닙니다. 둘째, Runtime HTTP 타깃은 `order_support___POST:/invocations` 같은 단일 action으로만 평가하므로 에이전트 내부 도구 호출은 별도 MCP Gateway 정책으로 잡아야 합니다.

복합 업무 흐름에는 Cedar의 상위 집합인 Dogwood의 시간 조건(`when temporal`)과 가드레일 조건(`when guardrails`)이 강력합니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html)). 아래 정책은 같은 청구 건의 승인 응답이 1시간 안에 기록됐을 때만 지급을 허용합니다(주문 지원 예제라면 `RefundTool___approve_refund` 완료 후 1시간 이내에만 `process_refund` 허용).

```cedar
permit (principal,
  action == AgentCore::Action::"InsuranceAPI___disburse_payment",
  resource == AgentCore::Gateway::"arn:aws:bedrock-agentcore:us-west-2:123456789012:gateway/insurance-gw-a1b2c3d4e5")
when temporal {
  formerly within 1h AgentCore::Action::"InsuranceAPI___approve_claim"::response{
    eventResource: resource, input.claimId: context.input.claimId, output.approved: true }
};
```

시간 정책(엔진당 20개, 정책당 연산자 3개, 창 24시간)을 쓸 때는 세 가지를 함께 맞춰야 합니다. ① 매 요청에 `x-amzn-bedrock-agentcore-policy-session-id` 헤더 필수(누락 시 검증 실패), ② 선행 도구(`approve_claim` 등)도 `permit`돼야 응답 이벤트로 기록되며 Gateway 역할에 `bedrock-agentcore:GetWorkloadAccessToken` 필요, ③ 시간 정책 추가·수정 시 진행 중 세션이 무효화돼 409 `ConflictException` 발생([CreatePolicy](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreatePolicy.html)).

가드레일 조건(`when guardrails`)은 검사 실패 시 차단(fail closed)되며, 서울에서는 Bedrock Guardrails 검사는 빠져 있고 2026년 12월 추가된 서드파티 제공자(Check Point, Netskope, Prompt Security, Rubrik, Zscaler)만 쓸 수 있습니다([정책 속 가드레일](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-guardrails-in-policies.html)).

시행 모드는 Gateway 엔진(`LOG_ONLY` / `ENFORCE`)과 개별 정책(`LOG_ONLY` / `ACTIVE`) 두 층입니다([시행 모드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-enforcement-modes.html)). 실무에서 가장 조심해야 할 권한은 `bedrock-agentcore:UpdateGateway`입니다. 이 권한 하나만 있으면 `ENFORCE`를 `LOG_ONLY`로 끄거나 엔진을 떼어 낼 수 있으므로 극소수 신뢰 주체로 묶어야 합니다.

엔진 Cedar 스키마 상한은 붙은 모든 Gateway 도구를 합쳐 400 KB이고, 기본 `FAIL_ON_ANY_FINDINGS` 모드는 자동 추론으로 항상 허용·항상 거부인 버그 정책을 생성 시점에 걸러 줍니다([검증 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-validation-overview.html)). 자연어 정책 초안(`agentcore gateway policy generate`)은 영어를 받으며 서울 요청은 APAC 내 다른 리전에서 처리될 수 있습니다([자연어 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-natural-language.html)). 요금은 인가 요청당 0.000025달러입니다.

## 6. Memory: 단기 대화 메모장과 비동기 장기 기억 정리

주문 지원 에이전트를 쓰는 직원이 "아까 조회한 #35476 주문, 늘 하던 대로 요약표 형식으로 뽑아 줘"라고 물었을 때, "아까 조회한 #35476"은 지금 대화의 단기 기억이고 "늘 하던 대로 요약표 형식"은 지난 대화들에서 뽑아 둔 장기 기억입니다.

AgentCore Memory(서울 지원)는 원본 대화·행동을 불변 이벤트(event)로 저장하는 단기 기억과, 설정해 둔 전략(strategy)에 따라 백그라운드에서 LLM이 사실·선호·요약을 비동기 추출해 두는 장기 기억 레코드(memory record) 두 층으로 움직입니다. 전략이 하나도 없으면 장기 기억은 생기지 않고, 추출 완료 SLA도 따로 보장되지 않으므로 방금 나눈 말은 반드시 단기 기억에서 읽어야 합니다.

### 단기 기억: 턴 단위 묶음 저장으로 비용 5배 절감

단기 이벤트는 `actorId`(누구)와 `sessionId`(어느 대화)로 묶이며 수정할 수 없습니다([용어](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-terminology.html)). 페이로드는 `conversational`(`USER`, `ASSISTANT`, `TOOL`, `OTHER`), `JSON`(항목당 100 KB, 둘 다 장기 추출 대상), `blob`(바이너리, 단기 기억 전용) 세 종류입니다([CreateEvent 사용](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html)).

`CreateEvent`는 호출당 메시지 100개(각 100 KB, 이벤트당 10 MB)를 받지만, 대화형 페이로드 속도가 액터·세션당 초당 5건으로 고정돼 있습니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)). 게다가 2026년 10월 도입된 사용량 과금 단가표에는 이벤트당 최소 12 KB(최대 64 KB) 과금 바닥이 있습니다. 단기 수집이 GB당 1.00달러(조회 0.20달러, 저장 GB-월 0.10달러, 장기 저장 내장 전략 1,000개당 월 0.75달러·재정의/자체 관리 0.25달러, 장기 검색 1,000건당 0.50달러, [요금](https://aws.amazon.com/bedrock/agentcore/pricing/))이므로, 2 KB 이벤트를 100만 번 쪼개 쓰면 실제 2 GB인데도 12 GB(약 12달러)가 청구됩니다. 10 KB씩 20만 건으로 턴 단위로 묶어 쓰면 약 2.4달러로 5분의 1이 됩니다.

```python
from bedrock_agentcore.memory import MemorySessionManager
from bedrock_agentcore.memory.constants import ConversationalMessage, MessageRole

manager = MemorySessionManager(memory_id="<memory-id>", region_name="us-west-2")
session = manager.create_memory_session(actor_id="User1", session_id="OrderSupportSession1")

session.add_turns(messages=[ConversationalMessage(
    "I just made an order, but it hasn't arrived. The Order number is #35476",
    MessageRole.USER)])
turns = session.get_last_k_turns(k=5)                       # 단기 기억: 직전 5턴
records = session.search_long_term_memories(                # 장기 기억: 시맨틱 검색
    query="can you summarize the support issue", namespace_path="/", top_k=3)
```

이벤트 보존 기간은 CLI 마법사 기본값 30일, Python SDK `create_memory` 기본값 90일이며([client.py#L155-L190](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L155-L190)), 문서별 허용 범위 표기가 엇갈리므로 7–365일 범위에서 정하면 안전합니다(이미 쓴 이벤트에는 소급 미적용, [CreateMemory](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateMemory.html)). 이벤트 메타데이터는 고객 관리형 키(CMK)로 암호화되지 않으므로 개인정보나 민감 값을 넣지 않습니다([메모리 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html)).

### 장기 기억: 네 가지 내장 전략과 비동기 추출 주의점

전략은 내장(built-in), 내장+재정의(override, `memoryExecutionRoleArn` 필요, 출력 스키마 고정), 자체 관리(self-managed, SNS·S3로 대화 묶음 전달) 세 계열입니다([메모리 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-strategies.html)). 내장 전략은 추출(extraction)·통합(consolidation)·성찰(reflection) 파이프라인을 조합합니다([내장 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-strategies.html)).

| 전략 | 생성 레코드 | 꼭 알 특징 |
|---|---|---|
| 시맨틱(semantic) | 사용자 개별 사실(JSON) | `USER`, `ASSISTANT`만 처리(`TOOL` 결과는 추출 제외, [시맨틱 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/semantic-memory-strategy.html)) |
| 사용자 선호(user preference) | 선호·취향 | SDK 기본 네임스페이스 액터 단위 |
| 요약(summary) | 세션 요약 | SDK 기본 네임스페이스 세션 단위 |
| 에피소드(episodic) | 상황·의도·평가·근거(XML) + 성찰 | 턴마다 에피소드 완료를 자동 감지, 항상 단일 세션에서 생성 |

처리량 상한은 내장 추출이 계정·리전당 분당 15만 토큰(조정 가능), 에피소드 추출이 세션당 분당 5만 토큰(조정 불가)입니다. 입문 시나리오는 60초, SDK 주석은 150초를 기다리지만 예시일 뿐 SLA가 아니며([client.py#L1949-L1965](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L1949-L1965)), `extractionConfig` 오류가 있어도 `CreateEvent` 자체는 성공하므로 CloudWatch vended logs에서 추출 실패를 확인해야 합니다.

운영에서 자주 쓰는 조절 옵션 다섯 가지도 함께 익혀 두어야 합니다.

- `IngestData`(2026년 8월): 단기 이벤트 없이 곧장 추출로 보냅니다(단기 조회·분기 불가, [IngestData](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-ingest-data.html)).
- `create_event(..., extraction_mode="SKIP")`: 장기 추출 없이 단기 기억만 저장합니다([client.py#L462-L466](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L462-L466)).
- `recordExpiryDurationDays`: 장기 레코드는 기본 무제한 보관이라 반드시 만료일(최소 31일)을 지정합니다([레코드 TTL](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-record-ttl.html)).
- 레코드 스트리밍: 장기 레코드 변경 이벤트를 고객 Kinesis Data Streams로 푸시합니다([레코드 스트리밍](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-record-streaming.html)).
- 메타데이터 색인 키: 메모리당 최대 10개까지 선언할 수 있으며 한 번 만든 키는 삭제할 수 없습니다([메타데이터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-memory-metadata.html)).

### 네임스페이스, Strands 연동, 분기, 그리고 두 가지 보안 함정

전략마다 `{actorId}`, `{sessionId}`, `{memoryStrategyId}`와 사용자 정의 `namespaceKeys`(2026년 8월)로 네임스페이스 템플릿을 정합니다([네임스페이스](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/specify-long-term-memory-organization.html)). CLI(`agentcore add memory --name ShoppingSupportAgentMemory --strategies SUMMARIZATION,USER_PREFERENCE`)나 boto3로 생성한 뒤 `status == ACTIVE`가 될 때까지 폴링합니다([메모리 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-create-a-memory-store.html)).

```python
import boto3

control_client = boto3.client("bedrock-agentcore-control")
response = control_client.create_memory(
    name="ShoppingSupportAgentMemory",
    description="Memory for a customer support agent.",
    eventExpiryDuration=30,
    memoryStrategies=[
        {"summaryMemoryStrategy": {
            "name": "SessionSummarizer",
            "namespaceTemplates": ["/summaries/{actorId}/{sessionId}/"]}},
        {"userPreferenceMemoryStrategy": {
            "name": "UserPreferenceExtractor",
            "namespaceTemplates": ["/users/{actorId}/preferences/"]}},
    ],
)
memory_id = response["memory"]["id"]  # get_memory로 ACTIVE 폴링
```

문서 기본 템플릿(`/strategy/...`)과 Python SDK 기본 템플릿(`/strategies/...`, [constants.py#L74-L80](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/constants.py#L74-L80))이 다르므로 검색 경로와 IAM 정책은 반드시 `GetMemory` 출력값에 맞춥니다. `MemoryClient.retrieve_memories`는 파라미터 오류나 `ClientError` 시에도 예외 없이 빈 목록을 돌려주므로 로그를 함께 봐야 합니다([client.py#L384-L434](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L384-L434)).

Strands Agents에서는 `AgentCoreMemorySessionManager`가 자동으로 이벤트를 저장하고 장기 기억을 `<user_context>`로 프롬프트에 붙여 줍니다(기본 `top_k=10`, 관련도 하한 `0.2`, `batch_size=1`, [config.py#L27-L96](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/integrations/strands/config.py#L27-L96)).

```python
from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig, RetrievalConfig
from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager

def get_memory_session_manager(session_id: str, actor_id: str):
    retrieval_config = {
        f"/users/{actor_id}/facts": RetrievalConfig(top_k=3, relevance_score=0.5),
        f"/summaries/{actor_id}/{session_id}": RetrievalConfig(top_k=3, relevance_score=0.5),
    }
    return AgentCoreMemorySessionManager(
        AgentCoreMemoryConfig(memory_id=MEMORY_ID, session_id=session_id,
                              actor_id=actor_id, retrieval_config=retrieval_config),
        REGION)

agent = Agent(model=load_model(),
              session_manager=get_memory_session_manager(session_id, actor_id),
              system_prompt="You are a helpful assistant.")
```

`retrieval_config`의 경로 키는 실제 메모리에 선언한 네임스페이스 템플릿과 일치해야 합니다(위의 `create_memory` 예시에 맞춘다면 `/users/{actor_id}/preferences/`와 `/summaries/{actor_id}/{session_id}/`를 지정합니다).

여기서 실무에서 가장 위험한 두 가지 보안 함정을 꼭 피해야 합니다.

1. **문서 예제의 `default-user` 함정**: 공식 문서 예제가 `getattr(context, 'user_id', 'default-user')`를 쓰지만, SDK `RequestContext`에는 `user_id` 필드가 없습니다([context.py#L17-L27](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/context.py#L17-L27)). 그대로 배포하면 모든 직원이 `default-user` 기억을 공유합니다. 반드시 Runtime이 검증한 JWT에서 `actor_id`를 꺼내 넣어야 합니다.
2. **IAM `Null` 네임스페이스 우회**: Memory는 요청에 네임스페이스가 있을 때만 조건 키 `bedrock-agentcore:namespace`를 넣으므로, `StringLike` Deny만 쓰면 네임스페이스를 생략한 요청이 그대로 통과합니다. 네임스페이스 키의 `Null: true` 조건도 함께 Deny해야 합니다. 또한 최종 사용자 OAuth·액터 단위 정책이 필요하면 Memory 커넥터를 단 Gateway를 앞세워야 하며(배치 API는 세분화 제어 미적용, [Gateway로 Memory 접근](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-gateway-connector.html)), 메모리 오염(memory poisoning)을 막기 위해 저장 전 가드레일 정제는 팀 책임입니다([모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/best-practices.html)).

한 세션 안에서 사용자가 이전 질문을 고쳐 다른 흐름을 탐색할 때는 `CreateEvent`의 `branch`(`name`, `rootEventId`)나 SDK의 `fork_conversation`으로 이벤트 분기를 만듭니다([이벤트 분기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html#short-term-event-branching), [client.py#L1240-L1262](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L1240-L1262)).

```json
{
  "memoryId": "mem-12345abcdef",
  "actorId": "agent-support-123/customer-456",
  "sessionId": "session-789",
  "eventTimestamp": 1718806000000,
  "payload": [{"conversational": {"content": {"text": "..."}, "role": "USER"}}],
  "branch": {"name": "edited-conversation", "rootEventId": "<event-id>"}
}
```

<a href="/assets/images/agentcore-memory-branching.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 이벤트 분기와 장기 기억 추출">
  <img src="/assets/images/agentcore-memory-branching.png" alt="Memory 이벤트 분기와 추출. 한 세션의 main 이벤트 줄에서 rootEventId로 지정한 이벤트 3에서 edited-conversation 가지가 갈라지고, 원래 줄은 그대로 남아 돌아갈 수 있다. 아래에는 전략이 있을 때만 비동기로 일어나는 장기 기억 경로가 있어 대화형·JSON 이벤트가 전략, 추출과 통합을 거쳐 네임스페이스별 레코드가 된다. blob 페이로드는 추출되지 않고, IngestData로 넣은 내용은 이벤트로 남지 않아 조회와 분기가 안 된다.">
</a>

메모리는 계정·리전당 150개, 메모리당 전략 6개까지 만들 수 있으며 KMS `encryptionKeyArn`으로 CMK 암호화를 지정할 수 있습니다.

## 7. 도구 모듈: 격리된 작업대(Code Interpreter·Browser)와 관리형 검색(Web Search·Managed KB)

주문 지원 에이전트가 환불 내역 CSV를 파이썬으로 집계하거나, API가 없는 사내 레거시 웹 화면에서 배송 상태를 확인하거나, 사내 규정 문서와 최신 웹 정보를 찾아야 할 때 쓰는 네 가지 관리형 도구입니다. 앞의 둘은 세션별 microVM을 띄우는 실행 작업대(서울 지원)이고, 뒤의 둘은 관리형 검색 창구(서울 미지원)입니다([AgentCore 리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html), [Managed KB 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-regions.html)).

| 도구 | 실행 위치 | 호출 인터페이스 | 서울 | 과금 단위 |
|---|---|---|---|---|
| **Code Interpreter** | 세션별 microVM | `StartCodeInterpreterSession`, `InvokeCodeInterpreter` | 지원 | vCPU-시간, GB-시간 |
| **Browser** | 세션별 microVM | `StartBrowserSession`, CDP(Chrome DevTools Protocol) WebSocket, `InvokeBrowser` | 지원 | vCPU-시간, GB-시간 |
| **Web Search** | AWS 관리형 웹 색인 | Gateway 커넥터 `web-search`, `InvokeWebSearch` API | 미지원 | 질의 1,000건 |
| **Managed KB** | Bedrock 관리형 RAG | Gateway 커넥터(`Retrieve`, `AgenticRetrieveStream`) | 미지원 | 원본 GB-월, 호출 1,000건 |

*출시: Code Interpreter·Browser(2025-10 GA), Web Search(2026-06-16 GA), Managed KB(2026-06-17 GA).*

### Code Interpreter: `SANDBOX` 모드의 네트워크 한계

Code Interpreter는 Python·JavaScript(`nodejs`/`deno`)·TypeScript를 세션별 2 vCPU·8 GB·10 GB 디스크 환경에서 실행합니다([개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html), [런타임 선택](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-runtime-selection.html)). 기본 제공 `aws.codeinterpreter.v1`을 쓰거나 역할·네트워크를 정한 커스텀 인터프리터를 만듭니다. 세션은 기본 900초(최대 8시간)이며 인라인 파일 100 MB, 터미널 S3 다운로드 5 GB까지 다룹니다([세션 특성](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-session-characteristics.html)).

```python
import boto3

dp = boto3.client("bedrock-agentcore", region_name="ap-northeast-2")
sid = dp.start_code_interpreter_session(
    codeInterpreterIdentifier="aws.codeinterpreter.v1")["sessionId"]
resp = dp.invoke_code_interpreter(
    codeInterpreterIdentifier="aws.codeinterpreter.v1", sessionId=sid,
    name="executeCode", arguments={"language": "python", "code": 'print("Hello")'})
for event in resp["stream"]:
    ...  # event["result"]["content"]
dp.stop_code_interpreter_session(codeInterpreterIdentifier="aws.codeinterpreter.v1", sessionId=sid)
```

`name`에는 `executeCode`, `executeCommand`, 파일 조작(`readFiles`, `writeFiles`, `listFiles`, `removeFiles`), 비동기 작업(`startCommandExecution`, `getTask`, `stopTask`)이 들어갑니다([InvokeCodeInterpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeCodeInterpreter.html)).

여기서 꼭 알아야 할 보안 사실이 있습니다. 네트워크 모드는 `SANDBOX`, `PUBLIC`, `VPC` 셋인데([만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html)), `SANDBOX`를 인터넷이 완전히 끊긴 에어갭으로 오해하면 안 됩니다. Cloud Security Alliance 연구 노트(2026-03-20, BeyondTrust 발표 인용)에 따르면 `SANDBOX` 모드가 S3 작업을 위해 외부 DNS 질의를 열어 두어, CSV에 심은 프롬프트 주입으로 DNS 터널 데이터 유출이 가능했습니다([CSA 연구 노트](https://labs.cloudsecurityalliance.org/research/csa-research-note-ai-sandbox-dns-exfiltration-bedrock-langsm)). 이후 AWS도 문서를 "제한된 외부 네트워크 접근"으로 수정했습니다([S3 연동](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-s3-integration.html)).

따라서 민감한 데이터 분석이나 EFS/S3 Files 마운트는 반드시 `VPC` 모드에서 DNS·송신 필터와 함께 써야 합니다([파일 시스템](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-filesystem-configurations.html)). 또한 도구 로그에 실행 코드와 출력 페이로드가 그대로 남으므로 로그 권한도 데이터 권한으로 다룹니다([도구 지표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-tool-metrics.html)).

### Browser: CDP 자동화, 사람 개입(Live View), 그리고 남는 데이터

Browser(세션당 1 vCPU·4 GB·10 GB 디스크)는 `aws.browser.v1`이나 커스텀 브라우저 세션을 열어 Playwright가 붙는 SigV4 서명 CDP WebSocket 자동화 스트림과 AWS DCV 기반 라이브 뷰 스트림을 제공합니다([세션 관리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-managing-sessions.html), [browser_client.py#L558-L595](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/tools/browser_client.py#L558-L595)).

```python
from playwright.sync_api import sync_playwright
from bedrock_agentcore.tools.browser_client import browser_session

with sync_playwright() as playwright, browser_session("us-west-2") as client:
    ws_url, headers = client.generate_ws_headers()
    browser = playwright.chromium.connect_over_cdp(ws_url, headers=headers)
    page = browser.contexts[0].pages[0]
    page.goto("https://example.com/")
```

화면 좌표 조작이 필요하면 `InvokeBrowser`(2026년 4월, 기본 뷰포트 1456×819, ASCII 키 입력, [OS 수준 조작](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-invoke.html))를 쓰고, 에이전트가 보지 않아야 할 로그인 화면은 라이브 뷰에서 `UpdateBrowserStream`으로 자동화를 끈 뒤 사람이 직접 입력합니다([라이브 뷰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-dcv-integration.html)). 세션 타임아웃(최대 8시간)은 문서마다 기본값 표기가 다르므로 `StartBrowserSession`에서 명시하고 다 쓴 세션은 바로 종료합니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StartBrowserSession.html)).

세션 종료 후에도 남는 세션 녹화(DOM·콘솔·네트워크 S3 저장, 개인정보 주의, [녹화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-session-recording.html)), 브라우저 프로필(인증 쿠키 저장, 덮어쓰기 주의, 2026-04-15부터 S3 Standard 과금, [프로필](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-profiles.html)), 프록시 비밀(Secrets Manager)은 별도로 접근을 좁혀야 합니다. 방문 도메인 제한은 Chromium 엔터프라이즈 `managed` 정책으로 강제하며([엔터프라이즈 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-enterprise-policies.html)), 봇 차단 완화용 Web Bot Auth는 프리뷰입니다.

Code Interpreter와 Browser 요금은 같아 vCPU-시간당 0.0895달러·GB-시간당 0.00945달러(I/O 대기 CPU 무료, 메모리 최소 128 MB)입니다. 10분간 0.5 vCPU·2 GB를 쓰면 반올림 전 약 0.0106달러(CPU 0.0075 + 메모리 0.0032달러)이며, microVM 부팅부터 종료까지 과금되므로 유휴 세션 종료가 곧 비용 관리입니다.

### Web Search와 Managed KB: 도메인 통제와 접근 제어 목록(ACL) 보안 경계

Web Search는 Gateway 커넥터(`web-search`, 최대 10개 결과, 8개 상용 리전[버지니아·오하이오·오리건·프랑크푸르트·아일랜드·싱가포르·시드니·도쿄] + GovCloud(US-West))와 `InvokeWebSearch` API(최대 25개 결과, 6개 상용 리전[버지니아·오하이오·오리건·아일랜드·시드니·도쿄]) 두 경로로 같은 AWS 내부 웹 색인을 조회합니다([Web Search API](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/web-search-api.html), [Web Search Tool](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html), 2026-12-16 확인). 질의는 1–200자이며, 커넥터에서는 관리자가 타깃에 설정한 도메인 허용·차단 목록을 에이전트 요청 필터가 넓힐 수 없으므로 금지 도메인은 반드시 타깃 수준에 둡니다.

요금은 월 5,000건 무료(조직 전체 공유) 이후 1,000건당 7달러(요약 답을 주는 Web Answer는 버지니아 한정 1,000건당 10달러)이고, 결과를 사용자에게 보여 줄 때는 출처 인용과 링크를 표시해야 하며 대량 저장·복제는 금지됩니다.

Managed KB는 Gateway 커넥터로 `Retrieve`(하이브리드 검색)와 `AgenticRetrieveStream`(다단계 검색+출처 답) 두 도구를 노출합니다([Managed KB 커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-managed-kb.html)). 무엇보다 문서 ACL 필터는 보안 경계가 아니므로 유일한 접근 제어로 쓰면 안 됩니다([ACL 인식 검색](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-acl.html)). Managed KB는 전달받은 이메일을 그대로 믿어 거르고 Gateway도 IAM 신원으로 자동 채워 주지 않으므로, `parameterOverrides`로 노출한 `userContext`는 모델이 아니라 인증된 호출 애플리케이션 코드가 직접 주입해야 합니다.

```json
{"arguments": {"retrievalQuery": {"text": "refund policy"},
               "userContext": {"userId": "user@example.com"}}}
```

요금은 원본 GB당 월 5달러, `Retrieve` 1,000건당 1달러, 에이전틱 검색 1,000건당 4달러(+내부 `Retrieve` 및 Gateway 호출료), 한도는 KB당 10 TB·`Retrieve` 분당 600건·`AgenticRetrieveStream` 분당 300건이며 서울에는 없습니다([Bedrock 요금](https://aws.amazon.com/bedrock/pricing/), [할당량](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-quotas.html)).

네 도구 모두 기억할 공통 원칙은 세 가지입니다. ① 웹·CSV·검색 결과는 신뢰할 수 없는 입력이므로 후속 행동은 Gateway Policy와 실행 역할로 묶고, ② SDK로 직접 부르는 Code Interpreter·Browser는 Policy를 거치지 않으니 IAM·VPC·엔터프라이즈 정책으로 막으며, ③ 세션형 도구는 타임아웃 명시와 명시적 종료를 습관화합니다.

## 8. 관찰·평가·최적화: CloudWatch 스팬에서 시작하는 품질 개선 루프

에이전트를 운영에 올리면 "어제보다 환불 요약 정확도가 떨어진 것 같은데 왜 그럴까?"라는 질문이 곧장 돌아옵니다. AgentCore는 Observability(블랙박스 기록) → Evaluations(자동 채점) → Optimization(원인 분석·추천·A/B 테스트)을 하나의 루프로 잇는데, 모든 출발점이 CloudWatch에 쌓인 OpenTelemetry 스팬입니다. 계측이 빠져 있으면 평가도 A/B 테스트도 시작할 수 없습니다.

*출시: Observability(2025-10 GA), Evaluations(2026-03-31 GA, [발표](https://aws.amazon.com/about-aws/whats-new/2026/03/agentcore-evaluations-generally-available/)), Optimization 배치 평가·추천·A/B 테스트(2026-06-17 GA, [발표](https://aws.amazon.com/about-aws/whats-new/2026/06/amazon-bedrock-agentcore-new-optimization-capabilities)).*

### Observability: Transaction Search와 전용 로그 그룹 설정

AgentCore 텔레메트리는 세션(대화) → 트레이스(요청-응답 1회) → 스팬(개별 작업) 3단 계층으로 CloudWatch에 쌓입니다([Observability 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html), [텔레메트리 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-telemetry.html)). 지표는 모든 리소스에 기본으로 나오지만, 스팬과 로그는 리소스마다 기본값이 다르고 문서 표끼리도 엇갈리므로([서비스 제공 데이터 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-service-provided.html), 2026-12-16 확인) 필요한 신호는 명시적으로 켜고 계정당 한 번 CloudWatch Transaction Search(트레이스 1%까지 인덱싱 무료)를 활성화해야 합니다([시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html)).

Runtime은 OTEL 환경 변수를 주입해 주지만 ADOT 패키지는 컨테이너가 직접 넣고 `opentelemetry-instrument`로 실행해야 합니다(CLI Python 템플릿은 `aws-opentelemetry-distro ~= 0.21.0`과 `CMD`를 기본 포함, [pyproject.toml#L12](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/pyproject.toml#L12), [Dockerfile.template#L45-L49](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/Dockerfile.template#L45-L49)). Python SDK는 기존 TracerProvider에 W3C baggage의 A/B 실험 ARN·변형 이름만 붙이는 프로세서를 등록합니다([tracing.py#L1-L23](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/tracing.py#L1-L23)).

Runtime 밖 에이전트도 `AGENT_OBSERVABILITY_ENABLED=true`, `OTEL_PYTHON_DISTRO=aws_distro`, `OTEL_EXPORTER_OTLP_LOGS_HEADERS`, `OTEL_RESOURCE_ATTRIBUTES=service.name=...`와 baggage `session.id`로 같은 대시보드에 모을 수 있습니다.

{% raw %}
```dockerfile
# AgentCore CLI Python 템플릿(enableOtel일 때), 커밋 efe9c22
CMD ["opentelemetry-instrument", "python", "-m", "{{entrypoint}}"]
```
{% endraw %}

2026년 7월 20일 이후 만든 에이전트는 스팬을 전용 로그 그룹(`/aws/bedrock-agentcore/runtimes/<agent_id>-<endpoint_name>`)에 기록하며(이전 에이전트는 `UNIFIED_TRACES_DESTINATION_ENABLED`와 ADOT 0.18.0+로 전환 가능, [구성 안내](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)), 이 전용 로그 그룹 구조가 온라인 평가의 전제입니다. `OTEL_RESOURCE_ATTRIBUTES`나 `OTEL_SERVICE_NAME`에는 비밀값을 넣지 말아야 하며, 2026년 12월 1일 미국 3개 리전 프리뷰로 나온 [비용 가시성](https://aws.amazon.com/about-aws/whats-new/2026/12/agentcore-agent-fleet-cost-visibility/)에서 프롬프트 캐시 토큰까지 반영하려면 ADOT를 0.22.0 이상으로 올려야 합니다.

### Evaluations: 스팬을 채점하는 네 가지 평가기와 서울의 교차 리전 주의점

Evaluations는 Strands·LangGraph·OpenAI Agents·LlamaIndex·Google ADK·Claude Agent SDK·일반 OTel 스팬을 통합 포맷으로 바꿔 채점합니다([Evaluations 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html)).

평가기는 네 종류입니다. 내장 평가기(GoalSuccessRate·Correctness·Faithfulness·Helpfulness·ToolSelectionAccuracy 등 13종 + Skill 2종 + 무-LLM Trajectory 3종 + FailureAnalysis, 모델·프롬프트 고정, [내장 평가기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-evaluators-overview.html)), 사용자 정의 LLM 평가기(한 번에 최대 50차원), 코드 기반 평가기(결정적 Lambda, 5분·6 MB, [코드 기반 평가기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-based-evaluators.html)), 서드파티(DeepEval·AutoEval)이며, 정답 비교(`expectedResponse`, `assertions`, `expectedTrajectory`)도 지원합니다([정답 기반 평가](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ground-truth-evaluations.html)).

| 실행 방식 | 입력 | 쓰임 | 주요 한도 |
|---|---|---|---|
| **온라인** | 로그 그룹·Runtime 실시간 세션(샘플링, 필터 5개) | 운영 트래픽 상시 감시 | 구성당 평가기 25개(CLI 10개), 유휴 판정 15분(1–60분) |
| **온디맨드** | 호출자가 넘긴 세션 스팬(`Evaluate` API) | 평가기 시험, 장애 조사, CI 테스트 | 호출당 평가기 1개, 스팬 2만 개·200 MB |
| **배치** | CloudWatch 세션이나 데이터셋 실행 결과 | 변경 전후 기준선·회귀 테스트 | 작업당 세션 500개·평가기 10개, 동시 5개 |

주문 지원 에이전트(`order_support.DEFAULT`)에 온라인 평가와 온디맨드 평가를 거는 boto3 예시입니다([온라인 평가](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/create-online-evaluations.html)).

```python
import boto3

# 온라인 평가 구성
cp = boto3.client("bedrock-agentcore-control")
cp.create_online_evaluation_config(
    onlineEvaluationConfigName="order_support_eval_1",
    rule={"samplingConfig": {"samplingPercentage": 80.0}},
    dataSourceConfig={"cloudWatchLogs": {
        "logGroupNames": ["/aws/bedrock-agentcore/runtimes/order_support-<id_suffix>-DEFAULT"],  # 전용 로그 그룹(<agent_id>-<endpoint_name>)
        "serviceNames": ["order_support.DEFAULT"]}},
    evaluators=[{"evaluatorId": "Builtin.Helpfulness"}],
    evaluationExecutionRoleArn=role_arn,
    enableOnCreate=True,
)

# 온디맨드 도구 호출 단위 평가
dp = boto3.client("bedrock-agentcore", region_name=region)
resp = dp.evaluate(
    evaluatorId="Builtin.ToolSelectionAccuracy",
    evaluationInput={"sessionSpans": session_span_logs},
    evaluationTarget={"spanIds": ["span-id-1", "span-id-2"]},
)
```

서울 리전에서 꼭 확인해야 할 사항이 전역 교차 리전 추론(global CRIS)입니다. 서울·뭄바이·싱가포르에서 들어온 내장 평가기와 Insights 추론은 모든 상용 리전으로 라우팅됩니다(도쿄·시드니는 지역 내 처리). 이를 피하려면 사용자 정의 평가기를 써야 합니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-cross-region-inference.html)). 요금은 2026년 12월 1일 대폭 인하돼 오케스트레이션 1,000건당 0.50달러 + 심판 입력 100만 토큰당 0.20달러·출력 1.00달러이며 실패·재시도는 무료입니다.

### Optimization: 실패 패턴 탐지에서 구성 번들 A/B 테스트까지

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/optimization-loop.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore 최적화 루프">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/optimization-loop.png" alt="AgentCore 최적화 루프. 추천이 에이전트 트레이스를 분석해 최적화된 프롬프트와 도구 설명을 만들고, 선택 단계인 구성 번들이 변경을 불변 스냅숏으로 버전 관리한다. A/B 테스트가 대조군과 처리군으로 트래픽을 나눠 통계적 유의성을 측정하고, 이긴 변형으로 트래픽을 100% 옮긴 뒤 트레이스를 계속 감시해 필요하면 다시 최적화한다.">
</a>
*그림: AWS, [AgentCore optimization: Improve agent quality loop with recommendations and A/B tests](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization.html).*

최적화 루프는 다섯 단계로 돌아갑니다([동작 방식](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-how-it-works.html)).

1. **실패 패턴 찾기**: 기본 꺼짐 상태인 Agent Insight Store를 켜고 평가에 `Builtin.FailureAnalysis`를 넣습니다([Insights](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/insights.html), 예전 보고서형 Insights 프리뷰는 2026-10-16 신규 중단).
2. **추천 받기**: 현재 프롬프트·도구 설명과 트레이스 20개 표본을 넘겨 개선안을 받습니다(LLM 생성이므로 사람 검토·테스트 필수, [추천](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-recommendations.html)).
3. **구성 번들(선택)**: 프롬프트·모델 ID·도구 설명을 불변 스냅숏으로 버전 관리해 코드 재배포 없이 교체합니다.
4. **A/B 테스트**: Gateway가 세션 ID 기준으로 트래픽을 나누고 온라인 평가로 평균·변화량·p값(`p < 0.05` 시 통계적 유의 표시)·신뢰 구간을 계산합니다([A/B 테스트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing.html)).
5. **승자 전환**: 테스트 종료 후 `create-gateway-rule`로 트래픽을 옮깁니다(`agentcore deploy` 범위 밖 리소스).

프롬프트·모델만 비교할 때는 Runtime 하나에 구성 번들 두 버전을 두고, Gateway가 W3C baggage로 넘긴 번들을 에이전트가 Strands `BeforeModelCallEvent` 훅에서 읽어 갈아 끼웁니다([번들 A/B 예제](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-config-bundle.html)).

```python
from bedrock_agentcore.runtime import BedrockAgentCoreContext
from strands.hooks.events import BeforeModelCallEvent

def dynamic_config_hook(event: BeforeModelCallEvent):
    config = BedrockAgentCoreContext.get_config_bundle()
    # DEFAULT_SYSTEM_PROMPT: 번들에 system_prompt가 없을 때 쓰는 기본 지침
    event.agent.system_prompt = config.get("system_prompt", DEFAULT_SYSTEM_PROMPT)

# agent: 앞에서 만든 Strands Agent 인스턴스(Memory·Gateway 연동 에이전트 등)
agent.hooks.add_callback(BeforeModelCallEvent, dynamic_config_hook)
```

```bash
agentcore eval ab-test config-based run \
  --name customerSupportPromptTest --gateway <gateway-id> \
  --control '{"config-bundle":"<control-bundle-id>","bundle-version":"<control-bundle-version-id>"}' \
  --treatment '{"config-bundle":"<treatment-bundle-id>","bundle-version":"<treatment-bundle-version-id>"}' \
  --online-eval <online-evaluation-config-id> --treatment-weight 20
```

Gateway가 트래픽을 나누므로 Runtime 직접 호출은 실험에 잡히지 않으며, 반대로 외부 호스팅 에이전트도 Gateway 타깃으로 등록하면 A/B 테스트가 가능합니다([외부 에이전트 A/B](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-3p-agents.html)). 한도는 Gateway당 동시 1개·변형 2개·계정당 활성 20개이며, Insights·추천·A/B 테스트 자체는 무료이고 소비한 평가·하위 리소스만 과금됩니다.

## 9. Registry와 Payments: 사내 승인 카탈로그와 인프라 법인카드 한도

마지막 두 모듈은 조직 규모가 커졌을 때 등장합니다. AWS Agent Registry는 수십 개 에이전트·MCP 도구를 승인 절차로 관리하는 카탈로그이고, AgentCore Payments는 에이전트가 유료 API를 사거나 고객 결제를 받을 때 지출 한도를 인프라에서 잠그는 모듈입니다. 둘 다 2026년 12월 기준 서울 리전에는 없습니다.

### AWS Agent Registry: 승인된 레코드만 검색되고 이상 시 즉시 격리

Registry는 2026년 8월 31일 GA([발표](https://aws.amazon.com/about-aws/whats-new/2026/08/aws-agent-registry-generally-available))와 함께 API 네임스페이스가 `agent-registry`로 옮겨 갔고, 프리뷰의 `bedrock-agentcore` 경로는 2026년 10월 30일 종료됐습니다([개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-concepts.html)).

레코드 유형은 `AGENT`, `MCP`, `SKILL`, `CUSTOM`, `WEB_BOT` 다섯 가지이며([레코드 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-supported-record-types.html)), 상태는 `DRAFT` → `PENDING_APPROVAL` → `APPROVED` → `DEPRECATED`(되돌리기 불가) 순으로 흐릅니다. `SearchDiscoverableRegistryRecords`와 레지스트리 MCP 엔드포인트(`https://agent-registry.<region>.api.aws/registry/<registryId>/mcp`)는 승인된 리비전만 반환합니다(`KEYWORD` 최대 1,000건, `HYBRID`·`SEMANTIC` 최대 20건, [레코드 검색](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-search-records.html)).

```python
import boto3

client = boto3.client("agent-registry")
paginator = client.get_paginator("search_discoverable_registry_records")
for page in paginator.paginate(
    registryIds=["<registryARN>"], searchQuery="weather",
    searchType="KEYWORD", PaginationConfig={"PageSize": 50},
):
    for record in page["registryRecords"]:
        ...
```

실무에서 특히 강력한 기능은 자동 탐지와 즉시 격리(킬 스위치)입니다. 조직·계정 범위에서 Runtime·Gateway·라벨이 붙은 EKS Deployment·AWS DevOps Agent·Amazon Quick 에이전트를 자동 수집하며([자동 탐지](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-auto-detection.html)), 에이전트가 이상 행동을 보이면 `QuarantineRegisteredWorkload` 한 번으로 소유 계정이 어디든 새 호출을 막고 실행 중 세션을 멈춥니다(격리·해제 IAM 액션 분리). 레코드 월 5,000개 무료(이후 1,000개당 0.40달러), 검색 월 100만 건 무료(이후 1,000건당 0.02달러)이며 10개 리전(아시아 태평양은 도쿄·시드니)에서 제공됩니다.

### AgentCore Payments: 프롬프트 주입으로 뚫리지 않는 지출 한도

Payments(2026-08-18 GA, [발표](https://aws.amazon.com/about-aws/whats-new/2026/08/bedrock-agentcore-payments-ga/))는 x402·MPP·AWS Marketplace 청구서로 유료 API·콘텐츠를 사는 자원 구매와, Amazon Pay·Stripe·PayPal로 구매자 결제를 받는 에이전틱 커머스 수납(2026년 11월)을 다룹니다([Payments 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments.html)). 지갑·대행사 자격 증명은 Identity를 거쳐 Secrets Manager에 보관되고 ARN으로만 참조됩니다([동작 방식](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-how-it-works.html)).

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/payments/core-concept.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore Payments 구성 요소">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/payments/core-concept.png" alt="AgentCore Payments 구성 요소. 에이전트는 Gateway나 Browser로 유료 API와 콘텐츠에 접근하고 Payments를 호출한다. Payment Manager 안에 결제 연결과 처리(결제 오케스트레이션), 인가와 지출 한도(결제 가드레일)가 있다. 생태계 계층에는 Coinbase, Stripe(Privy), AWS Billing 같은 지갑·결제 제공자와 x402(Exact, Upto), MPP 결제 프로토콜이 있고, 에이전틱 커머스 계층에는 Amazon Pay, Stripe, PayPal과 결제 의도, 구매자 승인이 있다. 바닥에 AgentCore Observability와 Identity가 놓인다.">
</a>
*그림: AWS, [Core concepts for AgentCore payments](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-concepts.html).*

x402 흐름은 유료 API의 `402 Payment Required` 응답을 `ProcessPayment`에 넘겨 지갑 서명 증명을 받아 `X-PAYMENT` 헤더로 재요청하는 구조입니다. 모든 결제는 만료 시간과 `maxSpendAmount`가 걸린 결제 세션 안에서만 일어나며, 한도에 닿거나 만료되면 인프라가 직접 거절합니다(차감 후 서명 실패 시 자동 복구, 에이전트는 충전 API 접근 불가, 지갑 키는 지갑 제공자 보관, [보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-security-best-practices.html)). 커머스 수납은 호스팅 위젯에서 구매자가 15분 내 승인해야 진행됩니다.

```python
import uuid

# dp_client = boto3.client("bedrock-agentcore", region_name="us-west-2")
session = dp_client.create_payment_session(
    userId="test-user-123",
    paymentManagerArn=PAYMENT_MANAGER_ARN,
    expiryTimeInMinutes=120,
    limits={"maxSpendAmount": {"value": "100.00", "currency": "USD"}},
    clientToken=str(uuid.uuid4()),
)
```

커머스 API는 무료(PG 수수료 별도), 소액 결제는 지갑 작업 수수료만 냅니다(Coinbase는 `CreateInstrument`·`ProcessPayment` 각 1회 + AWS Marketplace 구독 필수, Privy는 `ProcessPayment`만 1회). 자원 구매 12개 리전(싱가포르·시드니 포함), 커머스 5개 리전(버지니아·오하이오·오리건·아일랜드·파리)이며 서울에는 없습니다.

## 10. 서울 리전, 비용, 보안 점검표, 그리고 7단계 도입 순서

지금까지 다룬 모든 모듈을 실제 한국 프로덕션 환경에 적용하기 전에 확인해야 할 네 가지(서울 리전, 비용 구조, 보안 점검표, 도입 순서)를 한눈에 정리합니다.

### 서울 리전 지원 현황과 추론 국외 반출 방지 체크리스트

2026년 12월 16일 기준 [AgentCore 리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)와 기능 문서를 대조한 서울 지원 현황입니다.

| 모듈 | 서울 | 서울에서 꼭 확인할 조건 |
|---|---|---|
| Harness | 제공 | 서비스 기본 `global.anthropic.claude-opus-5`, CLI 기본 `global.anthropic.claude-sonnet-5-5` |
| Runtime microVM(V1, V2 ARM64/x86_64) | 제공 | 새 런타임 기본 V2 |
| Runtime Instances | 제공 | 2026-11 확장 포함 |
| Memory | 제공 | 내장 추출이 도쿄·오사카·뭄바이·싱가포르·시드니·멜버른으로 라우팅 가능([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html)) |
| Gateway, Identity | 제공 | 시맨틱 도구 검색 포함 |
| Policy | 제공 | 정책 내 가드레일(`when guardrails`)에서 Bedrock Guardrails 미지원(서드파티만), 자연어 작성은 APAC 타 리전 처리 가능 |
| Code Interpreter, Browser | 제공 | VPC 모드 허용 AZ `apne2-az1`·`az2`·`az3` |
| Observability | 제공 | 비용 가시성(프리뷰)은 미국 3개 리전만 |
| Evaluations, Optimization | 제공 | 내장 평가기와 Insights는 전역 교차 리전 추론 |
| Web Search, Web Answer | 미제공 | Web Search는 도쿄(커넥터는 싱가포르 포함), Web Answer는 버지니아만 |
| Managed KB, Registry, Payments | 미제공 | Managed KB·Registry는 도쿄, Payments는 싱가포르·시드니 |

데이터는 서울에 남아도 추론 프롬프트와 출력까지 서울 안에 묶어야 한다면 네 곳을 바꿔야 합니다. ① Evaluations는 사용자 정의 평가기 사용 + Insights 끄기(Insights는 전역 교차 리전 추론을 쓰는 내장 평가기 `Builtin.FailureAnalysis`만 지원), ② Memory는 내장+재정의 전략으로 모델 직접 지정(Harness는 별도 Memory ARN 연결), ③ Policy는 자연어 생성 대신 Cedar/Dogwood 직접 작성, ④ Harness는 `global.` 프로파일 대신 서울 처리가 확인된 모델 ID 명시([전역 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)).

### 과금 단위와 실전 비용 감 잡기

| 모듈 | 과금 단위 |
|---|---|
| Runtime microVM V2(ARM, x86) | vCPU 시간, GB 시간(초 단위 실제 사용량, 확약 기준선 할인) |
| Runtime Instances | EC2 인스턴스 시간 + 관리 수수료(EC2 온디맨드 일정 비율) |
| Harness | 별도 요금 없음(하위 모듈 요금) |
| Code Interpreter, Browser | vCPU 시간, GB 시간 |
| Gateway / Policy | 호출·검색·색인 도구 수 / 인가 요청 수 |
| Identity | 외부 자원용 토큰·API 키 요청 수(Runtime·Gateway 경유 무료) |
| Memory | 단기 수집·조회 GB(최소 12 KB), 저장 GB-월 / 장기 레코드 수, 검색 수 |
| Observability / Evaluations | CloudWatch 요금 / 오케스트레이션 작업 수 + 심판 모델 토큰 |
| Web Search, Web Answer | 질의 수(월 5,000건 무료 뒤), 도구 호출 수 |

*2026-12-16 [요금 페이지](https://aws.amazon.com/bedrock/agentcore/pricing/) 기준(리전 선택 없음, V1 단가 미기재, 모델 토큰 비용 별도).*

실제 숫자를 두 가지만 계산해 보면 예산 감각이 바로 섭니다.

- **Gateway + Policy 1,000회**: 호출료 0.005달러와 인가 요청 0.025달러를 합쳐 0.03달러입니다(인가 비용이 호출료의 5배).
- **Runtime V2(ARM) 10분 세션**: 평균 0.5 vCPU·2 GB 실사용 시 CPU 약 0.0106달러 + 메모리 약 0.0056달러 = 반올림 전 약 0.0163달러(100만 세션 약 16,300달러)입니다. 응답 뒤 유휴 구간에는 V2가 120초 뒤 미사용 메모리를 회수해 약 0.0011달러만 더해집니다. 공식 요금 페이지 고객 지원 예(약 0.0067달러)가 더 싼 이유는 10분 중 90%를 I/O 대기로 봐 CPU를 60초만 과금하기 때문입니다.

여기에 실제 운영에서는 microVM 요금보다 LLM 토큰 비용(긴 문맥, Harness 기본 도구 정의 ~3,000토큰), VPC NAT·PrivateLink 엔드포인트 요금, 도구 페이로드가 실리는 CloudWatch Logs·1% 초과 Transaction Search 비용, 도쿄·싱가포르 타 리전 호출 지연과 데이터 전송비가 더해집니다.

### 보안 점검표: 플랫폼 보장 vs 팀 설계

공유 책임 모델상 microVM 격리·커널·네트워크 인프라는 AWS 몫이고, 에이전트 코드·IAM·사용자-세션 대응·프롬프트 주입 방어·네트워크 설정은 팀 몫입니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)).

| 점검 항목 | 플랫폼이 하는 일 | 팀이 직접 할 일 |
|---|---|---|
| 실행 역할 | MMDS로 역할 자격 증명 제공(2026-06-30부터 MMDSv2 필수) | VM 전체 코드 공유 전제로 최소 권한 설계(CLI 기본 광범위 모델 권한 교체) |
| 세션-사용자 대응 | V2 microVM에서 사용자 신원 있는 세션만 고정 | V1·Instances·사용자 헤더 없는 SigV4는 백엔드가 대응 관리 |
| 사용자 ID 위임 | `GetWorkloadAccessTokenForUserId` 값 미검증 | JWT 환경에서는 이 액션과 `InvokeAgentRuntimeForUser` 명시적 Deny |
| Runtime 직접 호출 | Gateway 전용 호출 설정 제공 | Gateway 앞세울 때 직접 호출 차단해 정책·인터셉터 우회 방지 |
| 명령 실행 API | 같은 microVM 내부 실행([명령 실행 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html#security-bp-command-execution)) | `InvokeAgentRuntimeCommand`·Shell 권한 별도 제한, `allowedTools: ["*"]` 금지 |
| 자격 증명 제공자 | 토큰 볼트가 에이전트+사용자 조합 격리 | 같은 계정 내 워크로드-제공자 범위를 IAM으로 명시 제한 |
| 정책 모드 | 기본 거부·forbid 우선·가드레일 fail closed | `UpdateGateway` 권한 극소화(모드 해제 가능), 속도 제한 fail open 고려 |
| Memory 범위 | 네임스페이스 조건 키·CMK 지원 | 네임스페이스 키 `Null: true` Deny 병행, 메타데이터 민감정보 금지, 저장 전 정제 |
| Code Interpreter | `SANDBOX`는 제한된 외부 네트워크 허용 | 민감 데이터는 `VPC` 모드 + DNS·송신 필터 적용 |
| 관찰 데이터 | 도구 로그에 요청·응답 페이로드 기록 | 로그 그룹을 데이터 접근 권한으로 통제, 전용 로그 그룹 사용 |
| VPC 엔드포인트 | 데이터·제어·Gateway 3종 제공 | 엔드포인트 정책은 IAM 주체만 구분(OAuth 사용자 미구분) |
| V2 스냅숏 | 첫 헬스 체크 통과 시 스냅숏 저장 | 난수·시각·세션 키 필요 SDK 클라이언트는 핸들러 안에서 생성 |

조직 전체 상한은 2026년 11월부터 지원하는 리소스 제어 정책(RCP)으로 걸 수 있습니다.

### 7단계 도입 순서와 최종 정리

모듈 간 의존성(평가·A/B 테스트가 스팬과 Gateway에 의존)에 맞춘 가장 안전한 도입 순서입니다.

1. **실행 방식 결정**: 단일 모델·도구 루프는 Harness(모델·프롬프트·`allowedTools` 고정)를, 커스텀 프레임워크·그래프 워크플로·양방향 스트리밍은 Runtime을 고릅니다.
2. **CLI 배포와 템플릿 감사**: `agentcore build`로 `agentcore/cdk/cdk.out/` 템플릿을 검토하고 실행 역할을 최소 권한으로 교체합니다.
3. **관찰 먼저 켜기**: Transaction Search를 활성화하고 에이전트 전용 로그 그룹의 스팬을 확인합니다.
4. **신원 고정**: JWT 인바운드(discovery URL·audience·client·scope)를 설정하고 외부 API 자격 증명을 Identity 제공자로 옮긴 뒤 IAM 범위를 좁힙니다.
5. **Gateway + Policy 구축**: 엔진과 정책 모두 `LOG_ONLY`로 검증한 뒤 `ENFORCE`/`ACTIVE`로 전환하고 Runtime은 Gateway 전용 호출로 잠급니다.
6. **Memory 구성**: 전략을 명시하고 장기 레코드 만료 기간(최소 31일)과 필요 시 CMK를 지정하며, `Null` 네임스페이스 Deny를 추가합니다.
7. **평가·실험 루프 가동**: 배치 평가 기준선을 잡은 뒤 온라인 평가 샘플링을 켜고, 변경마다 구성 번들 A/B 테스트로 검증합니다.

<a href="/assets/images/agentcore-harness-mapping.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 요청 경로를 따라 본 플랫폼 보장과 그 한계(2026년 12월 기준)">
  <img src="/assets/images/agentcore-harness-mapping.png" alt="요청 경로 단계별로 플랫폼 보장과 그 한계를 정리한 그림. 1-2단계 인바운드와 세션에서는 세션마다 microVM을 격리하고, V2는 JWT나 사용자 ID 헤더로 사용자 신원을 보낸 세션만 고정한다. 사용자 ID 헤더 없는 SigV4, V1, Instances는 고정되지 않으므로 백엔드가 사용자와 세션을 대응시킨다. 3-4단계 에이전트 코드는 워크로드 액세스 토큰을 Runtime을 통해서만 받고, 토큰 볼트는 토큰을 받아 간 에이전트·사용자 조합에만 돌려준다. 그 대신 microVM 안의 모든 코드가 MMDS로 실행 역할을 읽으므로 최소 권한 역할과 자격 증명 제공자 범위 제한은 팀 몫이다. 5단계 도구 호출에서는 정책 엔진이 ENFORCE로 붙어 있을 때 tools/call을 기본 거부, forbid 우선으로 평가한다. 인터셉터가 응답을 바로 돌려주면 정책을 건너뛰고, LOG_ONLY는 호출을 통과시키며, 프롬프트와 리소스는 평가하지 않는다. 타깃 직접 호출 차단, UpdateGateway 권한 제한, 정책 작성은 팀이 맡는다. 6단계 Memory는 이벤트를 저장하고 설정한 전략으로만 장기 기억을 추출한다. 네임스페이스 키가 빠진 요청은 IAM의 Null 조건으로 거부하고 레코드 만료(최소 31일)를 정한다. 7단계에서는 스팬을 CloudWatch에 저장하고 평가기가 채점하지만, Transaction Search가 꺼져 있으면 평가와 A/B 테스트를 할 수 없다. 서울에서 내장 평가기를 쓰면 추론이 전역 교차 리전 추론으로 처리되고, 사용자 지정 평가기로는 피할 수 있다. 예시 요청 경로 밖에 따로 둔 Payments 행은 세션 지출 한도와 만료를 인프라가 강제하지만 한도 값은 팀이 작게 잡는다고 적는다. 아래 주석은 단계를 건너뛴 호출은 그 단계의 검사도 건너뛴다고 적는다.">
</a>

단계 번호는 앞의 요청 경로 그림과 같고, 맨 아래 Payments 행만 예시 요청 경로 밖의 모듈입니다.

모든 팀이 AgentCore 전체를 한꺼번에 들일 필요는 없습니다. 이미 EKS나 ECS 위에 자체 세션 격리·게이트웨이를 성숙하게 운영 중이라면 Memory, Browser, Code Interpreter, Evaluations처럼 부족한 모듈만 골라 붙이는 편이 전환 비용이 낮고, 멀티 클라우드 이식성이 최우선이라면 `export harness`의 수작업 재연결 범위도 미리 감안해야 합니다. 반대로 AWS 위에서 에이전트 운영 인프라를 처음 세운다면 서울 리전에서 Runtime(또는 Harness)·Gateway와 Policy·Identity·Memory·Observability를 기본 구성으로 두고, 웹 검색·Managed KB·Registry·Payments가 필수라면 도쿄·싱가포르 멀티 리전 구성을 설계 초기부터 함께 잡아야 뒤늦은 재작업을 막을 수 있습니다.

## 부록: 문서끼리 다른 곳(2026-12-16 확인)

구현할 때는 개발자 가이드 예제보다 API 참조와 각 기능 페이지를 기준으로 삼습니다.

- **CDK Policy**: 2026년 5월 릴리스 노트는 alpha로 적지만 2026년 9월 `aws-cdk-lib` 2.269.0에서 안정판이 됐고 alpha 패키지는 11월(`2.278.0-alpha.0`) 폐기됐습니다([CDK 변경 기록](https://github.com/aws/aws-cdk/blob/v2.269.0/CHANGELOG.v2.md), [npm](https://www.npmjs.com/package/@aws-cdk/aws-bedrock-agentcore-alpha)).
- **Harness `maxTokens`**: `CreateHarness` API 참조는 호출 전체 합계, `InvokeHarness` API 참조는 반복(iteration)당 상한으로 적습니다([CreateHarness](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateHarness.html), [InvokeHarness](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeHarness.html)).
- **Harness 리전**: GA 노트는 전 AgentCore 리전이라고 적지만 리전 표에는 Harness 미지원 리전이 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).
- **Harness Gateway 키**: 도구 문서·CLI는 `agentCoreGateway.gatewayArn`, GA 블로그 JSON 예제는 `agentCoreGateway.arn`을 씁니다([도구](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html)).
- **Gateway 속도 제한 API**: 릴리스 노트는 `CreateRateLimit`, API 참조는 `CreateGatewayRateLimit`·`BatchPutGatewayRateLimits`로 적습니다([API 목록](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_Operations.html)).
- **Runtime 세션 수명**: microVMs 개요는 유휴 15분·최대 8시간을 고정값처럼 적고 종료 상태를 Terminated라 부르지만, 수명주기 설정 문서대로 둘 다 조정 가능합니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html), [수명주기 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html)).
- **Runtime CPU 아키텍처**: Instances 비교표는 V2 x86_64 추가 뒤에도 microVMs를 `arm64`로만 적습니다([Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)).
- **Runtime 엔드포인트 예제**: 버전 문서는 데이터 플레인 클라이언트와 `production-endpoint`, `v2.1`을 쓰지만 API 참조상 제어 플레인 작업이며 이름 패턴(`[a-zA-Z][a-zA-Z0-9_]{0,47}`)은 하이픈을 받지 않고 버전은 숫자 문자열(`([1-9][0-9]{0,4})`)입니다([버전과 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html), [UpdateAgentRuntimeEndpoint](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_UpdateAgentRuntimeEndpoint.html), [CreateAgentRuntime](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntime.html)).
- **Runtime VPC 예제**: VPC 문서 Python 예제는 데이터 플레인 `create_runtime(runtimeName=...)`을 쓰지만 API 참조는 제어 플레인 `CreateAgentRuntime(agentRuntimeName=...)`입니다([VPC](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)).
- **Browser 세션 타임아웃 기본값**: 개발자 가이드는 900초, `StartBrowserSession` API 참조와 Python SDK는 3,600초입니다(최대 8시간은 동일, [기본 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-resource-session-management.html), [API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StartBrowserSession.html)).
- **Code Interpreter·Browser 격리 표현**: 세션 특성·기본 개념은 세션별 microVM, 개요 페이지는 컨테이너화된 환경이라 표기합니다([Code Interpreter 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html)).
- **Browser 네트워크**: 기본 개념 페이지는 public만 지원한다고 적지만 VPC 페이지에는 VPC 모드 브라우저 예제가 있습니다([기본 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-resource-session-management.html), [VPC](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)).

## 참고문헌

### 1. 왜 에이전트 인프라가 따로 필요한가: 모듈 지도와 요청 하나의 흐름

- [AgentCore 개발자 가이드: Overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html) — AWS 문서
- [Amazon Bedrock AgentCore now available in preview - AWS](https://aws.amazon.com/about-aws/whats-new/2025/07/amazon-bedrock-agentcore-preview/) — AWS
- [Amazon Bedrock AgentCore is now generally available - AWS](https://aws.amazon.com/about-aws/whats-new/2025/10/amazon-bedrock-agentcore-available/) — AWS
- [Release notes for Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html) — AWS 문서
- [Amazon Bedrock AgentCore harness is now generally available: Go from idea to production-grade agent in minutes - Artificial Intelligence](https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-agentcore-harness-is-now-generally-available-go-from-idea-to-production-grade-agent-in-minutes/) — AWS 블로그
- [AgentCore 개발자 가이드: Core concepts](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html) — AWS 문서
- [AgentCore 개발자 가이드: Built-in connectors as targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connectors.html) — AWS 문서
- [Amazon Bedrock AgentCore now offers a Web Search API - AWS](https://aws.amazon.com/about-aws/whats-new/2026/11/amazon-bedrock-agentcore-web-search-api/) — AWS
- [Get started with Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html) — AWS 문서
- [aws/agentcore-cli](https://github.com/aws/agentcore-cli) — GitHub
- [aws/bedrock-agentcore-starter-toolkit README.md (commit 834a163, lines 1–7)](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/README.md#L1-L7) — GitHub
- [aws/aws-cdk CHANGELOG.v2.md (tag v2.269.0)](https://github.com/aws/aws-cdk/blob/v2.269.0/CHANGELOG.v2.md) — GitHub
- [@aws-cdk/aws-bedrock-agentcore-alpha - npm](https://www.npmjs.com/package/@aws-cdk/aws-bedrock-agentcore-alpha) — npmjs.com
- [AgentCore 개발자 가이드: microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html) — AWS 문서
- [InvokeAgentRuntime - Amazon Bedrock AgentCore Data Plane](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html) — AWS 문서
- [AgentCore 개발자 가이드: Use isolated sessions for agents](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html) — AWS 문서
- [AgentCore 개발자 가이드: Get workload access token](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html) — AWS 문서
- [AgentCore 개발자 가이드: Authorization flow](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html) — AWS 문서
- [AgentCore 개발자 가이드: Memory types](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html) — AWS 문서
- [Get started with AgentCore Observability](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html) — AWS 문서
- [Security best practices for AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html) — AWS 문서

### 2. Runtime: 세션마다 1회용 격리 작업실, 코드가 지킬 계약은 포트와 헬스 체크

- [Host agent or tools with Amazon Bedrock AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html) — AWS 문서
- [AgentCore 개발자 가이드: How it works](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-compute-how-it-works.html) — AWS 문서
- [AgentCore 개발자 가이드: Security and access controls](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html) — AWS 문서
- [AgentCore 개발자 가이드: Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html) — AWS 문서
- [Quotas for Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html) — AWS 문서
- [The next generation AgentCore runtime is now the default - AWS](https://aws.amazon.com/about-aws/whats-new/2026/11/new-agentcore-runtime-default/) — AWS
- [AgentCore 개발자 가이드: microVMs (CPU architecture)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html#runtime-cpu-architecture) — AWS 문서
- [Understand the AgentCore Runtime service contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html) — AWS 문서
- [AgentCore 개발자 가이드: HTTP protocol contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html) — AWS 문서
- [AgentCore 개발자 가이드: Configuring your agent’s serving port and invocation path](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-configure-invocation.html) — AWS 문서
- [AgentCore 개발자 가이드: MCP protocol contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-mcp-protocol-contract.html) — AWS 문서
- [aws/agentcore-cli src/assets/templates/agent-python-strands/main.py (commit efe9c22, lines 1–65)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/main.py#L1-L65) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 316–320)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L316-L320) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 23–31)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L23-L31) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 870–877)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L870-L877) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 1289–1300)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L1289-L1300) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 1172–1197)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L1172-L1197) — GitHub
- [Handle asynchronous and long running agents with Amazon Bedrock AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 577–601)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L577-L601) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 987–1009)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L987-L1009) — GitHub
- [aws/bedrock-agentcore-sdk-typescript src/runtime/app.ts (commit 2366cf8, lines 136–142)](https://github.com/aws/bedrock-agentcore-sdk-typescript/blob/2366cf8c0d59071ad285006a333cbf8f4debfcb8/src/runtime/app.ts#L136-L142) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 547–575)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L547-L575) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 687–710)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L687-L710) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/models.py (commit be21280, lines 256–278)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/models.py#L256-L278) — GitHub
- [Configure Amazon Bedrock AgentCore lifecycle settings](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html) — AWS 문서
- [File system configurations for AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-filesystem-configurations.html) — AWS 문서
- [AgentCore 개발자 가이드: Use isolated sessions for agents](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html#runtime-session-pinning) — AWS 문서
- [Optimize your agent for Amazon Bedrock AgentCore Runtime V2](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html) — AWS 문서
- [AgentCore 개발자 가이드: Configure lifecycle hooks for AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-hooks.html) — AWS 문서
- [aws/agentcore-cli src/assets/templates/agent-python-strands/Dockerfile.template (commit efe9c22, lines 1–8)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/Dockerfile.template#L1-L8) — GitHub
- [AgentCore 개발자 가이드: microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html#runtime-v2-resource-configurations) — AWS 문서
- [Amazon Bedrock AgentCore Pricing - AWS](https://aws.amazon.com/bedrock/agentcore/pricing/) — AWS
- [aws/agentcore-cli src/assets/cdk/lib/cdk-stack.ts (commit efe9c22, lines 1–20)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/cdk/lib/cdk-stack.ts#L1-L20) — GitHub
- [aws/agentcore-cli src/core/project/runtimeBuild.ts (commit efe9c22, lines 56–61)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/core/project/runtimeBuild.ts#L56-L61) — GitHub
- [AgentCore 개발자 가이드: Supported language runtimes and deprecation policy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-code-deploy-supported-runtimes.html) — AWS 문서
- [aws/bedrock-agentcore-starter-toolkit src/bedrock_agentcore_starter_toolkit/operations/runtime/launch.py (commit 834a163, lines 1222–1266)](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/src/bedrock_agentcore_starter_toolkit/operations/runtime/launch.py#L1222-L1266) — GitHub
- [AgentCore 개발자 가이드: AgentCore Runtime versioning and endpoints](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html) — AWS 문서
- [CreateAgentRuntimeEndpoint - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntimeEndpoint.html) — AWS 문서
- [UpdateAgentRuntimeEndpoint - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_UpdateAgentRuntimeEndpoint.html) — AWS 문서
- [VpcConfig - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_VpcConfig.html) — AWS 문서
- [Configure Amazon Bedrock AgentCore Runtime and tools for VPC](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html) — AWS 문서
- [AgentCore 개발자 가이드: Use interface VPC endpoints (AWS PrivateLink) to create a private connection between your VPC and your Amazon Bedrock AgentCore resources](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/vpc-interface-endpoints.html) — AWS 문서
- [AgentCore 개발자 가이드: Configure Amazon Bedrock AgentCore Gateway VPC Egress for Gateway Targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-vpc-egress.html) — AWS 문서
- [AgentCore 개발자 가이드: Use IAM condition keys with AgentCore VPC settings](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/security-vpc-condition.html) — AWS 문서
- [AgentCore 개발자 가이드: Invoke an AgentCore Runtime agent](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-invoke-agent.html) — AWS 문서
- [AgentCore 개발자 가이드: Authenticate and authorize with Inbound Auth and Outbound Auth](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html) — AWS 문서

### 3. Harness: 설정 파일만으로 돌리는 관리형 에이전트 루프

- [AgentCore harness](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html) — AWS 문서
- [AgentCore harness vs. Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html) — AWS 문서
- [AgentCore 개발자 가이드: Observability and cost controls](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-operations.html) — AWS 문서
- [strands-agents/harness-sdk](https://github.com/strands-agents/harness-sdk/tree/400131228d93204a2130cadc3789884414cbec9c) — GitHub
- [AgentCore 개발자 가이드: Supported AWS Regions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html) — AWS 문서
- [AgentCore 개발자 가이드: Get started](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-get-started.html) — AWS 문서
- [HarnessModelConfiguration - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_HarnessModelConfiguration.html) — AWS 문서
- [AgentCore 개발자 가이드: Models and instructions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-models.html) — AWS 문서
- [aws/agentcore-cli src/assets/templates/harness/harness.yaml (commit efe9c22, lines 76–92)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/harness/harness.yaml#L76-L92) — GitHub
- [AgentCore 개발자 가이드: Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html) — AWS 문서
- [AgentCore 개발자 가이드: Tools](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html) — AWS 문서
- [AgentCore 개발자 가이드: Connect harness agents to external tools with connections](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/connections.html) — AWS 문서
- [AgentCore 개발자 가이드: Skills](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-skills.html) — AWS 문서
- [AgentCore 개발자 가이드: Lifecycle hooks](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-lifecycle-hooks.html) — AWS 문서
- [AgentCore harness versioning and endpoints](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-versioning.html) — AWS 문서
- [AgentCore 개발자 가이드: Interactive shells (terminals)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-command-shell.html) — AWS 문서
- [AgentCore 개발자 가이드: Export harness to code](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html) — AWS 문서

### 4. Identity: 출입증 확인부터 외부 서비스 열쇠 금고까지

- [Provide identity and credential management for agent applications with Amazon Bedrock AgentCore Identity](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity.html) — AWS 문서
- [AgentCore 개발자 가이드: Scope down access to credential providers by workload identity](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html) — AWS 문서
- [AgentCore 개발자 가이드: OAuth 2.0 authorization URL session binding](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html) — AWS 문서
- [AgentCore Identity terminology](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-terminology.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/identity/auth.py (commit be21280, lines 350–402)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L350-L402) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/identity/auth.py (commit be21280, lines 22–35)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L22-L35) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/identity/auth.py (commit be21280, lines 110–135)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L110-L135) — GitHub
- [AgentCore 개발자 가이드: Obtain OAuth 2.0 access token](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-authentication.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/services/identity.py (commit be21280, lines 240–291)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/services/identity.py#L240-L291) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/services/identity.py (commit be21280, lines 29–31)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/services/identity.py#L29-L31) — GitHub
- [On-behalf-of token exchange with AgentCore Identity](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/on-behalf-of-token-exchange.html) — AWS 문서
- [AgentCore 개발자 가이드: Data encryption](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-data-encryption.html) — AWS 문서
- [Agent and workload identity for AgentCore Runtime (preview)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agent-workload-identity.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/workload_identity_credentials.py (commit be21280, lines 1–16)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/workload_identity_credentials.py#L1-L16) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/app.py (commit be21280, lines 252–255)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L252-L255) — GitHub

### 5. Gateway와 Policy: 도구 호출의 단일 출입구와 검문소

- [Supported targets for Amazon Bedrock AgentCore gateways](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-supported-targets.html) — AWS 문서
- [Core concepts for Amazon Bedrock AgentCore Gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-core-concepts.html) — AWS 문서
- [Understand how AgentCore Gateway tools are named](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-tool-naming.html) — AWS 문서
- [AgentCore 개발자 가이드: AWS Lambda function targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-lambda.html) — AWS 문서
- [AgentCore 개발자 가이드: MCP servers targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-MCPservers.html) — AWS 문서
- [AgentCore 개발자 가이드: Built-in templates from integration providers as targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-integrations.html) — AWS 문서
- [Create an AgentCore gateway using the CLI](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-create-cli.html) — AWS 문서
- [AgentCore 개발자 가이드: Add a target using the CLI](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-cli.html) — AWS 문서
- [AgentCore 개발자 가이드: Create an agent that uses your AgentCore gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-agent-integration.html) — AWS 문서
- [AgentCore 개발자 가이드: List available tools in an AgentCore gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-list.html) — AWS 문서
- [AgentCore 개발자 가이드: Set up inbound authorization for your gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-inbound-auth.html) — AWS 문서
- [AgentCore 개발자 가이드: Tutorial: Build, deploy, and operate an agent](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-cli-get-started.html) — AWS 문서
- [AgentCore 개발자 가이드: Pass custom headers to Amazon Bedrock AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-header-allowlist.html) — AWS 문서
- [CreateGateway - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateGateway.html) — AWS 문서
- [AgentCore 개발자 가이드: Set up outbound authorization for your gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-outbound-auth.html) — AWS 문서
- [AgentCore 개발자 가이드: Set up workload identity](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-setup-workload-identity.html) — AWS 문서
- [AgentCore 개발자 가이드: Amazon Bedrock AgentCore Runtime targets](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-http-runtime.html) — AWS 문서
- [AgentCore 개발자 가이드: Using interceptors with Gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors.html) — AWS 문서
- [AgentCore 개발자 가이드: Types of interceptors](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors-types.html) — AWS 문서
- [Use MCP sessions with your AgentCore gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-sessions.html) — AWS 문서
- [Search for tools in your AgentCore gateway with a natural language query](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-semantic-search.html) — AWS 문서
- [Actions - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_Operations.html) — AWS 문서
- [Policy in Amazon Bedrock AgentCore: Control Agent Interactions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html) — AWS 문서
- [Getting started with Policy in AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-getting-started.html) — AWS 문서
- [AgentCore 개발자 가이드: Action and resource scoped policies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/example-policies-action-resource.html) — AWS 문서
- [Use an AgentCore Gateway with Policy in AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/use-gateway-with-policy.html) — AWS 문서
- [AgentCore 개발자 가이드: Temporal policies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html) — AWS 문서
- [CreatePolicy - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreatePolicy.html) — AWS 문서
- [AgentCore 개발자 가이드: Guardrails in policies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-guardrails-in-policies.html) — AWS 문서
- [AgentCore 개발자 가이드: Create a policy engine](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-create-engine.html) — AWS 문서
- [AgentCore 개발자 가이드: Policy enforcement modes](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-enforcement-modes.html) — AWS 문서
- [AgentCore 개발자 가이드: Validation and analysis overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-validation-overview.html) — AWS 문서
- [AgentCore 개발자 가이드: Writing policies in natural language](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-natural-language.html) — AWS 문서

### 6. Memory: 단기 대화 메모장과 비동기 장기 기억 정리

- [AgentCore 개발자 가이드: Memory terminology](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-terminology.html) — AWS 문서
- [AgentCore 개발자 가이드: Create an event](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html) — AWS 문서
- [Get started with AgentCore Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-get-started.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/client.py (commit be21280, lines 155–190)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L155-L190) — GitHub
- [CreateMemory - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateMemory.html) — AWS 문서
- [AgentCore 개발자 가이드: Create an AgentCore Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-create-a-memory-store.html) — AWS 문서
- [AgentCore 개발자 가이드: Memory strategies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-strategies.html) — AWS 문서
- [AgentCore 개발자 가이드: Customize a built-in strategy or create your own strategy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-custom-strategy.html) — AWS 문서
- [AgentCore 개발자 가이드: Self-managed strategy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-self-managed-strategies.html) — AWS 문서
- [AgentCore 개발자 가이드: Built-in strategies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-strategies.html) — AWS 문서
- [AgentCore 개발자 가이드: Semantic memory strategy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/semantic-memory-strategy.html) — AWS 문서
- [AgentCore 개발자 가이드: Episodic memory strategy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/episodic-memory-strategy.html) — AWS 문서
- [Scenario: A customer support AI agent using AgentCore Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-customer-scenario.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/client.py (commit be21280, lines 1949–1965)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L1949-L1965) — GitHub
- [AgentCore 개발자 가이드: Ingest content into long-term memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-ingest-data.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/client.py (commit be21280, lines 462–466)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L462-L466) — GitHub
- [AgentCore 개발자 가이드: Set a time-to-live for long-term memory records](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-record-ttl.html) — AWS 문서
- [AgentCore 개발자 가이드: Memory record streaming](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-record-streaming.html) — AWS 문서
- [AgentCore 개발자 가이드: Structured metadata for long-term memories](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-memory-metadata.html) — AWS 문서
- [AgentCore 개발자 가이드: Specify long-term memory organization with namespaces](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/specify-long-term-memory-organization.html) — AWS 문서
- [AgentCore 개발자 가이드: Enable long-term memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-enabling-long-term-memory.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/constants.py (commit be21280, lines 74–80)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/constants.py#L74-L80) — GitHub
- [RetrieveMemoryRecords - Amazon Bedrock AgentCore Data Plane](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_RetrieveMemoryRecords.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/client.py (commit be21280, lines 384–434)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L384-L434) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/integrations/strands/config.py (commit be21280, lines 27–96)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/integrations/strands/config.py#L27-L96) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/context.py (commit be21280, lines 17–27)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/context.py#L17-L27) — GitHub
- [Access AgentCore Memory through a gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-gateway-connector.html) — AWS 문서
- [AgentCore 개발자 가이드: Create an event](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html#short-term-event-branching) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/memory/client.py (commit be21280, lines 1240–1262)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L1240-L1262) — GitHub
- [AgentCore 개발자 가이드: Best practices](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/best-practices.html) — AWS 문서

### 7. 도구 모듈: 격리된 작업대(Code Interpreter·Browser)와 관리형 검색(Web Search·Managed KB)

- [Supported AWS Regions - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-regions.html) — AWS 문서
- [Introducing Amazon Bedrock Managed Knowledge Base for faster, more accurate enterprise AI applications - AWS News Blog](https://aws.amazon.com/blogs/aws/introducing-amazon-bedrock-managed-knowledge-base-for-faster-more-accurate-enterprise-ai-applications/) — AWS 블로그
- [Execute code and analyze data using Amazon Bedrock AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html) — AWS 문서
- [AgentCore 개발자 가이드: Runtime selection](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-runtime-selection.html) — AWS 문서
- [AgentCore 개발자 가이드: Executing code](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-execute-code.html) — AWS 문서
- [InvokeCodeInterpreter - Amazon Bedrock AgentCore Data Plane](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeCodeInterpreter.html) — AWS 문서
- [AgentCore 개발자 가이드: Session management](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-session-characteristics.html) — AWS 문서
- [Creating an AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html) — AWS 문서
- [AgentCore 개발자 가이드: Using Terminal Commands with an execution role](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-s3-integration.html) — AWS 문서
- [AI Agent Trust Boundaries: DNS Escape and Exfiltration Flaws – Lab Space](https://labs.cloudsecurityalliance.org/research/csa-research-note-ai-sandbox-dns-exfiltration-bedrock-langsm) — labs.cloudsecurityalliance.org
- [File system configurations for AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-filesystem-configurations.html) — AWS 문서
- [AgentCore generated built-in tools observability data](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-tool-metrics.html) — AWS 문서
- [AgentCore 개발자 가이드: Managing Browser Sessions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-managing-sessions.html) — AWS 문서
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/tools/browser_client.py (commit be21280, lines 558–595)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/tools/browser_client.py#L558-L595) — GitHub
- [AgentCore 개발자 가이드: Using AgentCore Browser with Playwright](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-quickstart-playwright.html) — AWS 문서
- [AgentCore 개발자 가이드: Browser OS action](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-invoke.html) — AWS 문서
- [StartBrowserSession - Amazon Bedrock AgentCore Data Plane](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StartBrowserSession.html) — AWS 문서
- [AgentCore 개발자 가이드: Live View](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-dcv-integration.html) — AWS 문서
- [AgentCore 개발자 가이드: Session Recording and Replay](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-session-recording.html) — AWS 문서
- [AgentCore 개발자 가이드: Using browser profiles](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-profiles.html) — AWS 문서
- [AgentCore 개발자 가이드: Using browser enterprise policies](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-enterprise-policies.html) — AWS 문서
- [AgentCore 개발자 가이드: Reducing CAPTCHAs with Web Bot Auth](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-web-bot-auth.html) — AWS 문서
- [Search the web using Amazon Bedrock AgentCore Web Search](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/web-search-api.html) — AWS 문서
- [AgentCore Web Search request and response](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/web-search-api-reference.html) — AWS 문서
- [AgentCore 개발자 가이드: Getting ranked web search results with the Web Search Tool connector](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html) — AWS 문서
- [AgentCore 개발자 가이드: Amazon Bedrock Managed Knowledge Bases as Connector Target](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-managed-kb.html) — AWS 문서
- [Access Control Lists awareness enablement - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-acl.html) — AWS 문서
- [Amazon Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/) — AWS
- [Service quotas for managed knowledge bases - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-quotas.html) — AWS 문서

### 8. 관찰·평가·최적화: CloudWatch 스팬에서 시작하는 품질 개선 루프

- [Amazon Bedrock AgentCore Evaluations is now generally available - AWS](https://aws.amazon.com/about-aws/whats-new/2026/03/agentcore-evaluations-generally-available/) — AWS
- [Amazon Bedrock AgentCore launches capabilities for optimizing agent performance in preview - AWS](https://aws.amazon.com/about-aws/whats-new/2026/05/bedrock-agentcore-optimization-preview/) — AWS
- [Amazon Bedrock AgentCore introduces new optimization capabilities to continuously improve agents in production - AWS](https://aws.amazon.com/about-aws/whats-new/2026/06/amazon-bedrock-agentcore-new-optimization-capabilities) — AWS
- [AgentCore 개발자 가이드: Observability, audit logging, and tracing for your agents](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html) — AWS 문서
- [Understand observability for agentic resources in AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-telemetry.html) — AWS 문서
- [Amazon Bedrock AgentCore generated observability data](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-service-provided.html) — AWS 문서
- [Third-party frameworks on AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/acv-third-party-frameworks-on-runtime.html) — AWS 문서
- [aws/agentcore-cli src/assets/templates/agent-python-strands/pyproject.toml (commit efe9c22, line 12)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/pyproject.toml#L12) — GitHub
- [aws/agentcore-cli src/assets/templates/agent-python-strands/Dockerfile.template (commit efe9c22, lines 45–49)](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/Dockerfile.template#L45-L49) — GitHub
- [aws/bedrock-agentcore-sdk-python src/bedrock_agentcore/runtime/tracing.py (commit be21280, lines 1–23)](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/tracing.py#L1-L23) — GitHub
- [Add observability to your Amazon Bedrock AgentCore resources](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html) — AWS 문서
- [Amazon Bedrock AgentCore adds cost visibility for every agent and fleet, plus lower-cost evaluations - AWS](https://aws.amazon.com/about-aws/whats-new/2026/12/agentcore-agent-fleet-cost-visibility/) — AWS
- [Evaluate agent performance with Amazon Bedrock AgentCore Evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html) — AWS 문서
- [AgentCore 개발자 가이드: Prompt templates](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/prompt-templates-builtin.html) — AWS 문서
- [AgentCore 개발자 가이드: Built-in evaluators](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-evaluators-overview.html) — AWS 문서
- [AgentCore 개발자 가이드: Custom code-based evaluator](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-based-evaluators.html) — AWS 문서
- [AgentCore 개발자 가이드: Ground truth evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ground-truth-evaluations.html) — AWS 문서
- [AgentCore 개발자 가이드: Evaluation types](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-types.html) — AWS 문서
- [AgentCore 개발자 가이드: Create online evaluation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/create-online-evaluations.html) — AWS 문서
- [AgentCore 개발자 가이드: Cross region inference](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-cross-region-inference.html) — AWS 문서
- [AgentCore optimization: Improve agent quality loop with recommendations and A/B tests](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization.html) — AWS 문서
- [AgentCore 개발자 가이드: How it works](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-how-it-works.html) — AWS 문서
- [AgentCore 개발자 가이드: Insights: Find recurring agent failures](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/insights.html) — AWS 문서
- [AgentCore 개발자 가이드: Recommendations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-recommendations.html) — AWS 문서
- [AgentCore 개발자 가이드: A/B testing](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing.html) — AWS 문서
- [AgentCore 개발자 가이드: Run an A/B test with configuration bundles](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-config-bundle.html) — AWS 문서
- [Run an A/B test for agents hosted outside of AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-3p-agents.html) — AWS 문서

### 9. Registry와 Payments: 사내 승인 카탈로그와 인프라 법인카드 한도

- [AWS Agent Registry for centralized agent discovery and governance is now available in Preview - AWS](https://aws.amazon.com/about-aws/whats-new/2026/04/aws-agent-registry-in-agentcore-preview/) — AWS
- [AWS Agent Registry for centralized agent discovery and governance is now generally available - AWS](https://aws.amazon.com/about-aws/whats-new/2026/08/aws-agent-registry-generally-available) — AWS
- [AgentCore 개발자 가이드: Concepts and terminology](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-concepts.html) — AWS 문서
- [AgentCore 개발자 가이드: Supported record types and descriptors](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-supported-record-types.html) — AWS 문서
- [AgentCore 개발자 가이드: Record lifecycle](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-record-lifecycle.html) — AWS 문서
- [AgentCore 개발자 가이드: Search for registry records](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-search-records.html) — AWS 문서
- [AgentCore 개발자 가이드: Auto-detecting resources in AWS Agent Registry](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-auto-detection.html) — AWS 문서
- [Agents that transact: Amazon Bedrock AgentCore now includes Payments (preview) - AWS](https://aws.amazon.com/about-aws/whats-new/2026/04/amazon-bedrock-agentcore-payments-preview) — AWS
- [AgentCore payments is now generally available in Amazon Bedrock AgentCore - AWS](https://aws.amazon.com/about-aws/whats-new/2026/08/bedrock-agentcore-payments-ga/) — AWS
- [Amazon Bedrock AgentCore payments: Enable AI agents to make and accept payments](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments.html) — AWS 문서
- [How AgentCore payments works](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-how-it-works.html) — AWS 문서
- [Core concepts for AgentCore payments](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-concepts.html) — AWS 문서
- [AgentCore 개발자 가이드: Create a payment session](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-create-session.html) — AWS 문서
- [Security in Amazon Bedrock AgentCore payments](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-security-best-practices.html) — AWS 문서

### 10. 서울 리전, 비용, 보안 점검표, 그리고 7단계 도입 순서

- [Cross-region inference in Amazon Bedrock AgentCore Memory, Policy in Amazon Bedrock AgentCore, and AgentCore Evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html) — AWS 문서
- [Global cross-Region inference - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html) — AWS 문서
- [AgentCore 개발자 가이드: Security best practices for AgentCore Runtime (command execution)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html#security-bp-command-execution) — AWS 문서
- [CreateHarness - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateHarness.html) — AWS 문서
- [InvokeHarness - Amazon Bedrock AgentCore Data Plane](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeHarness.html) — AWS 문서
- [AgentCore 제어 API 참조: CreateAgentRuntime](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntime.html) — AWS 문서
- [AgentCore 개발자 가이드: Fundamentals](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-resource-session-management.html) — AWS 문서
