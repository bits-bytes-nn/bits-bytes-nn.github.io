---
layout: post
title: "Amazon Bedrock AgentCore 기술 가이드: Runtime과 Harness부터 Identity, Gateway, Memory까지"
subtitle: "모듈마다 무엇을 하고 어떻게 돌아가며, 플랫폼이 보장하는 것과 팀이 설계할 것은 무엇인가"
seo_title: "Amazon Bedrock AgentCore 기술 가이드: 동작 원리와 모범 사례"
description: >-
  Amazon Bedrock AgentCore의 Runtime, Harness, Identity, Gateway와 Policy, Memory, 도구 모듈을 문서와 SDK 코드로
  풀어 사용법과 내부 동작, 서울 리전과 비용, 모범 사례를 정리합니다.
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

- Amazon Bedrock AgentCore는 에이전트 루프 바깥의 일을 모듈별 서비스로 나눠 맡습니다. 세션마다 microVM(경량 가상 머신)을 주는 Runtime, 사용자와 에이전트를 묶어 외부 자격 증명을 꺼내 주는 Identity, 도구를 MCP(Model Context Protocol, 에이전트와 도구를 잇는 개방형 프로토콜)로 묶는 Gateway와 Gateway 안에서 도구 호출을 기본 거부로 평가하는 Policy, 이벤트를 장기 기억으로 바꾸는 Memory가 있고, 관찰·평가·최적화도 각각 별도 API로 나뉩니다. 2026년 6월 GA된 Harness는 루프 자체도 Runtime 안에서 관리형으로 돌려 줍니다.
- Runtime에 올릴 코드는 포트와 경로(`/invocations`, `/ping`), 헬스 체크 계약만 지키면 프레임워크와 상관없이 올라갑니다. 2026년 11월부터 새 런타임의 기본값인 플랫폼 V2(Runtime이 에이전트를 시작하는 방식의 버전)는 초기화를 마친 상태를 저장해 둔 스냅숏에서 세션을 시작합니다. 그래서 난수, 시각, 세션 자격 증명을 쓰는 클라이언트는 요청 핸들러 안에서 만들어야 합니다.
- Harness는 설정 필드 하나로 기능 하나를 켭니다. 다만 모델, 시스템 프롬프트, 기본 도구 집합 같은 관리형 기본값은 바뀔 수 있고, `allowedTools: ["*"]`는 셸과 파일 쓰기 도구까지 엽니다. 동작을 고정하려면 이 값들을 직접 적고, 신뢰하지 않는 호출자의 `InvokeHarness` 입력은 애플리케이션에서 걸러야 합니다.
- 플랫폼이 막아 주는 범위와 그 조건은 모듈마다 다릅니다. 세션을 처음 만든 사용자에게 묶는 세션 고정은 V2 microVM에서만 켜지고, 외부 자격 증명을 보관하는 토큰 볼트는 에이전트와 사용자 조합에 묶이지만 같은 계정 안에서 어느 워크로드 신원(에이전트의 신원)이 어느 자격 증명 제공자를 부를지는 IAM으로 막아야 합니다. Policy는 Gateway를 지나는 호출만 평가하므로 런타임을 직접 부르는 경로도 막아야 합니다.
- 서울 리전에서는 Registry, Web Search, Payments, Managed KB를 뺀 모듈을 모두 쓸 수 있고, Policy 안의 Bedrock Guardrails 검사는 빠져 있습니다(2026년 12월 기준). 어느 리전이든 권한 범위, 정책, 평가 기준은 여전히 팀이 설계해야 합니다.

## 1. AgentCore 한눈에: 모듈 지도와 요청 하나의 경로

AgentCore는 에이전트 루프 바깥에서 필요한 실행 격리, 신원, 도구 연결, 정책, 기억, 관찰을 서로 독립된 서비스로 나눠 제공합니다. 모듈은 함께 써도 되고 하나만 골라 써도 됩니다([AgentCore 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)).

### 출시 경과

AgentCore는 2025년 7월 16일 프리뷰로 나왔고([What's New, 2025-07](https://aws.amazon.com/about-aws/whats-new/2025/07/amazon-bedrock-agentcore-preview/)) 2025년 10월 13일 아홉 개 리전에서 GA됐습니다([What's New, 2025-10](https://aws.amazon.com/about-aws/whats-new/2025/10/amazon-bedrock-agentcore-available/)). 서울 리전에는 2026년 1월 Runtime과 내장 도구가 먼저 들어왔고 Observability가 뒤따랐습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). 관리형 에이전트 루프인 Harness는 2026년 4월 프리뷰, 6월 GA입니다([Harness GA 블로그](https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-agentcore-harness-is-now-generally-available-go-from-idea-to-production-grade-agent-in-minutes/), 2026-06-18). 이 글의 제품 사실은 2026년 12월 기준입니다.

### 모듈 지도

개발자 가이드는 열세 개 서비스를 나열합니다. 여기에 Gateway 커넥터로 붙는 Web Search와 Managed KB를 더해 하는 일별로 묶었습니다.

| 묶음 | 모듈 | 하는 일 | 호출 형태 |
|---|---|---|---|
| 실행 | Runtime | 에이전트·도구 코드를 세션별 microVM 또는 EC2 인스턴스에서 실행 | 컨테이너·코드 배포, `InvokeAgentRuntime` |
| 실행 | Harness | 모델·도구·지침 설정만으로 도는 관리형 에이전트 루프 | `CreateHarness`, `InvokeHarness` |
| 신원 | Identity | 인바운드 인증, 워크로드 신원, 외부 OAuth 토큰과 API 키 보관 | 자격 증명 제공자, 토큰 볼트 |
| 도구 연결·정책 | Gateway | API, Lambda, MCP 서버, 모델을 MCP·HTTP 엔드포인트로 묶음 | 게이트웨이와 타깃 |
| 도구 연결·정책 | Policy | Gateway를 지나는 도구 호출을 Cedar·Dogwood 정책으로 평가 | 정책 엔진 |
| 상태 | Memory | 대화 이벤트 저장과 장기 기억 레코드 추출 | `CreateEvent`, `RetrieveMemoryRecords` |
| 도구 | Code Interpreter, Browser | 격리된 코드 실행 샌드박스와 클라우드 브라우저 | 도구 세션 API |
| 도구 | Web Search, Managed KB | 웹 검색과 관리형 지식 베이스 검색 | Gateway 내장 커넥터, Web Search API |
| 관찰·개선 | Observability, Evaluations, Optimization | OpenTelemetry 추적, LLM 평가기 채점, 추천과 A/B 테스트 | CloudWatch, 평가기, 구성 번들(프롬프트·모델 설정의 버전 묶음) |
| 카탈로그·결제 | Registry, Payments | 에이전트·도구 카탈로그, x402·MPP 결제와 커머스 결제 | 레지스트리, 결제 관리자 |

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/agentcore_all_components_final.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore 구성 요소 전체 지도">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/agentcore_all_components_final.png" alt="Amazon Bedrock AgentCore 전체 구성 요소. 위에는 어떤 프레임워크, 모델, 프로토콜이든 붙일 수 있는 에이전트와 도구 층이 있고, 아래의 AgentCore 자원은 Build(Browser, Code Interpreter, Gateway, Identity, Memory, Policy, Payments, Registry), Deploy(Runtime), Assess(Observability, Evaluations, Optimization) 세 묶음으로 나뉜다.">
</a>
*그림: AWS, [Overview](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html).*

표의 Cedar는 AWS가 만든 오픈 소스 정책 언어이고, Dogwood는 Cedar와 호환되면서 세션 단위의 시간 조건과 가드레일 조건을 더한 오픈 소스 정책 언어입니다([Policy 핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html)). x402와 MPP(Machine Payments Protocol)는 에이전트가 유료 API와 콘텐츠 값을 소액 결제할 때 쓰는 개방형 결제 프로토콜입니다([AgentCore 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)).

Web Search와 Managed KB는 Gateway 타깃의 내장 커넥터로 에이전트에 붙습니다([Gateway 커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connectors.html)). Web Search는 2026년 11월부터 `InvokeWebSearch` API로도 부를 수 있습니다([What's New, 2026-11](https://aws.amazon.com/about-aws/whats-new/2026/11/amazon-bedrock-agentcore-web-search-api/)). AWS 그림에는 Harness와 이 두 커넥터가 따로 그려져 있지 않아 표에 더했고, 이 글도 표의 묶음 순서로 모듈을 다룹니다.

### 두 가지 만드는 방식과 다루는 도구

에이전트를 만드는 길은 두 가지입니다([AgentCore 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html)).

- **관리형 Harness**: 설정 파일에 모델, 프롬프트, 도구, 메모리를 적으면 AgentCore가 루프를 돌립니다.
- **코드 기반 에이전트**: Strands Agents(AWS가 공개한 오픈 소스 에이전트 프레임워크), LangChain, Vercel AI SDK 같은 프레임워크로 루프를 직접 짜서 Runtime에 올립니다.

두 방식 모두 [AgentCore CLI](https://github.com/aws/agentcore-cli)(npm `@aws/agentcore`)로 만들고 배포합니다. 이전에 쓰이던 `bedrock-agentcore-starter-toolkit`은 저장소가 보관 처리됐고 README 첫 줄에 "DEPRECATED"와 함께 새 프로젝트에는 CLI를 쓰라고 적혀 있습니다([README](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/README.md#L1-L7)). 코드에서는 AgentCore SDK(Python, TypeScript, 2026년 12월부터 Rust)나 일반 AWS SDK를 씁니다. 인프라 코드로는 CloudFormation과 CDK L2 구성(`aws-cdk-lib/aws-bedrockagentcore`)을 쓸 수 있습니다. L2 구성은 2026년 5월 안정판이 됐고([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)), 마지막까지 alpha였던 Policy 하위 모듈도 2026년 9월(aws-cdk-lib 2.269.0) 안정판이 됐습니다([CDK 변경 기록](https://github.com/aws/aws-cdk/blob/v2.269.0/CHANGELOG.v2.md)). alpha 패키지는 2026년 11월(2.278.0-alpha.0)에 폐기 표시가 붙었습니다([npm `@aws-cdk/aws-bedrock-agentcore-alpha`](https://www.npmjs.com/package/@aws-cdk/aws-bedrock-agentcore-alpha)).

### 요청 하나가 지나는 경로

요청 하나를 따라가며 모듈이 어떻게 이어지는지 보겠습니다. 아래는 글쓴이가 문서의 흐름을 이어 붙여 만든 예입니다. 사내 웹 앱에서 로그인한 직원이 주문 지원 에이전트에게 "지난주 환불 요청을 정리해 줘"라고 보내고, 에이전트는 Strands로 짜서 Runtime에 올렸으며, 환불 조회 API는 Gateway 뒤에 있다고 가정합니다.

<a href="/assets/images/agentcore-request-path.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 요청 하나가 AgentCore를 지나는 경로">
  <img src="/assets/images/agentcore-request-path.png" alt="요청 하나가 지나는 경로. 클라이언트가 JWT를 담아 Runtime을 부르면 Runtime이 인바운드 인증, 세션 microVM 배정(V2는 스냅숏 복원과 사용자 고정), 워크로드 액세스 토큰 발급을 차례로 하고 에이전트 코드에 넘긴다. 에이전트 루프는 Memory에서 장기 기억을 읽고 Gateway로 도구를 부르며, Gateway는 인바운드 인증, Policy 평가, 아웃바운드 자격 증명을 거쳐 타깃 API를 호출한다. 대화는 Memory 이벤트로 기록되고 ADOT 추적은 CloudWatch를 거쳐 Evaluations가 채점한다. 파란 상자는 플랫폼이 실행하는 단계, 주황 상자는 팀의 코드와 설정이 정하는 단계다.">
</a>

1. **인바운드 인증**: 웹 앱은 사용자가 IdP(신원 제공자)에서 받은 JWT(JSON Web Token)를 `Authorization` 헤더에 담아 런타임 엔드포인트를 HTTPS로 호출합니다. 런타임에 등록한 discovery URL, 허용 audience, 허용 client 기준으로 Runtime이 토큰을 검증하고, 틀리면 요청을 거절합니다([Runtime 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)). OAuth로 설정한 런타임은 AWS SDK의 `InvokeAgentRuntime`으로 부를 수 없습니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html)).
2. **세션 배정**: Runtime은 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id` 헤더로 같은 세션의 요청을 같은 microVM에 보냅니다. 처음 보는 세션 ID라면 새 microVM을 준비하고, 플랫폼 V2에서는 미리 저장해 둔 스냅숏에서 복원합니다. V2는 이 세션을 JWT의 `iss`와 `sub`로 식별한 사용자에게 고정해서, 다른 사용자가 같은 ID를 보내면 거부합니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)).
3. **워크로드 액세스 토큰**: Runtime은 이 에이전트를 나타내는 신원(워크로드 신원)과 사용자 신원으로 `GetWorkloadAccessTokenForJWT`를 호출하고, 받은 토큰을 요청 헤더에 넣어 에이전트 코드에 넘깁니다([워크로드 액세스 토큰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)). 에이전트 코드는 이 토큰을 직접 발급받을 수 없습니다.
4. **에이전트 루프**: 에이전트 코드는 실행 역할 자격 증명으로 Bedrock 모델을 부르고, Memory에서 이 사용자의 장기 기억을 검색해 프롬프트에 넣습니다. 루프를 어떻게 돌지는 Strands가 정합니다. Harness였다면 이 단계를 AgentCore가 대신 돌립니다.
5. **도구 호출**: 모델이 환불 조회 도구를 고르면 에이전트는 Gateway의 MCP 엔드포인트로 `tools/call`을 보냅니다. Gateway는 인바운드 인증을 하고, 정책 엔진이 붙어 있으면 `RefundTool___get_refunds` 같은 행위와 인자를 Cedar 인가 요청으로 만들어 평가합니다. 허용하는 정책이 없으면 거부합니다([Policy 평가 흐름](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html)). 통과하면 Gateway가 타깃에 맞는 아웃바운드 자격 증명을 붙여 API를 호출합니다.
6. **기록**: 에이전트는 이번 대화를 Memory에 이벤트로 씁니다. 장기 기억 추출은 그 뒤에 비동기로 일어납니다([Memory 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html)).
7. **응답과 추적**: 응답은 SSE로 흘러 나갑니다. 관리형 런타임에서는 ADOT(AWS Distro for OpenTelemetry)가 추적을 수집해 CloudWatch로 보내고([Observability 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html)), Evaluations는 그 추적을 채점합니다.

Gateway를 Runtime 앞에 두는 구성도 있습니다. Gateway가 런타임을 HTTP 타깃으로 받으면 Policy와 인터셉터가 에이전트 호출 자체에도 걸립니다. 이때 호출자가 런타임에 직접 닿으면 Gateway의 정책, 가드레일, 인터셉터를 모두 건너뛰므로 런타임이 그 Gateway에서 온 요청만 받게 해야 합니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)).

### 경로에서 플랫폼이 검사하는 곳

이 예시 경로에서 플랫폼이 직접 검사하는 지점은 인바운드 토큰 검증, V2의 세션 고정, 외부 자격 증명을 보관하는 토큰 볼트의 조회, Gateway의 정책 평가 네 곳입니다. 나머지 단계의 안전은 팀이 정한 설정과 코드에 달려 있습니다. microVM은 세션끼리 서로 격리하지만, 같은 microVM 안의 코드는 메타데이터 엔드포인트(MMDS)로 실행 역할 자격 증명을 읽을 수 있습니다. 그래서 실행 역할에 준 권한이 곧 그 세션에서 돌아가는 모든 코드의 권한입니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)).

## 2. Runtime: 세션마다 microVM 하나, 코드가 지킬 계약은 포트와 헬스 체크

Runtime은 세션마다 격리된 실행 환경을 하나씩 주고, 코드에는 정해진 포트에서 정해진 경로로 응답하라는 계약만 요구합니다. 프레임워크나 모델은 상관하지 않습니다([Runtime 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html)).

### 컴퓨트 유형과 플랫폼 버전

Runtime에는 컴퓨트 유형이 두 가지 있습니다([컴퓨트 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-compute-how-it-works.html)). 기본인 **microVMs**는 세션마다 CPU, 메모리, 파일 시스템이 분리된 전용 microVM을 띄우고, 세션이 끝나면 microVM을 종료하고 메모리를 지웁니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)). Harness 보안 문서는 이 microVM이 Firecracker라고 밝힙니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)). **Instances**(2026년 8월 출시)는 계정 안의 EC2 관리형 인스턴스(EC2 managed instances)에서 에이전트를 돌립니다.

microVMs에는 다시 **플랫폼 버전**(platform version) V1과 V2가 있습니다. 플랫폼 버전은 Runtime이 에이전트를 어떻게 시작하는지 정합니다. 런타임 설정을 바꿀 때마다 쌓이는 불변 **런타임 버전**과는 다른 개념입니다. 다만 처음 만든 런타임 버전도 문서에서 "Version 1 (V1)"이라 부르므로 둘을 헷갈리기 쉽습니다.

| 항목 | V1 | V2 | Instances |
|---|---|---|---|
| 세션 시작 | 사전 기동 풀(최선 노력), 풀이 비면 이미지부터 초기화 | 준비해 둔 스냅숏 복원 | 세션마다 EC2 인스턴스 프로비저닝 |
| 생성·업데이트 소요 | 수 초 | 수 분(스냅숏 준비) | 문서에 별도 명시 없음(인스턴스 기동은 세션 첫 호출 때) |
| 최대 세션 수명 | 8시간 | 8시간 | 14일 |
| 컨테이너 이미지 한도 | 2 GB | 10 GB | 문서에 별도 명시 없음 |
| CPU 아키텍처 | ARM64 | ARM64(기본), x86_64(14개 리전, 서울 포함) | x86_64, ARM64 |
| 세션 고정 | 없음 | 기본 켜짐 | 없음 |
| 빌드 워밍업 훅 | 없음 | 지원 | 없음 |

근거는 [microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html), [Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html), [할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)입니다. 2026년 11월 12일부터 서울을 포함한 리전에서 새 런타임은 V2로 만들어집니다([What's New, 2026-11-12](https://aws.amazon.com/about-aws/whats-new/2026/11/new-agentcore-runtime-default/)). 리전 표상 V2가 없는 캘리포니아 북부, 하이데라바드, GovCloud(US-West)에서는 새 런타임도 V1입니다(릴리스 노트는 GovCloud만 적습니다). 기존 런타임은 버전을 그대로 유지하며, 새 런타임을 V1로 두려면 `platformVersion`을 `V1`로 지정합니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)).

x86_64는 2026년 11월 V2에 추가됐습니다([CPU 아키텍처](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html#runtime-cpu-architecture)). CPU 아키텍처는 생성 뒤에 바꿀 수 없으니 처음 만들 때 정해야 합니다.

### 앱 계약: 포트, 경로, 헬스 체크

컨테이너는 `0.0.0.0`에서 프로토콜별 기본 포트를 열어야 합니다([서비스 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html), [HTTP 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html)).

| 프로토콜 | 기본 포트 | 경로 | 메시지 형식 |
|---|---|---|---|
| HTTP | 8080 | `POST /invocations`, `/ws`, `GET /ping` | JSON·SSE, WebSocket |
| MCP | 8000 | `/mcp` | JSON-RPC |
| A2A | 9000 | `/`, 에이전트 카드 `/.well-known/agent-card.json` | JSON-RPC 2.0 |
| AG-UI | 8080 | `/invocations`(SSE), `/ws` | 이벤트 스트림 |

A2A(Agent-to-Agent)는 에이전트끼리 서로를 찾고 통신하는 프로토콜이고, AG-UI(Agent-to-User Interface)는 에이전트의 텍스트, 추론 단계, 도구 호출을 프런트엔드로 스트리밍하는 프로토콜입니다([서비스 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html), [릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)).

microVMs에서는 `protocolConfiguration`으로 포트를 8000–12000 범위에서, `InvokeAgentRuntime`이 부르는 POST 경로도 바꿀 수 있습니다. `/ws` 경로는 바뀌지 않습니다. 1144, 4317–4318, 8443 같은 몇 개 포트는 플랫폼이 예약해 둡니다([호출 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-configure-invocation.html)). MCP는 2026-07-28 버전도 지원합니다. 이 버전은 명세상 상태가 없고 `Mcp-Session-Id` 헤더도 빠졌으므로 Runtime은 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id`를 세션 ID로 씁니다. 하위 호환을 위해 `Mcp-Session-Id`도 받으며, 두 헤더가 함께 오면 `Mcp-Session-Id`를 따릅니다([MCP 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-mcp-protocol-contract.html)).

`/ping`은 `{"status": "Healthy"}` 또는 `"HealthyBusy"`를 돌려줍니다. `HealthyBusy`인 동안 세션은 활성으로 취급되어 유휴 타임아웃에 걸리지 않습니다. 선택 필드 `time_of_last_update`는 상태가 실제로 바뀐 시각만 담아야 합니다. 매 ping마다 현재 시각을 넣으면 플랫폼은 상태가 계속 바뀐다고 보고 유휴 타임아웃을 끝내 발동하지 않습니다. 그러면 세션이 최대 수명까지 남아 세션 할당량을 소진할 수 있습니다.

AgentCore Python SDK를 쓰면 이 계약을 `BedrockAgentCoreApp` 하나로 맞춥니다. 아래 코드는 AgentCore CLI의 Strands 템플릿([main.py](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/main.py#L1-L65))에서 진입점만 떼어 온 것입니다.

```python
from strands import Agent
from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()

@app.entrypoint
async def invoke(payload, context):
    session_id = getattr(context, "session_id", None) or "default-session"
    prompt, actor_id = parse_payload(payload)  # 템플릿의 도우미 함수: 페이로드에서 프롬프트와 사용자 ID 추출
    agent = _get_agent(session_id, actor_id)   # 템플릿의 도우미 함수: Agent(model=..., tools=..., session_manager=...)
    async for event in agent.stream_async(prompt):
        yield event

if __name__ == "__main__":
    app.run()
```

이 템플릿에서 루프는 Strands가 돌립니다. `Agent`에 모델, 도구 목록, 시스템 프롬프트, 대화 기록을 Memory에 저장하는 세션 매니저를 넘기면, `stream_async`가 모델 호출과 도구 실행을 반복하며 이벤트를 흘려 줍니다. Runtime은 이 루프를 들여다보지 않습니다. 같은 자리에 LangGraph나 직접 짠 루프를 넣어도 계약은 같습니다.

SDK 코드를 보면 계약이 어떻게 구현됐는지 알 수 있습니다(`bedrock-agentcore` 1.30.0, 커밋 be21280).

- `POST /invocations`, `GET /ping`, WebSocket `/ws`를 Starlette 라우트로 등록하고([app.py#L316-L320](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L316-L320)) uvicorn으로 띄웁니다([app.py#L23-L31](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L23-L31)).
- 핸들러가 제너레이터면 `text/event-stream`으로 바꿔([app.py#L870-L877](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L870-L877)) 항목마다 `data: <json>`을 보냅니다([#L1289-L1300](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L1289-L1300)).
- 비동기 핸들러는 별도 이벤트 루프에서, 동기 핸들러는 스레드 풀에서 돌립니다([app.py#L1172-L1197](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L1172-L1197)). 장기 실행 문서는 핸들러(`@app.entrypoint`)에서 블로킹 작업을 하면 `/ping`까지 막힐 수 있다고 경고합니다([장기 실행](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html)). SDK 코드로 보면 이 SDK에서는 `/ping`이 막히지 않습니다. 다만 비동기 핸들러는 작업 루프 하나를 함께 쓰므로, 그 안의 블로킹 호출은 같은 세션의 다른 요청을 막습니다. 블로킹 작업은 문서 권고대로 스레드로 넘깁니다.
- `/ping` 응답은 강제 상태, 사용자 정의 핸들러, 자동 판단 순으로 정하고, 진행 중인 비동기 작업이 있으면 `HealthyBusy`를 냅니다. `time_of_last_update`는 상태가 바뀔 때만 갱신합니다([app.py#L577-L601](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L577-L601)).
- `app.run()`은 `/.dockerenv` 파일이나 `DOCKER_CONTAINER` 환경 변수가 있을 때만 `0.0.0.0`에 바인딩하고, 없으면 `127.0.0.1`에 바인딩합니다([app.py#L987-L1009](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L987-L1009)). 계약은 `0.0.0.0`을 요구하므로, 직접 만든 이미지에서 둘 다 없으면 루프백에만 묶일 수 있습니다. TypeScript SDK는 기본이 `0.0.0.0`입니다([app.ts#L136-L142](https://github.com/aws/bedrock-agentcore-sdk-typescript/blob/2366cf8c0d59071ad285006a333cbf8f4debfcb8/src/runtime/app.ts#L136-L142)).

요청이 끝난 뒤에도 일을 계속하는 에이전트는 작업 시작과 끝을 SDK에 알립니다. 그러면 SDK가 그동안 `/ping`을 `HealthyBusy`로 돌려줍니다. SDK 코드에는 비동기 함수를 감싸는 `async_task` 데코레이터도 있지만([app.py#L547-L575](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L547-L575)), 문서가 안내하는 API는 아래 두 메서드와 `@app.ping`입니다([장기 실행](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-long-run.html)).

```python
task_id = app.add_async_task("data_processing")
# ... 백그라운드 작업 ...
app.complete_async_task(task_id)
```

에이전트 코드가 받는 헤더도 정해져 있습니다. 세션 ID는 `X-Amzn-Bedrock-AgentCore-Runtime-Session-Id`, 워크로드 액세스 토큰은 `WorkloadAccessToken` 또는 `X-Amz-Bedrock-AgentCore-Identity-WAT`로 들어오고, SDK가 이를 요청 컨텍스트에 넣습니다([app.py#L687-L710](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L687-L710)). SDK는 호출자가 보낸 헤더 가운데 `x-amzn-`으로 시작하는 것은 `X-Amzn-Bedrock-AgentCore-Runtime-Custom-` 접두사가 붙은 것만 코드에 넘깁니다([models.py#L256-L278](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/models.py#L256-L278)).

컨테이너가 4xx나 5xx를 돌려주면 호출자는 HTTP 424 `RuntimeClientError`를 받습니다. 원인은 CloudWatch 로그에서 찾아야 합니다([HTTP 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html)).

### 세션 수명주기

세션은 애플리케이션이 준 `runtimeSessionId`(33–256자, [API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeAgentRuntime.html))로 첫 호출 때 생기고, 비워 두면 Runtime이 만들어 줍니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html)). `InvokeAgentRuntime`과 셸 명령을 실행하는 `InvokeAgentRuntimeCommand`는 같은 세션의 같은 컨테이너와 파일 시스템을 봅니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)).

<a href="/assets/images/agentcore-runtime-session.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Runtime 세션의 상태 전이">
  <img src="/assets/images/agentcore-runtime-session.png" alt="Runtime 세션 상태 전이. 첫 호출로 Active가 되고, 일이 끝나면 Idle, 새 호출이 오면 다시 Active가 된다. 유휴 시간이 idleRuntimeSessionTimeout(기본 900초)을 넘으면 Idle에서, maxLifetime(기본 28800초) 도달, StopRuntimeSession 호출, 헬스 체크 실패면 Active나 Idle에서 Stopped로 간다. Stopped 세션을 같은 ID로 다시 부르면 새 microVM에서 Active가 되고 V2에서는 스냅숏에서 복원한다. 세션 스토리지, 직접 붙인 EFS와 S3 Files, 세션 ID는 Stopped 뒤에도 남는다.">
</a>

- **Active**: 동기 요청이나 명령을 처리 중이거나, `/ping`이 `HealthyBusy`를 돌려주는 상태입니다.
- **Idle**: 처리할 일이 없지만 다음 호출을 기다리는 상태입니다.
- **Stopped**: microVM이 종료된 상태입니다. 유휴 시간이 `idleRuntimeSessionTimeout`(기본 900초, 60–28800초)을 넘거나, 수명이 `maxLifetime`(기본 28800초)에 닿거나, `StopRuntimeSession`을 부르거나, 헬스 체크에 실패하면 이렇게 됩니다([수명주기 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html)).

Stopped 세션도 같은 ID로 다시 부르면 새 microVM에서 Active로 돌아옵니다. 세션 자체는 런타임 ARN을 지울 때까지 유효합니다. 메모리와 디스크에 있던 내용은 사라지므로, 파일을 넘기려면 세션 스토리지(프리뷰, 세션당 1 GB, 14일 유휴 시 만료, 버전 업데이트 시 초기화)나 직접 붙인 EFS, S3 버킷과 양방향으로 동기화되는 파일 시스템인 S3 Files를 씁니다([파일 시스템 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-filesystem-configurations.html)). 세션보다 오래 남을 구조화된 상태는 Memory에 둡니다. 세션을 만들거나 정리하는 짧은 순간에 같은 세션으로 들어온 요청은 409 `RetryableConflictException`을 받으니 짧은 지수 백오프로 재시도합니다.

### 세션 고정과 세션 컨텍스트 키

V2 microVM에서는 **세션 고정**(session pinning)이 기본으로 켜져 있습니다. 세션을 만든 요청의 사용자 신원을 기억해 두고, 이후 요청이 다른 사용자이거나 다른 인증 방식이면 `AccessDeniedException`으로 거부합니다([세션 고정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html#runtime-session-pinning)). 사용자 신원은 인바운드 인증 방식에 따라 정해집니다. 표의 SigV4(Signature Version 4)는 AWS 자격 증명으로 요청에 서명하는 IAM 인증 방식입니다.

| 인바운드 인증 | 세션의 사용자 신원 |
|---|---|
| JWT bearer 토큰 | 검증된 토큰의 `iss`와 `sub` 조합(발급자가 다르면 다른 사용자) |
| SigV4와 `X-Amzn-Bedrock-AgentCore-Runtime-User-Id` 헤더 | 헤더 값 |
| SigV4만 | 없음(고정 안 됨) |

V1과 Instances에는 이 검사가 없습니다. 어느 쪽이든 사용자와 세션 ID의 대응, 사용자당 세션 수 같은 수명주기 관리는 클라이언트 백엔드 몫입니다. 세션 ID의 최소 33자는 API 길이 제약입니다. V2에서는 세션 고정이 다른 사용자의 접근을 막고, V1과 Instances에서는 추측할 수 없는 ID와 백엔드의 사용자·세션 대응 검사가 유일한 방어입니다.

V2는 세션마다 받는 실행 역할 자격 증명에 IAM 컨텍스트 키 `aws:AgentCoreRuntimeSourceSid`(세션 ID)와 `aws:AgentCoreRuntimeSourceArn`(런타임 ARN)을 붙입니다. 역할 하나로 세션마다 다른 S3 접두사만 허용하는 식으로 쓸 수 있습니다. 문서는 이 키가 자격 증명이 어느 세션에서 나왔는지를 증명할 뿐, 요청이 그 microVM 안에서 나왔다는 증거는 아니라고 덧붙입니다. 아래는 문서가 말한 대로 키를 리소스 ARN 변수로 쓴 글쓴이의 예입니다.

```json
{
  "Effect": "Allow",
  "Action": ["s3:GetObject", "s3:PutObject"],
  "Resource": "arn:aws:s3:::amzn-s3-demo-bucket/sessions/${aws:AgentCoreRuntimeSourceSid}/*"
}
```

### V2 스냅숏이 코드에 요구하는 것

V2는 런타임을 만들거나 업데이트할 때 에이전트를 한 번 띄우고, 헬스 체크가 처음 통과한 순간의 메모리, 파일, 실행 중인 프로세스를 스냅숏으로 저장합니다. 이후 모든 세션은 그 스냅숏을 복원해 시작합니다([V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html)). 그래서 생성과 업데이트가 수 분 걸리고, 헬스 체크가 제때 통과하지 못하면 생성 자체가 실패합니다. `create`와 `update`는 `CREATING`이나 `UPDATING` 상태에서 돌아오므로 `READY`나 `FAILED`가 될 때까지 폴링합니다. 스냅숏은 엔드포인트가 가리키는 런타임 버전마다 하나씩 관리되고, 어떤 엔드포인트도 가리키지 않게 되면 기존 세션이 끝난 뒤 삭제됩니다.

초기화를 스냅숏에 담으려면 빌드 워밍업 훅(build warmup hook)을 씁니다. 헬스 체크는 서버가 요청을 받을 수 있게 되자마자 통과시키고, 모델이나 데이터 적재는 훅의 `memory` 호출에서 합니다. `memory` 호출이 끝난 시점에 프로세스가 참조하는 것만 스냅숏에 남습니다. 이어지는 `disk` 호출에서는 세션이 처음 읽을 파일을 한 번 읽어 둡니다. 두 호출은 합쳐 120초 안에 끝나야 합니다. SDK에서는 `BedrockAgentCoreApp(warmup_hook=HookConfig(path="/warmup"))`로 앱을 만들고 `@app.warmup(WarmupType.MEMORY)`와 `@app.warmup(WarmupType.DISK)`로 두 처리기를 등록한 뒤, 런타임에 `POST /warmup`을 부르는 빌드 워밍업 훅(`hooksConfiguration.build.warmup.action.httpPost.path`)을 설정합니다([V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html), [라이프사이클 훅 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-hooks.html)). 문서의 헤드리스 브라우저 예제에서는 새 세션 100개의 첫 응답이 훅을 썼을 때 중앙값 3.0초, 90번째 백분위수 3.5초였고, 쓰지 않았을 때는 5.4초와 28.7초였습니다.

스냅숏 이전에 만든 값은 모든 세션이 공유하고, 문서는 여기서 생기는 함정을 다섯 가지 꼽습니다.

- **난수**: Python `random`과 JavaScript `Math.random()`은 모든 세션에서 같은 수열을 냅니다. 비밀값과 식별자는 핸들러에서 `secrets`나 `os.urandom()`으로 만들고, 복원 뒤 다시 시드하는 AWS-LC나 snapshot-safe OpenSSL을 씁니다. CLI의 Dockerfile 템플릿은 이미 `openssl-snapsafe-libs`로 바꿔 둡니다([Dockerfile.template#L1-L8](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/Dockerfile.template#L1-L8)). 스냅숏 시점에 떠 있던 헤드리스 브라우저는 TLS 키를 포함한 난수 상태가 모든 세션에서 같으니 세션마다 새로 띄웁니다.
- **시각**: 스냅숏 전에 잰 시각은 고정됩니다. `time.monotonic()`은 복원을 지나도 앞으로 가지 않으므로 경과 시간의 기준점도 핸들러에서 잡습니다.
- **자격 증명과 클라이언트**: 모듈 범위에서 만든 AWS SDK 클라이언트는 스냅숏 전에 자격 증명을 읽기 때문에 세션 컨텍스트 키가 없습니다. 컨텍스트 키가 필요한 클라이언트는 핸들러에서 새 `boto3.Session()`으로 만듭니다. `boto3.client()`는 기본 세션이 먼저 읽은 자격 증명을 재사용하기 때문입니다.
- **고정 출발 포트**: 스냅숏 때 열려 있던 소켓이 복원 뒤에도 포트를 잡고 있어, 같은 포트에 바인딩하는 새 연결은 실패합니다.
- **바뀌는 데이터**: Gateway의 도구 목록처럼 업데이트 없이 바뀌는 데이터를 스냅숏 전에 받아 두면 모든 세션이 옛 목록을 씁니다.

[V2 최적화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-v2-optimize.html) 문서의 예는 SDK 대신 FastAPI로 직접 짠 서버이고, 클라이언트를 만드는 위치가 요점입니다.

```python
import boto3
from fastapi import FastAPI, Request

app = FastAPI()
bedrock = boto3.client("bedrock-runtime")  # 스냅숏 전에 만들어 모든 세션이 재사용

@app.post("/invocations")
async def invoke(request: Request):
    session_id = request.headers["X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"]
    s3 = boto3.Session().client("s3")  # 세션 컨텍스트 키가 담긴 자격 증명
    state = s3.get_object(Bucket="amzn-s3-demo-source-bucket",
                          Key=f"sessions/{session_id}/state.json")
    # 응답 반환과 /ping 라우트는 생략
```

### 자원과 과금 단위

V2에서 자원 설정(`resourceConfigurations`)을 두지 않으면 세션마다 2 vCPU, 8 GB가 기본으로 잡히고, 실제로 쓴 vCPU와 메모리만 초 단위 사용량 요금으로 냅니다. 이때 세션은 기본 할당 이상으로 늘어나지 않습니다. `minimumMemoryInMiB`로 확약 기준선(committed baseline)을 정하면 세션이 끝날 때까지 기준선 요금을 내는 대신 더 낮은 단가가 붙고, 기준선의 4배까지 순간적으로 늘어날 수 있습니다([자원 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html#runtime-v2-resource-configurations)).

| `minimumMemoryInMiB` | 기준선 | 최대 | 디스크 |
|---|---|---|---|
| 1024 | 1 GB, 0.25 vCPU | 4 GB, 1 vCPU | 10 GB |
| 2048 | 2 GB, 0.5 vCPU | 8 GB, 2 vCPU | 10 GB |
| 4096 | 4 GB, 1 vCPU | 16 GB, 4 vCPU | 16 GB |
| 8192 | 8 GB, 2 vCPU | 32 GB, 8 vCPU | 32 GB |

가격 페이지는 CPU를 I/O 대기 동안 쓰지 않으면 CPU 요금이 없고, 메모리는 초 단위 실제 사용량(최소 128 MB)으로 매기며 V2에서는 120초 동안 쓰지 않은 메모리를 회수한다고 적습니다([가격](https://aws.amazon.com/bedrock/agentcore/pricing/)). 같은 페이지의 V2 단가는 ARM이 vCPU 시간당 0.1276달러와 GB 시간당 0.0169달러(확약 기준선 0.0997달러, 0.0132달러), x86이 0.1505달러와 0.0199달러(기준선 0.1176달러, 0.0156달러)입니다(2026-12-16). 과금 구간이 microVM 준비부터 세션 종료까지라서 유휴 세션 타임아웃은 비용 설정이기도 합니다. 문서는 사용량 요금으로 시작해 `CPUUsed-vCPUHours`와 `MemoryUsed-GBHours` 지표를 보고 평소 사용량에 맞는 기준선을 고르라고 권합니다. 업데이트 요청에 `resourceConfigurations`를 빼면 사용량 요금으로 돌아가므로, 이미지 태그만 바꾸는 업데이트에도 같은 값을 다시 넣어야 합니다.

### Instances

Instances는 microVM으로는 안 되는 요구가 있을 때 고릅니다. 세션이 최대 14일 가고, GPU 인스턴스 유형(`g5`, `g6e`, `g7` 계열과 `inf2` 등)을 고를 수 있으며, 같은 용량 공급자(capacity provider)를 쓰는 런타임 여러 개를 같은 세션 ID로 부르면 한 인스턴스에서 파일 시스템을 공유합니다([Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)). 한 세션에 올릴 수 있는 에이전트는 `STANDARD` 모드에서 20개, `PRIVILEGED` 모드에서 1개입니다. 용량 공급자가 운영 체제, 인스턴스 유형, VPC, EBS 볼륨, IAM 역할을 정하고, 세션이 멈춰도 EBS 볼륨은 남았다가 같은 세션 ID로 다시 부르면 새 인스턴스에 붙습니다. 네트워크는 VPC 모드만 됩니다. 인스턴스와 볼륨은 계정의 EC2 요금으로 청구되고 여기에 AgentCore 관리 수수료(EC2 온디맨드 가격의 일정 비율)가 붙습니다. EC2 요금에는 Savings Plans와 ODCR(온디맨드 용량 예약)을 그대로 쓸 수 있지만 관리 수수료에는 적용되지 않습니다([가격](https://aws.amazon.com/bedrock/agentcore/pricing/)). 서울 리전은 2026년 11월 Instances 확장 대상에 들어갔습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)).

### 배포: AgentCore CLI와 API

AgentCore CLI(Node.js 20.12 이상)로는 다음 순서를 따릅니다([CLI 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html)).

```bash
npm install -g @aws/agentcore
agentcore create --name MyProject --template agent-python-strands
cd MyProject
agentcore dev --mode browser     # 로컬 실행, 브라우저 테스트 화면(Agent Inspector)
agentcore deploy
agentcore invoke --runtime agent --payload '{"prompt":"Hello, what can you do?"}'
```

`agentcore deploy`는 `agentcore/agentcore.json`에 선언한 자원을 `@aws/agentcore-cdk`의 `AgentCoreApplication` 구성으로 만드는 CDK 스택을 배포합니다([cdk-stack.ts](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/cdk/lib/cdk-stack.ts#L1-L20)). 빌드 유형은 직접 코드 배포인 `CodeZip`, CodeBuild가 이미지를 만드는 `Container`, 로컬에서 만드는 `ContainerLocal` 세 가지입니다([runtimeBuild.ts](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/core/project/runtimeBuild.ts#L56-L61)). 직접 코드 배포 패키지는 압축 250 MB, 해제 750 MB까지이고 Node.js 22와 Python을 받습니다. 지원 표에는 Python 3.10–3.14가 있지만 3.10과 3.11은 2026년 6월 30일에 지원 중단일이 지났고 8월 31일부터 런타임 업데이트가 막혔으므로, 새로 만든다면 3.12–3.14를 씁니다([지원 런타임](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-code-deploy-supported-runtimes.html)). 폐기된 스타터 툴킷은 직접 코드 배포에서 런타임을 지정하지 않으면 `PYTHON_3_11`이 쓰인다고 적어 두고 있어서([launch.py](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/src/bedrock_agentcore_starter_toolkit/operations/runtime/launch.py#L1222-L1266)), 툴킷으로 만든 프로젝트는 런타임 버전부터 확인해야 합니다.

API로 직접 만들 때는 `bedrock-agentcore-control`의 `create_agent_runtime`을 씁니다. 아래 호출은 문서 예제의 필드로 V2 런타임을 만듭니다.

```python
import boto3

client = boto3.client("bedrock-agentcore-control", region_name="us-west-2")
client.create_agent_runtime(
    agentRuntimeName="my_agent",
    roleArn="arn:aws:iam::111122223333:role/AgentExecutionRole",
    agentRuntimeArtifact={"containerConfiguration": {
        "containerUri": "111122223333.dkr.ecr.us-west-2.amazonaws.com/my-agent:latest"}},
    networkConfiguration={"networkMode": "PUBLIC"},
    platformVersion="V2",
    resourceConfigurations=[{"minimumMemoryInMiB": 4096}],
)
```

런타임을 업데이트하면 새 런타임 버전이 생기고 `DEFAULT` 엔드포인트가 자동으로 그 버전을 가리킵니다. 개발, 테스트, 운영용 엔드포인트를 `CreateAgentRuntimeEndpoint`로 따로 만들어 두면 엔드포인트가 가리키는 버전을 바꾸는 방식으로 배포와 롤백을 합니다. 직접 만든 엔드포인트는 런타임을 업데이트해도 따라 움직이지 않습니다([버전과 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html)). V2에서는 엔드포인트가 새 버전을 가리킬 때마다 스냅숏 빌드가 돕니다.

버전 문서의 예제는 클라이언트와 값 형식이 API 참조와 맞지 않아서, 아래는 글쓴이가 [CreateAgentRuntimeEndpoint](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntimeEndpoint.html)와 [UpdateAgentRuntimeEndpoint](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_UpdateAgentRuntimeEndpoint.html)의 필드로 쓴 예입니다. 엔드포인트 이름에는 하이픈을 쓸 수 없고, 버전은 `"1"`, `"2"` 같은 숫자 문자열입니다.

```python
control = boto3.client("bedrock-agentcore-control", region_name="us-west-2")

# 운영 엔드포인트를 검증한 버전 2에 고정
control.create_agent_runtime_endpoint(
    agentRuntimeId=AGENT_RUNTIME_ID, name="prod", agentRuntimeVersion="2")

# 버전 3으로 올리고, 문제가 생기면 같은 호출에 "2"를 넣어 되돌림
control.update_agent_runtime_endpoint(
    agentRuntimeId=AGENT_RUNTIME_ID, endpointName="prod", agentRuntimeVersion="3")
```

엔드포인트는 만들 때 `CREATING`, 옮길 때 `UPDATING`을 거쳐 `READY`가 되고, 실패하면 `CREATE_FAILED`나 `UPDATE_FAILED`가 되므로 상태를 폴링합니다.

### 네트워크 모드: PUBLIC과 VPC

사내 API나 RDS처럼 VPC 안에만 있는 자원을 에이전트가 불러야 하면 런타임을 VPC 모드로 만듭니다. `networkConfiguration.networkMode`는 `PUBLIC`과 `VPC` 둘 중 하나이고, `VPC`일 때 `networkModeConfig`에 `subnets`와 `securityGroups`를 각각 1–16개 넣습니다([VpcConfig](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_VpcConfig.html)). 아래는 앞의 생성 예에서 자원 설정을 빼고 네트워크 설정만 [VPC 문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)의 값으로 바꾼 것입니다.

```python
client.create_agent_runtime(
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

VPC 모드에서 AgentCore는 서비스 연결 역할 `AWSServiceRoleForBedrockAgentCoreNetwork`로 지정한 서브넷에 ENI(탄력적 네트워크 인터페이스)를 만들고, 에이전트는 이 ENI의 사설 IP로 VPC 안의 자원에 닿습니다. 통신 범위는 ENI에 붙인 보안 그룹이 정합니다. RDS(MySQL)라면 런타임 보안 그룹에 RDS 보안 그룹으로 가는 TCP 3306 아웃바운드를, RDS 보안 그룹에 런타임 보안 그룹에서 오는 3306 인바운드를 열고, 런타임 쪽 인바운드는 열지 않습니다. 직접 붙인 EFS와 S3 Files에는 TCP 2049가 필요합니다. Code Interpreter와 Browser도 같은 `networkModeConfig`로 VPC에 붙습니다.

서브넷은 리전마다 정해진 가용 영역(AZ) ID에만 둘 수 있고, 서울은 `apne2-az1`, `apne2-az2`, `apne2-az3`입니다. 다른 AZ의 서브넷을 주면 생성이 실패하므로 `aws ec2 describe-subnets --subnet-ids <id> --query 'Subnets[0].AvailabilityZoneId'`로 먼저 확인합니다. 문서는 서로 다른 AZ에 사설 서브넷을 두 개 이상, 연결할 자원과 같은 AZ에 두라고 권합니다.

VPC 모드의 런타임은 기본으로 같은 VPC 안의 자원하고만 통신하고, ENI가 사설 IP만 받으므로 공용 서브넷에 두어도 인터넷에 나가지 못합니다. 인터넷이 필요하면 NAT 게이트웨이로 가는 기본 경로(`0.0.0.0/0`)를 둔 사설 서브넷에 둡니다. 인터넷이 없는 VPC에서는 ECR(`com.amazonaws.region.ecr.dkr`, `com.amazonaws.region.ecr.api`), S3 게이트웨이(`com.amazonaws.region.s3`), CloudWatch Logs(`com.amazonaws.region.logs`) 엔드포인트가 필수입니다. 컨테이너 에이전트는 ECR 이미지를 주기적으로 다시 받고 그 레이어가 S3에 있으므로, NAT가 있어도 무료인 S3 게이트웨이 엔드포인트를 두라고 문서가 강하게 권합니다.

에이전트 코드가 부르는 Gateway, Memory, Identity도 같은 ENI로 나가므로, 인터넷이 없는 VPC라면 AgentCore 인터페이스 엔드포인트가 있어야 닿습니다. 데이터 플레인 엔드포인트 `com.amazonaws.region.bedrock-agentcore`가 Runtime, 내장 도구, Memory, Identity, Web Search를, `com.amazonaws.region.bedrock-agentcore.gateway`가 Gateway를 받고, 프라이빗 DNS를 켜면 SDK는 기본 DNS 이름 그대로 엔드포인트로 갑니다([인터페이스 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/vpc-interface-endpoints.html)). 다만 엔드포인트 정책은 IAM 주체로만 제한할 수 있어서, JWT(OAuth)로 부르는 런타임이나 Gateway를 쓰려면 정책의 Principal을 `*`로 두어야 합니다. Bedrock 모델 같은 다른 AWS 서비스도 NAT나 그 서비스의 엔드포인트가 필요합니다. 이 관계는 글쓴이가 VPC 문서의 "같은 VPC 안에서만 통신" 규칙과 엔드포인트 문서를 이어 정리한 것입니다. VPC 안의 앱이 Runtime과 Gateway를 부를 때도 같은 엔드포인트를 씁니다. Gateway가 VPC 안의 사설 MCP 서버나 API를 부르려면 런타임의 VPC 모드와 별개로 타깃에 VPC Lattice 기반 `privateEndpoint`를 두며, 지원 AZ 목록도 다릅니다([Gateway VPC 송신](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-vpc-egress.html)).

네트워크 설정을 바꾸면 새 런타임 버전이 생기므로 직접 만든 엔드포인트는 그 버전으로 옮겨야 적용됩니다. 문서는 VPC 연결이 세션 시작 시간을 늘릴 수 있다고 적습니다. VPC에 연결한 런타임만 허용하려면 `CreateAgentRuntime`과 `UpdateAgentRuntime`에 조건 키 `bedrock-agentcore:subnets`, `bedrock-agentcore:securityGroups`를 쓴 IAM 거부 정책을 겁니다([VPC 조건 키](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/security-vpc-condition.html)).

### 할당량

| 항목 | 기본값 | 조정 |
|---|---|---|
| 동기 요청 타임아웃 | 15분 | 불가 |
| 요청·응답 페이로드 | 100 MB | 불가 |
| 스트리밍 연결 최대 시간 | 60분 | 불가 |
| 비동기 작업 최대 시간 | 8시간(microVMs), 14일(Instances) | 불가 |
| 세션당 동시 연결(V2) | 150 + vCPU당 50 | 불가 |
| 계정당 활성 세션 | 5,000(버지니아·오리건), 2,500(그 밖의 리전) | 가능 |
| 새 세션 생성 속도 | 계정당 25 TPS | 가능 |
| 데이터 플레인 API 전체 | 계정당 1,000 TPS | 가능 |
| 에이전트 환경 변수 합계 | 4 KB | 불가 |

출처는 [할당량 문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)입니다. 새 세션 생성 속도 25 TPS는 계정의 모든 엔드포인트가 나눠 쓰므로, 짧은 시간에 새 사용자가 몰리는 서비스라면 활성 세션 수와 함께 이 값도 확인해야 합니다.

요청 속도 한도를 넘은 `InvokeAgentRuntime`은 HTTP 429 `ThrottlingException`을 받고, 문서는 애플리케이션에서 지수 백오프로 재시도하라고 권합니다. 앞에서 본 409 `RetryableConflictException`은 기본 재시도를 켠 AWS SDK가 알아서 재시도하지만, 재시도를 껐거나 API를 직접 부르면 애플리케이션이 재시도해야 합니다([에이전트 호출](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-invoke-agent.html)). JWT로 설정한 런타임은 HTTPS로 직접 부르므로 이 재시도를 앱이 맡습니다.

### 문서가 꼽는 보안 기본값

[Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)의 권고 가운데 코드와 설정을 바로 바꾸게 하는 항목만 추렸습니다.

- 앞에서 본 MMDS 노출 때문에 실행 역할 권한을 좁힙니다. 2026년 6월 30일부터 MMDSv2를 켜지 않은 런타임은 호출되지 않으며, `metadataConfiguration`의 `requireMMDSV2`를 `true`로 둡니다.
- 엔트리포인트는 `prompt`가 문자열인지 확인하고 사용자 메시지에 섞인 `toolUse` 블록을 걸러야 합니다. 프레임워크가 이 블록을 받으면 모델 판단 없이 도구를 바로 실행할 수 있고, Runtime에는 이를 거르는 서버 측 보호가 없습니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).
- 실행 역할의 신뢰 정책에 `aws:SourceArn`과 `aws:SourceAccount` 조건을 넣어 혼동된 대리인(confused deputy) 문제를 막습니다.
- Gateway를 앞에 둔다면 런타임이 Gateway를 거친 호출만 받게 합니다([인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)).

## 3. Harness: Runtime 안에서 도는 관리형 에이전트 루프

Harness는 모델, 도구, 지침을 설정으로 받아 에이전트 루프를 AgentCore가 직접 돌려 주는 기능입니다. 루프는 Runtime 위에서 돌고, 설정에서 빠진 값은 AgentCore의 관리형 기본값으로 채워집니다([Harness](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html)).

### 무엇을 대신해 주는가

코드 기반 에이전트는 루프를 직접 짜고 Memory, Gateway, Browser, Code Interpreter, 아웃바운드 Identity를 코드에서 부릅니다. Harness에서는 이것들이 설정 필드 하나씩입니다. 모델을 바꾸거나 도구를 더하는 일도 재배포 없이 설정만 바꾸면 됩니다([Harness와 Runtime 비교](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html)).

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/harness-architecture.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Harness가 묶는 AgentCore 기능">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/harness-architecture.png" alt="AgentCore Harness 구조. CreateHarness와 InvokeHarness로 다루는 Harness가 모델(Bedrock, Anthropic·OpenAI·Gemini 직접 API, LiteLLM), 도구(MCP 서버, Gateway와 Policy, Browser, Code Interpreter, 웹 검색, 인라인 함수), 메모리(단기·장기, 기본 관리형 또는 직접 가져온 메모리), 스킬(AWS 스킬, Git, S3, 컨테이너 내장)을 묶는다. 그 아래에 Firecracker microVM과 세션 스토리지·S3 Files·EFS를 쓰는 Runtime, 인바운드·아웃바운드 인증의 Identity, CloudWatch 추적·로그·지표의 Observability, 평가기·A/B 테스트·추천의 Evaluations와 Optimization 층이 있다.">
</a>
*그림: AWS, [AgentCore harness](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness.html).*

Harness 안쪽은 실행 위치, 루프 구현, 과금 세 가지로 나눠 보면 됩니다.

- **실행 위치**: Harness를 만들면 AgentCore가 관리형 Runtime과 그 `DEFAULT` 엔드포인트를, 메모리 설정을 비웠다면 관리형 Memory까지 함께 만듭니다([Harness 운영](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-operations.html)). CloudTrail은 Harness 작업을 `AWS::BedrockAgentCore::Runtime` 아래에 기록합니다. 세션마다 Firecracker microVM이 하나씩 뜨고, 에이전트는 그 안에서 자기 파일 시스템과 셸을 씁니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).
- **루프 구현**: 루프는 Strands Agents로 돕니다. 2026년 11월부터는 Strands Harness를 써서 관리형 기본값(권장 모델, 작업 지향 지침, 대화 요약, 프롬프트 캐싱)과 계획, 웹 조회, 파일 접근, 컨텍스트 덜어 내기, 하위 에이전트 위임용 내장 도구를 줍니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). Strands의 Python SDK 저장소는 `strands-agents/harness-sdk`로 이름이 바뀌었습니다([GitHub](https://github.com/strands-agents/harness-sdk/tree/400131228d93204a2130cadc3789884414cbec9c)). Strands 코드는 Harness를 코드로 내보낸 뒤에야 직접 다루게 됩니다.
- **과금**: Harness 자체 요금은 없고 밑에서 쓴 Runtime, Memory, 도구 같은 기능의 요금만 냅니다. 할당량도 Runtime의 것을 그대로 따릅니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)).

리전 표를 보면 캘리포니아 북부, 밀라노, 스페인, 말레이시아, 하이데라바드, 태국, 중국 두 리전에는 Harness가 없고 서울에는 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).

### 만들고 부르기

AgentCore CLI에서는 `agentcore create`에 이름만 주거나 대화형 마법사를 쓰면 기본으로 Harness 프로젝트가 만들어지고, 명령 네 개로 배포와 호출까지 할 수 있습니다([Harness 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-get-started.html)).

```bash
agentcore create --name MyResearchAgent
cd MyResearchAgent
agentcore deploy
agentcore invoke --harness MyResearchAgent --session-id "$(uuidgen)" \
  --prompt 'Research three tropical vacation options under USD $3,000.'
```

API로는 `CreateHarness`에 이름과 실행 역할만 넘겨도 됩니다. 아래는 문서에 나온 필드 모양으로 글쓴이가 만든 예입니다. 주문 지원 에이전트에 Gateway 도구 하나와 사람 승인용 인라인 함수 하나를 붙이고, 바뀔 수 있는 기본값을 고정했습니다.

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

호출은 데이터 플레인의 `invoke_harness`입니다. `runtimeSessionId`는 33자 이상이어야 하고, 같은 ID를 다시 쓰면 같은 환경에서 대화가 이어집니다. 응답은 `messageStart`, `contentBlockDelta`, `messageStop`, `metadata`, `hookEvent`, `runtimeClientError` 같은 이벤트 스트림으로 옵니다. `messageStop`의 `stopReason`이 `end_turn`이면 정상 종료이고, `max_iterations_exceeded`, `timeout_exceeded`, `max_output_tokens_exceeded`, `hook_stopped`는 한도나 훅이 루프를 멈춘 경우입니다. `tool_use`는 모델이 인라인 함수를 골라 클라이언트에 처리를 넘긴 경우로, 아래 예처럼 텍스트만 출력하면 도구 호출 요청을 놓칩니다. 이어 가는 방법은 아래 인라인 함수 설명에 있습니다.

```python
client = boto3.client("bedrock-agentcore", region_name="ap-northeast-2")  # import boto3는 앞 예와 같음
response = client.invoke_harness(
    harnessArn=HARNESS_ARN,
    runtimeSessionId=SESSION_ID,
    messages=[{"role": "user", "content": [{"text": "지난주 환불 요청을 정리해 줘"}]}],
)
for event in response["stream"]:
    if "contentBlockDelta" in event:
        print(event["contentBlockDelta"]["delta"].get("text", ""), end="")
```

### 모델과 관리형 기본값

모델 설정은 `bedrockModelConfig`, `openAiModelConfig`, `geminiModelConfig`, `liteLlmModelConfig` 네 가지 중 하나입니다([HarnessModelConfiguration](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_HarnessModelConfiguration.html)). CLI의 `--model` JSON에서는 `provider`를 `bedrock`, `open_ai`, `gemini`, `lite_llm`으로 씁니다. Harness 구조 그림에는 Anthropic 직접 API가 보이지만 Anthropic 전용 설정 키는 없고, 문서는 그 밖의 제공자를 LiteLLM으로 붙이라고 안내합니다. 같은 세션 안에서도 호출마다 `model`을 바꿀 수 있고 대화 맥락은 이어집니다([모델과 지침](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-models.html)). Bedrock 모델은 기본으로 Converse API(`converse_stream`)를 쓰고, `responses`나 `chat_completions` 형식은 OpenAI 호환 형식을 받는 Amazon Bedrock Mantle 엔드포인트(`bedrock-mantle`)로 갑니다. `converse_stream`을 쓰는 Bedrock 모델 가운데 프롬프트 캐싱을 지원하는 모델에는 시스템 프롬프트, 도구 정의, 대화 기록에 캐싱이 자동으로 걸립니다. 외부 제공자의 API 키는 Identity의 토큰 볼트에 두고 ARN으로 가리킵니다.

기본 모델은 경로마다 다릅니다. API나 `agentcore harness create`로 만들면서 모델을 비우면 서비스 기본값인 Claude Opus 5(`global.anthropic.claude-opus-5`, 상용 리전)가 쓰입니다. 반면 `agentcore add harness`는 `harness.yaml`에 Claude Sonnet 5.5(`global.anthropic.claude-sonnet-5-5`)를 적어 넣습니다. 문서는 서비스 기본값이 바뀔 수 있다고 명시합니다.

대화가 길어질 때의 처리도 다릅니다. `truncation`을 비우면 서비스는 오래된 턴을 요약하는데, 현재 기본값은 `summaryRatio` 0.3, `preserveRecentMessages` 10입니다. CLI의 `harness.yaml` 템플릿은 `strategy: sliding_window`를 적어 둡니다([harness.yaml#L76-L92](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/harness/harness.yaml#L76-L92)). 그래서 같은 에이전트라도 API로 만들었는지 CLI로 만들었는지에 따라 기본 모델과 문맥 관리 방식이 달라집니다. 문서는 동작을 고정하려면 `model`, `systemPrompt`, `truncation`, 개별 `allowedTools` 선택자를 직접 적으라고 권합니다([Harness 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-get-started.html)). `truncation`은 전략만 적으면 그 전략의 현재 기본 설정이 쓰이고 이 값도 바뀔 수 있으므로, 앞의 예처럼 `slidingWindow.messagesCount`까지 적어야 고정됩니다([Harness 메모리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html)).

### 도구

Harness는 여섯 가지 도구 유형과 관리형 내장 도구를 받습니다([도구](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html)).

| 유형 | `type` 값 | 실행 위치와 인증 |
|---|---|---|
| 원격 MCP 서버 | `remote_mcp` | 세션 microVM에서 연결, 헤더·토큰 볼트 API 키·SigV4 |
| AgentCore Gateway | `agentcore_gateway` | Gateway 인증과 Policy 적용 |
| 연결(Connections, 프리뷰) | 문서상 콘솔에서 연결 | 관리자가 등록한 커넥터와 공유 자격 증명 |
| Browser | `agentcore_browser` | 관리형 브라우저 세션 |
| Code Interpreter | `agentcore_code_interpreter` | 격리된 코드 실행 샌드박스 |
| 인라인 함수 | `inline_function` | 클라이언트 코드 |

연결(connection)은 관리자가 AWS가 관리하는 커넥터 목록에서 외부 MCP 서비스를 고르고 그 서비스의 자격 증명을 한 번 넣어 두면, 개발자가 자격 증명이나 인프라를 다루지 않고 Harness에 붙이는 도구입니다([연결](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/connections.html)). 표에 없는 웹 검색은 Web Search 커넥터를 단 Gateway를 `agentcore_gateway` 도구로 붙여서 씁니다.

`allowedTools`를 비우거나 `["*"]`로 두면 설정한 도구 전부와 현재 권장 내장 도구 집합이 열립니다. 이 집합에는 셸(`shell`)과 파일을 만들고 고치는 `write`, `edit`이 들어 있고, 앞으로 도구가 늘 수도 있습니다. 내장 도구 정의만으로 모델 요청마다 입력 토큰이 약 3,000개 늘어납니다. `retrieve_context`는 약 1,500토큰이 넘는 도구 결과를 컨텍스트 밖으로 옮기고 미리 보기만 남깁니다. `subagent`는 하위 에이전트에게 작업을 떼어 줍니다. 최소 권한으로 두려면 위 예제처럼 `read`, `@refunds`, `@approve_refund` 같은 선택자를 하나씩 적습니다. 일반 이름은 내장 도구에만 맞고, 직접 설정한 도구는 `@이름`으로 골라야 합니다.

`allowedTools`는 `InvokeHarness` 안에서 모델이 고르는 도구만 제한합니다. 세션 microVM에서 셸 명령을 바로 실행하는 `InvokeAgentRuntimeCommand`는 별도 API라서 막지 못하며, 막으려면 IAM에서 `bedrock-agentcore:InvokeAgentRuntimeCommand`를 주지 않아야 합니다.

인라인 함수는 사람 승인 같은 단계에 씁니다. 모델이 인라인 함수를 고르면 Harness는 그 호출을 세션에 저장하고 스트림을 `stopReason: tool_use`로 끝냅니다. 클라이언트는 스트림에서 `toolUseId`와 입력을 모은 뒤 직접 처리하고, 같은 세션 ID로 `toolResult` 블록을 담아 다시 부릅니다. 반대로 마지막 메시지에 `toolUse` 블록을 넣은 요청은 서버에서 거부합니다. 호출자가 도구 이름을 지정해 모델 판단 없이 실행시키는 길을 막아 둔 것입니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)).

### 메모리, 스킬, 파일 시스템

`memory`를 비우면 Harness가 관리형 Memory를 만들어 붙입니다. 전략은 SEMANTIC과 SUMMARIZATION, 이벤트 만료 30일, AWS 소유 키 암호화, `actorId` 기준 네임스페이스입니다([Harness GA 블로그](https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-agentcore-harness-is-now-generally-available-go-from-idea-to-production-grade-agent-in-minutes/)). 상태가 필요 없으면 `memory: { disabled: {} }`로 끄고, 기존 Memory를 쓰려면 `agentCoreMemoryConfiguration`에 ARN을 넣습니다. 관리형 Memory에서는 추출 모델을 고를 수 없고 Harness의 모델과도 무관합니다. `DeleteHarness`는 기본으로 관리형 Memory까지 지웁니다([Harness 메모리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html)).

스킬(skills)은 마크다운과 스크립트 묶음으로, `awsSkills`, Git, S3, 세션 파일 시스템의 경로(path, 컨테이너 이미지에 넣었거나 세션 시작 때 설치한 스킬로, 구조 그림의 "Container-baked") 네 곳에서 가져옵니다([스킬](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-skills.html)). Harness는 스킬 메타데이터만 먼저 싣고 필요할 때 본문을 컨텍스트에 넣습니다. 기본 환경은 Python과 bash이고, 의존성이 더 필요하면 ECR 컨테이너 이미지를 `environmentArtifact`로 지정합니다. 파일은 관리형 세션 스토리지, EFS 액세스 포인트, S3 Files 액세스 포인트에 둘 수 있으며 뒤의 두 가지는 VPC 모드가 필요합니다.

### 한도, 훅, 버전

| 설정 | 기본값 | 설명·범위 |
|---|---|---|
| `maxIterations` | 75 | 호출당 추론·행동 반복 수 |
| `timeoutSeconds` | 3600 | 호출당 경과 시간 |
| `maxTokens` | 없음 | 호출당 출력 토큰 예산(모든 모델 호출 합계) |
| `idleRuntimeSessionTimeout` | 900 | 60–28800초 |
| `maxLifetime` | 28800 | 60–28800초 |

한도는 Harness에 기본값으로 걸어 둡니다. 이 가운데 `maxIterations`, `timeoutSeconds`, `maxTokens`는 `invoke_harness`에서 호출마다 덮어쓸 수 있지만, `idleRuntimeSessionTimeout`과 `maxLifetime`은 Harness 설정으로만 바꿉니다([Harness 운영](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-operations.html)).

라이프사이클 훅(2026년 9월)은 루프의 네 지점에서 Lambda, SNS, EventBridge로 이벤트를 보냅니다. 루프를 바꿀 수 있는 대상은 동기 호출되어 `allow` 또는 `deny`를 돌려주는 Lambda뿐입니다. 훅은 Harness당 20개까지이고 `InvokeHarness`에서 덮어쓸 수 없습니다([라이프사이클 훅](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-lifecycle-hooks.html)).

| 이벤트 | Lambda가 `deny`하면 |
|---|---|
| `before_invocation` | 에이전트 시작 전에 멈추고 `hook_stopped` |
| `before_tool_call` | 그 도구 호출만 건너뛰고 루프 계속 |
| `after_tool_call` | 결과는 남기고 멈춘 뒤 `hook_stopped` |
| `after_invocation` | 결정만 스트림에 보고, 이미 나간 출력은 되돌리지 못함 |

Harness도 Runtime처럼 불변 버전과 엔드포인트를 둡니다. 플랫폼 V2에서는 빌드마다 환경을 준비하고 스냅숏을 뜨므로 `CreateHarness`와 `UpdateHarness`가 `READY`에 닿기까지 약 4분 걸리고, 엔드포인트를 새로 만들거나 다른 버전으로 옮길 때도 엔드포인트마다 빌드가 따로 돕니다([버전 관리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-versioning.html)). 세션 안에서는 대화형 셸을 열 수 있으며 한 세션에 동시에 10개까지 쓸 수 있고, 다시 연결하면 버퍼된 출력을 256 KB까지 다시 받습니다([대화형 셸](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-command-shell.html)).

### 보안 경계

`InvokeHarness`를 부르려면 Harness ARN에 대해 `bedrock-agentcore:InvokeHarness`와 `bedrock-agentcore:InvokeAgentRuntime` 권한이 둘 다 있어야 합니다. 인증을 통과한 호출자는 세션 전체와 설정된 도구를 모두 쓸 수 있습니다. Harness는 요청 구조만 검증하고 프롬프트의 의미는 보지 않습니다([Harness 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-security.html)). 문서는 호출자 입력 가운데 세 필드를 팀이 걸러야 한다고 꼽습니다.

- **`model.additionalParams`**: 제공자에게 그대로 전달됩니다. LiteLLM의 `aws_bedrock_runtime_endpoint`로 서명된 요청을 임의 엔드포인트로 보내거나, OpenAI의 `extra_headers`로 `Authorization` 헤더를 덮어쓰거나, `aws_role_name`으로 다른 역할을 맡으려 시도할 수 있습니다. `modelId`와 `apiBase`로 모델과 리전을 바꿀 수도 있습니다.
- **`skills`**: 호출마다 덮어쓸 수 있어서, 호출자가 임의의 S3나 Git 경로를 가리키면 그 안의 지침과 스크립트가 신뢰된 입력으로 들어갑니다.
- **`tools`**: 원격 MCP 연결은 세션 microVM에서 출발하므로, 호출자가 넣은 URL이 런타임에서 닿는 사설 엔드포인트일 수도 있습니다.

또 SigV4로 부르면 사용자별 신원이 하위 도구 호출로 전달되지 않습니다. 토큰 볼트의 사용자별 OAuth 토큰과 OBO(on-behalf-of, 사용자 토큰을 하위 서비스용 토큰으로 바꾸는) 토큰 교환은 JWT로 인증할 때만 쓸 수 있습니다.

### 코드로 내보내기

`agentcore export harness`는 Harness 설정을 Strands 기반 Python 코드로 바꿔 `CodeZip` 빌드의 일반 Runtime 에이전트로 만듭니다([코드로 내보내기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html)). 모델 설정, 원격 MCP·인라인 함수·`shell`·`file_operations` 도구, 한도, 문맥 관리, S3·Git 스킬, 파일 시스템 마운트, 인증 설정은 따라옵니다. Gateway, Browser, Code Interpreter 도구와 AWS 스킬, 관리형 Memory나 ARN으로 붙인 Memory는 빠지고 `EXPORT_NOTES.md`에 수작업 목록으로 남습니다. 경로(path) 스킬을 쓰는 Harness는 내보내기를 거부합니다. GA 블로그는 Claude Agent SDK를 "coming soon"인 다음 대상으로 적었지만 지금 문서의 지원 대상은 Strands 하나입니다.

### Harness와 직접 짠 루프 중 고르는 기준

문서의 기능 비교표에서 Harness가 지원하지 않는 항목은 세 가지입니다([Harness와 Runtime 비교](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html)).

| 항목 | Harness | Runtime에 올린 직접 짠 루프 |
|---|---|---|
| 에이전트 프레임워크 선택 | 불가(Strands 고정) | 자유 |
| 양방향 스트리밍 | 불가 | 직접 구현 |
| 그래프·워크플로 형태 | 불가 | 직접 구현 |
| 인라인·클라이언트 도구 | 설정(`inline_function`)과 클라이언트 처리 | 직접 구현 |
| 라이프사이클 훅 | 설정과 코드 혼합 | 직접 구현 |
| 나머지(모델 전환, 메모리, Gateway, 한도, 아웃바운드 토큰 볼트, 스트리밍 응답) | 설정만 | 직접 구현 |

이 표를 기준으로 하면, 모델 하나가 도구를 골라 쓰는 단일 에이전트는 Harness로 시작하는 편이 손이 덜 갑니다. 여러 노드를 정해진 순서로 잇는 워크플로, 음성처럼 양방향 스트리밍이 필요한 경우, 이미 다른 프레임워크로 짠 에이전트는 Runtime에 올립니다. Harness로 시작했다가 루프를 고쳐야 할 때는 내보내기로 옮길 수 있지만, Gateway, Browser, Code Interpreter 연결과 관리형 Memory는 손으로 다시 이어야 합니다.

## 4. Identity: 사용자와 에이전트를 묶은 토큰으로 꺼내는 외부 자격 증명

Identity는 들어오는 호출에서 확인한 사용자와 에이전트의 워크로드 신원을 토큰 하나로 묶고, 그 토큰으로 토큰 볼트에서 외부 서비스용 OAuth 토큰과 API 키를 꺼내 줍니다. 같은 계정 안에서 어느 에이전트가 어느 자격 증명 제공자를 쓸 수 있는지는 IAM 정책이 정합니다([Identity 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity.html), [제공자 접근 범위](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html)).

### 용어

- **인바운드 인증**(inbound auth): 누가 에이전트를 부를 수 있는지 정합니다. Runtime, Harness, Gateway가 각자 IAM(SigV4)이나 JWT로 호출자를 검증합니다.
- **아웃바운드 인증**(outbound auth): 에이전트가 Google Drive, Slack, 사내 API 같은 외부 자원을 부를 때 쓸 자격 증명을 다룹니다.
- **워크로드 신원**(workload identity): 에이전트 하나를 나타내는 신원입니다. Runtime과 Gateway는 자원을 만들 때 워크로드 신원도 자동으로 만들며, 이름은 런타임 ID나 게이트웨이 ID를 따릅니다([세션 바인딩](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html)). 워크로드 신원은 계정·리전마다 있는 에이전트 신원 디렉터리(agent identity directory)에 모입니다.
- **워크로드 액세스 토큰**(workload access token, WAT): 워크로드 신원과 사용자 신원을 함께 담은, AWS가 서명한 불투명 토큰입니다. AgentCore의 1차 서비스(자격 증명 제공자 등)를 부를 때만 쓰고 외부 서비스에는 쓸 수 없습니다([워크로드 액세스 토큰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).
- **자격 증명 제공자**(credential provider)와 **토큰 볼트**(token vault): 제공자는 외부 IdP나 자원 서버와의 OAuth 흐름, API 키 보관을 맡고, 볼트는 받아 온 토큰을 저장합니다. 볼트에 든 자격 증명은 그것을 받아 온 에이전트와 사용자 조합으로만 꺼낼 수 있습니다([용어](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-terminology.html)).

### 인바운드: Runtime이 사용자를 확인하는 두 방식

Runtime의 기본 인증은 IAM SigV4입니다. JWT를 쓰려면 런타임의 `customJWTAuthorizer`에 IdP의 discovery URL, 허용 audience, 허용 client를 적습니다. client ID와 audience를 모두 적으면 둘 다 검사합니다([인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)). JWT로 설정한 런타임은 AWS SDK로 부를 수 없어 HTTPS로 직접 호출하고, `Authorization` 헤더가 없으면 401과 함께 보호 자원 메타데이터 위치를 담은 `WWW-Authenticate` 헤더가 돌아옵니다. SigV4 런타임은 같은 경우 403을 돌려줍니다([HTTP 계약](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html)).

HTTPS 호출의 모양은 문서 예제에 있습니다. 엔드포인트 경로에는 URL 인코딩한 런타임 ARN과 엔드포인트 이름(`qualifier`)이 들어가고, 헤더에는 IdP가 준 사용자 액세스 토큰과 세션 ID를 넣습니다([인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)의 Python 예제).

```python
import json, os, urllib.parse, uuid
import requests

REGION_NAME = "us-east-1"
invoke_agent_arn = "YOUR_AGENT_ARN_HERE"
escaped_agent_arn = urllib.parse.quote(invoke_agent_arn, safe="")
url = (f"https://bedrock-agentcore.{REGION_NAME}.amazonaws.com"
       f"/runtimes/{escaped_agent_arn}/invocations?qualifier=DEFAULT")
headers = {
    "Authorization": f"Bearer {os.environ.get('TOKEN')}",   # IdP가 발급한 사용자 액세스 토큰
    "Content-Type": "application/json",
    "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": str(uuid.uuid4()),
}
invoke_response = requests.post(url, headers=headers,
                                data=json.dumps({"prompt": "Hello what is 1+1?"}), stream=True)
```

같은 세션을 이어 가려면 첫 호출에 쓴 세션 ID를 백엔드가 사용자별로 저장해 두었다가 다시 보냅니다. Gateway를 앞에 둔 구성이라면 URL만 Gateway 타깃 주소(`https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/<target-name>/invocations`)로 바뀝니다.

SigV4로 부르면서도 사용자를 구분해야 할 때는 `X-Amzn-Bedrock-AgentCore-Runtime-User-Id` 헤더에 사용자 식별자를 넣습니다. 이 헤더를 쓰려면 `bedrock-agentcore:InvokeAgentRuntime`에 더해 `bedrock-agentcore:InvokeAgentRuntimeForUser` 권한이 있어야 합니다. 내부적으로는 `GetWorkloadAccessTokenForUserId` 경로를 타는데, 이 경로는 값을 검증하지 않습니다([인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)).

| 인바운드 방식 | 워크로드 액세스 토큰 발급 API | 사용자 신원의 근거 |
|---|---|---|
| JWT bearer | `GetWorkloadAccessTokenForJWT` | IdP 서명과 만료를 검증한 토큰의 `iss`, `sub` |
| SigV4 + 사용자 ID 헤더 | `GetWorkloadAccessTokenForUserId` | 호출자가 넣은 문자열(검증 없음) |
| SigV4만 | 없음 | 없음 |

### 워크로드 액세스 토큰이 에이전트 코드에 닿기까지

JWT로 들어온 요청에서 Runtime은 다음 순서로 일합니다([워크로드 액세스 토큰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html)).

1. 인바운드 OAuth 토큰의 발급자와 서명을 검증합니다.
2. 토큰에서 `iss`와 `sub`를 꺼내 사용자 신원으로 씁니다.
3. 에이전트의 워크로드 신원을 찾습니다.
4. 두 신원으로 `GetWorkloadAccessTokenForJWT`를 호출합니다.
5. 받은 토큰을 요청 헤더에 넣어 에이전트 코드에 넘깁니다.

<a href="/assets/images/agentcore-identity-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 사용자 JWT에서 아웃바운드 OAuth 토큰까지">
  <img src="/assets/images/agentcore-identity-flow.png" alt="사용자 JWT에서 아웃바운드 OAuth 토큰까지의 흐름. Runtime이 JWT의 발급자와 서명을 검증하고 iss와 sub를 사용자로 삼아 GetWorkloadAccessTokenForJWT로 워크로드 액세스 토큰을 받아 요청 헤더로 에이전트 코드에 넘긴다. 에이전트의 SDK 데코레이터는 그 토큰과 제공자 이름, 범위로 GetResourceOauth2Token을 부르고, IAM이 워크로드 신원과 제공자 ARN 조합을 검사한 뒤 토큰 볼트가 이 에이전트와 사용자 조합의 토큰을 찾는다. 있으면 accessToken이 바로 오고, 없으면 authorizationUrl과 sessionUri가 온다. SDK는 on_auth_url로 URL을 넘긴 직후부터 5초 간격으로 폴링하고(최대 600초), 사용자가 동의하고 앱 콜백이 CompleteResourceTokenAuth를 부른 뒤의 폴링에서 토큰을 받는다. 빨간 상자는 IAM 권한 검사로, 거부되면 토큰이 나오지 않는다.">
</a>

Runtime이나 Gateway가 관리하는 워크로드 신원으로는 토큰을 직접 발급받을 수 없습니다. 시도하면 "WorkloadIdentity is linked to a service and cannot retrieve an access token by the caller" 오류가 납니다. 그래서 에이전트 코드는 실행 역할 권한만으로 다른 사용자의 워크로드 액세스 토큰을 발급받을 수 없습니다.

SDK 쪽에서는 요청을 받을 때 `WorkloadAccessToken` 또는 `X-Amz-Bedrock-AgentCore-Identity-WAT` 헤더를 읽어 요청 컨텍스트에 넣습니다([app.py#L687-L710](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L687-L710)). 헤더가 없을 때의 동작은 실행 환경에 따라 다릅니다([auth.py#L350-L402](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L350-L402)).

- `DOCKER_CONTAINER=1`인 컨테이너 안에서는 SigV4로 부를 때 사용자 ID 헤더를 넣으라는 오류를 냅니다.
- 그 밖의 로컬 환경에서는 워크로드 신원을 하나 만들고 무작위 8자 사용자 ID를 생성해 `.agentcore.json`에 저장한 뒤 `GetWorkloadAccessTokenForUserId`로 토큰을 받습니다.

### 아웃바운드: 세 가지 흐름과 SDK 데코레이터

에이전트 코드는 SDK 데코레이터로 자격 증명을 받습니다. `@requires_access_token`의 `auth_flow`는 세 값 중 하나입니다([auth.py#L22-L35](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L22-L35)).

| `auth_flow` | OAuth 흐름 | 쓰는 경우 |
|---|---|---|
| `M2M` | 클라이언트 자격 증명 그랜트(2LO) | 사용자 없이 서비스 계정으로 호출 |
| `USER_FEDERATION` | 인가 코드 그랜트(3LO) | 사용자의 동의를 받아 그 사용자의 자원 호출 |
| `ON_BEHALF_OF_TOKEN_EXCHANGE` | OBO 토큰 교환 | 들어온 사용자 토큰을 하위 자원용 토큰으로 교환 |

API 키는 `@requires_api_key`(내부 호출 `GetResourceApiKey`)로 받고, AWS STS가 서명한 JWT가 필요하면 `@requires_iam_access_token`을 씁니다. 후자는 `GetWebIdentityToken`을 부르며 수명은 60–3600초, 기본 300초입니다([auth.py#L110-L135](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/identity/auth.py#L110-L135)). 아래 3LO 데코레이터는 [OAuth 토큰 받기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-authentication.html)의 예에 콜백 URL을 채운 것입니다.

```python
from bedrock_agentcore.identity.auth import requires_access_token

# stream_to_caller: 인가 URL을 호출자 화면으로 흘려보내는 앱의 함수(예제 밖에서 정의)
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

데코레이터 안에서 SDK는 `GetResourceOauth2Token`을 부릅니다. 요청에는 제공자 이름, 범위, 흐름, 그리고 헤더로 받은 워크로드 액세스 토큰이 `workloadIdentityToken`으로 들어갑니다([identity.py#L240-L291](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/services/identity.py#L240-L291)).

- 볼트에 이 에이전트와 사용자 조합의 유효한 토큰이 있으면 응답에 바로 `accessToken`이 옵니다.
- 없으면 `authorizationUrl`과 `sessionUri`가 옵니다. SDK는 `on_auth_url` 콜백으로 URL을 넘기고, 같은 요청에 `sessionUri`를 붙여 5초마다 다시 호출합니다. 600초 안에 토큰이 안 생기면 타임아웃 오류를 냅니다([identity.py#L29-L31](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/services/identity.py#L29-L31)).

### 3LO 세션 바인딩: 동의한 사람이 요청한 사람인지 확인하기

3LO에서는 인가 URL이 사용자에게 전달됩니다. 사용자가 이 URL을 실수로 다른 사람에게 보내면, 받은 사람이 동의하는 순간 원래 사용자의 에이전트가 받은 사람의 자원에 접근하게 됩니다. AgentCore Identity는 이를 막기 위해 동의 뒤 브라우저를 앱의 콜백 URL로 돌려보내고, 앱이 사용자를 확인한 뒤에야 토큰을 저장합니다([세션 바인딩](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/oauth2-authorization-url-session-binding.html)).

설정은 네 단계입니다.

1. 앱에 브라우저 리디렉트를 받을 HTTPS 콜백 URL(예: `https://myagentapp.com/callback`)을 만듭니다.
2. 워크로드 신원의 `allowedResourceOauth2ReturnUrls`에 이 URL을 넣습니다.
3. `CreateOauth2CredentialProvider`로 제공자를 만들고, 응답에 담긴 제공자별 콜백 URL을 Google이나 GitHub 같은 자원 제공자의 OAuth 앱에 등록합니다. 받은 client ID와 secret은 `UpdateOauth2CredentialProvider`로 넣습니다.
4. 콜백 핸들러에서 현재 로그인한 사용자가 인가를 시작한 사용자와 같은지 확인한 뒤 `CompleteResourceTokenAuth`를 부릅니다. 이때 처음 워크로드 액세스 토큰을 만들 때 쓴 인바운드 토큰이나 사용자 ID, 그리고 인가 URL의 세션 URI를 함께 넘깁니다. 사용자가 다르면 아무것도 하지 않습니다.

`agentcore dev`는 이 콜백을 대신 띄우지 않으므로 로컬 테스트에서도 앱이 콜백을 구현해야 합니다. 콜백을 직접 운영하기 어렵다면 2026년 9월에 나온 Consent Portal이 있습니다. AWS가 호스팅하는 동의 화면인데, JWT 인바운드 인증을 쓰는 Gateway에 붙고 IdP가 `openid` 범위를 허용해야 합니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)).

### 리프레시 토큰과 토큰 유효성

사용자가 동의할 때 제공자가 리프레시 토큰을 주면 볼트가 함께 저장합니다. 액세스 토큰이 만료돼도 유효한 리프레시 토큰이 있으면 동의 화면 없이 새 액세스 토큰을 돌려줍니다. 문서는 리프레시 토큰의 기본 수명을 약 30일, 액세스 토큰을 흔히 1–2시간으로 적지만 이는 제공자마다 다릅니다([OAuth 토큰 받기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-authentication.html)). 리프레시 토큰을 받으려면 제공자 쪽 설정이 필요합니다. Google은 `customParameters`에 `access_type=offline`, Microsoft와 Atlassian은 범위에 `offline_access`, Salesforce는 `refresh_token` 범위를 넣습니다.

볼트가 돌려준 액세스 토큰이 유효하다는 보장은 없습니다. 사용자가 제공자 쪽에서 권한을 철회해도 AgentCore는 알 수 없기 때문입니다. 외부 API가 토큰을 거부하면 `forceAuthentication: true`로 다시 부르면 됩니다. 저장된 리프레시 토큰이 지워지고 전체 동의 흐름이 다시 돕니다.

### OBO 토큰 교환

OBO 토큰 교환(2026년 4월)은 들어온 사용자 토큰을 하위 자원 서버용 토큰으로 바꿉니다. 사용자는 다시 동의하지 않아도 됩니다([OBO 토큰 교환](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/on-behalf-of-token-exchange.html)). OAuth2 자격 증명 제공자에 `onBehalfOfTokenExchangeConfig`를 두고 두 표준 중 하나를 고릅니다.

| `grantType` | 표준 | 요청에 넣는 값 |
|---|---|---|
| `TOKEN_EXCHANGE` | RFC 8693 | 인바운드 JWT를 `subject_token`으로, 행위자 토큰(`M2M`, `AWS_IAM_ID_TOKEN_JWT`, `NONE`) 선택 |
| `JWT_AUTHORIZATION_GRANT` | RFC 7523 §2.1 | 인바운드 JWT를 `assertion`으로 |

Microsoft 제공자(`MicrosoftOauth2`)는 `JWT_AUTHORIZATION_GRANT`로 미리 설정돼 있고 `requested_token_use=on_behalf_of`를 자동으로 붙입니다. 문서의 CLI 예에서는 워크로드 액세스 토큰을 먼저 받고, 그 토큰으로 OBO 흐름의 토큰을 요청합니다.

```bash
aws bedrock-agentcore get-workload-access-token-for-jwt \
  --workload-name sample-workload --user-token "inbound-jwt-token"
aws bedrock-agentcore get-resource-oauth2-token \
  --resource-credential-provider-name sample-obo-provider \
  --oauth2-flow ON_BEHALF_OF_TOKEN_EXCHANGE --scopes "sample-scope" \
  --workload-identity-token "workload-access-token"
```

워크로드 액세스 토큰이 인바운드 토큰을 주체로 담고 있어서, Identity가 그 토큰과 제공자에 저장된 client 자격 증명으로 IdP에 교환을 요청합니다. 그래서 OBO는 JWT 인바운드에서만 성립합니다. Harness를 SigV4로 부르면 사용자별 신원이 하위 도구로 전달되지 않아 OBO를 쓸 수 없다고 Harness 보안 문서도 적고 있습니다.

토큰이 특정 자원 서버에만 쓰이게 하는 RFC 8707 자원 지시자(resource indicator)는 Cognito의 ResourceServer와 함께 쓰며, 현재 구현은 토큰 요청 하나에 자원 서버 하나만 지정할 수 있습니다([OAuth 토큰 받기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-authentication.html)).

### 플랫폼이 보장하는 것과 IAM으로 막아야 하는 것

토큰 볼트는 자격 증명을 받아 온 에이전트와 사용자 조합에 묶어 둡니다. 사용자 A의 Google 토큰을 사용자 B의 요청으로 꺼낼 수는 없습니다. 하지만 같은 계정 안의 워크로드 신원과 자격 증명 제공자 사이에는 서비스가 따로 묶음을 강제하지 않습니다([제공자 접근 범위](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/scope-credential-provider-access.html)). 에이전트의 IAM 역할이 `GetResourceOauth2Token`을 `*`에 허용하면, 그 에이전트는 계정의 어느 제공자든 부를 수 있습니다. 문서가 권하는 방식은 `Resource`에 워크로드 신원과 제공자 ARN을 적는 것입니다.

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

호출이 허용돼도 자격 증명이 저절로 생기지는 않습니다. 3LO 제공자라면 그 사용자가 먼저 동의를 마쳐야 꺼낼 토큰이 생깁니다.

사용자 ID 경로(`GetWorkloadAccessTokenForUserId`와 사용자 ID 헤더)는 값을 검증하지 않으므로 문서가 여러 통제를 권합니다([워크로드 액세스 토큰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/get-workload-access-token.html), [인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)).

- JWT를 쓸 수 있으면 JWT 경로를 씁니다.
- 사용자 ID는 클라이언트가 보낸 값이 아니라 인증된 주체의 컨텍스트에서 만듭니다.
- `GetWorkloadAccessTokenForUserId`와 `InvokeAgentRuntimeForUser` 권한은 신뢰하는 주체에게 특정 자원 범위로만 주고, 필요 없는 곳에서는 명시적으로 거부합니다.
- IdP가 여럿이면 `cognito+user123`, `auth0+user123`처럼 제공자 접두사로 사용자 ID를 나눕니다.
- IAM 주체와 넘긴 사용자 ID의 관계를 기록합니다. 문서는 CloudTrail로 `GetWorkloadAccessTokenForUserId`와 사용자 ID를 담은 `InvokeAgentRuntime` 호출을 감시하라고 하지만 Observability 개요는 CloudTrail 기록 범위를 Gateway와 Agent Registry로만 적으므로(2026-12-16 확인), 이벤트가 남는지 먼저 보고 남지 않으면 애플리케이션 로그에 직접 남깁니다.

볼트는 기본으로 AWS 소유 키로 암호화합니다. 고객 관리형 키를 쓰려면 단일 리전 대칭 KMS 키여야 하고 별칭이 아니라 키 ARN으로 지정합니다([데이터 암호화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-data-encryption.html)). 2026년에는 제공자 설정에 기존 Secrets Manager 비밀의 ARN을 바로 쓰는 기능(6월)과 KMS에 둔 키로 서명하는 Private Key JWT 클라이언트 인증(7월)이 추가됐습니다. 후자는 개인 키가 KMS를 떠나지 않고 서명마다 CloudTrail에 기록됩니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)).

### IAM의 에이전트·워크로드 신원(프리뷰)과의 차이

2026년 12월 프리뷰로 나온 IAM의 에이전트·워크로드 신원(agent and workload identity)은 이름이 비슷하지만 다른 기능입니다([에이전트·워크로드 신원](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-agent-workload-identity.html)). 기본 상태에서는 실행 역할이 같은 에이전트끼리 AWS 서비스에 똑같이 보입니다. `CreateAgentRuntime`에 `workloadIdentityTemplateArn`을 지정하면 에이전트의 AWS 호출이 그 에이전트의 신원을 달고 나가서, 자원 정책이 `aws:OriginIdentity/Subject` 같은 조건으로 에이전트 하나만 허용하거나 거부할 수 있습니다. CloudTrail은 역할 세션을 시작하는 `AssumeRole` 이벤트의 `userIdentity.onBehalfOf`에 이 신원을 기록하므로, 그 세션의 호출을 에이전트까지 추적할 수 있습니다.

| 구분 | AgentCore Identity | IAM의 에이전트·워크로드 신원 |
|---|---|---|
| 목적 | AWS 밖 서비스용 OAuth 토큰과 API 키 | AWS 서비스 호출에서 에이전트 식별 |
| 만드는 주체 | 템플릿 없는 런타임에 Runtime이 자동 생성 | 런타임에 지정한 템플릿으로 IAM이 생성 |
| 쓰이는 곳 | 워크로드 액세스 토큰, 자격 증명 제공자 | IAM 정책 조건, CloudTrail |

동작 원리는 SDK 코드에 보입니다. Runtime은 요청마다 암호화된 워크로드 신원 컨텍스트를 `X-Amzn-Bedrock-AgentCore-Runtime-Encrypted-Workload-Identity-Context` 헤더로 넘깁니다. SDK는 실행 역할로 서명해 `GetIAMWorkloadIdentityCredentials`를 부르고, 에이전트 신원이 붙은 실행 역할 자격 증명으로 바꿔 받습니다. 그 자격 증명 제공자를 botocore 기본 체인에서 인스턴스 메타데이터 제공자 바로 앞에 끼워 넣습니다([workload_identity_credentials.py#L1-L16](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/workload_identity_credentials.py#L1-L16)). 그래서 boto3 클라이언트를 만들기 전에 `bedrock_agentcore`를 먼저 import해야 하고, 그 전에 만든 클라이언트는 평범한 실행 역할 자격 증명을 계속 씁니다([app.py#L252-L255](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/app.py#L252-L255)). 이 기능은 플랫폼 V2나 Instances에서만 쓸 수 있고, 템플릿을 쓴 런타임에는 AgentCore Identity 워크로드 신원이 따로 만들어지지 않지만 워크로드 액세스 토큰과 자격 증명 제공자는 그대로 쓸 수 있습니다.

### 할당량

계정·리전마다 워크로드 신원은 11,000개, OAuth2 자격 증명 제공자와 API 키 제공자는 각각 50개까지 만들 수 있습니다. `GetResourceOauth2Token`과 세 가지 `GetWorkloadAccessToken*` API는 계정당 초당 200건, `CompleteResourceTokenAuth`는 초당 100건입니다. 모두 조정할 수 있습니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)). 요금은 외부 자원용 토큰과 API 키 요청에만 붙고, Runtime이나 Gateway를 거친 요청은 무료, 그 밖은 1,000건당 0.010달러입니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 제공자 50개는 여러 팀의 에이전트가 각자 외부 서비스를 붙이는 공용 계정이라면 일찍 닿을 수 있으니 증설 요청을 미리 해 두는 편이 낫습니다.

## 5. Gateway와 Policy: 도구 호출을 한 관문으로 모으고 그 자리에서 판정하는 구조

Gateway는 Lambda, REST API, MCP 서버 같은 백엔드를 MCP 서버 하나로 묶어 에이전트에게 내보냅니다. Policy는 그 Gateway를 지나는 도구 호출마다 Cedar 정책을 평가해 허용하거나 거부합니다. 둘 다 서울 리전에서 쓸 수 있습니다([리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)). Policy는 2026년 3월에 GA가 됐습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). 아래 그림은 도구 호출 하나가 Gateway 안에서 거치는 순서입니다.

<a href="/assets/images/agentcore-gateway-flow.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: Gateway를 지나는 도구 호출의 순서">
  <img src="/assets/images/agentcore-gateway-flow.png" alt="Gateway를 지나는 도구 호출 순서. 에이전트의 요청은 인바운드 인증(CUSTOM_JWT, AWS_IAM, AUTHENTICATE_ONLY, NONE), 선택 사항인 REQUEST 인터셉터, 도구 호출만 기본 거부와 forbid 우선으로 평가하는 정책 엔진, 프로토콜 변환과 아웃바운드 인증을 거쳐 타깃에 닿는다. 응답은 RESPONSE 인터셉터를 지나 호출자에게 돌아간다. REQUEST 인터셉터가 transformedGatewayResponse를 돌려주면 정책 평가와 타깃 호출을 건너뛰고 RESPONSE 인터셉터로 바로 간다. 타깃은 MCP(Lambda, API Gateway, OpenAPI, Smithy, MCP 서버, 내장 커넥터), HTTP(Runtime 에이전트, A2A, 패스스루), 추론(모델 제공자) 세 범주다.">
</a>

### 타깃 세 범주와 MCP 변환

Gateway의 타깃(target)은 세 범주로 나뉩니다([지원 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-supported-targets.html), [핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-core-concepts.html)).

| 범주 | 타깃 유형 | Gateway의 동작 | 도구 동기화·시맨틱 검색 |
|---|---|---|---|
| MCP | Lambda, API Gateway REST 스테이지, OpenAPI, Smithy, MCP 서버, 통합 템플릿, 내장 커넥터 | 모든 타깃의 도구를 가상 MCP 서버 하나로 합침(aggregation) | 지원 |
| HTTP | AgentCore Runtime 에이전트, A2A 서비스, HTTP 패스스루 | 변환 없이 경로 기반으로 그대로 전달 | 미지원 |
| 추론 | Bedrock, OpenAI, Anthropic 등 모델 제공자 | 요청의 `model` 필드로 목적지 선택 | 해당 없음 |

MCP 타깃에서는 Gateway가 프로토콜을 바꿔 줍니다. OpenAPI 타깃은 MCP 호출을 REST 요청으로 바꾸고, Lambda 타깃은 도구 인수를 Lambda 이벤트로 넘긴 뒤 반환값을 MCP 응답으로 바꿉니다. 에이전트에게 보이는 도구 이름은 `${target_name}___${tool_name}`처럼 타깃 이름과 도구 이름을 밑줄 세 개로 잇습니다([도구 이름 규칙](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-tool-naming.html)). Lambda 함수는 이 이름을 `context.client_context.custom`의 `bedrockAgentCoreToolName`으로 받고, `event`에는 입력 스키마의 속성 값만 들어옵니다([Lambda 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-lambda.html)). 이 설명대로 이름에서 접두사를 떼어 도구를 고르는 핸들러를 글쓴이가 짜 봤습니다.

```python
def lambda_handler(event, context):
    custom = context.client_context.custom
    full_name = custom["bedrockAgentCoreToolName"]      # "RefundTool___get_refunds"
    tool_name = full_name.split("___", 1)[1]            # 접두사 제거
    if tool_name == "get_refunds":
        return {"orderId": event["orderId"], "refunds": []}
    raise ValueError(f"unknown tool: {tool_name}")
```

기존 Lambda 함수를 그대로 붙이면 이벤트와 컨텍스트 형식이 달라 코드를 고쳐야 한다고 문서가 적고 있습니다. Java처럼 타입이 강한 런타임은 전파된 헤더가 중첩 JSON이면 핸들러 전에 실패하므로 `propagatedHeadersEncoding`을 `JSON_STRING`으로 둡니다.

MCP 서버 타깃은 도구 목록을 얻는 방식이 둘입니다([MCP 서버 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-MCPservers.html)). 기본값인 `DEFAULT`는 타깃을 만들거나 고칠 때 `tools/list`, `prompts/list`, `resources/list`를 불러 카탈로그에 넣고, 이후 서버의 도구가 바뀌면 `SynchronizeGatewayTargets`를 직접 불러야 합니다. `DYNAMIC`은 사용자가 목록을 요청할 때마다 서버로 전달하므로 시맨틱 검색과 아웃바운드 3LO를 쓸 수 없습니다. 2026년 12월부터는 `listingFailureMode`를 `SKIP_FAILED`로 두면 실패한 타깃을 건너뛰고 나머지를 나열합니다. 통합 템플릿(Salesforce, Slack, Jira 등)은 서버를 직접 호스팅해야 하고([통합 템플릿](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-integrations.html)), Web Search와 Managed KB 같은 내장 커넥터는 AWS가 운영합니다.

AgentCore CLI에서는 Gateway, Lambda 타깃, Web Search 커넥터를 차례로 추가하고 한 번에 배포합니다([Gateway 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-create-cli.html), [타깃 추가](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-add-target-cli.html)).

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

`--protocol-type MCP`로 만든 Gateway는 MCP 타깃만 받으므로 Runtime 타깃을 붙이려면 이 옵션 없이 만들어야 합니다.

배포가 끝나면 Gateway는 `CreateGateway` 응답의 `gatewayUrl`(`https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp` 형태)로 MCP 서버처럼 열립니다. 직접 짠 에이전트는 이 URL에 MCP 클라이언트로 붙고, `CUSTOM_JWT` Gateway라면 인증자에 등록한 IdP의 토큰을 `Authorization: Bearer` 헤더에 담습니다. [Gateway를 쓰는 에이전트 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-agent-integration.html)의 Strands 예제가 이 모양입니다.

```python
from strands import Agent
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamablehttp_client

def _create_streamable_http_transport():
    # gateway_url: CreateGateway 응답의 gatewayUrl
    # CUSTOM_JWT: access_token은 @requires_access_token(auth_flow="M2M")으로 받거나 요청의 사용자 JWT
    # AWS_IAM: headers 대신 auth=GatewayAuth(REGION)(CLI 튜토리얼에서 정의하는 httpx.Auth 클래스)로 SigV4 서명
    return streamablehttp_client(gateway_url,
                                 headers={"Authorization": f"Bearer {access_token}"})

mcp_client = MCPClient(_create_streamable_http_transport)
with mcp_client:
    tools = mcp_client.list_tools_sync()          # Gateway가 합친 도구 목록
    agent = Agent(model=bedrock_model, tools=tools)   # bedrock_model: 예제 앞부분의 Bedrock 모델 객체
    agent("What orders do I have?")
```

도구 이름은 Gateway가 붙인 `<타깃 이름>___<도구 이름>` 그대로 모델에 보입니다. 도구 목록은 페이지로 나뉘어 올 수 있으므로 문서 예제처럼 `pagination_token`으로 끝까지 받습니다([도구 목록](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-list.html)). Runtime V2에 올린 에이전트라면 앞에서 본 스냅숏 주의대로 이 목록을 모듈 범위가 아니라 세션 안에서 받습니다.

Runtime에 올린 에이전트가 Gateway용 자격 증명을 어디서 얻는지는 Gateway의 인바운드 유형에 따라 다릅니다. `AWS_IAM` 경로는 문서 튜토리얼에 있고, `CUSTOM_JWT`의 두 경로는 글쓴이가 Identity 문서와 헤더 문서를 이어 정리한 것입니다.

- `AWS_IAM` Gateway: 에이전트가 Runtime의 실행 역할 자격 증명으로 MCP 요청마다 SigV4 서명을 합니다. 실행 역할에는 그 Gateway에 대한 `bedrock-agentcore:InvokeGateway` 권한이 있어야 합니다([인바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-inbound-auth.html)). CLI 튜토리얼은 botocore `SigV4Auth`로 서비스 이름 `bedrock-agentcore`에 서명하는 `httpx.Auth` 클래스(`GatewayAuth`)를 만들어 `streamablehttp_client(GATEWAY_URL, auth=GatewayAuth(REGION))`로 넘깁니다. 배포 때 CLI가 Runtime에 Gateway 호출 권한을 주고, 이름이 `tools`인 Gateway라면 주소를 `AGENTCORE_GATEWAY_TOOLS_URL` 환경 변수로 넣어 줍니다([CLI 튜토리얼](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-cli-get-started.html)).
- `CUSTOM_JWT` Gateway, 에이전트 자신의 토큰: Gateway 인증자의 IdP를 OAuth2 자격 증명 제공자로 등록하고, 앞에서 본 `@requires_access_token`을 `auth_flow="M2M"`으로 걸어 클라이언트 자격 증명 토큰을 받습니다. 이 토큰에는 최종 사용자가 담기지 않으므로, Policy가 principal로 쓰는 `sub`도 사용자가 아니라 이 토큰의 것입니다([OAuth 토큰 받기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/identity-authentication.html), [Policy 핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html)).
- `CUSTOM_JWT` Gateway, 사용자 JWT 전달: Runtime은 요청 헤더 허용 목록(API의 `requestHeaderConfiguration`, CLI의 `--request-header-allowlist`)에 `Authorization`을 넣어야 이 헤더를 코드에 넘기고, `Authorization`을 허용하려면 런타임에 `customJWTAuthorizer`가 있어야 합니다. 그러면 Runtime이 검증한 사용자 토큰이 `context.request_headers`로 들어옵니다([사용자 지정 헤더](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-header-allowlist.html)). 이 토큰을 그대로 보내려면 Gateway 인증자도 같은 발급자와 audience를 받아야 합니다.

### 인바운드와 아웃바운드 인증

인바운드 인증 유형은 `CUSTOM_JWT`, `AWS_IAM`, `AUTHENTICATE_ONLY`, `NONE` 넷입니다([CreateGateway](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateGateway.html)). 뒤의 둘은 문서가 "오프로드된 인증"으로 묶는 유형으로, Gateway가 스스로 인가 결정을 내리지 않고 타깃이나 정책 엔진, 인터셉터에 맡깁니다([인바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-inbound-auth.html)). 그래서 `NONE`이나 `AUTHENTICATE_ONLY`를 쓰면 인가를 맡을 구성요소가 따로 있어야 합니다. Policy 입문서도 `NONE`은 튜토리얼용이고 운영에서는 IAM이나 JWT를 쓰라고 적습니다.

아웃바운드 인증은 타깃 유형에 따라 고를 수 있는 방식이 다릅니다([아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-outbound-auth.html)). 자격 증명은 앞에서 본 Identity의 토큰 볼트(token vault)와 자격 증명 공급자(credential provider)에서 옵니다.

| 타깃 유형 | 쓸 수 있는 아웃바운드 인증 |
|---|---|
| Lambda | Gateway 서비스 역할만 |
| Smithy | 서비스 역할, OAuth 클라이언트 자격 증명 |
| MCP 서버, OpenAPI | 인증 없음, 서비스 역할, OAuth(2LO·3LO·토큰 교환), API 키, JWT-SVID(프리뷰) |
| AgentCore Runtime(HTTP) | 서비스 역할, 호출자 IAM 자격 증명(FAS), OAuth 2LO·토큰 교환, 토큰 패스스루, JWT-SVID |
| 추론 | 서비스 역할, API 키 |

호출자 IAM 자격 증명 방식은 Gateway가 FAS(Federated Access Service)로 호출자 대신 역할을 맡아 호출자의 신원으로 요청에 서명하므로, 타깃이 Gateway 서비스 역할이 아닌 원래 호출자를 기준으로 인가할 수 있습니다. JWT-SVID(JSON Web Token SPIFFE Verifiable Identity Document)는 IAM이 Gateway에 발급한 SPIFFE 형식의 워크로드 신원을 짧은 수명의 JWT로 내미는 방식이라 저장해 둔 자격 증명이 필요 없습니다([Gateway 워크로드 신원](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-setup-workload-identity.html)).

토큰 패스스루는 받은 베어러 토큰을 그대로 넘기므로 JWT나 `NONE` 인바운드에서만 쓸 수 있습니다. 권한 부여도 만드는 경로에 따라 다릅니다. 콘솔과 AgentCore CLI는 자기가 만든 서비스 역할에 타깃의 자격 증명 공급자 권한을 붙여 주지만, API나 SDK로 만들면 역할을 바꾸지 않으므로 권한을 직접 붙여야 합니다.

Runtime을 HTTP 타깃으로 붙였다면 2026년 6월부터 Runtime이 Gateway에서 온 호출만 받게 할 수 있습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). Gateway는 전달하는 요청마다 출처를 찍고 Runtime이 들어올 때 이를 확인합니다. JWT Runtime은 `allowedWorkloadConfiguration`에 그 Gateway의 워크로드만 허용하고, SigV4 Runtime은 Gateway 실행 역할에만 호출을 허용하는 리소스 기반 정책을 붙이며 그 역할의 신뢰 정책에 `aws:SourceArn`과 `aws:SourceAccount` 조건을 겁니다([Runtime 타깃](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-http-runtime.html), [인바운드·아웃바운드 인증](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-oauth.html)).

### 인터셉터, 세션, 도구 검색

인터셉터(interceptor)는 Gateway마다 REQUEST와 RESPONSE를 하나씩 붙일 수 있는 Lambda 함수입니다([인터셉터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors.html)). 요청 헤더는 `passRequestHeaders`를 켜야 전달되고, Gateway가 실패나 시간 초과 때 인터셉터를 다시 부를 수 있으니 같은 입력이 두 번 와도 결과가 같게(멱등하게) 짜라고 문서가 권합니다. REQUEST 인터셉터가 `transformedGatewayResponse`를 돌려주면 Gateway는 정책 엔진 평가와 타깃 호출을 모두 건너뛰고 그 응답을 씁니다. RESPONSE 인터셉터도 붙어 있으면 그 응답을 받아 한 번 더 실행됩니다([인터셉터 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-interceptors-types.html)). HTTP·추론 타깃의 RESPONSE 인터셉터는 2026년 11월부터 `STREAM` 모드로 SSE 이벤트 묶음마다 불러 스트리밍 중에 내용을 가릴 수 있습니다.

MCP 세션의 기본 시간 제한은 1시간이고 15분에서 8시간 사이로 바꿀 수 있습니다([세션](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-sessions.html)). 사용자에게 추가 입력을 받는 elicitation, 오래 걸리는 도구 호출을 위한 MCP Tasks 확장(2026년 10월, 프로토콜 `2026-07-28`)도 Gateway가 중계합니다.

도구가 많으면 시맨틱 검색을 켭니다. Gateway를 만들 때 켜 두면 에이전트가 `x_amz_bedrock_agentcore_search` 도구에 자연어 질의를 보내 맞는 도구를 찾습니다([시맨틱 검색](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-using-mcp-semantic-search.html)). 서울에서도 쓸 수 있습니다. 다만 검색 기반 호출은 분당 25건이고 조정할 수 없습니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)). 일반 `tools/call`·`tools/list`는 Gateway와 계정 단위로 각각 초당 2,000건입니다. 요금은 Gateway 호출 1,000건당 0.005달러, 검색 1,000건당 0.025달러, 색인한 도구 100개당 월 0.02달러입니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)).

2026년 8월에 생긴 사용자 지정 속도 제한은 요청 수, 추론 토큰(TPM), 연결 수를 제한하고, 일시적인 오류가 나면 요청을 통과시키는(fail open) 방식입니다. 관리 API는 `CreateGatewayRateLimit`, `BatchPutGatewayRateLimits` 등입니다([API 목록](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_Operations.html)).

### Policy가 도구 호출을 Cedar 요청으로 바꾸는 과정

Policy는 Gateway를 지나는 트래픽을 가로채 도구에 닿기 전에 평가합니다([Policy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html)). Gateway는 JWT와 MCP 요청에서 Cedar 인가 요청의 네 요소를 만듭니다([인가 흐름](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-authorization-flow.html)).

- principal: JWT의 `sub`로 만든 `AgentCore::OAuthUser`. 나머지 클레임(`role`, `scope` 등)은 이 엔터티의 태그가 됩니다. IAM 인바운드라면 호출자 ARN을 `id`로 가진 `AgentCore::IamEntity`입니다.
- action: 도구 이름. `AgentCore::Action::"RefundTool___process_refund"`
- resource: Gateway ARN
- context: 도구 인수. `context.input.amount` 같은 식으로 조건에 씁니다.

엔진은 기본 거부(default-deny)와 forbid 우선(forbid-wins)으로 판정합니다([핵심 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-core-concepts.html)). 어떤 `permit`도 맞지 않으면 거부되고, `forbid`가 하나라도 맞으면 `permit`이 있어도 거부됩니다. 정책 스키마는 Gateway의 도구 정의에서 자동으로 만들어지므로 없는 도구나 틀린 인수 타입을 쓰면 정책을 만들 때 걸러집니다.

AgentCore CLI 입문서의 순서는 Gateway를 먼저 배포하고 정책을 나중에 넣는 것입니다([Policy 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-getting-started.html)). 특정 action을 쓰는 정책은 resource에 특정 Gateway ARN을 적어야 하고, `resource`를 비워 두면 "a wildcard resource was detected"로 거부되기 때문입니다([action·resource 예시](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/example-policies-action-resource.html)).

```bash
# 입문서는 거부를 바로 시험하려고 enforce로 붙임. 실제 트래픽 앞에서는 log-only로 시작
agentcore add policy-engine --name RefundPolicyEngine \
  --attach-to-gateways PolicyGateway --attach-mode enforce
agentcore deploy                       # 여기서 Gateway ARN이 생김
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

입문서의 시험대로 500달러 환불은 허용되고, 2,000달러 환불은 맞는 `permit`이 없어 거부됩니다. 거부되면 MCP 응답은 `isError: true`와 함께 "No policy applies to the request (denied by default)." 문구를 담아 돌아옵니다([Gateway와 Policy 사용](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/use-gateway-with-policy.html)). action 이름에는 와일드카드를 쓸 수 없으므로 여러 도구는 `action in [...]`로 나열하거나 `action in AgentCore::Action::"<TargetName>"`으로 타깃 전체를 지정합니다. 타깃 단위 정책에는 도구마다 입력이 달라 입력 조건을 걸 수 없습니다.

`tools/list`는 메타 동작으로 평가합니다. 어떤 조건에서든 호출이 허용될 수 있는 도구면 목록에 보이므로, 목록에 있다고 호출이 허용되는 것은 아닙니다. MCP 기능 가운데 평가 대상은 도구뿐이고, prompts와 resources 요청은 평가 모드와 관계없이 항상 허용됩니다. Runtime 타깃은 `ClaimsAgent___POST:/invocations` 같은 action 하나로 평가하므로, 그 에이전트가 안에서 부르는 도구는 이 정책의 범위 밖입니다.

### Dogwood, 시간 조건, 가드레일

문서는 Cedar의 상위 집합인 Dogwood로 쓰라고 권합니다. 모든 Cedar 정책이 그대로 유효한 Dogwood 정책이고, Dogwood는 요청 밖의 정보가 필요한 조건 블록 두 가지를 더합니다. 하나는 같은 세션에서 앞서 일어난 일을 보는 시간 조건(`when temporal`)입니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html)).

```
permit (principal,
  action == AgentCore::Action::"InsuranceAPI___disburse_payment",
  resource == AgentCore::Gateway::"arn:aws:bedrock-agentcore:us-west-2:123456789012:gateway/insurance-gw-a1b2c3d4e5")
when temporal {
  formerly within 1h AgentCore::Action::"InsuranceAPI___approve_claim"::response{
    eventResource: resource, input.claimId: context.input.claimId, output.approved: true }
};
```

같은 청구 건의 승인이 1시간 안에 있었을 때만 지급을 허용하는 정책입니다. 주문 지원 에이전트라면 승인 단계를 Gateway 도구 `RefundTool___approve_refund`로 두고, 같은 `orderId`의 승인 응답이 1시간 안에 있었을 때만 `RefundTool___process_refund`를 허용하는 식입니다(글쓴이가 문서 예의 action 이름과 입력만 바꾼 것). 세션은 클라이언트가 만든 ID를 `x-amzn-bedrock-agentcore-policy-session-id` 헤더로 매 요청에 보내야 생기고, 엔진에 시간 정책이 있는데 헤더가 없으면 요청이 검증 오류로 실패합니다. 시간 정책은 엔진당 20개, 정책당 연산자 3개, 시간 창 24시간까지입니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html)). 이때 `approve_refund` 자체도 permit 정책으로 허용돼 있어야 응답 이벤트로 기록되고(거부되면 오류 이벤트라 조건에 맞지 않습니다), Gateway 역할에는 `bedrock-agentcore:GetWorkloadAccessToken` 권한이 있어야 시간 정책이 동작합니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html)). 시간 정책을 추가하거나 고치면 진행 중인 시간 세션이 무효가 되어 다음 요청이 409 `ConflictException`으로 실패합니다([시간 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-temporal.html), [CreatePolicy](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreatePolicy.html)).

다른 하나는 가드레일 조건(`when guardrails`)입니다. 평가 시점에 가드레일이 범주별 신뢰도 점수를 돌려주면 정책이 그 점수로 허용, 거부, 응답 숨김(`suppressOutput`)을 정합니다. 가드레일 검사는 결과를 받지 못하면 거부 쪽으로 실패합니다(fail closed)([정책 속 가드레일](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-guardrails-in-policies.html)). 서울에서는 Bedrock Guardrails 검사를 쓸 수 없고, 2026년 12월에 추가된 서드파티 제공자(Check Point, Netskope, Prompt Security, Rubrik, Zscaler)는 쓸 수 있습니다.

### 시행 모드와 엔진 구성

모드는 두 층입니다. Gateway에 엔진을 붙일 때 `policyEngineConfiguration.mode`를 `LOG_ONLY`나 `ENFORCE`로 정하고([엔진 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-create-engine.html)), 정책마다 `enforcementMode`를 `ACTIVE`(기본값)나 `LOG_ONLY`로 정합니다. `LOG_ONLY`에서는 판정을 로그로만 남기고 모든 호출을 통과시킵니다. 문서는 이 모드를 바꾸는 데 `bedrock-agentcore:UpdateGateway` 권한 하나면 충분하고, 같은 권한으로 엔진을 아예 떼어 낼 수도 있다고 경고합니다([시행 모드](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-enforcement-modes.html)). 이 권한은 신뢰하는 주체에게만 줘야 합니다.

Gateway는 엔진 ARN 하나만 받고, 엔진 하나는 여러 Gateway에 붙을 수 있습니다. 엔진의 Cedar 스키마는 붙은 모든 Gateway의 도구를 합쳐 400KB까지이므로 도구가 많으면 엔진을 나눕니다. 정책을 만들 때 `validationMode` 기본값 `FAIL_ON_ANY_FINDINGS`는 스키마 검사와 함께 자동 추론으로 항상 허용하거나 항상 거부하는 정책을 찾아 거부합니다([검증 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-validation-overview.html)).

자연어로 정책 초안을 만드는 기능(`agentcore gateway policy generate`)은 문서 표현으로 "plain English" 입력을 받고([Policy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html)), 입력과 출력이 같은 지역(geography) 안의 다른 리전에서 처리될 수 있습니다. 서울에서 보낸 요청은 APAC 안에서 처리됩니다([자연어 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy-natural-language.html)). 인가 요청은 건당 0.000025달러입니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)).

### 문서와 메커니즘에서 나오는 운영 원칙

권고 출처를 적지 않은 항목은 글쓴이가 앞에서 본 동작에서 끌어낸 것입니다.

- 엔진은 Gateway에 `LOG_ONLY` 모드로 붙여 판정 로그를 본 뒤 `ENFORCE`로 바꾸고, 정책을 하나씩 들일 때는 정책의 `enforcementMode`를 `LOG_ONLY`로 만들었다가 `ACTIVE`로 바꿉니다. 문서가 권하는 순서이며, `UpdateGateway` 권한을 좁혀 두지 않으면 같은 경로로 시행이 다시 꺼질 수 있습니다.
- Policy는 Gateway를 지나는 호출만 봅니다. 에이전트가 SDK로 직접 부르는 API나 Runtime을 직접 호출하는 경로는 평가하지 않으므로, 정책으로 통제할 도구는 Gateway 뒤에 두고 Runtime에는 앞에서 본 Gateway 전용 호출 설정을 겁니다.
- REQUEST 인터셉터의 단락 응답은 정책 평가를 건너뜁니다. 인터셉터 코드도 정책과 같은 수준으로 검토하고, Gateway 실행 역할에는 그 Lambda만 호출할 권한을 줍니다(후자는 문서 권고).
- 목록 노출과 호출 허용은 별개입니다. 민감한 도구는 목록에서 감추는 것으로 끝내지 말고 호출 정책의 입력 조건으로 막습니다.

## 6. Memory: 원본 이벤트와 비동기로 추출되는 장기 기억 레코드

Memory는 대화와 행동을 이벤트(event)로 저장하는 단기 기억과, 그 이벤트에서 LLM이 사실·선호·요약을 뽑아 만드는 장기 기억 레코드(memory record)로 나뉩니다. 레코드는 전략(strategy)을 설정했을 때만, 백그라운드에서 비동기로 생깁니다. 문서는 레코드가 생기기까지 걸리는 시간을 보장하지 않습니다. Memory는 서울 리전에서 쓸 수 있습니다([리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).

### 단기 기억: 액터와 세션으로 묶인 불변 이벤트

이벤트는 바꿀 수 없고 타임스탬프가 붙으며, `actorId`(누구의 기억인가)와 `sessionId`(어느 대화인가)로 묶입니다([용어](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-terminology.html)). 페이로드는 세 종류입니다([CreateEvent 사용](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html)).

| 페이로드 | 내용 | 장기 기억 추출 |
|---|---|---|
| conversational | 역할(`USER`, `ASSISTANT`, `TOOL`, `OTHER`)과 텍스트 | 대상 |
| JSON | 행동 이벤트, 활동 로그 등 항목당 100KB까지 | 대상 |
| blob | 이미지, 문서 같은 바이너리 | 제외(단기 기억에만 저장) |

`CreateEvent` 한 번에 메시지 100개, 메시지당 100KB, 이벤트당 10MB까지 담을 수 있습니다. 대화형 페이로드를 담은 `CreateEvent`는 액터·세션 조합마다 초당 5건으로 묶여 있고 조정할 수 없습니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)). 그래서 한 세션에서 토큰 스트림을 이벤트 하나씩 쓰기보다 턴 단위로 모아 씁니다. 이벤트 메타데이터는 고객 관리형 키(CMK)로 암호화되지 않으니 민감한 값을 넣지 않습니다([메모리 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html)).

Python SDK로 이벤트를 쓰고 두 기억을 읽는 코드는 [Memory 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-get-started.html)에 있습니다.

```python
from bedrock_agentcore.memory import MemorySessionManager
from bedrock_agentcore.memory.constants import ConversationalMessage, MessageRole

manager = MemorySessionManager(memory_id="<memory-id>", region_name="us-west-2")
session = manager.create_memory_session(actor_id="User1", session_id="OrderSupportSession1")

session.add_turns(messages=[ConversationalMessage(
    "I just made an order, but it hasn't arrived. The Order number is #35476",
    MessageRole.USER)])
turns = session.get_last_k_turns(k=5)                       # 단기 기억
records = session.search_long_term_memories(                # 장기 기억
    query="can you summarize the support issue", namespace_path="/", top_k=3)
```

이벤트 보존 기간은 도구마다 기본값이 다릅니다. AgentCore CLI의 `agentcore add memory` 마법사는 30일([Memory 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-get-started.html)), Python SDK의 `create_memory`는 90일을 씁니다([client.py#L155-L190](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L155-L190)). 허용 범위는 할당량 표(7–365일), CLI 마법사(3–365일), `CreateMemory` API 참조(본문 7–3,650일, 유효 범위 최솟값 3)가 서로 다르므로(2026-12-16 확인, [CreateMemory](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateMemory.html)), 7–365일로 정하면 어느 기준으로도 문제가 없습니다. 보존 기간은 이벤트를 쓸 때 정해지므로 나중에 바꿔도 이미 저장된 이벤트에는 적용되지 않습니다([메모리 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-create-a-memory-store.html)).

### 장기 기억: 전략이 이벤트를 레코드로 바꾸는 과정

전략이 하나도 없으면 장기 기억 레코드는 만들어지지 않습니다([메모리 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-strategies.html)). 전략은 세 계열입니다.

- 내장(built-in): AgentCore가 모델과 프롬프트를 관리합니다.
- 내장 + 재정의(override): 내장 파이프라인을 쓰되 지시문과 모델을 바꿉니다. `CreateMemory`에 `memoryExecutionRoleArn`을 줘야 하고 모델 호출은 고객 계정에서 일어나며, 출력 스키마는 바꿀 수 없습니다([사용자 지정 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-custom-strategy.html)).
- 자체 관리(self-managed): 메시지 수, 유휴 시간, 토큰 수로 트리거를 정하면 AgentCore가 SNS 토픽에 알리고 S3 버킷에 대화 묶음을 넣습니다. 추출은 고객의 파이프라인이 하고 결과를 레코드 API로 씁니다([자체 관리 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-self-managed-strategies.html)).

내장 전략은 추출(extraction), 통합(consolidation), 성찰(reflection) 단계를 조합합니다([내장 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-strategies.html)). 추출은 단기 기억에서 쓸 만한 정보를 고르고, 통합은 그 정보를 새 레코드로 쓸지 기존 레코드에 합칠지 정합니다. 단계마다 지시문과 출력 스키마로 된 시스템 프롬프트가 있고, 그 프롬프트를 LLM이 실행합니다.

| 전략 | 만드는 레코드 | 특징 |
|---|---|---|
| 시맨틱(semantic) | 사용자에 관한 개별 사실(JSON) | `USER`, `ASSISTANT` 역할 메시지만 처리 |
| 사용자 선호(user preference) | 선호와 취향 | SDK 기본 네임스페이스는 액터 단위 |
| 요약(summary) | 세션 요약 | SDK 기본 네임스페이스는 세션 단위 |
| 에피소드(episodic) | 상황·의도·평가·근거로 나눈 에피소드(XML)와 여러 에피소드를 묶은 성찰 | 에피소드 완료를 자동 감지, 에피소드는 항상 세션 하나에서 생성 |

시맨틱 전략은 `TOOL` 역할 메시지를 추출하지 않으므로, 도구 결과에만 있는 사실은 장기 기억에 남지 않습니다([시맨틱 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/semantic-memory-strategy.html)). 에피소드 전략은 대화가 진행되는 동안 턴마다 에피소드가 끝났는지 판단하고, 끝나면 추출 결과를 에피소드 하나로 합친 뒤 여러 에피소드에서 성찰을 만듭니다([에피소드 전략](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/episodic-memory-strategy.html)).

추출에 걸리는 시간은 문서에 없습니다. 입문 시나리오 코드는 60초를 기다리고([고객 시나리오](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-customer-scenario.html)), SDK 문서 문자열의 예시는 150초를 기다립니다([client.py#L1949-L1965](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L1949-L1965)). 둘 다 예시일 뿐 보장된 지연이 아니므로, 방금 한 말을 같은 세션에서 다시 쓰려면 장기 기억 대신 단기 기억(최근 턴)을 읽어야 합니다. 처리량에도 상한이 있습니다. 내장 전략의 추출은 계정·리전당 분당 15만 토큰(조정 가능), 에피소드 추출은 세션당 분당 5만 토큰(조정 불가)입니다.

`extractionConfig`의 필수 값이 빠지거나 틀려도 `CreateEvent`는 성공합니다. 이벤트는 저장되지만 해당 전략의 추출은 시작되지 않을 수 있으므로, 문서는 CloudWatch로 전달되는 서비스 로그(vended logs)에서 추출 실패를 확인하라고 권합니다. 추출 경로와 레코드 수명은 다음 API로 조절합니다.

- 2026년 8월에 생긴 `IngestData`는 단기 이벤트를 남기지 않고 바로 추출로 보냅니다. 원본을 `GetEvent`나 `ListEvents`로 읽을 수 없고 분기에도 쓸 수 없습니다([IngestData](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-ingest-data.html)).
- SDK의 `create_event`에 `extraction_mode="SKIP"`을 주면 추출 없이 단기 기억에만 저장합니다([client.py#L462-L466](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L462-L466)).
- 레코드는 기본적으로 만료되지 않습니다. `recordExpiryDurationDays`로 만료를 걸 수 있고 최솟값은 31일입니다([레코드 TTL](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-record-ttl.html)).
- 레코드 이벤트를 고객 계정의 Kinesis Data Streams로 푸시받을 수 있고([레코드 스트리밍](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-record-streaming.html)), 메타데이터 필터용 색인 키는 `CreateMemory`나 `UpdateMemory`로 메모리당 10개까지 선언하며, 한번 넣은 키는 지울 수 없습니다([메타데이터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-memory-metadata.html)).

### 네임스페이스와 검색

전략마다 레코드를 저장할 네임스페이스(namespace) 템플릿을 정합니다. `{actorId}`, `{sessionId}`, `{memoryStrategyId}`를 쓰고, 2026년 8월부터는 `namespaceKeys`로 테넌트나 팀 같은 변수를 더할 수 있습니다([네임스페이스](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/specify-long-term-memory-organization.html)).

전략과 네임스페이스는 메모리를 만들 때 함께 넣습니다. AgentCore CLI로는 `agentcore add memory --name ShoppingSupportAgentMemory --strategies SUMMARIZATION,USER_PREFERENCE` 뒤에 `agentcore deploy`를 하면 되고, boto3 예제는 요약 전략과 사용자 선호 전략을 붙여 만듭니다([메모리 만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-create-a-memory-store.html)).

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
memory_id = response["memory"]["id"]   # get_memory로 status가 ACTIVE가 될 때까지 폴링
```

메모리는 `ACTIVE`가 된 뒤에 쓸 수 있습니다. 이미 있는 메모리에 전략을 더할 때는 `update_memory`의 `memoryStrategies`에 `addMemoryStrategies`로 같은 모양을 넣습니다([장기 기억 켜기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/long-term-enabling-long-term-memory.html)). 네임스페이스는 앞뒤 슬래시가 하나씩 붙은 형태로 정규화돼 저장되고, IAM 조건 키 `bedrock-agentcore:namespace`도 같은 형태로 적어야 맞습니다. 템플릿의 경로 모양은 자유이고 기본값도 자료마다 다릅니다. 시맨틱 전략 문서는 `/strategy/{memoryStrategyId}/actors/{actorId}/`를, Python SDK는 `/strategies/{memoryStrategyId}/actors/{actorId}/`를 기본으로 씁니다([constants.py#L74-L80](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/constants.py#L74-L80)). 검색 경로와 IAM 정책은 짐작으로 쓰지 말고 `GetMemory`로 실제 템플릿을 읽어 맞춥니다.

IAM으로 네임스페이스를 막을 때는 함정이 하나 있습니다. Memory는 요청에 해당 값이 있을 때만 조건 키를 넣으므로, `StringLike`로 쓴 `Deny`는 네임스페이스를 생략한 요청에는 적용되지 않습니다. 문서는 그 키에 대한 `Null` 조건이 `true`인 요청을 거부하라고 권합니다.

`RetrieveMemoryRecords`는 정확히 일치하는 `namespace`나 하위 경로까지 포함하는 `namespacePath` 가운데 하나를 받고, `searchCriteria`에 질의(`searchQuery`), `topK`, 메타데이터 필터를 넣어 시맨틱 검색을 합니다([API](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_RetrieveMemoryRecords.html)). SDK 기본값은 경로마다 다릅니다. `MemoryClient.retrieve_memories`는 `top_k=3`이고, `namespace`와 `namespace_path`를 둘 다 주거나 둘 다 빼거나 와일드카드를 넣은 경우, 그리고 서비스 호출이 `ClientError`로 실패한 경우 예외 없이 빈 목록을 돌려줍니다([client.py#L384-L434](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L384-L434)). 빈 결과가 "기억 없음"인지 "호출 실패"인지 구분하려면 로그를 같이 봐야 합니다.

Strands Agents를 쓴다면 SDK의 `AgentCoreMemorySessionManager`가 대화 메시지를 이벤트로 저장하고, 설정한 네임스페이스에서 레코드를 검색해 `<user_context>` 태그로 감싸 모델 입력에 넣어 줍니다. 기본값은 `top_k` 10, 관련도 하한 0.2, `batch_size` 1(메시지마다 바로 전송)입니다([config.py#L27-L96](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/integrations/strands/config.py#L27-L96)). [Memory 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-get-started.html)의 "기존 에이전트에 메모리 추가" 예제는 세션 매니저를 만드는 함수를 따로 두고 `Agent`에 넘깁니다.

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

# 진입점 안에서
agent = Agent(model=load_model(),
              session_manager=get_memory_session_manager(session_id, actor_id),
              system_prompt="You are a helpful assistant.")
```

`retrieval_config`의 키는 메모리의 네임스페이스 템플릿과 맞아야 합니다. 앞의 `create_memory` 예라면 `/users/{actor_id}/preferences/`와 `/summaries/{actor_id}/{session_id}/`입니다. 같은 문서 예제는 `actor_id`를 `getattr(context, 'user_id', 'default-user')`로 꺼내는데, 고정한 커밋의 SDK `RequestContext`에는 `session_id`, `request_headers`, `request`만 있고 `user_id` 필드가 없습니다([context.py#L17-L27](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/context.py#L17-L27)). 그대로 쓰면 모든 사용자가 `default-user` 하나의 기억을 나눠 쓰게 됩니다. 주문 지원 에이전트에 옮긴다면 `actor_id`는 앞에서 본 사용자 ID 원칙대로 Runtime이 검증한 JWT의 사용자에서 만들고, `session_id`는 Runtime 세션 ID를 씁니다(글쓴이의 적용).

Harness는 메모리 설정을 생략하면 관리형 메모리를 만들어 대화 기록을 저장하고, 같은 세션 ID로 다시 호출하면 그 기록을 먼저 불러옵니다([Harness 메모리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-memory.html)).

여러 사용자를 대신해 백엔드 하나가 Memory를 부르면 Memory에는 백엔드의 IAM 역할만 보입니다. 문서는 Memory가 "cannot verify which end user a request is for"라고 적고, 사용자 분리는 애플리케이션이 `actorId`와 네임스페이스를 바르게 넣는 데 달려 있다고 설명합니다([Gateway로 Memory 접근](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-gateway-connector.html)). Memory 데이터 플레인은 SigV4만 받으므로, 최종 사용자가 OAuth로 직접 접근하거나 액터·네임스페이스 단위로 정책을 걸려면 Memory 커넥터를 단 Gateway를 앞에 둡니다. 레코드를 여러 개 한꺼번에 다루는 배치 API에는 이 세분화된 접근 제어가 적용되지 않습니다.

### 분기: 한 세션 안의 다른 대화 경로

`CreateEvent`의 `branch`에 이름(`name`)과 갈라질 이벤트의 ID(`rootEventId`)를 주면 그 지점에서 새 경로를 시작합니다. 문서가 드는 용도는 메시지 수정과 대안 경로 탐색이고, 원래 대화로 돌아갈 수도 있습니다([이벤트 분기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/short-term-create-event.html#short-term-event-branching)).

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

Python SDK의 `fork_conversation`은 이 `branch` 인수를 감싼 편의 함수입니다([client.py#L1240-L1262](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/memory/client.py#L1240-L1262)). 사용자가 다섯 턴 전 질문을 고쳐 다시 묻는 화면이라면, 고친 질문을 새 가지에 쓰고 원래 가지는 그대로 두면 됩니다.

### 비용과 보안

단기 기억은 2026년 10월부터 이벤트 건당 정액에서 사용량 과금으로 바뀌었습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). 요금 페이지의 단가는 아래 표와 같습니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 페이지에 리전 선택이 보이지 않아 서울 요금이 같은지는 확인하지 못했습니다.

| 항목 | 단가 |
|---|---|
| 단기 기억 수집 | GB당 1.00달러(이벤트당 최소 12KB, 최대 64KB로 계산) |
| 단기 기억 조회 | GB당 0.20달러(같은 최소·최대 적용) |
| 단기 기억 저장 | GB-월당 0.10달러(실제 크기, TTL 동안 시간 단위) |
| 장기 기억 저장 | 내장 전략 레코드 1,000개당 월 0.75달러, 재정의·자체 관리 0.25달러 |
| 장기 기억 검색 | 1,000건당 0.50달러 |

최소 과금 크기 때문에 작은 이벤트를 많이 쓰면 실제 크기보다 비싸집니다. 글쓴이가 계산한 예로, 2KB짜리 이벤트 100만 건은 실제로는 2GB지만 수집 요금은 12KB씩 12GB로 계산돼 약 12달러가 됩니다. 같은 내용을 10KB 이벤트 20만 건으로 묶으면 이벤트마다 최소 12KB가 적용돼도 2.4GB분, 약 2.4달러입니다(1GB를 100만KB로 본 근사치). 저장 요금은 실제 크기로 계산하므로 두 경우가 같습니다. 재정의·자체 관리 전략의 레코드 단가가 낮은 대신 추출에 쓰는 모델 비용은 고객 계정에 따로 나옵니다.

보안 쪽에서는 메모리 오염(memory poisoning)과 프롬프트 주입을 고객 책임으로 두고, 저장 전에 가드레일로 사용자 입력을 정제하라고 권합니다([모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/best-practices.html)). 장기 기억은 한번 추출되면 다른 세션의 프롬프트로 들어가므로, 정제하지 않은 입력이 남기는 영향은 단기 기억보다 오래갑니다. 저장 데이터는 KMS로 암호화되고 `encryptionKeyArn`으로 CMK를 지정할 수 있습니다. 메모리는 계정·리전당 150개, 메모리 하나에 전략 6개까지입니다.

## 7. 도구 모듈: 세션마다 격리되는 실행 도구와 Gateway로 붙는 검색 도구

AgentCore가 직접 운영하는 도구는 두 부류입니다. Code Interpreter와 Browser는 세션마다 전용 microVM을 띄워 코드나 브라우저를 실행하고, Web Search와 Managed KB(Amazon Bedrock Managed Knowledge Base)는 Gateway 커넥터나 API로 붙는 관리형 검색입니다. 서울 리전에서는 앞의 두 도구만 쓸 수 있습니다([AgentCore 리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html), [Managed KB 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-regions.html)).

| 도구 | 실행 위치 | 부르는 방법 | 서울 | 과금 단위 |
|---|---|---|---|---|
| Code Interpreter | 세션별 microVM | `StartCodeInterpreterSession`, `InvokeCodeInterpreter` | 제공 | vCPU-시간, GB-시간 |
| Browser | 세션별 microVM | `StartBrowserSession`, CDP WebSocket, `InvokeBrowser` | 제공 | vCPU-시간, GB-시간 |
| Web Search | AWS 관리형 웹 색인 | Gateway 커넥터 `web-search`, `InvokeWebSearch` API | 미제공 | 질의 1,000건 |
| Managed KB | Amazon Bedrock 관리형 RAG | Gateway 커넥터(`Retrieve`, `AgenticRetrieveStream`) | 미제공 | 원본 GB-월, 호출 1,000건 |

Code Interpreter와 Browser는 2025년 7월 프리뷰에 포함됐고 2025년 10월 AgentCore GA와 함께 정식 출시됐습니다. Web Search는 2026년 6월 16일, Managed KB는 6월 17일에 GA가 됐습니다([AWS 블로그](https://aws.amazon.com/blogs/aws/introducing-amazon-bedrock-managed-knowledge-base-for-faster-more-accurate-enterprise-ai-applications/), [릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). 이 장에서 출처 없이 적은 권고는 글쓴이가 해당 동작에서 끌어낸 것입니다.

### Code Interpreter: 세션 microVM과 세 가지 네트워크 모드

Code Interpreter는 Python, JavaScript, TypeScript를 실행하고 JavaScript 런타임은 `nodejs`와 `deno` 가운데 고릅니다([개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html), [런타임 선택](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-runtime-selection.html)). AWS가 만들어 둔 `aws.codeinterpreter.v1`을 바로 쓰거나, 실행 역할과 네트워크 모드를 정한 사용자 지정 인터프리터를 만듭니다. 쓰는 순서는 세션 시작, 호출, 세션 종료입니다([코드 실행](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-execute-code.html)).

```python
import boto3

dp = boto3.client("bedrock-agentcore", region_name="ap-northeast-2")
sid = dp.start_code_interpreter_session(
    codeInterpreterIdentifier="aws.codeinterpreter.v1")["sessionId"]
resp = dp.invoke_code_interpreter(
    codeInterpreterIdentifier="aws.codeinterpreter.v1", sessionId=sid,
    name="executeCode", arguments={"language": "python", "code": 'print("Hello")'})
for event in resp["stream"]:
    ...                                   # event["result"]["content"]
dp.stop_code_interpreter_session(codeInterpreterIdentifier="aws.codeinterpreter.v1", sessionId=sid)
```

`name`에 들어갈 수 있는 작업은 `executeCode`, `executeCommand`, `readFiles`, `writeFiles`, `listFiles`, `removeFiles`, 그리고 오래 걸리는 명령을 위한 `startCommandExecution`, `getTask`, `stopTask`입니다([InvokeCodeInterpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeCodeInterpreter.html)). 세션은 기본 900초 뒤 끝나고 최대 8시간까지 늘릴 수 있으며, 세션 안에서 만든 파일은 세션이 끝날 때까지 남고, 세션이 끝나면 microVM을 종료하고 메모리를 소거합니다([세션 특성](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-session-characteristics.html)). 세션당 하드웨어는 2vCPU/8GB, 디스크 10GB이고, 동기 요청은 15분, 비동기 작업은 8시간까지입니다. 파일은 인라인으로 100MB까지 올리고 그보다 큰 파일은 터미널 명령으로 S3에서 5GB까지 받습니다([할당량](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html), [개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html)).

네트워크 모드는 `SANDBOX`, `PUBLIC`, `VPC` 셋입니다([만들기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html)). 문서는 `SANDBOX`를 "limited external network access"로 설명하고, S3에만 접근하면 되는 경우 이 모드를 고르라고 합니다([S3 연동](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-s3-integration.html)). Cloud Security Alliance의 연구 노트(2026-03-20)는 BeyondTrust의 발표(2026-03-16)를 인용해, `SANDBOX` 모드가 외부 DNS 질의를 허용하므로 CSV 파일에 심은 프롬프트 주입으로 DNS 터널을 열어 데이터를 빼낼 수 있었다고 정리했습니다. 노트에 따르면 AWS는 "DNS resolution is enabled to support successful execution of S3 operations"라며 이를 의도된 동작으로 분류했고, 문서 문구를 "complete isolation"에서 지금의 표현으로 바꿨습니다([CSA 연구 노트](https://labs.cloudsecurityalliance.org/research/csa-research-note-ai-sandbox-dns-exfiltration-bedrock-langsm)). 이 노트는 AWS 문서가 아닌 제3자 자료입니다. 민감한 데이터를 다룬다면 `VPC` 모드로 두고 VPC 쪽에서 DNS와 송신 트래픽을 통제하는 것이 노트의 권고이고, S3 Files나 EFS를 마운트할 때도 `VPC` 모드가 필요합니다([파일 시스템](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-filesystem-configurations.html)).

사용자 지정 인터프리터의 실행 역할 권한은 세션 안에서 도는 코드가 쓰므로, 모델이 생성한 코드가 그 역할로 무엇이든 할 수 있다고 보고 권한을 좁혀야 합니다. 그리고 도구 애플리케이션 로그에는 `request_payload`와 `response_payload`가 들어가므로 실행한 코드와 출력이 로그에 남습니다([도구 지표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-tool-metrics.html)).

### Browser: CDP 자동화, 사람의 개입, 남는 데이터

Browser는 AWS가 만들어 둔 `aws.browser.v1`이나 사용자 지정 브라우저로 세션을 열고, 세션마다 자동화 스트림과 라이브 뷰 스트림을 하나씩 줍니다([세션 관리](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-managing-sessions.html)). 자동화 스트림은 `wss://bedrock-agentcore.<Region>.amazonaws.com/browser-streams/aws.browser.v1/sessions/<session-id>/automation` 형태의 CDP(Chrome DevTools Protocol) WebSocket이고, SDK는 이 주소를 SigV4로 서명한 헤더와 함께 돌려줍니다([browser_client.py#L558-L595](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/tools/browser_client.py#L558-L595)). Playwright는 이 주소에 붙습니다([Playwright 시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-quickstart-playwright.html)의 동기 예제).

```python
from playwright.sync_api import sync_playwright
from bedrock_agentcore.tools.browser_client import browser_session

with sync_playwright() as playwright, browser_session("us-west-2") as client:
    ws_url, headers = client.generate_ws_headers()
    browser = playwright.chromium.connect_over_cdp(ws_url, headers=headers)
    page = browser.contexts[0].pages[0]
    page.goto("https://example.com/")
```

화면 좌표로 조작해야 하는 경우에는 2026년 4월에 생긴 `InvokeBrowser`로 마우스, 키보드, 전체 화면 스크린숏을 다룹니다. 기본 뷰포트는 1456×819이고 키 입력은 ASCII 문자만 받습니다([OS 수준 조작](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-invoke.html)). 세션당 하드웨어는 1vCPU/4GB, 디스크 10GB입니다.

세션 시간 제한은 최대 8시간이고, 기본값은 자료마다 다르게 적혀 있으니 `StartBrowserSession`에서 명시합니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StartBrowserSession.html)). 과금은 세션이 끝날 때까지 이어지므로 다 쓴 세션은 바로 멈춥니다. VPC 모드 브라우저는 앞에서 본 Runtime의 `networkModeConfig`와 같은 모양으로 만들고, 웹에 나가야 하므로 NAT 게이트웨이가 있는 사설 서브넷에 둡니다([VPC 문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)).

Browser에는 사람이 개입하는 장치가 있습니다. 라이브 뷰는 AWS DCV로 화면을 보여 주고([라이브 뷰](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-dcv-integration.html)), `UpdateBrowserStream`으로 자동화 스트림을 끄면 사람이 직접 조작합니다. 문서는 이 기능을 에이전트가 보지 않아야 할 로그인 정보를 사람이 입력할 때 쓰라고 안내합니다.

세션이 끝난 뒤에도 남는 데이터는 따로 관리해야 합니다.

- 세션 녹화: DOM 변경, 콘솔 로그, 네트워크 요청을 S3에 저장합니다([녹화](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-session-recording.html)). 화면에 나온 개인정보도 함께 남으므로 버킷 접근을 좁힙니다.
- 브라우저 프로필: 쿠키와 로컬 스토리지를 저장해 다음 세션에서 로그인 상태를 이어 갑니다. 문서는 인증 쿠키가 들어 있으니 IAM으로 접근을 제한하라고 적고, 저장하면 이전 프로필을 덮어쓴다고 경고합니다([프로필](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-profiles.html)). 2026년 4월 15일부터 S3 Standard 요금이 붙습니다.
- 프록시 자격 증명: Secrets Manager에 두고 세션을 여는 주체에게 `secretsmanager:GetSecretValue`를 줍니다.

접근할 사이트는 Chromium 엔터프라이즈 정책으로 제한합니다. `CreateBrowser`에 준 관리형(managed) 정책은 그 브라우저의 모든 세션에 강제되고, 세션마다 주는 권장(recommended) 정책은 우선순위가 낮습니다([엔터프라이즈 정책](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-enterprise-policies.html)). 봇 차단 사이트를 위한 Web Bot Auth는 아직 프리뷰이고 기본으로 꺼져 있습니다([Web Bot Auth](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-web-bot-auth.html)).

Code Interpreter와 Browser의 요금은 같습니다. vCPU-시간당 0.0895달러, GB-시간당 0.00945달러를 초 단위로 매기고, I/O를 기다리는 동안 쓰지 않은 CPU에는 요금이 없으며 메모리는 최소 128MB로 계산합니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 글쓴이가 계산한 예로, Browser 세션 하나가 10분 동안 CPU 0.5vCPU와 메모리 2GB를 쓴다면 CPU 약 0.0075달러, 메모리 약 0.0032달러로 합계 약 0.011달러입니다. 과금 구간은 microVM 부팅부터 세션 종료까지이므로 유휴 시간의 메모리도 포함됩니다.

### Web Search: Gateway 커넥터와 API 두 경로

Web Search는 Gateway 타깃으로 붙이는 커넥터(`connectorId: "web-search"`)와 코드에서 부르는 `InvokeWebSearch` API(2026년 11월 GA)로 씁니다([Web Search API](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/web-search-api.html)). 둘은 같은 색인을 쓰지만 동작이 조금 다릅니다.

| 항목 | Gateway 커넥터 | `InvokeWebSearch` API |
|---|---|---|
| 호출자 | MCP 클라이언트(에이전트) | 애플리케이션 코드 |
| 인증 | Gateway 인바운드(JWT 또는 IAM) | IAM만 |
| 기본 결과 수 | 최대 10개 | 최대 25개 |
| 도메인 목록 | 타깃 수준 목록(에이전트에게 보이지 않음) + 요청 필터 | 요청마다 지정 |
| 리전 | 8개 리전 + GovCloud(US-West) | 6개 리전 |

질의는 1~200자이고 페이지 나누기는 없습니다([API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/web-search-api-reference.html)). 문서에 따르면 질의는 서드파티 검색 엔진으로 가지 않고 AWS 안에서 처리되며, 색인에는 지식 그래프가 들어 있고 결과는 질의와 관련된 구절만 뽑아 돌려줍니다([Web Search Tool](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html)). 커넥터에서는 관리자가 타깃에 둔 제외·포함 목록을 에이전트의 요청 필터가 넓히거나 무시할 수 없으므로, 에이전트가 가면 안 되는 도메인은 타깃 수준에 둡니다.

API는 버지니아, 오하이오, 오리건, 아일랜드, 시드니, 도쿄에서, 커넥터는 여기에 프랑크푸르트와 싱가포르(그리고 GovCloud(US-West))를 더한 리전에서 제공되며, 서울은 둘 다 없습니다([Web Search Tool](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-web-search-tool.html), 2026-12-16 확인). 요금은 월 5,000건이 무료(API와 커넥터, 모든 상용 리전, 같은 조직의 모든 계정이 나눠 씀)이고 그 뒤 1,000건당 7달러이며, 요약 답을 주는 Web Answer는 버지니아에서만 1,000건당 10달러입니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 이용 조건상 결과를 사용자에게 보여 줄 때는 출처 인용과 링크를 함께 표시해야 하고, 결과를 대량으로 저장하거나 복제할 수 없습니다.

### Managed KB: 관리자가 정한 검색기와 애플리케이션이 넣는 사용자 정보

Managed KB는 벡터 저장소, 수집, 검색을 Bedrock이 운영하는 RAG 서비스이고, AgentCore Gateway에는 내장 커넥터로 붙습니다([Managed KB 커넥터](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-target-connector-managed-kb.html)). 커넥터는 도구 두 개를 내보냅니다. `Retrieve`는 하이브리드 검색 한 번으로 관련 구절을 돌려주고, `AgenticRetrieveStream`은 검색 계획을 세워 여러 단계로 찾은 뒤 출처가 달린 답을 스트리밍합니다. 어떤 지식 베이스를 검색할지는 관리자가 타깃에 정하므로 에이전트는 지식 베이스 ID 없이 질의만 보냅니다.

문서별 ACL(접근 제어 목록)을 수집해 사용자별로 결과를 거르는 기능이 있지만, 문서는 이 기능이 "not a security boundary"라고 분명히 적습니다([ACL 인식 검색](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-acl.html)). Managed KB는 최종 사용자를 인증하지 않고 받은 사용자 정보(이메일)를 믿고 거를 뿐입니다. Gateway도 호출자의 IAM 신원으로 `userContext`를 채우지 않습니다. 문서의 절차는 타깃의 `parameterOverrides`로 `userContext`를 노출하고, 모델이 아닌 호출 애플리케이션이 이 값을 `tools/call` 인수에 넣는 것입니다.

```json
{"arguments": {"retrievalQuery": {"text": "insurance benefits"},
               "userContext": {"userId": "user@example.com"}}}
```

모델이 이 값을 정하게 두면 프롬프트 주입 한 번으로 다른 사람의 문서를 검색할 수 있으므로, 인증된 세션에서 꺼낸 값을 애플리케이션 코드가 넣어야 합니다. 그룹 멤버십은 마지막 동기화 시점 기준이고, SharePoint, Confluence, Google Drive 같은 일부 커넥터만 검색 시점에 원본에서 권한을 다시 확인합니다.

요금은 원본 데이터 GB당 월 5달러, `Retrieve` 1,000건당 1달러, 에이전틱 검색 1,000건당 4달러에 내부 `Retrieve` 호출분이 더해지고, Gateway를 거치면 Gateway 호출 요금이 따로 붙습니다. 관리형 파서·임베딩 모델·재순위화 모델을 쓰면 파싱, 임베딩, 재순위화에 추가 요금이 없고, 직접 고른 모델을 쓰면 그 모델 요금이 붙습니다([Bedrock 요금](https://aws.amazon.com/bedrock/pricing/)). 한도는 지식 베이스당 원본 10TB, `Retrieve` 지식 베이스당 분당 600건, `AgenticRetrieveStream` 계정당 분당 300건입니다([할당량](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-quotas.html)). 출시 리전에 서울은 없습니다.

### 네 도구에 공통으로 적용할 점

- 웹 페이지, 업로드한 CSV, 검색 결과는 모두 신뢰할 수 없는 입력입니다. 앞에서 본 DNS 유출 사례도 파일에 심은 지시문에서 시작했습니다. 도구 결과를 받은 뒤의 행동은 Gateway 정책과 실행 역할 권한으로 묶어 둡니다.
- Policy는 Gateway를 지나는 호출만 평가합니다. Web Search와 Managed KB는 커넥터로 붙이면 정책 대상이 되지만, Code Interpreter와 Browser를 SDK로 직접 부르는 호출은 정책 엔진을 거치지 않습니다. 이 두 도구는 IAM 권한, 네트워크 모드, 엔터프라이즈 정책으로 통제합니다.
- 세션형 도구는 시간 제한을 명시하고 끝나면 세션을 멈춥니다. 과금이 세션 종료까지 이어지기 때문입니다.

## 8. 관찰·평가·최적화: CloudWatch에 쌓인 스팬에서 시작하는 개선 루프

평가와 최적화는 모두 CloudWatch에 저장된 OpenTelemetry 스팬을 읽습니다. 그래서 계측이 빠진 에이전트는 평가도, A/B 테스트도 할 수 없습니다.

Observability는 2025년 10월 AgentCore GA 때부터 있었습니다. Evaluations는 2025년 12월 2일 프리뷰를 거쳐 [2026년 3월 31일 GA](https://aws.amazon.com/about-aws/whats-new/2026/03/agentcore-evaluations-generally-available/)가 됐습니다. 최적화(optimization)는 [2026년 4월 30일 프리뷰](https://aws.amazon.com/about-aws/whats-new/2026/05/bedrock-agentcore-optimization-preview/)로 나왔고, 배치 평가·추천·A/B 테스트는 [2026년 6월 17일 GA](https://aws.amazon.com/about-aws/whats-new/2026/06/amazon-bedrock-agentcore-new-optimization-capabilities)가 됐습니다. 같은 날 나온 Failure·Intent·Trajectory Insights는 프리뷰였습니다.

### 관찰: 자동으로 나오는 것과 직접 계측해야 하는 것

AgentCore는 텔레메트리를 OTEL 호환 형식으로 내보내고 지표, 스팬, 로그를 모두 Amazon CloudWatch에 저장합니다([Observability 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability.html)). 데이터는 세션, 트레이스, 스팬의 3단 계층으로 묶입니다. 세션은 사용자 대화 하나, 트레이스는 그 안의 요청·응답 한 번, 스팬은 트레이스 안의 개별 작업입니다([텔레메트리 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-telemetry.html)).

모든 리소스 유형에 기본으로 나오는 것은 지표입니다. 스팬과 로그는 리소스마다 다릅니다. [서비스 제공 데이터 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-service-provided.html)에서 에이전트, Memory, 도구의 스팬과 로그는 명시적으로 켜야 하는 신호이고, Gateway는 로그가, Policy는 스팬이 그렇습니다. 에이전트의 스팬은 코드를 ADOT(AWS Distro for OpenTelemetry)로 계측해야 나옵니다. 텔레메트리 페이지는 기본 스팬이 Memory에만 나온다고 적어 이 표와 맞지 않으므로(2026-12-16 확인), 필요한 신호는 기본값을 믿지 말고 명시적으로 켜 둡니다.

스팬을 색인해 검색할 수 있게 하는 CloudWatch Transaction Search를 계정마다 한 번 켜야 스팬과 트레이스가 보입니다. 트레이스의 1%까지는 인덱싱이 무료입니다([시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-get-started.html)).

Runtime에 올린 에이전트는 Runtime이 OTEL 환경 변수를 넣어 줍니다. ADOT 자체는 포함돼 있지 않아서 의존성에 넣고 에이전트를 `opentelemetry-instrument` 아래에서 시작해야 합니다([비용 가시성 계측 안내](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/acv-third-party-frameworks-on-runtime.html)). 시작하기 문서는 AgentCore CLI로 배포하면 별도 OTEL 설정이 필요 없다고 하는데, 실제로는 CLI의 Python 템플릿이 의존성에 ADOT(`aws-opentelemetry-distro ~= 0.21.0`)를 넣고([pyproject.toml#L12](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/pyproject.toml#L12)) `enableOtel`일 때 이 명령으로 시작하기 때문입니다([Dockerfile.template#L45-L49](https://github.com/aws/agentcore-cli/blob/efe9c22a88caf23768909ac6534f40793b353dbf/src/assets/templates/agent-python-strands/Dockerfile.template#L45-L49)).

{% raw %}
```dockerfile
# AgentCore CLI Python 템플릿(enableOtel일 때), 커밋 efe9c22
CMD ["opentelemetry-instrument", "python", "-m", "{{entrypoint}}"]
```
{% endraw %}

Python SDK는 OTel을 직접 구성하지 않습니다. Runtime 안에서 이미 활성화된 TracerProvider에, W3C baggage에서 꺼낸 라우팅 실험(A/B 테스트) ARN과 변형 이름을 모든 스팬에 붙이는 프로세서만 등록합니다([tracing.py#L1-L23](https://github.com/aws/bedrock-agentcore-sdk-python/blob/be21280fdb41dca37b2e2f0bb22f4f71a91238a3/src/bedrock_agentcore/runtime/tracing.py#L1-L23)). Runtime 밖에서 도는 에이전트도 같은 대시보드에 올릴 수 있습니다. `AGENT_OBSERVABILITY_ENABLED=true`, `OTEL_PYTHON_DISTRO=aws_distro`, 로그 그룹을 가리키는 `OTEL_EXPORTER_OTLP_LOGS_HEADERS`, 에이전트 이름을 정하는 `OTEL_RESOURCE_ATTRIBUTES=service.name=...`을 설정하고 `opentelemetry-instrument`로 실행합니다. 여러 실행을 한 세션으로 묶으려면 OpenTelemetry baggage에 `session.id`를 넣습니다.

스팬이 쌓이는 위치는 생성 시점에 따라 다릅니다. 2026년 7월 20일 이후 지원 리전에서 만든 에이전트는 스팬을 에이전트 전용 로그 그룹(`/aws/bedrock-agentcore/runtimes/<agent_id>-<endpoint_name>`)의 `spans` 스트림에 보내고, 그 전에 만든 에이전트는 공유 로그 그룹 `aws/spans`를 계속 씁니다. 환경 변수 `UNIFIED_TRACES_DESTINATION_ENABLED`로 바꿀 수 있고 ADOT 0.18.0 이상이 필요합니다([구성 안내](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)). 전용 로그 그룹이면 접근 제어와 암호화를 에이전트 단위로 걸 수 있고, 온라인 평가가 로그 그룹 이름 접두사로 트레이스를 찾을 때도 이 설정이 전제입니다. 자체 OTEL 구성을 쓰려면 `DISABLE_ADOT_OBSERVABILITY=true`로 Runtime의 주입을 끄고, ADOT를 유지한 채 NewRelic, Datadog, Splunk 같은 도구로 함께 내보낼 수도 있습니다.

앞에서 본 대로 도구 로그에는 요청·응답 페이로드가 남으므로, 로그 그룹 권한은 곧 데이터 접근 권한입니다. 문서는 `OTEL_RESOURCE_ATTRIBUTES`와 `OTEL_SERVICE_NAME`에도 비밀값을 넣지 말라고 합니다. 이 값은 트레이스에 그대로 실려 스팬 로그 그룹을 읽을 수 있는 사람에게 보입니다([구성 안내](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/observability-configure.html)).

관찰 요금은 CloudWatch 요금을 따릅니다. 2026년 12월 1일에는 세션·트레이스·스팬별 예상 비용을 보여 주는 [비용 가시성](https://aws.amazon.com/about-aws/whats-new/2026/12/agentcore-agent-fleet-cost-visibility/)이 버지니아 북부·오하이오·오리건 세 리전에 프리뷰로 추가됐습니다. 프롬프트 캐시 토큰까지 비용에 반영하려면 ADOT 0.22.0 이상이 필요하므로, CLI 템플릿의 0.21 고정은 올려야 합니다.

### 평가: 스팬을 LLM 심판에게 넘기는 세 가지 경로

Evaluations는 에이전트의 트레이스를 통합 포맷으로 바꾼 뒤 LLM-as-a-Judge로 채점합니다([Evaluations 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html)). 입력이 스팬이므로 Runtime 밖의 에이전트도 평가할 수 있습니다. 지원 프레임워크는 Strands, LangGraph 외에 OpenAI Agents, LlamaIndex, Google ADK, Claude Agent SDK, 일반 OTel GenAI·OpenInference 계측까지 넓어졌습니다.

평가기(evaluator)는 네 종류입니다.

- 내장 평가기: 처음 13개(GoalSuccessRate, Correctness, Faithfulness, Helpfulness, ToolSelectionAccuracy 등)에 Skill 평가기 2개, 도구 호출 순서를 LLM 없이 비교하는 Trajectory 3종, 실패 유형을 묶는 FailureAnalysis가 더해졌습니다. 평가 단위는 세션, 트레이스, 도구 호출 셋입니다([내장 평가기 프롬프트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/prompt-templates-builtin.html)). 평가 모델과 프롬프트 템플릿은 바꿀 수 없습니다([내장 평가기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/built-in-evaluators-overview.html)).
- 사용자 정의 LLM 평가기: 평가 모델, 지시문, 점수 척도를 직접 정합니다. 한 번의 심판 호출로 최대 50개 차원을 채점할 수도 있습니다.
- 코드 기반 평가기: Lambda 함수가 결정적으로 채점합니다. 실행 시간은 최대 5분, 입력은 최대 6MB입니다([코드 기반 평가기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-based-evaluators.html)).
- 서드파티 평가기: DeepEval과 AutoEval 라이브러리의 평가 로직입니다.

정답이 있으면 기준 비교도 됩니다. `Builtin.Correctness`는 `expectedResponse`, `Builtin.GoalSuccessRate`는 자연어 `assertions`, Trajectory 3종은 `expectedTrajectory`를 받습니다([정답 기반 평가](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ground-truth-evaluations.html)).

평가를 돌리는 방식은 세 가지이고 요금은 같습니다([평가 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-types.html), [한도](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/bedrock-agentcore-limits.html)).

| 유형 | 입력 | 쓰임 | 주요 한도 |
|---|---|---|---|
| 온라인 | 로그 그룹이나 Runtime 엔드포인트의 실시간 세션(샘플링, 필터 최대 5개) | 운영 트래픽 상시 감시 | 구성당 평가기 25개, 세션 유휴 판정 기본 15분(1~60분) |
| 온디맨드 | 호출자가 넘기는 세션 스팬(`Evaluate` API) | 평가기 시험, 특정 대화 조사, 빌드 시점 테스트 | 호출당 평가기 1개, 스팬 2만 개·200MB |
| 배치 | CloudWatch Logs에서 서비스가 찾은 세션이나 데이터셋 실행 결과 | 변경 전 기준선, 변경 전후 비교, 회귀 테스트 | 작업당 세션 500개·평가기 10개, 동시 작업 5개 |

아래는 [온라인 평가 문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/create-online-evaluations.html)의 boto3 예입니다. `serviceNames`에는 Runtime 에이전트라면 `<에이전트 런타임 이름>.<엔드포인트 이름>`을 넣으므로, 주문 지원 에이전트를 `order_support`라는 런타임으로 올렸다면 `order_support.DEFAULT`가 됩니다(문서 예의 이름을 바꾼 글쓴이의 적용).

```python
import boto3

client = boto3.client("bedrock-agentcore-control")
client.create_online_evaluation_config(
    onlineEvaluationConfigName="strands_healthcare_agent_1",
    rule={"samplingConfig": {"samplingPercentage": 80.0}},
    dataSourceConfig={"cloudWatchLogs": {
        "logGroupNames": ["/aws/agentcore/test-agent-traces"],
        "serviceNames": ["strands_healthcare_single_agent.DEFAULT"]}},
    evaluators=[{"evaluatorId": "Builtin.Helpfulness"}],
    evaluationExecutionRoleArn=role_arn,   # 평가 실행 역할 ARN
    enableOnCreate=True,
)
```

온디맨드 평가는 데이터 플레인 클라이언트로 스팬을 직접 넘깁니다. 트레이스 단위 평가기는 `evaluationTarget`에 `traceIds`를, 도구 호출 단위 평가기는 `spanIds`를 지정합니다. 결과에는 점수(`value`), 라벨, 설명과 함께 심판이 쓴 토큰 수가 돌아옵니다.

```python
# region: 에이전트 리전, session_span_logs: CloudWatch에서 읽은 그 세션의 스팬 목록
dp = boto3.client("bedrock-agentcore", region_name=region)
resp = dp.evaluate(
    evaluatorId="Builtin.ToolSelectionAccuracy",
    evaluationInput={"sessionSpans": session_span_logs},
    evaluationTarget={"spanIds": ["span-id-1", "span-id-2"]},
)
```

한도는 인터페이스마다 조금씩 다릅니다. CLI의 `agentcore add online-eval`은 구성당 평가기를 10개까지 받고 API와 콘솔은 25개까지 받습니다. 콘솔의 샘플링 기본값은 10%(0.01~100%)입니다. 같은 문서의 SDK 예시는 아직 폐기된 starter toolkit(`bedrock_agentcore_starter_toolkit`)을 import하므로([toolkit README#L1-L7](https://github.com/aws/bedrock-agentcore-starter-toolkit/blob/834a1639178e6ad5704c194fecd4e83d07dc845a/README.md#L1-L7)) 새 코드는 CLI나 boto3로 씁니다.

리전 경계도 확인해야 합니다. 서울, 뭄바이, 싱가포르 등 일부 아시아 리전에서 들어온 Evaluations 추론 요청은 전역 교차 리전 추론(global CRIS)으로 모든 상용 리전에 라우팅됩니다(도쿄와 시드니는 지역 안에서 처리). 이를 피하려면 사용자 정의 평가기를 만들어야 합니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations-cross-region-inference.html)). Insights도 같은 방식으로 추론합니다.

요금은 오케스트레이션 작업 1,000건당 0.50달러에 심판 모델 입력 토큰 100만 개당 0.20달러, 출력 100만 개당 1.00달러이고, 실패하거나 재시도한 평가는 과금하지 않습니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). 2026년 12월 1일 내장 평가기는 10분의 1, 사용자 정의 평가기는 3분의 1로 값이 내렸고, 앞의 단가는 2026-12-16에 본 요금 페이지의 값이므로 인하 뒤 가격입니다.

### 최적화: 실패 패턴에서 A/B 테스트까지

최적화는 Evaluations 위에 추천(Recommendations), 구성 번들(configuration bundle), A/B 테스트를 더한 기능입니다([최적화 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization.html)). 문서가 제시하는 한 바퀴는 다음 순서입니다([동작 방식](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-how-it-works.html)).

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/optimization-loop.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore 최적화 루프">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/optimization-loop.png" alt="AgentCore 최적화 루프. 추천이 에이전트 트레이스를 분석해 최적화된 프롬프트와 도구 설명을 만들고, 선택 단계인 구성 번들이 변경을 불변 스냅숏으로 버전 관리한다. A/B 테스트가 대조군과 처리군으로 트래픽을 나눠 통계적 유의성을 측정하고, 이긴 변형으로 트래픽을 100% 옮긴 뒤 트레이스를 계속 감시해 필요하면 다시 최적화한다.">
</a>
*그림: AWS, [AgentCore optimization: Improve agent quality loop with recommendations and A/B tests](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization.html).*

1. 실패 패턴 찾기: Agent Insight를 모아 두는 기본 Agent Insight Store를 켜고 온라인이나 배치 평가에 `Builtin.FailureAnalysis`를 넣습니다. Store는 꺼진 상태로 시작하며, 근본 원인과 수정 제안이 담긴 Agent Insight는 참고용 분석입니다([Insights](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/insights.html)). 보고서 방식의 예전 Insights 프리뷰는 2026년 10월 16일 신규 작업 접수를 멈췄습니다.
2. 추천 받기: 현재 시스템 프롬프트나 도구 설명, 고른 트레이스, 개선할 수치형 평가기를 넘기면 최적화된 구성과 바뀐 이유가 돌아옵니다. 추천당 표본 세션은 20개입니다. 문서도 "Recommendations are generated by LLMs. Review and test before applying them."라고 적고 있습니다([추천](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/optimization-recommendations.html)).
3. 구성 번들로 묶기(선택): 시스템 프롬프트, 모델 ID, 도구 설명을 버전이 붙은 불변 스냅숏으로 저장합니다. 코드를 다시 배포하지 않고 동작을 바꿀 수 있습니다.
4. A/B 테스트: Gateway가 런타임 세션 ID로 트래픽을 나누고, 같은 세션 ID는 항상 같은 변형으로 갑니다. 온라인 평가가 세션마다 점수를 매기고 서비스가 평균, 변화량, p값, 신뢰 구간을 계산합니다. p값이 0.05 미만이면 유의하다고 표시합니다([A/B 테스트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing.html)).
5. 승자로 전환: 테스트를 멈춘 뒤 Gateway 규칙(`create-gateway-rule`)으로 트래픽을 옮깁니다. 이 규칙은 프로젝트 밖의 리소스라 `agentcore deploy`가 관리하지 않습니다.

A/B 변형은 두 가지 방식으로 만듭니다. 코드나 프레임워크가 바뀌면 서로 다른 Runtime 엔드포인트를 가리키는 Gateway 타깃 두 개를 비교합니다. 프롬프트나 모델만 바뀌면 Runtime 하나에 번들 버전 두 개를 둡니다. 번들 방식에서는 Gateway가 배정한 번들 참조를 W3C baggage 헤더로 넘기고, 에이전트는 SDK의 `BedrockAgentCoreContext`로 읽습니다. 에이전트 쪽에는 Strands 훅 하나를 더하면 됩니다([번들 A/B 예제](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-config-bundle.html)).

```python
from bedrock_agentcore.runtime import BedrockAgentCoreApp, BedrockAgentCoreContext
from strands.hooks.events import BeforeModelCallEvent

def dynamic_config_hook(event: BeforeModelCallEvent):
    config = BedrockAgentCoreContext.get_config_bundle()
    event.agent.system_prompt = config.get("system_prompt", DEFAULT_SYSTEM_PROMPT)

# agent: 예제 앞부분에서 만든 Strands Agent, DEFAULT_SYSTEM_PROMPT: 번들이 없을 때 쓸 기본 프롬프트
agent.hooks.add_callback(BeforeModelCallEvent, dynamic_config_hook)
```

`BeforeModelCallEvent`는 AgentCore가 아니라 Strands Agents 프레임워크의 훅으로, 모델을 부르기 직전마다 실행됩니다. 다른 프레임워크라면 모델 호출 전에 번들을 읽는 지점을 직접 찾아야 합니다. 테스트는 CLI로 시작합니다.

```bash
agentcore eval ab-test config-based run \
  --name customerSupportPromptTest --gateway <gateway-id> \
  --control '{"config-bundle":"<control-bundle-id>","bundle-version":"<control-bundle-version-id>"}' \
  --treatment '{"config-bundle":"<treatment-bundle-id>","bundle-version":"<treatment-bundle-version-id>"}' \
  --online-eval <online-evaluation-config-id> --treatment-weight 20
```

트래픽을 나누는 주체가 Gateway이므로 Runtime을 직접 호출하는 클라이언트의 트래픽은 실험에 들어가지 않습니다. Runtime 밖에서 도는 에이전트도 Gateway 타깃으로 등록하면 A/B 테스트를 할 수 있습니다([외부 에이전트 A/B](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/ab-testing-3p-agents.html)). 한도는 Gateway당 동시에 도는 테스트 1개, 변형 2개(대조군과 처리군), 계정당 활성(실행 중이거나 일시 정지된) 테스트 20개입니다. Insights와 추천 생성은 무료이고 그 과정에서 소비한 평가만 과금됩니다. A/B 테스트는 테스트가 쓰는 하위 리소스 요금만 냅니다.

## 9. Registry와 Payments: 승인 절차와 지출 한도를 서비스 쪽에 둔 두 모듈

AWS Agent Registry는 조직 안의 에이전트와 도구 목록을, AgentCore Payments는 에이전트의 결제를 맡습니다. 두 모듈 모두 서울 리전에는 없습니다.

### AWS Agent Registry: 승인된 레코드만 검색되는 카탈로그

Registry는 [2026년 4월 9일 프리뷰](https://aws.amazon.com/about-aws/whats-new/2026/04/aws-agent-registry-in-agentcore-preview/)를 거쳐 [2026년 8월 31일 GA](https://aws.amazon.com/about-aws/whats-new/2026/08/aws-agent-registry-generally-available)가 됐습니다. GA와 함께 API가 `agent-registry` 네임스페이스로 옮겨 갔고, 프리뷰의 `bedrock-agentcore` 네임스페이스는 2026년 10월 30일 지원이 끝났습니다([개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-concepts.html)). 프리뷰 때 짠 코드는 클라이언트 이름부터 바꿔야 합니다.

레지스트리 하나에는 인증 방식(IAM이나 JWT), 승인 설정, 레코드가 묶입니다. 레코드 유형은 `AGENT`, `MCP`, `SKILL`, `CUSTOM`, `WEB_BOT`이고, MCP와 에이전트 레코드는 각 프로토콜 스키마로 검증합니다([레코드 유형](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-supported-record-types.html)). 게시자가 만든 레코드는 `DRAFT`에서 제출을 거쳐 `PENDING_APPROVAL`이 되고, 큐레이터가 승인하면(자동 승인을 켰다면 바로) `APPROVED`가 됩니다. `DEPRECATED`로 바꾸면 되돌릴 수 없습니다([레코드 수명 주기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-record-lifecycle.html)). 승인된 레코드를 고치면 새 `DRAFT` 리비전이 생기고, 승인된 리비전은 그동안 계속 검색됩니다.

검색 API `SearchDiscoverableRegistryRecords`는 승인된 리비전만 돌려줍니다. 순위 방식은 `HYBRID`(기본), `SEMANTIC`, `KEYWORD`입니다. 키워드 검색은 페이지를 넘겨 최대 1,000건까지, 하이브리드와 시맨틱 검색은 20건까지만 돌려줍니다([레코드 검색](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-search-records.html)). 에이전트가 검색할 때는 레지스트리의 MCP 엔드포인트(`https://agent-registry.<region>.api.aws/registry/<registryId>/mcp`)에 붙어 같은 API를 MCP 도구로 부릅니다. 다음은 문서의 boto3 예시입니다.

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

레코드를 손으로 올리지 않아도 되는 경로도 있습니다. 자동 탐지(auto-detection)는 조직이나 계정 범위에서 AgentCore Runtime과 Gateway, 라벨을 붙인 Amazon EKS Deployment, AWS DevOps Agent, Amazon Quick 에이전트를 찾아 레코드를 유지합니다([자동 탐지](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/registry-auto-detection.html)). 탐지된 Runtime 에이전트가 이상하게 동작하면 `QuarantineRegisteredWorkload`로 격리합니다. 그러면 소유 계정이 어디든 Runtime이 새 호출을 거부하고 실행 중인 세션을 멈춥니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)). 격리하는 권한과 푸는 권한은 IAM 액션이 따로 있습니다.

요금은 레코드가 월 5,000개까지 무료이고 이후 1,000개당 0.40달러, 검색은 월 100만 건 무료 뒤 1,000건당 0.02달러입니다. 2026년 12월 기준 제공 리전은 10곳이며 아시아 태평양에서는 도쿄와 시드니만 있습니다.

### AgentCore Payments: 지출 한도를 인프라가 강제하는 결제

Payments는 [2026년 5월 7일 프리뷰](https://aws.amazon.com/about-aws/whats-new/2026/04/amazon-bedrock-agentcore-payments-preview)를 거쳐 [2026년 8월 18일 GA](https://aws.amazon.com/about-aws/whats-new/2026/08/bedrock-agentcore-payments-ga/)가 됐습니다. 두 종류의 결제를 다룹니다([Payments 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments.html)).

- 자원 구매: 에이전트가 유료 API, MCP 서버, 콘텐츠 값을 x402나 MPP 같은 개방형 프로토콜로 스테이블코인 소액 결제합니다. AWS Marketplace 상품은 지갑 없이 AWS 청구서로 결제할 수 있습니다.
- 에이전틱 커머스 수납(2026년 11월 추가): 쇼핑 에이전트가 판매자 소유의 Amazon Pay, Stripe, PayPal 계정으로 구매자의 결제를 받습니다.

Payments 리소스는 Identity 위에서 동작합니다. 최상위 `PaymentManager`를 만들면 서비스가 AgentCore Identity에 워크로드 신원을 하나 만들고, 데이터 플레인 호출은 `AWS_IAM`이나 `CUSTOM_JWT`로 인증합니다. 지갑이나 결제 대행사와 잇는 `PaymentConnector`의 자격 증명은 Identity를 거쳐 Secrets Manager에 저장되고 ARN으로만 참조됩니다([동작 방식](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-how-it-works.html)).

<a href="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/payments/core-concept.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: AgentCore Payments 구성 요소">
  <img src="https://docs.aws.amazon.com/images/bedrock-agentcore/latest/devguide/images/payments/core-concept.png" alt="AgentCore Payments 구성 요소. 에이전트는 Gateway나 Browser로 유료 API와 콘텐츠에 접근하고 Payments를 호출한다. Payment Manager 안에 결제 연결과 처리(결제 오케스트레이션), 인가와 지출 한도(결제 가드레일)가 있다. 생태계 계층에는 Coinbase, Stripe(Privy), AWS Billing 같은 지갑·결제 제공자와 x402(Exact, Upto), MPP 결제 프로토콜이 있고, 에이전틱 커머스 계층에는 Amazon Pay, Stripe, PayPal과 결제 의도, 구매자 승인이 있다. 바닥에 AgentCore Observability와 Identity가 놓인다.">
</a>
*그림: AWS, [Core concepts for AgentCore payments](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-concepts.html).*

x402 결제는 HTTP 402 응답을 그대로 이용합니다([개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-concepts.html)). 유료 엔드포인트가 금액, 수취인, 자산, 네트워크를 담은 `402 Payment Required`를 돌려주면 에이전트는 그 페이로드를 `ProcessPayment`에 넘깁니다. Payments는 결제 세션의 예산을 확인하고 지갑으로 서명한 증명을 돌려줍니다. 에이전트가 증명을 `X-PAYMENT` 헤더에 넣어 다시 요청하면 판매자가 검증하고 콘텐츠를 보냅니다. 결제는 항상 결제 세션 안에서 일어나고, 세션에는 만료 시간과 `maxSpendAmount`가 붙습니다. 만료되거나 한도에 닿으면 이후 결제는 거부되고, 차감 뒤 서명이 실패하면 금액이 자동으로 돌아옵니다. 다음은 [세션 생성 문서](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-create-session.html)의 예시입니다.

```python
import uuid

# dp_client: boto3.client("bedrock-agentcore") 데이터 플레인 클라이언트
session = dp_client.create_payment_session(
    userId="test-user-123",
    paymentManagerArn=PAYMENT_MANAGER_ARN,
    expiryTimeInMinutes=120,
    limits={"maxSpendAmount": {"value": "100.00", "currency": "USD"}},
    clientToken=str(uuid.uuid4()),
)
```

[보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/payments-security-best-practices.html)는 이 한도를 인프라 계층이 강제하므로 프롬프트 주입이나 모델의 비결정성으로 넘을 수 없다고 설명합니다. 같은 문서는 에이전트가 충전(funding) API에 접근할 수 없고, 지갑 키는 AWS나 개발자가 아니라 지갑 제공자가 보관한다고 적습니다. 팀은 `maxSpendAmount`를 작업에 필요한 최소 금액으로, 세션 만료는 짧게 잡으면 됩니다. 커머스 쪽은 구매자가 Payments가 호스팅하는 위젯에서 결제 의도(`PaymentIntent`)를 승인해야 진행되고, 승인은 15분 뒤 만료됩니다.

요금은 커머스 API가 무료이고(결제 대행사 수수료는 별도), 소액 결제는 지갑 제공자의 지갑 작업 수수료만 냅니다. Coinbase 지갑은 `CreateInstrument`와 `ProcessPayment`가 각각 1회로, Privy 지갑은 `ProcessPayment`만 1회로 셉니다([요금](https://aws.amazon.com/bedrock/agentcore/pricing/)). Coinbase 커넥터를 만들려면 AWS Marketplace 구독이 필수입니다. 자원 구매는 12개 리전, 커머스 수납은 버지니아 북부·오하이오·오리건·아일랜드·파리 5개 리전에서 제공되며 둘 다 서울에는 없습니다.

## 10. 모범 사례와 도입 순서: 플랫폼이 보장하는 것과 팀이 설계할 것

도입 전에 확인할 것은 서울 리전 제공 여부, 과금 단위, 보안 점검 항목입니다.

### 서울 리전에서 쓸 수 있는 모듈

아래 표는 [AgentCore 리전 표](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)와 각 기능 문서를 2026년 12월 16일 기준으로 대조한 결과입니다. 서울은 2026년 1월 Runtime과 도구로 시작해 지금은 핵심 모듈이 모두 들어와 있습니다.

| 모듈 | 서울 | 서울에서 확인할 점 |
|---|---|---|
| Harness | 제공 | 서비스 기본 모델 `global.anthropic.claude-opus-5`, CLI 기본 모델 `global.anthropic.claude-sonnet-5-5` |
| Runtime microVM(V1, V2 ARM64, V2 x86_64) | 제공 | 새 런타임은 V2가 기본(2026년 11월 발표) |
| Runtime Instances | 제공 | 2026년 11월 확장 리전에 포함 |
| Memory | 제공 | 추론 요청이 도쿄·오사카·뭄바이·싱가포르·시드니·멜버른으로 라우팅될 수 있음([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html)) |
| Gateway, Identity | 제공 | 시맨틱 도구 검색 포함 |
| Policy | 제공 | 정책 안의 Bedrock Guardrails 검사는 없음(서드파티 제공자는 있음), 자연어 작성은 지역 안 다른 리전에서 처리될 수 있음 |
| Code Interpreter, Browser | 제공 | VPC 모드 가용 영역 apne2-az1·az2·az3 |
| Observability | 제공 | 비용 가시성(프리뷰)은 미국 3개 리전만 |
| Evaluations, optimization | 제공 | 내장 평가기와 Insights는 전역 교차 리전 추론 |
| Web Search, Web Answer | 미제공 | Web Search는 도쿄에 있음(커넥터는 싱가포르에도 있음), Web Answer는 버지니아 북부만 |
| Managed Knowledge Base | 미제공 | 도쿄에 있음([리전](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-regions.html)) |
| AWS Agent Registry, Payments | 미제공 | Registry는 도쿄, Payments는 싱가포르·시드니에 있음 |

데이터는 서울에 저장되더라도 추론 입력과 출력은 서울 밖으로 나갈 수 있습니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html)). 추론까지 서울 안에서 끝내야 한다면 네 군데를 바꿔야 합니다.

- Evaluations: 앞에서 본 대로 내장 평가기 대신 사용자 정의 평가기를 써야 전역 교차 리전 추론을 피할 수 있습니다. Insights도 같은 방식으로 추론하고 문서에 있는 Insight 평가기는 `Builtin.FailureAnalysis` 하나뿐이므로, 서울 밖 처리를 피해야 하면 켜지 않습니다([Insights](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/insights.html)).
- Memory: 내장 전략의 추출 추론은 표의 아시아 태평양 리전으로 라우팅될 수 있습니다. 문서는 이를 원하지 않으면 내장 + 재정의 전략으로 모델을 직접 고르라고 안내합니다. Harness의 관리형 Memory는 추출 모델을 고를 수 없으므로, 이 경우 재정의 전략을 쓴 Memory를 따로 만들어 ARN으로 붙입니다.
- Policy: 자연어 정책 생성은 지역 안의 다른 리전에서 처리될 수 있으므로, 정책을 Cedar로 직접 씁니다.
- Harness: 모델을 비워 두면 서비스 기본값이 들어가므로 모델 ID를 명시합니다. 이 글의 예와 서비스 기본값이 쓰는 `global.` 추론 프로파일은 요청을 모든 상용 리전으로 라우팅하므로([전역 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)), 고른 모델 ID가 어느 리전에서 처리되는지 Bedrock 문서로 확인해야 합니다.

웹 검색과 관리형 지식 베이스가 필요하면 도쿄를 쓰거나 같은 기능을 Gateway 타깃으로 직접 붙여야 합니다.

### 과금 단위

AgentCore에는 모듈 전체를 묶는 요금이 없고 모듈마다 단위가 다릅니다. 단가는 [AgentCore 요금 페이지](https://aws.amazon.com/bedrock/agentcore/pricing/)의 값(2026-12-16)으로 각 모듈을 다룬 곳에 적었고, 여기서는 단위만 모읍니다. 이 페이지에는 리전 선택이 없어서 서울 단가가 같은지는 확인하지 못했습니다. 기존 런타임과 V2가 없는 리전이 쓰는 V1의 단가도 이 페이지에는 없습니다. 모델 토큰 비용은 모두 별도입니다.

| 모듈 | 과금 단위 |
|---|---|
| Runtime microVM V2(ARM, x86) | vCPU 시간, GB 시간(초 단위 실제 사용량, 확약 기준선은 더 낮은 단가) |
| Runtime Instances | EC2 인스턴스 시간과 관리 수수료(EC2 온디맨드 가격의 일정 비율) |
| Harness | 별도 요금 없음(쓰는 하위 모듈 요금) |
| Code Interpreter, Browser | vCPU 시간, GB 시간 |
| Gateway | 호출 수, 검색 호출 수, 색인한 도구 수 |
| Policy | 인가 요청 수 |
| Identity | 외부 자원용 토큰·API 키 요청 수(Runtime·Gateway 경유는 무료) |
| Memory 단기 | 수집·조회 GB, 저장 GB-월 |
| Memory 장기 | 레코드 수(전략 계열별 단가), 조회 수 |
| Observability | CloudWatch 요금 |
| Evaluations | 오케스트레이션 작업 수, 심판 모델 토큰 |
| Web Search, Web Answer | 질의 수(월 무료 구간 뒤), 도구 호출 수 |

다음은 글쓴이가 단가표만으로 계산한 예입니다. Gateway를 거치는 도구 호출 1,000회에 Policy 엔진을 붙이면 Gateway 호출료 0.005달러에 인가 요청 0.025달러가 더해져 0.03달러가 됩니다. 인가 비용이 호출료의 다섯 배입니다. Memory의 이벤트당 최소 과금 크기와 마찬가지로, 단가가 작아도 호출이 늘면 과금 단위에 따라 먼저 커지는 항목이 달라집니다.

Runtime 세션 하나도 같은 식으로 계산해 볼 수 있습니다. 역시 글쓴이가 앞에서 본 V2(ARM) 사용량 단가로 계산한 예이고, 세션이 10분 동안 평균 0.5 vCPU와 메모리 2 GB를 실제로 쓴다고 가정합니다. CPU는 600초 × 0.5 vCPU × 0.1276달러 ÷ 3,600 = 약 0.0106달러, 메모리는 600초 × 2 GB × 0.0169달러 ÷ 3,600 = 약 0.0056달러로 합계 약 0.0163달러이고, 세션 100만 개면 약 16,300달러입니다. 응답 뒤 유휴 타임아웃까지 기다리는 동안에도 V2는 120초 동안 쓰지 않은 메모리를 회수하므로, 응답 시점에 2 GB를 쓰고 있었다면 추가분은 그 120초분인 약 0.0011달러입니다(회수 뒤 남는 최소 메모리는 별도). 요금 페이지의 고객 지원 에이전트 예(10분 세션)가 세션당 약 0.0067달러로 더 싼 것은 10분 가운데 90%를 I/O 대기로 보고 CPU를 60초만 과금하기 때문입니다. 비용 차이는 대부분 CPU를 과금하는 시간에서 나옵니다.

### 보안 점검표

AWS 문서의 공유 책임 모델은 microVM 격리, 커널과 직접 배포 런타임의 패치, 네트워크 인프라를 AWS 몫으로 둡니다. 에이전트 코드와 의존성, IAM, 세션과 사용자의 대응, 입력 검증과 프롬프트 주입 방어, 네트워크 설정은 고객 몫입니다([Runtime 보안 모범 사례](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html)). Harness도 Runtime 위에서 돌며 호출자와 microVM 사이에 보안 계층을 더하지 않습니다. 아래 표는 문서에 적힌 권고와, 앞에서 본 동작에서 바로 따라 나오는 항목을 모은 것입니다.

| 점검 항목 | 플랫폼이 하는 일 | 팀이 할 일 |
|---|---|---|
| 실행 역할 | microVM 안의 MMDS로 역할 자격 증명 제공(2026년 6월 30일부터 MMDSv2 필수) | VM 안의 모든 코드가 쓸 수 있다는 전제의 최소 권한. CLI가 만든 역할은 계정의 모든 파운데이션 모델 호출을 허용하므로 운영 전에 교체 |
| 세션과 사용자 대응 | V2 microVM에서 사용자 신원이 있는 세션만 고정(pinning) | V1·Instances와 사용자 ID 헤더 없는 SigV4 호출은 백엔드에서 대응. 사용자 ID는 인증된 주체에서 도출 |
| 사용자 ID 위임 | `GetWorkloadAccessTokenForUserId`의 `userId`는 검증하지 않음 | JWT가 항상 있는 워크로드는 이 액션과 `InvokeAgentRuntimeForUser`를 명시적으로 거부 |
| Runtime 직접 호출 | Gateway 전용 호출 설정 제공(2026년 6월) | Gateway를 앞에 두고 직접 호출을 막아 정책·인터셉터 우회 차단 |
| 명령 실행 API | `InvokeAgentRuntimeCommand`와 대화형 셸 `InvokeAgentRuntimeCommandShell`은 같은 microVM 안에서만 실행([명령 실행 보안](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html#security-bp-command-execution)) | 호출 권한을 별도로 제한. Harness의 `allowedTools`로는 막히지 않고, `"*"`는 셸과 파일 쓰기 도구까지 허용 |
| 자격 증명 공급자 | 토큰 볼트는 받아 간 에이전트·사용자 조합에만 토큰 반환 | 같은 계정 안의 워크로드 신원과 공급자 사이 추가 바인딩이 없으므로 IAM으로 공급자 범위 제한 |
| 정책 모드 | 기본 거부와 forbid 우선, 가드레일 검사 실패 시 차단 | `UpdateGateway` 권한 하나로 `ENFORCE`를 `LOG_ONLY`로 바꿀 수 있으므로 이 권한을 신뢰 주체로 한정. Gateway 요청 한도는 일시 오류 때 허용 쪽으로 동작한다는 점도 감안 |
| Memory 범위 | 네임스페이스 조건 키 제공, CMK 암호화 선택 | 네임스페이스를 생략한 요청에는 `StringLike` 거부문이 적용되지 않으므로, 네임스페이스 키에 대한 `Null` 조건이 `true`인 요청을 거부(Deny). 이벤트 메타데이터는 CMK로 암호화되지 않으니 민감 정보 금지. 저장 전 입력 정제 |
| Code Interpreter 네트워크 | Sandbox 모드는 "limited external network access" | 앞에서 본 DNS 질의 문제 때문에 민감한 데이터는 VPC 모드에서 DNS 필터와 함께 처리 |
| 관찰 데이터 | 도구 로그에 요청·응답 페이로드 기록 | 로그 그룹 접근을 데이터 접근으로 관리, 에이전트 전용 로그 그룹 사용 |
| VPC 엔드포인트 | 데이터 플레인, 제어 플레인, Gateway 세 엔드포인트 | 엔드포인트 정책은 IAM 주체만 구분하고 OAuth 사용자는 구분하지 못함 |
| V2 스냅숏 | 헬스 체크를 처음 통과할 때 스냅숏 생성 | 난수 상태가 세션끼리 같으므로 비밀값은 핸들러 안에서 생성. 모듈 범위의 SDK 클라이언트는 스냅숏 이전 자격 증명을 쥐므로 핸들러 안에서 생성 |

조직 단위로 상한을 두려면 2026년 11월부터 지원하는 리소스 제어 정책(RCP)을 AgentCore 리소스에 걸 수 있습니다([릴리스 노트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/release-notes.html)).

### 도입 순서

아래 순서는 문서의 권고와 앞에서 본 의존 관계를 따른 것입니다. 평가와 실험이 스팬과 Gateway에 기대므로 계측과 Gateway를 일찍 둡니다.

1. Harness와 직접 짠 루프 중 하나를 고릅니다. 프레임워크 선택, 양방향 스트리밍, 그래프형 워크플로가 필요하면 Runtime에 직접 올립니다([비교](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-vs-runtime.html)). Harness를 쓰면 관리형 기본값이 바뀔 수 있으므로 모델, 시스템 프롬프트, `allowedTools`를 고정합니다([시작하기](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-get-started.html)).
2. AgentCore CLI로 배포합니다. starter toolkit은 폐기됐습니다. 운영 전에 배포 없이 프로젝트를 합성하는 `agentcore build`를 돌려 `agentcore/cdk/cdk.out/`의 CDK 템플릿을 검토하고 실행 역할을 최소 권한 역할로 바꿉니다.
3. 관찰부터 켭니다. Transaction Search를 활성화하고 스팬이 에이전트 전용 로그 그룹에 쌓이는지 확인합니다. 이 단계가 빠지면 평가와 A/B 테스트를 할 수 없습니다.
4. 인바운드 인증을 정합니다. 최종 사용자가 있으면 JWT 인증자의 검색 URL, 허용 audience·클라이언트·scope, 필수 클레임을 모두 채웁니다. 외부 API 자격 증명은 Identity의 공급자로 옮기고 IAM으로 범위를 좁힙니다.
5. 도구를 Gateway 뒤로 모으고 Policy를 붙입니다. 엔진은 Gateway에 `LOG_ONLY` 모드로 붙였다가 `ENFORCE`로 바꾸고, 정책의 `enforcementMode`도 `LOG_ONLY`로 만들어 결정을 모은 뒤 `ACTIVE`로 바꾸라는 것이 [API 문서](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreatePolicy.html)의 권고입니다. Runtime은 Gateway 전용 호출로 돌립니다.
6. Memory는 전략을 명시해 만듭니다. 전략이 없으면 장기 기억이 만들어지지 않고, 장기 기억 레코드는 기본적으로 만료되지 않으므로 보존 기간(최소 31일)을 정합니다. 필요하면 CMK를 지정합니다.
7. 배치 평가로 기준선을 잡고, 온라인 평가를 샘플링으로 켠 뒤, 바꿀 것이 생기면 A/B 테스트로 검증합니다.

### 문서끼리 다른 곳(2026-12-16 확인)

본문에서 다룬 것 말고도 문서끼리 어긋나는 곳이 있습니다. 코드를 짤 때는 API 참조와 각 기능 페이지를 기준으로 삼습니다.

- CDK: 릴리스 노트의 2026년 5월 항목은 Policy 하위 모듈이 아직 alpha라고 적지만, Policy는 2026년 9월 aws-cdk-lib 2.269.0에서 안정판이 됐고 alpha 패키지는 11월(2.278.0-alpha.0)에 폐기됐습니다([CDK 변경 기록](https://github.com/aws/aws-cdk/blob/v2.269.0/CHANGELOG.v2.md), [npm](https://www.npmjs.com/package/@aws-cdk/aws-bedrock-agentcore-alpha)).
- Harness `maxTokens`: `CreateHarness` API 참조는 한 호출 안의 모든 모델 호출을 합친 출력 토큰 상한, `InvokeHarness` API 참조는 반복(iteration)당 상한이라고 적습니다([CreateHarness](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateHarness.html), [InvokeHarness](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeHarness.html)).
- Harness 리전: GA 노트는 AgentCore를 지원하는 모든 리전에서 GA라고 적지만 리전 표에는 Harness가 없는 리전이 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html)).
- Harness의 Gateway 도구 키: 도구 문서와 CLI 예제는 `agentCoreGateway.gatewayArn`, GA 블로그의 예시 JSON은 `agentCoreGateway.arn`을 씁니다([도구](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-tools.html)).
- Gateway 속도 제한 API: 릴리스 노트는 `CreateRateLimit` 등으로, API 참조는 `CreateGatewayRateLimit`, `BatchPutGatewayRateLimits`로 적습니다([API 목록](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_Operations.html)).
- Runtime 세션 수명: microVMs 개요는 멈춘 상태를 "Terminated"라 부르고 유휴 15분과 최대 8시간을 고정값처럼 적지만, 수명주기 설정 문서대로 두 값 모두 바꿀 수 있습니다([microVMs](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-how-it-works.html), [수명주기 설정](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-lifecycle-settings.html)).
- Runtime CPU 아키텍처: Instances 문서의 비교표는 V2에 x86_64가 추가된 뒤에도 microVMs를 `arm64`로만 적습니다([Instances](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-instances-how-it-works.html)).
- Runtime 엔드포인트 예제: 버전 문서는 `update_agent_runtime_endpoint`를 데이터 플레인 클라이언트(`bedrock-agentcore`)로 부르고 `production-endpoint`, `v2.1`을 넣지만, API 참조에서 이 작업은 제어 플레인에 있고 엔드포인트 이름 패턴은 하이픈을 받지 않으며(`[a-zA-Z][a-zA-Z0-9_]{0,47}`) 버전은 숫자 문자열(`([1-9][0-9]{0,4})`)입니다([버전과 엔드포인트](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agent-runtime-versioning.html), [UpdateAgentRuntimeEndpoint](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_UpdateAgentRuntimeEndpoint.html)). 런타임 이름도 같은 패턴이라, 문서 예제의 `my-agent` 대신 이 글은 `my_agent`를 씁니다([CreateAgentRuntime](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntime.html)).
- Runtime VPC 예제: VPC 문서의 Python 예제는 `boto3.client('bedrock-agentcore')`의 `create_runtime(runtimeName=...)`을 쓰지만, API 참조의 작업은 제어 플레인의 `CreateAgentRuntime`(`agentRuntimeName`)입니다. 같은 페이지의 CLI 예제(`create-agent-runtime`)는 API와 맞습니다([VPC](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)).
- Browser 세션 시간 제한 기본값: 개발자 가이드는 900초, `StartBrowserSession` API 참조와 Python SDK는 3,600초라고 적고, 최대 8시간은 셋이 같습니다([기본 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-resource-session-management.html), [API 참조](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_StartBrowserSession.html)).
- Code Interpreter와 Browser의 격리: 세션 특성·기본 개념 페이지는 세션별 microVM, 개요 페이지는 "containerized environment"라고 씁니다([Code Interpreter 개요](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html)).
- Browser 네트워크: 기본 개념 페이지는 public 모드만 지원한다고 적지만 VPC 페이지에는 VPC 모드 브라우저 예시가 있습니다([기본 개념](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-resource-session-management.html), [VPC](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-vpc.html)).

### 플랫폼이 보장하는 것과 팀이 설계할 것

<a href="/assets/images/agentcore-harness-mapping.png" class="glightbox" data-gallery="agentcore-guide" data-glightbox="title: 요청 경로를 따라 본 플랫폼 보장과 그 한계(2026년 12월 기준)">
  <img src="/assets/images/agentcore-harness-mapping.png" alt="요청 경로 단계별로 플랫폼 보장과 그 한계를 정리한 그림. 1-2단계 인바운드와 세션에서는 세션마다 microVM을 격리하고, V2는 JWT나 사용자 ID 헤더로 사용자 신원을 보낸 세션만 고정한다. 사용자 ID 헤더 없는 SigV4, V1, Instances는 고정되지 않으므로 백엔드가 사용자와 세션을 대응시킨다. 3-4단계 에이전트 코드는 워크로드 액세스 토큰을 Runtime을 통해서만 받고, 토큰 볼트는 토큰을 받아 간 에이전트·사용자 조합에만 돌려준다. 그 대신 microVM 안의 모든 코드가 MMDS로 실행 역할을 읽으므로 최소 권한 역할과 자격 증명 공급자 범위 제한은 팀 몫이다. 5단계 도구 호출에서는 정책 엔진이 ENFORCE로 붙어 있을 때 tools/call을 기본 거부, forbid 우선으로 평가한다. 인터셉터가 응답을 바로 돌려주면 정책을 건너뛰고, LOG_ONLY는 호출을 통과시키며, 프롬프트와 리소스는 평가하지 않는다. 타깃 직접 호출 차단, UpdateGateway 권한 제한, 정책 작성은 팀이 맡는다. 6단계 Memory는 이벤트를 저장하고 설정한 전략으로만 장기 기억을 추출한다. 네임스페이스 키가 빠진 요청은 IAM의 Null 조건으로 거부하고 레코드 만료(최소 31일)를 정한다. 7단계에서는 스팬을 CloudWatch에 저장하고 평가기가 채점하지만, Transaction Search가 꺼져 있으면 평가와 A/B 테스트를 할 수 없다. 서울에서 내장 평가기를 쓰면 추론이 전역 교차 리전 추론으로 처리되고, 사용자 지정 평가기로는 피할 수 있다. 예시 요청 경로 밖에 따로 둔 Payments 행은 세션 지출 한도와 만료를 인프라가 강제하지만 한도 값은 팀이 작게 잡는다고 적는다. 아래 주석은 단계를 건너뛴 호출은 그 단계의 검사도 건너뛴다고 적는다.">
</a>

단계 번호는 앞의 요청 경로 그림과 같고, 맨 아래 Payments 행만 예시 요청 경로 밖의 모듈입니다.

글쓴이의 판단으로 정리하면 AgentCore는 에이전트 루프 바깥의 실행 격리, 신원, 도구 연결, 정책, 관찰을 서비스로 제공하고, Harness를 쓰면 루프까지 맡길 수 있습니다. 다만 그림의 보장은 모두 문서에 적힌 조건 안에서만 성립합니다.

AgentCore를 쓰면 인프라를 짓는 일은 줄지만, 권한 범위와 정책, 평가 기준은 여전히 팀이 정해야 합니다. 서울 리전에 있는 모듈만으로 에이전트를 운영하려면 Runtime이나 Harness, Gateway와 Policy, Identity, Memory, Observability로 시작해 최소 권한 역할, Gateway 전용 호출, `LOG_ONLY`로 시작하는 정책을 기본값으로 두는 구성을 권합니다. 웹 검색, 관리형 지식 베이스, Registry, Payments가 꼭 필요하다면 도쿄 같은 다른 리전을 함께 쓰는 구성까지 검토해야 합니다.

## 참고문헌

### 1. AgentCore 한눈에: 모듈 지도와 요청 하나의 경로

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

### 2. Runtime: 세션마다 microVM 하나, 코드가 지킬 계약은 포트와 헬스 체크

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

### 3. Harness: Runtime 안에서 도는 관리형 에이전트 루프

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

### 4. Identity: 사용자와 에이전트를 묶은 토큰으로 꺼내는 외부 자격 증명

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

### 5. Gateway와 Policy: 도구 호출을 한 관문으로 모으고 그 자리에서 판정하는 구조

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

### 6. Memory: 원본 이벤트와 비동기로 추출되는 장기 기억 레코드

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

### 7. 도구 모듈: 세션마다 격리되는 실행 도구와 Gateway로 붙는 검색 도구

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

### 8. 관찰·평가·최적화: CloudWatch에 쌓인 스팬에서 시작하는 개선 루프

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

### 9. Registry와 Payments: 승인 절차와 지출 한도를 서비스 쪽에 둔 두 모듈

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

### 10. 모범 사례와 도입 순서: 플랫폼이 보장하는 것과 팀이 설계할 것

- [Cross-region inference in Amazon Bedrock AgentCore Memory, Policy in Amazon Bedrock AgentCore, and AgentCore Evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/cross-region-inference.html) — AWS 문서
- [Global cross-Region inference - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html) — AWS 문서
- [AgentCore 개발자 가이드: Security best practices for AgentCore Runtime (command execution)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-security-best-practices.html#security-bp-command-execution) — AWS 문서
- [CreateHarness - Amazon Bedrock AgentCore Control Plane](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateHarness.html) — AWS 문서
- [InvokeHarness - Amazon Bedrock AgentCore Data Plane](https://docs.aws.amazon.com/bedrock-agentcore/latest/APIReference/API_InvokeHarness.html) — AWS 문서
- [AgentCore 제어 API 참조: CreateAgentRuntime](https://docs.aws.amazon.com/bedrock-agentcore-control/latest/APIReference/API_CreateAgentRuntime.html) — AWS 문서
- [AgentCore 개발자 가이드: Fundamentals](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/browser-resource-session-management.html) — AWS 문서
