---
layout: post
title: "AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)"
seo_title: "AI-Ready Data의 네 가지 축: AWS Glue·SageMaker·COA·AWS Context (파트 2)"
description: >-
  AWS Glue 비즈니스 컨텍스트, SageMaker Catalog, dbt MetricFlow on Redshift, Bedrock KB 정형 검색,
  Neptune, 오픈소스 COA, 관리형 AWS Context의 동작 원리와 보안·조합 기준을 정리합니다.
date: 2026-12-15 12:00:00
modified: 2026-12-20
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "Amazon-Neptune", "Amazon-Bedrock"]
cover: /assets/images/insights.jpg
redirect_from:
  - /insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html
  - /tech-guides/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 제품 기능과 리전 지원 현황은 2026년 12월 기준 공식 문서와 공개 저장소 기준으로 정리했습니다. 네 가지 축의 개념과 설계 원리는 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서, 지식 그래프와 GraphRAG 알고리즘·AWS 비정형 구현은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 다룹니다.*

## TL;DR

- AWS의 AI-Ready Data 생태계는 파트 1의 네 축을 따라 카탈로그(Glue 비즈니스 컨텍스트·SageMaker Catalog), 시맨틱·정형 질의(dbt MetricFlow on Redshift·Bedrock KB 정형 검색), 온톨로지·컨텍스트 그래프(오픈소스 COA·관리형 AWS Context), 그래프 저장소(Amazon Neptune)로 역할이 나뉩니다.
- 카탈로그 계층에서는 상위 서비스와의 연동 경로가 투자 순서를 가릅니다. AWS Glue 비즈니스 컨텍스트(2026년 11월 정식 출시, 서울 지원)는 용어집·폼·참조 링크를 새 자산 조회 API(`GetAsset`·`SearchAssets`)로 제공해 AWS Context로 직결되지만, 오픈소스 COA는 기술 스키마만 읽습니다.
- 결산 숫자처럼 매번 동일한 값이 나와야 하는 집계(Q1)는 엔진이 미리 정해 둔 SQL을 그대로 컴파일·실행하는 경로(Redshift 위의 dbt MetricFlow 또는 COA 거버넌스 지표 고정 실행)가 담당해야 합니다. Bedrock KB 정형 검색은 예시 쿼리를 참고 힌트로만 쓰고, AWS Context도 검증된 쿼리 재사용을 안내하지만 SQL 컴파일러 없이 LLM 에이전트가 질의 실행을 중개합니다.
- 온톨로지·컨텍스트 계층의 두 선택지는 설계 철학이 다릅니다. COA는 오픈소스 가상 지식 그래프(Ontop VKG)와 명시적 승인 절차를 직접 소유하고, AWS Context는 관리형 Neptune Analytics 위에 컨텍스트 그래프와 IAM Identity Center 신원 전달(TIP)을 결합하되 기본 정책이 다수 변경을 자동 게시하므로 Cedar 큐레이션 정책을 먼저 다듬어야 합니다.
- 실제 도입 후보를 가장 먼저 좁히는 조건은 서울 리전(`ap-northeast-2`) 지원 여부와 최종 사용자 신원 전달 방식입니다. 서울 완결 스택과 글로벌 3개 리전 관리형 스택을 구분해 설계해야 시행착오를 줄일 수 있습니다.

## 1. 네 가지 축 위에 올린 AWS 서비스 지도와 현재의 세 공백

[AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서는 자동차 보험사의 네 질문(Q1 지난 분기 지역별 지급 보험금 합계, Q2 기준 청구 `CL00044`와 정비업체·손해사정인이 같고 접수일 차이가 ±365일 이내인 청구 목록, Q3 약관상 보상 대상 판정, Q4 올해 사기 의심 청구의 반복 수법)을 통해 네 구성요소의 역할과 두 설계 기준을 정리했습니다.

이제 그 설계도를 실제 AWS 서비스와 오픈소스 도구에 올려 보겠습니다. AWS에는 데이터·AI 서비스가 워낙 많아 처음 접하면 카탈로그, 정형 질의, 온톨로지, 그래프 저장소 가운데 어느 서비스가 어느 책임을 맡는지 한눈에 들어오지 않습니다. 아래 지도는 2026년 12월 기준 핵심 구성요소만 추려 파트 1의 네 영역 위에 배치하고, 각 도구의 서울 리전 지원 여부까지 함께 정리한 큰 그림입니다.

<a href="/assets/images/aws-ai-ready-map.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 파트 1의 네 가지 축 위에 배치한 AWS AI-Ready Data 핵심 서비스 지도(2026년 12월 기준). 각 축의 담당 서비스와 서울 리전 지원 여부를 한눈에 비교했습니다">
  <img src="/assets/images/aws-ai-ready-map.png" alt="AWS AI-Ready Data 핵심 서비스를 4개 축으로 배치한 draw.io 아키텍처 지도. 1축 카탈로그·거버넌스에 AWS Glue Data Catalog(2026-11 GA, 서울 지원), SageMaker Catalog(DataZone 기반, 서울 지원), Lake Formation과 IAM Identity Center가 배치돼 있다. 2축 시맨틱·정형 질의에는 Redshift 위의 dbt MetricFlow와 Amazon Bedrock KB 정형 검색(서울 지원, 교차 리전 추론 주의)이 놓인다. 3축 온톨로지·컨텍스트 그래프에는 오픈소스 COA v0.4.0과 관리형 AWS Context(2026-12 GA, 3개 리전, 서울 미지원)가, 4축 그래프 저장소에는 Amazon Neptune Database/Analytics와 파트 3로 이어지는 Bedrock KB GraphRAG·graphrag-toolkit이 배치돼 있다." />
</a>

### 각 서비스를 읽는 두 가지 기준

파트 1에서 세운 두 기준을 AWS 서비스에도 그대로 적용합니다. 첫째는 **구축 시점의 검증 경계**입니다. 메타데이터나 온톨로지, 그래프를 미리 만들 때 LLM이 만든 초안을 사람이 검토하고 승인하는지, 아니면 검토 없이 바로 서빙 계층에 반영하는지 확인합니다. 둘째는 **질의 시점의 확률적 경계**입니다. 사용자가 질문을 던졌을 때 LLM이 SQL이나 SPARQL을 매번 새로 쓰는지, 아니면 사람이 선언해 둔 지표 정의를 엔진이 그대로 컴파일·실행하는지 구분합니다.

| 축 | 핵심 구성요소 | 구축 시점 검증 방식 | 질의 시점 실행 방식 |
|---|---|---|---|
| 1. 카탈로그 | AWS Glue 비즈니스 컨텍스트 | 자동 스키마 수집 + 사람이 용어집·폼·참조 링크 등록 | 메타데이터 조회 API 제공(직접 답 생성 없음) |
| 1. 카탈로그 | SageMaker Catalog (DataZone 기반) | AI 추천 메타데이터를 사람 승인 뒤 발행·구독 | 거버넌스 카탈로그 제공(Studio 내 에이전트 연계 가능) |
| 2. 시맨틱·정형 | dbt MetricFlow (Redshift 위) | 사람이 지표·차원·엔티티 YAML 선언 | 컴파일러가 고정 규칙으로 SQL 생성(에이전트는 지표 이름 선택) |
| 2. 시맨틱·정형 | Bedrock KB 정형 검색 | 사람이 테이블 설명과 참고 예시 쿼리(`curatedQueries`) 등록 | LLM이 매 질의마다 SQL 새로 생성·실행 |
| 3. 온톨로지·컨텍스트 | COA (오픈소스) | LLM 보강 뒤 사람 승인 → OWL·R2RML 생성·게시 | 거버넌스 지표 고정 실행부터 NL→SQL·Ontop·문서 검색까지 계층 라우팅 |
| 3. 온톨로지·컨텍스트 | AWS Context (관리형) | Glue 결정론적 수집 + 기본 정책이 다수 변경을 자동 게시(커스텀 Cedar로 통제) | 검증된 쿼리 재사용을 안내하나 SQL 컴파일러 없이 LLM 에이전트가 질의 중개 |
| 4. 그래프 저장소 | Amazon Neptune (DB / Analytics) | 전달받은 그래프 데이터 저장(자체 LLM 없음) | 전달받은 그래프 질의 실행(자체 LLM 없음) |

### 2026년 12월 기준, 관리형 AWS 서비스에 아직 비어 있는 세 자리

아키텍처를 설계하기 전에 현재 관리형 AWS 서비스만으로 채워지지 않는 공백 세 가지를 먼저 확인해 두면 불필요한 탐색을 크게 줄일 수 있습니다.

- **관리형 지표 컴파일러 부재:** 지표와 차원을 선언해 두면 다중 조인 집계 부풀림(팬 트랩·캐즘 트랩)을 차단하며 확정적으로 SQL을 컴파일하는 AWS 관리형 시맨틱 레이어 서비스는 아직 없습니다. AWS 빅데이터 블로그도 Amazon Redshift 위에 오픈소스 dbt MetricFlow를 직접 구성하는 패턴을 안내하며([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)), 상용 솔루션이 필요할 때는 Strategy Mosaic 같은 파트너 연동 사례를 제시합니다([AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/)).
- **관리형 Apache Ossie 지표 API 미지원:** 오픈소스 COA는 개방형 시맨틱 표준인 Apache Ossie 형식으로 지표를 가져오고 내보낼 수 있습니다([COA 저장소](https://github.com/aws/context-ontology-accelerator)). 반면 AWS Context는 기능 소개 페이지에 Ossie 지표 업로드가 언급돼 있지만([AWS Context 기능](https://aws.amazon.com/data/context/features/)), 2026년 12월 기준 공식 사용 설명서와 API 참조에는 대응 API가 아직 공개되지 않았습니다.
- **정식 출시(GA) 수준의 관리형 온톨로지·OWL 추론 서비스 부재:** AWS Context의 사용자 정의 온톨로지 기능은 아직 미리 보기 단계이며([AWS Context GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)), Amazon Neptune 공식 문서에는 내장 OWL 추론 기능이 기재돼 있지 않습니다.

이 세 공백을 염두에 두고 이제 네 영역을 아래에서 위로 차례대로 살펴보겠습니다.

## 2. 카탈로그와 거버넌스: AWS Glue 비즈니스 컨텍스트 vs SageMaker Catalog

에이전트가 사내 데이터에 접근할 때 가장 먼저 막히는 단계는 "어느 데이터베이스의 어떤 테이블이 최신 정본이고, `paid_date`와 `loss_date`가 각각 무슨 뜻인가"를 알아내는 일입니다. AWS에서 카탈로그와 거버넌스를 맡는 두 서비스는 AWS Glue Data Catalog(자동 검색·비즈니스 컨텍스트)와 Amazon SageMaker Unified Studio 안의 SageMaker Catalog(Amazon DataZone 기반)입니다. 두 서비스 모두 서울 리전(`ap-northeast-2`)을 지원하지만 설계 목적과 도입 무게, 상위 AI 서비스와의 연결 방식이 뚜렷하게 다릅니다.

<a href="/assets/images/aws-catalog-comparison.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Glue Data Catalog 비즈니스 컨텍스트(2026-11 GA)와 Amazon SageMaker Catalog(DataZone 기반)의 역할·API·상위 서비스 연동 비교(2026년 12월 기준)">
  <img src="/assets/images/aws-catalog-comparison.png" alt="왼쪽 AWS Glue Data Catalog(자동 검색 PutCatalogDiscovery, 용어집·메타데이터 폼·AI 참조 링크, GetAsset·SearchAssets API, glue:SendMetadata로 AWS Context 직결)와 오른쪽 Amazon SageMaker Catalog(DataZone 기반 도메인·프로젝트·발행과 구독 승인, OpenLineage 열 수준 계보, ML 모델·프롬프트 자산 포괄, COA가 DataZone 프로젝트를 만들지만 스캔 시 Glue GetTables만 읽는 연동 차이)를 비교한 draw.io 도식." />
</a>

### AWS Glue Data Catalog 비즈니스 컨텍스트: 에이전트 탐색에 맞춘 경량 카탈로그

AWS Glue Data Catalog는 본래 S3 데이터 레이크와 Athena·Redshift가 공유하는 기술 메타데이터(테이블·열·파티션) 저장소였습니다. 2026년 11월 29일 정식 출시된 **자동 검색과 비즈니스 컨텍스트(Discovery & Business Context)** 기능이 더해지면서, 별도 거버넌스 포털을 세우지 않고도 AI 에이전트가 읽을 수 있는 의미 카탈로그로 확장됐습니다([Glue 비즈니스 컨텍스트 개요](https://docs.aws.amazon.com/glue/latest/dg/catalog-discovery-business-context.html), [Glue 지원 리전](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html)).

- **계정 전역 자동 검색:** `aws-catalog:PutCatalogDiscovery`를 켜 두면 S3(S3 Tables·S3 Vectors 포함), Redshift, Athena뿐 아니라 RDS, Aurora, DynamoDB, Neptune, OpenSearch, SageMaker AI 등 계정 안의 다양한 데이터 자산을 자동으로 찾아 색인합니다([Glue 자동 검색](https://docs.aws.amazon.com/glue/latest/dg/catalog-auto-discovery.html)).
- **에이전트용 세 가지 의미 장치:** 기술 스키마 위에 비즈니스 용어집(Glossaries & Terms)으로 "지급 보험금 = `payment.paid_amount`" 같은 정의를 연결하고, 메타데이터 폼(Forms)으로 데이터 등급·결산 담당 팀·개인정보 포함 여부를 구조화하며, 참조 링크(Reference Links)로 S3나 위키에 있는 SQL 관행 가이드 문서를 테이블에 직접 묶어 둡니다([Glue 비즈니스 컨텍스트](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-context.html), [Glue 참조 링크](https://docs.aws.amazon.com/glue/latest/dg/catalog-reference-links.html)).
- **기존 API와의 분기점:** 개발자가 가장 먼저 챙겨야 할 점은 API 차이입니다. 기존 `GetTable`과 `GetTables`는 테이블·열 이름 같은 기술 스키마만 돌려주고 용어집·폼·참조 링크를 포함하지 않습니다. 에이전트가 비즈니스 컨텍스트를 읽으려면 새 `GetAsset` API를 쓰고, 자연어로 관련 테이블을 찾을 때는 의미 검색 API인 `SearchAssets`를 호출해야 합니다([Glue 의미 검색](https://docs.aws.amazon.com/glue/latest/dg/catalog-semantic-search.html)).

### Amazon SageMaker Catalog(DataZone 기반): 조직 간 발행·구독 거버넌스

**[Amazon SageMaker Unified Studio](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/what-is-sagemaker-unified-studio.html)** 안의 **SageMaker Catalog**는 Amazon DataZone을 바탕에 둔 전사 데이터·AI 거버넌스 카탈로그입니다([SageMaker Catalog 개요](https://aws.amazon.com/sagemaker/catalog/), [Amazon DataZone 개요](https://docs.aws.amazon.com/datazone/latest/userguide/what-is-datazone.html)). 계정 안 자산을 빠르게 색인하는 Glue와 달리, 생산자 팀과 소비자 팀이 도메인·프로젝트 단위로 데이터를 주고받는 조직 프로세스를 다루는 데 초점이 있습니다.

예를 들어 보험사 결산 팀이 정제한 `payment`와 `claim` 데이터 제품을 도메인 카탈로그에 발행(publish)하면 AI 개발 팀이 구독(subscribe)을 요청합니다. 데이터 오너가 승인하는 순간 AWS Lake Formation이나 Redshift의 테이블·열 권한이 자동으로 프로비저닝되고, 프로젝트와 카탈로그의 승인 규칙은 Cedar 정책으로 통제합니다. 여기에 [OpenLineage](https://openlineage.io/docs/spec/object-model/) 기반의 열 수준 자동 계보, 비즈니스 용어집 관리([SageMaker 용어집](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/manage-business-glossaries.html))와 생성형 AI 기반 메타데이터 설명 보강, 그리고 테이블뿐 아니라 ML 모델·피처 그룹·프롬프트까지 하나의 거버넌스 체계로 묶는 점이 강점입니다.

### 실무에서 중요한 선택 기준과 상위 서비스 연동 차이

| 비교 항목 | AWS Glue 비즈니스 컨텍스트 | SageMaker Catalog (DataZone 기반) |
|---|---|---|
| **도입 범위와 속도** | 계정 단위 즉시 활성화, 에이전트 스키마 연결에 최적화 | 도메인·프로젝트·승인 흐름 구성, 전사 부서 간 거버넌스에 적합 |
| **핵심 기능** | 다종 저장소 자동 검색, AI 참조 링크, `SearchAssets` 의미 검색 | 발행·구독 승인 연동(Lake Formation·Redshift), 열 수준 계보, ML·프롬프트 자산 |
| **AWS Context 연동** | 같은 Glue 연결로 테이블·용어집·폼·계보·참조 링크까지 직결(수집 역할에 `glue:SendMetadata` 필요) | 별도 연동 구성 필요 |
| **COA 연동** | 미연동(스캔 시 `GetTables`만 호출해 `GetAsset` 용어집·참조 링크 미수집) | 네임스페이스 생성 시 DataZone 프로젝트를 만들어 원천 범위 관리 |

이 연동 차이는 투자 순서를 정할 때 중요합니다. 장차 AWS Context를 염두에 둔다면 Glue 비즈니스 컨텍스트에 용어집과 참조 링크를 먼저 쌓아 두어야 그 작업이 그대로 컨텍스트 그래프로 이어집니다. 반대로 조직 간 데이터 구독 승인, 열 수준 계보, ML 모델 거버넌스가 핵심 요구사항이라면 SageMaker Catalog를 중심 카탈로그로 세우고, 에이전트의 경량 스키마 탐색과 참조 링크 용도로 Glue 비즈니스 컨텍스트를 함께 운용하는 구성이 실무에서 가장 자연스럽습니다.

## 3. 시맨틱 레이어와 정형 질의: dbt MetricFlow on Redshift vs Bedrock KB 정형 검색

카탈로그가 테이블의 뜻과 권한을 정리해 주었다면, 다음 단계는 질문에 맞는 정형 SQL을 만들어 숫자를 계산하는 일입니다. AWS 환경에서 핵심 선택지는 **Amazon Redshift 위의 오픈소스 dbt MetricFlow**와 **Amazon Bedrock Knowledge Bases 정형 검색(Structured Data Store)** 두 가지입니다. 두 도구의 차이는 "미리 선언한 지표 모델로 SQL을 컴파일하느냐", "매 질문마다 LLM이 SQL을 새로 작성하느냐"에 있습니다.

### Redshift 위의 dbt MetricFlow: 재무·결산 지표를 고정하는 컴파일러

앞서 확인했듯 AWS에는 관리형 지표 컴파일러 서비스가 없기 때문에, AWS 빅데이터 블로그에서도 Amazon Redshift 위에 오픈소스 dbt MetricFlow를 올리는 구성을 공식 패턴으로 소개합니다([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)).

보험사 Q1("지난 분기 지역별 지급 보험금 합계")을 이 구조로 처리하는 흐름은 세 단계로 나뉩니다.

1. **지표 모델 선언(구축 시점):** 데이터 팀이 `payment` 테이블의 `paid_amount` 합계(`total_paid_amount`), 기준 시간 열(`paid_date`), `claim` 테이블과의 조인 키(`claim_id`), 그리고 지역 차원(`claim__loss_region`)을 dbt YAML로 정의해 Git에서 코드 리뷰를 거칩니다.
2. **에이전트의 지표 선택(질의 시점):** 사용자가 자연어로 Q1을 물으면 에이전트(MCP 서버나 AgentCore 도구 연동)는 SQL을 직접 쓰지 않고 "지표 = `total_paid_amount`, 차원 = `claim__loss_region`, 기간 = `2026-07-01 ~ 2026-09-30`"이라는 구조화된 인자만 MetricFlow에 넘깁니다.
3. **확정적 SQL 컴파일·실행:** MetricFlow 컴파일러가 `payment`와 `claim`의 입도(grain)를 계산해 팬 트랩 없이 정확한 SQL을 생성하고, Redshift가 이를 실행해 숫자를 반환합니다.

에이전트가 질문 표현을 조금 다르게 받아들여도 컴파일러가 생성하는 조인과 집계 공식은 언제나 같습니다. 같은 분기 결산 숫자가 어제와 오늘 달라지면 안 되는 Q1 유형이라면, 현재 AWS 위에서 가장 재현성이 높은 선택지입니다.

### Amazon Bedrock KB 정형 검색: 빠른 관리형 NL→SQL과 세 가지 실무 제약

별도 시맨틱 모델링 팀 없이 기존 Redshift나 Glue Data Catalog 테이블에 자연어 질의를 빠르게 붙이고 싶을 때 쓰는 관리형 서비스가 **Amazon Bedrock Knowledge Bases 정형 검색**(`type: SQL`)입니다([정형 데이터 저장소 연결](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html)). 질의 엔진은 Amazon Redshift(Provisioned 또는 Serverless)를 쓰며 데이터 자체는 Redshift 내부 테이블이나 Glue Data Catalog 외부 테이블에 둘 수 있습니다.

동작 원리는 세 단계입니다. 먼저 동기화(`StartIngestionJob`)를 실행해 테이블·열 스키마 메타데이터를 지식 베이스에 적재합니다([스키마 동기화](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-data-source-structured-sync-ingest.html)). 이어서 호출하는 API에 따라 `GenerateQuery`는 생성된 SQL만 돌려주고, `Retrieve`는 Redshift에서 SQL을 실행한 결과 행을, `RetrieveAndGenerate`는 그 행을 바탕으로 자연어 답변까지 작성해 반환합니다.

LLM이 보험 도메인 용어를 헷갈리지 않도록 돕는 장치가 `QueryGenerationContext`입니다([QueryGenerationContext API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html)). 여기에 테이블·열 설명과 함께 대표적인 질문-SQL 짝(`curatedQueries`)을 예시로 등록해 둡니다([CuratedQuery API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html)). 예를 들어 보험사 Q1이라면 아래와 같은 형태로 기준 날짜 열(`paid_date`)과 표준 조인 패턴을 안내합니다(API 형식에 맞춘 작성 예시).

```json
{
  "tables": [
    {
      "name": "awsdatacatalog.insurance.payment",
      "description": "보험금 지급 내역. 분기별 지급 보험금은 paid_date 기준으로 집계한다",
      "columns": [
        { "name": "paid_date", "description": "실제 보험금 지급일. 지급액 기간 필터의 기준 열" }
      ]
    }
  ],
  "curatedQueries": [
    {
      "naturalLanguage": "지난 분기 지역별 지급 보험금 합계",
      "sql": "SELECT c.loss_region, SUM(p.paid_amount) AS total_paid_amount FROM awsdatacatalog.insurance.payment p JOIN awsdatacatalog.insurance.claim c ON p.claim_id = c.claim_id WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01' GROUP BY c.loss_region"
    }
  ]
}
```

다만 Bedrock KB 정형 검색을 운영에 투입하기 전에는 세 가지 구조적 특성을 반드시 고려해야 합니다.

- **예시 쿼리는 컴파일 규칙이 없는 '참고 힌트':** 엔진은 `curatedQueries`의 SQL을 그대로 실행하지 않고 LLM 프롬프트의 참고 예시로만 활용합니다. 공식 문서도 생성된 SQL이 매번 달라질 수 있으므로 검증을 권고하며, `INCLUDE`/`EXCLUDE` 목록 역시 보안 가드레일을 대신할 수 없습니다.
- **지식 베이스당 단일 인증 수단:** Redshift 실행 권한은 지식 베이스 하나에 IAM 서비스 역할, Redshift DB 사용자(Serverless 미지원), Secrets Manager 비밀 가운데 하나만 고정됩니다(Glue 테이블 조회는 IAM 역할 전용, [질의 엔진과 권한 설정](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)). 질문하는 사용자가 누구든 같은 자격으로 쿼리가 실행되므로 부서나 직급별로 접근 가능한 테이블이 다르다면 권한 등급마다 지식 베이스와 역할을 분리해야 합니다.
- **서울 리전의 자동 교차 리전 추론:** 서울을 포함한 주요 상용 리전에서 서비스를 생성할 수 있지만([지원 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html)), 2026년 5월 10일부터 정형 KB의 SQL 생성에는 교차 리전 추론이 자동으로 적용됩니다. 서울(`ap-northeast-2`)은 지역 한정 교차 리전 추론 대상이 아니므로, 원본 데이터는 서울 Redshift에 머물더라도 자연어 질문과 스키마 설명 프롬프트가 국외 리전에서 처리될 수 있습니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html)). 금융·공공 규제 환경이라면 이 프롬프트 이동 요건을 보안 팀과 미리 확인해야 합니다.

정리하면 **dbt MetricFlow는 숫자의 일관성이 생명인 공식 지표(Q1)를 컴파일러로 고정하는 도구**이고, **Bedrock KB 정형 검색은 탐색적 자연어 질의를 Redshift에 빠르게 붙이는 관리형 NL→SQL 도구**입니다. 공식 지표는 MetricFlow로 고정하고 임시·탐색적 정형 질의에 NL→SQL을 보조로 두어 역할을 나누는 편이 안전합니다.

## 4. 그래프 바닥층 Amazon Neptune: Database와 Analytics의 역할 분담과 설계 제약

온톨로지·컨텍스트 그래프와 지식 그래프·GraphRAG로 넘어가기 전에, AWS에서 이 두 영역의 바닥층을 구성하는 **Amazon Neptune**의 구조를 먼저 살펴보아야 합니다. Neptune 자체에는 LLM이 없지만, Neptune이 제공하는 두 엔진의 역할 분담과 물리적 제약이 그 위에 올라가는 COA, AWS Context, Bedrock KB GraphRAG의 설계를 직접 좌우하기 때문입니다.

Amazon Neptune은 성격이 다른 두 가지 엔진을 제공합니다. **Neptune Database**는 실시간 트랜잭션과 표준 온톨로지(RDF) 저장에 맞춘 클러스터형 그래프 DB이고, **Neptune Analytics**는 그래프 전체를 메모리에 올려 벡터 검색과 대규모 그래프 알고리즘을 고속으로 돌리는 분석 엔진입니다.

| 비교 항목 | Amazon Neptune Database | Amazon Neptune Analytics |
|---|---|---|
| **주 용도** | 표준 온톨로지(RDF) 저장, OLTP 그래프 조회 | 컨텍스트 그래프, GraphRAG, 인메모리 그래프 분석 |
| **데이터 모델과 질의어** | 속성 그래프 LPG(openCypher·Gremlin) + 트리플 RDF(SPARQL 1.1) | openCypher 전용(RDF 파일은 가져와 LPG로 질의) |
| **내장 벡터 인덱스** | 사용 설명서에 미기재(별도 OpenSearch 등과 병행) | 그래프당 1개의 고정 차원 벡터 인덱스 내장 |
| **IAM 접근 제어 단위** | 클러스터 단위(2026년 7월 태그 기반 접근 제어 TBAC 추가) | 그래프 단위(태그 조건 지원) |
| **과금·운영 모델** | 인스턴스 시간(또는 Serverless NCU), 스토리지·I/O | 프로비저닝 m-NCU(최소 16 m-NCU, 약 16 GB 메모리급) 또는 Graph Sessions(4·8 s-NCU) |
| **대표 상위 서비스** | COA | AWS Context, Bedrock KB GraphRAG |

*참고: [Neptune FAQ](https://aws.amazon.com/neptune/faqs/), [Neptune Analytics 질의](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html), [벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html), [IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [Neptune TBAC 발표](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac), [Neptune 요금](https://aws.amazon.com/neptune/pricing/).*

### 상위 아키텍처를 결정하는 세 가지 설계 제약

1. **데이터 모델 분리와 단일 벡터 인덱스:** Neptune Database는 한 클러스터에 RDF와 속성 그래프(LPG)를 함께 담을 수 있지만 두 모델 간 교차 질의는 불가능합니다. 그래서 COA는 온톨로지(RDF)와 문서 렉시컬 그래프(LPG)에 질의를 따로 보내 결과를 합칩니다. 반대로 Neptune Analytics는 openCypher와 벡터 검색을 한 엔진에서 처리하는 대신 그래프당 하나의 고정 차원 벡터 인덱스만 지원하므로([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)), 임베딩 모델 차원을 바꾸려면 그래프를 새로 만들어야 하고, RDF 데이터를 들여와도 언어 태그(`"청구"@ko`)는 비교·정렬에서 일반 문자열과 다르게 취급된다는 점에 유의해야 합니다([RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html)).
2. **클러스터·그래프 단위의 거친 IAM 경계:** Neptune의 데이터 평면 IAM 권한은 개별 노드 라벨이나 네임드 그래프가 아니라 클러스터(Database) 또는 그래프(Analytics) 단위로 작동합니다([IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html)). 따라서 부서나 고객사별로 엄격한 데이터 격리가 필요하다면 애플리케이션 레벨 필터에만 기대지 말고 그래프 자체를 분리해야 합니다. 상시 그래프는 최소 16 m-NCU(메모리 최적화 용량 단위, 약 16 GB 메모리급)부터 프로비저닝되지만, 간헐적으로 쓰는 테넌트 그래프라면 2026년 11월 출시된 **Neptune Graph Sessions**(4 또는 8 s-NCU 초 단위 과금, 유휴 시 자동 정지; 단, 2026년 12월 기준 서울 리전 미지원)가 상시 과금 부담을 크게 줄여 줍니다([그래프 유형 선택](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html), [Graph Sessions 동작](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html), [Neptune Analytics 한도·리전](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/analytics-limits.html)). 한편 관리형 Bedrock KB GraphRAG는 Neptune Analytics 그래프의 자동 확장을 지원하지 않으므로 프로비저닝 용량을 사전에 산정해야 합니다([Bedrock KB GraphRAG](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html)).
3. **내장 OWL 추론 기능 부재:** Neptune 공식 문서에는 RDFS·OWL 자동 추론 기능이 기재돼 있지 않습니다. 온톨로지 계층 추론이 필요하다면 두 패턴 가운데 하나를 고릅니다. 첫째는 COA처럼 **Ontop 가상 지식 그래프(VKG)**를 앞에 두어 OWL 2 QL 범위의 추론을 SPARQL→SQL 재작성 단계에서 처리하는 길이고([W3C OWL 2 QL](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL), [Ontop 핵심 개념](https://ontop-vkg.org/guide/concepts.html)), 둘째는 Neptune Streams와 Lambda로 변경분을 ECS 위의 **RDFox** 같은 외부 추론 엔진에 동기화해 새 사실을 물질화하는 길입니다([Neptune + RDFox 블로그](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/)).

즉 AWS에서 Neptune을 채택하면 그래프 저장·탐색·벡터 결합은 Neptune에 맡기고 온톨로지 추론·세밀한 사용자 권한·사람 승인 관문은 위 계층에서 별도로 설계해야 합니다. 바로 그 위 계층을 채우는 두 대표 해법이 오픈소스 COA와 관리형 AWS Context입니다.

## 5. 오픈소스 참조 구현 COA: 가상 지식 그래프와 계층 라우팅 원리

**[Context Ontology Accelerator(COA)](https://github.com/aws/context-ontology-accelerator)**는 AWS가 Apache-2.0 라이선스로 공개한 오픈소스 참조 구현(이 글 기준 v0.4.0)입니다. "데이터 레이크의 테이블에서 표준 온톨로지(OWL)·테이블-온톨로지 매핑(R2RML)·검증 규칙(SHACL)을 만들고 질문 성격에 따라 가장 안전한 실행 경로로 자동 분기한다"는 전 과정을 자사 AWS 계정에 직접 배포해 소유할 수 있게 설계됐습니다.

COA가 선택한 핵심 아키텍처는 파트 1에서 살펴본 **가상 지식 그래프(VKG / OBDA)**입니다. 수천만 건의 보험 청구 행을 그래프 DB로 복사해 이중 관리하는 대신, 온톨로지 스키마(T-Box)와 매핑 규칙만 유지하고 실제 질의가 들어오면 **Ontop 5.5.0**이 SPARQL을 SQL로 번역해 Amazon Athena에서 원본 테이블을 직접 조회합니다.

<a href="/assets/images/coa-architecture.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 구축 파이프라인과 서빙 아키텍처. 스키마 스캔·LLM 보강·사람 승인을 거쳐 OWL과 R2RML을 배포하고, 서빙 시 라우터가 질문 유형에 따라 다섯 경로로 분기합니다">
  <img src="/assets/images/coa-architecture.png" alt="COA v0.4.0의 구축 흐름(네임스페이스·태그 설정, Glue 스캔, LLM 보강, 데이터 담당자 승인, OWL·R2RML 생성, HermiT 검증과 버전 게시, Neptune·OpenSearch·Ontop 배포)과 서빙 흐름(라우터, Tier 1~3·Deep Reasoning·Hybrid, SQL 방화벽·Cedar, Ontop 5.5.0, Athena, 런타임 SHACL)을 AWS 공식 아이콘으로 정리한 draw.io 아키텍처 도식." />
</a>

*COA 공개 저장소([aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator), Apache-2.0)의 아키텍처 개념을 바탕으로 재구성했습니다.*

### 구축 원리: 스캔 → LLM 보강 → 사람 승인 → 결정론적 OWL·R2RML 컴파일

COA의 구축 과정은 LLM이 초안을 만들고 사람과 코드가 최종 산출물을 확정하는 2단 구조로 이해하면 쉽습니다.

1. **원천 스캔과 LLM 보강:** 먼저 Glue 데이터베이스와 S3 문서 버킷에 네임스페이스 태그를 붙여 수집 범위를 정합니다. 스캐너가 Glue 메타데이터와 Athena 표본 값을 읽어 오면, 보강 단계에서 LLM이 테이블·열 설명, 업무 동의어, 기본 키와 외래 키 후보를 초안으로 제안합니다.
2. **데이터 담당자 검토와 확정 컴파일:** 데이터 담당자가 초안을 검토해 수정·승인하면 그다음 온톨로지 생성은 LLM이 아니라 결정론적 코드가 맡습니다. 승인된 테이블은 `owl:Class`로, 열은 속성과 데이터 타입으로, 외래 키는 `owl:ObjectProperty`와 R2RML 조인 규칙으로 변환되며 공개 어휘(Schema.org)와의 그라운딩 후보 순위 매기기에만 LLM이 보조로 개입합니다.
3. **논리 검증과 배포:** 생성된 온톨로지는 HermiT 추론기로 논리 모순 여부를 검사한 뒤 사람 승인을 거쳐 S3 버전 스냅숏으로 게시됩니다. 배포 단계가 이 스냅숏을 Neptune Database 서빙 그래프, OpenSearch 개념 임베딩, 그리고 Ontop 5.5.0 컨테이너에 반영합니다. 문서 원천은 별도 경로로 `graphrag-toolkit` 기반 렉시컬 그래프를 구축합니다.

### 서빙 원리: 질문 성격에 따른 다섯 경로 분기

질문이 들어오면 COA 라우터는 먼저 코드로 등록된 공식 지표에 바로 일치하는지 확인하고, 해당하지 않으면 경량 LLM 분류기로 질문의 성격을 판별해 다섯 경로 가운데 하나로 보냅니다([COA 서빙 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md)). 모든 정형 SQL은 Athena 실행 직전에 SQL 방화벽과 Cedar 권한 검사를 거치며(`SELECT` 전용, 교차 네임스페이스 차단, Athena 실행 시 기본 `LIMIT 1000` 자동 부여; Tier 3·Deep Reasoning의 LLM 답변 합성에는 상위 20행만 전달되므로 숫자는 응답의 `queryUsed` SQL로 대조 가능), 실행 뒤에는 필요 시 런타임 SHACL 검증으로 결과 행의 업무 규칙 위반 여부를 확인합니다.

<a href="/assets/images/coa-question-routing.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 질문 라우팅과 다섯 서빙 경로. 코드 기반 빠른 경로와 LLM 분류기를 거쳐 Tier 1 거버넌스 지표, Tier 2 정형 질의(NL→SQL·Ontop), Tier 3 문서 검색, Deep Reasoning, Hybrid 경로로 분기합니다">
  <img src="/assets/images/coa-question-routing.png" alt="COA v0.4.0 질문 라우팅 draw.io 도식. 사용자 질문과 Cognito JWT가 라우터의 빠른 경로와 분류기를 지나 Tier 1 거버넌스 지표, Tier 2 정형 질의(NL→SQL 우선 및 Ontop 폴백), Tier 3 렉시컬 그래프 문서 검색, Deep Reasoning 다단계 추론, Hybrid(SQL 후보 추출 뒤 문서 예/아니오 검증과 코드 집계)로 분기하고 SQL 방화벽·Cedar, Ontop 5.5.0, Athena, 런타임 SHACL로 연결되는 흐름을 보여 준다." />
</a>

자동차 보험사의 네 질문이 COA 안에서 어떻게 흘러가는지 따라가 보면 다섯 경로의 역할 분담이 분명해집니다.

- **Q1 (지난 분기 지역별 지급 보험금 합계) → Tier 1 거버넌스 지표:** 이름·동의어와 SQL을 미리 등록해 둔 공식 지표 경로입니다. SQL에 `:start_date`·`:end_date` 같은 자리표시자를 선언하고 호출 시 `dimensions`와 `tierOverride: 1`을 함께 지정하면 LLM을 거치지 않고 저장된 SQL을 그대로 Athena에서 실행해 매번 동일한 결산 숫자를 돌려줍니다.
- **Q2 (`CL00044`와 같은 정비업체 `S07`·손해사정인 `AJ03`, ±365일 청구) → Tier 2 정형 질의(`nl_to_sql_first` / `ontop`):** 등록된 지표에 해당하지 않는 정형 관계 질문은 Tier 2로 들어옵니다. 기본 설정은 R2RML로 매핑된 스키마만 문맥에 넣어 NL→SQL을 시도하고 실패하거나 빈 결과가 나오면 NL→SPARQL로 질의를 작성해 Ontop이 SQL로 전개하는 가상 지식 그래프 경로로 보완합니다. 매핑되지 않은 개념은 문맥에서 빼므로 존재하지 않는 테이블을 억지로 조인하는 조용한 실패를 줄입니다.
- **Q3 (약관상 보상 대상 판정) → 정형 조건(SQL + 런타임 SHACL)과 Tier 3 약관 근거 결합:** 청구일·면허 상태 같은 정형 데이터 조건은 SQL과 Rules 저장소의 런타임 SHACL로 검사하고 비정형 약관 문구 해석은 Tier 3 문서 렉시컬 그래프에서 근거 문장을 찾아 인용합니다.
- **Q4 (올해 사기 의심 청구의 반복 수법) → Hybrid 또는 Deep Reasoning:** 정형 테이블 조건과 비정형 손해사정 메모를 함께 봐야 하는 질문입니다. `Hybrid` 경로는 먼저 SQL로 조건에 맞는 후보 청구 집합을 좁힌 뒤 각 후보에 연결된 메모를 LLM이 확인하고 최종 건수는 코드가 집계합니다. 여러 단계의 탐색과 종합 설명이 필요하면 `Deep Reasoning` 경로가 SQL 조회와 문서 검색을 오가며 답변을 합성합니다.

### COA 도입 전 꼭 확인해야 할 네 가지 설계 주의점

COA는 아키텍처가 잘 짜인 참조 구현이지만 실제 운영에 옮기기 전에는 네 가지 설계 특성을 정확히 이해하고 보완해야 합니다.

1. **테이블 승인 시 AI 추론 외래 키의 연쇄 승인(cascade) 주의:** COA에서는 승인 방식에 따라 AI가 추론한 외래 키(FK) 처리 결과가 달라집니다([COA 원천 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md)). 잘못된 외래 키를 막으려면 테이블을 승인하기 전에 AI 추론 외래 키 목록을 먼저 검토·거절한 뒤, 아래 차이를 구분해 승인해야 합니다.

   | 승인 작업 | `PENDING_REVIEW` 상태 AI 추론 FK | 이전에 거절한 열·추론 관계(FK 포함) | 실무 권장 절차 |
   |---|---|---|---|
   | **개별 테이블 승인** | 함께 승인됨 | 다시 승인으로 덮어씀 | 거절한 열·FK가 있는 테이블은 개별 재승인 금지 |
   | **원천 일괄 승인** | 함께 승인됨 | 거절 상태 유지 | FK 목록 먼저 검토·거절 → 원천 일괄 승인 실행 |

2. **런타임 SHACL(`pyshacl`)은 제안서의 `shapes.ttl`이 아니라 Rules 저장소에서 읽음:** 온톨로지 생성 단계에서 만들어진 `shapes.ttl`은 서빙 컨테이너로 자동 배포되지 않습니다. 질의 결과 행을 실제로 파이썬 SHACL 검증기(`pyshacl`)로 검사·차단하려면 COA의 **Rules 저장소**를 통해 비즈니스 규칙을 등록·게시해야 하며([COA 규칙 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md)), 차단 모드를 켤 때는 검사를 건너뛰는 Tier 1 거버넌스 지표와의 상호작용도 함께 설정해야 합니다.
3. **Glue 비즈니스 컨텍스트와의 단절:** 앞에서 확인한 Glue 스캔 제약과 마찬가지로 COA는 네임스페이스 관리에 DataZone 프로젝트를 생성하면서도 스캔 단계에서 Glue `GetTables`만 호출합니다. Glue 비즈니스 컨텍스트(`GetAsset`)에 적어 둔 용어집과 참조 링크가 자동으로 들어오지 않으므로 카탈로그 자산 재활용 계획을 미리 세워야 합니다.
4. **직접 배포·운영 부담과 상시 유휴 비용:** 총 17개 CDK 스택을 직접 배포하고 유지해야 하며, 공식 가이드 기준 기본 구성(Neptune Database, OpenSearch Serverless OCU, ECS/Fargate·Ontop 컨테이너, NAT 게이트웨이 등 상시 기동 인프라)은 질의가 없는 유휴 상태에서도 us-east-1 온디맨드 정가(2026년 10월 기준)로 월 약 1,600달러 수준의 고정 비용이 발생합니다([COA 시작 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md)).

## 6. 관리형 컨텍스트 그래프 AWS Context: 구축, 큐레이션 정책, 접근 제어

COA처럼 17개 스택을 직접 배포하고 상시 유휴 비용을 감당하기 어려운 조직을 위해 AWS가 2026년 12월 1일 정식 출시(GA)한 관리형 서비스가 **AWS Context**입니다([AWS Context GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)). 계정 안에 **Agent Context**를 생성하면 그 뒤에 관리형 Amazon Neptune Analytics 그래프가 자동으로 연결되어, 데이터 카탈로그·검증된 쿼리·데이터 사전·온톨로지·문서 지식을 하나의 컨텍스트 그래프로 통합해 줍니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html), [Neptune 연동](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html)). 다만 2026년 12월 기준 지원 리전은 버지니아 북부(`us-east-1`), 오리건(`us-west-2`), 아일랜드(`eu-west-1`) 세 곳이며 서울 리전은 아직 지원하지 않습니다([지원 리전](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html)).

<a href="/assets/images/aws-context-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 관리형 AWS Context의 구축, 변경 세트·Cedar 큐레이션 정책, AgenticRetrieve 질의 및 호출 측 ExecuteSql 검증 흐름(2026년 12월 기준)">
  <img src="/assets/images/aws-context-flow.png" alt="AWS Context의 구축과 질의 흐름을 정리한 draw.io 도식. 상단 구축 영역에서는 Glue Data Catalog(비즈니스 컨텍스트 포함), 검증된 쿼리·데이터 사전·온톨로지 가져오기, Bedrock 관리형 KB 문서가 변경 세트와 Cedar 큐레이션 정책을 거쳐 기본 자동 게시 경로와 사람 검토 대기열(온톨로지 그라운딩·추적 분석)로 나뉘어 관리형 Neptune Analytics 그래프에 반영된다. 하단 질의 영역에서는 MCP/SDK 호출이 AgenticRetrieve와 원천 실행을 거친 뒤, Glue 원천에서 반환된 sourceQuery를 ExecuteSql로 재실행해 숫자를 검증하는 흐름을 보여 준다." />
</a>

### 구축과 큐레이션 원리: 내장 Data 온톨로지와 변경 세트

AWS Context가 보험사 데이터를 하나의 컨텍스트 그래프로 엮어 내는 과정은 세 단계로 동작합니다.

1. **다중 원천 수집과 내장 Data 온톨로지:** Glue Data Catalog를 연결하면 테이블·열 스키마뿐 아니라 Glue 비즈니스 컨텍스트에 등록해 둔 용어집·폼·계보·참조 링크까지 LLM 없이 확정적으로 가져옵니다([Glue 원천 연동](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html), [Glue 비즈니스 컨텍스트 연동](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html)). 단, 수집 역할에 `glue:SendMetadata` 권한이 빠지면 오류 없이 0건만 수집되므로 최초 동기화 직후 테이블 수를 반드시 대조해야 합니다. 여기에 분석가가 검증된 쿼리(질문-SQL 짝), 데이터 사전, 사용자 정의 OWL 온톨로지(미리 보기)를 올리고 필요하면 Bedrock 관리형 KB를 연결해 비정형 약관·메모 문서에서 엔티티와 관계를 추출합니다(문서 권한은 수집 시점 **ACL 복사본**으로 반영되므로 원천 권한이 회수되면 재동기화가 필요합니다, [비정형 원천](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html)). 미리 보기 기능으로 외부 시맨틱 뷰(Snowflake Horizon·Databricks Unity Catalog) 연동과 변경 세트 바깥에서 계정 수준 초안을 만드는 문서 유도 온톨로지(Document-Induced Ontology, 사람 게시 필요)도 제공합니다. 이렇게 들어온 자산은 내장 Data 온톨로지의 `Concept`, `Metric`, `ValidSql`, `joinsTo` 같은 노드와 관계로 정리되고([Data 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html)), 사용자 정의 온톨로지를 올리면 테이블·열을 도메인 개념에 잇는 `MAPPED_TO` 그라운딩 제안이 생성됩니다([그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html)).
2. **변경 세트와 Cedar 큐레이션 정책:** 컨텍스트 그래프에 들어오는 모든 변경은 변경 세트(Change Set)로 묶이고 Cedar로 작성한 큐레이션 정책이 이 변경을 곧장 게시할지 사람 검토 대기열로 보낼지 판정합니다([큐레이션 정책](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html), [출처·신뢰도 검토](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html)). (이 Cedar 정책은 컨텍스트 그래프 변경 승인을 제어하는 규칙으로, SageMaker Catalog의 구독 승인 Cedar나 COA의 SQL 테이블 접근 제어 Cedar와는 적용 계층이 다릅니다.)
3. **에이전트 질의(`AgenticRetrieve`)와 `ExecuteSql` 재검증:** 사용자가 MCP나 SDK로 질문하면 `AgenticRetrieve`가 컨텍스트 그래프를 탐색해 관련 테이블, 비즈니스 용어, 검증된 쿼리, 조인 경로, 온톨로지 지침을 모은 뒤 SQL을 생성·실행하고 근거 인용(`citations`)과 함께 답변을 돌려줍니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html), [AgenticRetrieve 개요](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html)). 이때 **`AgenticRetrieve`가 답변 합성에 읽어 들이는 결과는 최대 50행으로 제한**되므로, 보험사 Q2(56건)나 Q4(116건)처럼 50행을 넘는 전수 목록이나 정확한 숫자가 필요한 업무라면 응답에 담긴 실행 SQL(`sourceQuery`)을 꺼내 Glue 원천에 `ExecuteSql`로 직접 재실행해 전체 결과 행을 대조해야 합니다([ExecuteSql 가이드](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html)).

### 운영 전 반드시 다듬어야 할 네 가지 설계 특성

관리형 서비스인 만큼 편리하지만 기본 설정 그대로 운영에 들어가면 예상치 못한 지점에서 통제력이 약해집니다. 다음 네 가지는 생성 첫날부터 설계에 반영해야 합니다.

1. **기본 큐레이션 정책은 다수 활동을 '즉시 자동 게시':** AWS Context의 기본 정책에서 사람 검토를 거치는 활동은 `ONTOLOGY_GROUNDING`(테이블-온톨로지 매핑 제안, **14일 내 미검토 시 자동 거절**)과 `TRACE_ANALYSIS`(대화 피드백 학습 제안, 미리 보기) 두 가지뿐입니다. Glue 메타데이터 수집뿐 아니라 LLM이 문서에서 뽑아낸 엔티티(`DATA_SOURCE_EXTRACTION`), 파일 가져오기, 원천 간 엔티티 해소 병합(`ENTITY_RESOLUTION`), 직접 수정(`DIRECT_MODIFICATION`)은 기본 정책에서 검토 없이 곧장 게시됩니다([GetChangeSet API](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html), [CreateCurationPolicy API](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html)). 커스텀 `curationPolicyIds`를 지정하면 기본 정책이 통째로 대체되므로, 비정형 문서 추출과 파일 가져오기를 사람 검토로 돌릴 때는 아래처럼 기존 `ONTOLOGY_GROUNDING`·`TRACE_ANALYSIS` 규칙까지 함께 포함해야 합니다(필요 시 `ENTITY_RESOLUTION`·`DIRECT_MODIFICATION`도 추가, [CreateAgentContext API](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html)).

   ```text
   forbid (
     principal,
     action == AWS::Context::Action::"PublishChangeSet",
     resource is AWS::Context::ChangeSet
   )
   when {
     resource has generatedBy &&
     (resource.generatedBy == AWS::Context::Activity::"ONTOLOGY_GROUNDING" ||
      resource.generatedBy == AWS::Context::Activity::"TRACE_ANALYSIS" ||
      resource.generatedBy == AWS::Context::Activity::"DATA_SOURCE_EXTRACTION" ||
      resource.generatedBy == AWS::Context::Activity::"IMPORT_VERIFIED_QUERIES_TASK" ||
      resource.generatedBy == AWS::Context::Activity::"IMPORT_DATA_DICTIONARY_TASK" ||
      resource.generatedBy == AWS::Context::Activity::"IMPORT_ONTOLOGY_TASK")
   };
   ```

2. **SHACL과 OWL 제약은 프롬프트 안내문으로 전달:** COA의 Rules 저장소처럼 질의 결과 행을 코드로 차단하는 대신, AWS Context는 온톨로지에 적힌 업무 규칙과 SHACL 제약을 에이전트가 참고할 지침 문장으로 풀어 프롬프트에 제공합니다([사용자 정의 온톨로지 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html), [업무 규칙 보존](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html)). 따라서 엄격한 규제 판정(Q3)의 최종 차단막은 애플리케이션이나 SQL 제약에 두어야 합니다.
3. **SQL 컴파일러 없는 에이전트 중개 실행:** 공식 문서는 등록된 지표 공식과 검증된 쿼리(`ValidSql`)를 그대로 재사용하도록 안내하지만([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)), dbt MetricFlow나 COA Tier 1 같은 확정 코드 컴파일러 없이 LLM 에이전트가 질의 생성·선택을 중개합니다. 재무 집계처럼 오차가 허용되지 않는 경로에서는 응답의 `sourceQuery`를 `ExecuteSql`로 대조하거나 dbt MetricFlow로 분리하는 전략이 필요합니다.
4. **신원 전달 모델 고정과 MCP 쓰기 권한 분리:** 데이터 원천에 연결할 때 최종 사용자 신원을 전달할지(IAM Identity Center의 **Trusted Identity Propagation, TIP**), 아니면 공유 데이터 접근 역할을 쓸지 처음 연결 생성 시점에 고정되며 나중에 바꿀 수 없습니다([접근 제어 동작](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)). 또한 AWS Context MCP 서버는 조회 도구와 함께 변경 세트 생성·승인 같은 쓰기 도구도 함께 노출하므로([MCP 서버](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html), [MCP 인증](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)), 프롬프트 지시문이 아니라 에이전트 IAM 역할에서 검색 전용 권한만 허용하고 쓰기·승인 권한은 큐레이터 역할로 분리해야 안전합니다. 과금은 컨텍스트 수집·질의 작업량 기준인 **agent unit**당 0.04달러 체계이며, Glue 정형 원천의 그래프 저장 비용은 무료입니다([AWS Context 요금](https://aws.amazon.com/data/context/pricing/)).

## 7. 신원 전달과 보안 경계: 권한 없는 사용자가 Q1을 물었을 때

데이터 거버넌스에서 가장 흔한 사고는 "원래 지급 테이블을 볼 수 없는 직원이 AI 챗봇을 통해 간접적으로 지급 금액을 조회하는 권한 상승"입니다. 지급 테이블 조회 권한이 없는 보험사 영업 사원이 Q1을 물었을 때, AWS의 세 가지 신원 전달 경로가 권한 경계를 어디에 두는지 비교해 보면 차이가 분명합니다.

<a href="/assets/images/identity-path.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 지급 테이블 권한이 없는 영업 사원이 Q1을 물었을 때 세 신원 전달 경로의 동작 차이. 공유 서비스 역할은 행이 노출되고, COA는 시맨틱 레이어 안에서 차단하며, AWS Context + TIP는 데이터 엔진에서 원시 SQL까지 차단합니다">
  <img src="/assets/images/identity-path.png" alt="지급 테이블 권한이 없는 영업 사원의 Q1 질의를 세 경로로 비교한 draw.io 도식. 1경로 공유 서비스 역할(Bedrock KB 정형 검색 등)은 데이터 엔진이 공유 역할만 보아 지급 행을 그대로 반환하고, 2경로 COA는 Cognito JWT로 SQL 방화벽과 Cedar에서 Athena 실행 전에 payment 접근을 차단하지만 직접 Athena IAM 권한이 있으면 우회 가능하며, 3경로 AWS Context + IAM Identity Center TIP는 Lake Formation과 데이터 엔진이 최종 사용자 신원으로 원시 SQL 실행 자체를 차단한다." />
</a>

- **공유 서비스 역할(Bedrock KB 정형 검색, 앱 역할 기반 AWS Context):** 데이터 엔진에는 앱의 공유 역할만 전달됩니다. 사내 공용 공개 지표처럼 모든 사용자가 같은 데이터를 봐도 되는 영역에만 쓰고, 부서별 민감 데이터가 섞여 있다면 권한 등급별로 지식 베이스나 엔드포인트를 분리해야 합니다.
- **애플리케이션 방화벽 + 공유 실행 역할(COA):** Cognito JWT를 받아 SQL 방화벽과 Cedar 정책이 허용 테이블·거부 열을 검사해 Athena 실행 전에 차단합니다. 다만 실제 Athena 실행은 공유 런타임 역할을 쓰므로 호출자에게 직접 Athena IAM 권한이 열려 있지 않도록 잠그고, 모든 조회가 반드시 COA 방화벽 경로를 통과하는지 제한 역할로 검증해야 합니다.
- **엔진 수준 신원 전달(AWS Context + IAM Identity Center TIP):** 사용자의 신원이 세션 끝까지 전달되어 Lake Formation과 데이터 엔진 자체가 테이블·행·열 권한을 강제합니다. 연결 생성 시 신원 모델이 고정되며 신원 전달에 실패하면 `AgenticRetrieve`는 해당 원천을 건너뛰고 사유를 알리는 반면 `ExecuteSql`은 즉시 실패합니다. 사용자별 권한 격리가 엄격한 환경에 가장 안전하며, 2026년 12월 기준 AWS Context 지원 3개 리전에서만 쓸 수 있습니다.

## 8. 조합 선택, 리전별 참조 스택, 그리고 4단계 도입 순서

권한 경계를 확정했다면 남은 결정은 **① 오픈소스 COA와 관리형 AWS Context 가운데 무엇을 고를지**, **② 서울 리전 제약에 맞는 참조 스택은 무엇인지**, **③ 어떤 순서로 단계 도입할지** 세 가지입니다.

### COA vs AWS Context 설계 철학 비교

온톨로지·컨텍스트 계층의 두 선택지인 COA와 AWS Context는 어느 한쪽이 일방적으로 우월하지 않고 **직접 통제·표준 소유**와 **관리형 운영·신원 전달** 사이의 트레이드오프 관계입니다.

| 비교 축 | 오픈소스 COA | 관리형 AWS Context (GA) |
|---|---|---|
| **운영·비용 구조** | 17개 CDK 스택 직접 배포·관리, 유휴 시 월 약 1,600달러 수준 고정비 | 서버리스 관리형, agent unit당 0.04달러(Glue 정형 그래프 저장 무료) |
| **온톨로지·표준 소유** | OWL·R2RML·SHACL 파일과 Ontop VKG를 직접 소유·버전 관리 | 내장 Data 온톨로지 + OWL 업로드(미리 보기), 환경 간 내보내기 미지원 |
| **Q1 확정 실행 여부** | 자리표시자 + `tierOverride: 1`로 LLM 없이 저장 SQL 직접 실행 가능 | SQL 컴파일러 없음(검증된 쿼리 재사용을 안내하나 에이전트 중개 실행, `ExecuteSql`로 대조) |
| **결과 행 상한** | Athena 기본 `LIMIT 1000` 자동 부여 | `AgenticRetrieve` 최대 50행(전수 행은 `ExecuteSql` 재실행 필요) |
| **SHACL 업무 규칙** | Rules 저장소에 게시한 규칙을 런타임 코드(`pyshacl`)로 검사·차단 | 프롬프트 안내문으로만 전달(코드 차단 없음) |
| **기본 승인 관문** | 데이터 담당자 승인 후 온톨로지 생성·게시(단, 개별 테이블 승인 시 거절한 열·FK 연쇄 승인 주의) | 기본 정책이 문서 추출·가져오기·엔티티 해소를 자동 게시(커스텀 Cedar로 보강; 그라운딩 14일 내 미검토 시 자동 거절) |
| **Glue 비즈니스 컨텍스트** | `GetTables`만 읽어 용어집·참조 링크 미연동 | `glue:SendMetadata`로 용어집·폼·계보·참조 링크 직결 |
| **최종 사용자 신원 전달** | Cognito JWT → SQL 방화벽·Cedar(Athena는 공유 역할) | IAM Identity Center TIP로 데이터 엔진 수준 권한 강제 |
| **리전 지원(2026-12)** | 직접 배포(사용하는 Bedrock 모델·리전 제약 따름) | `us-east-1`, `us-west-2`, `eu-west-1` 3개 리전(서울 미지원) |

두 도구 사이에 자동 마이그레이션 경로가 없다는 점도 기억해야 합니다. COA의 OWL 파일은 AWS Context에 올릴 수 있지만 R2RML 매핑과 Ossie 지표 가져오기 API가 없고, 반대로 AWS Context에서 COA로 내보내는 기능도 아직 제공되지 않습니다([승격과 내보내기](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html)).

### 서울 리전 완결 스택 vs 글로벌 3개 리전 관리형 스택

현업에서는 리전 요건에 따라 아래 두 표준 스택 가운데 하나를 먼저 고르고 세부 도구를 맞추는 편이 실용적입니다.

<a href="/assets/images/aws-rollout-stacks.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 리전 요건에 따라 나뉘는 두 가지 AWS AI-Ready Data 실전 조합. 서울 리전 완결 스택(왼쪽)과 글로벌 3개 리전 관리형 AWS Context 스택(오른쪽)의 계층별 구성을 비교했습니다">
  <img src="/assets/images/aws-rollout-stacks.png" alt="왼쪽 서울 리전(ap-northeast-2) 완결 스택(1축 Glue 비즈니스 컨텍스트 + SageMaker Catalog, 2축 Redshift 위 dbt MetricFlow, 3축 COA 직접 배포, 4축 Neptune DB/Analytics + graphrag-toolkit)과 오른쪽 글로벌 3개 리전(us-east-1, us-west-2, eu-west-1) 관리형 스택(1축 Glue 비즈니스 컨텍스트 직결, 2축 핵심 결산용 dbt MetricFlow + 탐색용 AWS Context, 3축 AWS Context + 커스텀 Cedar 큐레이션 정책 + IAM Identity Center TIP, 4축 관리형 Neptune Analytics + Bedrock KB)을 나란히 비교한 draw.io 아키텍처 도식." />
</a>

- **서울 리전(`ap-northeast-2`) 완결이 필수일 때:** AWS Context와 Bedrock KB GraphRAG는 후보에서 빠집니다. 카탈로그는 SageMaker Catalog(전사 발행·구독 거버넌스)와 Glue 비즈니스 컨텍스트(에이전트 탐색·참조 링크)로 세우고, 핵심 결산 지표(Q1)는 Redshift 위의 dbt MetricFlow로 고정합니다. 정형 관계와 규칙(Q2·Q3)은 승인된 조인 뷰·고정 SQL API로 먼저 열고 표준 OWL·R2RML 기반 가상 지식 그래프가 꼭 필요할 때 COA 직접 배포를 검토합니다. 비정형 문서 경로(Q4)는 서울에서 동작하는 오픈소스 `graphrag-toolkit`을 Neptune 위에 올려 결합합니다. (Bedrock KB 정형 검색을 보조로 쓸 때는 앞서 확인한 서울 자동 교차 리전 추론 요건을 먼저 점검합니다.)
- **글로벌 3개 리전(`us-east-1`, `us-west-2`, `eu-west-1`)을 쓸 수 있고 운영 인력이 적을 때:** Glue 비즈니스 컨텍스트 → AWS Context + IAM Identity Center TIP 조합이 가장 빠르게 통합 컨텍스트 그래프를 세우는 길입니다. 단, 첫날부터 문서 추출과 파일 가져오기를 사람 검토로 돌리는 Cedar 큐레이션 정책을 적용하고, 재무·결산 숫자가 걸린 Q1 경로는 `ExecuteSql` 결과 대조 또는 dbt MetricFlow 분리를 함께 설계합니다.

### 보험사 네 질문(Q1~Q4) 최종 매핑과 4단계 도입 순서

| 질문 유형(보험 예제) | 요구되는 보장 | 권장 AWS 조합 | 실무 주의점 |
|---|---|---|---|
| **Q1 집계** (지역별 지급 보험금) | 합의 지표를 엔진이 확정 계산 | Redshift 위 dbt MetricFlow 또는 COA Tier 1 고정 지표 | Bedrock KB는 SQL 새로 생성, AWS Context도 SQL 컴파일러 없음(`ExecuteSql` 대조 필요) |
| **Q2 관계** (같은 정비업체·손해사정인, ±365일 청구) | 외래 키 기준 누락 없는 전수 조회 | COA R2RML+Ontop 또는 승인된 고정 조인 SQL | 메모 전용 연결은 별도 추출·사람 검토 테이블로 분리 |
| **Q3 규칙 판정** (약관상 보상 대상 여부) | 데이터 조건 확정 검사 + 약관 근거 인용 | SQL 조건 검사·COA Rules 런타임 SHACL + 문서 근거 검색 | AWS Context SHACL은 프롬프트 안내문, 최종 약관 해석은 사람 판정 |
| **Q4 전체 요약** (사기 의심 반복 수법) | 조건별 전체 모집단 필터 + 일관된 집계 | SQL 선행 필터 + 문서 분류·감사 파이프라인 + SQL 집계 | 순위 기반 문서 검색(GraphRAG)만으로 건수·비율 집계 금지 |

한 번에 네 영역을 모두 구축하려 들면 카탈로그와 지표가 정리되기 전에 온톨로지와 그래프만 복잡해집니다. 가장 실패가 적은 도입 순서는 네 단계입니다.

1. **1단계(카탈로그 + Q1 공식 지표 고정):** Glue 비즈니스 컨텍스트 또는 SageMaker Catalog로 핵심 테이블의 용어·소유자·계보를 정리하고 가장 중요한 결산 지표(Q1)를 dbt MetricFlow나 고정 SQL 지표로 먼저 완성합니다.
2. **2단계(신원 전달 검증 + Q2 정형 관계 확장):** PoC 첫 주에 권한 없는 사용자 계정으로 신원 전달 경로를 검증한 뒤, 승인된 외래 키 기반 조인이나 Ontop VKG로 Q2 테이블 관계 질의를 엽니다.
3. **3단계(Q3 데이터 규칙과 약관 근거 분리):** 데이터로 판정할 수 있는 조건은 SQL과 런타임 SHACL에 맡기고 비정형 약관 문구는 출처 인용 중심의 검색 경로로 분리합니다.
4. **4단계(SQL 선행 필터 + Q4 비정형 문서 결합):** 정형 SQL로 대상 문서 모집단을 먼저 좁힌 뒤 비정형 문서 추출과 GraphRAG를 붙여 숨은 단서와 반복 패턴을 발굴합니다.

2026년 12월 현재 AWS의 AI-Ready Data 생태계는 빠르게 성숙하고 있지만, **도구를 고르기 전에 "어디까지를 확정 실행으로 묶고, 어디에 사람 승인 관문과 최종 사용자 권한 경계를 둘 것인가"를 먼저 결정하는 원칙**은 변하지 않습니다. 이제 네 번째 축의 비정형 세계인 지식 그래프·Graph DB 기초, 대표 GraphRAG 알고리즘과 통제 벤치마크, 그리고 AWS의 Bedrock KB GraphRAG와 `graphrag-toolkit` 원리는 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 살펴보겠습니다.

## 참고문헌

*여러 장에서 재인용된 문헌은 처음 등장한 장에 한 번만 수록했습니다.*

### 1. 네 가지 축 위에 올린 AWS 서비스 지도와 현재의 세 공백

- [Define metrics once and keep them correct with the dbt Semantic Layer on Amazon Redshift](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/) — AWS Big Data Blog
- [Build a semantic layer for agentic AI on AWS with Strategy Mosaic and Amazon Bedrock AgentCore](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/) — AWS Machine Learning Blog
- [GitHub, aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator) — GitHub
- [AWS Context features](https://aws.amazon.com/data/context/features/) — AWS
- [AWS Context is now generally available](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available) — AWS

### 2. 카탈로그와 거버넌스: AWS Glue 비즈니스 컨텍스트 vs SageMaker Catalog

- [AWS Glue Data Catalog discovery and business context](https://docs.aws.amazon.com/glue/latest/dg/catalog-discovery-business-context.html) — AWS 문서
- [AWS Glue Data Catalog supported regions](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html) — AWS 문서
- [AWS Glue Data Catalog auto-discovery](https://docs.aws.amazon.com/glue/latest/dg/catalog-auto-discovery.html) — AWS 문서
- [AWS Glue Data Catalog business context](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-context.html) — AWS 문서
- [AWS Glue Data Catalog reference links for AI agents](https://docs.aws.amazon.com/glue/latest/dg/catalog-reference-links.html) — AWS 문서
- [AWS Glue Data Catalog semantic search](https://docs.aws.amazon.com/glue/latest/dg/catalog-semantic-search.html) — AWS 문서
- [What is Amazon SageMaker Unified Studio?](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/what-is-sagemaker-unified-studio.html) — AWS 문서
- [Amazon SageMaker Catalog](https://aws.amazon.com/sagemaker/catalog/) — AWS
- [What is Amazon DataZone?](https://docs.aws.amazon.com/datazone/latest/userguide/what-is-datazone.html) — AWS 문서
- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/) — OpenLineage
- [Manage business glossaries in Amazon SageMaker Unified Studio](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/manage-business-glossaries.html) — AWS 문서

### 3. 시맨틱 레이어와 정형 질의: dbt MetricFlow on Redshift vs Bedrock KB 정형 검색

- [Create a knowledge base by connecting to a structured data store](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html) — AWS 문서
- [Sync and ingest structured data into your Amazon Bedrock knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-data-source-structured-sync-ingest.html) — AWS 문서
- [QueryGenerationContext API Reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html) — AWS 문서
- [CuratedQuery API Reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html) — AWS 문서
- [Set up your query engine and permissions for structured knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html) — AWS 문서
- [Supported models and Regions for Amazon Bedrock knowledge bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html) — AWS 문서
- [Cross-region inference for knowledge bases with structured data store](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html) — AWS 문서

### 4. 그래프 바닥층 Amazon Neptune: Database와 Analytics의 역할 분담과 설계 제약

- [Amazon Neptune FAQs](https://aws.amazon.com/neptune/faqs/) — AWS
- [Querying Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html) — AWS 문서
- [Vector indexing in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [IAM resource types for accessing data in Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html) — AWS 문서
- [Amazon Neptune now supports tag-based access control for IAM](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac) — AWS
- [Amazon Neptune Pricing](https://aws.amazon.com/neptune/pricing/) — AWS
- [Using RDF data in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html) — AWS 문서
- [Creating custom IAM policy statements to access data in Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html) — AWS 문서
- [Choosing a graph type: provisioned graphs and Neptune Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html) — AWS 문서
- [How Neptune Graph Sessions work](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서
- [Neptune Analytics limits and supported Regions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/analytics-limits.html) — AWS 문서
- [Build a knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서
- [W3C OWL 2 Profiles — OWL 2 QL](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL) — W3C
- [Ontop Concepts](https://ontop-vkg.org/guide/concepts.html) — Ontop
- [Use semantic reasoning to infer new facts from your RDF graph by integrating RDFox with Amazon Neptune](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/) — AWS Database Blog

### 5. 오픈소스 참조 구현 COA: 가상 지식 그래프와 계층 라우팅 원리

- [COA serve guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md) — GitHub
- [COA sources guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md) — GitHub
- [COA rules guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md) — GitHub
- [COA getting-started guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md) — GitHub

### 6. 관리형 컨텍스트 그래프 AWS Context: 구축, 큐레이션 정책, 접근 제어

- [AWS Context key resources](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html) — AWS 문서
- [Amazon Neptune Analytics - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html) — AWS 문서
- [AWS Context supported regions](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html) — AWS 문서
- [Glue Data Catalog source in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html) — AWS 문서
- [Glue business context in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html) — AWS 문서
- [Unstructured sources in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html) — AWS 문서
- [Data ontology in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html) — AWS 문서
- [How ontology grounding works](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html) — AWS 문서
- [Retrieval instructions and curation policies in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html) — AWS 문서
- [Review confidence and provenance in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html) — AWS 문서
- [How AWS Context answers questions over structured data](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html) — AWS 문서
- [Agentic retrieval in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html) — AWS 문서
- [Query tables with ExecuteSql](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html) — AWS 문서
- [GetChangeSet API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html) — AWS 문서
- [CreateCurationPolicy API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html) — AWS 문서
- [CreateAgentContext API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html) — AWS 문서
- [Agentic retrieval with custom ontology](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html) — AWS 문서
- [Business rules preserved in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html) — AWS 문서
- [How access controls apply when AWS Context queries data](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html) — AWS 문서
- [AWS Context MCP server](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html) — AWS 문서
- [Authentication and identity for MCP](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html) — AWS 문서
- [AWS Context Pricing](https://aws.amazon.com/data/context/pricing/) — AWS

### 8. 조합 선택, 리전별 참조 스택, 그리고 4단계 도입 순서

- [Promote, export, and import in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html) — AWS 문서
