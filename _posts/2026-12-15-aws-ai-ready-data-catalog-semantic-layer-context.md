---
layout: post
title: "AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)"
seo_title: "AI-Ready Data의 네 가지 축: AWS Glue·SageMaker·COA·AWS Context (파트 2)"
description: >-
  AWS Glue 비즈니스 컨텍스트, SageMaker Catalog, Bedrock KB 정형 검색, dbt MetricFlow,
  Neptune, COA v0.4.0, AWS Context가 구축과 질의 어디서 LLM에 판단을 맡기는지 공식 문서와 고정 커밋 코드로 해부합니다.
date: 2026-12-15 12:00:00
modified: 2026-12-20
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "Amazon-Neptune", "Amazon-Bedrock"]
cover: /assets/images/insights.jpg
redirect_from:
  - /insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html
  - /tech-guides/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 제품 사실은 2026년 12월 15~20일 기준 공식 문서와 고정 커밋 코드로 확인했습니다. 이론과 네 가지 축의 설계 원칙은 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서, Bedrock KB GraphRAG와 `graphrag-toolkit`(`lexical-graph`·`BYOKG-RAG`)의 내부 구현은 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 따로 다룹니다.*

## TL;DR

- AWS의 AI-Ready Data 구성요소는 파트 1의 네 축을 따라 카탈로그(Glue 비즈니스 컨텍스트·SageMaker Catalog), 시맨틱·정형 질의(dbt MetricFlow·Bedrock KB 정형 검색·AWS Quick Topics), 온톨로지·컨텍스트 그래프(COA v0.4.0·AWS Context), 그래프 저장소(Amazon Neptune)로 배치됩니다.
- 카탈로그 계층에는 실무에서 자주 놓치는 서비스 간 연동 공백이 있습니다. AWS Glue Data Catalog 비즈니스 컨텍스트(2026-11 GA, 서울 지원)는 `GetTable`이 아니라 `GetAsset`·`SearchAssets`로만 읽히고 AWS Context로 바로 이어지지만, COA v0.4.0은 DataZone 프로젝트를 만들면서도 스캔 시 Glue `GetTables`만 불러 Glue 비즈니스 컨텍스트를 가져오지 않습니다.
- 숫자가 매번 같아야 하는 집계(Q1)는 사람이 정해 둔 SQL을 엔진이 그대로 실행하는 경로(Redshift 위의 dbt MetricFlow, 또는 자리표시자 차원과 `tierOverride: 1`로 고정한 COA 거버넌스 지표)로 보내야 합니다. AWS Context의 검증된 쿼리와 Bedrock KB 정형 검색의 예시 질의(`curatedQueries`)는 참고 정의·힌트일 뿐 실행 SQL은 매번 LLM이 새로 씁니다.
- 사람이 초안을 승인하는 관문도 제품마다 다릅니다. COA는 담당자가 카탈로그를 승인한 뒤 코드로 OWL·R2RML·SHACL을 만들고 다시 제안 승인을 거쳐 게시하지만, 같은 원천의 AI 추론 외래 키는 테이블 승인 시 함께 통과합니다. AWS Context는 기본 큐레이션 정책에서 그라운딩·추적 분석 제안만 검토로 돌리고, 가져오기·문서 추출·엔티티 해소 병합·직접 수정은 검토 없이 곧장 게시합니다.
- 최종 사용자 신원 전달과 서울 리전 지원이 실제 후보를 크게 좁힙니다. AWS Context는 IAM Identity Center의 TIP(Trusted Identity Propagation) 세션으로 엔진 수준 권한을 강제하지만 2026년 12월 기준 서울에 없고, Bedrock KB 정형 검색은 서울에서 동작하지만 교차 리전 추론이 자동으로 켜지며 지식 베이스당 단일 인증 수단을 씁니다.

## 1. 네 가지 축으로 본 AWS AI-Ready Data 지도와 두 경계

[AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서는 자동차 보험사 예제로 카탈로그·시맨틱 레이어·온톨로지·지식 그래프 네 축과 두 설계 기준(검증 여부, 구축·질의 시점의 확률적 경계)을 세웠습니다.

이제 그 기준을 실제 AWS 서비스와 오픈 소스 구현에 대입해 보겠습니다. 아래 지도는 AWS의 주요 구성요소를 파트 1의 네 영역 위에 배치하고, 각 도구에서 LLM 판단이 어디서 끝나는지와 서울 리전(`ap-northeast-2`) 지원 여부를 한 장에 모았습니다.

<a href="/assets/images/aws-ai-ready-map.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 파트 1의 네 가지 축 위에 배치한 AWS AI-Ready Data 아키텍처 지도(2026년 12월 기준, 문서와 고정 커밋 코드 확인). 각 구성요소의 구축·질의 시점 판단 주체와 서울 리전 지원 여부를 함께 표시했습니다">
  <img src="/assets/images/aws-ai-ready-map.png" alt="AWS AI-Ready Data 구성요소를 4개 축으로 나눈 draw.io 아키텍처 지도. 1축 카탈로그·거버넌스에 AWS Glue Data Catalog(2026-11 GA, 서울 지원), SageMaker Unified Studio/Catalog(DataZone 기반, 서울 지원), Lake Formation과 IAM Identity Center가 놓이고, 2축 시맨틱·정형 질의에 Redshift 위의 dbt MetricFlow, Bedrock KB 정형 검색(서울 자동 교차 리전 추론), AWS Quick Topics(서울 에이전트 꺼짐)가 놓인다. 3축 온톨로지·컨텍스트 그래프에는 COA v0.4.0과 AWS Context(2026-12-01 GA, 서울 미지원)가, 4축 그래프 저장소·비정형 GraphRAG 브리지에는 Amazon Neptune Database/Analytics(4가지 물리 제약)와 별도 가이드로 연결되는 Bedrock KB GraphRAG·graphrag-toolkit이 배치돼 있다." />
</a>

### 이 글의 두 눈금과 핵심 용어 다섯 가지

각 도구를 비교할 때는 파트 1과 똑같은 두 눈금을 씁니다. **구축 시점 경계**는 지식을 미리 만들 때 LLM이 마지막으로 개입하는 지점(사람 검토 앞인지, 구축의 맨 끝인지)이고, **질의 시점 경계**는 질문 시 LLM 판단이 답의 숫자·목록·판정·근거를 마지막으로 바꿀 수 있는 지점(없음, SQL 작성 직후, 최종 답변 뒤)입니다.

본문에서 반복되는 실무 용어 다섯 가지를 먼저 정리해 둡니다.

- **NL→SQL:** LLM이 자연어 질문을 SQL로 변환해 데이터베이스에서 실행합니다.
- **거버넌스 지표(COA):** COA에 이름, 동의어, SQL을 미리 등록해 두는 공식 지표입니다. 이름·동의어가 맞고(오타는 문자열 유사도 0.88 이상, [metric_resolver.py:362](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362)) 추가 조건이 없거나 차원을 명시하고 관련 문서도 없을 때 LLM 없이 곧장 실행되는 길을 빠른 경로라 부릅니다.
- **검증된 쿼리(AWS Context):** 분석가가 AWS Context에 올려 두는 질문-SQL 짝입니다. 에이전트가 참고하는 기준 정의이지만, COA 빠른 경로처럼 코드가 그대로 실행해 주지는 않습니다.
- **그라운딩(grounding):** 테이블 개념을 다른 어휘에 잇는 작업입니다. COA는 Schema.org 같은 공개 어휘에 잇고, AWS Context는 사용자가 올린 온톨로지에 잇습니다.
- **Deep Reasoning(COA):** 에이전트가 계획을 세워 SQL 조회와 문서 검색을 여러 번 오간 뒤 최종 답을 합성하는 경로입니다.

문서와 고정 커밋 코드로 확인한 각 구성요소의 두 경계는 아래 표와 같습니다(2026년 12월 기준).

| 축 | 구성요소 | 구축 시점 경계 | 질의 시점 경계 |
|---|---|---|---|
| 1. 카탈로그 | Glue Data Catalog 비즈니스 컨텍스트 | 없음(자동 수집 + 사람이 쓴 용어집·폼·참조 링크) | 없음(자체 답이 없으므로 읽는 에이전트 쪽) |
| 1. 카탈로그 | SageMaker Catalog (DataZone 기반) | AI 추천 메타데이터는 사람 승인 앞(발행·구독 거버넌스) | Studio 내 Amazon Q/Data Agent 사용 시 답변 뒤 |
| 2. 시맨틱·정형 | dbt MetricFlow (Redshift) | 없음(사람이 쓴 지표 YAML) | 컴파일러 자체에는 없음(이름 선택 에이전트 뒤) |
| 2. 시맨틱·정형 | Bedrock KB 정형 검색 | 없음(사람이 쓴 설명과 예시 질의 최대 10개) | `Retrieve`는 SQL 작성 직후, `RetrieveAndGenerate`는 답변 뒤 |
| 2. 시맨틱·정형 | AWS Quick Topics | 없음(사람이 정한 관계와 지시문) | 채팅 에이전트가 SQL 작성 직후(답 문장 포함 시 답변 뒤) |
| 3. 온톨로지·컨텍스트 | COA v0.4.0 | LLM 보강·Schema.org 그라운딩은 검토 앞(문서 추출은 구축 끝) | Tier 1 빠른 경로 없음 / Tier 2 마지막 SQL 뒤 / Tier 3·Deep Reasoning 답변 뒤 / hybrid 마지막 확인 뒤 |
| 3. 온톨로지·컨텍스트 | AWS Context (GA) | Glue 수집은 결정적; 가져오기·추출·엔티티 해소·직접 수정은 기본 자동 게시; 그라운딩·추적 분석만 검토 앞 | 답변 뒤(검증된 쿼리 선택과 실행 SQL 작성 모두 에이전트 몫) |
| 4. 그래프 저장소 | Amazon Neptune (DB / Analytics) | 없음(받은 데이터 저장) | 없음(받은 질의 실행) |

### 2026년 12월 기준, AWS에 아직 비어 있는 세 자리

도구를 조합하기 전에 관리형 서비스로 채워지지 않은 공백 세 가지를 먼저 확인해야 합니다.

- **관리형 지표 컴파일러 부재:** 지표를 선언하면 결정적으로 SQL을 컴파일해 주는 관리형 AWS 서비스는 아직 없습니다. AWS 빅데이터 블로그도 Redshift 위에 오픈 소스 dbt MetricFlow를 직접 구성하고([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)), 상용 연동은 Strategy Mosaic 같은 파트너 사례로 안내합니다([AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/)).
- **관리형 Apache Ossie 미지원:** 오픈 소스 COA v0.4.0은 Ossie 0.2 형식으로 지표를 가져오고 내보내지만([metrics.md:432-435](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/metrics.md#L432-L435)), AWS Context 기능 페이지의 "Upload Ossie files into a unified metrics store" 문구([기능 페이지](https://aws.amazon.com/data/context/features/))에 대응하는 API 작업은 2026년 12월 기준 사용 설명서와 API 참조에 없습니다.
- **GA 수준의 온톨로지·추론 서비스 부재:** AWS Context 온톨로지는 미리 보기 상태이고([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)), Amazon Neptune 사용 설명서에는 내장 OWL 추론 기능이 기재돼 있지 않습니다.

이 글도 파트 1과 똑같은 자동차 보험사 데이터와 네 질문(Q1 지난 분기 지역별 지급 보험금 합계, Q2 기준 청구 `CL00044`와 정비업체·손해사정인이 같고 접수일 차이 ±365일 이내인 청구, Q3 약관상 보상 대상 판정, Q4 올해 사기 의심 청구의 반복 수법)으로 각 도구의 내부 동작을 점검합니다. (비정형 문서용 Bedrock KB GraphRAG와 `graphrag-toolkit`의 내부 해부는 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 별도로 다룹니다.)

## 2. 카탈로그·거버넌스 계층: AWS Glue 비즈니스 컨텍스트 vs SageMaker Catalog

앞에서 살펴본 것처럼 에이전트가 가장 먼저 실패하는 구간은 테이블 탐색과 스키마 연결입니다. AWS에서 이 첫 번째 영역을 담당하는 서비스는 **AWS Glue Data Catalog(자동 검색·비즈니스 컨텍스트)**와 **Amazon SageMaker Unified Studio의 SageMaker Catalog(DataZone 기반)** 두 서비스입니다. 둘 다 서울 리전(`ap-northeast-2`)에서 쓸 수 있지만, 거버넌스 모델과 API, 그리고 COA·AWS Context와의 연결 방식이 크게 다릅니다.

<a href="/assets/images/aws-catalog-comparison.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Glue Data Catalog 비즈니스 컨텍스트(2026-11 GA)와 Amazon SageMaker Catalog(DataZone 기반)의 구조·API·소비자 이음매 비교(2026년 12월 기준)">
  <img src="/assets/images/aws-catalog-comparison.png" alt="왼쪽 AWS Glue Data Catalog(자동 검색 PutCatalogDiscovery, 용어집·폼·AI 참조 링크, GetTable 대신 GetAsset·SearchAssets API, glue:SendMetadata로 AWS Context 직결)와 오른쪽 Amazon SageMaker Unified Studio / SageMaker Catalog(DataZone 기반 도메인·프로젝트·구독 승인, OpenLineage 열 수준 계보, AI 메타데이터 추천, ML 모델·프롬프트 자산, COA가 DataZone 프로젝트를 만들면서도 Glue GetTables로 스캔하는 이음매)를 비교한 draw.io 도식." />
</a>

### AWS Glue Data Catalog 비즈니스 컨텍스트(2026-11 GA): 가벼운 에이전트용 카탈로그

AWS Glue Data Catalog는 오랫동안 기술 메타데이터(테이블·열·파티션) 저장소였지만, 2026년 11월 29일 정식 출시된 **자동 검색과 비즈니스 컨텍스트(Discovery & Business Context)** 기능으로 AI 에이전트용 의미 카탈로그로 확장됐습니다([Glue Discovery & Business Context](https://docs.aws.amazon.com/glue/latest/dg/catalog-discovery-business-context.html)). 서울 리전을 포함한 지원 리전에서 바로 켤 수 있습니다([Glue 지원 리전](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html)).

- **자동 검색(`PutCatalogDiscovery`, `GetCatalogDiscovery`):** S3(S3 Tables·S3 Vectors 포함), Glue, Redshift, Athena, RDS, Aurora, DynamoDB, DocumentDB, Keyspaces, Neptune, ElastiCache, Timestream, MSK, Kinesis, Firehose, OpenSearch, SageMaker AI까지 계정 안의 데이터 자산을 자동으로 색인합니다(운영 DB 계열은 AWS Resource Explorer 연동, [Glue 자동 검색](https://docs.aws.amazon.com/glue/latest/dg/catalog-auto-discovery.html)).
- **세 가지 비즈니스 컨텍스트([Glue 비즈니스 컨텍스트](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-context.html)):**
  1. **용어집과 용어(Glossaries & Terms):** `CreateGlossary`, `CreateGlossaryTerm`, `AssociateGlossaryTerms`로 업무 용어집(이름 1~256자, 설명 최대 2,048자)과 용어(이름 1~256자, 짧은 설명 최대 1,024자·긴 설명 최대 4,096자)를 만들고 테이블·열에 연결합니다([Glue 용어집](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-glossaries.html)).
  2. **메타데이터 폼(Forms):** `PutFormType`, `PutAttachment`로 데이터 등급, 결산 소유 부서, PII 여부 같은 구조화 필드를 붙입니다.
  3. **AI 에이전트용 참조 링크(Reference Links):** 이전 미리 보기의 "skill assets"가 정식 명칭으로 바뀐 기능으로, `amazon::ReferenceLink`를 `catalog::RelatedTo` 관계로 테이블에 걸어 S3 Markdown 가이드나 Git·위키의 SQL 관행 문서를 에이전트가 찾아 읽게 합니다([Glue 참조 링크](https://docs.aws.amazon.com/glue/latest/dg/catalog-reference-links.html)).
- **개발자가 반드시 알아야 할 API 분기점:** 기존 Glue `GetTable`·`GetTables` API는 기술 스키마만 돌려주고 용어집·폼·참조 링크를 반환하지 않습니다. 비즈니스 컨텍스트를 읽으려면 새 **`GetAsset`**을 써야 하고, 자연어 기반 의미 검색에는 **`SearchAssets`**(`SearchText` 1~1,000자, `MaxResults` 1~100, `FilterClause` 내 `AndAllFilters`/`OrAnyFilters` 1~10개 조건)를 호출합니다([Glue 의미 검색](https://docs.aws.amazon.com/glue/latest/dg/catalog-semantic-search.html)). 에이전트에서는 AWS Agent Toolkit의 `aws-data-analytics` MCP 플러그인으로 바로 연결할 수 있습니다.

### Amazon SageMaker Unified Studio / SageMaker Catalog: DataZone 기반 조직 거버넌스

**Amazon SageMaker Unified Studio** 안의 **SageMaker Catalog**는 **Amazon DataZone**을 바탕에 둔 전사 데이터·AI 거버넌스 카탈로그입니다([SageMaker Unified Studio 개요](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/what-is.html), [SageMaker Catalog 개요](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/data-catalog-overview.html), [Amazon DataZone 개요](https://docs.aws.amazon.com/datazone/latest/userguide/what-is-datazone.html)).

- **도메인·프로젝트·구독 승인 흐름:** 생산자 팀이 정제한 테이블이나 데이터 제품을 도메인 카탈로그에 발행(publish)하면, 소비자 팀이 구독 요청을 보내고 담당자가 승인할 때 Lake Formation·Redshift 데이터 접근 권한이 자동으로 부여됩니다. 프로젝트·카탈로그 거버넌스 역할과 승인 동작은 Cedar 정책으로 세밀하게 제어합니다.
- **풍부한 거버넌스와 AI/ML 자산 포괄:** [OpenLineage](https://openlineage.io/docs/spec/object-model/) 기반의 열 수준 자동 계보, AI 추천 용어집·설명 생성([SageMaker 용어집](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/business-glossaries.html), [DataZone 용어집](https://docs.aws.amazon.com/datazone/latest/userguide/business-glossary.html))을 지원하며, 테이블뿐 아니라 ML 모델, 피처 그룹, 프롬프트, 대시보드까지 한 카탈로그에 묶어 관리합니다. Studio 안에서는 Amazon Q와 SageMaker Data Agent로 자연어 자산 탐색이 가능합니다.

### 실무에서 중요한 연동 차이: Glue vs SageMaker Catalog, 그리고 AWS Context vs COA

| 비교 항목 | AWS Glue Data Catalog 비즈니스 컨텍스트 | SageMaker Catalog (DataZone 기반) |
|---|---|---|
| **도입 무게와 범위** | 계정 단위 즉시 활성화, 빠른 에이전트 스키마 연결 | 도메인·프로젝트·블루프린트·환경 구성, 조직 간 거버넌스 |
| **핵심 강점** | 광범위한 자동 검색, AI 참조 링크, `SearchAssets` 의미 검색 | 발행·구독 승인 워크플로, 열 수준 OpenLineage, ML·프롬프트 자산 |
| **서울 리전(2026-12)** | 지원 | 지원 |
| **AWS Context 연동** | 같은 Glue 연결로 테이블·용어집·폼·계보·참조 링크 직결(`glue:SendMetadata`) | DataZone/SageMaker Catalog 직접 연동은 별도 |
| **COA v0.4.0 연동** | **미연동** (COA 2단계가 `GetTables`만 호출해 `GetAsset` 컨텍스트를 읽지 않음) | 1단계에서 DataZone 프로젝트 생성(네임스페이스·원천 범위 관리) |

이 연동 차이가 실무 설계에서 중요합니다. AWS Context를 겨냥한다면 Glue 비즈니스 컨텍스트에 용어집·폼·참조 링크를 먼저 쌓아 두는 투자가 그대로 이어집니다. 반대로 COA v0.4.0은 1단계에서 DataZone 프로젝트를 만들지만 2단계 스캔이 Glue `GetTables`만 호출하므로 Glue `GetAsset`에 적어 둔 용어집을 자동으로 끌어오지 못하고 자체 LLM 보강(3단계)을 다시 돌립니다. 또한 서울에서 운영해야 하거나 부서 간 구독 승인·열 계보·ML 모델 거버넌스가 중요하다면 SageMaker Catalog를 중심 카탈로그로 두고, 에이전트용 경량 검색·참조 링크에는 Glue 비즈니스 컨텍스트를 병행하는 구성이 현실적입니다(글쓴이의 판단).

## 3. 시맨틱 레이어와 정형 질의: dbt MetricFlow, Bedrock KB 정형 검색, AWS Quick Topics

두 번째 영역(시맨틱 레이어와 정형 질의)에서 AWS가 제공하는 선택지는 세 가지입니다. Redshift 위의 오픈 소스 **dbt MetricFlow**, 관리형 NL→SQL인 **Amazon Bedrock Knowledge Bases 정형 검색**, 그리고 BI·분석용 **AWS Quick Topics**입니다. 세 도구의 가장 큰 차이는 질의 시점에 SQL을 "컴파일"하느냐 "LLM이 매번 새로 쓰느냐"에 있습니다.

### Redshift 위의 dbt MetricFlow: AWS에서 가장 단단한 Q1 지표 컴파일러

앞에서 본 관리형 지표 컴파일러 공백 때문에, AWS 빅데이터 블로그도 Amazon Redshift 위에 오픈 소스 dbt MetricFlow를 올리는 구성을 제시합니다([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)). 파트 1의 시맨틱 레이어 예제처럼 보험사의 `total_paid_amount`와 `claim__loss_region`을 YAML에 선언해 두면, 팬 트랩과 캐즘 트랩을 컴파일러가 구조적으로 차단하고 에이전트는 dbt MCP로 이름만 고릅니다. 재무 결산과 1원도 어긋나면 안 되는 집계(Q1)라면 현재 AWS 위에서 가장 재현성이 높은 선택입니다.

### Bedrock KB 정형 검색(NL→SQL): 예시 질의도 '최선 노력' 힌트

Amazon Bedrock Knowledge Bases의 정형 검색은 `knowledgeBaseConfiguration.type`을 `SQL`로 설정한 관리형 NL→SQL 파이프라인입니다. 질의 엔진은 Amazon Redshift(Provisioned 또는 Serverless)만 지원하며, 데이터는 Redshift 데이터베이스나 Glue Data Catalog 테이블(`awsdatacatalog.<Glue 데이터베이스>.<테이블>`)에 둘 수 있습니다([정형 데이터 저장소 연결](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html)).

동작은 세 단계입니다. ① `StartIngestionJob`이 행은 옮기지 않고 스키마 메타데이터만 동기화하고([동기화](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html)), ② 부르는 API에 따라 `GenerateQuery`(SQL만 반환), `Retrieve`(SQL 실행 결과 행 반환), `RetrieveAndGenerate`(행으로 자연어 답 작성)가 동작하며, ③ Redshift가 지식 베이스에 고정된 인증 수단으로 SQL을 실행합니다.

LLM에 업무 의미를 알려 주는 수단은 `QueryGenerationContext`입니다. 테이블 최대 50개(설명 각 200자 이하), 테이블·열별 `INCLUDE`/`EXCLUDE`, 그리고 자연어-SQL 예시(`curatedQueries`) 최대 10개(각 1,000자 이하)를 넣습니다([QueryGenerationContext](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html), [CuratedQuery](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html)). 아래는 보험사 Q1에 맞춰 API 형식을 따라 작성한 글쓴이의 예시입니다.

```json
{
  "tables": [
    {
      "name": "awsdatacatalog.insurance.payment",
      "description": "보험금 지급 내역. 분기별 지급 보험금은 paid_date로 기간을 정한다",
      "columns": [
        { "name": "paid_date", "description": "지급일. 지급 보험금의 기간 조건은 이 열로 건다" }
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

실무에서 주의할 제약이 세 가지 있습니다.

- **최선 노력(best effort) 힌트:** `curatedQueries`의 SQL은 COA 거버넌스 지표처럼 그대로 실행되지 않고 LLM 참고 예시로만 쓰입니다. 공식 문서도 결과가 비결정적이므로 생성된 SQL을 검증하라고 안내하며, `INCLUDE`/`EXCLUDE`도 보안 가드레일을 대신하지 못합니다.
- **지식 베이스당 단일 인증 수단:** IAM 서비스 역할(`IAMR:<역할 이름>`에 `SELECT`만 부여), Redshift DB 사용자, Secrets Manager 비밀 중 하나만 고정합니다(Glue 테이블은 IAM 역할만 가능, [질의 엔진과 권한 설정](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)). 누가 물어도 같은 자격으로 실행되므로 권한 등급마다 지식 베이스와 역할을 나눠야 합니다.
- **서울 리전의 자동 교차 리전 추론:** 서울을 포함한 15개 상용 리전(AWS GovCloud (US-West) 포함 시 16개)에서 쓸 수 있지만([지원 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html)), 2026년 5월 10일부터 정형 KB 호출에는 교차 리전 추론이 자동으로 켜집니다. 서울(`ap-northeast-2`)·뭄바이·싱가포르·상파울루는 지역 한정 교차 리전 추론을 지원하지 않아, 데이터는 서울에 남아도 질문과 스키마 설명 프롬프트가 국외 리전에서 처리될 수 있습니다([교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html)). SQL 생성 모델 종류와 교차 리전 추론 해제 방법은 2026년 12월 기준 문서에 공개돼 있지 않습니다.

### AWS Quick Topics: 현업 BI용이지만 서울 에이전트 기능 제한 확인 필요

[AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/what-is.html)(Amazon QuickSight에서 발전한 AI 분석·자동화 서비스)의 Topics는 사람이 테이블 관계와 지시문을 정리해 두면 채팅 에이전트가 질문마다 SQL을 생성해 대시보드와 답을 돌려줍니다. 다만 서울 리전에서는 Generative BI만 제공되고 에이전트 기능은 꺼져 있으므로([Quick 리전](https://docs.aws.amazon.com/quick/latest/userguide/regions.html)), 에이전트 백엔드보다 사내 BI 분석가 셀프서비스 용도로 구분해 봅니다.

## 4. Amazon Neptune: 모든 그래프의 바닥이자 네 가지 설계 제약

Amazon Neptune 안에는 LLM이 없으므로 자체 확률적 경계도 없습니다. 그런데도 Neptune을 별도 장으로 떼어 보는 이유는, Neptune의 네 가지 물리적 제약이 그 위에 올라가는 COA, AWS Context, `graphrag-toolkit`의 아키텍처를 그대로 결정하기 때문입니다.

| 항목 | Neptune Database | Neptune Analytics |
|---|---|---|
| 데이터 모델과 질의 언어 | 속성 그래프(Gremlin, openCypher)와 RDF(SPARQL 1.1)를 한 클러스터에 저장(모델 간 교차 질의 불가) | openCypher만 지원(RDF는 N-Triples로 가져와 openCypher로 질의) |
| 벡터 인덱스 | 사용 설명서에 기능 기재 없음 | 그래프당 1개(차원 1~65,535 생성 시 고정, 비원자적 갱신) |
| IAM 데이터 접근 단위 | 클러스터(2026-07 태그 기반 TBAC 추가) | 그래프(태그 조건 사용 가능) |
| 과금 단위 | 인스턴스 시간(Serverless는 NCU 시간), 저장 GB-월, I/O | 프로비저닝 m-NCU 시간(최소 16), Graph Sessions s-NCU 초 단위 |
| 주요 사용처 | COA | AWS Context, Bedrock KB GraphRAG |

*근거: [Neptune FAQ](https://aws.amazon.com/neptune/faqs/), [Neptune Analytics 질의](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html), [RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html), [벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html), [IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [Neptune Analytics 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html), [TBAC 발표](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac), [Neptune 요금](https://aws.amazon.com/neptune/pricing/).*

1. **데이터 모델과 질의 언어 분리:** Neptune Database는 RDF와 속성 그래프를 한 클러스터에 저장하되 RDF에 openCypher를 던지거나 속성 그래프에 SPARQL을 던지지 못합니다. 그래서 COA v0.4.0은 온톨로지(RDF)와 문서 그래프(속성 그래프)에 질의를 따로 보내 합칩니다([architecture.md:112](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112)). Neptune Analytics는 SPARQL을 지원하지 않으며, 한글 언어 태그(`"청구"@ko`)도 openCypher 문자열 함수와 JSON 직렬화에서는 일반 문자열로 다루되 비교·정렬 연산에서는 태그 없는 문자열과 구분합니다(`"청구" < "청구"@ko`, [RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html)).
2. **그래프당 하나뿐인 벡터 인덱스:** Neptune Analytics 벡터 인덱스는 그래프 생성 시 차원이 고정되고 갱신이 원자적이지 않습니다. 임베딩 모델 차원을 바꾸려면 그래프를 새로 만들어야 하며, 청크용과 엔티티용 임베딩 차원이 다르면 한 그래프에 함께 담지 못합니다. 반면 Neptune Database에는 벡터 인덱스가 없어 COA가 OpenSearch Serverless를 별도로 둡니다.
3. **클러스터·그래프 단위 IAM 권한:** Neptune Database IAM은 `arn:aws:neptune-db:region:account-id:cluster-resource-id/*` 클러스터 전체에 `ReadDataViaQuery`, `WriteDataViaQuery`, `DeleteDataViaQuery`만 나눕니다([IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html)). 네임드 그래프나 노드 라벨 단위 IAM은 없으므로, COA는 설계 콘솔 검사기(`query_safety.py`)에서 `FROM`·`GRAPH`·`SERVICE` 절을 막고 네임스페이스 `FROM` 절을 강제 삽입합니다([query_safety.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16)). 보안 등급을 엄격히 격리하려면 클러스터나 그래프 자체를 나눠야 하며, 간헐적 테넌트 그래프에는 2026년 11월 27일 출시된 **Graph Sessions**(4 또는 8 s-NCU 초 단위 과금, 15분 유휴 시 자동 정지)가 유리합니다([그래프 유형](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html), [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)).
4. **내장 OWL 추론 부재:** Neptune 문서에는 RDFS·OWL 추론 기능이 기재돼 있지 않습니다. 추론이 필요하면 ① Neptune Streams → Lambda → ECS 위 RDFox로 물질화한 뒤 SPARQL 연합 질의 `SERVICE` 절로 읽거나(단, 연합 질의가 기본 인증 헤더를 보내지 못해 블로그 예제도 `guest` 역할을 엽니다, [AWS Database Blog](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/)), ② COA처럼 Ontop으로 OWL 2 QL 범위에서 SPARQL을 SQL로 재작성합니다.

비용 면에서 COA 기본 Neptune Database `db.r8g.large`는 us-east-1 기준 월 약 200달러이고([deploying.md:791](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L791)), COA v0.4.0이 고정한 엔진 1.4.7.0([storage-stack.ts:106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L106))은 2027년 6월 3일 지원 종료 예정이므로 신규 배포 시 후속 버전을 선택합니다([엔진 릴리스](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html)).

## 5. Context Ontology Accelerator(COA v0.4.0): 테이블에서 답까지 여덟 단계 해부

[Context Ontology Accelerator(COA)](https://github.com/aws/context-ontology-accelerator)는 테이블에서 표준 온톨로지(OWL), 매핑(R2RML), 검증 규칙(SHACL)을 생성하고 질문 유형별 서빙 경로로 보내는 AWS의 오픈 소스 참조 구현(Apache-2.0, 2026-07-31 공개)입니다. 이 장의 모든 코드 링크는 v0.4.0(2026-12-07, 커밋 `9318d98`)에 고정했습니다. `make deploy-dev`로 CDK 스택 17개와 커넥터를 배포하는 데 약 40분이 걸립니다([deploying.md:516](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516)).

COA의 핵심 설계는 개별 행(A-Box)을 그래프 DB로 복사하지 않고, Ontop이 SPARQL을 SQL로 번역해 Athena에서 실행하는 가상 지식 그래프(VKG, OBDA) 구조입니다. 서빙은 Amazon Bedrock AgentCore Runtime 위에서 돌며 모든 SQL이 SQL 방화벽과 Cedar 권한 검사를 거칩니다.

<a href="/assets/images/coa-architecture.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 구축 시점과 질의 시점 구조(2026년 12월 기준 문서와 코드). 단계 번호는 아래 표의 여덟 단계를 따르고, 단계마다 LLM, 코드, 사람 가운데 누가 결정하는지 표시했습니다">
  <img src="/assets/images/coa-architecture.png" alt="COA v0.4.0의 구축 7단계(네임스페이스·태그, 스캔, 보강, 검토, 온톨로지 생성, 검증·승인, 배포)와 별도 문서 그래프 경로, 그리고 서빙 8단계(라우터, Tier 1~3, SQL 방화벽·Cedar, Ontop 5.5.0, Athena, 런타임 SHACL)를 AWS 공식 아이콘으로 정리한 draw.io 아키텍처 도식." />
</a>

*COA 저장소의 아키텍처 그림([aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator), Apache-2.0)을 바탕으로 다시 그렸습니다.*

| 순서 | 단계 | 입력 | 판단 주체 | 출력 |
|---|---|---|---|---|
| 1 | 네임스페이스와 태그 | 이름, 언어 | 코드 | DataZone 프로젝트, Athena 워크그룹, 태그로 정한 원천 범위 |
| 2 | 스캔 | 태그 붙인 Glue DB | 코드(Glue `GetTables`, Athena 표본) | 테이블·열 메타데이터, 표본 값 |
| 3 | 보강 | 스캔 결과 | LLM(테이블당 1회, 외래 키 1회) | 설명, 동의어, 용어집, PK·FK 초안 |
| 4 | 검토 | 보강 초안 | 사람(데이터 담당자) | 승인된 카탈로그 |
| 5 | 온톨로지 생성 | 승인된 카탈로그 | 코드(그라운딩 재순위만 LLM) | OWL, R2RML, 제약 설정 제안 |
| 6 | 검증과 승인 | 제안 | 코드(HermiT 등), 사람 | 게시된 버전(S3 스냅숏) |
| 7 | 배포 | 게시된 버전 | 코드 | Neptune 서빙 그래프, 개념 임베딩, S3 `latest/`, Ontop |
| 8 | 서빙 | 질문과 호출자 권한 | 라우터(코드 또는 LLM 1회)와 경로별 처리 | 행, 답, 실행 기록 |

기본 모델은 보강·그라운딩 Claude Haiku 4.5, 라우터 Claude Haiku 5.5, SQL·SPARQL 작성 Claude Sonnet 5, 규칙 초안 Claude Opus 5.5입니다([constants.ts:168-236](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L236)).

### 1~4단계: 태그 스캔, LLM 보강, 그리고 같은 원천 외래 키의 함정

1단계에서 `language: "ko"`처럼 언어를 지정하고([namespaces.md:36-40](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/namespaces.md#L36-L40)), Glue DB와 S3 문서 버킷에 `{prefix}:namespace` 태그를 붙여 수집 범위를 정합니다([sources.md:530](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L530), [1501](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1501)).

- **스캔(2단계):** Glue `GetTables`로 구조를 읽고(앞에서 본 Glue `GetAsset` 비즈니스 컨텍스트는 읽지 않습니다), 앞부분 최대 10만 행([dialects.py:82-83](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/dialects.py#L82-L83)) 중 고유 값 1~25개이면서 전체 행이 그 세 배 이상인 문자열 열에서만 Athena로 `SELECT DISTINCT … LIMIT 25`를 돌려 표본 값을 모읍니다([athena_sampler.py:208-228](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L208-L228)). 실패·시간 초과 시 로그 없이 빈 목록을 반환합니다([244-252](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252)).
- **보강(3단계):** ECS 작업이 1차로 테이블마다 설명·동의어·용어집·기본 키 후보를 뽑고([prompts.py:12-55](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L12-L55)), 2차로 압축한 전체 스키마에서 외래 키를 추론합니다([relationship_inferrer.py:19-43](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L19-L43)). 붙는 신뢰도(외래 키 예시 0.95 [32행](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32), 기본 키 예시 0.9 [27행](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L27))는 보정된 확률이 아닙니다.
- **검토(4단계):** 담당자가 수정한 설명은 `STEWARD_EDITED`로 보호돼 재스캔에 덮어쓰이지 않으며([sources.md:969](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L969), [1050-1056](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1050-L1056)), 일괄 승인으로 `APPROVED`가 됩니다([1014-1020](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1014-L1020)).

여기서 코드에서만 드러나는 중요한 함정이 있습니다. **같은 원천 안의 AI 추론 외래 키에는 별도 검토 단계가 없습니다.** 2차 추론이 같은 원천 외래 키의 `review_status`를 비워 두고([relationship_inferrer.py:239-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246)), 온톨로지 생성기 판정 함수는 상태가 비어 있으면 그대로 통과시킵니다(`if not review_status: return True`, [base.py:1131-1153](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153)). `PENDING_REVIEW`는 서로 다른 원천 간 외래 키에만 붙으므로, 담당자가 테이블을 승인할 때 외래 키 목록까지 점검하고 잘못된 키는 `PATCH .../tables/{tableId}/keys`로 `REJECTED` 처리해야 합니다([sources.md:987-992](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L987-L992)).

### 5~7단계: 결정적 OWL·R2RML 컴파일과 서빙에 닿지 않는 `shapes.ttl`

5단계 기본 전략 `table_to_ontology`는 승인된 카탈로그에서 결정적 코드로 OWL(`owl:Class`, `DatatypeProperty`, `ObjectProperty`, `owl:hasKey`)과 R2RML 조인, SHACL 제약 설정(`source: db_constraint`로 표기되지만 원천 DB 제약이 없으면 승인된 AI 키에서 유래, [config.py:149](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149))을 만듭니다([table_to_ontology.py:478-811](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L811), [constants.py:768-778](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L768-L778)). 아래는 생성 규칙에 따라 보험 예제의 청구 테이블을 줄여 쓴 글쓴이의 예시입니다(`ind:`는 네임스페이스 접두사, `scl:`은 COA 자체 주석 어휘, `TriplesMap`은 테이블 매핑 단위).

```turtle
ind:Claim a owl:Class ;
    owl:hasKey ( ind:claim_claimId ) ;
    skos:altLabel "청구"@ko .

ind:claim_shopId a owl:ObjectProperty ;
    scl:fkProvenance "AI_INFERRED" ;
    rdfs:domain ind:Claim ;
    rdfs:range ind:RepairShop .

<.../TriplesMap_Claim/POM_ShopId/ObjectMap>
    rr:joinCondition [ rr:child "\"shop_id\"" ; rr:parent "\"shop_id\"" ] ;
    rr:parentTriplesMap ind:TriplesMap_RepairShop .
```

5단계에서 LLM이 개입하는 유일한 곳은 Schema.org **그라운딩** 재순위입니다([grounding.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L4-L16)). 점수는 0.85 이상 `exact`, 0.65 이상 `high_confidence`, 0.40 이상 `ambiguous`이며 벡터 후보 폭이 0.05 미만이면 `ambiguous`로 낮춥니다([441-485](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L441-L485), [100-106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106)). 다만 `ambiguous`만 검토 항목(`AMBIGUOUS_MATCH`)으로 뜨므로([table_to_ontology.py:506-534](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L506-L534), [tier3.py:255-295](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L255-L295)), 높은 점수의 오매핑은 6단계 승인 전 `novelTables`나 `groundingOverrides`로 직접 걸러야 합니다([ontologies.md:170-184](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L170-L184)).

6단계 검증은 세 등급으로 나뉩니다. 1등급(차단)은 HermiT로 일관성·만족 불가능 클래스만 검사하고([tier1.py:167](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167)), 2등급은 OntoQA(온톨로지 구조 지표), 3등급은 앞서 본 `AMBIGUOUS_MATCH` 같은 참고 검토 항목입니다. 승인 시 S3 버전 스냅숏에 `ontology.ttl`, `mappings.r2rml`, `shapes.ttl`, OWL 2 QL에 맞춰 `owl:hasKey`를 제거한 `vkg/ontology.ttl`, 승인 키를 `PRIMARY KEY`로 적은 H2용 `vkg/schema.sql`, `diff.json`을 저장합니다([publish.py:638-687](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/publish.py#L638-L687)). 이어 7단계 배포는 Neptune `MOVE GRAPH` 교체([deploy.py:657](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657))와 OpenSearch 개념 임베딩 갱신 뒤 S3 `latest/`에 세 파일만 복사합니다([storage.py:24](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24)).

```python
VKG_FILES = {
    "vkg/ontology.ttl": "ontology.ttl",
    "mappings.r2rml": "mappings.r2rml",
    "vkg/schema.sql": "schema.sql",
}
```

이 때문에 제안 단계의 `shapes.ttl`은 서빙에 전혀 전달되지 않습니다. Ontop 5.5.0 컨테이너는 빈 H2 DB에 `schema.sql`만 올려 번역 전용으로 돌며([Dockerfile:1-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/Dockerfile#L1-L9), [entrypoint.sh:6-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L6-L9), [158-168](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L158-L168), [241-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L241-L246)), COA가 `owl:hasKey`는 빼고 키 카디널리티 제약은 `vkg/ontology.ttl`에 남기더라도([proposals.py:927-937](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L927-L937)) 카디널리티 제약은 OWL 2 QL 범위 밖이라([OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL), [Ontop 핵심 개념](https://ontop-vkg.org/guide/concepts.html)) 질의 결과에 적용되지 않습니다.

### 8단계: 라우터, 다섯 서빙 경로, 런타임 SHACL과 월 1,600달러 비용

질문이 들어오면 라우터가 코드 기반 빠른 경로를 먼저 확인하고, 해당하지 않으면 Claude Haiku 5.5 분류기를 샘플링 파라미터 없이 호출합니다([route.py:4-35](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35), [154](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L154), [443-460](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460), [classifier.py:533-535](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535)). 같은 질문도 다른 경로로 갈 수 있으므로 핵심 업무 흐름은 `tierOverride`, `strategy`, `mode`(예: `deep-reasoning`)로 경로를 고정해야 합니다.

<a href="/assets/images/coa-question-routing.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 질문 라우팅과 다섯 서빙 경로(커밋 9318d98 확인). 빠른 경로는 코드가, 나머지는 LLM 분류기가 고르며 SQL 방화벽·Cedar와 런타임 SHACL이 Athena 앞뒤를 감쌉니다">
  <img src="/assets/images/coa-question-routing.png" alt="COA v0.4.0 질문 라우팅 draw.io 도식. 사용자 질문과 Cognito JWT가 라우터의 코드 빠른 경로와 Haiku 5.5 분류기를 거쳐 Tier 1 거버넌스 지표, Tier 2 정형 질의(nl_to_sql_first 및 Ontop 폴백), Tier 3 렉시컬 그래프 문서, Deep Reasoning(20행 합성 상한 경고), Hybrid(SQL 후보 1,000건→문서 300건 예/아니오→코드 집계)로 분기하고, SQL 방화벽·Cedar, Athena(LIMIT 1000), 런타임 SHACL, Ontop 5.5.0, Neptune+OpenSearch로 연결되는 흐름을 보여 준다." />
</a>

| 경로 | 진입 조건 | LLM이 하는 일 | 질의 시점 경계 |
|---|---|---|---|
| Tier 1 거버넌스 지표 | 빠른 경로, 또는 분류기가 지표 질문으로 판정 | 없음(저장 SQL을 Athena에서 그대로 실행하며 분류기 경유 시 경로 선택만 LLM 담당) | 빠른 경로 없음(분류기 경유 시 경로 선택 직후) |
| Tier 2 `nl_to_sql_first`(기본) | 정형 질의로 분류, 또는 일치 지표 없음 | Claude Sonnet 5가 SQL 작성(오류 시 1회 수정 재시도) | SQL 작성 직후 |
| Tier 2 `ontop` | `strategy: ontop` 지정, 또는 NL→SQL 실패·빈 결과 시 대체 | Claude Sonnet 5가 SPARQL 작성 → Ontop이 SQL 변환 | SPARQL 작성 직후 |
| Tier 2 SQL 에이전트 | 라우터 경로(`writer_first`)에서 작성기 결과가 불충분(0행, 모두 0·NULL인 1행, 신뢰도 0.6 미만) | 스키마·표본을 조회하며 SQL을 고쳐 쓰는 에이전트 1회 추가 시도 | 마지막 SQL 작성 직후 |
| Tier 3 `topic_beam` | 문서 질문으로 분류 | 렉시컬 그래프 검색 노드로 답 작성 | 답변 뒤 |
| Deep Reasoning | `agentic` 분류 또는 `mode: deep-reasoning` 지정 | SQL과 문서 검색을 반복하고 답 합성 | 답변 뒤 |
| `hybrid` | 정형+문서가 모두 필요한 건수·목록 질문으로 분류 | 후보 SQL 작성 → 후보별 문서 예/아니오 확인(집계는 코드) | 마지막 예/아니오 확인 뒤 |
| 빈 답 대체 | 단일 경로 답이 신뢰도 0.3 미만 빈 결과이거나 Tier 3 실패 | 같은 질문을 Deep Reasoning으로 재실행 | 답변 뒤 |

#### Tier 1 거버넌스 지표 (Q1)

유사도 0.88은 오타·복수형 안전망일 뿐 의미 검색이 아니며([metric_resolver.py:362-370](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370)), 자연어 기간·필터가 남으면 Tier 2로 넘어갑니다([serve.md:993-1001](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L993-L1001)). Q1을 LLM 없이 실행하려면 SQL에 `:start_date`·`:end_date` 자리표시자를 선언하고 `options.dimensions`(`=` 연산자)와 `options.tierOverride: 1`을 함께 넘겨야 합니다([serve.md:92-94](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L92-L94), [1051-1057](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1051-L1057), [metric_resolver.py:228-245](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L228-L245), [1113-1140](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L1113-L1140)). **주의할 점은 자리표시자 없이 `tierOverride: 1`만 걸면 저장된 SQL이 질문의 기간·필터를 무시한 채 전체 기간 합계를 돌려준다**는 사실입니다. 또한 질문의 필터·묶음 조각을 조합해 지표를 자동 조립하는 조각 지표(fragment metric)는 영어 질문만 지원해 `ko` 네임스페이스에서는 건너뜁니다([serve.md:1097-1100](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1097-L1100)).

아래는 COA API 모델([metric-service.smithy:875-930](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/metric-service.smithy#L875-L930), [serve.smithy:531-546](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L531-L546), [1065-1074](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L1065-L1074))을 따라 보험사 Q1 지표 등록(`POST /namespaces/{namespaceId}/metrics`), 질의(`POST /namespaces/{namespaceId}/query`), 응답을 정리한 글쓴이의 예시입니다. 호출 측은 `confidence.score`(1.0), `queryUsed`(`includeDebugInfo: true` + `viewSource` 권한), `trace[].detail.truncated`를 반드시 확인합니다([response_assembler.py:482-496](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L482-L496), [serve.md:59-63](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L59-L63), [orchestrator.py:4405-4415](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L4405-L4415)).

```json
{
  "name": "total_paid_amount",
  "description": "지급일 기준 지역별 지급 보험금 합계",
  "dataSourceId": "<원천 ID>",
  "sourceTable": "payment",
  "aiContext": { "synonyms": ["지급 보험금 합계", "지역별 지급 보험금"] },
  "expression": {
    "dialects": [{
      "dialect": "TRINO",
      "expression": "SELECT c.loss_region, SUM(p.paid_amount) AS total_paid_amount FROM payment p JOIN claim c ON p.claim_id = c.claim_id WHERE p.paid_date >= CAST(:start_date AS DATE) AND p.paid_date < CAST(:end_date AS DATE) GROUP BY c.loss_region"
    }]
  }
}
```

```json
{
  "query": "지난 분기 지역별 지급 보험금 합계",
  "options": {
    "tierOverride": 1,
    "dimensions": [
      { "name": "start_date", "value": "2026-07-01" },
      { "name": "end_date", "value": "2026-10-01" }
    ],
    "includeDebugInfo": true
  }
}
```

```json
{
  "result": {
    "tier": 1,
    "confidence": { "score": 1.0, "rationale": "Deterministic metric: total_paid_amount" },
    "resultRows": [{ "loss_region": "…", "total_paid_amount": "…" }],
    "queryUsed": "SELECT c.loss_region, … WHERE p.paid_date >= CAST('2026-07-01' AS DATE) …",
    "trace": [{ "step": "t1.execute", "status": "success", "detail": { "rowCount": "…", "truncated": false } }]
  }
}
```

#### Tier 2 정형 질의와 Ontop 전개 (Q2)

`nl_to_sql_first`(최대 2회 시도)가 실패하거나 빈 결과를 내면 Ontop으로 전환하고, 라우터 기본 모드 `writer_first`는 결과가 불충분할 때 SQL 에이전트가 한 번 더 풉니다([strategy.py:40-53](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L40-L53), [nl_to_sql/strategy.py:174-175](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/strategy.py#L174-L175), [config.py:157-162](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L157-L162), [orchestrator.py:1719-1764](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1719-L1764), [1800-1815](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1800-L1815)). 두 작성기 모두 R2RML로 매핑된 클래스만 문맥에 넣어 파트 1의 "미매핑 0건 조용한 실패"를 차단합니다([sql_generator.py:597-603](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/sql_generator.py#L597-L603), [tbox_context.py:119-150](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150)).

단, 두 가지 구멍을 조심해야 합니다. 첫째, MCP `translate_sparql` API는 매핑된 개념 자체가 없으면 `CANNOT_ANSWER`와 빈 SPARQL을 돌려주지만, 매핑된 엔티티에 요청한 속성·기간만 없을 때 LLM이 쓰는 `NOT_ANSWERABLE_FIELD`·`NOT_ANSWERABLE_RANGE` 거절 구문을 정상 SPARQL처럼 통과시키므로 호출 측이 `NOT_ANSWERABLE_` 문자열을 한 번 더 검사해야 합니다([main.py:895-919](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919), [agent-access.md:268-270](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/agent-access.md#L268-L270)). 둘째, Athena 실행기는 바깥 질의에 자동 `LIMIT 1000`을 걸며 잘려도 신뢰도를 깎지 않고 `truncated`만 표시합니다([athena.py:705-718](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718), [response_assembler.py:514-558](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L514-L558)). Q2의 ±365일 조건은 상수 날짜나 Ontop 확장 함수 `ofn:daysBetween`을 쓰며([SPARQL 1.1](https://www.w3.org/TR/sparql11-query/#OperatorMapping), [Ontop 표준 준수](https://ontop-vkg.org/guide/compliance.html)), Ontop은 아래 SPARQL `WHERE` 절을 `claim` 자기 조인 SQL로 펼칩니다(매핑 규칙에 따라 손으로 정리한 글쓴이의 예시).

```sparql
?target a ind:Claim ; ind:claim_claimId "CL00044" ;
  ind:claim_shopId ?shop ; ind:claim_adjusterId ?adjuster .
?c a ind:Claim ; ind:claim_shopId ?shop ; ind:claim_adjusterId ?adjuster ;
  ind:claim_reportDate ?reportDate .
?shop a ind:RepairShop . ?adjuster a ind:Adjuster .
FILTER(?c != ?target
  && ?reportDate >= "2025-01-14"^^xsd:date
  && ?reportDate <= "2027-01-14"^^xsd:date)
```

```sql
SELECT c2."claim_id", c2."report_date"
FROM "claim" AS c1
JOIN "claim" AS c2
  ON c2."shop_id" = c1."shop_id" AND c2."adjuster_id" = c1."adjuster_id"
JOIN "repair_shop" AS s ON s."shop_id" = c1."shop_id"
JOIN "adjuster" AS a ON a."adjuster_id" = c1."adjuster_id"
WHERE c1."claim_id" = 'CL00044'
  AND c2."claim_id" <> c1."claim_id"
  AND c2."report_date" BETWEEN DATE '2025-01-14' AND DATE '2027-01-14'
```

#### Tier 3, Deep Reasoning, hybrid (Q3·Q4)

Tier 3는 내부적으로 `graphrag-toolkit` 3.21.0의 `topic_beam`을 Fargate와 Bedrock Guardrails 위에서 청크당 LLM 2회 호출(명제·주제 추출, 사람 검토 없음)로 구축해 돌립니다([config.py:113-117](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L113-L117), [sources-stack.ts:2307-2311](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2307-L2311), [graph_build.py:2007-2014](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L2007-L2014)). Deep Reasoning(110초·5단계 예산, [config.py:521](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L521), [factory.py:78](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/factory.py#L78), [serve-stack.ts:861-864](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864))과 Tier 3가 공유하는 답 합성기는 SQL 결과를 기본 20행(`TIER3_SYNTH_MAX_ROWS`로 조정 가능)에서 잘라 LLM에 넘기면서 전체 행 수를 알려 주지 않으므로, 숫자가 중요하면 `queryUsed` SQL을 재실행해야 합니다([agentic/\_\_init\_\_.py:7-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/__init__.py#L7-L8), [synthesizer.py:1418](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418), [composition.py:25-26](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26)).

`hybrid`는 SQL 후보(최대 1,000행) 중 최대 300개 문서를 LLM이 예/아니오 확인하고 코드가 셉니다([decide.py:228-240](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240), [engine.py:6-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L6-L9), [130-133](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133), [153-175](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L153-L175), [verify.py:37](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L37), [113-125](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L113-L125)). 300건을 넘어 미확인 후보가 남으면 답에 `'최소(at least)'` 표시가 붙고, 문서로 확인된 후보만 세므로 Q3 같은 예/아니오 질문이 `hybrid` 목록 질문으로 오분류되면 0건이 나올 수 있습니다. 빈 답(신뢰도 0.3 미만)이나 Tier 3 실패는 Deep Reasoning으로 재실행되며([orchestrator.py:1701-1705](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705), [1925-1964](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964)), 29초 API Gateway 제한을 피하려면 SSE나 MCP로 호출합니다([serve.md:117-128](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L117-L128)).

#### 런타임 SHACL, SQL 방화벽·Cedar, MCP와 유휴 비용

- **런타임 SHACL(`pyshacl`)의 세 함정:** 기본 모드는 위반을 표시만 하고 차단 모드(`shaclBlocking`)에서 위반 행을 응답에서 뺍니다. 서빙이 읽는 파일은 제안의 `shapes.ttl`이 아니라 Rules 저장소(`POST .../rules/draft`에 영어 한 문장 입력 → 사람 확인 저장 `POST .../rules` → `POST .../rules/publish`)가 만드는 `latest/constraints_shacl.ttl`·`rules_shacl.ttl`뿐이며([rules_store.py:1490-1498](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498), [rules.smithy:209](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L209), [269-275](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L269-L275), [519-523](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L519-L523)), 규칙을 게시하기 전에는 `no_shapes`만 기록하고 행을 통과시킵니다([orchestrator.py:5212-5213](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L5212-L5213), 승인 시 제약을 게시한다는 [proposals.py:3087-3089](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089) 주석과 실제 동작 불일치). 또한 Tier 1 답은 검사하지 않으므로 `shaclBlocking`을 켜면 기본값 `shacl_block_on_skip` 때문에 미검사 Tier 1 답까지 막히고, 교차 필드 규칙은 약 296행까지만 검사합니다([rules.md:150-166](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md#L150-L166)). `InferConstraints` 결과를 `UpdateProposal`로 전체 덮어쓰기 할 때는 앞단 AWS WAF 8KB 규칙(`SizeRestrictions_BODY`)에 걸려 403 오류가 나기 쉬워 Rules 저장소로 관리하는 편이 현실적입니다([AWS WAF 기본 규칙 그룹](https://docs.aws.amazon.com/waf/latest/developerguide/aws-managed-rule-groups-baseline.html), [api-stack.ts:823-829](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829), [ontologies.md:1769-1772](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772)).
- **SQL 방화벽·Cedar, MCP, 유휴 비용:** `SELECT` 전용 검사, 위험·테이블 함수 차단, `information_schema` 및 타 네임스페이스 참조 차단(Athena가 공유 런타임 역할로 타 네임스페이스 Glue DB까지 볼 수 있기 때문)은 **항상** 동작하지만, **테이블 허용 목록과 열 거부 목록만** 사용자 프로필에 제한 항목이 있을 때 작동합니다. `tableAllowlist`가 생략(`None`)되고 `columnDenylist`가 비어 있으면 제한 없이 통과하는 반면, `tableAllowlist: []`처럼 빈 목록을 명시하면 모든 테이블을 차단합니다([sql_firewall.py:1052-1079](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079), [1398-1403](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403)). 따라서 권한 검증은 `data-analyst` 같은 제한 역할로 확인해야 합니다. MCP 서버는 읽기·질의 도구 15개를 노출하고 지표 쓰기 5개는 기본 비활성화하며 Cognito ID 토큰을 재검증해 전달합니다([server.py:2040-2073](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073), [claims.py:1-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8), [context_manager.py:107-120](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120)). 기본 구성 유휴 비용은 질의가 없어도 월 약 1,600달러(시간당 약 2.2달러, us-east-1 온디맨드, 2026년 10월 정가 기준)입니다([getting-started.md:195-197](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197)).

## 6. AWS Context: 관리형 컨텍스트 그래프와 '기본 자동 게시' 정책의 실체

COA의 CDK 스택 17개와 유휴 비용을 피하려는 팀을 위한 관리형 대안이 **AWS Context**(2026-12-01 GA; 온톨로지·피드백 학습·Snowflake/Databricks 연결은 미리 보기, [GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available))입니다. 계정당 Agent Context를 최대 20개까지 만들 수 있으며 각 컨텍스트 뒤에 관리형 Neptune Analytics 그래프가 붙습니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html), [Neptune 연동](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html)). 지원 리전은 버지니아 북부(`us-east-1`), 오리건(`us-west-2`), 아일랜드(`eu-west-1`) 세 곳뿐입니다([지원 리전](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html)).

<a href="/assets/images/aws-context-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Context(2026-12 GA)의 구축·큐레이션 정책·AgenticRetrieve·호출 측 ExecuteSql 검증 흐름. 기본 정책은 그라운딩·추적 분석만 검토로 돌리고 나머지를 즉시 게시합니다">
  <img src="/assets/images/aws-context-flow.png" alt="AWS Context의 구축과 질의 흐름을 정리한 draw.io 도식. 상단 구축 영역에서는 Glue Data Catalog(glue:SendMetadata), StartTask 가져오기, Bedrock 관리형 KB 문서, Snowflake/Databricks 미리 보기가 변경 세트와 Cedar 큐레이션 정책을 지나 기본 자동 게시(수집·추출·가져오기·엔티티 해소·직접 수정)와 사람 검토 대기열(그라운딩 14일 기한·추적 분석)로 나뉘어 관리형 Neptune Analytics 그래프에 반영된다. 하단 질의 영역에서는 MCP/SDK 호출이 AgenticRetrieve 루프(30단계·50행·20,000자 상한)와 원천 실행을 거친 뒤, Glue 원천에서 properties.sourceQuery를 ExecuteSql로 재실행해 숫자를 검증하는 흐름을 보여 준다." />
</a>

### 데이터 유입과 기본 자동 게시 큐레이션 정책

정형 원천은 Glue 자동 검색이 켜진 계정의 테이블·열·설명과 함께 앞서 본 Glue 비즈니스 용어집·폼·계보·참조 링크까지 LLM 없이 결정적으로 수집하며, 그래프 안의 노드 타입은 내장 Data 온톨로지(`Concept`, `Metric`, `ValidSql`, `joinsTo`, `declaredJoinsTo`)가 정합니다([추출 비용과 지연](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html), [Glue 원천](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html), [Glue 비즈니스 컨텍스트](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html), [Data 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html)). 수집 역할에 `glue:SendMetadata`가 빠지면 오류 없이 0건만 수집되므로 테이블 수를 바로 대조해야 합니다.

Snowflake와 Databricks 연결(미리 보기)은 시맨틱 뷰·메트릭 뷰 정의만 들여오고([Snowflake Horizon](https://docs.aws.amazon.com/context/latest/userguide/snowflake-horizon.html), [Databricks Unity Catalog](https://docs.aws.amazon.com/context/latest/userguide/databricks-unity-catalog.html)), 비정형 문서는 Bedrock 관리형 KB(`BEDROCK_KNOWLEDGE_BASE`)를 통해 온톨로지 기반 추출과 ACL 복사로 들어옵니다([관리형 KB 통합](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html), [비정형 원천](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html), [온톨로지 기반 추출](https://docs.aws.amazon.com/context/latest/userguide/unstructured-ingestion.html)). 단, SharePoint·OneDrive 커넥터 ACL은 지식 베이스가 앱이 넘긴 사용자 신원을 검증하지 못하므로 보안 경계가 아니며 유일한 접근 제어로 쓰면 안 됩니다([SharePoint ACL](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html)).

Agent Context 안의 모든 쓰기는 **변경 세트(change set)**로 들어가며 Cedar **큐레이션 정책**이 게시 여부를 정합니다. 그런데 기본 정책이 사람 검토로 돌리는 활동은 온톨로지 그라운딩과 추적 분석 두 가지뿐입니다([검색 지시문](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html), [출처 표시](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html)).

| 만든 활동(`generatedBy`) | 무엇을 만드나 | 기본 정책 |
|---|---|---|
| `DATA_SOURCE_INGESTION` | 원천 메타데이터의 DB·테이블·열·용어 노드(결정적) | 바로 게시 |
| `DATA_SOURCE_EXTRACTION` | 문서에서 뽑은 엔티티와 관계(LLM) | 바로 게시 |
| `IMPORT_VERIFIED_QUERIES_TASK` / `IMPORT_DATA_DICTIONARY_TASK` / `IMPORT_ONTOLOGY_TASK` | 검증된 쿼리, 데이터 사전, 온톨로지 가져오기 | 바로 게시 |
| `ENTITY_RESOLUTION` | 원천 간 동일 엔티티 백그라운드 병합 | 바로 게시 |
| `ONTOLOGY_GROUNDING` | 테이블→클래스, 열→속성 `MAPPED_TO` 제안(14일 자동 거절) | 검토 대기 |
| `TRACE_ANALYSIS` | 에이전트 대화 5세션 이상에서 배운 지식 제안(미리 보기) | 검토 대기 |
| `DIRECT_MODIFICATION` | `CreateChangeSet` 직접 수정 | 바로 게시 |

문서 추출과 가져오기도 사람 검토로 돌리려면 Cedar `forbid` 정책을 만들어 `CreateCurationPolicyVersion`으로 `ACTIVE` 게시해야 하며, `autoRejectAfterSeconds`를 비우면 검토 대기 제안이 자동 만료되지 않습니다([GetChangeSet](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html), [CreateCurationPolicy](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html)). `CreateAgentContext` 시 `curationPolicyIds`를 지정하면 기본 정책이 통째로 대체되므로 그라운딩·추적 분석 규칙도 함께 넣어야 합니다([CreateAgentContext](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html)). 아래는 문서의 단일 `DIRECT_MODIFICATION` 형식에 API 참조 활동 이름을 조합한 글쓴이의 예시이므로, 배포 시 각 활동 이름의 동일 동작을 직접 확인해야 합니다.

```text
forbid (
  principal,
  action == AWS::Context::Action::"PublishChangeSet",
  resource is AWS::Context::ChangeSet
)
when {
  resource has generatedBy &&
  (resource.generatedBy == AWS::Context::Activity::"DATA_SOURCE_EXTRACTION" ||
   resource.generatedBy == AWS::Context::Activity::"IMPORT_VERIFIED_QUERIES_TASK" ||
   resource.generatedBy == AWS::Context::Activity::"IMPORT_DATA_DICTIONARY_TASK" ||
   resource.generatedBy == AWS::Context::Activity::"IMPORT_ONTOLOGY_TASK")
};
```

### 가져오기, 안내문으로만 쓰이는 SHACL, 그리고 ExecuteSql 숫자 검증

검증된 쿼리와 데이터 사전은 최대 10개 파일(10 MiB 이하)로 올리며 원본 파일을 서비스가 보관하지 않으므로 Git에서 따로 관리합니다([컨텍스트 사용자 지정](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html), [쿼리 예시](https://docs.aws.amazon.com/context/latest/userguide/upload-query-examples.html), [데이터 사전](https://docs.aws.amazon.com/context/latest/userguide/upload-data-dictionaries.html)). OWL Turtle 파일을 올리면 초안 없이 게시되고 식별 속성이 없는 클래스에는 `id`가 자동 추가되며([온톨로지 파일 형식](https://docs.aws.amazon.com/context/latest/userguide/ontology-formal-files.html), [수명 주기](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html), [준비](https://docs.aws.amazon.com/context/latest/userguide/ontology-prepare-file.html)), 문서에서 유도한 온톨로지(미리 보기)만 변경 세트 밖 계정 수준 초안으로 남습니다([진입점](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html)).

가장 중요한 차이는 두 가지입니다. 첫째, AWS Context는 SHACL과 OWL 제약을 코드로 실행하지 않고 프롬프트 안내문으로만 풀어 넣습니다([사용자 정의 온톨로지 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html), [업무 규칙](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html)). 둘째, 지표 노드나 검증된 쿼리를 올려 두어도 SQL 컴파일러가 없어 매 질문마다 에이전트가 SQL을 새로 작성합니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html), [그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html), [그라운딩 제안](https://docs.aws.amazon.com/context/latest/userguide/how-suggestions-work.html)). 또한 문서 역할에는 `bedrock:Retrieve`와 `bedrock:GetDocumentContent`가 모두 필요하며, 뒤의 권한이 빠지면 오류 없이 문서 엔티티가 통째로 빠집니다([접근 제어](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)).

#### AgenticRetrieve 상한과 호출 측 ExecuteSql 검증

질의 시 `AgenticRetrieve`(MCP 동기 호출; SDK·CLI는 `AgenticRetrieveStream`, [에이전트 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html), [AgenticRetrieve API](https://docs.aws.amazon.com/context/latest/APIReference/API_AgenticRetrieve.html), [질문하기](https://docs.aws.amazon.com/context/latest/userguide/ask-a-question-with-agentic-retrieval.html))와 `ExecuteSql`에는 아래 상한이 걸립니다([검색 한도](https://docs.aws.amazon.com/context/latest/userguide/quotas-and-limits-for-retrieval.html)).

| 상한 항목 | 값 |
|---|---|
| `AgenticRetrieve` 결과 읽기 | 50행, 20,000자 |
| 에이전트 단계(`maxIterations`) / 엔티티 | 2~50(기본 30) / 최대 1,000개 |
| 시간 예산 | `AgenticRetrieve` 100초, `AgenticRetrieveStream` 300초 |
| `ExecuteSql` | 단일 `SELECT`/`WITH`(최대 35,000자), 테이블 1~10개, 50,000행(초과 시 절단)·5 MiB(초과 시 `ValidationException` 실패), 30초, 계정당 동시 2개 |

숫자가 중요하면 응답의 `citations`와 `properties.sourceQuery`(`AnyValue`의 `stringValue`, [답·인용·맥락 읽기](https://docs.aws.amazon.com/context/latest/userguide/read-the-answer-citations-and-retrieved-context.html), [AnyValue](https://docs.aws.amazon.com/context/latest/APIReference/API_AnyValue.html), [RetrievedContext](https://docs.aws.amazon.com/context/latest/APIReference/API_RetrievedContext.html))를 꺼내 Glue 원천에서 `ExecuteSql`로 재실행해 `DECIMAL`·`DATE`(`stringValue` 문자열 반환) 숫자를 대조합니다([ExecuteSql 가이드](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html), [ExecuteSql API](https://docs.aws.amazon.com/context/latest/APIReference/API_ExecuteSql.html), [SqlQuery](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html), [SqlTableReference](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlTableReference.html)). 이때 SQL의 Glue 테이블 ARN뿐 아니라 모든 테이블·열 식별자를 큰따옴표로 감싸야 하며(큰따옴표 없는 식별자는 대문자로 변환돼 대소문자 구분 매칭에 실패), 2026년 12월 기준 테이블 목록 필드 이름이 사용 설명서(`tableArnList`)와 API 참조(`query.sql.tables[].glueTableArn`)에서 서로 다르다는 점에 주의합니다(아래는 API 참조를 따른 글쓴이의 예시).

```json
{
  "agentContextId": "ac-1234567890abcdef",
  "connectionId": "conn-0123456789abcdef",
  "query": {
    "sql": {
      "statement": "<sourceQuery의 SQL>",
      "tables": [
        { "glueTableArn": "arn:aws:glue:us-east-1:111122223333:table/insurance/payment" },
        { "glueTableArn": "arn:aws:glue:us-east-1:111122223333:table/insurance/claim" }
      ]
    }
  }
}
```

#### MCP 도구 보안, TIP 신원 전달과 요금

MCP 엔드포인트의 `tools/list`는 이름순 페이지네이션을 사용하며 첫 페이지 네 도구가 `AcceptCurationProposal`, `AgenticRetrieve`, `AgenticRetrieveStream`, `CreateChangeSet`입니다([MCP 서버](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html)). `nextCursor`를 끝까지 따라가지 않으면 읽기 도구를 놓친 채 쓰기 도구 두 개가 바로 노출되며, `context-mcp:InvokeMcp` 진입 권한은 명시적 거부가 없으면 기본 허용되므로 실제 쓰기 차단은 에이전트 IAM 역할에 검색 작업 `context:*` 5개만 허용하고 쓰기·승인을 큐레이터 역할로 분리하는 데 달려 있습니다([MCP 인증](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)).

데이터 접근 신원 모델(호출자 자격 증명 vs 데이터 접근 역할)은 연결 생성 시 고정되며 나중에 바꿀 수 없고, 최종 사용자별 권한과 피드백 추적은 IAM Identity Center의 TIP 세션이 필요합니다([추적 분석](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html)). 이전 방식(legacy) TIP에서는 데이터 접근 역할 신뢰 정책에 `sts:SetContext`가 필요하고, 신원 전달에 실패하면 `AgenticRetrieve`는 그 원천을 건너뛰고 답에 사유를 적는 반면 `ExecuteSql`은 즉시 실패합니다. 요금은 agent unit당 0.04달러(Glue 정형 원천 그래프 저장 무료, 외부 원천 GB-월당 5달러, [요금](https://aws.amazon.com/data/context/pricing/)), 환경 간 내보내기·가져오기는 아직 미지원입니다([승격과 내보내기](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html)).

## 7. 고르는 기준과 도입 순서: 질문·신원·리전으로 좁히기

실무 조합은 질문 유형(Q1~Q4) → 최종 사용자 신원 전달 → 서울 리전과 비용 세 관문으로 좁힙니다.

| 질문 유형(보험 예제) | 필요한 보장 | 가장 맞는 AWS 구성 | 설계상 남는 빈틈 |
|---|---|---|---|
| 집계 Q1 (지역별 지급 보험금) | 합의 지표를 엔진이 계산 | Redshift 위의 dbt MetricFlow, COA 거버넌스 지표(관리형 대안: AWS Context 검증된 쿼리) | COA는 빠른 경로 또는 차원+`tierOverride: 1` 고정 시에만 LLM 없이 실행; AWS Context·Bedrock KB는 LLM이 SQL 작성 |
| 관계 Q2 (같은 정비업체·손해사정인 청구) | 외래 키 행 전수 수집 | COA R2RML+Ontop 또는 고정 SQL(메모 전용 연결은 별도 추출·검토 테이블) | COA 같은 원천 AI FK는 테이블 승인 시 동반 통과; AWS Context 가져오기 조인은 자동 게시 |
| 규칙 판정 Q3 (약관상 보상 여부) | 데이터 조건 결정적 검사 | SQL 또는 COA Rules 저장소 런타임 SHACL | AWS Context SHACL은 프롬프트 안내문; 약관 해석은 사람 판단 |
| 전체 요약 Q4 (반복 사기 수법) | SQL 선행 필터 + 라벨 감사 + SQL 집계 | SQL 필터 + 별도 라벨링·감사 파이프라인 | 합성 LLM 행 상한(AWS Context 50행, COA 20행)과 순위 기반 문서 검색 범위 불일치 |

### 신원 전달, 서울 리전, 비용 비교

| 구성요소 | 최종 사용자 신원 전달 | 서울 리전(2026-12) | 주요 비용 단위 |
|---|---|---|---|
| Glue 비즈니스 컨텍스트 | IAM / Lake Formation | 지원 | 카탈로그·요청 과금 |
| SageMaker Catalog (DataZone) | 구독 승인 + Lake Formation / Cedar | 지원 | DataZone / Studio 과금 |
| dbt MetricFlow (Redshift) | Redshift DB 사용자·역할 | 지원 | Redshift + dbt 운영 |
| Bedrock KB 정형 검색 | KB당 단일 인증 수단(공유) | 지원(교차 리전 추론 자동 켜짐) | SQL 생성 요청 건당([Bedrock 요금](https://aws.amazon.com/bedrock/pricing/)) |
| Neptune DB / Analytics | 클러스터 / 그래프 단위 IAM | 지원 | 인스턴스 시간(`db.r8g.large` ~$200/월) / m-NCU·s-NCU |
| COA v0.4.0 | Cognito JWT → SQL 방화벽·Cedar(Athena는 공유 역할) | 직접 배포(사용 모델 리전 따름) | 유휴 월 약 1,600달러 + 모델 토큰 |
| AWS Context | TIP 세션 시 엔진까지 전달 | 미지원(3개 리전) | agent unit당 0.04달러(Glue 그래프 무료) |

지급 테이블 조회 권한이 없는 영업 사원이 Q1을 물었을 때, 권한 경계가 어디서 작동하는지 아래 그림 한 장으로 비교할 수 있습니다.

<a href="/assets/images/identity-path.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 지급 테이블 권한이 없는 영업 사원이 Q1을 물었을 때 세 신원 전달 경로의 결과 차이. 공유 서비스 역할은 행이 노출되고, COA는 시맨틱 레이어 안에서만 막으며, AWS Context + TIP는 데이터 엔진에서 원시 SQL까지 차단합니다">
  <img src="/assets/images/identity-path.png" alt="지급 테이블 권한이 없는 영업 사원의 질의를 세 경로로 비교한 draw.io 도식. 1경로 공유 서비스 역할(Bedrock KB 정형 검색, 앱 역할 AWS Context)은 엔진이 공유 역할만 보아 지급 행을 반환하고, 2경로 COA v0.4.0은 Cognito JWT로 SQL 방화벽·Cedar에서 차단하지만 Athena가 공유 런타임 역할이라 우회 SQL에 취약하며, 3경로 AWS Context + IAM Identity Center TIP는 Lake Formation·웨어하우스 엔진이 호출자 권한으로 원시 SQL까지 차단한다." />
</a>

쓰기 차단은 프롬프트가 아니라 IAM과 서버 설정에 둡니다. AWS Context 에이전트 역할에는 검색 작업 5개만 주고, COA는 지표 쓰기 도구 5개를 기본 비활성화하며, Neptune Database 읽기 역할에는 `neptune-db:ReadDataViaQuery`·`GetGraphSummary`만, Neptune Analytics 읽기 역할에는 `neptune-graph:ReadDataViaQuery`·`GetGraph`(요약 API 사용 시 `GetGraphSummary`)만 허용합니다.

### COA vs AWS Context 선택 기준과 4단계 도입 순서

- **AWS Context로 시작할 때:** 데이터를 `us-east-1`·`us-west-2`·`eu-west-1`에 둘 수 있고 Glue 카탈로그·비즈니스 컨텍스트가 이미 정리돼 있으며 인프라 운영 인력이 없을 때입니다. 생성 시점부터 가져오기·문서 추출을 검토로 돌리는 Cedar 정책을 적용하고, 핵심 숫자는 검증된 쿼리 + 호출 측 `ExecuteSql` 대조로 묶습니다.
- **COA로 시작할 때:** 핵심 지표를 LLM 없이 실행해야 하거나, 결과 행에 런타임 SHACL 검사가 필요하거나, OWL·R2RML·SHACL 파일을 직접 소유해야 하고 CDK 스택 17개와 유휴 비용을 감당할 수 있을 때입니다.
- **서울 리전 완결이 필수일 때:** AWS Context와 Bedrock KB GraphRAG는 후보에서 빠집니다. Glue 비즈니스 컨텍스트·SageMaker Catalog로 1축을 정비하고, Redshift 위의 dbt MetricFlow나 고정 SQL API로 2축을 세운 뒤, 필요 시 서울 지원 모델·저장소로 온톨로지와 문서 경로를 직접 구성합니다.
- **상호 이전 불가 주의:** COA의 `ontology.ttl`은 AWS Context에 올릴 수 있지만 R2RML 매핑과 Ossie 지표 가져오기 API가 없고 SHACL도 실행되지 않으며, AWS Context에서 COA로 내보내는 기능도 없습니다.

가장 안전한 도입 순서는 ① **Glue/SageMaker Catalog 용어·계보 정비 + Q1을 고정 지표로 구현하고 호출 측 숫자 대조 코드 세우기** → ② **승인된 외래 키 기반 R2RML+Ontop 또는 고정 SQL로 Q2 테이블 경로 열기**(메모 전용 연결은 별도 추출·검토 테이블로 합치기) → ③ **Q3의 데이터 조건(SQL·런타임 SHACL)과 약관 해석(근거 인용) 분리** → ④ **SQL 선행 필터 + 라벨 감사 + SQL 집계로 Q4 문서 경로 붙이기** 네 단계입니다. 2027년 상반기에는 AWS Context의 서울 확장·온톨로지 GA·내보내기 지원, COA의 `shapes.ttl` 서빙 연동·같은 원천 FK 개별 승인, Bedrock KB 정형 검색의 서울 지역 한정 교차 리전 추론 여부를 다시 확인해야 합니다.

## 8. 결론: 도구보다 먼저 고정해야 할 것

2026년 12월 기준 AWS의 AI-Ready Data 구성요소를 네 영역으로 펼쳐 보았을 때, 숫자의 재현성을 구조적으로 보장하는 길은 하나뿐입니다. 사람이 고정해 둔 질의를 엔진이 그대로 실행하는 경로(Redshift 위의 dbt MetricFlow, 또는 자리표시자 차원과 `tierOverride: 1`로 묶은 COA 거버넌스 지표)이며, 그 결과조차 자연어로 옮기는 순간 바뀔 수 있으므로 호출 측 코드로 숫자를 결과 행이나 `ExecuteSql` 재실행 결과와 대조해야 합니다.

공식 문서와 고정 커밋 코드만으로는 닫히지 않는 미공개 영역도 함께 기억해야 합니다. AWS Context의 가져오기 노드 생성 방식·OWL→속성 그래프 변환·그라운딩 매칭 알고리즘·문서 추출 단가와 작업당 agent unit 소비량, Bedrock KB 정형 검색의 SQL 생성 모델 종류와 서울 자동 교차 리전 추론 해제 방법은 2026년 12월 기준 문서에 공개돼 있지 않습니다.

도구보다 먼저 정할 것은 세 가지입니다. 첫째, 카탈로그는 Glue 비즈니스 컨텍스트(AWS Context 직결·에이전트 탐색)와 SageMaker Catalog(조직 거버넌스·열 계보) 중 조직의 운영 모델에 맞춰 먼저 세웁니다. 둘째, 확률적 경계와 사람 승인 관문을 기본 정책에 맡기지 말고 운영 절차와 Cedar 정책으로 명시합니다. 셋째, 신원 전달과 리전 제약을 PoC 첫 주에 검증합니다.

이제 네 번째 영역의 비정형 축인 지식 그래프·Graph DB 기초, GraphRAG 계열 알고리즘과 통제 벤치마크, 그리고 AWS의 Bedrock KB GraphRAG와 `graphrag-toolkit`(`lexical-graph`·`BYOKG-RAG`) 내부 구현은 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 살펴보겠습니다.

## 참고문헌

*여러 장에서 재인용된 문헌은 처음 등장한 장에 한 번만 수록했습니다.*

### 1. 네 가지 축으로 본 AWS AI-Ready Data 지도와 두 경계

- [aws/context-ontology-accelerator metric_resolver.py (commit 9318d98, line 362)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362) — GitHub
- [Define metrics once and keep them correct with the dbt Semantic Layer on Amazon Redshift](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/) — AWS Big Data Blog
- [Build a semantic layer for agentic AI on AWS with Strategy Mosaic and Amazon Bedrock AgentCore](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/) — AWS Machine Learning Blog
- [aws/context-ontology-accelerator metrics.md (commit 9318d98, lines 432–435)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/metrics.md#L432-L435) — GitHub
- [AWS Context features](https://aws.amazon.com/data/context/features/) — AWS
- [AWS Context is now generally available](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available) — AWS

### 2. 카탈로그·거버넌스 계층: AWS Glue 비즈니스 컨텍스트 vs SageMaker Catalog

- [AWS Glue Data Catalog discovery and business context](https://docs.aws.amazon.com/glue/latest/dg/catalog-discovery-business-context.html) — AWS 문서
- [AWS Glue Data Catalog supported regions](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html) — AWS 문서
- [AWS Glue Data Catalog auto-discovery](https://docs.aws.amazon.com/glue/latest/dg/catalog-auto-discovery.html) — AWS 문서
- [AWS Glue Data Catalog business context](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-context.html) — AWS 문서
- [AWS Glue Data Catalog business glossaries](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-glossaries.html) — AWS 문서
- [AWS Glue Data Catalog reference links for AI agents](https://docs.aws.amazon.com/glue/latest/dg/catalog-reference-links.html) — AWS 문서
- [AWS Glue Data Catalog semantic search](https://docs.aws.amazon.com/glue/latest/dg/catalog-semantic-search.html) — AWS 문서
- [What is Amazon SageMaker Unified Studio?](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/what-is.html) — AWS 문서
- [Amazon SageMaker Catalog overview](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/data-catalog-overview.html) — AWS 문서
- [What is Amazon DataZone?](https://docs.aws.amazon.com/datazone/latest/userguide/what-is-datazone.html) — AWS 문서
- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/) — OpenLineage
- [Business glossaries in Amazon SageMaker Unified Studio](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/business-glossaries.html) — AWS 문서
- [Business glossaries in Amazon DataZone](https://docs.aws.amazon.com/datazone/latest/userguide/business-glossary.html) — AWS 문서

### 3. 시맨틱 레이어와 정형 질의: dbt MetricFlow, Bedrock KB 정형 검색, AWS Quick Topics

- [Create a knowledge base by connecting to a structured data store](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html) — AWS 문서
- [Sync your structured data store with your Amazon Bedrock knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html) — AWS 문서
- [QueryGenerationContext API Reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html) — AWS 문서
- [CuratedQuery API Reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html) — AWS 문서
- [Set up your query engine and permissions for structured knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html) — AWS 문서
- [Supported models and Regions for Amazon Bedrock knowledge bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html) — AWS 문서
- [Cross-region inference for knowledge bases with structured data store](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html) — AWS 문서
- [What is AWS Quick?](https://docs.aws.amazon.com/quick/latest/userguide/what-is.html) — AWS 문서
- [AWS Quick supported regions](https://docs.aws.amazon.com/quick/latest/userguide/regions.html) — AWS 문서

### 4. Amazon Neptune: 모든 그래프의 바닥이자 네 가지 설계 제약

- [Amazon Neptune FAQs](https://aws.amazon.com/neptune/faqs/) — AWS
- [Querying Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html) — AWS 문서
- [Using RDF data in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html) — AWS 문서
- [Vector indexing in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [IAM resource types for accessing data in Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html) — AWS 문서
- [Actions, resources, and condition keys for Amazon Neptune Analytics](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html) — AWS 문서
- [Amazon Neptune now supports tag-based access control for IAM](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac) — AWS
- [Amazon Neptune Pricing](https://aws.amazon.com/neptune/pricing/) — AWS
- [aws/context-ontology-accelerator architecture.md (commit 9318d98, line 112)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112) — GitHub
- [Creating custom IAM policy statements to access data in Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html) — AWS 문서
- [aws/context-ontology-accelerator query_safety.py (commit 9318d98, lines 4–16)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16) — GitHub
- [Choosing a graph type: provisioned graphs and Neptune Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html) — AWS 문서
- [How Neptune Graph Sessions work](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서
- [Use semantic reasoning to infer new facts from your RDF graph by integrating RDFox with Amazon Neptune](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/) — AWS Database Blog
- [aws/context-ontology-accelerator deploying.md (commit 9318d98, line 791)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L791) — GitHub
- [aws/context-ontology-accelerator storage-stack.ts (commit 9318d98, line 106)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L106) — GitHub
- [Engine releases for Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html) — AWS 문서

### 5. Context Ontology Accelerator(COA v0.4.0): 테이블에서 답까지 여덟 단계 해부

- [GitHub, aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator) — GitHub
- [COA deploying.md (line 516)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516) — GitHub
- [COA constants.ts (lines 168–236)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L236) — GitHub
- [COA namespaces.md (lines 36–40)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/namespaces.md#L36-L40) — GitHub
- [COA sources.md (line 530)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L530) — GitHub
- [COA sources.md (line 1501)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1501) — GitHub
- [COA dialects.py (lines 82–83)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/dialects.py#L82-L83) — GitHub
- [COA athena_sampler.py (lines 208–228)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L208-L228) — GitHub
- [COA athena_sampler.py (lines 244–252)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252) — GitHub
- [COA prompts.py (lines 12–55)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L12-L55) — GitHub
- [COA relationship_inferrer.py (lines 19–43)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L19-L43) — GitHub
- [COA relationship_inferrer.py (line 32)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32) — GitHub
- [COA prompts.py (line 27)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L27) — GitHub
- [COA sources.md (line 969)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L969) — GitHub
- [COA sources.md (lines 1050–1056)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1050-L1056) — GitHub
- [COA sources.md (lines 1014–1020)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1014-L1020) — GitHub
- [COA relationship_inferrer.py (lines 239–246)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246) — GitHub
- [COA base.py (lines 1131–1153)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153) — GitHub
- [COA sources.md (lines 987–992)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L987-L992) — GitHub
- [COA shapes/config.py (line 149)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149) — GitHub
- [COA table_to_ontology.py (lines 478–811)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L811) — GitHub
- [COA constants.py (lines 768–778)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L768-L778) — GitHub
- [COA grounding.py (lines 4–16)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L4-L16) — GitHub
- [COA grounding.py (lines 441–485)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L441-L485) — GitHub
- [COA grounding.py (lines 100–106)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106) — GitHub
- [COA table_to_ontology.py (lines 506–534)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L506-L534) — GitHub
- [COA tier3.py (lines 255–295)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L255-L295) — GitHub
- [COA ontologies.md (lines 170–184)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L170-L184) — GitHub
- [COA tier1.py (line 167)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167) — GitHub
- [COA publish.py (lines 638–687)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/publish.py#L638-L687) — GitHub
- [COA deploy.py (line 657)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657) — GitHub
- [COA storage.py (line 24)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24) — GitHub
- [COA vkg/Dockerfile (lines 1–9)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/Dockerfile#L1-L9) — GitHub
- [COA vkg/entrypoint.sh (lines 6–9)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L6-L9) — GitHub
- [COA vkg/entrypoint.sh (lines 158–168)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L158-L168) — GitHub
- [COA vkg/entrypoint.sh (lines 241–246)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L241-L246) — GitHub
- [COA proposals.py (lines 927–937)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L927-L937) — GitHub
- [W3C OWL 2 Profiles — OWL 2 QL](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL) — W3C
- [Ontop Concepts](https://ontop-vkg.org/guide/concepts.html) — Ontop
- [COA route.py (lines 4–35)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35) — GitHub
- [COA route.py (line 154)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L154) — GitHub
- [COA route.py (lines 443–460)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460) — GitHub
- [COA classifier.py (lines 533–535)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535) — GitHub
- [COA metric_resolver.py (lines 362–370)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370) — GitHub
- [COA serve.md (lines 993–1001)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L993-L1001) — GitHub
- [COA serve.md (lines 92–94)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L92-L94) — GitHub
- [COA serve.md (lines 1051–1057)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1051-L1057) — GitHub
- [COA metric_resolver.py (lines 228–245)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L228-L245) — GitHub
- [COA metric_resolver.py (lines 1113–1140)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L1113-L1140) — GitHub
- [COA serve.md (lines 1097–1100)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1097-L1100) — GitHub
- [COA metric-service.smithy (lines 875–930)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/metric-service.smithy#L875-L930) — GitHub
- [COA serve.smithy (lines 531–546)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L531-L546) — GitHub
- [COA serve.smithy (lines 1065–1074)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L1065-L1074) — GitHub
- [COA response_assembler.py (lines 482–496)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L482-L496) — GitHub
- [COA serve.md (lines 59–63)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L59-L63) — GitHub
- [COA orchestrator.py (lines 4405–4415)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L4405-L4415) — GitHub
- [COA tier2/strategy.py (lines 40–53)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L40-L53) — GitHub
- [COA nl_to_sql/strategy.py (lines 174–175)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/strategy.py#L174-L175) — GitHub
- [COA config.py (lines 157–162)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L157-L162) — GitHub
- [COA orchestrator.py (lines 1719–1764)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1719-L1764) — GitHub
- [COA orchestrator.py (lines 1800–1815)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1800-L1815) — GitHub
- [COA sql_generator.py (lines 597–603)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/sql_generator.py#L597-L603) — GitHub
- [COA tbox_context.py (lines 119–150)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150) — GitHub
- [COA main.py (lines 895–919)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919) — GitHub
- [COA agent-access.md (lines 268–270)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/agent-access.md#L268-L270) — GitHub
- [COA athena.py (lines 705–718)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718) — GitHub
- [COA response_assembler.py (lines 514–558)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L514-L558) — GitHub
- [W3C SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping) — W3C
- [Ontop Compliance](https://ontop-vkg.org/guide/compliance.html) — Ontop
- [COA config.py (lines 113–117)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L113-L117) — GitHub
- [COA sources-stack.ts (lines 2307–2311)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2307-L2311) — GitHub
- [COA graph_build.py (lines 2007–2014)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L2007-L2014) — GitHub
- [COA config.py (line 521)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L521) — GitHub
- [COA agentic/factory.py (line 78)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/factory.py#L78) — GitHub
- [COA serve-stack.ts (lines 861–864)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864) — GitHub
- [COA agentic/__init__.py (lines 7–8)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/__init__.py#L7-L8) — GitHub
- [COA synthesizer.py (line 1418)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418) — GitHub
- [COA composition.py (lines 25–26)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26) — GitHub
- [COA decide.py (lines 228–240)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240) — GitHub
- [COA hybrid/engine.py (lines 6–9)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L6-L9) — GitHub
- [COA hybrid/engine.py (lines 130–133)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133) — GitHub
- [COA hybrid/engine.py (lines 153–175)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L153-L175) — GitHub
- [COA hybrid/verify.py (line 37)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L37) — GitHub
- [COA hybrid/verify.py (lines 113–125)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L113-L125) — GitHub
- [COA orchestrator.py (lines 1701–1705)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705) — GitHub
- [COA orchestrator.py (lines 1925–1964)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964) — GitHub
- [COA serve.md (lines 117–128)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L117-L128) — GitHub
- [COA rules_store.py (lines 1490–1498)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498) — GitHub
- [COA orchestrator.py (lines 5212–5213)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L5212-L5213) — GitHub
- [COA proposals.py (lines 3087–3089)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089) — GitHub
- [COA rules.smithy (line 209)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L209) — GitHub
- [COA rules.smithy (lines 269–275)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L269-L275) — GitHub
- [COA rules.smithy (lines 519–523)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L519-L523) — GitHub
- [COA rules.md (lines 150–166)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md#L150-L166) — GitHub
- [AWS WAF Baseline Rule Groups](https://docs.aws.amazon.com/waf/latest/developerguide/aws-managed-rule-groups-baseline.html) — AWS 문서
- [COA api-stack.ts (lines 823–829)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829) — GitHub
- [COA ontologies.md (lines 1769–1772)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772) — GitHub
- [COA sql_firewall.py (lines 1052–1079)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079) — GitHub
- [COA sql_firewall.py (lines 1398–1403)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403) — GitHub
- [COA mcp-server/server.py (lines 2040–2073)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073) — GitHub
- [COA claims.py (lines 1–8)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8) — GitHub
- [COA context_manager.py (lines 107–120)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120) — GitHub
- [COA getting-started.md (lines 195–197)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197) — GitHub

### 6. AWS Context: 관리형 컨텍스트 그래프와 '기본 자동 게시' 정책의 실체

- [AWS Context key resources](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html) — AWS 문서
- [Amazon Neptune Analytics - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html) — AWS 문서
- [AWS Context supported regions](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html) — AWS 문서
- [AWS Context extraction cost and latency](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html) — AWS 문서
- [Glue Data Catalog source in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html) — AWS 문서
- [Glue business context in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html) — AWS 문서
- [Data ontology in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html) — AWS 문서
- [Snowflake Horizon in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/snowflake-horizon.html) — AWS 문서
- [Databricks Unity Catalog in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/databricks-unity-catalog.html) — AWS 문서
- [Integrate managed Knowledge Bases with AWS Context](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html) — AWS 문서
- [Unstructured sources in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html) — AWS 문서
- [Unstructured ingestion in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-ingestion.html) — AWS 문서
- [SharePoint ACL in Bedrock Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html) — AWS 문서
- [Retrieval instructions and curation policies in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html) — AWS 문서
- [Review confidence and provenance in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html) — AWS 문서
- [GetChangeSet API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html) — AWS 문서
- [CreateCurationPolicy API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html) — AWS 문서
- [CreateAgentContext API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html) — AWS 문서
- [Context customization](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html) — AWS 문서
- [Upload query examples](https://docs.aws.amazon.com/context/latest/userguide/upload-query-examples.html) — AWS 문서
- [Upload data dictionaries](https://docs.aws.amazon.com/context/latest/userguide/upload-data-dictionaries.html) — AWS 문서
- [Ontology formal files in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-formal-files.html) — AWS 문서
- [Ontology lifecycle in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html) — AWS 문서
- [Prepare ontology file in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-prepare-file.html) — AWS 문서
- [Ontology entry points in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html) — AWS 문서
- [Agentic retrieval with custom ontology](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html) — AWS 문서
- [Business rules preserved in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html) — AWS 문서
- [How AWS Context answers questions over structured data](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html) — AWS 문서
- [How ontology grounding works](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html) — AWS 문서
- [How grounding suggestions work](https://docs.aws.amazon.com/context/latest/userguide/how-suggestions-work.html) — AWS 문서
- [How access controls apply when AWS Context queries data](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html) — AWS 문서
- [Agentic retrieval in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html) — AWS 문서
- [AgenticRetrieve API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_AgenticRetrieve.html) — AWS 문서
- [Ask a question with agentic retrieval](https://docs.aws.amazon.com/context/latest/userguide/ask-a-question-with-agentic-retrieval.html) — AWS 문서
- [Quotas and limits for retrieval](https://docs.aws.amazon.com/context/latest/userguide/quotas-and-limits-for-retrieval.html) — AWS 문서
- [Read the answer, citations, and retrieved context](https://docs.aws.amazon.com/context/latest/userguide/read-the-answer-citations-and-retrieved-context.html) — AWS 문서
- [AnyValue API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_AnyValue.html) — AWS 문서
- [RetrievedContext API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_RetrievedContext.html) — AWS 문서
- [Query tables with ExecuteSql](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html) — AWS 문서
- [ExecuteSql API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_ExecuteSql.html) — AWS 문서
- [SqlQuery API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html) — AWS 문서
- [SqlTableReference API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlTableReference.html) — AWS 문서
- [AWS Context MCP server](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html) — AWS 문서
- [Authentication and identity for MCP](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html) — AWS 문서
- [How trace analysis feedback works](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html) — AWS 문서
- [AWS Context Pricing](https://aws.amazon.com/data/context/pricing/) — AWS
- [Promote, export, and import in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html) — AWS 문서

### 7. 고르는 기준과 도입 순서: 질문·신원·리전으로 좁히기

- [Amazon Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/) — AWS
