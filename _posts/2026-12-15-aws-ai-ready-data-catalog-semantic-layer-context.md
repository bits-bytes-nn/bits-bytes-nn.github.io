---
layout: post
title: "AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)"
seo_title: "AI-Ready Data의 네 가지 축: AWS Glue·SageMaker·COA·AWS Context (파트 2)"
description: >-
  AWS Glue 비즈니스 컨텍스트, SageMaker Catalog, dbt MetricFlow on Redshift, Bedrock KB 정형 검색,
  Amazon Neptune과 클라우드 그래프 엔진 비교, COA, AWS Context의 동작 원리와 보안·조합 기준을 정리합니다.
date: 2026-12-15 12:00:00
modified: 2026-12-27
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "Amazon-Neptune", "Amazon-Bedrock"]
cover: /assets/images/insights.jpg
redirect_from:
  - /insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html
  - /tech-guides/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있으며, 이 글의 해석과 평가는 개인 의견입니다. 제품 기능, 한도와 리전 지원 현황은 **2026년 12월** 공식 문서와 공개 저장소 기준입니다.*

*시리즈 구성: 네 가지 축의 원리와 지식 그래프 모델·질의어 기초는 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서, GraphRAG 알고리즘·통제 벤치마크·AWS 비정형 구현은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, 알고리즘부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 다룹니다.*

## TL;DR

- AWS의 AI-Ready Data 생태계는 파트 1의 네 축을 따라 **카탈로그**(Glue 비즈니스 컨텍스트·SageMaker Catalog), **시맨틱·정형 질의**(dbt MetricFlow on Redshift·Bedrock KB 정형 검색), **온톨로지·컨텍스트 그래프**(오픈소스 COA·관리형 AWS Context), **그래프 바닥층**(Amazon Neptune)으로 나뉩니다.
- 카탈로그 계층에서는 상위 서비스와의 연동 경로가 먼저 투자할 곳을 정합니다. AWS Glue 비즈니스 컨텍스트(서울 지원)는 용어집과 참조 링크를 `GetAsset`·`SearchAssets` API로 제공해 AWS Context로 직결되지만, 오픈소스 COA는 기술 스키마(`GetTables`)만 읽습니다.
- **Q1(지역별 지급 보험금 합계)**처럼 매번 똑같은 숫자가 나와야 하는 결산 집계는 SQL 컴파일러 경로(Redshift 위 dbt MetricFlow 또는 COA Tier 1 고정 지표)가 맡아야 합니다. Bedrock KB 정형 검색과 AWS Context는 모두 LLM이 질의 선택·생성을 중개합니다.
- 온톨로지·컨텍스트 계층의 두 선택지는 철학이 뚜렷이 갈립니다. **COA**는 오픈소스 가상 지식 그래프(Ontop VKG)와 표준 OWL·SHACL을 직접 소유하는 대신 운영 부담과 고정비가 따르고, **AWS Context**는 관리형 Neptune Analytics와 엔진 수준 신원 전달(TIP)을 제공하는 대신 첫날부터 Cedar 큐레이션 정책을 직접 잠가야 합니다.
- 실무 조합을 가장 먼저 결정하는 제약은 **서울 리전(`ap-northeast-2`) 지원 여부**와 **최종 사용자 신원 전달 경로**입니다. 서울 완결 스택과 글로벌 3개 리전 관리형 스택을 나누어 설계해야 시행착오를 줄일 수 있습니다.

## 1. 네 가지 축 위에 올린 AWS 서비스 지도

파트 1에서는 가상의 자동차 보험사 8개 테이블(총 청구 1,200건, `shop_id` 결측 메모 184건, 사기 의심 116건)과 네 질문 **Q1~Q4**를 기준으로 네 축의 원리를 정리했습니다. 이제 그 설계도를 실제 AWS 서비스와 오픈소스 도구에 그대로 올려 보겠습니다.

### 1.1 보험사 네 질문과 서비스의 역할 분담

런타임 구조로 보면 **1축(카탈로그)**이 2·3축에 비즈니스 의미를 공급하고, **4축(Amazon Neptune)**은 3축(COA·AWS Context)과 파트 3의 비정형 GraphRAG 아래를 받치는 그래프 저장·연산 바닥층입니다.

- **Q1 집계:** 지난 분기 지역별 지급 보험금 합계는?
- **Q2 관계:** 기준 청구 `CL00044`와 정비업체(`S07`)·손해사정인(`AJ03`)이 같고 접수일 차이가 ±365일 안인 다른 청구는? *(테이블 47건 + 메모 9건 = 56건)*
- **Q3 규칙 판정:** 이 사고는 보통약관 제4조상 보상 대상인가?
- **Q4 전체 요약:** 올해 사기 의심 청구 116건에서 반복되는 수법과 건수는?

<a href="/assets/images/aws-ai-ready-map.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 파트 1의 네 가지 축 위에 배치한 AWS AI-Ready Data 핵심 서비스 지도(2026년 12월 기준). 각 축의 담당 서비스와 서울 리전 지원 여부를 한눈에 비교했습니다">
  <img src="/assets/images/aws-ai-ready-map.png" alt="AWS AI-Ready Data 핵심 서비스를 4개 축으로 배치한 draw.io 아키텍처 지도. 1축 카탈로그·거버넌스에 AWS Glue Data Catalog(2026-11 정식 출시, 서울 지원), SageMaker Catalog(DataZone 기반, 서울 지원), Lake Formation과 IAM Identity Center가 배치돼 있다. 2축 시맨틱·정형 질의에는 Redshift 위의 dbt MetricFlow와 Amazon Bedrock KB 정형 검색(서울 지원, 교차 리전 추론 주의)이 놓인다. 3축 온톨로지·컨텍스트 그래프에는 오픈소스 COA v0.4.0과 관리형 AWS Context(2026-12 정식 출시, 3개 리전, 서울 미지원)가, 4축 그래프 저장소에는 Amazon Neptune Database/Analytics와 파트 3로 이어지는 Bedrock KB GraphRAG·graphrag-toolkit이 배치돼 있다." />
</a>

파트 1에서 세운 두 설계 기준인 **구축 시점의 검증 여부**와 **질의 시점의 확률적 경계**를 각 AWS 구성요소에 적용하면 성격이 한눈에 구분됩니다.

| 축 | 핵심 구성요소 | 구축 시점 검증 방식 | 질의 시점 실행 방식 |
|---|---|---|---|
| 1. 카탈로그 | AWS Glue 비즈니스 컨텍스트 | 자동 스키마 수집 + 사람이 용어집·폼·참조 링크 등록 | 메타데이터 조회 API 제공 |
| 1. 카탈로그 | SageMaker Catalog (DataZone) | AI 추천 설명을 사람 승인 뒤 발행·구독 | 거버넌스 카탈로그 및 권한 자동 프로비저닝 |
| 2. 시맨틱·정형 | dbt MetricFlow (Redshift 위) | 사람이 지표·차원·엔티티 YAML 선언 | 컴파일러가 확정 SQL 생성(LLM은 이름만 선택) |
| 2. 시맨틱·정형 | Bedrock KB 정형 검색 | 사람이 테이블 설명과 참고 SQL(`curatedQueries`) 등록 | LLM이 매 질의마다 SQL 새로 생성·실행 |
| 3. 온톨로지·컨텍스트 | COA (오픈소스 v0.4.0) | LLM 보강 → 사람 승인 → OWL·R2RML 코드 생성 | 공식 지표 고정 실행부터 NL→SQL·Ontop·문서 검색까지 5경로 분기 |
| 3. 온톨로지·컨텍스트 | AWS Context (관리형 GA) | Glue 결정론적 수집 + 기본 정책이 다수 변경 자동 게시 | 검증 쿼리 재사용을 안내하나 LLM 에이전트가 실행 중개 |
| 4. 그래프 바닥층 | Amazon Neptune (DB / Analytics) | 전달받은 그래프 데이터 저장(자체 LLM 없음) | 전달받은 그래프 질의 실행(자체 LLM 없음) |

### 1.2 지금(2026년 12월) 관리형 AWS 서비스에 비어 있는 세 자리

아키텍처를 설계하기 전에 현재 관리형 AWS 서비스만으로 메워지지 않는 공백 세 가지를 먼저 확인해 두면 헛수고를 크게 줄일 수 있습니다.

- **관리형 지표 컴파일러 부재:** Redshift나 Athena의 일반 SQL 뷰는 고정된 조인과 그레인 하나만 얼려 두므로 팬 트랩과 캐즘 트랩을 동적으로 막지 못합니다. AWS에는 관리형 시맨틱 컴파일러가 아직 없어, AWS 공식 블로그도 Redshift 위 오픈소스 [dbt MetricFlow](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)나 파트너 솔루션([Strategy Mosaic + Bedrock AgentCore](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/)) 연동을 안내합니다.
- **관리형 Apache Ossie 지표 API 미지원:** 오픈소스 [COA](https://github.com/aws/context-ontology-accelerator)는 개방형 시맨틱 지표 교환 포맷인 Apache Ossie 가져오기를 지원합니다. 반면 AWS Context는 [기능 소개 페이지](https://aws.amazon.com/data/context/features/)에 Ossie가 언급돼 있으나 2026년 12월 기준 공개 API가 없어 자동 업로드를 전제로 PoC를 설계하면 막힙니다.
- **GA 수준의 관리형 OWL 추론 서비스 부재:** AWS Context의 사용자 정의 온톨로지는 아직 미리 보기(Preview) 단계이며([AWS Context GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)), Amazon Neptune 공식 문서에도 내장 OWL 추론 기능은 기재돼 있지 않습니다.

## 2. 카탈로그와 거버넌스: Glue 비즈니스 컨텍스트 vs SageMaker Catalog

AWS에서 카탈로그와 거버넌스를 맡는 대표 서비스는 **AWS Glue Data Catalog 비즈니스 컨텍스트**와 **Amazon SageMaker Catalog**(Amazon DataZone 기반) 두 가지입니다. 둘 다 서울 리전을 지원하지만 도입 무게와 상위 AI 서비스 연동 방식이 다릅니다.

<a href="/assets/images/aws-catalog-comparison.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Glue Data Catalog 비즈니스 컨텍스트(2026-11 GA)와 Amazon SageMaker Catalog(DataZone 기반)의 역할·API·상위 서비스 연동 비교(2026년 12월 기준)">
  <img src="/assets/images/aws-catalog-comparison.png" alt="왼쪽 AWS Glue Data Catalog(자동 검색 PutCatalogDiscovery, 용어집·메타데이터 폼·AI 참조 링크, GetAsset·SearchAssets API, glue:SendMetadata로 AWS Context 직결)와 오른쪽 Amazon SageMaker Catalog(DataZone 기반 도메인·프로젝트·발행과 구독 승인, OpenLineage 열 수준 계보, ML 모델·프롬프트 자산 포괄, COA가 DataZone 프로젝트를 만들지만 스캔 시 Glue GetTables만 읽는 연동 차이)를 비교한 draw.io 도식." />
</a>

### 2.1 AWS Glue 비즈니스 컨텍스트: 에이전트가 뜻까지 찾는 카탈로그

기존 AWS Glue Data Catalog는 S3 데이터 레이크와 Athena·Redshift가 공유하는 기술 스키마 저장소였습니다. 2026년 11월 정식 출시된 **자동 검색과 비즈니스 컨텍스트** 기능이 더해지면서, 별도 포털 없이도 에이전트가 읽는 의미 카탈로그로 확장됐습니다([Glue 비즈니스 컨텍스트 개요](https://docs.aws.amazon.com/glue/latest/dg/catalog-discovery-business-context.html), [지원 리전](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html)).

- **계정 전역 자동 검색:** `aws-catalog:PutCatalogDiscovery`를 켜면 S3(S3 Tables·S3 Vectors 포함), Redshift, Athena, RDS, Aurora, DynamoDB, Neptune, MSK(Amazon Managed Streaming for Apache Kafka), OpenSearch, SageMaker AI 자산을 자동으로 색인합니다([Glue 자동 검색](https://docs.aws.amazon.com/glue/latest/dg/catalog-auto-discovery.html)).
- **세 가지 의미 장치:** 스키마 위에 **비즈니스 용어집**("지급 보험금 = `payment.paid_amount`"), **메타데이터 폼**(`{data_tier: "Gold", owner: "결산팀", pii: true}`), **참조 링크**(취소 건 제외 규칙이 적힌 S3·위키 SQL 관행 문서)를 직접 붙입니다([비즈니스 컨텍스트](https://docs.aws.amazon.com/glue/latest/dg/catalog-business-context.html), [참조 링크](https://docs.aws.amazon.com/glue/latest/dg/catalog-reference-links.html)).

에이전트 관점에서 중요한 변화는 **호출 API의 분기**입니다. 기존 `GetTable`을 호출하면 `paid_amount DECIMAL, paid_date DATE` 같은 건조한 기술 스키마만 돌아옵니다. 반면 새 자산 API를 쓰면 Q1이 세 단계로 풀립니다([Glue 의미 검색](https://docs.aws.amazon.com/glue/latest/dg/catalog-semantic-search.html)).

1. **`SearchAssets(SearchText="지난 분기 지역별 지급액")`:** 자연어 뜻으로 `payment`와 `claim` 자산을 찾습니다.
2. **`GetAsset`:** 두 테이블에 붙은 용어집 정의(`paid_amount`), 데이터 등급 폼(`Gold`), 참조 링크(`sql-conventions.md`)를 한 번에 읽습니다.
3. **관행 문서 확인:** 링크된 SQL 관행 가이드에서 `paid_date` 기준 규칙을 확인한 뒤 질의를 작성합니다.

### 2.2 SageMaker Catalog와 Lake Formation: 조직 간 발행·구독과 세밀한 권한

**[Amazon SageMaker Unified Studio](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/what-is-sagemaker-unified-studio.html)** 안의 **SageMaker Catalog**는 Amazon DataZone을 바탕에 둔 전사 데이터·AI 마켓플레이스입니다([SageMaker Catalog](https://aws.amazon.com/sagemaker/catalog/), [Amazon DataZone](https://docs.aws.amazon.com/datazone/latest/userguide/what-is-datazone.html)). 계정 자산을 빠르게 색인하는 Glue와 달리, 생산자 팀과 소비자 팀이 승인 절차를 거쳐 데이터를 주고받는 조직 프로세스를 관리합니다.

흐름은 네 단계입니다. ① 전사 경계인 도메인 아래 ② 팀 작업 공간인 프로젝트(결산팀 생산자 vs AI개발팀 소비자)를 두고, ③ 생산자 팀이 정제 테이블과 용어집을 묶은 **데이터 제품**을 발행하면, ④ 소비자 팀이 **구독**을 요청합니다. 데이터 오너가 승인하는 순간 **AWS Lake Formation**이나 Redshift 권한이 소비자 프로젝트 IAM 역할에 자동 부여됩니다. 프로젝트 멤버 권한 세트는 AWS의 선언형 정책 언어인 Cedar로 관리되며, [OpenLineage](https://openlineage.io/docs/spec/object-model/) 기반 열 수준 계보, [비즈니스 용어집](https://docs.aws.amazon.com/sagemaker-unified-studio/latest/userguide/manage-business-glossaries.html), ML 모델·프롬프트 자산까지 함께 묶어 관리합니다.

여기서 **AWS Lake Formation이 S3에서 행·열 권한을 강제하는 원리**를 4단계로 이해해 두면 뒤의 신원 전달(TIP) 구조가 바로 와닿습니다. 일반 S3 버킷 정책(`s3:GetObject`)은 파일 단위라 특정 열이나 행만 가릴 수 없습니다. Lake Formation은 이 문제를 단기 범위 자격 증명으로 풉니다.

1. 사용자에게 S3 버킷 직접 접근 권한을 주지 않습니다.
2. Athena나 Redshift가 쿼리를 실행할 때 Lake Formation에 임시 접근 자격을 요청합니다.
3. Lake Formation이 호출자의 열 마스킹(`paid_amount` 숨김), 행 필터(`loss_region = 'SEOUL'`), 태그 기반 정책(LF-Tags)을 평가합니다.
4. 허용된 행·열 범위만 읽을 수 있는 단기 자격을 엔진에 발급해 결과를 돌려줍니다.

### 2.3 두 카탈로그의 선택 기준과 상위 서비스 연동 차이

| 비교 항목 | AWS Glue 비즈니스 컨텍스트 | SageMaker Catalog (DataZone 기반) |
|---|---|---|
| **도입 무게와 적합 용도** | 계정 단위 즉시 활성화, 에이전트 스키마 연결에 최적 | 도메인·프로젝트·승인 흐름 구성, 전사 부서 간 거버넌스 |
| **핵심 기능** | 다종 저장소 자동 검색, AI 참조 링크, `SearchAssets` | 발행·구독 자동 권한 부여, 열 수준 계보, ML·프롬프트 자산 |
| **AWS Context 연동** | 같은 Glue 연결로 용어집·폼·계보·참조 링크까지 직결 | 네이티브 직결 미지원(Glue 경유나 별도 동기화 필요) |
| **COA 연동** | 미연동(스캔 시 `GetTables`만 호출해 용어집 미수집) | COA 네임스페이스 생성 시 DataZone 프로젝트로 범위 관리 |

장차 AWS Context 도입을 염두에 둔다면 Glue 비즈니스 컨텍스트에 용어집과 참조 링크를 먼저 쌓아야 작업이 그대로 이어집니다. 반대로 전사 구독 승인과 열 계보가 핵심이라면 SageMaker Catalog를 단일 진실 원천(SSOT)으로 세우고 Glue 비즈니스 컨텍스트로 동기화해 용어 드리프트를 막아야 합니다.

## 3. 시맨틱 레이어와 정형 질의: dbt MetricFlow vs Bedrock KB 정형 검색

카탈로그가 탐색할 테이블을 좁혔다면, 이제 정형 SQL을 만들어 숫자를 계산할 차례입니다. AWS 환경의 두 대표 경로는 **Redshift 위 오픈소스 dbt MetricFlow**와 **Amazon Bedrock KB 정형 검색**입니다. 핵심 차이는 "컴파일러가 확정 SQL을 생성하느냐", "매 질문마다 LLM이 SQL을 새로 쓰느냐"입니다.

### 3.1 dbt MetricFlow on Redshift: 공식 지표(Q1)를 코드로 고정하기

AWS 공식 빅데이터 블로그가 안내하는 패턴은 Amazon Redshift 위에 오픈소스 `metricflow`를 올리는 구성입니다([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)). 운영에서는 `metricflow` 라이브러리를 FastAPI·ECS 서비스로 감싸거나 dbt Semantic Layer API·MCP(Model Context Protocol) 서버로 Redshift에 연결합니다(Athena 어댑터도 가능하지만 공식 참조 패턴은 Redshift 기준입니다).

보험사 **Q1("지난 분기 지역별 지급 보험금 합계")**은 세 단계로 처리됩니다.

1. **지표 모델 선언:** 데이터 팀이 `payment`와 `claim`의 조인 키(`primary`/`foreign`), 기준 시간(`agg_time_dimension`), 합계 지표(`total_paid_amount`)를 dbt YAML로 선언해 Git 코드 리뷰를 거칩니다.

   ```yaml
   models:
     - name: payment
       semantic_model:
         enabled: true
         name: payment
         agg_time_dimension: paid_date
       columns:
         - { name: payment_id, entity: { name: payment, type: primary } }
         - { name: claim_id,   entity: { name: claim,   type: foreign } }
         - { name: paid_date,  granularity: day, dimension: { type: time } }
       metrics:
         - { name: total_paid_amount, type: simple, agg: sum, expr: paid_amount }
     - name: claim
       semantic_model: { enabled: true, name: claim }
       columns:
         - { name: claim_id,    entity: { name: claim, type: primary } }
         - { name: loss_region, dimension: { type: categorical } }
   ```

2. **에이전트의 이름 선택:** 질문이 들어오면 에이전트는 SQL을 쓰지 않고 `metrics = ["total_paid_amount"]`, `group_by = ["claim__loss_region"]`, `time_range = "2026-07-01..2026-09-30"` 인자만 넘깁니다.
3. **그레인 안전 SQL 컴파일·실행:** MetricFlow 컴파일러가 `primary`/`foreign` 선언을 읽어 팬 트랩 없는 확정 SQL을 생성하고 Redshift에서 실행합니다. 아래는 컴파일러가 생성하는 개념 SQL입니다(이해를 돕기 위한 설명용 예시).

   ```sql
   -- MetricFlow가 생성하는 그레인 안전 SQL 개념 예시
   SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
          c.loss_region                       AS claim__loss_region,
          SUM(p.paid_amount)                  AS total_paid_amount
   FROM insurance.payment p
   LEFT JOIN insurance.claim c ON p.claim_id = c.claim_id
   WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
   GROUP BY 1, 2;
   ```

> **주의:** MetricFlow는 기본적으로 단일 DB 서비스 계정으로 Redshift에 접속합니다. 사용자별 행 수준 보안(RLS)이 필요하다면 앱·MCP 계층에서 호출자 속성을 Redshift 세션 변수나 별도 DB 역할로 전달해 RLS를 강제하고 직접 접속을 차단해야 합니다(뒤의 정형 질의 경로 보안 경계 비교 참조).

### 3.2 Bedrock KB 정형 검색: 빠른 관리형 NL→SQL의 원리와 경계

별도 시맨틱 모델링 없이 기존 Redshift나 Glue Data Catalog 테이블에 자연어 질의를 빠르게 붙이고 싶을 때 쓰는 관리형 기능이 **Amazon Bedrock Knowledge Bases 정형 검색**(`type: SQL`)입니다([정형 데이터 저장소 연결](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html)). 실행 엔진은 Amazon Redshift(Provisioned 또는 컴퓨팅 단위 RPU 과금인 Serverless)이며, S3 위의 Glue 테이블도 Redshift Spectrum 외부 테이블로 조회할 수 있습니다(외부 테이블 역시 Redshift 컴퓨팅 비용이 발생합니다).

동기화(`StartIngestionJob`)는 테이블의 **행 데이터가 아니라 스키마 메타데이터만** 지식 베이스에 적재합니다([스키마 동기화](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-data-source-structured-sync-ingest.html)). 질의 시점에는 목적에 따라 세 API를 골라 호출합니다.

| API | 돌려주는 것 | 실무 활용 |
|---|---|---|
| **`GenerateQuery`** | 생성된 SQL 문장만 반환 | 백엔드가 SQL을 린트·검증한 뒤 직접 실행할 때 |
| **`Retrieve`** | Redshift 실행 결과 행 | 구조화된 표 데이터를 앱 UI나 후처리 코드로 넘길 때 |
| **`RetrieveAndGenerate`** | 실행 결과 기반 자연어 답변 | 최종 사용자용 Q&A 응답을 바로 만들 때 |

도메인 용어를 안내하는 설정이 `QueryGenerationContext`([API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html))와 질문-SQL 예시 `curatedQueries`([API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html))입니다. 아래에서 `awsdatacatalog`는 Redshift가 Glue Data Catalog를 가리키는 기본 이름입니다.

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

운영 전에 확인해야 할 네 가지 구조적 제약은 아래와 같습니다.

| 제약 항목 | 실제 동작과 주의점 |
|---|---|
| **참고 힌트 비결정성** | `curatedQueries`는 컴파일 규칙이 아니라 프롬프트 참고 예시입니다. `INCLUDE`/`EXCLUDE` 목록 역시 DB 권한을 대신하는 보안 경계가 아닙니다. |
| **KB당 단일 인증 수단** | KB 하나에 IAM 역할, Redshift DB 사용자(Serverless 미지원), Secrets Manager 비밀 중 하나만 고정됩니다(Glue 조회는 IAM 전용, [권한 설정](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)). 권한 등급이 10개면 KB도 10벌 관리해야 합니다. |
| **서울 자동 교차 리전 추론(CRIS)** | 서울 리전을 지원하지만([지원 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html)), 2026년 5월 10일부터 SQL 생성에 자동 교차 리전 추론이 기본 적용됩니다([CRIS 문서](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html)). 원본 행 데이터는 서울 Redshift에 머물지만 **질문·스키마 설명·`curatedQueries` 프롬프트가 국외 리전에서 처리**될 수 있습니다. |
| **스키마 드리프트** | 원본 테이블 열이 바뀌면 `StartIngestionJob`을 다시 돌리고 `curatedQueries`도 수동 갱신해야 합니다. |

즉, **공식 결산 지표(Q1)는 dbt MetricFlow로 고정**하고, **임시·탐색적 자연어 질의에 Bedrock KB 정형 검색을 보조로 두는 분업**이 안전합니다.

## 4. 그래프 바닥층: Amazon Neptune과 클라우드 그래프 엔진 비교

이제 COA와 AWS Context의 바닥층을 이루는 **Amazon Neptune**과 주요 클라우드 그래프 엔진의 차이를 정리하겠습니다. Neptune 자체에는 LLM이 없지만, Neptune의 두 엔진 구조와 물리적 제약이 위 계층 아키텍처를 직접 결정합니다(LPG·RDF 모델과 openCypher·SPARQL·Gremlin 문법 기초는 파트 1 참조).

### 4.1 Neptune이 Database와 Analytics 두 엔진으로 나뉜 이유

두 엔진이 나뉜 이유는 워크로드의 물리적 성격이 정반대이기 때문입니다.

- **Amazon Neptune Database (OLTP):** 디스크·클러스터 기반의 다중 가용 영역 고가용성 DB입니다. "`CL00044` 단건과 연결된 정비업체·손해사정인을 밀리초 단위로 조회"하는 실시간 트랜잭션과 표준 RDF 온톨로지 저장에 맞습니다.
- **Amazon Neptune Analytics (OLAP):** 그래프 전체와 임베딩 벡터를 메모리에 통째로 올려 PageRank·커뮤니티 탐지 같은 전역 알고리즘과 벡터+그래프 하이브리드 검색을 고속 처리합니다. 보통 S3나 Neptune DB 스냅숏에서 일괄 적재하며 실시간 변경 데이터 캡처(CDC) 자동 동기화 구조는 아닙니다.

| 비교 항목 | Amazon Neptune Database | Amazon Neptune Analytics |
|---|---|---|
| **주 용도** | 표준 온톨로지(RDF) 저장, 실시간 OLTP 조회 | 컨텍스트 그래프, GraphRAG, 인메모리 분석(OLAP) |
| **모델과 질의어** | LPG(openCypher·Gremlin) + RDF(SPARQL 1.1) | openCypher 전용(RDF 파일은 가져와 LPG로 투영) |
| **내장 벡터 인덱스** | 미기재(OpenSearch 등 별도 벡터 DB 병행 필요) | 그래프당 1개의 고정 차원 임베딩 벡터 인덱스 내장 |
| **IAM 접근 제어 단위** | 클러스터 단위(2026-07 리소스 태그 기반 접근 제어 TBAC 추가) | 그래프 단위(리소스 태그 조건 지원) |
| **대표 상위 서비스** | COA | AWS Context, Bedrock KB GraphRAG |

*참고: [Neptune FAQ](https://aws.amazon.com/neptune/faqs/), [Neptune Analytics 질의](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html), [벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html), [IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [TBAC 발표](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac), [Neptune 요금](https://aws.amazon.com/neptune/pricing/).*

Neptune Analytics의 용량·과금 방식은 상시 프로비저닝과 간헐 세션 두 가지로 나뉩니다([그래프 유형 선택](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html), [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html), [한도·리전](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/analytics-limits.html)).

| 용량 모델 | 최소 크기와 단위 (NCU = Neptune 용량 단위) | 과금·탄력성 | 서울 리전(2026-12) |
|---|---|---|---|
| **프로비저닝 그래프** | 최소 `16 m-NCU` (메모리 최적화 단위, 약 16 GB 메모리급) | 시간당 상시 과금(자동 축소 없음) | 지원 *(단, AZ `ap-northeast-2d` 제외)* |
| **Neptune Graph Sessions** *(2026-11 출시)* | `4` 또는 `8 s-NCU` (세션 단위, 1 GiB RAM·0.25 vCPU) | 초 단위 과금, 유휴 15분 자동 정지·20초 이내 재개, CPU 버스트(~2배) 무료·메모리 확장 최대 2배 과금 | **미지원** |

### 4.2 주요 클라우드 그래프 엔진 비교: Neptune vs Neo4j vs Spanner Graph

AWS 밖 선택지까지 나란히 놓으면 각 엔진의 포지션이 선명해집니다.

| 엔진 | 지원 모델 | 질의어 | 벡터·알고리즘 특징 | 주 용도 |
|---|---|---|---|---|
| **Amazon Neptune Database** | LPG + RDF (교차 질의 불가) | openCypher, Gremlin, SPARQL 1.1 | 내장 벡터 없음(OpenSearch 병행) | 표준 RDF 온톨로지·OLTP 그래프(COA) |
| **Amazon Neptune Analytics** | LPG (RDF 로드 후 openCypher) | openCypher | 그래프당 1개 고정 차원 벡터 + 인메모리 알고리즘 | AWS Context, Bedrock KB GraphRAG |
| **Neo4j Aura / Enterprise** | LPG | Cypher (ISO [GQL](https://www.iso.org/standard/76120.html) 호환; GraphQL과 무관) | 내장 벡터·전문 검색 + Graph Data Science([GDS](https://neo4j.com/docs/graph-data-science/current/))·Bloom 시각화 | 앱 그래프, RAG 통합, 멀티클라우드 |
| **Google Spanner Graph** | LPG (관계형 테이블 투영) | GQL + SQL 안 [SQL/PGQ](https://www.iso.org/standard/79473.html) `GRAPH_TABLE` ([개요](https://cloud.google.com/spanner/docs/graph/overview)) | Spanner 벡터 검색 연동 | 글로벌 분산 SQL + ETL 없는 그래프 조회 |

AWS VPC·IAM 안에서 AWS Context나 Bedrock KB와 깊게 엮어야 하면 **Amazon Neptune**이, 풍부한 그래프 알고리즘(GDS)·시각화·멀티클라우드가 우선이면 **Neo4j Aura**가, 이미 Google Cloud Spanner 위 관계형 데이터를 ETL 없이 그래프로 투영하려면 **Spanner Graph**가 유리합니다.

### 4.3 상위 아키텍처를 결정하는 Neptune의 세 가지 물리 제약

1. **모델 분리와 단일 고정 차원 벡터 인덱스:** Neptune Database는 한 클러스터에 RDF와 LPG를 함께 저장할 수 있지만 내부 엔진이 분리돼 교차 질의가 불가능합니다. 그래서 COA는 온톨로지(RDF)와 문서 렉시컬 그래프(LPG)에 질의를 따로 보내 합칩니다. Neptune Analytics는 그래프당 하나의 고정 차원 벡터 인덱스만 지원하므로 임베딩 모델을 바꾸면 새 그래프를 만들어 재적재해야 합니다.
2. **리소스 단위 IAM 경계와 멀티테넌트 비용:** Neptune 데이터 평면 IAM과 TBAC는 개별 노드 라벨이나 네임드 그래프가 아니라 **클러스터 또는 그래프 리소스 단위**로 적용됩니다([IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html)). 고객사 50곳을 상시 프로비저닝 그래프로 격리하면 `50 × 16 = 800 m-NCU` 상시 비용이 발생합니다.
3. **내장 OWL 추론 부재:** Neptune 자체에 OWL 추론 엔진이 없으므로, 추론이 필요하면 두 길 중 하나를 고릅니다. 첫째는 COA처럼 **Ontop VKG**를 앞에 두어 [OWL 2 QL](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL) 범위를 질의 시점 SQL로 재작성하는 길([Ontop 개념](https://ontop-vkg.org/guide/concepts.html))이고, 둘째는 **Neptune Streams + Lambda**로 변경분을 ECS 위의 인메모리 규칙 엔진 **RDFox**에 동기화해 미리 추론·저장하는 길입니다([Neptune + RDFox](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/)).

> **참고:** Neptune Analytics에 RDF 데이터를 들여올 때는 언어 태그(`"청구"@ko`)가 일반 문자열(`"청구"`)과 비교·정렬에서 다르게 취급됩니다([RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html)). 또한 관리형 Bedrock KB GraphRAG는 자동 확장을 지원하지 않으며 KB 삭제 후에도 그래프가 남아 계속 과금됩니다([Bedrock KB GraphRAG](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html)).

## 5. 오픈소스 참조 구현 COA: 가상 지식 그래프와 계층 라우팅

**[Context Ontology Accelerator(COA)](https://github.com/aws/context-ontology-accelerator)**는 AWS가 Apache-2.0 라이선스로 공개한 오픈소스 참조 구현(v0.4.0 기준)입니다. 데이터 레이크 테이블에서 표준 OWL 온톨로지·R2RML 매핑·SHACL 규칙을 만들고, 질문 성격에 따라 가장 안전한 경로로 라우팅하는 전 과정을 자사 계정에 직접 배포해 소유할 수 있습니다.

COA의 핵심은 파트 1에서 다룬 **가상 지식 그래프(VKG / OBDA, Ontology-Based Data Access)**입니다. 수천만 행의 보험 청구를 그래프 DB에 복사하는 대신, ECS/Fargate에서 도는 **Ontop 5.5.0**이 질의 시점에 SPARQL을 SQL로 번역해 Athena JDBC로 S3 원본 테이블을 실시간 조회합니다(Athena는 질의당 1~5초 시작 지연과 스캔 TB당 과금이 따르므로 파티션 프루닝이 중요합니다). 또한 개방형 지표 교환 포맷인 Apache Ossie 가져오기도 지원합니다.

<a href="/assets/images/coa-architecture.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 구축 파이프라인과 서빙 아키텍처. 스키마 스캔·LLM 보강·사람 승인을 거쳐 OWL과 R2RML을 배포하고, 서빙 시 라우터가 질문 유형에 따라 다섯 경로로 분기합니다">
  <img src="/assets/images/coa-architecture.png" alt="COA v0.4.0의 구축 흐름(네임스페이스·태그 설정, Glue 스캔, LLM 보강, 데이터 담당자 승인, OWL·R2RML 생성, HermiT 검증과 버전 게시, Neptune·OpenSearch·Ontop 배포)과 서빙 흐름(라우터, Tier 1~3·Deep Reasoning·Hybrid, SQL 방화벽·Cedar, Ontop 5.5.0, Athena, 런타임 SHACL)을 AWS 공식 아이콘으로 정리한 draw.io 아키텍처 도식." />
</a>

*COA 공개 저장소([aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator), Apache-2.0)의 아키텍처 개념을 바탕으로 재구성했습니다.*

### 5.1 구축 원리: 사람 승인과 결정론적 OWL·R2RML 컴파일

COA의 구축 파이프라인은 "LLM은 초안 제안만, 최종 파일 생성은 결정론적 코드가"라는 원칙을 따릅니다.

1. **네임스페이스 격리와 스캔·보강:** 도메인 격리 단위인 네임스페이스 태그를 Glue DB와 S3 버킷에 붙입니다. 스캐너가 Glue 스키마와 Athena 표본 행(민감 테이블은 포함·제외 필터로 차단)을 읽으면 LLM이 테이블 설명, 동의어, 외래 키 후보 초안을 제안합니다.
2. **사람 승인과 코드 컴파일:** 데이터 담당자가 초안을 승인하면 결정론적 코드가 테이블을 `owl:Class`로, 외래 키를 `owl:ObjectProperty`와 R2RML 조인 규칙으로 컴파일합니다(공개 어휘 Schema.org 그라운딩 순위 매기기에만 LLM 보조).
3. **논리 검증과 배포:** OWL 추론기 **HermiT**이 모순을 검사한 뒤 사람 승인을 거쳐 S3 불변 버전 스냅숏으로 게시합니다. 배포 단계가 이 스냅숏을 Neptune Database, OpenSearch 개념 임베딩, Ontop 컨테이너에 반영하고, 비정형 문서는 별도 `graphrag-toolkit` 렉시컬 그래프로 구축합니다.

### 5.2 서빙 원리: 보험사 Q1~Q4가 다섯 경로로 갈라지는 과정

질문이 들어오면 COA 라우터는 호출자의 Amazon Cognito JWT를 검증한 뒤, 먼저 등록된 공식 지표에 일치하는지 확인하고 아니면 경량 LLM 분류기로 다섯 경로 중 하나를 고릅니다([COA 서빙 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md)). 모든 정형 SQL은 Athena 실행 직전 구문 트리(AST) 기반 **SQL 방화벽**과 **Cedar 권한 검사**(`SELECT` 전용, 교차 네임스페이스 차단)를 거치며, 개인정보 익명화 가드레일도 이 서빙 입출력 계층에서 동작합니다.

<a href="/assets/images/coa-question-routing.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 질문 라우팅과 다섯 서빙 경로. 코드 기반 빠른 경로와 LLM 분류기를 거쳐 Tier 1 거버넌스 지표, Tier 2 정형 질의(NL→SQL·Ontop), Tier 3 문서 검색, Deep Reasoning, Hybrid 경로로 분기합니다">
  <img src="/assets/images/coa-question-routing.png" alt="COA v0.4.0 질문 라우팅 draw.io 도식. 사용자 질문과 Cognito JWT가 라우터의 빠른 경로와 분류기를 지나 Tier 1 거버넌스 지표, Tier 2 정형 질의(NL→SQL 우선 및 Ontop 폴백), Tier 3 렉시컬 그래프 문서 검색, Deep Reasoning 다단계 추론, Hybrid(SQL 후보 추출 뒤 문서 예/아니오 검증과 코드 집계)로 분기하고 SQL 방화벽·Cedar, Ontop 5.5.0, Athena, 런타임 SHACL로 연결되는 흐름을 보여 준다." />
</a>

보험사 네 질문이 COA를 통과하는 실제 경로를 따라가 보겠습니다.

- **Q1 (지역별 지급액) → Tier 1 거버넌스 지표:** 분류기가 Q1을 Tier 2로 오분류하면 비결정적 LLM SQL이 실행됩니다. 재무 API에서는 지표 SQL을 사전 등록해 두고, `POST /namespaces/{namespaceId}/query` 호출 시 아래처럼 `tierOverride: 1`과 `{name, value}` 동등 필터 형식의 `dimensions`를 지정해 LLM을 우회합니다.

  ```json
  { "query": "지난 분기 서울 지역 지급 보험금 합계", "tierOverride": 1, "dimensions": [{ "name": "loss_region", "value": "SEOUL" }] }
  ```

- **Q2 (`CL00044` 연결 청구) → Tier 2 정형 질의:** 기본 모드(`nl_to_sql_first`)는 R2RML로 매핑된 스키마만 문맥에 넣어 NL→SQL을 시도하고, 실패하거나 빈 결과가 나오면 NL→SPARQL → Ontop 5.5.0(OWL 2 QL→SQL 재작성) → Athena 경로로 폴백합니다(폴백 시 LLM과 Athena가 두 번 실행돼 지연이 늘어납니다).
- **Q3 (약관 제4조 판정) → SQL + Rules SHACL + Tier 3 약관 검색:** 날짜 조건은 SQL과 Rules 저장소 런타임 SHACL로 검사하고, 약관 문구 해석은 Tier 3 문서 렉시컬 그래프에서 인용 문장을 모읍니다.
- **Q4 (사기 수법 116건) → `Hybrid` 또는 `Deep Reasoning`:** `Hybrid`는 SQL로 후보 116건을 먼저 잠근 뒤 각 메모를 LLM이 판정하고 최종 건수는 코드가 합산합니다. 복합 탐색과 서술 종합이 필요하면 `Deep Reasoning`이 SQL과 문서 검색을 여러 차례 오갑니다.

> **행 절단 주의:** COA는 Athena 실행 시 기본 `LIMIT 1000`을 자동 부여하며, Tier 3와 Deep Reasoning의 LLM 답변 합성에는 **상위 20행**만 전달됩니다. 정확한 전체 숫자는 응답 JSON의 `queryUsed` 필드를 꺼내 직접 대조해야 합니다.

### 5.3 COA 운영 전 반드시 챙길 네 가지 함정

운영에 들어가기 전에 특히 조심해야 할 첫 번째 함정은 **AI 추론 외래 키(FK)의 연쇄 승인**입니다([COA 원천 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md)). 예를 들어 LLM이 잘못된 FK 후보를 `PENDING_REVIEW` 상태로 올렸다고 해 봅시다. 담당자가 FK 목록을 먼저 거절하지 않고 테이블 승인 버튼을 누르면, 그 잘못된 FK가 자동으로 함께 승인돼 R2RML 매핑에 반영되고 이후 모든 질의에서 팬 트랩을 일으킵니다.

| 승인 작업 | `PENDING_REVIEW` 상태 AI 추론 FK | 이전에 거절한 열·FK | 권장 절차 |
|---|---|---|---|
| **개별 테이블 승인** | 자동 승인됨 | **다시 승인으로 덮어씀** | 거절 항목이 있는 테이블은 개별 재승인 금지 |
| **원천 일괄 승인** | 자동 승인됨 | 거절 상태 유지 | **FK 목록 먼저 검토·거절 → 원천 일괄 승인** |

나머지 세 가지 운영 주의점도 체크리스트로 챙겨야 합니다.

1. **런타임 SHACL(파이썬 검증기 `pyshacl`)의 출처:** 구축 시 만들어진 `shapes.ttl`은 서빙 컨테이너에 자동 배포되지 않습니다. 런타임 검증을 켜려면 COA의 **Rules 저장소**에 규칙을 별도 게시해야 하며, Tier 1 공식 지표는 기본적으로 검사를 건너뛰도록 설정돼 있습니다([COA 규칙 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md)).
2. **Glue 비즈니스 컨텍스트 단절:** COA는 스캔 단계에서 Glue `GetTables`만 호출하므로 `GetAsset`의 용어집과 참조 링크가 자동 유입되지 않습니다.
3. **직접 배포 부담과 유휴 고정비:** 17개 AWS CDK(Cloud Development Kit) 스택을 직접 관리해야 합니다. 기본 구성(Neptune DB, OpenSearch Serverless 최소 컴퓨팅 단위 OCU, ECS·Ontop, NAT 게이트웨이 등)은 유휴 상태에서도 `us-east-1` 정가(2026-10 기준) **월 약 1,600달러** 수준의 고정비가 들며 Bedrock 토큰과 Athena 스캔비는 별도입니다([COA 시작 가이드](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md)).

## 6. 관리형 컨텍스트 그래프 AWS Context: 구축, Cedar 큐레이션, 질의

17개 스택과 상시 고정비를 직접 떠안기 어려운 팀을 위해 AWS가 2026년 12월 1일 정식 출시(GA)한 관리형 서비스가 **AWS Context**입니다([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)). 계정 안에 최상위 **Agent Context**를 만들면 뒤에 관리형 Amazon Neptune Analytics 그래프가 자동 연결돼 카탈로그·검증 쿼리·사전·온톨로지·문서 지식을 하나로 엮습니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html), [Neptune 연동](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html)).

2026년 12월 기준 지원 리전은 `us-east-1`, `us-west-2`, `eu-west-1` 세 곳뿐이며 **서울 리전은 미지원**입니다([지원 리전](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html)). 과금은 수집·큐레이션·질의 작업량 단위인 **agent unit당 0.04달러**(Glue 정형 원천 그래프 저장 무료, 하류 Redshift·RDS 등 쿼리 비용 별도)입니다([요금](https://aws.amazon.com/data/context/pricing/)).

<a href="/assets/images/aws-context-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 관리형 AWS Context의 구축, 변경 세트·Cedar 큐레이션 정책, AgenticRetrieve 질의 및 호출 측 ExecuteSql 검증 흐름(2026년 12월 기준)">
  <img src="/assets/images/aws-context-flow.png" alt="AWS Context의 구축과 질의 흐름을 정리한 draw.io 도식. 상단 구축 영역에서는 Glue Data Catalog(비즈니스 컨텍스트 포함), 검증된 쿼리·데이터 사전·온톨로지 가져오기, Bedrock 관리형 KB 문서가 변경 세트와 Cedar 큐레이션 정책을 거쳐 기본 자동 게시 경로와 사람 검토 대기열(온톨로지 그라운딩·추적 분석·설정한 엔티티 해소)로 나뉘어 관리형 Neptune Analytics 그래프에 반영된다. 하단 질의 영역에서는 MCP/SDK 호출이 AgenticRetrieve와 원천 실행을 거친 뒤, Glue 원천에서 반환된 sourceQuery를 ExecuteSql로 재실행해 숫자를 검증하는 흐름을 보여 준다." />
</a>

### 6.1 수집과 그래프화: Glue 직결, 내장 Data 온톨로지, 질의 루프

AWS Context의 데이터 흐름은 네 단계로 단순하게 이해할 수 있습니다.

1. **다중 원천 수집:** Glue Data Catalog를 연결하면 스키마와 비즈니스 컨텍스트(용어집·폼·계보·참조 링크)를 LLM 없이 결정론적으로 가져옵니다([Glue 원천 연동](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html), [Glue 비즈니스 컨텍스트 연동](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html)). 여기에 분석가가 검증된 쿼리(`ValidSql`), 데이터 사전, 사용자 정의 OWL 온톨로지를 올리고, 필요하면 Bedrock 관리형 KB를 연결해 비정형 문서에서 엔티티와 관계를 추출합니다([비정형 원천](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html)).
2. **내장 Data 온톨로지와 그라운딩:** 수집된 자산은 내장 Data 온톨로지의 `Concept`, `Metric`, `ValidSql`, `joinsTo` 노드로 정리됩니다([Data 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html)). 사용자 정의 온톨로지를 올리면 `payment` 테이블을 `ins:InsurancePayment` 개념에 잇는 그라운딩 제안이 생성됩니다([그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html)).
3. **변경 세트와 큐레이션:** 그래프에 들어오는 모든 쓰기는 **변경 세트(Change Set)**로 묶여 Cedar 큐레이션 정책을 통과합니다([출처·신뢰도 검토](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html)).
4. **에이전트 질의(`AgenticRetrieve`)와 `ExecuteSql` 재검증:** MCP나 SDK로 질문이 들어오면 `AgenticRetrieve`가 그래프에서 관련 테이블·용어·`ValidSql`·조인 경로를 모아 SQL을 생성·실행하고 인용(`citations`)·실행 SQL(`sourceQuery`)과 함께 답을 반환합니다([정형 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html), [AgenticRetrieve](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html)).

> **수집 시 자주 놓치는 세 가지:**
> - **동일 리전과 `glue:SendMetadata`:** 모든 연결 원천과 KB는 Agent Context와 **같은 리전**에 있어야 합니다. 수집 역할에 `glue:SendMetadata` 권한이 빠지면 오류 없이 0건만 수집되며, 나중에 권한을 붙여도 자동 복구되지 않으므로 **원천 연결을 삭제 후 재생성**해야 합니다.
> - **비정형 ACL(문서 접근 제어 목록) 잔류:** Bedrock KB 문서는 수집 시점 ACL 복사본을 저장하고 반환 직전 실시간 재확인(`bedrock:GetDocumentContent`)을 거치지만, 원천 KB가 재동기화되지 않았거나 재확인 권한이 없으면 권한이 회수된 문서 사실이 일시 잔류할 수 있습니다([비정형 ACL 동기화](https://docs.aws.amazon.com/context/latest/userguide/source-acls-unstructured-sync.html)).
> - **현재 Preview 기능:** 사용자 정의 OWL 온톨로지, 외부 카탈로그 시맨틱 뷰(Snowflake Horizon·Databricks Unity), 변경 세트를 거치지 않고 계정 수준 초안을 만들어 사람이 게시하는 문서 유도 온톨로지, 대화 학습(`TRACE_ANALYSIS`)은 미리 보기 단계입니다.

### 6.2 변경 세트(Change Set)와 Cedar 큐레이션 정책 읽는 법

보험사 메모에서 `"대성모터스 7호점"`과 `"대성모터스 8호점"`이 잘못 합쳐지거나 LLM이 틀린 사실을 추출하면 그래프 전체가 오염됩니다. AWS Context에서는 모든 변경이 **Git Pull Request의 diff 묶음**과 같은 변경 세트로 들어온 뒤 Cedar 정책 판정을 받습니다([큐레이션 정책](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html), [GetChangeSet](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html), [CreateCurationPolicy](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html)).

백엔드 개발자가 가장 주의할 점은 **AWS Context의 기본 정책(`Review-trace-and-grounding-changes`)이 다수의 변경을 검토 없이 즉시 자동 게시한다**는 사실입니다.

| 변경 활동 (`generatedBy`) | 기본 정책 동작 | 운영 권장 |
|---|---|---|
| `ONTOLOGY_GROUNDING` (테이블-온톨로지 매핑) | 사람 검토 대기열 (**14일 미검토 시 자동 거절**) | 대기열 유지 |
| `TRACE_ANALYSIS` (대화 피드백 학습, Preview) | 사람 검토 대기열 | 대기열 유지 |
| `ENTITY_RESOLUTION` (엔티티 병합) | `entityResolutionConfig`가 대기열로 보냄 | 커스텀 Cedar로 검토 대기열 고정 |
| `DATA_SOURCE_EXTRACTION` (LLM 문서 추출) | **즉시 자동 게시** | 커스텀 Cedar로 대기열 전환 |
| `IMPORT_*_TASK` (파일 가져오기) / `DIRECT_MODIFICATION` | **즉시 자동 게시** | 커스텀 Cedar로 대기열 전환 |

또한 AWS Context의 큐레이션 Cedar는 일반 API 인증용 표준 Cedar와 동작 방식이 세 가지 다릅니다([CreateAgentContext](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html)).

| 비교 항목 | 표준 Cedar (일반 권한 제어) | AWS Context 큐레이션 Cedar |
|---|---|---|
| **`forbid`의 의미** | 요청 거부 (HTTP 403) | **자동 게시(`PublishChangeSet`) 중단 → 사람 검토 대기열로 이동** |
| **명시하지 않은 활동** | 기본 거부 (default-deny) | **단독 `forbid`만 넣어도 나머지 활동(Glue 수집 등)은 암묵적 자동 허용** |
| **커스텀 정책 적용 방식** | 기존 정책에 합산 | **`curationPolicyIds` 지정 시 기본 정책을 통째로 대체(replace)** |

기본 정책을 대체하므로, 아래처럼 기존 `ONTOLOGY_GROUNDING`·`TRACE_ANALYSIS`까지 빠짐없이 한 번에 `forbid`에 묶어 두어야 합니다.

```text
forbid (
  principal,                                            // 모든 호출 주체·서비스에 적용
  action == AWS::Context::Action::"PublishChangeSet",   // '::'는 네임스페이스 구분자
  resource is AWS::Context::ChangeSet                   // 대상 리소스 타입 가드
)
when {
  resource has generatedBy &&                           // 필드 존재 여부 안전 검사
  (resource.generatedBy == AWS::Context::Activity::"ONTOLOGY_GROUNDING" ||
   resource.generatedBy == AWS::Context::Activity::"TRACE_ANALYSIS" ||
   resource.generatedBy == AWS::Context::Activity::"DATA_SOURCE_EXTRACTION" ||
   resource.generatedBy == AWS::Context::Activity::"ENTITY_RESOLUTION" ||
   resource.generatedBy == AWS::Context::Activity::"DIRECT_MODIFICATION" ||
   resource.generatedBy == AWS::Context::Activity::"IMPORT_VERIFIED_QUERIES_TASK" ||
   resource.generatedBy == AWS::Context::Activity::"IMPORT_DATA_DICTIONARY_TASK" ||
   resource.generatedBy == AWS::Context::Activity::"IMPORT_ONTOLOGY_TASK")
};
```

### 6.3 운영 전 확인할 나머지 세 가지 경계

1. **SHACL과 OWL 제약은 프롬프트 안내문:** COA의 Rules 저장소처럼 질의 결과 행을 코드로 차단하지 않고, 온톨로지의 업무 규칙을 에이전트가 참고할 지침 문장으로 풀어 프롬프트에 넣습니다([사용자 정의 온톨로지 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html), [업무 규칙 보존](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html)). 엄격한 규제 판정(Q3)의 최종 차단막은 애플리케이션이나 SQL 제약에 두어야 합니다.
2. **SQL 컴파일러 부재와 행 절단 한도:** `ValidSql` 재사용을 안내하지만 SQL 컴파일러 없이 LLM 에이전트가 실행을 중개합니다. 특히 `AgenticRetrieve`가 답변 합성에 읽는 행은 **최대 50행**이므로, Q2(56건)나 Q4(116건)처럼 전수 목록·정확한 집계가 필요하면 응답의 `sourceQuery`를 꺼내 **Glue 원천에 `ExecuteSql`로 재실행**해 대조해야 합니다([ExecuteSql 가이드](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html)).

   | API | 대상 원천 | 결과 행·크기·시간 한도 |
   |---|---|---|
   | **`AgenticRetrieve`** | Glue 내장 SQL, Redshift, Aurora, RDS for Oracle 등 | 답변 합성용 최대 **50행** |
   | **`ExecuteSql`** | **Glue Data Catalog 연결 전용** (Redshift·교차 계정 미지원) | 최대 50,000행 절단, 5 MiB 초과 시 절단 없이 오류, 30초 타임아웃, 계정당 동시 2건 |

3. **`accessConfig` 고정:** `GLUE_DATA_CATALOG`와 `BEDROCK_KNOWLEDGE_BASE` 연결에서 호출자 자격을 쓸지 공유 데이터 접근 역할을 쓸지(`accessConfig`)는 연결 생성 시점에 고정됩니다. 기존 역할 ARN을 다른 역할로 교체할 수는 있지만 나중에 역할을 추가하거나 제거할 수는 없으므로, 모드를 바꾸려면 연결을 삭제 후 다시 만들어야 합니다([Glue 원천 연동](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html), [접근 제어 동작](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)).
4. **MCP 쓰기 권한 분리:** AWS Context MCP 서버는 검색 도구와 함께 변경 세트 생성·승인 쓰기 도구도 노출합니다([MCP 서버](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html), [MCP 인증](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)). 프롬프트 지시문이 아니라 **에이전트 IAM 역할에서 읽기 전용 권한만 허용**해야 안전합니다.

## 7. 신원 전달과 보안 경계: 권한 없는 영업사원이 Q1을 물었을 때

데이터 거버넌스에서 가장 위험한 사고는 `payment` 테이블 권한이 없는 영업사원 김대리가 높은 권한을 가진 AI 챗봇 역할을 거쳐 지급 금액을 읽어 내는 **혼동된 대리인(confused deputy) 권한 상승**입니다.

<a href="/assets/images/identity-path.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 지급 테이블 권한이 없는 영업 사원이 Q1을 물었을 때 세 신원 전달 경로의 동작 차이. 공유 서비스 역할은 행이 노출되고, COA는 시맨틱 레이어 안에서 차단하며, AWS Context + TIP는 데이터 엔진에서 원시 SQL까지 차단합니다">
  <img src="/assets/images/identity-path.png" alt="지급 테이블 권한이 없는 영업 사원의 Q1 질의를 세 경로로 비교한 draw.io 도식. 1경로 공유 서비스 역할(Bedrock KB 정형 검색 등)은 데이터 엔진이 공유 역할만 보아 지급 행을 그대로 반환하고, 2경로 COA는 Cognito JWT로 SQL 방화벽과 Cedar에서 Athena 실행 전에 payment 접근을 차단하지만 직접 Athena IAM 권한이 있으면 우회 가능하며, 3경로 AWS Context + IAM Identity Center TIP는 Lake Formation과 데이터 엔진이 최종 사용자 신원으로 원시 SQL 실행 자체를 차단한다." />
</a>

### 7.1 왜 일반 SigV4로는 혼동된 대리인을 막지 못하나

백엔드 개발자가 자주 묻는 질문은 이렇습니다. *"AWS API 호출에 암호화 서명인 SigV4를 붙였으니 보안이 적용된 것 아닌가?"*

영업사원 김대리(`payment` 권한 없음)가 사내 AI 챗봇(`role/ChatbotAppRole`)에 Q1을 물었을 때, **하류 데이터 엔진이 실제로 보는 신원**을 비교하면 차이가 바로 드러납니다.

- **일반 SigV4:** 엔진이 보는 호출자 = `ChatbotAppRole` (앱의 공유 IAM 역할). 엔진은 김대리의 존재를 모른 채 앱 역할 권한으로 `payment`를 허용해 **지급 금액이 유출됩니다.**
- **IAM Identity Center TIP 적용:** 엔진이 보는 호출자 = `ChatbotAppRole` + **최종 사용자 `kim@company` 컨텍스트**. Lake Formation과 Redshift가 김대리 본인의 권한을 평가해 **엔진 수준에서 `payment` 접근을 거부합니다.**

### 7.2 IAM Identity Center TIP 6단계 홉과 엔진별 실행 차이

AWS의 통합 로그인 서비스인 IAM Identity Center가 제공하는 **Trusted Identity Propagation(TIP)**([TIP 공식 문서](https://docs.aws.amazon.com/singlesignon/latest/userguide/trustedidentitypropagation-overview.html))은 최종 사용자 신원을 아래 6단계 홉으로 데이터 엔진 끝까지 넘깁니다.

<a href="/assets/images/aws-tip-hop-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: IAM Identity Center TIP가 사내 IdP에서 Lake Formation·Redshift 권한 평가까지 최종 사용자 신원을 홉별로 전달하는 구조와 일반 SigV4와의 차이">
  <img src="/assets/images/aws-tip-hop-flow.png" alt="1. 사내 IdP(Okta/Entra ID/AD) 인증, 2. IAM Identity Center 사용자·그룹 매핑, 3. AI 앱/MCP 클라이언트의 신원 강화 IAM 세션(STS ProvidedContexts, 일반 SigV4와 구분), 4. AWS Context의 TIP 전달(AgenticRetrieve는 Glue 내장 SQL·Redshift, ExecuteSql은 Glue 내장 SQL 전용), 5. 하류 질의 엔진 실행(Athena 워크그룹은 메타데이터 전용), 6. Lake Formation(Glue·S3·연합 테이블) 및 Redshift 자체 DB/IAM/RLS 권한 평가 흐름과 TIP 전달 실패·sts:SetContext 거부 폴백 주의사항을 정리한 draw.io 도식." />
</a>

1. **사내 신원 공급자(IdP) 인증:** 영업사원이 Okta·Microsoft Entra ID·AD로 챗봇에 OIDC 또는 SAML 로그인합니다.
2. **IAM Identity Center 매핑:** 신뢰된 토큰 발급자인 IAM Identity Center가 사용자·그룹 클레임을 매핑합니다(단독 Cognito만으로는 TIP를 구성할 수 없습니다).
3. **신원 강화 세션 확보:** AI 앱·MCP 클라이언트가 최종 사용자 컨텍스트가 실린 신원 강화 IAM 세션([STS `ProvidedContexts`](https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRole.html))을 확보합니다 *(IdP 직접 SAML/OIDC 연합 TIP에서는 `aws:OriginIdentity` 컨텍스트 키 사용)*.
4. **AWS Context 전달:** 호출자 세션의 TIP 신원을 하류 원천으로 넘깁니다. 이때 **Amazon Athena 워크그룹은 메타데이터 참조 전용**이라 쿼리가 Athena에서 실행되지 않으며([AWS 정형 원천 지원 현황](https://docs.aws.amazon.com/context/latest/userguide/aws-native-structured-sources.html)), `AgenticRetrieve`는 Glue 내장 SQL·Redshift·Aurora·RDS for Oracle 등을 조회하고 **`ExecuteSql`은 Glue Data Catalog 연결 전용**으로만 실행됩니다.
5. **하류 질의 엔진 실행:** Glue 원천은 AWS Context의 내장 PostgreSQL 호환 SQL 엔진이, Redshift 원천은 Redshift 엔진이 전달받은 사용자 세션으로 쿼리를 실행합니다.
6. **엔진 수준 최종 권한 강제:** Glue·S3 및 연합·공유 테이블은 [AWS Lake Formation](https://docs.aws.amazon.com/lake-formation/latest/dg/what-is-lake-formation.html)이, Redshift 내부 테이블은 Redshift 자체 DB·IAM·RLS 정책이 김대리 본인의 테이블·열·행 권한을 평가해 `payment` 접근을 거부합니다.

실무에서 반드시 확인해야 할 함정은 **TIP 신원 전달이 실패했을 때의 분기 동작**입니다([사용자 수준 접근 제어](https://docs.aws.amazon.com/context/latest/userguide/identity-user-level-access.html)).

| 실패·예외 상황 | `AgenticRetrieve` 동작 | `ExecuteSql` 동작 |
|---|---|---|
| **일반적인 TIP 전달 불가** (신원 누락·미설정) | 해당 원천을 건너뛰고 **답변 본문에 사유 표시** | **오류 반환** |
| **레거시 데이터 접근 역할에 `sts:SetContext` 부착 거부** *(단, AWS Organizations 리소스 제어 정책(RCP)의 명시적 `Deny`는 `AssumeRole` 자체가 실패)* | 원천을 건너뛰거나 역할 권한으로 평가 | **오류 없이 데이터 접근 역할의 Lake Formation 권한으로 폴백 실행** |
| **IdP/Identity Center 계정과 데이터 접근 역할 계정이 다른 AWS Organization** (TIP 전파 경계 이탈) | STS가 신원 컨텍스트 드롭 | **오류 없이 데이터 접근 역할의 Lake Formation 권한으로 폴백 실행** |

조용한 폴백 경로가 존재하므로, Glue 데이터 접근 역할 자체도 **모든 호출자가 접근해도 되는 최소 권한**으로 엄격히 묶어 두어야 안전합니다.

### 7.3 네 가지 정형 질의 경로의 보안 경계 비교

| 경로 | 신원·인증 방식 | 권한 차단 지점 | 행·열 RLS 지원 | 직접 SQL 우회 위험 | 선행 요건 |
|---|---|---|---|---|---|
| **공유 서비스 역할** *(Bedrock KB 정형 검색 등)* | 앱 단일 공유 IAM 역할·DB 계정 | 없음(공유 역할 그대로 실행) | 불가(권한 등급별 KB 분리) | 해당 없음(사용자 미구분) | 공용 지표 전용 |
| **dbt MetricFlow on Redshift** | 기본 공유 DB 서비스 역할 | 앱·MCP 필터 또는 Redshift 세션 변수 | 세션 변수·RLS 연동 시 가능 | 직접 Redshift 접속 차단 필요 | Redshift·MCP 권한 분리 |
| **COA 방화벽 + Cognito JWT** | Cognito JWT 클레임 → AST SQL 방화벽·Cedar | Athena 실행 직전(앱 계층) | 허용 테이블·거부 열 차단(Athena는 공유 역할) | 호출자에게 Athena 직접 실행 권한을 주면 우회 가능 | Cognito + 방화벽 경유 강제 |
| **AWS Context + TIP** | IAM Identity Center 신원 강화 세션 | Lake Formation·데이터 엔진 자체 | 테이블·열·행(RLS) 전면 강제 | `AgenticRetrieve`·`ExecuteSql` 모두 엔진 차단 | IAM Identity Center + 글로벌 3리전 |

*참고: 비정형 문서 추출 그래프와 커뮤니티 요약에서 문서 ACL이 섞여 기밀이 유출되는 GraphRAG 고유 보안 함정은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, 알고리즘부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 별도로 다룹니다.*

## 8. 조합 선택, 리전별 참조 스택, 그리고 4단계 도입 순서

권한 경계를 확정했다면 남은 결정은 **① COA vs AWS Context 선택**, **② 리전 제약에 맞는 참조 스택**, **③ 4단계 도입과 Day-2 운영** 세 가지입니다.

### 8.1 COA vs AWS Context: 통제 소유와 관리형 운영의 트레이드오프

두 도구 사이에서 방향을 빠르게 잡으려면 세 질문부터 던져 보면 됩니다. ① **서울 리전 완결이 필수인가?** ② **사내에 IAM Identity Center가 구축돼 있는가?** ③ **OWL·R2RML·SHACL과 GitOps(Git 기준 선언·환경 승격)를 직접 소유해야 하는가?**

| 비교 축 | 오픈소스 COA (v0.4.0) | 관리형 AWS Context (GA) |
|---|---|---|
| **운영·비용** | 17개 CDK 스택 직접 운영, 유휴 시 월 약 1,600달러 고정비 | 서버리스 관리형, `agent unit`당 0.04달러(Glue 저장 무료) |
| **온톨로지·GitOps** | OWL·R2RML·SHACL 파일 Git 직접 소유·버전 관리 | 내장 Data 온톨로지 + OWL(Preview), 환경 간 내보내기 미지원 |
| **Q1 확정 실행** | 자리표시자 + `tierOverride: 1`로 LLM 없이 SQL 직접 실행 | SQL 컴파일러 없음(Glue 원천은 `ExecuteSql`로 재대조) |
| **결과 행 상한** | Athena 기본 `LIMIT 1000` (LLM 합성 상위 20행) | `AgenticRetrieve` 최대 50행 (`ExecuteSql` 최대 50,000행) |
| **SHACL 업무 규칙** | Rules 저장소 규칙을 런타임 `pyshacl`로 검사(기본 경고, `shaclBlocking` 켜면 차단) | 프롬프트 안내문으로만 전달 |
| **기본 승인 관문** | 데이터 담당자 승인 후 게시(단, AI 추론 FK 연쇄 승인 주의) | 기본 정책이 추출·가져오기·직접 수정 자동 게시(커스텀 Cedar 필수) |
| **Glue 비즈니스 컨텍스트** | `GetTables`만 읽어 용어집·참조 링크 미연동 | `glue:SendMetadata`로 용어집·폼·계보·참조 링크 직결 |
| **사용자 신원 전달** | Cognito JWT → 앱 계층 SQL 방화벽·Cedar | IAM Identity Center TIP → 데이터 엔진 권한 강제 |
| **리전 지원(2026-12)** | 직접 배포 가능(호출 Bedrock 모델 리전 제약 따름) | `us-east-1`, `us-west-2`, `eu-west-1` (서울 미지원) |

두 서비스 간 자동 마이그레이션 도구는 없습니다([승격과 내보내기](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html)). 아래 표처럼 재활용 가능한 표준 자산에 먼저 투자하면 향후 전환 비용을 크게 낮출 수 있습니다.

| 전환 시 재활용 가능한 자산 | 전환 시 새로 구성해야 하는 비호환 자산 |
|---|---|
| 정비된 Glue 비즈니스 컨텍스트, dbt MetricFlow YAML, 승인된 SQL 지표(`ValidSql`), 표준 OWL 클래스 파일 | R2RML 매핑, Apache Ossie 지표 API, COA `pyshacl` Rules 저장소, 17개 CDK 스택 |

### 8.2 서울 리전 완결 스택 vs 글로벌 3개 리전 관리형 스택

<a href="/assets/images/aws-rollout-stacks.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 리전 요건에 따라 나뉘는 두 가지 AWS AI-Ready Data 실전 조합. 서울 리전 완결 스택(왼쪽)과 글로벌 3개 리전 관리형 AWS Context 스택(오른쪽)의 계층별 구성을 비교했습니다">
  <img src="/assets/images/aws-rollout-stacks.png" alt="왼쪽 서울 리전(ap-northeast-2) 완결 스택(1축 Glue 비즈니스 컨텍스트 + SageMaker Catalog, 2축 Redshift 위 dbt MetricFlow, 3축 COA 직접 배포, 4축 Neptune DB/Analytics + graphrag-toolkit)과 오른쪽 글로벌 3개 리전(us-east-1, us-west-2, eu-west-1) 관리형 스택(1축 Glue 비즈니스 컨텍스트 직결, 2축 핵심 결산용 dbt MetricFlow + 탐색용 AWS Context, 3축 AWS Context + 커스텀 Cedar 큐레이션 정책 + IAM Identity Center TIP, 4축 관리형 Neptune Analytics + Bedrock KB)을 나란히 비교한 draw.io 아키텍처 도식." />
</a>

- **서울 리전(`ap-northeast-2`) 완결 스택:**
  - **1축 카탈로그:** SageMaker Catalog(전사 발행·구독 거버넌스) + Glue 비즈니스 컨텍스트(에이전트 탐색·참조 링크)
  - **2축 공식 집계(Q1):** Redshift 위 dbt MetricFlow(메타데이터 국외 반출 제약 시 서울 내 셀프호스팅)
  - **3축 관계·규칙(Q2·Q3):** 먼저 승인된 조인 뷰와 파라미터 고정 SQL API로 가볍게 열고, 표준 OWL·R2RML 가상 지식 그래프가 꼭 필요할 때 COA 직접 배포 검토
  - **4축 비정형 문서(Q4):** 서울에서 동작하는 오픈소스 `graphrag-toolkit`(Neptune + OpenSearch Serverless) 결합 *(Bedrock KB 정형 검색을 보조로 쓸 때는 앞의 서울 자동 CRIS 요건을 사전 확인)*
- **글로벌 3개 리전(`us-east-1`, `us-west-2`, `eu-west-1`) 관리형 스택:**
  - **1축 → 3축 직결:** Glue 비즈니스 컨텍스트 → AWS Context + 커스텀 Cedar 큐레이션 정책 + IAM Identity Center TIP
  - **2축 엄격한 결산(Q1):** dbt MetricFlow on Redshift 또는 Glue 원천 `ExecuteSql` 재대조 병행
  - **4축 문서(Q2 메모·Q4):** Bedrock 관리형 KB 연결(커스텀 온톨로지·한국어 전처리가 필요하면 `graphrag-toolkit`)
  - *참고: 한국 조직이라면 국외 리전 데이터·프롬프트 이동 컴플라이언스, 원천 동일 리전 제약, 그리고 서울↔미국/유럽 왕복 약 150~250ms(추정) 지연이 `AgenticRetrieve` 내부 다중 호출에 누적되는 체감 지연을 반드시 검증해야 합니다.*

예산을 추산할 때는 COA 유휴 고정비뿐 아니라 계층별 과금 축을 함께 보아야 예기치 않은 청구서를 피할 수 있습니다.

| 계층 / 서비스 | 핵심 과금 축 |
|---|---|
| **Glue / SageMaker Catalog** | 카탈로그 API 요청·자동 검색 / DataZone 메타데이터·구독 관리 |
| **Redshift / dbt MetricFlow** | Redshift 클러스터 또는 Serverless 최소 RPU / MetricFlow 호스팅(또는 SaaS) |
| **Bedrock KB 정형 검색** | SQL 생성 LLM 토큰 + Redshift 쿼리 실행(Spectrum 포함) |
| **Neptune DB / Analytics** | 인스턴스·Serverless NCU / 상시 `m-NCU`(최소 16) 또는 `s-NCU` 초 단위 세션 |
| **COA / AWS Context** | COA 17개 스택 유휴 월 약 1,600달러(+ Bedrock·Athena) / AWS Context `agent unit` 0.04달러(+ 외부 엔진 쿼리) |

### 8.3 보험사 Q1~Q4 최종 매핑과 4단계 도입·Day-2 운영

| 질문 유형(보험 예제) | 요구되는 보장 | 권장 AWS 조합 | 실무 주의점 |
|---|---|---|---|
| **Q1 집계** (지역별 지급 보험금) | 합의 지표를 엔진이 확정 계산 | Redshift 위 dbt MetricFlow 또는 COA Tier 1 고정 지표 | Bedrock KB는 SQL 새로 생성, AWS Context도 SQL 컴파일러 없음(Glue 원천은 `ExecuteSql` 대조) |
| **Q2 관계** (공유 정비업체·사정인, ±365일) | 외래 키 기준 누락 없는 전수 조회 | COA R2RML+Ontop 또는 승인된 고정 조인 SQL | 메모에만 남은 정비업체 연결은 별도 추출·사람 검토 테이블로 분리 |
| **Q3 규칙 판정** (약관 제4조 보상 여부) | 데이터 조건 확정 검사 + 약관 근거 인용 | SQL 조건 검사·COA Rules 런타임 SHACL + 문서 근거 검색 | AWS Context SHACL은 프롬프트 안내문, 최종 약관 해석은 사람 판정 |
| **Q4 전체 요약** (사기 의심 116건 수법) | 조건별 전체 모집단 필터 + 코드 집계 | SQL 선행 필터 + 문서 분류·감사 파이프라인 + SQL 집계 | 상위 `k`개만 읽는 순위 기반 문서 검색(GraphRAG)만으로 건수 집계 금지 |

한 번에 네 축을 다 세우려 하면 카탈로그와 지표가 정리되기 전에 온톨로지와 그래프만 복잡해집니다. 실패가 가장 적은 도입 순서는 네 단계입니다.

1. **1단계(카탈로그 + Q1 공식 지표 고정):** Glue 비즈니스 컨텍스트 또는 SageMaker Catalog로 핵심 테이블의 용어·계보를 정리하고, 결산 지표(Q1)를 dbt MetricFlow나 고정 SQL로 먼저 완성해 재무 장부와 대사합니다.
2. **2단계(신원 전달 검증 + Q2 정형 관계 확장):** PoC 첫 주에 권한 없는 사용자 계정으로 신원 전달 경로를 검증한 뒤, 승인된 외래 키 조인이나 Ontop VKG로 Q2 테이블 관계 질의를 엽니다.
3. **3단계(Q3 데이터 규칙과 약관 근거 분리):** 데이터로 판정할 수 있는 조건은 SQL·런타임 SHACL에 맡기고, 비정형 약관 문구는 출처 인용 중심 경로로 분리합니다.
4. **4단계(SQL 선행 필터 + Q4 비정형 문서 결합 + Day-2 운영):** 정형 SQL로 모집단을 좁힌 뒤 비정형 문서 추출과 GraphRAG를 붙입니다. 출시 후 Day-2 루틴으로는 ① Q1~Q4 골든 질문 회귀 평가, ② 원본 테이블 열 변경 시 카탈로그·KB·COA·Context 재동기화 런북(스키마 드리프트 대응), ③ Neptune `m-NCU`·OpenSearch `OCU`·Redshift `RPU`·`agent unit` 비용 경보와 응답 지연 모니터링 세 가지를 상시 유지합니다.

AWS의 AI-Ready Data 서비스는 빠르게 성숙하고 있지만, **도구를 고르기 전에 "어디까지를 확정 실행으로 묶고, 어디에 사람 승인 관문과 최종 사용자 권한 경계를 둘 것인가"를 먼저 결정하는 원칙**은 변하지 않습니다. 이제 비정형 문서 세계의 대표 GraphRAG 알고리즘과 통제 벤치마크, 그리고 AWS의 Bedrock KB GraphRAG와 `graphrag-toolkit` 원리는 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, 알고리즘부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 살펴보겠습니다.

## 참고문헌

*여러 장에서 재인용된 문헌은 처음 등장한 장에 한 번만 수록했습니다.*

### 1. 네 가지 축 위에 올린 AWS 서비스 지도

- [Define metrics once and keep them correct with the dbt Semantic Layer on Amazon Redshift](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/) — AWS Big Data Blog
- [Build a semantic layer for agentic AI on AWS with Strategy Mosaic and Amazon Bedrock AgentCore](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/) — AWS Machine Learning Blog
- [GitHub, aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator) — GitHub
- [AWS Context features](https://aws.amazon.com/data/context/features/) — AWS
- [AWS Context is now generally available](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available) — AWS

### 2. 카탈로그와 거버넌스: Glue 비즈니스 컨텍스트 vs SageMaker Catalog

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

### 3. 시맨틱 레이어와 정형 질의: dbt MetricFlow vs Bedrock KB 정형 검색

- [Create a knowledge base by connecting to a structured data store](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html) — AWS 문서
- [Sync and ingest structured data into your Amazon Bedrock knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-data-source-structured-sync-ingest.html) — AWS 문서
- [QueryGenerationContext API Reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html) — AWS 문서
- [CuratedQuery API Reference](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html) — AWS 문서
- [Set up your query engine and permissions for structured knowledge base](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html) — AWS 문서
- [Supported models and Regions for Amazon Bedrock knowledge bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html) — AWS 문서
- [Cross-region inference for knowledge bases with structured data store](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html) — AWS 문서

### 4. 그래프 바닥층: Amazon Neptune과 클라우드 그래프 엔진 비교

- [Amazon Neptune FAQs](https://aws.amazon.com/neptune/faqs/) — AWS
- [Querying Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html) — AWS 문서
- [Vector indexing in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [IAM resource types for accessing data in Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html) — AWS 문서
- [Amazon Neptune now supports tag-based access control for IAM](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac) — AWS
- [Amazon Neptune Pricing](https://aws.amazon.com/neptune/pricing/) — AWS
- [Choosing a graph type: provisioned graphs and Neptune Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html) — AWS 문서
- [How Neptune Graph Sessions work](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서
- [Neptune Analytics limits and supported Regions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/analytics-limits.html) — AWS 문서
- [ISO/IEC 39075:2024 GQL](https://www.iso.org/standard/76120.html) — ISO/IEC
- [Neo4j Graph Data Science](https://neo4j.com/docs/graph-data-science/current/) — Neo4j 문서
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO/IEC
- [Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview) — Google Cloud 문서
- [Creating custom IAM policy statements to access data in Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html) — AWS 문서
- [W3C OWL 2 Profiles — OWL 2 QL](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL) — W3C
- [Ontop Concepts](https://ontop-vkg.org/guide/concepts.html) — Ontop
- [Use semantic reasoning to infer new facts from your RDF graph by integrating RDFox with Amazon Neptune](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/) — AWS Database Blog
- [Using RDF data in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html) — AWS 문서
- [Build a knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서

### 5. 오픈소스 참조 구현 COA: 가상 지식 그래프와 계층 라우팅

- [COA serve guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md) — GitHub
- [COA sources guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md) — GitHub
- [COA rules guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md) — GitHub
- [COA getting-started guide (v0.4.0)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md) — GitHub

### 6. 관리형 컨텍스트 그래프 AWS Context: 구축, Cedar 큐레이션, 질의

- [AWS Context key resources](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html) — AWS 문서
- [Amazon Neptune Analytics - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html) — AWS 문서
- [AWS Context supported regions](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html) — AWS 문서
- [AWS Context Pricing](https://aws.amazon.com/data/context/pricing/) — AWS
- [Glue Data Catalog source in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html) — AWS 문서
- [Glue business context in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html) — AWS 문서
- [Unstructured sources in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html) — AWS 문서
- [Data ontology in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html) — AWS 문서
- [How ontology grounding works](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html) — AWS 문서
- [Review confidence and provenance in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html) — AWS 문서
- [How AWS Context answers questions over structured data](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html) — AWS 문서
- [Agentic retrieval in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html) — AWS 문서
- [Source ACLs for unstructured sources in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/source-acls-unstructured-sync.html) — AWS 문서
- [Retrieval instructions and curation policies in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html) — AWS 문서
- [GetChangeSet API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html) — AWS 문서
- [CreateCurationPolicy API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html) — AWS 문서
- [CreateAgentContext API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html) — AWS 문서
- [Agentic retrieval with custom ontology](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html) — AWS 문서
- [Business rules preserved in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html) — AWS 문서
- [Query tables with ExecuteSql](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html) — AWS 문서
- [How access controls apply when AWS Context queries data](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html) — AWS 문서
- [AWS Context MCP server](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html) — AWS 문서
- [Authentication and identity for MCP](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html) — AWS 문서

### 7. 신원 전달과 보안 경계: 권한 없는 영업사원이 Q1을 물었을 때

- [Trusted identity propagation overview](https://docs.aws.amazon.com/singlesignon/latest/userguide/trustedidentitypropagation-overview.html) — AWS IAM Identity Center 문서
- [AWS STS AssumeRole API Reference (ProvidedContexts)](https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRole.html) — AWS 문서
- [AWS-native structured data sources in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/aws-native-structured-sources.html) — AWS 문서
- [What is AWS Lake Formation?](https://docs.aws.amazon.com/lake-formation/latest/dg/what-is-lake-formation.html) — AWS 문서
- [User-level access control in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/identity-user-level-access.html) — AWS 문서

### 8. 조합 선택, 리전별 참조 스택, 그리고 4단계 도입 순서

- [Promote, export, and import in AWS Context](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html) — AWS 문서
