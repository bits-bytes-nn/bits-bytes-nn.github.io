---
layout: post
title: "온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)"
seo_title: "온톨로지·지식 그래프·GraphRAG·시맨틱 레이어: AWS 내부 구조 (파트 2)"
description: >-
  Neptune, Bedrock Knowledge Bases, graphrag-toolkit, COA, AWS Context가 구축과 질의의 어느 단계에서 LLM에 결과를 맡기는지 공식 문서와 코드로 살펴보고 고르는 기준과 도입 순서를 정리합니다.
date: 2026-12-15 12:00:00
modified: 2026-12-16
categories: ["Insights", "Data-Architecture"]
tags: ["Semantic-Layer", "GraphRAG", "Knowledge-Graph", "Ontology", "Amazon-Neptune", "Amazon-Bedrock", "AI-Ready-Data"]
cover: /assets/images/insights.jpg
redirect_from: [/tech-guides/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html]
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 제품 사실은 2026년 12월 15일 기준입니다.*

## TL;DR

- AWS의 그래프·시맨틱 구성요소(Neptune, Bedrock Knowledge Bases, graphrag-toolkit, COA, AWS Context)는 모두 에이전트에게 업무 의미를 주는 도구지만, LLM이 결과를 마지막으로 바꿀 수 있는 지점과 사람이 승인하는 단계가 제각각입니다. 파트 2는 파트 1의 용어와 보험 예제로 이 다섯 구성요소의 내부 설계를 공식 문서와 고정한 커밋의 코드로 확인합니다.
- 숫자와 목록이 정확해야 하는 질문은 사람이 정해 둔 질의를 엔진이 그대로 실행하는 경로로 보내야 합니다. COA의 거버넌스 지표가 그런 경로입니다. 질문이 지표 이름이나 동의어와 맞고 다른 조건이 남지 않으며(차원을 따로 넘기면 예외) 관련 문서도 없어야 LLM 없이 이 경로를 탑니다. AWS Context의 검증된 쿼리는 에이전트에게 주는 정의이며 실행되는 SQL은 매번 에이전트가 씁니다. Bedrock KB 정형 검색의 예시 질의(curated query)는 LLM에게 주는 예시일 뿐이고 생성 컨텍스트 전체가 최선 노력(best effort)으로만 적용됩니다.
- 문서에서 그래프를 만드는 구성요소는 모두 기본 설정에서 LLM 추출 결과를 검토 없이 검색 대상으로 넣고 순위를 매긴 상위 맥락만 돌려줍니다. 그래서 근거 문서와 연결 후보를 찾는 데는 맞지만 메모에만 있는 연결까지 빠짐없이 모으거나 건수를 세는 데는 맞지 않습니다.
- 사람이 검토하는 지점은 제품마다 다릅니다. COA는 담당자가 LLM 초안을 승인한 뒤에야 코드로 온톨로지와 매핑을 만듭니다. AWS Context의 기본 큐레이션 정책은 그라운딩 제안(테이블과 열을 온톨로지의 클래스와 속성에 잇는 제안)과 추적 분석 제안(에이전트 대화 기록에서 배운 지식)만 검토로 돌리고, 가져오기 작업·문서 추출·엔티티 해소의 병합·직접 수정은 검토 없이 게시합니다. 문서에서 유도한 온톨로지는 변경 세트가 아니라 계정 수준의 초안으로 만들어지며 사람이 게시해야 Agent Context에서 쓸 수 있습니다.
- 권한과 신원, 리전에 따라서도 쓸 수 있는 구성이 달라집니다. Neptune의 IAM은 클러스터나 그래프 단위이고 Bedrock KB 정형 검색은 지식 베이스마다 정한 인증 수단 하나로 실행됩니다. Bedrock KB GraphRAG와 AWS Context는 서울 리전에 없으며, 서울의 정형 검색은 교차 리전 추론으로 국외 리전에서 처리될 수 있습니다.

## 1. 네 계층과 두 경계로 본 AWS 구성요소

AWS에서 업무 의미를 다루는 구성요소는 저장소, 문서 그래프, 정형 의미, 컨텍스트 그래프 네 계층으로 나뉩니다. 구성요소마다 LLM이 결과를 바꿀 수 있는 위치도 다릅니다.

용어와 기준은 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서 정한 것을 그대로 씁니다.

### 먼저 정해 두는 용어

- **구축 시점 경계**: 지식을 만드는 과정에서 LLM이 마지막으로 판단하는 지점입니다. 그 뒤에는 결정적 코드나 기록으로 남는 사람의 승인만 결과를 바꿉니다.
- **질의 시점 경계**: 질문에 답하는 과정에서 LLM의 판단이 답의 숫자, 목록, 판정, 근거를 마지막으로 바꿀 수 있는 지점입니다. 파트 1처럼 이 지점이 어디에 있는지와 거기서 LLM이 무엇을 고르는지를 함께 봅니다.
- **NL→SQL**: LLM이 자연어 질문을 SQL로 변환해 실행하는 접근입니다.
- **거버넌스 지표**: COA에 이름, 동의어, SQL로 등록해 두는 지표입니다. 질문이 이름이나 동의어와 맞으면(글자가 정확히 같지 않으면 문자열 유사도 0.88 이상) 코드가 지표를 찾아 저장한 SQL을 그대로 실행합니다([metric_resolver.py:362](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362)). 지표 하나만 맞고 질문에 지표 이름 밖의 조건이 남지 않으며(차원을 따로 넘기면 예외) 관련 문서도 없어 LLM 없이 이 지표로 가는 길을 **빠른 경로**라고 부릅니다.
- **검증된 쿼리(verified query)**: AWS Context에 사람이 올리는 질문과 SQL의 짝입니다. 에이전트가 읽고 참고하는 정의일 뿐 이 SQL이 그대로 실행된다는 보장은 없습니다.
- **그라운딩(grounding)**: 테이블에서 만든 클래스를 다른 어휘의 클래스에 잇는 일입니다. COA는 Schema.org 같은 공개 어휘에, AWS Context는 사용자가 올린 온톨로지에 잇습니다.
- **Deep Reasoning**: COA에서 계획을 세우고 SQL과 문서 검색을 여러 번 반복한 뒤 답을 쓰는 에이전트 경로입니다.

### 네 계층에 놓인 구성요소

- 저장소: Amazon Neptune Database와 Neptune Analytics입니다. 나머지 계층의 구성요소가 대부분 이 위에 그래프를 둡니다.
- 문서 그래프: 문서에서 LLM으로 그래프를 뽑아 검색합니다. Amazon Bedrock Knowledge Bases(이하 Bedrock KB)의 GraphRAG와 오픈 소스 [graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit)의 lexical-graph(v3.21.1)가 여기 속합니다. 같은 툴킷의 BYOKG-RAG는 이미 설계된 그래프를 검색합니다.
- 정형 의미: 테이블의 뜻과 계산 방법을 선언합니다. Redshift에서 NL→SQL을 하는 Bedrock KB 정형 검색, 용어집과 폼을 카탈로그에 붙이는 Glue Data Catalog 비즈니스 컨텍스트(2026-11-29 GA), AWS 블로그가 Redshift 위에 구성하는 dbt MetricFlow, [AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/what-is.html)(Amazon QuickSight에서 발전한 AI 분석·자동화 서비스)의 Topics, 그리고 AWS가 Apache-2.0으로 공개한 [COA](https://github.com/aws/context-ontology-accelerator)(v0.4.0, 커밋 9318d98)가 여기 해당합니다. COA는 테이블에서 OWL(온톨로지 언어) 온톨로지, R2RML(테이블-그래프 매핑 언어) 매핑, SHACL(데이터 조건 검증 언어) 셰이프를 만들고 질문마다 경로를 하나 고릅니다. 경로는 저장된 지표 SQL을 그대로 실행하는 Tier 1, LLM이 SQL이나 SPARQL(RDF 질의 언어)을 쓰는 Tier 2, 문서 그래프에서 찾은 내용으로 LLM이 답하는 Tier 3, 에이전트 루프(Deep Reasoning), 정형 질의와 문서 확인을 묶은 hybrid입니다.
- 컨텍스트 그래프: 카탈로그 메타데이터, 검증된 쿼리, 용어, 온톨로지, 문서를 한 그래프에 모아 에이전트가 검색하게 하는 관리형 서비스 AWS Context(2026-12-01 GA)입니다. 저장은 관리형 Neptune Analytics가 맡습니다([AWS Context 사용 설명서](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html)).

<a href="/assets/images/aws-components-map.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 네 계층으로 본 AWS 구성요소와 두 경계(2026년 12월 기준, 문서와 코드로 확인한 설계). 질의 시점 경계는 LLM의 결정이 답의 수치, 목록, 판정, 근거를 바꿀 수 있는 마지막 지점이고, Bedrock KB에서는 부르는 API가, COA에서는 라우터가 고른 경로가 그 위치를 정합니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/aws-components-map.png" alt="AWS 구성요소를 그래프 저장소, 문서 그래프, 정형 의미, 컨텍스트 그래프의 네 계층으로 나눈 지도. 구성요소마다 구축 시점 경계와 질의 시점 경계가 적혀 있다. Bedrock KB는 Retrieve와 RetrieveAndGenerate에 따라 질의 시점 경계가 달라지고, COA는 라우터가 고른 경로마다 다르다(Tier 1 빠른 경로는 없음, 라우터 경유 시 라우터 뒤, Tier 2는 마지막 SQL 뒤, Tier 3와 Deep Reasoning은 답 뒤, hybrid는 마지막 확인 뒤). AWS Context는 큐레이션 정책에 따라 그라운딩 제안과 추적 분석 제안을 사람 검토로 돌리고, 문서에서 유도한 온톨로지는 변경 세트 밖에서 사람이 게시할 때까지 계정 수준 초안(미리 보기)으로 둔다. 가져오기, 문서 추출, 엔티티 해소 병합, 직접 수정은 기본 설정에서 검토 없이 게시된다. 질의 시점에는 고른 검증된 쿼리를 그대로 따르도록 안내하지만 실행 SQL은 에이전트가 쓴다. 상자 색은 LLM 출력이 검토 없이 들어가는지를 나타내며 주황색 점선 테두리는 모델 사용 여부가 문서에 명시되지 않아 추정한 항목임을 뜻한다. 서울 리전에 없는 서비스와, 서울에서 에이전트 기능이 꺼진 Quick Topics에는 표시가 붙어 있다." />
</a>

### 구성요소마다 다른 두 경계의 위치

아래 표는 문서와 코드로 확인한 경계의 위치입니다(2026년 12월 기준). '구축의 맨 끝'은 LLM이 만든 결과가 검토 없이 질의 대상이 된다는 뜻이고, '검토 앞'은 LLM의 초안을 사람이 승인해야 반영된다는 뜻입니다.

| 계층 | 구성요소 | 구축 시점 경계 | 질의 시점 경계 |
|---|---|---|---|
| 저장소 | Neptune Database, Neptune Analytics | 없음(받은 데이터를 저장) | 없음(받은 질의를 실행하므로 경계는 질의를 쓰는 쪽에 있음) |
| 문서 그래프 | Bedrock KB GraphRAG | 구축의 맨 끝. 그래프 구축 설정은 바꿀 수 없음 | `Retrieve`(벡터 검색 뒤 그래프 확장)에는 문서에 적힌 LLM 단계가 없음. `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤 |
| 문서 그래프 | graphrag-toolkit lexical-graph | 구축의 맨 끝. 청크마다 LLM 2회(명제 추출, 주제·엔티티·사실 추출) | 답을 쓴 뒤 |
| 정형 의미 | Bedrock KB 정형 검색 | 없음(사람이 쓴 테이블 설명과 예시 질의(curated query) 최대 10개) | LLM이 SQL을 쓴 직후. `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤 |
| 정형 의미 | COA | LLM이 쓴 키·설명과 Schema.org 그라운딩은 검토 앞. 온톨로지·매핑 생성은 결정적. 문서 추출은 구축의 맨 끝(검토 없음) | 지표 빠른 경로에는 없음. NL→SQL·SPARQL은 마지막 질의를 쓴 직후, Tier 3와 Deep Reasoning은 답을 쓴 뒤, hybrid는 마지막 예/아니오 확인 뒤. 빠른 경로 밖에서는 경로 선택도 LLM 라우터 |
| 정형 의미 | Glue 비즈니스 컨텍스트 | 없음(사람이 쓴 용어집과 폼) | 없음(자체 답이 없으므로 이를 읽는 에이전트 쪽) |
| 정형 의미 | dbt MetricFlow(Redshift) | 없음(사람이 쓴 지표 정의) | AWS 블로그의 구성에는 LLM 단계가 없음(MetricFlow가 지표 정의로 SQL을 만듦) |
| 정형 의미 | Quick Topics | 없음(사람이 정한 관계와 지시문) | LLM 채팅 에이전트가 SQL을 쓴 직후. 채팅 답 문장까지 받으면 답을 쓴 뒤 |
| 컨텍스트 그래프 | AWS Context | Glue 구조 수집은 결정적. 가져오기 작업, 문서 추출, 엔티티 해소의 병합, 직접 수정은 기본 정책에서 검토 없이 게시. 그라운딩 제안과 추적 분석 제안은 기본 정책에서 검토 앞. 문서에서 유도한 온톨로지는 변경 세트 밖에서 계정 수준 초안으로 생성돼 사람이 게시해야 반영 | 답을 쓴 뒤. 검증된 쿼리를 쓸지도, 실행할 SQL도 에이전트가 정함 |

같은 제품 안에서도 질의 시점 경계는 호출 방식에 따라 'SQL을 쓴 직후'에 오기도 하고 '답을 쓴 뒤'에 오기도 합니다. Bedrock KB에서는 어느 API를 부르는지에 따라, COA에서는 라우터가 고른 경로에 따라 그 위치가 달라집니다. 그래서 숫자가 중요한 질문은 행을 돌려받는 호출을 쓰거나 경로를 고정해야 합니다. LLM이 만든 결과를 사람이 승인하는 단계는 COA(카탈로그 검토, 제안 승인, 규칙 게시)와 AWS Context(그라운딩 제안과 추적 분석 제안의 검토, 문서에서 유도한 온톨로지 초안의 게시)에만 있습니다. 문서 그래프 계층에는 그런 단계가 없으므로 파트 1의 기준으로 그 그래프는 검증되지 않은 추출입니다.

### AWS에 아직 없는 것

2026년 12월 기준으로 확인한 공백은 셋입니다.

- 자체 지표 계층: AWS에는 지표를 정의하고 SQL로 컴파일하는 관리형 서비스가 없습니다. AWS 빅데이터 블로그도 "Semantic and metric definitions on AWS have generally lived downstream of the warehouse rather than inside it"라고 적고 Redshift 위에 dbt MetricFlow를 구성합니다([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)). COA의 거버넌스 지표는 직접 배포하는 오픈 소스 코드입니다. AWS Context에도 지표 컴파일러는 없으며 지표는 그래프 노드이거나 Snowflake 시맨틱 뷰·Databricks 메트릭 뷰에서 들여온 정의(미리 보기 연결)입니다.
- Apache Ossie 지원: 파트 1에서 본 개방 규격 Ossie는 AWS가 공개한 COA가 v0.4.0에서 지표를 Ossie 0.2로 가져오고 내보냅니다([metrics.md:432-435](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/metrics.md#L432-L435)). AWS Context 기능 페이지는 "Upload Ossie files into a unified metrics store"라고 적지만([기능 페이지](https://aws.amazon.com/data/context/features/)) 사용 설명서와 API 참조에는 그 작업과 형식이 없습니다(2026-12-15 기준). 관리형 서비스 가운데 문서로 확인되는 Ossie 지원은 없고 AWS 블로그에 나온 것은 Strategy Mosaic 같은 파트너 제품입니다([AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/)).
- GA 온톨로지 기능: AWS Context의 온톨로지는 미리 보기(preview)이고([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)) Neptune의 사용 설명서에는 추론 기능이 나오지 않습니다.

### 보험 예제를 쓰는 방식

예제는 파트 1의 가상 자동차 보험사입니다. 청구, 지급, 정비업체, 손해사정인 같은 테이블과 손해사정 메모, 보통약관이 있고 질문은 파트 1의 네 유형을 그대로 씁니다. 집계는 지난 분기 지역별 지급 보험금 합계, 관계는 기준 청구와 정비업체·손해사정인이 같고 접수일 차이가 365일 이내인 청구, 규칙 판정은 약관상 보상 여부, 전체 요약은 올해 사기 의심 청구에서 반복되는 수법입니다. 예제는 메커니즘을 구체적으로 보이기 위한 가상의 사례이고 성능 비교가 아닙니다. 그중 자주 돌아오는 어려운 경우가 정비업체 연결이 테이블에는 없고 메모 문장에만 있는 청구입니다. 이런 청구는 SQL로는 찾을 수 없으며 문서 그래프에서도 추출과 검색이 모두 그 메모에 닿아야만 나옵니다.

## 2. Neptune: 권한 단위와 벡터 인덱스로 고르는 저장소

Neptune 안에는 LLM이 없으므로 Neptune 자체에는 두 경계가 없습니다. 대신 네 가지 제약 때문에 그 위에 올리는 구성요소의 설계가 달라집니다. 데이터 모델마다 질의 언어가 다르고 벡터 인덱스는 그래프당 하나뿐이며, IAM은 클러스터나 그래프 단위로만 걸리고 추론 기능은 사용 설명서에 나와 있지 않습니다.

### 질의 언어, 벡터, 권한 단위가 다른 두 엔진

Neptune은 트랜잭션용 Neptune Database와 메모리 안에서 그래프 알고리즘과 벡터 검색을 돌리는 Neptune Analytics로 나뉩니다. 아래 표에 2026년 12월 기준으로 두 엔진을 비교했습니다.

| 항목 | Neptune Database | Neptune Analytics |
|---|---|---|
| 데이터 모델과 질의 언어 | 속성 그래프(Gremlin, 속성 그래프 질의 언어인 openCypher)와 RDF(SPARQL 1.1)를 한 클러스터에 함께 저장. 두 모델을 넘나드는 질의는 불가 | openCypher만. RDF는 N-Triples(한 줄에 트리플 하나씩 적는 RDF 직렬화 형식)로 가져와 openCypher로 질의 |
| 벡터 인덱스 | 사용 설명서에 기능 기재 없음 | 그래프당 하나. 차원(1~65,535)은 그래프를 만들 때 고정. 인덱스 갱신은 원자적이지 않음 |
| IAM 데이터 접근 단위 | 클러스터. 2026-07부터 태그가 일치하는 클러스터로 제한하는 TBAC(태그 기반 접근 제어) 추가 | 그래프(태그 조건 사용 가능) |
| 과금 단위 | 인스턴스 시간(Serverless는 용량 단위인 NCU 시간), 저장 GB-월, I/O 100만 건(Standard 구성) | 프로비저닝 그래프는 m-NCU(메모리 1 GB와 그에 맞는 컴퓨팅) 시간, 16 m-NCU부터. 필요할 때만 켜지는 Graph Sessions는 s-NCU(세션용 NCU) 초 단위 |
| 이 글에서 쓰는 곳 | COA | Bedrock KB GraphRAG, AWS Context |

근거는 [Neptune FAQ](https://aws.amazon.com/neptune/faqs/), [Neptune Analytics 질의](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html), [RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html), [벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html), [IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [Neptune Analytics 서비스 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html), [TBAC 발표](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac), [Neptune 요금](https://aws.amazon.com/neptune/pricing/)입니다.

[온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서 RDF와 속성 그래프를 비교하며 선택은 도구와 표준에 달려 있다고 봤습니다. Neptune Database에서는 두 모델이 한 클러스터에 같이 있을 수 있지만, FAQ에 나와 있듯 RDF 데이터에 속성 그래프 질의(Gremlin이나 openCypher)를 던지거나 반대로 속성 그래프에 SPARQL을 던질 수는 없습니다. 온톨로지는 RDF로, 문서에서 뽑은 그래프는 속성 그래프로 한 클러스터에 두면 둘을 함께 쓰는 질문은 애플리케이션이 두 번 질의해 합쳐야 합니다. COA v0.4.0이 바로 이 구성입니다([architecture.md:112](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112)).

Neptune Analytics는 RDF를 가져올 수는 있지만 SPARQL로 묻지 못하며 언어 태그가 붙은 리터럴은 openCypher 문자열 함수에서 태그 없는 문자열로 다뤄집니다([RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html)). SPARQL로 검증하고 외부 검증기(pyshacl 등)로 SHACL을 돌리는 온톨로지는 Database에 두고 Analytics는 그래프 알고리즘과 벡터 검색용 사본으로 쓰는 편이 맞습니다.

### 그래프당 하나뿐인 벡터 인덱스

Neptune Analytics의 벡터 인덱스는 그래프를 만들 때만 만들 수 있습니다. 공식 문서에 따르면 그래프당 차원이 1~65,535 사이로 고정된 벡터 인덱스를 하나만 둘 수 있습니다([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)). 차원이 다른 임베딩 모델로 바꾸려면 그래프를 새로 만들어야 합니다. 청크 임베딩과 엔티티 임베딩에 차원이 다른 두 모델을 함께 쓸 수도 없습니다. 게다가 벡터 인덱스 갱신은 원자적으로 처리되지 않아 적재가 중간에 실패하면 일부 노드에만 임베딩이 반영된 채 남을 수 있습니다.

Neptune Database 사용 설명서에는 벡터 인덱스 기능이 나와 있지 않으므로 Database 위에서 벡터 검색이 필요하면 OpenSearch Serverless 같은 별도 저장소를 붙입니다. COA도 개념과 청크의 벡터를 OpenSearch Serverless에 두므로 벡터와 그래프 가운데 한쪽만 갱신된 순간이 생길 수 있습니다.

### 클러스터와 그래프 단위로만 거는 IAM

Neptune Database의 데이터 접근 정책은 클러스터 하나를 `arn:aws:neptune-db:region:account-id:cluster-resource-id/*` 형식으로 가리키고 질의로 데이터를 다루는 동작은 `ReadDataViaQuery`, `WriteDataViaQuery`, `DeleteDataViaQuery` 셋입니다([IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html)). 문서에 있는 리소스 형식은 클러스터뿐이라 네임드 그래프나 노드 라벨 단위로 권한을 줄 수 없습니다. Neptune Analytics는 그래프 단위입니다.

그래서 한 클러스터에 여러 팀이나 고객사의 그래프를 두면 격리는 애플리케이션 코드가 맡습니다. COA의 설계 콘솔 질의 검사기는 Neptune의 기본 그래프가 모든 네임스페이스 그래프의 합집합이라는 점을 주석에 적고 사용자가 쓴 `FROM`, `GRAPH`, `SERVICE`를 거부한 뒤 해당 네임스페이스의 `FROM` 절을 직접 넣습니다. openCypher에서는 테넌트 ID가 붙은 라벨이 모든 노드 패턴에 있어야 통과시킵니다([query_safety.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16)). 이 검사는 그 API를 거칠 때만 적용됩니다. IAM의 단위가 클러스터이므로 `ReadDataViaQuery` 권한이 있는 역할은 엔드포인트에 직접 붙어 모든 네임스페이스를 읽을 수 있습니다. 파트 1의 '권한은 시맨틱 레이어와 온톨로지 밖에서'에서 말한 대로 권한은 실행 엔진에서 강제해야 하므로 고객사나 권한 등급을 확실히 나눠야 하면 클러스터나 그래프를 나눠야 합니다. AWS 문서는 2026-11-27에 출시된 Graph Sessions를 테넌트마다 그래프 하나를 두는 용도로 소개합니다([Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)).

### 사용 설명서에 없는 추론과 RDFox 연합 질의

Neptune과 Neptune Analytics의 사용 설명서는 RDFS·OWL 추론을 기능으로 설명하지 않으며 "지원하지 않는다"는 문장도 없습니다(2026-12-15 기준). AWS Database Blog의 RDFox 연동 글(2023-02-20)은 외부 엔진을 붙입니다. Neptune Streams로 변경분을 읽는 Lambda가 데이터를 ECS 위의 RDFox로 복제하고 RDFox가 OWL 공리와 Datalog 규칙으로 새 트리플을 물질화하면, Neptune에서 SPARQL 1.1 연합 질의(Federated Query)의 `SERVICE` 절로 그 결과를 함께 읽습니다([AWS Database Blog](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/)).

파트 1의 '물질화와 질의 재작성' 기준으로 보면 이 구성은 물질화입니다. 도출된 트리플은 RDFox의 메모리에 있고 최신 변경이 답에 반영되기까지는 스트림 복제 지연만큼 걸립니다. 게다가 Neptune의 연합 질의는 기본 인증 헤더를 보내지 못하므로 해당 블로그 글은 RDFox에 인증 없는 guest 역할을 만들도록 구성했습니다. 따라서 추론 결과를 읽는 경로에는 IAM이 걸리지 않습니다. 반대로 질의 재작성은 COA가 택했습니다. OBDA(온톨로지 기반 데이터 접근, 온톨로지 질의를 원천의 SQL로 바꿔 실행) 엔진인 Ontop이 OWL 2 QL(질의를 SQL로 다시 쓸 수 있도록 표현력을 줄인 OWL 프로필) 범위에서 SPARQL을 SQL로 바꿔 Athena에서 실행합니다.

### 비용이 쌓이는 단위

COA가 기본으로 쓰는 `db.r8g.large`는 us-east-1에서 월 약 200달러입니다([deploying.md:791](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L791)). Neptune Analytics의 프로비저닝 그래프는 16 m-NCU부터라서 쓰지 않는 시간에도 그만큼 냅니다. Graph Sessions는 4 또는 8 s-NCU(1 s-NCU는 메모리 1 GiB와 vCPU 0.25)로 시작해 초 단위로 과금하고 트래픽이 없으면 15분 뒤 멈춥니다([그래프 유형](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html), [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)). COA v0.4.0이 고정한 엔진 1.4.7.0([storage-stack.ts:106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L106))은 2027-06-03에 지원이 끝나므로 새로 만들 때는 이후 버전을 고릅니다([엔진 릴리스](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html), 2026-12-15 기준).

### 어느 엔진을 고를까

위의 제약을 정리하면 이렇게 고를 수 있습니다(글쓴이의 판단).

- 온톨로지를 RDF 표준으로 관리하고 SPARQL·SHACL로 검증한다면 Neptune Database를 씁니다.
- 그래프 알고리즘이나 벡터 검색과 그래프 순회를 한 저장소에서 하거나 Bedrock KB GraphRAG를 쓴다면 Neptune Analytics를 씁니다.
- 테넌트나 권한 등급을 엄격히 나눠야 하면 클러스터나 그래프를 나눕니다. 사용량이 들쭉날쭉한 테넌트별 그래프에는 Graph Sessions가 맞습니다.
- 추론이 필요하면 RDFox 같은 규칙 엔진이나 Ontop 같은 OBDA 엔진을 Neptune 밖에 두고 추론 결과를 읽는 경로의 권한을 따로 설계합니다.

## 3. Bedrock Knowledge Bases: 설정으로 옮길 수 없는 LLM의 자리

Amazon Bedrock Knowledge Bases에는 그래프 저장소나 시맨틱 레이어를 직접 운영하지 않고 쓰는 관리형 경로가 둘 있습니다. 두 경로 모두 LLM이 판단하는 자리가 제품에 고정돼 있습니다. 문서용 GraphRAG는 구축 과정에 사람 검토를 끼워 넣을 수 없습니다. Redshift 위의 정형 검색(NL→SQL)은 `Retrieve`로 행을 받으면 질의 시점 경계가 LLM이 SQL을 쓴 직후에, `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤에 있습니다. 사람이 넣는 설명과 예시 질의로는 이 위치를 옮길 수 없습니다(2026-12-15 기준 AWS 문서).

### GraphRAG: 바꿀 수 없는 그래프 구축

GraphRAG 지식 베이스는 S3의 문서로 Neptune Analytics에 그래프와 벡터를 함께 만듭니다. 문서에 적힌 처리 순서는 이렇습니다.

1. 입력: 데이터 원본은 S3만 됩니다.
2. 청킹과 임베딩: 지식 베이스의 청킹 전략을 쓰며(계층적 청킹이면 검색 결과에 자식 청크만 나옵니다) 임베딩 모델의 차원은 그래프의 벡터 인덱스 차원과 같아야 합니다.
3. 추출(LLM): 그래프 구축 모델(graph construction model)이 문서에서 엔티티, 사실, 관계를 뽑습니다. 고를 수 있는 모델은 Claude 3 Haiku(Legacy 상태), Claude Haiku 4.5, Amazon Nova 계열(Nova 2 포함)입니다.
4. 그래프: AWS 블로그의 설명대로 만들어지는 그래프는 청크를 문서에, 엔티티를 청크에 잇습니다.
5. 검색: 먼저 벡터 검색으로 관련 청크를 찾고 그 청크에 연결된 그래프 노드나 청크 ID를 가져온 뒤 그래프를 순회해 주변 청크를 넓혀 가져옵니다.

출처는 [GraphRAG 개요](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html), [GraphRAG 지식 베이스 만들기](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html), [GA 발표 블로그](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/)(2025-03-07)입니다. 추출 단계는 데이터 원본의 `contextEnrichmentConfiguration`에 모델 ARN과 `CHUNK_ENTITY_EXTRACTION` 방식을 주어 켜며 설정 항목은 이것이 거의 전부입니다. 문서의 제약 목록 첫 줄부터 그래프 구축 방식을 바꿀 설정을 지원하지 않는다고 못 박습니다. 엔티티 유형, 관계 이름, 추출 프롬프트, 온톨로지를 지정할 설정이 없습니다. 추출 결과를 사람이 검토하는 단계도 없으므로 파트 1의 기준으로 검증되지 않은 추출입니다.

검색은 벡터 검색에서 출발하고 그래프 순회는 첫 검색이 찾은 청크의 주변만 넓힙니다. 그래서 첫 검색에 걸리지 않은 문서는 그래프에 연결이 있어도 답에 포함되기 어렵습니다. 보험 예제로 보면 메모에만 있는 정비업체 연결을 찾으려면 추출 모델이 그 메모 문장에서 정비업체 엔티티를 뽑아야 하고 질문의 벡터 검색이 그 메모나 이웃 청크에 닿아야 합니다. 올해 사기 의심 청구 전체를 세는 전체 요약 질문은 상위 청크에서 출발하는 이 흐름의 범위 밖에 있으므로 파트 1의 결론대로 건수는 정형 데이터 질의로 세야 합니다.

운영할 때는 세 가지를 확인해야 합니다. GraphRAG는 프랑크푸르트, 런던, 아일랜드, 오리건, 버지니아 북부, 도쿄, 싱가포르의 7개 리전에서만 제공되고 서울은 없습니다. Neptune Analytics 그래프는 자동 확장(autoscaling)을 지원하지 않아 그래프 용량을 직접 정해야 하며 비용은 그래프의 m-NCU 시간, 추출과 임베딩 호출, S3 저장으로 나뉩니다. 지식 베이스를 지워도 그래프는 지워지지 않고 과금이 계속되므로 그래프는 따로 지워야 합니다.

### 정형 검색: LLM이 쓰는 SQL과 best effort 힌트

정형 검색은 `knowledgeBaseConfiguration.type`이 `SQL`인 지식 베이스입니다. 질의 엔진은 Redshift만 됩니다(Provisioned 또는 Serverless). 데이터는 Redshift 데이터베이스나 Glue Data Catalog 테이블에 둘 수 있고 Glue 테이블은 `awsdatacatalog.<Glue 데이터베이스>.<테이블>` 형식으로 부릅니다([정형 데이터 저장소 연결](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html)). 처리 순서는 세 단계입니다.

1. 동기화(결정적): `StartIngestionJob`은 스키마 메타데이터만 가져오고 테이블 데이터는 가져오지 않습니다. 스키마가 바뀔 때마다 다시 동기화해야 합니다([동기화](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html)).
2. SQL 생성(LLM): `GenerateQuery`는 자연어를 SQL로만 바꾸고, `Retrieve`는 SQL을 만들어 실행한 결과를 돌려주며, `RetrieveAndGenerate`는 그 결과로 쓴 답까지 돌려줍니다.
3. 실행(결정적): Redshift가 지식 베이스의 인증 수단으로 SQL을 실행합니다.

SQL 생성에 주는 힌트는 생성 컨텍스트(`QueryGenerationContext`)에 넣습니다. 테이블은 50개까지 적을 수 있고 테이블 설명은 200자까지이며 테이블과 열마다 `INCLUDE`나 `EXCLUDE`를 줄 수 있습니다. 자연어와 SQL을 짝지은 예시 질의(curated query)는 10개까지이고 각각 1,000자까지입니다([QueryGenerationContext](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html), [CuratedQuery](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html)). 지표 정의, 조인 경로, 용어집을 따로 등록할 필드가 없으므로 이런 내용은 설명문에 써야 합니다.

보험 예제의 지급 보험금 합계에 맞춘다면 생성 컨텍스트는 이런 모양이 됩니다. API 형식을 따라 쓴 글쓴이의 예시입니다.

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

COA의 거버넌스 지표와 달리 이 SQL은 그대로 실행되지 않고 LLM에게 예시로만 주어집니다. 생성 컨텍스트는 최선 노력(best effort)으로만 적용되고 결과도 비결정적(non-deterministic)입니다. 정확도를 높이는 용도일 뿐이니 생성된 SQL은 직접 검증하라는 것이 문서의 안내입니다. 포함·제외 목록에도 가드레일을 대신할 수 없다는 주의가 붙어 있습니다. 힌트는 LLM이 고를 범위를 좁혀 줄 뿐 강제하지는 않습니다. 사고일로도 읽히는 질문이 오면 기간을 `paid_date`로 걸지 `loss_date`로 걸지는 여전히 모델이 정합니다. 예시의 날짜 범위(2026-07-01부터 2026-10-01 전까지)도 고정값이라 다음 분기에 "지난 분기"를 어느 날짜로 바꿀지 역시 LLM이 정합니다. 숫자가 중요한 질문은 `Retrieve`로 행과 SQL을 받아 쓰거나 답의 숫자를 코드로 행과 대조해야 합니다.

### 지식 베이스 하나에 인증 수단 하나

정형 검색의 인증 수단은 지식 베이스마다 하나입니다. IAM 서비스 역할, Redshift 데이터베이스 사용자(Provisioned만), Secrets Manager 비밀 가운데 하나를 고르고(Glue Data Catalog 테이블에는 IAM 서비스 역할만 됩니다) 서비스 역할이면 Redshift에 `IAMR:<역할 이름>` 사용자를 만들어 `SELECT`만 줍니다. 공식 문서에서도 CREATE·UPDATE·DELETE 권한을 주지 말고, 임의의 SQL 실행이 Text-to-SQL 애플리케이션의 보안 위험인 만큼 제한된 역할과 읽기 전용 데이터베이스, 샌드박스를 쓰도록 권고합니다([질의 엔진과 권한 설정](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)). 지식 베이스를 호출하는 사람은 누구든 이 인증 수단의 권한으로 질의합니다. 손해사정 팀과 영업 조직이 볼 수 있는 테이블이 다르다면 권한 등급마다 지식 베이스와 역할을 따로 만들어야 합니다. 접근 제어 목록(ACL) 필터가 없는 S3 GraphRAG 지식 베이스도 같은 방식으로 나눠야 합니다.

### 2026-05-10부터 자동으로 켜지는 교차 리전 추론

정형 검색은 서울을 포함한 15개 상용 리전에서 제공됩니다([지원 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html)). 2026-05-10부터 정형 데이터 저장소를 쓰는 지식 베이스는 `GenerateQuery`, `Retrieve`, `RetrieveAndGenerate`를 교차 리전 추론(cross-Region inference)으로 처리합니다. 공식 문서에 따르면 서울(ap-northeast-2), 뭄바이, 싱가포르, 상파울루 리전에서는 지역 한정 교차 리전 추론을 쓸 수 없어 추론 요청이 국외 리전에서 처리될 수 있습니다. 데이터는 원래 리전에 저장되지만 프롬프트와 출력은 다른 리전에서 처리될 수 있습니다. 이 동작은 정형 지식 베이스 전체에 자동으로 켜집니다([정형 지식 베이스의 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html)). 데이터 위치 요건이 있는 조직은 질문과 스키마 설명이 담긴 프롬프트가 국외에서 처리될 수 있다는 조건을 도입 전에 검토해야 합니다.

### 문서에 공개되지 않은 것

- GraphRAG의 추출 프롬프트와 그래프 스키마
- 정형 검색에서 SQL을 쓰는 모델
- 최종 사용자의 신원을 정형 검색의 SQL 실행까지 전달하는 방법
- 정형 검색의 교차 리전 추론을 끄는 방법

### 맞는 경우와 맞지 않는 경우

두 관리형 경로는 운영 부담이 적은 대신 LLM의 자리와 권한 단위를 바꿀 수 없습니다. 아래는 위의 제약에서 끌어낸 글쓴이의 판단입니다.

- GraphRAG가 맞는 경우: 문서가 S3에 있고 7개 리전 중 하나를 쓸 수 있으며 검토하지 않은 추출을 근거 문서와 연결 후보를 찾는 데만 쓸 때입니다.
- GraphRAG가 맞지 않는 경우: 엔티티 유형과 관계를 업무 온톨로지에 맞춰야 하거나 추출 결과를 사람이 승인해야 하거나 건수와 빠짐없는 목록이 답인 질문입니다.
- 정형 검색이 맞는 경우: Redshift가 이미 웨어하우스이고 LLM이 쓴 SQL을 행과 함께 받아 사람이나 코드가 검증할 수 있을 때입니다.
- 정형 검색이 맞지 않는 경우: 지급 보험금 합계처럼 매번 같은 숫자가 나와야 하는 지표, 사용자마다 볼 수 있는 행이 다른 데이터, 프롬프트가 국외 리전으로 나가면 안 되는 서울 워크로드입니다.

## 4. graphrag-toolkit: 정확 일치로 합치고 순위로 돌려주는 문서 그래프 라이브러리

AWS Labs의 graphrag-toolkit에는 두 라이브러리가 있습니다. lexical-graph는 문서에서 LLM으로 엔티티와 사실을 뽑아 그래프를 만들고 BYOKG-RAG는 이미 구축된 그래프를 LLM이 탐색하며 답을 찾습니다. lexical-graph의 구축 시점 경계는 청크마다 부르는 추출 호출 직후이며 그 뒤의 엔티티 병합은 정규화한 문자열이 정확히 같은지만 보는 결정적인 코드입니다. 검색은 순위를 매긴 맥락을 정해진 크기만큼 돌려주므로 빠짐없는 목록이나 건수가 필요한 질문에는 맞지 않습니다.

이 장의 코드는 [graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit)(Apache-2.0)의 lexical-graph 태그 v3.21.1(커밋 6e71a3e, 2026-11-30)과 BYOKG-RAG 태그 v3.21.0(커밋 a241fb7, 2026-11-10) 기준입니다. 뒤에서 볼 COA v0.4.0은 문서 경로에 lexical-graph 3.21.0을 고정해 쓰며 추출, ID, 쓰기 코드는 3.21.1과 같습니다.

### 문장을 맥락의 단위로 두는 3계층 lexical graph

lexical-graph는 청크를 답의 재료로 쓰는 보통의 RAG와 달리 청크가 아니라 문장(명제, statement) 하나를 맥락의 기본 단위로 둡니다([graph-model.mdx:39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39)). 질문과 의미상 거리가 멀지만 답에는 필요한 정보를 벡터 검색 너머에서 찾아오는 데 설계 목표를 둡니다. 모든 노드를 무작정 이으면 잡음이 커지고 연결이 너무 적으면 교차 문서 근거를 못 찾으므로, 공식 그래프 모델은 세 계층에 국소 연결과 전역 연결의 역할을 나눠 둡니다.

<a href="/assets/images/graphrag-toolkit-lexical-graph.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: graphrag-toolkit 공식 개발 문서의 3계층 lexical graph 모델. 계보 층(하늘색: Source, Chunk), 요약 층(연두색: Topic, Statement, Fact), 엔티티-관계 층(분홍색: Entity, RELATION)으로 나뉘며 Fact 노드가 서로 다른 문서의 Statement를 SUPPORTS 간선으로 잇습니다">
  <img src="/assets/images/graphrag-toolkit-lexical-graph.png" alt="graphrag-toolkit 공식 3계층 lexical graph 설계도. 상단 하늘색 계보 층에 Source와 NEXT/PREVIOUS로 이어진 Chunk가 EXTRACTED_FROM 간선으로 연결돼 있다. 중간 연두색 요약 층에는 Chunk를 MENTIONED_IN으로 가리키는 Topic, Topic에 BELONGS_TO로 속하고 PREVIOUS로 이어진 Statement, Statement를 SUPPORTS로 뒷받침하는 Fact가 있다. 왼쪽의 Fact 노드는 다른 출처 문서의 Statement도 함께 가리켜 문서 간 연결을 만든다. 하단 분홍색 엔티티-관계 층에는 value와 class 속성을 지닌 Entity 노드가 SUBJECT/OBJECT 간선으로 Fact에 붙고 Entity끼리 RELATION(value, count)으로 이어진다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx)(커밋 6e71a3e, `lexical-graph.png`). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

- **계보 층(Lineage tier)**: 원문 메타데이터를 담는 `Source`와 본문 텍스트·임베딩을 담는 `Chunk`로 이뤄집니다. 청크는 `EXTRACTED_FROM`으로 원문을 가리키고 앞뒤 청크끼리 `NEXT`/`PREVIOUS`로 이어집니다. 청크 임베딩에는 원문 메타데이터(`file_name`, 버전 시각 등)와 주제 라벨이 의도적으로 제외되므로(`excluded_embed_metadata_keys`), 문서 메타데이터는 벡터가 아니라 그래프 필터링과 출처 추적에 쓰입니다.
- **요약 층(Summarisation tier)**: `Topic`(주제), `Statement`(명제 문장), `Fact`(주어-관계-목적어 사실)가 놓입니다. 주제는 문서 하나 안에만 묶여 같은 문서의 청크와 명제를 잇는 국소 연결을 맡습니다. 명제는 질의 시점 LLM 컨텍스트 창에 실제로 돌려주는 기본 단위이며 주제 안에서 `PREVIOUS` 간선으로 순서를 유지합니다. 반대로 사실은 말뭉치 전체에서 같은 문자열이면 한 노드로 합쳐져, 위 그림 왼쪽처럼 서로 다른 출처 문서의 명제를 `SUPPORTS` 간선으로 잇는 전역 연결을 만듭니다.
- **엔티티-관계 층(Entity-Relationship tier)**: `value`와 `class`를 갖는 `Entity` 노드와 `RELATION`(`value`, `count`) 간선입니다. 엔티티는 `SUBJECT`, `OBJECT` 간선으로 사실에 붙으며, 키워드 기반 정확 일치 검색이 그래프 아래쪽에서 들어가는 진입점으로 쓰입니다.

실제 Neptune 저장소와 코드에서는 이 노드 라벨과 간선 이름을 모두 이중 밑줄(`__Source__`, `__Chunk__`, `__EXTRACTED_FROM__` 등)로 감싸 씁니다.

### 추출은 LLM이, 병합과 쓰기는 코드가

추출 파이프라인은 `_configure_extraction_pipeline`이 Extract(추출)와 Build(구축) 두 단계로 조립합니다([lexical_graph_index.py:380-528](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528)). 아래 공식 흐름도에서 보듯 Bedrock LLM 호출은 Extract 단계의 명제 추출과 주제 추출 두 곳에 집중되고, Build 단계의 그래프 쓰기와 임베딩 저장은 결정적 코드가 맡습니다.

<a href="/assets/images/graphrag-toolkit-extract-and-build.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: graphrag-toolkit의 Extract와 Build 파이프라인 공식 흐름도. Extract 단계에서 Amazon Bedrock으로 명제와 주제를 뽑고, Build 단계에서 그래프를 Amazon Neptune에, 임베딩을 Amazon OpenSearch Serverless에 저장합니다">
  <img src="/assets/images/graphrag-toolkit-extract-and-build.png" alt="graphrag-toolkit Extract-Build 파이프라인. 데이터 소스가 Extract 단계의 load, chunk, extract propositions, extract topics를 거치며 뒤 두 단계가 Amazon Bedrock을 호출한다. 이어 Build 단계에서 build graph가 Amazon Neptune에 그래프를 쓰고, store embeddings가 Amazon OpenSearch Serverless에 임베딩을 저장한다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Extract and Build](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png)(커밋 6e71a3e). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

1. 청킹: 기본값은 `SentenceSplitter(chunk_size=256, chunk_overlap=25)`입니다([lexical_graph_index.py:268](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L268)).
2. LLM 호출 1, 명제 추출: 청크를 문맥 없이도 읽히는 원자적 명제로 나누고 대명사를 풉니다. `enable_proposition_extraction`의 기본값이 True입니다.
3. 선택 단계 `InferClassifications`: 청크 일부를 표본으로 뽑아 가장 중요한 엔티티 분류 5가지를 묻습니다. 말뭉치 단위로 한 번만 호출합니다.
4. LLM 호출 2, 주제 추출: 호출 1이 뽑아 둔 원자적 명제들을 주제별로 묶고, 같은 프롬프트 안에서 `entity|label` 형식의 엔티티·분류, `entity|RELATIONSHIP|entity` 관계, 속성을 한꺼번에 추출합니다.
5. 선택 단계 `OntologyFilter`: LLM 호출이 없는 결정적 후처리입니다. 공식 문서가 밝히듯 목적은 사실의 정확성(correctness)이 아니라 분류·관계 이름의 일관성(consistency)을 맞추는 데 있습니다([ontology-guided-extraction.mdx:54](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54)).

호출 2가 끝나면 LLM이 판단하는 단계는 없으며 이 결과는 누구도 검토하지 않고 검색 대상이 됩니다. 기본 모델은 추출에 `us.anthropic.claude-sonnet-4-6`, 임베딩에 영어 전용인 `cohere.embed-english-v3`입니다([config.py:36-41](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41)). 한국어 문서라면 임베딩 모델부터 다국어 모델로 바꿔야 합니다. COA는 추출에 기본 채팅 모델인 Claude Haiku 4.5([constants.ts:168-180](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L180)), 임베딩에 Cohere Embed v4를 쓰고([graph_build.py:1515-1526](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L1515-L1526)) 분류 추론과 버전 관리를 기본으로 켭니다([constants.py:395-402](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L395-L402)).

빌드 단계의 빌더는 매개변수 목록을 행으로 푸는 `UNWIND`와 중복 없이 합치는 `MERGE`를 묶은 openCypher 문 하나로 노드와 간선을 씁니다([fact_graph_builder.py:110-113](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113)). `MERGE`의 키가 다음 절에서 볼 해시 ID이므로 병합 규칙이 여기서 그대로 실행됩니다. 문서 메타데이터에서 값이 list, dict, set인 항목은 모두 빠지므로([metadata_utils.py:8-20](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20)) 출처를 남기려면 문자열 필드로 풀어서 넣어야 합니다.

### 정확 일치 병합과 분류 차이로 갈리는 노드

lexical-graph는 노드 ID를 내용에서 만듭니다. `_create_node_id`는 각 값을 소문자로 바꾸고 공백을 `_`로 바꾼 뒤 `"{type}::{v1}::{v2}"`를 해시합니다([id_generator.py:221-242](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242)).

| 노드 | 해시 입력 | 같은 노드가 되는 범위 |
|---|---|---|
| 주제 | (문서 ID, 주제 문자열) | 한 문서 안 |
| 명제 | (주제 ID, 명제 문자열) | 한 주제 안 |
| 사실 | `"{주어} {관계} {목적어}"` 문자열 | 말뭉치 전체 |
| 엔티티 | (값, 분류) | 말뭉치 전체 |

같은 내용을 다시 넣으면 같은 ID가 나오므로 재처리에 안전하며 문서를 넘어 엔티티와 사실이 저절로 합쳐집니다. 그 대신 합쳐지는 조건은 정규화한 문자열의 완전한 일치뿐입니다. 파트 1의 '엔티티 해소: 정확 일치에서 사람 검토까지'에서 본 세 방식 가운데 가장 싸고 결과가 매번 같은 정확 일치 방식에 해당합니다.

엔티티 ID에 분류 문자열이 들어가므로 분류가 조금만 달라도 다른 노드가 됩니다. 파서는 `entity|label` 줄을 `|`로 나눈 뒤 값에는 `clean()`을 적용해 괄호 안 내용과 앞뒤 공백을 지우지만, 분류에는 `_`를 공백으로 바꾸고 `title()`을 부르는 `format_classification`만 적용하고 공백을 지우지 않습니다([topic_utils.py:24-37](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37)). 모델이 `<업체명> | 정비업체`처럼 `|` 양옆에 공백을 넣으면 분류가 `" 정비업체"`가 되고 ID 생성이 앞의 공백을 `_`로 바꾸므로 `정비업체`와 다른 해시가 나옵니다. 한글에는 `title()`이 아무 일도 하지 않습니다.

모델이 고르는 분류 이름 자체도 청크마다 다를 수 있습니다. 분류 추론을 켜면 선호 분류 목록이 프롬프트에 들어가지만, 프롬프트는 새 분류를 만들기보다 목록에서 고르기를 우선하라고만 안내합니다([prompts.py:77](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/prompts.py#L77)). 모델이 같은 업체를 `정비업체`라고도 `사업장`이라고도 부를 수 있습니다. 그 이름이 ID에 들어가므로 어느 노드가 같은 대상인지도 LLM이 정합니다.

이를 줄이는 설정은 셋입니다. `include_classification_in_entity_id`를 끄면 값만 해시하지만 'Amazon(회사)'과 'Amazon(지명)'처럼 다른 대상도 합쳐집니다. 사람이 정한 선호 분류 목록을 주거나 온톨로지 지침으로 `OntologyFilter`를 켜면 분류 체계를 사람이 정한 목록 쪽으로 맞춥니다.

엔티티는 값과 분류 문자열로 저장되므로 청구 번호가 엔티티로 뽑히지 않으면 주제 이름이나 사실 문자열에만 남고 사고일도 속성이 아니라 문장 속 문자열입니다. 그래서 '접수일 차이 365일 이내' 같은 조건은 이 그래프에서 openCypher로 옮기기 어렵고 테이블이나 매핑으로 만든 그래프에서 걸러야 합니다.

### 검색: 키워드, 세 갈래 엔티티 찾기, 결정적 후처리

기본 검색인 traversal search는 질문에서 뽑은 키워드와 벡터로 엔티티와 청크를 찾은 뒤, 그래프를 따라 명제 문장을 모아 점수로 줄 세우는 구조입니다. 내부적으로는 하위 검색기 두 개를 묶어 다음 순서로 동작합니다([traversal_based_base_retriever.py:252-290](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L252-L290)).

1. 키워드: 주제 인덱스(없으면 청크 인덱스)에서 다양성을 준 벡터 검색으로 상위 5개를 가져오고, LLM이 한 번 호출돼 키워드를 최대 3개 고릅니다([keyword_vss_provider.py:62-75](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/keyword_vss_provider.py#L62-L75)).
2. 엔티티 찾기: 기본값 `ec_entity_provider='vss'`에서는 세 가지 조회를 동시에 실행해 합칩니다([processor_args.py:89](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L89), [entity_vss_provider.py:107-131](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_vss_provider.py#L107-L131)). 키워드와 정확히 같은(없으면 `STARTS WITH`로 시작하는) 엔티티, 질문으로 벡터 검색한 상위 주제 3개에 붙은 엔티티, 키워드로 같은 검색을 한 상위 주제 3개에 붙은 엔티티입니다. 합친 뒤 질문과 키워드로 재순위합니다.
3. 엔티티 네트워크: 탐색의 출발점인 시드(seed) 엔티티마다 사실 수가 많은 이웃을 5개, 4개씩 두 홉 넓힙니다. `ec_max_depth` 기본값은 3이지만 루프가 `range(3, 1, -1)`이라 실제로는 두 홉입니다([entity_context_provider.py:49](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49)). 재순위해 맥락 3개를 남깁니다.
4. 하위 검색기 `ChunkBasedSearch`는 청크 벡터 검색(상위 10개)에서, `EntityNetworkSearch`는 엔티티 네트워크 문자열에서 출발해 청크 → 주제 → 명제 순으로 확장하고 재순위기는 TF-IDF로 고정됩니다([composite_traversal_based_retriever.py:45-46](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L45-L46), [같은 파일 174행](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L174)).
5. 결과는 중복 제거, 재순위, 가지치기, 자르기 같은 결정적 후처리 12단계를 거칩니다([traversal_based_base_retriever.py:26-39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39)).

질의 하나당 LLM 호출은 키워드 선택과 답변 생성 두 번입니다. 그 사이의 검색은 결정적이지만 키워드가 바뀌면 이후 단계의 결과도 바뀝니다. 분류가 갈린 노드는 키워드 경로에서 손해를 봅니다. 키워드가 `값|분류` 형식이면 분류까지 같은 노드만 찾고 값만 있으면 갈린 노드를 노드마다 사실 수로 따로 점수를 매기므로([entity_provider.py:25-60](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60)) 한 대상의 사실이 여러 노드에 흩어지면 각 노드의 순위가 실제보다 낮아집니다. 대안인 `TopicBeamSearch`는 빔 너비 100, 깊이 6으로 같은 청크와 이웃 청크를 따라갑니다. 3.21.1부터는 엔티티 이웃 확장(`use_entity_neighbors`, 기본 꺼짐)을 켜면 주제당 엔티티를 6개로 제한합니다([processor_args.py:105-112](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L105-L112)). COA v0.4.0이 쓰는 3.21.0은 이 엔티티 이웃 확장을 켜며([strategies.py:445](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/lexical/strategies.py#L445)) 주제당 엔티티 수 상한이 없고, 이웃 주제 수만 두 버전 모두 `max_entity_neighbors`(기본 100)로 제한됩니다.

### 순위로 돌려주는 검색: 목록과 건수를 얻지 못하는 이유

검색은 질문에 가까운 순서대로 맥락을 모으고 정해진 크기에서 자릅니다. 기본값은 결과 5개, 주제당 명제 10개, 전체 명제 200개입니다([processor_args.py:69-74](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L69-L74)). 답을 쓰는 LLM은 이 안에 든 것만 압니다. 그래서 다음 세 가지 한계가 생깁니다.

- 정답이 맥락보다 많으면 다 맞혀도 목록이 빠집니다. 관계 질문의 조건에 맞는 청구가 수십 건이면 이 크기로는 다 담을 수 없습니다.
- 답에 나오는 건수는 검색된 맥락에서 센 값이라 말뭉치 전체의 건수가 아닙니다. 문서에 합계가 적혀 있지 않은 한 맥락에 담긴 건수를 넘지 못합니다.
- 테이블에만 있는 조건은 문서 검색으로 거를 수 없습니다. 사기 의심 표시나 접수일이 테이블에만 있으면 문서 검색은 그 조건을 모른 채 질문과 단어가 겹치는 메모를 대신 채우기 쉽습니다.

순위로 고르는 방식 때문에 정답 메모가 빠지기도 합니다. 메모에만 있는 정비업체 연결처럼 같은 문장 틀이 여러 메모에 반복되면 다른 정비업체를 적은 비슷한 메모가 정답 메모를 순위에서 밀어낼 수 있습니다. 밀집 벡터 검색은 청구 번호가 정확히 같은지를 따로 보지 않습니다. 추출 LLM이 청구 번호를 엔티티로 뽑지 않거나 정확 일치 병합이 정비업체 노드를 여럿으로 가르면, 키워드에서 출발한 그래프 확장도 정비업체에 닿기 어렵습니다.

파트 1의 '보험 예제: 순위와 집합의 차이'에서 내린 결론이 여기에도 그대로 적용됩니다. 그래프 검색은 연결 후보를 출처 문서와 함께 찾는 데 쓰고 빠짐없는 목록과 건수는 다른 경로에서 만듭니다. 메모에 정비업체 코드가 이름 옆에 붙어 있다면 그 코드를 규칙으로 읽어 `claim_shop_link` 같은 테이블에 쓰고 정형 데이터 질의로 셉니다.

### 버전 관리와 테넌트 라벨

ID가 내용에서 나오므로 같은 문서를 다시 넣어도 그래프가 늘지 않습니다. 내용이 바뀐 문서는 버전 관리(기본값 꺼짐)로 다루는데, 켜면 바뀐 문서를 다시 넣을 때 이전 `__Source__`의 `valid_to`를 닫고 새 하위 그래프를 만듭니다([versioned-updates.mdx:32-56](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L32-L56)). 질의 엔진에도 versioning을 켜야 현재 버전만 보고 켜지 않으면 버전 정보를 무시한 채 답을 만듭니다([versioned-updates.mdx:144](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L144)). 문서끼리 공유하는 사실과 엔티티 노드는 버전 밖에 있습니다. 멀티테넌시는 라벨 이름에 테넌트 ID를 붙이는 방식(`__Chunk__user123__`)이라 한 저장소 안에서 이름을 나눌 뿐이며 접근 제어 경계는 아닙니다.

### BYOKG-RAG: 설계된 그래프를 LLM이 탐색하는 검색

BYOKG-RAG(bring your own KG)는 테이블에서 매핑으로 만든 그래프처럼 이미 구축된 지식 그래프에 자연어로 질문하는 라이브러리입니다. 그래프를 새로 만들지 않으므로 경계는 질의 쪽에만 있습니다.

<a href="/assets/images/graphrag-toolkit-byokg-rag.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: BYOKG-RAG 공식 아키텍처. KG-Linker가 질문과 스키마에서 엔티티·초안 답·관계 경로·그래프 질의를 생성하고, 다중 검색기가 그래프 맥락을 모은 뒤 정제 루프를 거쳐 LLM이 최종 답을 씁니다">
  <img src="/assets/images/graphrag-toolkit-byokg-rag.png" alt="BYOKG-RAG 공식 아키텍처. 입력 질문과 KG가 KG-Linker로 들어가 엔티티 추출, 초안 답 엔티티 생성, 관계 경로 제안, 그래프 질의어 생성의 네 작업을 수행한다. 결과는 Graph Retrievers(Entity Linking, agentic/scoring 기반 Triplet Retrieval, Path Retrieval, Graph Query Retrieval)로 전달돼 그래프 맥락을 모으고, Refinement 루프를 반복한 뒤 LLM response를 만든다." />
</a>

*그림: AWS Labs, [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md)(커밋 a241fb7, `byokg_rag.png`). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/LICENSE).*

질의 루프는 `query(query, iterations=2)`입니다([byokg_query_engine.py:180-347](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347)). 한 회차마다 KG-Linker라는 LLM 호출이 질문과 그래프 스키마를 받아 엔티티, 관계 경로, 초안 답, openCypher 질의를 한꺼번에 내놓고, 엔티티는 모든 노드 이름을 대상으로 퍼지 문자열 매칭(thefuzz, 상위 3개)을 돌려 노드에 연결합니다. 근거 논문([Mavromatis et al., EMNLP 2025](https://arxiv.org/abs/2507.04127))의 기본값도 문자열 매칭이며 bge-m3는 선택 사항인 임베딩 연결에 쓰는 인코더입니다. 그다음 세 검색기가 단계마다 LLM이 고른 관계를 따라 최대 3홉까지 이동하거나(위 그림 Triplet Retrieval의 기본 구현인 `AgenticRetriever`), LLM이 제안한 경로를 따라가거나(`PathRetriever`), LLM이 쓴 openCypher를 실행합니다(`GraphQueryRetriever`). 기본값에서 `query()` 안의 LLM 호출은 외부 반복 2회에서 회차마다 KG-Linker 1회와 3홉 탐색 시 홉당 2회(관계 선택·가지치기)가 더해져 최대 14회이며, 최종 답변 생성 호출은 호출 측이 별도로 실행합니다.

`is_query_safe`는 `CREATE`, `MERGE`, `DELETE`, `CALL` 같은 키워드를 NFKC 정규화와 주석 제거 변형까지 검사해 막습니다([graph_retrievers.py:376-408](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408)). [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101)가 이 검사를 다층 방어(defence in depth)로만 다루라고 하듯 실제 쓰기 방지는 읽기 권한만 준 IAM 역할이 맡아야 합니다. 매핑으로 만든 그래프라도 마지막 목록은 LLM이 쓴 질의와 LLM이 고른 트리플로 정해집니다. 관계 질문의 후보를 찾는 데는 쓸 만하지만 빠짐없는 목록은 파트 1에서처럼 정형 데이터 질의로 만들어야 합니다.

### 어느 라이브러리를 언제 쓸까

- lexical-graph: 문장 단위의 출처가 필요하고 문서가 자주 바뀌어 버전을 남겨야 할 때 맞습니다. 선호 분류 목록이나 온톨로지 지침을 사람이 정하고, 출처는 문자열 필드로 넣고, 한국어라면 임베딩 모델을 바꿉니다.
- BYOKG-RAG: 사람이 설계한 그래프가 이미 있고 그 위에서 관계를 탐색하는 질문을 받을 때 씁니다. 질문당 LLM 호출이 많으므로 지연과 비용을 먼저 확인하고 읽기 전용 IAM 역할로 실행합니다.

## 5. COA: 테이블에서 답까지 데이터가 지나는 길

COA에서 LLM은 카탈로그 초안을 쓰고 질문마다 경로와 질의를 고릅니다. 온톨로지, 매핑, 셰이프는 사람이 승인한 카탈로그에서 코드가 만듭니다.

Context Ontology Accelerator(COA)는 AWS가 2026년 7월 31일 공개한 Apache-2.0 오픈 소스입니다. 2026년 12월 기준 최신 버전은 v0.4.0(2026-12-07)이며 이 장의 코드 링크는 모두 그 커밋 9318d98에 고정했습니다. 문서에 따르면 `make deploy-dev`가 CDK 스택 17개와 커넥터를 약 40분에 배포합니다([deploying.md:516](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516)).

A-Box(개별 청구·계약 같은 사실)는 물질화하지 않고 Ontop이 SPARQL을 SQL로 바꿔 원천에서 실행하므로 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서 본 OBDA 구성입니다. COA 코드는 이 구성을 VKG(virtual knowledge graph, 데이터를 옮기지 않고 질의할 때 SQL로 바꿔 읽는 가상 지식 그래프)라고 부릅니다.

<a href="/assets/images/coa-architecture.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 구축 시점과 질의 시점 구조(2026년 12월 기준 문서와 코드). 단계 번호는 아래 표의 여덟 단계를 따르고, 단계마다 LLM, 코드, 사람 가운데 누가 결정하는지 표시했습니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/coa-architecture.png" alt="COA v0.4.0 구조. 구축 시점에는 1 네임스페이스와 태그, 2 스캔, 3 보강, 4 검토, 5 온톨로지 생성, 6a 검증과 6b 승인, 7 배포가 이어지고, 규칙은 LLM이 초안을 쓰면 사람이 확인해 게시하며, 문서 지식 그래프 구축은 검토 없는 별도 줄로 돈다. 배포는 S3 latest/에 VKG 파일 세 개만 복사하고 셰이프는 버전 스냅숏에 남는다. 질의 시점인 8 서빙에서는 라우터가 경로를 고르고, Tier 2는 결과가 불충분하면 SQL 에이전트가 한 번 더 푼다. 모든 SQL은 SQL 방화벽과 Cedar를 거쳐 공유 런타임 역할로 Athena에서 실행되고, 결과 행은 런타임 SHACL(latest/constraints_shacl.ttl, rules_shacl.ttl)이 검사한다." />
</a>

*COA 저장소의 아키텍처 그림([aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator), Apache-2.0)을 바탕으로 다시 그렸습니다.*

정형 데이터가 거치는 여덟 단계를 아래 표에 정리했습니다. 서빙은 Bedrock AgentCore의 관리형 에이전트 실행 환경인 AgentCore Runtime 위에서 돌며, 실행되는 SQL은 모두 SQL 방화벽과 AWS의 오픈 소스 권한 정책 언어인 Cedar 검사를 거칩니다. 마지막 서빙 단계의 경로는 셋으로 나뉩니다. Tier 1은 저장된 지표 SQL을 그대로 실행하고, Tier 2는 LLM이 SQL이나 SPARQL을 쓰며, Tier 3는 문서 그래프에서 찾은 내용으로 LLM이 답을 씁니다.

| 순서 | 단계 | 입력 | 판단하는 주체 | 출력 |
|---|---|---|---|---|
| 1 | 네임스페이스와 태그 | 이름, 언어 | 코드 | DataZone(AWS의 데이터 카탈로그·공유 서비스) 프로젝트, Athena 워크그룹, 태그로 정한 원천 범위 |
| 2 | 스캔 | 태그를 붙인 Glue 데이터베이스 | 코드(Glue, Athena 표본 추출) | 테이블·열 메타데이터, 표본 값 |
| 3 | 보강 | 스캔 결과 | LLM(테이블마다 1회, 외래 키 1회) | 설명, 동의어, 용어집, 기본 키·외래 키 초안 |
| 4 | 검토 | 보강 초안 | 사람(데이터 담당자) | 승인된 카탈로그 |
| 5 | 온톨로지 생성 | 승인된 카탈로그 | 코드. 그라운딩 재순위만 LLM | OWL, R2RML, 제약 설정이 든 제안 |
| 6 | 검증과 승인 | 제안 | 코드(일관성 검사기 HermiT 등), 사람 | 게시된 버전(S3 스냅숏) |
| 7 | 배포 | 게시된 버전 | 코드 | Neptune 서빙 그래프, 개념 임베딩, S3 `latest/`, Ontop 서비스 |
| 8 | 서빙 | 질문과 호출자 권한 | 라우터(코드 또는 LLM 1회)와 경로별 처리 | 행, 답, 실행 기록 |

기본 모델은 보강과 그라운딩 재순위에 Claude Haiku 4.5, 라우터에 Claude Haiku 5.5, SQL·SPARQL 작성에 Claude Sonnet 5, 규칙 초안에 Claude Opus 5.5입니다([constants.ts:168-236](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L236)).

### 네임스페이스부터 승인된 카탈로그까지

데이터의 범위는 네임스페이스와 태그가 정하며 이 단계에는 LLM이 개입하지 않습니다. 네임스페이스를 만들 때 준 언어(예: `language: "ko"`)로 보강 단계가 설명과 동의어를 씁니다([namespaces.md:36-40](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/namespaces.md#L36-L40)). 원천은 Glue 데이터베이스와 문서 버킷에 `{prefix}:namespace` 태그로 네임스페이스 ID를 붙여 수집 대상에 포함합니다([sources.md:530](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L530), [sources.md:1501](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1501)).

원천을 등록하면 상태가 SCANNING, ENRICHING, PENDING_REVIEW 순서로 바뀝니다. 스캔은 Glue `GetTables`로 테이블과 열을 읽고 앞부분 최대 10만 행([dialects.py:82-83](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/dialects.py#L82-L83))에서 서로 다른 값이 1~25개이면서 행이 그 세 배 이상인 문자열 열에서만 Athena로 `SELECT DISTINCT … LIMIT 25`를 돌려 표본 값을 뽑습니다([athena_sampler.py:208-228](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L208-L228)). 이 값은 `distinctValues`로 저장돼 Tier 2의 SQL 작성 프롬프트에 힌트로 들어갑니다. 다만 Athena 쿼리가 성공 이외의 상태로 끝나거나 시간을 넘기면 코드는 로그 없이 빈 목록을 돌려줍니다([athena_sampler.py:244-252](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252)).

보강은 ECS 작업이 LLM을 두 번에 나눠 부릅니다. 1차는 테이블마다 한 번씩 병렬로 불러 테이블·열 설명, 동의어, 용어집 용어, 태그, 기본 키 후보를 받으며, 프롬프트는 기본 키를 `id`, `_id`, `_key` 같은 이름 규칙으로 추론하라고 지시합니다([prompts.py:12-55](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L12-L55)). 2차는 전체 스키마를 압축한 요약 하나로 외래 키를 한 번에 추론하고 이 프롬프트도 열 이름 규칙을 근거로 삼습니다([relationship_inferrer.py:19-43](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L19-L43)). 초안의 키에는 `source: "AI_INFERRED"`와 신뢰도가 붙지만 프롬프트의 JSON 예시가 외래 키 0.95([relationship_inferrer.py:32](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32)), 기본 키 0.9([prompts.py:27](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L27))일 뿐이며 이 값이 보정된 확률이라는 근거는 코드와 문서에 없습니다.

검토는 사람이 합니다. 담당자가 고친 설명은 출처(`enrichmentSource`)가 `STEWARD_EDITED`가 되어 다시 스캔해도 보강이 덮어쓰지 않습니다([sources.md:969](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L969), [sources.md:1050-1056](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1050-L1056)). 일괄 승인(`POST .../sources/{sourceId}/approve`)을 보내면 원천이 APPROVED가 됩니다([sources.md:1014-1020](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1014-L1020)). 구축 시점 경계는 이 검토 앞에 있습니다.

같은 원천 안의 외래 키에는 테이블 승인과 별도의 검토 단계가 없습니다. 2차 추론은 외래 키의 `review_status`를 비워 둡니다([relationship_inferrer.py:239-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246)). 객체 속성, R2RML 조인, SHACL의 `sh:class`를 만들 때 모두 거치는 판정 함수는 상태가 비어 있으면 통과시킵니다(`if not review_status: return True`, [base.py:1131-1153](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153)).

`PENDING_REVIEW`를 받는 것은 원천을 넘나드는 외래 키뿐입니다. 문서도 테이블을 승인하면 추론된 관계가 함께 승인된다고 적고 특정 관계를 빼려면 승인 뒤 `PATCH .../tables/{tableId}/keys`로 그 외래 키를 `REJECTED`로 바꾸라고 안내합니다([sources.md:987-992](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L987-L992)). 설명만 읽고 테이블을 승인하면 틀린 외래 키도 조인이 되므로 검토 절차에 외래 키 목록 확인을 넣어야 합니다.

### 승인된 카탈로그를 코드로 옮긴 OWL, R2RML, SHACL

온톨로지 생성 단계는 승인된 테이블 구조를 그대로 온톨로지 개념과 매핑 파일로 옮깁니다. 기본 전략 `table_to_ontology`는 테이블을 `owl:Class`, 일반 열을 `owl:DatatypeProperty`, 승인을 통과한 외래 키를 `owl:ObjectProperty`로 만듭니다. 기본 키는 `owl:hasKey`와 키 속성의 카디널리티 제약, 동의어는 `skos:altLabel`, 테이블 설명은 `rdfs:comment`가 됩니다([table_to_ontology.py:478-811](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L811)). R2RML은 테이블마다 TriplesMap 하나를 두고 외래 키마다 부모 TriplesMap으로 가는 조인을 하나씩 둡니다. 보험 예제의 청구 테이블이라면 생성 결과는 아래와 같은 모양이 됩니다. 생성 규칙을 따라 줄여 쓴 예시이며 접두사 `ind:`는 네임스페이스마다 다르고 `scl:`은 외래 키 출처 같은 주석에 쓰는 COA 엔진의 자체 어휘입니다. R2RML의 열 이름은 원천 이름을 그대로 쓰도록 큰따옴표로 감싼 SQL 식별자로 들어갑니다([constants.py:768-778](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L768-L778)).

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

SHACL의 원본이 되는 제약 설정(키의 필수·유일 조건, 데이터형, 참조 조건)은 모두 `source: db_constraint`로 표시되지만([config.py:149](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149)) 원천이 키를 선언하지 않았다면 이 제약은 LLM이 추론하고 사람이 승인한 키에서 나옵니다. 그라운딩을 빼면 이 단계에는 LLM이 없고 파트 1의 Direct Mapping처럼 같은 카탈로그에서는 같은 결과물이 나옵니다.

#### 그라운딩: 생성 단계에서 LLM이 끼어드는 유일한 곳

그라운딩(grounding)은 새 클래스를 Schema.org 같은 공개 어휘의 클래스에 대응시키는 일입니다. 이름이 정확히 같은지 보고, 벡터 검색과 어휘 색인으로 후보를 모으고, LLM이 후보를 재순위하고, 점수로 등급을 매깁니다([grounding.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L4-L16)). 기준은 0.85 이상 `exact`, 0.65 이상 `high_confidence`, 0.40 이상 `ambiguous`입니다([grounding.py:441-485](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L441-L485)). 벡터 후보 유사도의 폭이 0.05보다 좁으면 검색이 후보를 구별하지 못한 것으로 보고 LLM이 높은 점수를 줘도 `ambiguous`로 낮춥니다([grounding.py:100-106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106)).

`exact`나 `high_confidence`면 `rdfs:subClassOf`와 `skos:exactMatch` 또는 `skos:closeMatch`를 쓰고 `ambiguous`면 `skos:relatedMatch`와 `matchConfidence` 주석만 남깁니다([table_to_ontology.py:506-534](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L506-L534)). 검증 결과에 표시되는 것은 `skos:relatedMatch` 쪽뿐이며 참고용 검토 항목(`AMBIGUOUS_MATCH`)으로 나옵니다. `exact`나 `high_confidence`로 매겨진 대응은 틀렸더라도 `rdfs:subClassOf`로 들어가고 따로 표시되지 않습니다([tier3.py:255-295](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L255-L295)). 대응은 검토 전에 제안에 들어갑니다. 담당자가 `POST /proposals/update`에서 공개 어휘에 대응하지 않는 테이블 목록(`novelTables`)으로 지우거나 수동 재정의(`groundingOverrides`)로 바꾸지 않으면 그대로 게시됩니다([ontologies.md:170-184](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L170-L184)). 그라운딩의 사람 검토는 테이블 승인이 아니라 이 제안 승인입니다.

### 검증, 승인, 배포

검증(`POST .../validate`) 결과는 세 등급입니다. 1등급(차단)의 일관성 검사는 OWL 일관성 검사기 HermiT로 모순과 만족 불가능한 클래스만 확인하고 추론한 사실은 쓰지 않습니다([tier1.py:167](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167)). A-Box가 가상이라 데이터 오류는 잡지 못합니다. 2등급은 OntoQA(클래스 수, 관계 풍부도처럼 온톨로지 구조를 숫자로 재는 지표 모음)이고 3등급(검토)에는 앞의 그라운딩 항목 같은 검토 대상이 들어갑니다.

제안을 승인하면 버전이 게시되고 S3 스냅숏에 `ontology.ttl`, `mappings.r2rml`, `shapes.ttl`, OWL 2 QL에 맞춰 `owl:hasKey`를 뺀 `vkg/ontology.ttl`, 승인된 키를 PRIMARY KEY로 적은 H2용 DDL `vkg/schema.sql`, 변경 요약 `diff.json`이 생깁니다([publish.py:638-687](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/publish.py#L638-L687)). 배포(`POST /ontology/versions/{n}/deploy`)는 온톨로지를 스테이징 그래프에 올린 뒤 SPARQL `MOVE GRAPH` 한 번으로 서빙 그래프에 옮기고([deploy.py:657](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657)), 개념 임베딩을 다시 계산해 OpenSearch Serverless에 쓰고, `latest/`에 VKG 파일 세 개를 복사합니다([storage.py:24](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24)).

```python
VKG_FILES = {
    "vkg/ontology.ttl": "ontology.ttl",
    "mappings.r2rml": "mappings.r2rml",
    "vkg/schema.sql": "schema.sql",
}
```

`shapes.ttl`은 이 목록에 없으므로 뒤에서 볼 런타임 SHACL은 이 파일을 읽지 못합니다. 첫 배포는 네임스페이스의 Ontop ECS 서비스도 만듭니다. 컨테이너는 Ontop 5.5.0을 번역 전용으로 띄우고([Dockerfile:1-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/Dockerfile#L1-L9)) 실제 데이터 없이 `schema.sql`의 스키마만 담은 H2 데이터베이스에 붙인 뒤 `ontology.ttl`과 `mappings.r2rml`을 불러옵니다([entrypoint.sh:6-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L6-L9), [entrypoint.sh:158-168](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L158-L168), [entrypoint.sh:241-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L241-L246)). Ontop이 SPARQL을 SQL로 바꾸면 그 SQL은 서빙 쪽이 Athena에서 실행합니다.

VKG용 온톨로지에서 COA가 빼는 것은 `owl:hasKey` 같은 일부 구문이고 키 속성의 카디널리티 제약은 남습니다([proposals.py:927-937](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L927-L937)). 카디널리티 제약은 OWL 2 QL 밖에 있고([OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL)) Ontop이 지원하는 온톨로지는 RDFS와 OWL 2 QL입니다([Ontop 핵심 개념](https://ontop-vkg.org/guide/concepts.html)). 그러니 이 제약이 질의 결과를 바꾸리라고 기대할 수 없으며 그런 조건은 SHACL로 따로 검사해야 합니다.

### 질문마다 경로를 정하는 라우터

서빙은 AgentCore Runtime 위의 Context Manager가 맡고 라우터가 정보 수집, 빠른 경로 확인, 검색, 분류 LLM 호출 순서로 경로를 정합니다([route.py:4-35](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35)). 코드가 이름과 동의어로 지표를 찾고 빠른 경로의 조건을 채우면(차원을 따로 넘기면 남은 단어는 따지지 않음) LLM 없이 Tier 1로 보냅니다([route.py:154](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L154), [route.py:443-460](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460)). 그 밖의 질문은 Haiku 5.5를 한 번 불러 경로를 정합니다. 이 호출은 샘플링 파라미터를 지정하지 않고 모델 기본값으로 실행됩니다([classifier.py:533-535](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535)). 그래서 같은 질문도 다른 경로로 분류될 수 있고 경로가 바뀌면 질의 시점 경계도 함께 바뀝니다. 경로를 고정해야 하는 질문은 요청에 `tierOverride`, `strategy`, `mode`를 지정합니다.

<a href="/assets/images/coa-question-routing.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0에서 질문이 가는 경로와 경로마다 보장하는 것. 빠른 경로는 코드가, 나머지는 LLM 분류기가 정하고, 질의 시점 경계의 위치는 경로마다 다릅니다. 정형 경로에서 SQL을 한 번에 쓰는 작성기(writer)의 결과가 불충분하면 기본 설정에서 SQL 에이전트가 한 번 더 풉니다. 아래 칸은 경로별로 설계가 보장하는 것(초록)과 틀릴 수 있는 곳(빨강)입니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/coa-question-routing.png" alt="라우터는 코드의 빠른 경로(지표 하나만 맞고 남은 단어와 관련 문서가 없을 때)와 LLM 분류기로 나뉜다. 경로는 네 가지다. Tier 1은 저장된 Athena SQL을 그대로 실행한다. Tier 2는 매핑된 클래스만 통과시키는 필터 뒤에서 LLM이 SQL 또는 SPARQL을 쓰고, 결과가 불충분하면 SQL 에이전트가 한 번 더 푼다. Tier 3와 Deep Reasoning은 20행 상한 뒤 LLM이 답을 합성한다. hybrid는 문서마다 예/아니오를 확인한 뒤 코드가 집계한다. 빈 답은 Deep Reasoning으로 다시 풀린다. 모든 SQL은 방화벽과 Cedar, Athena, 런타임 SHACL을 거친다. 아래에는 경로별로 보장하는 것과 틀릴 수 있는 곳이 있다. 틀릴 수 있는 곳에는 tierOverride로 고정했을 때 저장된 SQL이 질문의 기간과 필터를 무시하고 전체 합계를 돌려주는 경우(:start_date/:end_date 자리표시자를 선언하고 dimensions로 넘기면 피함), 1,000행 상한, 110초·5단계 예산이 포함된다." />
</a>

| 경로 | 가는 조건 | LLM이 하는 일 | 질의 시점 경계 |
|---|---|---|---|
| Tier 1 거버넌스 지표 | 빠른 경로, 또는 분류기가 지표 질문으로 볼 때 | 없음(저장된 SQL을 Athena에서 그대로 실행). 분류기 경로에서는 경로 선택 | 빠른 경로에는 없음. 분류기 경로는 경로를 고른 직후 |
| Tier 2 `nl_to_sql_first`(기본) | 분류기가 정형 질의로 볼 때, 또는 지표 질문인데 맞는 지표가 없을 때 | Sonnet 5가 SQL을 씀(실행 오류가 나면 오류를 받아 한 번 고쳐 씀) | SQL을 쓴 직후 |
| Tier 2 `ontop` | `strategy: ontop`을 지정하거나, NL→SQL이 답을 내지 못했을 때 | Sonnet 5가 SPARQL을 쓰고 Ontop이 SQL로 바꿈 | SPARQL을 쓴 직후 |
| Tier 2 SQL 에이전트 | 라우터가 정형 경로로 보낸 질문에서 작성기(writer)의 결과가 불충분할 때(행 없음, 값이 모두 0·NULL인 한 행, 신뢰도 0.6 미만) | 스키마와 값을 조회하며 SQL을 고쳐 쓰는 에이전트가 한 번 더 풂 | 마지막 SQL을 쓴 직후 |
| Tier 3 `topic_beam` | 분류기가 문서 질문으로 볼 때 | 렉시컬 그래프에서 찾은 노드로 답을 씀 | 답을 쓴 뒤 |
| Deep Reasoning | 분류기가 `agentic`으로 보거나 `mode: deep-reasoning`을 지정할 때 | 계획에 따라 SQL과 문서 검색을 반복하고 답을 합성 | 답을 쓴 뒤 |
| hybrid | 정형과 문서가 모두 필요한 건수·목록 질문으로 볼 때 | 후보 SQL을 쓰고, 후보마다 문서를 읽어 예/아니오를 확인. 집계는 코드 | 마지막 예/아니오 확인 뒤 |
| 빈 답 대체 | 단일 경로의 답이 신뢰도 0.3 미만으로 비었거나 Tier 3가 답하지 못했을 때 | 같은 질문을 Deep Reasoning으로 다시 풂 | 답을 쓴 뒤 |

hybrid([decide.py:228-240](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240))는 후보 SQL을 만들지 못하거나 후보가 0건이면 Deep Reasoning으로 넘깁니다([engine.py:130-133](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133)). 파트 1에서는 엔진이 먼저 거르고 LLM은 남은 문서만 읽게 하는 순서를 권했는데 COA의 경로 가운데 hybrid가 그 순서에 가장 가깝습니다.

표의 조건은 코드에서 왔습니다. 신뢰도는 응답의 `confidence.score`입니다. Tier 2에서는 LLM이 스스로 매긴 점수에서 출발해 결과가 0행이면 깎고 잘렸으면 그 사실만 적습니다([response_assembler.py:514-558](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L514-L558)). NL→SQL은 첫 작성과 오류에 따른 수정을 합쳐 2회까지 시도합니다([nl_to_sql/strategy.py:174-175](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/strategy.py#L174-L175)). 라우터 경로의 기본값 `writer_first`([config.py:157-162](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L157-L162))는 작성기의 결과가 불충분하면 SQL 에이전트에게 한 번 더 맡겨 행이 있는 쪽 답을 씁니다([orchestrator.py:1719-1764](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1719-L1764), [orchestrator.py:1800-1815](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1800-L1815)). 빈 답 대체는 신뢰도 0.3 미만의 빈 결과와 Tier 3가 답하지 못한 경우에 작동합니다([orchestrator.py:1701-1705](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705), [orchestrator.py:1925-1964](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964)).

#### Tier 1: 코드가 이름으로 찾는 지표

Tier 1은 지표를 ID, 이름, 동의어 색인으로 찾고 글자가 다르면 문자열 유사도 0.88 이상만 받습니다. 코드 주석은 이것이 오타나 복수형을 잡는 안전망이지 의미 검색이 아니라고 설명합니다([metric_resolver.py:362-370](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370)). 0.88은 철자 차이를 잡는 기준이라 표현을 바꾼 질문은 지표에 매칭되지 않고 지표 정의 없이 Tier 2로 넘어갑니다. 예를 들어 지급일(`paid_date`)로 거르는 지급 보험금 지표를 만들어 두어도 "7~9월 사고 지역별로 보험금이 얼마나 지급됐나"처럼 바꿔 물으면 Tier 2의 LLM이 SQL을 새로 쓰며 기간을 `loss_date`로 걸지는 모델이 정합니다.

지표 이름이 맞아도 다른 조건이 남으면 빠른 경로로 가지 않습니다. 원시 SQL 지표는 질문에서 기간, 필터, 묶음을 읽지 않으므로 "지난 분기 지역별 지급 보험금 합계"는 "지난 분기"와 "지역별"이 남아 Tier 2로 넘어갑니다([serve.md:993-1001](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L993-L1001)). 이때 지표의 공식, 설명, 차원과 남은 단어가 Tier 2에 함께 가지만 SQL은 Tier 2의 LLM이 씁니다.

Tier 1에 남기는 방법은 둘입니다. 첫째로 `options.dimensions`에 `{name, value}` 필터(연산자는 `=`만)를 담아 보냅니다([serve.md:92-94](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L92-L94)). 코드는 지표 SQL에 적힌 `:이름` 자리표시자를 그 지표의 차원 선언으로 보고 넘어온 값을 그 자리에 리터럴로 넣습니다. 다만 관련 문서가 함께 걸리는 네임스페이스에서는 차원을 넘겨도 분류기 호출로 빠질 수 있으므로 아래의 `tierOverride: 1`과 함께 써야 합니다.

SQL에 자리표시자가 없는 차원을 넘기면 Tier 1은 실행하지 않고 Tier 2나 Tier 3로 넘깁니다([metric_resolver.py:228-245](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L228-L245), [metric_resolver.py:1113-1140](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L1113-L1140)). 둘째로 `options.tierOverride: 1`을 주면 저장된 SQL을 그대로 실행합니다([serve.md:1051-1057](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1051-L1057)). 원시 SQL 지표에는 "지난 분기"를 날짜로 바꾸는 단계가 없으므로 지역별 묶음은 지표 SQL에 넣고 분기는 시작일과 종료일 자리표시자로 받습니다. 자리표시자 없이 `tierOverride`로만 고정하면 조건을 좁힌 질문에도 전체 합계가 답처럼 돌아옵니다.

아래는 이렇게 만든 지표와 질의의 예시입니다. 필드 이름은 COA의 API 모델([metric-service.smithy:875-930](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/metric-service.smithy#L875-L930), [serve.smithy:531-546](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L531-L546))과 serve.md를 따랐고 값은 글쓴이가 보험 예제로 채웠습니다. 먼저 `POST /namespaces/{namespaceId}/metrics`로 등록하는 지표입니다.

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

질문은 `POST /namespaces/{namespaceId}/query`로 보냅니다. 문서를 색인한 네임스페이스에서는 관련 문서가 있으면 지표 질문도 분류 호출로 가므로 `tierOverride`도 함께 줍니다.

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

응답의 `result` 안에서 볼 필드는 넷입니다([serve.smithy:1065-1074](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L1065-L1074)). `tier`는 답한 경로이고 이름이나 동의어가 정확히 맞은 지표라면 `confidence`는 1.0입니다([response_assembler.py:482-496](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L482-L496)). `queryUsed`는 값을 넣어 실행한 SQL이며 `includeDebugInfo`를 보내고 `viewSource` 권한이 있을 때만 옵니다([serve.md:59-63](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L59-L63)). 행이 잘렸는지는 실행 기록(`trace`)의 `t1.execute` 단계에 `truncated`로 남습니다([orchestrator.py:4405-4415](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L4405-L4415)).

```json
{
  "result": {
    "tier": 1,
    "confidence": { "score": 1.0, "rationale": "Deterministic metric: total_paid_amount" },
    "resultRows": [{ "loss_region": "…", "total_paid_amount": "…" }],
    "queryUsed": "SELECT c.loss_region, … WHERE p.paid_date >= CAST('2026-07-01' AS DATE) …",
    "trace": [{ "step": "t1.execute", "status": "success", "detail": { "rowCount": "…", "truncated": false } }]
  },
  "requestId": "…"
}
```

질문 속 필터·묶음 조각을 조합해 지표를 만드는 조각 지표(fragment metric)는 영어 질문만 읽습니다. 그래서 `ko` 네임스페이스에서는 이 경로를 건너뛰고 단일 지표 일치로 넘어갑니다([serve.md:1097-1100](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1097-L1100)).

#### Tier 2: 매핑된 클래스만 보는 NL→SQL과 Ontop

Tier 2의 기본 전략 `nl_to_sql_first`는 NL→SQL이 실패하거나 신뢰도 낮은 빈 결과를 내면 Ontop 전략으로 넘어갑니다([strategy.py:40-53](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L40-L53)). 두 작성기 모두 매핑된 클래스만 봅니다. NL→SQL은 R2RML로 매핑된 클래스만 검색해 테이블 정의 문맥을 만들고([sql_generator.py:597-603](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/sql_generator.py#L597-L603)) Ontop 경로에서 LLM이 받는 T-Box 문맥(클래스와 속성 정의만 모은 부분)에도 R2RML의 `rr:class`로 매핑된 클래스만 들어갑니다([tbox_context.py:119-150](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150)). 이 필터가 있어 파트 1의 "조용한 실패: 매핑 없는 개념의 빈 결과"가 생기지 않습니다. Ontop 경로에서는 LLM이 이 문맥으로 SPARQL을 씁니다. 검사기를 통과하면 Ontop이 R2RML 매핑을 펼쳐 SQL로 바꾸고 그 SQL이 권한 검사와 방화벽을 거쳐 Athena에서 실행됩니다. 질문에 매핑된 개념 자체가 아예 없으면 번역기가 `CANNOT_ANSWER`를 내고 빈 SPARQL을 돌려주지만, 매핑된 엔티티에 요청한 속성이나 기간이 없을 때 LLM이 `NOT_ANSWERABLE_FIELD`·`NOT_ANSWERABLE_RANGE` 거절 문구(`SELECT ?answer WHERE { BIND(...) }`)를 쓰면 SPARQL만 돌려주는 번역 API(MCP(Model Context Protocol)의 `translate_sparql`)가 이를 정상 SPARQL처럼 신뢰도 점수와 함께 넘깁니다([main.py:895-919](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919)). COA 문서는 답할 수 없는 질문이면 빈 SPARQL을 돌려준다고 적지만([agent-access.md:268-270](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/agent-access.md#L268-L270)) 속성·기간 누락 거절은 그대로 통과합니다.

관계 질문을 Ontop 경로로 풀면 이런 모양이 됩니다. 아래는 파트 1의 기준 청구 `CL00044`(접수일 `2026-01-14`)를 보험 예제 스키마의 이름으로 작성한 예시이며 SPARQL은 WHERE 절 본문만 적었습니다.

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

표준 SPARQL 1.1 연산자 대응표에는 날짜에 기간(`xsd:duration`)을 더하고 빼는 식이 없으므로([SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping)), 파트 1과 마찬가지로 기준 접수일 앞뒤 365일을 상수 날짜로 미리 계산해 넣습니다. Ontop 확장 날짜 함수를 쓴다면 `ofn:daysBetween`으로 두 날짜의 일수 차이를 구해 거를 수도 있습니다([Ontop 표준 준수](https://ontop-vkg.org/guide/compliance.html)).

R2RML 매핑 규칙대로 펼치면 SQL은 대략 아래 같은 모양이 됩니다. 두 청구 패턴은 `claim` 테이블의 자기 조인이 되고 정비업체와 손해사정인 패턴은 외래 키 조인이 됩니다. 글쓴이가 매핑 규칙을 따라 손으로 쓴 예시이므로 실제 Ontop 출력의 별칭과 형식은 다릅니다.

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

이 질의는 원천에서 돕니다. 매핑한 그래프가 빠짐없이 답하는 것은 테이블에 있는 사실뿐이므로 정비업체 연결이 메모에만 있는 청구는 나오지 않습니다. Athena 실행기는 바깥 질의에 LIMIT이 없으면 1000을 붙이고 그보다 큰 LIMIT은 1000으로 낮춥니다([athena.py:705-718](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718)). 잘린 사실은 실행 기록의 `truncated` 값으로만 드러나고 신뢰도 점수는 바뀌지 않습니다([response_assembler.py:552-555](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L552-L555)). 목록 질문의 결과를 쓰는 쪽은 `truncated`를 직접 확인해야 합니다.

#### Tier 3, Deep Reasoning, hybrid: 답 문장을 LLM이 쓰는 경로

Tier 3의 기본 엔진은 렉시컬 그래프 위의 `topic_beam`입니다([config.py:113-117](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L113-L117)). Deep Reasoning은 계획을 세우고 SQL과 문서 검색을 반복한 뒤 답을 합성하는 에이전트 루프입니다. Deep Reasoning은 시간 예산(배포 기본 110초)이나 단계 한도(기본 5단계, [config.py:521](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L521), [factory.py:78](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/factory.py#L78))가 다하면 남은 검색 단계를 건너뛰고 끝나므로 같은 질문이라도 답에 담기는 근거가 달라질 수 있습니다([serve-stack.ts:861-864](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864)).

두 경로는 같은 합성기로 답을 씁니다([agentic/\_\_init\_\_.py:7-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/__init__.py#L7-L8)). 합성기는 정형 결과를 기본 20행에서 자르며([synthesizer.py:1418](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418), [composition.py:25-26](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26)) 모델에게 넘기는 행 묶음에는 전체 행 수를 넣지 않습니다. 그래서 SQL이 맞는 행을 모두 가져와도 답은 20건만 나열하고 그것이 전부인 것처럼 쓸 수 있습니다. 상한은 `TIER3_SYNTH_MAX_ROWS`로 올릴 수 있지만 파트 1에서 말한 답 속 숫자와 행의 대조는 Deep Reasoning에 없습니다. 응답의 `queryUsed`에 실행한 SQL이 남으므로 숫자가 중요한 답은 그 SQL을 다시 실행해 확인합니다.

hybrid는 LLM에게 후보마다 예/아니오만 묻고 건수는 코드가 세므로 이 문제가 생기지 않습니다. 후보 SQL은 열로만 거르고 기록 ID와 답에 쓸 열을 돌려주도록 작성기에 지시합니다([engine.py:6-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L6-L9)). 이 SQL을 잘못 쓰면 처음부터 빠진 후보는 되살릴 수 없고 후보 SQL에도 1,000행 상한이 걸립니다. 후보는 300개까지만 확인하며([verify.py:37](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L37)) 상한이나 시간 한도 때문에 확인하지 못한 후보가 있으면 답에 '최소'라는 표시가 붙습니다([engine.py:153-175](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L153-L175)). hybrid는 문서로 확인한 후보만 세므로([verify.py:113-125](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L113-L125)) 약관상 보상 여부처럼 예/아니오로 답할 질문이 목록 질문으로 분류되면 확인된 후보가 없어 건수가 0으로 나올 수 있습니다. REST 질의는 API Gateway의 29초 통합 제한에 걸리므로 Deep Reasoning처럼 오래 걸리는 답은 스트리밍 엔드포인트나 MCP로 받습니다([serve.md:117-128](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L117-L128)).

### 답 옆에서 도는 두 가지 검사

서빙은 결과 행을 pyshacl로 검사합니다(런타임 SHACL). 기본은 위반을 표시만 하며 차단 모드(`shaclBlocking`)를 켜면 위반한 행을 내보내지 않습니다. 검사가 읽는 `latest/constraints_shacl.ttl`과 `latest/rules_shacl.ttl`은 Rules 저장소의 게시 함수만 씁니다([rules_store.py:1490-1498](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498)). 승인은 셰이프를 스냅숏의 `shapes.ttl`에 쓰고 배포는 VKG 파일 세 개만 복사하므로 제안 단계의 셰이프는 서빙에 닿지 않습니다. 규칙을 게시하기 전까지 검사는 `no_shapes`를 기록하고 행을 그대로 내보냅니다([orchestrator.py:5212-5213](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L5212-L5213)). 승인할 때 제약을 컴파일해 게시한다는 코드 주석([proposals.py:3087-3089](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089))은 이 코드와 맞지 않습니다.

규칙을 서빙에 올리는 길은 Rules 저장소입니다. `POST .../rules/draft`에 영어 한 문장으로 규칙을 보내면 기본값 Opus 5.5가 규칙 명세와 SHACL 초안을 돌려주고 저장은 하지 않습니다([rules.smithy:269-275](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L269-L275), [constants.ts:226-236](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L226-L236)). 사람이 확인해 `POST .../rules`로 만들고([rules.smithy:209](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L209)) `POST .../rules/publish`로 게시하면 코드가 SHACL 파일 두 개로 컴파일합니다([rules.smithy:519-523](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L519-L523)). 규칙은 그 규칙이 보는 열이 결과 행에 있을 때만 걸리고 지표 엔진의 답은 아직 검사하지 않습니다. 차단 모드를 켜면 기본 설정(`shacl_block_on_skip`)에서 검사하지 못한 결과는 내보내지 않으므로 지표 엔진의 답도 막힙니다. 작업량 상한 때문에 교차 필드 규칙 하나는 약 296행까지만 검사합니다([rules.md:150-166](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md#L150-L166)).

LLM이 업무 제약을 제안하는 `InferConstraints`도 있습니다. 다만 제약 설정을 바꾸는 `UpdateProposal`은 설정 전체를 교체하므로 본문이 커지기 쉽고 API의 웹 방화벽(WAF)은 본문 크기 규칙(`SizeRestrictions_BODY`)으로 8KB를 넘는 요청을 403으로 거부합니다([AWS WAF 기본 규칙 그룹](https://docs.aws.amazon.com/waf/latest/developerguide/aws-managed-rule-groups-baseline.html), [api-stack.ts:823-829](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829), [ontologies.md:1769-1772](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772)). 문서는 여러 요청으로 나누라고 하지만 전체를 교체하는 요청은 나눌 수 없으므로 제약을 서빙에 반영하려면 Rules 저장소로 게시하는 편이 낫습니다(글쓴이의 판단).

LLM이 쓴 SQL과 지표 SQL은 모두 실행 전에 SQL 방화벽과 Cedar 정책을 거칩니다. SELECT만 허용하고 위험한 함수와 테이블 함수를 막는 검사는 항상 돕니다. 반면 테이블 허용 목록과 열 거부 목록은 사용자의 권한 프로필에 그 항목이 있을 때만 적용되고 두 목록이 없는 권한은 제한 없는 권한으로 판정됩니다([sql_firewall.py:1052-1079](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079)). 방화벽은 네임스페이스 밖을 가리키는 참조와 `information_schema`도 거부하는데, 코드 주석은 Athena가 공유 런타임 역할로 실행돼 다른 네임스페이스의 Glue 데이터베이스까지 볼 수 있기 때문이라고 적습니다([sql_firewall.py:1398-1403](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403)). 권한 검사는 테이블·열 제한이 걸린 `data-analyst` 같은 분석가 권한으로 따로 시험해 봐야 합니다.

### 문서 경로, MCP 서버, 비용

문서 쪽은 COA가 앞 장의 lexical-graph 파이프라인을 Fargate 작업으로 감싸 돌립니다([sources-stack.ts:2307-2311](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2307-L2311)). 문서마다 Bedrock Guardrails 검사(`ApplyGuardrail`)를 거친 뒤([graph_build.py:2007-2014](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L2007-L2014)) 뽑은 사실이 검토 없이 Tier 3와 Deep Reasoning의 검색 대상이 됩니다.

MCP 서버는 도구 15개(`query`, `translate_sparql`, `rag_retrieval`, 지표 읽기 도구 등)를 제공하고 지표 쓰기 도구 5개는 기본으로 꺼 둡니다([server.py:2040-2073](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073)). 서버는 MCP·CLI 전용 Cognito 클라이언트의 ID 토큰 서명을 AgentCore의 JWT 검사와 별개로 다시 확인하고([claims.py:1-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8)) 사용자의 bearer 토큰을 그대로 Context Manager에 넘깁니다([context_manager.py:107-120](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120)). 에이전트가 자기 신원으로 데이터를 읽는 일이 없으므로 방화벽과 Cedar 판정은 질문한 사람의 권한으로 내려집니다.

문서에 따르면 기본 구성은 질문을 하나도 받지 않아도 한 달 약 1,600달러(시간당 약 2.2달러, us-east-1 온디맨드, 2026년 10월 정가 기준)가 듭니다([getting-started.md:195-197](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197)). 질문마다 드는 LLM 호출은 Tier 1 빠른 경로가 0회, Tier 2가 라우터 1회와 작성 1~2회(Ontop으로 넘어가면 더하고 결과가 불충분하면 SQL 에이전트 루프가 더해짐)이고, Deep Reasoning은 루프만큼, hybrid는 후보마다 1회가 더해집니다. 사용량이 적은 동안에는 질문 비용보다 유휴 인프라 비용이 훨씬 큽니다.

### COA에서 숫자를 다루는 순서

글쓴이가 보기에 COA에서 숫자를 보장하는 경로는 거버넌스 지표를 LLM 없이 실행하는 경로(빠른 경로, 또는 차원과 `tierOverride`로 고정한 지표)뿐입니다. Tier 2는 LLM이 쓴 SQL과 결과 행을 돌려주므로 숫자를 확인할 수 있지만 그 SQL을 사람이나 코드가 검토할 때만 믿을 수 있습니다. 구축 쪽에서는 같은 원천 안의 외래 키는 테이블 승인이, 그라운딩은 제안 승인이 유일한 사람 검토라는 점을 검토 절차에 넣어야 합니다. Deep Reasoning과 문서 경로는 근거를 찾는 데 쓰고 답 속 숫자는 `queryUsed`의 SQL을 다시 실행해 확인합니다.

## 6. AWS Context: 기본 정책이 검토 없이 게시하는 컨텍스트 그래프

AWS Context는 원천에서 오는 것이든 사람이 올린 것이든 Agent Context 안의 모든 쓰기를 변경 세트로 받고 큐레이션 정책에 따라 바로 게시하거나 검토로 돌립니다. 기본 정책이 검토로 돌리는 것은 그라운딩 제안과 추적 분석 제안뿐입니다(문서에서 유도한 온톨로지는 Agent Context 밖의 계정 수준 초안으로 만들어져 사람이 게시해야 쓸 수 있습니다). 질문에 답할 때는 AWS가 고른 모델로 도는 에이전트가 SQL과 답 문장을 모두 씁니다.

AWS Context는 2026-12-01에 GA가 된 관리형 서비스입니다. 온톨로지, 에이전트 피드백 학습, Databricks·Snowflake 연결 등은 미리 보기입니다([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)). 리소스의 단위는 Agent Context로, 계정당 20개까지 만들 수 있고 각 Agent Context에 그래프 하나가 대응하며 저장은 관리형 Neptune Analytics가 맡습니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html)). 코드가 공개되지 않았으므로 이 장은 2026년 12월 15일 기준 사용 설명서와 API 참조를 따릅니다.

<a href="/assets/images/aws-context-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Context의 데이터 흐름(2026년 12월 기준 문서). Agent Context 안의 쓰기는 모두 변경 세트로 들어오고 큐레이션 정책이 바로 게시할지 사람 검토로 돌릴지 정합니다. 기본 정책에서 사람이 검토하는 것은 그라운딩과 추적 분석 제안입니다. 문서에서 유도한 온톨로지는 변경 세트가 아니라 계정 수준의 초안으로 만들어지며 사람이 게시해야 가져오거나 매핑할 수 있습니다. 질의 시점에는 에이전트(LLM)가 고른 정의로 SQL을 쓰고 코드가 그 SQL을 원천에서 실행하며, LLM이 결과를 마지막으로 바꾸는 곳은 답을 쓰는 단계입니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/aws-context-flow.png" alt="AWS Context의 데이터 흐름도. 구축 시점에는 Glue 수집(코드, LLM 없음), 검증된 쿼리와 데이터 사전 가져오기(처리 방법은 문서에 없음), 온톨로지 가져오기(초안 없이 게시, SHACL은 실행하지 않는 텍스트), 그라운딩 제안(기본 정책에서 14일 뒤 자동 거절), Snowflake와 Databricks의 지표 정의 수집(미리 보기), Bedrock 관리형 지식 베이스 문서의 추출(LLM, 문서 ACL을 노드에 복사)이 변경 세트가 되어 큐레이션 정책을 지난다. 수집, 추출, 가져오기, 엔티티 해소, 직접 수정은 검토 없이 게시되고, 그라운딩과 추적 분석 제안은 검토를 기다린다. 문서에서 온톨로지 유도(미리 보기)는 변경 세트를 거치지 않고 Agent Context 밖의 계정 수준 초안으로 생성돼 사람이 검토해 게시해야 위의 컨텍스트로 가져오거나 매핑할 수 있다. 질의 시점에는 에이전트가 검색하고 정의를 고른 뒤 LLM이 읽기 전용 SQL 하나를 쓰고, 코드가 그 SQL을 원천에서 실행한다. 오류가 나면 SQL을 다시 쓰는 단계로 돌아가고, 마지막에 인용이 붙은 답을 쓴다. 결과마다 50행·20,000자까지 읽는다. Glue 원천에서 properties.sourceQuery의 SQL이 ExecuteSql 규칙(따옴표로 감싼 Glue ARN)을 따르면, 호출하는 쪽이 테이블 목록을 넣어 ExecuteSql로 다시 실행하고 숫자를 대조할 수 있다." />
</a>

### 원천마다 들어오는 것: 구조는 옮기고 문서는 추출

정형 원천은 LLM 없이 들어옵니다. Glue Data Catalog 연결에서는 계정에 자동 검색(auto-discovery)이 켜져 있어야 Glue가 메타데이터를 보내고 연결에 지정한 수집 역할로 데이터베이스, 테이블, 열을 밀어 넣습니다. 테이블마다 이름과 설명, 열마다 이름, 데이터 유형, 설명, 파티션 키 여부가 들어오고([Glue 테이블과 S3 테이블](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)) Glue의 비즈니스 용어집, 계보(lineage), 참조 링크도 함께 들어옵니다([Glue 비즈니스 컨텍스트](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html)). 노드의 타입은 내장 Data 온톨로지가 정합니다. 여기에는 검색용 공통 타입(Concept, Metric, ValidSql)과 관계(`joinsTo`, `declaredJoinsTo`)도 있습니다([Data 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html)). 정형 수집은 원천의 메타데이터를 그대로 옮기는 결정적 스키마 수집(deterministic schema ingestion)이므로([추출 비용과 지연](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html)) 결정적 구축입니다.

값, 통계, 조인은 오지 않습니다. Glue에 설명이 비어 있으면 그래프의 설명도 비고 외래 키가 없으면 이 시점의 그래프는 조인을 모릅니다. 원천 데이터는 옮기지 않고 질의할 때 원천 직접 SQL 실행 API(`ExecuteSql`)나 에이전트가 원천을 직접 읽습니다. Snowflake와 Databricks 연결(미리 보기)에서는 시맨틱 뷰와 메트릭 뷰의 지표 정의도 들여오는데, 값이나 질의 결과가 아니라 정의만 들어옵니다([Snowflake Horizon](https://docs.aws.amazon.com/context/latest/userguide/snowflake-horizon.html), [Databricks Unity Catalog](https://docs.aws.amazon.com/context/latest/userguide/databricks-unity-catalog.html)). 수집 역할에 `glue:SendMetadata`가 없으면 Glue가 메타데이터를 보내지 않고 오류도 알리지 않으므로([Glue 테이블과 S3 테이블](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)) 수집이 끝나면 그래프의 테이블 수를 Glue와 맞춰 봐야 합니다.

문서는 Bedrock 관리형 지식 베이스를 거쳐야만 들어옵니다([AWS Context와 관리형 지식 베이스 통합](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html)). SharePoint, Confluence, S3 같은 저장소를 지식 베이스에 붙이고 `BEDROCK_KNOWLEDGE_BASE` 연결로 매핑하면 AWS Context는 매핑한 온톨로지를 지침으로 삼아 문서에서 엔티티와 관계를 뽑는 추출(extraction)을 돌리고 문서의 접근 제어 목록(ACL)을 그 문서에서 만든 노드에 복사합니다([비정형 원천](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html), [온톨로지 기반 추출](https://docs.aws.amazon.com/context/latest/userguide/unstructured-ingestion.html)). 다만 이 지식 베이스의 SharePoint·OneDrive 커넥터가 주는 문서 단위 ACL 필터는 보안 경계가 아닙니다(not a security boundary). 애플리케이션이 넘긴 사용자 신원을 지식 베이스가 확인하지 못하니 이 필터를 유일한 접근 제어로 쓰지 말라는 뜻입니다([SharePoint ACL](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html)).

### 변경 세트와 큐레이션 정책: 무엇이 검토 없이 게시되나

수집, 추출, 가져오기, 백그라운드 분석, API 호출, 피드백은 모두 변경 세트(change set)를 만듭니다. 변경 세트는 노드와 엣지의 추가·수정·삭제를 묶은 단위로, 변경을 만든 활동(`generatedBy`)과 상태(`PUBLISHED`, `PENDING` 등)가 함께 기록됩니다. 큐레이션 정책(curation policy)은 변경 세트마다 바로 게시할지, 사람 검토로 돌릴지, 버릴지 정합니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html)).

새 Agent Context의 기본 정책이 검토로 돌리는 것은 추적 분석과 온톨로지 그라운딩에서 온 변경뿐입니다([검색 지시문](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html)). 정책은 Cedar 문법의 `forbid` 문입니다. 정책이 볼 수 있는 것은 변경을 만든 활동뿐이며 변경이 건드리는 노드 타입은 보지 못합니다. 그래서 지표 노드만 검토하고 싶어도 그 지표를 만든 활동 전체를 검토로 돌려야 합니다. 문서에 실린 예시는 직접 수정(`DIRECT_MODIFICATION`)을 검토로 돌리는 정책입니다. 같은 형식으로 API 참조의 `generatedBy` 값([GetChangeSet](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html))을 넣으면 문서 추출과 가져오기 작업을 검토로 돌리는 정책은 아래처럼 쓸 수 있습니다. 글쓴이가 문서 예시를 고쳐 썼으며 문서의 Cedar 예시가 이 하나뿐이라 다른 활동 이름도 같은 형식으로 동작하는지는 확인되지 않습니다.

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

| 만든 활동(`generatedBy`) | 무엇을 만드나 | 판단 주체 | 기본 정책 |
|---|---|---|---|
| 수집(`DATA_SOURCE_INGESTION`) | 원천 메타데이터의 데이터베이스·테이블·열·용어 노드 | 서비스 코드(결정적) | 바로 게시 |
| 추출(`DATA_SOURCE_EXTRACTION`) | 문서에서 뽑은 엔티티와 관계 | 서비스의 추출 | 바로 게시 |
| 가져오기(`StartTask`의 세 작업이 만드는 `IMPORT_..._TASK`) | 검증된 쿼리, 데이터 사전, 온톨로지에서 만든 변경 | 서비스 | 바로 게시 |
| 엔티티 해소(`ENTITY_RESOLUTION`) | 여러 원천에 나오는 같은 엔티티의 연결 | 백그라운드 작업 | 바로 게시 |
| 그라운딩(`ONTOLOGY_GROUNDING`) | 테이블→클래스, 열→속성 `MAPPED_TO` | 서비스가 제안하고 사람이 승인 | 검토 대기 |
| 추적 분석(`TRACE_ANALYSIS`) | 에이전트 대화에서 배운 스킬 같은 지식 | 서비스가 제안하고 사람이 승인 | 검토 대기 |
| 직접 수정(`DIRECT_MODIFICATION`) | `CreateChangeSet`으로 사람이나 에이전트가 넣은 변경 | 호출자 | 바로 게시 |

추출하거나 추론한 변경에는 원천 메타데이터 같은 직접 근거가 없으니 에이전트에게 닿기 전에 보라는 것이 문서의 권고입니다([출처 표시](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html)). 그런데 기본 정책은 추출과 가져오기를 검토 없이 게시하므로 두 활동의 구축 시점 경계는 작업의 맨 끝에 있습니다.

위와 같은 정책은 `CreateCurationPolicy`로 만들면 게시되지 않은 초안으로 시작하고 `CreateCurationPolicyVersion`으로 게시해야 적용됩니다. 자동 거절 기한(`autoRejectAfterSeconds`)을 주지 않으면 이 정책이 붙잡은 제안은 자동으로 거절되지 않습니다([CreateCurationPolicy](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html)). 게시해 ACTIVE가 된 정책은 Agent Context를 만들 때 `CreateAgentContext`의 `curationPolicyIds`로 붙이거나 나중에 `AssociateCurationPolicy`로 붙입니다([CreateAgentContext](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html)). 만들 때 지정하면 기본 정책을 대체하므로 그라운딩과 추적 분석을 검토하는 규칙도 새 정책 목록에 다시 넣어야 합니다.

### 가져오기: 원천에 없는 지식을 넣는 작업

원천에 없는 지식은 컨텍스트 사용자 지정(context customization) 작업으로 넣습니다. `StartTask`의 작업 유형은 `IMPORT_ONTOLOGY`, `IMPORT_VERIFIED_QUERIES`, `IMPORT_DATA_DICTIONARY` 셋입니다. 이 작업은 올린 내용을 한 번 읽어 변경 세트로 기록한 뒤 끝나며 반복 실행되지 않습니다. 데이터 사전과 쿼리 예시는 파일 1~10개(합계 10 MiB 이하)로 올리고 파일 내용은 보관하지 않습니다([컨텍스트 사용자 지정](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html)). 원본 파일은 Git 같은 곳에 따로 둬야 합니다.

검증된 쿼리는 분석가가 믿는 SQL과 그 SQL이 답하는 질문의 쌍입니다. 에이전트는 이것으로 테이블이 실무에서 어떻게 조인되고 걸러지는지를 배웁니다([쿼리 예시 올리기](https://docs.aws.amazon.com/context/latest/userguide/upload-query-examples.html)). 데이터 사전은 열과 테이블의 업무 의미, 허용 값, 관계를 적은 파일입니다([데이터 사전 올리기](https://docs.aws.amazon.com/context/latest/userguide/upload-data-dictionaries.html)). 요금 페이지에 따르면 컨텍스트의 구축·개선·활용 과정은 모두 파운데이션 모델 위에서 돕니다. 가져오기의 결과는 기본 정책에서 검토 없이 게시되므로 가져온 뒤에는 그래프에 무엇이 생겼는지 변경 세트로 확인해야 합니다.

지표는 속성을 채운 그래프 노드일 뿐이며 지표를 정의하는 API나 엔진이 지표 정의로 SQL을 컴파일하는 단계는 없습니다. 에이전트가 공식 문자열과 검증된 쿼리를 읽고 SQL을 씁니다. 공식 문서에는 지표 공식이나 검증된 쿼리를 쓰인 그대로 사용한다는 설명이 있습니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)). 이것은 에이전트가 정의를 읽고 SQL을 쓸 때 따르는 지시이며 실행되는 SQL은 매번 에이전트가 씁니다. 어느 검증된 쿼리를 쓸지, 쓸지 말지도 에이전트가 고릅니다.

온톨로지(미리 보기)는 OWL Turtle 파일로 올리고 RDFS, SKOS, SHACL, Dublin Core 용어를 함께 읽습니다([온톨로지 파일 형식](https://docs.aws.amazon.com/context/latest/userguide/ontology-formal-files.html)). 올린 온톨로지는 초안 없이 게시되고 게시본은 바뀌지 않으며([온톨로지 수명 주기](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html)) 게시할 때 서비스가 OWL을 속성 그래프 스키마로 바꿉니다. 문서에서 온톨로지를 유도하면(미리 보기) 서비스가 Agent Context 밖에서 계정 수준의 초안을 쓰고 사람이 검토·검증해 게시해야 Agent Context에서 쓸 수 있습니다. 클래스마다 `customerId`나 `id` 같은 식별 속성을 두어야 합니다. 없으면 AWS Context가 `id` 속성을 더하고 이 ID는 올린 뒤에 바꿀 수 없습니다([온톨로지 파일 준비](https://docs.aws.amazon.com/context/latest/userguide/ontology-prepare-file.html)). 온톨로지를 얻는 세 가지 길과 사용자 정의 온톨로지를 추출에 쓸 수 있는 곳(지식 베이스 연결뿐)은 [온톨로지 진입점](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html) 문서에 있습니다.

SHACL과 OWL 제한은 실행되지 않습니다. 질문이 어떤 용어를 직접 가리키면 그 용어에 걸린 셰이프, 제한, 상위 클래스의 규칙을 서비스가 평이한 문장으로 풀어 에이전트에게 주고 에이전트는 그것을 SQL 필터로 쓸 수 있습니다([검색에서 쓰는 사용자 정의 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html)). 이 규칙은 최선 노력(best effort) 수준의 안내로만 적용됩니다([업무 규칙](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html)). 결과 행을 규칙으로 검사하는 단계는 없으므로 파트 1의 SHACL처럼 닫힌 세계에서 위반을 잡는 장치로 쓸 수는 없습니다.

### 그라운딩 제안: 테이블마다 하나, 14일 뒤 자동 거절

AWS Context의 그라운딩(grounding)은 Glue 테이블과 열을 사용자가 올린 온톨로지의 클래스와 속성에 잇는 백그라운드 작업으로, COA의 그라운딩(공개 어휘 대응)과는 이름만 같습니다. 온톨로지를 Agent Context에 연결하면 그라운딩이 자동으로 실행되고 카탈로그가 바뀌면 다시 돕니다([그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html)).

문서에 따르면 그라운딩은 이렇게 동작합니다. 매핑한 Glue 데이터베이스의 테이블마다 이름, 설명, 열에 가장 맞는 클래스를 최대 하나, 열마다 맞는 속성을 하나 고른 뒤 테이블과 온톨로지 쌍마다 클래스 연결과 열 연결을 모두 담은 제안(proposal)을 최대 하나 만들어 `PENDING_REVIEW` 상태로 큐레이션 대기열에 넣습니다. 사람은 고쳐서 승인하거나 거절할 수 있습니다.

기본 정책에서는 14일 안에 검토하지 않은 제안이 자동으로 거절됩니다. 대기열이 차면 새 제안을 멈추고 24시간 동안 차 있으면 남은 테이블은 다음에 바뀔 때까지 검사하지 않습니다. 그라운딩은 엔티티 해소 설정이 켜져 있을 때만 돌고 데이터 유형을 바꾸거나 열의 값을 엔티티로 만들지는 않습니다([그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html), [그라운딩 제안](https://docs.aws.amazon.com/context/latest/userguide/how-suggestions-work.html)). 검토 화면에서 확인할 수 있는 신호는 변경을 만든 활동, 연결, 변경을 붙잡은 정책입니다([출처 표시](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html)). AWS Context에서 파트 1이 강조한 '사람이 승인한 R2RML 매핑'에 가장 가까운 것은 그라운딩이며 기본 정책에서 정형 원천의 변경 가운데 사람이 검토한 뒤에 반영되는 것도 그라운딩뿐입니다.

### 문서 경로: 추출된 엔티티와 질의 시점의 구절

문서를 읽는 신원(데이터 접근 역할이나 호출자)에게는 `bedrock:Retrieve`와 `bedrock:GetDocumentContent`를 줘야 합니다. 뒤의 권한이 없으면 그 지식 베이스의 엔티티가 결과에서 빠지는데도 요청은 성공합니다([접근 제어](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)). 추출한 엔티티는 사용자마다 문서 ACL로 걸러지고 기본 정책에서는 검토 없이 게시됩니다.

질의할 때 에이전트는 추출된 엔티티 말고도 지식 베이스의 구절을 직접 읽습니다([에이전트 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html)). 그래서 메모에만 있는 정비업체 연결처럼 그래프에 엣지가 없는 연결도 구절을 읽어 답할 수는 있습니다. 다만 어떤 구절을 읽을지는 에이전트의 검색이 정하므로 그 연결을 매번 찾는다는 보장은 없습니다.

### AgenticRetrieve: 에이전트가 도는 방식과 상한

AgenticRetrieve에서 정형 데이터가 필요한 질문을 받은 에이전트는 다음 순서로 움직입니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)).

1. 질문에 맞는 테이블, 열, 지표, 업무 규칙, 검증된 쿼리, 스킬을 검색합니다.
2. 그 정의를 읽습니다. 지표 공식이나 검증된 쿼리는 쓰인 그대로 씁니다.
3. 읽기 전용 SQL 하나를 작성해 원천에서 실행합니다. 실패하면 오류를 읽고 고쳐 단계 한도 안에서 다시 실행합니다.
4. 결과와 정의를 인용해 답을 씁니다.

| 상한 | 값 |
|---|---|
| 결과마다 에이전트가 읽는 양 | 50행, 20,000자 |
| 에이전트 단계(`maxIterations`) | 2~50, 기본 30 |
| 가져오는 엔티티 | 최대 1,000개 |
| 시간 | `AgenticRetrieve` 100초 예산, `AgenticRetrieveStream` 300초 뒤 연결 종료 |
| `ExecuteSql` | 문장 하나(최대 35,000자), 테이블 1~10개, 50,000행·5 MiB, 30초, 계정당 동시 2개 |

근거는 [검색 한도](https://docs.aws.amazon.com/context/latest/userguide/quotas-and-limits-for-retrieval.html)와 [정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)입니다. 정형 데이터 질의 방식 문서에 따르면 에이전트는 결과마다 50행·20,000자까지만 보고 집계는 SQL로 하도록 지시받습니다. 큰 테이블의 합계는 원천이 계산하지만 결과가 목록이라면 에이전트는 앞의 50행만 보고 답을 씁니다.

호출 측이 정하는 것은 Agent Context, 대화, `maxIterations`, `sessionId`, 추적 저장 여부(`analysisConfiguration.emitTrace`) 다섯 가지입니다. 모델, 검색 방식, 탐색 깊이, 시간 예산은 AWS Context가 정합니다. 이것들을 직접 제어하려면 직접 만든 에이전트에서 검색(`SearchAgentContext`)과 탐색(`TraverseAgentContext`)을 불러야 합니다([에이전트 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html)). AgenticRetrieve는 MCP 도구 `context___AgenticRetrieve`로만 부를 수 있고 SDK와 CLI에서는 같은 요청을 `AgenticRetrieveStream`으로 보냅니다. 에이전트에게 줄 지침은 검색 지시문(retrieval instructions, 1~2,048자)으로 쓰며 이것도 변경 세트라 기본 정책에서는 바로 게시됩니다.

요청의 뼈대는 이렇습니다. 필드 이름은 [AgenticRetrieve](https://docs.aws.amazon.com/context/latest/APIReference/API_AgenticRetrieve.html) API 참조와 [질문하기](https://docs.aws.amazon.com/context/latest/userguide/ask-a-question-with-agentic-retrieval.html) 문서를 따랐고 값은 글쓴이의 예시입니다.

```json
{
  "agentContextId": "ac-1234567890abcdef",
  "messages": [{ "role": "USER", "content": "지난 분기 지역별 지급 보험금 합계" }],
  "retrievalConfiguration": { "maxIterations": 30 },
  "sessionId": "claims-review-001"
}
```

응답은 답(`answer`, 생성됐을 때만), 인용(`citations`), 검색된 맥락(`retrievedContext`)으로 이뤄집니다. 인용은 답 문자열의 구간(`startIndex`, `endIndex`)과 그 구간을 뒷받침하는 맥락 항목의 ID를 이으며 맥락 항목은 노드, 엣지, 문서 가운데 하나입니다([답, 인용, 검색된 맥락 읽기](https://docs.aws.amazon.com/context/latest/userguide/read-the-answer-citations-and-retrieved-context.html)). 에이전트가 실행한 SQL은 결과의 `properties.sourceQuery`에 남습니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)). 속성 값은 API 참조의 [AnyValue](https://docs.aws.amazon.com/context/latest/APIReference/API_AnyValue.html) 형식이라 문자열은 `stringValue`로 감쌉니다. 맥락 항목의 `entityType`은 `NODE`, `EDGE`, `DOCUMENT` 가운데 하나입니다([RetrievedContext](https://docs.aws.amazon.com/context/latest/APIReference/API_RetrievedContext.html)). `sourceQuery`가 어느 맥락 항목에 실리는지는 문서에 없으므로 아래는 노드에 실린다고 가정한 예시이며 `…`는 문서가 값을 정하지 않은 자리입니다.

```json
{
  "answer": "…",
  "citations": [
    { "startIndex": 0, "endIndex": 42, "references": [{ "nodeId": "…" }] }
  ],
  "retrievedContext": [
    {
      "nodeId": "…",
      "entityType": "NODE",
      "summary": "…",
      "properties": { "sourceQuery": { "stringValue": "SELECT …" } }
    }
  ]
}
```

원천이 Glue이면 `sourceQuery`의 SQL을 `ExecuteSql`로 다시 실행해 타입이 있는 행을 받고 호출 측 코드가 그 행과 답의 숫자를 비교할 수 있습니다. 다만 조건이 있습니다. `ExecuteSql`은 Glue Data Catalog 연결만 읽습니다. Redshift, RDS, Snowflake, Databricks 원천의 `sourceQuery`는 이 API로 다시 실행할 수 없습니다. SQL은 SELECT나 WITH 문 하나여야 하고 테이블은 큰따옴표로 감싼 Glue 테이블 ARN으로 부르며 식별자도 모두 따옴표로 감싸야 합니다. 서비스는 SQL에서 테이블을 찾지 않으므로 읽는 테이블 목록은 호출 측이 만듭니다([ExecuteSql로 테이블 질의](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html)). `sourceQuery`가 이 규칙대로 쓰였는지는 문서에 없으므로(2026-12-15 기준) 규칙에 맞게 옮겨 써야 할 수도 있습니다.

아래 요청의 `connectionId`는 그 테이블이 든 Glue Data Catalog 연결의 ID이고 `tables`에는 SQL에 나온 테이블의 Glue ARN을 넣습니다. 이 목록의 필드 이름은 사용 설명서(`tableArnList`)와 API 참조(`query.sql.tables[].glueTableArn`)가 서로 다릅니다(2026-12-15 기준). 아래는 API 참조를 따랐습니다([ExecuteSql](https://docs.aws.amazon.com/context/latest/APIReference/API_ExecuteSql.html), [SqlQuery](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html), [SqlTableReference](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlTableReference.html)).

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

응답의 `columnMetadata`는 열마다 이름, 타입, null 허용 여부를 줍니다. `rows`의 값은 타입별 필드 하나에 담기며 DECIMAL과 DATE는 `stringValue` 문자열로 옵니다([ExecuteSql로 테이블 질의](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html)의 응답 읽기).

"지난 분기 지역별 지급 보험금 합계"를 문서의 순서로 따라가면 이렇습니다. 에이전트가 테이블, 열, 지표, 검증된 쿼리를 검색합니다. 지급 보험금 합계의 검증된 쿼리가 걸리더라도 그것을 쓸지와 "지난 분기"의 날짜 범위는 에이전트가 정의를 읽고 정합니다. 에이전트가 쓴 읽기 전용 SQL은 원천에서 돌고 지역이 50개 이하면 에이전트는 집계 결과를 모두 봅니다. 답은 쿼리 결과와 에이전트가 사용한 정의를 인용하므로 검증된 쿼리를 썼는지는 인용으로 확인합니다. 원천이 Glue이고 `sourceQuery`를 ExecuteSql 형식으로 옮길 수 있으면 마지막으로 호출 측이 그 SQL을 다시 실행해 지역별 합계를 답의 숫자와 맞춰 봅니다. 질의 시점 경계는 답 문장을 쓰는 단계에 있고 그 앞의 질문 해석, 정의 선택, SQL 작성도 모두 에이전트가 합니다.

### MCP 도구와 쓰기 권한

MCP 엔드포인트는 AWS가 운영하는 `https://context-mcp.<region>.api.aws/mcp`이고 SigV4로 서명합니다. `tools/list`는 이름순으로 페이지를 나눠 돌려주고 첫 페이지의 네 개는 `AcceptCurationProposal`, `AgenticRetrieve`, `AgenticRetrieveStream`, `CreateChangeSet`입니다([MCP 서버](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html)). 커서를 따라가지 않는 클라이언트는 AgenticRetrieve 말고는 검색·탐색·SQL 도구를 받지 못하고 쓰기 도구 두 개는 첫 페이지에서 바로 받습니다. `CreateChangeSet`으로 넣은 변경은 기본 정책에서 바로 게시되므로 에이전트가 쓴 문장 하나가 모든 에이전트가 읽는 지식이 될 수 있습니다.

쓰기는 IAM으로 막습니다. 엔드포인트 사용 권한(`context-mcp:InvokeMcp`)을 확인한 뒤 서버가 도구마다 그 도구의 `context:` 작업을 다시 검사하므로 에이전트 역할에는 문서 예시처럼 검색 작업 다섯 개만 주고 변경 세트와 제안 승인은 큐레이터 역할에 둡니다([MCP 인증과 신원](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)).

### 신원: 사용자별 결과에는 trusted identity propagation이 필요

호출은 서명한 신원으로 실행되며 도구 인자로 다른 사용자를 넘길 수 없습니다. 사용자별 결과가 필요하면 IAM Identity Center 세션처럼 사용자 신원을 실어 원천의 권한 검사까지 보내는 trusted identity propagation 세션으로 서명해야 합니다([MCP 인증과 신원](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)).

연결이 원천을 읽는 방식은 두 가지이며 연결을 만들 때 정하면 바꿀 수 없습니다([Glue 테이블과 S3 테이블](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)).

- 호출자 자격 증명(기본): 데이터 접근 역할이 없으면 AWS Context가 호출자의 자격 증명으로 원천을 읽습니다. 사용자는 자기 IAM과 Lake Formation 권한 안의 데이터만 받습니다.
- 데이터 접근 역할: 연결에 역할을 지정하면 모든 호출자에게 그 역할로 읽습니다. 애플리케이션 역할처럼 사용자 신원이 없는 호출자에도 같은 데이터가 반환되므로 데이터 접근 역할의 권한 범위는 좁혀 둬야 합니다([접근 제어](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)).

어느 방식이든 세션에 사용자 신원이 있으면 원천을 읽을 때 그 신원도 함께 전달됩니다. 신원을 원천에 넘기지 못하면 에이전트 검색은 그 원천을 건너뛰고 답변에 그 사실을 밝히며 `ExecuteSql`은 실패합니다. IAM Identity Center가 이전 방식(legacy) trusted identity propagation을 쓰면 데이터 접근 역할의 신뢰 정책에 `sts:SetContext`가 있어야 하고 데이터 접근 역할이 없는 연결은 Glue 테이블을 읽지 못합니다. AgenticRetrieve 호출의 에이전트 추적도 사용자 신원이 있을 때만 남습니다([추적 분석 동작](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html)).

### 요금과 미리 보기 범위

에이전트 작업(검색, 탐색, 피드백 등)은 작업량을 세는 과금 단위인 agent unit으로 세고 1 unit에 0.04달러입니다. Glue 같은 AWS 정형 원천은 그래프 생성과 저장이 무료이며 그 밖의 원천은 메모리 저장에 GB-월당 5달러가 듭니다([요금](https://aws.amazon.com/data/context/pricing/)).

피드백 학습(미리 보기)은 세션 5개 이상이 모인 묶음을 분석해 배운 내용을 검토 대기 제안으로 냅니다([추적 분석 동작](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html)). 온톨로지, 큐레이션 정책, 연결 매핑을 내보내거나 가져오는 작업도 없습니다([승격과 내보내기](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html)). 리전은 버지니아 북부, 오리건, 아일랜드 세 곳입니다([리전](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html)).

### 문서에 공개되지 않은 것

- 가져오기 작업이 파일에서 어떤 노드와 엣지(예: Metric, Concept, `joinsTo`)를 어떻게 만드는지
- 온톨로지를 게시할 때 OWL을 속성 그래프 스키마로 바꾸는 방법
- 그라운딩이 테이블과 열에 맞는 클래스와 속성을 찾는 방법과 연결마다의 신뢰도
- 에이전트의 모델과 검색 방식(AWS Context가 정하고 공개하지 않음)
- 문서 추출의 소요 시간과 문서당 비용, 작업당 agent unit 수와 가져오기·그라운딩의 단가

### 파트 1의 기준으로 본 AWS Context

검증된 지식으로 쓸 수 있는 것은 카탈로그를 결정적으로 옮긴 구조, 사람이 올린 검증된 쿼리, 사람이 승인한 그라운딩 연결 셋입니다. 가져오기 작업이 더한 노드와 엣지, 엔티티 해소의 병합, 문서에서 추출한 엔티티는 기본 정책에서 검토 없이 들어오므로 검증되지 않은 추출입니다. 규칙은 에이전트에게 주는 안내문이고 지표를 엔진이 컴파일하는 단계는 없습니다. 그래서 파트 1에서 숫자를 엔진이 계산하게 한 경로에 가장 가깝게 쓰려면 숫자 질문을 검증된 쿼리로 올리고 Glue 원천이라면 앞의 흐름처럼 `sourceQuery`를 다시 실행해 답의 숫자와 대조해야 합니다. 목록은 앞에서 본 50행 읽기 한도에 걸리고 문서 구절을 찾을지는 검색에 달려 있으므로 누락 여부는 따로 검증해야 합니다.

## 7. 고르는 기준과 도입 순서

구성요소는 질문 유형마다 필요한 보장에 맞춰 고른 뒤, 질문한 사람의 신원이 엔진까지 가는지와 데이터·모델 호출이 어느 리전에 머무는지로 후보를 좁힙니다.

### 질문 유형별로 필요한 보장과 맞는 구성

파트 1의 네 질문 유형에는 각각 다른 보장이 필요합니다. 집계는 같은 정의로 다시 계산해도 같은 숫자가, 관계는 빠짐없는 목록이, 규칙 판정은 조건을 결정적으로 적용한 결과가, 전체 요약은 범위를 먼저 좁힌 집합을 대상으로 한 요약이 필요합니다. 아래 표에 앞에서 본 구성요소의 설계가 이 보장을 어디까지 주는지 정리했습니다(2026년 12월 15일 기준 문서와 고정한 커밋의 코드).

| 유형(보험 예제) | 필요한 보장 | 맞는 구성 | 설계상 남는 빈틈 |
|---|---|---|---|
| 집계(지역별 지급 보험금) | 사람이 정한 지표를 엔진이 계산 | COA의 거버넌스 지표, Redshift 위의 dbt MetricFlow. 가까운 구성으로 AWS Context의 검증된 쿼리(실행 SQL은 에이전트가 씀) | COA는 빠른 경로에 들거나 차원과 `tierOverride`로 지표를 고정할 때만 LLM 없이 실행. AWS Context는 앞에서 본 대로 검증된 쿼리를 쓸지와 실행 SQL을 에이전트가 정함. Bedrock KB 정형 검색은 질문마다 SQL을 새로 작성 |
| 관계(같은 정비업체·손해사정인의 청구) | 키로 이은 행을 빠짐없이 | 사람이 외래 키를 승인한 매핑(COA의 R2RML과 Ontop), 또는 고정한 SQL | COA에서는 같은 원천 안의 LLM 추론 외래 키가 테이블 승인 시 함께 통과하므로 따로 거절해야 함. AWS Context에서 가져오기 작업이 더하는 조인은 검토 없이 게시. 메모에만 있는 연결을 검토된 엣지로 만드는 구성은 없음 |
| 규칙 판정(약관상 보상 여부) | 데이터로 정해지는 조건은 결정적 검사 | SQL, 또는 결과 행에 적용하는 SHACL(COA의 Rules 저장소에서 게시한 규칙) | AWS Context에서 SHACL은 에이전트에게 주는 안내문일 뿐. 약관 해석이 필요한 사유는 사람이 판단 |
| 전체 요약(반복되는 사기 수법) | 대상 집합을 엔진이 먼저 좁힌 뒤 요약 | SQL 필터 뒤에 승인된 목록으로 LLM이 라벨을 달고, 사람이 감사한 뒤 SQL로 집계 | 답을 쓰는 LLM이 읽는 양의 상한(AWS Context 결과마다 50행, COA 합성 단계 기본 20행). 순위로 고른 문서 맥락과 SQL로 거른 대상 청구의 범위 차이 |

네 유형 가운데 제품 하나로 해결되는 것은 집계뿐이며 그마저도 지표를 고정했을 때입니다. 관계와 전체 요약에는 문서 쪽의 연결과 라벨을 뽑아 검토하는 파이프라인이 따로 필요합니다.

### 신원, 리전, 비용 단위

| 구성요소 | 최종 사용자 신원 | 리전(서울) | 비용 단위 |
|---|---|---|---|
| Neptune Database | IAM 단위가 클러스터 | 있음 | 인스턴스 시간(db.r8g.large 약 200달러/월, us-east-1) |
| Neptune Analytics | IAM 단위가 그래프 | 있음 | m-NCU 시간(최소 16), Graph Sessions는 s-NCU 초 단위 |
| Bedrock KB GraphRAG | KB 서비스 역할 | 없음(7개 리전) | Neptune Analytics 그래프와 모델 호출 |
| Bedrock KB 정형 검색 | KB마다 인증 수단 하나(IAM 서비스 역할, Redshift 사용자, Secrets Manager 비밀) | 있음. 교차 리전 추론 자동 적용 | SQL 생성 요청 건당([Bedrock 요금](https://aws.amazon.com/bedrock/pricing/)) |
| graphrag-toolkit | 앱의 역할(테넌트 라벨은 접근 경계가 아님) | 쓰는 저장소와 모델의 리전 | 모델 토큰과 저장소 |
| COA | 사용자의 Cognito ID 토큰을 Context Manager까지 전달(Athena는 공유 런타임 역할) | 직접 배포(쓰는 서비스와 모델의 리전) | 배포한 리소스의 시간 요금(질문이 없어도 듦)과 모델 토큰 |
| AWS Context | trusted identity propagation 세션. 없으면 호출자 자격 증명(기본)이나 연결의 데이터 접근 역할 | 없음(3개 리전) | agent unit당 0.04달러, Glue 그래프는 무료 |

표의 근거는 앞 장들에 인용한 문서와 코드입니다. Neptune 두 엔진의 서울 제공은 AWS의 리전별 API 목록(`CreateDBCluster`, `CreateGraph`)을 따랐습니다(2026-12-15 기준).

### 질문한 사람의 신원이 엔진까지 가는 구성

파트 1에서는 권한을 질의를 실행하는 엔진에서 질문한 사람의 신원으로 강제해야 한다고 했습니다. 아래 그림은 지급 테이블 권한이 없는 영업 사용자를 예로 들어 이 글의 구성요소를 그 기준으로 정리한 도식입니다.

<a href="/assets/images/identity-path.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 질문한 사람의 신원이 어디까지 전달되느냐에 따라 결과가 달라집니다(문서와 코드로 본 설계의 도식). COA는 사용자의 ID 토큰으로 시맨틱 레이어(SQL 방화벽과 Cedar)에서 판정한 뒤 Athena를 공유 런타임 역할로 실행하므로, 이 검사는 레이어를 거치는 질의만 막습니다. AWS Context를 TIP 세션으로 부르면 엔진이 사용자 권한을 적용하므로 원시 SQL도 막힙니다. 파란 상자는 COA 코드, 점선 상자는 AWS 문서에서 확인한 내용입니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/identity-path.png" alt="지급 테이블 권한이 없는 영업 사용자의 같은 질문을 두 경로로 비교한 도식. 왼쪽 공유 서비스 역할 경로에서는 엔진이 누가 물었는지 모른 채 행을 돌려준다. Bedrock KB 정형 검색과, 사용자 신원 없이 앱 역할로 호출한 AWS Context가 여기에 해당한다. 오른쪽 사용자 신원 전달 경로는 두 갈래다. COA 갈래에서는 MCP 서버가 Cognito ID 토큰을 확인해 Context Manager로 넘기고, SQL 방화벽과 Cedar가 사용자 권한으로 질의를 막는다. 통과한 SQL은 Athena가 공유 런타임 역할로 실행하므로, 레이어를 우회한 SQL은 검사받지 않는다. AWS Context 갈래에서는 IAM Identity Center의 trusted identity propagation 세션으로 서명하면 Lake Formation이나 웨어하우스가 사용자 권한을 적용해, 원시 SQL도 같은 검사에서 막힌다." />
</a>

COA와 AWS Context는 오른쪽 구성에 일부만 맞으며 맞는 방식도 서로 다릅니다. COA는 사용자의 Cognito ID 토큰을 Context Manager까지 넘기고 SQL 방화벽과 Cedar 정책으로 판정하지만, Athena는 공유 런타임 역할로 실행되므로([sql_firewall.py:1398-1403](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403)) 엔진 쪽에서 사용자별로 다시 거르지는 않습니다. AWS Context는 trusted identity propagation 세션으로 서명해야 신원이 원천의 Lake Formation 검사까지 갑니다. 나머지 구성요소에서는 신원이 엔진까지 가지 않으며 graphrag-toolkit의 테넌트 라벨도 접근 제어가 아닙니다([tenant_id.py:74-88](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88)).

쓰기 차단은 IAM과 서버 설정에 둡니다. AWS Context는 에이전트 역할에 검색 작업 다섯 개만 주고 COA는 지표 쓰기 도구를 환경 변수로 켤 때만 등록합니다. BYOKG-RAG의 키워드 차단은 [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L99-L101)가 말하듯 다층 방어(defence in depth) 장치입니다. Neptune의 질의 API에는 읽기 전용 플래그가 없으므로 `ReadDataViaQuery`와 `GetGraphSummary`(Neptune Analytics는 `GetGraph`)만 주고 `WriteDataViaQuery`·`DeleteDataViaQuery`는 뺍니다([IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html), [Neptune Analytics 서비스 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html)).

### 데이터 위치와 서울 리전

COA와 문서 그래프 구성요소는 문서를 청크, 사실, 임베딩으로 복사합니다. 직접 배포하는 구성요소는 설정 파일의 모델 ID 접두사(`us.`, `global.` 같은 추론 프로파일)부터 확인해야 추론이 처리되는 리전을 알 수 있습니다.

2026년 12월 15일 기준으로 서울에서 쓸 수 있는 것은 Neptune Database와 Neptune Analytics, Glue Data Catalog 비즈니스 컨텍스트([리전](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html)), Bedrock KB 정형 검색(추론이 국외 리전에서 처리될 수 있음)입니다. Quick은 서울에서 돌지만 에이전트 기능은 꺼져 있고 Generative BI만 제공됩니다([Quick 리전](https://docs.aws.amazon.com/quick/latest/userguide/regions.html)). Bedrock KB GraphRAG와 AWS Context는 서울에 없으므로 서울 리전 안에서 완결해야 한다면 Glue 용어집으로 용어를 관리하고 지표 계층과 문서 그래프는 서울에 있는 서비스와 모델로 직접 구성해야 합니다.

### COA와 AWS Context: 같은 판단을 다른 자리에서

| 판단 | COA | AWS Context |
|---|---|---|
| 테이블과 개념의 연결 | 승인된 카탈로그로 코드가 R2RML 매핑 생성 | 그라운딩 제안을 사람이 테이블마다 승인(14일 기한) |
| 조인 | LLM 초안을 담당자가 테이블과 함께 승인 | 가져오기 작업이 더하는 조인은 검토 없이 게시 |
| 지표 | 빠른 경로에 들거나 지표를 고정하면 저장한 SQL을 LLM 없이 실행 | 검증된 쿼리를 쓸지와 실행 SQL을 에이전트가 정함 |
| 운영 | CDK 스택 17개 직접 배포, 유휴 비용 한 달 약 1,600달러(us-east-1, 2026년 10월 정가) | 관리형, agent unit 과금, 3개 리전, 온톨로지와 피드백은 미리 보기 |

글쓴이의 판단으로 선택 기준을 정리하면 이렇습니다.

- AWS Context부터: 데이터를 버지니아 북부, 오리건, 아일랜드 중 한 곳에 둘 수 있고, Glue 카탈로그와 용어집이 이미 정리돼 있으며, 인프라를 맡을 사람이 없을 때입니다. 숫자 질문은 검증된 쿼리로 올립니다. Glue 원천이고 `sourceQuery`를 ExecuteSql 형식으로 옮길 수 있으면 그 SQL을 다시 실행해 대조하는 코드를 호출 측에 붙입니다. 가져오기와 추출을 검토할 사람이 있으면 큐레이션 정책을 게시해 처음부터 붙입니다(만들 때 `curationPolicyIds`로 지정하면 기본 정책을 대체합니다).
- COA부터: 지표를 LLM 없이 엔진이 실행해야 하거나, 규칙을 런타임에 결과 행마다 검사해야 하거나, 매핑을 R2RML과 SPARQL처럼 표준 파일로 가져가야 할 때입니다. CDK 스택을 올리고 운영할 사람과 유휴 비용을 감당해야 합니다.
- 서울 리전 안에서 처리해야 한다면 AWS Context는 후보가 아닙니다.

두 제품 사이를 오가거나 전환하기는 어렵습니다. AWS Context는 OWL Turtle 파일을 받으므로 COA의 `ontology.ttl`을 올릴 수는 있지만 R2RML 매핑을 받을 API는 없습니다. COA가 Ossie로 내보낸 지표를 AWS Context에 올리는 경로는 기능 페이지에만 있고 사용 설명서에는 없으며, 셰이프는 안내문으로만 쓰이고 AWS Context에서 COA로 내보내는 작업도 없습니다.

### 보험 예제의 도입 순서

제품부터 고르기보다 숫자 질문 하나를 엔진이 실행하는 고정 질의로 만들고 답 속 숫자를 결과 행과 대조하는 코드를 붙이는 일이 먼저입니다.

1. 지급 보험금 합계를 지표 하나로 고정합니다. COA라면 사람들이 실제로 묻는 표현을 동의어로 넉넉히 넣습니다(맞지 않는 표현은 LLM이 기간 열을 다시 고릅니다). 지역별 묶음은 지표 SQL에 넣고 분기는 지표 SQL에 `:start_date`, `:end_date` 같은 자리표시자를 선언해 `options.dimensions`로 넘깁니다. 선언하지 않은 차원을 넘기면 Tier 1이 실행하지 않고 Tier 2로 넘어갑니다. 문서를 색인한 네임스페이스에서는 `tierOverride`로 지표 경로도 지정해 둡니다. AWS Context라면 질문마다 검증된 쿼리를 올리고 가져온 뒤에는 작업이 만든 변경 세트를 직접 확인합니다.
2. 관계 질문은 테이블 경로를 먼저 엽니다. 사람이 외래 키를 승인한 매핑 위에서 정해 둔 질의를 돌리거나 고정한 SQL을 쓰면 테이블에 기록된 관계는 빠짐없이 나옵니다(COA라면 1,000행 상한과 `truncated`도 확인합니다). 메모에만 있는 연결은 파트 1에서 설명한 추출 절차대로 메모마다 뽑아 출처와 함께 연결 테이블에 넣고 검토한 뒤 같은 질의로 조회합니다.
3. 규칙 판정에서 보험기간처럼 데이터로 정해지는 조건은 SQL이나 결과 행에 적용하는 SHACL로 판정합니다(COA에서는 Rules 저장소에서 게시해야 적용됩니다). 경주나 고의처럼 문서를 읽어야 하는 사유는 검색한 근거와 함께 사람이 판단합니다.
4. 전체 요약에 필요한 문서 경로는 마지막에 붙입니다. SQL로 대상 청구를 거른 뒤 승인된 수법 목록으로 LLM이 메모마다 라벨을 달고 사람이 감사한 뒤 SQL로 셉니다.

### 2027년 상반기에 다시 확인할 것

- AWS Context: 아시아 태평양 리전, 온톨로지와 피드백 학습의 GA, 가져오기 작업이 만드는 노드의 문서화, 문서 추출의 단가, 내보내기
- COA: 제안의 SHACL이 런타임까지 가는지, 외래 키마다 승인을 기다리게 하는 검토 단계가 생기는지
- Bedrock: KB GraphRAG의 서울 제공과 구축 설정, 정형 검색의 서울 교차 리전 추론 범위

## 8. 결론: 숫자 질문부터 고정 질의로

2026년 12월 기준으로 AWS의 그래프·시맨틱 구성요소 가운데 숫자의 재현성을 보장하는 것은 사람이 고정한 질의를 엔진이 실행하는 경로뿐입니다. Redshift 위의 dbt MetricFlow나 차원과 `tierOverride`를 붙여 실행하는 COA의 거버넌스 지표가 여기 해당합니다. 그 결과라도 LLM이 자연어 문장으로 옮기면 숫자가 바뀔 수 있으므로, 호출 측 코드가 답 속 숫자를 결과 행이나 `ExecuteSql` 재실행 결과와 대조해야 합니다.

문서와 고정한 커밋의 코드만으로 확인되지 않는 영역도 남습니다. AWS Context의 가져오기·그라운딩 내부 구현과 문서 추출 단가, Bedrock KB 정형 검색의 SQL 생성 모델과 서울 교차 리전 추론 해제 방법은 문서에 나와 있지 않습니다. COA의 온톨로지 생성과 라우터 로직은 코드로 끝까지 따라갈 수 있지만, 유휴 인프라 비용(us-east-1 기준 월 약 1,600달러)과 CDK 스택 17개 운영을 팀이 직접 감당해야 합니다.

실무에서 선택을 정리하면 세 갈래로 좁혀집니다. 숫자가 정확해야 하는 보고·집계가 핵심이고 인프라 부담을 줄이려면 Redshift의 dbt MetricFlow나 고정 SQL API부터 세웁니다. 표준 파일(OWL, R2RML, SHACL)과 런타임 행 검증, 지표의 무-LLM 실행이 필요하고 운영 인력이 있다면 COA를 검토합니다. 반면 북미·유럽 리전에 데이터를 둘 수 있고 Glue 카탈로그와 용어집을 중심으로 에이전트용 관리형 컨텍스트를 빠르게 붙이려면 AWS Context로 시작하되, 핵심 지표는 검증된 쿼리로 올리고 가져오기·문서 추출을 검토로 돌리는 큐레이션 정책을 처음부터 붙입니다. 어느 쪽을 고르든 문서 그래프는 메모에만 있는 연결을 따로 뽑아 사람이 검토할 준비가 됐을 때 붙여도 늦지 않습니다.

## 참고문헌

### 1. 네 계층과 두 경계로 본 AWS 구성요소

- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier1/metric_resolver.py (commit 9318d98, line 362)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362) — GitHub
- [GitHub, awslabs/graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit) — GitHub
- [What is AWS Quick? - AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/what-is.html) — AWS 문서
- [GitHub, aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator) — GitHub
- [Amazon Neptune Analytics - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html) — AWS 문서
- [Define metrics once and keep them correct with the dbt Semantic Layer on Amazon Redshift - AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/) — AWS 블로그
- [aws/context-ontology-accelerator external-docs/content/metrics.md (commit 9318d98, lines 432–435)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/metrics.md#L432-L435) — GitHub
- [Shared business knowledge for agents at scale - AWS Context features - AWS](https://aws.amazon.com/data/context/features/) — AWS
- [Build a semantic layer for agentic AI on AWS with Strategy Mosaic and Amazon Bedrock AgentCore - Artificial Intelligence](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/) — AWS 블로그
- [AWS Context is now generally available](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available) — AWS

### 2. Neptune: 권한 단위와 벡터 인덱스로 고르는 저장소

- [Managed Graph Database – Amazon Neptune FAQs – AWS](https://aws.amazon.com/neptune/faqs/) — AWS
- [Querying Neptune Analytics - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html) — AWS 문서
- [Using RDF data - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html) — AWS 문서
- [Vector indexing in Neptune Analytics - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [IAM resource types for accessing data in Amazon Neptune - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html) — AWS 문서
- [Actions, resources, and condition keys for Amazon Neptune Analytics - Service Authorization Reference](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html) — AWS 문서
- [Amazon Neptune now supports tag-based access control for IAM](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac) — AWS
- [Amazon Neptune Pricing](https://aws.amazon.com/neptune/pricing/) — AWS
- [aws/context-ontology-accelerator external-docs/content/architecture.md (commit 9318d98, line 112)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112) — GitHub
- [Creating custom IAM policy statements to access data in Amazon Neptune - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html) — AWS 문서
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/studio/query_safety.py (commit 9318d98, lines 4–16)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16) — GitHub
- [How Neptune Graph Sessions work - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서
- [Use semantic reasoning to infer new facts from your RDF graph by integrating RDFox with Amazon Neptune - AWS Database Blog](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/) — AWS 블로그
- [aws/context-ontology-accelerator external-docs/content/deploying.md (commit 9318d98, line 791)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L791) — GitHub
- [Choosing a graph type: provisioned graphs and Neptune Graph Sessions - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html) — AWS 문서
- [aws/context-ontology-accelerator infra/lib/stacks/foundation/storage-stack.ts (commit 9318d98, line 106)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L106) — GitHub
- [Engine releases for Amazon Neptune - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html) — AWS 문서

### 3. Bedrock Knowledge Bases: 설정으로 옮길 수 없는 LLM의 자리

- [Build a knowledge base with Amazon Neptune Analytics graphs - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서
- [Create an Amazon Bedrock knowledge base with Amazon Neptune Analytics graphs - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html) — AWS 문서
- [Announcing general availability of Amazon Bedrock Knowledge Bases GraphRAG with Amazon Neptune Analytics - Artificial Intelligence](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/) — AWS 블로그
- [Create a knowledge base by connecting to a structured data store - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html) — AWS 문서
- [Sync your structured data store with your Amazon Bedrock knowledge base - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html) — AWS 문서
- [QueryGenerationContext - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html) — AWS 문서
- [CuratedQuery - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html) — AWS 문서
- [Set up your query engine and permissions for creating a knowledge base with structured data store - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html) — AWS 문서
- [Supported models and Regions for Amazon Bedrock knowledge bases - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html) — AWS 문서
- [Cross-region inference for knowledge bases with structured data store - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html) — AWS 문서

### 4. graphrag-toolkit: 정확 일치로 합치고 순위로 돌려주는 문서 그래프 라이브러리

- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/lexical/strategies.py (commit 9318d98, line 445)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/lexical/strategies.py#L445) — GitHub
- [awslabs/graphrag-toolkit docs-site/src/content/docs/lexical-graph/graph-model.mdx (commit 6e71a3e, line 39)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py (commit 6e71a3e, lines 380–528)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py (commit 6e71a3e, line 268)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L268) — GitHub
- [awslabs/graphrag-toolkit docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx (commit 6e71a3e, line 54)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/config.py (commit 6e71a3e, lines 36–41)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41) — GitHub
- [aws/context-ontology-accelerator libs/ts-shared/src/constants.ts (commit 9318d98, lines 168–180)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L180) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/documents/kg_build/graph_build.py (commit 9318d98, lines 1515–1526)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L1515-L1526) — GitHub
- [aws/context-ontology-accelerator libs/common/src/coa_common/constants.py (commit 9318d98, lines 395–402)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L395-L402) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py (commit 6e71a3e, lines 110–113)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py (commit 6e71a3e, lines 8–20)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py (commit 6e71a3e, lines 221–242)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py (commit 6e71a3e, lines 24–37)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/prompts.py (commit 6e71a3e, line 77)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/prompts.py#L77) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py (commit 6e71a3e, lines 252–290)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L252-L290) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/keyword_vss_provider.py (commit 6e71a3e, lines 62–75)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/keyword_vss_provider.py#L62-L75) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py (commit 6e71a3e, line 89)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L89) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_vss_provider.py (commit 6e71a3e, lines 107–131)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_vss_provider.py#L107-L131) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py (commit 6e71a3e, line 49)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py (commit 6e71a3e, lines 45–46)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L45-L46) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py (commit 6e71a3e, line 174)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L174) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py (commit 6e71a3e, lines 26–39)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py (commit 6e71a3e, lines 25–60)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py (commit 6e71a3e, lines 105–112)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L105-L112) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py (commit 6e71a3e, lines 69–74)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L69-L74) — GitHub
- [awslabs/graphrag-toolkit docs-site/src/content/docs/lexical-graph/versioned-updates.mdx (commit 6e71a3e, lines 32–56)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L32-L56) — GitHub
- [awslabs/graphrag-toolkit docs-site/src/content/docs/lexical-graph/versioned-updates.mdx (commit 6e71a3e, line 144)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L144) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py (commit a241fb7, lines 180–347)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347) — GitHub
- [[2507.04127] BYOKG-RAG: Multi-Strategy Graph Retrieval for Knowledge Graph Question Answering](https://arxiv.org/abs/2507.04127) — arxiv.org
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py (commit a241fb7, lines 376–408)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/README.md (commit a241fb7, lines 95–101)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101) — GitHub

### 5. COA: 테이블에서 답까지 데이터가 지나는 길

- [aws/context-ontology-accelerator external-docs/content/deploying.md (commit 9318d98, line 516)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516) — GitHub
- [aws/context-ontology-accelerator libs/ts-shared/src/constants.ts (commit 9318d98, lines 168–236)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L236) — GitHub
- [aws/context-ontology-accelerator external-docs/content/namespaces.md (commit 9318d98, lines 36–40)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/namespaces.md#L36-L40) — GitHub
- [aws/context-ontology-accelerator external-docs/content/sources.md (commit 9318d98, line 530)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L530) — GitHub
- [aws/context-ontology-accelerator external-docs/content/sources.md (commit 9318d98, line 1501)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1501) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/connectors/dialects.py (commit 9318d98, lines 82–83)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/dialects.py#L82-L83) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/connectors/athena_sampler.py (commit 9318d98, lines 208–228)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L208-L228) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/connectors/athena_sampler.py (commit 9318d98, lines 244–252)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/prompts.py (commit 9318d98, lines 12–55)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L12-L55) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py (commit 9318d98, lines 19–43)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L19-L43) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py (commit 9318d98, line 32)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/prompts.py (commit 9318d98, line 27)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L27) — GitHub
- [aws/context-ontology-accelerator external-docs/content/sources.md (commit 9318d98, line 969)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L969) — GitHub
- [aws/context-ontology-accelerator external-docs/content/sources.md (commit 9318d98, lines 1050–1056)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1050-L1056) — GitHub
- [aws/context-ontology-accelerator external-docs/content/sources.md (commit 9318d98, lines 1014–1020)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1014-L1020) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py (commit 9318d98, lines 239–246)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py (commit 9318d98, lines 1131–1153)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153) — GitHub
- [aws/context-ontology-accelerator external-docs/content/sources.md (commit 9318d98, lines 987–992)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L987-L992) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py (commit 9318d98, lines 478–811)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L811) — GitHub
- [aws/context-ontology-accelerator libs/common/src/coa_common/constants.py (commit 9318d98, lines 768–778)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L768-L778) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/validation/shapes/config.py (commit 9318d98, line 149)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py (commit 9318d98, lines 4–16)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L4-L16) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py (commit 9318d98, lines 441–485)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L441-L485) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py (commit 9318d98, lines 100–106)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py (commit 9318d98, lines 506–534)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L506-L534) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py (commit 9318d98, lines 255–295)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L255-L295) — GitHub
- [aws/context-ontology-accelerator external-docs/content/ontologies.md (commit 9318d98, lines 170–184)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L170-L184) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py (commit 9318d98, line 167)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/versions/publish.py (commit 9318d98, lines 638–687)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/publish.py#L638-L687) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/versions/deploy.py (commit 9318d98, line 657)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/versions/storage.py (commit 9318d98, line 24)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24) — GitHub
- [aws/context-ontology-accelerator packages/vkg/Dockerfile (commit 9318d98, lines 1–9)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/Dockerfile#L1-L9) — GitHub
- [aws/context-ontology-accelerator packages/vkg/entrypoint.sh (commit 9318d98, lines 6–9)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L6-L9) — GitHub
- [aws/context-ontology-accelerator packages/vkg/entrypoint.sh (commit 9318d98, lines 158–168)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L158-L168) — GitHub
- [aws/context-ontology-accelerator packages/vkg/entrypoint.sh (commit 9318d98, lines 241–246)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L241-L246) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/proposals.py (commit 9318d98, lines 927–937)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L927-L937) — GitHub
- [OWL 2 Web Ontology Language Profiles (Second Edition), 3 OWL 2 QL - W3C Recommendation](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL) — w3.org
- [Key concepts - Ontop](https://ontop-vkg.org/guide/concepts.html) — ontop-vkg.org
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/route.py (commit 9318d98, lines 4–35)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/route.py (commit 9318d98, line 154)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L154) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/route.py (commit 9318d98, lines 443–460)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/classifier.py (commit 9318d98, lines 533–535)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/decide.py (commit 9318d98, lines 228–240)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/engine.py (commit 9318d98, lines 130–133)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/response_assembler.py (commit 9318d98, lines 514–558)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L514-L558) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/nl_to_sql/strategy.py (commit 9318d98, lines 174–175)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/strategy.py#L174-L175) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/config.py (commit 9318d98, lines 157–162)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L157-L162) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1719–1764)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1719-L1764) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1800–1815)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1800-L1815) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1701–1705)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1925–1964)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier1/metric_resolver.py (commit 9318d98, lines 362–370)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370) — GitHub
- [aws/context-ontology-accelerator external-docs/content/serve.md (commit 9318d98, lines 993–1001)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L993-L1001) — GitHub
- [aws/context-ontology-accelerator external-docs/content/serve.md (commit 9318d98, lines 92–94)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L92-L94) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier1/metric_resolver.py (commit 9318d98, lines 228–245)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L228-L245) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier1/metric_resolver.py (commit 9318d98, lines 1113–1140)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L1113-L1140) — GitHub
- [aws/context-ontology-accelerator external-docs/content/serve.md (commit 9318d98, lines 1051–1057)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1051-L1057) — GitHub
- [aws/context-ontology-accelerator models/src/main/smithy/metric-service.smithy (commit 9318d98, lines 875–930)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/metric-service.smithy#L875-L930) — GitHub
- [aws/context-ontology-accelerator models/src/main/smithy/serve.smithy (commit 9318d98, lines 531–546)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L531-L546) — GitHub
- [aws/context-ontology-accelerator models/src/main/smithy/serve.smithy (commit 9318d98, lines 1065–1074)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L1065-L1074) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/response_assembler.py (commit 9318d98, lines 482–496)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L482-L496) — GitHub
- [aws/context-ontology-accelerator external-docs/content/serve.md (commit 9318d98, lines 59–63)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L59-L63) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 4405–4415)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L4405-L4415) — GitHub
- [aws/context-ontology-accelerator external-docs/content/serve.md (commit 9318d98, lines 1097–1100)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1097-L1100) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/strategy.py (commit 9318d98, lines 40–53)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L40-L53) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/nl_to_sql/sql_generator.py (commit 9318d98, lines 597–603)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/sql_generator.py#L597-L603) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py (commit 9318d98, lines 119–150)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/main.py (commit 9318d98, lines 895–919)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919) — GitHub
- [aws/context-ontology-accelerator external-docs/content/agent-access.md (commit 9318d98, lines 268–270)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/agent-access.md#L268-L270) — GitHub
- [SPARQL 1.1 Query Language, 17.3 Operator Mapping - W3C Recommendation](https://www.w3.org/TR/sparql11-query/#OperatorMapping) — w3.org
- [Standards compliance - Ontop](https://ontop-vkg.org/guide/compliance.html) — ontop-vkg.org
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/clients/athena.py (commit 9318d98, lines 705–718)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/response_assembler.py (commit 9318d98, lines 552–555)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L552-L555) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/config.py (commit 9318d98, lines 113–117)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L113-L117) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/config.py (commit 9318d98, line 521)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L521) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/agentic/factory.py (commit 9318d98, line 78)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/factory.py#L78) — GitHub
- [aws/context-ontology-accelerator infra/lib/stacks/services/serve-stack.ts (commit 9318d98, lines 861–864)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/agentic/__init__.py (commit 9318d98, lines 7–8)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/__init__.py#L7-L8) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/synthesizer.py (commit 9318d98, line 1418)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/composition.py (commit 9318d98, lines 25–26)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/engine.py (commit 9318d98, lines 6–9)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L6-L9) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/verify.py (commit 9318d98, line 37)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L37) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/engine.py (commit 9318d98, lines 153–175)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L153-L175) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/verify.py (commit 9318d98, lines 113–125)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L113-L125) — GitHub
- [aws/context-ontology-accelerator external-docs/content/serve.md (commit 9318d98, lines 117–128)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L117-L128) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/rules_store.py (commit 9318d98, lines 1490–1498)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 5212–5213)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L5212-L5213) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/proposals.py (commit 9318d98, lines 3087–3089)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089) — GitHub
- [aws/context-ontology-accelerator models/src/main/smithy/rules.smithy (commit 9318d98, lines 269–275)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L269-L275) — GitHub
- [aws/context-ontology-accelerator libs/ts-shared/src/constants.ts (commit 9318d98, lines 226–236)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L226-L236) — GitHub
- [aws/context-ontology-accelerator models/src/main/smithy/rules.smithy (commit 9318d98, line 209)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L209) — GitHub
- [aws/context-ontology-accelerator models/src/main/smithy/rules.smithy (commit 9318d98, lines 519–523)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L519-L523) — GitHub
- [aws/context-ontology-accelerator external-docs/content/rules.md (commit 9318d98, lines 150–166)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md#L150-L166) — GitHub
- [Baseline rule groups - AWS WAF](https://docs.aws.amazon.com/waf/latest/developerguide/aws-managed-rule-groups-baseline.html) — AWS 문서
- [aws/context-ontology-accelerator infra/lib/stacks/services/api-stack.ts (commit 9318d98, lines 823–829)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829) — GitHub
- [aws/context-ontology-accelerator external-docs/content/ontologies.md (commit 9318d98, lines 1769–1772)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 1052–1079)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 1398–1403)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403) — GitHub
- [aws/context-ontology-accelerator infra/lib/stacks/services/sources-stack.ts (commit 9318d98, lines 2307–2311)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2307-L2311) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/documents/kg_build/graph_build.py (commit 9318d98, lines 2007–2014)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L2007-L2014) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/server.py (commit 9318d98, lines 2040–2073)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/auth/claims.py (commit 9318d98, lines 1–8)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/clients/context_manager.py (commit 9318d98, lines 107–120)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120) — GitHub
- [aws/context-ontology-accelerator external-docs/content/getting-started.md (commit 9318d98, lines 195–197)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197) — GitHub

### 6. AWS Context: 기본 정책이 검토 없이 게시하는 컨텍스트 그래프

- [Key resources - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html) — AWS 문서
- [AWS Glue tables and S3 tables - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html) — AWS 문서
- [Business context from AWS Glue Data Catalog - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html) — AWS 문서
- [Data ontology - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html) — AWS 문서
- [Cost and latency considerations for extraction - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html) — AWS 문서
- [Snowflake - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/snowflake-horizon.html) — AWS 문서
- [Databricks Unity Catalog - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/databricks-unity-catalog.html) — AWS 문서
- [AWS Context integration with managed knowledge bases - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html) — AWS 문서
- [Unstructured sources - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html) — AWS 문서
- [Unstructured ingestion: ontology-guided extraction - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-ingestion.html) — AWS 문서
- [Document-level access controls - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html) — AWS 문서
- [Customize retrieval instructions - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html) — AWS 문서
- [GetChangeSet - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html) — AWS 문서
- [Provenance indicators - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html) — AWS 문서
- [CreateCurationPolicy - AWS Context API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html) — AWS 문서
- [CreateAgentContext - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html) — AWS 문서
- [Context customization - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html) — AWS 문서
- [Upload query examples - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/upload-query-examples.html) — AWS 문서
- [Upload data dictionaries - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/upload-data-dictionaries.html) — AWS 문서
- [How AWS Context answers questions over structured data - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html) — AWS 문서
- [Supported ontology file format - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-formal-files.html) — AWS 문서
- [The ontology lifecycle: Draft, Published, and deleted - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html) — AWS 문서
- [Prepare your ontology file - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-prepare-file.html) — AWS 문서
- [Entry points at a glance - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html) — AWS 문서
- [How a custom ontology is used in agentic retrieval - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html) — AWS 문서
- [How business rules are used - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html) — AWS 문서
- [How structured data grounding works - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html) — AWS 문서
- [How grounding proposals work - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-suggestions-work.html) — AWS 문서
- [How access controls apply when AWS Context queries data - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html) — AWS 문서
- [Agentic retrieval - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html) — AWS 문서
- [Quotas and limits for retrieval - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/quotas-and-limits-for-retrieval.html) — AWS 문서
- [AgenticRetrieve - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_AgenticRetrieve.html) — AWS 문서
- [Ask a question with agentic retrieval - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ask-a-question-with-agentic-retrieval.html) — AWS 문서
- [Read the answer, citations, and retrieved context - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/read-the-answer-citations-and-retrieved-context.html) — AWS 문서
- [AnyValue - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_AnyValue.html) — AWS 문서
- [RetrievedContext - AWS Context API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_RetrievedContext.html) — AWS 문서
- [Query tables with ExecuteSql - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html) — AWS 문서
- [ExecuteSql - AWS Context API Reference](https://docs.aws.amazon.com/context/latest/APIReference/API_ExecuteSql.html) — AWS 문서
- [SqlQuery - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html) — AWS 문서
- [SqlTableReference - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlTableReference.html) — AWS 문서
- [The AWS Context MCP server - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html) — AWS 문서
- [Authentication and identity for MCP - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html) — AWS 문서
- [How trace analysis works - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html) — AWS 문서
- [Shared business knowledge for agents at scale - AWS Context pricing](https://aws.amazon.com/data/context/pricing/) — AWS
- [Reuse ontologies, policies, and mappings across environments - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html) — AWS 문서
- [Supported Regions - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html) — AWS 문서

### 7. 고르는 기준과 도입 순서

- [Amazon Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/) — AWS
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py (commit 6e71a3e, lines 74–88)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/README.md (commit a241fb7, lines 99–101)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L99-L101) — GitHub
- [Supported AWS Regions for discovery and business context - AWS Glue](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html) — AWS 문서
- [Regions and IP ranges for AWS Quick - AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/regions.html) — AWS 문서
