---
layout: post
title: "온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)"
seo_title: "온톨로지·지식 그래프·GraphRAG·시맨틱 레이어: AWS 내부 구조 (파트 2)"
description: >-
  Neptune, Bedrock Knowledge Bases, graphrag-toolkit, COA, AWS Context가 구축과 질의의 어느 단계에서 LLM에 결과를 맡기는지 공식 문서와 코드로 풀어 설명하고 선택 기준과 도입 순서를 정리합니다.
date: 2026-12-15 12:00:00
modified: 2026-12-16
categories: ["Insights", "Data-Architecture"]
tags: ["Semantic-Layer", "GraphRAG", "Knowledge-Graph", "Ontology", "Amazon-Neptune", "Amazon-Bedrock", "AI-Ready-Data"]
cover: /assets/images/insights.jpg
redirect_from: [/tech-guides/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html]
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 제품 사실은 2026년 12월 15일 기준입니다.*

## TL;DR

- AWS의 다섯 가지 그래프·시맨틱 구성요소(Neptune, Bedrock Knowledge Bases, graphrag-toolkit, COA, AWS Context)는 모두 AI 에이전트에게 업무 의미를 건네주지만, LLM이 결과를 바꿀 수 있는 마지막 지점과 사람이 승인하는 단계가 서로 다릅니다. 이 글은 파트 1의 기준과 자동차 보험 예제로 각 도구의 내부 설계를 공식 문서와 고정한 커밋의 코드로 확인합니다.
- 숫자와 목록이 매번 똑같이 나와야 하는 질문은 사람이 정해 둔 질의를 엔진이 그대로 실행하는 경로로 보내야 합니다. COA의 거버넌스 지표가 이 역할을 맡으며, 지표 이름·동의어가 맞고 추가 조건이 없거나 차원을 명시하고 관련 문서도 없을 때만 LLM 없이 실행됩니다. 반면 AWS Context의 검증된 쿼리는 에이전트가 참고하는 정의이고, Bedrock KB 정형 검색의 예시 질의(curated query)는 최선 노력(best effort) 힌트일 뿐 실행 SQL은 매번 LLM이 새로 씁니다.
- 문서에서 그래프를 뽑는 도구들은 기본 설정에서 LLM 추출 결과를 사람 검토 없이 바로 검색 대상으로 넣고, 질문에 가까운 상위 맥락만 잘라 돌려줍니다. 근거 문서나 연결 후보를 찾을 때는 유용하지만, 메모에만 적힌 연결을 빠짐없이 모으거나 전체 건수를 세는 용도에는 맞지 않습니다.
- 사람이 초안을 승인하는 관문은 제품마다 다릅니다. COA는 담당자가 LLM의 카탈로그·제안 초안을 승인한 뒤 코드로 온톨로지와 매핑을 만듭니다. AWS Context는 기본 큐레이션 정책에서 그라운딩 제안(테이블과 열을 온톨로지 클래스·속성에 잇는 제안)과 추적 분석 제안(에이전트 대화 기록에서 배운 지식)만 사람 검토로 돌리고, 가져오기·문서 추출·엔티티 해소 병합·직접 수정은 검토 없이 바로 게시합니다(문서에서 유도한 온톨로지만 별도 계정 수준 초안으로 남습니다).
- 최종 사용자 권한 전달과 서울 리전 지원 여부가 실제 후보를 크게 좁힙니다. Neptune IAM은 클러스터·그래프 단위이고, Bedrock KB 정형 검색은 지식 베이스당 단일 인증 수단을 쓰며 서울에서는 교차 리전 추론이 자동으로 켜집니다. Bedrock KB GraphRAG와 AWS Context는 2026년 12월 15일 기준 서울 리전에 없습니다.

## 1. AWS의 다섯 도구를 한눈에 보는 지도: 네 계층과 두 경계

[온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서는 가상 자동차 보험사 예제로 핵심 개념과 설계 원칙을 세웠습니다. 요약하면 숫자와 빠짐없는 목록은 결정적 엔진이 계산하고, 문서 검색은 근거와 후보를 찾는 데 쓰며, 접근 권한은 실행 엔진이 질문한 사람의 신원으로 강제해야 합니다.

이제 그 원칙을 들고 실제 AWS 환경으로 들어가 보겠습니다. AWS에서 업무 의미와 그래프를 다루는 도구는 이름도 많고 비슷해 보이지만, 실제 역할은 아래 다섯 축으로 나뉩니다. 세부 구조에 들어가기 전에 각 도구가 어떤 자리에서 쓰이는지부터 감을 잡아 두면 이후 장이 훨씬 편하게 읽힙니다.

| 도구 | 한 줄 비유 | 어떤 팀이 먼저 떠올리나 | 이 글에서 확인할 핵심 질문 |
|---|---|---|---|
| Amazon Neptune (Database / Analytics) | 그래프 전용 창고와 인메모리 분석실 | 온톨로지나 그래프를 직접 저장·조회하려는 팀 | 왜 권한 단위와 벡터 인덱스 제약이 상위 도구 설계를 좌우하는가 |
| Amazon Bedrock Knowledge Bases (GraphRAG / 정형 검색) | 설정을 최소화한 관리형 자동 파이프라인 | 인프라 구축 없이 S3 문서나 Redshift에 빨리 AI 검색을 붙이려는 팀 | 운영이 쉬운 대신 LLM의 판단 위치를 왜 바꿀 수 없는가 |
| graphrag-toolkit (lexical-graph / BYOKG-RAG) | 속을 열어 볼 수 있는 오픈 소스 문서 그래프 라이브러리 | 문장 단위 출처와 버전 관리가 필요하거나 기존 지식 그래프(KG)를 탐색하려는 팀 | 문서 그래프는 정확히 어떻게 만들어지며 왜 건수·목록에 약한가 |
| COA (Context Ontology Accelerator) | 테이블에서 표준 온톨로지와 지표 계층을 세우는 오픈 소스 패키지 | OWL·R2RML·SHACL 표준 파일과 무-LLM 지표 실행이 필요한 팀 | 8단계 파이프라인 중 어디를 사람이 승인하고, 어디에 함정이 있는가 |
| AWS Context | Glue·문서·온톨로지를 한 그래프에 모으는 관리형 컨텍스트 서비스 | CDK(AWS 인프라 코드 도구) 스택 운영 없이 에이전트용 공유 컨텍스트를 빠르게 붙이려는 팀 | 기본 정책이 무엇을 검토 없이 게시하며, 답의 숫자는 어떻게 검증하는가 |

### 이 글을 읽는 두 가지 눈금: 구축 시점 경계와 질의 시점 경계

다섯 도구를 비교할 때 가장 먼저 봐야 할 기준은 LLM이 어디까지 결정하고, 어디서부터 결정적 코드나 사람 승인이 넘겨받는가입니다. 이 글에서는 그 경계를 두 시점으로 나눠 봅니다.

- **구축 시점 경계**: 지식을 만드는 과정에서 LLM이 마지막으로 판단하는 지점입니다. 백과사전을 만든다고 비유하면, AI가 쓴 초안을 편집자가 검토하고 도장을 찍어 출간하는지('검토 앞'), 아니면 초안 그대로 서가에 꽂는지('구축의 맨 끝')를 구분하는 눈금입니다.
- **질의 시점 경계**: 사용자가 질문을 던졌을 때 LLM의 판단이 답의 숫자, 목록, 판정, 근거를 마지막으로 바꿀 수 있는 지점입니다. AI가 SQL만 쓰고 계산은 데이터베이스가 끝내는지('SQL을 쓴 직후'), 아니면 최종 숫자 문장까지 AI가 다시 적는지('답을 쓴 뒤')를 보여 줍니다.

본문에서 자주 나오는 실무 용어 다섯 가지도 먼저 정리해 두겠습니다.

- **NL→SQL**: LLM이 자연어 질문을 SQL로 변환해 데이터베이스에서 실행하는 접근입니다.
- **거버넌스 지표**: COA에 이름, 동의어, SQL을 미리 등록해 두는 공식 지표입니다. 질문이 이름이나 동의어와 맞으면(글자가 조금 다를 때는 문자열 유사도 0.88 이상) 코드가 지표를 찾아 저장된 SQL을 그대로 실행합니다([metric_resolver.py:362](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362)). 지표 하나만 정확히 맞고 질문에 다른 조건이 남지 않으며(차원을 별도 옵션으로 넘기면 예외) 관련 문서도 없을 때 LLM 호출 없이 곧장 실행되는 길을 빠른 경로라고 부릅니다.
- **검증된 쿼리(verified query)**: AWS Context에 분석가가 올려 두는 질문과 SQL의 짝입니다. 에이전트가 읽고 따르는 기준 정의이지만, COA의 빠른 경로처럼 코드가 그대로 실행해 주는 장치는 아닙니다.
- **그라운딩(grounding)**: 테이블에서 뽑은 개념(클래스)을 다른 어휘의 클래스에 연결하는 작업입니다. 같은 이름이지만 제품마다 대상이 다릅니다. COA는 Schema.org 같은 공개 어휘에 잇고, AWS Context는 사용자가 올린 온톨로지에 잇습니다.
- **Deep Reasoning**: COA에서 에이전트가 스스로 계획을 세우고 SQL 조회와 문서 검색을 여러 번 오간 뒤 최종 답을 합성하는 경로입니다.

### 네 계층으로 나눈 AWS 구성요소 지도

위 도구들과 주변 AWS 서비스(Glue 비즈니스 컨텍스트, Redshift 위의 dbt MetricFlow, AWS Quick Topics)까지 한 장에 올리면 저장소 → 문서 그래프 → 정형 의미 → 컨텍스트 그래프 네 계층으로 정리됩니다.

1. 그래프 저장소: Amazon Neptune Database와 Neptune Analytics입니다. 상위 계층의 도구 대부분이 그래프를 여기 저장합니다.
2. 문서 그래프: 비정형 문서에서 LLM으로 엔티티와 사실을 뽑아 그래프를 만듭니다. Amazon Bedrock Knowledge Bases(이하 Bedrock KB)의 GraphRAG와 오픈 소스 [graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit)의 lexical-graph(v3.21.1)가 여기 속합니다. 같은 툴킷의 BYOKG-RAG는 이미 설계된 지식 그래프를 탐색합니다.
3. 정형 의미: 테이블의 뜻과 계산식을 선언합니다. Redshift 위에서 NL→SQL을 실행하는 Bedrock KB 정형 검색, 카탈로그에 용어집과 메타데이터 폼을 붙이는 Glue Data Catalog 비즈니스 컨텍스트(2026-11-29 정식 출시, GA), AWS 블로그가 Redshift 위에 구성하는 오픈 소스 SQL 지표 컴파일러 dbt MetricFlow, [AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/what-is.html)(Amazon QuickSight에서 발전한 AI 분석·자동화 서비스)의 Topics, 그리고 AWS가 Apache-2.0으로 공개한 [COA](https://github.com/aws/context-ontology-accelerator)(v0.4.0, 커밋 9318d98)가 이 계층에 놓입니다. COA는 테이블에서 OWL(온톨로지 언어) 온톨로지, R2RML(테이블-그래프 매핑 언어) 매핑, SHACL(데이터 조건 검증 언어) 셰이프를 생성하고 질문마다 Tier 1(저장 지표), Tier 2(NL→SQL·RDF 질의 언어 SPARQL), Tier 3(문서 그래프), Deep Reasoning, hybrid(정형 조회와 문서 확인 결합) 경로 가운데 하나를 고릅니다.
4. 컨텍스트 그래프: 카탈로그 메타데이터, 검증된 쿼리, 용어, 온톨로지, 문서를 하나의 그래프에 통합해 에이전트가 검색하게 하는 관리형 서비스 AWS Context(2026-12-01 GA)입니다. 내부 저장소는 관리형 Neptune Analytics입니다([AWS Context 사용 설명서](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html)).

<a href="/assets/images/aws-components-map.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 네 계층으로 본 AWS 구성요소와 두 경계(2026년 12월 기준, 문서와 코드로 확인한 설계). 질의 시점 경계는 LLM의 결정이 답의 수치, 목록, 판정, 근거를 바꿀 수 있는 마지막 지점이고, Bedrock KB에서는 부르는 API가, COA에서는 라우터가 고른 경로가 그 위치를 정합니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/aws-components-map.png" alt="AWS 구성요소를 그래프 저장소, 문서 그래프, 정형 의미, 컨텍스트 그래프의 네 계층으로 나눈 지도. 구성요소마다 구축 시점 경계와 질의 시점 경계가 적혀 있다. Bedrock KB는 Retrieve와 RetrieveAndGenerate에 따라 질의 시점 경계가 달라지고, COA는 라우터가 고른 경로마다 다르다(Tier 1 빠른 경로는 없음, 라우터 경유 시 라우터 뒤, Tier 2는 마지막 SQL 뒤, Tier 3와 Deep Reasoning은 답 뒤, hybrid는 마지막 확인 뒤). AWS Context는 큐레이션 정책에 따라 그라운딩 제안과 추적 분석 제안을 사람 검토로 돌리고, 문서에서 유도한 온톨로지는 변경 세트 밖에서 사람이 게시할 때까지 계정 수준 초안(미리 보기)으로 둔다. 가져오기, 문서 추출, 엔티티 해소 병합, 직접 수정은 기본 설정에서 검토 없이 게시된다. 질의 시점에는 고른 검증된 쿼리를 그대로 따르도록 안내하지만 실행 SQL은 에이전트가 쓴다. 상자 색은 LLM 출력이 검토 없이 들어가는지를 나타내며 주황색 점선 테두리는 모델 사용 여부가 문서에 명시되지 않아 추정한 항목임을 뜻한다. 서울 리전에 없는 서비스와, 서울에서 에이전트 기능이 꺼진 Quick Topics에는 표시가 붙어 있다." />
</a>

문서와 고정한 커밋의 코드로 확인한 각 구성요소의 두 경계 위치를 표로 모았습니다(2026년 12월 기준).

| 계층 | 구성요소 | 구축 시점 경계 | 질의 시점 경계 |
|---|---|---|---|
| 저장소 | Neptune Database, Neptune Analytics | 없음(받은 데이터를 저장) | 없음(받은 질의를 실행하므로 경계는 질의를 쓰는 쪽에 있음) |
| 문서 그래프 | Bedrock KB GraphRAG | 구축의 맨 끝입니다. 그래프 구축 설정은 바꿀 수 없습니다. | `Retrieve`(벡터 검색 뒤 그래프 확장)에는 문서에 적힌 LLM 단계가 없습니다. `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤입니다. |
| 문서 그래프 | graphrag-toolkit lexical-graph | 구축의 맨 끝입니다. 청크마다 LLM을 2회 호출합니다(명제 추출, 주제·엔티티·사실 추출). | 답을 쓴 뒤 |
| 정형 의미 | Bedrock KB 정형 검색 | 없음(사람이 쓴 테이블 설명과 예시 질의 최대 10개) | LLM이 SQL을 쓴 직후입니다. `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤입니다. |
| 정형 의미 | COA | LLM이 쓴 키·설명과 Schema.org 그라운딩은 검토 앞입니다. 온톨로지·매핑 생성은 결정적입니다. 문서 추출은 구축의 맨 끝(검토 없음)입니다. | 지표 빠른 경로에는 없습니다. NL→SQL·SPARQL은 마지막 질의를 쓴 직후, Tier 3와 Deep Reasoning은 답을 쓴 뒤, hybrid는 마지막 예/아니오 확인 뒤입니다. 빠른 경로 밖에서는 경로 선택도 LLM 라우터가 맡습니다. |
| 정형 의미 | Glue 비즈니스 컨텍스트 | 없음(사람이 쓴 용어집과 폼) | 없음(자체 답이 없으므로 이를 읽는 에이전트 쪽) |
| 정형 의미 | dbt MetricFlow(Redshift) | 없음(사람이 쓴 지표 정의) | AWS 블로그의 구성에는 LLM 단계가 없습니다(MetricFlow가 지표 정의로 SQL을 컴파일합니다). |
| 정형 의미 | Quick Topics | 없음(사람이 정한 관계와 지시문) | LLM 채팅 에이전트가 SQL을 쓴 직후입니다. 채팅 답 문장까지 받으면 답을 쓴 뒤입니다. |
| 컨텍스트 그래프 | AWS Context | Glue 구조 수집은 결정적입니다. 가져오기 작업, 문서 추출, 엔티티 해소 병합, 직접 수정은 기본 정책에서 검토 없이 게시됩니다. 그라운딩 제안과 추적 분석 제안은 기본 정책에서 검토 앞입니다. 문서에서 유도한 온톨로지는 변경 세트(수정 내역 묶음) 밖 계정 수준 초안으로 생성돼 사람이 게시해야 반영됩니다. | 답을 쓴 뒤입니다. 검증된 쿼리를 쓸지도, 실행할 SQL도 에이전트가 정합니다. |

표에서 가장 중요한 관찰은 두 가지입니다. 첫째, 같은 제품 안에서도 호출 방식에 따라 질의 시점 경계가 움직입니다. Bedrock KB에서는 `Retrieve`를 부르느냐 `RetrieveAndGenerate`를 부르느냐에 따라, COA에서는 라우터가 어느 경로를 고르느냐에 따라 숫자의 신뢰도가 달라집니다.

둘째, LLM이 만든 결과를 사람이 승인하는 관문은 COA(카탈로그 검토, 제안 승인, 규칙 게시)와 AWS Context(그라운딩·추적 분석 제안 검토, 유도 온톨로지 게시)에만 존재합니다. 문서 그래프 계층에는 승인 단계가 없으므로 파트 1의 기준으로 보면 검증되지 않은 추출(unverified extraction)에 해당합니다.

### 2026년 12월 기준, AWS에 아직 비어 있는 세 자리

AWS의 도구들을 조합하기 전에, 아직 관리형 서비스로 채워지지 않은 공백 세 가지도 분명히 알고 시작해야 합니다.

- 관리형 지표 컴파일러 부재: 지표를 선언하면 엔진이 결정적으로 SQL을 컴파일해 주는 관리형 AWS 서비스는 아직 없습니다. AWS 빅데이터 블로그에서도 "Semantic and metric definitions on AWS have generally lived downstream of the warehouse rather than inside it"이라고 적고 Redshift 위에 dbt MetricFlow를 직접 구성합니다([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)). COA의 거버넌스 지표는 팀이 직접 배포하는 오픈 소스이고, AWS Context의 지표 역시 SQL 컴파일러가 아니라 그래프 노드이거나 Snowflake 시맨틱 뷰·Databricks 메트릭 뷰에서 들여온 정의(미리 보기 연결)입니다.
- 관리형 Apache Ossie 미지원: 파트 1에서 소개한 개방형 시맨틱 규격 Ossie는 오픈 소스 COA가 v0.4.0에서 Ossie 0.2 형식으로 지표를 가져오고 내보냅니다([metrics.md:432-435](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/metrics.md#L432-L435)). AWS Context 기능 페이지에는 "Upload Ossie files into a unified metrics store"라는 문구가 있지만([기능 페이지](https://aws.amazon.com/data/context/features/)), 2026년 12월 15일 기준 사용 설명서와 API 참조에는 해당 작업과 형식이 없습니다. AWS 블로그에서 다루는 상용 연동 사례는 Strategy Mosaic 같은 파트너 제품입니다([AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/)).
- GA 수준의 온톨로지·추론 서비스 부재: AWS Context의 온톨로지 기능은 미리 보기(preview) 상태이고([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)), Amazon Neptune 사용 설명서에는 내장 추론 기능이 나와 있지 않습니다.

### 이 글 전체를 관통하는 보험사 질문 네 가지

각 AWS 도구의 내부 동작을 추상적인 용어로만 읽으면 금방 흐려집니다. 그래서 파트 1과 똑같은 가상 자동차 보험사 데이터(청구·지급·정비업체·손해사정인 테이블, 손해사정 메모, 보통약관)와 네 가지 질문을 모든 장에 반복해서 적용합니다.

1. 집계(Q1): 지난 분기 지역별 지급 보험금 합계 (`paid_date` 기준, `loss_date`와 혼동 금지)
2. 관계(Q2): 기준 청구 `CL00044`와 정비업체·손해사정인이 같고 접수일 차이가 365일 이내인 청구 목록
3. 규칙 판정(Q3): 특정 청구가 약관상 보상 대상인지 판정
4. 전체 요약(Q4): 올해 사기 의심 청구에서 반복되는 수법 요약

특히 여러 장에 걸쳐 다시 등장하는 까다로운 사례는 정비업체 연결이 테이블에는 빠져 있고 손해사정 메모 문장에만 적혀 있는 청구입니다. 이런 청구는 아무리 정교한 SQL이나 R2RML 매핑을 짜도 테이블에서는 나오지 않으며, 문서 그래프에서도 추출과 검색 두 단계가 모두 그 메모에 정확히 닿아야만 드러납니다. 이 예제는 성능 벤치마크가 아니라 각 도구의 설계 메커니즘을 눈으로 확인하기 위한 가상의 사례입니다.

## 2. Amazon Neptune: 모든 그래프의 바닥이자 네 가지 설계 제약

Amazon Neptune 안에는 LLM이 없습니다. 따라서 Neptune 자체에는 구축 시점 경계나 질의 시점 경계가 존재하지 않습니다. 그런데도 이 글에서 Neptune을 가장 먼저 살펴보는 이유는 분명합니다. Neptune이 가진 네 가지 물리적 제약이 그 위에 올라가는 Bedrock KB, graphrag-toolkit, COA, AWS Context의 아키텍처를 그대로 결정하기 때문입니다.

### Neptune Database vs Neptune Analytics: 이름은 같지만 완전히 다른 두 엔진

Neptune이라는 이름 아래에는 성격이 전혀 다른 두 엔진이 있습니다. Neptune Database는 트랜잭션과 표준 그래프 저장에 맞춘 클러스터형 데이터베이스이고, Neptune Analytics는 그래프 전체를 메모리에 올려 두고 그래프 알고리즘과 벡터 검색을 빠르게 돌리는 분석용 엔진입니다.

| 항목 | Neptune Database | Neptune Analytics |
|---|---|---|
| 데이터 모델과 질의 언어 | 속성 그래프(Gremlin, openCypher)와 RDF(SPARQL 1.1)를 한 클러스터에 함께 저장합니다. 단, 두 모델을 넘나드는 질의는 할 수 없습니다. | openCypher만 지원합니다. RDF는 N-Triples(한 줄에 트리플 하나씩 적는 형식)로 가져와 openCypher로 질의합니다. |
| 벡터 인덱스 | 사용 설명서에 기능 기재 없음 | 그래프당 하나입니다. 차원(1~65,535)은 그래프 생성 시 고정됩니다. 인덱스 갱신은 원자적으로 처리되지 않습니다. |
| IAM 데이터 접근 단위 | 클러스터(2026-07부터 태그 일치 클러스터로 제한하는 TBAC(태그 기반 접근 제어) 추가) | 그래프(태그 조건 사용 가능) |
| 과금 단위 | 인스턴스 시간(Serverless는 용량 단위 NCU 시간), 저장 GB-월, I/O 100만 건(Standard 구성) | 프로비저닝 그래프는 m-NCU(메모리 1 GB + 컴퓨팅) 시간(최소 16 m-NCU), 필요할 때만 켜지는 Graph Sessions는 s-NCU(세션용 NCU) 초 단위 |
| 이 글에서 쓰는 곳 | COA | Bedrock KB GraphRAG, AWS Context |

*근거: [Neptune FAQ](https://aws.amazon.com/neptune/faqs/), [Neptune Analytics 질의](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html), [RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html), [벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html), [IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [Neptune Analytics 서비스 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html), [TBAC 발표](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac), [Neptune 요금](https://aws.amazon.com/neptune/pricing/).*

### 제약 1: 데이터 모델마다 분리된 질의 언어

첫 번째 제약은 데이터 모델과 질의 언어의 분리입니다. Neptune Database는 한 클러스터에 RDF와 속성 그래프를 함께 저장할 수 있지만, FAQ에 적혀 있듯 RDF 데이터에 openCypher나 Gremlin을 던지거나 반대로 속성 그래프에 SPARQL을 던질 수는 없습니다. 온톨로지는 RDF로, 문서에서 추출한 그래프는 속성 그래프로 같은 클러스터에 넣더라도 두 정보를 함께 쓰는 질문은 애플리케이션이 질의를 두 번 나눠 보낸 뒤 합쳐야 합니다. 뒤에서 살펴볼 COA v0.4.0이 바로 이 구조입니다([architecture.md:112](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112)).

Neptune Analytics는 RDF 파일을 불러올 수는 있지만 SPARQL 질의를 지원하지 않습니다. 보험 예제의 한글 동의어(`"청구"@ko`)처럼 언어 태그가 붙은 리터럴도 openCypher 문자열 함수에서는 태그 없는 일반 문자열로 다뤄집니다([RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html)). 따라서 SPARQL로 질의하고 pyshacl 같은 외부 검증기로 SHACL을 돌리는 온톨로지 원본은 Neptune Database에 두고, Neptune Analytics는 그래프 알고리즘과 벡터 검색용 사본으로 두는 구성이 자연스럽습니다.

### 제약 2: 그래프당 하나뿐인 벡터 인덱스

두 번째 제약은 벡터 인덱스의 경직성입니다. Neptune Analytics의 벡터 인덱스는 그래프를 처음 만들 때만 생성할 수 있고, 공식 문서에 따르면 그래프당 차원이 1~65,535 사이로 고정된 인덱스를 딱 하나만 둘 수 있습니다([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)).

실무에서 이 제약은 세 가지 운영 부담으로 이어집니다.

- 임베딩 모델을 다른 차원의 모델로 교체하려면 기존 그래프의 인덱스만 바꿀 수 없고 그래프를 통째로 새로 만들어야 합니다.
- 문서 청크용 임베딩 모델과 엔티티용 임베딩 모델의 차원이 다르면 한 그래프에 함께 담지 못합니다.
- 벡터 인덱스 갱신은 원자적으로 처리되지 않아, 적재 작업이 중간에 실패하면 일부 노드에만 임베딩이 반영된 어중간한 상태가 남을 수 있습니다.

반면 Neptune Database 사용 설명서에는 벡터 인덱스 기능이 기재돼 있지 않습니다. 그래서 Neptune Database를 쓰는 COA는 개념과 청크의 벡터를 OpenSearch Serverless에 따로 저장합니다. 저장소가 둘로 나뉘면 그래프와 벡터 가운데 한쪽만 먼저 갱신되는 짧은 불일치 구간을 운영에서 감안해야 합니다.

### 제약 3: 클러스터와 그래프 단위로만 걸리는 IAM 권한

세 번째 제약은 보안 경계의 크기입니다. Neptune Database의 IAM 데이터 접근 정책은 `arn:aws:neptune-db:region:account-id:cluster-resource-id/*` 형식으로 클러스터 전체를 가리키며, 질의 동작은 `ReadDataViaQuery`, `WriteDataViaQuery`, `DeleteDataViaQuery` 세 가지로만 나뉩니다([IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html)). 네임드 그래프나 노드 라벨 단위로 IAM 권한을 쪼갤 수 없습니다. Neptune Analytics 역시 그래프 전체가 최소 권한 단위입니다.

한 클러스터에 여러 부서나 고객사의 그래프를 같이 넣으면 격리 책임이 고스란히 애플리케이션 코드로 넘어옵니다. 실제로 COA의 설계 콘솔 질의 검사기(`query_safety.py`) 주석을 보면 "Neptune의 기본 그래프는 모든 네임스페이스 그래프의 합집합"이라는 경고가 적혀 있습니다. 그래서 코드는 사용자가 쓴 `FROM`, `GRAPH`, `SERVICE` 절을 막은 뒤 해당 네임스페이스의 `FROM` 절을 강제로 끼워 넣고, openCypher에서는 모든 노드 패턴에 테넌트 ID 라벨이 들어 있는지 검사합니다([query_safety.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16)).

하지만 이 검사는 그 API를 거칠 때만 작동합니다. `ReadDataViaQuery` 권한을 가진 IAM 역할이 Neptune 엔드포인트에 직접 붙으면 클러스터 안의 모든 네임스페이스를 그대로 읽을 수 있습니다. 보험사에서 손해사정 팀과 영업 팀의 그래프를 한 클러스터에 둘 때 IAM만으로는 나눌 수 없으므로, 고객사나 보안 등급을 엄격히 분리해야 한다면 클러스터나 그래프 자체를 나눠야 합니다. AWS 문서도 2026년 11월 27일 출시된 Neptune Analytics의 Graph Sessions를 테넌트마다 독립 그래프를 두는 패턴으로 소개합니다([Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)).

### 제약 4: 내장 추론이 없는 이유와 두 가지 우회로

네 번째 제약은 온톨로지 추론(reasoning)입니다. 2026년 12월 15일 기준 Neptune과 Neptune Analytics의 사용 설명서는 RDFS·OWL 추론을 기능으로 설명하지 않으며, "지원하지 않는다"는 문구도 따로 두지 않습니다. 따라서 OWL 공리로 새로운 사실을 자동 도출하려면 Neptune 바깥에 추론 엔진을 붙여야 하며, 여기에는 파트 1에서 다룬 두 가지 방식이 그대로 대응됩니다.

1. 물질화(Materialization, RDFox 연동): AWS Database Blog(2023-02-20)가 소개한 패턴입니다. Neptune Streams로 변경분을 읽는 Lambda가 데이터를 ECS 위의 RDFox로 복제하고, RDFox가 OWL 공리와 Datalog 규칙으로 새 트리플을 메모리에 미리 만들어 둡니다([AWS Database Blog](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/)). 질의할 때는 Neptune에서 SPARQL 1.1 연합 질의(Federated Query)의 `SERVICE` 절로 RDFox 결과를 함께 읽습니다. 다만 스트림 복제 지연이 생기고, Neptune 연합 질의가 기본 인증 헤더를 보내지 못해 해당 글도 RDFox에 인증 없는 `guest` 역할을 열도록 구성하므로 추론 결과 경로에 IAM이 걸리지 않습니다.
2. 질의 재작성(Query Rewriting, COA + Ontop): 데이터를 복제하지 않고 질의를 바꿉니다. OBDA(온톨로지 기반 데이터 접근) 엔진인 Ontop이 OWL 2 QL(질의를 SQL로 바꿀 수 있도록 표현력을 제한한 OWL 프로필) 범위에서 SPARQL을 SQL로 번역해 Athena에서 바로 실행합니다.

### 비용 구조와 엔진 선택 기준

Neptune은 저장소 자체의 유휴 비용도 미리 계산해 두어야 합니다.

- COA가 기본으로 쓰는 Neptune Database `db.r8g.large` 인스턴스는 us-east-1 기준 한 달에 약 200달러가 듭니다([deploying.md:791](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L791)). 또한 COA v0.4.0이 고정한 엔진 1.4.7.0([storage-stack.ts:106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L106))은 2027년 6월 3일에 지원이 종료되므로 새로 구축할 때는 이후 엔진 버전을 고릅니다([엔진 릴리스](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html)).
- Neptune Analytics의 프로비저닝 그래프는 최소 16 m-NCU부터 시작해 트래픽이 없는 시간에도 계속 과금됩니다. 반면 Graph Sessions는 4 또는 8 s-NCU(1 s-NCU는 메모리 1 GiB + vCPU 0.25)로 시작해 초 단위로 과금하고, 트래픽이 없으면 15분 뒤 자동으로 멈춥니다([그래프 유형](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html), [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)).

지금까지의 제약에서 나온 실무 선택 기준입니다(글쓴이의 판단).

- 온톨로지를 RDF 표준으로 관리하고 SPARQL·SHACL로 검증하려면 Neptune Database를 고릅니다.
- 그래프 알고리즘이나 벡터 검색과 그래프 순회를 한 저장소에서 처리하거나 Bedrock KB GraphRAG를 쓴다면 Neptune Analytics를 고릅니다.
- 테넌트나 보안 등급을 확실히 격리해야 하면 클러스터나 그래프를 나눕니다. 사용량이 간헐적인 테넌트별 그래프에는 Graph Sessions가 비용 면에서 유리합니다.
- 추론이 필요하면 RDFox 같은 규칙 엔진이나 Ontop 같은 OBDA 엔진을 외부에 두고, 추론 결과 경로의 인증·권한을 별도로 설계합니다.

## 3. Amazon Bedrock Knowledge Bases: 운영은 쉽지만 바꿀 수 없는 LLM의 자리

그래프 저장소나 시맨틱 레이어를 직접 운영하고 싶지 않을 때 가장 먼저 눈에 들어오는 관리형 서비스가 Amazon Bedrock Knowledge Bases입니다. 여기에는 문서용 GraphRAG와 Redshift용 정형 검색(NL→SQL) 두 가지 경로가 있습니다.

두 경로의 공통점은 구축이 빠르지만 LLM이 판단하는 자리가 제품에 단단히 고정돼 있다는 사실입니다. GraphRAG는 문서 추출 과정에 사람 검토를 끼워 넣을 수 없고, 정형 검색은 사람이 설명과 예시 질의를 아무리 정성 들여 써 넣어도 실행 SQL을 매번 LLM이 새로 씁니다(2026-12-15 기준 AWS 문서).

### GraphRAG: S3 문서 자동 구축과 닫힌 설정·검토

GraphRAG 지식 베이스는 S3에 올려 둔 문서로 Neptune Analytics에 그래프와 벡터 인덱스를 한꺼번에 구축합니다. 공식 문서에 적힌 5단계 흐름은 단순합니다.

1. 입력: 데이터 원본은 S3만 지원합니다.
2. 청킹과 임베딩: 지식 베이스의 청킹 전략을 따릅니다(계층적 청킹을 쓰면 검색 결과에는 자식 청크만 돌아옵니다). 임베딩 모델의 차원은 Neptune Analytics 벡터 인덱스 차원과 일치해야 합니다.
3. LLM 추출: 그래프 구축 모델이 청크에서 엔티티, 사실, 관계를 뽑습니다. 선택할 수 있는 모델은 Claude 3 Haiku(Legacy 상태), Claude Haiku 4.5, Amazon Nova 계열(Nova 2 포함)입니다.
4. 그래프 구성: AWS 블로그 설명대로 청크를 문서에, 엔티티를 청크에 연결한 그래프가 만들어집니다.
5. 검색: 먼저 벡터 검색으로 질문과 가까운 청크를 찾고, 그 청크에 연결된 그래프 노드와 이웃 청크를 순회해 맥락을 넓힙니다.

*출처: [GraphRAG 개요](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html), [GraphRAG 지식 베이스 만들기](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html), [GA 발표 블로그](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/)(2025-03-07).*

이 기능을 켜려면 데이터 원본 설정(`contextEnrichmentConfiguration`)에 모델 ARN과 `CHUNK_ENTITY_EXTRACTION` 방식을 지정합니다. 문제는 사용자가 바꿀 수 있는 설정이 이것뿐이라는 데 있습니다.

공식 문서의 제약 목록 첫 줄부터 그래프 구축 방식을 바꿀 설정을 지원하지 않는다고 명시합니다. 엔티티 유형, 관계 이름, 추출 프롬프트, 업무 온톨로지를 지정할 수 없고 추출 결과를 사람이 승인하는 관문도 없어, 파트 1의 기준으로 검증되지 않은 추출에 해당합니다.

우리 자동차 보험 예제를 던져 보면 한계가 드러납니다. 메모에만 적힌 정비업체 연결을 찾으려면 추출 모델이 그 메모에서 정비업체 엔티티를 뽑아야 하고, 질의할 때 첫 단계 벡터 검색이 그 메모나 이웃 청크에 닿아야 합니다.

첫 벡터 검색에 걸리지 못한 문서는 그래프에 연결이 있더라도 답에 들어오기 어렵습니다. 올해 사기 의심 청구 전체를 세는 Q4 같은 전체 요약 질문도 상위 청크에서 출발하는 이 구조의 범위 밖이므로, 건수 집계는 반드시 정형 데이터 질의가 맡아야 합니다.

운영 측면에서는 세 가지 실수를 피해야 합니다.

- 서울 리전 미지원: 2026년 12월 15일 기준 프랑크푸르트, 런던, 아일랜드, 오리건, 버지니아 북부, 도쿄, 싱가포르 7개 리전에서만 제공됩니다.
- 자동 확장(autoscaling) 없음: Neptune Analytics 그래프 용량을 직접 산정해야 하며, 비용은 m-NCU 시간·추출 및 임베딩 호출·S3 저장으로 나뉩니다.
- 고아 그래프 과금 주의: 지식 베이스를 삭제해도 밑에 만들어진 Neptune Analytics 그래프는 자동으로 지워지지 않고 계속 과금됩니다. 그래프는 반드시 따로 삭제해야 합니다.

### 정형 검색(NL→SQL): 예시 질의도 '최선 노력' 힌트

정형 검색은 `knowledgeBaseConfiguration.type`을 `SQL`로 설정한 지식 베이스입니다. 질의 엔진은 Amazon Redshift만 지원하며(Provisioned 또는 Serverless), 데이터는 Redshift 데이터베이스나 Glue Data Catalog 테이블(`awsdatacatalog.<Glue 데이터베이스>.<테이블>` 형식)에 둘 수 있습니다([정형 데이터 저장소 연결](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html)).

동작 순서는 세 단계입니다.

1. 동기화(결정적): `StartIngestionJob`이 테이블 행은 가져오지 않고 스키마 메타데이터만 동기화합니다. 스키마가 바뀔 때마다 다시 동기화해야 합니다([동기화](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html)).
2. SQL 생성(LLM): 부르는 API에 따라 역할이 달라집니다. `GenerateQuery`는 SQL만 돌려주고, `Retrieve`는 SQL을 실행한 결과 행을 돌려주며, `RetrieveAndGenerate`는 그 행으로 LLM이 최종 자연어 답까지 써 줍니다.
3. 실행(결정적): Redshift가 지식 베이스에 설정한 인증 수단으로 생성된 SQL을 실행합니다.

LLM이 SQL을 잘 쓰도록 돕는 장치가 생성 컨텍스트(`QueryGenerationContext`)입니다. 테이블 최대 50개(설명 각 200자 이하), 테이블·열별 `INCLUDE`/`EXCLUDE` 지정, 그리고 자연어와 SQL을 짝지은 예시 질의(`curatedQueries`) 최대 10개(각 1,000자 이하)를 넣을 수 있습니다([QueryGenerationContext](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html), [CuratedQuery](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html)). 지표 정의나 조인 경로, 용어집을 따로 등록하는 필드는 없어 모두 설명문 안에 녹여 써야 합니다.

우리 보험사의 지급 보험금 합계(Q1)에 맞춰 생성 컨텍스트를 작성하면 아래와 같은 형태가 됩니다(API 형식을 따른 글쓴이의 예시).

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

이 설정을 볼 때 가장 주의할 점은 두 가지입니다. 첫째, `curatedQueries`의 SQL은 COA의 거버넌스 지표처럼 그대로 실행되지 않고 LLM에게 참고 예시로만 전달됩니다. 공식 문서도 생성 컨텍스트가 최선 노력(best effort)으로만 적용되고 결과가 비결정적이므로 생성된 SQL을 직접 검증하라고 안내합니다. `INCLUDE`/`EXCLUDE` 목록 역시 보안 가드레일을 대신할 수 없습니다.

둘째, 사고일로도 해석될 수 있는 질문이 들어오면 기간 조건을 `paid_date`로 걸지 `loss_date`로 걸지는 여전히 모델이 정합니다. 예시 안의 날짜 범위(`2026-07-01`부터 `2026-10-01` 전까지)도 고정 문자열이므로, 다음 분기에 "지난 분기"를 어느 날짜로 치환할지 역시 LLM 몫으로 남습니다. 숫자가 중요한 질문이라면 `RetrieveAndGenerate` 대신 `Retrieve`로 SQL과 결과 행을 직접 받아 검증하거나, 답 속 숫자를 코드로 행과 대조해야 합니다.

### 보안과 서울 리전의 숨은 조건: 단일 인증 수단과 자동 교차 리전 추론

정형 검색을 실무에 도입할 때 가장 먼저 걸리는 제약은 보안과 데이터 위치입니다.

- 지식 베이스 하나에 인증 수단 하나: IAM 서비스 역할, Redshift DB 사용자(Provisioned만), Secrets Manager 비밀 가운데 하나를 골라 지식 베이스에 고정합니다(Glue 테이블은 IAM 서비스 역할만 가능). 서비스 역할을 쓰면 Redshift에 `IAMR:<역할 이름>` 사용자를 만들어 `SELECT`만 주고, 임의 SQL 실행이 Text-to-SQL의 보안 위험인 만큼 제한된 역할·읽기 전용 데이터베이스·샌드박스를 쓰라는 것이 공식 문서 권고입니다([질의 엔진과 권한 설정](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)). 누가 질문하든 이 하나의 자격으로 실행되므로, 손해사정 팀과 영업 팀이 볼 수 있는 테이블이 다르다면 권한 등급마다 지식 베이스와 역할을 따로 만들어야 합니다. 접근 제어 목록(ACL) 필터가 없는 S3 GraphRAG 지식 베이스도 마찬가지입니다.
- 서울 리전의 자동 교차 리전 추론: 정형 검색은 서울을 포함한 15개 상용 리전에서 쓸 수 있습니다([지원 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html)). 그런데 2026년 5월 10일부터 정형 지식 베이스의 `GenerateQuery`, `Retrieve`, `RetrieveAndGenerate`에는 교차 리전 추론이 자동으로 켜집니다. 서울(`ap-northeast-2`), 뭄바이, 싱가포르, 상파울루에서는 지역 한정(geo-restricted) 교차 리전 추론을 지원하지 않아, 데이터는 서울에 남아 있더라도 질문과 스키마 설명이 담긴 프롬프트와 모델 출력이 국외 리전에서 처리될 수 있습니다([정형 지식 베이스의 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html)). 금융·공공처럼 프롬프트 국외 반출이 금지된 워크로드라면 도입 전에 반드시 확인해야 합니다.

### 문서에 공개되지 않은 항목과 선택 기준

2026년 12월 15일 기준 AWS 문서에서 확인할 수 없는 항목은 네 가지입니다.

- GraphRAG의 내부 추출 프롬프트와 그래프 스키마
- 정형 검색이 SQL 생성에 사용하는 모델 종류
- 최종 사용자의 신원을 정형 검색의 SQL 실행까지 전달하는 방법
- 정형 검색의 자동 교차 리전 추론을 끄는 방법

운영 부담을 줄이는 대신 LLM의 자리와 권한 단위를 고정으로 받아들여야 하므로 선택 기준은 뚜렷합니다(글쓴이의 판단).

- GraphRAG가 맞는 경우: 문서가 S3에 있고 지원 7개 리전 중 하나를 쓸 수 있으며, 검토하지 않은 추출을 근거 문서와 연결 후보 탐색 용도로만 쓸 때입니다. 반대로 업무 온톨로지에 맞춰 엔티티를 통제하거나, 사람 승인을 거치거나, 빠짐없는 목록과 건수가 필요할 때는 맞지 않습니다.
- 정형 검색이 맞는 경우: 이미 Redshift를 쓰고 있고, `Retrieve`로 SQL과 행을 받아 사람이나 코드가 검증할 수 있는 분석 보조 도구일 때입니다. 반대로 지급 보험금 합계처럼 재현성이 필수인 지표, 사용자별 행 권한이 필요한 데이터, 프롬프트 국외 처리가 불가한 서울 워크로드에는 맞지 않습니다.

## 4. graphrag-toolkit: 문장 단위 렉시컬 그래프와 BYOKG-RAG의 내부

Bedrock KB GraphRAG는 내부가 블랙박스입니다. 그렇다면 AWS가 실제로 문서에서 그래프를 뽑고 검색할 때 코드 안에서는 어떤 일이 벌어질까요? 같은 AWS Labs가 Apache-2.0으로 공개한 [graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit)을 열어 보면 그 원리가 투명하게 보입니다.

이 저장소에는 두 라이브러리가 들어 있습니다. lexical-graph는 문서에서 LLM으로 엔티티와 사실을 뽑아 그래프를 새로 만들고, BYOKG-RAG는 이미 구축된 지식 그래프를 LLM이 탐색해 답을 찾습니다. 이 장의 분석은 lexical-graph 태그 v3.21.1(커밋 6e71a3e, 2026-11-30)과 BYOKG-RAG 태그 v3.21.0(커밋 a241fb7, 2026-11-10) 기준입니다. COA v0.4.0도 문서 경로에 lexical-graph 3.21.0을 그대로 포함해 쓰며, 추출·ID·쓰기 코드는 3.21.1과 같습니다.

### 청크가 아니라 '문장'을 맥락의 기본 단위로 삼는 3계층 렉시컬 그래프

보통의 RAG는 문서를 일정 크기의 덩어리(청크)로 잘라 통째로 LLM에 넘깁니다. 반면 lexical-graph는 청크가 아니라 문장(명제, statement) 하나를 맥락의 기본 단위로 둡니다([graph-model.mdx:39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39)).

왜 굳이 문장 단위까지 쪼갤까요? 질문과 표현이 달라 벡터 검색에는 안 걸리지만, 다른 문서의 사실과 이어져 있어 꼭 찾아와야 하는 근거를 잡기 위해서입니다. 그렇다고 모든 노드를 마구잡이로 이으면 잡음이 폭증하므로, 공식 그래프 모델은 세 계층에 문서 안의 국소 연결과 문서를 넘나드는 전역 연결의 역할을 나눠 둡니다.

<a href="/assets/images/graphrag-toolkit-lexical-graph.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: graphrag-toolkit 공식 개발 문서의 3계층 lexical graph 모델. 계보 층(하늘색: Source, Chunk), 요약 층(연두색: Topic, Statement, Fact), 엔티티-관계 층(분홍색: Entity, RELATION)으로 나뉘며 Fact 노드가 서로 다른 문서의 Statement를 SUPPORTS 간선으로 잇습니다">
  <img src="/assets/images/graphrag-toolkit-lexical-graph.png" alt="graphrag-toolkit 공식 3계층 lexical graph 설계도. 상단 하늘색 계보 층에 Source와 NEXT/PREVIOUS로 이어진 Chunk가 EXTRACTED_FROM 간선으로 연결돼 있다. 중간 연두색 요약 층에는 Chunk를 MENTIONED_IN으로 가리키는 Topic, Topic에 BELONGS_TO로 속하고 PREVIOUS로 이어진 Statement, Statement를 SUPPORTS로 뒷받침하고 서로 NEXT로 이어지는 Fact가 있다. 왼쪽의 Fact 노드는 다른 출처 문서의 Statement도 함께 가리켜 문서 간 연결을 만든다. 하단 분홍색 엔티티-관계 층에는 value와 class 속성을 지닌 Entity 노드가 SUBJECT/OBJECT 간선으로 Fact에 붙고 Entity끼리 RELATION(value, count)으로 이어진다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx)(커밋 6e71a3e, `lexical-graph.png`). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

위 그림을 위에서 아래로 세 층으로 나눠 보면 구조가 분명해집니다.

- 계보 층(Lineage tier, 하늘색): 원문 메타데이터를 담는 `Source`와 본문 텍스트·임베딩을 담는 `Chunk`입니다. 청크는 `EXTRACTED_FROM`으로 원문을 가리키고 앞뒤 청크끼리 `NEXT`/`PREVIOUS`로 이어집니다. `file_name`이나 버전 시각 같은 메타데이터는 임베딩 계산에서 의도적으로 제외(`excluded_embed_metadata_keys`)하고, 그래프 필터링과 출처 추적에만 씁니다.
- 요약 층(Summarisation tier, 연두색): `Topic`(주제), `Statement`(명제 문장), `Fact`(주어-관계-목적어 사실)가 놓입니다. `Topic`은 문서 하나 안에만 묶여 같은 문서의 청크와 명제를 잇는 국소 연결을 맡습니다. `Statement`는 질의할 때 LLM 컨텍스트 창에 실제로 돌려주는 기본 단위이며 `PREVIOUS` 간선으로 문맥 순서를 지킵니다. 반면 `Fact`는 말뭉치 전체에서 문자열이 같으면 하나의 노드로 합쳐져, 그림 왼쪽처럼 서로 다른 출처 문서의 명제를 `SUPPORTS` 간선으로 잇는 전역 연결을 만듭니다.
- 엔티티-관계 층(Entity-Relationship tier, 분홍색): `value`와 `class` 속성을 가진 `Entity` 노드와 `RELATION`(`value`, `count`) 간선입니다. 엔티티는 `SUBJECT`, `OBJECT` 간선으로 사실에 붙으며, 질의 시 키워드 검색이 그래프 아래쪽에서 들어가는 진입점으로 쓰입니다.

참고로 실제 Neptune 저장소와 코드에서는 이 라벨과 간선 이름을 모두 이중 밑줄(`__Source__`, `__Chunk__`, `__EXTRACTED_FROM__` 등)로 감싸 저장합니다.

### Extract는 LLM이, Build는 결정적 코드가 맡는 파이프라인

문서를 그래프에 넣는 파이프라인은 `_configure_extraction_pipeline`이 Extract(추출)와 Build(구축) 두 단계로 조립합니다([lexical_graph_index.py:380-528](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528)). 아래 공식 흐름도에서 보듯 Bedrock LLM 호출은 Extract 단계의 명제 추출과 주제 추출 두 곳에 집중되고, Build 단계의 그래프 쓰기와 임베딩 저장은 100% 결정적 코드가 처리합니다.

<a href="/assets/images/graphrag-toolkit-extract-and-build.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: graphrag-toolkit의 Extract와 Build 파이프라인 공식 흐름도. Extract 단계에서 Amazon Bedrock으로 명제와 주제를 뽑고, Build 단계에서 그래프를 Amazon Neptune에, 임베딩을 Amazon OpenSearch Serverless에 저장합니다">
  <img src="/assets/images/graphrag-toolkit-extract-and-build.png" alt="graphrag-toolkit Extract-Build 파이프라인. 데이터 소스가 Extract 단계의 load, chunk, extract propositions, extract topics를 거치며 뒤 두 단계가 Amazon Bedrock을 호출한다. 이어 Build 단계에서 build graph가 Amazon Neptune에 그래프를 쓰고, store embeddings가 Amazon OpenSearch Serverless에 임베딩을 저장한다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Extract and Build](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png)(커밋 6e71a3e). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

구축 단계에서 청크 하나가 지나가는 순서는 다섯 단계입니다.

1. 청킹: 기본값 `SentenceSplitter(chunk_size=256, chunk_overlap=25)`로 문서를 자릅니다([lexical_graph_index.py:268](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L268)).
2. LLM 호출 1(명제 추출): 청크를 앞뒤 문맥 없이도 혼자 읽히는 원자적 명제로 쪼개고 "그 업체", "해당 건" 같은 대명사를 풀어 씁니다(`enable_proposition_extraction=True` 기본값).
3. 선택 단계 `InferClassifications`: 청크 표본을 보고 말뭉치에서 가장 중요한 엔티티 분류 5가지를 LLM에 묻습니다. 말뭉치 전체에 한 번만 호출합니다.
4. LLM 호출 2(주제·엔티티·사실 추출): 앞 단계의 명제들을 주제별로 묶으면서, 같은 프롬프트 안에서 `entity|label` 형식의 엔티티·분류, `entity|RELATIONSHIP|entity` 관계, 속성을 한꺼번에 뽑습니다.
5. 선택 단계 `OntologyFilter`: LLM을 부르지 않는 결정적 후처리입니다. 공식 문서가 밝히듯 사실의 참·거짓(correctness)을 검증하는 장치가 아니라 분류·관계 이름의 일관성(consistency)을 맞추는 필터입니다([ontology-guided-extraction.mdx:54](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54)).

호출 2가 끝나면 사람 검토 없이 곧바로 Build 단계로 넘어가 검색 대상이 됩니다. 한국어 프로젝트에서 바로 마주치는 실무 주의점이 세 가지 있습니다.

- 영어 전용 기본 임베딩: 라이브러리 기본 모델은 추출이 `us.anthropic.claude-sonnet-4-6`, 임베딩이 영어 전용 `cohere.embed-english-v3`입니다([config.py:36-41](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41)). 한국어 문서를 넣으려면 임베딩 모델부터 다국어 모델로 바꿔야 합니다. COA는 추출에 기본 채팅 모델 Claude Haiku 4.5([constants.ts:168-180](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L180)), 임베딩에 Cohere Embed v4를 쓰고([graph_build.py:1515-1526](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L1515-L1526)) 분류 추론과 버전 관리를 기본으로 켭니다([constants.py:395-402](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L395-L402)).
- 해시 ID 기반 `MERGE`: Build 단계의 빌더는 매개변수 목록을 행으로 푸는 `UNWIND`와 중복 없이 합치는 `MERGE`를 묶은 openCypher 문 하나로 그래프를 씁니다([fact_graph_builder.py:110-113](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113)). `MERGE`의 키가 아래에서 볼 해시 ID이므로 병합 규칙이 여기서 결정됩니다.
- 복합 메타데이터 누락: 문서 메타데이터 중 값이 `list`, `dict`, `set`인 항목은 전부 버려집니다([metadata_utils.py:8-20](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20)). 출처 문서 번호나 부서 태그를 남기려면 반드시 단순 문자열 필드로 풀어서 넣어야 합니다.

### 왜 같은 정비업체가 두 노드로 쪼개질까: 정확 일치 해시 병합의 함정

lexical-graph는 노드 ID를 내용 문자열에서 직접 계산합니다. `_create_node_id` 함수는 값을 소문자로 바꾸고 공백을 `_`로 바꾼 뒤 `"{type}::{v1}::{v2}"` 문자열을 해시합니다([id_generator.py:221-242](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242)).

| 노드 | 해시 입력 | 같은 노드로 합쳐지는 범위 |
|---|---|---|
| 주제(Topic) | (문서 ID, 주제 문자열) | 한 문서 안 |
| 명제(Statement) | (주제 ID, 명제 문자열) | 한 주제 안 |
| 사실(Fact) | `"{주어} {관계} {목적어}"` 문자열 | 말뭉치 전체 |
| 엔티티(Entity) | (값, 분류) | 말뭉치 전체 |

이 설계는 빠르고 멱등적(같은 문서를 다시 넣어도 중복이 생기지 않음)이며, 문서를 넘어 같은 사실과 엔티티가 저절로 이어집니다. 파트 1의 엔티티 해소 세 단계 가운데 가장 저렴하고 결과가 매번 같은 정확 일치에 해당합니다.

하지만 엔티티 ID에 분류 문자열이 함께 들어간다는 점 때문에 실무에서는 의외의 분열이 자주 일어납니다.

1. 구분자 앞뒤 공백 함정: 파서는 `entity|label` 줄을 `|`로 자른 뒤 값 쪽에는 `clean()`을 돌려 괄호 내용과 앞뒤 공백을 없앱니다. 그런데 분류 쪽에는 `_`를 공백으로 바꾸고 `title()`을 부르는 `format_classification`만 실행하고 앞뒤 공백을 자르지 않습니다([topic_utils.py:24-37](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37)). LLM이 `대성모터스 | 정비업체`처럼 `|` 옆에 공백을 하나만 넣어도 분류가 `" 정비업체"`가 되고 해시 단계에서 `정비업체`와 다른 노드로 쪼개지며, 한글에는 `title()`도 효과가 없습니다.
2. 청크마다 달라지는 분류 이름: 분류 추론을 켜더라도 프롬프트는 새 분류를 만들기보다 선호 목록에서 고르기를 권할 뿐 강제하지 않습니다([prompts.py:77](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/prompts.py#L77)). 모델이 한 메모에서는 `대성모터스`를 `정비업체`로, 다른 메모에서는 `사업장`으로 뽑으면 두 노드는 서로 연결되지 않습니다. 어느 노드가 같은 대상인지도 추출 LLM의 출력에 따라 달라집니다.

이 문제를 완화하는 설정은 세 가지입니다. `include_classification_in_entity_id`를 끄면 값만 해시해 분열을 막지만, `Amazon(회사)`과 `Amazon(지명)`처럼 동명이인까지 합쳐지는 부작용이 생깁니다. 실무에서는 사람이 선호 분류 목록을 직접 주거나 온톨로지 지침으로 `OntologyFilter`를 켜 분류 이름을 미리 고정하는 쪽이 안전합니다.

또한 엔티티는 값과 분류 문자열만으로 저장됩니다. 청구 번호가 엔티티로 뽑히지 않으면 문장 속 문자열로만 남고, 사고일도 날짜 속성이 아니라 텍스트입니다. 따라서 보험 예제의 "접수일 차이 365일 이내"(Q2) 같은 날짜 계산은 이 그래프에서 openCypher로 걸러내기 어렵고, 테이블이나 R2RML 매핑 경로에서 처리해야 합니다.

### 검색 내부와 '순위 기반 검색'이 건수·목록을 못 구하는 이유

질문이 들어오면 기본 검색기(`traversal search`)는 키워드와 벡터로 출발점을 잡은 뒤 그래프를 따라 명제 문장을 모읍니다. 내부에서는 두 하위 검색기를 묶어 다섯 단계로 움직입니다([traversal_based_base_retriever.py:252-290](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L252-L290)).

1. 키워드 추출(LLM 1회): 주제 인덱스(없으면 청크 인덱스)에서 다양성 벡터 검색으로 상위 5개를 뽑고, LLM을 한 번 불러 키워드를 최대 3개 고릅니다([keyword_vss_provider.py:62-75](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/keyword_vss_provider.py#L62-L75)).
2. 세 경로 엔티티 찾기: 기본값 `ec_entity_provider='vss'`에서 세 조회를 동시에 돌려 합친 뒤 재순위합니다([processor_args.py:89](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L89), [entity_vss_provider.py:107-131](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_vss_provider.py#L107-L131)). 키워드와 정확히 같거나 `STARTS WITH`로 시작하는 엔티티, 질문 벡터 상위 주제 3개에 붙은 엔티티, 키워드 벡터 상위 주제 3개에 붙은 엔티티입니다.
3. 엔티티 네트워크 확장: 시드 엔티티마다 사실 수가 많은 이웃을 5개, 4개씩 두 홉 넓힌 뒤 맥락 3개를 남깁니다. `ec_max_depth` 기본값은 3이지만 실제 루프가 `range(3, 1, -1)`이라 두 홉만 이동합니다([entity_context_provider.py:49](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49)).
4. 하위 검색과 재순위: `ChunkBasedSearch`는 청크 벡터 상위 10개에서, `EntityNetworkSearch`는 위 엔티티 네트워크에서 출발해 청크 → 주제 → 명제 순으로 확장하고, 재순위기는 TF-IDF로 고정됩니다([composite_traversal_based_retriever.py:45-46](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L45-L46), [같은 파일 174행](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L174)).
5. 결정적 후처리 12단계: 중복 제거, 재순위, 가지치기, 상한 자르기를 거쳐 최종 컨텍스트를 완성합니다([traversal_based_base_retriever.py:26-39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39)).

질의당 LLM 호출은 키워드 추출과 최종 답변 생성 두 번뿐이고 그 사이는 모두 결정적입니다. 하지만 첫 호출에서 키워드가 바뀌거나, 앞에서 본 분류 불일치로 엔티티가 여러 노드로 쪼개져 있으면 검색 순위가 떨어집니다. 키워드가 `값|분류` 형식이면 분류까지 일치하는 노드만 찾고, 값만 있어도 갈린 노드마다 사실 수를 따로 세어 점수를 매기므로 한 업체의 사실이 분산될수록 순위가 밀립니다([entity_provider.py:25-60](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60)).

대안 검색기인 `TopicBeamSearch`는 빔 너비 100, 깊이 6으로 같은 청크와 이웃 청크를 따라갑니다. 3.21.1부터는 엔티티 이웃 확장(`use_entity_neighbors`, 기본 꺼짐)을 켜면 주제당 엔티티를 6개로 제한합니다([processor_args.py:105-112](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L105-L112)). COA v0.4.0이 쓰는 3.21.0은 이 옵션을 켜며([strategies.py:445](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/lexical/strategies.py#L445)) 주제당 엔티티 수 상한이 없고, 이웃 주제 수만 두 버전 모두 `max_entity_neighbors`(기본 100)로 제한됩니다.

여기서 순위 기반 검색이 목록과 건수를 못 구하는 근본 이유가 드러납니다. 기본 설정에서 검색기는 결과 5개, 주제당 명제 10개, 전체 명제 200개에서 맥락을 자릅니다([processor_args.py:69-74](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L69-L74)). 답을 쓰는 LLM은 이 상자 안에 들어온 텍스트만 볼 수 있으므로 세 가지 한계가 생깁니다.

- 조건에 맞는 청구가 수십 건이면 아무리 정확히 찾아도 상자 크기 때문에 목록이 잘립니다.
- LLM이 답하는 건수는 말뭉치 전체가 아니라 상자 안에 들어온 건수뿐입니다.
- 사기 의심 표시나 접수일처럼 테이블에만 있는 조건은 문서 검색이 모르므로, 질문과 어휘가 비슷한 다른 메모가 정답 메모를 순위에서 밀어내기 쉽습니다.

따라서 파트 1의 결론은 여기에도 그대로 적용됩니다. lexical-graph는 연결 후보를 출처 문장과 함께 발굴하는 데 쓰고, 빠짐없는 목록과 건수는 별도 경로로 처리합니다. 예를 들어 메모에 정비업체 코드가 적혀 있다면 규칙으로 추출해 `claim_shop_link` 같은 테이블에 적재한 뒤 SQL로 세어야 합니다.

### 버전 관리와 테넌트 라벨의 한계

문서 내용이 바뀌었을 때는 버전 관리(기본값 꺼짐)를 켤 수 있습니다. 켜면 수정된 문서를 다시 넣을 때 이전 `__Source__`의 `valid_to`를 닫고 새 하위 그래프를 만듭니다([versioned-updates.mdx:32-56](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L32-L56)).

이때 질의 엔진 쪽에도 versioning 옵션을 꼭 켜야 최신 버전만 읽습니다. 켜지 않으면 예전 버전의 문장까지 섞여서 답이 나오며([versioned-updates.mdx:144](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L144)), 문서끼리 공유하는 사실과 엔티티 노드는 버전 관리 범위 밖입니다.

멀티테넌시 옵션은 노드 라벨 이름에 테넌트 ID를 덧붙이는 형태(`__Chunk__user123__`)입니다. 한 저장소 안에서 논리적으로 이름만 나누는 장치이지 접근 제어 경계가 아닙니다([tenant_id.py:74-88](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88)).

### BYOKG-RAG: 이미 있는 지식 그래프를 에이전트가 탐색하는 법

BYOKG-RAG(Bring Your Own Knowledge Graph, 이미 있는 지식 그래프 연결)는 문서를 그래프화하지 않고, 테이블 매핑 등으로 이미 만들어 둔 지식 그래프 위에 자연어 질의 에이전트를 붙이는 라이브러리입니다. 구축 단계가 없으므로 경계는 질의 쪽에만 존재합니다.

<a href="/assets/images/graphrag-toolkit-byokg-rag.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: BYOKG-RAG 공식 아키텍처. KG-Linker가 질문과 스키마에서 엔티티·초안 답·관계 경로·그래프 질의를 생성하고, 다중 검색기가 그래프 맥락을 모은 뒤 정제 루프를 거쳐 LLM이 최종 답을 씁니다">
  <img src="/assets/images/graphrag-toolkit-byokg-rag.png" alt="BYOKG-RAG 공식 아키텍처. 입력 질문과 KG가 KG-Linker로 들어가 엔티티 추출, 초안 답 엔티티 생성, 관계 경로 제안, 그래프 질의어 생성의 네 작업을 수행한다. 결과는 Graph Retrievers(Entity Linking, agentic/scoring 기반 Triplet Retrieval, Path Retrieval, Graph Query Retrieval)로 전달돼 그래프 맥락을 모으고, Refinement 루프를 반복한 뒤 LLM response를 만든다." />
</a>

*그림: AWS Labs, [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md)(커밋 a241fb7, `byokg_rag.png`). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/LICENSE).*

핵심 루프는 `query(query, iterations=2)`입니다([byokg_query_engine.py:180-347](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347)). 매 회차마다 `KG-Linker`라는 LLM 호출이 질문과 그래프 스키마를 보고 엔티티, 관계 경로, 초안 답, openCypher 질의를 한꺼번에 생성합니다. 추출된 엔티티는 전체 노드 이름을 대상으로 퍼지 문자열 매칭(`thefuzz`, 상위 3개)을 돌려 실제 노드에 연결합니다. 근거 논문([Mavromatis et al., EMNLP 2025](https://arxiv.org/abs/2507.04127))의 기본값도 문자열 매칭이며, `bge-m3`는 임베딩 기반 연결을 켤 때 쓰는 선택 인코더입니다.

이어서 세 검색기가 그래프 맥락을 모읍니다. `AgenticRetriever`(Triplet Retrieval의 기본 구현)는 LLM이 고른 관계를 따라 최대 3홉까지 이동하고, `PathRetriever`는 제안된 경로를 따라가며, `GraphQueryRetriever`는 LLM이 쓴 openCypher를 실행합니다. 기본 설정에서는 외부 반복 2회 동안 회차마다 `KG-Linker` 1회와 3홉 탐색 시 홉당 2회(관계 선택·가지치기)가 더해져 `query()` 내부에서만 최대 14회의 LLM 호출이 일어납니다. 최종 답변 생성 호출은 호출 측이 별도로 더해야 하므로 지연과 토큰 비용을 반드시 측정해야 합니다.

보안 측면에서 `is_query_safe` 함수는 `CREATE`, `MERGE`, `DELETE`, `CALL` 같은 쓰기 키워드를 NFKC 정규화와 주석 제거 변형까지 검사해 막습니다([graph_retrievers.py:376-408](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408)). 다만 [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101)가 명시하듯 이것은 다층 방어(defence in depth) 보조 장치이며, 실제 쓰기 차단은 읽기 권한만 준 IAM 역할이 맡아야 합니다.

또한 매핑으로 정교하게 만든 보험 그래프라도 기준 청구 `CL00044`의 관련 청구 목록(Q2)은 LLM이 쓴 질의와 선택한 트리플로 정해집니다. 관계 탐색 후보를 찾는 데는 유용하지만 빠짐없는 목록이 필요하면 정형 데이터 질의를 써야 합니다.

### 두 라이브러리 선택 기준

- lexical-graph: 문장 단위 출처 추적이 필요하고, 문서가 자주 갱신돼 버전 이력을 남겨야 할 때 맞습니다. 도입 시 선호 분류 목록이나 온톨로지 지침을 먼저 고정하고, 출처 메타데이터는 단순 문자열 필드로 넣으며, 한국어 문서라면 임베딩 모델을 교체합니다.
- BYOKG-RAG: 이미 정형적으로 설계된 지식 그래프가 있고 그 위에서 다중 홉 관계 탐색 질의를 받고 싶을 때 고릅니다. 질문당 LLM 호출 수가 많으므로 지연·비용을 먼저 확인하고 반드시 읽기 전용 IAM 역할로 실행합니다.

## 5. Context Ontology Accelerator(COA): 테이블에서 답까지 여덟 단계 해부

앞에서 본 도구들은 문서 그래프나 단순 NL→SQL에 초점이 맞춰져 있습니다. 반면 Context Ontology Accelerator(COA)는 테이블에서 표준 온톨로지(OWL), 매핑(R2RML), 검증 규칙(SHACL)을 생성하고, 질문 성격에 따라 가장 안전한 서빙 경로로 보내 주는 AWS의 오픈 소스 참조 구현(Apache-2.0, 2026-07-31 공개)입니다.

2026년 12월 기준 최신 버전은 v0.4.0(2026-12-07, 커밋 9318d98)이며 이 장의 코드 링크는 모두 이 커밋에 고정했습니다. 문서에 따르면 `make deploy-dev`로 CDK 스택 17개와 커넥터를 배포하는 데 약 40분이 걸립니다([deploying.md:516](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516)).

COA의 핵심 철학은 데이터를 그래프 DB로 복사하지 않는 것입니다. 개별 청구·지급 같은 A-Box 사실은 원천 테이블에 그대로 두고, Ontop이 SPARQL을 SQL로 번역해 Athena에서 실행합니다. 파트 1에서 본 OBDA 구조이며 COA 코드는 이를 VKG(virtual knowledge graph, 가상 지식 그래프)라고 부릅니다.

<a href="/assets/images/coa-architecture.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 구축 시점과 질의 시점 구조(2026년 12월 기준 문서와 코드). 단계 번호는 아래 표의 여덟 단계를 따르고, 단계마다 LLM, 코드, 사람 가운데 누가 결정하는지 표시했습니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/coa-architecture.png" alt="COA v0.4.0 구조. 구축 시점에는 1 네임스페이스와 태그, 2 스캔, 3 보강, 4 검토, 5 온톨로지 생성, 6a 검증과 6b 승인, 7 배포가 이어지고, 규칙은 LLM이 초안을 쓰면 사람이 확인해 게시하며, 문서 지식 그래프 구축은 검토 없는 별도 줄로 돈다. 배포는 S3 latest/에 VKG 파일 세 개만 복사하고 셰이프는 버전 스냅숏에 남는다. 질의 시점인 8 서빙에서는 라우터가 경로를 고르고, Tier 2는 결과가 불충분하면 SQL 에이전트가 한 번 더 푼다. 모든 SQL은 SQL 방화벽과 Cedar를 거쳐 공유 런타임 역할로 Athena에서 실행되고, 결과 행은 런타임 SHACL(latest/constraints_shacl.ttl, rules_shacl.ttl)이 검사한다." />
</a>

*COA 저장소의 아키텍처 그림([aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator), Apache-2.0)을 바탕으로 다시 그렸습니다.*

전체 흐름은 구축 7단계와 서빙 1단계, 총 여덟 단계입니다. 서빙은 Amazon Bedrock AgentCore의 관리형 런타임(AgentCore Runtime) 위에서 돌며, 실행되는 모든 SQL은 SQL 방화벽과 AWS의 오픈 소스 권한 정책 언어 Cedar 검사를 거칩니다.

| 순서 | 단계 | 입력 | 판단 주체 | 출력 |
|---|---|---|---|---|
| 1 | 네임스페이스와 태그 | 이름, 언어 | 코드 | DataZone(AWS 데이터 카탈로그·공유 서비스) 프로젝트, Athena 워크그룹, 태그로 정한 원천 범위 |
| 2 | 스캔 | 태그를 붙인 Glue 데이터베이스 | 코드(Glue, Athena 표본 추출) | 테이블·열 메타데이터, 표본 값 |
| 3 | 보강 | 스캔 결과 | LLM(테이블마다 1회, 외래 키 1회) | 설명, 동의어, 용어집, 기본 키·외래 키 초안 |
| 4 | 검토 | 보강 초안 | 사람(데이터 담당자) | 승인된 카탈로그 |
| 5 | 온톨로지 생성 | 승인된 카탈로그 | 코드(그라운딩 재순위만 LLM) | OWL, R2RML, 제약 설정이 든 제안 |
| 6 | 검증과 승인 | 제안 | 코드(일관성 검사기 HermiT 등), 사람 | 게시된 버전(S3 스냅숏) |
| 7 | 배포 | 게시된 버전 | 코드 | Neptune 서빙 그래프, 개념 임베딩, S3 `latest/`, Ontop 서비스 |
| 8 | 서빙 | 질문과 호출자 권한 | 라우터(코드 또는 LLM 1회)와 경로별 처리 | 행, 답, 실행 기록 |

기본 모델 구성은 역할마다 다르게 배정돼 있습니다. 보강과 그라운딩 재순위는 Claude Haiku 4.5, 라우터는 Claude Haiku 5.5, SQL·SPARQL 작성은 Claude Sonnet 5, 규칙 초안은 Claude Opus 5.5입니다([constants.ts:168-236](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L168-L236)). 이제 1단계부터 8단계까지 데이터 흐름과 숨은 함정을 순서대로 확인합니다.

### 1~4단계: 태그 스캔에서 담당자 승인까지 (그리고 놓치기 쉬운 외래 키 함정)

첫 단계는 LLM 없이 결정적으로 움직입니다. 네임스페이스를 만들 때 지정한 언어(예: `language: "ko"`)에 맞춰 이후 보강 단계가 설명과 동의어를 생성합니다([namespaces.md:36-40](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/namespaces.md#L36-L40)). Glue 데이터베이스와 S3 문서 버킷에 `{prefix}:namespace` 태그를 달아 네임스페이스 ID를 지정하면 수집 범위로 들어옵니다([sources.md:530](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L530), [sources.md:1501](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1501)).

원천을 등록하면 상태가 `SCANNING` → `ENRICHING` → `PENDING_REVIEW` 순서로 진행됩니다.

- 스캔(2단계): Glue `GetTables`로 테이블과 열 구조를 읽습니다. 이어서 앞부분 최대 10만 행([dialects.py:82-83](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/dialects.py#L82-L83)) 가운데 고유 값이 1~25개이면서 전체 행이 그 세 배 이상인 문자열 열에서만 Athena로 `SELECT DISTINCT … LIMIT 25`를 돌려 표본 값(`distinctValues`)을 모읍니다([athena_sampler.py:208-228](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L208-L228)). 이 표본은 Tier 2 SQL 프롬프트의 힌트로 쓰이지만, Athena 쿼리가 실패하거나 시간을 넘기면 로그 없이 빈 목록을 돌려줍니다([athena_sampler.py:244-252](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252)).
- 보강(3단계): ECS 작업이 1차로 테이블마다 LLM을 병렬 호출해 설명·동의어·용어집·태그와 이름 규칙(`id`, `_id`, `_key`) 기반 기본 키 후보를 뽑습니다([prompts.py:12-55](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L12-L55)). 2차에서는 압축한 전체 스키마 요약 하나로 외래 키를 한 번에 추론합니다([relationship_inferrer.py:19-43](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L19-L43)). 추론된 키에는 `source: "AI_INFERRED"`와 신뢰도가 붙지만 프롬프트 JSON 예시가 외래 키 0.95([relationship_inferrer.py:32](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32)), 기본 키 0.9([prompts.py:27](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/prompts.py#L27))일 뿐 보정된 확률이라는 근거는 없습니다.
- 검토(4단계): 데이터 담당자가 초안을 검수합니다. 사람이 수정한 설명은 `enrichmentSource`가 `STEWARD_EDITED`로 기록돼 재스캔을 해도 덮어쓰지 않고([sources.md:969](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L969), [sources.md:1050-1056](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1050-L1056)), 일괄 승인(`POST .../sources/{sourceId}/approve`)을 보내면 원천이 `APPROVED`가 됩니다([sources.md:1014-1020](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L1014-L1020)). 구축 시점 경계가 이 승인 앞입니다.

여기서 코드에서만 보이는 중요한 함정이 하나 있습니다. **같은 원천 안의 AI 추론 외래 키에는 별도 검토 단계가 없습니다.** 2차 추론은 같은 원천 안의 외래 키에 `review_status`를 비워 두고([relationship_inferrer.py:239-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246)), 온톨로지 생성기가 객체 속성·R2RML 조인·SHACL `sh:class`를 만들 때 부르는 판정 함수는 상태가 비어 있으면 통과시킵니다(`if not review_status: return True`, [base.py:1131-1153](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153)).

`PENDING_REVIEW` 상태를 받는 것은 서로 다른 원천을 잇는 교차 외래 키뿐입니다. 문서도 테이블을 승인하면 추론된 관계가 함께 승인되므로 잘못된 외래 키는 승인 뒤 `PATCH .../tables/{tableId}/keys`로 `REJECTED` 처리하라고 안내합니다([sources.md:987-992](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/sources.md#L987-L992)). 테이블 설명만 훑어보고 승인 버튼을 누르면 잘못 추론된 조인이 온톨로지에 그대로 들어가므로, 담당자 체크리스트에 외래 키 목록 확인을 반드시 넣어야 합니다.

### 5~7단계: 승인된 카탈로그를 OWL·R2RML·SHACL로 컴파일하고 배포하기

승인이 끝나면 5단계 온톨로지 생성기가 코드로 표준 파일을 만들어 냅니다. 기본 전략 `table_to_ontology`의 변환 규칙은 파트 1의 Direct Mapping처럼 명확하고 결정적입니다([table_to_ontology.py:478-811](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L811)).

- 테이블 → `owl:Class` (설명 → `rdfs:comment`, 동의어 → `skos:altLabel`)
- 일반 열 → `owl:DatatypeProperty`
- 승인을 통과한 외래 키 → `owl:ObjectProperty` + R2RML 조인(`rr:joinCondition`)
- 기본 키 → `owl:hasKey` + 키 속성 카디널리티 제약

보험 예제의 청구 테이블을 변환하면 아래 같은 모양이 됩니다(생성 규칙을 따라 줄여 쓴 예시, `ind:`는 네임스페이스 접두사, `scl:`은 COA 자체 주석 어휘). R2RML의 열 이름은 원천 대소문자를 보존하기 위해 큰따옴표 SQL 식별자로 들어갑니다([constants.py:768-778](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/common/src/coa_common/constants.py#L768-L778)).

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

이 코드에서 `scl:fkProvenance "AI_INFERRED"` 줄이 AI 추론 외래 키의 흔적이고, 아래쪽 `TriplesMap`(테이블 매핑 단위)의 `rr:child`·`rr:parent`가 청구 테이블과 정비업체 테이블을 잇는 자식·부모 조인 열입니다. 함께 만들어지는 SHACL 제약 설정(필수·유일 조건, 데이터형, 참조 조건)은 모두 `source: db_constraint`로 표기되지만([config.py:149](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149)), 원천 DB에 실제 키 제약이 없었다면 LLM이 추론하고 담당자가 승인한 키에서 나온 제약입니다.

#### 5단계 안에서 LLM이 끼어드는 유일한 곳: 그라운딩

온톨로지 생성 과정은 그라운딩을 빼면 전부 결정적 코드입니다. COA의 그라운딩(grounding)은 새 클래스를 Schema.org 같은 공개 어휘의 클래스에 대응시키는 과정으로, 이름 정확 일치 확인 → 벡터·어휘 후보 수집 → LLM 재순위 → 등급 판정 순서로 돕니다([grounding.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L4-L16)).

점수 기준은 0.85 이상 `exact`, 0.65 이상 `high_confidence`, 0.40 이상 `ambiguous`입니다([grounding.py:441-485](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L441-L485)). 안전장치로 벡터 후보 유사도의 폭이 0.05보다 좁으면 검색이 후보를 구별하지 못했다고 판단해 LLM이 높은 점수를 줘도 `ambiguous`로 낮춥니다([grounding.py:100-106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106)).

다만 여기서도 검토 포인트를 알아야 합니다. `exact`나 `high_confidence`는 곧바로 `rdfs:subClassOf`와 `skos:exactMatch`/`skos:closeMatch`로 들어가고, `ambiguous`만 `skos:relatedMatch`와 `matchConfidence` 주석으로 들어가 검증 화면에 참고용 검토 항목(`AMBIGUOUS_MATCH`)으로 뜹니다([table_to_ontology.py:506-534](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L506-L534), [tier3.py:255-295](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L255-L295)). 높은 점수로 잘못 매겨진 대응은 경고가 뜨지 않으므로, 담당자가 6단계 제안 승인 전에 `POST /proposals/update`의 `novelTables`(공개 어휘에 대응하지 않는 테이블)나 `groundingOverrides`(수동 재정의)로 직접 걸러내야 합니다([ontologies.md:170-184](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L170-L184)).

#### 6~7단계: 검증, 스냅숏, 그리고 서빙에 닿지 않는 `shapes.ttl`

6단계 검증(`POST .../validate`)은 세 등급 결과를 냅니다. 1등급(차단)은 OWL 일관성 검사기 HermiT로 모순과 만족 불가능한 클래스만 검사하고 추론 사실을 저장하지 않습니다([tier1.py:167](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167)). A-Box가 가상이므로 실제 데이터 행의 오류는 여기서 잡히지 않습니다. 2등급은 OntoQA(클래스 수·관계 풍부도처럼 온톨로지 구조를 수치로 재는 지표 모음), 3등급은 앞서 본 `AMBIGUOUS_MATCH` 같은 검토 항목입니다.

담당자가 제안을 승인하면 S3 버전 스냅숏에 `ontology.ttl`, `mappings.r2rml`, `shapes.ttl`, OWL 2 QL에 맞춰 `owl:hasKey`를 뺀 `vkg/ontology.ttl`, 승인 키를 PRIMARY KEY로 적은 임베디드 H2 데이터베이스용 DDL(테이블 정의문) `vkg/schema.sql`, 변경 요약 `diff.json`이 기록됩니다([publish.py:638-687](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/publish.py#L638-L687)).

이어서 7단계 배포(`POST /ontology/versions/{n}/deploy`)는 온톨로지를 스테이징 그래프에 올린 뒤 SPARQL `MOVE GRAPH` 한 번으로 서빙 그래프에 교체하고([deploy.py:657](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657)), 개념 임베딩을 OpenSearch Serverless에 다시 쓰며, `latest/` 경로에 아래 세 파일만 복사합니다([storage.py:24](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24)).

```python
VKG_FILES = {
    "vkg/ontology.ttl": "ontology.ttl",
    "mappings.r2rml": "mappings.r2rml",
    "vkg/schema.sql": "schema.sql",
}
```

이 세 항목의 목록 때문에 제안 단계에서 만든 `shapes.ttl`은 서빙에 전혀 전달되지 않고, 뒤에서 볼 런타임 SHACL의 동작이 달라집니다.

첫 배포 때는 네임스페이스 전용 Ontop 5.5.0 ECS 서비스도 함께 뜹니다. Ontop 컨테이너는 실제 데이터 없이 `schema.sql` 구조만 올린 빈 H2 데이터베이스에 붙어 번역 전용으로 돌며([Dockerfile:1-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/Dockerfile#L1-L9), [entrypoint.sh:6-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L6-L9), [158-168](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L158-L168), [241-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/vkg/entrypoint.sh#L241-L246)), SPARQL을 SQL로 번역해 주기만 하고 실제 실행은 서빙 쪽이 Athena에서 맡습니다.

참고로 COA가 VKG용 온톨로지에서 빼는 것은 `owl:hasKey` 같은 일부 구문이고, 키 속성의 카디널리티 제약은 파일에 남습니다([proposals.py:927-937](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L927-L937)). 카디널리티 제약은 OWL 2 QL 범위 밖이고([OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/#OWL_2_QL)) Ontop은 RDFS와 OWL 2 QL만 지원하므로([Ontop 핵심 개념](https://ontop-vkg.org/guide/concepts.html)), 이 제약이 질의 결과에 반영되기를 기대하면 안 되며 필요한 조건은 SHACL 규칙으로 따로 올려야 합니다.

### 8단계: 질문을 어디로 보낼까? 라우터와 다섯 가지 서빙 경로

배포가 끝나면 질문은 AgentCore Runtime 위의 Context Manager로 들어옵니다. 라우터는 정보 수집 → 빠른 경로 확인 → 검색 → 분류 LLM 호출 순서로 경로를 결정합니다([route.py:4-35](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35)).

코드가 이름·동의어로 지표를 찾고 빠른 경로 조건을 만족하면(차원을 따로 넘기면 남은 단어 조건은 면제) LLM을 한 번도 부르지 않고 곧장 Tier 1로 보냅니다([route.py:154](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L154), [route.py:443-460](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460)). 그 밖의 모든 질문은 Haiku 5.5 분류기를 한 번 호출해 경로를 고릅니다. 이 호출은 샘플링 파라미터를 지정하지 않고 모델 기본값으로 실행되므로([classifier.py:533-535](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535)), 똑같은 질문이라도 때에 따라 다른 경로로 갈 수 있습니다. 경로가 바뀌면 질의 시점 경계도 함께 이동하므로, 경로를 고정해야 하는 업무 질문은 요청에 `tierOverride`, `strategy`, `mode`를 명시해야 합니다.

<a href="/assets/images/coa-question-routing.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0에서 질문이 가는 경로와 경로마다 보장하는 것. 빠른 경로는 코드가, 나머지는 LLM 분류기가 정하고, 질의 시점 경계의 위치는 경로마다 다릅니다. 정형 경로에서 SQL을 한 번에 쓰는 작성기(writer)의 결과가 불충분하면 기본 설정에서 SQL 에이전트가 한 번 더 풉니다. 아래 칸은 경로별로 설계가 보장하는 것(초록)과 틀릴 수 있는 곳(빨강)입니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/coa-question-routing.png" alt="라우터는 코드의 빠른 경로(지표 하나만 맞고 남은 단어와 관련 문서가 없을 때)와 LLM 분류기로 나뉜다. 그림에서는 경로가 네 개 갈래(Tier 1, Tier 2, Tier 3·Deep Reasoning, hybrid)로 나뉜다. Tier 1은 저장된 Athena SQL을 그대로 실행한다. Tier 2는 매핑된 클래스만 통과시키는 필터 뒤에서 LLM이 SQL 또는 SPARQL을 쓰고, 결과가 불충분하면 SQL 에이전트가 한 번 더 푼다. Tier 3와 Deep Reasoning은 20행 상한 뒤 LLM이 답을 합성한다. hybrid는 문서마다 예/아니오를 확인한 뒤 코드가 집계한다. 빈 답은 Deep Reasoning으로 다시 풀린다. 모든 SQL은 방화벽과 Cedar, Athena, 런타임 SHACL을 거친다. 아래에는 경로별로 보장하는 것과 틀릴 수 있는 곳이 있다. 틀릴 수 있는 곳에는 tierOverride로 고정했을 때 저장된 SQL이 질문의 기간과 필터를 무시하고 전체 합계를 돌려주는 경우(:start_date/:end_date 자리표시자를 선언하고 dimensions로 넘기면 피함), 1,000행 상한, 110초·5단계 예산이 포함된다." />
</a>

| 경로 | 진입 조건 | LLM이 하는 일 | 질의 시점 경계 |
|---|---|---|---|
| Tier 1 거버넌스 지표 | 빠른 경로, 또는 분류기가 지표 질문으로 판정 | 없음(저장 SQL을 Athena에서 그대로 실행하며, 분류기 경유 시 경로 선택만 LLM이 맡음) | 빠른 경로에는 없음(분류기 경로는 경로를 고른 직후) |
| Tier 2 `nl_to_sql_first`(기본) | 정형 질의로 분류, 또는 지표 질문인데 일치 지표 없음 | Sonnet 5가 SQL 작성(오류 시 1회 수정 재시도) | SQL을 쓴 직후 |
| Tier 2 `ontop` | `strategy: ontop` 지정, 또는 NL→SQL 실패·빈 결과 시 대체 | Sonnet 5가 SPARQL 작성 → Ontop이 SQL 변환 | SPARQL을 쓴 직후 |
| Tier 2 SQL 에이전트 | 라우터 경로 정형 질문에서 작성기 결과가 불충분할 때(0행, 모두 0·NULL인 1행, 신뢰도 0.6 미만) | 스키마·표본을 조회하며 SQL을 고쳐 쓰는 에이전트가 1회 추가 시도 | 마지막 SQL을 쓴 직후 |
| Tier 3 `topic_beam` | 문서 질문으로 분류 | 렉시컬 그래프 검색 노드로 답 작성 | 답을 쓴 뒤 |
| Deep Reasoning | `agentic`으로 분류, 또는 `mode: deep-reasoning` 지정 | 계획에 따라 SQL과 문서 검색을 반복하고 답 합성 | 답을 쓴 뒤 |
| hybrid | 정형+문서가 모두 필요한 건수·목록 질문으로 분류 | 후보 SQL 작성 → 후보별 문서 예/아니오 확인(집계는 코드) | 마지막 예/아니오 확인 뒤 |
| 빈 답 대체 | 단일 경로 답이 신뢰도 0.3 미만으로 비었거나 Tier 3 실패 | 같은 질문을 Deep Reasoning으로 재실행 | 답을 쓴 뒤 |

세부 전환 규칙도 코드에 그대로 드러납니다. 신뢰도(`confidence.score`)는 Tier 2에서 LLM이 스스로 매긴 점수에서 출발해 0행이면 깎고, 행이 잘렸을 때는 점수 변경 없이 `truncated` 표시만 남깁니다([response_assembler.py:514-558](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L514-L558)). NL→SQL은 첫 작성과 오류 수정 1회를 합쳐 최대 2회 시도하고([nl_to_sql/strategy.py:174-175](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/strategy.py#L174-L175)), 라우터 기본 모드 `writer_first`([config.py:157-162](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L157-L162))는 결과가 불충분할 때 SQL 에이전트에게 한 번 더 맡겨 행이 나온 쪽을 채택합니다([orchestrator.py:1719-1764](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1719-L1764), [1800-1815](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1800-L1815)). `hybrid`([decide.py:228-240](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240))는 후보 SQL 실패나 후보 0건이면 Deep Reasoning으로 넘어가고([engine.py:130-133](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133)), 빈 답 대체는 신뢰도 0.3 미만 빈 결과와 Tier 3 실패 시 동작합니다([orchestrator.py:1701-1705](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705), [1925-1964](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964)).

이제 보험사 질문 Q1~Q4가 각 경로에서 어떻게 처리되는지 확인합니다.

#### Tier 1: LLM 없이 고정 SQL을 돌리는 거버넌스 지표 (보험 Q1)

Tier 1은 지표를 ID, 이름, 동의어 색인으로 찾고 글자가 다르면 문자열 유사도 0.88 이상만 허용합니다. 코드 주석은 이 기준이 오타나 복수형을 잡는 안전망이지 의미 검색이 아니라고 못 박습니다([metric_resolver.py:362-370](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370)). 그래서 `paid_date` 기준 지급 보험금 지표를 등록해 두어도 사용자가 "7~9월 사고 지역별로 보험금이 얼마나 지급됐나"처럼 표현을 바꾸면 지표에 걸리지 않고 Tier 2로 넘어갑니다. 이때는 LLM이 SQL을 새로 쓰면서 `loss_date`를 고를 위험이 다시 생깁니다.

지표 이름이 정확히 맞더라도 질문에 다른 조건이 남아 있으면 빠른 경로를 타지 못합니다. 원시 SQL 지표는 자연어에서 기간·필터·묶음을 해석하지 않으므로 "지난 분기 지역별 지급 보험금 합계"는 "지난 분기"와 "지역별"이 남아 Tier 2로 넘어갑니다([serve.md:993-1001](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L993-L1001)). 지표 정의가 Tier 2 프롬프트에 참고로 따라가긴 하지만 SQL은 여전히 LLM이 씁니다.

Q1을 확실히 Tier 1에 묶어 두려면 두 가지 장치를 함께 써야 합니다.

1. 지표 SQL 안에 `:start_date`, `:end_date` 같은 자리표시자를 선언하고, 질의 시 `options.dimensions`에 `{name, value}` 필터(연산자는 `=`만 지원)를 넘깁니다([serve.md:92-94](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L92-L94)). SQL에 선언하지 않은 차원을 넘기면 Tier 1이 실행하지 않고 Tier 2·3로 넘깁니다([metric_resolver.py:228-245](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L228-L245), [1113-1140](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L1113-L1140)).
2. 문서도 함께 색인한 네임스페이스에서는 관련 문서가 걸리면 차원을 넘겨도 분류기로 빠질 수 있으므로 `options.tierOverride: 1`을 함께 줍니다([serve.md:1051-1057](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1051-L1057)). 단, 자리표시자 없이 `tierOverride: 1`만 걸면 저장된 SQL이 기간 조건을 무시한 채 전체 기간 합계를 돌려주므로 반드시 자리표시자와 함께 써야 합니다.

아래는 COA API 모델([metric-service.smithy:875-930](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/metric-service.smithy#L875-L930), [serve.smithy:531-546](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L531-L546))에 맞춰 보험사 Q1 지표를 등록(`POST /namespaces/{namespaceId}/metrics`)하고 호출하는 실제 요청 예시입니다.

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

질의는 `POST /namespaces/{namespaceId}/query`로 보냅니다.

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

응답의 `result`에서 호출 측이 확인해야 할 필드는 네 가지입니다([serve.smithy:1065-1074](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/serve.smithy#L1065-L1074)).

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

- `tier`와 `confidence`: 이름·동의어가 정확히 맞아 Tier 1로 실행되면 `confidence.score`가 1.0으로 돌아옵니다([response_assembler.py:482-496](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L482-L496)).
- `queryUsed`: 자리표시자가 리터럴로 치환돼 실제 실행된 SQL입니다(`includeDebugInfo: true`와 `viewSource` 권한이 있을 때만 반환, [serve.md:59-63](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L59-L63)).
- `trace[].detail.truncated`: 행 상한에 걸려 결과가 잘렸는지 확인할 수 있는 유일한 신호입니다([orchestrator.py:4405-4415](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L4405-L4415)).

참고로 질문 속 필터·묶음 조각을 조합해 지표를 자동 조립하는 조각 지표(fragment metric)는 영어 질문만 지원합니다. `ko` 네임스페이스에서는 이 단계를 건너뛰고 단일 지표 일치로 바로 넘어갑니다([serve.md:1097-1100](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L1097-L1100)).

#### Tier 2: 매핑된 클래스만 통과시키는 NL→SQL과 Ontop (보험 Q2)

Tier 2의 기본 전략 `nl_to_sql_first`는 NL→SQL이 실패하거나 신뢰도 낮은 빈 결과를 내면 Ontop 경로로 자동 전환합니다([strategy.py:40-53](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L40-L53)).

COA는 이 실패를 막는 안전장치를 둡니다. 두 작성기 모두 R2RML로 매핑된 클래스만 문맥에 넣어 줍니다. NL→SQL은 매핑된 클래스의 테이블 정의만 가져오고([sql_generator.py:597-603](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/nl_to_sql/sql_generator.py#L597-L603)), Ontop 경로의 T-Box 문맥(클래스와 속성 정의만 모은 부분)에도 `rr:class`로 매핑된 클래스만 포함됩니다([tbox_context.py:119-150](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150)). 덕분에 파트 1에서 경고한 "매핑 없는 개념을 질의해 0건이 조용히 돌아오는 실패"를 원천 차단합니다.

단, MCP(Model Context Protocol)의 `translate_sparql`처럼 SPARQL만 번역해 돌려주는 API에는 작은 구멍이 하나 있습니다. 매핑된 개념 자체가 없으면 `CANNOT_ANSWER`와 빈 SPARQL을 돌려주지만, 매핑된 엔티티에 요청한 속성이나 기간만 없을 때 LLM이 `NOT_ANSWERABLE_FIELD`·`NOT_ANSWERABLE_RANGE` 거절 문구(`SELECT ?answer WHERE { BIND(...) }`)를 쓰면 번역 API가 이를 정상 SPARQL처럼 신뢰도 점수와 함께 통과시킵니다([main.py:895-919](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919)). 답할 수 없으면 빈 SPARQL을 돌려준다는 문서 설명([agent-access.md:268-270](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/agent-access.md#L268-L270))과 달리 호출 측이 `NOT_ANSWERABLE_` 문자열을 한 번 더 검사해야 합니다.

보험사 관계 질문 Q2(기준 청구 `CL00044`, 접수일 `2026-01-14` 앞뒤 365일 이내에 정비업체·손해사정인이 같은 청구)를 Ontop 경로로 풀면 먼저 아래와 같은 SPARQL WHERE 절이 만들어집니다. 표준 SPARQL 1.1 연산자 대응표에는 날짜에 기간(`xsd:duration`)을 더하고 빼는 식이 없으므로([SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping)), 기준일 앞뒤 365일을 상수 날짜로 넣거나 Ontop 확장 함수 `ofn:daysBetween`을 씁니다([Ontop 표준 준수](https://ontop-vkg.org/guide/compliance.html)).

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

Ontop이 이 SPARQL을 R2RML 규칙대로 펼치면 두 청구 패턴은 `claim` 테이블의 자기 조인(`c1`, `c2`)이 되고 정비업체와 손해사정인 패턴은 외래 키 조인이 되어 아래와 비슷한 SQL로 바뀝니다(매핑 규칙에 따라 손으로 정리한 예시이며 실제 Ontop 출력의 별칭 형식은 다릅니다).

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

테이블에 기록된 관계는 빠짐없이 돌아오지만(메모에만 적힌 정비업체 연결은 당연히 빠집니다), 실행기에 숨은 상한이 하나 있습니다. Athena 실행기는 바깥 질의에 LIMIT이 없으면 자동으로 `LIMIT 1000`을 붙이고, 1,000보다 큰 LIMIT은 1,000으로 낮춥니다([athena.py:705-718](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718)). 결과가 잘려도 신뢰도 점수는 그대로 유지되고 `trace`의 `truncated` 값에만 표시되므로([response_assembler.py:552-555](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L552-L555)), 목록 질문을 소비하는 코드는 반드시 `truncated`를 확인해야 합니다.

#### Tier 3, Deep Reasoning, hybrid: 문서와 테이블을 섞을 때 벌어지는 일 (보험 Q3·Q4)

비정형 문서가 섞이는 세 경로는 각각 뚜렷한 함정과 장점이 있습니다.

- Tier 3(`topic_beam`)와 Deep Reasoning: Tier 3 기본 엔진은 렉시컬 그래프 위의 `topic_beam`이고([config.py:113-117](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L113-L117)), Deep Reasoning은 SQL과 문서 검색을 반복하는 에이전트 루프입니다. Deep Reasoning은 시간 예산(배포 기본 110초)이나 단계 한도(기본 5단계, [config.py:521](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L521), [factory.py:78](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/factory.py#L78))가 차면 남은 검색을 건너뛰고 끝나므로, 같은 질문이라도 실행마다 답에 담기는 근거가 달라질 수 있습니다([serve-stack.ts:861-864](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864)).
- 20행 합성 상한의 함정: 두 경로가 공유하는 답 합성기([agentic/\_\_init\_\_.py:7-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/agentic/__init__.py#L7-L8))는 정형 SQL 결과를 기본 20행에서 잘라 LLM에 넘기면서 전체 행 수는 알려 주지 않습니다([synthesizer.py:1418](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418), [composition.py:25-26](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26)). 그래서 SQL이 맞는 행을 모두 가져와도 Q4(올해 사기 의심 청구에서 반복되는 수법)처럼 대상 청구가 많은 질문에서는 앞 20건만 보고 그것이 전부인 것처럼 답을 쓸 수 있습니다. `TIER3_SYNTH_MAX_ROWS`로 상한을 올릴 수는 있지만 답 속 숫자와 행의 대조는 없으므로, 숫자가 중요하면 응답의 `queryUsed` SQL을 다시 실행해 확인합니다.
- hybrid 경로: 파트 1에서 권고한 "엔진이 먼저 후보를 거르고, LLM은 남은 문서만 읽게 하는 순서"에 가장 가까운 경로입니다. 작성기가 열 조건만으로 후보 기록 ID를 뽑는 SQL을 쓰고([engine.py:6-9](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L6-L9)), LLM은 후보마다 문서를 읽어 예/아니오만 답하며 최종 건수는 결정적 코드가 셉니다. 다만 후보 SQL에도 1,000행 상한이 있고 실제 문서 확인은 최대 300개 후보까지만 돌리며, 못 확인한 후보가 남으면 답에 '최소' 표시를 붙입니다([verify.py:37](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L37), [engine.py:153-175](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L153-L175)). 또한 문서로 확인된 후보만 세므로([verify.py:113-125](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/verify.py#L113-L125)), 약관상 보상 여부(Q3)처럼 예/아니오 질문을 라우터가 목록 질문으로 오인하면 건수가 0으로 나올 수 있습니다.

또한 일반 REST 질의는 API Gateway의 29초 통합 시간 제한에 걸리므로, Deep Reasoning이나 hybrid처럼 오래 걸리는 호출은 스트리밍 엔드포인트(SSE)나 MCP로 받아야 합니다([serve.md:117-128](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/serve.md#L117-L128)).

### 답 옆의 두 검사: 런타임 SHACL과 SQL 방화벽·Cedar

COA 서빙 엔진에는 SQL 실행 전후로 두 가지 결정적 검사기가 붙어 있습니다.

첫째는 실행 뒤 결과 행을 검사하는 런타임 SHACL(pyshacl)입니다. 기본 모드는 위반을 표시만 하고 차단 모드(`shaclBlocking`)를 켜면 위반한 행을 응답에서 뺍니다. 그런데 7단계 배포에서 보았듯, 제안 승인 때 만들어진 `shapes.ttl`은 `latest/`로 복사되지 않아 서빙이 읽지 못합니다.

런타임 검사가 실제로 읽는 파일은 Rules 저장소의 게시 함수가 만드는 `latest/constraints_shacl.ttl`과 `latest/rules_shacl.ttl`뿐입니다([rules_store.py:1490-1498](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498)). 규칙을 별도로 게시하기 전까지 검사는 `no_shapes`만 기록하고 행을 그대로 통과시킵니다([orchestrator.py:5212-5213](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L5212-L5213)). 승인 시 제약을 컴파일해 게시한다는 코드 주석([proposals.py:3087-3089](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089))은 실제 동작과 다릅니다.

규칙을 서빙에 올리려면 Rules 저장소의 세 단계를 밟아야 합니다. `POST .../rules/draft`에 영어 한 문장으로 규칙을 보내면 기본 모델 Opus 5.5가 규칙 명세와 SHACL 초안을 돌려주고([rules.smithy:269-275](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L269-L275), [constants.ts:226-236](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/libs/ts-shared/src/constants.ts#L226-L236)), 사람이 확인해 `POST .../rules`로 저장한 뒤([rules.smithy:209](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L209)) `POST .../rules/publish`로 게시하면 코드가 두 SHACL 파일로 컴파일합니다([rules.smithy:519-523](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/models/src/main/smithy/rules.smithy#L519-L523)). 이때 실무에서 부딪히는 제약이 셋 있습니다.

- 규칙은 해당 열이 결과 행에 포함돼 있을 때만 검사하고, 지표 엔진(Tier 1) 답은 아직 검사하지 않습니다. 차단 모드를 켜면 기본 설정(`shacl_block_on_skip`) 때문에 미검사 결과인 지표 답까지 함께 막힙니다.
- 작업량 상한 때문에 교차 필드 규칙 하나는 약 296행까지만 검사합니다([rules.md:150-166](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/rules.md#L150-L166)).
- LLM이 제약을 제안하는 `InferConstraints` 결과를 `UpdateProposal`로 수정하려 하면, 설정 전체를 덮어쓰는 본문이 커지면서 API 앞단 AWS WAF의 8KB 크기 규칙(`SizeRestrictions_BODY`)에 걸려 403 오류로 거부되기 쉽습니다([AWS WAF 기본 규칙 그룹](https://docs.aws.amazon.com/waf/latest/developerguide/aws-managed-rule-groups-baseline.html), [api-stack.ts:823-829](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829), [ontologies.md:1769-1772](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772)). 문서는 요청을 나누라고 적지만 전체 교체 요청은 쪼갤 수 없으므로, 서빙용 제약은 처음부터 Rules 저장소로 관리하는 선택이 현실적입니다(글쓴이의 판단).

둘째는 SQL 실행 전에 도는 SQL 방화벽과 Cedar 정책입니다. `SELECT`만 허용하고 위험한 함수와 테이블 함수를 막는 검사는 항상 작동합니다. 반면 테이블 허용 목록과 열 거부 목록은 사용자 권한 프로필에 해당 항목이 들어 있을 때만 작동하며, 두 목록이 비어 있는 프로필은 제한 없는 권한으로 통과합니다([sql_firewall.py:1052-1079](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079)).

방화벽이 네임스페이스 밖 참조와 `information_schema`까지 막는 이유는 Athena가 공유 런타임 역할로 실행돼 다른 네임스페이스의 Glue 데이터베이스까지 볼 수 있기 때문입니다([sql_firewall.py:1398-1403](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403)). 따라서 권한 검증 테스트는 반드시 테이블·열 제한이 걸린 `data-analyst` 같은 제한된 역할로 직접 수행해야 합니다.

### 문서 경로, MCP 서버, 그리고 월 1,600달러의 유휴 비용

문서 경로는 앞에서 다룬 lexical-graph 파이프라인을 Fargate 작업으로 감싸 실행합니다([sources-stack.ts:2307-2311](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2307-L2311)). 문서마다 Bedrock Guardrails(`ApplyGuardrail`)를 거친 뒤([graph_build.py:2007-2014](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/documents/kg_build/graph_build.py#L2007-L2014)) 추출된 사실은 사람 검토 없이 곧장 Tier 3와 Deep Reasoning의 검색 대상이 됩니다.

에이전트가 붙는 MCP 서버는 `query`, `translate_sparql`, `rag_retrieval`, 지표 읽기 등 도구 15개를 노출하고, 지표 쓰기 도구 5개는 기본으로 꺼 둡니다([server.py:2040-2073](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073)). 눈여겨볼 점은 신원 처리입니다. MCP 서버는 전용 Cognito 클라이언트의 ID 토큰 서명을 AgentCore의 JWT 검사와 별개로 한 번 더 검증하고([claims.py:1-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8)), 사용자의 bearer 토큰을 Context Manager에 그대로 넘깁니다([context_manager.py:107-120](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120)). 에이전트가 자기 권한으로 데이터를 읽지 않으므로 SQL 방화벽과 Cedar 판정은 질문한 사람의 권한으로 내려집니다.

비용 구조는 관리형 서비스와 정반대입니다. 공식 문서에 따르면 기본 구성은 질문을 단 한 건도 받지 않아도 한 달에 약 1,600달러(시간당 약 2.2달러, us-east-1 온디맨드, 2026년 10월 정가 기준)가 나옵니다([getting-started.md:195-197](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197)). 질문당 LLM 호출은 Tier 1 빠른 경로가 0회, Tier 2가 라우터 1회 + 작성 1~2회(Ontop이나 SQL 에이전트 추가 시 증가), Deep Reasoning은 루프 수만큼, hybrid는 후보마다 1회가 더해집니다. 초기 도입 단계에서는 토큰 비용보다 유휴 인프라 비용이 압도적으로 큽니다.

### COA를 실무에 쓸 때의 핵심 정리

COA에서 숫자의 재현성을 보장하는 경로는 거버넌스 지표를 LLM 없이 실행하는 길(빠른 경로, 또는 자리표시자 차원과 `tierOverride: 1`로 고정한 지표)뿐입니다(글쓴이의 판단). Tier 2는 SQL과 결과 행을 돌려주므로 SQL을 사람이나 코드가 검증할 때만 신뢰할 수 있고, 구축 단계에서는 같은 원천의 외래 키(4단계 테이블 승인)와 그라운딩(6단계 제안 승인)이 유일한 사람 관문임을 운영 절차에 못 박아야 합니다. Deep Reasoning과 문서 경로는 근거 탐색에 쓰고, 답 속 숫자는 반드시 `queryUsed` SQL을 재실행해 확인합니다.

## 6. AWS Context: 관리형 컨텍스트 그래프와 '기본 자동 게시' 정책의 실체

COA의 CDK 스택 17개와 월 1,600달러 유휴 비용을 보신 뒤라면 관리형 대안인 AWS Context(2026-12-01 GA)가 매력적으로 보일 수 있습니다. 온톨로지, 에이전트 피드백 학습, Databricks·Snowflake 연결은 미리 보기 상태이며([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)), 리소스 단위인 Agent Context를 계정당 최대 20개까지 만들 수 있습니다. 각 Agent Context 뒤에는 관리형 Neptune Analytics 그래프가 하나씩 붙습니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html)).

코드는 비공개이므로 이 장은 2026년 12월 15일 기준 AWS 사용 설명서와 API 참조를 바탕으로 정리합니다. AWS Context를 도입할 때 절대 놓쳐서는 안 될 두 가지 설계 핵심이 있습니다. 첫째는 **기본 큐레이션 정책이 대부분의 변경을 사람 검토 없이 곧장 게시한다**는 사실이고, 둘째는 질의할 때마다 에이전트(LLM)가 SQL과 답 문장을 직접 쓴다는 구조입니다.

<a href="/assets/images/aws-context-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Context의 데이터 흐름(2026년 12월 기준 문서). Agent Context 안의 쓰기는 모두 변경 세트로 들어오고 큐레이션 정책이 바로 게시할지 사람 검토로 돌릴지 정합니다. 기본 정책에서 사람이 검토하는 것은 그라운딩과 추적 분석 제안입니다. 문서에서 유도한 온톨로지는 변경 세트가 아니라 계정 수준의 초안으로 만들어지며 사람이 게시해야 가져오거나 매핑할 수 있습니다. 질의 시점에는 에이전트(LLM)가 고른 정의로 SQL을 쓰고 코드가 그 SQL을 원천에서 실행하며, LLM이 결과를 마지막으로 바꾸는 곳은 답을 쓰는 단계입니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/aws-context-flow.png" alt="AWS Context의 데이터 흐름도. 구축 시점에는 Glue 수집(코드, LLM 없음), 검증된 쿼리와 데이터 사전 가져오기(처리 방법은 문서에 없음), 온톨로지 가져오기(초안 없이 게시, SHACL은 실행하지 않는 텍스트), 그라운딩 제안(기본 정책에서 14일 뒤 자동 거절), Snowflake와 Databricks의 지표 정의 수집(미리 보기), Bedrock 관리형 지식 베이스 문서의 추출(LLM, 문서 ACL을 노드에 복사)이 변경 세트가 되어 큐레이션 정책을 지난다. 수집, 추출, 가져오기, 엔티티 해소, 직접 수정은 검토 없이 게시되고, 그라운딩과 추적 분석 제안은 검토를 기다린다. 문서에서 온톨로지 유도(미리 보기)는 변경 세트를 거치지 않고 Agent Context 밖의 계정 수준 초안으로 생성돼 사람이 검토해 게시해야 위의 컨텍스트로 가져오거나 매핑할 수 있다. 질의 시점에는 에이전트가 검색하고 정의를 고른 뒤 LLM이 읽기 전용 SQL 하나를 쓰고, 코드가 그 SQL을 원천에서 실행한다. 오류가 나면 SQL을 다시 쓰는 단계로 돌아가고, 마지막에 인용이 붙은 답을 쓴다. 결과마다 50행·20,000자까지 읽는다. Glue 원천에서 properties.sourceQuery의 SQL이 ExecuteSql 규칙(따옴표로 감싼 Glue ARN)을 따르면, 호출하는 쪽이 테이블 목록을 넣어 ExecuteSql로 다시 실행하고 숫자를 대조할 수 있다." />
</a>

### 데이터가 들어오는 두 길: 결정적 카탈로그 수집과 비정형 추출

정형 원천 메타데이터는 LLM 개입 없이 결정적 스키마 수집으로 들어옵니다([추출 비용과 지연](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html)). Glue Data Catalog를 연결할 때는 계정에 자동 검색(auto-discovery)이 켜져 있어야 하며, 지정한 수집 역할로 데이터베이스·테이블·열 이름·타입·설명·파티션 키 여부가 들어옵니다([Glue 테이블과 S3 테이블](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)). Glue 비즈니스 용어집, 계보(lineage), 참조 링크도 함께 복제되며([Glue 비즈니스 컨텍스트](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html)), 노드 타입은 내장 Data 온톨로지(`Concept`, `Metric`, `ValidSql`, `joinsTo`, `declaredJoinsTo`)가 정합니다([Data 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/ontology-data.html)).

정형 수집에서 주의할 점은 세 가지입니다.

- 값·통계·조인 미수집: Glue 카탈로그에 설명이 비어 있으면 그래프도 비어 있고, 외래 키가 없으면 그래프는 조인을 모릅니다. 실제 데이터 행은 옮기지 않고 질의할 때 원천에서 직접 읽습니다.
- 권한 누락 시 조용한 실패: 수집 역할에 `glue:SendMetadata`가 없으면 Glue가 메타데이터를 보내지 않는데도 오류가 나지 않습니다([Glue 테이블과 S3 테이블](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)). 수집 직후 그래프의 테이블 수와 Glue 카탈로그 수를 꼭 맞춰 봐야 합니다.
- 외부 시맨틱 뷰(미리 보기): Snowflake와 Databricks 연결에서는 시맨틱 뷰와 메트릭 뷰의 지표 정의를 들여옵니다. 값이나 실행 결과가 아니라 정의만 들어옵니다([Snowflake Horizon](https://docs.aws.amazon.com/context/latest/userguide/snowflake-horizon.html), [Databricks Unity Catalog](https://docs.aws.amazon.com/context/latest/userguide/databricks-unity-catalog.html)).

비정형 문서는 Bedrock 관리형 지식 베이스를 통해서만 들어옵니다([관리형 지식 베이스 통합](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html)). SharePoint, Confluence, S3를 지식 베이스에 붙이고 `BEDROCK_KNOWLEDGE_BASE` 연결로 매핑하면, AWS Context가 매핑된 온톨로지를 지침 삼아 문서에서 엔티티와 관계를 추출하고 문서의 접근 제어 목록(ACL)을 추출 노드에 복사합니다([비정형 원천](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html), [온톨로지 기반 추출](https://docs.aws.amazon.com/context/latest/userguide/unstructured-ingestion.html)).

다만 SharePoint·OneDrive 커넥터의 문서 단위 ACL 필터에는 공식 문서가 못 박은 경고가 있습니다. 애플리케이션이 넘긴 사용자 신원을 지식 베이스가 검증하지 못하므로 **보안 경계(security boundary)가 아니며 유일한 접근 제어로 쓰면 안 된다**는 주의입니다([SharePoint ACL](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html)).

### 변경 세트와 큐레이션 정책: 무엇이 검토 없이 곧장 게시되나

AWS Context를 Git 저장소에 비유하면, Agent Context 안의 모든 쓰기는 변경 세트(change set)라는 풀 리퀘스트(PR)로 들어옵니다. 각 변경 세트에는 누가 만들었는지(`generatedBy`)와 상태(`PUBLISHED`, `PENDING` 등)가 붙고, 큐레이션 정책(curation policy)이 이를 자동 머지할지, 사람 리뷰를 기다리게 할지, 거절할지 결정합니다([핵심 리소스](https://docs.aws.amazon.com/context/latest/userguide/what-is-key-resources.html)).

문제는 새 Agent Context의 기본 정책이 대부분을 리뷰 없이 바로 게시한다는 사실입니다. 기본 정책이 사람 검토로 돌리는 활동은 온톨로지 그라운딩과 추적 분석 두 가지뿐입니다([검색 지시문](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html)).

| 만든 활동(`generatedBy`) | 무엇을 만드나 | 판단 주체 | 기본 정책 |
|---|---|---|---|
| 수집(`DATA_SOURCE_INGESTION`) | 원천 메타데이터의 DB·테이블·열·용어 노드 | 서비스 코드(결정적) | 바로 게시 |
| 추출(`DATA_SOURCE_EXTRACTION`) | 문서에서 뽑은 엔티티와 관계 | 서비스의 추출 | 바로 게시 |
| 가져오기(`IMPORT_..._TASK`) | 검증된 쿼리, 데이터 사전, 온톨로지 변경 | 서비스 | 바로 게시 |
| 엔티티 해소(`ENTITY_RESOLUTION`) | 여러 원천에 걸친 동일 엔티티 병합 | 백그라운드 작업 | 바로 게시 |
| 그라운딩(`ONTOLOGY_GROUNDING`) | 테이블→클래스, 열→속성 `MAPPED_TO` | 서비스 제안 + 사람 승인 | 검토 대기 |
| 추적 분석(`TRACE_ANALYSIS`) | 에이전트 대화에서 학습한 스킬·지식 | 서비스 제안 + 사람 승인 | 검토 대기 |
| 직접 수정(`DIRECT_MODIFICATION`) | `CreateChangeSet`으로 사람·에이전트가 넣은 변경 | 호출자 | 바로 게시 |

공식 문서도 추출하거나 추론한 변경에는 직접 근거가 없으니 에이전트에게 닿기 전에 검토하라고 권합니다([출처 표시](https://docs.aws.amazon.com/context/latest/userguide/review-confidence-provenance.html)). 그럼에도 기본 정책이 문서 추출과 가져오기를 자동 게시하므로, 두 활동의 구축 시점 경계는 작업의 맨 끝에 놓입니다.

검토 대상을 넓히려면 Cedar 문법의 `forbid` 정책을 직접 만들어 붙여야 합니다. 정책은 노드 타입은 보지 못하고 `generatedBy` 활동 이름만 판별할 수 있어, 지표 노드만 골라 검토하고 싶어도 해당 활동 전체를 검토로 돌려야 합니다. 문서의 `DIRECT_MODIFICATION` 예시 형식에 [GetChangeSet](https://docs.aws.amazon.com/context/latest/APIReference/API_GetChangeSet.html) API 참조의 활동 이름을 넣어 문서 추출과 가져오기를 검토로 돌리면 아래와 같은 정책이 됩니다(문서 Cedar 예시가 하나뿐이므로 다른 활동 이름의 동일 동작은 배포 시 확인 필요).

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

정책을 붙일 때 실수하기 쉬운 규칙이 두 가지 있습니다. 첫째, `CreateCurationPolicy`는 미게시 초안만 만들므로 `CreateCurationPolicyVersion`으로 게시해 `ACTIVE` 상태로 만들어야 효력이 생깁니다. 자동 거절 기한(`autoRejectAfterSeconds`)을 비우면 검토에 걸린 제안은 자동으로 만료되지 않습니다([CreateCurationPolicy](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateCurationPolicy.html)).

둘째, 게시된 정책은 Agent Context를 만들 때 `CreateAgentContext`의 `curationPolicyIds`로 붙이거나 나중에 `AssociateCurationPolicy`로 붙일 수 있습니다. 만들 때 `curationPolicyIds`를 지정하면 기본 정책이 통째로 대체되므로([CreateAgentContext](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html)), 그라운딩과 추적 분석을 검토하는 규칙도 새 정책 목록에 꼭 다시 넣어야 합니다.

### 가져오기(Import), 온톨로지, 그리고 실행되지 않는 SHACL

원천 카탈로그에 없는 업무 지식은 `StartTask`의 세 가지 일회성 가져오기 작업(`IMPORT_ONTOLOGY`, `IMPORT_VERIFIED_QUERIES`, `IMPORT_DATA_DICTIONARY`)으로 올립니다. 데이터 사전과 쿼리 예시는 파일 1~10개(합계 10 MiB 이하)로 올리고 서비스가 원본 파일을 보관하지 않으므로, 원본은 Git에 따로 관리해야 합니다([컨텍스트 사용자 지정](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html)).

- 검증된 쿼리와 데이터 사전: 검증된 쿼리는 분석가가 보증한 질문-SQL 짝으로, 에이전트가 실무 조인과 필터 관행을 배우는 교과서입니다([쿼리 예시 올리기](https://docs.aws.amazon.com/context/latest/userguide/upload-query-examples.html)). 데이터 사전은 열의 의미·허용 값·관계를 담습니다([데이터 사전 올리기](https://docs.aws.amazon.com/context/latest/userguide/upload-data-dictionaries.html)). 요금 페이지에 따르면 컨텍스트의 구축·개선·활용 과정 전반이 파운데이션 모델 위에서 돌며, 기본 정책에서는 가져오기 결과도 검토 없이 바로 게시되므로 완료 직후 변경 세트로 실제 생성된 노드를 확인해야 합니다.
- 지표 컴파일러가 없는 구조: AWS Context에서 지표는 속성이 채워진 그래프 노드일 뿐, 지표 정의로 SQL을 컴파일하는 엔진은 없습니다. 공식 문서에 "지표 공식이나 검증된 쿼리를 쓰인 그대로 사용한다"는 안내가 있지만([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)), 이는 에이전트에게 주는 지침이며 어떤 쿼리를 고를지와 실행할 SQL을 쓰는 주체는 매번 에이전트입니다.
- 온톨로지(미리 보기)와 안내문으로만 쓰이는 SHACL: OWL Turtle 파일(RDFS, SKOS, SHACL, Dublin Core 지원)을 올리면 초안 단계 없이 바로 게시되고 게시본은 수정할 수 없으며, 서비스가 이를 속성 그래프 스키마로 변환합니다([온톨로지 파일 형식](https://docs.aws.amazon.com/context/latest/userguide/ontology-formal-files.html), [수명 주기](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html)). 클래스마다 `customerId`나 `id` 같은 식별 속성이 없으면 서비스가 `id`를 자동 추가하며 이후 변경할 수 없습니다([온톨로지 파일 준비](https://docs.aws.amazon.com/context/latest/userguide/ontology-prepare-file.html)). 반면 문서에서 온톨로지를 유도하면(미리 보기) 변경 세트가 아니라 Agent Context 바깥의 계정 수준 초안으로 생성돼 사람이 검토·게시하고 나서야 쓸 수 있습니다([온톨로지 진입점](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html)).

가장 중요한 차이는 SHACL이 동작하는 방식에 있습니다. AWS Context는 SHACL과 OWL 제약을 코드로 실행하지 않습니다. 질문이 특정 용어를 가리키면 거기에 걸린 셰이프와 상위 클래스 규칙을 평이한 문장으로 풀어 에이전트 프롬프트에 넣어 줄 뿐입니다([사용자 정의 온톨로지 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval-custom-ontology.html)). 최선 노력(best effort) 수준의 안내이므로([업무 규칙](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html)), COA의 런타임 SHACL처럼 결과 행의 규칙 위반을 닫힌 세계에서 잡아내는 용도로는 쓸 수 없습니다.

### 그라운딩 제안과 문서 경로: 14일 기한과 숨은 권한 함정

AWS Context의 그라운딩(grounding)은 Glue 테이블과 열을 사용자가 올린 온톨로지의 클래스와 속성에 잇는 백그라운드 작업입니다(COA의 공개 어휘 연결과 이름만 같습니다). 온톨로지를 Agent Context에 연결하면 자동으로 돌고 카탈로그가 바뀌면 다시 실행됩니다([그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html)).

테이블·온톨로지 쌍마다 클래스와 열 연결을 묶은 제안(proposal)이 최대 하나씩 `PENDING_REVIEW` 상태로 큐레이션 대기열에 쌓입니다. 기본 정책에서는 **14일 안에 검토하지 않으면 자동 거절**되고, 대기열이 가득 차 24시간을 넘기면 남은 테이블은 다음 변경 때까지 건너뜁니다. 엔티티 해소 설정이 켜져 있어야 동작하며 열의 값을 엔티티로 만들지는 않습니다([그라운딩 제안](https://docs.aws.amazon.com/context/latest/userguide/how-suggestions-work.html)). AWS Context 안에서 파트 1의 "사람이 승인한 R2RML 매핑"에 가장 가까운 장치가 바로 이 그라운딩입니다.

문서 경로에서는 권한 누락에 따른 조용한 누락을 조심해야 합니다. 문서를 읽는 역할이나 호출자에게는 `bedrock:Retrieve`와 `bedrock:GetDocumentContent` 두 권한이 모두 필요합니다. 뒤의 권한이 빠지면 해당 지식 베이스의 엔티티가 검색 결과에서 통째로 빠지는데도 API 호출은 오류 없이 성공합니다([접근 제어](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)).

질의할 때 에이전트는 추출된 엔티티뿐 아니라 지식 베이스 원문 구절도 직접 읽습니다([에이전트 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html)). 덕분에 메모에만 적힌 정비업체 연결도 구절을 찾아내면 답할 수는 있지만, 어느 구절을 열지는 에이전트 검색에 달려 있으므로 매번 빠짐없이 찾는다는 보장은 없습니다.

### AgenticRetrieve와 ExecuteSql: 에이전트 질의 흐름과 숫자 검증 패턴

정형 데이터가 필요한 질문이 들어오면 `AgenticRetrieve` 에이전트는 네 단계로 움직입니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)).

1. 질문에 맞는 테이블, 열, 지표, 업무 규칙, 검증된 쿼리, 스킬을 컨텍스트 그래프에서 검색합니다.
2. 찾은 정의를 읽습니다(지표 공식과 검증된 쿼리는 쓰인 그대로 따르도록 지시받습니다).
3. 읽기 전용 SQL 하나를 작성해 원천에서 실행합니다. 오류가 나면 오류 메시지를 읽고 단계 한도 안에서 SQL을 고쳐 재실행합니다.
4. 조회 결과와 사용한 정의를 인용해 최종 답을 작성합니다.

에이전트가 움직이는 울타리(상한)는 아래와 같습니다([검색 한도](https://docs.aws.amazon.com/context/latest/userguide/quotas-and-limits-for-retrieval.html)).

| 상한 항목 | 값 |
|---|---|
| 결과마다 에이전트가 읽는 양 | 50행, 20,000자 |
| 에이전트 단계(`maxIterations`) | 2~50, 기본 30 |
| 가져오는 엔티티 | 최대 1,000개 |
| 시간 예산 | `AgenticRetrieve` 100초, `AgenticRetrieveStream` 300초 뒤 연결 종료 |
| `ExecuteSql` | SQL 1문장(최대 35,000자), 테이블 1~10개, 50,000행·5 MiB, 30초, 계정당 동시 2개 |

50행·20,000자 상한을 꼭 기억해야 합니다. 집계는 SQL이 원천에서 계산하므로 50개 이하 지역의 합계라면 문제가 없지만, 결과 자체가 수백 건짜리 목록 질문(Q2)이라면 에이전트는 앞 50행만 보고 답을 씁니다.

호출 측이 조절할 수 있는 파라미터는 Agent Context ID, 대화 메시지, `maxIterations`, `sessionId`, 추적 저장 여부(`analysisConfiguration.emitTrace`) 다섯 가지뿐입니다. 모델·탐색 깊이·시간 예산은 서비스가 정하며, 이를 직접 제어하려면 자체 에이전트에서 `SearchAgentContext`와 `TraverseAgentContext`를 불러야 합니다([에이전트 검색](https://docs.aws.amazon.com/context/latest/userguide/agentic-retrieval.html)). 참고로 동기 `AgenticRetrieve`는 MCP 도구 `context___AgenticRetrieve`로만 부를 수 있고 SDK·CLI에서는 `AgenticRetrieveStream`을 씁니다. 검색 지시문(retrieval instructions, 1~2,048자)도 변경 세트라 기본 정책에서 바로 게시됩니다.

보험사 Q1 질문의 요청과 응답 뼈대는 이렇습니다([AgenticRetrieve](https://docs.aws.amazon.com/context/latest/APIReference/API_AgenticRetrieve.html), [질문하기](https://docs.aws.amazon.com/context/latest/userguide/ask-a-question-with-agentic-retrieval.html)).

```json
{
  "agentContextId": "ac-1234567890abcdef",
  "messages": [{ "role": "USER", "content": "지난 분기 지역별 지급 보험금 합계" }],
  "retrievalConfiguration": { "maxIterations": 30 },
  "sessionId": "claims-review-001"
}
```

응답은 `answer`, `citations`(답 문자열의 구간과 근거 맥락 ID 연결), `retrievedContext`(`NODE`, `EDGE`, `DOCUMENT` 중 하나)로 돌아오며, 에이전트가 실행한 SQL은 `properties.sourceQuery`에 `AnyValue` 형식(`stringValue`)으로 남습니다([답, 인용, 검색된 맥락 읽기](https://docs.aws.amazon.com/context/latest/userguide/read-the-answer-citations-and-retrieved-context.html), [AnyValue](https://docs.aws.amazon.com/context/latest/APIReference/API_AnyValue.html), [RetrievedContext](https://docs.aws.amazon.com/context/latest/APIReference/API_RetrievedContext.html)). 아래는 `sourceQuery`가 노드에 실린다고 가정한 구조 예시입니다(`…`는 가변 값).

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

실무에서 숫자를 검증하는 핵심 패턴이 여기서 나옵니다. 원천이 Glue Data Catalog라면, 호출 측 코드가 응답의 `sourceQuery`를 꺼내 `ExecuteSql` API로 다시 실행해 타입이 보존된 행을 받은 뒤 에이전트 답 문장의 숫자와 대조할 수 있습니다. 다만 네 가지 조건을 지켜야 합니다([ExecuteSql로 테이블 질의](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html)).

1. `ExecuteSql`은 Glue Data Catalog 연결만 지원합니다. Redshift, RDS, Snowflake, Databricks 원천의 `sourceQuery`는 이 API로 재실행할 수 없습니다.
2. SQL은 `SELECT`나 `WITH` 단일 문장이어야 하며, 테이블 이름은 큰따옴표로 감싼 Glue 테이블 ARN으로 쓰고 식별자도 모두 따옴표로 감싸야 합니다. `sourceQuery`가 이 형식과 다르면 호출 측이 옮겨 써야 합니다.
3. 서비스가 SQL을 파싱해 테이블을 찾지 않으므로, 읽는 테이블 ARN 목록을 호출 측이 직접 넘겨야 합니다.
4. 2026년 12월 15일 기준 테이블 목록 필드 이름이 사용 설명서(`tableArnList`)와 API 참조(`query.sql.tables[].glueTableArn`)에서 서로 다릅니다. 아래 예시는 API 참조를 따랐습니다([ExecuteSql](https://docs.aws.amazon.com/context/latest/APIReference/API_ExecuteSql.html), [SqlQuery](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html), [SqlTableReference](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlTableReference.html)).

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

응답의 `columnMetadata`는 열별 이름·타입·null 허용 여부를 주고, `rows`의 `DECIMAL`과 `DATE` 값은 `stringValue` 문자열로 옵니다. Q1 질문 전체를 다시 요약하면 이렇습니다. 에이전트가 검증된 쿼리를 찾더라도 그것을 쓸지, "지난 분기" 날짜를 어떻게 잡을지는 에이전트가 정합니다. 검증된 쿼리를 실제 참고했는지는 `citations`로 확인하고, 최종 숫자가 맞는지는 Glue 원천에서 `ExecuteSql`로 재실행해 대조합니다.

### MCP 도구 보안과 신원 전달(Trusted Identity Propagation)

AWS Context의 관리형 MCP 엔드포인트(`https://context-mcp.<region>.api.aws/mcp`)는 SigV4로 서명합니다. 여기서 클라이언트 구현자가 자주 빠지는 함정이 있습니다. `tools/list`가 이름순으로 페이지를 나눠 돌려주는데, 첫 페이지의 네 개 도구가 `AcceptCurationProposal`, `AgenticRetrieve`, `AgenticRetrieveStream`, `CreateChangeSet`입니다([MCP 서버](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html)).

페이지 커서를 끝까지 따라가지 않는 클라이언트는 `AgenticRetrieve` 외의 검색·탐색·SQL 도구는 못 받으면서 쓰기 도구 두 개는 첫 페이지에서 바로 받게 됩니다. 더구나 `CreateChangeSet`은 기본 정책에서 바로 게시되므로, 에이전트가 실수로 적은 문장 하나가 조직 전체 에이전트가 읽는 지식이 될 수 있습니다.

해결책은 IAM 권한 분리입니다. 엔드포인트 진입 권한(`context-mcp:InvokeMcp`)을 확인한 뒤 서버가 도구마다 개별 `context:` 권한을 다시 검사하므로, 에이전트 역할에는 검색 작업 다섯 개만 주고 변경 세트 생성과 제안 승인은 큐레이터 역할로 분리해야 합니다([MCP 인증과 신원](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)).

데이터 접근 신원 모델도 연결을 처음 만들 때 결정되며 **나중에 바꿀 수 없습니다**([Glue 테이블과 S3 테이블](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)).

- 호출자 자격 증명(기본): 데이터 접근 역할을 비워 두면 호출자 자신의 IAM과 Lake Formation 권한으로 원천을 읽습니다.
- 데이터 접근 역할: 연결에 역할을 지정하면 모든 호출자에게 그 역할 권한으로 읽습니다. 앱 역할처럼 최종 사용자 신원이 없는 호출자에는 모두 같은 데이터가 돌아가므로 권한 범위를 좁혀 둬야 합니다([접근 제어](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)).

두 방식 모두 도구 인자로 다른 사용자를 넘길 수는 없으며, 최종 사용자별 데이터 권한을 적용하려면 IAM Identity Center의 trusted identity propagation(TIP) 세션으로 서명해야 합니다. 신원을 원천에 전달하지 못하면 에이전트 검색은 그 원천을 건너뛰고 답에 사유를 적으며, `ExecuteSql`은 아예 실패합니다. 이전 방식(legacy) TIP를 쓰는 환경에서는 데이터 접근 역할 신뢰 정책에 `sts:SetContext`가 필요하고, 역할 없는 연결은 Glue 테이블을 읽지 못합니다. 또한 `AgenticRetrieve`의 피드백용 추적(trace)도 사용자 신원이 있어야만 기록됩니다([추적 분석 동작](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html)).

### 요금, 리전, 미공개 영역, 그리고 파트 1 기준 평가

- 요금과 리전: 에이전트 작업(검색·탐색·피드백 등)은 agent unit당 0.04달러이고, Glue 같은 AWS 정형 원천은 그래프 생성·저장이 무료이며 외부 원천은 메모리 저장에 GB-월당 5달러가 듭니다([요금](https://aws.amazon.com/data/context/pricing/)). 피드백 학습(미리 보기)은 세션 5개 이상을 묶어 검토 대기 제안을 내며, 온톨로지·정책·연결 매핑의 내보내기·가져오기 기능은 아직 없습니다([승격과 내보내기](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html)). 지원 리전은 버지니아 북부(`us-east-1`), 오리건(`us-west-2`), 아일랜드(`eu-west-1`) 세 곳입니다([리전](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html)).
- 문서에 공개되지 않은 다섯 가지도 남아 있습니다. 가져오기 작업이 파일에서 `Metric`·`Concept`·`joinsTo` 노드를 만드는 내부 방식, 게시 시 OWL을 속성 그래프 스키마로 변환하는 방식, 그라운딩 매칭 알고리즘과 신뢰도 기준, 에이전트의 내부 모델과 검색 알고리즘, 문서 추출 소요 시간·단가와 작업당 agent unit 소비량·가져오기·그라운딩의 단가입니다.
- 파트 1 기준 평가: 검증된 지식으로 믿을 수 있는 것은 Glue에서 결정적으로 옮긴 스키마, 사람이 올린 검증된 쿼리, 사람이 승인한 그라운딩 연결 세 가지입니다. 가져오기 생성 노드, 엔티티 해소 병합, 문서 추출 엔티티는 기본 정책에서 검토 없이 들어가므로 검증되지 않은 추출입니다. 숫자가 중요하면 검증된 쿼리를 올리고 Glue 원천에서 `sourceQuery`를 `ExecuteSql`로 재실행해 대조하며, 50행 상한에 걸리는 목록 질문과 문서 구절 누락은 별도로 검증해야 합니다.

## 7. 고르는 기준과 도입 순서: 질문·신원·리전으로 좁히기

지금까지 다섯 가지 구성요소의 속을 모두 열어 보았습니다. 이제 실제 프로젝트에서 어떤 조합을 골라야 하는지 질문 유형(Q1~Q4) → 신원 전달 → 서울 리전과 비용 세 관문으로 좁혀 보겠습니다.

### 질문 유형별(Q1~Q4) 필요한 보장과 맞는 AWS 구성

2026년 12월 15일 기준 문서와 고정 커밋 코드로 확인한 결과, 보험사 네 가지 질문에 대해 각 도구가 어디까지 보장해 주고 어디에 빈틈이 남는지 한 표로 정리했습니다.

| 질문 유형(보험 예제) | 필요한 보장 | 가장 맞는 AWS 구성 | 설계상 남는 빈틈 |
|---|---|---|---|
| 집계 Q1 (지역별 지급 보험금) | 사람이 정한 지표를 엔진이 계산 | COA 거버넌스 지표, Redshift 위의 dbt MetricFlow입니다. 가까운 관리형 대안은 AWS Context 검증된 쿼리입니다. | COA는 빠른 경로 또는 차원+`tierOverride: 1` 고정 시에만 무-LLM으로 실행됩니다. AWS Context는 쿼리 선택과 SQL 작성이 에이전트 몫입니다. Bedrock KB 정형 검색은 매번 SQL을 새로 씁니다. |
| 관계 Q2 (같은 정비업체·손해사정인 청구) | 외래 키로 이은 행을 빠짐없이 수집 | 사람이 외래 키를 승인한 매핑(COA R2RML+Ontop), 또는 고정 SQL | COA는 같은 원천의 AI 추론 외래 키가 테이블 승인 시 함께 통과하므로 별도 거절이 필요합니다. AWS Context 가져오기 조인은 검토 없이 게시됩니다. 메모 전용 연결을 검토된 엣지로 만드는 관리형 기능은 없습니다. |
| 규칙 판정 Q3 (약관상 보상 여부) | 데이터로 판가름나는 조건은 결정적 검사 | SQL, 또는 결과 행에 적용하는 SHACL(COA Rules 저장소 게시 규칙) | AWS Context에서 SHACL은 에이전트 안내문일 뿐 실행되지 않습니다. 약관 해석이 필요한 사유는 사람 판단이 필요합니다. |
| 전체 요약 Q4 (반복되는 사기 수법) | 대상 집합을 엔진이 먼저 좁힌 뒤 요약 | SQL로 대상을 먼저 거르고, 승인된 수법 목록으로 LLM이 라벨링한 뒤 사람 감사 + SQL 집계 | 답 합성 LLM의 행 상한(AWS Context 50행, COA 기본 20행)과 순위 기반 문서 맥락·SQL 필터 대상 집합의 범위 불일치 |

네 유형 가운데 제품 기능 하나로 깔끔하게 닫히는 것은 집계(Q1)뿐이며, 그마저도 지표를 고정 경로로 묶었을 때 이야기입니다. 관계(Q2)의 메모 전용 연결이나 전체 요약(Q4)은 문서에서 연결·라벨을 뽑아 사람 검토를 거쳐 테이블로 적재하는 별도 파이프라인이 필요합니다.

### 신원 전달, 서울 리전, 비용 단위를 한눈에 비교하기

| 구성요소 | 최종 사용자 신원 전달 | 서울 리전(2026-12-15) | 주요 비용 단위 |
|---|---|---|---|
| Neptune Database | IAM 단위가 클러스터 | 지원 | 인스턴스 시간(`db.r8g.large` 월 약 200달러, us-east-1) |
| Neptune Analytics | IAM 단위가 그래프 | 지원 | m-NCU 시간(최소 16), Graph Sessions는 s-NCU 초 단위 |
| Bedrock KB GraphRAG | KB 서비스 역할(공유) | 미지원(7개 리전) | Neptune Analytics 그래프 + 모델 호출 |
| Bedrock KB 정형 검색 | KB당 단일 인증 수단(공유) | 지원(교차 리전 추론 자동 적용) | SQL 생성 요청 건당([Bedrock 요금](https://aws.amazon.com/bedrock/pricing/)) |
| graphrag-toolkit | 앱 역할(테넌트 라벨은 접근 경계 아님) | 저장소·모델 리전 따름 | 모델 토큰 + 저장소 |
| COA | Cognito ID 토큰을 Context Manager까지 전달(Athena는 공유 런타임 역할) | 직접 배포(사용 서비스·모델 리전) | 배포 리소스 시간 요금(유휴 월 약 1,600달러) + 모델 토큰 |
| AWS Context | TIP 세션 시 엔진까지 전달(미사용 시 호출자 또는 데이터 접근 역할) | 미지원(3개 리전) | agent unit당 0.04달러(Glue 그래프 무료) |

*표의 근거는 각 구성요소 설명에 인용한 공식 문서와 코드이며, Neptune 두 엔진의 서울 지원은 AWS 리전별 API 목록(`CreateDBCluster`, `CreateGraph`)을 확인했습니다.*

권한 설계에서 가장 헷갈리기 쉬운 "질문한 사람의 신원이 엔진까지 닿는가?"를 그림 한 장으로 비교했습니다. 지급 테이블 조회 권한이 없는 영업 사원이 에이전트에게 지급 보험금을 물었을 때, 경로에 따라 완전히 다른 결과가 나옵니다.

<a href="/assets/images/identity-path.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 질문한 사람의 신원이 어디까지 전달되느냐에 따라 결과가 달라집니다(문서와 코드로 본 설계의 도식). COA는 사용자의 ID 토큰으로 시맨틱 레이어(SQL 방화벽과 Cedar)에서 판정한 뒤 Athena를 공유 런타임 역할로 실행하므로, 이 검사는 레이어를 거치는 질의만 막습니다. AWS Context를 TIP 세션으로 부르면 엔진이 사용자 권한을 적용하므로 원시 SQL도 막힙니다. 파란 상자는 COA 코드, 점선 상자는 AWS 문서에서 확인한 내용입니다. 그림 속 표기는 영어입니다">
  <img src="/assets/images/identity-path.png" alt="지급 테이블 권한이 없는 영업 사용자의 같은 질문을 두 경로로 비교한 도식. 왼쪽 공유 서비스 역할 경로에서는 엔진이 누가 물었는지 모른 채 행을 돌려준다. Bedrock KB 정형 검색과, 사용자 신원 없이 앱 역할로 호출한 AWS Context가 여기에 해당한다. 오른쪽 사용자 신원 전달 경로는 두 갈래다. COA 갈래에서는 MCP 서버가 Cognito ID 토큰을 확인해 Context Manager로 넘기고, SQL 방화벽과 Cedar가 사용자 권한으로 질의를 막는다. 통과한 SQL은 Athena가 공유 런타임 역할로 실행하므로, 레이어를 우회한 SQL은 검사받지 않는다. AWS Context 갈래에서는 IAM Identity Center의 trusted identity propagation 세션으로 서명하면 Lake Formation이나 웨어하우스가 사용자 권한을 적용해, 원시 SQL도 같은 검사에서 막힌다." />
</a>

왼쪽(Bedrock KB 정형 검색, 앱 역할로 호출한 AWS Context)은 엔진이 공유 역할만 보므로 영업 사원에게도 지급 행이 그대로 나갑니다. 오른쪽에서도 COA와 AWS Context의 방어 위치가 다릅니다. COA는 시맨틱 레이어(SQL 방화벽·Cedar)에서 Cognito ID 토큰으로 막아 주지만 Athena는 공유 런타임 역할로 실행되므로([sql_firewall.py:1398-1403](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1398-L1403)), 시맨틱 레이어를 우회한 직접 SQL은 막지 못합니다. 반면 AWS Context를 TIP 세션으로 호출하면 Lake Formation이나 웨어하우스 엔진이 직접 사용자 권한을 검사하므로 원시 SQL까지 차단됩니다. 나머지 구성요소에서는 사용자 신원이 엔진까지 가지 않으며, graphrag-toolkit의 테넌트 라벨도 접근 제어가 아닙니다([tenant_id.py:74-88](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88)).

쓰기 차단 역시 프롬프트가 아니라 IAM과 서버 설정에 둡니다. AWS Context는 에이전트 역할에 검색 작업 5개만 주고, COA는 지표 쓰기 도구를 기본 비활성화합니다. BYOKG-RAG의 키워드 필터는 다층 방어 보조 수단일 뿐이며([README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L99-L101)), Neptune은 질의 API에 읽기 전용 플래그가 없으므로 IAM 정책에 `ReadDataViaQuery`와 `GetGraphSummary`(Neptune Analytics는 `GetGraph`)만 허용하고 `WriteDataViaQuery`·`DeleteDataViaQuery`를 빼야 합니다([IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html), [Neptune Analytics 서비스 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html)).

데이터 위치와 서울 리전도 실무에서 중요한 분기점입니다. 2026년 12월 15일 기준 서울에서 쓸 수 있는 구성요소는 Neptune Database, Neptune Analytics, Glue Data Catalog 비즈니스 컨텍스트([리전](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html)), Bedrock KB 정형 검색(단, 프롬프트가 국외 교차 리전 추론으로 처리될 수 있음)입니다. AWS Quick은 서울에서 돌지만 에이전트 기능은 꺼져 있고 Generative BI만 제공됩니다([Quick 리전](https://docs.aws.amazon.com/quick/latest/userguide/regions.html)).

직접 배포하는 오픈 소스 구성요소도 설정 파일의 모델 ID 접두사(`us.`, `global.` 등 추론 프로파일)를 확인해야 추론 리전을 알 수 있습니다. 한국 리전 안에서 데이터와 추론을 완결해야 한다면 Glue 용어집으로 용어를 관리하고, 지표 계층과 문서 그래프는 서울 지원 서비스·모델로 직접 구성해야 합니다.

### COA vs AWS Context: 같은 판단, 다른 위치

실무 팀이 가장 많이 비교하는 두 후보를 나란히 놓으면 성격 차이가 선명해집니다.

| 설계 항목 | COA | AWS Context |
|---|---|---|
| 테이블-개념 연결 | 승인된 카탈로그에서 코드가 R2RML 매핑 생성 | 그라운딩 제안을 사람이 테이블마다 승인(14일 기한) |
| 조인 관리 | LLM 초안을 담당자가 테이블과 함께 승인 | 가져오기 작업이 더하는 조인은 기본 정책에서 검토 없이 게시 |
| 지표 실행 | 빠른 경로 또는 `tierOverride`+차원으로 고정 시 무-LLM 실행 | 검증된 쿼리 선택과 실행 SQL 작성 모두 에이전트 몫 |
| 운영과 비용 | CDK 스택 17개 직접 운영, 유휴 월 약 1,600달러(us-east-1, 2026-10 정가) | 관리형, agent unit 과금, 3개 리전, 온톨로지·피드백 미리 보기 |

두 도구 사이의 선택 기준은 세 가지로 압축됩니다(글쓴이의 판단).

- AWS Context로 시작할 때: 데이터를 버지니아 북부·오리건·아일랜드에 둘 수 있고, Glue 카탈로그와 용어집이 이미 정리돼 있으며, 별도 인프라 운영 인력이 없을 때입니다. 숫자 질문은 검증된 쿼리로 올리고 Glue 원천이며 `sourceQuery`를 `ExecuteSql` 형식으로 옮길 수 있으면 재실행해 대조하는 코드를 호출 측에 붙입니다. 검토 인력이 있다면 가져오기와 문서 추출을 사람 검토로 돌리는 큐레이션 정책을 생성 시점부터 적용합니다(`curationPolicyIds` 지정 시 기본 정책의 그라운딩·추적 분석 규칙도 함께 포함).
- COA로 시작할 때: 핵심 지표를 LLM 없이 엔진이 결정적으로 실행해야 하거나, 결과 행마다 런타임 SHACL 규칙 검사가 필요하거나, OWL·R2RML·SHACL을 표준 파일로 소유해야 할 때입니다. CDK 스택 17개 운영 인력과 유휴 비용을 감당할 수 있어야 합니다.
- 서울 리전 완결이 필수일 때: AWS Context와 Bedrock KB GraphRAG는 후보에서 빠집니다.

또한 **한쪽으로 갔다가 다른 쪽으로 갈아타기는 어렵습니다**. AWS Context는 OWL Turtle 파일을 받으므로 COA의 `ontology.ttl`은 올릴 수 있지만 R2RML 매핑을 받는 API가 없고, COA가 Ossie로 내보낸 지표를 AWS Context에 올리는 경로는 사용 설명서에 없으며, SHACL도 안내문으로만 쓰입니다. 반대로 AWS Context에서 COA로 내보내는 기능도 없습니다.

### 우리 보험사라면 어떤 순서로 도입할까

특정 제품부터 통째로 도입하려 하면 시간과 비용이 금방 커집니다. 가장 안전한 순서는 **숫자 질문 하나를 고정 질의로 만들고, 답 속 숫자를 결과 행과 대조하는 검증 코드부터 세우는 것**입니다.

1. 1단계(지급 보험금 합계 Q1을 고정 지표로): COA라면 현업이 자주 쓰는 표현을 동의어로 넉넉히 넣고, 지역별 묶음은 지표 SQL에, 분기는 `:start_date`·`:end_date` 자리표시자로 선언해 `options.dimensions`와 `tierOverride: 1`로 호출합니다. AWS Context라면 검증된 쿼리로 올리고 직후 변경 세트를 확인하며, 호출 측에 `ExecuteSql` 숫자 대조 로직을 붙입니다.
2. 2단계(관계 질문 Q2의 테이블 경로 먼저 열기): 외래 키를 사람이 승인한 R2RML+Ontop이나 고정 SQL로 테이블에 기록된 관계부터 빠짐없이 뽑습니다(COA라면 1,000행 상한과 `truncated` 확인). 메모에만 적힌 정비업체 연결은 파트 1의 절차대로 메모에서 추출해 출처와 함께 연결 테이블에 적재하고 사람 검토를 거친 뒤 같은 SQL로 합칩니다.
3. 3단계(규칙 판정 Q3을 결정적 검사와 사람 판단으로 분리): 보험기간처럼 데이터로 판정되는 조건은 SQL이나 런타임 SHACL(COA Rules 저장소 게시)로 결정적으로 처리하고, 경주·고의처럼 약관 해석이 필요한 사유는 검색 근거를 붙여 담당자에게 넘깁니다.
4. 4단계(전체 요약 Q4 문서 경로 붙이기): SQL로 대상 청구를 먼저 좁힌 뒤 승인된 수법 분류 목록으로 LLM이 메모별 라벨을 달고, 사람이 표본 감사한 결과를 SQL로 집계합니다.

### 2027년 상반기에 다시 확인할 변화 지점

이 영역의 AWS 서비스는 빠르게 바뀌고 있으므로 2027년 상반기에는 아래 세 항목을 다시 확인해야 합니다.

- AWS Context: 아시아 태평양(서울 포함) 리전 확장, 온톨로지와 피드백 학습의 GA 전환, 가져오기 작업 생성 노드의 문서화, 문서 추출 단가 공개, 환경 간 내보내기·가져오기 지원.
- COA: 제안 단계 SHACL이 런타임 `latest/`까지 이어지는지 여부, 같은 원천의 외래 키마다 개별 승인 관문이 생기는지 여부.
- Bedrock Knowledge Bases: GraphRAG의 서울 지원과 추출 커스터마이징 옵션, 정형 검색의 서울 지역 한정 교차 리전 추론 지원 여부.

## 8. 결론: 도구보다 먼저 고정해야 할 것

2026년 12월 15일 기준으로 AWS의 그래프·시맨틱 도구를 모두 펼쳐 보았을 때, 숫자의 재현성을 구조적으로 보장하는 길은 하나뿐입니다. 사람이 고정해 둔 질의를 엔진이 그대로 실행하는 경로입니다. Redshift 위의 dbt MetricFlow나 자리표시자 차원과 `tierOverride`를 붙여 실행하는 COA의 거버넌스 지표가 여기 해당합니다. 그 결과조차 LLM이 자연어 문장으로 옮기는 순간 숫자가 바뀔 수 있으므로, 호출 측 코드로 답 속 숫자를 결과 행이나 `ExecuteSql` 재실행 결과와 대조해야 합니다.

공식 문서와 고정한 커밋의 코드만으로는 닫히지 않는 영역도 분명히 남습니다. AWS Context의 가져오기·그라운딩 내부 구현과 문서 추출 단가, Bedrock KB 정형 검색의 SQL 생성 모델과 서울 교차 리전 추론 해제 방법은 아직 공개돼 있지 않습니다. 반대로 COA는 코드로 끝까지 투명하게 추적할 수 있지만 CDK 스택 17개 운영과 월 약 1,600달러의 유휴 비용을 팀이 직접 감당해야 합니다.

실무의 출발선은 세 방향으로 정리됩니다. 정확한 숫자 보고와 집계가 핵심이고 인프라 부담을 줄이려면 Redshift 위의 dbt MetricFlow나 고정 SQL API부터 세웁니다. OWL·R2RML·SHACL 표준 파일과 런타임 행 검증, 무-LLM 지표 실행이 필요하고 운영 인력이 있다면 COA를 검토합니다.

반면 북미·유럽 리전을 쓸 수 있고 Glue 카탈로그와 용어집을 중심으로 관리형 에이전트 컨텍스트를 빠르게 붙이려면 AWS Context로 시작합니다. 이때 핵심 지표는 검증된 쿼리로 올리고 가져오기·문서 추출을 사람 검토로 돌리는 큐레이션 정책을 처음부터 함께 둡니다. 어느 길을 택하든 문서 그래프는 메모 전용 연결을 따로 뽑아 사람이 검토할 준비가 됐을 때 붙여도 늦지 않습니다.

## 참고문헌

### 1. AWS의 다섯 도구를 한눈에 보는 지도: 네 계층과 두 경계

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

### 2. Amazon Neptune: 모든 그래프의 바닥이자 네 가지 설계 제약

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

### 3. Amazon Bedrock Knowledge Bases: 운영은 쉽지만 바꿀 수 없는 LLM의 자리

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

### 4. graphrag-toolkit: 문장 단위 렉시컬 그래프와 BYOKG-RAG의 내부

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

### 5. Context Ontology Accelerator(COA): 테이블에서 답까지 여덟 단계 해부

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

### 6. AWS Context: 관리형 컨텍스트 그래프와 '기본 자동 게시' 정책의 실체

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

### 7. 고르는 기준과 도입 순서: 질문·신원·리전으로 좁히기

- [Amazon Bedrock Pricing](https://aws.amazon.com/bedrock/pricing/) — AWS
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py (commit 6e71a3e, lines 74–88)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/README.md (commit a241fb7, lines 99–101)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L99-L101) — GitHub
- [Supported AWS Regions for discovery and business context - AWS Glue](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html) — AWS 문서
- [Regions and IP ranges for AWS Quick - AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/regions.html) — AWS 문서
