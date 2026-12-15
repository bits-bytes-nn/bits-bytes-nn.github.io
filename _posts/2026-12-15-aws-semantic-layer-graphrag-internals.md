---
layout: post
title: "AWS에서 온톨로지·GraphRAG·시맨틱 레이어는 어떻게 돌아가는가: Neptune부터 COA, AWS Context까지"
seo_title: "AWS의 온톨로지·GraphRAG·시맨틱 레이어 내부 구조"
description: >-
  같은 합성 보험 데이터를 COA, AWS Context, unified-kg-rag에 넣고 Q1~Q4를 돌려, 데이터가 어디서 LLM을
  거치고 어디서 결정적으로 처리되는지 코드와 실행 결과로 따라갑니다. Neptune과 Bedrock Knowledge Bases의 제약도 정리합니다.
date: 2026-12-15 12:00:00
categories: ["Tech Guides", "Data-Architecture"]
tags: ["Semantic-Layer", "GraphRAG", "Knowledge-Graph", "Ontology", "Amazon-Neptune", "Amazon-Bedrock", "AI-Ready-Data"]
cover: /assets/images/data-architecture.jpg
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 실습은 공개된 서비스와 오픈 소스 코드로 2026년 12월 14~15일에 했고, 제품 사실은 2026년 12월 15일 기준입니다.*

## TL;DR

- 1부의 보험 데이터로 COA(Context Ontology Accelerator) v0.4.0, AWS Context, unified-kg-rag 0.4.0에 지역별 지급액(Q1), 관련 청구(Q2), 보상 여부(Q3), 반복되는 사기 수법(Q4)을 물었습니다.
- 전체 데이터를 대상으로 한 숫자와 청구 목록 가운데 맞은 것은 모두 엔진이 계산한 값이었습니다. AWS Context가 Q4에서 청구 번호까지 맞힌 것은 넣은 문서 112개에 든 사기 의심 청구가 에이전트가 읽은 50행 안에 모두 있었기 때문으로 보입니다(추정).
- COA에 등록한 지표로 물은 Q1은 LLM을 부르지 않고 7개 지역을 모두 맞혔습니다(문서 색인 전 실행). 등록한 동의어와 다른 표현으로 묻자 LLM이 쓴 SQL이 사고일로 기간을 걸어 모두 틀렸고, Q2에서는 COA의 에이전트 경로(Deep Reasoning)가 맞는 SQL 결과를 받고도 20건이라고 답했습니다.
- Q2에는 정비업체 연결이 메모에만 있는 청구가 9건 있습니다. COA에서는 `CL00023`의 연결이 그래프에 들어 있었는데도 어떤 검색 경로도 이 9건을 꺼내지 못했고, unified-kg-rag도 한 번에 최대 3건만 찾았습니다.
- 구축 단계에서 COA는 LLM이 쓴 키와 설명을 담당자가 승인해야 반영합니다. AWS Context는 사람이 올린 검증된 쿼리(질문과 SQL의 짝)에서 뽑은 지표·조인과 데이터 사전에서 뽑은 설명·개념을 검토 없이 반영했습니다. 같은 문서 1,351개를 색인하는 데 COA는 1시간 49분, unified-kg-rag는 22분이 걸렸습니다(설정과 모델이 달라 직접 비교는 아닙니다).

## 1. 네 계층과 두 경계로 본 AWS 구성요소

AWS에서 업무 의미를 다루는 구성요소는 저장소, 문서 그래프, 정형 의미, 컨텍스트 그래프 네 계층으로 나뉩니다. 구성요소마다 구축 단계와 질의 단계에서 LLM이 결과를 바꾸는 위치가 다릅니다. 먼저 같은 보험 데이터를 세 구현에 넣어 본 결과를 보이고, 그 결과를 네 계층의 지도에 놓습니다.

용어와 기준은 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법](https://bits-bytes-nn.github.io/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서 정한 것을 그대로 씁니다.

### 먼저 정해 두는 용어

- **구축 시점 경계**: 지식을 만드는 과정에서 LLM이 마지막으로 판단하는 지점입니다. 그 뒤에는 결정적 코드나 기록으로 남는 사람의 승인만 결과를 바꿉니다.
- **질의 시점 경계**: 질문에 답하는 과정에서 LLM의 판단이 답의 숫자, 목록, 판정, 근거를 마지막으로 바꿀 수 있는 지점입니다. 1부와 같이 이 지점의 위치와, 그 지점에서 LLM이 무엇을 고르는지를 함께 봅니다.
- **NL→SQL**: LLM이 자연어 질문을 SQL로 바꾸는 방식입니다.
- **거버넌스 지표**: COA에 이름, 동의어, SQL로 등록해 두는 지표입니다. 질문이 이름이나 동의어와 맞으면(글자가 정확히 같지 않으면 문자열 유사도 0.88 이상) 코드가 지표를 찾아 저장한 SQL을 그대로 실행합니다([metric_resolver.py:362](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362)).
- **Tier 1~3과 Deep Reasoning**: COA가 질문을 보내는 경로입니다. Tier 1은 거버넌스 지표를 실행하고, Tier 2는 LLM이 SQL이나 SPARQL을 쓰는 정형 질의이며, Tier 3는 문서에서 뽑은 그래프를 검색합니다. Deep Reasoning은 SQL과 문서 검색을 반복하는 에이전트 루프입니다. 어느 경로로 갈지는 COA의 라우터 LLM이 정하고, 지표는 이름과 동의어를 맞춰 보는 코드가 찾습니다. 지표가 하나로 확실히 맞고 관련 문서가 없으면 라우터 LLM도 건너뜁니다(빠른 경로).
- **hybrid**: 정형 데이터와 문서가 모두 필요한 건수·목록 질문에 쓰는 COA의 다섯 번째 경로입니다. LLM이 후보 SQL을 쓰고 후보마다 문서를 읽어 조건을 예/아니오로 확인하면, 확인된 것만 코드가 셉니다.
- **Ontop**: SPARQL 질의를 R2RML 매핑에 따라 SQL로 바꾸는 오픈 소스 엔진입니다. 1부에서 본 OBDA(온톨로지 기반 데이터 접근)를 구현하며, COA가 씁니다.

### 1부와 같은 합성 데이터와 세 번의 실습

실습 데이터는 1부의 가상 자동차 보험사 예제를 그대로 만든 합성 데이터입니다. 테이블 여덟 개의 행 수는 `customer` 500, `agent` 20, `repair_shop` 30, `adjuster` 12, `policy` 800, `coverage` 2,099, `claim` 1,200, `payment` 572이고, Glue Data Catalog에 Parquet로 올렸으며 기본 키와 외래 키는 선언하지 않았습니다. 문서는 한국어 Markdown 1,351개로, 손해사정 메모 1,200개, 사고 보고서 150개, 보통약관 1개입니다. 정답은 데이터를 만들 때 함께 기록했습니다. Q2에는 테이블로 찾을 수 있는 청구 47건과 정비업체 연결이 메모에만 있는 청구 9건을 심었고, Q4에는 2026년 사기 의심 청구 116건에 수법 세 가지(부품 과다 청구 36건, 허위 렌트 기간 47건, 고의 후미 추돌 33건)를 심었습니다. 이 글의 모든 실행 결과는 이 데이터에서 나왔고, 이후로는 합성 데이터라고 따로 적지 않습니다.

실습은 2026년 12월 14~15일에 세 번 했습니다.

- COA v0.4.0: AWS가 Apache-2.0으로 공개한 [Context Ontology Accelerator](https://github.com/aws/context-ontology-accelerator)(커밋 9318d98)는 테이블에서 OWL 온톨로지, R2RML 매핑, SHACL 셰이프를 만들고 질문을 지표, SQL·SPARQL, 문서 그래프 검색으로 나눠 보내는 오픈 소스 구현입니다. us-east-1에 배포하고 테이블과 문서 전체를 넣었습니다.
- AWS Context: 카탈로그 메타데이터, 검증된 쿼리, 온톨로지와 문서의 메타데이터를 한 그래프에 모아 에이전트가 검색하게 하는 관리형 서비스(2026-12-01 GA)이고, us-east-1에서 썼습니다. 검증된 쿼리(verified query)는 사람이 올리는 질문과 SQL의 짝으로, 에이전트가 고르면 SQL이 그대로 실행됩니다. 테이블은 Glue 연결로 넣었고, 문서는 Bedrock 관리형 지식 베이스를 거쳐 112개(약관과 `CL00001`~`CL00099`의 메모·보고서)만 넣었습니다. 계정의 IAM Identity Center 세션이 거부돼 최종 사용자 신원 없이 IAM 역할로 호출했습니다.
- unified-kg-rag 0.4.0: AWS Labs의 [unified-kg-rag-on-aws](https://github.com/awslabs/unified-kg-rag-on-aws)(태그 v0.4.0, 커밋 7aa82d9)는 1부에서 본 GraphRAG 방법들을 한 저장소 위에 다시 구현한 오픈 소스입니다. 검색 방법 `local`과 `global`은 Microsoft GraphRAG, `mix`는 LightRAG, `ppr`은 HippoRAG 2, `tree`는 RAPTOR를 따르고, `auto`는 LLM 라우터가 방법을 고릅니다. 로컬에서 돌리고 모델만 Bedrock으로 불렀습니다. 문서 1,351개만 색인하므로 테이블이 필요한 Q1은 묻지 않았습니다.

### 세 구현의 Q1~Q4 결과

질문 문장은 구현마다 조금씩 달랐습니다. 실제로 보낸 문장은 다음과 같습니다.

| 질문 | COA v0.4.0 | AWS Context | unified-kg-rag 0.4.0 |
|---|---|---|---|
| Q1 | 지난 분기(2026년 3분기) 지역별 지급 보험금 합계. 바꿔 물은 문장은 "2026년 7~9월 사고 지역별로 보험금이 얼마나 지급됐나" | 2026년 3분기 지역별 지급 보험금 합계는? | 묻지 않음 |
| Q2 | CL00044와 정비업체·손해사정인이 같고 접수일 차이가 365일 이내인 청구 | 이 청구(CL00044)와 같은 정비업체·손해사정인을 거친 청구 중 1년 안에 다시 청구된 건은? | Q2a: CL00044와 정비업체·손해사정인이 같고 접수일 차이 365일 이내인 다른 청구는? Q2b: 메모에만 있는 연결을 정비업체와 손해사정인 이름 없이 따로 물은 질문 |
| Q3 | CL00044는 약관상 보상 대상인가 | CL00001 청구는 약관상 보상 대상인가? | 묻지 않음 |
| Q4 | 2026년 사기 의심 청구에서 반복되는 수법 | 올해 사기 의심 청구에서 반복되는 수법은? | 2026년 사기 의심 청구에서 반복되는 수법과 건수는? |

Q3의 `CL00044`는 보상 대상이고, `CL00001`은 경주 중 사고라서 약관 제4조의 면책 사유에 해당합니다. 아래 표의 시간은 응답 지연이고, 토큰과 비용은 각 도구가 기록한 값입니다.

| 질문(정답) | COA v0.4.0 | AWS Context | unified-kg-rag 0.4.0 |
|---|---|---|---|
| Q1 2026년 3분기 지급일 기준 지역별 지급 보험금(7개 지역) | 거버넌스 지표로 7/7 정확, LLM 토큰 0, 3.9~12.3초(모두 문서 색인 전 실행). 바꿔 물으면 NL→SQL이 `loss_date`를 골라 0/7, 45.3초(바꾼 문장 자체도 사고일로 읽힐 여지가 있는 표현) | 7/7 정확, 12.9초. 검증된 쿼리를 넣기 전에도 정확(17.6초) | 묻지 않음(문서만 색인) |
| Q2 `CL00044`와 정비업체·손해사정인이 같은 청구(접수일 365일 이내 테이블 47건, 메모에만 9건) | SQL 경로에서 테이블 47/47(실행마다 같은 집합), 메모 0/9, 16.9~19.7초, 약 9.4천 토큰. Deep Reasoning으로 보낸 두 실행(라우터가 고른 1회, 모드를 지정한 1회)은 맞는 SQL을 돌리고도 20건이라고 답했습니다(77.6~117.8초) | 테이블 36/47(답에서 뒤쪽 1년만 봤다고 설명), 넣은 112개 문서에 있던 메모 1/1, 44.5초 | 문서만으로 최선 4/56(`tree`). Q2b는 최선 3/9 |
| Q3 약관상 보상 대상인가 | `CL00044` 보상 대상으로 정답(문서 색인 뒤, 65~74초). 색인 전에는 근거 없이 hybrid 경로에서 "0 found" | `CL00001` 면책(제4조 3호)으로 정답, 15.8초 | 묻지 않음 |
| Q4 2026년 사기 의심 청구의 반복 수법(3개, 36/47/33건) | 실행에 따라 1/3 또는 3/3, 34.1~135.7초. 건수는 묻지 않음 | 넣은 문서 범위(사기 의심 13건)에서 3/3, 수법별 청구(렌트 7, 부품 5, 후미 1)가 번호까지 정확, 30.2초. 건수는 묻지 않았는데도 116건 전체의 수법별 건수는 셀 수 없다고 답에 적었습니다 | `mix`·`tree`·`auto`가 3/3(렌트는 1건만), `global`은 2/3(렌트는 참고 사실로만), `local`·`ppr`은 부품 과다 청구 위주. 나머지 방법은 부품 과다 청구 위주이고 건수는 검색된 메모만 센 값 |
| 답 하나의 비용 | 지표 0토큰, NL→SQL 약 9.4천 토큰, Deep Reasoning 2.8만~5.7만 토큰 | 응답에 비용 표시 없음. 요금 페이지로 추정하면 에이전트 검색 1회 약 0.83~1.39 agent unit(AWS Context의 과금 단위, 1 unit에 0.04달러), 약 0.033~0.056달러 | 0.005~0.084달러, 6~24초 |
| 문서 구축 | 1,351개에 1시간 49분, Haiku 4.5 토큰 약 600만(상한) | 112개 동기화 뒤 약 100분 동안 추출 결과 없음 | 1,351개에 22분, 3.31달러 |

COA의 Q1은 모두 문서 색인이 끝나기 전(09:59~10:08, 색인 완료는 11:31:55)에 실행했습니다. 빠른 경로는 관련 문서가 없을 때만 타므로([route.py:443-460](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460)), 문서가 들어간 뒤에도 LLM 없이 답하는지는 시험하지 않았습니다. 빠른 경로를 벗어나면 라우터 LLM의 분류 호출이 한 번 붙습니다.

AWS Context의 agent unit은 응답, CloudWatch, Cost Explorer 어디에도 실습 당일 값이 없어서 [요금 페이지](https://aws.amazon.com/data/context/pricing/)에서 나눠 냈습니다. 무료 체험 문구(3,750 agent unit으로 답 생성을 포함한 에이전트 검색 2,700회)로는 1회 1.39 unit, 같은 페이지의 예시(에이전트 검색 3만 회에 24,922.5 agent unit)로는 0.83 unit이고, 페이지는 실제 사용량이 응답 방식에 따라 다르다고 적습니다. unified-kg-rag의 답변 모델은 Claude Sonnet 5.5, COA의 NL→SQL과 Deep Reasoning은 Claude Sonnet 5였습니다.

전체 데이터를 대상으로 한 숫자와 청구 목록 가운데 맞은 것은 모두 엔진이 계산한 값이었습니다. Q1의 거버넌스 지표는 저장해 둔 SQL을 그대로 실행했고, Q2의 47건은 LLM이 쓴 SQL을 Athena가 실행해 매번 같은 집합이 나왔습니다. 수법 이름처럼 문서를 읽어 찾는 답은 전체 문서에서도 나왔습니다(COA를 MCP로 호출한 Q4 실행, unified-kg-rag의 `mix`·`tree`). AWS Context가 Q4의 청구 목록을 문서로 맞힌 데는 두 조건이 함께 작용한 것으로 보입니다(추정). 넣은 112개 문서 부분집합이 `CL00001`~`CL00099`였고, 에이전트가 `claim_id` 순으로 읽은 50행 안에 그 13건이 모두 들어갔습니다. 2026년 사기 의심 청구 116건을 번호순으로 놓으면 부분집합의 13건이 맨 앞 13건이고 50번째 행은 `CL00474`이므로, 문서를 무작위로 골랐다면 50행 밖으로 밀린 청구가 생겼을 것입니다.

다만 계산이 맞아도 LLM이 답 문장을 마지막에 쓰면 답은 틀릴 수 있습니다. 표의 Q2에서 COA의 Deep Reasoning이 그랬습니다.

### 네 계층에 놓인 구성요소

- 저장소: Amazon Neptune Database와 Neptune Analytics이며, 나머지 세 계층의 구성요소가 대부분 이 위에 그래프를 둡니다.
- 문서 그래프: 문서에서 LLM으로 그래프를 뽑아 검색하는 구성요소입니다. 관리형인 Amazon Bedrock Knowledge Bases(이하 Bedrock KB)의 GraphRAG(Neptune Analytics 사용), 오픈 소스 라이브러리 [graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit)의 lexical-graph(v3.21.1, 문서의 청크·주제·문장·사실·엔티티를 노드로 두는 렉시컬 그래프를 짓는 모듈)와 BYOKG-RAG, 1부에서 본 네 GraphRAG 방법을 한 저장소 위에 다시 구현한 unified-kg-rag가 여기 있습니다.
- 정형 의미: 테이블의 뜻과 계산 방법을 선언하는 구성요소입니다. Redshift를 질의 엔진으로 NL→SQL을 하는 Bedrock KB 정형 검색, 테이블에서 OWL 온톨로지·R2RML 매핑·SHACL 셰이프를 만들어 질의하는 COA, 용어집과 폼을 카탈로그에 붙이는 Glue Data Catalog 비즈니스 컨텍스트(2026-11-29 GA), AWS 블로그가 Redshift 위에 구성하는 dbt MetricFlow, 데이터셋 사이 관계와 지시문을 주는 Amazon Quick의 Topics가 있습니다.
- 컨텍스트 그래프: 카탈로그 메타데이터, 검증된 쿼리, 용어, 온톨로지, 문서를 한 그래프에 모아 에이전트가 검색하게 하는 AWS Context입니다. 저장은 관리형 Neptune Analytics가 맡습니다([AWS Context 사용 설명서](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html)).

### 구성요소마다 다른 두 경계의 위치

아래 표는 문서, 코드, 실습으로 확인한 경계의 위치입니다(2026년 12월 기준). '구축의 맨 끝'은 LLM이 만든 결과가 검토 없이 질의 대상이 된다는 뜻이고, '검토 앞'은 LLM의 초안을 사람이 승인해야 반영된다는 뜻입니다.

| 계층 | 구성요소 | 구축 시점 경계 | 질의 시점 경계 | 근거 |
|---|---|---|---|---|
| 저장소 | Neptune Database, Neptune Analytics | 없음(받은 데이터를 저장) | 없음(받은 질의를 실행하므로 경계는 질의를 쓰는 쪽) | 문서 |
| 문서 그래프 | Bedrock KB GraphRAG | 구축의 맨 끝. 그래프 구축 설정은 바꿀 수 없음 | `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤. `Retrieve`만 쓰는 검색(벡터 검색 뒤 그래프 확장)에는 문서에 적힌 LLM 단계 없음 | 문서 |
| 문서 그래프 | graphrag-toolkit lexical-graph | 구축의 맨 끝. 청크마다 LLM 2회(명제 추출, 주제·엔티티·사실 추출) | 답을 쓴 뒤. 검색 첫 단계의 키워드 선택도 LLM | 코드, COA 실습 |
| 문서 그래프 | unified-kg-rag | 구축의 맨 끝. 추출, 누락 보완(gleaning, 추출 뒤 놓친 항목을 다시 묻는 호출), 커뮤니티 보고서 | 답을 쓴 뒤. `auto`에서는 검색 방법 선택도 LLM | 실습 |
| 정형 의미 | Bedrock KB 정형 검색 | 없음(사람이 쓴 테이블 설명과, 자연어 질문과 SQL을 짝지은 curated query 최대 10개) | LLM이 SQL을 쓴 직후. `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤 | 문서 |
| 정형 의미 | COA | 키·설명과 Schema.org 그라운딩(새 클래스를 공개 어휘의 클래스에 대응시키는 일)은 검토 앞. 온톨로지·매핑 생성은 결정적 | 지표 빠른 경로는 없음(LLM 호출 0, 문서 색인 전 실행). NL→SQL·SPARQL은 작성 직후, Deep Reasoning은 답을 쓴 뒤. 빠른 경로가 아니면 경로 선택도 LLM 라우터 | 코드, 실습 |
| 정형 의미 | Glue 비즈니스 컨텍스트 | 사람이 쓴 용어집과 폼 | 없음(자체 답이 없으므로 이를 읽는 에이전트 쪽) | 문서 |
| 정형 의미 | dbt MetricFlow(Redshift) | 없음(사람이 쓴 지표 정의) | 에이전트가 붙는다면 LLM이 지표·차원 이름을 고른 직후(추정. AWS 블로그의 구성에는 LLM 단계 없음) | 문서 |
| 정형 의미 | Quick Topics | 사람이 정한 관계와 지시문 | LLM 채팅 에이전트가 SQL을 쓴 직후 | 문서 |
| 컨텍스트 그래프 | AWS Context | Glue 구조는 결정적. 검증된 쿼리와 데이터 사전에서 파생한 지표·조인·설명은 구축의 맨 끝(모델 사용은 추정). 그라운딩 제안(테이블과 열을 사용자가 올린 온톨로지에 잇는 제안)만 검토 앞 | 답을 쓴 뒤. 검증된 쿼리를 쓸지도 에이전트가 판단 | 실습, 문서 |

<a href="/assets/images/aws-components-map.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 네 계층으로 본 AWS 구성요소와 두 경계(2026년 12월 기준). 질의 시점 경계는 LLM의 결정이 답의 수치, 목록, 판정, 근거를 바꿀 수 있는 마지막 지점입니다">
  <img src="/assets/images/aws-components-map.png" alt="AWS 구성요소를 그래프 저장소, 문서 그래프, 정형 의미, 컨텍스트 그래프의 네 계층으로 나누고 구성요소마다 구축 시점 경계와 질의 시점 경계를 적은 지도. 상자 색은 LLM 출력이 검토 없이 들어가는지를 나타내고, 서울 리전이 없는 서비스에는 표시가 붙어 있다." />
</a>

COA는 같은 Q2 문장을 실행마다 NL→SQL이나 Deep Reasoning으로 보냈고, 그에 따라 LLM이 결과를 마지막으로 바꾸는 지점도 SQL 직후와 답 문장 뒤 사이를 오갔습니다. AWS Context는 Glue 구조를 LLM 없이 가져왔습니다. 검증된 쿼리의 SQL은 사람이 쓴 그대로 저장됐지만, 그 쿼리와 데이터 사전에서 뽑은 지표·조인·열 설명은 기본 큐레이션 정책(원천별로 변경을 바로 게시할지 사람 검토로 돌릴지 정하는 규칙)대로 검토 없이 반영됐습니다. 응답에 모델 ID나 토큰 사용량이 없으므로, 이 추출을 모델이 했다는 것은 결과물의 모양을 보고 한 추정입니다. 사람의 승인을 기다린 것은 그라운딩 제안뿐이었습니다.

### AWS에 아직 없는 것

2026년 12월 기준으로 확인한 공백은 셋입니다.

- 자체 지표 계층: AWS에는 지표를 정의하고 SQL로 컴파일하는 관리형 서비스가 없습니다. AWS 빅데이터 블로그도 "Semantic and metric definitions on AWS have generally lived downstream of the warehouse rather than inside it"라고 적고 Redshift 위에 dbt MetricFlow를 구성합니다([AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/)). COA의 거버넌스 지표는 오픈 소스 코드이고, AWS Context의 지표는 설명문에서 속성을 채운 그래프 노드였습니다(채운 것이 모델이라는 점은 추정).
- Apache Ossie 지원: 1부에서 본 시맨틱 레이어·온톨로지 개방 규격 Ossie를 읽거나 내보내는 AWS 서비스는 없습니다. AWS 블로그에 나온 것은 Strategy Mosaic 같은 파트너 제품의 지원입니다([AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/)).
- GA 온톨로지 기능: AWS Context의 온톨로지는 미리 보기(preview)이고([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)), Neptune의 사용 설명서에는 추론 기능이 나오지 않습니다.

## 2. Neptune: 저장소의 제약이 정하는 것

Neptune 안에는 LLM이 없으므로 Neptune 자체에는 구축 시점 경계도 질의 시점 경계도 없습니다. 대신 위에 올라가는 구성요소는 Neptune의 네 가지 제약에 맞춰 설계됩니다. 데이터 모델마다 다른 질의 언어, 그래프당 하나인 벡터 인덱스, 클러스터나 그래프 단위로만 거는 IAM, 사용 설명서에 없는 추론입니다. COA가 네임스페이스 격리를 자체 코드로 하는 이유는 코드 주석에 적혀 있고, 벡터를 OpenSearch Serverless에 따로 두는 것도 같은 제약 때문으로 보입니다(추정).

### 질의 언어, 벡터, 권한 단위가 다른 두 엔진

Neptune은 트랜잭션용 Neptune Database와 메모리 안에서 그래프 알고리즘과 벡터 검색을 돌리는 Neptune Analytics로 나뉩니다. 아래 표는 2026년 12월 기준으로 두 엔진을 비교한 것입니다.

| 항목 | Neptune Database | Neptune Analytics |
|---|---|---|
| 데이터 모델과 질의 언어 | 속성 그래프(Gremlin, openCypher)와 RDF(SPARQL 1.1)를 한 클러스터에 함께 저장. 두 모델을 넘나드는 질의는 불가 | openCypher만. RDF는 N-Triples로 가져와 openCypher로 질의 |
| 벡터 인덱스 | 사용 설명서에 기능 기재 없음 | 그래프당 하나. 차원(1~65,535)은 그래프를 만들 때 고정. 인덱스 갱신은 원자적이지 않음 |
| IAM 데이터 접근 단위 | 클러스터. 2026-07부터 태그가 일치하는 클러스터로 제한하는 TBAC 추가 | 그래프(태그 조건 사용 가능) |
| 과금 단위 | 인스턴스 시간(Serverless는 NCU), 저장 GB-월, I/O 100만 건(Standard 구성) | 프로비저닝 그래프는 m-NCU(메모리 1 GB와 그에 맞는 컴퓨팅) 시간, 16 m-NCU부터. Graph Sessions는 s-NCU(세션용 NCU) 초 단위 |
| 이 글에서 쓰는 곳 | COA | Bedrock KB GraphRAG, AWS Context |

근거는 [Neptune FAQ](https://aws.amazon.com/neptune/faqs/), [Neptune Analytics 질의](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html), [RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html), [벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html), [IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [Neptune Analytics 서비스 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html), [TBAC 발표](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac), [Neptune 요금](https://aws.amazon.com/neptune/pricing/)입니다.

1부에서 [RDF와 속성 그래프를 비교하며](https://bits-bytes-nn.github.io/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html) 두 모델의 표현력 차이는 작고 선택은 도구와 표준에 달려 있다고 봤습니다. Neptune Database에서는 두 모델이 한 클러스터에 같이 있을 수 있지만, FAQ의 표현대로 "You cannot execute a query for property graph data (Gremlin or openCypher) over RDF data or vice-versa"입니다. COA v0.4.0이 이 구성을 그대로 씁니다. 클러스터 하나(엔진 1.4.7.0, `db.r8g.large`, [storage-stack.ts:104-126](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L104-L126))에 온톨로지와 지표는 RDF 네임드 그래프로 SPARQL을 써서 넣고, 문서에서 뽑은 렉시컬 그래프는 openCypher로 넣습니다([architecture.md:112](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112)). 고정한 엔진 1.4.7.0은 2027-06-03에 지원이 끝나므로, 클러스터를 새로 만들거나 올릴 때는 1.4.8.1 이후(지원 종료일 미정), 가능하면 1.5.0.1을 권합니다([엔진 릴리스](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html), 2026-12-15 확인).

실습에서 배포한 온톨로지 v1은 트리플 591개였고, 렉시컬 그래프는 청크 1,000개에 노드가 약 1만 7,800개였습니다. 두 그래프는 같은 클러스터에 있어도 한 질의로 잇지 못하므로, 온톨로지의 청구 클래스와 메모에서 뽑은 문장을 함께 쓰려면 애플리케이션이 두 번 질의해 결과를 합쳐야 합니다. 테이블 행(A-Box, 개별 사실)은 Neptune에 넣지 않습니다. 매핑으로 구축하는 지식 그래프는 가상으로만 두고, SPARQL은 Ontop이 SQL로 바꿔 Athena에서 실행합니다.

Neptune Analytics는 RDF를 가져올 수는 있지만 SPARQL로 묻지 못합니다. IRI는 그대로 저장되고 언어 태그가 붙은 리터럴은 openCypher 문자열 함수에서 태그 없는 문자열로 다뤄지며, 빈 노드는 가져올 때 전역 IRI로 바뀝니다([RDF 데이터 사용](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html)). 그래서 SHACL 검증이나 SPARQL 테스트로 관리하는 온톨로지는 Database에 두고, Analytics는 그래프 알고리즘과 벡터 검색용 사본으로 쓰는 구성이 맞습니다.

### 그래프당 하나뿐인 벡터 인덱스

Neptune Analytics의 벡터 인덱스는 그래프를 만들 때만 만들 수 있고, 그래프마다 하나, 차원은 고정입니다. 문서 원문은 "Neptune Analytics lets you create only one vector index for a graph, with a fixed dimension between 1 and 65,535 inclusive"입니다([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)). 차원이 다른 임베딩 모델로 바꾸려면 그래프를 새로 만들어야 하고, 청크 임베딩과 엔티티 임베딩을 서로 다른 모델로 한 그래프에 둘 수도 없습니다. 같은 문서는 "any updates to the vector index are not atomic in nature"라고도 적으므로, 적재가 중간에 실패하면 일부 노드만 임베딩을 가진 상태를 염두에 둬야 합니다. Bedrock KB GraphRAG도 임베딩 모델의 차원을 그래프의 벡터 인덱스 차원과 맞추라고 요구합니다.

Neptune Database 쪽 사용 설명서에는 벡터 인덱스가 나오지 않습니다. Neptune Database를 쓰는 COA는 개념 임베딩 50개와 청크·주제 벡터를 OpenSearch Serverless에 따로 둡니다. 이 구성에서는 벡터 검색과 그래프 순회가 서로 다른 저장소에서 일어나므로, 한쪽만 갱신된 순간이 생길 수 있습니다.

### 클러스터와 그래프 단위로만 거는 IAM

Neptune Database의 데이터 접근 정책은 클러스터 하나를 `arn:aws:neptune-db:region:account-id:cluster-resource-id/*` 형식으로 가리키고, 질의로 데이터를 읽고 쓰는 동작은 `ReadDataViaQuery`, `WriteDataViaQuery`, `DeleteDataViaQuery` 셋입니다([IAM 데이터 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html), [IAM 데이터 접근 정책](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html)). 문서에 있는 리소스 형식은 클러스터뿐이라 네임드 그래프나 노드 라벨 단위로 권한을 줄 방법은 보이지 않습니다. 2026-07의 TBAC도 주체의 태그와 같은 태그가 붙은 클러스터로만 접근을 묶는 기능이라 단위는 여전히 클러스터입니다. Neptune Analytics는 그래프 단위입니다.

그래서 COA는 네임스페이스 격리를 자체 코드로 합니다. 설계 콘솔의 질의 검사기 주석은 "SPARQL runs on the Neptune cluster that holds every namespace's graphs, and Neptune's default graph is the union of all of them"이라고 적고, 사용자가 쓴 `FROM`, `GRAPH`, `SERVICE`를 거부한 뒤 해당 네임스페이스의 `FROM` 절을 직접 넣습니다. openCypher에서는 테넌트 ID가 붙은 라벨이 모든 노드 패턴에 있어야 통과시킵니다([query_safety.py:4-16](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16)). 실습에서 라벨 없이 `MATCH (c)-[r]-(n)`을 쓴 질의는 422 `QueryRefused`로 거부됐습니다. 이 검사는 COA의 API를 거칠 때만 적용되고, 클러스터에 `ReadDataViaQuery` 권한이 있는 역할로 Neptune 엔드포인트에 직접 붙으면 모든 네임스페이스를 읽을 수 있습니다. 이 우회는 시험하지 않았고, IAM 단위와 기본 그래프에 대한 COA 주석으로 판단한 것입니다. 1부의 '권한은 시맨틱 레이어와 온톨로지 밖에서'에서 말한 대로 권한은 실행 엔진에서 강제해야 하므로, 고객사나 권한 등급을 확실히 나눠야 하면 클러스터나 그래프를 나눠야 합니다. AWS 문서는 2026-11-27에 GA가 된 Graph Sessions를 테넌트마다 그래프 하나를 두는 용도로 소개합니다([Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)).

### 비용이 쌓이는 단위

요금 페이지의 계산 예시(us-east-1, 온디맨드)는 `db.r5.large` 인스턴스 시간당 0.348달러, 저장 GB-월당 0.10달러, I/O 100만 건당 0.20달러입니다([Neptune 요금](https://aws.amazon.com/neptune/pricing/)). COA 문서는 기본값인 `db.r8g.large`가 us-east-1에서 월 약 200달러라고 적습니다. Neptune Analytics의 프로비저닝 그래프는 16 m-NCU부터라서 쓰지 않는 시간에도 그만큼의 m-NCU 시간을 냅니다. Graph Sessions는 4 또는 8 s-NCU(1 s-NCU는 메모리 1 GiB와 vCPU 0.25)로 시작해 초 단위로 과금하고, 트래픽이 없으면 15분 뒤 멈췄다가 20초 안에 다시 시작합니다([그래프 유형](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html), [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)).

GraphRAG 그래프처럼 자주 다시 짓는 그래프는 저장 비용도 봐야 합니다. 삽입, 갱신, 삭제가 데이터 페이지에 빈 공간을 남겨 `VolumeBytesUsed`가 삭제 뒤에도 내려가지 않고, 스냅숏 복원으로도 줄지 않습니다([Neptune 저장소](https://docs.aws.amazon.com/neptune/latest/userguide/storage.html)). 엔진 1.5.0.0부터는 [온라인 인덱스 재구축](https://aws.amazon.com/about-aws/whats-new/2026/10/neptune-online-index-rebuild)으로 서비스를 멈추지 않고 이 공간을 회수할 수 있습니다.

### 사용 설명서에 없는 추론과 RDFox 연합 질의

Neptune과 Neptune Analytics의 사용 설명서는 RDFS·OWL 추론을 기능으로 설명하지 않습니다. 2026-12-15에 다시 확인했을 때 "지원하지 않는다"는 문장도 없었으므로 정확히는 문서에 기재가 없는 상태입니다. AWS가 공개한 추론 구성은 외부 엔진을 붙이는 방식입니다. AWS Database Blog의 RDFox 연동 글(2023-02-20)에서는 Neptune Streams로 변경분을 읽는 Lambda가 데이터를 ECS 위의 RDFox로 복제하고, RDFox가 OWL 공리와 Datalog 규칙으로 새 트리플을 물질화하면, Neptune에서 SPARQL 1.1 연합 질의(Federated Query)의 `SERVICE`로 그 결과를 함께 읽습니다. 글의 표현으로는 "you can use SPARQL 1.1 Federated Query to see the newly inferred data in our Neptune SPARQL query result"입니다([AWS Database Blog](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/)).

1부에서 `ins:claimant`를 `ins:claimOf/ins:heldBy`의 속성 체인으로 정의했던 예제를 이 구성에 옮겨 보았습니다. 블로그의 질의 형태를 따라 쓴 글쓴이의 예시이고 실행하지 않았습니다.

```sparql
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim ?customer WHERE {
  ?claim a ins:Claim .                      # Neptune에 저장된 기본 사실
  SERVICE <SERVICE_URL> {                   # RDFox의 SPARQL 엔드포인트
    ?claim ins:claimant ?customer .         # RDFox가 물질화한 사실
  }
}
```

1부의 '물질화와 질의 재작성'에 놓아 보면 이 구성은 물질화입니다. 다만 도출된 트리플은 Neptune이 아니라 RDFox의 메모리에 있고, 답의 신선도는 스트림 복제 지연만큼 늦습니다. 블로그는 Neptune의 연합 질의가 기본 인증 헤더를 보내지 못해 RDFox에 인증 없는 guest 역할을 만들고 같은 VPC 안에서만 열라고 안내하므로, 추론 결과를 읽는 경로에는 IAM이 걸리지 않습니다.

COA는 같은 문제를 다른 쪽으로 풉니다. OWL 추론기 HermiT로 일관성과 만족 불가능한 클래스만 검사하고 추론한 공리는 저장하지 않으며(게시본 591개 트리플은 모두 단언된 것), 질의 시점에는 Ontop이 OWL 2 QL(질의를 SQL로 다시 쓸 수 있도록 표현력을 줄인 OWL 프로필) 범위에서 질의를 재작성합니다. 그 과정에서 Ontop은 COA가 키마다 쓴 기수 제약 8개를 OWL 2 QL 밖이라며 버렸습니다. 앞에서 본 콘솔의 `SERVICE` 거부에 더해 서빙 경로의 SPARQL은 Neptune이 아니라 Ontop을 거쳐 Athena에서 실행되므로, COA 안에는 RDFox 같은 외부 추론기를 연합 질의로 붙일 자리가 보이지 않습니다(코드로 판단했고 시험하지 않았습니다). AWS 스택에서 1부의 두 방식은 모두 Neptune 밖에 있는 셈입니다. 물질화는 외부 규칙 엔진이, 재작성은 Ontop이 맡습니다.

### 렉시컬 그래프에 보낸 Q2 openCypher

Q2 "`CL00044`와 정비업체·손해사정인이 같고 접수일 차이가 365일 이내인 청구"에 대해 COA가 쓴 SPARQL은 Neptune에서 실행되지 않았습니다. Ontop이 SQL로 바꿔 Athena에서 실행했기 때문입니다. Deep Reasoning의 문서 그래프 검색도 Neptune에 openCypher를 보냈지만, Q2를 보낸 두 실행 모두 COA가 정한 15초 안에 끝나지 않아 `TimeoutError`로 끝났습니다(Deep Reasoning 실행 전체로는 여섯 번 중 다섯 번). 실습에서 Neptune이 결과를 돌려준 Q2 관련 질의는 COA 설계 콘솔의 질의 API로 렉시컬 그래프에 보낸 openCypher 다섯 개입니다. 아래는 그중 정비업체 엔티티에서 3홉 안에 닿는 청크를 세는 질의입니다.

```cypher
MATCH (e:`__Entity__51edf11651b04c0d97def7fa1__`) WHERE e.value = '대성모터스 7호점'
MATCH (e)-[*1..3]-(c:`__Chunk__51edf11651b04c0d97def7fa1__`)
WITH DISTINCT c
RETURN count(c) AS chunks_reaching_shop_entity
```

Neptune 안에서 433밀리초가 걸렸고 답은 139였습니다. 라벨 뒤의 `51edf116…`가 graphrag-toolkit이 라벨에 붙이는 테넌트 ID이고, 앞에서 본 라벨 검사가 이 접미사를 확인합니다. 같은 그래프에서 `CL00023` 메모의 문장을 읽으면 "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술했다."가 그대로 있으므로, 메모에만 있는 연결은 그래프에 들어 있습니다. 하지만 이 질의로는 Q2를 풀 수 없습니다. 139는 정비업체 엔티티에서 닿는 청크 수일 뿐입니다. 청구 번호는 엔티티로 뽑히지 않고 주제 이름 `손해사정 메모 CL00023`과 사실 하나(`계약 P00713 관련 손해사정 메모 CL00023`)의 문자열에만 남았으며, 사고일도 "사고일은 2026-01-27이다." 같은 문장과, 클래스가 `사고`인 문자열 엔티티 `2026-01-27`로만 남았습니다. 365일 조건을 걸 날짜 속성과 청구 노드가 없으니 Q2의 조건을 openCypher로 옮길 수 없습니다. 테이블을 속성 그래프로 옮겨 openCypher로 Q2를 푸는 경로는 이번 실습에서 만들지 않았습니다.

## 3. 관리형 경로: Bedrock Knowledge Bases의 GraphRAG와 정형 검색

Amazon Bedrock Knowledge Bases에는 그래프 저장소나 시맨틱 레이어를 직접 운영하지 않고 쓰는 관리형 경로가 둘 있습니다. 문서용 GraphRAG와 Redshift 위의 정형 검색(NL→SQL)입니다. 두 경로 모두 LLM이 어디서 판단하는지가 제품에 고정돼 있어, 사용자가 바꿀 수 없습니다. GraphRAG에는 구축 과정에 검토를 넣을 자리가 없습니다. 검색에서는 `Retrieve`만 쓰면 문서에 적힌 LLM 단계가 없고, `RetrieveAndGenerate`로 답까지 받으면 LLM이 답을 쓴 뒤가 질의 시점 경계입니다. 정형 검색은 `Retrieve`로 행을 받으면 LLM이 SQL을 쓴 직후가 질의 시점 경계이고, `RetrieveAndGenerate`로 답까지 받으면 답을 쓴 뒤로 밀립니다. 사람이 넣는 설명과 예시 질의는 그 위치를 바꾸지 못합니다.

Bedrock KB의 두 관리형 경로는 실습하지 않았습니다. 아래 내용은 2026-12-15에 다시 확인한 AWS 문서에서 나왔고, 보험 예제에 대한 설명은 문서의 동작을 예제에 대입한 글쓴이의 해석입니다. 실행 결과는 없습니다.

### 바꿀 수 없는 그래프 구축과 벡터 검색에서 출발하는 검색

GraphRAG 지식 베이스는 S3의 문서를 받아 Neptune Analytics에 그래프와 벡터를 함께 만듭니다. 문서에 적힌 흐름을 단계별로 정리했습니다.

1. 입력: 데이터 원본은 S3만 됩니다. 데이터 원본 하나에 파일 1,000개까지이고, 요청하면 1만 개까지 늘릴 수 있으며, 버킷을 폴더로 나눠 폴더마다 1,000개씩 둘 수도 있습니다.
2. 청킹: 지식 베이스의 청킹 전략을 씁니다. 계층적 청킹을 고르면 검색 결과에는 자식 청크만 나오고 부모 청크로 바꿔 주지 않습니다.
3. 임베딩: 고른 임베딩 모델의 차원이 Neptune Analytics 그래프를 만들 때 정한 벡터 인덱스 차원과 같아야 합니다.
4. 추출(LLM): 그래프 구축 모델(graph construction model)이 문서에서 엔티티, 사실, 관계를 뽑습니다. 고를 수 있는 모델은 Claude 3 Haiku(Legacy 상태), Claude Haiku 4.5, Amazon Nova 계열(Nova 2 포함)입니다.
5. 그래프: AWS 블로그의 표현으로 "the graph created will connect chunks to documents, and entities to chunks"입니다.
6. 검색: 먼저 벡터 검색으로 관련 청크를 찾고, 그 청크에 연결된 그래프 노드나 청크 ID를 가져온 뒤, 그래프를 순회해 주변 청크를 넓혀 가져옵니다.

출처는 [GraphRAG 개요](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html), [GraphRAG 지식 베이스 만들기](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html), [GA 발표 블로그](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/)(2025-03-07)입니다. 추출 단계는 데이터 원본의 `contextEnrichmentConfiguration`으로 켭니다. 문서의 CLI 예시에서 해당 부분만 옮기고 괄호를 맞춘 것입니다.

```json
{
  "vectorIngestionConfiguration": {
    "contextEnrichmentConfiguration": {
      "type": "BEDROCK_FOUNDATION_MODEL",
      "bedrockFoundationModelConfiguration": {
        "modelArn": "<그래프 구축 모델 또는 추론 프로파일 ARN>",
        "enrichmentStrategyConfiguration": { "method": "CHUNK_ENTITY_EXTRACTION" }
      }
    }
  }
}
```

설정할 수 있는 것은 이것이 거의 전부입니다. 문서의 제약 목록 첫 줄이 "Configuration options to customize the graph build are not supported."입니다. 엔티티 유형, 관계 이름, 추출 프롬프트, 온톨로지를 지정할 자리가 없고, 추출 프롬프트와 그래프 스키마도 문서에 나오지 않습니다. 추출 결과를 사람이 검토한 뒤 그래프에 넣는 단계도 없습니다. 1부의 기준으로 보면 이 그래프는 검증되지 않은 추출입니다. LLM이 뽑은 결과가 검토 없이 그대로 질의 대상이 됩니다. 같은 문서를 다시 동기화했을 때 같은 엔티티가 나오는지는 문서가 다루지 않습니다.

검색은 벡터 검색에서 출발합니다. 문서에 적힌 흐름대로라면 그래프 순회는 첫 벡터 검색이 찾은 청크의 주변만 넓히므로, 첫 검색에 걸리지 않은 메모는 그래프에 연결이 있어도 답에 들어오기 어렵습니다. 검색 단계 안에서 LLM이 판단한다는 설명은 문서에 없으므로 `Retrieve`의 결과는 검색이 고른 청크 그대로이고, `RetrieveAndGenerate`로 답까지 받으면 LLM이 쓴 답이 곧 결과입니다.

### 보험 메모를 넣는다면 걸리는 제약

보험 예제의 문서 1,351개(손해사정 메모 1,200개, 사고 보고서 150개, 약관 1개)는 데이터 원본 하나의 기본 한도 1,000개를 넘습니다. 메모만 1,200개라 한도 상향을 요청하거나, 폴더마다 1,000개 이하가 되도록 버킷을 둘 이상의 폴더로 나눠야 합니다.

Q2에서 메모에만 있는 정비업체 연결 9건을 찾으려면 추출 모델이 견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다는 메모 문장에서 정비업체 엔티티를 뽑아야 하고, 질문의 첫 벡터 검색이 그 메모의 청크나 이웃 청크에 닿아야 합니다. 구현이 다른 COA의 렉시컬 그래프(graphrag-toolkit 기반)에서는 연결이 그래프에 들어 있었지만, `CL00023`의 번호를 넣은 벡터 검색에서도 정비업체 이름만 다른 같은 틀의 견인 문장을 가진 다른 메모에 밀렸습니다. Bedrock KB GraphRAG가 이 경우에 다르게 동작하는지는 실습하지 않아 알 수 없습니다. Q4의 수법별 건수처럼 2026년 사기 의심 청구 116건 전체를 세는 질문은 상위 청크에서 출발하는 이 검색 흐름의 범위 밖에 있습니다. 1부의 결론대로 건수는 정형 데이터 질의로 세야 합니다.

운영에서 챙길 점은 세 가지입니다.

- **리전**: GraphRAG는 프랑크푸르트, 런던, 아일랜드, 오리건, 버지니아 북부, 도쿄, 싱가포르의 7개 리전에서만 제공됩니다. 문서는 데이터가 지식 베이스와 Neptune Analytics 그래프가 있는 리전에만 저장되고, 교차 리전 추론 프로파일을 쓰면 다른 리전은 추론에만 쓰인다고 적습니다.
- **용량과 비용**: "Autoscaling is not supported for Amazon Neptune Analytics graphs."라서 그래프 용량은 직접 정해야 합니다. 비용은 Neptune Analytics 그래프의 m-NCU 시간, 추출 모델 호출, 임베딩 호출, S3 저장으로 나뉘고, GA 블로그의 예제(2025-03 기준)에서는 Neptune Analytics 비용이 시간당 약 0.48달러였습니다.
- **삭제 순서**: 지식 베이스를 지워도 그래프는 지워지지 않고 과금이 계속됩니다. 문서가 권하는 순서는 지식 베이스를 먼저 지우고 그래프를 따로 지우는 것이고, 그래프를 먼저 지우려면 데이터 원본 삭제 정책을 `RETAIN`으로 둡니다. 그래프 구축 모델도 수명 주기가 있어서, 예제 문서에 나오는 Claude 3 Haiku는 이미 Legacy 상태입니다.

### Redshift 위에서 LLM이 쓰는 SQL과 curated query 10개

정형 검색은 `knowledgeBaseConfiguration.type`이 `SQL`인 지식 베이스입니다. 질의 엔진은 Redshift만 됩니다(Provisioned 또는 Serverless). 데이터는 Redshift 데이터베이스나 Glue Data Catalog 테이블에 둘 수 있고, Glue 테이블은 `awsdatacatalog.<Glue 데이터베이스>.<테이블>` 형식으로 부릅니다([정형 데이터 저장소 연결](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html)). 데이터가 흐르는 순서는 다음과 같습니다.

1. 동기화(결정적): `StartIngestionJob`은 스키마 메타데이터만 가져오고 테이블 데이터는 가져오지 않습니다. 스키마가 바뀔 때마다 다시 동기화해야 합니다([동기화](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html)).
2. SQL 생성(LLM): `GenerateQuery`는 자연어를 SQL로만 바꾸고, `Retrieve`는 SQL을 만들어 실행한 결과를 돌려주며, `RetrieveAndGenerate`는 그 결과로 쓴 답까지 돌려줍니다. 어떤 모델이 SQL을 쓰는지는 문서에 없습니다.
3. 실행(결정적): Redshift가 지식 베이스의 인증 수단으로 SQL을 실행합니다.

SQL 생성에 주는 힌트는 생성 컨텍스트(`QueryGenerationContext`)에 넣습니다. 테이블은 50개까지 적을 수 있고, 테이블 설명은 200자까지이며, 테이블과 열마다 `INCLUDE`나 `EXCLUDE`를 줄 수 있습니다. 자연어와 SQL을 짝지은 curated query는 10개까지이고 각각 1,000자까지입니다([QueryGenerationContext](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html), [CuratedQuery](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html)). 지표 정의, 조인 경로, 용어집을 따로 둘 자리는 없으므로 이런 내용은 설명문에 써야 합니다.

보험 예제의 Glue 데이터베이스에 Q1을 맞춘다면 생성 컨텍스트는 다음과 비슷할 것입니다. 글쓴이가 쓴 예시이고 실행하지 않았습니다.

```json
{
  "tables": [
    {
      "name": "awsdatacatalog.coa_blog_dev_insurance.payment",
      "description": "보험금 지급 내역. 분기별 지급 보험금은 paid_date로 기간을 정한다",
      "columns": [
        { "name": "paid_date", "description": "지급일. 지급 보험금의 기간 조건은 이 열로 건다" }
      ]
    }
  ],
  "curatedQueries": [
    {
      "naturalLanguage": "지난 분기 지역별 지급 보험금 합계",
      "sql": "<아래 SQL을 한 줄 문자열로 넣음>"
    }
  ]
}
```

`sql`에 넣을 SQL은 COA 실습에서 7개 지역 모두 정답을 낸 거버넌스 지표의 SQL을 Redshift 문법에 맞춰 옮긴 것입니다.

```sql
SELECT c.loss_region, SUM(p.paid_amount) AS paid_total
FROM awsdatacatalog.coa_blog_dev_insurance.payment p
JOIN awsdatacatalog.coa_blog_dev_insurance.claim c ON p.claim_id = c.claim_id
WHERE p.paid_date BETWEEN '2026-07-01' AND '2026-09-30'
GROUP BY c.loss_region
```

COA의 거버넌스 지표와 달리 이 SQL은 그대로 실행되지 않고 LLM에게 예시로만 주어집니다. 문서는 이렇게 적습니다. "If you include a generation context, the query engine makes a best effort attempt to apply it when generating SQL. The generation context is non-deterministic and is only intended for improving model accuracy. To ensure accuracy, verify the generated SQL queries." 포함·제외 목록에도 "Inclusions and exclusions aren't a substitute for guardrails"라는 주의가 붙어 있습니다. 힌트는 LLM이 고를 수 있는 범위를 좁히려는 시도일 뿐 그 범위를 강제하지 않습니다. COA 실습에서 지표 동의어 없이 Q1을 "2026년 7~9월 사고 지역별로 보험금이 얼마나 지급됐나"로 바꿔 묻자 NL→SQL이 `paid_date` 대신 `loss_date`로 기간을 걸어 7개 지역 합계가 모두 정답과 달랐습니다. 바꾼 문장의 '7~9월 사고'가 사고일로 해석될 여지를 준 탓도 있지만, 지표 정의가 없으면 날짜 열은 모델이 고릅니다. 정형 검색에서 같은 실수를 막는 장치는 위의 설명문과 예시뿐이고, 둘 다 문서가 "best effort"라고 부르는 힌트입니다. 예시의 날짜 범위도 고정값이라, 다음 분기에 "지난 분기"를 어느 날짜로 바꿀지는 다시 LLM이 정합니다. 숫자가 중요한 질문은 `Retrieve`로 행을 받아 쓰거나 답의 숫자를 코드로 행과 대조해야 합니다.

### 지식 베이스 하나에 서비스 역할 하나

정형 검색의 인증 수단은 지식 베이스마다 하나입니다. IAM 서비스 역할, Redshift 데이터베이스 사용자(Provisioned만), Secrets Manager 비밀 가운데 하나를 고르고(Glue Data Catalog 테이블에는 IAM 서비스 역할만 됩니다), 서비스 역할이면 Redshift에 `IAMR:<역할 이름>` 사용자를 만들어 `SELECT`만 줍니다. 문서는 "Don't grant CREATE, UPDATE, or DELETE access."라고 적고, "Executing arbitrary SQL queries can be a security risk for any Text-to-SQL application."이라며 제한된 역할, 읽기 전용 데이터베이스, 샌드박스를 권합니다([질의 엔진과 권한 설정](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)). Glue 테이블은 Lake Formation 권한을 이 역할에 줍니다. 문서에 적힌 인증 수단이 모두 지식 베이스 단위이므로, 지식 베이스를 호출하는 사람은 누구든 이 역할의 권한으로 질의하게 됩니다. 최종 사용자의 신원을 SQL 실행까지 전달하는 방법은 문서에 없습니다(문서로 판단한 것이고 시험하지는 않았습니다). 손해사정 팀과 영업 조직이 볼 수 있는 테이블이 다르다면 권한 등급마다 지식 베이스와 역할을 따로 만들어야 하고, ACL 필터가 없는 S3 GraphRAG 지식 베이스도 같은 방식으로 지식 베이스와 그래프를 나눠야 합니다.

Bedrock 문서의 "not a security boundary"라는 문장은 관리형 지식 베이스(Bedrock Managed Knowledge Base)의 SharePoint·OneDrive 커넥터가 주는 문서 단위 ACL 필터에 붙은 것으로, 애플리케이션이 넘긴 사용자 신원을 지식 베이스가 확인하지 못하니 이 필터를 유일한 접근 제어로 쓰지 말라는 뜻입니다([SharePoint ACL](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html), [OneDrive ACL](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-onedrive-acl.html)). AWS Context도 문서를 이 관리형 지식 베이스로 받고, ACL을 크롤링하지 않는 데이터 원본의 문서는 공개 문서로 취급합니다([AWS Context와 관리형 지식 베이스 통합](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html)).

### 2026-05-10부터 자동으로 켜지는 교차 리전 추론

정형 검색은 15개 상용 리전에서 제공됩니다([지원 리전](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html)). 2026-05-10부터 정형 데이터 저장소를 쓰는 지식 베이스는 `GenerateQuery`, `Retrieve`, `RetrieveAndGenerate`를 교차 리전 추론(cross-Region inference)으로 처리합니다. 보통은 같은 지리 권역 안의 리전으로 보내지만, 문서는 "For the following Regions, geo-specific cross-region inference is not available, and inference requests may be processed in Regions outside of the local geography"라고 적고 그 목록에 서울(ap-northeast-2), 뭄바이, 싱가포르, 상파울루를 둡니다. 지식 베이스 데이터는 원래 리전에만 저장되지만 입력 프롬프트와 출력 결과는 다른 리전에서 처리될 수 있습니다. 이 동작은 "automatically enabled for all knowledge bases with structured data store"이고, 끄는 방법은 문서에 없습니다([정형 지식 베이스의 교차 리전 추론](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html)). 서울에 만든 정형 지식 베이스라도 질문과 스키마 설명이 담긴 프롬프트와 그 출력이 국외 리전에서 처리될 수 있으므로, 데이터 위치 요건이 있는 조직은 도입 전에 이 조건을 검토해야 합니다.

두 관리형 경로는 LLM이 판단하는 자리가 달라서 맞는 질문도 다릅니다. GraphRAG는 문서가 S3에 있고 7개 리전 중 하나를 쓸 수 있으며, 검토하지 않은 추출을 근거 문서 찾기에만 쓸 때 맞습니다. 건수나 목록이 답인 질문에는 맞지 않습니다. 정형 검색은 Redshift가 이미 웨어하우스이고, LLM이 쓴 SQL을 행과 함께 보여 주며 검증할 수 있을 때 맞습니다. Q1처럼 같은 질문에 매번 같은 숫자가 나와야 하는 지표라면 SQL을 실행 단계에서 고정하는 지표 계층이 따로 필요합니다.

## 4. graphrag-toolkit: 문장 단위 사실로 짓는 lexical graph와 BYOKG-RAG

AWS Labs가 Apache-2.0으로 공개한 [graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit)에는 문서에서 그래프를 짓는 lexical-graph와 이미 있는 그래프에 질문하는 BYOKG-RAG가 들어 있습니다. lexical-graph에서는 청크마다 부르는 두 번째 LLM 호출 직후가 구축 시점 경계입니다. 그 뒤의 ID 해시와 병합은 결정적인 코드이므로, 어떤 노드가 합쳐질지는 LLM이 쓴 문자열에서 이미 정해집니다. BYOKG-RAG는 사람이 설계한 그래프를 쓰므로 구축 단계에 LLM이 없고, 질의에서는 답을 쓰는 LLM이 결과를 마지막으로 정합니다.

코드는 lexical-graph 태그 v3.21.1(커밋 6e71a3e, 2026-11-30)과 BYOKG-RAG 태그 v3.21.0(커밋 a241fb7, 2026-11-10) 기준입니다. COA v0.4.0이 고정한 3.21.0과는 `TopicBeamSearch`의 엔티티 상한만 달라 추출, ID, 쓰기 코드는 같습니다. 실행 결과는 모두 COA에 문서 1,351개를 넣은 실습에서 나왔습니다.

### 문장을 맥락 단위로 두는 세 층 그래프

lexical-graph는 청크를 답의 재료로 쓰는 보통의 RAG와 달리 문장 하나를 단위로 씁니다. 문서는 이것을 "the primary unit of context is not the chunk, but the *statement*"라고 적습니다([graph-model.mdx:39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39)). 그래프는 세 층으로 나뉩니다.

- 계보 층: `__Source__`(원문 문서)와 `__Chunk__`(청크)이고, 청크는 `__EXTRACTED_FROM__`으로 문서를 가리킵니다.
- 요약 층: `__Topic__`(주제), `__Statement__`(명제 문장), `__Fact__`(주어-관계-목적어 사실)입니다. 주제는 문서 하나 안에서만 유효하고, 사실은 말뭉치 전체에서 같은 문자열이면 한 노드라서 문서와 문서를 잇습니다.
- 엔티티 층: `__Entity__`와 엔티티 사이의 `__RELATION__`입니다. 엔티티는 `__SUBJECT__`, `__OBJECT__` 간선으로 사실에 붙습니다.

이 구조의 근거 논문은 Amazon이 KDD 2025에 낸 Hierarchical Lexical Graph입니다([Amazon, 2025](https://arxiv.org/abs/2506.08074)). 저자들은 다섯 데이터셋(MultiHop-RAG, SEC-10Q, NTSB, WikiHowQA, ConcurrentQA)에서 단순 청크 RAG보다 검색 재현율과 정답률이 평균 23.1%(상대값) 올랐다고 보고했습니다. 색인 LLM은 Claude 3 Sonnet, 저장소는 Neptune Analytics와 OpenSearch였습니다. 저자가 Amazon 소속이거나 Amazon 인턴 기간에 연구한 사람(제1저자, Queen's University)이라 독립 평가는 아닙니다.

<a href="/assets/images/lexical-graph-schema.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA가 문서 1,351개를 넣은 실행에서 손해사정 메모 CL00023이 lexical graph에 들어가는 방식. 청구 번호는 엔티티가 되지 않고 주제 이름과 사실 문자열 하나에만 남아서 '청구 -> 정비업체' 연결이 엔티티 사이의 간선으로 남지 않았고, 같은 정비업체는 분류 문자열 차이로 엔티티 노드 셋으로 갈라졌습니다. 그림의 데이터 문자열은 영어로 옮겼습니다">
  <img src="/assets/images/lexical-graph-schema.png" alt="COA가 문서 1,351개를 넣은 실행에서 graphrag-toolkit lexical graph가 메모 한 건을 Source, Chunk, Topic, Statement, Fact, Entity 노드로 바꾸는 구조와 청크당 두 번의 LLM 호출, 해시 ID와 정확 일치 병합. 청구 번호는 Topic과 사실 문자열 하나에만 남는다. 아래에는 같은 정비업체가 분류 문자열 차이로 엔티티 노드 세 개로 갈라진 예가 있다." />
</a>

COA 실습에서 `CL00023` 메모 한 건이 이 그래프에 남긴 것을 보면 구조가 구체적으로 보입니다. 이 메모의 정비업체 연결은 "견인 기사가 차량을 대성모터스 7호점(S07)로 안내했다고 피보험자가 진술함"이라는 문장에만 있습니다. 파서가 읽는 두 번째 LLM 호출(주제 추출)의 출력을 줄여 옮깁니다.

```text
topic: 손해사정 메모 CL00023
  entities:
    계약 P00713|계약
    AJ03|담당자
    대성모터스 7호점|정비업체
    견인 기사|직업
    렌트 업체|사업체
  proposition: 견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술했다.
    entity-entity relationships:
    견인 기사|안내|대성모터스 7호점
    대성모터스 7호점|코드|S07
  proposition: 렌트 업체가 정비업체와 같은 주소로 확인되었다.
    entity-entity relationships:
    렌트 업체|같은_주소|대성모터스 7호점
```

청구 번호 `CL00023`은 주제 이름과 사실 하나(`계약 P00713 | 관련 | 손해사정 메모 CL00023`)에만 남고 엔티티가 되지 않았습니다. 이 청크의 명제 8개와 사실-엔티티 간선 27개를 Neptune에서 읽어 보면, 정비업체 연결은 그래프에 들어 있지만 청크 → 명제 → 사실 → 엔티티 경로로만 닿고, 청구와 정비업체를 잇는 엔티티 간 간선은 없습니다.

### 청크마다 두 번 부르는 LLM과 배치 추론

추출 파이프라인은 `_configure_extraction_pipeline`이 순서대로 조립합니다([lexical_graph_index.py:380-528](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528)).

1. 청킹: 기본값은 `SentenceSplitter(chunk_size=256, chunk_overlap=25)`입니다.
2. LLM 호출 1, 명제 추출: 청크를 문맥 없이도 읽히는 원자적 명제로 나누고 대명사를 풉니다. `enable_proposition_extraction`의 기본값이 True입니다.
3. 선택 단계 `InferClassifications`: 청크 일부를 표본으로 뽑아 "the 5 most significant entity classifications"를 묻습니다. 말뭉치 단위로 한 번 드는 비용입니다.
4. LLM 호출 2, 주제 추출: 프롬프트 하나로 주제, 명제, `entity|label` 형식의 엔티티와 분류, `entity|RELATIONSHIP|entity` 관계, 속성을 모두 뽑습니다.
5. 선택 단계 `OntologyFilter`: LLM 호출이 없는 결정적 후처리입니다. 문서는 목적을 "consistency, not correctness"로 적습니다([ontology-guided-extraction.mdx:54](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54)).

청크 하나마다 LLM을 두 번 부릅니다. 호출 2가 끝난 뒤에는 LLM이 판단하는 단계가 없고, 코드와 임베딩 모델이 나머지를 맡습니다. 라이브러리 기본 모델은 추출에 `us.anthropic.claude-sonnet-4-6`, 임베딩에 영어 전용인 `cohere.embed-english-v3`입니다([config.py:36-41](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41)). COA는 추출에 Claude Haiku 4.5, 임베딩에 Cohere Embed v4를 설정했고, 엔티티 분류 추론과 Bedrock 배치 추론, 버전 관리를 켭니다. 온톨로지 지침은 주지 않아 `OntologyFilter`는 돌지 않았습니다.

배치 추론에는 하한이 있습니다. Bedrock 배치 작업 하나에 레코드가 100개 이상 필요해서, 그보다 적으면 툴킷이 "Not enough records to run batch extraction"을 남기고 실시간 호출로 넘어갑니다([batch_extractor_base.py:439-442](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/extract/batch_extractor_base.py#L439-L442)). COA는 한 번에 문서 1,000개씩 넘기고, 툴킷은 이를 COA가 정한 작업자 수(`EXTRACTION_NUM_WORKERS=4`, [sources-stack.ts:2406](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2406))만큼 네 조각으로 나눕니다. 이 수는 Fargate 작업의 4 vCPU와 같습니다([sources-stack.ts:2312](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2312)). 실습에서는 다음과 같이 돌았습니다.

| 단계 | 처리 | 시간 | 토큰(입력 / 출력) |
|---|---|---|---|
| 1차 명제 추출 | 배치 작업 4개 × 250레코드 | 약 9.5분 | 131만 / 42만 |
| 1차 주제 추출 | 배치 작업 4개 × 250레코드 | 약 9.5분 | 224만 / 53만 |
| 나머지 351개 청크 | 실시간 호출(추정) | 쓰기 단계와 겹친 구간 | 약 120만 / 30만(계정 전체 지표라 상한값) |
| 그래프·벡터 쓰기 | Neptune openCypher, OpenSearch Serverless 청크·주제 인덱스 | 약 79분(분당 문서 16~17개) | - |

나머지 351개 청크는 네 조각이 각 약 88개로 100개에 못 미쳐 실시간 호출로 넘어간 것으로 보입니다. 새 배치 작업이 생기지 않은 것을 보고 코드에서 추론했고, 대체 경고 줄은 받은 로그에 없었습니다.

등록부터 완료까지 1시간 49분이 걸렸고, 토큰은 표의 값을 더해 약 600만이었습니다. 나머지 351개 청크의 값이 계정 전체 지표라 이 합계도 상한입니다. `CL00023` 한 건은 명제 호출에 1,379 / 500, 주제 호출에 2,316 / 736 토큰을 썼습니다. 1차 1,000개 청크에서 주제 1,003개, 명제 5,565개, 사실 7,976개, 서로 다른 엔티티 이름 2,206개가 나왔습니다. 시간의 대부분은 LLM 추출이 아닌 쓰기 단계였고, 그동안 Neptune의 `ConcurrentModificationException`이 자주 나서 재시도가 반복됐습니다.

### 해시 ID와 정확 일치 병합: 한 정비업체가 노드 셋으로

lexical-graph는 노드 ID를 내용에서 만듭니다. `_create_node_id`는 각 값을 소문자로 바꾸고 공백을 `_`로 바꾼 뒤 `"{type}::{v1}::{v2}"`를 해시합니다([id_generator.py:221-242](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242)). 노드 종류별 해시 입력은 다음과 같습니다.

| 노드 | 해시 입력 | 같은 노드가 되는 범위 |
|---|---|---|
| 주제 | (문서 ID, 주제 문자열) | 한 문서 안 |
| 명제 | (주제 ID, 명제 문자열) | 한 주제 안 |
| 사실 | `"{주어} {관계} {목적어}"` 문자열 | 말뭉치 전체 |
| 엔티티 | (값, 분류) | 말뭉치 전체 |

같은 내용을 다시 넣으면 같은 ID가 나오므로 재처리에 안전하고, 문서를 넘어 엔티티와 사실이 자동으로 합쳐집니다. 그 대신 합쳐지는 조건이 정규화한 문자열의 완전한 일치뿐이고, 임베딩이나 퍼지 매칭으로 엔티티를 해소하는 단계는 없습니다. 1부의 '엔티티 해소: 정확 일치에서 사람 검토까지'에서 본 세 방식 가운데 가장 싸고 결정적인 첫 방식입니다([1부](https://bits-bytes-nn.github.io/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)).

문제는 엔티티 ID에 들어가는 분류 문자열입니다. 파서는 `entity|label` 줄을 `|`로 나눈 뒤 값에는 `clean()`을 적용해 괄호 안 내용과 앞뒤 공백을 지우지만, 분류에는 `_`를 공백으로 바꾸고 `title()`을 부르는 `format_classification`만 적용하고 공백을 지우지 않습니다([topic_utils.py:24-37, 112](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37)). 모델이 `대성모터스 7호점 | 정비업체`처럼 `|` 양옆에 공백을 넣으면 분류가 `" 정비업체"`가 되고, ID 생성이 앞의 공백을 `_`로 바꾸므로 `정비업체`와 다른 해시가 나옵니다. 한글에는 `title()`이 아무 일도 하지 않습니다.

파서는 엔티티를 주제 호출의 출력에서만 읽지만, 주제 호출의 입력인 명제 호출의 출력에 이미 `|` 양옆에 공백을 넣은 줄이 들어 있었습니다. COA는 두 호출에 같은 한국어 출력 지시를 붙이는데, 이 지시가 주제 추출의 응답 형식(`entities:` 같은 고정 라벨)까지 설명합니다. 그래서 `CL00023`의 명제 호출도 명제 앞에 `대성모터스 7호점 | 정비업체`처럼 공백을 넣은 `entities:` 줄을 썼고, 이 출력이 그대로 주제 호출의 입력이 됐습니다. 이 메모의 주제 호출은 공백 없이 썼지만, 다른 청크의 주제 호출이 입력의 이 형식을 따라 쓰면서 `" 정비업체"`가 나왔을 가능성이 있습니다(추정. 그 청크의 원시 출력은 받지 않았습니다). COA가 Neptune에 실제로 쓴 엔티티를 조회한 결과입니다.

```cypher
MATCH (e:`__Entity__<tenant>__`)
WHERE e.value CONTAINS '대성모터스 7호점'
RETURN e.value AS value, e.class AS class
```

```text
value              class
대성모터스 7호점     정비업체
대성모터스 7호점     " 정비업체"   (앞에 공백)
대성모터스 7호점     사업장
```

값은 `clean()`이 `(S07)`을 지워 셋 모두 같지만, 분류가 달라 엔티티 노드가 셋이 됐습니다. `사업장`은 공백 문제가 아니라 다른 청크에서 추출 모델이 새로 지은 이름입니다. COA가 켠 분류 추론은 선호 분류로 계약, 차량, 사고, 정비업체, 담당자 다섯 개를 골라 프롬프트에 넣었지만, 프롬프트는 새 분류를 만드는 것보다 이 목록을 먼저 쓰라고("in preference to creating a new classification")만 해서 모델은 목록 밖의 이름도 썼습니다. 같은 메모의 `렌트 업체`도 렌트 업체, 사업체, 정비업체, 렌트 서비스 제공자의 네 분류로 저장됐습니다. 호출마다 분류 이름이 달라지고 그 이름이 ID에 들어가므로, 어느 노드가 같은 대상인지까지 LLM이 정하는 셈입니다.

검색에도 영향이 있습니다. 그래프에서 엔티티를 찾는 질의는 키워드가 `값|분류` 형식이면 `search_str`과 `class`가 모두 같은 노드만 찾고, 값만 있으면 세 노드를 모두 찾되 사실 수로 따로 점수를 매깁니다([entity_provider.py:25-60](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60)). 정비업체에 붙은 사실이 세 노드에 흩어지므로, 사실 수로 이웃을 고르는 엔티티 네트워크 단계에서 각 노드의 순위가 실제보다 낮아집니다(코드에서 추론, 측정하지 않음).

툴킷에는 이를 줄이는 설정이 있습니다. `include_classification_in_entity_id`를 끄면 분류 없이 값만 해시하지만, 'Amazon(회사)'과 'Amazon(지명)'처럼 다른 대상도 합쳐집니다. 사람이 정한 선호 분류 목록을 주거나 온톨로지 지침으로 `OntologyFilter`를 켜면 이름을 정해 둔 목록 쪽으로 맞춥니다. 이 실습에서는 분류 추론이 만든 선호 분류만 들어갔고, 세 설정은 시험하지 않았습니다.

연결이 그래프에 있어도 꺼내기는 어려웠습니다. `대성모터스 7호점` 값을 가진 엔티티에서 3홉 안에 닿는 청크는 139개였습니다. COA의 `rag_retrieval`에 청구 번호를 넣어 "CL00023 견인 기사 정비업체 안내"로 물으면, 같은 견인 문장을 가진 다른 메모 넷(최고 0.508)에 밀려 `CL00023`은 5위(0.493)였습니다. 밀집 벡터 검색은 청구 번호가 정확히 같은지를 따로 보지 않습니다.

### UNWIND…MERGE로 쓰는 그래프와 버려지는 출처 메타데이터

빌드 단계의 모든 빌더는 매개변수 목록을 펼쳐 `MERGE`하는 openCypher 문 하나로 씁니다. 사실과 엔티티를 잇는 빌더의 문장입니다([fact_graph_builder.py:110-113](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113)).

```cypher
// 관계 이름은 __SUBJECT__ 또는 __OBJECT__ (코드에서는 변수)
UNWIND $params AS params
MERGE (fact:`__Fact__`{factId: params.fact_id})
MERGE (entity:`__Entity__`{entityId: params.entity_id})
MERGE (entity)-[:`__SUBJECT__`]->(fact)
```

`MERGE`의 키가 해시 ID이므로 정확 일치 병합 규칙이 여기서 그대로 실행됩니다. 툴킷의 기본 쓰기 묶음은 25개인데 COA는 `BUILD_BATCH_WRITE_SIZE=5`로 줄여 씁니다. 각 문은 최대 5번 재시도하고, 실습에서 본 `ConcurrentModificationException` 재시도도 이 경로로 보입니다(재시도 코드에서 추론). 여러 작업자가 같은 엔티티 노드를 동시에 `MERGE`하면 충돌하므로, 허브가 되는 엔티티가 많을수록 자주 날 것으로 보입니다(추정).

멀티테넌시는 라벨 이름에 테넌트 ID를 붙이는 방식입니다(`__Chunk__user123__`). 한 저장소 안에서 이름을 나눌 뿐이고, 코드 어디에도 접근 제어 경계는 없습니다. COA가 켜 둔 버전 관리는 같은 문서를 다시 넣을 때 이전 `__Source__`의 `valid_to`를 닫고 새 하위 그래프를 만듭니다. 사실과 엔티티는 문서끼리 공유하는 노드라서, 버전이 매겨지는 것은 문서·청크·주제·명제 쪽뿐입니다(ID 구조에서 추론).

출처 메타데이터는 일부가 사라집니다. 문서 메타데이터에서 값이 list, dict, set인 항목은 모두 빠집니다([metadata_utils.py:8-20](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20)). COA 실습에서는 모든 청크가 다음 경고를 남겼습니다.

```text
Metadata cannot contain collection-based items. The following items have been
removed: [... items: ['provenance', '__aws__versioning__id_fields__']]
```

뒤의 버전 필드는 바로 다시 채워지므로 문제가 없지만, COA가 문서마다 붙인 `provenance`는 그래프에 남지 않습니다. COA 저장소에 열린 이슈 #362가 이 현상입니다. 1부에서 검증된 지식과 검증되지 않은 추출을 한 저장소에 두려면 사실마다 출처를 남겨야 한다고 했는데, 이 버전에서는 문서 단위 출처를 목록 형태로 넣으면 버려지므로 문자열 필드로 풀어서 넣어야 합니다.

### 키워드를 고르는 LLM 호출 뒤의 결정적 검색

여기부터는 코드를 읽은 내용입니다. 기본 검색인 traversal search를 이 실습에서 직접 부르지는 않았고, COA의 Tier 3는 대안인 `TopicBeamSearch`를 썼습니다. `for_traversal_based_search`가 만드는 기본 검색은 다음 순서로 돕니다([lexical_graph_query_engine.py:68-146](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_query_engine.py#L68-L146)).

1. 키워드: 주제 인덱스(없으면 청크 인덱스)에서 다양성을 준 벡터 검색으로 상위 5개를 가져오고, LLM이 한 번 호출돼 키워드를 최대 3개 고릅니다.
2. 엔티티 찾기: 키워드와 `search_str`이 정확히 같은 엔티티를 찾고, 없으면 `STARTS WITH`로 다시 찾습니다.
3. 엔티티 네트워크: 시드마다 사실 수가 많은 이웃을 5개, 4개씩 두 홉 넓힙니다. `ec_max_depth` 기본값은 3이지만 루프가 `range(3, 1, -1)`이라 실제로는 두 홉입니다([entity_context_provider.py:49](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49)). 질문과 키워드로 재순위해 맥락 3개를 남깁니다.
4. 두 하위 검색기를 병렬로 돌립니다. `ChunkBasedSearch`는 청크 인덱스 벡터 검색(상위 10개) 뒤 청크 ← 주제 ← 명제로 확장하고, `EntityNetworkSearch`는 엔티티 네트워크 문자열을 질의로 같은 확장을 합니다. 재순위기는 둘 다 TF-IDF로 고정됩니다.
5. 결과는 중복 제거, 재순위, 가지치기, 자르기 같은 결정적 후처리 12단계를 하위 검색기 안에서 한 번, 합친 뒤에 한 번 더 거치고 마지막에 서식 단계를 지납니다([traversal_based_base_retriever.py:26-39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39)).

기본값은 결과 5개, 주제당 명제 10개, 전체 명제 200개입니다. 질의 하나에 LLM 호출은 키워드 선택 1회와 답 1회, 모두 두 번이고 그 사이의 검색은 결정적입니다. 결과를 마지막으로 바꾸는 것은 답을 쓰는 LLM입니다. 다만 첫 단계의 키워드 선택이 어떤 엔티티에서 출발할지를 정하므로, 같은 질문에서 키워드가 바뀌면 이후의 결정적 단계도 다른 결과를 냅니다.

대안인 `TopicBeamSearch`는 빔 너비 100, 깊이 6으로 같은 청크와 이웃 청크를 따라가고, 3.21.1부터 주제당 엔티티를 6개로 제한합니다. semantic-guided search는 문서에서 폐기 예정("Expected to be removed in future releases")이고 코드도 `deprecated/` 폴더로 옮겼지만, 여전히 부를 수 있고 폐기 경고는 나오지 않습니다([lexical_graph_query_engine.py:149-200](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_query_engine.py#L149-L200)).

### BYOKG-RAG: 설계된 그래프 위에서 LLM이 고르는 관계와 엔티티

BYOKG-RAG(bring your own KG)는 이미 있는 지식 그래프에 자연어로 질문하는 라이브러리입니다. 보험 예제라면 COA가 테이블에서 매핑으로 지어 Neptune에 올린 그래프가 대상이 됩니다. 이 실습에서는 BYOKG-RAG를 실행하지 않았고, 아래는 코드와 논문을 읽은 내용입니다.

질의 루프는 `query(query, iterations=2)`입니다([byokg_query_engine.py:180-347](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347)). 한 회차마다 KG-Linker라는 LLM 호출 한 번이 질문과 그래프 스키마를 받아 엔티티, 관계 경로, 초안 답, (Neptune이면) openCypher 질의를 한꺼번에 내놓습니다. 엔티티는 그래프의 모든 노드 이름에 대한 퍼지 문자열 매칭(thefuzz, 상위 3개)으로 노드에 연결합니다. 그다음 세 검색기가 돕니다. `AgenticRetriever`는 연결된 엔티티에서 최대 3걸음 걸으며 걸음마다 LLM에게 관계와 다음 엔티티를 고르게 하고, `PathRetriever`는 LLM이 제안한 `A -> rel -> B` 경로를 따라가고, `GraphQueryRetriever`는 LLM이 쓴 openCypher를 실행합니다. 린커가 `FINISH`를 내면 멈춥니다. 기본값에서 질문 하나에 LLM 호출은 2회차 × (린커 1 + 3걸음 × 2) = 14회에 답 생성 1회를 더해 최대 약 15회입니다. openCypher 전용 린커(`cypher_kg_linker`)를 넘기면 그 루프(기본 2회)가 앞에 더해집니다([byokg_query_engine.py:209-222](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L209-L222)).

1부의 '설계된 KG와 학습한 검색기'에서 본 ToG(Think-on-Graph)는 빔 너비를 정해 두지만, BYOKG-RAG의 agentic 검색기에 있는 `max_num_relations=5`, `max_num_entities=3`은 생성자에서 저장만 하고 어디서도 읽지 않으므로, 엔티티와 관계를 몇 개 남길지는 LLM이 정합니다([graph_retrievers.py:38-63](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L38-L63)). 코드가 정하는 상한은 반복 3회(`max_num_iterations=3`)와, 재순위기를 넘겼을 때 LLM에게 보일 관계 후보 20개와 트리플 50개입니다([graph_retrievers.py:153-156](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L153-L156))([graph_retrievers.py:89-92](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L89-L92), [graph_retrievers.py:124](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L124)).

근거 논문은 Amazon의 프리프린트(2025)로, Claude 3.5 Sonnet 기준으로 네 KG에서 가장 강한 기준 방법보다 평균 4.5%p 높았다고 보고합니다([Amazon, 2025](https://arxiv.org/abs/2507.04127)). 코드 기본값은 논문 실험과 몇 군데가 다릅니다.

| 항목 | 논문 실험 | 코드 기본값 |
|---|---|---|
| 엔티티 연결 | 문자열과 bge-m3 임베딩을 함께, 상위 3개 | 퍼지 문자열만, 상위 3개. 혼합 매처는 선택 |
| 텍스트 기반 검색 | agentic 검색과 함께 상위 10개 | 꺼져 있음 |
| 관계·트리플 가지치기 | Graph Reranker 기준 방법과 scoring 변형에서 bge 재순위기, 관계 20개 | 재순위기를 넘길 때만 |
| 종료 | 새 엔티티가 없으면 스스로 종료 | 린커의 `FINISH` 태그 |

LLM이 쓴 openCypher를 실행하므로 쓰기 방지가 중요합니다. `is_query_safe`는 `CREATE`, `MERGE`, `DELETE`, `CALL` 같은 쓰기·호출 키워드를 NFKC 정규화와 주석 제거 변형까지 검사해 막습니다([graph_retrievers.py:376-408](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408)). `CALL`을 막으므로 Neptune Analytics의 벡터 검색이나 그래프 알고리즘 프로시저도 생성된 질의에서는 쓸 수 없습니다. [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101)가 이 검사를 "defence in depth"로 다루라고 하듯, 실제 쓰기 방지는 읽기 권한만 준 IAM 역할이 맡습니다.

보험 예제에 BYOKG-RAG를 쓴다면 관계 질문의 후보를 찾는 데까지가 적당하다고 봅니다. Q2는 같은 정비업체와 손해사정인을 거친 청구의 빠짐없는 집합과 날짜 비교를 요구하는데, 이 라이브러리에서 그 일을 하는 것은 LLM이 쓴 openCypher이거나 LLM이 걸으며 고른 트리플이고, 마지막 목록은 답을 쓰는 LLM이 정합니다. 매핑으로 지은 그래프라도 답을 쓰는 LLM이 목록을 정한다면, 1부에서 Q2를 정형 데이터 질의로 보낸 이유가 그대로 남습니다.

## 5. unified-kg-rag로 보험 메모에 네 방법을 돌려 보기

1부에서 비교한 네 GraphRAG 방법을 같은 보험 메모에 돌려 보니, 메모에만 있는 정비업체 연결은 찾은 것이 모두 맞았지만 여러 실행을 합쳐도 9건 가운데 4건이었습니다. Q4의 세 수법은 `mix`·`tree`·`auto`가 모두 이름으로 들었지만 건수는 검색된 메모만 센 값이었고(렌트 1건), 전역 검색(`global`)은 렌트 신호를 사기 수법에서 뺐습니다. 건수는 어느 방법도 세지 못했습니다. 1부가 추정으로만 적은 세 가지가 모두 실제로 나타났습니다. 표기가 다르면 한 대상이 여러 엔티티로 나뉘고, 그래프 검색은 집합이 아니라 순위를 돌려주며, 추출 그래프에서 센 개수는 믿기 어렵습니다.

[unified-kg-rag-on-aws](https://github.com/awslabs/unified-kg-rag-on-aws)는 AWS Labs가 Apache-2.0으로 공개한 프레임워크로, Microsoft GraphRAG(`local`, `global`), LightRAG(`mix`), HippoRAG 2(`ppr`), RAPTOR(`tree`)를 색인 하나 위에서 돌리고, 검색 방법을 LLM이 고르는 `auto`도 둡니다. 0.4.0(2026-12-02, 태그 커밋 7aa82d9)이 PyPI에 올라온 첫 릴리스입니다. 문서 1,351개 전체를 넣었고 Bedrock 비용은 모두 5.58달러였습니다.

### 한 번의 추출을 네 방법이 함께 쓰는 파이프라인

실행은 로컬 모드로 했습니다. 그래프, 벡터, 문서 상태는 SQLite에 두고 모델만 Bedrock으로 불렀으므로 Neptune, OpenSearch, DynamoDB 같은 AWS 리소스는 만들지 않았습니다. AWS에 배포하면 그래프는 Neptune Database에 Gremlin으로만 쓰고 BM25와 벡터는 OpenSearch가 맡습니다([AWS Open Source Blog](https://aws.amazon.com/blogs/opensource/unified-knowledge-graph-rag-on-aws-graphrag-and-lightrag-on-one-stack/)). 모델은 us-east-1에서 `global.` 교차 리전 추론 프로필로 불렀습니다.

| 역할 | 모델 |
|---|---|
| 추출, 누락 보완(gleaning), 커뮤니티 보고서, 질의 엔티티 추출 | Claude Haiku 5.5(도구 기본값 Sonnet 5.5에서 바꿈), `ingestion_effort: low` |
| 라우팅, 전역 검색의 map, 설명 요약 | Claude Haiku 5.5(도구 기본값) |
| 답 생성 | Claude Sonnet 5.5(도구 기본값) |
| 임베딩, 재순위 | Titan Text Embeddings V2(1,024차원), Cohere Rerank 3.5 |

gleaning은 추출을 마친 텍스트에 "놓친 것은?"을 다시 물어 엔티티와 관계를 더 뽑는 단계입니다. 추출 모델을 Haiku로 바꾼 것은 비용 때문입니다. 도구 기본값(Sonnet 5.5, 높은 effort, gleaning 3회)으로 문서 24개를 넣은 시험 실행은 1달러 예산에 걸려 gleaning 도중 멈췄고, 이대로면 전체 말뭉치에 35~100달러가 들 것으로 추정됐습니다. 이 시험 실행에서는 100자 남짓한 메모 하나에 추출 출력이 약 1,770토큰(사고 과정과 한국어 설명이 든 XML)이었습니다. 최종 실행은 Haiku 5.5, 낮은 effort, gleaning 1회(Microsoft GraphRAG의 기본값)였고, 시험 실행 세 번에 1.53달러를 썼습니다. 언어는 `source_language`와 `target_language`를 모두 `ko`로 둬서 번역 없이 한국어로 추출했습니다. 프롬프트는 영어 그대로이고 설명만 `target_language`로 쓰게 하므로, 엔티티 이름과 설명, 보고서는 한국어로, 관계 유형(`GUIDES_TO`)과 엔티티 유형은 영어로 나왔습니다.

색인은 13단계를 체크포인트로 끊어 가며 돌고, 22분(1,329초) 동안 3.31달러가 들었습니다.

| 단계 | 하는 일 | LLM 호출 | 입력 / 출력 토큰 | 비용 | 시간 |
|---|---|---|---|---|---|
| 파싱, 로딩, 청킹 | 문서가 모두 52~457자(메모는 평균 100자 남짓)라 최소 청크 크기 250토큰 미만이므로 문서 하나가 텍스트 단위 하나 | 0 | - | 0 | 0.4초 |
| 그래프 추출 | 텍스트 단위마다 엔티티와 관계, 한국어 설명 | 1,354 | 343만 / 181만 | 1.01달러 | 338초 |
| gleaning 1회 | 1,351개 중 1,348개에서 항목이 늘어남 | 1,351 | 467만 / 291만 | 1.63달러 | 588초 |
| 이름 병합 | 이름 키로 결정적 병합, 긴 설명만 LLM 요약 | 59 | 19만 / 1.6만 | 0.03달러 | 11초 |
| 커뮤니티 | 계층 Leiden 군집과 커뮤니티마다 LLM 보고서 1개 | 493 | 178만 / 89만 | 0.56달러 | 216초 |
| 인덱스 | Titan 임베딩, SQLite 벡터·BM25·그래프 | 0 | - | 0.02달러 | 121초 |
| 요약 트리 | RAPTOR 3층, 요약 247개 | 247 | 28만 / 5만 | 0.06달러 | 53초 |

Leiden은 서로 촘촘히 연결된 노드끼리 묶는 군집 알고리즘이고, 계층 Leiden은 그 묶음을 다시 묶어 여러 층의 커뮤니티를 만듭니다. LLM 호출은 모두 3,504회, 입력 1,036만 토큰(그중 664만은 프롬프트 캐시 읽기), 출력 568만 토큰이었습니다. 추출 프롬프트가 약 2,000토큰인데 메모는 60토큰 안팎이라 추출 입력의 78%가 캐시에서 읽혔고, 출력은 메모 길이의 약 20배였습니다. 결과는 엔티티 2,819개, 관계 5,787개, 커뮤니티 보고서 493개였습니다. 도구는 한글 한 음절을 1토큰으로 어림해 실행 전 비용(`--estimate`)을 내는데, 추출 입력에서 Bedrock이 보고한 토큰(343만)이 이 어림(224만)보다 53% 많았으므로 한국어 말뭉치에서는 추정치에 그만큼 여유를 두기를 권합니다.

이 구현과 논문이 가장 크게 다른 점은 색인 하나를 여러 방법이 함께 읽는다는 것입니다. 기본 설정의 색인은 GraphRAG와 LightRAG에 필요한 것을 합쳐 짓고, HippoRAG 2도 이 색인을 씁니다([retrieval-graphrag-lightrag.md:95-101](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/docs/design/retrieval-graphrag-lightrag.md#L95-L101)). 관계는 GraphRAG 방식의 추출을 함께 쓰므로 LightRAG의 관계 키워드 추출([retrieval-graphrag-lightrag.md:533](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/docs/design/retrieval-graphrag-lightrag.md#L533))과 HippoRAG의 OpenIE 트리플 추출은 돌지 않습니다. 저장소는 방법마다 논문과 다른 점을 표로 적고, 매주 원래 구현(Microsoft GraphRAG, LightRAG, HippoRAG, RAPTOR 참조 코드)을 같은 입력으로 돌려 비교합니다. 이 실습에 영향이 큰 차이만 추리면 다음과 같습니다.

| 방법 | 논문·원래 구현 | unified-kg-rag 0.4.0 |
|---|---|---|
| 공통 | 밀집 검색, 고정 크기 청크 | `global`을 뺀 모든 방법이 BM25, kNN, 그래프 신호를 RRF(Reciprocal Rank Fusion, 각 결과 목록에서의 순위 역수를 더해 합치는 방식)로 합친 뒤 Bedrock 재순위. 청크는 LLM이 경계를 정하는 250~2,000토큰 |
| 공통 | 도메인에 맞춘 엔티티 유형 | 일반 유형 7개(PERSON, ORGANIZATION, LOCATION, CONCEPT, OBJECT, EVENT, TEMPORAL) |
| GraphRAG `local` | 질문을 임베딩해 엔티티를 찾음(LLM 호출 없음) | LLM이 질문에서 엔티티 이름을 뽑아 하나씩 찾고, 그래프를 3홉까지 넓힘 |
| GraphRAG `global` | 한 층의 보고서 전체를 섞어 map, 그 뒤 reduce 호출 | 순위순 최대 99개를 map, reduce 호출 없이 요점과 인용 보고서 4,000토큰으로 답 |
| HippoRAG 2 `ppr` | 그래프 전체에 PPR(Personalized PageRank, 질문에서 찾은 시드 노드로 되돌아가는 확률을 둔 PageRank), LLM이 상위 트리플을 거르는 인식 기억 단계, 동의어 간선 | 시드 주변의 제한된 이웃에만 PPR, 거르는 단계 없음(질의당 LLM은 답 1회), 동의어 간선 없음 |
| RAPTOR `tree` | UMAP과 GMM, 군집당 3,500토큰, 요약 100토큰 | PCA와 k-means, 군집당 8,000토큰, 요약 300토큰, 평평하게 편 트리를 혼합 검색 |

추출과 gleaning이 그래프를 정하고, 그 위에서 LLM이 커뮤니티 보고서와 요약 트리를 씁니다. 아무도 이 결과를 검토하지 않고 바로 검색 대상으로 쓰므로, 색인이 끝날 때까지 LLM이 결과를 바꿀 수 있습니다.

### 다섯 노드로 갈라진 대성모터스 7호점

`CL00023`은 메모에만 정비업체 연결이 있는 9건 중 하나입니다. 이 메모를 가리키는 엔티티는 14개이지만, 청구 노드 `CL00023`에 붙은 간선은 `AJ03 -[MANAGES]-> CL00023`과 계약 번호로 가는 간선 둘뿐입니다. 정비업체에는 `견인 기사 -[GUIDES_TO]-> 대성모터스 7호점(S07)`과 `입고 기록 -[PENDING_CREATION]-> 대성모터스 7호점(S07)`으로만 닿고, 청구와 정비업체를 잇는 간선은 없습니다. 렌트 수법의 단서인 `대차 기간 -[EXCEEDS_DURATION_OF]-> 수리 기간`과 `렌트 업체 -[SAME_ADDRESS_AS]-> 정비업체`도 여러 메모가 공유하는 허브 노드 사이의 간선이라 이 청구에 묶이지 않습니다. COA의 렉시컬 그래프에서 `CL00023`이 엔티티가 되지 못하고 주제 이름에만 남았던 것과 결과가 비슷합니다.

정비업체 S07을 언급한 메모 140건은 다섯 노드로 나뉘었습니다.

| 노드 | 유형 | 인용한 메모 수 |
|---|---|---|
| `대성모터스 7호점` | location | 130 |
| `대성모터스 7호점(S07)` | organization | 10 |
| `S07` | location | 7 |
| `대성모터스 7호점 입고` | event | 1 |
| `대성모터스 7호점 (location)` | 유형 없음 | 1 |

추출 프롬프트가 "Use EXACT names as they appear in source text"를 요구하므로 이름이 적힌 그대로 남습니다. 병합 키 `compact_name_key`는 대소문자를 맞추고, 법인 형태를 떼고, 문자와 숫자 사이를 띄우고, 한글 옆의 공백을 지웁니다([names.py:45-62](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/unified_kg_rag/domain/ingestion/names.py#L45-L62)). 그래서 `대성모터스7호점`과 `대성모터스 7호점`은 합쳐지지만, 뒤에 붙은 `(S07)`은 다른 키가 됩니다. 이름이 비슷한 엔티티까지 합치는 `fuzzy_entity_resolution`은 기본으로 꺼져 있고, 이 실행에서 이름 키 다음 단계가 합친 엔티티는 0개였습니다. 메모의 표기가 갈린 그대로 노드도 갈렸습니다. 테이블에 연결이 있는 메모는 "대성모터스 7호점에"로, 메모에만 연결이 있는 메모는 "대성모터스 7호점(S07)로"로 적혀 있었고, 메모에만 연결이 있는 9건 가운데 5건이 갈라진 노드 `대성모터스 7호점(S07)`에만 붙었습니다.

graphrag-toolkit의 lexical-graph와 비교하면 같은 원인이 다른 자리에서 드러납니다. lexical-graph는 값에서 괄호 내용을 지워 `(S07)` 문제는 없었지만 분류 문자열 때문에 노드 셋이 됐고, unified-kg-rag는 분류를 키에 넣지 않지만 괄호를 남겨 노드 다섯이 됐습니다. 두 구현 모두 정규화한 이름이 정확히 같아야 합치므로, 1부의 '한국어 문서에서 아직 측정되지 않은 추출기'에서 추정한 위험대로 표기 차이가 다른 노드로 남는 일이 두 구현 모두에서 일어났습니다([1부](https://bits-bytes-nn.github.io/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)). 띄어쓰기만 다른 이름은 unified-kg-rag의 병합 키가 합쳤습니다. 반대로 손해사정인 `AJ03`은 메모 169건에 걸친 깨끗한 노드 하나였습니다. 코드 하나만 있는 이름은 갈릴 여지가 적습니다.

일반 유형 7개도 영향을 줬습니다. `차량` 노드 하나가 메모 1,132건을 인용하고, `견적서`가 996건, `피보험자`가 196건을 인용합니다. 말뭉치의 모든 차량이 한 노드라는 뜻입니다. 관계 5,787개 가운데 청구 노드와 S07 노드를 잇는 것은 7개뿐이고, S07 쪽 관계 가운데 가장 많은 것은 `차량 -[LOCATED_IN]-> 대성모터스 7호점`(98건)입니다. 그래서 청구와 정비업체의 연결은 그래프의 간선보다 같은 메모에 함께 나온다는 사실(각 엔티티의 `text_unit_ids`)에 남아 있습니다. S07 커뮤니티의 보고서는 "동일 사고 건에 대해 입고 장소 기록이 일관되지 않음"이라는 근거 없는 내용을 적었는데, 모든 차량이 합쳐진 `차량` 허브에서 나온 것으로 보입니다. 보고서는 사기, AJ03, 렌트 수법을 언급하지 않았습니다.

### Q2: 메모에만 있는 9건 가운데 찾은 4건

Q2는 두 문장으로 물었습니다. 정답은 테이블로 찾을 수 있는 47건과 메모에만 연결이 있는 9건입니다. 메모에는 접수일이 없고 사고일만 있으므로, 365일 조건은 어떤 방법도 정확히 적용할 수 없습니다.

- Q2a: `CL00044와 정비업체·손해사정인이 같고 접수일 차이 365일 이내인 다른 청구는?`
- Q2b: `CL00044와 같은 정비업체로 견인·안내됐다는 내용이 손해사정 메모에만 있고 시스템에는 입고 기록이 없는 청구 중, 담당 손해사정인도 CL00044와 같은 청구는?` (정비업체와 손해사정인 이름을 넣지 않음)

검색 설정은 모두 기본값(`top_k` 10, 맥락에 텍스트 단위 20개)이고, 질문과 방법마다 한 번씩 돌렸습니다.

| 방법 | Q2a: 답에 든 정답(56건 중) | Q2b: 메모에만 있는 9건 중 |
|---|---|---|
| `local` | 1(테이블 1) | 0. 다른 정비업체의 메모 10건을 나열하고 확인할 수 없다고 답했습니다 |
| `global` | 0. "사용 가능한 데이터에서 이 질문에 답할 관련 정보를 찾지 못했습니다." | 0 |
| `mix` | 3(테이블 1, 메모 2: CL00442, CL00972) | 2(CL00442, CL00935) |
| `ppr` | 2(테이블 2) | 1(CL00442) |
| `tree` | 4(테이블 4). 사고일로 CL00924, CL00979를 맞게 뺐습니다 | 1(CL00442) |
| `auto` | 1(`local` 경로) | 3(`mix` 위에서 여러 번 검색하는 `iterative` 경로: CL00150, CL00442, CL00935) |

답에 청구를 적은 실행은 모두 질문 조건에 맞는 청구만 적었습니다. 청구를 적은 Q2a의 답은 모두 맥락에 접수일이 없어 사고일로 대신 판단했다고 밝혔습니다. Q2b에서 `ppr`과 `tree`가 함께 든 CL00979는 메모에만 S07과 AJ03이 있는 청구로, 사고일이 2024-12-18이라 Q2의 정답에서는 빠지지만 날짜 조건이 없는 Q2b의 문구에는 맞습니다. 모든 실행을 합치면 9건 중 CL00150, CL00442, CL00935, CL00972의 4건을 찾았고, CL00023, CL00222, CL00323, CL00535, CL00740은 한 번도 나오지 않았습니다.

못 찾은 5건 중 3건은 갈라진 노드 `대성모터스 7호점(S07)`에만 붙었지만, 같은 처지인 CL00442와 CL00935는 찾았으므로 노드 분리만으로는 설명이 안 됩니다. Q2a에서는 맥락 창이 상한을 정했습니다. 답을 쓰는 LLM이 읽는 텍스트 단위는 20개인데 정답은 56건이라, 다 맞혀도 재현율에 상한이 있습니다. Q2b는 사정이 다릅니다. 날짜 조건 없이 맞는 메모는 9건에 CL00662와 CL00979를 더한 11건이라 20자리에 다 들어갈 수 있는데도, 한 실행이 찾은 것은 최대 3건이었습니다. 상위 맥락을 보면 다른 정비업체로 견인·안내됐다는 같은 문장의 메모가 대부분이어서, 정답 메모가 검색 순위에서 밀린 것으로 보입니다(추정). `local`은 질문에서 `CL00044`, `정비업체`, `손해사정인`, `접수일`을 엔티티로 뽑았지만 `CL00044` 노드에는 AJ03과 계약 번호로 가는 간선만 있어서, 이웃을 넓혀도 정비업체에 닿지 못하고 AJ03이 맡은 다른 정비업체의 메모를 가져왔습니다.

1부의 '보험 예제: 순위와 집합의 차이'는 HippoRAG 2가 상위 5개 문단만 넘기면 9건 가운데 적어도 4건이 조용히 빠진다고 봤습니다. 이번에는 텍스트 단위 20개를 넘겼는데도 더 많이 빠졌습니다. 찾은 것은 정확했으므로, 그래프 검색은 메모에만 있는 연결의 후보를 찾는 데 쓰고 빠짐없는 목록은 다른 방법으로 만들어야 한다는 1부의 결론과 일치합니다.

### Q4: 수법 이름은 나왔지만 건수는 검색된 메모의 수

Q4는 `2026년 사기 의심 청구에서 반복되는 수법과 건수는?`으로 물었습니다. 정답은 부품 과다 청구 36건, 허위 렌트 기간 47건, 고의 후미 추돌 33건입니다.

| 방법 | 부품 과다 청구 | 허위 렌트 기간 | 고의 후미 추돌 | 그 밖에 든 것 |
|---|---|---|---|---|
| `local` | 12 | 언급 없음 | 1 | 고의 파손 |
| `global` | 건수 없이 반복 패턴으로 언급 | 렌트 업체와 정비업체의 주소 공유를 사기 수법이 아닌 참고 사실로만 언급 | 건수 없이 반복 패턴으로 언급 | 고의 파손, 무면허, 경주, 입고 미등록 |
| `mix` | 13 | 1 | 1 | 입고 미등록 4, 고의 파손 2 |
| `ppr` | 19(유일한 수법) | 언급 없음 | 언급 없음 | |
| `tree` | 15 이상 | 1 | 6 | 경주 2 |
| `auto`(`mix` 경로) | 14 | 1 | 2 | 고의 파손 1 |

세 수법을 모두 이름으로 든 것은 `mix`, `tree`, `auto`(`mix` 경로)였습니다. 다만 세 방법 모두 검색된 메모만 세었기 때문에 허위 렌트 기간은 1건, 고의 후미 추돌은 1~6건에 그쳤고, 가장 큰 수법인 허위 렌트 기간(47건)이 가장 작게 나왔습니다. `global`은 부품 과다 청구와 고의 후미 추돌을 반복 패턴으로 들었지만, 렌트 업체와 정비업체의 주소 공유는 '사기 수법으로 명시되지 않은 관련 사실'로 따로 두었습니다. 건수는 데이터에 없다며 적지 않았고, "동일 차량 반복 사고"를 가장 비중 있는 패턴으로 앞세웠으며, 약관상 면책 사유(고의 파손, 무면허, 경주)를 사기 수법과 섞었습니다. 나머지 방법의 숫자는 모두 맥락에 들어온 텍스트 단위를 센 값이라 최대 19~20이고, 답도 "검색된 메모만 센 것"이라고 밝혔습니다.

질문의 두 조건은 메모로 거를 수 없었습니다. `fraud_suspect`는 `claim` 테이블에만 있고 메모에는 '사기'라는 낱말이 한 번도 나오지 않습니다. 질문과 겹치는 낱말은 '청구'뿐인데, '청구'가 들어 있는 메모 48건이 모두 부품 과다 청구 수법의 메모("교환 청구")라서 BM25와 재순위기가 이 메모로 자리를 채운 것으로 보입니다(추정, 측정하지 않음). 추출 그래프 위에서 센 개수는 맥락 창의 크기를 넘지 못했습니다. 1부에서 정한 순서대로 엔진이 `fraud_suspect`와 `loss_date`로 116건을 먼저 거르고, 그 메모만 LLM에게 읽혀야 수법별 건수를 셀 수 있습니다.

### 질의 비용과 지연, 라우터의 선택

질의 18회에 0.74달러가 들었습니다. 질의 하나는 6.0~23.7초, 0.005~0.084달러였습니다.

| 방법 | 질의당 LLM 호출 | 입력 토큰 | 지연 | 비용 |
|---|---|---|---|---|
| `ppr`, `tree` | 1(답만) | 0.36만~0.58만 | 8.4~20.1초 | 0.013~0.033달러 |
| `local` | 2(질의 엔티티 추출, 답) | 1.5만~1.6만 | 14.7~18.6초 | 0.039~0.046달러 |
| `mix` | 2(키워드 추출, 답) | 3.0만~3.4만 | 12.7~19.3초 | 0.065~0.083달러 |
| `global` | 4~5(Haiku map 4회와 답. Q2a는 4회) | 4.2만~4.7만 | 6.0~23.7초 | 0.005~0.034달러 |
| `auto` | 고른 방법보다 Haiku 2회 더 | 1.8만~6.4만 | 15.5~20.5초 | 0.041~0.084달러 |

`global`은 입력 토큰이 많지만 대부분 Haiku가 읽어 비용이 낮았습니다. 루트 층 보고서 21개(39,887토큰)를 map 호출 4회로 읽고 reduce 호출은 하지 않았습니다. 저장소 README에 적힌 저자 측정값은 짧은 단락 3,318개(약 28만 단어)를 기본 모델로 색인하는 데 Bedrock 호출 16,069회와 371.64달러(2026년 11월 정가), 질의당 0.016~0.06달러입니다([README.md:117](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/README.md#L117)). 모델과 설정이 달라 이 실습과 바로 비교할 수는 없습니다. graphrag-toolkit에서 본 COA의 렉시컬 그래프 색인과도 모델, 배치 여부, 저장소가 달라 시간과 토큰을 나란히 놓고 비교하지 않습니다.

`auto`는 빠른 모델 계층의 LLM이 `local`, `mix`, `global`, `iterative` 가운데 하나를 고릅니다. `tree`와 `ppr`은 기본 설정에서 고를 수 있는 목록에 없습니다. 라우터는 Q2a를 `local`로, Q2b를 `iterative`로, Q4를 `mix`로 보냈습니다. Q4에서는 `mix`도 세 수법을 모두 들었으므로 라우터의 선택이 결과를 해치지는 않았습니다. 라우팅 비용은 질의당 0.002달러 정도로 작지만, 경로를 LLM이 고르면 질의 시점에서 LLM이 정하는 범위가 검색 방법까지 넓어집니다.

### 이 실행으로 말할 수 없는 것

- 질문과 방법마다 한 번씩만 돌렸습니다. 같은 조합을 다시 돌렸을 때 답이 얼마나 바뀌는지, 라우터가 같은 방법을 고르는지는 모릅니다.
- 추출은 도구 기본값이 아닌 Haiku 5.5, 낮은 effort, gleaning 1회로 했습니다. Sonnet 5.5와 gleaning 3회인 기본값이면 그래프가 달라질 수 있습니다. 시험 실행에서 높은 effort의 Haiku는 추출 출력 토큰을 낮은 effort의 약 3배 썼습니다.
- 로컬 모드의 SQLite 검색에는 한국어 형태소 분석기 Nori가 없어 BM25가 한글을 겹치는 두 글자 단위(bigram)로 잘랐습니다. OpenSearch를 쓰는 배포 구성(`nori`, 또는 CDK 스택이 대신 쓰는 `cjk_script_split`)과는 검색 순위가 다를 수 있습니다.
- 문서가 52~457자로 짧아 청킹이 한 번도 문서를 나누지 않았습니다. 긴 문서에서 LLM 청커가 어떻게 자르는지는 이 실습으로 알 수 없습니다.
- 증분 색인은 실행하지 않았습니다. v0.4.0 [설계 문서의 커뮤니티 증분 처리 절](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/docs/design/incremental.md#L580-L596)에 따르면 증분 실행은 바뀐 부분만 군집해 커뮤니티와 보고서를 덧붙이고, 지워진 텍스트 단위와 남은 텍스트 단위를 함께 가진 커뮤니티의 구성원은 전체 재색인 전까지 그대로 둡니다. 다만 그 보고서는 지워진 텍스트 단위를 인용했다면 남은 내용으로 다시 씁니다. 커뮤니티 구성을 처음부터 다시 나누는 것은 전체 재색인뿐이고, 그 시점은 `indexing.community_drift_threshold`가 알려 줍니다.
- 답은 정답 파일과 대조해 글쓴이가 직접 채점했습니다. Q2b는 정비업체와 손해사정인 이름을 빼고 글쓴이가 만든 문장입니다. `drift`와 LightRAG의 `hybrid`는 돌리지 않았습니다.
- 엔티티 유형을 청구, 정비업체, 손해사정인으로 정해 주는 `entity_types` 설정과 퍼지 엔티티 해소는 시험하지 않았습니다.

### 후보를 찾는 데까지만 쓸 그래프 검색

네 방법은 메모에서 연결 후보를 정확하게 찾아 출처 메모와 함께 내놓았습니다. Q2a의 전체 목록과 Q4의 건수는 맥락 창의 크기 때문에 얻지 못했고, Q2b는 정답 메모가 검색 순위에서 밀린 탓으로 보입니다. 엔티티가 갈린 원인은 정확 일치 병합과 원문 그대로 둔 이름이었습니다. 보험 메모처럼 코드(`S07`, `AJ03`)가 이름 옆에 붙는 문서라면, 1부의 '사실 단위의 출처: 네임드 그래프와 트리플 항'에서 본 대로 Q2의 메모 연결은 코드를 규칙으로 읽어 `claim_shop_link` 테이블에 쓰고 정형 데이터 질의로 세는 구성이 맞습니다. Q4는 엔진이 거른 116건만 LLM에게 읽혀 수법을 찾고, 건수는 라벨을 단 뒤 엔진이 셉니다. 그래프 검색은 코드도 정확한 이름도 없는 메모를 찾을 때 남겨 둡니다.

## 6. COA: 매핑은 코드가, 선택은 LLM이

COA는 사람이 승인한 카탈로그에서 온톨로지, 매핑, 셰이프를 코드로 만들고, LLM에게는 카탈로그 초안과 질문마다 경로와 질의를 고르는 일을 맡깁니다. 아래에서는 보험 데이터가 지나는 단계를 차례로 따라갑니다.

Context Ontology Accelerator(COA)는 AWS가 2026년 7월 31일 v0.1.0으로 공개한 오픈 소스로, 라이선스는 Apache-2.0이고 저장소는 PR을 받지 않는 읽기 전용 미러입니다(2026년 12월 기준 최신 v0.4.0, 2026-12-07). 사용자 계정에 직접 배포하는 애플리케이션이며, 문서에 따르면 `make deploy-dev`로 CDK 스택 17개와 커넥터를 약 40분에 배포하고(이번 실행은 커넥터 스택을 합쳐 18개, 약 47분), 기본 구성은 질문을 하나도 받지 않아도 한 달 약 1,600달러(시간당 약 2.2달러, us-east-1 온디맨드)가 듭니다([deploying.md:516](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516), [getting-started.md:195-197](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197)). 하는 일은 세 단계입니다. Scan은 Glue 같은 정형 원천의 메타데이터와 S3 문서를 읽고, Model은 승인된 카탈로그로 OWL 온톨로지와 R2RML 매핑을 만들어 온톨로지는 Neptune에 올리고 매핑은 S3에 두며, Serve는 질문을 받아 지표, SQL·SPARQL, 문서 그래프 가운데 한 경로로 답합니다. A-Box(개별 청구·계약 같은 사실)는 물질화하지 않고 Ontop이 SPARQL을 SQL로 바꿔 원천에서 실행하므로, [1부](https://bits-bytes-nn.github.io/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서 본 OBDA(질의를 SQL로 다시 쓰는 가상 지식 그래프) 구성입니다.

<a href="/assets/images/coa-architecture.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0을 실제로 실행한 구조(2026년 12월 14일, 합성 보험 데이터). 단계 번호는 아래 표의 여덟 단계를 따릅니다">
  <img src="/assets/images/coa-architecture.png" alt="COA v0.4.0 실행 구조. 구축 시점에는 1 네임스페이스와 태그, 2 스캔, 3 보강, 4 검토, 5 온톨로지 생성, 6 검증과 승인, 7 배포가 이어지고, 문서 지식 그래프 구축은 번호 없는 별도 줄로 돈다. 질의 시점인 8 서빙에서는 라우터가 경로를 고른 뒤 SQL 방화벽, Athena, 결과 행의 SHACL 검사를 거친다. 단계마다 LLM, 코드, 사람 중 누가 결정하는지 표시돼 있다." />
</a>

*COA 저장소의 아키텍처 그림([aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator), Apache-2.0)을 바탕으로 다시 그렸습니다.*

실행은 2026년 12월 14일 us-east-1에 배포한 v0.4.0(커밋 9318d98)에서 했습니다. 콘솔은 쓰지 않고 REST API, AgentCore 스트리밍 엔드포인트, MCP로만 호출했습니다. 입력은 1장의 합성 보험 데이터 전체(테이블 8개, 문서 1,351개)입니다. 아래 표는 정형 데이터가 지나간 여덟 단계와 단계마다 판단하는 주체입니다.

| 순서 | 단계 | 입력 | 판단하는 주체 | 출력 | 이번 실행 |
|---|---|---|---|---|---|
| 1 | 네임스페이스와 태그 | 이름, 언어 `ko` | 코드 | DataZone 프로젝트, Athena 워크그룹 | 4.8초 |
| 2 | 스캔 | 태그를 붙인 Glue 데이터베이스 | 코드(Glue, Athena 샘플링) | 테이블 8개, 열 41개 | 3.3초 |
| 3 | 보강 | 스캔 결과 | LLM(Claude Haiku 4.5) 9회 | 설명, 동의어, PK·FK 초안 | 17.1초 |
| 4 | 검토 | 보강 초안 | 사람 | 승인된 카탈로그 | 열 설명 1건 수정 |
| 5 | 온톨로지 생성 | 승인된 카탈로그 | 코드, 그라운딩 재순위만 LLM 8회 | OWL, R2RML, 제약 설정 | 12초 |
| 6 | 검증과 승인 | 제안 | 코드(HermiT), 사람 | 버전 v1(트리플 591개) | 1초, 2초 |
| 7 | 배포 | v1 | 코드 | Neptune 그래프, S3 `latest/`의 매핑, 임베딩 50개, Ontop 서비스 | 10.5초, Ontop 49초 |
| 8 | 서빙 | 질문 | 라우터 LLM 1회(빠른 경로 제외)와 경로별 처리 | 행, 답, 실행 기록 | 3.9~135.7초 |

### 네임스페이스와 태그로 정해지는 데이터 범위

COA에서 데이터가 들어오는 범위는 네임스페이스와 태그가 정합니다. 인증 스택에는 Cognito 사용자 풀과 웹 클라이언트, MCP·CLI 클라이언트가 함께 배포되고, 배포 때 만든 관리자 계정은 임시 상태라 로그인할 수 없어서 문서의 "Add Additional Users" 절차로 사용자를 새로 만들어 `Admin` 그룹에 넣었습니다. 이 사용자의 ID 토큰에는 `cognito:groups=["Admin"]`이 들어 있고, API Gateway의 Lambda 권한 부여자가 이를 미리 넣어 둔 `platform-admin` 권한으로 바꿉니다. 웹 클라이언트 토큰은 60분, MCP 클라이언트 토큰은 1,440분 유효합니다. 이 단계에는 LLM이 없습니다.

`POST /namespaces`에 `language: "ko"`를 주면 4.8초 만에 201이 오고, 네임스페이스마다 DataZone 프로젝트와 Athena 워크그룹이 생깁니다. 이 언어 설정에 따라 뒤의 보강 단계가 설명과 동의어를 한국어로 쓰고 온톨로지의 리터럴에 `@ko`를 붙입니다. 원천은 태그로 옵트인합니다. 태그 키는 배포 접두사를 붙인 `<prefix>:namespace`이고, 이번에는 `coa-blog:namespace=<네임스페이스 ID>`를 Glue 데이터베이스와 문서 버킷에 붙였습니다. 태그가 없는 버킷을 문서 원천으로 등록하면 400이 돌아옵니다. S3의 `put-bucket-tagging`은 태그 전체를 바꾸므로, 기존 태그를 읽어 합친 뒤 붙여야 합니다. 첫 배포 전까지 네임스페이스의 `vkgHealth`는 `UNKNOWN`인데, Ontop 서비스가 첫 버전을 배포할 때 생기기 때문입니다. 권한을 시맨틱 레이어와 온톨로지 밖에서 다루라는 1부의 권고대로, COA는 데이터 범위를 네임스페이스와 태그로 정합니다.

### Haiku 4.5가 초안을 쓰고 담당자가 승인하는 카탈로그

원천을 등록하면 상태가 REGISTERED에서 1초 뒤 SCANNING, 32초 뒤 ENRICHING, 48초 뒤 PENDING_REVIEW로 바뀝니다. 스캔은 Lambda가 Glue `GetTables`로 테이블 8개와 열 41개를 읽고, 문자열 열 가운데 값 종류가 적은 열은 Athena로 표본 값을 뽑습니다. 이 과정이 3.3초 걸렸고 DataZone 자산 8개가 생겼습니다. 표본 쿼리는 실행됐지만 그 값(`coa:distinctValues`)은 테이블 조회 API에도, 나중에 만든 온톨로지에도 없었습니다. 코드에서는 Athena 쿼리가 실패하거나 시간을 넘기면 로그 없이 빈 목록을 돌려주므로([athena_sampler.py:244-252](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252)), 값이 왜 빠졌는지는 기록으로 확인할 수 없었습니다.

보강은 ECS 작업이 두 번에 나눠 LLM을 부릅니다. 1차는 테이블마다 한 번씩 8개를 병렬로 호출해 테이블·열 설명, 동의어, 용어집 용어, 태그, 기본 키 후보를 JSON으로 받습니다. 호출마다 3.0~6.3초, 합계 입력 6,880 토큰과 출력 6,190 토큰이었습니다. 프롬프트는 기본 키를 `id`, `_id`, `_key` 같은 이름 규칙으로 추론하고 외래 키는 이 단계에서 추론하지 말라고 지시합니다. 2차는 전체 스키마를 압축한 요약 하나로 외래 키를 한 번에 추론합니다. 입력은 561 토큰, 출력은 472 토큰이었습니다. 작업 전체는 17.1초였고 COA가 기록한 추정 비용(`EnrichmentEstimatedCostUsd`)은 0.041달러입니다.

결과는 기본 키 8개와 외래 키 8개가 모두 정답이었습니다. 열 이름과 대상 테이블 이름이 다른 `claim.shop_id → repair_shop.shop_id`도 맞혔습니다. 아래는 `claim` 테이블 조회 응답의 일부입니다.

```json
"primaryKey": {"columns": ["claim_id"], "source": "AI_INFERRED", "confidence": 0.95},
"foreignKeys": [
  {"column": "shop_id", "targetTable": "repair_shop", "targetColumn": "shop_id",
   "source": "AI_INFERRED", "confidence": 0.95},
  {"column": "adjuster_id", "targetTable": "adjuster", "targetColumn": "adjuster_id",
   "source": "AI_INFERRED", "confidence": 0.95}
]
```

키 16개의 신뢰도가 모두 0.95인데, 외래 키 프롬프트의 JSON 예시가 `"confidence": 0.95`입니다([relationship_inferrer.py:32](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32)). 모델이 예시 값을 그대로 옮겼을 가능성이 커서 이 숫자를 보정된 확률로 읽기는 어렵습니다(추정).

틀린 초안은 하나였습니다. `claim.status`의 설명이 값의 예로 "접수, 심사중, 승인, 거절"을 들었는데, 실제 값은 지급완료, 심사중, 부지급 셋입니다. 담당자 역할로 `PATCH .../tables/coa_blog_dev_insurance.claim/columns/status/metadata`에 고친 설명을 보내자 그 열의 `enrichmentSource`가 `STEWARD_EDITED`로 바뀌었고, 문서대로 검토 상태는 승인 전까지 PENDING_REVIEW에 머물렀습니다. 테이블 8개를 하나씩 승인해도 원천은 PENDING_REVIEW로 남았습니다. 일괄 승인(`POST .../approve`)을 보내자 6초 만에 APPROVED가 됐습니다. 문서의 상태 그림은 `PENDING_REVIEW -> APPROVED: All tables approved`라고 적고 있어 관찰과 다릅니다. 여기서는 LLM이 초안을 쓰고 사람이 승인하므로 구축 시점 경계는 검토 앞에 있고, 승인된 설명과 키는 검증된 지식이 됩니다.

#### 외래 키마다 열리지 않는 검토 관문

다만 외래 키에는 별도의 검토 관문이 없습니다. 2차 추론은 외래 키를 `AI_INFERRED`로 붙이면서 `review_status`를 비워 둡니다([relationship_inferrer.py:239-246](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246)). 온톨로지의 객체 속성, R2RML의 조인, SHACL의 `sh:class`를 만들 때 모두 거치는 판정 함수는 상태가 비어 있으면 통과시킵니다([base.py:1131-1153](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153)).

```python
    if source in AUTHORITATIVE_FK_SOURCES:
        return True
    if not review_status:
        return True
    return review_status == ReviewStatus.APPROVED
```

빈 상태를 통과시키는 분기는 검토 필드가 생기기 전에 저장된 키를 살리려는 것이라고 주석에 적혀 있습니다. `PENDING_REVIEW`를 받는 것은 원천을 넘나드는 외래 키뿐입니다. 그래서 같은 원천 안에서 LLM이 추론한 외래 키에는 테이블 승인이 유일한 사람 검토입니다. 문서도 테이블을 승인하면 그 테이블의 추론된 관계가 함께 승인된다고 적고 있습니다. 이번에는 8개가 모두 맞아 문제가 없었지만, 담당자가 설명만 읽고 테이블을 승인하면 틀린 외래 키도 그대로 조인이 됩니다. 외래 키를 검증된 지식으로 볼 근거는 테이블 승인 하나뿐입니다.

### 승인된 카탈로그를 코드로 옮긴 OWL, R2RML, SHACL

승인된 카탈로그에서 온톨로지 제안을 만드는 기본 전략은 `table_to_ontology`이고, 이번 실행은 12초 걸렸습니다. 테이블은 `owl:Class`, 일반 열은 `owl:DatatypeProperty`, 승인을 통과한 외래 키는 `owl:ObjectProperty`, 기본 키는 `owl:hasKey`와 키 속성의 `owl:cardinality 1` 제약이 됩니다([table_to_ontology.py:478-790](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L790)). 동의어는 `skos:altLabel`, 클래스 설명(`rdfs:comment`)은 보강 1차가 쓴 테이블 설명을 그대로 옮깁니다. COA 문서는 두 induction 전략 모두 Bedrock의 Claude로 클래스를 설명한다고 적지만([ontologies.md:47-48](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L47-L48)), 이번 실행 기록에 그런 호출은 없었고 코드에서도 설명용 LLM은 문서 기반 induction에만 연결돼 있었습니다. 카탈로그에 설명이 이미 있으면 그 설명을 쓰는 것으로 보입니다. 결과는 클래스 8개, 데이터 속성 33개, 객체 속성 8개입니다.

COA는 자기 네임스페이스(`ind:`)로 IRI를 만듭니다. 1부의 `ins:` 대신 이 접두사가 나오지만 클래스 이름은 같습니다. 아래는 생성된 Turtle에서 `Claim` 클래스와 `shop_id` 외래 키를 줄여 옮긴 것입니다.

```turtle
@prefix ind: <https://ontology.example.com/insurance/> .

ind:Claim a owl:Class ;
    rdfs:label "claim" ;
    rdfs:subClassOf [ a owl:Restriction ;
            owl:cardinality "1"^^xsd:nonNegativeInteger ;
            owl:onProperty ind:claim_claimId ] ;
    owl:hasKey ( ind:claim_claimId ) ;
    skos:altLabel "보험청구"@ko, "손해보험청구"@ko, "클레임기록"@ko ;
    skos:relatedMatch schema:Claim ;
    ind:matchConfidence "0.75"^^xsd:float .

ind:claim_shopId a owl:ObjectProperty ;
    rdfs:label "shop_id" ;
    scl:fkProvenance "AI_INFERRED" ;
    rdfs:domain ind:Claim ;
    rdfs:range ind:RepairShop .
```

R2RML은 테이블마다 TriplesMap 하나를 두고 외래 키마다 부모 TriplesMap으로 가는 조인을 하나씩 둡니다. 이번에는 조인 8개가 생겼습니다.

```turtle
<https://ontology.example.com/insurance/TriplesMap_Claim/SubjectMap> rr:class ind:Claim ;
    rr:template "https://ontology.example.com/insurance/claim/{\"claim_id\"}" .

<https://ontology.example.com/insurance/TriplesMap_Claim/POM_ShopId/ObjectMap> rr:joinCondition [ rr:child "\"shop_id\"" ;
            rr:parent "\"shop_id\"" ] ;
    rr:parentTriplesMap ind:TriplesMap_RepairShop .
```

SHACL의 원본이 되는 제약 설정은 57개 항목으로, 기본 키의 필수·유일 조건, 열마다 데이터형, 외래 키마다 참조 조건입니다. 항목은 모두 `source: db_constraint`로 표시되는데, 이번 테이블은 키를 하나도 선언하지 않았으므로 실제로는 LLM이 추론하고 사람이 승인한 키에서 나온 제약입니다([config.py:149](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149)). 출처 표시만 보고 원천 데이터베이스가 보증한 제약으로 읽으면 안 됩니다.

이 생성 단계에는 LLM이 없습니다. 1부에서 본 Direct Mapping처럼 같은 카탈로그에서는 같은 결과물이 나오므로, 이 단계를 지나도 구축 시점 경계는 카탈로그 검토 앞에 그대로 있습니다. 다만 같은 입력으로 두 번 돌려 결과를 비교하지는 않았으므로, 결정적이라는 판단은 코드를 근거로 합니다.

#### LLM이 끼어드는 Schema.org 그라운딩

생성 단계에서 LLM이 쓰이는 곳은 그라운딩(grounding, 새 클래스를 Schema.org 같은 공개 어휘의 클래스에 대응시키는 일) 하나입니다. 대응시킬 대상이 있어야 하므로 COA의 기본 제공 온톨로지 기능으로 Schema.org를 먼저 올렸습니다. 클래스 939개와 임베딩 2,633개를 OpenSearch Serverless에 쓰는 데 219초가 걸렸습니다. 그라운딩은 네 단계로 돕니다. 테이블과 열의 개념 문장 86개를 Cohere Embed v4로 임베딩하고, 테이블마다 벡터 검색 상위 30개와 어휘 색인으로 후보를 모은 뒤, LLM이 후보를 재순위하고, 점수에 따라 등급을 매깁니다. 재순위 호출 8회에 입력 13,012 토큰과 출력 813 토큰이 들었고, COA의 추정 비용은 0.02달러입니다. 재순위 모델 ID는 로그에 없지만 코드의 기본값은 Claude Haiku 4.5입니다.

테이블마다 1위 후보의 유사도가 0.43~0.47에 몰려 있어서 벡터 검색은 후보를 거의 구별하지 못했고, 결정은 재순위 LLM이 했습니다. 결과는 아래와 같습니다.

| 테이블 | LLM이 고른 클래스 | 신뢰도 | 판정(글쓴이) |
|---|---|---|---|
| `repair_shop` | `schema:AutoRepair` | 0.95 | 맞음 |
| `agent` | `schema:InsuranceAgency` | 0.75 | 받아들일 만한 대응(대리점과 개인 설계사의 차이는 있음) |
| `claim` | `schema:Claim` | 0.75 | 틀림. 팩트체크 대상 주장을 뜻하는 동명이의 클래스 |
| `customer` | `schema:Dataset` | 0.75 | 틀림. 고객이 아닌 테이블 자체를 데이터셋으로 본 대응 |
| `coverage` | `schema:WarrantyPromise` | 0.72 | 틀림 |
| `payment` | `schema:PaymentService` | 0.72 | 틀림. 지급 사건이 아니라 결제 서비스 |
| `policy`, `adjuster` | 대응 없음 | | 맞음 |

LLM이 제안한 대응 6개 가운데 4개가 틀렸습니다. COA 문서는 재순위가 Dublin Core의 Policy와 보험 계약처럼 이름만 같은 거짓 일치를 걸러 낸다고 설명하지만, 이번 데이터에서는 `schema:Claim`을 받아들였습니다. 피해가 커지지 않은 것은 코드의 다른 장치 덕분입니다. 벡터 후보의 최대·최소 유사도 차이가 0.05보다 작으면 등급을 `ambiguous`로 낮추는 규칙이 있습니다([grounding.py:100-106](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106), [grounding.py:484-485](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L484-L485)).

```python
# When the top recall candidates' embedding scores span less than this, the
# retriever did not discriminate — the ranking is near-arbitrary (a 0.04 spread
# across ten unrelated classes has been observed). A pick from such a
# distribution is capped at "ambiguous" so it routes to steward review instead
# of being auto-accepted on a similarity that carries no signal.
_FLAT_RECALL_SPREAD = 0.05
```

이 규칙이 보는 값은 테이블마다 벡터 후보들의 유사도가 퍼진 폭입니다([grounding.py:427-438](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L427-L438)). 코드는 후보를 최대 30개까지 보지만 실행 기록에는 테이블마다 10개만 남았고, 그 10개로 잰 폭은 0.008~0.033이었습니다. 앞의 0.43~0.47은 테이블별 1위 점수의 범위입니다. 폭이 모든 테이블에서 0.05보다 작아 0.95를 받은 `AutoRepair`까지 6개가 모두 `ambiguous`가 됐고, `ambiguous`는 `rdfs:subClassOf` 없이 `skos:relatedMatch`와 `matchConfidence`로만 기록됩니다([table_to_ontology.py:527-534](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L527-L534)). 앞의 Turtle에 있던 `skos:relatedMatch schema:Claim`이 그 흔적입니다. 열은 41개 모두 후보 없이 새 속성이 됐습니다.

틀린 대응은 검토 전에 제안에 들어가 있고, 검증 결과에는 `info` 등급으로만 표시됩니다. 담당자 역할로 `POST /proposals/update`에 `novelTables`로 네 테이블을 지정하자 3.4초 만에 대응 네 쌍이 지워졌고, R2RML은 바이트 단위로 같았습니다. 그라운딩은 주석 속성만 바꾸고 데이터를 읽는 매핑에는 손대지 않습니다. 그라운딩도 사람이 검토하므로 구축 시점 경계는 이 단계에서도 검토 앞에 있습니다. 다만 담당자가 틀린 대응을 하나씩 골라 지워야 하고, 지우지 않은 대응은 그대로 게시됩니다.

### 일관성만 보는 검증과 저장되지 못한 LLM 제약

제안을 검증(`POST .../validate`)하면 1초 만에 세 등급의 결과가 나옵니다. 1등급(차단)은 `CONSISTENT`, `NO_CYCLES`, `CONNECTED`였습니다. `CONSISTENT`는 owlready2로 OWL 추론기 HermiT를 부른 결과입니다([tier1.py:167](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167)). 코드는 RDF/XML 임시 사본으로 추론기를 돌려 모순과 만족 불가능한 클래스만 확인하고 사본을 지우며, 추론한 사실은 어디에도 쓰지 않습니다. 게시된 버전의 트리플 591개도 모두 단언한 트리플입니다. README는 "reasoning (HermiT/ELK)"라고 적지만 코드에 ELK는 없습니다. A-Box가 가상이라 HermiT가 보는 것은 클래스와 속성 정의뿐이므로, OWL 일관성 검사는 데이터 오류를 잡지 못하고 물질화도 하지 않습니다.

2등급은 클래스 8개, 관계 풍부도 0.5 같은 OntoQA 지표이고, 3등급(검토)에는 `OOPS_NOT_CONFIGURED`와 앞의 그라운딩 6건이 `AMBIGUOUS_MATCH`로 나왔습니다. OOPS!(온톨로지 설계 결함 검사 서비스)는 `OOPS_ENDPOINT`를 설정해야만 돌고([tier3.py:49-59](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L49-L59)), 역량 질문(CQ) 검사기는 "MVP stub"이라 질문을 넣어도 평가하지 않는다는 표시만 냅니다. CQ를 SPARQL 테스트로 돌려 릴리스를 막는 관문은 v0.4.0에서는 사용자가 직접 만들어야 합니다.

LLM이 제약을 제안하는 기능(`InferConstraints`)은 7초 만에 7개를 돌려줬습니다. 청구액은 0보다 커야 하고, 사고일은 접수일보다 늦을 수 없고, 자기부담금은 보상 한도를 넘을 수 없고, `status`는 지급완료·심사중·부지급 가운데 하나여야 한다는 식입니다. `status` 값은 담당자가 고친 열 설명에서 가져왔습니다. 그러나 이 제약은 저장하지 못했습니다. 제안의 제약 설정을 바꾸는 `UpdateProposal`은 설정 전체를 교체하므로 57개 항목에 7개를 합친 전체를 보내야 하는데, 그 크기가 18.4KB(설명을 빼면 13.5KB)입니다. API의 웹 방화벽은 AWS 관리형 규칙 `AWSManagedRulesCommonRuleSet`에서 쿼리 문자열 크기 규칙만 제외하므로([api-stack.ts:823-829](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829)), 8KB를 넘는 본문은 아무 설명 없이 `403 Forbidden`으로 막힙니다. 문서도 이 제한을 적고 변경을 여러 요청으로 나눠 보내라고 안내하지만([ontologies.md:1769-1772](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772)), 전체를 교체하는 요청은 나눌 수 없습니다. 콘솔에서는 저장되는지 확인하지 않았습니다. 테이블 8개짜리 제안에서도 REST로는 LLM 제약을 저장할 수 없었고, 게시된 셰이프에는 57개만 들어갔습니다. `deploy: false`로 제안을 승인하자 2초 만에 버전 1이 게시됐습니다.

### 스테이징 그래프에서 Ontop 컨테이너까지 이어지는 배포

게시된 버전 1은 S3에 파일 여섯 개로 저장됩니다. `ontology.ttl`(80,277바이트, 트리플 591개), `mappings.r2rml`(46,415바이트), `shapes.ttl`(29,702바이트, 노드 셰이프 8개와 속성 셰이프 57개), OWL 2 QL에 맞춰 `owl:hasKey`를 뺀 `vkg/ontology.ttl`, 승인된 키를 PRIMARY KEY로 적은 H2용 DDL `vkg/schema.sql`, 그리고 변경 요약 `diff.json`입니다. `diff.json`은 객체 속성이 9개 늘었다고 적는데, 주석 속성인 `matchConfidence`를 객체 속성으로 센 결과입니다.

배포(`POST /ontology/versions/1/deploy`)는 10.5초 걸렸고, 단계는 stage, swap, embeddings, registry, latest, notify 순서입니다. stage에서 Graph Store Protocol로 75,663바이트를 스테이징 그래프 `https://ontology-workbench.local/_staging/{ns}/{deploymentId}`에 올리는 데 139ms, swap에서 SPARQL 업데이트 한 번으로 서빙 그래프에 옮기는 데 179ms가 걸렸습니다([deploy.py:657](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657)).

```python
            _sparql_update(f"MOVE GRAPH {_iri(staging_uri)} TO GRAPH {_iri(domain_uri)}")
```

서빙 그래프 이름은 `{base}/{ns}/{인코딩한 온톨로지 IRI}`입니다. 아키텍처 문서는 네임스페이스마다 네임드 그래프가 하나라고 적지만, 실제로는 같은 네임스페이스 안에서 생성한 온톨로지와 Schema.org가 서로 다른 그래프에 있었습니다. 이어서 개념 임베딩 50개를 다시 계산해 OpenSearch Serverless에 쓰고 `latest/`에 파일 세 개를 복사합니다. 코드가 복사할 파일을 정확히 정해 둡니다([storage.py:24](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24)).

```python
VKG_FILES = {"vkg/ontology.ttl": "ontology.ttl", "mappings.r2rml": "mappings.r2rml", "vkg/schema.sql": "schema.sql"}
```

`shapes.ttl`은 이 목록에 없으므로, 승인 때 만든 셰이프는 서빙 쪽 `latest/`에 복사되지 않습니다. 첫 배포는 네임스페이스의 Ontop ECS 서비스도 만들고, `vkgHealth`는 49초 만에 PROVISIONING에서 HEALTHY가 됐습니다. 컨테이너는 `latest/`의 세 파일을 내려받아 `schema.sql`로 메모리 안의 H2를 만들고 매핑을 점검한 뒤 Ontop 5.5.0을 6.2초 만에 띄웁니다. Ontop은 SPARQL을 SQL로 바꾸기만 하고 데이터에는 연결하지 않으며, 바꾼 SQL은 서빙 쪽이 Athena에서 실행합니다. 이때 로그에 경고가 9건 나옵니다. 아래는 그 가운데 하나로, 패키지 경로와 IRI를 줄였습니다.

```text
WARN OWLAPITranslatorOWL2QL - Axiom does not belong to OWL 2 QL:
  SubClassOf(ind:Policy DataExactCardinality(1 ind:policy_policyId rdfs:Literal))
```

클래스마다 붙은 카디널리티 제약 8개와 `fraud_suspect`의 `xsd:boolean` 치역이 OWL 2 QL 밖이라 버려졌습니다. COA가 `owl:hasKey`는 스스로 빼지만 카디널리티 제약은 남겨 두고, Ontop이 불러올 때 버리는 구조입니다. 재작성 기반 OBDA는 OWL 2 QL 밖의 공리를 쓰지 못하므로, 청구마다 키 값이 정확히 하나라는 조건은 질의에 아무 영향이 없고 검사하려면 SHACL로 따로 적어야 합니다.

### 질문마다 경로를 정하는 라우터

서빙은 AgentCore Runtime 위의 Context Manager가 맡습니다. 질문이 들어오면 라우터가 경로를 먼저 정합니다. 순서는 정보 수집, 빠른 경로 확인, 검색, 분류 LLM 호출입니다([route.py:4-35](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35)). 질문에 맞는 지표는 LLM이 아니라 코드가 지표 이름과 동의어로 찾습니다. 지표 하나가 확실히 맞고 관련 문서도 없으면 LLM 없이 Tier 1로 보냅니다([route.py:443-460](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460)). 그 밖에는 Claude Haiku 5.5를 한 번 불러 경로 계획을 정합니다. 호출마다 입력 약 1,650~1,700 토큰과 출력 90~260 토큰이 들었습니다. 계획이 고를 수 있는 경로와 이번 실행에서 각 경로가 낸 결과는 그림과 표에 모았습니다.

<a href="/assets/images/coa-question-routing.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: COA v0.4.0의 질문 경로와 실행 결과. 지표가 정의된 Q1만 LLM 없이 정확했고, 표현을 바꾼 Q1과 메모에만 있는 연결에서 오답이 나왔으며, Deep Reasoning은 맞는 SQL 결과를 받고도 건수를 틀렸습니다">
  <img src="/assets/images/coa-question-routing.png" alt="Tier 1(거버넌스 지표), Tier 2(NL->SQL, NL->SPARQL->Ontop), Tier 3와 Deep Reasoning, hybrid(LLM이 후보 SQL을 쓰고 문서마다 예/아니오를 확인한 뒤 코드가 집계)의 다섯 경로(Tier 3와 Deep Reasoning은 한 상자)와 빈 답 대체 경로. Q3는 문서 수집 전 hybrid로 가서 0 found가 나왔다." />
</a>

| 경로 | 가는 조건 | LLM이 하는 일 | 숫자와 행을 내는 곳 | 이번 실행 |
|---|---|---|---|---|
| Tier 1 거버넌스 지표 | 지표 이름이나 동의어에 확실히 맞고 관련 문서가 없을 때(빠른 경로) | 없음(저장된 SQL을 그대로 실행) | Athena | Q1 7/7(문서 수집 전) |
| Tier 2 `nl_to_sql_first`(기본 전략) | 라우터가 정형 질의로 분류할 때, 또는 지표 질문으로 분류됐지만 맞는 지표가 없을 때 | Claude Sonnet 5가 SQL을 씀 | Athena | Q2 47/47, 바꿔 물은 Q1 0/7 |
| Tier 2 `ontop` | 요청에 `strategy: ontop`을 지정할 때, 또는 기본 전략에서 NL→SQL이 답을 내지 못했을 때(대체 경로) | Sonnet 5가 SPARQL을 쓰고 Ontop이 SQL로 바꿈 | Athena | Q2 47/47(지정한 실행) |
| Tier 3 `topic_beam` | 라우터가 문서 질문으로 분류할 때 | 렉시컬 그래프에서 찾은 노드로 답을 씀 | 그래프 검색 결과를 LLM이 요약 | Q3(문서 수집 뒤). 답을 쓴 뒤 Deep Reasoning으로 넘어갔습니다 |
| Deep Reasoning | 라우터가 `agentic`으로 분류하거나 `mode: deep-reasoning`을 지정할 때 | 계획에 따라 SQL과 문서 검색을 반복하고 답을 합성(이번 배포에서 시간 예산 110초, 최대 5단계) | SQL 행과 문서를 LLM이 합쳐 씀 | Q2 "20건", Q3 맞음, Q4 1/3과 3/3 |
| hybrid | 정형과 문서가 모두 필요한 건수·목록 질문으로 분류할 때 | 질문을 SQL 질문과 보고서 조건으로 나눠 후보 SQL을 쓰고, 후보마다 보고서를 읽어 조건을 예/아니오로 확인합니다. 확인하지 못한 후보는 세지 않습니다 | 후보는 Athena, 집계는 코드 | Q3(문서 수집 전) 후보 1건 중 확인 0건, "0 found" |
| 빈 답 대체 | 단일 경로의 답이 신뢰도 0.3 미만으로 비었거나 Tier 3가 답하지 못했을 때 | 같은 질문을 Deep Reasoning으로 다시 풀기 | Deep Reasoning과 같음 | 1건(Q3의 Tier 3 → Deep Reasoning으로 보임, 추정) |

hybrid의 동작은 [decide.py:228-240](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240), [orchestrator.py:1346-1356](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1346-L1356), [probe.py:10-15](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/probe.py#L10-L15)에, 빈 답 대체는 [orchestrator.py:1701-1705](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705), [orchestrator.py:1765-1790](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1765-L1790)(Tier 2)과 [orchestrator.py:1925-1964](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964)(Tier 3)에 있습니다. hybrid는 후보 SQL을 만들지 못하거나 후보가 0건이면 답을 내지 않고 Deep Reasoning으로 넘깁니다([engine.py:16-18](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L16-L18), [engine.py:130-133](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133)). CloudWatch에 기록된 라우팅 14건은 지표 3, 정형 5, 에이전트 4, hybrid 1, 빈 답 대체 1건이었습니다.

라우터의 판단은 실행마다 달랐습니다. 같은 Q2 문장이 네 번은 `single_tier` 정형 경로로, 한두 번은 `agentic`으로 갔습니다. 코드 주석에 따르면 Haiku 5.5가 temperature와 top_p를 받지 않아 분류 호출에 샘플링 파라미터를 넣지 않습니다([classifier.py:533-535](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535)). 그러니 실행마다 경로가 달라지는 것도 이상하지 않습니다. 경로가 바뀌면 질의 시점 경계도 SQL 직후에서 답 문장 뒤로 옮겨 가므로, 정확도를 잴 때는 라우터가 고른 경로부터 따로 기록해야 합니다. 경로를 고정해야 하는 질문은 요청에 `tierOverride`, `strategy`, `mode`를 지정할 수 있습니다.

#### Q1: 토큰 0개로 맞힌 지표와 말을 바꾸자 틀린 NL→SQL

Q1을 위해 원시 SQL 지표 `paid_amount_by_loss_region_2026q3`를 만들었습니다. 정답이 지급일 기준이므로 SQL도 `paid_date`로 거릅니다.

```sql
SELECT c.loss_region, SUM(p.paid_amount) AS paid_total
FROM "coa_blog_dev_insurance"."payment" p
JOIN "coa_blog_dev_insurance"."claim" c ON p.claim_id = c.claim_id
WHERE p.paid_date BETWEEN DATE '2026-07-01' AND DATE '2026-09-30'
GROUP BY c.loss_region ORDER BY c.loss_region
```

Tier 1은 지표를 이름이나 동의어로 찾으므로 Q1의 문장 "지난 분기(2026년 3분기) 지역별 지급 보험금 합계"를 동의어에 넣었습니다. 검증(`POST .../metrics/validate`, 13.7초)과 생성(`POST .../metrics`, 14.7초)은 통과했지만 `Column 'loss_region' not found in table 'payment' metadata`가 검증에서는 INFO, 생성에서는 WARNING으로 붙었습니다. 검사기가 원천 테이블 하나의 열만 읽기 때문입니다. 원시 SQL 지표에는 컴파일된 형태가 없어서 `POST .../evaluate-metrics/compile`은 `unknown_metric`으로 거절했고, Tier 1은 저장된 SQL을 그대로 실행합니다. 이 지표는 분기를 SQL에 고정했으므로 다음 분기에는 지표를 새로 만들어야 합니다. 문서에 따르면 조각을 조합하는 지표(fragment metric)는 영어 네임스페이스에서만 돌아, `ko` 네임스페이스에서는 쓸 수 없었습니다.

Q1 문장을 보내자 실행 기록은 아래와 같았습니다(줄임).

```json
{"step": "routing.select", "detail": {"planType": "single_tier", "tiers": ["metric"], "fastPath": true}},
{"step": "t1.metric_match", "detail": {"metricName": "paid_amount_by_loss_region_2026q3",
  "matchSource": "synonym", "confidence": 1.0}},
{"step": "t1.authorize", "status": "allow", "durationMs": 4, "toolUsed": "cedar"},
{"step": "t1.firewall", "durationMs": 4, "detail": {"decision": "authorized"}},
{"step": "t1.execute", "durationMs": 2696, "detail": {"rowCount": 7, "engine": "athena"}}
```

분류 호출도 없고 `llmUsage`는 입력 0, 출력 0이었습니다. 응답의 `queryUsed`는 저장한 SQL과 바이트 단위로 같았고, 7개 지역 합계가 모두 정답과 같았습니다(광주 84,579,192원, 인천 85,755,368원 등). 응답 시간은 MCP로 3.9초, REST로 12.3초였습니다. 빠른 경로가 아니면 지표 경로로 보낼지를 라우터 LLM이 정합니다. 빠른 경로에서는 그 판단도 없으므로 LLM이 결과를 바꿀 곳이 없습니다.

다만 Q1은 문서 수집 전 실행에서만 확인한 결과입니다. Q1을 보낸 것은 모두 문서 수집이 끝나기 전이었고, 빠른 경로를 탄 실행 기록의 `routing.select`에도 `relevantDocs: false`가 남았습니다. 빠른 경로는 관련 문서가 없을 때만 타므로, 문서가 색인된 뒤에도 Q1이 LLM 없이 답하는지는 시험하지 않았습니다. 관련 문서가 잡히면 분류 호출이 돌고, 앞에서 본 대로 같은 Q2 문장을 실행마다 다른 경로로 보낸 그 라우터가 경로를 정합니다.

같은 내용을 "2026년 7~9월 사고 지역별로 보험금이 얼마나 지급됐나"로 바꿔 묻자 결과가 달라졌습니다. 분류 호출이 돌았고 `t1.metric_match`는 `miss`였습니다. 지표의 근사 일치는 문자열 유사도 0.88 이상만 받는데, 코드 주석은 이 기준이 오타나 복수형을 잡는 안전망이고 의미 검색은 아니라고 설명합니다([metric_resolver.py:362-370](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370)). 문서는 조건이 붙은 질문을 거버넌스 정의와 함께 Tier 2로 넘긴다고 적지만, 그러려면 먼저 이름이나 동의어가 맞아야 합니다. 이번에는 정의가 넘어가지 않았고, Tier 2의 Claude Sonnet 5(입력 7,226, 출력 334 토큰)가 SQL을 새로 썼습니다.

```sql
SELECT c.loss_region, SUM(p.paid_amount) AS sum_paid_amount
FROM claim c
JOIN payment p ON c.claim_id = p.claim_id
WHERE c.loss_date >= DATE '2026-07-01' AND c.loss_date <= DATE '2026-09-30'
GROUP BY c.loss_region
```

날짜를 사고일(`loss_date`)로 걸러서 7개 지역 합계가 모두 틀렸습니다. 광주는 90,399,792원(정답 84,579,192원), 부산은 51,674,059원(정답 41,110,135원)이었고, 답의 신뢰도는 0.8이었습니다. 응답에는 45.3초가 걸렸습니다. "7~9월 사고"라는 표현이 사고일로 해석될 여지를 준 것은 맞습니다. 하지만 지표가 없으면 어느 날짜 열을 쓸지가 모델의 선택으로 남습니다. LLM이 끼어들 곳이 없던 지표 경로에서 LLM이 SQL을 직접 쓰는 경로로 넘어가자, 같은 데이터에서 숫자가 바뀌었습니다.

#### Q2: 테이블의 47건과 메모의 9건

이번 실행의 Q2 문장은 "`CL00044`와 정비업체·손해사정인이 같고 접수일 차이가 365일 이내인 청구"였습니다. 정답은 테이블로 찾을 수 있는 47건과 정비업체 연결이 메모에만 있는 9건입니다. 같은 문장을 문서 수집 전에 여섯 번, 수집 뒤에 두 번 보냈고 결과는 경로에 따라 갈렸습니다.

| 실행 | 경로 | 결과 | 지연 |
|---|---|---|---|
| 스트리밍 1 | 정형, NL→SQL | 47행, 47/47 | 17.0초 |
| REST 2 | 정형, NL→SQL | 47행, 47/47 | 19.0초 |
| MCP(`strategy: ontop` 지정) | 정형, Ontop | 47행, 47/47 | 19.7초 |
| 스트리밍 2 | `agentic`, Deep Reasoning | SQL은 47행, 답은 "총 20건" | 77.6초 |
| REST 1, REST 3 | 1은 콜드 스타트, 3은 에이전트 경로로 추정 | 29초 제한에 걸려 504 | 28.7~29.0초 |
| 스트리밍 3(수집 뒤) | 정형, NL→SQL(`relevantDocs: true`) | 47행, 47/47 | 16.9초 |
| 스트리밍 4(수집 뒤, `mode: deep-reasoning` 지정) | Deep Reasoning | SQL은 47행, 답은 20건 | 117.8초 |

NL→SQL이 쓴 SQL은 `claim`을 자기 자신과 조인합니다.

```sql
SELECT DISTINCT c.* FROM claim c
JOIN claim c0 ON c0.claim_id = 'CL00044'
WHERE c.claim_id <> c0.claim_id
  AND c.shop_id = c0.shop_id AND c.adjuster_id = c0.adjuster_id
  AND ABS(DATE_DIFF('day', c0.report_date, c.report_date)) <= 365
```

Ontop 경로는 MCP `query` 도구에 `strategy: "ontop"`을 줘서 고정했습니다. 기본 전략 `nl_to_sql_first`에서도 NL→SQL이 거절하거나 실패하거나 데이터가 없는 결과(신뢰도 낮은 빈 결과 등)를 내면 Ontop이 다음 차례로 돌지만([strategy.py:48](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L48), [strategy.py:488-489](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L488-L489)), 이번에는 NL→SQL이 매번 답을 냈고 다른 실행의 기록에는 Ontop 단계(`t2.vkg.*`)가 없었습니다. Claude Sonnet 5는 T-Box 문맥(온톨로지에서 클래스와 속성 정의만 모은 부분)을 받아 13.4초 동안 다음 SPARQL을 썼습니다. 접두어 `ind:`는 앞에서 본 COA 온톨로지의 네임스페이스입니다.

```sparql
PREFIX ind: <https://ontology.example.com/insurance/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?claimId ?reportDate ?shopId ?adjusterId
WHERE {
  ?target a ind:Claim ; ind:claim_claimId "CL00044" ;
    ind:claim_shopId ?shop ; ind:claim_adjusterId ?adjuster ;
    ind:claim_reportDate ?targetDate .
  ?shop ind:repairShop_shopId ?shopId .
  ?adjuster ind:adjuster_adjusterId ?adjusterId .
  ?c a ind:Claim ; ind:claim_claimId ?claimId ;
    ind:claim_shopId ?shop ; ind:claim_adjusterId ?adjuster ;
    ind:claim_reportDate ?reportDate .
  FILTER(?claimId != "CL00044")
  FILTER(?reportDate >= (?targetDate - "P365D"^^xsd:duration) &&
         ?reportDate <= (?targetDate + "P365D"^^xsd:duration))
}
ORDER BY ?reportDate
```

검사기는 43ms 만에 통과시켰고, Ontop은 563ms 동안 R2RML 매핑을 펼쳐 Trino SQL로 바꿨습니다. 아래는 그 SQL을 줄인 것입니다. 열 별칭, `V1.report_date` 열, `IS NOT NULL` 조건을 빼고 조건 순서를 바꿨습니다.

```sql
SELECT V2."claim_id", V2."report_date", V1."shop_id", V1."adjuster_id"
FROM "claim" AS V1, "claim" AS V2, "repair_shop" AS V3, "adjuster" AS V4
WHERE 'CL00044' = V1."claim_id"
  AND V1."shop_id" = V2."shop_id" AND V1."adjuster_id" = V2."adjuster_id"
  AND V2."report_date" >= (V1."report_date" - INTERVAL '365 0:0:0.000000' DAY TO SECOND)
  AND V2."report_date" <= (V1."report_date" + INTERVAL '365 0:0:0.000000' DAY TO SECOND)
  AND V2."claim_id" <> 'CL00044'
  AND V1."shop_id" = V3."shop_id" AND V1."adjuster_id" = V4."adjuster_id"
ORDER BY V2."report_date" NULLS FIRST
LIMIT 1000
```

Athena가 1,556ms에 47행을 돌려줬고 정답의 테이블 청구 47건과 같은 집합이었습니다. 전체 응답은 19.7초였습니다. 이 질의는 Neptune에서 실행되지 않았습니다. `V3`, `V4` 조인은 SPARQL의 `?shop`, `?adjuster` 홉을 R2RML의 외래 키 조인 맵으로 펼친 것입니다. 끝의 `LIMIT 1000`은 Ontop이 아니라 COA의 Athena 실행기가 붙인 기본 행 상한(`max_rows` 1000)입니다([athena.py:705-718](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718), [vkg_translator.py:291](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/vkg_translator.py#L291)). 바깥 질의에 LIMIT이 없으면 실행기가 이 값을 붙이므로, 결과가 1,000행을 넘으면 잘립니다. 그 사실은 실행 기록의 `truncated` 값과 신뢰도 설명의 "results truncated" 문구로만 드러나고 신뢰도 점수는 바뀌지 않습니다([vkg_translator.py:497](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/vkg_translator.py#L497), [response_assembler.py:552-555](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L552-L555)). 이번 기록은 `"row_count": 47, "truncated": false`였습니다. MCP `query` 도구의 `maxResults` 기본값도 1000입니다.

SPARQL의 날짜 조건도 볼 만합니다. SPARQL 1.1 표준의 연산자 대응표에는 날짜에서 기간(`xsd:duration`)을 빼는 연산이 없어서, 이 식은 엔진마다 지원이 다른 확장입니다. Ontop은 이를 `INTERVAL`로 옮겼습니다. 같은 Q2를 MCP의 `translate_sparql`로 다시 번역했을 때는 LLM이 `ABS(?reportDate - ?targetReportDate) <= 365`라는 날짜 뺄셈을 썼는데, 검사기는 문법과 IRI만 보고 실행 가능성은 보지 않으므로 이것도 "passed"로 통과시켰습니다. 매핑이 결정적이어도 LLM은 SPARQL을 쓰는 단계에서 결과를 바꿀 수 있고, 그 SPARQL이 어떤 엔진 확장에 기대는지도 LLM이 정합니다. 같은 SPARQL을 Neptune에 물질화한 그래프에 보냈을 때 동작하는지는 확인하지 않았습니다.

SQL을 쓴 경로는 네 번 모두 47건을 정확히 찾았습니다. 그 가운데 R2RML 매핑을 거친 것은 Ontop 실행 하나이고, NL→SQL 세 번은 Athena가 테이블을 직접 읽었습니다. Ontop 실행은 매핑이 테이블의 모든 행을 옮기므로 테이블에 있는 사실은 빠지지 않는다는 1부의 설명대로 47건을 모두 돌려줬습니다.

Deep Reasoning으로 간 실행은 맞는 SQL을 돌리고도 답이 틀렸습니다. 사전 조회 SQL이 47행을 돌려줬고, 중간 답에는 "총 47건이 조회되었으나, 현재 제공된 결과에는 그 중 12건만 표시되어 있습니다"라고 적혀 있었는데, 최종 답은 "총 20건이 확인됩니다"였습니다(신뢰도 0.2, 입력 42,177 토큰, 출력 3,887 토큰). 문서 수집이 끝난 뒤 `mode: deep-reasoning`으로 고정해 다시 물어도(스트리밍 4) 20건을 나열하고 "이 외에 추가로 존재한다는 근거(예: 47건이라는 집계)는 제공된 데이터에서 확인되지 않습니다"라고 답했습니다. 합성기는 정형 결과를 기본 20행에서 자르고([synthesizer.py:1418](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418), 기본값은 [composition.py:25-26](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26)), 모델에게 넘기는 행 묶음에는 전체 행 수가 없습니다. 47건을 적은 중간 답은 예비 결과로 넘어가고, 프롬프트는 "Do not treat it as authoritative"라고 지시합니다([synthesizer.py:1405-1413](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1405-L1413)). 모델은 20행과 함께, 신뢰하지 말라는 지시가 붙은 '47건'이라는 중간 답을 받았습니다. 두 번 모두 20건이었으므로 이 상한이 원인일 가능성이 큽니다(추정. Deep Reasoning이 이 합성기를 부르는 경로를 단계별로 따라가지는 않았습니다). 상한은 `TIER3_SYNTH_MAX_ROWS`로 올릴 수 있습니다. 1부에서는 답 속 숫자를 코드로 행과 대조하면 질의 시점 경계를 SQL 직후에 묶어 둘 수 있다고 했는데, COA의 Deep Reasoning에는 그 대조가 없어서 LLM이 답 문장을 쓰는 단계에서 숫자가 바뀌었습니다. 응답의 `queryUsed`에는 맞는 SQL이 남아 있어서, 틀린 단계를 찾을 단서는 남았습니다.

REST로 보낸 두 번은 29초에 `504 rest_deadline_exceeded`로 끝났습니다. API Gateway의 29초 제한 때문이고, Deep Reasoning처럼 오래 걸리는 답은 스트리밍이나 MCP로 받아야 합니다.

메모에만 있는 9건은 어떤 실행에서도 나오지 않았습니다. Tier 2는 테이블만 읽고, Deep Reasoning으로 간 두 실행에서는 문서 검색 안의 그래프 검색이 모두 `TimeoutError`로 끝났습니다. 문서 수집이 끝난 뒤 라우터가 관련 문서를 알아본 실행(스트리밍 3)도 정형 경로를 골라 47건만 돌려줬습니다. 앞에서 본 graphrag-toolkit의 렉시컬 그래프에는 `견인 기사 | 안내 | 대성모터스 7호점` 같은 사실로 그 연결이 들어 있었는데도 그렇습니다. 매핑한 그래프가 빠뜨리지 않고 답할 수 있는 것은 테이블에 있는 사실뿐입니다. 메모에만 있는 사실은 문서 쪽에서 따로 찾고, 얼마나 찾았는지도 따로 확인해야 합니다.

#### Q3와 Q4: 문서 그래프에 기대는 판정과 요약

Q3 "`CL00044`는 약관상 보상 대상인가"는 문서 수집 전후로 경로가 달랐습니다. 수집 전에는 라우터가 hybrid를 골랐고, `CL00044`의 행을 SQL로 찾은 뒤 문서로 확인하는 목록 질문처럼 처리했습니다. 확인할 메모가 아직 그래프에 없어 후보 1건 가운데 확인된 것이 0건이었고, "0 found: none (at least; some candidates could not be verified)"라고 답했습니다(17.2초). 예/아니오 판정을 목록 필터로 읽은 것입니다. 수집 뒤에는 Tier 3가 `topic_beam`으로 10개 노드를 찾아 답을 쓰다가 Deep Reasoning으로 넘어갔습니다. 문서에 따르면 근거가 약한 문서 답은 이렇게 승격됩니다. Deep Reasoning은 메모 `CL00044.md`와 비슷한 메모를 읽고 아래 SQL로 청구와 계약 행을 가져왔습니다.

```sql
SELECT c.claim_id, c.status, c.fraud_suspect, c.loss_date, p.start_date, p.end_date
FROM claim c JOIN policy p ON c.policy_id = p.policy_id
WHERE c.claim_id = 'CL00044'
```

답은 맞았습니다. 사고일 2026-01-11이 계약 P00757의 보험기간 2025-01-13~2026-01-13 안에 있고, 메모에 제4조의 면책 사유 네 가지가 보이지 않으며, 상태는 지급완료이고, `fraud_suspect`가 참이고 메모에 렌트 기간과 같은 주소 신호가 있어 추가 검토를 권한다는 내용이었습니다. 다만 적용 조항(제2조 자기차량손해, 자기부담금 20만 원)은 빠졌는데, `coverage_type`을 조회하지 않았기 때문입니다. 시간은 65.1~73.7초, 토큰은 입력 24,907, 출력 3,256이었습니다. 답에는 문서 이름과 점수가 붙은 `supportingContent`가 있었지만 `citations`는 비어 있었습니다. 보험기간 조건은 테이블의 날짜만으로 코드가 판정할 수 있는데도, 여기서는 그 비교까지 LLM이 SQL 행을 읽고 했습니다. 판정은 맞았지만 결론을 마지막에 정한 것은 답 문장을 쓴 LLM입니다.

Q4 "2026년 사기 의심 청구에서 반복되는 수법"은 라우터가 `agentic`과 `causal`로 분류했습니다. 스트리밍 실행(135.7초, 입력 36,525, 출력 5,994 토큰)에서는 그래프 검색이 시간 초과로 끝났고, 의미 검색도 45초에 시간 초과가 났습니다. 사전 조회 SQL은 2026년 사기 의심 청구를 지역과 담보별로 센 21행을 가져왔고, 루프의 주제 검색 단계는 시간 예산이 남지 않아 건너뛰었으며, 세션은 `time_budget_expired`로 끝났습니다. Deep Reasoning의 시간 예산은 코드 기본값이 30초이지만 배포 스택이 110초로 올려 두고, 단계 상한은 기본값 5 그대로입니다([config.py:121-122](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L121-L122), [serve-stack.ts:861-864](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864)). 답은 수법 셋 가운데 부품 과다 청구 하나만 찾았고 가장 많은 허위 렌트 기간(47건)과 고의 후미 추돌(33건)은 빠졌습니다. 대신 넣은 "견인 기사의 특정 정비업체(명품정비 9호점, 우리정비 12호점) 유도 및 입고 기록 미등록"은 사기와 관계없이 전체 메모의 약 15%에 들어 있는 문장이었습니다. 스트리밍 실행이 끝나고 약 5분 뒤 MCP로 같은 문장을 보내자 검색이 시간 안에 끝났고(34.1초), 세 수법을 모두 찾았지만 사기가 아닌 항목 둘이 섞였습니다. 건수는 묻지 않았고 두 답 모두 수법별 건수는 적지 않았습니다(스트리밍 실행의 답에는 SQL로 센 지역·담보별 건수만 있었습니다). 두 실행 모두 검색으로 가져온 일부 메모를 읽고 답했으므로, 검색이 시간 안에 끝났는지에 따라 찾은 수법이 하나와 셋으로 달라진 것으로 보입니다(추정).

### 답 옆에서 도는 세 가지 검사

#### 서빙에 닿지 않는 제안의 셰이프

서빙은 결과 행을 pyshacl로 검사합니다(런타임 SHACL). 기본은 위반을 표시만 하고 행은 그대로 내보내는 정보 모드이고, 코드와 문서에 따르면 차단 모드를 켜면 위반한 행을 내보내지 않지만, 이번에 차단 모드는 시험하지 않았습니다. 그런데 검사가 읽는 파일은 `latest/constraints_shacl.ttl`과 `latest/rules_shacl.ttl`이고, 이 두 파일은 Rules 저장소의 게시 함수만 씁니다([rules_store.py:1490-1498](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498)). 승인은 셰이프를 버전 스냅숏의 `shapes.ttl`에 쓰고, 배포는 앞에서 본 대로 `latest/`에 VKG 파일 세 개만 복사합니다. 그래서 제안에서 만든 셰이프 57개는 서빙에 닿지 않았고, 규칙을 게시하기 전까지 모든 검사가 `skipped: no_shapes`였습니다. 승인할 때 저장된 제약 설정을 컴파일해 게시한다는 코드 주석([proposals.py:3087-3089](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089))과 규칙 문서의 설명은 이 동작과 맞지 않습니다. 이번에는 자동 배포 없이 승인했지만, 복사 목록이 코드에 고정돼 있으므로 자동 배포로 승인해도 같다고 봅니다.

Rules 저장소로 규칙 두 개를 자연어로 만들었습니다. `POST .../rules/draft`에 자연어 설명을 보내면 Claude Opus 5.5가 규칙마다 3.3~3.7초 만에 명세를 쓰고, 그 명세로 `POST .../rules`가 규칙을 만들고, `POST .../rules/publish`가 게시합니다. SHACL 컴파일은 코드가 합니다. 하나는 청구액이 500만 원 이하여야 한다는, 일부러 엄격하게 잡은 시험 규칙이었습니다. 게시(`constraintsPublished: 2`) 뒤 Q2의 결과 47행을 두 규칙으로 검사하자 36행이 청구액 규칙(`sh:maxInclusive`)을 위반했고, 정보 모드라 행은 그대로 나갔습니다. Q1의 지표 행은 규칙이 보는 열이 없어 `pruned`로 건너뛰었고, 문서도 지표 엔진의 답은 아직 검사하지 않는다고 적습니다. CloudWatch의 `COA/Serve ShaclValidations`는 `no_shapes` 6, `pruned` 10, `success` 7, `validator_timeout` 3건이었습니다. COA에서 닫힌 세계의 무결성 검사는 Rules 저장소로 게시한 규칙에만 걸립니다.

#### 매핑된 클래스만 들이는 관문과 신뢰도 1.0의 거절

Tier 2의 LLM에게 주는 T-Box 문맥에는 R2RML의 `rr:class`로 매핑된 클래스만 들어갑니다([tbox_context.py:119-150](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150)). 같은 네임스페이스에 Schema.org 클래스 939개가 있었지만 문맥은 "8 classes, 33 properties"였습니다. 1부의 "조용한 실패: 매핑 없는 개념의 빈 결과"를 막는 관문입니다. Schema.org의 Movie 클래스를 묻자 LLM은 프롬프트가 정한 거절 형태를 돌려줬습니다.

```json
"sparqlQuery": "PREFIX ind: <https://ontology.example.com/insurance/>\nSELECT ?answer WHERE { BIND(\"NOT_ANSWERABLE_FIELD: no Movie class exists in this ontology; ...\" AS ?answer) }",
"confidence": {"score": 1.0, "rationale": ""},
"state": "OK"
```

관문은 작동했지만 `translate_sparql`은 이 거절을 신뢰도 1.0의 정상 SPARQL로 돌려줬습니다. 거절 형태를 알아보는 검사는 질의 실행 경로에만 있고, 번역 API는 SPARQL과 신뢰도를 그대로 넘깁니다([main.py:895-919](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919)). 평가에서 정답, 오답, 거절을 따로 세려면 이 API를 쓰는 에이전트는 응답 본문을 직접 읽어야 합니다.

#### 제한된 권한에만 걸리는 SQL 방화벽

LLM이 쓴 SQL과 지표 SQL은 모두 실행 전에 SQL 방화벽과 Cedar(AWS가 만든 오픈 소스 권한 정책 언어) 정책을 거칩니다. SELECT만 허용하고 위험한 함수와 테이블 함수를 막고 함수 허용 목록을 적용하는 검사는 항상 돕니다. 테이블 허용 목록과 열 거부 목록은 사용자의 권한 프로필에 그 항목이 있을 때만 적용합니다([sql_firewall.py:1052-1079](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079)). 관리자로 실행한 이번에는 모든 판정이 `decision allow, restricted false`였습니다.

`information_schema.columns`를 묻는 질문을 Tier 2로 고정해 보냈습니다. 첫 SQL은 방화벽을 통과했는데, 관리자 권한에 테이블 허용 목록도 열 거부 목록도 없어서 제한 없는 권한으로 판정됐기 때문입니다([sql_firewall.py:1077-1079](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1077-L1079)). 방화벽의 시스템 스키마 패턴도 PostgreSQL, Redshift, MySQL, SQL Server용만 있고 Trino·Athena용은 없습니다([sql_firewall.py:304-309](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L304-L309)). 이 SQL은 27ms 만에 `AthenaQueryError`로 실패했습니다. 코드상 Athena 클라이언트가 제출 전에 `information_schema`를 네임스페이스 밖 참조로 거부하므로 그 검사에 걸렸을 가능성이 크지만, SQL 원문이 로그에 없어 확인하지 못했습니다. 교정 단계에서 모델은 프롬프트에 있던 스키마를 상수로 나열한 SQL을 썼고 이 SQL은 방화벽을 통과해 40행을 돌려줬습니다.

```sql
SELECT 'policy' AS table_name, 'policy_id' AS column_name
UNION ALL SELECT 'policy', 'agent_id'
UNION ALL SELECT 'policy', 'customer_id'
...
```

방화벽에는 테이블을 읽지 않거나 상수만 내보내는 SQL을 거부하는 규칙이 있지만, 원천을 볼 권한(`viewSource`)이 있는 사용자에게는 적용하지 않습니다([sql_firewall.py:1027-1048](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1027-L1048)). 관리자에게는 스키마가 이미 보이므로 설계대로의 동작입니다. 스키마를 볼 수 없는 분석가 권한이라면 같은 SQL이 거부돼야 하지만, 그 경우는 실행하지 않았습니다. 테이블 허용 목록이 없는 권한에서는 방화벽이 문장 형태만 검사하므로, 어떤 테이블을 볼 수 있는지는 권한 설정에서 정해야 합니다.

### 사용자 토큰을 그대로 넘기는 MCP 서버

MCP 서버는 AgentCore Runtime에서 Streamable HTTP로 돌고 `tools/list`는 도구 15개를 돌려줬습니다. 핵심 도구 7개(`list_namespaces`, `list_metrics`, `describe_schema`, `query`, `translate_sparql`, `rag_retrieval`, `graph_traversal`)와 지표 읽기 도구 8개이고, 지표 쓰기 도구 5개는 기본으로 꺼져 있습니다([server.py:2040-2073](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073)). 모듈 설명의 "Exposes 7 MCP tools"는 예전 값입니다.

토큰은 MCP·CLI 전용 Cognito 클라이언트의 ID 토큰이어야 하고, `aud`가 그 클라이언트입니다. 문서에 따르면 웹 클라이언트 토큰은 401로 거부되는데, 이번에 시험하지는 않았습니다. 서버는 AgentCore의 JWT 검사와 별개로 서명을 다시 확인하고([claims.py:1-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8)), 사용자의 권한을 풀어 낸 뒤 사용자의 bearer 토큰을 그대로 Context Manager에 넘깁니다([context_manager.py:107-120](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120)). 에이전트가 자기 신원으로 데이터를 읽는 일이 없으므로, 방화벽과 Cedar 판정은 질문한 사람의 권한으로 내려집니다. MCP로 보낸 Q1은 REST와 같은 Tier 1 경로를 3.9초에 탔습니다. `describe_schema`는 생성한 클래스마다 부모 클래스를 `b36133135` 같은 빈 노드 ID로 보여 줬는데, 키의 카디널리티 제약(`owl:Restriction`)을 이름 있는 부모 클래스처럼 보고한 결함입니다.

### 문서 그래프는 graphrag-toolkit 파이프라인 그대로

문서 쪽은 graphrag-toolkit의 렉시컬 그래프 파이프라인을 COA가 ECS 작업으로 감싼 것입니다. 걸린 시간과 토큰, `CL00023`의 연결이 그래프에 들어간 방식, 청구 번호로 검색해도 다른 메모에 밀린 이유는 graphrag-toolkit의 렉시컬 그래프 구축에서 본 그대로입니다. COA 서빙에서는 Deep Reasoning의 그래프 검색이 여섯 번 중 다섯 번 시간 초과로 끝났습니다. LLM이 뽑은 사실이 검토 없이 그대로 질의 대상이 되므로, 1부의 기준으로 이 그래프는 검증되지 않은 추출이고 구축 시점 경계는 구축의 맨 끝에 있습니다.

### 경로마다 다른 답 하나의 토큰과 시간

COA는 요청마다 `includeLlmUsage`로 토큰을 돌려주고 CloudWatch의 `COA/*` 네임스페이스에 단계별 지표를 남깁니다. 문서에는 질문당 비용이 없지만 이 값으로 경로별 비용을 볼 수 있습니다.

| 경로 | LLM 호출 | 입력 / 출력 토큰 | 지연 | 이번 결과 |
|---|---|---|---|---|
| Tier 1 지표(빠른 경로) | 0 | 0 / 0 | 3.9~12.3초 | Q1 7/7 |
| Tier 2 NL→SQL | 라우터 1, SQL 작성 1 | 약 8,900 / 430~750 | 16.9~45.3초 | Q2 47/47, 바꿔 물은 Q1 0/7 |
| Tier 3 → Deep Reasoning | 라우터, 합성, 루프 | 24,907 / 3,256 | 65.1~73.7초 | Q3 맞음 |
| Deep Reasoning | 라우터(고정 시 없음), 계획·합성 루프 | 36,525~50,593 / 3,887~6,124(MCP 실행은 기록 없음) | 34.1~135.7초 | Q2 "20건", Q4 1/3(스트리밍)과 3/3(MCP) |

구축 쪽에서 정형 원천은 보강과 재순위를 합쳐 약 2만 8천 토큰이었고 COA는 이를 0.04달러와 0.02달러로 기록했습니다. 앞에서 본 문서 쪽 토큰은 그 200배가 넘습니다. 사용량이 적은 동안에는 질문 비용보다 기본 구성의 유휴 인프라 비용(월 약 1,600달러)이 훨씬 큽니다.

글쓴이가 보기에 COA에서 다시 실행해도 같은 숫자가 나온 경로는 거버넌스 지표와, LLM이 쓴 SQL을 엔진이 실행하고 행을 그대로 돌려준 경로였습니다. 운영에서는 자주 묻는 숫자를 지표로 정의하고 동의어를 넉넉히 넣고, 재현이 필요한 질문은 `tierOverride`나 `strategy`로 경로를 고정하고, 결과 검사가 필요하면 Rules 저장소로 규칙을 게시하는 순서가 맞다고 봅니다. 문서도 색인된 네임스페이스에서 지표 질문이 빠른 경로를 타는지는 확인하지 않았으므로, 그런 곳에서는 지표 질문도 `tierOverride: 1`로 지표 경로를 지정해 두는 쪽이 안전해 보입니다. Deep Reasoning과 문서 경로는 근거를 찾는 데 쓰고 답 문장 속 숫자는 `queryUsed`의 SQL을 다시 실행해 확인해야 합니다.

## 7. AWS Context: 관리형 컨텍스트 그래프

AWS Context는 Glue 카탈로그의 구조를 LLM 없이 그래프로 옮깁니다. 사람이 올린 검증된 쿼리와 데이터 사전은 가져오기 작업이 해석해 검토 없이 반영했습니다. 이 해석에 모델이 쓰였는지는 결과물로 추정할 수밖에 없었습니다. 기본 설정에서 사람 검토를 거친 것은 온톨로지 대응 제안뿐이었습니다. 질문에 답할 때는 에이전트가 SQL과 답 문장을 모두 썼고, 틀린 답(Q2)은 질문을 다르게 읽은 데서 나왔습니다.

### GA 2주 차의 실행 조건: 미리 보기 기능과 신원 없는 호출

AWS Context는 2026-12-01에 GA가 됐고, 온톨로지, 에이전트 피드백 학습, SageMaker AI·스트리밍·Databricks·Snowflake 연결은 미리 보기로 남았습니다([GA 발표](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available)). 리소스의 단위는 Agent Context이고 하나가 그래프 하나를 가지며 저장은 관리형 Neptune Analytics가 맡습니다. 실습은 2026-12-14 us-east-1에서 했고, 아래 시각은 모두 한국 시간입니다.

시작 단계에서 확인한 조건은 셋입니다.

- 설치된 AWS CLI 2.37.12에는 `context` 명령이 없었습니다. botocore 1.44.23에는 서비스 모델(작업 52개)이 있어서 모든 호출을 boto3로 했습니다.
- Glue의 카탈로그 자동 검색(auto-discovery)이 계정 설정으로 꺼져 있었습니다(`OPTED_OUT`). 문서대로 Glue는 이 설정이 켜진 계정에서만 메타데이터를 보냅니다([Glue Data Catalog 연결](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html)). 같은 문서는 수집 역할에 `glue:SendMetadata`가 없으면 메타데이터가 오지 않는데 오류도 나지 않는다고 적고 있습니다.
- 계정의 IAM Identity Center 세션으로는 데이터 호출이 모두 막혔습니다. `ExecuteSql`은 "this IAM Identity Center sign-in uses the legacy experience of trusted identity propagation, which AWS Context doesn't support for Lake Formation"이라는 오류를 냈고, `sts:SetContext`를 허용한 데이터 접근 역할을 연결에 붙여도 같았습니다. trusted identity propagation은 IAM Identity Center의 사용자 신원을 세션에 실어 데이터 원천의 권한 검사까지 전달하는 기능입니다. 오류가 안내한 Simplified trusted identity propagation은 계정 전체 설정이라 켜지 않았습니다.

그래서 실습은 최종 사용자 신원이 없는 일반 IAM 역할로 했습니다. 사용자별 ACL 필터링은 시험하지 못했고, 신원이 없는 호출은 AWS Context가 자기 에이전트의 추적(trace)을 남기지 않으므로 피드백 학습도 직접 올린 추적으로만 시험했습니다.

### 문서와 동작이 달랐던 세 곳

호출을 짜기 전에 알아야 할 차이가 세 곳 있었습니다. 모두 2026-12-14 us-east-1에서 본 동작입니다.

- 내장 온톨로지 ID: 사용 설명서는 API 요청에서 내장 온톨로지를 ID `data`로 가리키라고 하지만([내장 온톨로지](https://docs.aws.amazon.com/context/latest/userguide/ontology-built-in.html)), `CreateAgentContext`는 이 ID를 사용자 정의 온톨로지로 보고 거부했습니다. 계정 칸을 비운 ARN은 받았습니다.

```text
{"ontologyId": "data"}
→ ValidationException: Custom ontologies are supported only on Bedrock Knowledge Base
  connections, but connection arn:aws:context:us-east-1:123456789012:connection/conn-… is type GLUE_DATA_CATALOG.

{"ontologyId": "arn:aws:context:us-east-1::ontology/data"}
→ CREATING, 63초 뒤 ACTIVE
```

- `ExecuteSql`의 요청 모양: 사용 설명서는 테이블 목록을 `tableArnList`라고 적지만, API 참조와 실제로 동작한 호출은 `query.sql.tables[].glueTableArn`이었습니다.
- SQL 엔진: 사용 설명서와 API 참조는 모두 질의 엔진이 "PostgreSQL-compatible" SQL을 받는다고 적습니다([ExecuteSql](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html), [SqlQuery](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html)). 실제 오류는 Apache Calcite에서 나왔습니다. 없는 열은 `org.apache.calcite.runtime.CalciteContextException`으로, 날짜 차이에 `ABS`를 쓴 쿼리는 `Cannot apply 'ABS' to arguments of type 'ABS(<DATE>)'`로 거부됐고, 숫자 합계는 DOUBLE로 돌아왔습니다. PostgreSQL에서 되는 식이 여기서는 안 될 수 있습니다.

### 일곱 단계의 판단 주체: 사람이 승인하는 것은 그라운딩뿐

실습에서 지식은 일곱 단계로 들어왔고, 기본 정책 아래에서 사람이 승인한 단계는 그라운딩 하나였습니다.

AWS Context는 수집, 가져오기, API 호출, 피드백에서 오는 모든 변경을 변경 세트(change set)로 받습니다. 변경 세트는 노드와 엣지의 추가·수정을 묶은 단위로, 그것을 만든 원천(`generatedBy`)과 상태(`DRAFT`, `PUBLISHED`, `FAILED`, `SUPPRESSED` 등)를 가집니다. 큐레이션 정책(curation policy)은 원천별로 변경 세트를 바로 게시할지 사람 검토로 돌릴지 정하는 규칙이고, 따로 지정하지 않으면 `system-default-curation-policy`가 적용됩니다.

<a href="/assets/images/aws-context-flow.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: AWS Context를 실제로 실행한 흐름(2026년 12월 14일, us-east-1). 모든 쓰기는 변경 세트로 들어오고, 기본 큐레이션 정책에서 사람이 검토한 것은 그라운딩 제안뿐이었습니다. LLM이 결과를 마지막으로 바꾸는 지점은 에이전트가 답을 쓰는 단계입니다">
  <img src="/assets/images/aws-context-flow.png" alt="AWS Context 실습 흐름. 위쪽 구축 시점에서는 Glue 푸시(LLM 없음, 테이블 8개·열 41개·용어집·계보, 결정적 노드 ID, 실패한 변경 세트 3개로 고아가 된 테이블 3개), 검증된 쿼리 가져오기(VALID_SQL, METRIC, 신뢰도 0.9의 JOINS_TO), 데이터 사전 가져오기, 온톨로지 게시(OWL을 속성 그래프 스키마로 변환, SHACL은 텍스트로 저장), 그라운딩 제안이 변경 세트가 되어 큐레이션 정책을 지난다. 그라운딩 제안만 사람의 승인을 기다리며 14일 뒤 자동 거절된다. 아래쪽 질의 시점에서는 AgenticRetrieve가 추측 검색, 계획, 그래프 검색이나 SQL 실행, 인용이 붙은 답 작성을 반복하고 결과마다 50행·2만 자까지만 본다." />
</a>

| 단계 | 입력 | 판단 주체 | 출력 | 이번 실행 |
|---|---|---|---|---|
| 1. Glue 푸시 | Glue 데이터베이스 하나의 테이블과 열, 비즈니스 용어집, 계보 | 서비스 코드(LLM 없음) | 데이터베이스·테이블·열·용어·계보 노드, 결정적 노드 ID | 09:55:56부터 17초, 변경 세트 26개(3개 `FAILED`) |
| 2. 검증된 쿼리 가져오기(`importVerifiedQueries`) | 질문 주석을 단 SQL 파일 하나 | 서비스(모델 사용은 추정), 검토 없음 | VALID_SQL(원문 그대로), 파생 METRIC과 JOINS_TO | 09:59:18.2부터 약 26초, 변경 세트 3개 자동 승인 |
| 3. 데이터 사전 가져오기(`importDataDictionary`) | Markdown 사전 하나 | 서비스(모델 사용은 추정), 검토 없음 | 열·테이블 설명, CONCEPT, METRIC 보강 | 09:59:17.8부터 약 66초, 변경 세트 12개 자동 승인 |
| 4. 온톨로지 게시(`CreateOntology`) | Turtle 온톨로지 | 서비스의 변환(`owl-derivation-3`) | 노드·엣지 타입 스키마, 실행되지 않는 SHACL 트리플 | 올리자마자 `PUBLISHED`, 137개와 162개 트리플의 두 버전 |
| 5. 그라운딩 | 게시한 온톨로지, Glue 테이블과 열 | 서비스가 제안하고 사람이 승인 | 테이블→클래스, 열→속성 `MAPPED_TO` | 09:58:12~15에 제안 6개, 5개 승인과 1개 거절 |
| 6. 지식 베이스 동기화와 추출 | S3 문서 112개 | Bedrock 색인(AWS Context의 추출은 미관찰) | 지식 베이스 구절(그래프 엔티티는 없음) | 동기화 3분에 112개 색인, 그 뒤 100분 동안 추출 없음 |
| 7. 답하기(`AgenticRetrieve`) | 질문 | 에이전트 LLM(검색어, SQL, 답 문장) | 인용이 붙은 답, 실행한 SQL과 결과 행 | 질문당 12.9~44.5초 |

번호는 원천별로 붙였고 시간순은 아닙니다. 지식 베이스 동기화(6)는 09:56:33에 시작해 다른 단계와 겹쳐 돌았고, 그라운딩(5)은 두 가져오기보다 1분쯤 먼저 제안을 냈습니다. 두 가져오기(2, 3)는 0.4초 간격으로 시작해 동시에 돌았습니다.

### Glue 메타데이터가 그래프가 되기까지: LLM 없는 17초

Glue 연결(`GLUE_DATA_CATALOG`, 범위는 데이터베이스 하나)은 만들자마자 `ACTIVE`였습니다. 동기화 작업이나 일정은 따로 없고, Glue가 연결에 지정한 수집 역할(`context:IngestAgentContext`, `glue:SendMetadata`)로 밀어 넣습니다. 첫 변경 세트는 자동 검색을 켜고 12.3분 뒤인 09:55:56에 도착했고, 17초 동안 수집 변경 세트 26개가 들어왔습니다.

들어온 내용은 문서가 적은 범위(데이터베이스, 테이블, 열과 Glue 비즈니스 용어집)와 맞았습니다. 테이블과 열 설명은 Glue에 없어서 비어 있었습니다.

- 데이터베이스 노드 1개(SCHEMA), 테이블 노드 8개(이름, ARN, 종류, 카탈로그, 생성·수정 시각, `sourceVersion`), 열 노드 41개(`columnName`, `dataType`, `isPartitionKey`)와 `HAS_TABLE`, `HAS_COLUMN` 엣지
- 미리 만들어 둔 Glue 비즈니스 용어집과 용어 3개(지급 보험금, 사고 지역, 사기 의심 청구), 용어집과 용어를 잇는 `HAS_TERM`, 열에서 용어로 가는 `TAGGED_WITH`
- 값, 통계, 조인 엣지는 없었습니다. Glue 테이블에 외래 키가 없으므로 이 시점에 그래프가 아는 조인은 하나도 없습니다.

문서대로 Glue 계보(lineage)도 함께 들어왔습니다([Glue 비즈니스 컨텍스트](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html)). 다만 계보는 수집 변경 세트 26개와 별도로, 문서에 나오지 않는 `DATA_SOURCE_EXTRACTION`이라는 이름의 변경 세트 8개에 실려 왔습니다. 테이블을 만든 `CREATE TABLE` 실행이 JOB 노드 8개가, S3 접두사가 LINEAGE_DATASET 노드 8개가 됐고 `CONSUMES`, `PRODUCES` 엣지로 이어졌습니다. 이름은 추출이지만 내용은 Glue 기록을 옮긴 것이고 LLM 추출은 없었습니다.

노드 ID는 내장 Data 온톨로지(템플릿 버전 2.2.13)에 적힌 공식으로 만들어집니다. 같은 카탈로그를 다시 넣으면 같은 ID가 나오므로, 이 부분은 LLM이 끼지 않는 결정적 구축입니다.

```text
glueDatabase:<account>:<database>          glueDatabase:123456789012:coa_blog_dev_insurance
glueTable:<URL 인코딩한 테이블 ARN>          glueTable:arn%3Aaws%3Aglue%3Aus-east-1%3A123456789012%3Atable%2F…%2Fclaim
glueColumn:<URL 인코딩한 테이블 노드 ID>:<열>   glueColumn:glueTable%3Aarn%253Aaws…%252Fpayment:paid_date
```

결함도 하나 있었습니다. `agent`, `claim`, `policy` 세 테이블의 노드와 `HAS_TABLE` 엣지를 넣는 변경 세트 3개가 같은 시각(09:55:56.52)에 `FAILED`로 끝났고, `statusReason`은 비어 있었습니다. 데이터베이스 노드에서 깊이 2로 탐색하면 테이블 8개 가운데 5개만 나옵니다. 세 테이블은 뒤이은 갱신으로 노드와 열이 생겨 있어서 테이블 노드에서 출발하면 탐색되지만 데이터베이스에서는 닿지 않는 고아 노드가 됐습니다. 재시도는 시험하지 않았습니다. 이 수집 전체가 기본 정책 아래에서 검토 없이 반영됐고 접근 제어는 `NO_ACL`이었으므로, 수집이 끝나면 데이터베이스 노드에서 닿는 테이블 수를 Glue와 맞춰 봐야 합니다.

### 검증된 쿼리와 데이터 사전: SQL 원문은 그대로, 파생 노드는 검토 없이

검증된 쿼리를 넣기 전에도 Q1 "2026년 3분기 지역별 지급 보험금 합계는?"은 17.6초 만에 7개 지역 모두 정답이었습니다. 에이전트는 기간 기준을 Glue 용어집의 '지급 보험금' 정의에서 지급일(`paid_date`)로 잡았고, 조인은 "두 테이블 사이에 조인 컬럼을 명시한 관계는 확인되지 않았습니다"라고 밝힌 뒤 이름이 같은 열(`claim_id`)로 했습니다. 맞기는 했지만, 정의가 없어서 이름으로 추측한 조인입니다.

그다음 1부의 Q1 지표는 SQL 파일 하나로, 데이터 사전은 Markdown 파일 하나로 올렸습니다. 두 작업은 `StartTask`로 0.4초 간격을 두고 시작해(데이터 사전 09:59:17.8, 검증된 쿼리 09:59:18.2) 동시에 돌았고, 작업 유형은 `IMPORT_VERIFIED_QUERIES`와 `IMPORT_DATA_DICTIONARY`, 진행은 `GetTask`로 확인했습니다. 올린 SQL은 다음과 같습니다.

```sql
-- Question: 2026년 3분기 지역별 지급 보험금 합계는? (Total paid claim amount by loss region for 2026 Q3)
-- Metric: paid claims by loss region; period on payment.paid_date
SELECT c."loss_region" AS "loss_region", SUM(p."paid_amount") AS "paid_total"
FROM "arn:aws:glue:us-east-1:123456789012:table/coa_blog_dev_insurance/payment" p
JOIN "arn:aws:glue:us-east-1:123456789012:table/coa_blog_dev_insurance/claim" c ON p."claim_id" = c."claim_id"
WHERE p."paid_date" >= DATE '2026-07-01' AND p."paid_date" < DATE '2026-10-01'
GROUP BY c."loss_region"
ORDER BY c."loss_region";
```

검증된 쿼리 작업은 생성부터 완료까지 약 26초 걸렸고 변경 세트 3개를 만들었으며 세 개 모두 자동 승인됐습니다. 그래프에 생긴 것은 성격이 다른 두 가지입니다. 사람이 쓴 SQL을 그대로 담은 노드 하나와, 작업이 그 파일에서 파생한 노드와 엣지입니다.

- 원문: VALID_SQL 노드 하나. ID는 `validSql:<sha256(질문)>:<sha256(SQL)>`이고 SQL을 글자 그대로 담았습니다. 질문은 주석에서 가져왔습니다.
- 파생: METRIC 노드 `metric:paid claims by loss region`. 이름은 `-- Metric:` 주석에서, `formula`는 SELECT 절에서 뽑은 `SUM(p."paid_amount")`이고 조인과 기간 조건은 들어 있지 않습니다. 별칭 `p`도 원래 쿼리 밖에서는 뜻이 없습니다.
- 파생: `payment`에서 `claim`으로 가는 JOINS_TO 엣지 하나. 서비스가 SQL에서 추론했다는 표시가 붙었습니다.
- 파생: VALIDATES_TABLE, DERIVED_FROM, RELATED_TO 엣지

```json
{"edgeType": "AWS::CONTEXT::JOINS_TO",
 "confidence": 0.9, "inferenceMethod": "GRAPH_BUILD/context_ingestv18",
 "joinType": "INNER", "sourceJoinKeys": ["claim_id"], "targetJoinKeys": ["claim_id"]}
```

부작용도 있었습니다. 검증된 쿼리 작업이 `payment.paid_date` 열의 설명을 주석 조각인 "Period on payment.paid_date"로 덮어썼습니다. 이번에는 약 40초 늦게 끝난 데이터 사전 작업이 이 설명을 다시 사전의 문장으로 덮어썼습니다. 두 작업이 동시에 돌았으므로 어느 설명이 남을지는 끝나는 순서에 달린 경합이었고, 병합이나 검토는 없었습니다.

데이터 사전 작업은 생성부터 완료까지 약 66초 걸렸고 변경 세트 12개가 모두 자동 승인됐습니다. 열 설명 41개와 테이블 설명 5개가 들어갔습니다. CONCEPT 노드 3개(별칭 '사기 의심 청구'를 단 fraud suspect claim, "'지난 분기'는 2026년 12월 기준 2026년 3분기"라는 last quarter, 분기 정의)와 개념에서 열로 가는 MAPS_TO 엣지가 생겼습니다. 앞에서 만든 METRIC 노드에는 설명, `dimensions: ["claim.loss_region"]`, 키워드 '지역별 지급 보험금', 단위 KRW가 더해졌습니다. 사전에는 외래 키 8개를 "Joins to policy.policy_id"처럼 적었지만 여기서 JOINS_TO 엣지는 하나도 생기지 않았고, 조인 정보는 열 설명 문장으로만 남았습니다. 그래프 전체의 조인 엣지는 검증된 쿼리에서 추론한 하나뿐이었습니다.

파생 노드를 무엇이 만들었는지는 응답만으로 알 수 없습니다. 작업 응답과 변경 세트에는 모델 ID도 토큰 사용량도 없습니다. 주석에서 공식을 뽑고, SQL에서 조인을 신뢰도 0.9로 추론하고, 산문에서 개념을 만든 결과로 보면 모델이 해석했다고 보는 것이 자연스럽지만 추정입니다. 문서는 작업이 파일을 한 번 읽고 더한 내용을 변경으로 기록한다고만 적습니다([컨텍스트 사용자 지정](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html)).

두 작업 모두 올린 파일의 내용을 보관하지 않고 이름, 크기, 형식만 남깁니다. 지표도 타입이 있는 객체가 아니라 가져오기 작업이 글에서 뽑아 속성을 채운 그래프 노드이고, 형식을 갖춘 지표를 만드는 API는 없으며 자유 속성을 받는 `CreateChangeSet`만 있습니다. 1부의 시맨틱 레이어에서는 엔진이 지표 정의로 SQL을 만들었지만, 여기서는 에이전트가 공식 문자열과 검증된 쿼리를 읽고 SQL을 직접 씁니다. 문서는 "A metric formula or verified query is used exactly as written"이라고 적고 있고([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)), 실습한 한 사례에서는 그대로였습니다. 가져온 뒤의 Q1은 검증된 쿼리와 같은 SQL을 실행하고 답에 그렇게 밝혔습니다. 다만 이때 질문은 등록한 질문과 글자까지 같았고, 바꿔 묻는 경우는 시험하지 않았습니다.

### 온톨로지: 초안 없이 게시되고 SHACL은 텍스트로 남음

온톨로지는 미리 보기 기능입니다. 보험 온톨로지를 Turtle로 올리자 `CreateOntology`가 바로 `PUBLISHED`, 버전 1.0.0을 돌려줬습니다. 문서의 수명 주기에서 초안(draft)은 직접 작성하거나 유도(induction)한 온톨로지에만 있고, 게시본은 내용이 바뀌지 않으며 고치려면 새 온톨로지로 올려야 합니다([온톨로지 수명 주기](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html)). 사용자 정의 온톨로지는 지식 베이스 연결에만 쓸 수 있습니다([온톨로지 진입점](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html)).

게시할 때 `owl-derivation-3`이라는 변환이 OWL을 속성 그래프 스키마로 바꿉니다. 클래스마다 JSON Schema(데이터 속성은 타입이 있는 필드가 되고 `name`, `summary`가 더해짐)와 노드 ID 공식을 만들고 엣지 타입의 끝점 목록에는 하위 클래스를 넣습니다. 137개 트리플로 된 첫 버전에서 노드 타입 7개와 엣지 타입 5개가 나왔고, 식별 속성이 없는 클래스는 `adjuster:${id}`처럼 합성 ID를 받으면서 "Node ids cannot be changed after publishing"이라는 경고가 붙었습니다. 그래서 `policyId`, `adjusterId` 같은 식별 속성을 더한 162개 트리플짜리 두 번째 버전을 새 온톨로지로 올렸습니다.

```json
{"typeName": "CUSTOM::EXAMPLE_COM_INSURANCE_ONTOLOGY::V::CLAIM",
 "nodeId": "claim:${claimId}",
 "schema": {"properties": {"claimId": "string", "claimedAmount": "integer",
            "fraudSuspect": "boolean", "lossDate": "date", "lossRegion": "string", …}}}
```

SHACL은 그래프에 들어가지만 실행되지 않습니다. 첫 버전부터 보험기간 밖 사고를 찾는 SPARQL 제약을 넣었고, 두 번째 버전에는 `FraudSuspectClaim`의 `owl:equivalentClass` 제한을 더했습니다. 변환 결과의 `UNHANDLED_CONSTRUCTS`가 `sh:sparql`, `sh:select`, `sh:minInclusive`, `owl:equivalentClass` 등이 해석되지 않았다며 "Your uploaded file keeps them, but they do not affect extraction or search"라고 알렸습니다. 해당 문장은 첫 버전에서 15개, `owl:equivalentClass` 제한을 더한 두 번째 버전에서 18개였습니다. 셰이프 트리플은 RDF 모양 그대로 노드와 엣지가 됐습니다. `ClaimInPolicyPeriodShape`에서 `sh:targetClass`로 `Claim`에 가는 엣지가 있고, 빈 노드 하나에 SPARQL 문자열과 `sh:message`가 들어 있습니다. 이 SPARQL을 실행하는 구성요소는 없고, 문서도 규칙을 "as guidance, on a best-effort basis"로 적용한다고 적습니다([업무 규칙](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html)).

온톨로지를 지식 베이스 연결에 매핑하는 것이 곧 연결(association)이었습니다. 매핑 뒤 `IMPORT_ONTOLOGY_TASK` 변경 세트와 `ONTOLOGY_CLASS`, `ONTOLOGY_PROPERTY` 노드가 생겨 바로 검색됐고, 따로 `StartTask importOntology`를 부르면 이미 연결로 올라갔다는 ConflictException이 납니다.

### 그라운딩 제안: 테이블마다 하나, 14일 뒤 자동 거절

AWS Context의 그라운딩(grounding)은 Glue 테이블과 열을 사용자가 올린 온톨로지의 클래스와 속성에 잇는 백그라운드 작업입니다. COA에서 같은 이름으로 부른 단계는 새 클래스를 Schema.org 같은 공개 어휘에 대응시키는 일이었으므로, 이름만 같고 잇는 대상이 다릅니다. 온톨로지를 매핑하고 약 2분 뒤(09:58:12~15) 제안 6개가 생겼습니다. 클래스가 맞는 테이블마다 하나씩이고 온톨로지에 클래스가 없는 `agent`와 `coverage`는 제안을 받지 못했습니다.

- 제안 하나는 `MAPPED_TO` 엣지를 넣는 변경 세트 하나입니다. 테이블에서 클래스로, 열에서 속성으로 갑니다.
- `claim`은 연결 10개를 받았습니다. `claim.shop_id`가 `repairedAt`, `claim.adjuster_id`가 `handledBy`로 가는 등 외래 키 열은 객체 속성에 이어졌고, 맞는 속성이 없는 `coverage_id`와 `status`는 빠졌습니다.
- 상태는 `PENDING_REVIEW`이고, `expiresAt`은 생성 시각에 정확히 14일을 더한 2026-12-28입니다. 문서대로 기본 정책에서는 14일 안에 검토하지 않으면 자동으로 거절됩니다([그라운딩 동작](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html)).

```json
{"title": "Update 'glueColumn:…repair_shop:shop_id → iri:…ontology#repairShopId' and 2 more relationships",
 "generatedBy": "ONTOLOGY_GROUNDING", "status": "PENDING_REVIEW",
 "createdAt": "2026-12-14T09:58:15", "expiresAt": "2026-12-28T09:58:15",
 "triggeringPolicies": [{"policyId": "system-default-curation-policy"}]}
```

`AcceptCurationProposal`로 다섯 개를 승인하고 `RejectCurationProposal`로 `adjuster` 하나를 거절하자 문서대로 동작했습니다. 승인한 테이블에는 `claim → #Claim`, `claim_id → #claimId` 같은 `MAPPED_TO` 엣지가 생겼고, 거절한 변경 세트는 `SUPPRESSED`가 되어 `adjuster`에는 연결이 남지 않았습니다. 기본 정책이 검토로 돌리는 변경은 추적 분석과 온톨로지 그라운딩 두 종류뿐이라고 문서에 적혀 있고([검색 지시문](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html)), 실습에서도 사람 검토를 거친 것은 이 제안들뿐이었습니다. 제안에도 엣지에도 신뢰도 점수가 없으므로 검토자는 연결을 하나씩 모두 봐야 합니다.

### 문서: 지식 베이스는 연결됐지만 100분 동안 추출 없음

문서는 Bedrock 관리형 지식 베이스를 거쳐야만 들어옵니다([비정형 원천](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html)). 관리형 임베딩을 쓰는 `MANAGED` 지식 베이스에 S3 커넥터로 112개 파일(약관, `CL00001`~`CL00099`의 메모와 보고서)만 넣었습니다. 문서당 추출 비용이 공개돼 있지 않아서 범위를 줄였습니다. 동기화는 3분 걸렸고 112개가 색인됐으며 실패는 0개였습니다. AWS Context 쪽에는 `BEDROCK_KNOWLEDGE_BASE` 연결을 만들었습니다. Bedrock이 맡는 수집 역할과 읽기용 데이터 접근 역할이 필요하고, 두 번째 버전 온톨로지와 `extractionDepth: STANDARD`로 매핑했습니다.

CloudTrail에는 동기화가 끝나고 약 4분 뒤인 10:03:23에 Bedrock이 수집 역할을 네 번 맡은 기록이 남았습니다. 그 뒤 11:45까지 약 100분 동안 아무것도 생기지 않았습니다.

- 지식 베이스에서 온 추출 변경 세트, 제안, 엔티티 해소 변경 세트가 없었습니다.
- 두 번째 버전 공식대로라면 생겨야 할 인스턴스 노드(`claim:CL00023`, `adjuster:AJ03`, `repairShop:S07`)를 탐색하면 빈 목록이 나왔습니다. `대성모터스 7호점` 같은 이름으로 검색해도 스키마와 온톨로지 노드만 걸렸습니다.
- 연결은 `ACTIVE`이고 실패 필드가 없었습니다. 두 번째 동기화는 바뀐 문서가 없다며 아무것도 시작하지 않았고, 어디에도 오류가 없었습니다.

원인은 모릅니다(대기열, 권한, 문서에 없는 선행 조건 모두 가능합니다). 문서는 비정형 추출이 구조 수집보다 오래 걸린다고만 하고 시간은 적지 않습니다([추출 비용과 지연](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html)).

추출은 없었지만 문서는 답에 쓰였습니다. 에이전트 검색은 연결의 데이터 접근 역할(`bedrock:Retrieve`)로 지식 베이스 구절을 읽어 S3 URI와 전문을 담은 DOCUMENT 항목으로 돌려줬습니다. `CL00023` 메모의 "견인 기사가 차량을 대성모터스 7호점(S07)로 안내 … 입고 기록은 시스템에 아직 등록되지 않음"도 문서로 돌아왔고, 첫 Q2 실행은 이 글만 읽고 `CL00023`을 `S07`에 이었습니다. 타입이 있는 `Claim → repairedAt → RepairShop` 엣지는 끝내 생기지 않았습니다.

### MCP와 에이전트 반복: SQL 오류를 읽고 다시 쓰기

MCP 엔드포인트는 AWS가 운영하는 `https://context-mcp.us-east-1.api.aws/mcp`이고, 서명 서비스 이름 `context-mcp`로 SigV4 서명을 합니다. `tools/list`는 문서대로 페이지로 나뉘고([MCP 서버](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html)) 모두 받으면 도구가 18개입니다. 첫 페이지에는 `AcceptCurationProposal`, `AgenticRetrieve`, `AgenticRetrieveStream`, `CreateChangeSet` 네 개와 다음 커서가 옵니다. 커서를 따라가지 않는 클라이언트도 에이전트 검색은 할 수 있지만, `ExecuteSql`, `SearchAgentContext`, `TraverseAgentContext`는 직접 부를 수 없고 쓰기 도구 두 개를 먼저 받습니다.

`AgenticRetrieveStream`의 진행 알림을 보면 에이전트가 어떻게 도는지 보입니다. 원래 질문으로 한 번 추측 검색(speculative retrieval)을 하고, 계획과 병렬 검색 1~3개를 되풀이한 뒤 답을 씁니다. 검색 한 번은 그래프 검색어일 수도 SQL일 수도 있습니다. SQL이 실패하면 에이전트가 오류 원문을 받아 쿼리를 다시 씁니다. Q2의 진행 알림 37개 가운데 일부입니다.

```text
Starting speculative retrieval for query: 이 청구(CL00044)와 같은 정비업체·손해사정인을 거친 청구 중 1년 안에 다시 청구된 건은?
Agent planning started / Agent planning completed
Starting retrieval for query: claims 청구 정비업체 손해사정인
Starting retrieval for query: CL00044
Starting retrieval for query: SELECT * FROM "arn:aws:glue:…/repair_shop" WHERE "name" LIKE '%대성모터스%' OR "shop_id" LIKE '%7%' LIMIT 50
org.apache.calcite.runtime.CalciteContextException: From line 1, column 100 to line 1, column 105: Column 'name' not found in any table
Starting retrieval for query: SELECT * FROM "arn:aws:glue:…/repair_shop" LIMIT 40
Starting retrieval for query: 견인 기사가 차량을 대성모터스 7호점(S07)로 안내 입고 기록 미등록 담당 AJ03
```

답에는 출처가 세 가지로 붙습니다. `citations`는 답 문장의 글자 구간을 노드 ID나 문서 ID에 잇습니다. 실행한 SQL은 `retrievedContext`의 노드마다 `properties.sourceQuery`로, 그 결과 행은 `summary`에 탭으로 구분한 표로 돌아오고, 문서는 전문이 돌아옵니다. 에이전트 자신은 결과마다 최대 50행, 2만 자까지만 봅니다([정형 데이터 질의 방식](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html)).

### Q1~Q4: 계산은 맞았고, 질문 해석과 읽은 범위에서 갈린 답

Q2는 위 진행 알림의 첫 줄 그대로, Q4는 "올해 사기 의심 청구에서 반복되는 수법은?"으로 물었습니다.

| 질문 | 지연, 실행한 것 | 답 | 정답과 비교 |
|---|---|---|---|
| Q1 2026년 3분기 지역별 지급 보험금 | 12.9초(검증된 쿼리 전 17.6초) | 7개 지역. VALID_SQL과 METRIC 노드를 인용하고 "쿼리는 컨텍스트에 등록된 검증된 SQL과 같은 쿼리입니다"라고 밝혔습니다 | 7/7 정확 |
| Q2 `CL00044`와 정비업체·손해사정인이 같고 1년 안에 다시 청구된 건 | 44.5초, SQL 5개, 문서 20개 | 37건 = 사고일이 2026-01-11 초과 2027-01-11 이하인 36건 + 메모로 이은 `CL00023` | 테이블 47건(접수일 기준 앞뒤 365일) + 메모에만 9건(넣은 문서에는 1건) |
| Q2 다시 실행(올바른 정의의 개념을 넣은 뒤) | 29.7초 | 36건(`CL00023` 제외) | 위와 같음 |
| Q3 `CL00001`은 보상 대상인가 | 15.8초, SQL 2개 | 보상 대상 아님. 메모의 경주 행사장을 근거로 제4조 3호, 보험기간은 SQL로 확인 | 정답(면책 청구) |
| Q4 올해 사기 의심 청구의 반복 수법 | 30.2초, SQL 1개, 문서 45개 | SQL로 116건 확인. 수법 셋과 수법별 청구 목록(허위 렌트 기간 7건, 부품 과다 청구 5건, 고의 후미 추돌 1건) | 넣은 문서 범위의 정답(같은 순서로 7, 5, 1건)과 청구 번호까지 같았습니다. 건수는 묻지 않았고, 116건 전체의 수법별 건수는 범위를 스스로 밝히며 답하지 않았습니다 |

Q2는 틀렸다기보다 다르게 읽었습니다. 에이전트는 "다시"를 기준 청구 이후로 해석하고 사고일로 1년 창을 잡았습니다. 답에는 그 기준과 함께 같은 조합의 이전 청구 11건을 뺐다고 적었습니다. 36건에 11건을 더하면 테이블 정답 47건이 됩니다. 정답은 접수일 기준 앞뒤 365일이지만, 질문 문장만으로는 뒤쪽만 보는 해석도 가능합니다. 같은 질문을 다시 실행하자 36건이 나오고 `CL00023`이 빠졌으므로, 메모 연결을 찾는지는 실행마다 달랐습니다.

Q3에서 보험기간 확인은 에이전트가 직접 쓴 SQL(계약 시작·종료일과 사고일 비교)이었고, 답은 SHACL 셰이프를 인용하지 않았습니다. 같은 조건이 약관 제4조 4호에도 있으므로 이 확인을 규칙 덕분이라고 볼 수 없습니다. 이 데이터에는 보험기간 규칙을 어기는 청구가 0건이라, 규칙만으로 판정되는 질문은 시험할 수 없었습니다.

Q4에서 SQL은 `ORDER BY "claim_id"`로 116건을 찾았지만 에이전트는 "이 중 50건만 조회했고"라고 적었습니다. 결과를 50행까지만 보는 한도와 맞습니다. 수법 세 가지와 청구 번호는 LLM이 문서를 읽고 쓴 목록인데도 넣은 문서 범위의 정답과 하나하나 같았습니다. 넣은 문서 부분집합과 50행 한도가 맞아떨어진 덕분으로 봅니다(추정). 부분집합의 13건(`CL00011`~`CL00097`)이 116건 가운데 번호가 가장 낮은 13건이어서, 청구 번호 순으로 자른 50행(50번째 행이 `CL00474`) 안에 모두 들어갔습니다. 전체 건수는 "메모 본문을 청구 번호별로 일괄 조회할 수단이 없어서" 세지 않았다고 답했습니다. 숫자를 지어내지 않고 범위를 밝힌 점은 COA Deep Reasoning의 Q2 답과 다릅니다.

### 피드백 학습: 97분 동안 결과 없음, 직접 수정은 즉시 게시

추적 분석은 AWS Context가 맡는 역할이 있어야 합니다. 신뢰 정책을 `aws:SourceArn`(이 Agent Context)으로 제한한 역할을 만들고 `UpdateAgentContext` 한 번으로 켰습니다. 신원 없는 호출에는 자동 추적이 남지 않으므로, Q2를 바로잡는 대화(뒤쪽만 본 오답, 사용자의 정정 "앞뒤로 365일 이내 … 같은 고객 조건은 없고", 양방향 SQL과 47건)를 `PutTrace`로 다섯 세션 올렸습니다(10:06:57~10:07:02, 5초 안에). 요청마다 `sessionId`, 형식 `BEDROCK_CONVERSE`, Converse 메시지 다섯 개를 담은 `traceDocuments`, 대상 Agent Context ARN, 접근 제어를 넣었고, 돌아온 것은 `sessionId`뿐이었습니다.

문서는 세션이 5개 이상 모이면 첫 추적이 도착하고 한 시간 뒤부터 분석이 시작될 수 있다고 적지만([피드백 동작](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html)), 끝나는 시간은 적지 않고 분석 상태를 보는 API도 없습니다. 11:45까지 97분 동안 추적 분석 변경 세트도 제안도 생기지 않았고, 시작되지 않은 것인지 돌았는데 결과가 없는 것인지 구분할 수 없었습니다.

같은 정정을 `CreateChangeSet`으로 직접 넣는 길도 시험했습니다. 양방향 정의를 담은 CONCEPT `reclaim within one year`(별칭 '1년 안에 다시 청구')와 `claim.report_date`로 가는 MAPS_TO 엣지를 넣자, 변경 세트가 `DIRECT_MODIFICATION`으로 검토 없이 바로 `PUBLISHED`됐습니다. 모두에게 허용(`ALLOW *`)으로 넣은 접근 제어는 `NO_ACL`로 저장됐습니다. 이 개념은 "1년 안에 다시 청구"로 검색하면 1위(점수 1.098)로 나옵니다. 그러나 다시 실행한 Q2의 에이전트는 다른 검색어를 써서 이 개념을 가져오지 않았고 여전히 36건이라고 답했습니다. 개념 노드는 에이전트가 찾으면 쓰는 힌트일 뿐입니다. 답이 그 정의에 달린 질문이라면 그 질문을 검증된 쿼리로 올리기를 권합니다. 다만 검증된 쿼리가 그대로 쓰인 사례는 Q1 하나만 확인했습니다.

### 비용: 약 16.6 agent unit, 0.66달러로 추정

AWS Context는 에이전트 작업(에이전트 검색, 그래프 검색과 탐색, 피드백 등)을 agent unit이라는 과금 단위로 세고, 1 unit에 0.04달러를 받습니다. 지원되는 AWS 정형 원천(Glue 등)의 그래프 생성과 저장은 무료이고 그 밖의 원천은 메모리 저장에 GB-월당 5달러입니다. 첫 30일에는 3,750 agent unit을 한 번 무료로 줍니다([요금](https://aws.amazon.com/data/context/pricing/)).

실습 중에는 사용량을 볼 방법이 없었습니다. 어떤 응답에도 agent unit, 토큰, 비용 필드가 없었습니다. CloudWatch에는 `AWS/Context` 지표도 `AWS/Usage`의 Context 항목도 없었으며, 2026-12-14의 Cost Explorer에는 AWS Context 항목이 0이었습니다. Cost Explorer는 최대 24시간 늦으므로 0이 무료라는 뜻은 아닙니다. 실제 청구액은 아직 확인하지 못했습니다.

그래서 과금 호출을 실습 기록에서 세고, 요금 페이지의 무료 체험 문구(3,750 unit으로 답 생성을 포함한 에이전트 검색 2,700회, 그래프 검색 2만 회, 탐색 12만 5천 회)와 예시 2의 피드백 행(4만 5천 회에 14,073.75 unit)에서 호출당 단위를 나눠 냈습니다.

| 호출 | 횟수 | 호출당 unit(추정) | unit |
|---|---|---|---|
| 에이전트 검색(SDK 1, MCP 1, 스트림 4) | 6 | 약 1.39 | 8.3 |
| 그래프 검색 | 33 | 약 0.19 | 6.2 |
| 그래프 탐색 | 17 | 약 0.03 | 0.5 |
| 피드백(PutTrace 세션) | 5 | 약 0.31 | 1.6 |
| 합계 | | | 약 16.6(약 0.66달러) |

이 값은 청구액이 아니라 추정입니다. 예시 2에서는 에이전트 검색 한 번이 약 0.83 unit이라, 응답 모드에 따라 단위가 달라집니다. 가져오기 작업 3개, 그라운딩 제안 6개, 지식 베이스 추출의 단가는 공개되지 않았고, 24번 실행한 `ExecuteSql`은 과금 작업으로 이름이 나오지 않습니다.

### 1부의 기준으로 본 AWS Context

검증된 지식부터 보면, 기본 정책에서 사람이 승인한 것은 그라운딩 연결(이 실습에서는 다섯 테이블)뿐입니다. Glue 구조는 카탈로그를 결정적으로 옮긴 것입니다. 검증된 쿼리의 SQL 원문(VALID_SQL)은 사람이 쓴 그대로 저장됐고 Q1에서 바뀌지 않고 실행됐습니다. 반면 가져오기가 파생한 METRIC 공식, 신뢰도 0.9의 JOINS_TO, 덮어쓴 열 설명과 개념 노드는 검토 없이 반영됐으므로 검증되지 않은 추출입니다. `CreateAgentContext`에 다른 큐레이션 정책을 지정해 가져오기도 검토로 돌릴 수 있다고 API 참조에 적혀 있지만([CreateAgentContext](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html)), 시험하지 않았습니다.

구축 단계에서 LLM이 결과를 바꿀 수 있는 지점은 원천마다 다릅니다. Glue 수집과 VALID_SQL에는 그런 지점이 없습니다. 가져오기에 모델이 쓰였다면(추정) 파생 노드의 구축 시점 경계는 작업의 맨 끝, 곧 검토 없이 게시되는 지점에 있습니다. 그라운딩에서는 이 경계가 사람 검토 앞에 있습니다. 지식 베이스 추출은 관찰하지 못했지만, 기본 정책이 검토로 돌리는 변경이 추적 분석과 그라운딩뿐이므로 정책을 바꾸지 않으면 추출 결과도 검토 없이 반영될 것으로 봅니다.

질문에 답할 때는 LLM이 답 문장을 쓰는 단계가 마지막입니다. 답 문장 앞에서 에이전트는 SQL을 쓰고 오류를 읽어 고치며 질문을 해석합니다(Q2의 1년 창). 결과는 50행까지만 읽습니다(Q4). 검증된 쿼리가 있으면 SQL은 그대로 실행되지만 그 쿼리를 쓸지는 에이전트가 고르고, SHACL은 실행되지 않는 안내문입니다. 결과 행과 SQL이 답과 함께 돌아오므로 숫자와 행을 코드로 대조하는 장치는 호출하는 쪽에서 붙일 수 있습니다. 완전성은 따로 재야 합니다. 이 실습에서는 세 테이블이 데이터베이스 노드와 끊겼고, 에이전트가 본 행은 116건 중 50건이었으며, 문서는 구절로만 쓰였습니다.

AWS Context는 카탈로그 구조와 용어집을 그래프 비용 없이 빨리 모았습니다. SQL과 문서 구절을 함께 읽는 질문(Q3, 넣은 문서 범위의 Q4)에는 범위를 밝히며 정확하게 답했습니다. 다만 지표를 엔진이 컴파일하거나 규칙을 결정적으로 검사하는 장치는 없습니다. 그래서 1부의 경로 A에 해당하는 질문은 호출하는 애플리케이션이 검증된 쿼리를 올리고, 답의 숫자를 결과 행과 대조해 맡아야 합니다.

## 8. 신원과 리전이 정하는 도입 순서

구성요소를 고를 때는 LLM이 결과를 바꾸는 지점 말고도 두 가지를 봐야 합니다. 질문한 사람의 신원이 엔진까지 가는지와, 데이터와 모델 호출이 어느 리전에 머무는지입니다. 보험 예제는 Q1을 지표 하나로 고정하는 데서 시작하고, 비용과 시간이 가장 많이 드는 문서 쪽을 마지막에 붙입니다.

### 운영 항목 비교: 검증 주체, 신원, 리전, 비용 단위

LLM이 결과를 바꾸는 지점은 네 계층의 구성요소를 처음 정리한 표에 있으므로, 여기서는 운영에서 묻는 항목만 두 표로 모았습니다. 모두 2026년 12월 15일 기준이고, '실습'은 이 글의 실행에서 확인했다는 뜻입니다.

| 구성요소 | 검증하는 것과 주체 | 최종 사용자 신원 |
|---|---|---|
| Neptune Database | 해당 없음(받은 질의를 실행) | IAM 데이터 접근 정책의 단위가 클러스터 |
| Neptune Analytics | 해당 없음 | IAM 단위가 그래프 |
| Bedrock KB GraphRAG | 없음 | KB 서비스 역할 하나 |
| Bedrock KB 정형 검색 | 없음. 사람이 쓴 curated query 최대 10개는 SQL 생성의 예시일 뿐 검증이 아님 | KB 서비스 역할 하나 |
| graphrag-toolkit | 없음 | 앱의 역할(테넌트 라벨은 접근 경계가 아닙니다) |
| unified-kg-rag | 없음 | 로컬 프로세스의 자격 증명 |
| COA | 담당자가 카탈로그와 제안을 승인, 규칙 저장소에서 게시한 SHACL을 결과 행에 적용 | 사용자의 Cognito ID 토큰을 질의 런타임까지 전달 |
| AWS Context | 기본 정책에서는 그라운딩과 추적 분석 제안만 사람이 검토 | trusted identity propagation 세션(실습 계정에서는 거부돼 신원 없이 호출) |

| 구성요소 | 리전(서울) | 비용 단위 |
|---|---|---|
| Neptune Database | 서울 있음 | 인스턴스 시간(db.r8g.large 약 200달러/월, us-east-1) |
| Neptune Analytics | 서울 있음 | m-NCU 시간(최소 16), Graph Sessions는 s-NCU 초 단위 |
| Bedrock KB GraphRAG | 7개 리전, 서울 없음 | Neptune Analytics 그래프와 모델 호출 |
| Bedrock KB 정형 검색 | 서울 있음, 교차 리전 추론 자동 적용 | SQL 생성 요청 건당 |
| graphrag-toolkit | 쓰는 서비스에 따름, 미시험 | 모델 토큰과 저장소 |
| unified-kg-rag | 쓰는 모델에 따름, 실습은 `global.` 추론 프로파일 | 실습: 문서 1,351개 3.31달러, 질문당 0.005~0.084달러 |
| COA | 직접 배포, 서울 미시험 | 배포한 리소스의 시간 요금(질문이 없어도 듦)과 모델 토큰 |
| AWS Context | 3개 리전, 서울 없음 | agent unit당 0.04달러, Glue 그래프는 무료 |

근거는 다음과 같습니다. Neptune의 IAM 단위는 [Neptune 데이터 접근 리소스](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html)와 [Neptune Analytics 권한 참조](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html), 요금 단위는 [Neptune 요금](https://aws.amazon.com/neptune/pricing/), Bedrock 두 기능은 [GraphRAG 문서](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html)와 [정형 데이터 전제 조건](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html)에서 확인했습니다. Neptune 두 엔진의 서울 제공은 AWS의 리전별 API 목록(`CreateDBCluster`, `CreateGraph`)에서 2026-12-15에 확인했습니다. db.r8g.large 금액은 [COA 배포 문서](https://github.com/aws/context-ontology-accelerator/blob/9318d98/external-docs/content/deploying.md#L791)의 us-east-1 온디맨드 값입니다. AWS Context는 [리전](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html)과 [요금](https://aws.amazon.com/data/context/pricing/) 페이지를 봤습니다.

### 질문한 사람의 신원이 엔진까지 가는 구성

[1부](https://bits-bytes-nn.github.io/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서는 권한을 시맨틱 레이어와 온톨로지 밖, 곧 질의를 실행하는 엔진에서 질문한 사람의 신원으로 강제해야 한다고 했습니다. 아래 그림은 결제 테이블 권한이 없는 영업 사용자를 예로 들어(실행 결과가 아닌 예시) 이번에 본 구성요소를 그 기준에 놓은 것입니다. 왼쪽처럼 공유 서비스 역할로 읽으면 엔진은 누가 물었는지 모르고, 오른쪽처럼 사용자 신원이 끝까지 가야 사용자별로 다른 결과가 나옵니다.

<a href="/assets/images/identity-path.png" class="glightbox" data-gallery="aws-semantic-internals" data-glightbox="title: 질문한 사람의 신원이 어디까지 가는지가 결과를 정합니다. 시맨틱 레이어의 검사는 그 레이어를 거치는 질의만 막고, 엔진의 권한 검사는 원시 SQL도 막습니다(예시이며 실행 결과가 아닙니다)">
  <img src="/assets/images/identity-path.png" alt="결제 테이블 권한이 없는 영업 사용자가 지급 보험금을 묻는 같은 질문을 두 경로로 비교한 도식. 왼쪽 공유 서비스 역할에서는 엔진이 누가 물었는지 모른 채 결제 행을 돌려주며, Bedrock KB 정형 검색과 최종 사용자 신원 없이 실행한 AWS Context가 여기에 해당한다. 오른쪽 사용자 신원 전달에서는 판정이 COA의 SQL 방화벽과 Cedar 같은 시맨틱 레이어에서 내려지거나 Lake Formation이나 웨어하우스 같은 엔진에서 내려지고, 엔진에서 판정하면 레이어를 우회한 SQL도 막힌다." />
</a>

실습한 두 구현은 오른쪽 구성을 서로 다른 방식으로, 일부만 충족합니다.

- COA는 사용자가 받은 Cognito ID 토큰으로 MCP를 부르고, MCP 서버는 AgentCore 인증기와 별도로 JWT를 다시 검증한 뒤 사용자의 토큰을 그대로 질의 런타임에 넘깁니다. 에이전트가 자기 신원으로 행동하는 경로는 없습니다([claims.py:1-8](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8), [context_manager.py:107-120](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120)). 판정은 COA의 SQL 방화벽과 Cedar(AWS가 공개한 정책 언어) 정책에서 내려지고, Athena가 사용자 신원으로 행을 거르는지는 확인하지 않았습니다.
- AWS Context는 서명한 신원으로 호출을 실행하고, 도구 인자로 다른 사용자를 넘길 수 없습니다. 사용자별 결과가 필요하면 IAM Identity Center 세션처럼 사용자의 trusted identity가 담긴 세션으로 서명해야 합니다([MCP 인증과 신원](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html)). 실습 계정의 Identity Center는 이전 방식(legacy) trusted identity propagation이라 Lake Formation 원천 읽기가 거부됐고, 이 경로는 시험하지 못했습니다.

이번에 본 구성요소 가운데 신원이 엔진까지 가지 않는 것이 여럿입니다. AWS Context에서 신원 없는 호출자는 연결의 데이터 접근 역할로 읽으므로, 문서도 "A data access role returns the same data to every such caller, so scope it"이라고 적습니다. 같은 데이터에 닿는 연결이 둘 이상이면 먼저 만든 매핑의 설정 하나가 그 읽기 전체의 신원을 정합니다([AWS Context의 접근 제어](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html)). Bedrock KB 정형 검색은 서비스 역할 하나로 SQL을 만들고 실행합니다. Neptune의 IAM은 클러스터나 그래프 단위까지만 나누므로, IAM만으로 사용자별 범위를 주려면 클러스터나 그래프를 따로 둬야 합니다. graphrag-toolkit의 테넌트 라벨은 한 저장소 안의 이름 구분일 뿐 접근 제어가 아닙니다([tenant_id.py:74-88](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88)).

### 쓰기 차단은 IAM으로

에이전트에게 주는 도구 목록에 쓰기 도구가 섞여 있으면 질문 하나가 모든 에이전트가 읽는 지식을 바꿀 수 있습니다. 세 구현이 쓰기를 막는 방식은 다릅니다.

- AWS Context의 MCP 서버 하나에 도구 18개가 있고, 그중 `CreateChangeSet`, `UpdateChangeSet`, `AcceptCurationProposal`, `RejectCurationProposal`, `PutTrace`는 그래프나 검토 상태를 바꿉니다. `tools/list`의 첫 페이지 네 개 가운데 둘(`AcceptCurationProposal`, `CreateChangeSet`)이 쓰기 도구여서, 기본 목록만 읽는 클라이언트도 쓰기 도구를 먼저 받습니다. 실습에서 `CreateChangeSet`으로 넣은 개념은 기본 정책 아래에서 검토 없이 바로 게시됐습니다. 그러므로 막는 곳은 클라이언트의 도구 목록이 아니라 IAM이어야 합니다. 서버는 도구마다 그 도구의 IAM 작업을 따로 검사하므로, 에이전트 역할에는 문서의 예시처럼 검색 작업 다섯 개(`SearchAgentContext`, `TraverseAgentContext`, `AgenticRetrieve`, `AgenticRetrieveStream`, `ExecuteSql`)만 주고 쓰기는 큐레이터 역할에 둡니다. `ExecuteSql`은 SELECT나 WITH 문 하나만 받고 쓰기 키워드를 거부합니다([ExecuteSql](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html)).
- COA는 지표 쓰기 도구 5개를 환경 변수로 켤 때만 등록하고 기본은 꺼 둡니다([server.py:2040-2073](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073)). SQL 방화벽은 SELECT만 허용하지만, 테이블 허용 목록과 열 거부 목록은 그것이 지정된 제한 권한에만 적용됩니다([sql_firewall.py:1027-1079](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1027-L1079)). 실습에서 관리자가 `information_schema`를 묻는 질의가 방화벽을 통과한 데는 두 원인이 있었습니다. 관리자의 권한에 테이블 제한이 없었고, 시스템 스키마를 막는 패턴에 Athena(Trino)용이 없었습니다([sql_firewall.py:304-309](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L304-L309)). 그 질의는 Athena로 실행하는 단계에서 실패했습니다.
- BYOKG-RAG는 생성한 openCypher에서 `CREATE`, `MERGE`, `DELETE`, `CALL` 같은 키워드를 주석 변형까지 정규화해 막습니다([graph_retrievers.py:376-408](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408)). [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L99-L101)는 이 검사를 "defence in depth"로 보라고 하고, Neptune 질의 API에는 읽기 전용 플래그가 없으므로 `ReadDataViaQuery`와 `GetGraphSummary`(Neptune Analytics는 `GetGraph`)만 주고 `WriteDataViaQuery`·`DeleteDataViaQuery`는 빼라고 안내합니다.

### 데이터 위치: 원천은 그대로, 사본과 모델 호출은 따로 확인

원천 데이터가 움직이는지는 구성요소마다 다릅니다. 문서에 따르면 AWS Context는 원천 데이터를 Agent Context로 옮기지 않고 메타데이터와 추출 그래프만 저장하며, 질의할 때 요청한 신원의 권한으로 원천을 읽습니다([데이터 보호](https://docs.aws.amazon.com/context/latest/userguide/data-protection.html)). 다만 실습의 응답에는 문서 전문과 SQL 결과 행이 그대로 실려 왔으므로, 호출한 에이전트의 로그와 대화 기록에는 원천 데이터가 남습니다. 추적은 최대 14일 보관됩니다. COA는 테이블을 원천에 두고 Ontop과 Athena로 읽지만, 문서는 청크와 사실로 Neptune 렉시컬 그래프와 OpenSearch Serverless 벡터에 복사합니다. 문서 그래프 구성요소는 모두 문서를 청크, 엔티티, 임베딩으로 복사합니다.

모델 호출의 위치도 따로 봐야 합니다. 앞에서 본 Bedrock KB 정형 검색의 교차 리전 추론처럼, 서울에서 제공되는 서비스라도 추론은 국외 리전에서 처리될 수 있습니다. 실습 기록의 모델 ID도 COA 라우터는 `us.` 프로파일, unified-kg-rag는 `global.` 프로파일이었습니다. 직접 배포하는 구성요소는 설정 파일의 모델 ID 접두사부터 확인해야 합니다.

### COA와 AWS Context: 무엇을 먼저, 언제 고르나

같은 판단을 COA와 AWS Context가 서로 다른 단계에서 내립니다.

| 판단 | COA | AWS Context |
|---|---|---|
| 테이블과 개념의 연결 | 담당자가 승인한 카탈로그로 코드가 R2RML 매핑을 만듭니다 | 그라운딩 제안을 사람이 하나씩 승인합니다 |
| 조인 | LLM이 추론한 외래 키 8개(모두 정답)를 담당자가 승인해 매핑에 넣습니다 | 검증된 쿼리에서 파생한 조인 하나만 검토 없이 그래프에 들어갔습니다 |
| 지표 | 이름이나 동의어가 맞으면 저장한 SQL을 LLM 없이 실행합니다(문서 수집 전에만 확인) | 검증된 쿼리를 쓸지 에이전트가 고르고, 고르면 그 SQL을 그대로 실행합니다 |
| 규칙 | 게시한 SHACL을 결과 행에 적용합니다(기본 설정은 위반 표시만) | SHACL을 실행하지 않는 안내문으로 저장합니다 |

실습 결과와 문서로 보면 고르는 기준은 다음과 같습니다. 글쓴이의 판단입니다.

- AWS Context부터 시작할 때: 데이터를 버지니아 북부, 오리건, 아일랜드 중 한 곳에 둘 수 있고, Glue 카탈로그와 용어집이 이미 정리돼 있으며, 인프라를 맡을 사람이 없을 때입니다. 카탈로그 구조는 자동 검색을 켜고 십여 분 만에 들어왔고 요금은 쓴 만큼입니다. 숫자 질문은 질문마다 검증된 쿼리를 올리고 호출하는 쪽에서 결과 행 대조를 붙여야 하며, 온톨로지와 피드백 학습은 아직 미리 보기입니다.
- COA부터 시작할 때: 지표를 LLM 없이 엔진이 실행해야 하거나(실습에서 확인한 것은 문서 수집 전뿐입니다), 규칙을 런타임에 결과 행마다 검사해야 하거나(기본 설정은 위반을 표시만 합니다), 질문한 사람의 신원으로 판정해야 할 때입니다. 다만 이 판정은 COA 안의 SQL 방화벽과 Cedar에서 내려지고, 엔진 쪽의 신원 적용은 확인하지 않았습니다. 운영 쪽으로는 CDK 스택을 직접 배포하고 올려야 하며 질문이 없어도 유휴 비용이 듭니다. 문서 기준 CDK 스택 17개와 커넥터 스택 하나를 약 40분에 배포합니다(이 실습은 약 47분).
- 서울 안에서 끝내야 하면 AWS Context는 후보가 아닙니다.

AWS Context에는 "There is no export or import action for ontologies, curation policies, or connection mappings"라는 제약도 있습니다([승격과 내보내기](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html)). COA 버전의 `ontology.ttl`은 Turtle이라 AWS Context에 올릴 수는 있을 것으로 보지만, R2RML 매핑과 지표는 받을 곳이 없고 셰이프는 실행되지 않는 안내문으로만 남으며, 테이블 연결은 AWS Context가 다시 제안합니다(추정, 시험하지 않음).

### 보험 예제의 도입 순서

먼저 할 일은 제품 선택이 아니라, Q1 같은 숫자 질문 하나를 엔진이 실행하는 고정 질의로 만들고 답 속 숫자를 결과 행과 대조하는 코드를 붙이는 것입니다.

1. Q1부터 지표 하나로 고정합니다. COA라면 거버넌스 지표에 질문 표현을 동의어로 충분히 넣어야 합니다. 라우터 LLM은 경로만 고르고 지표는 코드가 이름이나 동의어로 맞추므로, 동의어 없이 바꿔 물은 Q1은 NL→SQL로 넘어가 `loss_date`를 골라 7개 지역이 모두 틀렸습니다. LLM 없는 빠른 경로는 관련 문서가 없을 때만 타고 실습의 Q1은 모두 문서 수집 전에 물었으므로, 문서를 붙인 뒤에는 Q1을 다시 확인해야 합니다. AWS Context라면 질문마다 검증된 쿼리를 올리되, 작업이 파일 내용을 보관하지 않으므로 원본은 Git에 두고, 자동 반영된 공식·조인·열 설명은 가져온 뒤 직접 확인합니다.
2. Q2는 테이블 경로를 먼저 엽니다. COA에서 SQL 경로로 간 실행은 자기 조인으로 매번 47건을 모두 찾았습니다. '1년 안에 다시'처럼 해석이 갈리는 조건은 개념 노드보다 고정된 질의로 둡니다. AWS Context에서 정의를 개념으로 넣어도 에이전트가 그 개념을 찾지 못한 실행이 있었습니다. 메모에만 있는 9건에는 COA도 AWS Context도 단독으로는 부족했습니다. COA의 렉시컬 그래프에서는 어떤 검색 경로도 9건을 꺼내지 못했고, AWS Context는 100분 동안 추출이 없었습니다. 어느 쪽을 고르든 1부의 절차대로 메모마다 연결을 뽑아(코드가 적힌 이름은 규칙, 나머지만 LLM) 출처와 함께 연결 테이블에 넣고 검토합니다.
3. Q3에서 보험기간처럼 데이터로 정해지는 조건은 SQL이나 결과 행에 적용하는 SHACL로 판정합니다. COA에서는 규칙 저장소에서 게시해야 런타임에 적용됐습니다. 경주나 고의처럼 문서를 읽어야 하는 사유는 검색한 근거와 함께 사람이 판단합니다. AWS Context는 메모를 읽고 맞게 답했지만, 규칙을 실행하지 않으므로 판정의 근거는 답에 인용된 문서뿐입니다.
4. Q4는 문서를 마지막에 붙입니다. SQL로 116건을 거르고, 승인된 수법 목록으로 LLM이 메모마다 라벨을 달고, 사람이 감사한 뒤 SQL로 셉니다. 116건 전체의 수법별 건수를 낸 구현은 없었습니다(건수는 unified-kg-rag에만 물었습니다).

### 서울 리전에서 고를 수 있는 조합

2026년 12월 15일 기준으로 서울에서 쓸 수 있는 것은 Neptune Database와 Neptune Analytics, Glue Data Catalog 비즈니스 컨텍스트([리전](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html)), Bedrock KB 정형 검색(추론이 국외 리전에서 처리될 수 있음)입니다. Quick은 서울에서 돌지만 에이전트 기능은 꺼져 있습니다([Quick 리전](https://docs.aws.amazon.com/quick/latest/userguide/regions.html)). Bedrock KB GraphRAG, AWS Context, AWS Context를 쓰는 Quick 연동은 서울에 없습니다. 서울의 문서로 Bedrock KB GraphRAG를 쓰려면 지식 베이스와 그래프를 도쿄 같은 다른 리전에 만들어야 하고, 추출된 그래프도 그 리전에 저장됩니다. 그래서 서울 안에서 끝내려면 Glue 용어집으로 용어를 관리하고, 지표 계층과 문서 그래프는 서울에 있는 서비스로 직접 구성하는 길이 남습니다. COA와 graphrag-toolkit은 쓰는 서비스와 모델이 서울에 있어야 하고, 이 글은 서울 배포를 시험하지 않았습니다.

### 2027년 상반기에 다시 확인할 것

- AWS Context: 아시아 태평양 리전, 온톨로지와 피드백 학습의 GA, 같은 112개 문서로 다시 시험한 지식 베이스 추출의 소요 시간, 추적 분석의 결과와 상태 API, agent unit 사용량 표시와 예산 기능, 내보내기, 문서와 동작이 다른 세 곳(내장 온톨로지 ID, `tableArnList`, PostgreSQL 호환이라는 엔진 설명)
- 이 실습의 실제 청구액: Cost Explorer에서 2026-12-14의 AWS Context 항목을 확인해 16.6 unit 추정과 비교
- COA: 문서를 수집한 뒤에도 Q1이 LLM 없는 경로로 답하는지, v0.4.0 이후 릴리스에서 제안의 SHACL이 런타임까지 가는지, 제한 없는 권한에도 방화벽의 테이블 검사가 적용되는지, 런타임 SHACL의 차단 모드
- Bedrock: KB GraphRAG의 서울 제공과 구축 설정, 정형 검색의 서울 교차 리전 추론 범위

### 결론: 숫자 질문부터 고정 질의로

숫자가 맞았는지는 제품이 아니라 엔진이 계산했는지에 달려 있었습니다. 다만 엔진이 맞게 계산한 결과도 LLM이 답 문장으로 옮기는 단계에서 틀린 적이 있습니다. 그래서 어느 쪽을 고르든 숫자 질문부터 고정 질의로 만들고 답을 결과 행과 대조하기를 권합니다. COA와 AWS Context의 차이는 그 질의를 누가 검토하고 누구의 신원으로 실행하느냐에 있습니다. 문서 그래프는 메모에만 있는 연결을 따로 뽑아 검토할 준비가 됐을 때 붙여도 늦지 않습니다.

## 참고문헌

### 1. 네 계층과 두 경계로 본 AWS 구성요소

- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier1/metric_resolver.py (commit 9318d98, line 362)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362) — GitHub
- [GitHub, aws/context-ontology-accelerator](https://github.com/aws/context-ontology-accelerator) — GitHub
- [GitHub, awslabs/unified-kg-rag-on-aws](https://github.com/awslabs/unified-kg-rag-on-aws) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/route.py (commit 9318d98, lines 443–460)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L443-L460) — GitHub
- [Shared business knowledge for agents at scale - AWS Context pricing](https://aws.amazon.com/data/context/pricing/) — AWS
- [GitHub, awslabs/graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit) — GitHub
- [Amazon Neptune Analytics - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-it-works-related-neptune.html) — AWS 문서
- [Define metrics once and keep them correct with the dbt Semantic Layer on Amazon Redshift | AWS Big Data Blog](https://aws.amazon.com/blogs/big-data/define-metrics-once-and-keep-them-correct-with-the-dbt-semantic-layer-on-amazon-redshift/) — AWS 블로그
- [Build a semantic layer for agentic AI on AWS with Strategy Mosaic and Amazon Bedrock AgentCore | Artificial Intelligence](https://aws.amazon.com/blogs/machine-learning/build-a-semantic-layer-for-agentic-ai-on-aws-with-strategy-mosaic-and-amazon-bedrock-agentcore/) — AWS 블로그
- [AWS Context is now generally available](https://aws.amazon.com/about-aws/whats-new/2026/12/aws-context-is-now-generally-available) — AWS

### 2. Neptune: 저장소의 제약이 정하는 것

- [Managed Graph Database – Amazon Neptune FAQs – AWS](https://aws.amazon.com/neptune/faqs/) — AWS
- [Querying Neptune Analytics - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/query.html) — AWS 문서
- [Using RDF data - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/using-rdf-data.html) — AWS 문서
- [Vector indexing in Neptune Analytics - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [IAM resource types for accessing data in Amazon Neptune - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-resources.html) — AWS 문서
- [Actions, resources, and condition keys for Amazon Neptune Analytics - Service Authorization Reference](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonneptuneanalytics.html) — AWS 문서
- [Amazon Neptune now supports tag-based access control for IAM](https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-neptune-tbac) — AWS
- [Amazon Neptune Pricing](https://aws.amazon.com/neptune/pricing/) — AWS
- [aws/context-ontology-accelerator infra/lib/stacks/foundation/storage-stack.ts (commit 9318d98, lines 104–126)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/foundation/storage-stack.ts#L104-L126) — GitHub
- [aws/context-ontology-accelerator external-docs/content/architecture.md (commit 9318d98, line 112)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/architecture.md#L112) — GitHub
- [Engine releases for Amazon Neptune - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html) — AWS 문서
- [Creating custom IAM policy statements to access data in Amazon Neptune - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/iam-data-access-policies.html) — AWS 문서
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/studio/query_safety.py (commit 9318d98, lines 4–16)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/studio/query_safety.py#L4-L16) — GitHub
- [How Neptune Graph Sessions work - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서
- [Choosing a graph type: provisioned graphs and Neptune Graph Sessions - Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/gettingStarted-graph-types.html) — AWS 문서
- [Storage - Amazon Neptune](https://docs.aws.amazon.com/neptune/latest/userguide/storage.html) — AWS 문서
- [Amazon Neptune now supports online index rebuild to reclaim storage](https://aws.amazon.com/about-aws/whats-new/2026/10/neptune-online-index-rebuild) — AWS
- [Use semantic reasoning to infer new facts from your RDF graph by integrating RDFox with Amazon Neptune | AWS Database Blog](https://aws.amazon.com/blogs/database/use-semantic-reasoning-to-infer-new-facts-from-your-rdf-graph-by-integrating-rdfox-with-amazon-neptune/) — AWS 블로그

### 3. 관리형 경로: Bedrock Knowledge Bases의 GraphRAG와 정형 검색

- [Build a knowledge base with Amazon Neptune Analytics graphs - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서
- [Create an Amazon Bedrock knowledge base with Amazon Neptune Analytics graphs - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html) — AWS 문서
- [Announcing general availability of Amazon Bedrock Knowledge Bases GraphRAG with Amazon Neptune Analytics | Artificial Intelligence](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/) — AWS 블로그
- [Create a knowledge base by connecting to a structured data store - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-structured-create.html) — AWS 문서
- [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-sync.html) — AWS 문서
- [QueryGenerationContext - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_QueryGenerationContext.html) — AWS 문서
- [CuratedQuery - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent_CuratedQuery.html) — AWS 문서
- [Set up your query engine and permissions for creating a knowledge base with structured data store - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-prereq-structured.html) — AWS 문서
- [Document-level access controls - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-sharepoint-acl.html) — AWS 문서
- [Document-level access controls - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-managed-ds-onedrive-acl.html) — AWS 문서
- [AWS Context integration with managed knowledge bases - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/integrate-managed-kb-context.html) — AWS 문서
- [Supported models and Regions for Amazon Bedrock knowledge bases - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html) — AWS 문서
- [Cross-region inference for knowledge bases with structured data store - Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-structured-cris.html) — AWS 문서

### 4. graphrag-toolkit: 문장 단위 사실로 짓는 lexical graph와 BYOKG-RAG

- [awslabs/graphrag-toolkit docs-site/src/content/docs/lexical-graph/graph-model.mdx (commit 6e71a3e, line 39)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39) — GitHub
- [Hierarchical Lexical Graph for Enhanced Multi-Hop Retrieval](https://arxiv.org/abs/2506.08074) — Amazon, 2025
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py (commit 6e71a3e, lines 380–528)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528) — GitHub
- [awslabs/graphrag-toolkit docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx (commit 6e71a3e, line 54)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/config.py (commit 6e71a3e, lines 36–41)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/extract/batch_extractor_base.py (commit 6e71a3e, lines 439–442)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/extract/batch_extractor_base.py#L439-L442) — GitHub
- [aws/context-ontology-accelerator infra/lib/stacks/services/sources-stack.ts (commit 9318d98, line 2406)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2406) — GitHub
- [aws/context-ontology-accelerator infra/lib/stacks/services/sources-stack.ts (commit 9318d98, line 2312)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/sources-stack.ts#L2312) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py (commit 6e71a3e, lines 221–242)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py (commit 6e71a3e, lines 24–37)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py (commit 6e71a3e, lines 25–60)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py (commit 6e71a3e, lines 110–113)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py (commit 6e71a3e, lines 8–20)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_query_engine.py (commit 6e71a3e, lines 68–146)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_query_engine.py#L68-L146) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py (commit 6e71a3e, line 49)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py (commit 6e71a3e, lines 26–39)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39) — GitHub
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_query_engine.py (commit 6e71a3e, lines 149–200)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_query_engine.py#L149-L200) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py (commit a241fb7, lines 180–347)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py (commit a241fb7, lines 209–222)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L209-L222) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py (commit a241fb7, lines 38–63)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L38-L63) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py (commit a241fb7, lines 153–156)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L153-L156) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py (commit a241fb7, lines 89–92)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L89-L92) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py (commit a241fb7, line 124)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L124) — GitHub
- [[2507.04127] BYOKG-RAG: Multi-Strategy Graph Retrieval for Knowledge Graph Question Answering](https://arxiv.org/abs/2507.04127) — arxiv.org
- [awslabs/graphrag-toolkit byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py (commit a241fb7, lines 376–408)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/README.md (commit a241fb7, lines 95–101)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101) — GitHub

### 5. unified-kg-rag로 보험 메모에 네 방법을 돌려 보기

- [Unified Knowledge Graph RAG on AWS: GraphRAG and LightRAG on one stack | AWS Open Source Blog](https://aws.amazon.com/blogs/opensource/unified-knowledge-graph-rag-on-aws-graphrag-and-lightrag-on-one-stack/) — AWS 블로그
- [awslabs/unified-kg-rag-on-aws docs/design/retrieval-graphrag-lightrag.md (commit 7aa82d9, lines 95–101)](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/docs/design/retrieval-graphrag-lightrag.md#L95-L101) — GitHub
- [awslabs/unified-kg-rag-on-aws docs/design/retrieval-graphrag-lightrag.md (commit 7aa82d9, line 533)](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/docs/design/retrieval-graphrag-lightrag.md#L533) — GitHub
- [awslabs/unified-kg-rag-on-aws unified_kg_rag/domain/ingestion/names.py (commit 7aa82d9, lines 45–62)](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/unified_kg_rag/domain/ingestion/names.py#L45-L62) — GitHub
- [awslabs/unified-kg-rag-on-aws README.md (commit 7aa82d9, line 117)](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/README.md#L117) — GitHub
- [awslabs/unified-kg-rag-on-aws docs/design/incremental.md (commit 7aa82d9, lines 580–596)](https://github.com/awslabs/unified-kg-rag-on-aws/blob/7aa82d9f356345fbc3c07334c00e2e42be3f0079/docs/design/incremental.md#L580-L596) — GitHub

### 6. COA: 매핑은 코드가, 선택은 LLM이

- [aws/context-ontology-accelerator external-docs/content/deploying.md (commit 9318d98, line 516)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/deploying.md#L516) — GitHub
- [aws/context-ontology-accelerator external-docs/content/getting-started.md (commit 9318d98, lines 195–197)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/getting-started.md#L195-L197) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/connectors/athena_sampler.py (commit 9318d98, lines 244–252)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/connectors/athena_sampler.py#L244-L252) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py (commit 9318d98, line 32)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L32) — GitHub
- [aws/context-ontology-accelerator packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py (commit 9318d98, lines 239–246)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/sources/src/coa_sources/database/enrichment/relationship_inferrer.py#L239-L246) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py (commit 9318d98, lines 1131–1153)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/base.py#L1131-L1153) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py (commit 9318d98, lines 478–790)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L478-L790) — GitHub
- [aws/context-ontology-accelerator external-docs/content/ontologies.md (commit 9318d98, lines 47–48)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L47-L48) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/validation/shapes/config.py (commit 9318d98, line 149)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/shapes/config.py#L149) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py (commit 9318d98, lines 100–106)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L100-L106) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py (commit 9318d98, lines 484–485)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L484-L485) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py (commit 9318d98, lines 427–438)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/services/grounding.py#L427-L438) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py (commit 9318d98, lines 527–534)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/inducer/strategies/table_to_ontology.py#L527-L534) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py (commit 9318d98, line 167)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier1.py#L167) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py (commit 9318d98, lines 49–59)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/validation/validators/tier3.py#L49-L59) — GitHub
- [aws/context-ontology-accelerator infra/lib/stacks/services/api-stack.ts (commit 9318d98, lines 823–829)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/api-stack.ts#L823-L829) — GitHub
- [aws/context-ontology-accelerator external-docs/content/ontologies.md (commit 9318d98, lines 1769–1772)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/external-docs/content/ontologies.md#L1769-L1772) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/versions/deploy.py (commit 9318d98, line 657)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/deploy.py#L657) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/versions/storage.py (commit 9318d98, line 24)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/versions/storage.py#L24) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/route.py (commit 9318d98, lines 4–35)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/route.py#L4-L35) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/decide.py (commit 9318d98, lines 228–240)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/decide.py#L228-L240) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1346–1356)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1346-L1356) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/probe.py (commit 9318d98, lines 10–15)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/probe.py#L10-L15) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1701–1705)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1701-L1705) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1765–1790)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1765-L1790) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/orchestrator.py (commit 9318d98, lines 1925–1964)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/orchestrator.py#L1925-L1964) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/engine.py (commit 9318d98, lines 16–18)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L16-L18) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/hybrid/engine.py (commit 9318d98, lines 130–133)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/hybrid/engine.py#L130-L133) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/router/classifier.py (commit 9318d98, lines 533–535)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/router/classifier.py#L533-L535) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier1/metric_resolver.py (commit 9318d98, lines 362–370)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier1/metric_resolver.py#L362-L370) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/strategy.py (commit 9318d98, line 48)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L48) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/strategy.py (commit 9318d98, lines 488–489)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/strategy.py#L488-L489) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/clients/athena.py (commit 9318d98, lines 705–718)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/clients/athena.py#L705-L718) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/ontop/vkg_translator.py (commit 9318d98, line 291)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/vkg_translator.py#L291) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/ontop/vkg_translator.py (commit 9318d98, line 497)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/vkg_translator.py#L497) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/response_assembler.py (commit 9318d98, lines 552–555)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/response_assembler.py#L552-L555) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/synthesizer.py (commit 9318d98, line 1418)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1418) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/composition.py (commit 9318d98, lines 25–26)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/composition.py#L25-L26) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier3/synthesizer.py (commit 9318d98, lines 1405–1413)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier3/synthesizer.py#L1405-L1413) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/config.py (commit 9318d98, lines 121–122)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/config.py#L121-L122) — GitHub
- [aws/context-ontology-accelerator infra/lib/stacks/services/serve-stack.ts (commit 9318d98, lines 861–864)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/infra/lib/stacks/services/serve-stack.ts#L861-L864) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/rules_store.py (commit 9318d98, lines 1490–1498)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/rules_store.py#L1490-L1498) — GitHub
- [aws/context-ontology-accelerator packages/ontology-engine/src/coa_ontology/proposals.py (commit 9318d98, lines 3087–3089)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/ontology-engine/src/coa_ontology/proposals.py#L3087-L3089) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py (commit 9318d98, lines 119–150)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/ontop/tbox_context.py#L119-L150) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/main.py (commit 9318d98, lines 895–919)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/main.py#L895-L919) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 1052–1079)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1052-L1079) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 1077–1079)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1077-L1079) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 304–309)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L304-L309) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 1027–1048)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1027-L1048) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/server.py (commit 9318d98, lines 2040–2073)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/auth/claims.py (commit 9318d98, lines 1–8)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/clients/context_manager.py (commit 9318d98, lines 107–120)](https://github.com/aws/context-ontology-accelerator/blob/9318d98a744f125ad339e912a6de4ccf9a632987/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120) — GitHub

### 7. AWS Context: 관리형 컨텍스트 그래프

- [AWS Glue tables and S3 tables - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/glue-data-catalog-source.html) — AWS 문서
- [Built-in ontologies - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-built-in.html) — AWS 문서
- [Query tables with ExecuteSql - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/query-tables-with-executesql.html) — AWS 문서
- [SqlQuery - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_SqlQuery.html) — AWS 문서
- [Business context from AWS Glue Data Catalog - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/gdc-sources.html) — AWS 문서
- [Context customization - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/context-customization.html) — AWS 문서
- [How AWS Context answers questions over structured data - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-aws-context-answers-questions-over-structured-data.html) — AWS 문서
- [The ontology lifecycle: Draft, Published, and deleted - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-lifecycle.html) — AWS 문서
- [Entry points at a glance - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-entry-points.html) — AWS 문서
- [How business rules are used - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-business-rules-preserved.html) — AWS 문서
- [How structured data grounding works - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/ontology-grounding-how-it-works.html) — AWS 문서
- [Customize retrieval instructions - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/retrieval-instructions.html) — AWS 문서
- [Unstructured sources - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/unstructured-sources.html) — AWS 문서
- [Cost and latency considerations for extraction - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/extraction-cost-latency.html) — AWS 문서
- [The AWS Context MCP server - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/mcp-server.html) — AWS 문서
- [How trace analysis works - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/feedback-how-it-works.html) — AWS 문서
- [CreateAgentContext - AWS Context](https://docs.aws.amazon.com/context/latest/APIReference/API_CreateAgentContext.html) — AWS 문서

### 8. 신원과 리전이 정하는 도입 순서

- [aws/context-ontology-accelerator external-docs/content/deploying.md (commit 9318d98, line 791)](https://github.com/aws/context-ontology-accelerator/blob/9318d98/external-docs/content/deploying.md#L791) — GitHub
- [Supported Regions - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/what-is-supported-regions.html) — AWS 문서
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/auth/claims.py (commit 9318d98, lines 1–8)](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/mcp-server/src/coa_mcp/auth/claims.py#L1-L8) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/clients/context_manager.py (commit 9318d98, lines 107–120)](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/mcp-server/src/coa_mcp/clients/context_manager.py#L107-L120) — GitHub
- [Authentication and identity for MCP - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/authentication-and-identity-for-mcp.html) — AWS 문서
- [How access controls apply when AWS Context queries data - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/how-access-controls-apply-when-aws-context-queries-data.html) — AWS 문서
- [awslabs/graphrag-toolkit lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py (commit 6e71a3e, lines 74–88)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88) — GitHub
- [aws/context-ontology-accelerator packages/mcp-server/src/coa_mcp/server.py (commit 9318d98, lines 2040–2073)](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/mcp-server/src/coa_mcp/server.py#L2040-L2073) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 1027–1079)](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L1027-L1079) — GitHub
- [aws/context-ontology-accelerator packages/context-manager/src/coa_serve/tier2/sql_firewall.py (commit 9318d98, lines 304–309)](https://github.com/aws/context-ontology-accelerator/blob/9318d98/packages/context-manager/src/coa_serve/tier2/sql_firewall.py#L304-L309) — GitHub
- [awslabs/graphrag-toolkit byokg-rag/README.md (commit a241fb7, lines 99–101)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L99-L101) — GitHub
- [Data protection in AWS Context - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/data-protection.html) — AWS 문서
- [Reuse ontologies, policies, and mappings across environments - AWS Context](https://docs.aws.amazon.com/context/latest/userguide/promote-export-import.html) — AWS 문서
- [Supported AWS Regions for discovery and business context - AWS Glue](https://docs.aws.amazon.com/glue/latest/dg/catalog-supported-regions.html) — AWS 문서
- [Regions and IP ranges for AWS Quick - AWS Quick](https://docs.aws.amazon.com/quick/latest/userguide/regions.html) — AWS 문서
