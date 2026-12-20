---
layout: post
title: "AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)"
seo_title: "AI-Ready Data의 네 가지 축: 지식 그래프·GraphRAG와 AWS 구현 (파트 3)"
description: >-
  RDB와 그래프 DB, LPG·RDF·Cypher·SPARQL·Gremlin 기초부터 Microsoft GraphRAG·LightRAG·HippoRAG 2·Zep·RAPTOR 원리,
  통제 벤치마크, AWS Bedrock KB GraphRAG와 graphrag-toolkit 구현까지 정리합니다.
date: 2026-12-20 12:00:00
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Knowledge-Graph", "GraphRAG", "Retrieval-Augmented-Generation", "Graph-Database", "Amazon-Neptune", "Amazon-Bedrock"]
cover: /assets/images/insights.jpg
use_math: true
redirect_from:
  - /tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 2025년 4월 작성했던 [All about Graph RAG](https://bits-bytes-nn.hashnode.dev/all-about-graph-rag) 초고를 2026년 12월 기준 최신 연구와 실무 검증 내용으로 전면 재구성했습니다. 정형 데이터 중심의 AI-Ready Data 설계와 AWS 카탈로그·시맨틱 레이어·온톨로지 구성은 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)와 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 이어집니다.*

## TL;DR

- 일반 벡터 RAG는 문서를 여러 단계 건너뛰어 연결해야 하는 **멀티홉(multi-hop) 질문**과 말뭉치 전체를 조망하는 **전역(global) 요약 질문**에서 구조적 한계를 보입니다. GraphRAG는 문서 속 개체와 관계를 그래프(또는 계층 요약 트리)로 구조화해 이 두 공백을 보완합니다.
- 그래프 DB는 관계형 DB의 다중 `JOIN` 대신 노드와 간선의 직접 연결(인덱스 없는 인접성)로 다중 홉 경로를 탐색합니다. 데이터 모델은 개발자 친화적인 속성 그래프(LPG: GQL·Cypher·Gremlin)와 표준 어휘·추론·출처 관리에 강한 RDF(SPARQL, RDF 1.2 `{| ... |}`)로 나뉘며, 선택은 표현력보다 운영 생태계가 좌우합니다.
- 비정형 문서에서 LLM이 직접 뽑은 지식 그래프에는 **스키마 폭발**, **그래프 단절($$F_{GC}$$)**, **정답 엔티티 약 3분의 1 누락**이라는 세 결함이 반복됩니다. 이를 실무에 쓰려면 엔티티 해소, 사실 단위 출처(PROV-O), 시간 버전 관리, 사람 검토 큐가 함께 필요합니다.
- 대표 GraphRAG는 정적 문서 세 계열(Microsoft GraphRAG, LightRAG, HippoRAG 2)과 동적·이중 시간 에이전트 메모리 계열(Zep / Graphiti)로 나뉘고, 그래프 없이 요약 트리만 쓰는 RAPTOR는 별도 대안으로 비교합니다. 다만 검색 토큰 예산을 맞추고 판정자 순서 편향을 보정하면 벡터 RAG와의 격차가 크게 줄어들며, 정확한 집계와 전수 목록은 여전히 SQL·시맨틱 레이어 몫입니다.
- AWS에서는 운영 부담을 최소화한 관리형 **Amazon Bedrock KB GraphRAG**(설정 고정, 서울 미지원, 삭제 시 Neptune 그래프 별도 삭제 필요)와 3계층 문장 모델·기존 KG 탐색을 제공하는 오픈소스 **`graphrag-toolkit`**(`lexical-graph`·`BYOKG-RAG`) 가운데 목적에 맞춰 선택합니다.

*읽는 길잡이: Graph DB와 지식 그래프 개념부터 차근차근 잡고 싶다면 1~2장을, GraphRAG 알고리즘 원리와 수식·예제가 궁금하다면 4장을, "실제로 벡터 RAG보다 얼마나 나은가"를 따져 보려면 5장을, AWS 구현 방식이 필요하다면 6~7장을 바로 보셔도 흐름이 이어집니다.*

## 1. 벡터 RAG의 두 한계와 GraphRAG의 큰 그림

기업 내부 문서에 벡터 RAG(문서를 작은 청크로 잘라 임베딩 유사도 상위 $$k$$개를 찾아 프롬프트에 넣는 방식)를 구축해 운영해 보면, 질문이 조금만 깊어져도 두 지점에서 자주 벽에 부딪힙니다.

1. **징검다리(멀티홉) 질문:** "청구 `CL00044`와 같은 정비업체·손해사정인이 얽힌 다른 사건에서 공통으로 등장한 부품 교체 관행은?"처럼 문서 A에서 단서를 얻어 문서 B로, 다시 문서 C로 건너뛰어야 하는 질문입니다. 최종 정답이 담긴 문서 C는 원래 질문과 단어·임베딩 유사도가 낮아 상위 $$k$$ 벡터 검색에 걸리지 않는 경우가 많습니다.
2. **말뭉치 전체(전역) 요약 질문:** "올해 사기 의심 손해사정 메모 1,000건에서 반복되는 수법은?"처럼 문서 묶음 전체를 내려다봐야 하는 질문입니다. 상위 10개 청크만 꺼내면 극히 일부 사례만 보고 숲을 놓치고, 그렇다고 1,000건을 매 질문마다 프롬프트에 통째로 넣으면 토큰 비용과 지연이 감당되지 않습니다.

**GraphRAG**(그래프나 계층 트리로 문서 속 지식을 미리 구조화해 두고 질의 시 경로를 따라 근거를 모으는 RAG 기법 전반, 서베이 [Peng et al., 2024](https://arxiv.org/abs/2408.08921); [Han et al., 2025](https://arxiv.org/abs/2501.00309))는 이 두 한계를 넘기 위해 등장했습니다. 문서를 평평한 청크 목록으로만 두지 않고 개체(entity)와 관계(relationship), 또는 계층 요약으로 연결해 두면 질문에서 출발해 여러 문서를 건너뛰거나 전체 주제를 요약할 길이 열립니다.

다만 GraphRAG를 실무에 안전하게 쓰려면 두 가지를 분명히 나눠 이해해야 합니다. 첫째, 밑바탕이 되는 **지식 그래프와 Graph DB의 원리(RDB vs Graph DB, LPG vs RDF)**를 알아야 저장소와 질의어 선택에서 헛걸음을 줄입니다. 둘째, 파트 1에서 세운 기준대로 **정형 테이블에서 매핑한 검증된 지식 그래프**와 **문서에서 LLM이 추출한 미검증 지식 그래프**의 신뢰 경계를 섞지 말아야 합니다. 이 글 전체에서도 파트 1·2와 동일한 자동차 보험사 합성 데이터(총 청구 1,200건, 그중 정형 테이블에 정비업체가 비어 있고 손해사정 메모에만 남은 184건; 대표 예시 청구 `CL00044`, 정비업체 `S07` 대성모터스 7호점, 손해사정인 `AJ03`)로 모든 개념과 알고리즘을 따라가 보겠습니다.

## 2. 지식 그래프와 Graph DB 기초: RDB vs 그래프 DB, LPG vs RDF

**지식 그래프(Knowledge Graph)**는 현실 세계의 개체(노드, 정점)와 개체 사이의 관계(간선, 엣지)를 그래프 구조로 저장하고 질의하는 표현 체계입니다([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). 같은 보험 청구 `CL00044` 하나를 관계형 DB, 속성 그래프(LPG), RDF 트리플 그래프 세 모델로 나란히 놓아 보면 구조 차이가 분명하게 보입니다.

<a href="/assets/images/kg-graphdb-101.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 같은 보험 청구 CL00044를 관계형 DB(테이블+JOIN), 속성 그래프(LPG), RDF 1.2 트리플 그래프로 표현한 3단 비교. 데이터 모델에 따라 관계 속성 표현과 표준 질의어가 달라집니다">
  <img src="/assets/images/kg-graphdb-101.png" alt="같은 자동차 보험 청구 CL00044를 1. 관계형 DB(claim, repair_shop, adjuster 테이블과 외래 키 조인), 2. 속성 그래프 LPG(:Claim, :RepairShop, :Adjuster 노드와 속성 달린 :REPAIRED_AT, :HANDLED_BY 간선), 3. RDF 트리플 그래프(주어-술어-목적어 트리플과 RDF 1.2 주석 문법 및 네임드 그래프) 세 모델로 나란히 비교한 Excalidraw 도식." />
</a>

### 관계형 DB vs 그래프 DB: 다중 홉 탐색의 원리와 슈퍼노드 주의점

관계형 DB는 고정된 스키마의 테이블에 행을 저장하고 관계를 찾을 때마다 외래 키 인덱스를 조회해 `JOIN`을 계산합니다. 1~2단계 조인이나 수백만 행의 집합 집계(`SUM`, `GROUP BY`)에는 관계형 DB와 컬럼형 웨어하우스가 훨씬 빠르고 정확합니다.

반면 "청구 A → 같은 정비업체 → 다른 청구 B → 같은 손해사정인 → 같은 견인 업체 → 연결된 병원"처럼 홉 수가 가변적이고 순환 경로가 생길 수 있는 탐색에서는 관계형 DB의 자기 조인(self-join)과 중간 결과 크기가 홉 수에 따라 급격히 불어납니다. 네이티브 그래프 DB는 각 노드가 인접 간선의 물리적 포인터를 직접 들고 있는 **인덱스 없는 인접성(index-free adjacency)** 구조를 씁니다. 덕분에 전체 데이터가 수천만 건으로 늘어나도 출발 노드에서 실제로 연결된 이웃 수만큼만 따라가며 탐색할 수 있고, 새 관계나 속성을 붙일 때도 테이블 스키마(DDL)를 뜯어고치지 않아도 됩니다.

다만 그래프 DB가 모든 다중 홉 질의에서 무조건 빠른 것은 아닙니다. 예를 들어 "서울 지역"이나 "자동차보험"처럼 수십만 개의 청구가 한꺼번에 매달린 **슈퍼노드(supernode, 고차수 허브)**를 경로 한가운데서 지나가면, 인덱스 없는 인접성이라도 수십만 간선을 전부 펼쳐야 해 성능이 급락합니다. 실무에서는 이런 범주 값을 공유 노드로 묶기보다 노드 속성으로 두거나 탐색 방향·차수 상한을 제한해 슈퍼노드 폭발을 피합니다.

| 비교 항목 | 관계형 DB / 웨어하우스 | 그래프 DB (LPG / RDF) |
|---|---|---|
| **핵심 강점** | 대용량 집합 집계(`SUM`, `GROUP BY`), 정형 트랜잭션 | 가변 깊이 다중 홉 탐색, 경로·연결성·커뮤니티 분석 |
| **관계 처리 방식** | 외래 키 인덱스 + 실행 시점 `JOIN` 계산 | 일급 객체인 간선(Edge)과 직접 포인터 순회 |
| **스키마 유연성** | 엄격한 사전 DDL 변경 필요 | 노드·간선 유형과 속성을 점진적으로 확장 |
| **피해야 할 오용** | 깊은 가변 홉 순환 탐색, 비정형 개체망 | 전사 결산 `SUM`·`GROUP BY` 집계 엔진 대체 |

### LPG(속성 그래프) vs RDF(트리플 그래프)

그래프 DB 생태계는 **속성 그래프(Labeled Property Graph, LPG)**와 **RDF(Resource Description Framework)** 두 갈래로 나뉩니다.

- **속성 그래프(LPG):** 노드와 간선 양쪽에 라벨과 키-값 속성을 자유롭게 붙입니다. 위의 그림처럼 `(:Claim)-[:REPAIRED_AT {loss_date: '2026-01-11'}]->(:RepairShop)` 형태로 간선에 바로 메타데이터를 달 수 있어 개발자에게 직관적입니다. Neo4j, Amazon Neptune 속성 그래프, Google Spanner Graph가 이 모델을 씁니다. 질의 표준은 2024년 제정된 전용 그래프 질의어 **GQL**([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html))과 SQL 안에서 그래프 패턴을 매칭하는 **SQL/PGQ**([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html))로 정비됐습니다([Spanner Graph](https://cloud.google.com/spanner/docs/graph/overview), [Spanner `GRAPH_TABLE`](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries)).
- **RDF 트리플 그래프:** 모든 사실을 `(주어, 술어, 목적어)` 트리플과 전역 고유 식별자(IRI)로 표현합니다. 트리플 묶음에 이름을 붙이는 **네임드 그래프(named graph)**로 테이블 매핑 사실과 LLM 추출 사실을 격리하기 좋고, OWL 추론·SHACL 제약 검증·SKOS 용어집·PROV-O 출처 표준이 그대로 올라갑니다. 과거 RDF 1.1에서는 간선 하나에 입고일이나 신뢰도를 붙이려면 트리플 네 개로 풀어 쓰는 번거로운 재화(reification)가 필요했지만, W3C 작업 초안 단계인 **RDF 1.2 Turtle**(2026년 11월 기준, [W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/))의 `{| ... |}` 주석 문법으로 한 줄에 사실 단언과 간선 메타데이터를 함께 적을 수 있게 됐습니다.

두 모델은 정보 손실 없이 상호 변환할 수 있으므로([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)), 선택 기준은 이론적 표현력이 아니라 생태계입니다. 다조직 표준 어휘, OWL 추론, SHACL 검증, 문장 단위 출처 격리가 우선이면 RDF를, 직관적인 경로 순회·그래프 알고리즘·애플리케이션 통합이 우선이면 LPG를 고릅니다.

### 같은 질문(Q2)으로 익히는 세 그래프 질의어: Cypher, SPARQL, Gremlin

보험사 Q2("기준 청구 `CL00044`와 같은 정비업체·손해사정인을 공유하고 접수일이 `2025-01-14 ~ 2027-01-14` 사이인 다른 청구 찾기")를 세 대표 질의어로 나란히 써 보면 각 언어의 사고방식이 바로 잡힙니다.

**1) Cypher / openCypher (LPG 선언형 — "화살표 그림으로 패턴을 그린다", [Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/clauses/match/)):**

```cypher
MATCH (c0:Claim {claim_id: 'CL00044'})-[:REPAIRED_AT]->(s:RepairShop),
      (c0)-[:HANDLED_BY]->(a:Adjuster),
      (other:Claim)-[:REPAIRED_AT]->(s),
      (other)-[:HANDLED_BY]->(a)
WHERE other.claim_id <> 'CL00044'
  AND other.report_date >= date('2025-01-14')
  AND other.report_date <= date('2027-01-14')
RETURN other.claim_id, other.report_date
```

**2) SPARQL 1.1 (RDF 선언형 — "주어·술어·목적어 빈칸 `?변수`를 맞춘다", [W3C SPARQL 1.1](https://www.w3.org/TR/sparql11-query/)):**

```sparql
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>

SELECT ?other ?d WHERE {
  claim:CL00044 ins:repairedAt ?shop ;
                ins:handledBy  ?adj .
  ?other a ins:Claim ;
         ins:repairedAt ?shop ;
         ins:handledBy  ?adj ;
         ins:reportDate ?d .
  FILTER (?other != claim:CL00044)
  FILTER (?d >= "2025-01-14"^^xsd:date && ?d <= "2027-01-14"^^xsd:date)
}
```

**3) Apache TinkerPop Gremlin (LPG 명령형 — "출발점에서 한 걸음씩 이동 순서를 지시한다"):** Gremlin의 `inside(a, b)`는 양 끝 날짜를 제외하므로 양 끝을 모두 포함하려면 `P.gte(...).and(P.lte(...))`를 씁니다(아래는 ISO-8601 문자열 속성 기준).

```groovy
g.V().has('Claim', 'claim_id', 'CL00044').as('c0')
  .out('REPAIRED_AT').in('REPAIRED_AT').hasLabel('Claim').where(neq('c0')).as('other')
  .out('HANDLED_BY').in('HANDLED_BY').where(eq('c0'))
  .select('other').dedup()
  .has('report_date', P.gte('2025-01-14').and(P.lte('2027-01-14')))
  .valueMap('claim_id', 'report_date')
```

### 주요 클라우드 그래프 엔진 비교

| 엔진 | 지원 모델 | 지원 질의어 | 벡터 검색·알고리즘 특징 | 주 용도 |
|---|---|---|---|---|
| **Amazon Neptune Database** | LPG + RDF (교차 질의 불가) | openCypher, Gremlin, SPARQL 1.1 | 내장 벡터 인덱스 미지원(별도 OpenSearch 병행) | 표준 온톨로지(RDF)·OLTP 그래프(Context Ontology Accelerator 저장소) |
| **Amazon Neptune Analytics** | LPG (RDF 로드 후 openCypher) | openCypher | 그래프당 1개 고정 차원 벡터 인덱스 + 인메모리 알고리즘 | Bedrock KB GraphRAG, AWS Context, 대규모 분석 |
| **Neo4j Aura / Enterprise** | LPG | Cypher (GQL 호환 확장) | 벡터·전문 검색 인덱스 + GDS 알고리즘 라이브러리 | 애플리케이션 그래프, RAG 통합, 시각화 |
| **Google Spanner Graph** | LPG (관계형 테이블 투영) | GQL + SQL/PGQ (`GRAPH_TABLE`) | Spanner 벡터 검색 연동 | 글로벌 분산 SQL과 그래프 패턴 결합 |

*(Amazon Neptune의 세부 제약과 Graph Sessions 과금 구조는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)의 "그래프 바닥층 Amazon Neptune" 절에서 자세히 다룹니다.)*

## 3. GraphRAG 설계 패턴 6가지와 LLM 추출 그래프의 세 결함

실무에서 GraphRAG를 설계할 때는 특정 라이브러리 이름보다 먼저 "우리 질문에 맞는 그래프-문서 연결 패턴이 무엇인가"를 고르는 편이 좋습니다. 지금까지 등장한 대부분의 구현은 여섯 가지 설계 패턴으로 정리됩니다.

1. **엔티티 지역 확장(Local Entity-Neighborhood):** 질문에서 개체를 찾아 1~2홉 이웃 개체·관계·원문 청크를 모아 답변합니다(Microsoft GraphRAG Local, LightRAG Low-level).
2. **계층 커뮤니티 요약(Hierarchical Community Summarization):** 그래프의 밀집 군집(Leiden 등)마다 요약 보고서를 미리 만들어 두고, 전역 질문 시 보고서를 map-reduce로 종합합니다(Microsoft GraphRAG Global).
3. **재귀 요약 트리(Recursive Summary Tree, 비그래프 대안):** 개체-관계 추출 없이 청크를 임베딩 군집화해 다층 요약 트리를 쌓고, 질의 시 모든 층을 함께 벡터 검색합니다(RAPTOR).
4. **그래프 확산 순위화(Graph Diffusion / PPR):** 개체와 문단 노드를 한 그래프에 두고 개인화 PageRank(PPR)로 여러 홉에 걸쳐 관련도를 퍼뜨려 문단 순위를 매깁니다(HippoRAG 2).
5. **기존 검증 지식 그래프 탐색(BYOKG / OBDA):** 문서에서 그래프를 새로 뽑지 않고 이미 검증된 도메인 지식 그래프를 에이전트가 탐색하거나(AWS `BYOKG-RAG`), SPARQL을 SQL로 번역해 관계형 테이블을 직접 조회합니다(온톨로지 기반 데이터 접근 **OBDA**).
6. **동적·이중 시간 에이전트 메모리(Temporal KG):** 시간에 따라 사실이 바뀌는 대화와 업무 상태를 사건·트랜잭션 두 시간축으로 비손실 갱신합니다(Zep / Graphiti).

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 파트 1 보험사 합성 데이터(총 1,200건 중 메모 전용 184건)에서 테이블 매핑(graph/mapped, 왼쪽)과 손해사정 메모 LLM 추출(graph/extracted, 오른쪽) 두 경로를 비교한 도식. 비정형 추출 그래프는 출처와 검토 큐를 거쳐야 운영 지식으로 승격됩니다">
  <img src="/assets/images/kg-two-routes.png" alt="테이블-온톨로지 매핑(R2RML)으로 검증된 그래프를 만드는 왼쪽 경로와 손해사정 메모에서 규칙·LLM으로 엔티티를 추출해 출처와 함께 미검증 그래프를 만들고 사람 검토 큐로 원본 테이블을 보완하는 오른쪽 경로를 비교한 Excalidraw 도식." />
</a>

### 문서에서 LLM으로 뽑은 지식 그래프의 세 결함

패턴 1·2·4처럼 비정형 문서에서 LLM이 직접 개체와 관계를 추출할 때는 어떤 일이 벌어질까요? 보험사 손해사정 메모 한 줄을 예로 들어 보겠습니다.

> "청구 `CL00044` 차량이 대성모터스 7호점에 입고됐고, 손해사정인 김주원이 범퍼와 헤드램프 중복 교체를 지적했다."

사람 눈에는 간단한 문장이지만 수천 건의 메모를 LLM 추출기에 통과시키면 최신 실증 연구들이 공통으로 지적하는 세 가지 구조적 결함이 모델 크기를 키워도 반복됩니다.

#### 1) 스키마 폭발(Schema Explosion)

고정 스키마 없이 추출하면 LLM은 메모 A에서는 `(CL00044, 입고됨, 대성모터스 7호점)`이라 뽑고 메모 B에서는 `(CL00045, 수리_의뢰처, 대성모터스7호점)`이라 뽑습니다. 실제로 100만 자 소설에 Microsoft GraphRAG 추출기를 돌렸더니 관계 981개 가운데 고유 관계 유형이 966개에 달했고 정상 형식 트리플은 100개 중 0개였습니다([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). KGGen(NeurIPS 2025)이 임베딩 군집화와 LLM 병합으로 중복 엔티티를 줄였지만 해소 단계 토큰(315만)이 추출 단계(222만)보다 더 들었고, EDC(EMNLP 2024)처럼 추출한 술어를 자연어로 정의한 뒤 목표 스키마에 정규화하는 별도 단계가 필요했습니다([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)).

#### 2) 그래프 단절(Fragmentation, $$F_{GC}$$)

추출된 노드 이름이 조금씩만 달라도 그래프는 멀티홉이 끊긴 작은 섬들로 조각납니다. Chen 등(A*STAR 등, 2026 v2)은 그래프가 얼마나 하나로 이어져 있는지 가장 큰 약연결 요소(giant weakly connected component)의 비율 $$F_{GC}$$로 측정했습니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297)).

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

여기서 $$V$$는 전체 노드 집합, $$C_{\max}$$는 간선 방향을 무시했을 때 가장 크게 하나로 이어진 덩어리입니다. 노드 1,000개짜리 청구 그래프에서 $$F_{GC} = 0.15$$라면 나머지 850개 노드는 주 덩어리에 영영 닿지 못합니다.

흥미로운 역설은 아동 정신 건강 논문 17편을 최신 모델들로 추출한 결과에서 드러납니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297) v2).

| 추출 모델 (v2) | 초기 추출 $$F_{GC}$$ | 복합 노드 분할 후 | 분할 + 상위 개념 추상화 후 |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

개별 트리플 의미 정확도가 가장 높았던 GPT-5.4(5점 만점 4.83점)가 오히려 가장 심하게 조각나 있었습니다(0.004). 문장에 충실할수록 `"대성모터스 7호점"` 대신 `"청구 CL00044의 범퍼·헤드램프 중복 교체 지적 대상 차량"`처럼 길고 구체적인 복합 명사구를 노드로 만들기 때문입니다. 복합 노드 분할과 개념 정규화 후처리 없이는 성능 좋은 LLM을 써도 멀티홉 그래프가 이어지지 않습니다.

#### 3) 정답 엔티티의 약 3분의 1 누락

Han 등(Michigan State Univ. 등, KDD 2026 v4)이 `KG-GraphRAG`(LlamaIndex 트리플 추출기)로 구축한 그래프를 검사한 결과, 정답 도출에 필요한 엔티티가 HotPotQA에서는 65.8%, NQ에서는 65.5%만 그래프에 남아 있었습니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)). 처음부터 그래프에 빠진 사실은 뒤에서 아무리 정교한 탐색 알고리즘을 돌려도 되살릴 수 없습니다.

### 실무에서 품질을 지키는 세 가지 운영 장치

이 세 결함을 줄이려면 추출 프롬프트만 다듬는 것으로는 부족하며 세 장치를 파이프라인에 함께 넣어야 합니다.

1. **마스터 ID 연결과 불일치 검토 큐:** 문자열 정확 일치만 쓰면 `"대성모터스 7호점"`과 `"대성모터스7호점"`이 다른 노드가 되고, 모든 쌍을 LLM으로 병합하면 비용이 폭증합니다. 사내 마스터 테이블(`repair_shop`, `adjuster`)이 있다면 추출 엔티티를 기존 마스터 ID에 우선 연결하고, 기존 자동 검증기(SCICERO 등)와 LLM의 판정이 엇갈리는 일부 후보(모의 사람 검증 실험 기준 전체 13% 미만)만 사람 검토 큐로 넘기는 구성이 실무에서 비용과 정확도 균형을 맞추기 유리합니다([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167); [Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)).
2. **사실 단위 출처(Provenance):** LLM이 뽑은 트리플을 정형 테이블 매핑 사실과 같은 공간에 섞지 말고, 별도 네임드 그래프나 출처 속성([W3C PROV-O](https://www.w3.org/TR/prov-o/))으로 원문 문장·작성 시각·추출 모델을 기록해 두어야 감사와 오류 추적이 가능합니다.
3. **시간 버전 관리(이중 시간 모델):** 담당 손해사정인이나 약관 해석처럼 시간이 흐르며 바뀌는 사실은 옛 간선을 덮어쓰지 않고 유효 기간과 기록 시각을 나눠 관리해야 합니다(구체적 원리는 Zep / Graphiti 이중 시간 모델에서 자세히 다룹니다).

## 4. 대표 GraphRAG 네 계열과 비그래프 트리 대안: 원리, 수식, 예제

이제 대표 GraphRAG 아키텍처들을 원리·수식·보험 예제로 하나씩 풀어 보겠습니다. 크게 **정적 문서 말뭉치를 다루는 세 계열(Microsoft GraphRAG, LightRAG, HippoRAG 2)**과 **대화·업무 상태가 계속 변하는 에이전트 장기 메모리를 다루는 동적·이중 시간 계열(Zep / Graphiti)** 네 가지로 나뉩니다. 여기에 개체 그래프를 만들지 않고 계층 요약 트리만으로 전역·세부 검색을 푸는 **RAPTOR**를 비그래프 대안으로 나란히 비교합니다.

네 계열의 차이는 세 질문으로 정리됩니다. ① 인덱싱할 때 미리 무엇을 계산해 두는가, ② 질문할 때 LLM을 몇 번 부르는가, ③ 시간이 지나 사실이 바뀔 때 어떻게 갱신하는가.

### 4.1 Microsoft GraphRAG: 전역 요약과 계층 Leiden 커뮤니티 보고서

**풀려는 문제:** "올해 사기 의심 손해사정 메모 1,000건에서 반복되는 수법은?" 같은 말뭉치 전체 요약 질문에 답하려면, 문서 묶음 전체의 주제를 미리 계층적으로 요약해 두어야 합니다. **Microsoft GraphRAG**([Edge et al., 2024](https://arxiv.org/abs/2404.16130); 공식 저장소는 2026년 8월 유지보수 모드 전환, [README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md); 상세 리뷰는 [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](/paper-reviews/retrieval-augmented-generation/2024/04/24/from-local-to-global-a-graph-rag-approach-to-query-focused-summarization.html))가 이 접근의 출발점입니다.

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Microsoft GraphRAG의 인덱싱(보라색)과 질의(초록색) 파이프라인. 엔티티·관계 추출과 계층 Leiden 커뮤니티 보고서를 미리 만든 뒤, 질의 시 보고서에서 부분 답을 모아 전역 답을 합성합니다">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG 논문 Figure 1 파이프라인 도식. Indexing Time은 Source Documents에서 Text Chunks, Element Instances, Element Summaries를 거쳐 Graph Communities와 Community Summaries를 생성하고, Query Time은 Community Summaries에서 Community Answers와 Global Answer를 만든다." />
</a>

*그림: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)(2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

**동작 원리:** 오프라인 인덱싱에서 문서를 청크로 나눈 뒤 LLM으로 개체·관계를 뽑고(누락된 개체를 다시 찾는 추가 패스인 글리닝 포함), 같은 이름의 요소를 합쳐 요약을 만듭니다. 이어서 계층 Leiden 알고리즘으로 서로 긴밀하게 얽힌 개체들을 군집(커뮤니티 C0~C3)으로 묶고, 각 커뮤니티마다 요약 보고서를 미리 작성해 둡니다. 질의할 때는 목적에 따라 세 모드를 씁니다.

- **Global Search:** 선택한 층의 커뮤니티 보고서들을 묶음으로 나눠 LLM이 각각 부분 답과 도움 점수(0~100)를 매긴 뒤(map), 점수가 높은 부분 답만 모아 최종 전역 답을 합성합니다(reduce). 100만 토큰 규모 말뭉치에서 원문 전체를 읽는 map-reduce보다 최상위 층(C0) 요약 보고서만 읽으면 질의 토큰을 97% 이상 아낄 수 있습니다.
- **Local Search:** 질문과 가까운 엔티티를 찾아 그 이웃과 관련 커뮤니티 보고서를 모아 LLM 1회 호출로 답합니다.
- **DRIFT / 동적 커뮤니티 선택:** [DRIFT](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)는 커뮤니티 보고서에서 후속 질문을 뽑아 Local Search를 반복하고 [동적 커뮤니티 선택](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/)은 트리 뿌리부터 관련 없는 가지를 잘라내 전역 검색 비용을 크게 줄입니다. (명사구 공출현으로 인덱싱 LLM 호출을 없앤 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)는 2026년 12월 기준 코드 비공개 상태입니다, [issue #1512](https://github.com/microsoft/graphrag/issues/1512).)

**핵심 수식과 해상도 한계:** Leiden([2019](https://arxiv.org/abs/1810.08473))은 기존 Louvain([2008](https://arxiv.org/abs/0803.0476))에서 군집 내부가 둘로 끊기는 단절 커뮤니티 결함을 세분화(refinement) 단계로 보완하며 아래 모듈성 $$Q$$를 최대화합니다(Microsoft GraphRAG는 기본 해상도 $$\gamma = 1$$ 사용).

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

여기서 $$A_{ij}$$는 노드 $$i, j$$ 사이의 간선 가중치, $$k_i, k_j$$는 각 노드의 가중 차수, $$m$$은 그래프 전체 간선 가중치 합, $$c_i, c_j$$는 소속 커뮤니티 ID, $$\delta(c_i, c_j)$$는 같은 커뮤니티일 때 1(아니면 0)입니다. 쉽게 말해 "무작위로 연결했을 때 기대되는 밀도($$\frac{k_i k_j}{2m}$$)보다 실제로 안쪽이 얼마나 더 촘촘하게 뭉쳐 있는가"를 점수화합니다.

**보험 예제와 주의점:** 보험 메모 그래프에서 Leiden을 돌리면, 예를 들어 "대성모터스 7호점 — 손해사정인 김주원 — 범퍼·헤드램프 동시 교체 — 특정 렌터카 업체"가 하나의 커뮤니티(C2)로 묶여 "커뮤니티 #14 보고서: 경미 접촉사고에서 고가 외판 부품을 반복 교체하는 패턴"으로 요약됩니다. 다만 모듈성 최적화에는 **해상도 한계(resolution limit)**가 있어([Fortunato & Barthélemy, 2007](https://doi.org/10.1073/pnas.0605965104)), 전체 말뭉치가 커질수록 건수가 적은 신종 사기 조직(예: 5건짜리 작은 클러스터)이 거대한 일반 사고 커뮤니티에 삼켜져 요약 보고서에서 묻혀 버릴 수 있습니다. 또한 새 문서가 들어올 때 커뮤니티 구조와 보고서를 다시 계산해야 하는 비용이 큽니다.

### 4.2 LightRAG: 경량 이중 키워드와 증분 갱신

**풀려는 문제:** Microsoft GraphRAG는 인덱싱 비용이 매우 크고 새 문서가 매일 추가되는 환경에서 커뮤니티 보고서를 매번 다시 만들기 어렵습니다. **LightRAG**([Guo et al., 2024](https://arxiv.org/abs/2410.05779); 상세 리뷰는 [LightRAG: Simple and Fast Retrieval-Augmented Generation](/paper-reviews/retrieval-augmented-generation/2024/10/08/lightrag-simple-and-fast-retrieval-augmented-generation.html))는 커뮤니티 계층과 보고서를 과감히 빼고, 엔티티·관계 키-값(KV) 프로필과 이중 수준(dual-level) 키워드 검색으로 구조를 단순화했습니다.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: LightRAG 공식 아키텍처(Figure 1). 왼쪽 그래프 기반 키-값 프로필 인덱싱과 오른쪽 저수준(구체 개체)·고수준(주제) 이중 키워드 검색 구조입니다">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG 논문 Figure 1 도식. 왼쪽 Graph-based Text Indexing은 중복 제거와 LLM 프로필링으로 Index Graph를 구축하고, 오른쪽 Dual-level Retrieval Paradigm은 저수준·고수준 키워드로 엔티티·관계·원문을 함께 검색한다." />
</a>

*그림: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)(2024), 공식 저장소 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) Figure 1 이미지. [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

**동작 원리:** 인덱싱 시 개체와 관계를 뽑은 뒤, 각 노드와 간선에 "검색용 키워드(Key)"와 "요약 설명(Value)" 쌍을 붙여 엔티티·관계 벡터 인덱스에 올리고, 원문 청크 자체는 별도 청크 벡터 인덱스에 저장해 **세 가지 벡터 인덱스(엔티티·관계·원문 청크)**를 함께 운영합니다. 새 문서가 추가되면 전체 커뮤니티를 다시 묶지 않고 새 노드·간선을 기존 그래프와 합집합으로 병합합니다(단, 설명이 누적되면 LLM으로 다시 요약하므로 증분 적재도 확률적입니다, [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)).

**보험 예제(이중 키워드 분해):** 사용자가 *"대성모터스 7호점이 연루된 반복 부품 과다 청구 패턴을 알려 줘"*라고 물으면, LightRAG는 질의 시작 시 LLM을 1회 호출해 두 층의 키워드를 뽑습니다.

- **저수준(Low-level) 키워드:** `["대성모터스 7호점", "부품 과다 청구"]` → 구체적인 개체 노드 벡터를 찾아 1홉 이웃 청구(`CL00044`, `CL09001`)와 담당자 노드를 가져옵니다.
- **고수준(High-level) 키워드:** `["반복 수리 사기 패턴", "보험금 과다 산정"]` → 관계 간선 벡터를 검색해 여러 정비업체에 걸쳐 공통으로 나타나는 관계 설명과 원문 청크를 모읍니다.

두 경로의 근거를 합쳐 최종 LLM이 답을 씁니다. UltraDomain 평가에서 LightRAG는 Microsoft GraphRAG와 전반적으로 대등한 승률(49.6~54.8%)을 유지하면서 커뮤니티 재구축 부담을 크게 낮췄지만, 전역 보고서가 없으므로 수만 건 문서를 통째로 조망하는 순수 전역 요약에서는 읽을 수 있는 범위가 검색 상위 항목으로 제한됩니다.

### 4.3 HippoRAG 2: 개인화 PageRank(PPR) 기반 멀티홉 문단 확산

**풀려는 문제:** 멀티홉 질문에서 LLM이 1홉씩 추론하며 검색을 반복하면 비용과 지연이 커집니다. **HippoRAG** 계열은 사람 뇌의 해마가 기억을 연상하는 방식에서 착안해, LLM 반복 호출 대신 그래프 위에서 **개인화 PageRank(PPR)**를 한 번 계산해 문단 순위를 매깁니다.

직관적으로 비유하면, 질문과 관련된 핵심 개념 노드에 잉크를 붓고 간선을 따라 사방으로 퍼뜨리되 매 단계 일정 확률(예: 50%)로 출발 개념으로 되돌리는 실험과 같습니다. 질문의 여러 핵심 개념과 짧은 경로로 촘촘하게 이어진 문단일수록 가장 진한 잉크(높은 점수)가 모입니다.

선행 연구인 **HippoRAG 1**([NeurIPS 2024](https://arxiv.org/abs/2405.14831))은 OpenIE 구(phrase) 그래프와 동의어 간선을 만들고 질의 NER로 시드를 잡았지만, 분석 결과 오류의 76%가 질의 NER(48%)과 OpenIE 추출(28%)에서 발생했습니다. **HippoRAG 2**([ICML 2025](https://arxiv.org/abs/2502.14802))는 이 병목을 두 가지 설계 변화로 크게 개선했습니다.

1. **구와 문단을 한 그래프에 통합:** 문단 노드 자체를 그래프에 넣고(`contains` 간선) 구 노드와 문단 노드가 같은 PPR 공간에서 서로 점수를 주고받게 했습니다.
2. **질의 NER 제거와 인식 메모리(Recognition Memory) 필터:** 오프라인 인덱싱에서는 문단마다 개체(NER)와 OpenIE 트리플을 추출하지만, 온라인 질의에서는 실패가 잦던 질의 NER을 없애고 임베딩으로 질문과 가까운 상위 5개 트리플을 찾은 뒤 LLM이 "이 트리플이 질문에 실제로 관련 있는가"만 1회 거릅니다(남는 트리플이 없으면 일반 밀집 벡터 검색으로 안전하게 폴백).

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: HippoRAG 2 공식 방법론 도식(Figure 1). 오프라인에서 OpenIE 트리플·동의어 간선·문단 노드를 통합 그래프에 넣고, 온라인에서 질의-트리플 검색과 인식 메모리 필터를 거쳐 PPR로 문단 순위를 매깁니다">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 공식 방법론 Figure 1 도식. Offline Indexing은 문단에서 OpenIE 트리플·동의어 간선·문단 노드를 구축하고, Online Retrieval & QA는 트리플·문단 검색 뒤 recognition memory 필터, 시드 가중치 부여, PPR 그래프 탐색을 거쳐 답변을 생성한다." />
</a>

*그림: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802)(ICML 2025), 공식 저장소 [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) 방법론 도식. [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

**핵심 수식:** 필터를 통과한 트리플 집합을 바탕으로 구 노드 시드 $$r_p$$와 문단 노드 사전 시드 $$r_d$$를 아래와 같이 정합니다($$T'_p = \emptyset$$이면 $$r_p = 0$$; 문단 가중치 `0.05`는 직접 어휘 일치 문단이 멀티홉 경로 점수를 덮지 않도록 억제하는 장치입니다).

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

여기서 $$T'_p$$는 필터를 통과해 구 $$p$$를 포함하는 트리플 집합, $$\hat{\sigma}(q, t)$$와 $$\hat{\sigma}(q, d)$$는 최소-최대 정규화된 질의 유사도입니다. 이 시드들을 정규화한 선호 벡터 $$\mathbf{v}$$, 행-확률 전이 행렬 $$P$$, 감쇠 계수 $$c$$(재시작 확률 $$1-c$$)로 반복 확산 갱신(power iteration)을 수렴시켜 PPR 정상 점수 벡터 $$\mathbf{x}$$를 구합니다([Haveliwala et al., 2003](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf)).

$$\mathbf{x}^{(t+1)} = c\,P^{\top}\mathbf{x}^{(t)} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

**보험 예제(4-메모 PPR 계산으로 보는 '순위' vs '집합'):** 구 세 개(`S` 대성모터스 7호점, `K` 손해사정인 김주원, `T` 견인 기사)와 메모 네 개(`M1`~`M4`)가 여섯 간선(`M1–T`, `M1–S`, `M2–S`, `M2–K`, `M3–K`, `M4–T`)으로 이어진 작은 무방향 이분 그래프를 생각해 보겠습니다. 인접 노드로 균등 확률 이동을 가정하고 `S`와 `K`에 시드 0.5씩(재시작 확률 0.5) 넣어 PPR 정상 분포를 계산하면 아래와 같습니다. (이때 구 노드의 정상 점수는 `S 0.311`, `K 0.332`, `T 0.024`입니다.)

| 메모 | 포함한 구 | PPR 점수 |
|---|---|---|
| **M2** "대성모터스 7호점 입고, 손해사정인 김주원 현장 확인" | S, K | 0.161 |
| **M1** "견인 기사가 차량을 대성모터스 7호점으로 안내" | T, S | 0.084 |
| **M3** "손해사정인 김주원이 부품 단가 재검토 요청" | K | 0.083 |
| **M4** "견인 기사 도착 지연" | T | 0.006 |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 4-메모 이분 그래프의 PPR 계산 결과. M2가 두 시드(S, K)를 모두 잇기 때문에 1위(0.161)에 오르지만, 무관한 M4도 0.006을 받으며 PPR은 빠짐없는 집합이 아니라 순위 목록을 반환합니다">
  <img src="/assets/images/ppr-example.png" alt="구 S, K, T와 메모 M1~M4 이분 그래프에서 계산된 PPR 점수(M2 0.161, M1 0.084, M3 0.083, M4 0.006)를 보여 주는 Excalidraw 도식." />
</a>

두 시드 `S`와 `K`를 동시에 잇는 `M2`가 가장 높은 점수(0.161)를 받습니다. 그런데 동시에 중요한 한계도 드러납니다. 질문과 직접 관련 없는 `M4`도 연결 경로를 타고 `0.006`을 받으며, HippoRAG 2는 상위 5개 문단에서 결과를 자르므로 조건에 맞는 메모가 9건이면 최소 4건이 탈락합니다. 즉 PPR은 멀티홉 단서 후보를 빠르게 찾아내는 **순위 매기기**에 뛰어나지만 날짜 조건 필터나 빠짐없는 전수 목록(Q2)은 정형 SQL이 맡아야 합니다.

### 4.4 Zep / Graphiti: 동적·이중 시간 에이전트 메모리 그래프

**풀려는 문제:** 앞의 세 계열은 모두 내용이 고정된 정적 문서 말뭉치를 전제로 합니다. 하지만 실제 보험 심사나 고객 상담 에이전트에서는 *"청구 `CL00044`의 담당 손해사정인이 1월 20일 김주원(`AJ03`)에서 박지훈(`AJ09`)으로 바뀌었다"*처럼 시간이 흐르면서 사실 자체가 갱신됩니다. 정적 그래프에 새 사실을 그냥 덧붙이면 옛 담당자와 새 담당자가 동시에 살아남아 모순된 답이 나오고, 그렇다고 옛 간선을 지워 버리면 "1월 18일 시점에 누가 담당했는가"라는 감사 질문에 답할 수 없습니다.

**Zep**과 오픈소스 엔진 **Graphiti**([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956); 상세 리뷰는 [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](/paper-reviews/retrieval-augmented-generation/2025/01/20/zep-a-temporal-knowledge-graph-architecture-for-agent-memory.html))는 이 문제를 3계층 동적 서브그래프와 이중 시간(bi-temporal) 모델로 해결합니다.

- **3계층 서브그래프($$\mathcal{G}_e, \mathcal{G}_s, \mathcal{G}_c$$):** 원문 대화와 JSON 이벤트를 손실 없이 보존하는 에피소드 서브그래프($$\mathcal{G}_e$$), 에피소드에서 추출·해소한 개체와 관계를 담는 시맨틱 엔티티 서브그래프($$\mathcal{G}_s$$), 전체 재군집화 없이 라벨 전파(label propagation)로 새 노드만 점진적으로 편입하는 커뮤니티 서브그래프($$\mathcal{G}_c$$) 세 층으로 구성됩니다.
- **이중 시간 모델($$T$$ vs $$T'$$)과 비손실 무효화:** 모든 관계 간선에 현실 세계에서 사실이 유효한 기간인 사건 타임라인 $$T$$(`t_valid`, `t_invalid`)과 시스템이 그 사실을 기록·수정한 시각인 트랜잭션 타임라인 $$T'$$(`t'_created`, `t'_expired`)을 따로 저장합니다. 기준 시각 $$t_{\text{ref}}$$로 "어제", "지난달" 같은 상대 표현을 절대 날짜로 풀고, 새 에피소드가 기존 간선과 모순된다고 LLM이 판정하면 옛 간선을 삭제하지 않고 `t_invalid`와 시스템 만료 시각 `t'_expired`를 기록해 닫습니다.

**보험 예제(담당 손해사정인 변경과 4개 타임스탬프):** 청구 `CL00044`의 담당자가 1월 14일 김주원(`AJ03`)으로 배정됐다가 1월 20일 박지훈(`AJ09`)으로 교체됐고, 이 변경 사실이 시스템에는 1월 25일에 뒤늦게 입력됐다고 가정해 보겠습니다. 이중 시간 그래프에는 두 간선이 지워지지 않고 함께 남습니다.

| 간선(사실) | `t_valid` (현실 시작) | `t_invalid` (현실 종료) | `t'_created` (시스템 기록) | `t'_expired` (시스템 만료) |
|---|---|---|---|---|
| `CL00044 —[HANDLED_BY]→ AJ03(김주원)` | `2026-01-14` | `2026-01-20` *(자동 닫힘)* | `2026-01-14` | `2026-01-25` *(비손실 만료)* |
| `CL00044 —[HANDLED_BY]→ AJ09(박지훈)` | `2026-01-20` | `null` *(현재 유효)* | `2026-01-25` | `null` |

<a href="/assets/images/zep-bitemporal-timeline.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Zep / Graphiti의 이중 시간 모델(사건 타임라인 T vs 트랜잭션 타임라인 T'). 담당 손해사정인이 1월 20일 김주원(AJ03)에서 박지훈(AJ09)으로 바뀌고 1월 25일 시스템에 반영될 때, 옛 간선을 지우지 않고 t_invalid·t'_expired로 닫아 현재 조회, 과거 시점 조회, 감사 추적을 모두 지원합니다">
  <img src="/assets/images/zep-bitemporal-timeline.png" alt="청구 CL00044의 담당 손해사정인이 2026-01-20 김주원(AJ03)에서 박지훈(AJ09)으로 바뀌고 시스템에는 2026-01-25 입력된 상황을 사건 타임라인 T(t_valid, t_invalid)와 트랜잭션 타임라인 T'(t'_created, t'_expired) 두 축으로 표현한 Excalidraw 도식. 하단 3개 질의 카드가 현재 상태 조회(박지훈), 1월 18일 시점 조회(김주원), 1월 22일 감사 조회(시스템은 아직 김주원으로 인지)를 구분해 보여 준다." />
</a>

덕분에 에이전트는 세 가지 질문에 모순 없이 답할 수 있습니다. "현재 담당자"를 물으면 `t_invalid == null`이자 시스템 만료도 되지 않은(`t'_expired == null`) 박지훈(`AJ09`)을, "1월 18일 시점 담당자"를 물으면 `t_valid <= 01-18 < t_invalid`인 김주원(`AJ03`)을, "1월 22일 감사 당시 시스템이 알고 있던 담당자"를 물으면 `t'_created <= 01-22 < t'_expired`인 김주원(`AJ03`)을 정확히 구분해 냅니다. 잘못 입력된 과거 기록을 소급 정정할 때도 기존 간선의 `t'_expired`만 닫고 정정된 새 간선을 추가하므로 감사 이력이 지워지지 않습니다.

**검색 구조와 벤치마크 주의점:** Zep은 구축 시점(추출·모순 탐지)에 LLM 호출을 집중하고 기본 질의 경로에서는 임베딩 코사인 유사도·BM25 전문 검색·그래프 너비 우선 탐색(BFS)을 병렬로 돌린 뒤 순위 기반 융합(RRF, Reciprocal Rank Fusion)·중복 억제 다양성 재순위(MMR, Maximal Marginal Relevance)나 비생성형 인코더(`BGE-m3`)로 결과를 정렬합니다(선택형 LLM 교차 인코더를 켤 때만 검색 LLM 비용 추가). 주요 벤치마크 결과는 아래와 같습니다.

| 벤치마크 (모델) | 기준선 | Zep / Graphiti | 비고 |
|---|---|---|---|
| **DMR** (`gpt-4-turbo`) | MemGPT 93.4% | **94.8%** | 단기·다중 세션 기억 회상 |
| **LongMemEval** (`gpt-4o-mini`) | 전체 컨텍스트 55.4% | **63.8%** | 응답 지연 약 90% 단축 |
| **LongMemEval** (`gpt-4o`) | 전체 컨텍스트 60.2% | **71.2%** | 평균 컨텍스트 115,000 → 1,600토큰 |

다만 단일 세션 대화를 회상하는 `single-session-assistant` 유형(두 모델 모두)과 `gpt-4o-mini`의 `knowledge-update`에서는 전체 컨텍스트보다 약하므로 짧은 단발 대화보다 시간이 흐르며 상태가 바뀌는 다중 세션 메모리에 적합합니다.

### 4.5 그래프 없는 계층 트리 대안: RAPTOR

**풀려는 문제:** 300쪽짜리 자동차보험 표준 약관처럼 긴 단일 문서에서 세부 조항과 장·절 전체 흐름을 동시에 찾고 싶을 때, 굳이 비싼 개체-관계 그래프를 뽑아야 할까요? **RAPTOR**([Sarthi et al., ICLR 2024](https://arxiv.org/abs/2401.18059); 상세 리뷰는 [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](/paper-reviews/retrieval-augmented-generation/2024/01/31/raptor-recursive-abstractive-processing-for-tree-organized-retrieval.html))는 GraphRAG와 자주 함께 비교되지만, 실제로는 개체 그래프를 전혀 만들지 않는 계층 요약 트리 대안입니다.

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 그래프 없는 계층 트리 대안인 RAPTOR의 구축 과정(Figure 1). 원문 청크를 소프트 군집화·요약해 상향식 트리를 만들고, 질의 시 모든 층을 펼쳐 벡터 유사도로 검색합니다">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR 논문 Figure 1 도식. 왼쪽에 잎 노드에서 뿌리 노드로 이어지는 계층 요약 트리가, 가운데에 임베딩 군집화와 LLM 요약 반복 루프가, 오른쪽에 Contents of a node(인덱스 #8, 자식 노드 2와 3, 요약 텍스트, 텍스트 임베딩 벡터)가 표시돼 있다." />
</a>

*그림: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)(ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

**동작 원리:** 약 100토큰 원문 청크를 임베딩한 뒤 고차원 벡터에서 거리 변별력이 무뎌지는 차원의 저주를 완화하기 위해 UMAP으로 차원을 축소하고, GMM(가우시안 혼합 모델) **소프트 군집화**를 적용합니다. 일반 k-means와 달리 소프트 군집화는 하나의 약관 조항(예: "음주운전 면책 및 자기부담금 특약")이 "면책 사유" 군집과 "자기부담금" 군집 양쪽에 동시에 속할 수 있게 허용합니다. 각 군집을 LLM으로 요약해 상위 노드를 만들고 이 과정을 뿌리까지 반복한 뒤, 질의할 때는 트리의 모든 층을 한꺼번에 펼쳐(collapsed tree) 일반 벡터 검색만 실행합니다(검색 단계 LLM 호출 0회).

**비교 시 주의점:** 자주 인용되는 "QuALITY +20.3%p 향상"은 GPT-4 RAPTOR(82.6%)를 구형 DeBERTaV3 기반 CoLISA(62.3%)와 비교한 수치입니다. 동일한 GPT-3 리더를 쓴 통제 비교에서는 RAPTOR 62.4% vs DPR 60.4%로 격차가 훨씬 작았고 모든 실험이 단일 문서 QA였습니다. 개체 연결망이 필요 없는 긴 문서·매뉴얼이라면 그래프 추출 없이 쓸 수 있는 가벼운 대안으로 이해하는 편이 정확합니다.

### 4.6 네 계열(+ 트리 대안) 비교와 직렬화 한계

아래 표에서 정적 문서 세 계열과 RAPTOR의 인덱싱·질의 비용은 HippoRAG 2 통합 벤치마크(Table 12, Llama-3.3-70B-Instruct, MuSiQue 11,656문단, GraphRAG·LightRAG는 Local 모드, [Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)) 기준이며 Zep / Graphiti는 장기 대화 벤치마크(LongMemEval, [Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)) 기준입니다.

| 계열 / 기법 | 미리 만드는 인덱스 | 시간 갱신 방식 | 검색 단계 LLM 판단 | 질의당 LLM 호출 | 가장 잘 맞는 질문 | 실측 비용·지연 특성 |
|---|---|---|---|---|---|---|
| **Microsoft GraphRAG** *(정적 문서)* | 추출 그래프 + Leiden 커뮤니티 보고서 | 전체 재구축 중심 | Global: 묶음별 map / Local: 없음 | Local 1회 / Global: 다수 map + reduce 1회 | 말뭉치 전역 요약(Global), 개체 주변(Local) | 11,656문단 입력 1억 1,550만 토큰, 277분, 10.7초/질의 |
| **LightRAG** *(정적 문서)* | 추출 그래프 + KV 프로필 + 벡터 3종 | 합집합 + LLM 설명 병합 | 이중 키워드 추출 1회 | 2회 | 주기적 갱신 문서의 개체·주제 혼합 | 11,656문단 입력 6,850만 토큰, 235분, 13.3초/질의 |
| **HippoRAG 2** *(정적 문서)* | OpenIE 구 그래프 + 문단 노드 | 증분 노드 추가 가능 | 인식 메모리 트리플 필터 1회 | 2회 | 멀티홉 관계 단서, 사실 QA | 11,656문단 입력 920만 토큰, 99.5분, 1.2초/질의 |
| **Zep / Graphiti** *(동적 메모리)* | 3계층 서브그래프 + 이중 시간 간선 | 비손실 간선 무효화 + 라벨 전파 | 기본 없음(선택형 LLM 재순위 제외) | 기본 1회(답변 생성) | 사실이 변하는 에이전트 장기 메모리·시점 조회 | 평균 컨텍스트 115,000→1,600토큰, 지연 ~90% 단축 |
| **RAPTOR** *(비그래프 트리)* | 재귀 요약 트리(개체 그래프 없음) | 재군집·재요약 필요 | 없음(전 층 벡터 검색) | 1회 | 긴 단일 문서의 세부+흐름 동시 검색 | 11,656문단 입력 170만 토큰, 100.5분, 0.6초/질의 |

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 같은 보험 메모 그래프 위에서 정적 문서 GraphRAG 세 기법(Microsoft GraphRAG, LightRAG, HippoRAG 2)과 트리 대안 RAPTOR가 한 번의 질의로 읽는 범위와 LLM 호출 횟수 비교(동적 메모리 계열인 Zep/Graphiti는 별도 시간축 구조이므로 미포함)">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="Microsoft GraphRAG(Global/Local), LightRAG, HippoRAG 2와 트리 대안 RAPTOR가 보험 메모 그래프에서 한 질의당 조회하는 노드·문단 범위와 인덱싱·질의 LLM 호출 횟수를 나란히 비교한 Excalidraw 도식." />
</a>

어느 계열을 쓰든 마지막에는 부분 그래프 $$G$$를 텍스트로 풀어 LLM 프롬프트에 넣어야 합니다. 예를 들어 같은 연결을 인접 리스트(`CL00044: [S07, AJ03]`), 트리플(`(CL00044, REPAIRED_AT, S07)`), 자연어 문장(`청구 CL00044는 S07에서 수리됐다`) 중 무엇으로 풀어 넣느냐에 따라 모델 성능이 크게 달라집니다. Google Research의 [Talk like a Graph(2023)](https://arxiv.org/abs/2310.04560)는 그래프 직렬화 형식만 바꿔도 정확도가 4.8~61.8%p 흔들리며, PaLM 62B 기준 어떤 직렬화를 써도 zero-shot 노드·간선 개수 세기 정확도가 25%를 넘지 못했다고 보고했습니다. 그래프를 프롬프트에 넣었다고 해서 LLM이 그래프 안의 건수를 정확히 셀 수 있게 되는 것은 아닙니다.

## 5. 통제 벤치마크가 밝힌 GraphRAG의 진짜 이점과 한계

초기 GraphRAG 논문들이 보고한 큰 폭의 승률은 실험 조건을 공평하게 맞추면 상당 부분 줄어듭니다. 실무에서 과투자를 피하려면 통제 벤치마크가 드러낸 네 가지 사실을 반드시 확인하고 넘어가야 합니다.

| GraphRAG 우위를 부풀렸던 조건 | 조건을 통제했을 때 나타난 결과 |
|---|---|
| **벡터 RAG보다 3~4배 많은 검색 토큰** | 토큰 예산을 같게 맞추면 MultiHop-RAG 전체 정확도가 거의 대등해지고, 스토리 요약(ODSum-Story)은 벡터 RAG가 앞섭니다([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371)). |
| **LLM 판정자의 답 제시 순서 고정** | A/B 제시 순서를 뒤집으면 QMSum에서 GPT-4o 판정자의 GraphRAG-Local 포괄성 승률이 `0.97`(먼저 제시)에서 `0.12`(나중 제시)로 반전됩니다([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371)). |
| **질문 난이도 구분 없이 일괄 비교** | 단순 사실 조회는 재순위 벡터 RAG, 복합 추론은 HippoRAG 2, 문맥 요약은 GraphRAG Local로 강점이 뚜렷하게 갈립니다([GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)). |
| **정제된 KG나 별도 학습 검색기 혼용** | 별도 학습 없이 문서에서 추출한 그래프는 정제된 KG나 RL 학습 검색기만큼의 큰 격차를 내지 못합니다([Graph-R1, ICML 2026](https://arxiv.org/abs/2507.21892)). |

### 1) 검색 토큰을 맞춘 통제 실험 (Han et al., KDD 2026)

[Han 등(KDD 2026 v4)](https://arxiv.org/abs/2502.11371)는 청크 크기(~256토큰), 임베딩, 상위 10개 검색, 그래프 추출기(`GPT-4o-mini`), 생성기(`Llama-3.1-8B/70B`)를 동일하게 맞춰 비교했습니다.

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Han et al.(KDD 2026)의 단일 홉(NQ)과 멀티홉(MultiHop-RAG) 통제 실험. 단일 홉에서는 벡터 RAG가, 멀티홉에서는 HippoRAG 2가 가장 앞섭니다">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1 그래프. NQ와 MultiHop-RAG에서 RAG, RaptorRAG, Community-GraphRAG(Local), HippoRAG 2의 성능을 Rerank, Vanilla, IRCoT별로 비교한 꺾은선 그래프." />
</a>

*그림: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371)(KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Llama-3.1-8B · `Vanilla` 설정 기준 단일 홉(NQ, F1)은 일반 벡터 RAG(64.78%)가 GraphRAG Local(63.01%)을 앞섰고, MultiHop-RAG(정확도)에서는 HippoRAG 2(70.27%)가 가장 높았습니다. 반면 답이 없는 MultiHop-RAG Null 질문 정확도에서는 Global 모드가 19.27%에 그쳐(벡터 RAG 96.01%) 헛답변이 매우 잦았습니다.

더 중요한 발견은 토큰 예산 통제(부록 C, Llama-3.1-70B)에서 나왔습니다. 원래 Community-GraphRAG는 벡터 RAG보다 검색 토큰을 2.7~4.5배 더 읽고 있었습니다. 벡터 RAG에도 같은 토큰 예산을 주자 MultiHop-RAG 정확도가 65.77에서 71.01로 뛰어 GraphRAG(71.17)와 사실상 같아졌습니다(시간 질문은 GraphRAG, 추론 질문은 RAG 우세). ODSum-Story 요약에서는 ROUGE-2와 BERTScore 모두 벡터 RAG가 앞섰고, MultiHop-RAG 기준 인덱싱 시간은 Community-GraphRAG가 41배 더 걸렸습니다(5,560초 vs 135초).

### 2) 질문 난이도, 판정자 순서 편향, 그리고 정제 KG·RL 계열과의 차이

[GraphRAG-Bench(ICLR 2026)](https://arxiv.org/abs/2506.05690)가 임상 가이드라인과 소설 데이터를 난이도별로 나눠 평가한 결과에서도 승자는 질문 유형에 따라 분명하게 갈렸습니다.

| 질문 난이도 (소설 세트, GPT-4o-mini) | 1위 기법 | 생성 정확도(ACC %) 비교 |
|---|---|---|
| 단순 사실 조회 | 재순위 벡터 RAG | 60.92% (HippoRAG 2 60.14% / Local 49.29%) |
| 복합 추론 | HippoRAG 2 | 53.38% (재순위 벡터 RAG 42.93%) |
| 문맥 요약 | GraphRAG Local | 64.40% (재순위 벡터 RAG 51.30%) |

판정자 편향도 크게 작용합니다. [Han 등(KDD 2026)](https://arxiv.org/abs/2502.11371)의 QMSum 요약 평가에서 두 답의 제시 순서를 뒤집자 GPT-4o 판정자의 GraphRAG-Local 포괄성 승률이 `0.97`(먼저 제시)에서 `0.12`(나중 제시)로 크게 흔들렸고, Global과 벡터 RAG 비교에서 두 요약 데이터셋·두 판정자 전반으로 순서를 보정하자 다양성은 Global이, 포괄성은 벡터 RAG가 앞섰습니다.

한편 논문에서 GraphRAG가 벡터 RAG를 큰 폭으로 이기는 사례 상당수는 별도 정제 없이 추출한 그래프가 아니라 이미 사람이 정제한 지식 그래프나 추가 강화학습을 거친 검색 에이전트를 씁니다. 대표적으로 [Think-on-Graph(ToG, ICLR 2024)](https://arxiv.org/abs/2307.07697)는 Freebase·Wikidata 같은 정제 KG 위에서 GPT-4가 매 홉 가지치기를 반복해 WebQSP Hits@1 82.6%를 달성했고, [Graph-R1(ICML 2026)](https://arxiv.org/abs/2507.21892)은 데이터셋별 강화학습(GRPO)으로 Qwen2.5-7B-Instruct 에이전트를 학습해 6개 QA 평균 F1 57.82를 기록했습니다. Graph-R1 논문의 동일 평가 표(Qwen2.5-7B-Instruct 기준)에서 별도 학습이 없는 LLM 추출 GraphRAG(24.87)와 HippoRAG 2(25.49)는 일반 벡터 RAG(32.05)보다 오히려 낮았습니다.

여기에 실무 주의점 두 가지를 덧붙여야 합니다. 첫째, LLM 트리플 추출 단계의 엔티티 누락과 낮은 그래프 세기 정확도 때문에 문서 추출 기반 GraphRAG는 `GROUP BY`나 건수 집계에 구조적으로 취약합니다. 둘째, [Microsoft GraphRAG 문서](https://microsoft.github.io/graphrag/index/methods/)가 밝히듯 영어 중심의 경량 명사구 추출기는 한국어의 조사·띄어쓰기 변이에 취약합니다. 실제 한국어 보험 메모에서 `"대성모터스 7호점에"`, `"대성모터스 7호점은"`, `"대성모터스7호점이"`가 서로 다른 세 노드로 쪼개져 멀티홉 경로가 끊기는 현상이 잦으므로, 한국어 문서에 도입할 때는 표본 문서 20~30건으로 노드 분열 정도를 반드시 먼저 측정해야 합니다.

사내 문서에서 벡터 RAG와 GraphRAG를 직접 비교 평가할 때는 최소 네 가지를 통제해야 공정한 판단이 가능합니다.

- **동일 컨텍스트 토큰 예산:** 양쪽 파이프라인에 넘기는 검색 컨텍스트 토큰 상한을 똑같이 맞춥니다.
- **판정자 순서 교차(swap):** LLM-as-a-Judge 평가 시 A/B 답변 제시 순서를 뒤집어 두 번 채점해 평균냅니다.
- **Null 질문 세트 포함:** 문서에 답이 없는 질문을 섞어 환각·헛답변 비율을 함께 측정합니다.
- **질문 유형별 층화 집계:** 단순 사실, 멀티홉, 전역 요약으로 질문을 나누어 유형별 승률을 따로 봅니다.

## 6. AWS GraphRAG 1: 관리형 Amazon Bedrock KB GraphRAG와 GraphRAG 보안 경계

이제 AWS에서 GraphRAG를 구현하는 두 가지 대표 경로를 살펴보겠습니다. 첫 번째는 인프라 운영과 그래프 파이프라인 코딩을 최소화하는 관리형 **Amazon Bedrock Knowledge Bases GraphRAG**입니다(2026년 12월 기준 공식 문서).

<a href="/assets/images/graphrag-bedrock-kb-acl.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Bedrock KB GraphRAG 5단계 수명주기(고아 그래프 과금 함정 포함)와 GraphRAG 고유의 요약·커뮤니티 노드 ACL 기밀 유출 구조">
  <img src="/assets/images/graphrag-bedrock-kb-acl.png" alt="상단 A는 S3 문서, 청킹·추출, Neptune Analytics(최소 16 m-NCU), 하이브리드 질의, KB 삭제 시 Neptune 그래프가 남는 과금 함정 5단계를 보여 준다. 하단 B는 기밀 문서 A와 공개 문서 B가 하나의 공유 커뮤니티·Fact 요약 노드로 병합될 때 원문 청크 ACL 필터만으로는 일반 사용자에게 기밀 요약이 새어 나가는 문제와 3가지 완화 전략(보안 등급별 그래프 분리, 간선·Fact 단위 ACL 태깅 및 홉 전 필터링, 교차 ACL 커뮤니티 요약 금지)을 도식화한다." />
</a>

Bedrock KB GraphRAG는 S3 문서를 읽어 **Amazon Neptune Analytics** 안에 그래프와 고정 차원 벡터 인덱스를 함께 만들어 줍니다([GraphRAG 개요](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html), [GraphRAG 생성](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html), [GA 발표](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/)). 동작은 다섯 단계로 자동화됩니다.

1. **S3 문서 입력:** 데이터 원본으로 Amazon S3를 연결합니다.
2. **청킹과 임베딩:** 지식 베이스 청킹 전략에 따라 문서를 나누고, Neptune Analytics 벡터 인덱스 차원과 일치하는 모델로 임베딩합니다([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)).
3. **LLM 개체·관계 추출:** `CHUNK_ENTITY_EXTRACTION` 설정으로 지정한 구축 모델(Claude Haiku 계열, Amazon Nova 계열)이 각 청크에서 엔티티와 관계를 뽑습니다.
4. **그래프 적재:** 문서–청크–엔티티·사실·관계를 Neptune Analytics에 자동 연결합니다.
5. **하이브리드 검색:** 질문이 들어오면 먼저 벡터 검색으로 가까운 청크를 찾고, 그 청크에 이어진 그래프 노드와 이웃 청크로 확장해 근거를 반환합니다(`Retrieve`는 문서상 추가 LLM 호출 없음, `RetrieveAndGenerate`는 답변 생성 수행).

### 운영 전 반드시 확인해야 할 네 가지 제약

간편하게 시작할 수 있는 대신, 실제 프로젝트에 적용할 때는 네 가지 제약을 먼저 따져 보아야 합니다.

- **추출 스키마 고정과 사람 승인 부재:** 공식 문서 제약 첫 줄에 명시돼 있듯 그래프 구축 파이프라인의 커스터마이징을 지원하지 않습니다. 도메인 온톨로지를 주입하거나 엔티티 유형·프롬프트를 바꿀 수 없고, 추출 결과를 검토·승인하는 중간 관문도 없습니다.
- **첫 벡터 검색의 회수율 의존:** 검색이 벡터 유사도 상위 청크에서 출발하므로, 보험 메모 속 숨은 정비업체 연결도 첫 벡터 검색이 관련 청크나 이웃에 닿아야 드러납니다. 따라서 빠짐없는 목록(Q2)이나 사기 의심 건수 전체 집계에는 쓰지 않습니다.
- **서울 리전 미지원:** 2026년 12월 기준 버지니아 북부, 오리건, 아일랜드, 프랑크푸르트, 런던, 도쿄, 싱가포르 7개 리전만 지원하며 서울(`ap-northeast-2`)은 빠져 있습니다.
- **프로비저닝 용량 고정과 삭제 시 고아 그래프 과금:** Bedrock KB GraphRAG는 프로비저닝된 Neptune Analytics 메모리 용량(최소 16 m-NCU, 메모리 기반 용량 단위이며 자동 확장 미지원)을 쓰며, **지식 베이스를 삭제해도 밑에 생성된 Neptune Analytics 그래프는 자동으로 지워지지 않아 계속 과금됩니다.** 테스트 후에는 Neptune 콘솔이나 CLI에서 그래프를 반드시 별도로 삭제해야 합니다. *(참고: 초 단위 과금 모델인 Neptune Analytics [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)는 간헐적 분석 워크로드용으로 제공되며, 2026년 12월 기준 서울 리전은 지원하지 않습니다.)*

### GraphRAG 고유의 보안 함정: 문서 ACL과 요약·커뮤니티 노드의 기밀 혼합

일반 벡터 RAG에서는 원문 청크마다 문서 접근 제어 목록(ACL) 메타데이터를 붙여 검색 시 필터링하면 기밀 문서를 숨길 수 있습니다. 그러나 GraphRAG에서는 **기밀 문서 A(예: 법무팀 전용 내부 감사 보고서)와 공개 문서 B(전 직원 공지)에서 뽑힌 개체와 주장이 하나의 공유 `Fact` 노드나 커뮤니티 요약 보고서로 병합**됩니다(관리형 Bedrock KB GraphRAG는 Leiden 커뮤니티 보고서를 만들지 않지만 교차 문서 엔티티·사실 노드 병합은 동일하게 발생하며, Microsoft GraphRAG나 `graphrag-toolkit`처럼 커뮤니티·요약 층까지 두면 혼합 범위가 더 넓어집니다).

이 상태에서는 원문 청크 ACL로 문서 A의 원문을 가려도, 일반 직원이 던진 질문이 그래프 탐색으로 공유 `Fact` 노드나 커뮤니티 요약 보고서를 밟는 순간 기밀 내용이 답에 섞여 유출됩니다. 따라서 권한 등급이 다른 문서를 다루는 사내 GraphRAG는 ① 보안 등급·테넌트별로 그래프 자체를 물리적으로 분리하거나, ② 모든 `Statement`·`Fact`·간선에 출처 ACL 집합을 전파해 **그래프 홉 탐색 전에 필터링**하고, ③ 서로 다른 ACL 등급의 문서를 묶는 교차 커뮤니티 요약을 금지하는 설계가 필수입니다.

## 7. AWS GraphRAG 2: 오픈소스 `graphrag-toolkit` (`lexical-graph`와 `BYOKG-RAG`)

Bedrock KB GraphRAG의 닫힌 스키마와 리전 제약을 넘어 문장 단위 출처 추적, 온톨로지 분류 필터, 문서 버전 관리, 또는 이미 보유한 도메인 지식 그래프 탐색이 필요하다면 AWS Labs의 Apache-2.0 오픈소스 [`graphrag-toolkit`](https://github.com/awslabs/graphrag-toolkit)을 씁니다. 이 툴킷은 비정형 문서용 **`lexical-graph`**(파트 2에서 다룬 Context Ontology Accelerator의 문서 경로에도 내장됨)와 기존 KG 탐색용 **`BYOKG-RAG`** 두 패키지로 나뉩니다.

### 3계층 렉시컬 그래프(Lexical Graph) 모델과 원리

`lexical-graph`의 가장 큰 설계 특징은 청크 덩어리가 아니라 **원자적 문장(명제, Statement)**을 검색과 인용의 기본 단위로 삼고, 국소 맥락과 말뭉치 전역 연결을 세 계층으로 분리했다는 점입니다([Lexical Graph 모델 문서](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx)).

<a href="/assets/images/graphrag-toolkit-lexical-graph.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: graphrag-toolkit 공식 3계층 lexical graph 모델. 계보 층(Source·Chunk), 요약 층(Topic·Statement·Fact), 엔티티-관계 층(Entity·RELATION)으로 나뉘며 Fact 노드가 서로 다른 문서의 Statement를 SUPPORTS 간선으로 잇습니다">
  <img src="/assets/images/graphrag-toolkit-lexical-graph.png" alt="graphrag-toolkit 공식 3계층 lexical graph 설계도. 상단 하늘색 계보 층에 Source와 Chunk, 중간 연두색 요약 층에 Topic·Statement·Fact(서로 다른 문서의 Statement를 SUPPORTS로 연결), 하단 분홍색 엔티티-관계 층에 value·class 속성의 Entity와 RELATION 간선이 배치돼 있다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

앞에서 든 보험 손해사정 메모 한 문장이 이 3계층 그래프에 어떻게 풀려 들어가는지 따라가 보면 구조가 또렷이 드러납니다(실제 구조에 맞춘 작성 예시).

> 원문(`Source: memo_CL00044.txt`, `Chunk #1`): *"청구 `CL00044` 차량이 대성모터스 7호점에 입고됐고, 손해사정인 김주원이 범퍼와 헤드램프 중복 교체를 지적했다."*

- **1층 계보 층(`Source`, `Chunk`):** 원문 파일과 청크 위치를 `EXTRACTED_FROM`·`NEXT` 간선으로 보존해, 나중에 어떤 답변이 나오든 원본 메모 출처로 바로 역추적할 수 있게 합니다.
- **2층 요약 층(`Topic`, `Statement`, `Fact`):** LLM이 대명사를 풀어 쓴 독립 명제 `Statement`("청구 `CL00044` 차량은 대성모터스 7호점에 입고됐다", "손해사정인 김주원은 청구 `CL00044`의 범퍼·헤드램프 중복 교체를 지적했다")를 뽑고, 문서 안의 관련 명제들을 `Topic`("CL00044 수리 과다 청구 점검")으로 묶습니다. 여기에 `Fact`("대성모터스 7호점 — 범퍼·헤드램프 중복 교체") 노드가 다른 청구 메모 `memo_CL09001.txt`에서 뽑힌 명제와 `SUPPORTS` 간선으로 연결되어 문서 간 다리를 놓습니다.
- **3층 엔티티-관계 층(`Entity`, `RELATION`):** `Entity(대성모터스 7호점, 정비업체)`, `Entity(김주원, 손해사정인)`와 이들 사이의 `RELATION` 간선이 말뭉치 전체의 개체 연결망을 형성합니다.

<a href="/assets/images/graphrag-toolkit-extract-and-build.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: graphrag-toolkit의 Extract와 Build 파이프라인 공식 흐름도. Extract에서 Bedrock LLM으로 명제와 주제를 뽑고, Build에서 결정론적 코드로 Neptune과 OpenSearch Serverless에 저장합니다">
  <img src="/assets/images/graphrag-toolkit-extract-and-build.png" alt="graphrag-toolkit Extract-Build 파이프라인. load, chunk, extract propositions(Bedrock), extract topics(Bedrock)를 거쳐 build graph(Neptune)와 store embeddings(OpenSearch Serverless)로 저장된다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Extract and Build](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

파이프라인이 **Extract(추출)**와 **Build(적재)** 두 단계로 나뉜 이유도 실무적입니다. 비용이 큰 LLM 명제·주제 추출(Extract)을 중간 체크포인트로 떼어 두면, 나중에 Neptune이나 OpenSearch Serverless에 적재(Build)할 때 추출을 다시 돌리지 않고도 스키마나 저장소 구성을 바꿔 재적재할 수 있습니다.

### 한국어·운영 환경에서 지켜야 할 세 가지 원칙

1. **다국어 임베딩 교체와 분류 일관성 확보:** 2026년 12월 기준 기본 임베딩 모델이 영어 전용(`cohere.embed-english-v3`)이므로 한국어 문서에서는 반드시 다국어 임베딩(예: Cohere Embed v4)으로 바꿔야 합니다. 또한 같은 개체가 청크마다 다른 분류 이름으로 쪼개지는 현상을 줄이려면 선호 분류 목록과 `OntologyFilter`(분류·관계 일관성 필터)를 함께 설정하는 편이 안정적입니다([온톨로지 기반 추출 문서](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx)).
2. **순위 기반 후보 검색으로만 활용:** `lexical-graph`의 기본 탐색(`traversal search`)과 `TopicBeamSearch` 모두 키워드·엔티티 벡터로 시드를 찾은 뒤 2홉 확장과 TF-IDF 재순위를 거쳐 상위 결과와 명제 수 상한에서 자릅니다. 멀티홉 근거 문장을 모아 주는 데 강하지만, 전체 건수 집계나 빠짐없는 목록은 반드시 정형 SQL 경로로 분리해야 합니다.
3. **버전 관리 양쪽 활성화와 테넌트 보안 경계 분리:** 약관 개정처럼 문서 버전 관리를 쓸 때는 인덱싱뿐 아니라 질의 엔진 쪽에도 버전 필터를 함께 켜야 과거 버전 문장이 답에 섞이지 않습니다([버전 갱신 문서](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx)). 또한 멀티테넌트 기능은 노드 라벨·인덱스명 접미사로 데이터를 논리적으로 구분할 뿐 물리적 보안 경계가 아니므로, 엄격한 격리가 필요하면 별도 그래프·인덱스와 IAM 정책으로 분리합니다.

### `BYOKG-RAG`: 이미 구축된 지식 그래프를 탐색하는 다중 전략 엔진

사내에 이미 정형 테이블 매핑이나 도메인 모델링으로 구축한 지식 그래프가 있다면, 문서를 다시 추출할 필요 없이 **`BYOKG-RAG`**([Mavromatis et al., EMNLP 2025](https://arxiv.org/abs/2507.04127); [BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md))로 자연어 질의 인터페이스를 붙일 수 있습니다.

<a href="/assets/images/graphrag-toolkit-byokg-rag.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: BYOKG-RAG 공식 아키텍처. KG-Linker가 질문과 스키마에서 엔티티·초안 답·관계 경로·그래프 질의를 생성하고 다중 검색기와 정제 루프를 거쳐 최종 답을 씁니다">
  <img src="/assets/images/graphrag-toolkit-byokg-rag.png" alt="BYOKG-RAG 공식 아키텍처. 입력 질문과 KG가 KG-Linker를 거쳐 Entity Linking, Triplet Retrieval, Path Retrieval, Graph Query Retrieval로 전달되고 Refinement 루프를 돌아 LLM response를 생성한다." />
</a>

*그림: AWS Labs, [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/LICENSE).*

**동작 원리:** `BYOKG-RAG`는 단일 openCypher 생성기에만 의존하지 않고 **다중 전략 검색과 반복 정제 루프**를 결합합니다. 예를 들어 *"대성모터스 7호점이 연루된 청구 중 같은 손해사정인이 2건 이상 맡은 사건은?"*이라는 질문이 들어오면, **`KG-Linker`**가 ① 그래프 스키마에서 시작 엔티티(`S07`)와 후보 관계 경로(`REPAIRED_AT`, `HANDLED_BY`)·초안 openCypher 질의를 함께 생성하고, ② 네 검색기(엔티티 연결·트리플 검색·경로 탐색·그래프 질의 실행)가 병렬로 그래프를 조회해 근거를 모은 뒤, ③ 근거가 불충분하면 정제 루프를 한 번 더 돌려 최종 답을 작성합니다.

운영 시 주의할 점은 두 가지입니다. 첫째, 2026년 12월 기준 기본 2회 반복 설정에서 링커 생성·다중 검색·정제 판정을 합쳐 내부 루프만으로 최대 약 14회의 LLM 호출이 발생할 수 있으므로(최종 답변 생성 별도), 실시간 챗봇에 투입하기 전에 지연 시간과 토큰 비용을 반드시 실측해야 합니다. 둘째, 코드 안의 쓰기 키워드 차단 검사만 믿지 말고, 실행 환경의 Neptune IAM 역할을 **읽기 전용**으로 묶어 LLM이 만든 질의가 그래프를 수정하지 못하게 물리적으로 차단해야 합니다.

## 8. 실전 선택 기준과 정형 경로 결합 원칙

지식 그래프와 GraphRAG를 도입할 때 가장 흔한 실수는 "기존 벡터 RAG를 전부 GraphRAG로 교체하겠다"는 접근입니다. 앞의 통제 벤치마크 결과처럼 질문 유형에 맞춰 가장 가볍고 신뢰할 수 있는 경로를 조합하는 편이 비용과 정확도 모두에서 유리합니다.

| 실무 상황 | 권장 선택 | 피해야 할 오용 |
|---|---|---|
| 단순 사실 조회·FAQ·사내 정책 검색 | 재순위(rerank)를 붙인 일반 벡터 RAG | 41배 느린 GraphRAG 인덱싱 과투자 |
| 여러 문서에 걸친 멀티홉 단서·후보 발굴 | HippoRAG 2 패턴 또는 `graphrag-toolkit` `lexical-graph` | 순위 상한을 무시한 "빠짐없는 전수 목록" 기대 |
| 대규모 필터링 문서의 반복 수법·주제 요약 | SQL 선행 필터 + Microsoft GraphRAG(동적 선택) 또는 LightRAG | 필터 없는 전체 커뮤니티 보고서로 특정 연도·조건 요약 |
| 시간에 따라 사실이 바뀌는 에이전트 장기 메모리 | Zep / Graphiti(이중 시간 그래프) | 정적 GraphRAG에 덮어쓰기·전체 재인덱싱 반복 |
| 긴 단일 문서의 세부+흐름 검색(그래프 불필요) | RAPTOR(비그래프 재귀 요약 트리) | 개체 연결망이 필요 없는 매뉴얼에 무거운 KG 구축 |
| 이미 검증된 도메인 KG의 자연어 경로 탐색 | `BYOKG-RAG`(읽기 전용 IAM) 또는 OBDA(SPARQL→SQL) | 다회 LLM 호출 지연·비용 미측정 배포 |
| 운영 인력 최소화 + S3 문서 + 지원 7개 리전 | Bedrock KB GraphRAG(삭제 시 Neptune 그래프 별도 삭제) | 서울 리전 완결, 커스텀 온톨로지·사람 승인 요구 |
| 정확한 숫자 집계(`SUM`, `GROUP BY`)와 결산 보고 | 시맨틱 레이어(dbt MetricFlow) 또는 검증된 정형 SQL | 문서 추출 그래프나 GraphRAG에 건수·합계 위임 |

어느 도구를 고르든 **정형 조건 필터와 집계는 SQL·시맨틱 레이어·OBDA 정형 경로가 맡고, GraphRAG는 정형 필터로 좁혀진 문서 집합에서 숨은 근거와 후보를 찾는 데 쓰는 조합**이 가장 안정적입니다. 정형 축의 설계 원리와 AWS 카탈로그·시맨틱 레이어·온톨로지 구성은 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)와 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 이어서 확인할 수 있습니다.

## 참고문헌

*여러 장에서 재인용된 문헌은 처음 등장한 장에 한 번만 수록했습니다.*

### 1. 벡터 RAG의 두 한계와 GraphRAG의 큰 그림

- [All about Graph RAG](https://bits-bytes-nn.hashnode.dev/all-about-graph-rag) — 글쓴이 기존 초고, 2025
- [Graph Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2408.08921) — Peng et al. (Peking Univ., Zhejiang Univ., Ant Group), 2024
- [Retrieval-Augmented Generation with Graphs (GraphRAG)](https://arxiv.org/abs/2501.00309) — Han et al. (Michigan State Univ. 외), 2025

### 2. 지식 그래프와 Graph DB 기초: RDB vs 그래프 DB, LPG vs RDF

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al., ACM Computing Surveys, 2021
- [ISO/IEC 39075:2024 GQL](https://www.iso.org/standard/76120.html) — ISO/IEC, 2024
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO/IEC, 2023
- [Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview) — Google Cloud
- [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries) — Google Cloud
- [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) — W3C, 2026
- [Neo4j Cypher Manual, MATCH](https://neo4j.com/docs/cypher-manual/current/clauses/match/) — Neo4j
- [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/) — W3C, 2013

### 3. GraphRAG 설계 패턴 6가지와 LLM 추출 그래프의 세 결함

- [KGGen: Extracting Knowledge Graphs from Plain Text with Language Models](https://arxiv.org/abs/2502.09956) — Mo et al. (Stanford, Univ. of Toronto, FAR AI), NeurIPS 2025
- [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://arxiv.org/abs/2404.03868) — Zhang & Soh (NUS), EMNLP 2024
- [Are Large Language Models Effective Knowledge Graph Constructors? (v2)](https://arxiv.org/abs/2510.11297) — Chen et al. (A*STAR 외), 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Han et al. (Michigan State Univ. 외), KDD 2026
- [A Theory for Record Linkage](https://doi.org/10.1080/01621459.1969.10501049) — Fellegi & Sunter, 1969
- [A Survey of Blocking and Filtering Techniques for Entity Resolution](https://arxiv.org/abs/1905.06167) — Papadakis et al., 2019
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — Tsaneva et al. (WU Vienna, The Open Univ. 외), IP&M 2025
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013

### 4. 대표 GraphRAG 네 계열과 비그래프 트리 대안: 원리, 수식, 예제

- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) — Edge et al. (Microsoft), 2024
- [microsoft/graphrag README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md) — Microsoft, 2026
- [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/) — Microsoft Research, 2024
- [GraphRAG: Improving global search via dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) — Microsoft Research, 2024
- [LazyGraphRAG: Setting a new standard for quality and cost](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) — Microsoft Research, 2024
- [When will LazyGraphRAG arrive? (issue #1512)](https://github.com/microsoft/graphrag/issues/1512) — Microsoft, 2025
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473) — Traag et al. (Leiden Univ. CWTS), 2019
- [Fast unfolding of communities in large networks](https://arxiv.org/abs/0803.0476) — Blondel et al. (Louvain), 2008
- [Resolution limit in community detection](https://doi.org/10.1073/pnas.0605965104) — Fortunato & Barthélemy, PNAS 2007
- [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) — Guo et al. (HKU & BUPT), 2024
- [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) — GitHub
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Gutiérrez et al. (Ohio State Univ., Stanford Univ.), NeurIPS 2024
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) — Gutiérrez et al. (Ohio State Univ.), ICML 2025
- [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) — GitHub
- [An Analytical Comparison of Approaches to Personalizing PageRank](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf) — Haveliwala et al. (Stanford Univ.), 2003
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) — Rasmussen et al. (Zep AI), 2025
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) — Sarthi et al. (Stanford Univ.), ICLR 2024
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Fatemi et al. (Google Research), 2023

### 5. 통제 벤치마크가 밝힌 GraphRAG의 진짜 이점과 한계

- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiang et al. (Xiamen Univ., Hong Kong Polytechnic Univ.), ICLR 2026
- [Graph-R1: Towards Agentic GraphRAG Framework via End-to-end Reinforcement Learning](https://arxiv.org/abs/2507.21892) — Luo et al. (BUPT 외), ICML 2026
- [Think-on-Graph](https://arxiv.org/abs/2307.07697) — Sun et al. (IDEA Research), ICLR 2024
- [Microsoft GraphRAG Indexing Methods](https://microsoft.github.io/graphrag/index/methods/) — Microsoft, 2026

### 6. AWS GraphRAG 1: 관리형 Amazon Bedrock KB GraphRAG와 GraphRAG 보안 경계

- [Build a knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서
- [Create an Amazon Bedrock knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html) — AWS 문서
- [Announcing GA of Amazon Bedrock Knowledge Bases GraphRAG with Amazon Neptune Analytics](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/) — AWS 블로그
- [Vector indexing in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [How Neptune Graph Sessions work](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서

### 7. AWS GraphRAG 2: 오픈소스 `graphrag-toolkit` (`lexical-graph`와 `BYOKG-RAG`)

- [GitHub, awslabs/graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit) — GitHub
- [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx) — GitHub
- [graphrag-toolkit Extract and Build figure](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png) — GitHub
- [graphrag-toolkit Ontology-Guided Extraction](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx) — GitHub
- [graphrag-toolkit Versioned Updates](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx) — GitHub
- [BYOKG-RAG: Multi-Strategy Graph Retrieval for Knowledge Graph Question Answering](https://arxiv.org/abs/2507.04127) — Mavromatis et al., EMNLP 2025
- [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md) — GitHub
