---
layout: post
title: "지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지"
seo_title: "지식 그래프와 GraphRAG 완전 가이드: Graph DB·알고리즘·AWS 구현"
description: >-
  관계형 DB와 그래프 DB의 차이, LPG와 RDF 모델 및 Cypher·SPARQL·Gremlin 비교부터
  Microsoft GraphRAG·LightRAG·HippoRAG 2·Zep/Graphiti(및 트리 대안 RAPTOR)의 원리와 통제 벤치마크, AWS Bedrock KB GraphRAG와 graphrag-toolkit 구현까지 한 편에 정리합니다.
date: 2026-12-20 12:00:00
categories: ["Tech Guides", "Retrieval-Augmented-Generation"]
tags: ["Knowledge-Graph", "GraphRAG", "Retrieval-Augmented-Generation", "Graph-Database", "Amazon-Neptune", "Amazon-Bedrock"]
cover: /assets/images/retrieval-augmented-generation.jpg
use_math: true
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 2025년 4월 작성했던 [All about Graph RAG](https://bits-bytes-nn.hashnode.dev/all-about-graph-rag) 초고를 2026년 12월 기준 최신 연구와 코드 검증 결과로 전면 확장했습니다. 정형 데이터 중심의 네 가지 AI-Ready Data 축은 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)와 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 다룹니다.*

## TL;DR

- 일반 벡터 RAG는 문서를 여러 단계 건너뛰어 이어야 하는 멀티홉(multi-hop) 질문과 말뭉치 전체를 조망하는 전역(global) 요약 질문에서 한계가 뚜렷합니다. GraphRAG는 문서나 데이터에서 개체와 관계를 그래프(또는 요약 트리)로 구조화해 이 두 약점을 보완합니다.
- 그래프 DB는 관계형 DB의 다중 `JOIN` 대신 노드와 간선의 직접 연결(인덱스 없는 인접성)로 다중 홉 경로를 탐색합니다. 저장 모델은 개발자 친숙한 속성 그래프(LPG, GQL·Cypher·Gremlin)와 표준 어휘·추론·출처 관리에 강한 RDF(SPARQL, RDF 1.2 `{| ... |}`)로 나뉘며, 선택은 표현력보다 표준과 운영 도구 생태계가 좌우합니다.
- 문서에서 LLM으로 뽑은 지식 그래프에는 스키마 폭발, 그래프 단절($$F_{GC}$$), 정답 엔티티 누락(약 3분의 1) 세 가지 구조적 결함이 반복됩니다. 이를 실무에 쓰려면 엔티티 해소, 사실 단위 출처(PROV-O), 시간 버전 관리(이중 시간 그래프), 그리고 사람 검토 큐가 함께 필요합니다.
- 대표 GraphRAG 네 계열은 정적 문서 그래프 세 계열(Microsoft GraphRAG, LightRAG, HippoRAG 2)과 동적·이중 시간 에이전트 메모리 그래프(Zep / Graphiti)로 나뉘며, 그래프 없이 계층 요약 트리만 쓰는 RAPTOR는 별도 대안으로 비교합니다. 다만 검색 토큰 예산을 맞추고 LLM 판정자의 순서 편향을 보정하면 벡터 RAG와의 격차가 크게 줄어들며, 집계와 빠짐없는 목록은 여전히 정형 엔진(SQL·시맨틱 레이어)에 맡겨야 합니다.
- AWS에서 GraphRAG를 구현할 때는 운영을 최소화한 관리형 Bedrock KB GraphRAG(설정 고정, 서울 미지원, 삭제 시 고아 그래프 과금 주의)와 문장 단위 3계층 모델·버전 관리를 제공하는 오픈 소스 `graphrag-toolkit`(`lexical-graph` v3.21.1, `BYOKG-RAG` v3.21.0) 가운데 요구사항에 맞춰 고릅니다.

*읽는 길잡이: Graph DB와 지식 그래프를 처음 정리하는 분은 1~2장에서 RDB vs Graph DB, LPG vs RDF, 세 질의 언어(Cypher·SPARQL·Gremlin) 비교부터 익히면 됩니다. 알고리즘 선택이 목적이라면 4장의 비교 표와 5장의 통제 벤치마크를, AWS 환경 구축이 목적이라면 6~7장의 Bedrock KB GraphRAG와 `graphrag-toolkit` 코드 해부를 바로 보아도 됩니다.*

## 1. 지식 그래프와 GraphRAG의 필요성: 벡터 RAG의 두 한계

기업 문서에 벡터 RAG(문서를 작은 청크로 잘라 임베딩 유사도 상위 $$k$$개를 찾는 방식)를 붙여 운영해 보면 두 가지 질문 앞에서 자주 벽에 부딪힙니다.

1. **징검다리(멀티홉) 질문:** "청구 `CL00044`와 같은 정비업체·손해사정인이 얽힌 다른 사건에서 공통으로 등장한 부품 교체 관행은?"처럼 문서 A에서 단서를 얻어 문서 B로, 다시 문서 C로 건너뛰어야 하는 질문에서는 최종 근거 문서가 애초 질문과 단어·의미 유사도가 낮아 상위 $$k$$ 벡터 검색에 잘 걸리지 않습니다.
2. **말뭉치 전체(전역) 요약 질문:** "올해 사기 의심 손해사정 메모 1,000건에서 반복되는 수법은?"처럼 문서 묶음 전체를 내려다봐야 하는 질문에 상위 10개 청크만 꺼내면 숲을 보지 못하고, 매 질문마다 문서 전체를 LLM에 넣자니 토큰 비용과 지연이 감당되지 않습니다.

**GraphRAG**(그래프나 트리로 검색 단위와 경로를 미리 구조화해 두는 RAG 기법 전반, 서베이 [Peng et al., 2024](https://arxiv.org/abs/2408.08921); [Han et al., 2025](https://arxiv.org/abs/2501.00309))는 문서 속 개체(entity)와 관계(relationship), 혹은 계층 요약을 미리 그래프 형태로 묶어 두고 질문 시 구조적 경로를 따라 근거를 모읍니다.

다만 GraphRAG를 제대로 설계하려면 두 가지를 먼저 분리해야 합니다. 첫째, 바탕이 되는 **지식 그래프와 Graph DB의 모델(LPG vs RDF)**을 이해해야 저장소와 질의 언어 선택에서 시행착오를 줄일 수 있습니다. 둘째, [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서 세운 기준대로 **테이블에서 매핑한 검증된 지식 그래프**와 **문서에서 LLM이 추출한 미검증 지식 그래프**의 경계를 분명히 나눠야 합니다. 이 글 전체에서도 파트 1·2와 동일한 자동차 보험사 예제(청구 `CL00044`, 정비업체 `S07` 대성모터스 7호점, 손해사정인 `AJ03`)를 이어서 사용합니다.

## 2. 지식 그래프와 Graph DB 101: RDB vs 그래프 DB, LPG vs RDF

지식 그래프(Knowledge Graph)는 현실 세계의 개체(노드, 정점)와 개체 사이의 관계(간선, 엣지)를 그래프 구조로 표현해 저장하고 질의하는 지식 표현 방식입니다([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). 먼저 왜 관계형 DB 대신 그래프 DB를 쓰는지, 그리고 그래프 DB의 두 양대 모델이 어떻게 다른지 같은 보험 청구 `CL00044` 하나로 나란히 비교해 보겠습니다.

<a href="/assets/images/kg-graphdb-101.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 같은 보험 청구 CL00044를 관계형 DB(테이블+JOIN), 속성 그래프(LPG), RDF 1.2 트리플 그래프로 표현한 3단 비교. 데이터 모델에 따라 관계 속성 표현과 표준 질의어가 달라집니다">
  <img src="/assets/images/kg-graphdb-101.png" alt="같은 자동차 보험 청구 CL00044를 1. 관계형 DB(claim, repair_shop, adjuster 테이블과 외래 키 조인), 2. 속성 그래프 LPG(:Claim, :RepairShop, :Adjuster 노드와 속성 달린 :REPAIRED_AT, :HANDLED_BY 간선), 3. RDF 트리플 그래프(주어-술어-목적어 트리플과 RDF 1.2 주석 문법 및 네임드 그래프) 세 모델로 나란히 비교한 Excalidraw 도식." />
</a>

### 관계형 DB(RDB) vs 그래프 DB: 언제 그래프 DB가 유리한가

관계형 DB는 고정된 스키마의 행과 열에 데이터를 저장하고, 관계를 조회할 때마다 외래 키 인덱스를 탐색해 `JOIN` 연산을 계산합니다. 1~2단계 조인이나 수백만 행의 집합 집계(`SUM`, `GROUP BY`)에는 관계형 DB와 컬럼형 웨어하우스가 훨씬 빠르고 정확합니다.

반면 "청구 A → 같은 정비업체 → 다른 청구 B → 같은 손해사정인 → 같은 견인 업체 → 연결된 병원"처럼 탐색 깊이가 미리 정해지지 않은 다중 홉(multi-hop) 관계 질의에서는 관계형 DB의 자기 조인(self-join)과 중간 결과 크기가 홉 수에 따라 급격히 불어납니다. 네이티브 그래프 DB는 노드마다 인접 간선의 물리적 포인터를 직접 들고 있어(인덱스 없는 인접성, index-free adjacency) 전체 테이블 크기가 커져도 출발 노드 주변 이웃만 따라가며 탐색할 수 있고, 새 관계 유형이나 속성을 추가할 때도 테이블 스키마를 뜯어고치지 않아도 됩니다.

| 비교 항목 | 관계형 DB / 웨어하우스 | 그래프 DB (LPG / RDF) |
|---|---|---|
| **핵심 강점** | 대용량 집합 집계(`SUM`, `GROUP BY`), 정형 트랜잭션 | 가변 깊이 다중 홉 탐색, 경로·연결성·커뮤니티 분석 |
| **관계 표현** | 외래 키 + 실행 시점 `JOIN` 계산 | 일급 객체인 간선(Edge)으로 직접 저장 |
| **스키마 유연성** | 엄격한 사전 DDL 변경 필요 | 노드·간선 유형과 속성 유연하게 확장 |
| **주의할 용도** | 가변 홉 순환 경로 탐색, 비정형 개체망 | 전사 재무 결산 `SUM`·`GROUP BY` 집계 대체 |

### LPG(속성 그래프) vs RDF(트리플 그래프)

그래프 DB 시장은 **속성 그래프(Labeled Property Graph, LPG)**와 **RDF(Resource Description Framework)** 두 진영으로 나뉩니다.

- **속성 그래프(LPG):** 노드와 엣지 양쪽에 라벨과 키-값 속성을 자유롭게 붙입니다. Neo4j, Amazon Neptune 속성 그래프, Google Spanner Graph, Microsoft Fabric 그래프가 이 모델을 씁니다. 질의 표준은 2024년 제정된 전용 그래프 질의어 **GQL**([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html))과 기존 SQL 안에서 그래프 패턴을 찾는 **SQL/PGQ**([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html))로 정리됐습니다([Spanner Graph](https://cloud.google.com/spanner/docs/graph/overview), [Spanner `GRAPH_TABLE`](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries)).
- **RDF 트리플 그래프:** 모든 사실을 `(주어, 술어, 목적어)` 트리플과 전역 고유 식별자(IRI)로 적습니다. 트리플 묶음에 이름을 붙이는 네임드 그래프(named graph)로 출처를 격리하기 좋고, OWL 추론·SHACL 제약 검증·SKOS 용어집·PROV-O 출처 표준이 그대로 올라갑니다. 기존 RDF 1.1에서는 간선에 입고일 같은 메타데이터를 붙이려면 트리플 네 개로 풀어 써야 했지만, RDF 1.2 핵심 명세(후보 권고안)와 작업 초안인 **RDF 1.2 Turtle**([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/))의 `{| … |}` 주석 문법으로 한 줄에 단언과 메타데이터를 함께 적을 수 있습니다.

Hogan 등(2021)이 정리했듯 두 모델은 정보 손실 없이 상호 변환할 수 있으므로([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)), 선택 기준은 이론적 표현력이 아니라 생태계입니다. 다조직 표준 어휘·OWL 추론·SHACL 검증·문장 단위 출처가 중요하면 RDF를, 개발자에게 친숙한 경로 순회와 그래프 알고리즘·앱 통합이 중요하면 LPG를 고릅니다.

### 같은 질문(Q2)으로 비교하는 세 가지 그래프 질의어: Cypher vs SPARQL vs Gremlin

"기준 청구 `CL00044`와 같은 정비업체·손해사정인을 공유하고 접수일이 `2025-01-14 ~ 2027-01-14` 사이인 다른 청구 찾기"를 세 대표 그래프 질의어로 나란히 써 보면 문법 감각이 바로 잡힙니다.

**1) Cypher / openCypher (LPG 선언형 패턴 매칭, [Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/clauses/match/)):** ASCII 화살표로 노드와 간선을 그리듯 선언합니다.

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

**2) SPARQL 1.1 (RDF 선언형 트리플 매칭, [W3C SPARQL 1.1](https://www.w3.org/TR/sparql11-query/)):** 접두어와 트리플 패턴으로 일치하는 변수를 묶습니다.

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

**3) Apache TinkerPop Gremlin (LPG 명령형 순회):** 출발 정점에서 단계별 순회 메서드를 체인으로 연결합니다. Gremlin의 `inside(a, b)`는 양 끝을 제외하므로 양 끝 날짜를 모두 포함하려면 `P.gte(...).and(P.lte(...))`를 씁니다(아래는 ISO-8601 문자열 속성 기준이며, 네이티브 `datetime(...)` 타입 속성으로 저장했다면 날짜 리터럴 비교를 사용합니다).

```groovy
g.V().has('Claim', 'claim_id', 'CL00044').as('c0')
  .out('REPAIRED_AT').in('REPAIRED_AT').where(neq('c0')).as('other')
  .out('HANDLED_BY').in('HANDLED_BY').where(eq('c0'))
  .select('other')
  .has('report_date', P.gte('2025-01-14').and(P.lte('2027-01-14')))
  .valueMap('claim_id', 'report_date')
```

### AWS와 주요 클라우드 그래프 엔진 비교

| 엔진 | 지원 모델 | 지원 질의어 | 내장 벡터 검색 / 알고리즘 | 주 용도 |
|---|---|---|---|---|
| **Amazon Neptune Database** | LPG + RDF (교차 질의 불가) | openCypher, Gremlin, SPARQL 1.1 | 벡터 인덱스 문서 기재 없음 | 표준 온톨로지(RDF)·트랜잭션 그래프(COA 저장소) |
| **Amazon Neptune Analytics** | LPG (RDF 파일 로드 후 openCypher) | openCypher | 그래프당 1개 고정 차원 벡터 인덱스 + 인메모리 그래프 알고리즘 | Bedrock KB GraphRAG, AWS Context, 대규모 그래프 분석 |
| **Neo4j Aura / Enterprise** | LPG | Cypher (GQL 호환 확장) | 벡터·전문 검색 인덱스 + GDS 알고리즘 라이브러리 | 애플리케이션 그래프, RAG 통합, 시각화 |
| **Google Spanner Graph** | LPG (관계형 테이블 위 투영) | GQL + SQL/PGQ (`GRAPH_TABLE`) | Spanner 벡터 검색 연동 | 글로벌 분산 SQL과 그래프 패턴 결합 |

*(Amazon Neptune의 네 가지 물리 제약과 Graph Sessions 과금 구조는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)의 4장에서 상세히 다룹니다.)*

## 3. GraphRAG 설계 패턴 5가지와 LLM 추출 지식 그래프의 세 결함

실제 서비스에 GraphRAG를 도입할 때는 단일 알고리즘보다 "문서와 그래프를 어떻게 엮을 것인가"라는 **일반 설계 패턴**부터 고르게 됩니다.

### 실무에서 쓰이는 GraphRAG 설계 패턴 5가지

1. **엔티티 연결 기반 지역 확장(Local Entity-Neighborhood):** 질문에서 개체를 추출하거나 벡터로 시드 노드를 찾은 뒤 1~2홉 이웃 개체·관계·원문 청크를 모아 답변합니다(Microsoft GraphRAG Local, LightRAG Low-level).
2. **계층 커뮤니티 요약(Hierarchical Community Summarization):** 그래프의 밀집 군집(Leiden 등)마다 요약 보고서를 미리 작성해 두고 전역 질문 시 map-reduce로 종합합니다(Microsoft GraphRAG Global).
3. **재귀 요약 트리(Recursive Summary Tree, 비그래프 대안):** 엔티티 추출 없이 청크를 임베딩 군집화해 추상화 트리를 쌓고, 질의 시 모든 층의 요약을 함께 벡터 검색합니다(RAPTOR).
4. **그래프 확산 순위화(Graph Diffusion / PPR):** 개체와 문단 노드를 한 그래프에 두고 개인화 PageRank(PPR)로 여러 홉에 걸쳐 관련도를 퍼뜨려 문단 순위를 매깁니다(HippoRAG 2).
5. **기존·동적 지식 그래프 탐색(BYOKG / Temporal KG):** 이미 검증된 테이블 매핑 지식 그래프에 Cypher·SPARQL이나 에이전트 경로 탐색을 실행하거나(OBDA, AWS `BYOKG-RAG`), 시간에 따라 변하는 에이전트 메모리를 이중 시간 그래프로 관리합니다(Zep / Graphiti).

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 같은 보험 데이터에서 테이블 매핑(왼쪽, 검증됨)과 문서 추출(오른쪽, 미검증) 두 경로로 그래프를 만드는 구조. 문서 추출 그래프는 출처와 검토 큐를 거쳐야 신뢰 가능한 지식으로 승격됩니다">
  <img src="/assets/images/kg-two-routes.png" alt="테이블 R2RML 매핑으로 graph/mapped를 만드는 왼쪽 경로와 손해사정 메모에서 규칙·LLM으로 엔티티를 추출해 출처와 함께 graph/extracted를 만들고 사람 검토 큐로 원본 테이블을 보완하는 오른쪽 경로를 비교한 Excalidraw 도식." />
</a>

### 문서에서 LLM으로 뽑은 지식 그래프의 세 가지 구조적 결함

앞의 패턴 1·2·4처럼 비정형 문서에서 LLM이 직접 지식 그래프를 추출할 때, 최근 실증 연구들은 세 가지 결함이 모델 크기를 키워도 반복된다고 보고합니다.

#### 결함 1. 스키마 폭발(Schema Explosion)

고정 스키마 없이 추출하면 LLM이 문장마다 새 관계 이름을 지어내고, 거대한 스키마를 통째로 프롬프트에 넣으면 컨텍스트가 넘칩니다([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)). 100만 자 소설에 Microsoft GraphRAG 추출기를 돌렸더니 관계 981개 가운데 고유 관계 유형이 966개였고, 정상 형식 트리플은 100개 중 0개(OpenIE 55개, KGGen 98개)였습니다([Mo et al., 2025](https://arxiv.org/abs/2502.09956)).

KGGen(NeurIPS 2025)은 임베딩 군집화와 LLM 병합으로 중복 엔티티를 22.4% 줄였지만 해소 단계 토큰(315만)이 추출 단계(222만)보다 더 들었습니다. 같은 논문의 100편 기사 기반 MINE-1 평가에서도 추출 모델에 따라 29%p(Claude 3.5 Sonnet 73% vs Gemini 2.0 Flash 44%), 같은 GPT-4o에서도 방식에 따라 36%p(KGGen 66% vs GraphRAG 48% vs OpenIE 30%) 벌어졌습니다([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). EDC(EMNLP 2024)는 추출한 술어를 자연어로 정의한 뒤 목표 스키마에 정규화해 WebNLG 관계 유형을 529개에서 200개로 압축(사람 정밀도 0.956 vs CESI 0.724)했지만 엔티티 중복 해소는 별도 과제로 남습니다([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)).

#### 결함 2. 그래프 단절(Fragmentation, $$F_{GC}$$)

Chen 등(A*STAR 등, 2026 v2)은 그래프가 얼마나 하나로 이어져 있는지 가장 큰 약연결 요소(giant weakly connected component)의 비율 $$F_{GC}$$로 측정했습니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297)).

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

여기서 $$V$$는 전체 노드 집합, $$C_{\max}$$는 간선 방향을 무시했을 때 가장 크게 하나로 이어진 덩어리입니다. 예를 들어 노드 1,000개짜리 청구 그래프에서 $$F_{GC} = 0.15$$라면 나머지 850개 노드에서 출발한 탐색은 주 덩어리에 영영 닿지 못합니다. (단, `"it"` 같은 허브 노드가 값을 인위적으로 끌어올릴 수 있어 단독 지표로 쓰지 않습니다.)

아동 정신 건강 논문 17편을 GPT-4o와 2026년 최신 모델들로 추출한 결과([Chen et al., 2026](https://arxiv.org/abs/2510.11297) v2)를 보면 역설적인 현상이 나타납니다.

| 추출 모델 (v2) | 초기 추출 $$F_{GC}$$ | 복합 노드 분할 후 | 분할 + 상위 개념 추상화 후 |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

5점 척도 개별 트리플 의미 정확도가 가장 높았던 GPT-5.4(4.83/5점)의 그래프가 오히려 가장 심하게 조각나 있었습니다(0.004). 문장에 충실하게 구체적 명사구를 노드로 삼을수록 노드 이름이 서로 겹치지 않기 때문입니다. 복합 노드 분할과 상위 개념 추상화 후처리 없이는 멀티홉 그래프가 만들어지지 않습니다.

#### 결함 3. 정답 엔티티 누락

Han 등(Michigan State Univ. 등, KDD 2026 v4)이 LlamaIndex KG 추출기로 만든 그래프를 조사한 결과, 정답에 필요한 엔티티가 HotPotQA에서 65.8%, NQ에서 65.5%만 그래프에 들어 있었습니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)). 정답 엔티티의 약 3분의 1이 추출 단계에서 사라졌고, 그래프에 없는 사실은 아무리 정교한 탐색 알고리즘을 돌려도 찾지 못합니다.

### 운영 품질을 지키는 세 장치: 엔티티 해소, 출처, 이중 시간 그래프

1. **엔티티 해소(Entity Resolution)와 검토 큐:** 문자열 정확 일치(Microsoft GraphRAG·LightRAG 기본)는 띄어쓰기 하나만 달라도 노드가 갈라지고, 임베딩+LLM 병합(KGGen·Graphiti)은 비용이 크고 또 하나의 확률적 경계를 만듭니다. 사내 마스터 테이블(`repair_shop`)이 있다면 기존 마스터 ID에 직접 연결(엔티티 연결)하고, 기존 온톨로지 추출기(SCICERO)와 LLM의 판정이 엇갈린 트리플(전체 13% 미만)만 사람 검토 큐로 보내는 방식이 가장 안정적입니다(F1 82% 모의·79% 박사 평가자, [Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167); [Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)).
2. **사실 단위 출처(Provenance):** 추출 트리플을 검증된 데이터와 분리된 네임드 그래프나 출처 속성([PROV-O](https://www.w3.org/TR/prov-o/))으로 관리해 원문 문장까지 역추적할 수 있어야 합니다.
3. **이중 시간(Bi-temporal) 버전 관리:** 계약이나 담당자처럼 시간에 따라 변하는 사실은 덮어쓰지 않고 유효 시간과 기록 시간을 분리해 옛 엣지를 닫아야 합니다(구체적 구현은 뒤의 Zep / Graphiti 절에서 자세히 다룹니다).

## 4. 대표 GraphRAG 네 계열과 비그래프 트리 대안, 핵심 수식

대표적인 GraphRAG 아키텍처는 크게 **정적 문서 말뭉치를 인덱싱하는 세 계열(Microsoft GraphRAG, LightRAG, HippoRAG 2)**과 **대화·업무 상태가 계속 바뀌는 에이전트 장기 메모리를 다루는 동적·이중 시간 계열(Zep / Graphiti)** 네 가지로 나눌 수 있습니다. 여기에 그래프를 만들지 않고 계층 요약 트리만으로 전역·세부 검색을 푸는 **RAPTOR**를 비그래프 대안으로 별도 비교합니다.

이들은 모두 인덱스를 LLM으로 구축하는 미검증 추출이고 질의 시점 경계가 최종 답변 뒤에 놓입니다. 네 계열의 차이는 ① **인덱싱·갱신 시 무엇을 미리 계산하는가**, ② **검색 단계에서 LLM을 몇 번 부르는가**, ③ **시간에 따른 사실 변경을 어떻게 다루는가** 세 기준에서 드러납니다.

### 4.1 Microsoft GraphRAG: 전역 요약과 계층 Leiden 커뮤니티 보고서

Microsoft GraphRAG([Edge et al., 2024](https://arxiv.org/abs/2404.16130); 공식 저장소는 2026년 8월부터 유지보수 모드 전환, [README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md); 상세 논문 리뷰는 [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](/paper-reviews/retrieval-augmented-generation/2024/04/24/from-local-to-global-a-graph-rag-approach-to-query-focused-summarization.html))는 전역 요약 질문에 답하기 위해 그래프 커뮤니티마다 계층 요약 보고서를 미리 작성합니다.

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Microsoft GraphRAG의 인덱싱(보라색)과 질의(초록색) 파이프라인. 엔티티·관계 추출과 계층 Leiden 커뮤니티 보고서를 미리 만든 뒤, 질의 시 보고서에서 부분 답을 모아 전역 답을 합성합니다">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG 논문 Figure 1 파이프라인 도식. Indexing Time은 Source Documents에서 Text Chunks, Element Instances, Element Summaries를 거쳐 Graph Communities와 Community Summaries를 생성하고, Query Time은 Community Summaries에서 Community Answers와 Global Answer를 만든다." />
</a>

*그림: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)(2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

- **인덱싱 8단계:** 600토큰 청크(100토큰 겹침) → 엔티티·관계 추출 → 글리닝(누락 재질문) → 문자열 정확 일치 병합 → 요소별 요약 → 계층 Leiden 커뮤니티 탐지(C0~C3) → 상향식 커뮤니티 보고서 작성 → 임베딩.
- **질의 3모드:** Global Search는 한 층의 보고서를 묶음으로 나눠 map LLM 호출(0~100 도움 점수) 뒤 reduce로 합칩니다(100만 토큰 Podcast 말뭉치에서 원문 전체 map-reduce 101만 토큰 대비 C0는 2.7만 토큰으로 97% 이상 절감, C3는 74.6만 토큰). Local Search는 상위 엔티티 이웃·보고서를 결정론적으로 모아 LLM을 1회 부릅니다. DRIFT는 보고서에서 후속 질문을 뽑아 Local Search를 반복합니다([DRIFT 소개](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)).
- **비용 절감 변형:** [동적 커뮤니티 선택](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/)은 뿌리부터 관련도(0~5점)로 무관 가지를 잘라 AP 50문항에서 C1 비용을 77% 줄였고, [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)는 명사구 공출현으로 인덱싱 LLM 호출을 없앴으나 2026년 12월 기준 비공개입니다([issue #1512](https://github.com/microsoft/graphrag/issues/1512)). 원논문의 포괄성 승률(Podcast 72~83%, News 72~80%, 말뭉치당 LLM 생성 125문항)은 단순 사실 조회를 제외하고 LLM 판정자로 측정한 결과이며, 원문 전체 map-reduce와 대등하므로 가장 뚜렷한 이점은 전역 요약 시 질의 토큰 절감입니다.

### 4.2 LightRAG: 경량 이중 키워드와 증분 갱신

LightRAG([HKU & BUPT, 2024](https://arxiv.org/abs/2410.05779); 상세 논문 리뷰는 [LightRAG: Simple and Fast Retrieval-Augmented Generation](/paper-reviews/retrieval-augmented-generation/2024/10/08/lightrag-simple-and-fast-retrieval-augmented-generation.html))는 무거운 커뮤니티 보고서를 없애고 엔티티·관계마다 검색용 키-값 프로필을 붙입니다.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: LightRAG 공식 아키텍처(Figure 1). 왼쪽 그래프 기반 키-값 프로필 인덱싱과 오른쪽 저수준(구체 엔티티)·고수준(주제) 이중 키워드 검색 구조입니다">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG 논문 Figure 1 도식. 왼쪽 Graph-based Text Indexing은 중복 제거와 LLM 프로필링으로 Index Graph를 구축하고, 오른쪽 Dual-level Retrieval Paradigm은 저수준·고수준 키워드로 엔티티·관계·원문을 함께 검색한다." />
</a>

*그림: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)(2024), 공식 저장소 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) Figure 1 이미지. [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

질의 시 LLM 1회 호출로 저수준(구체 개체)과 고수준(광범위 주제) 키워드를 뽑아 엔티티·관계 벡터와 1홉 이웃·원문 청크를 모은 뒤 답변을 생성합니다. 새 문서 추가 시 전체 커뮤니티를 다시 묶지 않고 그래프 합집합으로 갱신하지만, 누적된 설명을 합칠 때 LLM 요약을 다시 호출하므로([operate.py](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py)) 증분 적재도 확률적입니다. UltraDomain 4개 세트(각 125문항, GPT-4o-mini 생성·판정)에서 Microsoft GraphRAG 대비 전체 승률은 49.6~54.8%로 대체로 대등했습니다.

### 4.3 HippoRAG 2: 개인화 PageRank(PPR) 기반 멀티홉 문단 확산

HippoRAG 계열은 멀티홉 검색에서 LLM을 여러 번 반복 호출하는 대신, 추출 그래프 위에서 **개인화 PageRank(PPR)**를 한 번 계산해 문단 순위를 매깁니다. 비유하면 질문의 핵심 개념 노드에 잉크를 붓고 간선을 따라 퍼뜨리되 매 단계 50% 확률로 출발 개념으로 되돌려, 여러 핵심 개념과 촘촘히 이어진 문단에 가장 진한 잉크가 모이게 하는 원리입니다.

선행 연구인 **HippoRAG 1**([Ohio State Univ., NeurIPS 2024](https://arxiv.org/abs/2405.14831))은 OpenIE 구(phrase) 그래프와 동의어 임베딩 간선을 만들고, 질의 NER로 뽑은 매칭 구 $$i$$에만 역문서빈도 시드 가중치 $$s_i = \lvert D_i \rvert^{-1}$$($$D_i$$는 구 $$i$$가 등장한 문단 집합)를 준 뒤 PPR 정상 벡터 $$\vec{n}'$$를 구-문단 인접 행렬 $$\mathbf{C}$$로 문단에 투영($$\vec{d} = \vec{n}'\mathbf{C}$$)했습니다. MuSiQue·2Wiki·HotpotQA 평균 R@5 72.9(ColBERTv2 65.6)로 가능성을 보였지만 오류의 76%가 질의 NER(48%)과 OpenIE(28%)에서 나왔습니다.

**HippoRAG 2**([ICML 2025](https://arxiv.org/abs/2502.14802))는 두 가지를 근본적으로 바꿨습니다. 첫째, 문단 노드 자체를 그래프에 넣어(`contains` 간선) 구 노드와 문단 노드가 같은 PPR 공간에서 상호 확산하게 했습니다. 둘째, 실패가 잦던 질의 NER을 없애고 임베딩 기반 질의-트리플 검색(상위 5개) 뒤 인식 메모리(recognition memory) LLM 필터를 1회만 거칩니다(살아남은 트리플이 없으면 밀집 벡터 검색으로 폴백).

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: HippoRAG 2 공식 방법론 도식(Figure 1). 오프라인에서 OpenIE 트리플·동의어 간선·문단 노드를 통합 그래프에 넣고, 온라인에서 질의-트리플 검색과 인식 메모리 필터를 거쳐 PPR로 문단 순위를 매깁니다">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 공식 방법론 Figure 1 도식. Offline Indexing은 문단에서 OpenIE 트리플·동의어 간선·문단 노드를 구축하고, Online Retrieval & QA는 트리플·문단 검색 뒤 recognition memory 필터, 시드 가중치 부여, PPR 그래프 탐색을 거쳐 답변을 생성한다." />
</a>

*그림: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802)(ICML 2025), 공식 저장소 [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) 방법론 도식. [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

구 시드는 필터를 통과한 트리플 유사도의 평균을, 모든 문단 노드는 밀집 유사도의 0.05 사전 가중치를 받습니다($$T'_p = \emptyset$$이면 $$r_p = 0$$).

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

여기서 $$r_p$$는 구 노드 $$p$$의 시드 가중치, $$r_d$$는 문단 노드 $$d$$의 시드 가중치, $$T'_p$$는 필터를 통과해 $$p$$를 포함하는 트리플 집합, $$q$$는 질문, $$\hat{\sigma}(q, t)$$와 $$\hat{\sigma}(q, d)$$는 최소-최대(min-max) 정규화된 밀집 유사도입니다. Llama-3.3-70B-Instruct + NV-Embed-v2 기준 6개 벤치마크 평균 QA F1 59.8(NV-Embed-v2 단독 57.0)이었으며 긴 단일 문서 NarrativeQA에서는 25.9 vs 25.7로 비슷했습니다.

### 4.4 Zep / Graphiti: 동적·이중 시간 에이전트 메모리 그래프

앞의 세 계열(Microsoft GraphRAG, LightRAG, HippoRAG 2)은 모두 **정적 문서 말뭉치**를 전제로 합니다. 하지만 고객 상담 이력이나 보험 청구 심사 과정처럼 "담당 손해사정인이 김 씨에서 박 씨로 바뀌었다", "무면허 의심이 최종 확인 결과 유효 면허로 정정됐다"처럼 **시간에 따라 사실이 계속 바뀌는 에이전트 메모리**에서는 정적 그래프가 옛 사실과 새 사실을 충돌시키거나 전체 재인덱싱을 강요합니다.

**Zep**과 오픈 소스 엔진 **Graphiti**([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956); 상세 논문 리뷰는 [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](/paper-reviews/retrieval-augmented-generation/2025/01/20/zep-a-temporal-knowledge-graph-architecture-for-agent-memory.html))는 이 문제를 **3계층 동적 지식 그래프**와 **이중 시간(bi-temporal) 모델**로 풉니다.

- **3계층 서브그래프($$\mathcal{G}_e, \mathcal{G}_s, \mathcal{G}_c$$):** 원문 대화·JSON 이벤트를 비손실로 보존하는 **에피소드 서브그래프($$\mathcal{G}_e$$)**, 에피소드에서 추출·해소한 개체와 관계를 담는 **시맨틱 엔티티 서브그래프($$\mathcal{G}_s$$)**, 그리고 라벨 전파(label propagation)로 전체 재군집화 없이 점진적으로 갱신되는 **커뮤니티 서브그래프($$\mathcal{G}_c$$)** 세 층으로 나뉩니다.
- **이중 시간 모델($$T$$ vs $$T'$$)과 비손실 엣지 무효화:** 모든 관계 엣지에 현실 세계의 유효 기간인 **사건 타임라인 $$T$$**(`t_valid`, `t_invalid`)과 시스템 기록 시각인 **트랜잭션 타임라인 $$T'$$**(`t'_created`, `t'_expired`)을 따로 저장합니다. 기준 시각 $$t_{\text{ref}}$$로 "어제", "지난달" 같은 상대 표현을 절대 날짜로 풀고, 새 에피소드가 기존 엣지와 모순된다고 LLM이 판정하면 옛 엣지를 삭제하지 않고 `t_invalid`를 찍어 닫습니다. 덕분에 "3월 1일 시점의 담당자" 같은 과거 시점 조회와 감사 추적이 가능합니다.
- **기본 검색 경로의 낮은 LLM 의존도:** 질의 시에는 임베딩 코사인 유사도, BM25 전문 검색, 그래프 BFS 이웃 탐색 세 경로를 병렬로 돌린 뒤 RRF·MMR·에피소드 언급·노드 거리나 비생성형 인코더(논문 실험 기준 `BGE-m3`)로 재순위합니다. 이 기본 경로에서는 생성형 LLM을 부르지 않아 지연이 짧고 구축 단계(추출·모순 탐지)에 LLM 호출을 집중하지만, 선택형 LLM 교차 인코더(cross-encoder) 재순위화를 켜면 후보별 LLM 호출 비용이 추가됩니다.
- **실증 벤치마크와 주의점:** DMR(Deep Memory Retrieval)에서 Zep은 94.8%(MemGPT 93.4%, `gpt-4-turbo`)를 기록했고, 장기 대화 벤치마크 LongMemEval에서는 전체 컨텍스트 기준선 대비 정확도를 `gpt-4o-mini` 55.4%→63.8%(상대 +15.2%), `gpt-4o` 60.2%→71.2%(표 산술 +18.3%, 논문 본문 표기 +18.5%)로 끌어올리면서 응답 지연을 약 90% 줄이고 평균 컨텍스트 토큰을 115,000개에서 1,600개로 압축했습니다. 다만 단일 세션 대화를 회상하는 `single-session-assistant` 유형(두 모델 모두)과 `gpt-4o-mini`의 `knowledge-update`(76.9%→74.4%)에서는 전체 컨텍스트보다 약해, 짧은 단일 문맥보다는 시간이 흐르며 사실이 갱신되는 장기·다중 세션 환경에 적합합니다.

### 4.5 그래프 없는 계층 트리 대안: RAPTOR

**RAPTOR**([Stanford Univ., ICLR 2024](https://arxiv.org/abs/2401.18059); 상세 논문 리뷰는 [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](/paper-reviews/retrieval-augmented-generation/2024/01/31/raptor-recursive-abstractive-processing-for-tree-organized-retrieval.html))는 GraphRAG 비교표에 자주 함께 오르지만 엄밀히는 **개체-관계 그래프를 전혀 만들지 않는 계층 요약 트리 대안**입니다. 약 100토큰 청크를 SBERT 임베딩 → UMAP 차원 축소 → GMM 소프트 군집화 → 재귀 LLM 요약으로 상향식 트리를 쌓고, 질의 시 트리의 모든 층을 한꺼번에 펼쳐 코사인 유사도로 검색합니다(검색 단계 LLM 호출 0회).

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 그래프 없는 계층 트리 대안인 RAPTOR의 구축 과정(Figure 1). 원문 청크를 소프트 군집화·요약해 상향식 트리를 만들고, 질의 시 모든 층을 펼쳐 벡터 유사도로 검색합니다">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR 논문 Figure 1 도식. 왼쪽에 잎 노드에서 뿌리 노드로 이어지는 계층 요약 트리가, 가운데에 임베딩 군집화와 LLM 요약 반복 루프가, 오른쪽에 단일 트리 노드의 구성(인덱스 #8, 자식 노드 2·3, 요약 텍스트, 텍스트 임베딩 벡터)이 표시돼 있다." />
</a>

*그림: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)(ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

긴 단일 문서나 책처럼 개체 연결망보다 "세부 문단과 장·절 요약의 동시 검색"이 중요할 때 그래프 추출 비용 없이 쓸 수 있는 가벼운 대안입니다. 다만 자주 인용되는 "QuALITY +20%p(+20.3%p)"는 GPT-4 RAPTOR(82.6%)를 구형 DeBERTaV3 기반 CoLISA(62.3%)와 비교한 수치이며, 같은 GPT-3 리더를 쓰면 RAPTOR 62.4% vs DPR 60.4% vs BM25 57.3%였고 모든 실험이 단일 문서 QA였습니다.

### 공통 수학 토대와 구조적 한계

앞의 그래프 알고리즘들은 공통된 수학 토대의 한계도 그대로 물려받습니다.

- **Leiden 모듈성과 해상도 한계:** Leiden([2019](https://arxiv.org/abs/1810.08473))은 Louvain([2008](https://arxiv.org/abs/0803.0476))의 단절 커뮤니티 문제를 고치며 모듈성 $$Q$$를 최대화합니다([Microsoft GraphRAG](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26)는 $$\gamma = 1$$).

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

  여기서 $$A_{ij}$$는 노드 $$i$$와 $$j$$ 사이의 간선 가중치, $$k_i$$와 $$k_j$$는 각각 노드 $$i$$와 $$j$$의 가중 차수(인접 간선 가중치 합), $$m$$은 그래프 전체 간선 가중치 합, $$c_i$$와 $$c_j$$는 각 노드가 속한 커뮤니티 ID, $$\delta(c_i, c_j)$$는 $$c_i = c_j$$이면 1(아니면 0), $$\gamma$$는 해상도 매개변수입니다. 모듈성 최적화에는 희귀한 작은 사기 수법 군집이 큰 커뮤니티에 삼켜지는 **해상도 한계(resolution limit)**가 있습니다([Fortunato & Barthélemy, 2007](https://doi.org/10.1073/pnas.0605965104)).
- **개인화 PageRank(PPR):** 각 행의 합이 1인 행-확률(row-stochastic) 전이 행렬 $$P$$, 시드 선호 벡터 $$\mathbf{v}$$, 감쇠 계수 $$c$$(재시작 확률 $$1-c$$), 항등 행렬 $$I$$에 대해 정상 점수 벡터 $$\mathbf{x}$$는 아래 식을 만족합니다([Haveliwala et al., 2003](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf)).

$$\mathbf{x} = c\,P^{\top}\mathbf{x} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

- **그래프 직렬화와 세기 한계:** Google Research의 [Talk like a Graph(2023)](https://arxiv.org/abs/2310.04560)는 그래프 $$G$$를 텍스트 프롬프트로 바꾸는 직렬화 함수 $$g(G)$$의 선택만으로 정확도가 4.8~61.8%p 흔들리며, PaLM 62B 기준 어떤 직렬화도 zero-shot 개수 세기 정확도 25%를 넘지 못했다고 보고했습니다(노드 수 평균 21.7%, 간선 수 평균 12.4%).

### 네 계열(+ 트리 대안) 통합 비교와 4-메모 PPR 계산 예제

아래 표에서 정적 문서 세 계열과 RAPTOR의 실측 비용은 HippoRAG 2 통합 벤치마크(Table 12, Llama-3.3-70B-Instruct, MuSiQue 11,656문단, GraphRAG·LightRAG는 Local 모드, [Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)) 기준이며, Zep / Graphiti는 별도 장기 대화 벤치마크(LongMemEval, [Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)) 기준입니다.

| 계열 / 기법 | 미리 만드는 인덱스 | 시간 갱신 | 검색 단계 LLM 판단 | 질의당 LLM 호출 | 잘 맞는 질문 | 비용·지연 특성 |
|---|---|---|---|---|---|---|
| **Microsoft GraphRAG** (정적 문서) | 추출 그래프 + Leiden 커뮤니티 보고서 | 전체 재구축 중심 | Global: 묶음별 map / Local: 없음 | Local 1회 / Global: map 묶음 + reduce 1회 | 전역 요약(Global), 개체 주변(Local) | 11,656문단 입력 1억 1,550만 토큰, 277분, 10.7초/질의 |
| **LightRAG** (정적 문서) | 추출 그래프 + KV 프로필 + 벡터 3종 | 합집합 + LLM 설명 병합 | 키워드 추출 1회 | 2회 | 갱신 말뭉치의 개체·주제 혼합 | 11,656문단 입력 6,850만 토큰, 235분, 13.3초/질의 |
| **HippoRAG 2** (정적 문서) | OpenIE 구 그래프 + 문단 노드 | 증분 노드 추가 가능 | 트리플 필터 1회(PPR 순위) | 2회 | 멀티홉 관계 후보, 사실 QA | 11,656문단 입력 920만 토큰, 99.5분, 1.2초/질의 |
| **Zep / Graphiti** (동적 메모리) | 3계층 서브그래프($$\mathcal{G}_e, \mathcal{G}_s, \mathcal{G}_c$$) + 이중 시간 엣지 | 비손실 엣지 무효화 + 라벨 전파 | 기본 없음(코사인+BM25+BFS; 선택형 LLM 교차 인코더 제외) | 기본 1회(답변 생성; LLM 교차 인코더 미사용 시) | 사실이 변하는 에이전트 장기 메모리·시점 조회 | LongMemEval 평균 컨텍스트 115k→1.6k, 지연 ~90% 단축 |
| **RAPTOR** *(비그래프 트리 대안)* | 재귀 요약 트리(엔티티 그래프 없음) | 재군집·재요약 필요 | 없음(전 층 벡터 검색) | 1회 | 긴 단일 문서의 세부+전체 흐름 | 11,656문단 입력 170만 토큰, 100.5분, 0.6초/질의 |

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 같은 보험 메모 그래프 위에서 정적 문서 GraphRAG 세 기법(Microsoft GraphRAG, LightRAG, HippoRAG 2)과 트리 대안 RAPTOR가 한 번의 질의로 읽는 범위와 LLM 호출 횟수 비교(동적 메모리 계열인 Zep/Graphiti는 별도 시간축 구조이므로 미포함). 전체 커뮤니티 층을 읽는 것은 Global 검색뿐이며 HippoRAG 2는 상위 5개 문단에서 자릅니다">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="Microsoft GraphRAG(Global/Local), LightRAG, HippoRAG 2와 트리 대안 RAPTOR가 보험 메모 그래프에서 한 질의당 조회하는 노드·문단 범위와 인덱싱·질의 LLM 호출 횟수를 나란히 비교한 Excalidraw 도식." />
</a>

PPR이 "빠짐없는 집합"이 아니라 "순위"를 낸다는 점은 작은 4-메모 무방향 이분 그래프로 직접 확인됩니다. 구 세 개(`S` 대성모터스 7호점, `K` 손해사정인 김, `T` 견인 기사)와 메모 네 개(`M1`~`M4`)를 여섯 간선(`M1–T`, `M1–S`, `M2–S`, `M2–K`, `M3–K`, `M4–T`)으로 잇고 각 노드에서 인접 노드로 균등 확률 전이(무방향 균등 가중치)를 가정해 `S`·`K`에 시드 0.5씩(재시작 0.5) PPR을 계산하면(구 점수 `S 0.311, K 0.332, T 0.024`):

| 메모 | 포함한 구 | PPR 점수 |
|---|---|---|
| **M2** "대성모터스 7호점 입고, 손해사정인 김 현장 확인" | S, K | 0.161 |
| **M1** "견인 기사가 차량을 대성모터스 7호점으로 안내" | T, S | 0.084 |
| **M3** "손해사정인 김이 부품 단가 재검토 요청" | K | 0.083 |
| **M4** "견인 기사 도착 지연" | T | 0.006 |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 4-메모 이분 그래프의 PPR 계산 결과. M2가 1위지만 무관한 M4도 0.006을 받으며, PPR은 빠짐없는 집합이 아니라 순위 목록을 반환합니다">
  <img src="/assets/images/ppr-example.png" alt="구 S, K, T와 메모 M1~M4 이분 그래프에서 계산된 PPR 점수(M2 0.161, M1 0.084, M3 0.083, M4 0.006)를 보여 주는 Excalidraw 도식." />
</a>

`M2`가 1위지만 무관한 `M4`도 0보다 큰 점수를 받고, HippoRAG 2는 상위 5개에서 자르므로 조건에 맞는 메모가 9건이라면 최소 4건이 빠집니다. 날짜 범위 필터도 그래프 밖 LLM에 남습니다. 즉 그래프 검색은 후보 발굴용 순위 매기기에 쓰고, 빠짐없는 목록과 건수 집계는 정형 경로가 맡아야 합니다.

## 5. 통제 벤치마크가 밝힌 GraphRAG의 진짜 이점과 한계

초기 논문들이 보고한 GraphRAG의 큰 성능 우위는 실험 조건을 공평하게 맞추면 상당 부분 줄어듭니다.

| GraphRAG 이점을 부풀린 조건 | 통제했을 때 나타난 결과 |
|---|---|
| **벡터 RAG보다 3~4배 많은 검색 토큰** | 토큰 예산을 맞추면 MultiHop-RAG 전체 정확도가 거의 대등해지고(시간 질문은 GraphRAG, 추론 질문은 RAG 우세), ODSum-Story 요약은 RAG가 앞섭니다([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371)). |
| **LLM 판정자 제시 순서 고정** | A/B 순서를 뒤집어 평균 내면 GPT-4o 판정자의 GraphRAG-Local 포괄성 승률이 크게 반전됩니다([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371)). |
| **단순 사실 조회와 복합 추론·요약 혼재** | 단순 사실 조회는 재순위 벡터 RAG가, 복합 추론은 HippoRAG 2가, 문맥 요약은 GraphRAG Local이 앞섭니다([GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)). |
| **정제된 KG나 별도 학습 검색기 사용** | 추가 학습 없는 LLM 추출 GraphRAG와 HippoRAG 2는 벡터 RAG보다 낮게 나올 수 있습니다([Graph-R1, ICML 2026](https://arxiv.org/abs/2507.21892)). |

### 1) 검색 토큰을 맞춘 통제 비교 (Han et al., KDD 2026)

[Han 등(KDD 2026 v4)](https://arxiv.org/abs/2502.11371)는 청크 크기(~256토큰), 임베딩(`text-embedding-ada-002`), 상위 10개 검색, 그래프 추출기(`GPT-4o-mini`), 생성기(`Llama-3.1-8B/70B`)를 통일해 비교했습니다.

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Han et al.(KDD 2026)의 단일 홉(NQ)과 멀티홉(MultiHop-RAG) 통제 실험. 단일 홉에서는 벡터 RAG가, 멀티홉에서는 HippoRAG 2가 가장 앞섭니다">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1 그래프. NQ와 MultiHop-RAG에서 RAG, RaptorRAG, Community-GraphRAG(Local), HippoRAG 2의 성능을 Rerank, Vanilla, IRCoT별로 비교한 꺾은선 그래프." />
</a>

*그림: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371)(KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Llama-3.1-8B 기준 단일 홉 NQ는 벡터 RAG(64.78)가 Local(63.01)을 앞섰고, MultiHop-RAG는 HippoRAG 2(70.27) > Local(69.01) > RAPTOR(68.78) > RAG(67.02) > Global(64.40) 순이었으며, 답 없는 Null 질문에서 Global은 19.27(RAG 96.01)에 그쳤습니다.

부록 C(Llama-3.1-70B, 두 데이터셋·단일 추출기·생성기 조건)에서 Community-GraphRAG는 벡터 RAG보다 토큰을 2.7~4.5배 더 읽고 있었습니다(MultiHop-RAG 9,770 vs 3,631; ODSum-Story 10,244 vs 2,279). 벡터 RAG에 같은 토큰 예산을 주자 MultiHop-RAG 전체 정확도가 65.77 → 71.01로 뛰어 GraphRAG(71.17)와 거의 같아졌고(시간 질문은 GraphRAG 49.06 vs 43.74, 추론은 RAG 95.96 vs 92.03), ODSum-Story 요약에서는 ROUGE-2(11.34 vs 9.61)와 BERTScore(85.73 vs 84.71) 모두 RAG가 앞섰습니다. 반면 인덱싱 시간은 Community-GraphRAG가 41배 길었습니다(5,560초 vs 135초).

### 2) 질문 난이도별 강점, 판정자 순서 편향, 정제 KG 계열

- **GraphRAG-Bench([ICLR 2026](https://arxiv.org/abs/2506.05690)):** NCCN 임상 가이드라인과 구텐베르크 소설을 네 난이도로 평가했을 때 소설 세트(GPT-4o-mini)에서 사실 조회는 재순위 벡터 RAG(60.92 vs HippoRAG 2 60.14 / Local 49.29), 복합 추론은 HippoRAG 2(53.38 vs RAG 42.93), 문맥 요약은 GraphRAG Local(64.40 vs RAG 51.30)이 가장 높았습니다.
- **판정자 순서 편향:** QMSum에서 답 제시 순서를 뒤집자 GPT-4o의 GraphRAG-Local 포괄성 승률이 0.97 → 0.12(평균 0.54)로 흔들렸고 더 강한 GPT-5.4 판정자에서도 편향이 남았습니다. 순서를 보정하면 다양성은 Global이, 포괄성은 벡터 RAG가 앞섰습니다.
- **정제 KG·학습 검색기 및 KAG:** 그래프가 큰 승리를 거둔 많은 논문은 정제된 KG(Freebase·Wikidata)나 별도 학습 검색기를 씁니다(아래 표에서 PCST는 Prize-Collecting Steiner Tree, GRPO는 Group Relative Policy Optimization입니다).

| 기법 | 그래프 원천 | LLM이 결정하는 곳 | 추가 학습 |
|---|---|---|---|
| **ToG**([ICLR 2024](https://arxiv.org/abs/2307.07697)) / **ToG-2**([2024](https://arxiv.org/abs/2407.10805)) | 정제 KG (+ 문서 청크) | 매 홉 가지치기·중단·답변(질의당 최대 22 / 9회) | 없음 |
| **RoG**([ICLR 2024](https://arxiv.org/abs/2310.01061)) | 정제 KG | 미세조정 LLM이 관계 경로 계획(BFS 실행) | 38시간 LLaMA2-7B |
| **G-Retriever**([NeurIPS 2024](https://arxiv.org/abs/2402.07630)) | 텍스트 속성 그래프 | 답변만(PCST가 부분 그래프 선택) | GNN + 투영기 |
| **GNN-RAG**([2024](https://arxiv.org/abs/2405.20139)) | 정제 KG | 답변만(학습된 GNN이 후보 선택) | GNN |
| **Graph-R1**([ICML 2026](https://arxiv.org/abs/2507.21892)) | GPT-4o-mini 추출 하이퍼그래프 | RL 학습 Qwen2.5가 추론·질의 반복 | 데이터셋별 GRPO |

ToG(GPT-4)는 WebQSP Hits@1 82.6을 기록했지만 정답의 약 20%가 LLM 내부 기억만으로 맞힌 경우였고, ChatGPT 기반 ToG에서 LLM 가지치기를 BM25·SentenceBERT로 바꾸면 CWQ·WebQSP 점수가 평균 8.4%·15.1% 떨어졌습니다. Graph-R1(7B)은 6개 QA 평균 F1 57.82로 Search-R1(46.19)을 앞섰지만 같은 표에서 미학습 GraphRAG(24.87)와 HippoRAG 2(25.49)는 벡터 RAG(32.05)보다 낮았습니다.

[PathRAG](https://arxiv.org/abs/2502.14902), [KET-RAG](https://arxiv.org/abs/2502.09304), [MiniRAG](https://arxiv.org/abs/2501.06713), Amazon [Lexical Graph](https://arxiv.org/abs/2506.08074) 같은 변형은 주로 저자 평가 중심입니다. [KAG(Ant Group, 2024)](https://arxiv.org/abs/2409.13731)는 전문가 스키마·OpenIE·청크를 통합하지만 공개 [2Wiki 스키마](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema)는 범용 타입뿐이고 전문가 층 이득은 사내 비공개 사례 2건(전자정부 492건 정밀도 91.6% vs NaiveRAG 66.5%, 전자보건 기준선 없음)에만 보고됐습니다.

- **집계 취약성:** GraphRAG의 `GROUP BY` 직접 벤치마크는 없지만 앞에서 확인한 LLM의 낮은 그래프 세기 정확도와 추출 단계 엔티티 누락이 구조적 취약성을 보여 줍니다. (참고로 [StructRAG](https://arxiv.org/abs/2410.08815)의 Loong 실험에서 Qwen2-72B-Instruct 기반 GraphRAG가 위치 찾기·비교에서 전 구간 0.00 EM을 낸 것은 집계 과제가 아니며, 가장 가까운 군집화에서도 Set 1은 0.14 vs RAG 0.05로 앞선 뒤 긴 세트에서 0.00으로 떨어졌습니다.)
- **한국어 추출 주의:** [Microsoft GraphRAG 문서](https://microsoft.github.io/graphrag/index/methods/)가 밝히듯 FastGraphRAG의 NLTK·정규식 명사구 추출기는 영어 중심이므로 한국어에서는 띄어쓰기·조사 변이에 따른 노드 분열을 표본 문서로 반드시 먼저 검증해야 합니다.

## 6. AWS GraphRAG 1: Amazon Neptune Analytics와 Bedrock KB GraphRAG

이제 AWS에서 GraphRAG를 구현하는 두 길을 코드와 공식 문서 기준으로 확인하겠습니다. 첫 번째 길은 인프라 운영을 최소화한 관리형 **Amazon Bedrock Knowledge Bases GraphRAG**입니다(2026년 12월 기준 문서).

Bedrock KB GraphRAG는 S3 문서를 읽어 **Amazon Neptune Analytics**에 그래프와 고정 차원 벡터 인덱스를 한꺼번에 구축합니다([GraphRAG 개요](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html), [GraphRAG 생성](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html), [GA 발표](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/)).

1. **입력:** S3 데이터 원본만 지원합니다.
2. **청킹·임베딩:** 지식 베이스 청킹 전략을 따르며(계층 청킹 시 검색은 자식 청크 반환), 임베딩 차원은 Neptune Analytics 벡터 인덱스 차원과 일치해야 합니다([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)).
3. **LLM 추출:** `contextEnrichmentConfiguration`에 `CHUNK_ENTITY_EXTRACTION`과 구축 모델(Claude 3 Haiku Legacy, Claude Haiku 4.5, Amazon Nova 계열)을 지정합니다.
4. **그래프 구성:** 청크를 문서에, 엔티티·사실·관계를 청크에 연결합니다.
5. **검색:** 벡터 검색으로 질문과 가까운 청크를 찾은 뒤 연결된 그래프 노드와 이웃 청크로 확장합니다(`Retrieve`는 문서상 추가 LLM 호출 없음, `RetrieveAndGenerate`는 답변 생성 뒤 질의 경계).

운영 시 반드시 알아야 할 네 가지 제약이 있습니다.

- **닫힌 설정과 무검토:** 공식 문서 제약 첫 줄부터 그래프 구축 커스터마이징을 지원하지 않는다고 명시합니다. 엔티티 유형, 관계 이름, 추출 프롬프트, 업무 온톨로지를 바꿀 수 없고 사람 승인 관문도 없습니다.
- **첫 벡터 검색 의존:** 보험 메모에만 적힌 정비업체 연결도 첫 벡터 검색이 그 메모나 이웃 청크에 닿아야 드러나므로 빠짐없는 목록(Q2)이나 전체 건수 집계(Q4)에는 맞지 않습니다.
- **서울 리전 미지원:** 2026년 12월 기준 프랑크푸르트, 런던, 아일랜드, 오리건, 버지니아 북부, 도쿄, 싱가포르 7개 리전만 지원합니다.
- **자동 확장 없음과 고아 그래프 과금:** Bedrock KB GraphRAG는 프로비저닝된 Neptune Analytics 그래프 용량(최소 16 m-NCU, 자동 확장 미지원)을 직접 산정해야 하며, **지식 베이스를 삭제해도 밑의 Neptune Analytics 그래프가 자동으로 지워지지 않아 계속 과금**되므로 그래프를 반드시 따로 삭제해야 합니다. *(참고: 간헐적 분석을 위한 초 단위 과금 모델인 Neptune Analytics [Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)(4/8 s-NCU, 백업·복제본 없음)는 독립 실행형 Neptune Analytics 워크로드용이며 Bedrock KB GraphRAG의 관리형 백엔드로 대체할 수 없습니다.)*

## 7. AWS GraphRAG 2: `graphrag-toolkit` (`lexical-graph`와 `BYOKG-RAG`) 코드 해부

Bedrock KB GraphRAG의 블랙박스 제약을 벗어나 문장 단위 출처, 온톨로지 분류 필터, 문서 버전 관리, 혹은 이미 있는 지식 그래프 탐색이 필요하다면 AWS Labs의 오픈 소스(Apache-2.0) [`graphrag-toolkit`](https://github.com/awslabs/graphrag-toolkit)을 씁니다. 아래 분석은 `lexical-graph` 태그 v3.21.1(커밋 `6e71a3e`, 2026-11-30)과 `BYOKG-RAG` 태그 v3.21.0(커밋 `a241fb7`, 2026-11-10)에 고정했습니다(COA v0.4.0도 문서 경로에 `lexical-graph` 3.21.0을 내장합니다).

### 3계층 렉시컬 그래프(Lexical Graph) 모델과 Extract-Build 파이프라인

`lexical-graph`는 청크가 아니라 **문장(명제, statement)**을 컨텍스트의 기본 단위로 삼고 세 계층으로 국소 연결과 전역 연결을 분리합니다([graph-model.mdx:39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39)).

<a href="/assets/images/graphrag-toolkit-lexical-graph.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: graphrag-toolkit 공식 3계층 lexical graph 모델. 계보 층(Source·Chunk), 요약 층(Topic·Statement·Fact), 엔티티-관계 층(Entity·RELATION)으로 나뉘며 Fact 노드가 서로 다른 문서의 Statement를 SUPPORTS 간선으로 잇습니다">
  <img src="/assets/images/graphrag-toolkit-lexical-graph.png" alt="graphrag-toolkit 공식 3계층 lexical graph 설계도. 상단 하늘색 계보 층에 Source와 Chunk, 중간 연두색 요약 층에 Topic·Statement·Fact(서로 다른 문서의 Statement를 SUPPORTS로 연결), 하단 분홍색 엔티티-관계 층에 value·class 속성의 Entity와 RELATION 간선이 배치돼 있다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx)(커밋 6e71a3e). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

- **계보 층(하늘색):** `Source`와 `Chunk`(`EXTRACTED_FROM`, `NEXT`/`PREVIOUS`). `file_name`이나 버전 시각은 임베딩에서 제외하고 필터·출처 추적에만 씁니다.
- **요약 층(연두색):** 문서 내부를 묶는 `Topic`, LLM에 돌려주는 기본 단위 `Statement`, 그리고 말뭉치 전체에서 문자열 일치로 합쳐져 다른 문서의 명제를 `SUPPORTS` 간선으로 잇는 `Fact`입니다.
- **엔티티-관계 층(분홍색):** `Entity`(`value`, `class`)와 `RELATION`(`value`, `count`). 실제 Neptune에는 `__Source__`, `__Chunk__`처럼 이중 밑줄 라벨로 저장됩니다.

<a href="/assets/images/graphrag-toolkit-extract-and-build.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: graphrag-toolkit의 Extract와 Build 파이프라인 공식 흐름도. Extract에서 Bedrock LLM으로 명제와 주제를 뽑고, Build에서 결정적 코드로 Neptune과 OpenSearch Serverless에 저장합니다">
  <img src="/assets/images/graphrag-toolkit-extract-and-build.png" alt="graphrag-toolkit Extract-Build 파이프라인. load, chunk, extract propositions(Bedrock), extract topics(Bedrock)를 거쳐 build graph(Neptune)와 store embeddings(OpenSearch Serverless)로 저장된다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Extract and Build](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png)(커밋 6e71a3e). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

Extract-Build 파이프라인([lexical_graph_index.py:380-528](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528))은 ① `SentenceSplitter(256, 25)` 청킹([268행](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L268)) → ② LLM 호출 1(대명사를 풀어 쓴 원자적 명제 추출) → ③ 선택 `InferClassifications`(표본에서 상위 분류 5개 추론) → ④ LLM 호출 2(주제·`entity|label`·`entity|REL|entity` 추출) → ⑤ 선택 결정적 `OntologyFilter`(사실 진위가 아니라 분류·관계 일관성 필터, [ontology-guided-extraction.mdx:54](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54)) 순으로 돕니다.

한국어 실무에서 반드시 확인하고 조정해야 할 다섯 가지 코드 함정이 있습니다.

1. **영어 전용 기본 임베딩:** 기본 설정이 추출 `us.anthropic.claude-sonnet-4-6`, 임베딩 영어 전용 `cohere.embed-english-v3`이므로([config.py:36-41](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41)), 한국어 문서는 다국어 모델(예: Cohere Embed v4)로 반드시 교체합니다.
2. **복합 메타데이터 누락:** 문서 메타데이터 값이 `list`·`dict`·`set`이면 버려지므로 단순 문자열 필드로 풀어야 합니다([metadata_utils.py:8-20](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20)).
3. **해시 ID `MERGE`와 구분자 공백·분류 분열:** Build는 `UNWIND`/`MERGE`에 내용 해시 ID(`_create_node_id`)를 씁니다([fact_graph_builder.py:110-113](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113), [id_generator.py:221-242](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242)). 엔티티 ID에 `(값, 분류)`가 함께 들어가는데 파서가 `|` 오른쪽 분류의 앞뒤 공백을 자르지 않아 `대성모터스 | 정비업체`와 `대성모터스|정비업체`가 다른 노드로 쪼개지고([topic_utils.py:24-37](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37)), 프롬프트가 분류 목록을 강제하지 않아 청크마다 분류가 달라질 수 있습니다([prompts.py:77](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/prompts.py#L77)). 선호 분류 목록이나 `OntologyFilter`를 함께 켜야 분열을 줄일 수 있습니다.
4. **순위 상한(5 / 10 / 200)과 기본 탐색 경로:** 기본 `traversal search`는 키워드 추출 LLM 1회 → 세 경로 엔티티 조회 → 2홉 확장(`range(3, 1, -1)`) → TF-IDF 재순위 → 후처리 12단계로 움직입니다([traversal_based_base_retriever.py:26-39](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39), [252-290](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L252-L290), [keyword_vss_provider.py:62-75](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/keyword_vss_provider.py#L62-L75), [entity_vss_provider.py:107-131](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_vss_provider.py#L107-L131), [entity_context_provider.py:49](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49), [composite_traversal_based_retriever.py:45-46](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L45-L46), [174](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L174), [entity_provider.py:25-60](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60)). 대안 `TopicBeamSearch`(3.21.1은 `use_entity_neighbors` 활성화 시 주제당 엔티티 6개 제한, 이웃 주제 최대 100개, [processor_args.py:89](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L89), [105-112](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L105-L112))와 함께 기본 결과 5개·주제당 명제 10개·전체 명제 200개에서 자르므로([69-74](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L69-L74)) 전수 목록 대신 순위 후보 검색으로 써야 합니다.
5. **버전 관리 설정과 멀티테넌트 보안 경계:** 인덱싱에 버전 관리를 켰다면 질의 엔진 쪽에도 versioning을 함께 켜야 옛 버전 문장이 섞이지 않습니다([versioned-updates.mdx:32-56](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L32-L56), [144](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L144)). 또 멀티테넌트 라벨(`__Chunk__user123__`)은 논리적 이름 분리일 뿐 보안 경계가 아니므로([tenant_id.py:74-88](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88)) 테넌트 격리가 필수인 환경에서는 별도 그래프·인덱스나 상위 IAM 제어를 함께 둡니다.

### `BYOKG-RAG`: 이미 구축된 지식 그래프 탐색과 보안 경계

`BYOKG-RAG`([Mavromatis et al., EMNLP 2025](https://arxiv.org/abs/2507.04127))는 문서를 추출하지 않고 이미 있는 지식 그래프 위에 자연어 탐색 에이전트를 붙입니다.

<a href="/assets/images/graphrag-toolkit-byokg-rag.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: BYOKG-RAG 공식 아키텍처. KG-Linker가 질문과 스키마에서 엔티티·초안 답·관계 경로·그래프 질의를 생성하고 다중 검색기와 정제 루프를 거쳐 최종 답을 씁니다">
  <img src="/assets/images/graphrag-toolkit-byokg-rag.png" alt="BYOKG-RAG 공식 아키텍처. 입력 질문과 KG가 KG-Linker를 거쳐 Entity Linking, Triplet Retrieval, Path Retrieval, Graph Query Retrieval로 전달되고 Refinement 루프를 돌아 LLM response를 생성한다." />
</a>

*그림: AWS Labs, [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md)(커밋 a241fb7). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/LICENSE).*

핵심 루프 `query(query, iterations=2)`([byokg_query_engine.py:180-347](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347))는 매 회차 `KG-Linker` LLM 호출 → `thefuzz` 문자열 매칭(임베딩 연결 활성화 시 선택적으로 `bge-m3`) → `AgenticRetriever`(최대 3홉)·`PathRetriever`·`GraphQueryRetriever`(LLM 작성 openCypher)를 돌립니다. 기본 설정에서 `query()` 내부만 최대 14회의 LLM 호출이 발생하므로(최종 답변 호출 별도) 지연과 비용을 반드시 실측해야 합니다. 쓰기 키워드 차단 함수 `is_query_safe`([graph_retrievers.py:376-408](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408))는 [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101)가 명시하듯 다층 방어 보조 수단일 뿐이며, 실제 쓰기 방지는 읽기 전용 IAM 역할이 맡아야 합니다.

## 8. 실전 선택 기준과 정형 경로 결합 원칙

지식 그래프와 GraphRAG를 도입할 때는 "벡터 RAG를 전부 GraphRAG로 바꾼다"가 아니라, 아래 기준표로 꼭 필요한 곳에만 투입하는 편이 비용과 정확도 모두에서 유리합니다.

| 상황 | 권장 선택 | 피해야 할 오용 |
|---|---|---|
| 단순 사실 조회·FAQ·정책 검색 | 재순위(rerank)를 붙인 벡터 RAG | 41배 느린 GraphRAG 인덱싱 과투자 |
| 여러 문서에 걸친 멀티홉 단서·후보 발굴 | HippoRAG 2 패턴 또는 `graphrag-toolkit` `lexical-graph` | 5/10/200 상한을 무시한 "빠짐없는 목록" 기대 |
| 수만 건 규모 필터링된 문서의 주제·수법 요약 | SQL 선행 필터 + Microsoft GraphRAG(동적 선택) 또는 LightRAG | 필터 없는 전체 커뮤니티 보고서로 특정 연도·조건 요약 |
| 시간에 따라 사실이 바뀌는 에이전트 장기 메모리 | Zep / Graphiti(이중 시간 그래프) | 정적 GraphRAG에 덮어쓰기·전체 재인덱싱 반복 |
| 긴 단일 문서의 세부+흐름 검색(그래프 불필요) | RAPTOR(비그래프 재귀 요약 트리) | 개체 연결망이 필요 없는 문서에 무거운 KG 구축 |
| 이미 검증된 도메인 KG의 자연어 경로 탐색 | `BYOKG-RAG`(읽기 전용 IAM) 또는 OBDA(SPARQL→SQL) | 최대 14회 LLM 호출 지연·비용 미측정 배포 |
| 운영 인력 최소화 + S3 문서 + 지원 7개 리전 | Bedrock KB GraphRAG(삭제 시 Neptune 그래프 별도 삭제) | 서울 리전 완결, 커스텀 온톨로지·사람 승인 요구 |
| 정확한 숫자 집계(`SUM`, `GROUP BY`)와 결산 보고 | 시맨틱 레이어(dbt MetricFlow) 또는 검증된 정형 SQL | 문서 추출 그래프나 GraphRAG에 건수·합계 위임 |

어느 도구를 고르든 **정형 조건 필터와 집계는 경로 A(SQL·시맨틱 레이어·OBDA)가 맡고, GraphRAG는 정형 필터로 좁혀진 문서 집합에서 숨은 근거와 후보를 찾는 데 쓰는 조합**이 가장 안정적입니다. 정형 축의 설계 이론과 AWS 서비스별 구현은 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)와 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 이어서 확인할 수 있습니다.

## 참고문헌

### 1. 지식 그래프와 GraphRAG의 필요성: 벡터 RAG의 두 한계

- [All about Graph RAG](https://bits-bytes-nn.hashnode.dev/all-about-graph-rag) — 글쓴이 기존 초고, 2025
- [Graph Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2408.08921) — Peng et al. (Peking Univ., Zhejiang Univ., Ant Group), 2024
- [Retrieval-Augmented Generation with Graphs (GraphRAG)](https://arxiv.org/abs/2501.00309) — Han et al. (Michigan State Univ. 외), 2025

### 2. 지식 그래프와 Graph DB 101: RDB vs 그래프 DB, LPG vs RDF

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al., ACM Computing Surveys, 2021
- [ISO/IEC 39075:2024 GQL](https://www.iso.org/standard/76120.html) — ISO/IEC, 2024
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO/IEC, 2023
- [Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview) — Google Cloud
- [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries) — Google Cloud
- [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) — W3C, 2026
- [Neo4j Cypher Manual, MATCH](https://neo4j.com/docs/cypher-manual/current/clauses/match/) — Neo4j
- [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/) — W3C, 2013

### 3. GraphRAG 설계 패턴 5가지와 LLM 추출 지식 그래프의 세 결함

- [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://arxiv.org/abs/2404.03868) — NUS, EMNLP 2024
- [KGGen: Extracting Knowledge Graphs from Plain Text with Language Models](https://arxiv.org/abs/2502.09956) — Stanford, Univ. of Toronto, FAR AI, NeurIPS 2025
- [Are Large Language Models Effective Knowledge Graph Constructors? (v2)](https://arxiv.org/abs/2510.11297) — A*STAR et al., 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Michigan State Univ. et al., KDD 2026
- [A Theory for Record Linkage](https://doi.org/10.1080/01621459.1969.10501049) — Fellegi & Sunter, 1969
- [A Survey of Blocking and Filtering Techniques for Entity Resolution](https://arxiv.org/abs/1905.06167) — Papadakis et al., 2019
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — WU Vienna, The Open Univ. et al., IP&M 2025
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013

### 4. 대표 GraphRAG 네 계열과 비그래프 트리 대안, 핵심 수식

- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) — Microsoft, 2024
- [microsoft/graphrag README (@ 51363e0)](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md) — Microsoft, 2026
- [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/) — Microsoft Research, 2024
- [GraphRAG: Improving global search via dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) — Microsoft Research, 2024
- [LazyGraphRAG: Setting a new standard for quality and cost](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) — Microsoft Research, 2024
- [When will LazyGraphRAG arrive? (issue #1512)](https://github.com/microsoft/graphrag/issues/1512) — Microsoft, 2025
- [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) — HKU & BUPT, 2024
- [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) — GitHub
- [LightRAG operate.py (@ 8c75ca6)](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py) — GitHub
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Ohio State Univ., Stanford Univ., 2024
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) — Ohio State Univ., ICML 2025
- [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) — GitHub
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) — Zep AI, 2025
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) — Stanford Univ., ICLR 2024
- [Fast unfolding of communities in large networks](https://arxiv.org/abs/0803.0476) — Louvain, 2008
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473) — Leiden Univ. CWTS, 2019
- [Microsoft GraphRAG hierarchical_leiden.py (@ 51363e0)](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26) — GitHub
- [Resolution limit in community detection](https://doi.org/10.1073/pnas.0605965104) — Fortunato & Barthélemy, PNAS 2007
- [An Analytical Comparison of Approaches to Personalizing PageRank](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf) — Stanford Univ., 2003
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023

### 5. 통제 벤치마크가 밝힌 GraphRAG의 진짜 이점과 한계

- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiamen Univ., Hong Kong Polytechnic Univ., ICLR 2026
- [Graph-R1: Towards Agentic GraphRAG Framework via End-to-end Reinforcement Learning](https://arxiv.org/abs/2507.21892) — BUPT 외, ICML 2026
- [Think-on-Graph](https://arxiv.org/abs/2307.07697) — IDEA Research, ICLR 2024
- [Think-on-Graph 2.0](https://arxiv.org/abs/2407.10805) — IDEA Research, 2024
- [Reasoning on Graphs](https://arxiv.org/abs/2310.01061) — Monash Univ., Griffith Univ., ICLR 2024
- [G-Retriever](https://arxiv.org/abs/2402.07630) — NUS, Meta AI 외, NeurIPS 2024
- [GNN-RAG](https://arxiv.org/abs/2405.20139) — Univ. of Minnesota, 2024
- [PathRAG](https://arxiv.org/abs/2502.14902) — BUPT, 2025
- [KET-RAG](https://arxiv.org/abs/2502.09304) — 2025
- [MiniRAG](https://arxiv.org/abs/2501.06713) — HKU, 2025
- [Hierarchical Lexical Graph for Enhanced Multi-Hop Retrieval](https://arxiv.org/abs/2506.08074) — Amazon, 2025
- [KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation](https://arxiv.org/abs/2409.13731) — Ant Group, 2024
- [TwoWiki.schema (OpenSPG/KAG @ e162ce1)](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema) — GitHub
- [StructRAG](https://arxiv.org/abs/2410.08815) — ISCAS, Alibaba, 2024
- [Microsoft GraphRAG Indexing Methods](https://microsoft.github.io/graphrag/index/methods/) — Microsoft, 2026

### 6. AWS GraphRAG 1: Amazon Neptune Analytics와 Bedrock KB GraphRAG

- [Build a knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서
- [Create an Amazon Bedrock knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html) — AWS 문서
- [Announcing GA of Amazon Bedrock Knowledge Bases GraphRAG with Amazon Neptune Analytics](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/) — AWS 블로그
- [Vector indexing in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [How Neptune Graph Sessions work](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서

### 7. AWS GraphRAG 2: `graphrag-toolkit` (`lexical-graph`와 `BYOKG-RAG`) 코드 해부

- [GitHub, awslabs/graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit) — GitHub
- [graphrag-toolkit Lexical Graph Model (commit 6e71a3e)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx) — GitHub
- [graphrag-toolkit Extract and Build figure (commit 6e71a3e)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png) — GitHub
- [graphrag-toolkit graph-model.mdx (commit 6e71a3e, line 39)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx#L39) — GitHub
- [graphrag-toolkit lexical_graph_index.py (lines 380–528)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L380-L528) — GitHub
- [graphrag-toolkit lexical_graph_index.py (line 268)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/lexical_graph_index.py#L268) — GitHub
- [graphrag-toolkit ontology-guided-extraction.mdx (line 54)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx#L54) — GitHub
- [graphrag-toolkit config.py (lines 36–41)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/config.py#L36-L41) — GitHub
- [graphrag-toolkit metadata_utils.py (lines 8–20)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/metadata_utils.py#L8-L20) — GitHub
- [graphrag-toolkit fact_graph_builder.py (lines 110–113)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/build/fact_graph_builder.py#L110-L113) — GitHub
- [graphrag-toolkit id_generator.py (lines 221–242)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/id_generator.py#L221-L242) — GitHub
- [graphrag-toolkit topic_utils.py (lines 24–37)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/utils/topic_utils.py#L24-L37) — GitHub
- [graphrag-toolkit prompts.py (line 77)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/indexing/prompts.py#L77) — GitHub
- [graphrag-toolkit traversal_based_base_retriever.py (lines 26–39)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L26-L39) — GitHub
- [graphrag-toolkit traversal_based_base_retriever.py (lines 252–290)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/traversal_based_base_retriever.py#L252-L290) — GitHub
- [graphrag-toolkit keyword_vss_provider.py (lines 62–75)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/keyword_vss_provider.py#L62-L75) — GitHub
- [graphrag-toolkit entity_vss_provider.py (lines 107–131)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_vss_provider.py#L107-L131) — GitHub
- [graphrag-toolkit entity_context_provider.py (line 49)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_context_provider.py#L49) — GitHub
- [graphrag-toolkit composite_traversal_based_retriever.py (lines 45–46)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L45-L46) — GitHub
- [graphrag-toolkit composite_traversal_based_retriever.py (line 174)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/retrievers/composite_traversal_based_retriever.py#L174) — GitHub
- [graphrag-toolkit entity_provider.py (lines 25–60)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/query_context/entity_provider.py#L25-L60) — GitHub
- [graphrag-toolkit processor_args.py (line 89)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L89) — GitHub
- [graphrag-toolkit processor_args.py (lines 105–112)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L105-L112) — GitHub
- [graphrag-toolkit processor_args.py (lines 69–74)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/retrieval/processors/processor_args.py#L69-L74) — GitHub
- [graphrag-toolkit versioned-updates.mdx (lines 32–56)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L32-L56) — GitHub
- [graphrag-toolkit versioned-updates.mdx (line 144)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx#L144) — GitHub
- [graphrag-toolkit tenant_id.py (lines 74–88)](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/lexical-graph/src/graphrag_toolkit/lexical_graph/tenant_id.py#L74-L88) — GitHub
- [BYOKG-RAG: Multi-Strategy Graph Retrieval for Knowledge Graph Question Answering](https://arxiv.org/abs/2507.04127) — Mavromatis et al., EMNLP 2025
- [graphrag-toolkit byokg_query_engine.py (commit a241fb7, lines 180–347)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/byokg_query_engine.py#L180-L347) — GitHub
- [graphrag-toolkit graph_retrievers.py (lines 376–408)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/src/graphrag_toolkit/byokg_rag/graph_retrievers/graph_retrievers.py#L376-L408) — GitHub
- [graphrag-toolkit byokg-rag README (commit a241fb7)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md) — GitHub
- [graphrag-toolkit byokg-rag README (lines 95–101)](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md#L95-L101) — GitHub
