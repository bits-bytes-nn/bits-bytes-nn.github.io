---
layout: post
title: "AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, 알고리즘부터 AWS 구현까지 (파트 3)"
seo_title: "AI-Ready Data의 네 가지 축: 지식 그래프·GraphRAG와 AWS 구현 (파트 3)"
description: >-
  GraphRAG 6가지 설계 패턴과 추출 그래프의 세 결함부터 Microsoft GraphRAG·LightRAG·HippoRAG 2·Zep·RAPTOR 원리와 수식,
  통제 벤치마크, AWS Bedrock KB GraphRAG와 graphrag-toolkit 구현까지 정리합니다.
date: 2026-12-20 12:00:00
modified: 2026-12-28
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Knowledge-Graph", "GraphRAG", "Retrieval-Augmented-Generation", "Graph-Database", "Amazon-Neptune", "Amazon-Bedrock"]
cover: /assets/images/insights.jpg
use_math: true
redirect_from:
  - /tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있으며, 이 글의 해석과 평가는 개인 의견입니다. 2025년 4월 작성한 [All about Graph RAG](https://bits-bytes-nn.hashnode.dev/all-about-graph-rag) 초고를 2026년 12월 기준 최신 연구와 실무 검증으로 전면 재작성했습니다.*

*시리즈 구성: 지식 그래프 모델(LPG vs RDF)·질의어 기초와 정형 축 설계는 [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html)에서, Amazon Neptune·Neo4j·Spanner Graph 비교와 AWS 정형 아키텍처는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 다룹니다.*

## TL;DR

- 일반 벡터 RAG는 문서를 여러 단계 건너뛰어 이어야 하는 **멀티홉(multi-hop) 질문**과 말뭉치 전체를 조망하는 **전역(global) 요약 질문**에서 막힙니다. GraphRAG는 문서 속 개체와 관계를 그래프나 계층 트리로 미리 구조화해 이 공백을 메웁니다.
- 비정형 문서에서 LLM이 직접 뽑은 지식 그래프에는 **스키마 폭발**, **그래프 단절**, **정답 엔티티 약 3분의 1 누락**이라는 세 결함이 반복됩니다. 실무에서는 마스터 ID 연결, 출처 표준(PROV-O), 이중 시간 버전 관리, 사람 검토 큐가 함께 필요합니다.
- 대표 기법은 정적 문서 3계열(Microsoft GraphRAG, LightRAG, HippoRAG 2), 동적 메모리 계열(Zep / Graphiti), 비그래프 트리 대안(RAPTOR)으로 나뉩니다. 다만 검색 토큰 예산과 판정자 순서 편향을 통제하면 벡터 RAG와의 격차가 크게 줄어들며, 정확한 집계와 전수 목록은 여전히 SQL·시맨틱 레이어 몫입니다.
- AWS에서는 운영 부담을 최소화한 관리형 **Bedrock KB GraphRAG**(고정 스키마, 서울 미지원, 삭제 시 Neptune 그래프 별도 삭제 필수)와 3계층 문장 모델·기존 KG 탐색을 제공하는 오픈소스 **`graphrag-toolkit`**(`lexical-graph`·`BYOKG-RAG`) 가운데 목적에 맞춰 선택합니다.

*읽는 길잡이: GraphRAG가 왜 필요한지와 추출 결함은 1~2장, 대표 알고리즘과 수식은 3장, 통제 벤치마크는 4장, AWS 구현과 보안은 5~6장, 실전 라우팅과 PoC 체크리스트는 7장에서 다룹니다.*

## 1. 벡터 RAG가 막히는 두 질문과 GraphRAG의 출발점

기업 내부 문서에 일반 벡터 RAG(문서를 수백 토큰 청크로 잘라 임베딩하고 질문과 유사한 상위 $$k$$개만 검색해 프롬프트에 넣는 방식)를 구축하면, 단순 FAQ는 빠르게 풀리지만 질문이 조금만 깊어져도 두 지점에서 벽에 부딪힙니다.

### 1.1 메타데이터 필터 벡터 RAG로 충분한 경우와 부족한 경우

백엔드 개발자라면 먼저 *"그냥 메타데이터 필터(`WHERE shop_id = 'S07'`)를 붙인 벡터 RAG로 충분하지 않나?"*라고 묻게 됩니다. 필터로 쓸 열이 이미 정형 DB에 추출돼 있고 질문에 그 값이 직접 들어 있다면, **메타데이터 필터 벡터 RAG가 훨씬 빠르고 저렴합니다.**

GraphRAG가 필요해지는 순간은 연결 고리가 비정형 문장 안에만 숨어 있거나, 질문에 중간 개체 이름이 아예 등장하지 않을 때입니다.

1. **징검다리(멀티홉) 질문:** **홉(hop)**은 개체나 문서를 한 번 건너뛰는 연결 단계입니다. *"청구 `CL00044` 차량을 수리한 정비업체와 같은 견인 업체를 자주 쓰는 병원은?"*이라는 질문을 생각해 봅시다. 답을 찾으려면 **문서 A(`CL00044` → 대성모터스 7호점)** → **문서 B(대성모터스 7호점 → 번개견인)** → **문서 C(번개견인 → OO한방병원)**까지 세 번 건너뛰어야 합니다. 정답이 들어 있는 문서 C는 원래 질문과 단어도 겹치지 않고 임베딩 유사도도 낮아 상위 $$k$$ 벡터 검색에 걸리지 않습니다.
2. **말뭉치 전체(전역) 요약 질문:** *"수천 건 규모로 불어난 사기 의심 손해사정 메모에서 반복되는 수법은?"*처럼 문서 묶음 전체를 내려다봐야 하는 질문입니다. 상위 10개 청크만 뽑으면 극히 일부 사례만 보고 숲을 놓치고, 수천 건을 매 질문마다 프롬프트에 다 넣으면 토큰 비용과 지연이 감당되지 않습니다.

**GraphRAG**([Peng et al., 2024](https://arxiv.org/abs/2408.08921); [Han et al., 2025](https://arxiv.org/abs/2501.00309))는 문서 속 개체와 관계를 미리 구조화해 두고 질의 시 경로를 따라 근거를 모읍니다. 여기서 백엔드 개발자라면 *"그냥 Postgres에 `edges(src, rel, dst)` 테이블을 만들고 B-트리 색인으로 3홉 조인이나 재귀 CTE를 돌리면 되지 않나?"*라고 물을 수 있습니다. 간선이 1,000만 건(전체 간선 수 $$N$$, 노드당 평균 차수 $$d$$, 탐색 깊이 $$h$$홉)인 환경에서 위 3홉 체인(`CL00044 → 대성모터스 7호점 → 번개견인 → OO한방병원`)을 따라갈 때 저장 구조에 따라 물리 비용이 크게 달라집니다(엔진 4종 상세 비교는 파트 2 4장 참조).

- **관계형 `edges` 테이블(B-트리):** 홉마다 중간 노드 전체에 대해 전역 B-트리 색인을 다시 뒤지므로 $$O(d^h \log N)$$ 랜덤 I/O와 임시 조인 테이블이 급격히 불어납니다.
- **네이티브 그래프 DB(Neo4j 등, 인덱스 없는 인접성):** 각 노드가 이웃 간선의 물리 포인터를 직접 들고 있어 시작 노드 `CL00044`만 색인에서 한 번 찾으면 이후 홉은 전체 그래프 크기 $$N$$과 무관하게 $$O(d^h)$$ 포인터 추적으로 끝납니다.
- **인메모리 압축 인접 배열(Neptune Analytics 등):** 그래프 인접 리스트와 임베딩 벡터 색인을 연속 RAM 배열에 함께 올려 두어 디스크 탐색 없이 `벡터 상위 k건 → h홉 확장`, PageRank, Leiden 군집화를 한 번에 처리합니다.

대신 임베딩만 돌리면 끝나는 벡터 RAG와 달리 **오프라인 인덱싱에서 LLM을 대량 호출**하므로(예: MultiHop-RAG 기준 Community-GraphRAG는 41배 느린 구축) 비용·시간이 크게 늘고, 문서 수정·법적 삭제권(GDPR) 처리도 훨씬 까다롭다는 트레이드오프를 미리 알고 들어가야 합니다.

<a href="/assets/images/graphrag-vs-vector-pipeline.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 메타데이터 필터를 붙인 일반 벡터 RAG와 GraphRAG의 오프라인 인덱싱·온라인 질의 파이프라인과 멀티홉·비용 트레이드오프 비교">
  <img src="/assets/images/graphrag-vs-vector-pipeline.png" alt="상단 1번 일반 벡터 RAG(+ 메타데이터 필터)의 빠른 무-LLM 인덱싱과 멀티홉 비정형 연결·전역 요약 사각지대, 하단 2번 GraphRAG의 오프라인 LLM 개체·관계·커뮤니티 추출과 온라인 시드 탐색·그래프 확장·텍스트 직렬화 파이프라인을 대비한 도식." />
</a>

### 1.2 이 글을 관통하는 보험사 예제 데이터

이 글도 파트 1·2와 동일한 가상의 자동차 보험사 합성 데이터(기준 시점 2026년 12월)로 모든 알고리즘을 따라갑니다.

| 항목 | 합성 데이터 내용 |
|---|---|
| **정형 규모** | 청구 총 **1,200건**, 그중 테이블 `shop_id`가 비어 메모에만 남은 **184건**, 2026년 사기 의심 **116건** |
| **기준 개체** | 청구 `CL00044`, 정비업체 `S07`(대성모터스 7호점), 손해사정인 `AJ03`(김주원) / 후임 `AJ09`(박지훈) |
| **관계 질문 Q2** | `CL00044`와 같은 정비업체·손해사정인을 공유하는 ±365일 청구: **테이블 47건 + 메모 전용 9건 = 56건** |
| **요약 질문 Q4** | 사기 의심 청구 116건(또는 수천 건으로 불어난 메모)에서 반복되는 수법과 건수 파악 |

## 2. GraphRAG 6가지 설계 패턴과 추출 그래프의 세 결함

### 2.1 라이브러리 이름보다 먼저 고를 6가지 설계 패턴

실무에서는 라이브러리 이름부터 고르기보다 우리 질문에 맞는 그래프-문서 연결 패턴을 먼저 정해야 합니다. 지금까지 나온 대부분의 구현은 여섯 패턴으로 정리됩니다.

| 패턴 | 핵심 동작 아이디어 | 대표 구현 | 다루는 곳 |
|---|---|---|---|
| **1. 엔티티 지역 확장** | 질문 개체에서 1~2홉 이웃 노드·간선·청크를 모아 답변 | MS GraphRAG Local, LightRAG | 3.1~3.2절 |
| **2. 계층 커뮤니티 요약** | 밀집 군집마다 요약 보고서를 미리 만들고 전역 질의 시 LLM 분할 요약→종합(map-reduce) | MS GraphRAG Global | 3.1절 |
| **3. 재귀 요약 트리** *(비그래프)* | 개체 추출 없이 청크를 임베딩 군집화해 다층 요약 트리 구축 | RAPTOR | 3.5절 |
| **4. 그래프 확산 순위화** | 개체와 문단을 한 그래프에 두고 개인화 PageRank(PPR)로 관련도 확산 | HippoRAG 2 | 3.3절 |
| **5. 기존 검증 KG 탐색** | 이미 구축된 도메인 KG를 탐색하거나, 복사 없이 SPARQL을 SQL로 번역(OBDA) | AWS `BYOKG-RAG`, Ontop OBDA | 6.3절 · 파트 1 |
| **6. 동적·이중 시간 메모리** | 시간이 지나 바뀌는 사실을 옛 간선 삭제 없이 사건·시스템 두 시간축에 관리 | Zep / Graphiti | 3.4절 |

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 파트 1 보험사 합성 데이터(총 1,200건 중 메모 전용 184건)에서 테이블 매핑(graph/mapped, 왼쪽)과 손해사정 메모 LLM 추출(graph/extracted, 오른쪽) 두 경로를 비교한 도식. 비정형 추출 그래프는 출처와 검토 큐를 거쳐야 운영 지식으로 승격됩니다">
  <img src="/assets/images/kg-two-routes.png" alt="테이블-온톨로지 매핑(R2RML)으로 검증된 그래프를 만드는 왼쪽 경로와 손해사정 메모에서 규칙·LLM으로 엔티티를 추출해 출처와 함께 미검증 그래프를 만들고 사람 검토 큐로 원본 테이블을 보완하는 오른쪽 경로를 비교한 Excalidraw 도식." />
</a>

### 2.2 비정형 문서 LLM 추출이 무너지는 세 결함

패턴 1·2·4처럼 비정형 문서에서 LLM이 직접 개체와 관계를 뽑을 때 어떤 문제가 생길까요? 손해사정 메모 두 문장을 예로 들어 보겠습니다.

> "청구 `CL00044` 차량이 대성모터스 7호점에 입고됐고, 손해사정인 김주원(`AJ03`)이 범퍼와 헤드램프 중복 교체를 지적했다. **그 업체**는 지난달에도 비슷한 견적을 올렸다."

두 번째 문장의 `"그 업체"`를 `"대성모터스 7호점"`으로 풀어 주는 **상호지시 해소(coreference resolution)**와, `"대성모터스 7호점"`·`"대성모터스7호점"`·`"S07"`을 하나의 표준 노드로 합치는 **엔티티 해소(entity resolution)**가 빠지면 그래프가 금세 망가집니다. 최신 실증 연구들은 자유 추출 시 세 가지 결함이 모델 크기를 키워도 반복된다고 보고합니다.

#### 1) 스키마 폭발(Schema Explosion)

허용 관계 목록 없이 자유 추출하면 LLM은 메모 A에서는 `(CL00044, 입고됨, 대성모터스 7호점)`이라 뽑고 메모 B에서는 `(CL00045, 수리_의뢰처, 대성모터스7호점)`이라 뽑으며, 심하면 `(대성모터스 7호점, "지난달에도_비슷한_과다견적을_올렸다고_김주원이_지적함", CL00044)`처럼 문장 전체를 일회용 관계 이름으로 만들어 다른 어떤 문서와도 겹치지 않는 비정상 트리플을 쏟아냅니다.

| 실증 연구 | 관찰된 스키마 폭발과 해소 비용 |
|---|---|
| **100만 자 소설 추출** ([Mo et al., NeurIPS 2025](https://arxiv.org/abs/2502.09956)) | Microsoft GraphRAG 추출기가 뽑은 관계 981개 중 고유 유형이 **966개**였고, 정상 트리플은 표본 100개 중 **0개** |
| **KGGen 해소 비용** ([Mo et al., NeurIPS 2025](https://arxiv.org/abs/2502.09956)) | 임베딩 군집화+LLM 병합으로 중복을 줄였으나 **해소 토큰(315만)**이 **추출 토큰(222만)**보다 더 듦 |
| **EDC 정규화** ([Zhang & Soh, EMNLP 2024](https://arxiv.org/abs/2404.03868)) | 추출한 관계를 자연어로 정의한 뒤 목표 스키마의 표준 이름으로 정규화(canonicalize)하는 별도 단계 필요 |

여기서 **EDC(Extract → Define → Canonicalize)**가 스키마 폭발을 잡는 3단계는 매우 직관적입니다. ① **Extract**가 자유 트리플 `(CL00045, "수리_의뢰처", 대성모터스 7호점)`을 뽑으면, ② **Define** 단계에서 LLM이 `"수리_의뢰처"`의 뜻을 `"사고 차량의 수리를 맡긴 정비업체"`로 짧은 정의문으로 풀고, ③ **Canonicalize** 단계가 그 정의문을 임베딩해 목표 온톨로지의 가장 가까운 표준 관계 후보(`REPAIRED_AT`, `TOWED_BY`)를 검색한 뒤 최종적으로 `REPAIRED_AT`으로 통일합니다.

#### 2) 그래프 단절(Fragmentation, $$F_{GC}$$)

추출된 노드 이름이 조금씩만 달라도 그래프는 멀티홉이 끊긴 작은 섬들로 쪼개집니다. [Chen 등(2026 v2)](https://arxiv.org/abs/2510.11297)은 화살표 방향을 무시했을 때 가장 크게 하나로 이어진 연결 덩어리(최대 약연결 요소)의 비율 $$F_{GC}$$로 연결성을 측정했습니다.

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

여기서 $$\lvert \cdot \rvert$$는 노드 개수, $$V$$는 전체 노드 집합, $$C_{\max}$$는 가장 큰 연결 덩어리입니다. 노드 1,000개 중 $$F_{GC} = 0.15$$라면 나머지 850개는 주 덩어리에 영영 닿지 못합니다.

흥미로운 역설은 성능이 좋은 모델일수록 오히려 그래프가 더 심하게 조각난다는 점입니다. 아동 정신 건강 논문 17편을 최신 모델로 추출했을 때, 개별 트리플 사실 충실도 1위(5점 만점 4.83점)였던 GPT-5.4의 $$F_{GC}$$가 **0.004**로 가장 낮았습니다. 이유를 노드 문자열로 보면 바로 납득됩니다.

```text
# 연결되는 원자 노드:      "CL00044"  --[입고됨]-->  "대성모터스 7호점"
# GPT-5.4 식 복합 명사구:  "청구 CL00044의 범퍼·헤드램프 중복 교체 지적 대상 차량"
```

문장에 충실할수록 길고 구체적인 복합 명사구를 통째로 노드 하나로 만들기 때문에 다른 문서와 이름이 겹치지 않습니다. 아래 표에서 Gemini-3.1-Pro의 $$F_{GC}$$가 `0.159 → 0.438 → 0.732`로 급상승하는 두 후처리 단계를 보험 예제에 적용해 보면 원리가 명확합니다. 먼저 **복합 노드 분할(Decomposition)**은 긴 복합 명사구를 원자 노드 `"CL00044"`와 `"범퍼·헤드램프 중복 교체"`로 쪼개고, 이어서 **상위 개념 추상화(Abstraction)**가 메모 A의 `"범퍼·헤드램프 중복 교체"`와 메모 B의 `"도어·펜더 중복 교체"`를 공통 상위 개념 `"부품 중복 청구"`로 묶어 끊어졌던 작은 섬들을 하나의 연결망으로 이어 줍니다.

| 추출 모델 (v2) | 초기 추출 $$F_{GC}$$ | 복합 노드 분할 후 | 분할 + 상위 개념 추상화 후 |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

#### 3) 정답 엔티티의 약 3분의 1 누락

[Han 등(KDD 2026 v4)](https://arxiv.org/abs/2502.11371)이 LlamaIndex 트리플 추출기로 만든 그래프를 검사한 결과, 정답 도출에 필요한 핵심 엔티티 재현율이 HotPotQA에서 **65.8%**, NQ에서 **65.5%**에 그쳤습니다. 처음부터 빠진 개체는 아무리 정교한 탐색 알고리즘을 돌려도 되살릴 수 없습니다.

### 2.3 실무 품질을 지키는 세 가지 안전장치

자유 추출보다 허용 스키마 유도 추출이나 EDC 정규화를 우선하고, 세 가지 운영 장치를 함께 설계해야 합니다.

1. **마스터 ID 연결, 블로킹, 불일치 검토 큐:** 노드 1만 개의 모든 쌍을 LLM으로 비교하면 $$O(N^2)$$(약 5,000만 쌍)으로 비용이 폭발합니다. 정규화한 접두어(`"대성모터스"`)나 임베딩 상위 10개 이웃끼리만 작은 후보 묶음으로 추리는 **블로킹**([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167))을 먼저 거치면 비교 대상을 약 5만 쌍 수준으로 줄일 수 있고, 사내 마스터 테이블(`repair_shop`)이 있으면 기존 ID에 우선 연결합니다. 서로 다른 업체(`7호점` vs `8호점`)를 잘못 합치는 오병합은 누락보다 피해가 크므로, 자동 검증기와 LLM 판정이 엇갈린 소수 후보(모의 검증 기준 전체 13% 미만)만 사람 검토 큐로 보냅니다([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)).
2. **사실 단위 출처(PROV-O)와 삭제 수명주기:** 추출 트리플은 정형 매핑 그래프와 이름표로 구역을 나눈 별도 네임드 그래프로 격리하고, W3C 출처 표준([PROV-O](https://www.w3.org/TR/prov-o/))으로 원문 문서·문장 번호·추출 모델·시각을 기록합니다. 예를 들어 `Fact("대성모터스 7호점 — 부품 중복 청구")`에 `supported_by = [memo_CL00044, memo_CL00061]`처럼 지지 문서 목록을 달아 두면, `CL00044`의 GDPR 삭제 요청이 와도 참조 수가 `2 → 1`로 줄어 사실이 유지되고, 마지막 지지 문서까지 사라져 참조 수가 0이 될 때만 사실을 안전하게 파기할 수 있습니다.
3. **이중 시간 버전 관리:** 담당 손해사정인처럼 시간이 지나 바뀌는 사실은 옛 간선을 덮어쓰지 않고 유효 기간과 시스템 기록 시각을 나눠 관리합니다(뒤의 Zep / Graphiti 절에서 상세히 다룹니다).

## 3. 대표 GraphRAG 네 계열과 트리 대안: 원리, 수식, 예제

각 기법을 볼 때는 세 질문만 들고 비교하면 뼈대가 선명해집니다. **① 인덱싱할 때 미리 무엇을 계산해 두는가?** **② 질의할 때 LLM을 몇 번 부르는가?** **③ 문서가 수정·삭제되거나 사실이 바뀌면 어떻게 갱신하는가?**

### 3.1 Microsoft GraphRAG: 계층 Leiden 커뮤니티와 전역 요약

**풀려는 문제:** 수천 건의 사기 의심 메모 전체를 내려다보는 전역 요약 질문에 답하려면, 말뭉치 전체의 주제를 계층적으로 미리 요약해 두어야 합니다. **Microsoft GraphRAG**([Edge et al., 2024](https://arxiv.org/abs/2404.16130); 상세 리뷰는 [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](/paper-reviews/retrieval-augmented-generation/2024/04/24/from-local-to-global-a-graph-rag-approach-to-query-focused-summarization.html))가 이 접근의 출발점입니다 *(공식 저장소는 2026년 8월 보안 패치 중심 유지보수 모드로 전환, [README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md))*.

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Microsoft GraphRAG의 인덱싱(보라색)과 질의(초록색) 파이프라인. 엔티티·관계 추출과 계층 Leiden 커뮤니티 보고서를 미리 만든 뒤, 질의 시 보고서에서 부분 답을 모아 전역 답을 합성합니다">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG 논문 Figure 1 파이프라인 도식. Indexing Time은 Source Documents에서 Text Chunks, Element Instances, Element Summaries를 거쳐 Graph Communities와 Community Summaries를 생성하고, Query Time은 Community Summaries에서 Community Answers와 Global Answer를 만든다." />
</a>

*그림: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)(2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

**동작 원리:** 오프라인 인덱싱에서 청크마다 개체·관계를 뽑습니다. 이때 1차 추출이 끝난 뒤 LLM에 *"놓친 개체나 관계가 더 있나요?"*라고 재질문해 회수율을 끌어올리는 기법이 **글리닝(gleaning)**이며, 1회만 켜도 청크당 추출 LLM 호출이 두 배로 늘어납니다. 추출된 같은 개체의 설명들을 하나로 요약한 뒤, 계층 **Leiden** 알고리즘으로 촘촘하게 얽힌 군집을 잎 층(`C3`: 개별 정비업체-사정인 조직) → 중간 층(`C2`: 지역별 사기 패턴) → 최상위 층(`C0`: 전사 거시 주제)까지 쌓아 올립니다. 각 커뮤니티 보고서는 상향식으로 작성되며, 상위 층(`C1`·`C0`) 군집이 프롬프트 창을 넘기면 원시 간선 대신 하위 자식 커뮤니티 보고서들을 재료로 요약합니다. 질의 시에는 세 모드를 골라 씁니다.

- **Global Search (Q4 Map-Reduce 추적):** 예를 들어 1,000건의 메모를 묶은 `C1` 보고서가 20개 있다면 5개씩 4배치로 나누어 **Map** 단계에서 병렬 LLM 호출 4회를 실행합니다. 각 호출은 후보 요점과 도움 점수(0~100)를 매깁니다(예: `"범퍼·헤드램프 중복 교체 (score: 90)"`, `"일반 접촉사고 (score: 0)"`). 이어서 0점 항목을 버리고 고득점 요점만 정렬해 **Reduce** LLM 1회 호출로 최종 전역 답변을 합성합니다. 100만 토큰 말뭉치에서 최상위 층(`C0`) 보고서만 읽으면 원문 전체 map-reduce 대비 **질의 시점 토큰을 97% 이상** 줄입니다(인덱싱 비용 별도).
- **Local Search:** 질문과 벡터가 가까운 시작 개체를 찾아 1~2홉 이웃·관련 보고서·원문 청크를 모아 LLM 1회로 답합니다.
- **DRIFT / 동적 커뮤니티 선택:** [DRIFT](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)는 커뮤니티 보고서 초안에서 세부 후속 질문을 뽑아 Local Search를 반복 실행해 전역·지역 검색을 잇고, [동적 커뮤니티 선택](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/)은 트리 뿌리(`C0`)에서 내려가며 LLM에 "이 가지가 질문과 관련 있는가(예/아니오)"를 물어 무관한 하위 보고서를 통째로 가지치기해 전역 비용을 줄입니다. *(참고: 명사구 공출현 기반 [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)는 2026년 12월 기준 코드 비공개 상태입니다, [issue #1512](https://github.com/microsoft/graphrag/issues/1512).)*

**Leiden 3단계 계층 구축과 모듈성 수식:** 두 개의 촘촘한 삼각형이 약한 다리 간선 하나로만 이어진 그래프를 상상해 봅시다. 다리 하나를 끊고 삼각형 둘로 나누면 "무작위로 선을 그었을 때보다 안쪽 연결이 훨씬 촘촘한" 좋은 군집이 됩니다. 기존 **Louvain**([2008](https://arxiv.org/abs/0803.0476))은 이 촘촘함 지표인 **모듈성(modularity) $$Q$$**를 높이기 위해 노드를 이웃 군집으로 옮기다가, 다리 노드 `AJ03`이 다른 군집으로 빠지면서 기존 군집 안에 남은 `S07`과 `번개견인`이 서로 직접 연결되지 않은 채 같은 번호로 남는 결함이 있었습니다. **Leiden**([2019](https://arxiv.org/abs/1810.08473))은 세 단계를 반복해 이 결함을 고치고 동시에 `C3→C0` 계층을 만듭니다. ① **국소 이동(Local moving)**으로 $$Q$$를 높이는 이웃 군집에 노드를 배정하고, ② **세분화(Refinement)** 단계에서 각 군집 내부의 실제 연결성을 검사해 끊어진 조각을 분리한 뒤, ③ **응집(Aggregation)** 단계에서 검증된 군집 하나를 하나의 슈퍼노드로 접고 슈퍼노드 간 간선 가중치를 합산해 ①~③을 재귀 반복합니다. 이 재귀 접기가 곧 `C3 → C2 → C1 → C0` 다층 커뮤니티 트리를 만들어 냅니다.

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

- $$A_{ij}$$: 노드 $$i$$와 $$j$$ 사이의 간선 가중치(연결 없으면 0).
- $$k_i, k_j$$와 $$2m$$: 각 노드의 간선 가중치 합(차수). 무방향 그래프에서는 간선 하나가 양 끝 노드에 한 번씩 세어지므로 전체 차수 합이 간선 총합 $$m$$의 두 배인 $$2m$$이 됩니다.
- $$\frac{k_i k_j}{2m}$$: 무작위로 간선을 이어 붙였을 때의 기대 연결 강도입니다. 괄호 안은 **"우연 대비 실제 안쪽 밀집도"**를 잽니다.
- $$\delta(c_i, c_j)$$와 $$\gamma$$: 같은 커뮤니티($$c_i = c_j$$)일 때만 1로 합산합니다. $$\gamma$$(기본값 1; $$\gamma=1$$ 기준 $$Q \in [-0.5, 1.0)$$)를 키우면 더 잘게 쪼개집니다.

**보험 예제와 한계:** 보험 메모에서는 "대성모터스 7호점 — 김주원(`AJ03`) — 범퍼·헤드램프 중복 교체"가 하나의 커뮤니티로 묶여 요약됩니다. 다만 모듈성에는 **해상도 한계**가 있습니다([Fortunato & Barthélemy, 2007](https://doi.org/10.1073/pnas.0605965104)). 전체 간선 수 $$2m$$이 수만 건으로 커지면 $$\frac{k_i k_j}{2m}$$이 극도로 작아져, **5건짜리 소규모 신종 사기 조직**을 거대한 일반 사고 군집에 합쳐 버리는 편이 오히려 $$Q$$가 올라가는 현상이 생깁니다. 또한 새 문서가 들어오면 보고서 재계산이 필요하고, 삭제된 문서 내용만 요약에서 빼내기도 어렵습니다.

### 3.2 LightRAG: 커뮤니티를 버린 이중 키워드·증분 병합

**풀려는 문제:** 새 메모가 매일 들어오는 환경에서는 커뮤니티 보고서를 매번 다시 만들기 어렵습니다. **LightRAG**([Guo et al., 2024](https://arxiv.org/abs/2410.05779); 상세 리뷰는 [LightRAG: Simple and Fast Retrieval-Augmented Generation](/paper-reviews/retrieval-augmented-generation/2024/10/08/lightrag-simple-and-fast-retrieval-augmented-generation.html))는 커뮤니티 계층을 과감히 제거하고, **키-값(KV) 프로필**과 **이중 키워드 검색**으로 구조를 단순화했습니다.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: LightRAG 공식 아키텍처(Figure 1). 왼쪽 그래프 기반 키-값 프로필 인덱싱과 오른쪽 저수준(구체 개체)·고수준(주제) 이중 키워드 검색 구조입니다">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG 논문 Figure 1 도식. 왼쪽 Graph-based Text Indexing은 중복 제거와 LLM 프로필링으로 Index Graph를 구축하고, 오른쪽 Dual-level Retrieval Paradigm은 저수준·고수준 키워드로 엔티티·관계·원문을 함께 검색한다." />
</a>

*그림: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)(2024), 공식 저장소 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) Figure 1 이미지. [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

**동작 원리:** LightRAG가 Leiden 커뮤니티 없이도 전역(global) 주제 검색을 수행하는 비결은 **관계 간선 자체에 추상 주제 키워드를 색인 키로 달아 두기 때문**입니다. 보험 메모를 색인하면 아래처럼 세 벡터 DB에 키-값(KV) 레코드가 저장됩니다.

- **엔티티 벡터 DB:** `Key = "대성모터스 7호점"` → `Value = "서울 소재 정비업체. CL00044·CL00061에서 범퍼·헤드램프 중복 교체 지적됨."`
- **관계 벡터 DB:** `Key = "부품 과다 청구, 중복 교체, 수리 사기 패턴"`(LLM이 뽑은 추상 주제 키워드) → `Value = "(대성모터스 7호점 — CL00044): 동일 사고에서 범퍼·헤드램프 동시 교체 견적."`
- **청크 벡터 DB:** 원문 손해사정 메모 청크

질의 시에는 이 세 인덱스를 네 가지 모드로 조합해 읽습니다([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)).

- **`local`:** 저수준(구체 개체) 키워드로 엔티티 DB를 검색해 1홉 간선과 원문 청크를 수집합니다.
- **`global`:** 고수준(주제) 키워드로 **관계 벡터 DB**를 직접 검색해 여러 정비업체에 걸쳐 있는 공통 패턴 간선과 양 끝 개체·청크를 한 번에 끌어옵니다.
- **`hybrid`:** `local`과 `global` 결과를 합집합으로 합칩니다.
- **`mix`:** `hybrid`에 원문 청크 벡터 DB 직접 검색까지 더합니다.

새 메모 `CL00120`이 들어와 `대성모터스 7호점`을 언급하면 LightRAG는 커뮤니티를 다시 묶지 않고 기존 `Value` 설명 뒤에 새 내용을 이어 붙입니다. 설명이 길어지면 LLM으로 다시 압축 요약하는데, 이 때문에 증분 적재는 매우 빠르지만 한 번 압축된 `Value` 문자열 안에서 특정 메모 한 건의 사실만 골라 삭제하거나 실행 간 문장 일관성을 유지하기는 까다롭습니다.

**보험 예제(이중 키워드 분해):** *"대성모터스 7호점이 연루된 반복 부품 과다 청구 패턴을 알려 줘"*라는 질문이 들어오면 LightRAG는 LLM 1회 호출로 두 층의 키워드를 뽑습니다.

- **저수준(Low-level) 키워드:** `["대성모터스 7호점", "부품 과다 청구"]` → 구체적 개체 노드 벡터에서 1홉 이웃 청구(`CL00044`, `CL00061`)와 담당자를 가져옵니다.
- **고수준(High-level) 키워드:** `["반복 수리 사기 패턴", "보험금 과다 산정"]` → 관계 간선 벡터에서 여러 업체에 걸친 공통 수법 설명과 원문 청크를 모읍니다.

두 경로의 근거를 합쳐 최종 답을 작성합니다. 커뮤니티 재구축 부담이 없는 대신 전역 보고서가 없으므로, 수만 건 문서를 통째로 조망하는 순수 전역 요약에서는 읽는 범위가 검색 상위 항목으로 제한됩니다(비용·지연 실측 비교는 뒤의 통합 비교표 참조).

### 3.3 HippoRAG 2: 개인화 PageRank(PPR) 멀티홉 문단 확산

**풀려는 문제:** 멀티홉 질문에서 LLM이 매 홉마다 추론과 검색을 반복하면 비용과 지연이 치솟습니다. **HippoRAG 2**([Gutiérrez et al., ICML 2025](https://arxiv.org/abs/2502.14802))는 그래프 위에서 **개인화 PageRank(PPR)**를 단 한 번 계산해 멀티홉 문단 순위를 매깁니다.

**수식 전에 잡는 직관(동전 던지기 산책자):** 질문의 핵심 개체 `S`(대성모터스 7호점)와 `K`(손해사정인 김주원)에서 산책자가 출발한다고 상상해 봅시다. 매 걸음마다 동전을 던집니다(앞면 확률 $$c = 0.5$$).

- **앞면이 나오면:** 지금 서 있는 노드에 연결된 이웃 노드 중 하나로 무작위 이동합니다.
- **뒷면이 나오면:** 즉시 출발점 `S` 또는 `K`로 순간이동(재시작)합니다.

이 산책을 충분히 오래 반복했을 때 산책자가 각 문단에 머문 시간 비율이 곧 PPR 점수입니다. `S`와 `K` 양쪽 모두에서 짧은 경로로 닿는 문단일수록 산책자가 자주 방문해 가장 높은 점수를 받습니다.

**HippoRAG 1 → 2의 핵심 개선과 3종 간선 그래프:** 선행 연구 [HippoRAG 1(NeurIPS 2024)](https://arxiv.org/abs/2405.14831)은 질문에서 개체를 뽑는 질의 개체명 인식(NER, 48%)과 문장에서 자유 트리플을 뽑는 OpenIE(28%)에서 오류의 76%가 발생했습니다. HippoRAG 2는 세 가지를 바꿨습니다. ① **OpenIE 구-구 트리플 간선**, **문단-구 포함 간선**, 그리고 **동의어 간선(synonymy edge)** 세 종류를 한 그래프에 통합했습니다. 여기서 동의어 간선은 오프라인에서 모든 구 노드 쌍의 임베딩 코사인 유사도가 임계값(예: 0.8) 이상이면 자동으로 이어 주는 연결선으로, 비싼 LLM 엔티티 병합 없이도 산책자가 `"대성7호점"`에서 `"대성모터스 7호점"`으로 바로 건너뛰게 해 줍니다. ② **문단 노드 자체를 그래프에 포함**시켜 원문 문맥을 잃지 않고 구와 문단이 점수를 주고받게 했습니다. ③ 오류가 잦던 질의 NER을 없애고, 임베딩으로 상위 5개 후보 트리플을 뽑아 LLM이 "질문과 실제 관련 있는가"만 1회 거르는 **인식 메모리(Recognition Memory) 필터**로 바꿨습니다. 예를 들어 후보에 섞인 잡음 트리플 `(김주원, 점심식사, 구내식당)`은 버리고 `(대성모터스 7호점, 수리, CL00044)`와 `(CL00044, 담당, 김주원)`만 진짜 시드 트리플 집합 $$T'$$로 남깁니다(남는 트리플이 없으면 일반 벡터 검색으로 폴백).

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: HippoRAG 2 공식 방법론 도식(Figure 1). 오프라인에서 OpenIE 트리플·동의어 간선·문단 노드를 통합 그래프에 넣고, 온라인에서 질의-트리플 검색과 인식 메모리 필터를 거쳐 PPR로 문단 순위를 매깁니다">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 공식 방법론 Figure 1 도식. Offline Indexing은 문단에서 OpenIE 트리플·동의어 간선·문단 노드를 구축하고, Online Retrieval & QA는 트리플·문단 검색 뒤 recognition memory 필터, 시드 가중치 부여, PPR 그래프 탐색을 거쳐 답변을 생성한다." />
</a>

*그림: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802)(ICML 2025), 공식 저장소 [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) 방법론 도식. [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

**핵심 수식:** 필터를 통과한 트리플 중 각 구 노드 $$p$$를 포함하는 부분집합 $$T'_p \subseteq T'$$로 구 노드 시드 $$r_p$$와 문단 사전 시드 $$r_d$$를 정합니다($$T'_p$$가 비어 있으면 $$r_p = 0$$; `0.05`는 단순 키워드 겹침 문단이 멀티홉 경로 점수를 덮지 못하게 억제하는 가중치입니다).

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

정규화한 유사도 $$\hat{\sigma}$$로 만든 시드들을 총합 1이 되게 맞춘 것이 시드 벡터 $$\mathbf{v}$$입니다. 각 행 합이 1인 전이 행렬 $$P$$와 감쇠 계수 $$c$$(웹 PageRank의 0.85보다 낮은 0.5를 써서 1~2홉에 집중)로 정상 분포 $$\mathbf{x}$$를 계산합니다([Haveliwala et al., 2003](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf)).

$$\mathbf{x}^{(t+1)} = c\,P^{\top}\mathbf{x}^{(t)} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

위첨자 $$(t)$$는 반복 횟수이고, 전치 행렬 $$P^{\top}$$는 각 노드 $$j$$로 **들어오는 확률**을 합산하기 위해 씁니다. 오른쪽 식은 이론적 닫힌 해이고, 실제 코드에서는 $$O(N^3)$$ 역행렬 대신 희소 행렬 곱을 10~30회 돌리는 왼쪽 반복 계산을 씁니다.

**보험 예제(7노드 이분 그래프의 단계별 PPR 표):** 구 3개(`S` 대성모터스 7호점, `K` 손해사정인 김주원, `T` 견인 기사)와 메모 4개(`M1: T,S`, `M2: S,K`, `M3: K`, `M4: T`)가 구↔메모 사이로만 연결된 **이분 그래프**를 생각해 봅시다. `S=0.5, K=0.5` 시드($$r_d=0, c=0.5$$)로 시작하면 점수가 단계마다 아래 표처럼 흐릅니다 *(소수 셋째 자리 짝수 반올림 기준; 수렴 행 표기 합 1.001은 반올림 차이)*.

| 반복 단계 | 구 `S` | 구 `K` | 구 `T` | **M2** *(S, K)* | **M1** *(T, S)* | **M3** *(K)* | **M4** *(T)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t = 0` (시드) | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `t = 1` (1홉) | 0.250 | 0.250 | 0.000 | **0.250** | 0.125 | 0.125 | 0.000 |
| `t = 2` (진동·`T` 도달) | 0.344 | 0.375 | 0.031 | 0.125 | 0.062 | 0.062 | 0.000 |
| `t = 3` (`M4` 누출 시작) | 0.297 | 0.312 | 0.016 | **0.180** | 0.094 | 0.094 | 0.008 |
| **수렴 (`∞`)** | **0.311** | **0.332** | **0.024** | **0.161** | **0.084** | **0.083** | **0.006** |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 4-메모 이분 그래프의 PPR 계산 결과. M2가 두 시드(S, K)를 모두 잇기 때문에 1위(0.161)에 오르지만, 무관한 M4도 0.006을 받으며 PPR은 빠짐없는 집합이 아니라 순위 목록을 반환합니다">
  <img src="/assets/images/ppr-example.png" alt="구 S, K, T와 메모 M1~M4 이분 그래프에서 계산된 PPR 점수(M2 0.161, M1 0.084, M3 0.083, M4 0.006)를 보여 주는 Excalidraw 도식." />
</a>

**`t=0 → t=1` 손계산 확인:** 위 표의 `0.250`과 `0.125`가 공식에서 어떻게 나왔는지 한 걸음만 직접 계산해 보면 감이 확실히 옵니다.
- `t=0`에서 `S`(질량 `0.5`)는 이웃 2개(`M1`, `M2`)를 가지므로 각각 절반(`0.25`)씩 보내고 이동 확률 $$c=0.5$$를 곱해 `M1`과 `M2`에 각각 `0.125`를 전달합니다.
- `K`(질량 `0.5`)도 이웃 2개(`M2`, `M3`)에 똑같이 `0.125`씩 전달합니다.
- 그 결과 `t=1`에서 **`M2`는 양쪽 시드가 모여 `0.125 + 0.125 = 0.250`**, `M1`과 `M3`은 `0.125`가 되고, `S`와 `K`에는 재시작 항 $$(1-0.5) \times 0.5 = 0.250$$이 남습니다. 이어지는 `t=2`에서는 메모(`M1, M2, M3`)에 있던 점수가 다시 구(`S, K, T`)로 튕겨 돌아오므로 이분 그래프 특유의 진동이 나타납니다.

표에서 세 가지 직관이 한눈에 보입니다. ① 두 시드를 모두 잇는 **`M2`가 1위(0.161)**를 지킵니다. ② 막다른 잎 `M3`이 점수를 `K`로 100% 되돌려 주는 반면 `M1`은 절반을 `T`로 흘려보내므로 **`K(0.332) > S(0.311)`**가 됩니다. ③ **`t=3`부터 무관한 `M4`에도 점수가 번지고**, 검색기는 상위 몇 개(예: 5개)에서 결과를 자르므로 조건에 맞는 메모가 9건이면 최소 4건이 탈락합니다. 즉 PPR은 멀티홉 단서 순위 매기기에 뛰어나지만, 빠짐없는 전수 목록(Q2)은 정형 SQL이 맡아야 합니다.

### 3.4 Zep / Graphiti: 시간이 흐르며 바뀌는 이중 시간 메모리

**풀려는 문제:** 앞의 세 계열은 내용이 고정된 정적 문서를 전제로 합니다. 반면 실제 보험 심사 에이전트에서는 *"청구 `CL00044`의 담당자가 1월 20일 김주원(`AJ03`)에서 박지훈(`AJ09`)으로 바뀌었다"*처럼 사실이 계속 변합니다. 새 간선만 덧붙이면 모순된 답이 나오고, 옛 간선을 `DELETE`하면 과거 시점 감사 질문에 답할 수 없습니다.

오픈소스 시간 지식 그래프 엔진 **Graphiti**와 호스팅 플랫폼 **Zep**([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956); 상세 리뷰는 [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](/paper-reviews/retrieval-augmented-generation/2025/01/20/zep-a-temporal-knowledge-graph-architecture-for-agent-memory.html))는 3계층 서브그래프(원문 보존 에피소드 $$\mathcal{G}_e$$, 엔티티·간선 $$\mathcal{G}_s$$, 커뮤니티 $$\mathcal{G}_c$$)와 **이중 시간(bi-temporal) 모델**로 이 문제를 풉니다. 여기서 커뮤니티 $$\mathcal{G}_c$$는 새 노드가 들어올 때마다 전체 Leiden을 다시 돌리지 않고 **이웃 다수결 라벨 전파**로 갱신합니다. 예를 들어 새 손해사정인 `AJ09(박지훈)`가 이미 `"강남 정비 사기"` 군집에 속한 청구 3건에 연결되면, `AJ09`의 직계 이웃만 $$O(\text{차수})$$로 훑어 다수결 군집 라벨을 즉시 부여합니다.

**이중 시간의 직관(`git log`의 작성일 vs 커밋일 비유):** Git 커밋에 코드를 실제 작성한 시각(`author date`)과 저장소에 반영된 시각(`commit date`)이 따로 찍히듯, 모든 간선에 두 시간축을 분리해 기록합니다.

- **사건 타임라인 $$T$$ (`t_valid`, `t_invalid`):** 그 사실이 **현실 세계에서 언제 참이었는가**
- **트랜잭션 타임라인 $$T'$$ (`t'_created`, `t'_expired`):** **우리 시스템이 그 사실을 언제 알았는가**

**표 A — 정상 변경의 지연 입력:** 담당자가 1월 14일 `AJ03`에서 1월 20일 `AJ09`로 교체됐고, 시스템에는 1월 25일 입력됐다고 가정해 봅시다. Graphiti는 옛 간선을 지우지 않고 `t_invalid`와 `t'_expired`를 찍어 비손실로 닫습니다.

| 간선(사실) | `t_valid` (현실 시작) | `t_invalid` (현실 종료) | `t'_created` (시스템 기록) | `t'_expired` (시스템 만료) |
|---|---|---|---|---|
| **1번:** `CL00044 → AJ03(김주원)` | `2026-01-14` | `2026-01-20` *(자동 닫힘)* | `2026-01-14` | `2026-01-25` *(비손실 만료)* |
| **2번:** `CL00044 → AJ09(박지훈)` | `2026-01-20` | `null` *(현재 유효)* | `2026-01-25` | `null` |

<a href="/assets/images/zep-bitemporal-timeline.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Zep / Graphiti의 이중 시간 모델(사건 타임라인 T vs 트랜잭션 타임라인 T'). 담당 손해사정인이 1월 20일 김주원(AJ03)에서 박지훈(AJ09)으로 바뀌고 1월 25일 시스템에 반영될 때, 옛 간선을 지우지 않고 t_invalid·t'_expired로 닫아 현재 조회, 과거 시점 조회, 감사 추적을 모두 지원합니다">
  <img src="/assets/images/zep-bitemporal-timeline.png" alt="청구 CL00044의 담당 손해사정인이 2026-01-20 김주원(AJ03)에서 박지훈(AJ09)으로 바뀌고 시스템에는 2026-01-25 입력된 상황을 사건 타임라인 T(t_valid, t_invalid)와 트랜잭션 타임라인 T'(t'_created, t'_expired) 두 축으로 표현한 도식. 하단 3개 질의 카드가 현재 상태 조회(박지훈), 1월 18일 시점 조회(김주원), 1월 22일 감사 조회(시스템은 아직 김주원으로 인지)를 구분해 보여 준다." />
</a>

이 2행 구조에서 세 가지 시간 질의가 정확히 갈라집니다.

1. **현재 담당자:** `t_invalid IS NULL AND t'_expired IS NULL` → 박지훈(`AJ09`)
2. **1월 18일 현실 시점 담당자:** `t_valid <= 01-18 AND (t_invalid IS NULL OR 01-18 < t_invalid)` → 김주원(`AJ03`)
3. **1월 22일 감사 시점에 시스템이 인지한 담당자:** `t'_created <= 01-22 AND (t'_expired IS NULL OR 01-22 < t'_expired)` → 김주원(`AJ03`)

**표 B — 1월 27일 소급 정정 시 `T'` 조건을 빼먹으면 벌어지는 버그:** 만약 1월 27일에 *"실제 인계일은 1월 20일이 아니라 1월 19일이었다"*는 소급 정정까지 구멍 없이 감사할 수 있는 일반 SQL:2011 이중 시간 테이블로 확장하면 행이 다섯 개로 늘어납니다.

| 행 | 담당자 | `T` (현실 유효 구간) | `T'` (시스템 유효 구간) | 역할 |
|---|---|---|---|---|
| 1 | `AJ03` | `[01-14, null)` | `[01-14, 01-25)` | 1월 25일 이전 시스템 인지 이력 보존(종료 미인지) |
| 2 | `AJ03` | `[01-14, 01-20)` | `[01-25, 01-27)` | 1월 25일 갱신 후 27일 정정 전까지 인지된 과거 구간 |
| 3 | `AJ09` | `[01-20, null)` | `[01-25, 01-27)` | 1월 27일 정정으로 만료된 구버전 활성 행 |
| 4 | `AJ03` | `[01-14, 01-19)` | `[01-27, null)` | 정정된 최신 이력(1월 19일 종료) |
| 5 | `AJ09` | `[01-19, null)` | `[01-27, null)` | 정정된 현재 활성 담당자 |

이 상태에서 `T'` 조건을 빼먹고 "1월 19일 담당자"만 조회하면 **1번 행(`AJ03`, `[01-14, null)`)·2번 행(`AJ03`, `[01-14, 01-20)`)과 5번 행(`AJ09`, `[01-19, null)`)이 동시에 걸려 담당자가 두 명으로 충돌**합니다. 반면 `T'` 조건을 함께 걸면 1월 22일 기준 조회(1번 행 `AJ03`), 1월 26일 감사 시점의 1월 18일 조회(2번 행 `AJ03`), 최신 시점의 1월 19일 조회(5번 행 `AJ09`)까지 모든 `(T, T')` 조합에 구멍 없이 답할 수 있습니다. *(단, 비손실 보존은 GDPR 삭제권과 충돌하므로 개인정보는 별도 하드 삭제나 암호화 키 파기 예외 절차를 두어야 합니다.)*

**검색 구조와 벤치마크:** Zep은 구축 시점에 추출·모순 탐지 LLM 호출을 집중합니다. 기본 질의 경로에서는 생성형 LLM 없이 **코사인 유사도 + BM25 키워드 검색 + 그래프 BFS(너비 우선 탐색)** 세 결과를 병렬로 모읍니다. 이때 코사인 유사도(`0~1`)와 BM25 점수(`0~35+`)는 척도가 전혀 달라 단순 합산할 수 없으므로, 원점수 대신 각 목록의 순위 $$r$$만 쓰는 $$\frac{1}{k_{\text{rrf}}+r}$$($$k_{\text{rrf}} = 60$$) **RRF(Reciprocal Rank Fusion)**로 합칩니다. 이어서 이미 뽑힌 메모와 임베딩이 너무 비슷한 중복 후보에 벌점을 주는 **MMR(Maximal Marginal Relevance)**로 다양한 사실을 확보하고, 교차 인코더 재순위(`BGE-m3`, `bge-reranker-v2-m3`)로 최종 후보를 고릅니다.

| 벤치마크 (모델) | 기준선 | Zep / Graphiti | 비고 |
|---|---|---|---|
| **DMR** *(다중 세션 기억, `gpt-4-turbo`)* | MemGPT 93.4% | **94.8%** | 기존 메모리 기준선 대비 소폭 우세 |
| **LongMemEval** *(장기 다중 세션, `gpt-4o-mini`)* | 전체 컨텍스트 55.4% | **63.8%** | 응답 지연 약 90% 단축 |
| **LongMemEval** *(장기 다중 세션, `gpt-4o`)* | 전체 컨텍스트 60.2% | **71.2%** | 평균 컨텍스트 115,000 → 1,600토큰 |

다만 단일 세션 안의 어시스턴트 발언 회상(`single-session-assistant`)에서는 전체 컨텍스트보다 약하므로, 짧은 단발 대화보다 시간이 흐르며 상태가 바뀌는 장기 다중 세션 메모리에 적합합니다.

### 3.5 비그래프 계층 요약 트리 대안: RAPTOR

**풀려는 문제:** 300쪽짜리 자동차보험 표준 약관처럼 긴 단일 문서에서 세부 조항과 장·절 흐름을 동시에 찾고 싶을 때 굳이 개체 그래프를 뽑아야 할까요? **RAPTOR**([Sarthi et al., ICLR 2024](https://arxiv.org/abs/2401.18059); 상세 리뷰는 [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](/paper-reviews/retrieval-augmented-generation/2024/01/31/raptor-recursive-abstractive-processing-for-tree-organized-retrieval.html))는 개체 그래프 없이 계층 요약 트리만 만드는 대안입니다.

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 그래프 없는 계층 트리 대안인 RAPTOR의 구축 과정(Figure 1). 원문 청크를 소프트 군집화·요약해 상향식 트리를 만들고, 질의 시 모든 층을 펼쳐 벡터 유사도로 검색합니다">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR 논문 Figure 1 도식. 왼쪽에 잎 노드에서 뿌리 노드로 이어지는 계층 요약 트리가, 가운데에 임베딩 군집화와 LLM 요약 반복 루프가, 오른쪽에 Contents of a node(인덱스 #8, 자식 노드 2와 3, 요약 텍스트, 텍스트 임베딩 벡터)가 표시돼 있다." />
</a>

*그림: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)(ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

동작은 깔끔한 네 단계입니다.

1. **청킹·임베딩:** 문서를 약 100토큰 청크로 잘라 임베딩합니다.
2. **UMAP 차원 압축:** SBERT 768차원·OpenAI 1,536차원 같은 고차원 공간에서는 가우시안 공분산 행렬 추정이 수치적으로 불안정해지고 거의 모든 쌍의 거리가 비슷해지므로, 국소 이웃 구조를 보존하며 약 10차원 수준으로 압축합니다.
3. **GMM 소프트 군집화:** 한 청크를 중심 1개에만 강제 배정하는 k-means와 달리, 가우시안 혼합 모델(GMM)은 임계값 이상인 여러 군집에 동시 소속을 허용합니다(군집 개수는 모델 복잡도 벌점을 반영하는 정보 기준 BIC로 자동 선택). 덕분에 "무면허 운전 면책 및 사고부담금 특약" 조항이 **면책 사유** 군집과 **사고부담금** 군집 양쪽 요약에 모두 반영됩니다.
4. **재귀 요약과 펼친 트리(Collapsed Tree) 검색:** 자동차보험 약관에 이 과정을 돌리면 아래 같은 3층 트리가 만들어집니다.
   - **Level 0 (원문 잎 청크, ~100토큰):** `제4조 ①(고의 사고 면책)`, `제4조 ②(무면허 운전 면책)`, `특약 제2조(무면허 사고부담금 1,000만 원)`, `제12조(사고부담금 산정)`
   - **Level 1 (소프트 군집 LLM 요약):** `Summary-A(면책 사유 종합)`에는 `제4조 ①②`와 `특약 제2조`가, `Summary-B(사고부담금 종합)`에는 `제12조`와 `특약 제2조`가 양쪽 모두 들어갑니다.
   - **Level 2 (뿌리 요약):** `Summary-Root(보상·면책 전체 체계)`

   질의 시 뿌리부터 층을 고정해 내려가는 하향식 탐색(Tree Traversal)은 잘못된 가지를 자르면 세부 조항을 놓치기 쉽습니다. 반면 RAPTOR의 **펼친 트리(Collapsed Tree)**는 Level 0·1·2 모든 노드를 하나의 평면 벡터 인덱스에 펼쳐 놓고 토큰 예산 안에서 상위 노드를 한 번에 꺼냅니다. 그래서 *"무면허 운전 면책과 사고부담금 구조는?"*을 물으면 큰 그림(`Summary-A`)과 정확한 금액(`특약 제2조` 1,000만 원)을 **추가 LLM 호출 0회**로 동시에 회수합니다(단, 문서 수정·삭제 시 영향받는 가지를 다시 군집화·요약해야 합니다).

| QuALITY 벤치마크 비교 조건 | 기준선 | RAPTOR | 해석 |
|---|---|---|---|
| **비통제 비교** *(리더 모델 불일치)* | DeBERTaV3 CoLISA 62.3% | GPT-4 RAPTOR 82.6% (+20.3%p) | 모델 체급 차이가 크게 섞임 |
| **동일 리더 통제 비교** *(GPT-3 통일)* | 밀집 벡터 검색(DPR) 60.4% | GPT-3 RAPTOR 62.4% (+2.0%p) | 긴 단일 문서·매뉴얼용 경량 대안으로 이해하는 것이 정확 |

### 3.6 한눈에 비교 + 그래프 직렬화의 숨은 함정

다섯 기법의 구조적 차이와 실측 비용을 두 표로 나누어 비교해 보겠습니다.

#### 표 1. 구조·갱신·적합 질문 비교

| 계열 / 기법 | 미리 만드는 인덱스 | 갱신·문서 삭제 특성 | 질의당 LLM 호출 | 가장 잘 맞는 질문 |
|---|---|---|---|---|
| **Microsoft GraphRAG** *(정적)* | 추출 그래프 + Leiden 보고서 | 전체 재구축 중심(단일 삭제 어려움) | Local 1회 / Global 다수 map + reduce 1회 | 말뭉치 전역 요약(Global), 개체 주변(Local) |
| **LightRAG** *(정적)* | 추출 그래프 + KV 프로필 + 벡터 3종 | 합집합 + LLM 설명 병합(단일 삭제 까다로움) | 2회 (이중 키워드 + 답변) | 주기적 갱신 문서의 개체·주제 혼합 |
| **HippoRAG 2** *(정적)* | OpenIE 구 그래프 + 문단 노드 | 증분 추가·출처별 제거 비교적 용이 | 2회 (트리플 필터 + 답변) | 멀티홉 관계 단서, 사실 QA |
| **Zep / Graphiti** *(동적)* | 3계층 서브그래프 + 이중 시간 간선 | 비손실 간선 무효화 + 라벨 전파 | 기본 1회 (답변 생성) | 사실이 변하는 에이전트 장기 메모리 |
| **RAPTOR** *(비그래프 트리)* | 재귀 요약 트리 | 영향 가지 재군집·재요약 필요 | 1회 (전 층 벡터 검색 + 답변) | 긴 단일 문서의 세부+흐름 동시 검색 |

#### 표 2. 동일 말뭉치 실측 인덱싱·질의 비용 (HippoRAG 2 Table 12 기준)

| 기법 | 인덱싱 입력 토큰 | 구축 시간 | 질의당 지연 | 비고 |
|---|---:|---:|---:|---|
| **Microsoft GraphRAG** *(Local)* | 1억 1,550만 (~9,900/문단) | 277분 | 10.7초 | Global 모드는 지연·비용 훨씬 큼 |
| **LightRAG** *(Local)* | 6,850만 | 235분 | 13.3초 | 토큰 약 40% 절감, 커뮤니티 재구축 없음 |
| **HippoRAG 2** | 920만 | 99.5분 | 1.2초 | MS GraphRAG 대비 토큰 12배 이상 절감, 지연 약 9배 단축 |
| **RAPTOR** | 170만 | 100.5분 | 0.6초 | 토큰 최소이나 UMAP·GMM·층별 순차 요약 대기 병목 |

*측정 조건: Llama-3.3-70B-Instruct, 다중 홉 QA 벤치마크 MuSiQue 11,656문단 기준([Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)). 동적 메모리 계열인 Zep/Graphiti는 장기 대화 LongMemEval(컨텍스트 115,000→1,600토큰, 지연 ~90% 단축) 기준입니다.*

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: 같은 보험 메모 그래프 위에서 정적 문서 GraphRAG 세 기법(Microsoft GraphRAG, LightRAG, HippoRAG 2)과 트리 대안 RAPTOR가 한 번의 질의로 읽는 범위와 LLM 호출 횟수 비교(동적 메모리 계열인 Zep/Graphiti는 별도 시간축 구조이므로 미포함)">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="Microsoft GraphRAG(Global/Local), LightRAG, HippoRAG 2와 트리 대안 RAPTOR가 보험 메모 그래프에서 한 질의당 조회하는 노드·문단 범위와 인덱싱·질의 LLM 호출 횟수를 나란히 비교한 Excalidraw 도식." />
</a>

**숨은 함정 — 그래프 직렬화(Serialization):** 어느 계열을 쓰든 마지막에는 2차원 부분 그래프를 프롬프트용 1차원 문자열로 펼쳐 넣어야 합니다. 똑같은 두 관계도 표현 형식에 따라 LLM 이해도가 크게 달라집니다.

```text
# 1) 인접 리스트: CL00044: [S07, AJ03]
# 2) 트리플 목록: (CL00044, REPAIRED_AT, S07), (CL00044, HANDLED_BY, AJ03)
# 3) 자연어 문장: 청구 CL00044 차량은 대성모터스 7호점(S07)에서 수리됐고, 손해사정인 김주원(AJ03)이 담당했다.
```

Google Research의 [Talk like a Graph(2023)](https://arxiv.org/abs/2310.04560)는 직렬화 형식만 바꿔도 정확도가 **4.8~61.8%** 흔들리며, 예시 없는 조건에서 2023년 기준 PaLM 62B는 어떤 직렬화를 써도 노드·간선 개수 세기 정확도가 **25%**를 넘지 못했다고 보고했습니다. 최신 대형 모델이 작은 그래프에서 더 나아졌더라도, 대규모 건수 집계는 여전히 SQL 몫입니다.

## 4. 통제 벤치마크가 드러낸 GraphRAG의 진짜 성적표

초기 GraphRAG 논문들이 보고한 큰 폭의 승률은 실험 조건을 공평하게 맞추면 상당 부분 줄어듭니다. 과투자를 피하려면 통제 벤치마크가 드러낸 사실을 먼저 확인해야 합니다.

### 4.1 왜 초기 논문 수치는 부풀려져 보이는가 (토큰 예산과 순서 편향)

[Han 등(KDD 2026 v4)](https://arxiv.org/abs/2502.11371)은 청크 크기 약 256토큰, 동일 임베딩, 상위 10개 검색, 추출기 `GPT-4o-mini`, 생성기 `Llama-3.1-8B/70B`로 실험 조건을 똑같이 맞췄습니다. 그 위에서 기본 1회 검색(**Vanilla**), 재정렬(**Rerank**), 그리고 생각의 사슬(CoT) 추론 한 단계마다 새 검색을 번갈아 끼워 넣는 반복 검색(**IRCoT**, Interleaving Retrieval with Chain-of-Thought) 세 모드로 공정 비교했습니다.

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Han et al.(KDD 2026)의 단일 홉(NQ)과 멀티홉(MultiHop-RAG) 통제 실험. 단일 홉에서는 벡터 RAG가, 멀티홉에서는 HippoRAG 2가 가장 앞섭니다">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1 그래프. NQ와 MultiHop-RAG에서 RAG, RaptorRAG, Community-GraphRAG(Local), HippoRAG 2의 성능을 Rerank, Vanilla, IRCoT별로 비교한 꺾은선 그래프." />
</a>

*그림: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371)(KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

가장 눈여겨볼 발견은 **숨겨진 프롬프트 토큰 격차**입니다. 기본 설정에서 벡터 RAG는 `10 × 256 ≈ 2,560`토큰만 읽고 있었던 반면, Community-GraphRAG는 엔티티·간선·보고서·청크를 모두 합쳐 **2.7~4.5배(약 7,000~11,500토큰)** 더 많은 문맥을 프롬프트에 넣고 있었습니다. 벡터 RAG에도 똑같은 토큰 예산을 주자 격차가 거의 사라졌습니다.

| 평가 항목 (Han et al., KDD 2026) | 일반 벡터 RAG | GraphRAG 계열 | 핵심 해석 |
|---|---|---|---|
| **단일 홉 NQ** *(8B Vanilla, F1)* | **64.78%** | Local 63.01% | 단순 사실 조회는 벡터 RAG 우세 |
| **멀티홉 MultiHop-RAG** *(8B Vanilla, ACC)* | 기준선 | **HippoRAG 2 70.27%** | 멀티홉에서는 HippoRAG 2 선두 |
| **답 없는 Null 질문** *(8B, ACC)* | **96.01%** | Global **19.27%** | Global은 넓은 요약으로 헛답변 빈발 |
| **토큰 예산 통제 MultiHop-RAG** *(70B, 부록 C)* | 65.77% → **71.01%** | Community 71.17% | 예산 맞추면 사실상 대등(시간 질문=GraphRAG, 추론=RAG) |
| **다중 문서 요약 ODSum-Story** *(ROUGE-2 · BERTScore)* | **벡터 RAG 우세** | Community 열세 | 스토리 요약은 벡터 RAG가 앞섬 |
| **MultiHop-RAG 인덱싱 시간** | **135초** | Community **5,560초 (41배)** | 구축 비용 격차가 매우 큼 |

*지표 읽기: F1은 정밀도·재현율 조화평균, ACC는 정답 정확도, ROUGE-2는 2단어 겹침 요약 지표, BERTScore는 임베딩 기반 의미 유사도입니다.*

각 실험에서 **왜 그런 승패가 났는지** 원인 메커니즘을 파악해 두면 실무 선택 기준이 훨씬 또렷해집니다.

- **Null 질문(`Global 19.27%` vs `RAG 96.01%`):** 벡터 RAG는 답과 무관한 원문 청크가 그대로 보이므로 LLM이 "모른다"고 깔끔하게 기권합니다. 반면 Global Search는 추상적이고 폭넓은 커뮤니티 요약문을 넘겨주어, LLM이 얼핏 그럴듯한 단서를 엮어 헛답변을 지어내도록 유혹합니다.
- **단일 홉(NQ)과 스토리 요약(ODSum-Story):** 개체 추출 과정에서 정답 엔티티의 약 34%가 빠지고 사건의 시간순 서사가 짧은 트리플 조각으로 부서지므로, 원문 표현과 문맥 순서를 그대로 보존하는 벡터 RAG가 유리합니다.
- **토큰 예산 통제(`65.77% → 71.01%` vs `71.17%`):** 기본 설정에서 Community-GraphRAG는 벡터 RAG보다 2.7~4.5배 많은 문맥 토큰을 쓰고 있었습니다. 벡터 RAG에도 똑같이 약 1만 토큰(35~40개 청크)을 주자 빠졌던 멀티홉 단서 대부분이 회수됐고, 그래프 구조의 순수 우위는 시간순·비교형 멀티홉 질문 위주로 좁혀졌습니다.

여기에 **LLM-as-a-Judge(LLM 자동 채점)의 제시 순서 편향**도 크게 작용합니다. 같은 연구의 회의록 요약(QMSum) 평가에서 A/B 답의 제시 순서를 뒤집자, GPT-4o 판정자의 GraphRAG-Local **포괄성** 승률이 `0.97`(먼저 제시)에서 `0.12`(나중 제시)로 뒤집혔습니다. 순서를 보정하자 **다양성**은 Global이, **포괄성**은 벡터 RAG가 앞섰습니다. LightRAG 논문이 보고한 GraphRAG 대비 UltraDomain 쌍대 비교 승률(49.6~54.8%) 역시 순서 교차를 통제하지 않은 수치입니다.

### 4.2 질문 난이도별 승자와 정제 KG·RL 비교 함정

[GraphRAG-Bench(ICLR 2026)](https://arxiv.org/abs/2506.05690)가 질문 난이도를 나누어 평가한 결과에서도 승자는 유형마다 분명히 갈렸습니다.

| 질문 난이도 (소설 세트, GPT-4o-mini) | 1위 기법 | 생성 정확도(ACC %) 비교 |
|---|---|---|
| 단순 사실 조회 | **재순위 벡터 RAG** | 60.92% (HippoRAG 2 60.14% / Local 49.29%) |
| 복합 추론 | **HippoRAG 2** | 53.38% (재순위 벡터 RAG 42.93%) |
| 문맥 요약 | **GraphRAG Local** | 64.40% (재순위 벡터 RAG 51.30%) |

여기서도 원인이 분명합니다. **HippoRAG 2**가 복합 추론에서 앞선 이유는 원문 문단 노드를 그래프 안에 그대로 둔 채 PPR로 2~3홉 너머 문단까지 점수를 확산했기 때문이고, **GraphRAG Local**이 문맥 요약에서 앞선 이유는 특정 개체(`대성모터스 7호점`) 주변의 1~2홉 이웃과 커뮤니티 보고서를 한꺼번에 모아 완전한 인물·업체 프로파일을 조립해 주었기 때문입니다.

한편 논문에서 GraphRAG가 벡터 RAG를 압도하는 사례 상당수는 문서에서 막 뽑은 그래프가 아니라 **사람이 정제한 공개 KG(Freebase·Wikidata)**나 **강화학습(RL)으로 추가 학습한 에이전트**를 씁니다. 조건을 분리해 보면 차이가 분명합니다.

| 조건 | 대표 기법 | 벤치마크 성능 | 왜 일반 문서 GraphRAG와 다른가 |
|---|---|---|---|
| **정제 공개 KG + GPT-4** | [Think-on-Graph (ICLR 2024)](https://arxiv.org/abs/2307.07697) | Freebase WebQSP **Hits@1(1순위 적중률) 82.6%** | 추출 노이즈가 없는 정제 KG 위에서 매 홉 가지치기 |
| **강화학습(GRPO) 7B 에이전트** | [Graph-R1 (ICML 2026)](https://arxiv.org/abs/2507.21892) | 6개 QA 평균 **F1 57.82%** | 정답 보상으로 검색·추론 정책을 별도 강화학습 |
| **별도 학습 없는 7B 추출 그래프** | Graph-R1 동일 표 기준선 | GraphRAG **24.87%** / HippoRAG 2 **25.49%** | 소형 모델이 뽑은 잡음 트리플과 직렬화 서브그래프를 해석하지 못해 오히려 일반 벡터 RAG(**32.05%**)보다 하락 |

### 4.3 한국어 문서 적용 함정과 공정 평가 4원칙

실무에서 한국어 업무 문서에 도입할 때는 두 가지를 더 챙겨야 합니다.

1. **집계(`GROUP BY`) 불가:** 추출 누락과 직렬화 한계 때문에 문서 추출 GraphRAG로 건수·합계를 세는 것은 구조적으로 불안정합니다.
2. **한국어 조사·띄어쓰기 노드 분열:** [Microsoft GraphRAG 문서](https://microsoft.github.io/graphrag/index/methods/)의 경량 명사구 추출(FastGraphRAG)은 영어 도구(spaCy·NLTK)에 기대므로 한국어에 그대로 쓰면 `"대성모터스 7호점에"`, `"대성모터스 7호점은"`, `"대성모터스7호점이"`가 세 개의 별도 노드로 쪼개집니다. 표본 문서 20~30건으로 $$F_{GC}$$와 중복률을 먼저 잰 뒤 **형태소 분석(Kiwi·Mecab), 공백 정규화, 조사 제거 추출 프롬프트, 마스터 ID 연결**을 함께 적용해야 합니다.

사내 데이터로 벡터 RAG와 GraphRAG를 공정하게 A/B 검증할 때는 네 가지 통제 원칙을 지킵니다.

- **동일 컨텍스트 토큰 예산:** 양쪽에 넘기는 프롬프트 토큰 상한을 똑같이 맞춥니다.
- **판정자 A/B 순서 교차(swap):** LLM 채점 시 답 제시 순서를 뒤집어 두 번 채점해 평균냅니다.
- **Null 질문 세트 포함:** 답이 없는 질문을 섞어 헛답변 비율을 함께 측정합니다.
- **질문 유형별 층화 집계:** 전체 평균 대신 단순 사실·멀티홉·전역 요약별 승률을 따로 집계합니다.

## 5. AWS GraphRAG 1: 관리형 Bedrock KB GraphRAG와 보안 경계

이제 AWS에서 GraphRAG를 구현하는 두 경로 중 첫 번째인 관리형 **Amazon Bedrock Knowledge Bases GraphRAG**를 살펴보겠습니다(2026년 12월 공식 문서 기준).

<a href="/assets/images/graphrag-bedrock-kb-acl.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: Bedrock KB GraphRAG 5단계 수명주기(고아 그래프 과금 함정 포함)와 GraphRAG 고유의 요약·커뮤니티 노드 ACL 기밀 유출 구조">
  <img src="/assets/images/graphrag-bedrock-kb-acl.png" alt="상단 A는 S3 문서, 청킹·추출, Neptune Analytics(최소 16 m-NCU), 하이브리드 질의, KB 삭제 시 Neptune 그래프가 남는 과금 함정 5단계를 보여 준다. 하단 B는 기밀 문서 A와 공개 문서 B가 하나의 공유 커뮤니티·Fact 요약 노드로 병합될 때 원문 청크 ACL 필터만으로는 일반 사용자에게 기밀 요약이 새어 나가는 문제와 3가지 완화 전략(보안 등급별 그래프 분리, 간선·Fact 단위 ACL 태깅 및 홉 전 필터링, 교차 ACL 커뮤니티 요약 금지)을 도식화한다." />
</a>

### 5.1 관리형 5단계 파이프라인과 운영 전 네 가지 제약

Bedrock KB GraphRAG는 S3 문서를 읽어 **Amazon Neptune Analytics** 안에 AWS 관리형 고정 스키마 그래프와 고정 차원 벡터 인덱스를 자동 구축합니다([GraphRAG 개요](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html), [생성 가이드](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html), [GA 발표](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/)).

1. **S3 문서 입력:** 데이터 원본을 연결합니다(원본 수정·삭제 시 재동기화 필요).
2. **청킹·임베딩:** Neptune Analytics 벡터 인덱스 차원과 일치하는 모델로 임베딩합니다([벡터 인덱스](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html)).
3. **LLM 개체·관계 추출:** `CHUNK_ENTITY_EXTRACTION` 설정으로 지정한 모델(Claude Haiku, Amazon Nova 계열)이 청크별 엔티티·관계를 뽑습니다.
4. **그래프 적재:** 문서–청크–엔티티·사실·관계를 Neptune Analytics에 자동 연결합니다.
5. **하이브리드 검색:** 질문이 들어오면 벡터 검색 상위 청크에서 출발해 연결된 그래프 노드와 이웃 청크로 확장해 반환합니다(`Retrieve`는 청크·메타데이터 JSON, `RetrieveAndGenerate`는 인용 포함 답변 생성). 예를 들어 *"CL00044 정비업체의 다른 의심 사례는?"*을 물으면 5단계 벡터 검색이 먼저 `memo_CL00044` 청크를 찾고, Neptune Analytics 안의 공유 노드 `Entity("대성모터스 7호점")`을 건너뛰어 질문에 `CL00044`가 언급되지도 않은 `memo_CL00061` 청크까지 함께 회수합니다. 참고로 Microsoft GraphRAG와 달리 Leiden 커뮤니티 보고서는 만들지 않고 고정된 청크–엔티티·사실 확장 그래프만 구축합니다.

운영 투입 전에는 네 가지 제약을 먼저 따져 보아야 합니다.

- **고정 스키마와 한국어 전처리·승인 관문 부재:** 그래프 구축 파이프라인을 커스터마이징할 수 없어, 도메인 온톨로지나 한국어 형태소 전처리 프롬프트, 사람 검토 관문을 끼워 넣을 수 없습니다.
- **첫 벡터 검색 회수율 의존:** 벡터 유사도 상위 청크에서 탐색이 시작되므로 빠짐없는 목록(Q2)이나 전체 건수 집계에는 쓰지 않습니다.
- **서울 리전 미지원:** 2026년 12월 기준 버지니아 북부·오리건·아일랜드·프랑크푸르트·런던·도쿄·싱가포르 7개 리전만 지원합니다.
- **최소 `16 m-NCU` 상시 과금과 고아 그래프 함정:** 자동 축소(scale-to-zero)와 자동 확장이 없는 프로비저닝 용량(최소 16 m-NCU ≈ 16 GB)으로 24시간 과금되며, **지식 베이스를 삭제해도 밑에 생성된 Neptune Analytics 그래프는 지워지지 않아 계속 과금됩니다.** 테스트 후에는 Neptune 콘솔·CLI에서 그래프를 반드시 별도 삭제해야 합니다.

> **참고:** 간헐적 분석용으로 초 단위 과금되는 [Neptune Graph Sessions](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html)는 별도 분석 워크로드용이며 2026년 12월 기준 서울 리전은 미지원입니다.

### 5.2 GraphRAG 고유의 ACL 기밀 유출 함정

일반 벡터 RAG에서는 원문 청크마다 문서 접근 제어 목록(ACL) 메타데이터를 붙여 검색 시 필터링하면 기밀 문서를 숨길 수 있습니다. 하지만 GraphRAG에서는 **서로 다른 권한의 문서가 하나의 공유 엔티티·사실·요약 노드로 병합**되면서 새로운 유출 경로가 열립니다.

보험사 문서 두 건으로 실제 유출 장면을 따라가 봅시다.

- **문서 A `[법무팀 전용]`:** *"대성모터스 7호점이 허위 견적 공모 혐의로 검찰 수사를 받고 있다."*
- **문서 B `[전 직원 공개]`:** *"대성모터스 7호점은 3월 수리 12건을 처리했다."*
- **그래프 병합 요약 노드:** *"대성모터스 7호점은 3월 12건을 수리했으며 허위 견적 수사 리스크가 있다."*

일반 직원이 *"대성모터스 7호점 현황 알려 줘"*라고 물으면, 청크 ACL 필터가 문서 A의 원문은 막아도 **공유 요약·사실 노드를 밟는 순간 기밀 내용("검찰 수사")이 답변에 섞여 유출**됩니다(관리형 Bedrock KB GraphRAG는 Leiden 보고서를 만들지 않지만 교차 문서 엔티티·사실 병합은 동일하게 일어납니다).

권한 등급이 다른 문서를 다루는 사내 GraphRAG는 세 완화 전략의 트레이드오프를 비교해 설계해야 합니다.

| 완화 전략 | 동작 방식 | 핵심 트레이드오프 |
|---|---|---|
| **1. 등급·테넌트별 물리 그래프 분리** | 보안 등급마다 별도 그래프 구축 | 가장 안전하나 등급 수만큼 최소 `16 m-NCU` 비용 배가, 등급 간 연결 단절 |
| **2. 사실·간선 단위 ACL 교집합 필터링** | 병합된 사실에 허용 역할의 교집합 적용 후 홉 탐색 전 필터링 | 예를 들어 `Fact("대성모터스 7호점은 서울 강남구 소재")`가 공개 정비업체 목록과 법무팀 전용 수사 메모 양쪽에 모두 등장하면, 교집합 필터(`전 직원 ∩ 법무팀 전용 = 법무팀 전용`) 때문에 일반 손해사정인에게 업체 공개 주소까지 숨겨지는 **과도한 가림(재현율 붕괴)**이 생깁니다(반대로 합집합을 쓰면 기밀이 유출됨). 닫힌 Bedrock KB 내부에서는 구현 불가 |
| **3. 교차 ACL 커뮤니티 요약 금지** | Leiden 군집화 전에 ACL 경계로 그래프 분할 | 권한 조합이 늘수록 커뮤니티·인덱스 수가 지수적으로 급증 |

## 6. AWS GraphRAG 2: 오픈소스 `graphrag-toolkit`

Bedrock KB GraphRAG의 닫힌 스키마와 리전 제약을 넘어 문장 단위 출처 추적, 온톨로지 분류 필터, 한국어 전처리, 또는 이미 보유한 지식 그래프 탐색이 필요하면 AWS Labs의 Apache-2.0 오픈소스 [`graphrag-toolkit`](https://github.com/awslabs/graphrag-toolkit)을 씁니다. 비정형 문서용 **`lexical-graph`**와 기존 KG 탐색용 **`BYOKG-RAG`** 두 패키지로 나뉩니다.

### 6.1 `lexical-graph`: 3계층 모델과 보험 메모 질의 추적

개체 노드만 남기고 원문 구조를 버리는 일반 KG와 달리, 문서·청크·주제·문장 같은 텍스트(lexical) 계층을 함께 보존하기 때문에 **렉시컬 그래프**라 부릅니다([모델 문서](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx)).

<a href="/assets/images/graphrag-toolkit-lexical-graph.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: graphrag-toolkit 공식 3계층 lexical graph 모델. 계보 층(Source·Chunk), 요약 층(Topic·Statement·Fact), 엔티티-관계 층(Entity·RELATION)으로 나뉘며 Fact 노드가 서로 다른 문서의 Statement를 SUPPORTS 간선으로 잇습니다">
  <img src="/assets/images/graphrag-toolkit-lexical-graph.png" alt="graphrag-toolkit 공식 3계층 lexical graph 설계도. 상단 하늘색 계보 층에 Source와 Chunk, 중간 연두색 요약 층에 Topic·Statement·Fact(서로 다른 문서의 Statement를 SUPPORTS로 연결), 하단 분홍색 엔티티-관계 층에 value·class 속성의 Entity와 RELATION 간선이 배치돼 있다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

**적재 흐름과 `Statement`·`Fact`·`Entity` 구분:** 처음 보면 `Statement`와 `Fact`가 비슷해 보이지만 역할이 뚜렷하게 다릅니다. 두 보험 메모(`memo_CL00044.txt`, `memo_CL00061.txt`)가 세 층에 어떻게 나뉘어 저장되는지 나란히 비교해 봅시다.

- **1층 계보(Lineage) 층(`Source`, `Chunk`):** 원문 파일과 청크 위치를 `EXTRACTED_FROM`·`NEXT` 간선으로 보존해 답변을 원본 메모로 즉시 역추적합니다.
- **2층 요약 층(`Topic`, `Statement`, `Fact`):**
  - `Statement #1` *(문서 종속, 대명사 해소 완료)*: `"청구 CL00044에서 대성모터스 7호점은 범퍼·헤드램프 중복 교체를 청구했고 김주원이 지적했다."` (`memo_CL00044` 소속)
  - `Statement #2` *(문서 종속)*: `"청구 CL00061에서도 대성모터스 7호점은 범퍼·헤드램프 중복 교체를 견적에 넣었다."` (`memo_CL00061` 소속)
  - `Fact` *(교차 문서 정규화 다리 노드)*: `("대성모터스 7호점", "청구함", "범퍼·헤드램프 중복 교체")` — `Statement #1`과 `#2`가 모두 `SUPPORTS` 간선으로 이 단일 `Fact`에 매달립니다. 덕분에 각 원문 문장 출처를 잃지 않으면서 두 문서 사이에 다리가 놓입니다(`Topic`은 관련 `Statement`들을 주제로 묶는 상위 노드).
- **3층 엔티티-관계 층(`Entity`, `RELATION`):** `Entity("대성모터스 7호점", class="정비업체")` 노드가 서로 다른 패턴·사실을 `RELATION` 간선으로 연결해 말뭉치 전체의 관계망을 이룹니다.

**질의 추적:** 이제 *"CL00044와 비슷한 수법의 다른 청구는?"*이라는 질문이 들어오면 ① 시드 탐색이 `Entity("대성모터스 7호점")`과 `Topic("CL00044...")`에 닿고, ② 2홉 탐색이 `Statement(CL00044)` → 공유 `Fact("범퍼·헤드램프 중복 교체")` → `SUPPORTS` ← `Statement(CL00061)`로 건너가며, ③ **TF-IDF**(흔한 단어 감점·핵심 희귀 단어 가점) 재순위를 거쳐 `Source: memo_CL00061.txt`의 문장 단위 출처와 함께 근거를 돌려줍니다.

<a href="/assets/images/graphrag-toolkit-extract-and-build.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: graphrag-toolkit의 Extract와 Build 파이프라인 공식 흐름도. Extract에서 Bedrock LLM으로 명제와 주제를 뽑고, Build에서 결정론적 코드로 Neptune과 OpenSearch Serverless에 저장합니다">
  <img src="/assets/images/graphrag-toolkit-extract-and-build.png" alt="graphrag-toolkit Extract-Build 파이프라인. load, chunk, extract propositions(Bedrock), extract topics(Bedrock)를 거쳐 build graph(Neptune)와 store embeddings(OpenSearch Serverless)로 저장된다." />
</a>

*그림: AWS Labs, [graphrag-toolkit Extract and Build](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/LICENSE).*

AWS에서의 물리 저장소 분업은 세 조각으로 깔끔하게 나뉩니다. **Neptune**이 3계층 그래프 노드·간선을 저장하고, **OpenSearch Serverless**(또는 Neptune Analytics 벡터 인덱스)가 `Chunk`·`Topic`·`Statement`의 임베딩 벡터와 Neptune 노드 ID 포인터를 보관하며, **S3 체크포인트**가 `Extract` 단계의 LLM 추출 JSON을 영구 보관합니다. 비싼 LLM 추출(**Extract**)과 해시 기반 결정론적 적재(**Build**)를 분리한 덕분에, 저장소나 스키마 구성을 바꿔 재적재할 때 LLM 추출 비용을 다시 내지 않아도 됩니다.

### 6.2 한국어·운영 환경 체크포인트 5가지

1. **다국어 임베딩과 한국어 프롬프트 교체:** 2026년 12월 기준 기본 임베딩이 영어 전용(`cohere.embed-english-v3`)이고 추출 프롬프트도 영어 기준이므로, 한국어 문서에서는 다국어 임베딩(예: Cohere Embed v4)과 한국어 조사 정규화 프롬프트로 반드시 교체해야 합니다.
2. **선호 분류 목록과 `OntologyFilter`:** 같은 개체가 청크마다 다른 분류명으로 쪼개지지 않도록 허용 온톨로지 표준 이름으로 매핑하는 `OntologyFilter`를 함께 설정합니다([온톨로지 기반 추출](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx)).
3. **순위 기반 후보 검색으로만 활용 (`TraversalBasedSearch` vs `TopicBeamSearch`):** 기본 `TraversalBasedSearch`는 벡터로 찾은 `Statement`·`Entity`에서 `SUPPORTS`·`RELATION` 간선을 1~2홉 펼치는데, 청구 500건이 매달린 대형 정비업체 허브를 만나면 후보가 폭증할 수 있습니다. 이를 막기 위해 `TopicBeamSearch`는 `Topic → Topic` 경로를 걸으며 매 단계 상위 $$b$$개 유망 가지만 남기는 빔 가지치기로 탐색 폭을 제한합니다. 다만 두 검색기 모두 TF-IDF 재순위 뒤 상한에서 자르므로 전체 건수 집계와 전수 목록은 SQL로 분리합니다.
4. **버전 관리 양쪽 활성화:** 약관 개정 같은 문서 버전 관리를 켤 때는 인덱싱과 질의 엔진 **양쪽 모두**에 버전 필터를 켜야 과거 약관 문장이 섞이지 않습니다([버전 갱신](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx)).
5. **삭제 시 고아 정리와 멀티테넌트 격리:** `Source` 문서를 삭제할 때 다른 문서가 지지하지 않는 고아 `Fact`·`Entity`와 OpenSearch 임베딩 정리 절차를 두어야 합니다. 또한 내장 멀티테넌트는 라벨·인덱스 접미사로 논리 구분할 뿐 물리 보안 경계가 아니므로, 엄격한 격리가 필요하면 별도 그래프·인덱스와 IAM 정책으로 분리합니다.

### 6.3 `BYOKG-RAG`: 이미 있는 지식 그래프에 자연어 탐색 붙이기

이미 정형 테이블 매핑이나 도메인 모델링으로 구축한 지식 그래프가 있다면 **`BYOKG-RAG`**(Bring Your Own Knowledge Graph, [Mavromatis et al., EMNLP 2025](https://arxiv.org/abs/2507.04127); [README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md))로 자연어 질의를 붙일 수 있습니다.

<a href="/assets/images/graphrag-toolkit-byokg-rag.png" class="glightbox" data-gallery="kg-graphrag-guide" data-glightbox="title: BYOKG-RAG 공식 아키텍처. KG-Linker가 질문과 스키마에서 엔티티·초안 답·관계 경로·그래프 질의를 생성하고 다중 검색기와 정제 루프를 거쳐 최종 답을 씁니다">
  <img src="/assets/images/graphrag-toolkit-byokg-rag.png" alt="BYOKG-RAG 공식 아키텍처. 입력 질문과 KG가 KG-Linker를 거쳐 Entity Linking, Triplet Retrieval, Path Retrieval, Graph Query Retrieval로 전달되고 Refinement 루프를 돌아 LLM response를 생성한다." />
</a>

*그림: AWS Labs, [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md). [Apache-2.0](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/LICENSE).*

**동작 추적:** *"대성7호점이 연루된 청구 중 같은 손해사정인이 2건 이상 맡은 사건은?"*처럼 사용자가 약칭(`대성7호점`)을 섞어 물어도 네 가지 검색기가 서로의 약점을 메우며 세 단계로 회복합니다.

1. **`KG-Linker`:** 질문과 스키마를 보고 시작 개체(`"대성7호점"`), 후보 관계 경로(`REPAIRED_AT`, `HANDLED_BY`), 초안 답, 초안 LPG 그래프 질의(openCypher)를 생성합니다.
2. **4종 병렬 검색기:**
   - **`Graph Query Retrieval`:** 생성된 openCypher를 직접 실행합니다. `COUNT >= 2` 같은 조건 집계에 가장 강하지만, 약칭 `"대성7호점"`이 노드 속성 `"대성모터스 7호점"`과 다르면 0건을 돌려줍니다.
   - **`Entity Linking`:** 임베딩·문자열 매칭으로 약칭 `"대성7호점"`을 실제 그래프 노드 `S07`로 연결합니다.
   - **`Path Retrieval`:** openCypher가 실패해도 `S07 ←[:REPAIRED_AT]— Claim —[:HANDLED_BY]→ Adjuster` 스키마 경로를 따라 직접 탐색합니다.
   - **`Triplet Retrieval`:** 관련 1홉 트리플을 안전망으로 보강합니다.
3. **정제 루프(Refinement loop):** 모인 근거가 충분한지 LLM이 검사하고, 부족하면 링크된 `S07`을 반영해 한 라운드 더 반복한 뒤 최종 답변을 씁니다. 한 라운드당 `KG-Linker`(개체·경로·초안·쿼리 생성) + 검색기별 후보 점수화·가지치기 + 정제 충분성 판정·재계획이 합쳐져 약 7회 LLM 호출이 발생하므로, 기본 2회 반복 시 내부 루프만으로 최대 약 14회(+ 최종 답변 합성 1회) LLM을 호출하게 됩니다.

| 비교 항목 | `BYOKG-RAG` | OBDA (Ontop 가상 지식 그래프) |
|---|---|---|
| **데이터 위치** | 이미 물질화된 그래프 DB(Neptune 등) | 복사 없이 원본 관계형 DB·레이크 실시간 조회 |
| **실행 방식** | `KG-Linker` + 4종 다중 검색기 + 정제 루프(확률적) | SPARQL → R2RML·OWL 2 QL 결정론적 SQL 재작성 |
| **지연·LLM 호출** | 기본 2회 반복 시 내부 루프만으로 최대 ~14회 LLM 호출(+ 최종 답변) | 보통 1회(NL→SPARQL) + SQL 실행 1회 |
| **적합한 용도** | 물질화된 도메인 KG의 유연한 탐색적 질의 | 정확한 `SUM`/`GROUP BY`·최신 테이블 전수 조회 |

> **운영 주의:** 이처럼 라운드마다 다회 LLM 호출이 누적되므로 실시간 챗봇 투입 전 지연을 반드시 실측해야 합니다. 또한 코드의 `CREATE`·`DELETE`·`MERGE` 정규식 차단만 믿지 말고, **Neptune IAM 역할을 읽기 전용으로 묶어** 쓰기를 물리적으로 차단해야 합니다.

## 7. 실전 선택 기준과 하이브리드 아키텍처

### 7.1 상황별 의사결정 표

가장 흔한 실패는 "기존 벡터 RAG를 전부 GraphRAG로 교체하겠다"는 접근입니다. 질문 성격에 맞춰 가장 가볍고 신뢰할 수 있는 경로를 고르는 것이 비용과 정확도 모두에서 유리합니다.

| 실무 상황 | 권장 선택 | 피해야 할 오용 |
|---|---|---|
| 단순 사실 조회·FAQ·사내 정책 검색 | 재순위(rerank) + 메타데이터 필터 벡터 RAG | MultiHop-RAG 기준 41배 느린 Community-GraphRAG 과투자 |
| 여러 문서에 걸친 멀티홉 단서·후보 발굴 | HippoRAG 2 패턴 또는 `graphrag-toolkit` `lexical-graph` | 순위 상한을 무시한 "빠짐없는 전수 목록" 기대 |
| 대규모 필터링 문서의 반복 수법·주제 요약 | SQL 선행 필터 + MS GraphRAG(동적 선택) 또는 LightRAG | 필터 없는 전체 보고서로 특정 연도·조건 요약 |
| 시간에 따라 사실이 바뀌는 에이전트 장기 메모리 | Zep / Graphiti (이중 시간 그래프) | 정적 GraphRAG 덮어쓰기·전체 재인덱싱 반복 |
| 긴 단일 문서의 세부+흐름 검색 | RAPTOR (비그래프 재귀 요약 트리) | 개체 연결망이 필요 없는 매뉴얼에 무거운 KG 구축 |
| 이미 검증된 도메인 KG의 자연어 탐색 | `BYOKG-RAG`(읽기 전용 IAM) 또는 OBDA | 다회 LLM 호출 지연·비용 미측정 배포 |
| 운영 인력 최소화 + S3 + 지원 7개 리전 | Bedrock KB GraphRAG(삭제 시 그래프 별도 삭제) | 서울 완결, 커스텀 온톨로지·한국어 전처리 요구 |
| 정확한 숫자 집계(`SUM`, `GROUP BY`)와 결산 | 시맨틱 레이어(dbt MetricFlow) 또는 검증 SQL | 문서 추출 그래프나 GraphRAG에 건수·합계 위임 |

### 7.2 보험사 앱 Q1–Q4 하이브리드 라우팅

3부작 전체를 관통한 자동차 보험사 앱의 최종 라우팅은 다음 5행으로 완결됩니다.

| 질문 / 하위 경로 | 담당 엔진 | 이유 |
|---|---|---|
| **Q1 집계** (지역별 지급액) | 시맨틱 레이어 (dbt MetricFlow) / 검증 SQL | 팬·캐즘 트랩 차단 및 결산 숫자 100% 재현 |
| **Q2a 관계** (테이블 47건) | 검증 SQL 또는 OBDA (`graph/mapped`) | 외래 키 기준 빠짐없는 전수 목록 보장 |
| **Q2b 숨은 관계** (메모 전용 9건) | `lexical-graph` / HippoRAG 2 + 마스터 ID 해소 | 자유 텍스트 단서 발굴 후 사람 검토를 거쳐 원본 승격 |
| **Q3 규칙 판정** (제4조 면책) | SQL·실시간 데이터 제약 검사(런타임 SHACL) + 약관·메모 검색 → 사람 판정 | 데이터 조건은 코드로, 약관 해석은 근거 인용 뒤 사람이 판단 |
| **Q4 전체 요약** (사기 수법 116건 / 수천 건) | SQL 선행 필터 + (소규모 map-reduce / 대규모 GraphRAG) + SQL 집계 | 모집단 고정과 수법별 건수 계산을 SQL이 잠금 |

### 7.3 PoC 착수 전 5가지 체크리스트

1. **기준선과 도입 문턱값(Go/No-Go):** 재순위·메타데이터 필터 벡터 RAG 기준선 점수를 먼저 재고, GraphRAG 구축·상시 비용을 정당화할 최소 향상 폭(예: 핵심 멀티홉 세트 +5~10%p)을 미리 정합니다.
2. **한국어 표본 분열·오병합 육안 점검:** 사내 문서 20~30건으로 $$F_{GC}$$·중복률과 형태소 정규화 효과, 그리고 서로 다른 개체가 합쳐진 오병합 표본을 직접 확인합니다.
3. **인덱싱·상시 유휴 비용 추산:** 문단당 인덱싱 토큰 비용과 상시 프로비저닝(`16 m-NCU`, OpenSearch Serverless 컴퓨팅 단위 `OCU` 등) 월 고정비를 먼저 계산합니다.
4. **ACL 격리·삭제 수명주기 설계:** 권한 등급이 다른 문서의 그래프 분리·교집합 정책과 문서 삭제 시 출처 기반 정리 절차를 먼저 확정합니다.
5. **통제 평가 4원칙 적용:** 동일 토큰 예산, A/B 순서 교차, Null 질문 포함, 질문 유형별 층화 집계로 실질 이득을 검증합니다.

결국 **정형 조건 필터와 집계는 SQL·시맨틱 레이어·OBDA가 맡고, GraphRAG는 정형 필터로 좁혀진 비정형 문서 집합에서 숨은 근거와 후보를 찾는 데 쓰는 분업**이 가장 안정적입니다.

> **시리즈 바로가기:** [AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)](/insights/data-architecture/2026/07/27/ai-ready-data-semantic-layer-knowledge-graph.html) · [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)

## 참고문헌

*여러 장에서 재인용된 문헌은 처음 등장한 장에 한 번만 수록했습니다(그림 라이선스 링크 제외).*

### 1. 벡터 RAG가 막히는 두 질문과 GraphRAG의 출발점

- [All about Graph RAG](https://bits-bytes-nn.hashnode.dev/all-about-graph-rag) — 글쓴이 기존 초고, 2025
- [Graph Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2408.08921) — Peng et al. (Peking Univ., Zhejiang Univ., Ant Group), 2024
- [Retrieval-Augmented Generation with Graphs (GraphRAG)](https://arxiv.org/abs/2501.00309) — Han et al. (Michigan State Univ. 외), 2025

### 2. GraphRAG 6가지 설계 패턴과 추출 그래프의 세 결함

- [KGGen: Extracting Knowledge Graphs from Plain Text with Language Models](https://arxiv.org/abs/2502.09956) — Mo et al. (Stanford, Univ. of Toronto, FAR AI), NeurIPS 2025
- [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://arxiv.org/abs/2404.03868) — Zhang & Soh (NUS), EMNLP 2024
- [Are Large Language Models Effective Knowledge Graph Constructors? (v2)](https://arxiv.org/abs/2510.11297) — Chen et al. (A*STAR 외), 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Han et al. (Michigan State Univ. 외), KDD 2026
- [A Theory for Record Linkage](https://doi.org/10.1080/01621459.1969.10501049) — Fellegi & Sunter, 1969
- [A Survey of Blocking and Filtering Techniques for Entity Resolution](https://arxiv.org/abs/1905.06167) — Papadakis et al., 2019
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — Tsaneva et al. (WU Vienna, The Open Univ. 외), IP&M 2025
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013

### 3. 대표 GraphRAG 네 계열과 트리 대안: 원리, 수식, 예제

- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) — Edge et al. (Microsoft), 2024
- [microsoft/graphrag README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md) — Microsoft, 2026
- [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/) — Microsoft Research, 2024
- [GraphRAG: Improving global search via dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) — Microsoft Research, 2024
- [LazyGraphRAG: Setting a new standard for quality and cost](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) — Microsoft Research, 2024
- [When will LazyGraphRAG arrive? (issue #1512)](https://github.com/microsoft/graphrag/issues/1512) — Microsoft, 2025
- [Fast unfolding of communities in large networks](https://arxiv.org/abs/0803.0476) — Blondel et al. (Louvain), 2008
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473) — Traag et al. (Leiden Univ. CWTS), 2019
- [Resolution limit in community detection](https://doi.org/10.1073/pnas.0605965104) — Fortunato & Barthélemy, PNAS 2007
- [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) — Guo et al. (HKU & BUPT), 2024
- [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) — GitHub
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) — Gutiérrez et al. (Ohio State Univ.), ICML 2025
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Gutiérrez et al. (Ohio State Univ., Stanford Univ.), NeurIPS 2024
- [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) — GitHub
- [An Analytical Comparison of Approaches to Personalizing PageRank](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf) — Haveliwala et al. (Stanford Univ.), 2003
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) — Rasmussen et al. (Zep AI), 2025
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) — Sarthi et al. (Stanford Univ.), ICLR 2024
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Fatemi et al. (Google Research), 2023

### 4. 통제 벤치마크가 드러낸 GraphRAG의 진짜 성적표

- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiang et al. (Xiamen Univ., Hong Kong Polytechnic Univ.), ICLR 2026
- [Think-on-Graph](https://arxiv.org/abs/2307.07697) — Sun et al. (IDEA Research), ICLR 2024
- [Graph-R1: Towards Agentic GraphRAG Framework via End-to-end Reinforcement Learning](https://arxiv.org/abs/2507.21892) — Luo et al. (BUPT 외), ICML 2026
- [Microsoft GraphRAG Indexing Methods](https://microsoft.github.io/graphrag/index/methods/) — Microsoft, 2026

### 5. AWS GraphRAG 1: 관리형 Bedrock KB GraphRAG와 보안 경계

- [Build a knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs.html) — AWS 문서
- [Create an Amazon Bedrock knowledge base with Amazon Neptune Analytics graphs](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-build-graphs-build.html) — AWS 문서
- [Announcing GA of Amazon Bedrock Knowledge Bases GraphRAG with Amazon Neptune Analytics](https://aws.amazon.com/blogs/machine-learning/announcing-general-availability-of-amazon-bedrock-knowledge-bases-graphrag-with-amazon-neptune-analytics/) — AWS 블로그
- [Vector indexing in Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/vector-index.html) — AWS 문서
- [How Neptune Graph Sessions work](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/graph-sessions.html) — AWS 문서

### 6. AWS GraphRAG 2: 오픈소스 `graphrag-toolkit`

- [GitHub, awslabs/graphrag-toolkit](https://github.com/awslabs/graphrag-toolkit) — GitHub
- [graphrag-toolkit Lexical Graph Model](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/graph-model.mdx) — GitHub
- [graphrag-toolkit Extract and Build figure](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/images/extract-and-build.png) — GitHub
- [graphrag-toolkit Ontology-Guided Extraction](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/ontology-guided-extraction.mdx) — GitHub
- [graphrag-toolkit Versioned Updates](https://github.com/awslabs/graphrag-toolkit/blob/6e71a3e270f312d1e0b17e2f3cd98aececb7a61d/docs-site/src/content/docs/lexical-graph/versioned-updates.mdx) — GitHub
- [BYOKG-RAG: Multi-Strategy Graph Retrieval for Knowledge Graph Question Answering](https://arxiv.org/abs/2507.04127) — Mavromatis et al., EMNLP 2025
- [graphrag-toolkit BYOKG-RAG README](https://github.com/awslabs/graphrag-toolkit/blob/a241fb779d342ebfdd8e6358612136a60fddba51/byokg-rag/README.md) — GitHub
