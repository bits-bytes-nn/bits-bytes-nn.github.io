---
layout: post
title: "AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)"
seo_title: "AI-Ready Data의 네 가지 축: 카탈로그·시맨틱·온톨로지·지식 그래프 (파트 1)"
description: >-
  카탈로그·용어집, 시맨틱 레이어, 온톨로지(OWL·SHACL), 지식 그래프(LPG·RDF·Cypher·SPARQL·Gremlin·OBDA)
  네 구성요소가 AI-Ready Data를 어떻게 이루고 업무 질문이 어떻게 흐르는지 자동차 보험 예제로 풀어냅니다.
date: 2026-07-27 12:00:00
modified: 2026-12-28
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: ko
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있으며, 이 글의 해석과 평가는 개인 의견입니다. 2026년 7월에 게시한 글을 2026년 12월에 네 구성요소의 원리와 지식 그래프 기초 중심으로 전면 개편했습니다.*

*시리즈 구성: AWS 서비스·오픈소스 아키텍처와 클라우드 그래프 DB 비교는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서, GraphRAG 알고리즘·통제 벤치마크·AWS 비정형 구현은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, 알고리즘부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어집니다.*

## TL;DR

- 기업 데이터에 AI 에이전트를 붙였을 때 숫자가 틀리는 원인은 모델의 SQL 실력보다 **업무 의미의 부재**입니다. 테이블 스키마에는 열 이름만 있을 뿐, 어떤 날짜와 단위로 합산해야 재무 결산과 맞는지 적혀 있지 않습니다.
- AI-Ready Data는 서로 다른 역할을 맡는 네 가지 축으로 구성됩니다. **카탈로그·용어집**은 탐색할 테이블을 좁히고, **시맨틱 레이어**는 공식 지표를 SQL로 컴파일하며, **지식 그래프**는 개체와 관계의 사실망을 담고, **온톨로지와 SHACL**은 개념 규칙과 데이터 무결성을 형식화합니다.
- 온톨로지 언어인 **OWL**은 "기록이 없다"를 오류가 아니라 "아직 모른다"로 해석하는 열린 세계 가정을 따릅니다. 그래서 누락이나 중복을 잡지 못하며, 데이터 무결성 검증은 닫힌 세계 언어인 **SHACL**이 따로 맡아야 합니다.
- 어떤 도구를 고르든 기준은 두 가지입니다. 그 지식을 사람이나 실행 가능한 검사가 확인했는지(**검증 여부**), 그리고 LLM의 비결정적 판단이 최종 결과를 바꿀 수 있는 마지막 지점(**확률적 경계**)이 어디에 놓이는지입니다.

*읽는 길잡이: 큰 그림과 도입 전략부터 빠르게 잡으려면 1~4장과 8장을 먼저 읽고, 그래프 모델·질의어·OWL/SHACL·OBDA 동작 원리까지 코드로 따라가려면 5~7장을 순서대로 읽으세요.*

## 1. SQL을 잘 쓰는 에이전트도 기업 데이터에서 틀리는 이유

LLM에게 사내 데이터베이스 스키마를 통째로 주고 "지난 분기 지역별 지급 보험금 합계를 구해 줘"라고 물으면 문법적으로 완벽한 SQL이 금세 나옵니다. 쿼리도 오류 없이 실행됩니다. 그런데 재무팀 결산 보고서와 숫자를 맞춰 보면 전혀 다른 값이 나오는 일이 흔합니다.

모델이 SQL을 몰라서 벌어지는 문제가 아닙니다. 회사 안에서 사람들이 당연하게 공유하는 업무 의미(business semantics)가 `CREATE TABLE` 문에는 적혀 있지 않기 때문입니다. 카탈로그·용어집, 시맨틱 레이어, 지식 그래프, 온톨로지 네 개념이 AI-Ready Data 논의에 늘 함께 등장하는 이유는, 스키마에서 빠진 업무 의미를 각기 다른 층에서 채워 주기 위해서입니다.

### 공통 예제: 자동차 보험사 8개 테이블과 4가지 질문

이 글과 파트 2·3 전체에서는 가상의 자동차 보험사를 하나의 공통 사례로 사용합니다. 등장하는 테이블, 수치, 약관, 손해사정 메모는 모두 설명을 위해 만든 합성 데이터이며, 예제 기준 시점은 **2026년 12월**입니다. 정형 데이터베이스는 여덟 개 테이블로 이루어집니다.

| 테이블 | 주요 열 | 한 행이 뜻하는 것 |
|---|---|---|
| `customer` | `customer_id`, `customer_name`, `birth_year`, `region`, `segment` | 고객 1명 |
| `agent` | `agent_id`, `agent_name`, `branch_region` | 영업 대리점 1곳 |
| `repair_shop` | `shop_id`, `shop_name`, `region` | 정비업체 1곳 |
| `adjuster` | `adjuster_id`, `adjuster_name`, `team` | 손해사정인 1명 |
| `policy` | `policy_id`, `customer_id`, `agent_id`, `product`, `start_date`, `end_date`, `annual_premium` | 보험 계약 1건 |
| `coverage` | `coverage_id`, `policy_id`, `coverage_type`, `limit_amount`, `deductible` | 계약에 묶인 담보 1건 |
| `claim` | `claim_id`, `policy_id`, `coverage_id`, `loss_date`, `report_date`, `loss_region`, `shop_id`, `adjuster_id`, `status`, `fraud_suspect`, `claimed_amount` | 보험금 청구 1건 |
| `payment` | `payment_id`, `claim_id`, `paid_date`, `paid_amount` | 실제 보험금 지급 1건 |

여기에 비정형 문서 세 종류가 함께 쌓입니다. 보통약관(제1~5조), `claim_id`가 메타데이터로 붙은 손해사정 메모, 사고 보고서입니다. 보통약관 제4조는 보상하지 않는 면책 사유 네 가지로 고의 사고, 무면허 운전, 경주·시험 운전, 보험기간 밖의 사고를 규정합니다.

실무 데이터의 결측을 반영해 전체 청구 1,200건 중 184건(약 15%)은 테이블의 `shop_id`가 비어(`NULL`) 있습니다. 이 184건은 아래처럼 손해사정 메모 본문에만 정비업체가 적혀 있습니다.

> "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술함."

메모 파일에 `claim_id`가 연결돼 있더라도, 문장 속에서 정비업체나 면책 단서를 뽑아 마스터 코드와 맞추는 작업은 일반 SQL만으로 풀 수 없습니다.

<a href="/assets/images/insurance-schema-erd.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 공통 예제로 쓰는 가상 자동차 보험사의 8개 테이블 ERD(PK·FK·1:N 방향)와 3종 비정형 문서, 그리고 질문 Q1~Q4가 데이터를 건드리는 위치">
  <img src="/assets/images/insurance-schema-erd.png" alt="왼쪽 정형 데이터베이스 8개 테이블(customer, agent, repair_shop, adjuster, policy, coverage, claim, payment)의 PK·FK와 1:N 연결 방향, 오른쪽 비정형 문서 3종(보통약관 제1~5조, claim_id로 연결된 손해사정 메모, 사고 보고서) 및 Q1~Q4 데이터 매핑을 정리한 ERD 도식." />
</a>

글 전체에서 반복해서 추적할 핵심 질문 네 가지와 대표 데이터 ID는 다음과 같습니다.

| 질문 | 구체적 내용 | 성격과 핵심 난관 |
|---|---|---|
| **Q1 집계** | 지난 분기 지역별 지급 보험금 합계는? | 합의된 열·날짜·조인 그레인을 틀리지 않고 합산 |
| **Q2 관계** | 청구 `CL00044`와 같은 정비업체·손해사정인을 공유하고 접수일 기준 앞뒤 365일 안인 다른 청구는? | 테이블 47건 + `shop_id`가 비어 메모에만 있는 9건 = 56건 결합 |
| **Q3 규칙 판정** | 이 사고는 보통약관 제4조상 보상 대상인가? | 정형 날짜 검사와 문서 속 면책 단서(42건)·약관 해석 분리 |
| **Q4 전체 요약** | 올해 사기 의심 청구 116건에서 반복되는 수법과 건수는? | 정형 필터로 모집단을 먼저 잠근 뒤 문서를 분류·집계 |

- **대표 예제 ID:** 계약 `P00003`(연 보험료 120만 원, 지급 2건 합계 10,023,366원), 기준 청구 `CL00044`(계약 `P00757`, 정비업체 `S07` 대성모터스 7호점, 손해사정인 `AJ03` 김주원), 그리고 6장 규칙 검사용 청구 5건(`CL09001`~`CL09005`).

### DDL만 보고 쓴 SQL이 조용히 틀리는 네 갈림길

이제 LLM에게 테이블 스키마만 주고 **Q1("지난 분기 지역별 지급 보험금 합계")**을 물어보겠습니다. 스키마만 보고서는 네 가지 갈림길 중 어느 쪽이 사내 기준인지 알 수 없습니다.

1. **금액 열:** 청구 금액(`claim.claimed_amount`)인가, 실제 지급액(`payment.paid_amount`)인가?
2. **지역 열:** 고객 거주지(`customer.region`)인가, 사고 발생지(`claim.loss_region`)인가, 대리점 지역인가?
3. **기준 날짜:** 사고일(`loss_date`)인가, 청구 접수일(`report_date`)인가, 실제 지급일(`paid_date`)인가?
4. **상태 조건:** 아직 지급되지 않은 `'심사중'` 청구를 빼야 하는가?

아래 3건의 미니 표본을 보면 갈림길 하나만 어긋나도 결과가 얼마나 크게 벌어지는지 바로 드러납니다.

| 청구 | 고객 지역 | 사고 지역 | 사고일 | 지급일 | 상태 | 청구액 | 지급액 |
|---|---|---|---|---|---|---|---|
| `C1` | 부산 | 서울 | 2026-06-28 (2분기) | 2026-07-05 (3분기) | 지급완료 | 300만 원 | 250만 원 |
| `C2` | 서울 | 서울 | 2026-08-10 (3분기) | *(미지급)* | 심사중 | 500만 원 | *(행 없음)* |
| `C3` | 서울 | 경기 | 2026-08-15 (3분기) | 2026-08-20 (3분기) | 지급완료 | 200만 원 | 180만 원 |

재무팀 기준("실제 지급액, 사고 지역, 지급일 기준 3분기")으로 계산하면 **서울 250만 원(`C1`), 경기 180만 원(`C3`)**입니다. 반면 스키마만 본 LLM이 아래처럼 `claim` 테이블의 청구액·사고일·고객 지역을 골라 쿼리를 작성하면 오류가 전혀 나지 않으면서도 **서울 700만 원(`C2+C3`), 경기 0원**이라는 엉뚱한 보고서가 나옵니다.

```sql
-- DDL만 본 LLM이 자주 생성하는 그럴듯하지만 틀린 SQL
SELECT u.region, SUM(c.claimed_amount) AS total_amount
FROM claim c
JOIN policy p   ON c.policy_id = p.policy_id
JOIN customer u ON p.customer_id = u.customer_id
WHERE c.loss_date >= DATE '2026-07-01' AND c.loss_date < DATE '2026-10-01'
GROUP BY u.region;
```

### 실제 연구가 확인한 병목: 숨은 코드 값과 암묵적 조인

이 문제는 합성 예제의 과장이 아닙니다. data.world의 기업 보험 스키마 벤치마크(OMG 13개 테이블·43문항, [Sequeda et al., 2023](https://arxiv.org/abs/2311.07509))에서는 계약과 대리점의 관계가 `agreement_party_role` 중간 테이블에 코드 `'AG'`로 숨겨져 있었습니다. 스키마만 본 GPT-4의 정확도는 **16.7%**에 그쳤지만, OWL 온톨로지와 R2RML 매핑으로 업무 구조를 드러내 주자 **54.2%**로 세 배 넘게 뛰었습니다.

실제 기업 데이터 웨어하우스 812개 테이블(3개 비공개 웨어하우스·8개 DB, DB당 평균 101.5개)로 만든 [BEAVER v3(2026)](https://arxiv.org/abs/2409.02038) 결과도 같은 지점을 가리킵니다. 학술 벤치마크(Spider 2.0)에서 62.9%를 맞히던 최상위 에이전트(ReFoRCE + Claude 4.5 Sonnet)가 기업 데이터로 옮기자 **11.4%**(ReFoRCE + GPT-5.2 기준 10.8%)로 추락했습니다. 연구진이 실패 원인을 분해한 결과(ReFoRCE 7개 모델 평균), 외래 키 선언 없이 숨어 있는 **암묵적 조인**을 맞춘 F1(정밀도·재현율 조화평균) 점수는 35.5%, 사내 규칙이 필요한 **도메인 지식**은 20.4%에 불과했습니다.

결국 **AI-Ready Data**란 모델이 추측에 의존하지 않고도 올바른 테이블·조인·지표·규칙·출처를 찾을 수 있게 업무 의미를 기계가 읽는 형태로 정비해 둔 데이터 환경을 뜻합니다.

## 2. 큰 그림: AI-Ready Data를 이루는 네 가지 축

실무에서는 카탈로그, 시맨틱 레이어, 지식 그래프, 온톨로지가 종종 한 덩어리로 섞여 불립니다. 하지만 네 구성요소는 각자 맡는 질문과 책임이 또렷하게 다릅니다.

### 네 구성요소의 역할과 맡지 않는 일

| 구성요소 | 쉬운 비유 | 맡는 일 | 맡지 않는 일 | 주로 쓰이는 질문 |
|---|---|---|---|---|
| **카탈로그 · 용어집** | 도서관 색인과 사내 용어 사전 | 테이블·열 설명, 계보, 데이터 계약, 용어-컬럼 연결로 탐색 출발점 좁히기 | 조인 중복(팬 트랩) 방지, 공식 지표 SQL 컴파일 | Q1~Q4 공통 출발선 |
| **시맨틱 레이어** | 사내 공식 KPI 계산기 | 합의된 지표·차원·그레인을 결정론적 SQL로 컴파일 | 다중 홉 관계 탐색, 문서 속 숨은 사실 연결 | **Q1 집계** |
| **지식 그래프** | 사건·인물 관계 보드 | 개별 개체(노드)와 관계(간선)의 실제 사실망 저장·탐색 | 전사 재무 결산 `SUM`/`GROUP BY` 대체 | **Q2 관계**, **Q4 단서** |
| **온톨로지 · SHACL** | 업무 규칙 법전과 검사관 | 개념 계층·논리 규칙(OWL)과 데이터 무결성 제약(SHACL) 정의 | 대규모 원본 행 저장, 약관 해석 최종 판결 | **Q3 규칙 판정**, **Q2 매핑** |

여기서 두 가지 오해를 미리 바로잡고 넘어가야 합니다.

첫째, **GraphRAG는 독립된 다섯 번째 계층이 아닙니다.** 문서에서 추출한 지식 그래프 위에 그래프 탐색과 LLM 요약을 결합해 쓰는 검색 패턴입니다(알고리즘과 한계는 파트 3에서 집중 해부합니다).

둘째, **모든 지식 그래프가 같은 신뢰도를 갖지 않습니다.** 데이터베이스 테이블을 정해진 규칙으로 옮긴 **매핑 지식 그래프**는 결정론적이고 검증된 사실이지만, LLM이 비정형 문서에서 뽑은 **추출 지식 그래프**는 누락과 오인식이 섞인 후보 데이터입니다. 두 경로를 섞지 않고 분리해 관리하는 것이 아키텍처의 핵심입니다.

### 글 전체를 관통하는 두 가지 질문

앞으로 어떤 벤더 도구나 사내 아키텍처를 마주하든, 아래 두 질문만 던져 보면 한계와 안전성이 금세 보입니다.

1. **검증됐는가?** 그 지식(지표, 매핑, 규칙, 관계)이 사람이나 실행 가능한 검사를 통과했는가, 아니면 LLM 초안을 그대로 쓰는가?
2. **LLM이 마지막으로 만지는 지점이 어디인가?** LLM의 확률적 판단이 최종 답을 바꿀 수 있는 마지막 지점(**확률적 경계**)은 크게 두 시점으로 나뉩니다. 스키마·매핑·지식 그래프를 만드는 **구축 시점(build-time)**과 사용자 질문에 답하는 **질의 시점(query-time)**입니다. 질의 시점의 확률적 경계가 SQL을 직접 작성한 뒤인지, 아니면 관리 목록에서 지표·차원 이름 몇 개를 고르는 단계에서 끝나는지에 따라 재현성과 안전성의 차이가 크게 벌어집니다.

이제 네 구성요소를 카탈로그 → 시맨틱 레이어 → 지식 그래프 기초 → 온톨로지·SHACL → 테이블·문서 연결 순서로 하나씩 해부해 보겠습니다.

## 3. 카탈로그와 용어집: 올바른 테이블을 찾는 출발선

테이블이 200개, 열이 3,000개 쌓인 데이터 웨어하우스에 에이전트를 곧장 풀어 놓으면 첫 단계부터 길을 잃습니다. 이름만 비슷한 `claim`, `claim_raw`, `claim_tmp_2025` 가운데 무엇이 결산 기준 테이블인지 알 수 없기 때문입니다. **카탈로그와 용어집**은 에이전트가 질문을 보자마자 올바른 테이블과 열로 좁혀 들어가게 안내하는 출발선입니다.

### 기술 메타데이터 위에 얹는 네 가지 비즈니스 컨텍스트

단순히 컬럼명과 타입 목록만 모아 둔 기술 카탈로그는 AI에 큰 도움이 되지 않습니다. 에이전트가 실제로 판단을 내리려면 기술 메타데이터 위에 네 가지 맥락이 붙어야 합니다.

- **열 설명과 동의어:** `paid_amount`에 "실제 고객에게 지급된 보험금(지급 보험금, 지급액)"처럼 사내 현업 표현을 달아 둡니다.
- **데이터 계보(Lineage):** 원천 로그 `claim_raw`에서 어떤 ETL을 거쳐 정제 마트 `claim_mart`가 만들어졌는지 추적합니다([OpenLineage](https://openlineage.io/docs/spec/object-model/)). 계보가 있으면 에이전트가 원천 스테이징 테이블 대신 공식 마트를 고를 수 있습니다.
- **데이터 계약(Data Contract):** `paid_amount >= 0`, `claim_id` 유일성, 매일 새벽 4시 갱신 같은 품질 약속을 기계가 읽는 명세로 적습니다([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)).
- **소유자와 접근 범위:** 테이블 책임 팀과 개인정보 포함 여부, 접근 가능 그룹을 기록합니다.

### 용어 정리의 3단계: 택소노미, SKOS, 온톨로지

사내 용어를 정리하는 수준은 세 단계로 깊어집니다.

1. **택소노미(Taxonomy):** "지급 보험금 > 자동차보험 지급금"처럼 단순한 트리 계층 분류입니다.
2. **SKOS(Simple Knowledge Organization System):** W3C의 통제 어휘 표준입니다([W3C SKOS](https://www.w3.org/TR/skos-reference/)). 표준 용어(`prefLabel`), 동의어(`altLabel`), 정의(`definition`), 상위·하위·연관 개념을 표준 형식으로 묶어 줍니다.
3. **온톨로지(OWL):** 단순 용어 사전을 넘어, "계약과 고객은 서로 겹칠 수 없다" 같은 형식 논리 규칙까지 선언합니다(6장에서 상세히 다룹니다).

여기서 5~7장까지 계속 쓰일 **RDF Turtle 표기법**의 기본 기호를 30초 만에 익히고 가겠습니다. JSON이나 YAML을 읽을 줄 아는 개발자라면 어렵지 않습니다.

- **트리플과 마침표(`.`)**: 모든 사실은 `주어 술어 목적어 .` 세 조각으로 적습니다.
- **`@prefix` 접두사**: `<https://example.com/insurance#>`처럼 긴 전역 고유 식별자(IRI)를 `ins:`로 줄여 씁니다. 실제 웹페이지가 아니라 여러 시스템의 ID 충돌을 막는 고유 네임스페이스입니다.
- **`a`, `;`, `,`, `[ ... ]`**: `a`는 "타입이 ~이다(`rdf:type`)", 세미콜론(`;`)은 같은 주어를 이어 적는 기호, 쉼표(`,`)는 같은 주어·술어에 값 여러 개를 나열하는 기호입니다. 대괄호(`[ ... ]`)는 별도 변수 이름을 붙이지 않고 그 자리에 바로 끼워 넣는 익명 JSON 객체(블랭크 노드)와 같습니다.
- **리터럴 타입(`^^`), 언어 태그(`@ko`), 출처 속성(`prov:wasDerivedFrom`)**: `"2026-01-11"^^xsd:date`처럼 `^^`로 날짜·정수 타입을 붙이고, `@ko`로 한국어를 표시합니다. 뒤의 예제에서 자주 등장하는 `prov:wasDerivedFrom`은 "이 사실이 어느 원본 문서에서 나왔는가"를 적는 W3C 출처 표준([PROV-O](https://www.w3.org/TR/prov-o/)) 속성입니다.

아래는 보험사의 "지급 보험금" 용어를 SKOS Turtle로 적은 예시입니다.

```turtle
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ins:  <https://example.com/insurance#> .

ins:PaidClaimAmount a skos:Concept ;
    skos:prefLabel "지급 보험금"@ko ;
    skos:altLabel  "지급액"@ko , "보상금 지급액"@ko ;
    skos:definition "청구 심사 완료 후 실제 고객에게 지급된 금액. payment.paid_amount와 payment.paid_date 기준."@ko ;
    skos:broader   ins:ClaimMetric .
```

여기서 `skos:broader`는 6장에서 배울 OWL의 상속(`rdfs:subClassOf`)과 다릅니다. `skos:broader`는 사전에서 "지급 보험금은 청구 지표라는 더 넓은 주제 아래 묶인다"고 느슨하게 연결하는 안내선일 뿐 논리적 모순을 검사하지 않습니다. 반면 `rdfs:subClassOf`는 "모든 자동차계약은 수학적 부분집합으로서 계약이다"라는 엄격한 공리여서, 서로소 선언(`owl:disjointWith`)과 충돌하면 추론기가 즉시 오류를 잡아냅니다.

실무에서 무조건 SKOS부터 도입할 필요는 없습니다. 단일 조직 안에서 AI 에이전트에게 용어만 안내하려는 단계라면 Postgres나 JSON/YAML 기반의 가벼운 카탈로그로도 충분합니다. 여러 계열사나 외부 규제 기관의 용어 체계를 식별자 충돌 없이 통합해야 할 때 SKOS가 빛을 발합니다.

### 런타임 스키마 연결 추적과 카탈로그의 한계

질문이 들어왔을 때 에이전트가 카탈로그를 읽고 필요한 테이블·열만 골라내는 과정을 **스키마 연결(schema linking)**이라 부릅니다. Q1("지난 분기 지역별 지급 보험금 합계")이 들어오면 에이전트는 보통 MCP 도구나 카탈로그 API로 세 단계를 밟습니다.

1. `search_glossary("지급 보험금")` → 표준 용어가 `payment.paid_amount`와 `payment.paid_date`를 가리킨다는 정의를 얻습니다.
2. `get_lineage("claim")` → 원천 스테이징 `claim_raw`가 아닌 공식 마트 테이블(`claim`)을 고르고 지역 열로 `claim.loss_region`을 찾습니다.
3. `get_contract("payment")` → `paid_amount >= 0`과 일일 갱신 상태를 확인해 8개 테이블을 **2개 테이블(`payment`, `claim`)·3개 핵심 열(+ 조인 키 `claim_id`)**로 압축합니다.

실증 연구에서도 카탈로그와 스키마 연결의 중요성은 뚜렷합니다. [BEAVER v3(2026)](https://arxiv.org/abs/2409.02038)의 잔여 실패 표본 275건(하위 과제 힌트를 준 뒤에도 남은 오류 포함) 중 **35.2%**가 스키마 연결 오류였습니다. 자연어에 가까운 열 이름의 SQL 정확도 개선을 입증한 [SNAILS(SIGMOD 2025)](https://doi.org/10.1145/3709727)와, 에이전트가 카탈로그 메타데이터를 능동적으로 탐색해 KramaBench 테이블 발견 F1을 88.6%(+10.7%p)까지 끌어올린 [Metadata Reasoner(2026)](https://arxiv.org/abs/2604.20144)도 같은 결론을 뒷받침합니다. 단, 원본 테이블 열 이름이 바뀌었는데 카탈로그 설명이 옛날 그대로 남는 **메타데이터 드리프트**를 막으려면 스키마 변경 파이프라인(CI)에서 카탈로그 동기화를 자동 검사해야 합니다.

하지만 카탈로그는 **참고서**일 뿐 **실행 엔진**이 아닙니다. 카탈로그만으로는 세 가지 한계가 남습니다.

- 1:N 테이블을 잘못 조인해 숫자가 2배·3배 부풀어 오르는 집계 버그를 막지 못합니다.
- 모델이 어제는 `paid_date`, 오늘은 `loss_date`를 고르는 비결정적 SQL 작성을 강제 차단하지 못합니다.
- `shop_id`가 비어 메모 본문에만 적힌 숨은 연결은 찾아내지 못합니다.

첫 번째와 두 번째 한계—합의된 집계 숫자를 코드로 잠그는 일—을 해결하는 다음 축이 바로 시맨틱 레이어입니다.

## 4. 시맨틱 레이어: 집계 숫자를 코드로 잠그는 법 (Q1)

**시맨틱 레이어(Semantic Layer)**는 회사가 합의한 공식 지표와 조인 규칙을 코드로 선언해 두고, 요청이 들어오면 매번 같은 SQL로 컴파일해 실행하는 계산 엔진입니다. LLM에게 "SQL을 직접 짜라"고 시키는 대신 **"등록된 지표와 차원 이름만 골라라"**로 역할을 축소합니다.

### 왜 일반 SQL 뷰로는 부족한가

백엔드 개발자가 가장 먼저 던지는 반론은 이렇습니다. *"그냥 DB에 `CREATE VIEW`로 뷰 몇 개 만들어 두면 되지 않나?"*

일반 SQL 뷰는 조인과 집계 단위를 한 가지로 얼려 둡니다. "지역별 분기 지급액 뷰", "대리점별 월 지급액 뷰", "계약별 보험료+지급액 뷰"처럼 분석 조합이 늘어날 때마다 뷰가 기하급수적으로 불어나는 **뷰 폭발**이 일어납니다. 더 위험한 문제는 1:N 조인이 이미 들어간 뷰 위에서 다시 `SUM`을 실행하면 숫자가 조용히 부풀어 오른다는 점입니다.

시맨틱 레이어는 뷰를 미리 수십 개 만들어 두지 않고, 테이블 구조를 세 부품으로 쪼개 선언합니다.

- **엔티티(Entity):** 테이블을 잇는 조인 키(`JOIN` 기준 — `claim_id`, `policy_id`)
- **차원(Dimension):** 결과를 묶고 거르는 기준 열(`GROUP BY`, `WHERE` — `loss_region`, `paid_date`)
- **지표(Metric):** 최종 집계 공식(`SELECT SUM(...)`, 비율 계산 — `total_paid_amount`)

요청이 들어올 때마다 엔진이 이 세 부품을 조합해 안전한 `WITH` 절(CTE) SQL을 결정론적으로 컴파일합니다. 2026년 12월 기준 주요 도구는 세 부류로 나뉩니다.

| 방식 | 조인과 지표를 선언하는 곳 | LLM이 고르는 것 | 대표 제약 |
|---|---|---|---|
| **지표 중심:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | 시맨틱 모델의 엔티티와 지표(요청마다 엔진이 조인 탐색) | 지표·차원·필터 이름 | 조인 최대 2홉(테이블 3개 연결) |
| **모델 중심:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | 미리 정의한 `explore`·큐브 파일 | `explore`·뷰 안의 필드 | 미리 선언한 뷰 밖 조합 불가 |
| **웨어하우스 내장:** [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | 웨어하우스 스키마 객체 자체 | `SELECT` 문의 지표·차원 | 해당 웨어하우스 종속 |

세 방식의 차이는 **"조인 경로를 언제 정하는가"**와 **"시맨틱 엔진이 어디서 돌아가는가"** 두 가지입니다.

- **지표 중심(Metric-centric, 예: dbt MetricFlow)**은 테이블마다 기본·외래 키 엔티티와 지표만 독립적으로 선언해 둡니다. 질의가 들어오면 컴파일러가 엔티티 그래프를 따라 조인 경로를 요청 시점에 동적으로 찾아 SQL을 만듭니다. 테이블 조합마다 분석용 뷰를 미리 짤 필요가 없어 유연하지만, 자동 탐색 경로가 폭증하지 않도록 조인을 최대 2홉(테이블 3개 연결, 예: `payment → claim → policy`)으로 제한합니다. `agent`까지 테이블 4개를 건너뛰어야 하는 질문이라면 앞선 두 테이블을 미리 합친 중간 모델을 만들어 두어야 합니다.
- **모델 중심(Model-centric, 예: LookML, Cube)**은 분석가가 미리 `explore`(LookML)나 큐브·뷰(Cube) 파일에 "어떤 테이블을 어떤 키로 묶어 하나의 분석 공간으로 열 것인가"를 명시적으로 고정해 둡니다. 예를 들어 `claims_explore`에 `payment`·`claim`·`policy`·`agent`의 조인 그래프를 미리 정의해 두면, LLM이나 BI 도구는 그 `explore` 안에 열린 필드만 골라 질의합니다. 3홉 이상 깊은 조인도 의도대로 예측 가능하게 설계할 수 있지만, 미리 묶어 두지 않은 테이블 조합은 모델 파일을 고쳐 배포하기 전까지 질의할 수 없습니다.
- **웨어하우스 내장(Warehouse-native, 예: Snowflake 시맨틱 뷰)**은 실행 위치가 다릅니다. 앞의 두 방식은 웨어하우스 바깥에 별도 시맨틱 서버나 컴파일러 계층을 두어 여러 웨어하우스를 바꿔 타기 쉽습니다. 반면 웨어하우스 내장 방식은 별도 중간 서버를 띄우지 않고, 웨어하우스 안에 일반 테이블·뷰와 동급의 스키마 객체로 엔티티·차원·지표를 직접 등록합니다. SQL 컴파일 시점에 웨어하우스 엔진이 바로 해석하므로 추가 네트워크 홉이나 메타데이터 동기화 지연이 없고 기존 DB 역할 권한과 행 단위 보안(RLS)을 그대로 물려받지만, 시맨틱 정의가 해당 웨어하우스 제품에 종속됩니다.

에이전트는 보통 MCP 도구로 이 목록을 읽습니다. 예를 들어 [dbt MCP 서버](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)는 `list_metrics`와 `get_dimensions`로 허용 목록을 보여 주고, `query_metrics`로 실행하며, `get_metrics_compiled_sql`로 컴파일된 SQL을 꺼내 감사할 수 있게 합니다.

### Q1 실습: MetricFlow 선언이 SQL로 컴파일되는 과정

보험사의 **Q1("지난 분기 지역별 지급 보험금 합계")**을 dbt MetricFlow YAML로 선언해 보겠습니다([dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions)). `payment`와 `claim`의 연결 키, 기준 날짜, 합계 지표, 사고 지역 차원을 한 곳에 고정합니다.

```yaml
models:
  - name: payment
    semantic_model:
      enabled: true
      name: payment
      agg_time_dimension: paid_date
    columns:
      - name: payment_id
        entity:
          name: payment
          type: primary
      - name: claim_id
        entity:
          name: claim
          type: foreign
      - name: paid_date
        granularity: day
        dimension:
          type: time
    metrics:
      - name: total_paid_amount
        label: 지급 보험금 합계
        type: simple
        agg: sum
        expr: paid_amount

  - name: claim
    semantic_model:
      enabled: true
      name: claim
    columns:
      - name: claim_id
        entity:
          name: claim
          type: primary
      - name: loss_region
        dimension:
          type: categorical
```

처음 이 YAML을 볼 때 네 가지 키워드만 잡으면 구조가 한눈에 읽힙니다.

- **`primary` vs `foreign`:** `primary`는 테이블당 유일한 1쪽 기본 키(PK), `foreign`은 여러 행이 같은 값을 가질 수 있는 N쪽 외래 키(FK)입니다. 컴파일러는 이 방향 표시를 보고 중복 합산을 막습니다.
- **`agg_time_dimension: paid_date`:** 이 지표의 기본 집계 날짜입니다. MetricFlow 질의에서는 **`metric_time`**이라는 예약 이름으로 노출됩니다.
- **`dimension: categorical`:** 지역 코드나 상품명처럼 `GROUP BY`에 쓰는 범주 열입니다.
- **`claim__loss_region`의 이중 밑줄(`__`):** `모델명__차원명`을 뜻하는 경로 표기입니다.

이제 Q1이 들어오면 LLM은 SQL을 한 줄도 쓰지 않고 `total_paid_amount`, `claim__loss_region`, 분기 단위 `metric_time` 세 이름만 고릅니다. 노출된 지역 차원이 `claim__loss_region` 하나뿐이라 고객 거주지나 대리점 지역과 헷갈릴 여지가 사라집니다.

다만 MetricFlow는 기간 조건을 명시적 날짜로 받으므로, 기준 시점(2026년 12월)에서 "지난 분기"를 `2026-07-01 ~ 2026-09-30`으로 변환하는 판단은 LLM에 남습니다([MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format)처럼 `last quarter` 상대 기간 문자열을 엔진이 직접 해석하는 도구를 쓰면 이 판단까지 엔진 안으로 옮길 수 있습니다. 컴파일러가 만들어 내는 핵심 SQL은 다음과 같습니다.

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

이 쿼리에서 `payment LEFT JOIN claim`이 중복 합산을 일으키지 않는 이유는 조인 방향 때문입니다. `payment`가 N쪽(`foreign`), `claim`이 1쪽(`primary`)이므로 지급 한 행마다 사고 지역(`loss_region`)이 최대 하나만 붙고 `paid_amount` 행 수가 불어나지 않습니다. 반대로 1쪽 부모(`policy`)에 N쪽 자식(`payment`)을 단순 조인할 때 아래에서 다룰 팬 트랩이 터집니다.

만약 고객 거주 지역(`customer.region`)으로 묶고 싶다면 `payment → claim → policy → customer`(3홉)가 필요해 MetricFlow의 2홉 제한에 걸립니다. 이 경우 모델링 단계에서 `claim` 모델에 고객 지역을 미리 붙여 두어야 하며, 모델에 정의되지 않은 조합은 엔진이 추측하지 않고 거절합니다.

### 집계 버그 해부: 팬 트랩, 캐즘 트랩, 가산성

시맨틱 레이어가 단순한 SQL 템플릿 모음과 결정적으로 다른 이유는 **그레인(grain, 테이블 한 행이 뜻하는 최소 단위)**이 다른 테이블을 합칠 때 생기는 집계 버그를 컴파일러가 구조적으로 차단하기 때문입니다.

#### 1) 팬 트랩(Fan Trap): 한 줄기 1:N 조인으로 숫자가 복제되는 버그

`policy`는 계약당 1행이고 `payment`는 지급당 1행입니다. 계약 `P00003`은 연 보험료가 **120만 원**이며, 아래에 청구 2건(`CL00710`, `CL00846`)의 지급이 각각 1건씩 일어나 총 지급액은 **10,023,366원**입니다.

LLM이 계약별 보험료와 지급액을 한 번에 구하려고 `policy → claim → payment`를 단순 `JOIN`하면 아래와 같은 중간 결과가 만들어집니다.

| `policy_id` | `annual_premium` | `claim_id` | `paid_amount` |
|---|---|---|---|
| `P00003` | **1,200,000** *(복제됨)* | `CL00710` | 6,853,495 |
| `P00003` | **1,200,000** *(복제됨)* | `CL00846` | 3,169,871 |

지급이 2행이라 계약 `P00003`의 연 보험료 120만 원이 두 번 복제됩니다. 이 위에 `SUM(annual_premium)`을 실행하면 **120만 원이 아니라 240만 원**이 나오고, `COUNT(*)`와 `AVG`도 함께 망가집니다.

이를 막으려면 계약당 1행을 지키는 기준 테이블(**스파인 CTE**)과, 지급액을 먼저 계약 단위로 합산해 1행으로 압축한 보조 식(**위성 CTE**)을 나눈 뒤 마지막에 `LEFT JOIN`해야 합니다.

```sql
-- 그레인 안전 질의(스파인 + 위성 CTE): 보험료 1,200,000 / 지급액 10,023,366 정확히 산출
WITH spine AS (
  SELECT policy_id, annual_premium AS premium
  FROM policy
  WHERE policy_id = 'P00003'
),
paid AS (
  SELECT c.policy_id, SUM(y.paid_amount) AS paid
  FROM claim c
  JOIN payment y ON y.claim_id = c.claim_id
  GROUP BY c.policy_id
)
SELECT s.policy_id, s.premium, COALESCE(a.paid, 0) AS paid
FROM spine s
LEFT JOIN paid a ON a.policy_id = s.policy_id;
```

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 팬 트랩과 그레인 안전 수정. 단순 조인은 계약 P00003 한 행을 지급 두 행에 맞춰 복제해 보험료를 240만 원으로 부풀리지만, 스파인과 위성 CTE로 그레인을 먼저 맞추면 정확한 숫자가 나옵니다">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="왼쪽 단순 조인에서는 계약 P00003 한 행이 청구 두 건과 지급 두 행에 조인돼 두 행으로 복제되면서 보험료 합계가 2,400,000으로 부풀고, 오른쪽 그레인 안전 질의에서는 계약당 한 행인 스파인에 계약별로 먼저 집계한 지급액 10,023,366을 붙여 행 수가 하나로 유지되는 비교 도식." />
</a>

#### 2) 캐즘 트랩(Chasm Trap): 부모 테이블을 다리 삼아 양갈래로 곱집합이 터지는 버그

팬 트랩이 한 줄기(`1 → N → M`) 복제라면, **캐즘 트랩**은 부모 테이블 `policy`를 가운데 두고 양쪽 자식 테이블(`claim`과 `coverage`, `N ← 1 → M`)을 동시에 조인할 때 발생합니다([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)).

한 계약에 청구 2건(각 100만 원)과 담보 3건(각 한도 1,000만 원)이 붙어 있다고 가정해 봅시다. 계약의 전체 청구 합계와 전체 담보 한도 합계를 한 번에 구하려고 `claim JOIN policy JOIN coverage`를 실행하면 `2 × 3 = 6행`의 곱집합이 만들어집니다.

| 조인 방식 | 만들어지는 행 수 | 계산된 청구 합계 | 계산된 담보 한도 합계 |
|---|---|---|---|
| **단순 조인** (`claim JOIN policy JOIN coverage`) | `2 × 3 = 6행` | 600만 원 (실제 200만 원의 3배) | 6,000만 원 (실제 3,000만 원의 2배) |
| **위성 CTE 분리** (스파인 `policy`에 각 집계 결합) | `1행` | 200만 원 (정확) | 3,000만 원 (정확) |

#### 3) 가산성(Additivity): 더해도 되는 숫자와 절대 더하면 안 되는 숫자

시맨틱 모델은 지표의 **가산성**도 함께 선언합니다([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)).

- **가산(Additive):** 지급액처럼 지역·시간 어느 축으로 더해도 맞습니다.
- **준가산(Semi-additive):** 월말 보험 준비금 잔액처럼 지역별로는 더할 수 있지만, 1·2·3월 말 잔액 10억 원을 더해 "1분기 잔액 30억 원"이라 쓰면 틀립니다. 시간축에서는 최신 스냅숏을 써야 합니다.
- **비가산(Non-additive):** 손해율(지급액 ÷ 보험료) 같은 비율은 부분 비율을 단순 평균하면 숫자가 왜곡됩니다.

| 지점 | 지급액 | 보험료 | 지점별 손해율 |
|---|---|---|---|
| 서울 | 4억 원 | 10억 원 | 40.0% |
| 제주 | 1억 원 | 1억 원 | 100.0% |
| **잘못된 단순 평균** | — | — | **70.0%** *(오류)* |
| **올바른 합계 후 나눗셈** | 5억 원 | 11억 원 | **45.5%** *(정확)* |

비가산 비율 지표를 모델에 선언해 두면 컴파일러는 언제나 `SUM(paid) / SUM(premium)`으로 먼저 합산한 뒤 나누는 SQL을 생성합니다.

### 도입 시 꼭 확인할 것: 검증된 모델과 거절 테스트

시맨틱 레이어를 도입한다고 문제가 저절로 끝나지는 않습니다. 최근 실증 연구가 짚은 주의점은 두 가지입니다.

첫째, **사람이 검증한 모델만 정확도를 올립니다.** 311문항을 평가한 [OntologyBench(2026)](https://arxiv.org/abs/2612.10226)에서 사람이 검토한 시맨틱 모델은 정확도를 8.2~13.2%p 끌어올렸지만, 에이전트가 자동으로 만든 무검증 모델은 유의한 향상이 없었습니다. 특히 조인 정밀도가 0.80 미만이면 에이전트가 틀린 조인을 맹신해 도구를 안 쓴 기본 상태보다 점수가 떨어졌습니다.

둘째, **없는 지표를 거절하는 능력을 따로 시험해야 합니다.** 적대적 평가 [GROUND(2026)](https://arxiv.org/abs/2608.26157) 40문항에서는 최상위 모델(Claude Opus 4.8)조차 정의되지 않은 지표 거절률이 0.86에 그쳤고, 없는 전년 대비 증감 지표를 세 번 연속 지어냈습니다.

따라서 시맨틱 모델에도 코드와 똑같이 네 가지 CI 관문을 둡니다.

1. 모델 문법·참조 검증(`dbt sl validate`, [Validations](https://docs.getdbt.com/docs/build/validation))
2. 조인 키 유일성·참조 무결성 테스트([Data tests](https://docs.getdbt.com/docs/build/data-tests))
3. 분기별 재무 결산 장부와의 1:1 숫자 대사
4. 지표 변경 승인 주체를 지정하는 소유자 관리([dbt Groups](https://docs.getdbt.com/docs/build/groups))

## 5. 지식 그래프 기초: 모델과 질의어로 사고 전환하기

시맨틱 레이어가 정형 테이블의 집계를 해결했다면, 이제 **Q2(같은 정비업체·손해사정인을 공유하는 연결 청구 찾기)**와 **Q3(업무 규칙 검증)**로 넘어갈 차례입니다. 온톨로지(OWL)와 검증 규칙(SHACL)을 읽기 전에, 먼저 **지식 그래프(Knowledge Graph)**의 데이터 모델과 질의어를 익혀 두면 뒤의 코드가 자연스럽게 읽힙니다([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)).

### 관계형 DB vs 그래프 DB: 언제 그래프가 필요한가

관계형 DB는 고정된 테이블에 행을 저장하고, 관계가 필요할 때마다 외래 키 B-트리 인덱스를 찾아 `JOIN`을 계산합니다. 1~2단계 조인이나 수백만 행의 집합 집계(`SUM`, `GROUP BY`)에는 관계형 DB와 컬럼형 웨어하우스가 훨씬 빠르고 정확합니다.

반면 "이 정비업체와 연결된 청구 → 그 청구의 손해사정인 → 그 손해사정인이 맡은 다른 청구 → 또 다른 정비업체"처럼 깊이가 미리 정해지지 않고 순환까지 생기는 다중 홉 탐색에서는 SQL `WITH RECURSIVE`가 급격히 복잡해지고 느려집니다.

직관적으로 한 노드당 평균 연결 수 $$d$$, 탐색 깊이 $$k$$홉, 전체 행 수 $$N$$일 때 관계형 DB의 다중 자기 조인은 매 홉마다 전체 테이블의 B-트리 인덱스를 다시 뒤져야 하므로 대략 $$O(d^k \log N)$$ 비용이 듭니다. 예를 들어 행이 1,000만 건인 `claim` 테이블에서 3홉을 타면, 중간 단계마다 수천 개 키로 거대한 B-트리를 랜덤 I/O로 재조회하고 임시 조인 테이블을 쌓아야 합니다. 반면 네이티브 그래프 DB는 각 노드가 이웃 간선의 물리 포인터를 직접 들고 있는 **인덱스 없는 인접성(index-free adjacency)** 구조를 씁니다. 덕분에 시작 노드 `CL00044`를 인덱스에서 한 번만 찾고 나면, 그다음부터는 전체 데이터 크기 $$N$$이 수억 건으로 커져도 디스크·메모리 포인터를 따라 실제 방문한 이웃 수 $$O(d^k)$$에만 비례해 탐색합니다. 또한 간선이 외래 키 열이 아니라 자체 ID와 속성을 가진 독립 객체로 저장되어 새 관계를 붙일 때 테이블 DDL을 뜯어고치지 않아도 됩니다.

다만 그래프 DB가 만능은 아닙니다. 한 노드에 연결된 간선 수를 **차수(degree)**라 부르는데, 예를 들어 `"서울"` 노드에 청구 40만 건이 매달린 상태에서 `CL00044 → 서울 → 다른 청구` 경로를 밟으면 중간 단계에서 40만 개 간선을 한꺼번에 펼쳐야 해 성능이 급락합니다. 이렇게 차수가 극단적으로 큰 **슈퍼노드(supernode)**가 생길 법한 범주 값(`"서울"`, `"자동차보험"`)은 공유 노드로 빼지 말고 노드 속성으로 두거나 탐색 방향과 차수 상한을 제한해야 합니다.

| 비교 항목 | 관계형 DB / 웨어하우스 | 그래프 DB (LPG / RDF) |
|---|---|---|
| **핵심 강점** | 대용량 집합 집계(`SUM`, `GROUP BY`), 정형 트랜잭션 | 가변 깊이 다중 홉 탐색, 경로·커뮤니티 분석 |
| **관계 처리 방식** | 외래 키 인덱스 + 실행 시점 `JOIN` 계산 | 자체 ID·속성을 가진 독립 간선 직접 순회 |
| **스키마 유연성** | 사전 DDL 변경 필요 | 노드·간선 유형과 속성을 점진적으로 확장 |
| **피해야 할 오용** | 깊은 가변 홉 순환 탐색, 비정형 개체망 | 전사 결산 `SUM`·`GROUP BY` 집계 엔진 대체 |

### LPG vs RDF: 같은 청구 `CL00044`를 세 모델로 보기

지식 그래프 저장 모델은 크게 **속성 그래프(LPG)**와 **RDF 트리플 그래프** 두 계열로 나뉩니다. 같은 보험 청구 `CL00044` 하나를 관계형 DB, LPG, RDF 1.2로 나란히 비교해 보겠습니다.

<a href="/assets/images/kg-graphdb-101.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 청구 CL00044를 관계형 DB(테이블+JOIN), 속성 그래프(LPG), RDF 1.2 트리플 그래프로 표현한 3단 비교. 데이터 모델에 따라 관계 속성 표현과 표준 질의어가 달라집니다">
  <img src="/assets/images/kg-graphdb-101.png" alt="같은 자동차 보험 청구 CL00044를 1. 관계형 DB(claim, repair_shop, adjuster 테이블과 외래 키 조인), 2. 속성 그래프 LPG(:Claim, :RepairShop, :Adjuster 노드와 속성 달린 :REPAIRED_AT, :HANDLED_BY 간선), 3. RDF 트리플 그래프(주어-술어-목적어 트리플과 RDF 1.2 주석 문법 및 네임드 그래프) 세 모델로 나란히 비교한 도식." />
</a>

**1) 속성 그래프(Labeled Property Graph, LPG)**

노드와 간선 양쪽에 라벨(타입)과 키-값 속성을 자유롭게 붙입니다. 아래처럼 괄호 `()`로 노드를, 대괄호 `[]`로 방향 간선을, 중괄호 `{}`로 속성을 적어 백엔드 개발자에게 매우 직관적입니다.

```cypher
(:Claim {claim_id: 'CL00044'})-[:REPAIRED_AT {loss_date: '2026-01-11', source: 'M00044'}]->(:RepairShop {shop_id: 'S07'})
```

LPG의 국제 표준 질의어는 2024년 제정된 **GQL**([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html))입니다. 이름이 비슷하지만 웹 API 언어인 **GraphQL과는 완전히 다른 그래프 DB 표준**이며, Cypher의 화살표 패턴을 계승합니다. 관계형 SQL 안에서 `FROM GRAPH_TABLE(...)`로 그래프 패턴을 조회하는 **SQL/PGQ**([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html)) 표준도 함께 자리 잡았습니다.

**2) RDF 트리플 그래프와 네임드 그래프, RDF 1.2**

RDF는 모든 사실을 3장에서 본 `(주어, 술어, 목적어)` 트리플과 전역 고유 식별자(IRI)로 표현합니다. 여기에 SQL 스키마나 S3 폴더처럼 각 트리플에 네 번째 칸인 그래프 이름 `G`를 덧붙인 **쿼드(Quad, `(S, P, O, G)`)** 구조가 **네임드 그래프(Named Graph)**입니다. 네 번째 칸 `G` 덕분에 검증된 테이블 매핑 사실(`graph/mapped`)과 LLM 추출 사실(`graph/extracted`)을 물리적으로 섞지 않고 출처별로 격리해 관리할 수 있습니다.

과거 RDF 1.1에는 간선 하나에 사고일이나 출처 같은 속성을 붙이기 까다로운 제약이 있었습니다. 술어 `ins:repairedAt`은 데이터베이스 안의 모든 청구가 함께 공유하는 전역 식별자이므로, `ins:repairedAt` 자체에 `lossDate`를 달면 모든 수리 이력에 같은 날짜가 붙어 버립니다. 그래서 RDF 1.1에서는 아래처럼 간선 하나를 `_:stmt1`이라는 이름 없는 보조 노드(실체화, reification)로 격상해 트리플 4줄로 풀어 쓴 뒤에야 속성을 달 수 있었습니다.

```turtle
# 과거 RDF 1.1 방식(실체화): 간선 1개에 날짜·출처를 달기 위해 보조 노드와 트리플 6줄이 필요
_:stmt1 a rdf:Statement ;
    rdf:subject   claim:CL00044 ;
    rdf:predicate ins:repairedAt ;
    rdf:object    shop:S07 ;
    ins:lossDate  "2026-01-11"^^xsd:date ;
    prov:wasDerivedFrom memo:M00044 .
```

W3C **RDF 1.2 Turtle**(2026년 11월 작업 초안, [W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/))은 `{| ... |}` 주석 문법을 도입해 이 번거로움을 없앴습니다. 이제 한 문장으로 "청구 `CL00044`가 `S07`에서 수리됐다"는 사실과 "그 간선의 사고일·출처"를 함께 적을 수 있습니다.

```turtle
# RDF 1.2 Turtle 발췌: 사실 선언과 간선 속성(사고일·메모 출처 예시)을 한 문장에 표현
@prefix ins:   <https://example.com/insurance#> .
@prefix xsd:   <http://www.w3.org/2001/XMLSchema#> .
@prefix prov:  <http://www.w3.org/ns/prov#> .
@prefix claim: <https://example.com/insurance/claim/> .
@prefix shop:  <https://example.com/insurance/repair_shop/> .
@prefix memo:  <https://example.com/insurance/memo/> .

claim:CL00044 ins:repairedAt shop:S07 {|
    ins:lossDate "2026-01-11"^^xsd:date ;
    prov:wasDerivedFrom memo:M00044
|} .
```

두 모델은 이론적으로 정보 손실 없이 상호 변환할 수 있으므로([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)), 선택 기준은 생태계입니다. OWL 추론·SHACL 검증·다조직 표준 어휘·출처 격리가 우선이면 RDF를, 직관적인 경로 탐색·그래프 알고리즘·앱 통합이 우선이면 LPG를 고릅니다. 주요 클라우드 그래프 엔진(Amazon Neptune, Neo4j Aura, Google Spanner Graph) 비교는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 다룹니다.

### 같은 질문(Q2)으로 배우는 Cypher, SPARQL, Gremlin

SQL 개발자라면 **Q2("청구 `CL00044`와 같은 정비업체·손해사정인을 공유하고 접수일이 `2025-01-14 ~ 2027-01-14` 사이인 다른 청구 찾기")**를 `claim c0 JOIN claim other ON c0.shop_id = other.shop_id AND c0.adjuster_id = other.adjuster_id`로 씁니다. 같은 질문을 세 대표 그래프 질의어로 나란히 써 보면 각 언어의 사고방식이 바로 잡힙니다.

#### 1) Cypher / openCypher (LPG 선언형 — "화살표 그림을 그린다")

`MATCH`는 SQL의 `FROM`/`JOIN`, `(c0:Claim {...})`는 별칭·라벨·속성 필터, `<>`는 불일치, `RETURN`은 `SELECT`입니다([Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/clauses/match/)).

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

#### 2) SPARQL 1.1 (RDF 선언형 — "트리플의 빈칸 `?변수`를 채운다")

`PREFIX`는 Turtle의 `@prefix`와 같지만 끝에 마침표가 없습니다([W3C SPARQL 1.1](https://www.w3.org/TR/sparql11-query/)). `?shop`, `?adj`, `?other`처럼 `?`로 시작하는 토큰이 매칭 변수이며, `GRAPH <.../graph/mapped>`로 매핑 네임드 그래프 안만 지정하고 `FILTER`로 SQL `WHERE` 조건을 겁니다. 핵심은 **같은 변수 이름(`?shop`, `?adj`)을 두 패턴에 반복해 적으면 SQL의 `INNER JOIN`처럼 동작한다**는 점입니다. `claim:CL00044`에서 묶인 정비업체와 손해사정인에 정확히 일치하는 `?other`만 통과하며, 둘 중 하나라도 간선이 비어 있으면 결과에서 빠집니다.

```sparql
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>

SELECT ?other ?d WHERE {
  GRAPH <https://example.com/insurance/graph/mapped> {
    claim:CL00044 ins:repairedAt ?shop ;
                  ins:handledBy  ?adj .
    ?other a ins:Claim ;
           ins:repairedAt ?shop ;
           ins:handledBy  ?adj ;
           ins:reportDate ?d .
  }
  FILTER (?other != claim:CL00044)
  FILTER (?d >= "2025-01-14"^^xsd:date && ?d <= "2027-01-14"^^xsd:date)
}
```

#### 3) Apache TinkerPop Gremlin (LPG 명령형 — "출발점에서 한 걸음씩 걷는다")

선언형 패턴 매칭과 달리, Gremlin은 **탐색 커서(traverser)**가 자신이 지나온 발자취(경로 이력)를 들고 그래프 위를 한 칸씩 걷는 명령형 언어입니다. `.as('이름')`은 현재 발이 닿은 노드에 책갈피를 꽂아 경로에 기억하는 동작입니다.

- **출발과 책갈피:** `g.V().has(...)`로 `CL00044`를 찾아 `.as('c0')` 책갈피를 꽂습니다.
- **왕복 이동과 검증:** `.out('REPAIRED_AT')`으로 정비업체에 갔다가 `.in('REPAIRED_AT')`으로 돌아오며 자기 자신을 제외한 후보에 `.as('other')` 책갈피를 꽂습니다. 이어서 그 후보의 손해사정인(`.out('HANDLED_BY')`)을 거쳐 `.in('HANDLED_BY')`로 되돌아온 노드가 아까 꽂아 둔 책갈피 `c0`와 같은지(`.where(eq('c0'))`) 확인합니다.
- **책갈피 복귀와 날짜 필터:** 검증을 통과한 커서만 `.select('other')`로 경로 이력 속 `other` 책갈피 노드로 되돌아간 뒤 `.dedup()`으로 중복 경로를 지웁니다. 마지막으로 양 끝 날짜를 모두 포함하는 `P.gte(...).and(P.lte(...))`로 기간을 거릅니다(ISO-8601 문자열 속성 기준이며, 타입 지정 날짜 속성이면 엔진별 날짜 함수를 씁니다).

```groovy
g.V().has('Claim', 'claim_id', 'CL00044').as('c0')
  .out('REPAIRED_AT').in('REPAIRED_AT').hasLabel('Claim').where(neq('c0')).as('other')
  .out('HANDLED_BY').in('HANDLED_BY').where(eq('c0'))
  .select('other').dedup()
  .has('report_date', P.gte('2025-01-14').and(P.lte('2027-01-14')))
  .valueMap('claim_id', 'report_date')
```

이제 그래프 모델, 네임드 그래프, Turtle, SPARQL을 모두 익혔습니다. 이 기초 위에서 온톨로지와 SHACL이 업무 규칙을 어떻게 형식화하는지 살펴보겠습니다.

## 6. 온톨로지와 SHACL: 업무 규칙을 적고 모순을 잡는 법 (Q3)

시맨틱 레이어가 테이블 위의 집계 공식을 잠근다면, **온톨로지(Ontology)**는 정형 테이블과 비정형 문서 전체를 가로지르는 개념(클래스), 관계(속성), 논리 규칙(공리)을 정의하는 공유 설계도입니다([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

실무에서 온톨로지는 크게 세 곳에서 힘을 발휘합니다. ① 뒤의 가상 지식 그래프(OBDA)에서 추상 개념 질의를 자동으로 테이블 `UNION` SQL로 펼쳐 주고, ② Q3처럼 약관 조건과 추출 사실의 출처 누락을 닫힌 세계 규칙(SHACL)으로 검사하며, ③ LLM이 생성한 질의나 추출 결과가 허용된 클래스·관계 안에 있는지 검증하는 기준표 역할을 합니다. 단순한 업무 체크 2~3개뿐이라면 일반 SQL이나 파이썬 코드로 충분합니다.

### T-Box · R-Box · A-Box: 스키마, 파생 규칙, 실제 사실

OWL 2의 이론적 토대인 **기술 논리(Description Logic)**는 온톨로지 지식을 세 상자로 나누어 다룹니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). 백엔드 개발자에게 익숙한 데이터베이스 개념과 1:1로 대응합니다.

- **T-Box(Terminological Box ≈ DDL·스키마):** 개념(클래스), 속성, 서로소(disjoint, 동시에 속할 수 없음) 선언을 적는 스키마 층입니다.
- **R-Box(Role Box ≈ 파생 관계 규칙):** "청구가 속한 계약(`claimOf`)의 계약자(`heldBy`)가 곧 청구인(`claimant`)이다"처럼 관계끼리의 합성 규칙을 적습니다.
- **A-Box(Assertional Box ≈ `INSERT`된 실제 행):** 개별 청구 `CL00044`, 계약 `P00757`, 고객 `C0034`의 구체적인 사실입니다.

3장에서 익힌 Turtle 기호로 아래 코드 전체가 바로 이해됩니다. `owl:propertyChainAxiom` 뒤의 소괄호 `( ... )`는 순서를 보존하는 RDF 리스트 표기입니다.

```turtle
@prefix ins:    <https://example.com/insurance#> .
@prefix owl:    <http://www.w3.org/2002/07/owl#> .
@prefix rdfs:   <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:    <http://www.w3.org/2001/XMLSchema#> .
@prefix prov:   <http://www.w3.org/ns/prov#> .
@prefix claim:  <https://example.com/insurance/claim/> .
@prefix policy: <https://example.com/insurance/policy/> .
@prefix cust:   <https://example.com/insurance/customer/> .
@prefix memo:   <https://example.com/insurance/memo/> .

# T-Box: 클래스, 서로소, 상속, 객체 속성, 카디널리티(청구당 계약 1개)
ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .

# 모든 Claim은 Policy를 가리키는 claimOf 간선을 정확히 1개 가져야 함
ins:Claim rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass ins:Policy
] .

# R-Box: 속성 체인(청구 -> 계약 -> 고객 = 청구인)
ins:claimant a owl:ObjectProperty ; owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

# A-Box: 정상(CL00044)과 검사용 청구 5건(CL09001~CL09005)
cust:C0034    a ins:Customer .
policy:P00757 a ins:AutoPolicy ; ins:heldBy cust:C0034 ;
              ins:startDate "2025-01-13"^^xsd:date ; ins:endDate "2026-01-13"^^xsd:date .
claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2026-01-11"^^xsd:date .
claim:CL09001 a ins:Claim ; ins:lossDate "2026-05-10"^^xsd:date .                               # 계약 누락
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .                        # 계약 2개 중복
claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2026-02-01"^^xsd:date .  # 보험기간 밖
claim:CL09004 a ins:Claim ; ins:licenseFinding [ ins:status "unlicensed" ; prov:wasDerivedFrom memo:M09004 ] .
claim:CL09005 a ins:Claim ; ins:claimOf cust:C0034 .                                           # 고객을 계약 자리에 연결
```

R-Box의 속성 체인 규칙을 기술 논리 기호로 쓰면 다음과 같습니다. 여기서 $$\circ$$는 두 관계를 차례로 잇는 합성 기호이고, $$\sqsubseteq$$는 "앞의 관계가 뒤의 관계에 포함된다"는 뜻입니다.

$$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$

위 코드에 처음 등장하는 OWL 핵심 키워드 세 가지를 살펴보면 구조가 완전히 풀립니다.

- **`owl:ObjectProperty` vs `owl:DatatypeProperty`, 그리고 `domain`/`range`:** `claimOf`나 `heldBy`처럼 개체와 개체를 잇는 간선은 `ObjectProperty`, `lossDate`나 `startDate`처럼 개체에 날짜·문자열 같은 리터럴 값을 다는 속성은 `DatatypeProperty`로 구분합니다. `rdfs:domain`은 간선 왼쪽(주어)의 클래스, `rdfs:range`는 간선 오른쪽(목적어)의 클래스를 뜻합니다.
- **`rdfs:subClassOf [ a owl:Restriction ... ]`의 집합 해석:** 대괄호 `[ a owl:Restriction ... ]`은 "Policy를 가리키는 `claimOf` 간선을 정확히 1개 가진 대상들의 익명 집합"을 뜻합니다. `ins:Claim rdfs:subClassOf [ ... ]`는 곧 "모든 `Claim`은 이 집합의 부분집합이어야 한다"는 집합론적 제약 선언입니다.
- **속성 체인의 2홉 추론 추적:** A-Box에는 `claim:CL00044 --claimOf--> policy:P00757`과 `policy:P00757 --heldBy--> cust:C0034` 두 간선만 저장돼 있습니다. 추론기는 R-Box 규칙을 적용해 두 홉을 건너뛰는 새 간선 `CL00044 --claimant--> C0034`를 논리적으로 도출(**함의, entailment**)합니다.

### OWL이 누락과 중복을 통과시키는 이유 (열린 세계 가정)

관계형 DB에 익숙한 개발자가 위 A-Box에 OWL 추론기를 돌리면 의외의 결과를 만납니다. 분명 "모든 청구는 계약이 정확히 1개"라고 적었는데도, 계약이 없는 `CL09001`과 계약이 두 개인 `CL09002`가 모두 오류 없이 통과합니다.

이유는 OWL의 세계관 두 가지 때문입니다. 첫째, OWL은 **열린 세계 가정(OWA)**을 따릅니다. 전화번호부에 이름이 없다고 그 사람이 세상에 존재하지 않는 것은 아니듯, 기록이 빠져 있으면 "위반"이 아니라 "아직 적히지 않았을 뿐"으로 봅니다. 둘째, **고유 이름 가정(UNA)을 두지 않습니다.** `P00757`과 `P00557`이 서로 다르다고 따로 선언하지 않는 한, 같은 계약을 가리키는 두 별칭일 수 있다고 해석합니다.

세 가지 불량 청구(`CL09001`, `CL09002`, `CL09005`)를 OWL 추론기와 닫힌 세계 검사기(RDB·SHACL)에 나란히 넣어 보면 차이가 분명해집니다.

1. **`CL09001` (계약 누락):** RDB·SHACL은 즉시 `NOT NULL` / `minCount` 위반을 냅니다. OWL은 "어딘가에 계약이 있겠지만 아직 입력되지 않았다"고 보고 통과시킵니다.
2. **`CL09002` (계약 2개 연결):** RDB·SHACL은 단일 값·`maxCount` 위반을 냅니다. OWL은 "청구당 계약은 하나여야 하니 `P00757`과 `P00557`은 사실 같은 계약(`owl:sameAs`)이구나"라고 조용히 추론해 버립니다.
3. **`CL09005` (고객을 계약 자리에 연결):** `claimOf`의 목적어는 `Policy`여야 하는데, `C0034`는 `Customer`이고 두 클래스는 서로소(`owl:disjointWith`)입니다. 이때 OWL도 **논리적 모순(비일관성) 오류**를 냅니다.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 보험 예제의 T-Box, R-Box, A-Box. 빨간 점선은 데이터에 적혀 있지 않지만 온톨로지가 논리적으로 함의하는 사실입니다">
  <img src="/assets/images/insurance-tbox-abox.png" alt="T-Box, R-Box, A-Box를 세 단으로 쌓은 도식. 위 두 단에는 Claim, Policy, Customer, RepairShop, Adjuster 사이의 속성과 속성 체인 claimant, 상위 속성 involves가 있고, 맨 아래 단에는 CL00044, CL09001, CL09002와 계약 P00757, P00557, 고객 C0034가 배치된다. 빨간 점선은 데이터에 없지만 논리적으로 함의되는 CL00044 claimant C0034와 P00757 owl:sameAs P00557이다." />
</a>

규칙이 서로 충돌해 비일관(inconsistent) 상태가 되면 형식 논리의 **폭발 원리(principle of explosion)**에 따라 단 하나의 모순에서 임의의 모든 명제가 참으로 도출됩니다. 즉 그래프 전체의 추론 결과가 무의미해지므로, 추론기 일관성 검사가 온톨로지 배포의 첫 관문이 됩니다. 또한 `owl:differentFrom`을 일일이 적어 고유 이름 가정을 흉내 내려는 시도도 계약 ID가 100만 건만 되어도 모든 쌍($$O(N^2)$$)을 선언할 수 없어 실무에서 확장되지 않습니다. 누락·중복·유일성 검사는 처음부터 닫힌 세계 검증기(SHACL)에 맡겨야 합니다.

한편 OWL 2의 모든 표현력을 다 열면 추론 계산 시간이 최악의 경우 기하급수적으로 치솟아 기업 규모 데이터에 쓸 수 없습니다. 그래서 W3C는 쓰임새에 맞춰 표현력 일부를 의도적으로 덜어낸 세 가지 **OWL 2 프로파일**을 표준으로 둡니다([W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)).

| 프로파일 | 핵심 설계 목적 | 의도적으로 뺀 기능 | 대표 용도와 엔진 |
|---|---|---|---|
| **OWL 2 EL** | 클래스가 수십만 개인 대형 분류 계층을 빠르게 계산 | 전칭 제약("모든 관련 대상은 ~여야 한다"), 역속성 | 의료 표준 용어 체계(SNOMED CT) |
| **OWL 2 RL** | `if-then` 규칙 엔진으로 추론 결과를 그래프에 미리 저장(물질화) | 새 익명 개체를 만들어 내는 존재 제약 | 트리플 저장소([GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html), [RDFox](https://docs.oxfordsemantic.tech/reasoning.html)) |
| **OWL 2 QL** | 데이터를 RDB에 두고 SPARQL을 재귀 없는 표준 SQL로 실시간 번역 | 속성 체인, 전이적 속성, `owl:sameAs`, 정확 카디널리티 | 가상 지식 그래프([Ontop](https://ontop-vkg.org/guide/)) |

세 프로파일이 각각 **무엇을 포기하고 무엇을 얻는지** 보험 예제로 풀어 보면 차이가 선명해집니다.

- **OWL 2 EL (대규모 계층 분류용):** 국제 의료 용어 체계 SNOMED CT처럼 개념이 35만 개를 넘는 거대한 분류 트리를 다항 시간 안에 빠르게 계산하는 데 특화돼 있습니다. 대신 *"우수 계약에 연결된 **모든** 정비업체는 1급 지정업체여야 한다"* 같은 **전칭 제약(`owl:allValuesFrom`)**이나 양방향 **역속성(`owl:inverseOf`)**을 뺐습니다. 이 둘을 함께 허용하면 추론기가 모든 경우의 수를 분기해 탐색해야 해서 분류 시간이 폭발하기 때문입니다.
- **OWL 2 RL (규칙 기반 사전 물질화용):** GraphDB나 RDFox 같은 트리플 저장소에서 데이터가 들어올 때 `if-then` 규칙을 돌려 추론된 트리플을 그래프에 미리 저장(**물질화**)해 두고 조회 속도를 높이는 프로파일입니다. 대신 *"모든 청구에는 이름이 적히지 않았더라도 어떤 계약이 반드시 존재한다"*는 **존재 제약(`owl:someValuesFrom`)**을 결론부에 쓰는 것을 뺐습니다. `if-then` 규칙 엔진이 이런 존재 제약을 만나면 없는 계약을 대표하는 익명 빈 노드(`_:b1`, `_:b2`, ...)를 끝없이 새로 만들어 내며 무한 루프에 빠질 수 있기 때문입니다.
- **OWL 2 QL (가상 지식 그래프 · 실시간 SQL 번역용):** 데이터를 그래프 DB로 복사하지 않고 원본 RDB에 둔 채, SPARQL 질의를 재귀 없는 표준 SQL(`SELECT`/`JOIN`/`UNION`) 한 방으로 바꿔 실행하는 Ontop 같은 엔진을 위해 설계됐습니다. 일반 비재귀 SQL로는 깊이를 알 수 없는 재귀 탐색이나 개체 합치기를 한 번에 풀 수 없기 때문에, **전이적 속성**("상위 대리점의 상위 대리점..."), **속성 체인**(`claimOf ∘ heldBy`), **`owl:sameAs`**(서로 다른 ID를 같은 개체로 병합), **정확 카디널리티**(정확히 1개)를 의도적으로 제외했습니다. 대신 RDB가 가진 거대한 테이블을 복사 없이 그대로 질의할 수 있다는 강력한 이점을 얻습니다.

### 실무 단골 버그: `rdfs:domain`을 입력 검증처럼 쓸 때 생기는 일

최근에는 LLM에게 업무 문서나 질문을 주고 온톨로지 초안을 빠르게 뽑으려는 시도가 많습니다. 하지만 실증 평가를 보면 LLM이 만든 초안을 사람 검토 없이 바로 쓰기는 아직 어렵습니다. 특히 오류 패턴을 분석한 연구([Lippolis et al., ESWC 2025](https://arxiv.org/abs/2503.05388))에서 1위로 반복된 실수는 **LLM이 OWL의 속성 규칙(`rdfs:domain`, `rdfs:range`)을 일반 DB의 '입력 검증'처럼 오해해 작성하는 문제**였습니다. 백엔드 개발자도 처음 OWL을 접하면 똑같이 빠지는 함정입니다.

예를 들어 `hasNote`(메모 있음)라는 속성을 `계약(Policy)`과 `청구(Claim)` 둘 다에 붙이고 싶어서 아래처럼 적었다고 가정해 봅시다.

```turtle
# 흔한 실수: "계약 또는 청구에 메모를 붙일 수 있다"는 의도로 작성
ins:hasNote rdfs:domain ins:Policy , ins:Claim .
```

일반적인 타입 시스템에 익숙한 눈에는 `Policy | Claim`(합집합: 둘 중 하나)처럼 보입니다. 하지만 OWL에서 `rdfs:domain`은 입력 검증 규칙이 아니라 **"이 속성을 쓰는 주어(왼쪽 대상)는 반드시 이 클래스에 속한다고 추론하라"**는 규칙입니다. 두 클래스를 나란히 적으면 **"계약이면서 동시에 청구(교집합)"**라는 뜻이 됩니다.

이 상태로 청구 `CL00044`에 메모를 하나 연결하면, OWL 추론기는 오류를 내지 않고 **"CL00044는 청구이면서 동시에 계약이다"**라고 조용히 결론 내려 버립니다. `계약`과 `청구`를 서로 겹칠 수 없는 개념으로 묶어 두었다면 온톨로지 전체가 논리 모순 상태에 빠지고, 그렇지 않다면 청구 건이 계약 목록 집계에 슬그머니 섞여 들어가는 버그가 생깁니다.

의도가 "둘 중 하나"라면 합집합(`owl:unionOf`)으로 명시해야 하고, 입력 형식을 검사하고 싶다면 검증 규칙인 SHACL `sh:or`로 분리해야 합니다. `rdfs:range`도 원리가 완전히 똑같아서, 목적어 클래스를 둘 나열하면 합집합이 아니라 교집합으로 추론된다는 점을 함께 기억해 두어야 합니다.

### 닫힌 세계의 검사관 SHACL과 Q3 약관 판정

누락과 중복을 Pydantic이나 JSON Schema처럼 닫힌 세계 기준으로 잡아내는 일은 검증 표준 언어 **SHACL(Shapes Constraint Language)**이 맡습니다([W3C SHACL](https://www.w3.org/TR/shacl/)). `sh:NodeShape`는 특정 클래스(`sh:targetClass`)에 적용할 검증 스키마이고, `sh:path`는 검사할 속성 경로를 뜻합니다.

```turtle
@prefix ins: <https://example.com/insurance#> .
@prefix sh:  <http://www.w3.org/ns/shacl#> .

ins:ClaimShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:claimOf ;
        sh:minCount 1 ; sh:maxCount 1 ; sh:class ins:Policy ;
        sh:message "청구마다 계약은 정확히 하나여야 합니다."@ko
    ] .
```

앞의 불량 청구 3건에 이 SHACL 셰이프를 실행하면 `CL09001`은 `sh:minCount` 위반, `CL09002`는 `sh:maxCount` 위반, `CL09005`는 `sh:class` 위반으로 깔끔하게 걸러집니다.

이제 이 분업을 보험사 **Q3("이 사고는 보통약관 제4조상 보상 대상인가?")**에 적용해 보겠습니다. 제4조의 면책 사유 네 가지는 성격에 따라 세 유형으로 나뉩니다(합성 데이터에서 면책 단서 42건은 모두 손해사정 메모에 들어 있습니다).

| 제4조 면책 사유 | 필요한 사실과 위치 | 판정 방법 |
|---|---|---|
| **보험기간 외** | 사고일, 계약 시작·종료일(테이블) | 테이블 데이터 대상 SHACL-SPARQL 검사 |
| **무면허 운전** | 면허 상태(손해사정 메모, `CL09004`는 출처가 있어 통과) | W3C 출처 표준(`prov:wasDerivedFrom`)이 붙은 사실만 SHACL 검사(출처 누락 시 차단) |
| **경주·시험 운전 / 고의 사고** | 운행 목적과 의도(손해사정 메모) | 약관과 메모 근거를 LLM이 제시하고 손해사정인이 최종 판정 |

아래는 SHACL 안에 5장에서 배운 SPARQL 조건문을 넣어 검사하는 **SHACL-SPARQL** 예시입니다. 중요한 규칙 하나는 `sh:select`가 **통과 대상이 아니라 위반 행을 돌려준다**는 점입니다. 쿼리 결과가 0행이면 검사 통과이고, 한 행이라도 반환되면 `$this`(현재 검사 중인 청구 노드)와 `?value`(위반 사고일)가 오류 보고서에 찍힙니다. 두 번째 셰이프 `LicenseFindingShape`의 `sh:targetObjectsOf ins:licenseFinding`은 `licenseFinding` 간선의 목적어 노드를 검사 대상으로 잡아 출처 문서가 빠진 추출 사실을 차단합니다. 여기서 표의 `CL09004`가 검사를 통과했다는 뜻은 "무면허인데 보상을 승인한다"가 아니라, "추출된 무면허 단서 노드에 원문 출처(`prov:wasDerivedFrom memo:M09004`)가 빠짐없이 붙어 있으므로 면책 검토 근거로 써도 좋다"는 **출처 무결성 통과**를 뜻합니다. 출처가 빠진 추출 단서라면 바로 이 관문에서 차단됩니다.

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .

ins:LossInPeriodShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:sparql [
        sh:message "사고일이 보험기간 밖입니다(보통약관 제4조)."@ko ;
        sh:select """
            PREFIX ins: <https://example.com/insurance#>
            SELECT $this ?value WHERE {
                $this ins:claimOf ?p ; ins:lossDate ?value .
                ?p ins:startDate ?s ; ins:endDate ?e .
                FILTER (?value < ?s || ?value > ?e)
            }
        """
    ] .

ins:LicenseFindingShape a sh:NodeShape ;
    sh:targetObjectsOf ins:licenseFinding ;
    sh:property [
        sh:path prov:wasDerivedFrom ; sh:minCount 1 ;
        sh:message "출처 문서가 없는 사실은 판정에 쓰지 않습니다."@ko
    ] .
```

> **주의:** `LossInPeriodShape`의 `SELECT` 패턴은 세 날짜가 모두 존재할 때만 매칭됩니다. 날짜가 하나라도 비어 있으면 위반 0건으로 조용히 통과하므로, 실무에서는 날짜 열의 존재를 강제하는 `sh:minCount 1` 셰이프를 반드시 함께 두어야 합니다. 또한 "면허 정지 중 운전" 같은 약관 해석은 코드가 대신할 수 없으므로, Q3의 올바른 응답은 판정된 사유·보류된 사유·약관 원문·근거 문장의 묶음이어야 합니다.

### 역량 질문(CQ)으로 범위 잠그기와 5단계 출시 관문

회사의 모든 지식을 한 번에 온톨로지로 옮기려는 시도는 유지보수 비용에 눌려 실패합니다. 현대 온톨로지 공학은 테스트 주도 개발(TDD)의 단위 테스트처럼 **역량 질문(Competency Question, CQ)**으로 범위를 먼저 잠급니다.

"각 청구의 계약자는 누구인가?(CQ1)", "사고일이 보험기간 밖인 청구는?(CQ2)", "같은 정비업체와 손해사정인을 거친 청구 쌍은?(CQ3)"처럼 답해야 할 질문 목록을 정하고, 소규모 테스트 데이터 위에 실행 가능한 SPARQL 단위 테스트로 고정합니다.

```sparql
# CQ2 단위 테스트: 보험기간 밖 청구 탐지 (기대 결과: CL09003)
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

실무에서는 LLM을 초안 작성 도우미로만 쓰고, 코드 배포처럼 5단계 검증을 거쳐 출시해야 안전합니다.

1. **CQ 정리:** 풀어야 할 업무 질문과 기대 결과를 먼저 확정합니다.
2. **LLM 초안 생성:** CQ와 문서 초안을 바탕으로 클래스·관계 초안을 작성합니다.
3. **자동 기계 관문:** RDF 구문 검사(`RDFLib`), 추론기 일관성 검사(`HermiT`), 온톨로지 안티패턴 린터(`OOPS!` 등 — 위 `rdfs:domain` 교집합 오류 검출), CQ SPARQL 단위 테스트, 표본 데이터 SHACL 검사를 자동으로 돌립니다.
4. **도메인 담당자 검토:** 현업 의미와 예외 규정을 사람이 최종 승인합니다.
5. **버전 릴리스 태그(`2026Q3`):** 이후 `Policy`가 `개인용`·`업무용`으로 분화하는 등 구조가 바뀌어도 REST API 버전을 관리하듯 기존 식별자(IRI)를 곧바로 지우지 않고 폐기 예정으로 표시한 채 매핑과 함께 버전을 올려야 하위 질의가 조용히 깨지지 않습니다.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 온톨로지 릴리스 관문. LLM 초안은 기계 관문 다섯 개와 사람 검토를 모두 통과해야 릴리스 태그를 받고, 실패하면 초안으로 돌아갑니다">
  <img src="/assets/images/ontology-release-gates.png" alt="온톨로지 릴리스 관문 흐름도. 사람이 다듬은 CQ와 LLM 초안이 RDF 구문, 추론기 일관성, 안티패턴 함정, CQ별 SPARQL 테스트, 표본 데이터 SHACL 검사 다섯 관문과 사람 검토를 차례로 지나 2026Q3 릴리스 태그를 받는다. 실패 시 빨간 점선을 따라 초안으로 돌아간다." />
</a>

## 7. 정형 테이블과 비정형 메모를 지식 그래프로 잇는 두 경로 (Q2 완성)

이제 5장의 그래프 기초와 6장의 온톨로지를 실제 보험 데이터에 연결해 **Q2(기준 청구 `CL00044`와 같은 정비업체·손해사정인을 공유하는 ±365일 청구 찾기)**를 끝까지 풀어 보겠습니다.

### 두 갈래 구축 경로: 매핑 그래프 vs 추출 그래프

지식 그래프에 사실이 들어오는 길은 철저히 둘로 나누어 관리해야 합니다.

- **테이블 매핑 지식 그래프(`graph/mapped`):** 사람이 검토한 규칙(R2RML)으로 데이터베이스 행을 기계적으로 옮깁니다. 구축 시점에 LLM이 개입하지 않아 재구축해도 결과가 100% 같지만, 테이블에 `NULL`로 비어 있는 관계는 알지 못합니다.
- **문서 추출 지식 그래프(`graph/extracted`):** LLM이 손해사정 메모를 읽어 개체와 관계를 뽑습니다. 테이블에 없는 숨은 연결까지 찾아내지만 구축 시점의 불확실성이 남습니다.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 데이터에서 테이블 매핑(왼쪽, 검증됨)과 문서 추출(오른쪽, 미검증) 두 경로로 지식 그래프를 만드는 구조. 출처를 붙여 분리해 두고 사람 검토를 거친 연결만 원본 테이블에 반영해 승격합니다">
  <img src="/assets/images/kg-two-routes.png" alt="왼쪽은 claim, repair_shop, adjuster 테이블이 R2RML 매핑을 거쳐 graph/mapped가 되고 shop_id가 NULL인 청구는 연결이 빠지며, 오른쪽은 손해사정 메모에서 규칙 또는 LLM 엔티티 연결로 출처와 함께 graph/extracted를 만들고 사람 검토 큐를 거쳐 claim.shop_id를 보완하는 두 경로 도식." />
</a>

### R2RML 매핑과 NULL이 사라지는 순간 (Q2 1단계)

관계형 테이블의 행을 RDF 트리플로 옮기는 W3C 표준 매핑 언어가 [R2RML(2012)](https://www.w3.org/TR/r2rml/)입니다. `rr:logicalTable`은 원천 테이블, `rr:subjectMap`은 각 행을 노드 IRI로 만드는 템플릿과 네임드 그래프 지정(`rr:graphMap`), `rr:predicateObjectMap`은 열 값을 간선이나 속성으로 잇는 규칙입니다.

```turtle
@prefix rr:  <http://www.w3.org/ns/r2rml#> .
@prefix ins: <https://example.com/insurance#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<#ClaimMap>
  rr:logicalTable [ rr:tableName "claim" ] ;
  rr:subjectMap [
    rr:template "https://example.com/insurance/claim/{claim_id}" ;
    rr:class ins:Claim ;
    rr:graphMap [ rr:constant <https://example.com/insurance/graph/mapped> ]
  ] ;
  rr:predicateObjectMap [
    rr:predicate ins:reportDate ;
    rr:objectMap [ rr:column "report_date" ; rr:datatype xsd:date ]
  ] ;
  rr:predicateObjectMap [
    rr:predicate ins:repairedAt ;
    rr:objectMap [ rr:template "https://example.com/insurance/repair_shop/{shop_id}" ]
  ] ;
  rr:predicateObjectMap [
    rr:predicate ins:handledBy ;
    rr:objectMap [ rr:template "https://example.com/insurance/adjuster/{adjuster_id}" ]
  ] .
```

이 규칙이 `claim` 테이블의 두 행—정비업체가 채워진 `CL00044`와 `shop_id`가 `NULL`인 `CL00023`—을 통과할 때 정확히 무슨 일이 일어나는지 비교해 봅시다.

| 원천 행 (`claim`) | R2RML이 생성하는 트리플 | 결과 |
|---|---|---|
| `CL00044` (`shop_id='S07'`, `adjuster_id='AJ03'`, `report_date='2026-01-14'`) | `a ins:Claim`, `reportDate`, `repairedAt shop:S07`, `handledBy adj:AJ03` (**4개**) | Q2 기준 노드로 정상 등록 |
| `CL00023` (`shop_id=NULL`, `adjuster_id='AJ03'`, `report_date='2026-03-02'`) | `a ins:Claim`, `reportDate`, `handledBy adj:AJ03` (**3개 — `repairedAt` 미생성**) | **`repairedAt` 간선이 아예 사라짐** |

R2RML 코드에서 `rr:column`은 날짜·문자열 같은 리터럴 값을 그대로 붙이고, `rr:template`은 열 값을 끼워 넣어 다른 노드를 가리키는 전역 식별자(IRI) 간선(`shop:S07`)을 만듭니다. R2RML은 템플릿 변수가 `NULL`이면 `NULL` 간선을 만들지 않고 그 트리플을 통째로 생략합니다. 앞서 5장의 Q2 SPARQL은 `?other ins:repairedAt ?shop`이 `INNER JOIN`처럼 작동해 `repairedAt` 간선이 없는 `CL00023`을 아예 제외하므로, 누락될 수 있는 속성을 함께 꺼낼 때는 SQL의 `LEFT JOIN`에 해당하는 SPARQL `OPTIONAL` 절을 써야 합니다. 이 매핑 결과에 5장의 Q2 SPARQL을 실행하면 테이블에 기록된 **47건**(`CL00061`, `CL00086` 등)이 빠짐없이 반환되지만, `shop_id`가 비어 있는 184건 가운데 실제 Q2 조건에 맞는 **9건**(`CL00023` 등)은 `graph/mapped`에 나타나지 않습니다.

### 복사하지 않는 지식 그래프: OBDA와 SQL 재작성

같은 R2RML 매핑이라도 실행 방식은 두 가지입니다. 결과를 그래프 DB에 미리 적재해 두는 **물질화 지식 그래프**와, 데이터는 원본 관계형 DB에 그대로 두고 질의 시점에만 SPARQL을 SQL로 번역해 실행하는 **가상 지식 그래프(OBDA, Ontology-Based Data Access)**입니다([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)).

| 비교 기준 | 물질화 지식 그래프 (Materialized KG) | 가상 지식 그래프 (OBDA / Virtual KG) |
|---|---|---|
| **데이터 저장** | R2RML 실행 결과를 그래프 DB에 별도 적재 | 복사 없음(원본 RDB·데이터 레이크 실시간 조회) |
| **데이터 최신성·삭제** | 동기화 주기만큼 지연(원본 삭제 시 별도 정리 필요) | 원본 테이블과 즉시 일치 |
| **추론·질의 범위** | OWL 2 RL 물질화, 복잡한 다중 홉·문서 그래프 결합 유리 | OWL 2 QL 범위(재귀 없는 SQL 재작성), 대규모 정형 테이블에 최적 |
| **대표 엔진** | Amazon Neptune, GraphDB, RDFox | Ontop (파트 2의 AWS COA 서빙 계층에 탑재) |

OBDA 엔진이 온톨로지 질의를 실시간 SQL로 바꾸는 과정(**PerfectRef** 재작성)은 네 단계로 흐릅니다([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)). 아래에서 별표(`*`)는 "무슨 값이든 상관없이 연결만 있으면 된다"는 익명 와일드카드입니다(`claimOf(*, x)`는 어떤 청구든 `x`를 가리키면 되고, `heldBy(x, *)`는 `x`가 어떤 고객에게든 연결돼 있으면 된다는 뜻). 보험사 온톨로지에 공리 네 개(`I1`: 자동차계약 ⊆ 계약, `I2`: `claimOf`의 목적어는 계약, `I3`: `heldBy`의 주어는 계약, `I4`: 모든 계약은 계약자가 있음)가 있을 때 "모든 계약(`Policy(x)`)" 질의를 역추적해 보겠습니다.

1. **질의 입력:** 사용자가 `Policy(x)`를 요청합니다.
2. **공리 역추적 확장:** 엔진은 "무엇이 `Policy(x)`를 함의하는가?"를 거꾸로 펼칩니다.
   - `I1` 적용: `AutoPolicy(x)` → `Policy(x)`이므로 분기 `AutoPolicy(x)` 추가
   - `I2` 적용: `claimOf(*, x)` → `Policy(x)`이므로 분기 `claimOf(*, x)` 추가
   - `I3` 적용: `heldBy(x, *)` → `Policy(x)`이므로 분기 `heldBy(x, *)` 추가
   - `I4` 적용: `heldBy(x, *)`를 다시 역추적하면 `Policy(x)`로 되돌아오므로, 이미 방문한 노드임을 감지하고 무한 순환 없이 멈춥니다.
3. **R2RML SQL 변환:** 펼쳐진 네 분기를 R2RML 매핑대로 `UNION` SQL로 바꿉니다.
4. **중복 제거(최소화):** `policy` 테이블 전체를 읽는 1번 분기가 2번(`product = 'AUTO'`)과 4번(`customer_id IS NOT NULL`)의 부분집합을 완전히 포함하므로 두 분기를 제거합니다.

```sql
-- 3단계: PerfectRef 4개 분기를 R2RML로 펼친 UNION SQL
SELECT policy_id FROM policy                                       -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product = 'AUTO'          -- AutoPolicy(x) -> 1번의 부분집합이라 제거
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL      -- claimOf(*, x) -> 살아남음!
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;  -- heldBy(x, *)  -> 1번의 부분집합이라 제거

-- 4단계: 최소화 후 실제 실행되는 SQL
SELECT policy_id FROM policy
UNION
SELECT policy_id FROM claim WHERE policy_id IS NOT NULL;
```

여기서 흥미로운 실무 포인트가 드러납니다. 데이터베이스에 `claim.policy_id → policy.policy_id` 외래 키(FK) 제약이 엄격히 걸려 있다면 3번 분기(`claim.policy_id`)도 `policy`의 부분집합임이 보장되므로 최적화 단계에서 함께 지워집니다. 하지만 **FK 제약이 꺼져 있는 레거시 데이터 웨어하우스**에서는 3번 분기가 살아남아, 마스터 `policy` 테이블에서 누락된 고아 계약 번호까지 공리 추론으로 건져 올립니다.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 질의 Policy(x)의 PerfectRef 재작성 트리. 공리 I1·I2·I3으로 세 분기가 생기고 I4에서 되돌아가 멈추며, 최소화 후 policy와 claim 두 조회만 남습니다">
  <img src="/assets/images/perfectref-tree.png" alt="뿌리 원자 Policy(x)가 I1, I2, I3에 따라 AutoPolicy(x), claimOf(*, x), heldBy(x, *)로 확장되고 I4에서 Policy(x)로 돌아가 멈추는 재작성 트리와, 네 UNION SQL 중 policy와 claim 두 줄만 남는 최소화 과정 도식." />
</a>

가상 지식 그래프를 쓸 때 가장 조심할 점은 **조용한 실패(silent failure)**입니다. 예를 들어 온톨로지에는 `ins:TowTruck`(견인차) 클래스가 정의돼 있지만 실제 R2RML 매핑이 어느 테이블에도 연결돼 있지 않다고 가정해 봅시다. LLM이 `SELECT ?t WHERE { ?t a ins:TowTruck }` SPARQL을 생성하면 엔진은 문법 오류를 내지 않고 **조용히 0건을 반환**합니다. 사용자는 "견인차 기록이 테이블에 매핑되지 않았다"가 아니라 "견인차 사건이 0건이다"라고 오해하게 됩니다.

이를 막으려면 생성 앞뒤에 두 안전장치를 둡니다.

- **생성 전 — 활성 온톨로지 축소([NaVQA, IJCAI 2026](https://www.ijcai.org/proceedings/2026/455)):** 실제 R2RML 매핑이 연결된 개념만 추린 '활성 온톨로지'를 LLM에 보여 줘, 매핑이 없는 `ins:TowTruck` 같은 용어를 아예 쓰지 못하게 차단합니다.
- **생성 후 — 형 검사 수리([OBQC, 2024](https://arxiv.org/abs/2405.11706)):** 예를 들어 LLM이 `Policy`를 건너뛰고 `?claim ins:heldBy ?cust`처럼 잘못된 질의를 쓰면, 검증기가 `heldBy`의 `domain`은 `Policy`라는 온톨로지 규칙으로 타입 오류를 잡아내 `?claim ins:claimOf/ins:heldBy ?cust`로 자동 수리하고, 고칠 수 없으면 조용히 0건을 돌려주는 대신 "답할 수 없음"을 반환합니다.

또한 운영 중에는 분석용 복제본이나 데이터 레이크에 연결하고, 원본 테이블 열 변경에 따른 매핑 드리프트를 CI로 감시합니다. 다만 아래 표에서 보듯 A-2(NaVQA·OBQC)를 붙여도 OBDA 엔진 자체는 1:N 팬 트랩·캐즘 트랩 집계 그레인을 자동 분리해 주지 않으므로, 공식 재무 집계(Q1)는 여전히 A-3(시맨틱 레이어)에 맡겨야 합니다.

정형 데이터에 AI를 붙이는 경로 A의 세 단계(A-1 OBDA · A-2 NaVQA/OBQC 검증 · A-3 시맨틱 레이어)와 비교 기준(DDL Text-to-SQL)의 차이를 한 표에 정리하면 다음과 같습니다.

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 정형 데이터 실행 경로 A-1(OBDA), A-2(NaVQA·OBQC 질의 제어 및 검증), A-3(시맨틱 레이어)의 LLM 선택 범위, SQL 생성 주체, 강점과 한계 비교">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="세 정형 실행 경로 A-1(가상 지식 그래프 OBDA), A-2(NaVQA·OBQC 질의 제어 및 검증), A-3(시맨틱 레이어)이 LLM에게 맡기는 범위와 컴파일러·재작성 엔진이 담당하는 영역을 나란히 비교한 도식." />
</a>

| 비교 항목 | A-1: 가상 지식 그래프 (OBDA) | A-2: OBDA + NaVQA·OBQC 검증 | A-3: 시맨틱 레이어 (MetricFlow 등) | 비교 기준: DDL Text-to-SQL |
|---|---|---|---|---|
| **LLM이 만드는 출력** | SPARQL 질의 | 활성 온톨로지 범위 내 SPARQL + 형 검사 수리 | 등록된 지표·차원·필터 이름 | SQL 전체 (`JOIN`·`WHERE`·집계) |
| **SQL 생성 주체** | OBDA 엔진 (OWL 2 QL + R2RML) | 검증을 통과한 뒤 OBDA 엔진이 변환 | 시맨틱 컴파일러 (그레인 안전 CTE) | LLM 직접 생성 |
| **핵심 강점** | 복사 없는 다중 테이블 개념 통합 | 매핑 누락 0건 '조용한 실패' 차단·모름 반환 | 팬·캐즘 트랩 차단, 재무 숫자 100% 재현 | 별도 모델링 없이 즉석 탐색 |
| **대표 한계** | 매핑 누락 시 조용한 0건, `UNION` 비대화 | 검증·수리 왕복 추가, 집계 그레인은 별도 | 미리 선언한 지표·2홉 밖 질문 거절 | 조인·기준일·필터 오류 위험 높음 |
| **적합한 질문** | **Q2 관계** (기초 OBDA) | **Q2 관계** (실무 안전 OBDA) | **Q1 공식 집계** | 일회성 Ad-hoc 탐색 (검증 필수) |

### 메모에서 연결 찾기: 엔티티 해소와 Q2 2단계

이제 `graph/mapped`에서 빠진 9건의 청구를 손해사정 메모에서 찾아내야 합니다. 비정형 문서에서 LLM으로 관계를 뽑을 때는 같은 관계 이름이 수백 개로 쪼개지거나 미세한 표기 차이로 그래프가 끊어지는 결함이 잦습니다(세부 수식과 GraphRAG 알고리즘은 파트 3에서 집중 다룹니다). 실무에서 추출 결과를 안전하게 다루려면 세 가지 원칙을 지켜야 합니다.

1. **마스터 IRI에 직접 연결(엔티티 해소):** LLM이 `"대성모터스 7호점"`이라는 임의 문자열 노드를 새로 만들게 두면, 같은 업체가 `"대성모터스 7호점"`, `"대성모터스7호점(강남)"`, `S07` 세 노드로 파편화되어 Q2에서 9건을 끝내 찾지 못합니다. 따라서 공백·표기를 정규화해 기존 `repair_shop` 마스터 ID(`shop:S07`)에 직접 연결해야 합니다. 반대로 임계값을 너무 느슨하게 잡아 전혀 다른 지점 `"대성모터스 1호점"(S01)`까지 `S07`로 잘못 합치는 **오병합**이 일어나면, 무관한 청구들이 사기 의심 다중 홉 경로에 엮여 조사 전체를 오염시키므로 보수적으로 임계값을 잡습니다.
2. **네임드 그래프와 출처 격리:** 추출된 연결은 반드시 `graph/extracted`에 따로 담아 검증된 `graph/mapped`와 섞이지 않게 관리하고, 원문 메모 ID를 `PROV-O` 출처로 남깁니다. 담당 손해사정인이 바뀌는 등 시간에 따라 변하는 사실은 옛 간선을 덮어쓰지 않고 RDF 1.2 주석(`{| ins:validFrom ... ; ins:validTo ... |}`)으로 유효 종료일을 닫아 이력을 보존합니다.
3. **불일치 항목 사람 검토 후 원본 승격:** 자동 규칙과 LLM 판정이 엇갈리는 소수 항목만 사람 검토 큐로 보내고, 확인된 연결은 원본 테이블 `claim.shop_id`에 역반영해 다음 주기부터 검증된 `graph/mapped`로 승격합니다.

아래 쿼리에서 `GRAPH ?g`는 고정된 그래프 이름 대신 변수 `?g`를 써서 `graph/mapped`와 `graph/extracted` 두 네임드 그래프를 모두 훑고, 각 행이 어느 그래프에서 왔는지 `?g` 값으로 함께 돌려줍니다. 기본 청구 정보는 검증된 `graph/mapped`에서 읽고 정비업체 연결만 양쪽 그래프를 결합하면 테이블 **47건**(`graph/mapped`)과 메모 **9건**(`graph/extracted`) 총 **56건**이 출처 표시(`?g`)와 함께 반환됩니다(원본 역반영 과도기에 같은 청구가 양쪽에 겹치면 앱에서 `graph/mapped`를 우선해 중복 제거).

```sparql
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>

SELECT ?other ?d ?g WHERE {
  GRAPH <https://example.com/insurance/graph/mapped> {
    claim:CL00044 ins:repairedAt ?shop ;
                  ins:handledBy  ?adj .
    ?other a ins:Claim ;
           ins:handledBy  ?adj ;
           ins:reportDate ?d .
  }
  GRAPH ?g { ?other ins:repairedAt ?shop . }
  FILTER (?other != claim:CL00044)
  FILTER (?d >= "2025-01-14"^^xsd:date && ?d <= "2027-01-14"^^xsd:date)
}
```

이처럼 정형 매핑과 비정형 추출을 분리·결합하는 전략은 실제 운영 환경에서도 효과가 검증됐습니다. LinkedIn의 고객 지원 티켓 그래프([Xu et al., SIGIR 2024](https://arxiv.org/abs/2404.17723))는 정형 필드는 규칙으로, 자유 텍스트 본문은 LLM으로 연결해 검색 1순위 적중 지표인 **MRR**(정답 순위의 역수 평균, 1에 가까울수록 1위 적중)을 0.522에서 0.927(+77.6%)로 끌어올렸고, 6개월 A/B 테스트에서 이슈 해결 시간 중앙값을 7시간에서 5시간(-28.6%)으로 줄였습니다.

## 8. 전체 연결: 질문 라우팅, Q4 파이프라인, 5단계 도입 전략

지금까지 카탈로그, 시맨틱 레이어, 지식 그래프, 온톨로지·SHACL 네 구성요소를 각각 살펴보았습니다. 마지막으로 이 네 요소가 하나의 애플리케이션 안에서 어떻게 이어지는지 전체 지도를 완성하고, Q4 실습과 현실적인 도입 순서로 마무리하겠습니다.

### 두 설계 기준으로 다시 그리는 전체 지도

2장에서 미리 꺼내 두었던 두 질문—**검증 여부**와 **확률적 경계**—을 축으로 세우면 네 구성요소와 두 지식 그래프 경로가 하나의 2×2 지도 위에 정리됩니다([SPC, 2026](https://arxiv.org/abs/2608.16663)).

확률적 경계가 빠르고 좁을수록(SQL 작성 전에, 허용 목록 선택만으로 끝날수록) 재현성·감사 가능성·안전성이 높아집니다. 아래 지도에서 **경로 A**는 검증된 모델 위에서 엔진이 답을 계산하는 정형 경로, **경로 B**는 비정형 문서 추출 그래프에서 근거를 찾는 탐색 경로입니다.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 네 구성요소를 검증 여부, 데이터 형태(정형·비정형), 구축·질의 시점 확률적 경계 위에 배치한 지도. 경로 A는 정형 데이터 질의(A-1은 OBDA), 경로 B는 문서 추출 그래프 검색을 뜻합니다">
  <img src="/assets/images/ai-ready-map.png" alt="검증 여부를 세로로, 정형과 비정형을 가로로 나눈 2x2 지도. 정형·검증 영역에 시맨틱 레이어와 테이블 매핑 지식 그래프가, 비정형·미검증 영역에 문서 추출 지식 그래프가 놓이고, 온톨로지는 위쪽 두 영역을, 카탈로그·용어집은 검증 경계 사이를 가로지른다. 각 구성요소의 구축·질의 경계와 대응 질문(Q1~Q4)을 함께 표시한다." />
</a>

실제 업무 질문이 카탈로그 스키마 연결을 거쳐 네 구성요소로 갈라지는 흐름은 다음과 같습니다.

<a href="/assets/images/question-four-pillars-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 업무 질문이 카탈로그의 스키마 연결에서 출발해 질문 유형(Q1~Q4)에 따라 시맨틱 레이어, 매핑·가상 지식 그래프, 온톨로지·SHACL, 정형 필터 후 문서 그래프로 갈라지는 전체 흐름">
  <img src="/assets/images/question-four-pillars-flow.png" alt="질문 입력 후 1단계 카탈로그·용어집 스키마 연결을 거쳐 2단계에서 Q1은 시맨틱 레이어 SQL 컴파일, Q2는 테이블 매핑·OBDA와 메모 추출 그래프 결합, Q3은 온톨로지·SHACL 검사와 약관 근거 제시, Q4는 정형 SQL 필터 후 문서 분류·집계 또는 GraphRAG로 라우팅되는 흐름도." />
</a>

### Q1~Q4 전체 라우팅과 잘못 보냈을 때 터지는 일

질문 성격에 맞지 않는 경로로 라우팅하면 어떤 장애가 생기는지 함께 보면 역할 분담이 더욱 선명해집니다.

| 질문 | 올바른 실행 경로 | 잘못 라우팅하면 터지는 문제 |
|---|---|---|
| **Q1 집계** (지역별 지급액) | 카탈로그 → 시맨틱 레이어 이름 선택 → SQL 컴파일·실행 | DDL Text-to-SQL로 보내면 청구액·사고일 오선택과 팬 트랩으로 숫자 왜곡 |
| **Q2 관계** (공유 정비업체·사정인) | `graph/mapped`(47건) + `graph/extracted`(9건) 출처 구분 결합 | 테이블만 보면 메모 9건 누락, 추출 그래프만 쓰면 전수 목록 신뢰성 붕괴 |
| **Q3 규칙 판정** (제4조 면책) | 날짜 조건 SHACL + 출처 검증된 메모 사실 + 약관 원문(사람 최종 판정) | OWL 추론기만 돌리면 누락·중복 통과, LLM 단독 판정은 약관 환각 위험 |
| **Q4 전체 요약** (사기 수법 116건) | SQL 선행 필터(1,200→116건) → 메모 분류·감사 → SQL 코드 집계 | 상위 `k`개만 읽는 벡터 RAG나 GraphRAG로 보내면 116건 중 일부만 세고 과소 집계 |

정형 테이블과 비정형 텍스트를 한 질문에서 함께 다룰 때는 실무에서 세 가지 하이브리드 패턴을 조합합니다.

- **라우팅(Routing):** Q1~Q3처럼 질문 의도를 먼저 분류해 가장 적합한 엔진으로 보냅니다.
- **SQL 안 텍스트 조건 평가([SUQL, 2023](https://arxiv.org/abs/2311.09818)):** 예를 들어 `SELECT claim_id FROM claim WHERE loss_region = '서울' AND ANSWER(memo_text, '렌터카 기간 부풀리기 여부') = '예'`처럼 SQL로 1,200건을 서울 지역 150건으로 먼저 좁힌 뒤, 남은 행의 짧은 메모에만 LLM 예/아니오 조건을 매깁니다.
- **추출 후 코드 집계([SRAG, 2025](https://arxiv.org/abs/2503.01346)):** 바로 아래 Q4 7단계 파이프라인처럼 문서에서 구조화된 라벨이나 엔티티를 먼저 뽑아 저장한 뒤, 건수·비율 계산은 반드시 SQL이나 코드로 수행합니다. 일반 벡터 RAG로 Q4를 풀면 유사도 상위 10~20건 청크만 컨텍스트에 들어가므로 116건 모집단 전체를 빠짐없이 셀 수 없어 구조적인 과소 집계가 발생합니다.

> **GraphRAG를 검토하는 기준:** 정형 SQL 필터로 대상을 좁혔는데도 **수천 건 이상의 비정형 문서가 남아 있고, 문서 간 다중 홉 연결이나 말뭉치 전역 요약이 필요할 때**만 GraphRAG 인덱스를 검토합니다. 단순 사실 조회는 재순위(rerank) 벡터 RAG와 같은 토큰 예산에서 먼저 비교해야 과투자를 피할 수 있습니다(상세 벤치마크는 파트 3 참조).

### Q4 실습: 7단계 하이브리드 파이프라인

이제 **Q4("올해 사기 의심 청구 116건에서 반복되는 수법과 건수는?")**를 실제로 풀어 보겠습니다. 정형 필터(`fraud_suspect = true` AND 2026년)로 전체 1,200건에서 **116건**으로 줄어들면, 비싼 GraphRAG 인덱스를 만들 필요 없이 아래 7단계 맵-리듀스 파이프라인이 훨씬 정확하고 저렴합니다.

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Q4 사기 의심 청구 116건의 반복 수법을 분석하는 7단계 하이브리드 파이프라인. SQL로 모집단을 잠근 뒤 사람 승인·표본 감사 관문을 거쳐 코드가 최종 건수를 집계합니다">
  <img src="/assets/images/q4-hybrid-flow.png" alt="SQL 필터로 1,200건에서 116건을 확정한 뒤 메모 로드 및 수법 후보 초안 추출, 담당자의 수법 목록 승인, 고정 목록 기반 LLM 라벨링과 근거 인용, 사람 표본 감사, 코드 검증·SQL 집계, 요약 생성 7단계를 거쳐 33건·36건·47건 합계 116건을 산출하는 흐름도." />
</a>

1. **SQL 모집단 고정:** `claim` 테이블에서 `fraud_suspect = true`와 `loss_date` 2026년 조건으로 **116건**을 확정합니다.
2. **메모 로드와 수법 후보 초안 추출:** 확정된 116개 `claim_id`의 손해사정 메모만 불러와 LLM으로 반복 수법 후보 목록 초안을 뽑습니다.
3. **담당자(사람) 수법 목록 승인:** 도메인 담당자가 후보 목록을 검토·정리해 고정 분류표(3개 유형 + `미분류/검토 대상`)로 확정합니다.
4. **고정 분류표 기반 LLM 라벨링:** LLM이 메모마다 승인된 유형 코드와 원문 근거 인용을 구조화 JSON으로 부여합니다.
5. **사람 감사:** 116건 규모에서는 전체(대규모에서는 층화 표본 또는 복수 검토자)를 사람이 점검해 오분류나 누락을 교정합니다.
6. **SQL 집계:** 확정된 라벨의 건수와 비율은 LLM이 아니라 `GROUP BY` SQL로 계산합니다.
7. **요약 보고서 작성과 최종 코드 검증:** 검증된 숫자 표와 대표 인용(`claim_id`)으로 요약 문장을 생성한 뒤, 마지막에 코드로 숫자·인용 일치 여부를 검증합니다.

| 수법 유형 | 건수 | 비율 *(반올림)* | 대표 근거(합성 데이터) |
|---|---:|---:|---|
| 제3자 고의 추돌 유도 | 33건 | 28.4% | 급제동 유도·동일 차량 반복 접촉 진술 |
| 부품 가격 부풀리기 | 36건 | 31.0% | 범퍼·헤드램프 중복·과다 교체 견적 |
| 렌터카 대여 기간 부풀리기 | 47건 | 40.5% | 예: `CL00017` — 실제 수리 기간보다 9일 길게 대여 청구 |
| **합계** | **116건** | **100.0%** | **SQL 모집단과 100% 일치** *(세 비율 합 99.9%는 반올림 차이)* |

### 과설계 경계와 5단계 도입 순서

네 가지 구성요소를 모두 갖춘 아키텍처가 매력적으로 보여도, **모든 팀이 월요일 아침부터 네 구성요소를 다 세울 필요는 없습니다.** 깔끔한 테이블이 20개 미만이고 질문 유형이 단순한 소규모 팀이라면 잘 정리된 스키마 설명과 검증된 SQL 뷰 몇 개만으로 충분합니다.

반대로 여러 부서의 지표가 충돌하고 테이블과 문서가 함께 얽혀 있다면, 아래 다섯 단계로 점진적으로 확장하는 편이 실패가 가장 적습니다.

1. **1단계 — 골든 평가 세트 확정:** 현업이 실제로 자주 묻고 틀리면 큰일 나는 질문 30~50개와 정답 기준을 먼저 만듭니다.
2. **2단계 — 카탈로그 + 시맨틱 레이어(Q1):** 핵심 마트 테이블의 용어·계보를 정리하고, 재무 결산 지표부터 시맨틱 레이어에 올려 장부와 대사합니다.
3. **3단계 — CQ 기반 온톨로지 + SHACL(Q2·Q3):** 전체 도메인이 아니라 꼭 필요한 규칙과 매핑 범위만 CQ로 잘라 온톨로지와 SHACL 검증을 붙입니다.
4. **4단계 — 정형 필터 + 문서 그래프(Q4):** 정형 SQL로 모집단을 좁힌 뒤 비정형 추출·GraphRAG를 결합하고, 같은 토큰 예산의 벡터 RAG와 나란히 검증합니다.
5. **5단계 — 데이터 엔진 권한 강제와 운영 피드백 루프:** 카탈로그, 시맨틱 레이어, OWL·SHACL 자체에는 행·열 권한 엔진이 없습니다. 예를 들어 에이전트가 공유 관리자 계정으로 DB에 붙어 있으면, 부산 지점 담당자가 Q1을 물었을 때 서울·전국 지급액까지 그대로 조회되는 권한 상승 사고가 납니다. 반드시 최종 사용자 신원을 데이터 엔진까지 전달해 행 수준 보안(RLS)·열 마스킹을 강제하고, 비정형 문서 그래프에서도 접근 제어 목록(ACL)이 새지 않게 격리합니다. 출시 후에는 도구 호출, 컴파일된 SQL, 거절률, SHACL 위반 로그를 1단계 평가 세트로 되돌립니다.

세상 전체를 한 번에 모델링하려는 시도는 끝나지 않습니다. 답해야 할 질문부터 정하고, 그 질문에 필요한 업무 의미만 네 구성요소에 나누어 검증하는 순서가 가장 안전하고 빠른 길입니다.

이제 이 네 가지 축이 실제 AWS 서비스와 오픈소스에서 어떤 아키텍처로 구현되는지 확인할 차례입니다. [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서는 AWS Glue 비즈니스 컨텍스트, SageMaker Catalog, dbt MetricFlow on Redshift, Bedrock KB 정형 검색, Amazon Neptune과 클라우드 그래프 DB 비교, COA, AWS Context의 동작 원리와 보안 경계를 해부합니다. 이어서 GraphRAG 알고리즘·통제 벤치마크·AWS 비정형 구현은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, 알고리즘부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 다룹니다.

## 참고문헌

### 1. SQL을 잘 쓰는 에이전트도 기업 데이터에서 틀리는 이유

- [A Benchmark to Understand the Role of Knowledge Graphs on Large Language Model's Accuracy for Question Answering on Enterprise SQL Databases](https://arxiv.org/abs/2311.07509) — data.world, 2023
- [BEAVER: An Enterprise Benchmark for Text-to-SQL (v3)](https://arxiv.org/abs/2409.02038) — MIT, Harvard, TU Munich, Greenshoe, Intel, AWS AI, 2026

### 3. 카탈로그와 용어집: 올바른 테이블을 찾는 출발선

- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/) — OpenLineage Specification
- [Open Data Contract Standard (ODCS) v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/) — Bitol
- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [An Agentic Approach to Metadata Reasoning (v3)](https://arxiv.org/abs/2604.20144) — Google, 2026

### 4. 시맨틱 레이어: 집계 숫자를 코드로 잠그는 법 (Q1)

- [dbt Join Logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs
- [What is LookML?](https://cloud.google.com/looker/docs/what-is-lookml) — Google Cloud Looker
- [Cube Data Modeling Overview](https://cube.dev/docs/product/data-modeling/overview) — Cube
- [Overview of Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake
- [Available Tools in the dbt MCP Server](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt Labs
- [dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt Labs
- [dbt MetricFlow Commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt Labs
- [Cube REST API Query Format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube
- [What is a Chasm Trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP BusinessObjects
- [Additive, Semi-Additive, and Non-Additive Facts](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Kimball Group
- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions](https://arxiv.org/abs/2608.26157) — Cox Automotive, 2026
- [dbt Validations](https://docs.getdbt.com/docs/build/validation) — dbt Labs
- [dbt Data Tests](https://docs.getdbt.com/docs/build/data-tests) — dbt Labs
- [dbt Groups](https://docs.getdbt.com/docs/build/groups) — dbt Labs

### 5. 지식 그래프 기초: 모델과 질의어로 사고 전환하기

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al., ACM Computing Surveys, 2021
- [ISO/IEC 39075:2024 GQL](https://www.iso.org/standard/76120.html) — ISO/IEC, 2024
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO/IEC, 2023
- [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) — W3C, 2026
- [Neo4j Cypher Manual: MATCH](https://neo4j.com/docs/cypher-manual/current/clauses/match/) — Neo4j
- [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/) — W3C, 2013

### 6. 온톨로지와 SHACL: 업무 규칙을 적고 모순을 잡는 법 (Q3)

- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Studer et al., Data & Knowledge Engineering, 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Krötzsch et al., 2012
- [OWL 2 Web Ontology Language Profiles (Second Edition)](https://www.w3.org/TR/owl2-profiles/) — W3C, 2012
- [GraphDB Reasoning](https://graphdb.ontotext.com/documentation/11.2/reasoning.html) — Graphwise
- [RDFox Reasoning](https://docs.oxfordsemantic.tech/reasoning.html) — Oxford Semantic Technologies
- [Ontop Guide](https://ontop-vkg.org/guide/) — Free Univ. of Bozen-Bolzano, Ontopic
- [Ontology Generation using Large Language Models](https://arxiv.org/abs/2503.05388) — Lippolis et al., ESWC 2025
- [Shapes Constraint Language (SHACL)](https://www.w3.org/TR/shacl/) — W3C, 2017
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013

### 7. 정형 테이블과 비정형 메모를 지식 그래프로 잇는 두 경로 (Q2 완성)

- [R2RML: RDB to RDF Mapping Language](https://www.w3.org/TR/r2rml/) — W3C, 2012
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Calvanese et al., JAR 2007
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Xiao et al., IJCAI 2026
- [Increasing the LLM Accuracy for Question Answering: Ontologies to the Rescue! (OBQC)](https://arxiv.org/abs/2405.11706) — Allemang & Sequeda, 2024
- [Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering](https://arxiv.org/abs/2404.17723) — LinkedIn, SIGIR 2024

### 8. 전체 연결: 질문 라우팅, Q4 파이프라인, 5단계 도입 전략

- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL (SPC)](https://arxiv.org/abs/2608.16663) — SPC, 2026
- [SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models](https://arxiv.org/abs/2311.09818) — Stanford, 2023
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
