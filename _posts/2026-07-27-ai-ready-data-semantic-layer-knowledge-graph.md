---
layout: post
title: "AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)"
seo_title: "AI-Ready Data의 네 가지 축: 카탈로그·시맨틱·온톨로지·지식 그래프 (파트 1)"
description: >-
  카탈로그·용어집, 시맨틱 레이어, 온톨로지, 지식 그래프 네 구성요소가 AI-Ready Data를 어떻게 이루고,
  업무 질문이 탐색부터 지표 컴파일·온톨로지 재작성·문서 근거 결합까지 어떻게 흐르는지 자동차 보험 예제로 풀어냅니다.
date: 2026-07-27 12:00:00
modified: 2026-12-20
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: ko
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 2026년 7월에 게시한 글을 2026년 12월에 네 구성요소의 큰 줄기와 동작 원리 중심으로 전면 개편했습니다. AWS 서비스·오픈소스 아키텍처는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서, 지식 그래프·Graph DB 기초와 GraphRAG 알고리즘·벤치마크·AWS 구현은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 다룹니다.*

## TL;DR

- 기업 데이터에 AI 에이전트를 붙일 때 자주 막히는 원인은 모델 성능보다 업무 의미의 부재입니다. 데이터베이스 스키마에는 테이블과 열 이름만 있을 뿐, 어떤 코드 값이 무엇을 뜻하고 어떤 단위로 조인해야 재무 숫자와 맞는지 적혀 있지 않습니다.
- AI-Ready Data는 서로 다른 문제를 푸는 네 구성요소로 이루어집니다. 카탈로그·용어집은 테이블과 사내 용어를 연결해 탐색 출발점을 좁히고, 시맨틱 레이어는 합의된 지표와 조인을 SQL로 컴파일하며, 온톨로지(OWL과 SHACL)는 개념·논리 규칙과 데이터 무결성을 형식화하고, 지식 그래프는 개별 개체와 관계의 사실망을 담습니다.
- 온톨로지 표준 OWL은 기록되지 않은 사실을 거짓이 아니라 "알 수 없음"으로 보는 열린 세계 가정을 따릅니다. 그래서 누락이나 중복을 오류로 잡지 못하며, 무결성 검증은 닫힌 세계 언어인 SHACL이 따로 맡아야 합니다.
- 네 구성요소를 조합하는 설계 기준은 두 가지입니다. 그 지식을 사람이나 실행 가능한 검사가 검증했는지(검증 여부), 그리고 LLM 판단이 결과를 바꿀 수 있는 마지막 지점(확률적 경계)이 어디에 놓이고 선택지가 얼마나 좁은지입니다.
- 실제 질문은 카탈로그의 스키마 연결에서 출발해 성격에 따라 갈라집니다. 정확한 집계는 시맨틱 레이어 컴파일로, 관계 탐색과 규칙 판정은 매핑 지식 그래프·가상 지식 그래프(OBDA)·SHACL로, 문서에만 남은 단서와 말뭉치 요약은 정형 필터로 범위를 좁힌 뒤 GraphRAG로 보냅니다.

*읽는 길잡이: 전체 그림부터 빠르게 잡으려면 1~4장과 7~8장을 먼저 읽고, 온톨로지·SHACL 코드와 가상 지식 그래프(OBDA)의 SQL 재작성 원리가 궁금할 때 5~6장을 천천히 따라가면 됩니다.*

## 1. 스키마만 받은 에이전트가 기업 데이터에서 헤매는 이유

LLM에게 사내 데이터베이스 스키마를 통째로 주고 "지난 분기 지역별 지급 보험금 합계를 구해 줘"라고 물으면 문법적으로 멀쩡한 SQL이 금세 나옵니다. 쿼리도 오류 없이 실행됩니다. 그런데 재무팀 결산 보고서와 숫자를 맞춰 보면 전혀 다른 값이 나오는 일이 흔합니다.

모델이 SQL을 몰라서 벌어지는 문제가 아닙니다. 회사 안에서 사람들이 당연하게 공유하는 업무 의미(business semantics)가 테이블 스키마에는 적혀 있지 않기 때문입니다. 카탈로그·용어집, 시맨틱 레이어, 온톨로지, 지식 그래프 네 개념이 AI-Ready Data 논의에 늘 함께 등장하는 이유는, 스키마에 빠진 업무 의미를 각기 다른 영역에서 채워 주기 위해서입니다.

### 공통 예제: 가상의 자동차 보험사 데이터와 네 가지 질문

이 글과 2·3편 전체에서는 가상의 자동차 보험사를 하나의 공통 사례로 사용합니다. 등장하는 테이블, 행 수치, 약관, 손해사정 메모와 질의 결과는 모두 설명을 위해 만든 합성 데이터입니다. 정형 데이터베이스는 여덟 개 테이블로 구성됩니다.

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

여기에 비정형 문서 세 종류가 함께 쌓입니다. 보통약관(제1~5조), 손해사정 메모, 사고 보고서입니다. 보통약관 제4조는 보상하지 않는 손해(면책 사유)로 고의 사고, 무면허 운전, 경주·시험 운전, 보험기간 밖의 사고 네 가지를 규정합니다. 또한 실무 데이터의 결측을 그대로 반영해 전체 청구 1,200건 가운데 184건(약 15%)은 테이블의 `shop_id`가 비어 있고, "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술함."처럼 손해사정 메모에만 정비업체가 적혀 있습니다.

뒤의 예제와 도식에서 반복해 등장하는 대표 데이터 네 개를 미리 익혀 두면 따라가기가 편합니다.

| 예제 식별자 | 내용 | 주로 살펴보는 곳 |
|---|---|---|
| 계약 `P00003` | 연 보험료 120만 원, 청구 2건·지급 2건(합계 10,023,366원) | 시맨틱 레이어 팬 트랩 계산 |
| 청구 `CL00044` | 계약 `P00757`, 사고일 `2026-01-11`, 접수일 `2026-01-14`, 정비업체 `S07`, 담당 `AJ03` | OWL 추론, R2RML, Q2 탐색 |
| 검사용 청구 `CL09001`~`CL09005` | 계약 누락(`CL09001`), 계약 2개 중복(`CL09002`), 기간 외 사고(`CL09003`), 무면허 단서(`CL09004`), 타입 충돌(`CL09005`) | OWL 열린 세계 vs SHACL 닫힌 세계 |
| 사기 의심 116건 | 2026년 `fraud_suspect = true` 청구와 손해사정 메모 | Q4 7단계 하이브리드 파이프라인 |

이제 여덟 테이블의 DDL(테이블 정의문)만 받은 에이전트에게 "지난 분기 지역별 지급 보험금 합계"를 물어보겠습니다. 에이전트는 SQL을 쓰기도 전에 네 갈림길에서 추측을 시작해야 합니다.

1. **어느 금액 열을 더할까?** 실제 지급액(`payment.paid_amount`)과 고객 청구액(`claim.claimed_amount`) 가운데 무엇이 '지급 보험금'인지 스키마만 봐서는 알 수 없습니다.
2. **어느 지역으로 묶을까?** 사고 지역(`claim.loss_region`), 고객 거주 지역(`customer.region`), 정비업체 지역(`repair_shop.region`), 대리점 지역(`agent.branch_region`) 네 열이 모두 '지역' 후보입니다.
3. **분기를 어느 날짜로 자를까?** 지급일(`payment.paid_date`) 기준인지 사고일(`claim.loss_date`) 기준인지에 따라 분기 말 건수의 귀속이 달라집니다.
4. **어떤 상태만 셀까?** `claim.status`의 `'지급완료'`, `'심사중'`, `'부지급'` 가운데 무엇을 포함할지는 사내 결산 규칙에 달려 있습니다.

현업 질문은 집계에만 머무르지 않습니다. 원하는 답의 형태에 따라 크게 네 유형으로 나뉘며, 유형마다 정답의 조건이 다릅니다.

| 유형 | 보험사 예제 질문 | 정답이 갖춰야 할 조건 |
|---|---|---|
| **집계** | Q1. 지난 분기 지역별 지급 보험금 합계는? | 합의된 정의대로 모든 행을 빠짐없이 센 정확한 숫자 |
| **관계** | Q2. 기준 청구(`CL00044`)와 정비업체·손해사정인이 모두 같고 접수일(`report_date`) 차이가 ±365일 이내인 다른 청구는? | 조건에 맞는 청구의 빠짐없는 목록 |
| **규칙 판정** | Q3. 이 사고는 보통약관상 보상 대상인가? | 약관 조항과 사실 근거를 함께 제시하는 판정 |
| **전체 요약** | Q4. 올해 사기 의심 청구에서 반복되는 수법은? | 수많은 메모에 흩어진 패턴을 묶어 정리한 요약 |

### 실증 연구가 보여 준 병목: 숨은 코드 값과 암묵적 조인 키

"최신 대형 모델은 스키마만 줘도 SQL을 잘 쓰지 않나?"라는 질문에 답해 주는 대표 실증 연구가 두 편 있습니다.

첫 번째는 데이터 카탈로그 기업 data.world 연구진의 손해보험 실험입니다([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). OMG 손해보험 표준 모델 13개 테이블에 43개 질문을 던졌을 때, GPT-4에 테이블 DDL만 주고 SQL을 쓰게 한 경로는 실행 정확도가 16.7%에 그쳤고 테이블 5개 이상을 조인하는 질문에서는 0%였습니다. 반면 OWL 온톨로지와 R2RML 매핑 위에서 SPARQL을 작성해 가상화 엔진이 SQL로 번역해 실행한 경로는 54.2%까지 올랐습니다.

격차의 배경에는 가상화 엔진 뒤에 숨어 있던 17개의 R2RML 매핑 규칙이 있었습니다. 예를 들어 '대리점(`Agent`)'은 별도 테이블이 아니라 `agreement_party_role` 테이블에서 역할 코드가 `'AG'`인 행만 걸러낸 개념이었습니다.

```turtle
# Sequeda et al.(2023) 부록의 R2RML 매핑 발췌
# 계약 당사자 역할 테이블에서 코드가 'AG'인 행만 Agent 클래스로 매핑합니다.
map:TripleMap_Agent_0 a rr:TriplesMap ;
    rr:subjectMap [
        rr:class <http://data.world/schema/insurance/Agent> ;
        rr:template "https://…/d/omg-pc-database/Agent-{party_identifier}"
    ] ;
    rr:logicalTable [ rr:sqlQuery """select distinct party_identifier
from agreement_party_role
join policy on agreement_party_role.agreement_identifier = policy.policy_identifier
where agreement_party_role.party_role_code = 'AG'""" ] .
```

SPARQL 모델은 `Agent`라는 개념 이름만 고르면 엔진이 조인과 `'AG'` 필터를 자동으로 붙여 주었습니다. 반면 DDL만 받은 SQL 모델은 `'AG'` 코드 값을 스키마 어디에서도 볼 수 없으니 추측할 수밖에 없었습니다. SQL 쪽에 같은 매핑 설명을 넘긴 절제 비교는 논문에 없으므로, 이 결과는 "SPARQL이 SQL보다 우월하다"보다 **"숨은 업무 의미를 구조화해 제공했을 때 정확도가 크게 뛴다"**는 근거로 읽는 편이 정확합니다.

두 번째는 실제 기업 웨어하우스 규모의 평가입니다. MIT·Harvard·Intel·AWS AI 등이 만든 [BEAVER v3(2026)](https://arxiv.org/abs/2409.02038)는 평균 테이블 수가 101.5개에 달하는 비공개 기업 웨어하우스 세 곳에서 질문-SQL 9,128쌍을 모았습니다. 공개 벤치마크 Spider 2.0에서 62.9%를 기록한 최강 에이전트 조합(ReFoRCE + Claude 4.5 Sonnet, 임베딩 상위 테이블 검색 입력)조차 실제 웨어하우스에서는 11.4%(GPT-5.2 에이전트 10.8%)로 급락했습니다. ReFoRCE의 세부 F1 점수(Setting 0 기준)는 테이블 고르기 70.1%, 열 고르기 61.6%였습니다. 반면 **외래 키가 명시되지 않은 암묵적 조인 키 찾기(F1 35.5%)**와 **도메인 지식 적용(F1 20.4%)**은 크게 뒤처졌습니다.

따라서 이 글에서 **AI-Ready Data**는 단순히 결측치가 적은 깨끗한 데이터가 아닙니다. Gartner가 명시적 업무 의미의 중요성을 강조했듯([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)), **"답해야 할 업무 질문에 필요한 의미가 기계가 읽을 수 있는 형태로 데이터 옆에 정의되고 검증된 데이터"**를 뜻합니다.

## 2. AI-Ready Data의 네 구성요소 한눈에 보기

앞의 보험사 질문 Q1~Q4를 풀려면 업무 의미를 한곳에 몰아넣기보다 성격에 따라 네 구성요소로 나누어 쌓아야 합니다. 네 구성요소가 각각 어떤 일을 맡는지 먼저 큰 그림부터 잡아 보겠습니다.

| 구성요소 | 쉬운 비유 | 실제로 맡는 일 | 보험사 예제에서의 역할 |
|---|---|---|---|
| **카탈로그·용어집** | 도서관 목록 + 사내 동의어 사전 | 테이블·열 설명, 계보, 품질 계약, 소유자, 사내 동의어(SKOS)를 관리해 탐색 출발점을 좁힘 | "지급 보험금 = 보험금 지급액 = `payment.paid_amount`"를 묶어 후보 테이블과 열 안내 |
| **시맨틱 레이어** | 합의된 지표 계산기 | 웨어하우스 테이블 위에 지표·차원·그레인·조인 경로를 코드로 선언하고 요청 시 SQL로 컴파일 | `total_paid_amount`와 `claim__loss_region`의 조인과 합계를 코드에 고정(Q1) |
| **온톨로지(OWL + SHACL)** | 업무 사전 + 논리·무결성 규칙집 | 업무 개념, 관계, 논리 규칙(OWL)과 닫힌 세계 데이터 제약(SHACL)을 형식 언어로 정의 | "모든 청구는 계약에 속한다", "사고일은 보험기간 안이어야 한다" 정의·검증(Q3) |
| **지식 그래프** | 개체와 관계를 실로 이은 사실망 | 실제 개별 개체(노드)와 관계(간선)를 그래프로 저장·조회(테이블 매핑 또는 문서 추출) | `청구 CL00044` →(입고)→ `대성모터스 7호점` 같은 연결망 탐색(Q2·Q4) |

여기서 자주 헷갈리는 두 가지 관계를 먼저 정리해 두겠습니다.

첫째, **지식 그래프는 만드는 경로에 따라 성격이 완전히 둘로 나뉩니다.** 정형 테이블에서 규칙으로 옮긴 '매핑 지식 그래프'는 검증된 구조화 데이터인 반면, 비정형 문서에서 LLM으로 뽑은 '추출 지식 그래프'는 미검증 후보 지식입니다. 흔히 이 네 가지와 함께 거론되는 **GraphRAG**는 독립된 별도 데이터 계층이 아니라, 뒤쪽(문서 추출 그래프)을 길잡이 삼아 근거 문단을 찾는 검색 기법에 해당합니다. 둘은 신뢰도와 동작 방식이 완전히 다르므로 분리해서 보아야 합니다.

둘째, **온톨로지와 시맨틱 레이어는 이름과 역할이 겹쳐 보이지만 바탕에 둔 논리 가정이 정반대입니다.** 온톨로지 표준 언어 OWL은 데이터베이스에 안 적힌 사실을 "아직 모른다"로 보는 **열린 세계 가정(Open-World Assumption)**을 따르지만([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)), SQL·시맨틱 레이어·SHACL은 지금 없는 행을 "존재하지 않는다"로 보는 **닫힌 세계 가정(Closed-World Assumption)**을 따릅니다. 최근에는 [Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)(아파치 인큐베이팅)처럼 두 세계의 정의를 하나의 개방 YAML 규격에 나란히 담으려는 움직임도 커지고 있습니다.

앞으로 3~6장에서 네 구성요소를 읽을 때는 두 가지 안경을 미리 써 두면 판단이 훨씬 빨라집니다. 첫째는 **검증 여부**(사람이나 실행 가능한 검사가 확인한 지식인가, LLM 추출 초안인가)이고, 둘째는 **확률적 경계**(LLM 판단이 답을 바꿀 수 있는 마지막 지점이 어디이며 선택지가 얼마나 좁은가)입니다. 7장에서 이 두 기준으로 전체 지도를 하나로 묶어 정리합니다.

이제 네 구성요소가 내부에서 어떤 원리로 동작하는지 차례대로 살펴보겠습니다.

## 3. 카탈로그와 용어집: 에이전트 탐색의 출발선

에이전트가 질문을 받았을 때 처음 부딪히는 관문은 SQL 작성이 아니라 "수백 개 테이블 가운데 어느 테이블과 열을 읽어야 하는가?"입니다. 이 첫 구간을 담당하는 구성요소가 데이터 카탈로그와 비즈니스 용어집입니다.

### 기술 메타데이터 위에 더하는 네 가지 비즈니스 컨텍스트

전통적인 데이터 카탈로그는 테이블 이름, 열 타입, 파티션 키, 저장 위치 같은 **기술 메타데이터(technical metadata)**를 자동 수집했습니다. 하지만 `payment.paid_amount`와 `claim.claimed_amount`가 둘 다 숫자형 금액 열이라는 기술 정보만으로는 에이전트가 어느 열을 골라야 할지 판단할 수 없습니다. 에이전트가 실제로 읽어야 하는 정보는 그 위에 덧붙는 네 가지 **비즈니스 컨텍스트(business context)**입니다.

- **설명과 동의어:** 테이블과 열의 업무 정의, 부서별 별칭("지급 보험금" = "보험금 지급액" = `paid_amount`), 코드 값의 뜻(`party_role_code = 'AG'`는 대리점)입니다.
- **계보(Lineage):** 테이블이 어떤 원천과 변환 작업을 거쳐 만들어졌는지 기록합니다([OpenLineage](https://openlineage.io/docs/spec/object-model/)). 이름이 비슷한 `claim_raw`와 `claim_mart` 가운데 무엇이 결산 기준 테이블인지 가르는 근거가 됩니다.
- **데이터 계약과 품질 규칙:** NULL 허용 여부, 유일성, 적재 마감 시각 같은 품질 보장을 기계가 읽는 계약으로 명시합니다([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)).
- **소유자와 접근 범위:** 정의 변경을 승인할 담당 부서(data steward)와 조회 권한 범위입니다.

### 업무 어휘 형식화의 세 단계: 택소노미, SKOS, 온톨로지

사내 용어를 정리한다고 해서 처음부터 무거운 온톨로지를 세울 필요는 없습니다. 업무 어휘는 형식화 수준에 따라 세 단계로 발전합니다.

1. **택소노미(Taxonomy):** "담보 > 배상책임 > 대물배상"처럼 상하 분류 계층만 정리한 나무 구조입니다. 검색 필터와 분류에는 충분하지만 논리 추론 규칙은 없습니다.
2. **SKOS(Simple Knowledge Organization System, W3C 2009):** 사내 용어집과 동의어 사전을 RDF(Resource Description Framework, 사실을 주어·술어·목적어 세 덩어리로 적는 표준 모델) 형식으로 교환하는 어휘입니다. 개념마다 대표 이름(`skos:prefLabel`), 동의어(`skos:altLabel`), 범위 설명(`skos:scopeNote`)을 붙여 자연어를 정확한 열에 연결합니다. 다만 SKOS 명세 스스로도 형식 지식 표현 언어가 아니라고 밝히듯([W3C, 2009](https://www.w3.org/TR/skos-reference/)), `skos:broader`를 적었다고 자동 논리 추론이 일어나지는 않습니다.

   ```turtle
   @prefix skos: <http://www.w3.org/2004/02/skos/core#> .
   @prefix glos: <https://example.com/insurance/glossary/> .

   glos:PaidClaimAmount a skos:Concept ;
       skos:prefLabel "지급 보험금"@ko , "Paid Claim Amount"@en ;
       skos:altLabel  "보험금 지급액"@ko , "실지급액"@ko ;
       skos:scopeNote "payment.paid_amount 합계로 집계하며 claim.claimed_amount와 구분합니다."@ko .
   ```

3. **온톨로지(Ontology):** 개념, 관계, 논리 규칙을 엄밀히 적어 추론기가 숨은 사실을 도출하게 만드는 형식 모델입니다.

### 스키마 연결이 중요한 이유와 카탈로그의 한계

카탈로그를 단순한 문서화로 넘기기 쉽지만, 질문 단어를 올바른 테이블·열·코드 값에 잇는 **스키마 연결(schema linking)**은 에이전트 정확도의 첫 병목입니다. 예를 들어 보험사 질문 `"지난 분기 지역별 지급 보험금 합계"`가 들어오면, 카탈로그가 SKOS 동의어(`지급 보험금` → `payment.paid_amount`)와 계보(상류 스테이징 테이블 `claim_raw` 제외, 결산 정본 `claim`·`payment` 선택)를 제공해 핵심 8개 테이블 가운데 후보를 2개 테이블·3개 업무 열(`payment.paid_amount`, `payment.paid_date`, `claim.loss_region`, 조인 키 `claim_id` 포함)로 압축합니다. 실제 기업 웨어하우스 실패를 분석한 [BEAVER v3(2026)](https://arxiv.org/abs/2409.02038)에서도 오류의 35.2%가 스키마 연결 단계에서 발생했고, 약어 열 이름을 자연스러운 식별자 뷰로 바꾸는 것만으로 여러 실제 데이터베이스에서 SQL 정확도가 뚜렷하게 올랐습니다([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)). Google의 [Metadata Reasoner(2026)](https://arxiv.org/abs/2604.20144) 역시 단순 벡터 검색 대신 에이전트가 계보·품질 지표·용어집을 직접 조회하며 후보를 좁히자 KramaBench 테이블 탐색 F1이 88.6%에 도달해 기존 SQL 에이전트보다 10.7%포인트 높았습니다.

하지만 카탈로그만으로 해결되지 않는 세 가지 빈칸이 남습니다. 카탈로그는 "이 열이 무엇을 뜻하는지" 안내할 뿐 두 테이블을 합칠 때 행이 중복되는 오류(팬 트랩)나 집계 식을 강제하지 못합니다. 용어 설명 역시 자연어 힌트이므로 SQL을 직접 쓰는 LLM이 필터를 빠뜨리거나 다르게 해석할 여지가 남습니다. 그리고 손해사정 메모 본문 안에만 적힌 개체 관계는 테이블 카탈로그가 알지 못합니다. 이 빈칸을 메우기 위해 시맨틱 레이어, 온톨로지, 지식 그래프가 차례대로 등장합니다.

## 4. 조인과 그레인을 코드에 고정하는 시맨틱 레이어

카탈로그가 "어느 테이블과 열을 볼지" 안내한다면, **시맨틱 레이어(Semantic Layer)**는 웨어하우스 테이블 위에 지표(집계 식), 차원(묶고 거르는 기준), 엔티티(조인 키)와 조인 경로를 코드로 선언해 두는 계층입니다. 질문이 들어오면 LLM은 관리 목록에서 이름만 고르고, 엔진이 DB 방언에 맞는 SQL을 결정론적으로 컴파일합니다.

2026년 12월 기준 주요 시맨틱 레이어 도구는 선언 방식에 따라 세 부류로 나뉩니다.

| 방식 | 조인과 지표를 선언하는 곳 | LLM이 고르는 것 | 대표 제약 |
|---|---|---|---|
| **지표 중심:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | 시맨틱 모델의 엔티티와 지표(엔진이 요청마다 조인 탐색) | 지표·차원·필터 이름 | 조인 최대 2홉(3테이블) |
| **모델 중심:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | 모델·큐브 파일에 미리 적은 조인(explore·뷰로 노출) | explore·뷰 안의 필드 | 미리 정한 뷰 밖 조합 불가 |
| **웨어하우스 내장:** [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | 논리 테이블·관계·차원·지표를 담은 스키마 객체 | SELECT 문의 지표·차원 | 해당 웨어하우스 종속 |

에이전트는 이 목록을 API나 MCP(Model Context Protocol) 도구로 조회합니다. 예를 들어 [dbt MCP 서버](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)는 `list_metrics`와 `get_dimensions`로 목록을 보여 주고, `query_metrics`로 실행하며, `get_metrics_compiled_sql`로 컴파일된 SQL을 꺼내 감사하거나 재실행할 수 있게 합니다.

### Q1 풀이: MetricFlow 선언이 SQL로 컴파일되는 과정

보험사의 Q1("지난 분기 지역별 지급 보험금 합계")을 dbt MetricFlow(v1.12 문법 기준, 실행 미검증)로 정의해 보겠습니다. `payment`와 `claim`의 연결 키(`claim_id`), 기준 시간(`paid_date`), 합계 지표(`total_paid_amount`), 사고 지역 차원(`loss_region`, [dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions))을 YAML 한 곳에 고정합니다.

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

이제 Q1이 들어오면 LLM은 `total_paid_amount`, `claim__loss_region`, 분기 단위 `metric_time` 세 이름만 고르면 됩니다. 보험사 스키마에서 `payment`는 실제 지급 완료 건만 담으므로 별도 상태 필터가 필요 없고, 노출된 지역 차원이 `claim__loss_region` 하나뿐이라 고객 지역이나 정비업체 지역과 헷갈릴 여지가 사라집니다.

다만 MetricFlow는 기간 조건을 명시적 ISO 날짜나 {% raw %}`{{ TimeDimension('metric_time', 'quarter') }} >= '2026-07-01'`{% endraw %} 형태로 받으므로 "지난 분기"를 기준일(2026년 12월 14일)에 맞춰 2026년 3분기로 바꾸는 일은 LLM에 남습니다([MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format)처럼 `last quarter` 상대 기간 문자열을 엔진이 직접 해석하는 도구를 쓰면 이 판단까지 엔진 안으로 옮길 수 있습니다. 컴파일러가 최종 생성하는 SQL은 아래와 같습니다.

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

만약 고객 거주 지역(`customer.region`)으로 묶고 싶다면 `payment → claim → policy → customer`(3홉)가 필요해 MetricFlow의 2홉 제한에 걸리므로 `claim` 모델에 고객 지역을 미리 붙여 두어야 합니다([dbt join logic](https://docs.getdbt.com/docs/build/join-logic)). 모델에 없는 질문에는 추측하지 않고 거절합니다.

### 집계 버그의 근원: 그레인, 팬 트랩, 캐즘 트랩, 가산성

시맨틱 레이어가 단순한 SQL 템플릿 저장소와 다른 이유는 **그레인(grain, 테이블 한 행이 뜻하는 최소 단위)**이 서로 다른 테이블을 합칠 때 생기는 중복 합산을 컴파일러가 원천 차단하기 때문입니다.

보험사 예제에서 `policy`는 계약당 1행이지만 `payment`는 지급당 1행입니다. 계약 `P00003`은 연 보험료(`annual_premium`)가 120만 원이고, 이 계약 아래 청구 두 건(`CL00710`, `CL00846`)에 지급이 한 번씩 일어나 총 지급액은 10,023,366원입니다. LLM이 `policy`, `claim`, `payment`를 단순 `JOIN`해 보험료 합계와 지급액 합계를 한꺼번에 구하면 지급 행이 두 개라서 계약 `P00003` 행이 두 번 복제되고, 연 보험료가 120만 원이 아니라 240만 원으로 두 배 부풀어 오릅니다. 이것이 일대다 조인에서 생기는 **팬 트랩(fan trap)**입니다. 이를 막으려면 공통 테이블 식(**CTE**, Common Table Expression)을 나누어, 계약당 정확히 1행을 유지하는 기준 테이블(**스파인**)에 지급액을 계약 단위로 먼저 집계해 압축한 보조 식(**위성 CTE**)을 결합해야 합니다.

```sql
-- 잘못된 단순 조인: 지급이 2행이라 계약 P00003이 복제돼 보험료가 2,400,000으로 부풀어 오름
SELECT p.policy_id,
       SUM(p.annual_premium) AS premium,
       SUM(y.paid_amount)    AS paid
FROM policy p
JOIN claim   c ON c.policy_id = p.policy_id
JOIN payment y ON y.claim_id  = c.claim_id
WHERE p.policy_id = 'P00003'
GROUP BY p.policy_id;

-- 그레인 안전 질의(스파인 + 위성 CTE): 보험료 1,200,000 / 지급액 10,023,366 정확히 산출
WITH spine AS (          -- 기준 테이블(스파인): 계약당 정확히 1행 유지
  SELECT policy_id, annual_premium AS premium
  FROM policy
  WHERE policy_id = 'P00003'
),
paid AS (                -- 위성 CTE: 지급액을 먼저 계약 단위로 집계해 1행으로 압축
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

쌍둥이 함정이 **캐즘 트랩(chasm trap)**입니다([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). 한 계약에 청구 2건(각 100만 원)과 담보(`coverage`) 3건(각 한도 1,000만 원)이 붙어 있다고 가정해 봅시다. `claim ⋈ policy ⋈ coverage`처럼 부모 테이블 `policy`를 다리 삼아 양쪽 일대다 테이블을 함께 조인하면 어떻게 될까요.

| 조인 방식 | 만들어지는 행 수 | 계산된 청구 합계 | 계산된 담보 한도 합계 |
|---|---|---|---|
| **단순 조인** (`claim ⋈ policy ⋈ coverage`) | `2 × 3 = 6행` | 600만 원 (실제 200만 원의 3배) | 6,000만 원 (실제 3,000만 원의 2배) |
| **위성 CTE 분리** (스파인 `policy`에 각 집계 결합) | `1행` | 200만 원 (정확) | 3,000만 원 (정확) |

시맨틱 레이어는 지표마다 위성 CTE에서 자기 그레인대로 먼저 집계한 뒤 공통 스파인에 붙이는 SQL을 컴파일해 두 함정을 구조적으로 차단합니다. 또한 지급액 같은 **가산(additive)** 지표, 월말 준비금 잔액처럼 시간축으로 더하면 안 되는 **준가산(semi-additive)** 지표, 손해율(지급액 ÷ 보험료)처럼 부분 비율을 다시 더하거나 단순 평균하면 틀리는 **비가산(non-additive)** 지표의 성격도 모델에 선언합니다([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)). 예를 들어 서울 지점의 손해율이 40%(지급 4억 ÷ 보험료 10억)이고 제주 지점이 100%(지급 1억 ÷ 보험료 1억)일 때 두 비율의 단순 평균은 70%이지만, 분자와 분모를 먼저 각각 합산해 나누는 실제 전체 손해율은 `(4억 + 1억) ÷ (10억 + 1억) = 45.5%`입니다. 비가산 비율을 모델에 선언해 두어야 컴파일러가 항상 합계 후 나눗셈(`SUM(paid) / SUM(premium)`)을 생성합니다.

### 검증된 모델의 효과와 별도로 시험할 이름 선택·거절 능력

시맨틱 모델을 도입할 때 기억해야 할 실증 교훈은 두 가지입니다.

첫째, **사람이 검증한 모델만 정확도를 올립니다.** 311문항과 코딩 에이전트 5종을 평가한 [OntologyBench(2026)](https://arxiv.org/abs/2612.10226)에서는 사람이 고위험 항목 2,105건을 검토해 722건(34.3%)을 수정·반려했습니다(전체 초안 대비 기록 오류 337건, 2.6%). 이렇게 검증을 마친 Apache Ossie YAML 모델은 정확도를 8.2~13.2점 끌어올렸지만, 에이전트가 스스로 만들고 검증 없이 쓴 모델은 유의한 향상이 없었습니다. 특히 조인 정밀도가 0.80 미만인 모델은 에이전트가 틀린 조인을 맹신해 오히려 점수가 떨어지는 음의 전이를 일으켰습니다.

둘째, **이름 선택과 거절 능력은 SQL 실행과 따로 시험해야 합니다.** 조인과 합계는 컴파일러가 보장해도, 비슷한 차원 둘 중 무엇을 고를지와 정의되지 않은 지표를 물었을 때 거절할지는 LLM의 몫입니다. Cox Automotive의 적대적 평가 [GROUND(2026)](https://arxiv.org/abs/2608.26157) 40문항에서는 최상위 모델(Claude Opus 4.8)조차 정의되지 않은 지표 거절·되묻기 비율이 0.86에 그쳤고 없는 전년 대비 증감 지표를 세 번 연속 지어냈습니다.

따라서 시맨틱 모델 자체에도 네 가지 CI 검증 관문을 둡니다. dbt를 예로 들면 ① 구성 검증(`dbt sl validate`, [Validations](https://docs.getdbt.com/docs/build/validation)), ② 조인 키 유일성·참조 무결성 테스트([Data tests](https://docs.getdbt.com/docs/build/data-tests)), ③ 분기별 재무 결산 수치 대사, ④ 변경 승인 주체를 지정하는 소유자 설정([dbt Groups](https://docs.getdbt.com/docs/build/groups))입니다.

## 5. 열린 세계 추론과 닫힌 세계 검증: 온톨로지와 SHACL

시맨틱 레이어가 테이블 위의 지표 계산을 맡는다면, **온톨로지(Ontology)**는 정형 테이블과 비정형 문서 전체를 가로지르는 공통 개념(클래스), 관계(속성), 논리 규칙(공리)을 정의하는 형식 모델입니다([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

### 30초로 익히는 RDF와 T-Box · R-Box · A-Box

온톨로지 문법(Turtle)을 처음 보더라도 세 가지만 알면 구조를 읽을 수 있습니다. 모든 사실은 `주어 술어 목적어 .` 세 덩어리(RDF 트리플)로 적고, `@prefix ins: <...>`로 웹 주소 모양의 전역 식별자(IRI)를 짧게 줄입니다. `a`는 "타입이 ~이다", 세미콜론(`;`)은 같은 주어를 이어 적는 기호, 대괄호(`[ ... ]`)는 이름 없는 익명 묶음입니다.

OWL 2의 이론적 토대인 기술 논리(Description Logic)에서는 온톨로지 지식을 세 상자로 나누어 이해합니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **T-Box(Terminological Box):** 개념과 속성, 제약 조건을 적는 스키마 층입니다.
- **R-Box(Role Box):** "청구가 속한 계약(`claimOf`)의 계약자(`heldBy`)가 곧 청구인(`claimant`)이다"처럼 속성끼리의 연결 규칙을 적습니다.
- **A-Box(Assertional Box):** 실제 개별 청구 `CL00044`, 계약 `P00757`, 고객 `C0034`의 구체적 사실입니다.

아래는 보험사 예제의 핵심 T-Box·R-Box·A-Box 발췌입니다. 계약(`Policy`)과 고객(`Customer`)은 서로 겹칠 수 없는 서로소 관계이고, 모든 청구는 계약을 정확히 1개 가진다고 선언했습니다.

```turtle
@prefix ins:    <https://example.com/insurance#> .
@prefix owl:    <http://www.w3.org/2002/07/owl#> .
@prefix rdfs:   <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:    <http://www.w3.org/2001/XMLSchema#> .
@prefix claim:  <https://example.com/insurance/claim/> .
@prefix policy: <https://example.com/insurance/policy/> .
@prefix cust:   <https://example.com/insurance/customer/> .

# T-Box: 핵심 클래스·속성·카디널리티(청구당 계약 1개)
ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .

ins:Claim rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass ins:Policy
] .

# R-Box: 속성 체인(청구 -> 계약 -> 고객 = 청구인)
ins:claimant a owl:ObjectProperty ; owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

# A-Box: 정상(CL00044), 계약 누락(CL09001), 계약 2개 중복(CL09002)
cust:C0034    a ins:Customer .
policy:P00757 a ins:AutoPolicy ; ins:heldBy cust:C0034 .
claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 .
claim:CL09001 a ins:Claim .
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .
```

### OWL이 누락과 중복을 오류로 잡지 않는 이유

관계형 데이터베이스에 익숙한 엔지니어가 위 데이터에 OWL 추론기를 돌리면 의외의 결과를 만나게 됩니다. 분명 "모든 청구는 계약이 정확히 1개"라고 선언했는데도 계약이 없는 `CL09001`과 계약이 두 개인 `CL09002`가 모두 오류 없이 통과합니다.

이유는 OWL이 **열린 세계 가정(OWA)**을 따르고 **고유 이름 가정(Unique Name Assumption, UNA)도 두지 않기 때문**입니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). UNA가 없으면 `P00757`과 `P00557`처럼 이름이 달라도 "서로 다르다(`owl:differentFrom`)"고 따로 적지 않는 한 같은 계약의 두 별칭일 수 있다고 봅니다. 세 가지 데이터 오류를 RDB·SHACL과 OWL로 나란히 비교해 보면 세계관의 차이가 한눈에 들어옵니다.

| 데이터 상황 | RDB / SHACL (닫힌 세계 + UNA) | OWL 추론기 (열린 세계, UNA 없음) |
|---|---|---|
| **누락** (`CL09001`, 계약 없음) | `NOT NULL` / `sh:minCount` 위반 오류 | 오류 아님 ("어딘가 계약이 존재하는데 아직 안 적혔을 뿐") |
| **중복** (`CL09002`, 계약 둘) | 외래 키 / `sh:maxCount` 위반 오류 | 오류 아님 ("하나여야 하니 `P00757 owl:sameAs P00557`이구나" 추론) |
| **모순** (`CL09005`, 고객을 계약으로 연결) | 타입 / `sh:class` 위반 오류 | **논리적 비일관성 오류** (`Policy`와 `Customer` 서로소 충돌) |

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 보험 예제의 T-Box, R-Box, A-Box. 빨간 점선은 데이터에 적혀 있지 않지만 온톨로지가 논리적으로 함의하는 사실입니다">
  <img src="/assets/images/insurance-tbox-abox.png" alt="T-Box, R-Box, A-Box를 세 단으로 쌓은 도식. 위 두 단에는 Claim, Policy, Customer, RepairShop, Adjuster 사이의 속성과 속성 체인 claimant, 상위 속성 involves가 있고, 맨 아래 단에는 CL00044, CL09001, CL09002와 계약 P00757, P00557, 고객 C0034가 배치된다. 빨간 점선은 데이터에 없지만 논리적으로 함의되는 CL00044 claimant C0034와 P00757 owl:sameAs P00557이다." />
</a>

추론기가 모든 공리를 만족하는 해석에서 예외 없이 도출하는 사실을 **함의(entailment)**라 부릅니다. 속성 체인 규칙 $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$ 덕분에 `CL00044`가 `C0034`를 청구인으로 가진다는 사실이 자동으로 도출됩니다. 반대로 모순이 생겨 모델이 하나도 없는 비일관적 온톨로지는 아무 문장이나 참으로 도출해 버리므로, 추론기 일관성 검사는 온톨로지 배포의 첫 관문입니다.

W3C는 표현력과 계산 속도의 균형을 맞추기 위해 세 가지 **OWL 2 프로파일**을 둡니다([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)). **OWL 2 EL**은 의료 용어처럼 클래스가 수십만 개인 거대 계층을 빠르게 분류할 때 쓰고, **OWL 2 RL**은 규칙 엔진으로 추론 결과를 미리 저장하는 트리플 저장소([GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html), [RDFox](https://docs.oxfordsemantic.tech/reasoning.html))에 알맞습니다. **OWL 2 QL**은 데이터를 관계형 DB에 그대로 두고 SPARQL을 실시간 SQL로 바꿔 실행할 때([Ontop](https://ontop-vkg.org/guide/)) 씁니다. OWL 2 QL이 속성 체인, 전이적 속성, `owl:sameAs`를 일부러 뺀 이유는 임의 길이의 사슬을 따라가는 규칙이 들어가면 재귀 없는 표준 SQL로 질의를 재작성할 수 없기 때문입니다.

### 닫힌 세계의 검사관 SHACL과 Q3 약관 판정

누락과 중복을 데이터베이스 제약처럼 잡아내는 일은 닫힌 세계 검증 언어 **SHACL(Shapes Constraint Language, W3C 2017)**이 맡습니다([W3C SHACL](https://www.w3.org/TR/shacl/)).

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

같은 데이터에 OWL 추론기(`owlrl`)와 SHACL 검증기(`pyshacl`)를 함께 돌리면 역할 차이가 분명해집니다. OWL은 `CL00044 claimant C0034` 같은 새 사실을 추론하고 `CL09005`의 타입 모순을 잡는 반면, SHACL은 `CL09001`의 계약 누락(`sh:minCount`)과 `CL09002`의 중복(`sh:maxCount`)을 즉시 위반으로 보고합니다.

이 분업을 보험사 Q3("이 사고는 보통약관 제4조상 보상 대상인가?")에 적용하면 네 가지 면책 사유가 성격에 따라 세 유형으로 나뉩니다(합성 데이터에서 면책 단서 42건은 모두 손해사정 메모에 들어 있습니다).

| 제4조 면책 사유 | 필요한 사실과 위치 | 판정 방법 |
|---|---|---|
| **보험기간 외** | 사고일, 계약 시작·종료일(테이블) | 테이블 데이터 대상 SHACL-SPARQL 제약(날짜 누락 시 보류 경고) |
| **무면허 운전** | 면허 상태(손해사정 메모·보고서, 예: `CL09004`) | W3C 출처 기록 어휘([PROV-O](https://www.w3.org/TR/prov-o/) `prov:wasDerivedFrom`)가 붙은 추출 사실만 SHACL 검사 |
| **경주·시험 운전 / 고의 사고** | 운행 목적과 의도(손해사정 메모) | 약관과 문서 근거를 LLM이 제시하고 손해사정인이 최종 판정 |

아래에서 `ins:LossInPeriodShape`(SHACL-SPARQL)는 사고일이 계약 기간을 벗어나면 위반을 내고, `ins:LicenseFindingShape`(속성 셰이프)는 추출된 면허 사실에 `prov:wasDerivedFrom` 출처가 빠졌을 때 위반을 냅니다. 면허 사실 트리플 자체가 아예 없을 때는 `sh:targetObjectsOf` 대상 노드가 0개라 위반 없이 통과하므로, 근거 부재 시 보류 처리는 애플리케이션 계층에서 따로 수행해야 합니다.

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

(`xsd:date`의 `<` 비교는 SPARQL 1.1 표준 `xsd:dateTime` 연산을 확장한 엔진 기능으로 `pyshacl`에서 동작합니다.) 주의할 점은 날짜 누락입니다. 위 `LossInPeriodShape`의 `SELECT` 패턴은 `lossDate`, `startDate`, `endDate` 세 값이 모두 존재할 때만 매칭되므로, 날짜 중 하나라도 비어 있으면 위반 0건으로 조용히 통과합니다. 따라서 실무에서는 날짜 열의 존재를 강제하는 `sh:minCount 1` 필수 속성 셰이프를 반드시 병행해야 합니다. SHACL은 위반 보고서만 낼 뿐 새 사실을 쓰지 않고, "면허 정지 중 운전" 같은 약관 해석은 코드가 대신할 수 없습니다. 그래서 Q3의 올바른 답은 "보상 대상입니다" 한 줄이 아니라 판정된 사유, 보류된 사유, 약관 원문과 근거 문장의 묶음이어야 합니다.

### 역량 질문(CQ) 기반 범위 고정과 5단계 릴리스 관문

세상 전체를 한 번에 모델링하려는 시도는 과거 Cyc 같은 대형 프로젝트가 보여 주듯 유지보수 비용에 눌려 실패하기 쉽습니다([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). 현대 온톨로지 공학([Grüninger & Fox, 1995](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf); [eXtreme Design, 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf))은 테스트 주도 개발(TDD)의 단위 테스트처럼 **역량 질문(Competency Question, CQ)**으로 범위를 확정합니다.

"사고일이 계약 보험기간 밖인 청구는?(CQ2)", "같은 계약자 가운데 같은 정비업체와 손해사정인을 거친 앞뒤 청구 쌍은?(CQ3)"처럼 답해야 할 질문을 먼저 정하고, 작은 픽스처 데이터 위에 실행 가능한 SPARQL 단위 테스트로 고정합니다.

```sparql
# CQ2 단위 테스트: 보험기간 밖 청구 탐지 (기대 결과: CL09003)
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

최근에는 LLM으로 온톨로지 초안을 빠르게 뽑으려는 시도가 많지만, 실증 평가는 사람 검토 없이는 위험하다고 경고합니다. [CQ4OE(2026)](https://arxiv.org/abs/2609.26029)에서 LLM의 클래스 초안 F1은 약 60%였지만 깊은 계층 폐포(closure) F1은 16.7%, CQ당 전체 공리 일치율은 2.1%에 머물렀습니다. [Lippolis 등(ESWC 2025)](https://arxiv.org/abs/2503.05388)에서도 **`rdfs:domain`·`rdfs:range`를 열린 세계 추론 규칙이 아니라 검증 제약처럼 다루다 생기는 함정**—특히 다중 `rdfs:domain` 교집합 오류([OOPS!](https://oops.linkeddata.es/catalogue.jsp) P19)—이 치명 오류 1위로 반복됐습니다. OWL에서는 한 속성에 `rdfs:domain`을 둘 적으면 합집합("계약 또는 청구")이 아니라 교집합("계약이면서 동시에 청구")으로 추론합니다.

```turtle
# 주의(OOPS! P19): 두 rdfs:domain 선언은 합집합이 아니라 교집합(Policy ∩ Claim)으로 추론됨
ins:hasNote rdfs:domain ins:Policy , ins:Claim .
# 의도가 합집합이라면 owl:unionOf를 쓰거나, 검증이 목적이면 SHACL sh:or로 분리해야 함
```

따라서 LLM은 초안 보조에만 쓰고, ① CQ 정리 → ② LLM 초안 → ③ 기계 관문 1~5번(RDF 구문, 추론기 일관성, OOPS! 함정, CQ SPARQL 테스트, 표본 SHACL) → ④ 사람 검토 → ⑤ 버전 릴리스 태그(`2026Q3`)의 5단계 출시 절차를 거쳐야 안전합니다.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 온톨로지 릴리스 관문. LLM 초안은 기계 관문 다섯 개와 사람 검토를 모두 통과해야 릴리스 태그를 받고, 실패하면 초안으로 돌아갑니다">
  <img src="/assets/images/ontology-release-gates.png" alt="온톨로지 릴리스 관문 흐름도. 사람이 다듬은 CQ와 LLM 초안이 RDF 구문, 추론기 일관성, OOPS! 함정, CQ별 SPARQL 테스트, 표본 데이터 SHACL 검사 다섯 관문과 사람 검토를 차례로 지나 2026Q3 릴리스 태그를 받는다. 실패 시 빨간 점선을 따라 초안으로 돌아간다." />
</a>

## 6. 테이블 매핑과 문서 추출로 갈리는 지식 그래프

온톨로지가 개념과 규칙의 설계도라면, **지식 그래프(Knowledge Graph)**는 그 위에 실제 개체와 관계를 올린 사실망입니다. 지식 그래프를 설계할 때 가장 먼저 갈라야 할 기준은 사실이 들어오는 경로입니다.

- **테이블 매핑 지식 그래프(`graph/mapped`):** 사람이 검토한 규칙(R2RML)으로 데이터베이스 행을 기계적으로 옮깁니다. 구축 시점에 LLM이 개입하지 않아 재구축해도 결과가 동일하고 검증된 지식이 되지만, 테이블에서 비어 있는 채 메모에만 적힌 관계는 알지 못합니다.
- **문서 추출 지식 그래프(`graph/extracted`):** LLM이 손해사정 메모 같은 문서를 읽어 개체와 관계를 뽑습니다. 테이블에 없는 숨은 연결까지 포착하지만 구축 시점의 불확실성이 그래프 안에 남습니다.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 데이터에서 테이블 매핑(왼쪽, 검증됨)과 문서 추출(오른쪽, 미검증) 두 경로로 지식 그래프를 만드는 구조. 출처를 붙여 분리해 두고 사람 검토를 거친 연결만 원본 테이블에 반영해 승격합니다">
  <img src="/assets/images/kg-two-routes.png" alt="왼쪽은 claim, repair_shop, adjuster 테이블이 R2RML 매핑을 거쳐 graph/mapped가 되고 shop_id가 NULL인 청구는 연결이 빠지며, 오른쪽은 손해사정 메모에서 규칙 또는 LLM 엔티티 연결로 출처와 함께 graph/extracted를 만들고 사람 검토 큐를 거쳐 claim.shop_id를 보완하는 두 경로 도식." />
</a>

지식 그래프의 저장 모델(속성 그래프 LPG vs 트리플 그래프 RDF)과 질의 언어(Cypher·SPARQL·Gremlin) 비교, 그리고 문서 추출 그래프의 세 결함과 GraphRAG 알고리즘 상세는 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 별도로 깊이 다룹니다. 여기서는 두 경로가 보험사 Q2를 어떻게 함께 완성하는지에 집중해 보겠습니다.

### R2RML 매핑으로 푸는 Q2 1단계와 NULL의 벽

관계형 테이블의 행을 RDF 그래프로 옮기는 W3C 표준 규칙이 [R2RML(2012)](https://www.w3.org/TR/r2rml/)입니다. 아래 규칙은 `claim` 테이블의 행을 `graph/mapped` 네임드 그래프에 옮기고 `shop_id`와 `adjuster_id` 외래 키를 `ins:repairedAt`, `ins:handledBy` 관계로 연결합니다.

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

이 매핑 위에서 Q2("기준 청구 `CL00044`와 정비업체·손해사정인이 같고 접수일 차이가 ±365일 이내인 다른 청구")를 SPARQL로 돌리면 `graph/mapped`에 기록된 47건(`CL00061`, `CL00086` 등)이 빠짐없이 결정론적으로 반환됩니다(`morph-kgc` + `pyoxigraph` 확인).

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

한계는 `NULL`입니다. R2RML은 값이 빈 열에서 트리플을 만들지 않으므로 `shop_id`가 비어 있는 184건(약 15%) 가운데 Q2 조건에 맞는 9건(`CL00023` 등)은 `graph/mapped`에 나타나지 않습니다.

### 물질화 vs 가상 지식 그래프(OBDA): SQL 재작성과 NaVQA · OBQC

같은 R2RML 매핑이라도 실행 방식은 두 갈래로 나뉩니다. 매핑 결과를 그래프 DB에 미리 적재해 두는 **물질화 지식 그래프(Materialized KG)**와, 데이터는 관계형 DB에 그대로 두고 질의 시점에만 SPARQL을 SQL로 번역해 실행하는 **가상 지식 그래프(Virtual KG / OBDA)**입니다([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)).

| 비교 기준 | 물질화 지식 그래프 (Materialized KG) | 가상 지식 그래프 (OBDA / Virtual KG) |
|---|---|---|
| **데이터 저장** | R2RML 실행 결과를 그래프 DB에 별도 적재 | 복사 없음(원본 RDB·데이터 레이크 실시간 조회) |
| **데이터 최신성** | 동기화 주기만큼 지연 | 원본 테이블과 즉시 일치 |
| **추론·질의 범위** | OWL 2 RL 물질화, 복잡한 다중 홉·문서 그래프 결합 유리 | OWL 2 QL 범위(비재귀 SQL 재작성), 대규모 정형 테이블에 최적 |
| **대표 엔진** | Amazon Neptune, GraphDB, RDFox | Ontop (AWS COA 서빙 계층에 탑재) |

OBDA 엔진은 질의가 들어오면 OWL 2 QL 공리를 거꾸로 따라가 질의를 `UNION` 분기로 넓힌 뒤(**PerfectRef 재작성**), R2RML 매핑대로 SQL로 펼치고 중복되는 분기를 지워(**최소화**) 원본 DB에서 실행합니다. 예를 들어 "모든 계약"을 묻는 질의 `Policy(x)`에 보험사 공리(I1 자동차계약 ⊆ 계약, I2 `claimOf`의 치역은 계약, I3 `heldBy`의 정의역은 계약, I4 모든 계약은 계약자가 있음)를 적용하면 네 개의 `UNION` 분기가 만들어지고, 중복을 지우고 나면 두 조회만 남습니다.

```sql
-- 1단계: PerfectRef 4개 분기를 R2RML로 펼친 UNION SQL (도식과 맞춘 'AUTO' 기준)
SELECT policy_id FROM policy                                      -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product = 'AUTO'         -- AutoPolicy(x) -> 1번에 포함돼 제거
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL     -- claimOf(*, x) -> 살아남음!
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL; -- heldBy(x, *)  -> 1번에 포함돼 제거

-- 2단계: 최소화 후 실제 실행되는 SQL
SELECT policy_id FROM policy
UNION
SELECT policy_id FROM claim WHERE policy_id IS NOT NULL;
```

둘째·넷째 줄은 `policy` 전체 조회에 포함돼 사라지지만 셋째 줄(`claim.policy_id`)은 살아남아, 마스터 테이블에서 누락된 계약 번호까지 공리 추론으로 찾아냅니다. Ontop은 이런 공리를 매핑 자체에 미리 녹여 두는 T-매핑으로 실무 SQL을 간결하게 유지합니다([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)).

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 질의 Policy(x)의 PerfectRef 재작성 트리. 공리 I1·I2·I3으로 세 분기가 생기고 I4에서 되돌아가 멈추며, 최소화 후 policy와 claim 두 조회만 남습니다">
  <img src="/assets/images/perfectref-tree.png" alt="뿌리 원자 Policy(x)가 I1, I2, I3에 따라 AutoPolicy(x), claimOf(*, x), heldBy(x, *)로 확장되고 I4에서 Policy(x)로 돌아가 멈추는 재작성 트리와, 네 UNION SQL 중 policy와 claim 두 줄만 남는 최소화 과정 도식." />
</a>

다만 가상 지식 그래프에서는 매핑이 없는 온톨로지 개념으로 SPARQL을 써도 오류 없이 0건이 반환되는 '조용한 실패'가 생깁니다. 최신 연구는 이 위험을 생성 전·후 두 지점에서 차단합니다. **[NaVQA(IJCAI 2026)](https://www.ijcai.org/proceedings/2026/455)**는 실제 매핑된 요소만 추린 '활성 온톨로지' 안에서만 질의를 생성하게 범위를 미리 좁혀 다중 홉 조용한 실패를 10분의 1 수준으로 낮췄고, **[OBQC(2024)](https://arxiv.org/abs/2405.11706)**는 생성된 SPARQL에 8가지 형 검사 규칙을 돌려 최대 세 번 수리하고 못 고치면 '모름'을 반환해 정확도를 42.9%에서 72.6%('모름' 8% 별도)로 끌어올렸습니다.

### 비정형 메모 연결과 출처 격리로 완성하는 Q2 2단계

메모에서 LLM이 그래프를 뽑을 때는 스키마 폭발, 그래프 단절, 정답 엔티티 약 3분의 1 누락이라는 구조적 약점이 따라옵니다. 이를 실무에서 안전하게 보완하려면 세 가지 원칙을 지켜야 합니다.

1. **마스터 IRI에 직접 연결:** LLM이 임의 문자열 노드를 새로 만들게 두지 않고, `repair_shop` 마스터 테이블이 이미 있다면 기존 식별자(`shop:S07`)에 직접 연결합니다. 메모에 코드(`S07`)가 적혀 있으면 규칙으로, 상호명만 있으면 대조 LLM으로 잇습니다.
2. **네임드 그래프와 사실 단위 출처 격리:** 추출 연결은 `graph/extracted`에 따로 담아 검증된 `graph/mapped`와 섞이지 않게 관리하고, 원문 메모와 실행 ID를 `PROV-O` 출처로 남깁니다. 시간에 따라 바뀌는 사실은 옛 엣지를 지우지 않고 이중 시간(bi-temporal)으로 닫아 감사 추적을 보존합니다.
3. **불일치 항목 중심의 사람 검토 큐 승격:** 자동 추출기와 LLM의 판정이 엇갈린 소수 항목(전체의 13% 미만)만 사람 검토 큐로 보내고([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)), 확인된 연결은 원본 `claim.shop_id`에 반영해 다음 주기부터 검증된 `graph/mapped`로 승격합니다.

이렇게 문서 개체를 사내 온톨로지와 마스터 IRI에 이어 두는 계층을 "비정형 데이터의 시맨틱 레이어"라고 부릅니다([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). 보험 예제에서 `graph/mapped`와 `graph/extracted`를 함께 조회하며 출처 그래프(`GRAPH ?g`)를 표시하면 테이블 47건 + 메모 9건 = 총 56건이 모두 드러납니다. 실제 운영 사례로 LinkedIn의 고객 지원 티켓 그래프는 정형 필드를 규칙으로, 자유 텍스트 본문을 LLM으로 연결해 오프라인 평균 역순위(`MRR`)를 0.522에서 0.927(+77.6%)로 끌어올렸습니다([Xu et al., 2024](https://arxiv.org/abs/2404.17723)). 이어진 6개월 무작위 A/B 테스트에서는 이슈 해결 시간 중앙값이 7시간에서 5시간(-28.6%)으로 단축됐습니다.

## 7. 두 설계 기준과 질문 하나의 전체 여정

카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 네 구성요소를 모두 익혔습니다. 이제 이 네 요소를 어떤 기준으로 조합해야 하는지 공통 판별 기준을 세우고, 실제 업무 질문(Q1~Q4) 하나가 네 층을 어떻게 통과하는지 끝에서 끝까지 따라가 보겠습니다.

### 모든 아키텍처를 분류하는 두 기준: 검증 여부와 확률적 경계

도구 이름이나 유행어를 외우기보다 두 가지 질문으로 모든 구성을 분류하면 선택 기준이 분명해집니다.

1. **검증 여부:** 그 지식을 사람이나 실행 가능한 검사가 참이라고 확인했는가, 아니면 LLM 추출 초안을 그대로 쓰는가? 초안을 누가 만들었느냐가 아니라 검증 관문을 통과했느냐가 기준입니다.
2. **확률적 경계(stochastic boundary):** LLM 판단이 최종 결과(숫자·목록·판정·근거)를 바꿀 수 있는 마지막 지점이 구축 시점과 질의 시점에 각각 어디에 놓이고, 그 지점에서 모델의 선택 범위가 얼마나 좁은가?([SPC, 2026](https://arxiv.org/abs/2608.16663))

예를 들어 Q1에서 DDL Text-to-SQL은 LLM이 SQL 전체를 작성한 뒤에 경계가 끝나지만, 시맨틱 레이어는 모델이 관리 목록에서 이름 몇 개만 고르면 SQL 생성 전에 경계가 끝납니다. 두 기준 위에 네 구성요소를 올려 보면 아래 2×2 지도가 완성됩니다. **경로 A**는 검증된 모델 위에서 엔진이 답을 계산하는 정형 데이터 질의(A-1은 OBDA), **경로 B**는 문서 추출 그래프에서 근거를 찾아 답변하는 그래프 검색입니다.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 네 구성요소를 검증 여부, 데이터 형태(정형·비정형), 구축·질의 시점 확률적 경계 위에 배치한 지도. 경로 A는 정형 데이터 질의(A-1은 OBDA), 경로 B는 문서 추출 그래프 검색을 뜻합니다">
  <img src="/assets/images/ai-ready-map.png" alt="검증 여부를 세로로, 정형과 비정형을 가로로 나눈 2x2 지도. 정형·검증 영역에 시맨틱 레이어와 테이블 매핑 지식 그래프가, 비정형·미검증 영역에 문서 추출 지식 그래프가 놓이고, 온톨로지는 위쪽 두 영역을, 카탈로그·용어집은 검증 경계 사이를 가로지른다. 각 구성요소의 구축·질의 경계와 대응 질문(Q1~Q4)을 함께 표시한다." />
</a>

### 1단계→2단계: 카탈로그 탐색에서 세 가지 정형 실행 경로로

질문이 들어오면 에이전트는 먼저 카탈로그에서 SKOS 동의어, 계보, 데이터 계약을 확인해 원시 테이블(`claim_raw`)을 걸러내고 질문 성격을 판별합니다. 그다음 정형 데이터가 필요한 질문(Q1, Q2, Q3 날짜 조건, Q4 선행 필터)은 경로 A로, 문서 근거와 요약이 필요한 질문은 경로 B로 분기합니다.

<a href="/assets/images/question-four-pillars-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 업무 질문이 네 가지 AI-Ready Data 축을 흐르는 전체 경로. 카탈로그·용어집에서 출발해 질문 유형(Q1~Q4)에 따라 시맨틱 레이어, 온톨로지·매핑 지식 그래프, 문서 추출 그래프(GraphRAG)로 분기합니다">
  <img src="/assets/images/question-four-pillars-flow.png" alt="사용자 질문이 1. 카탈로그·용어집의 발견 및 스키마 연결을 거친 뒤, 2. 시맨틱 레이어(Q1 집계), 3. 온톨로지+매핑 지식 그래프(Q2·Q3 관계·규칙), 4. 추출 지식 그래프/GraphRAG(문서 근거·Q4) 세 실행 가지로 분기하는 흐름도. 왼쪽 빨간 점선 상자는 DDL만으로 Text-to-SQL에 직행할 때 실패하는 이유를 요약한다." />
</a>

경로 A 안에서도 LLM에게 허용하는 선택 범위에 따라 세 방식으로 나뉩니다.

| 방식 | LLM이 작성하는 것 | 실행 전 제어·검사 | 질의 시점 경계와 선택 범위 |
|---|---|---|---|
| **A-1. OBDA(가상 지식 그래프)** | SPARQL 질의 전체 | 없음(미매핑 개념은 빈 결과 반환) | SPARQL 작성 직후(자유 질의) |
| **A-2. 온톨로지 질의 제어·검증** | SPARQL 또는 SQL 질의 전체 | 생성 전 활성 온톨로지 범위 제한(6장 NaVQA) 또는 생성 후 형 검사·수리(6장 OBQC) | 마지막 통과 질의 직후(자유 질의) |
| **A-3. 시맨틱 레이어 지표 컴파일** | 관리 목록 속 지표·차원·필터 이름 | 이름·조인·그레인 정적 검증(범위 밖 거절) | 이름 선택 직후, SQL 생성 전(제한된 목록) |

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 테이블 위의 세 정형 경로 비교. A-1은 LLM이 자유 SPARQL을 작성하고, A-2는 NaVQA·OBQC로 생성 전 범위 제한이나 실행 전 검사·수리를 더하며, A-3는 관리 목록에서 이름만 고르면 컴파일러가 조인과 집계 SQL을 생성합니다">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="왼쪽 A-1 OBDA(자유 SPARQL 작성 후 엔진이 T-Box 재작성과 R2RML 펼치기로 SQL 생성), 점선 상자 A-2(NaVQA 활성 온톨로지 제한 또는 OBQC 실행 전 검사와 최대 3회 수리), 오른쪽 A-3 시맨틱 레이어(지표·차원 이름만 선택하면 컴파일러가 SQL 생성)를 나란히 비교한 흐름도." />
</a>

6장에서 살펴본 OBDA 재작성과 NaVQA·OBQC 제어, 그리고 4장의 시맨틱 레이어 컴파일을 다섯 가지 안전장치로 대조해 보면 A-3로 갈수록 엔진이 책임지는 영역이 넓어집니다.

| 보호 장치 | A-1 OBDA | A-2 온톨로지 질의 제어·검증 | A-3 시맨틱 레이어 |
|---|---|---|---|
| **조인을 모델에서 가져옴** | 매핑이 속성을 조인으로 변환(어느 속성을 이을지는 LLM 작성) | SPARQL은 A-1과 동일, SQL은 LLM이 직접 작성 | 엔티티 선언(MetricFlow) |
| **지표를 생성 대신 컴파일** | 없음 | 없음 | 정의가 한 곳에만 존재 |
| **원본 저장소 전수 실행** | 있음 | 있음 | 있음 |
| **실행 전 정적 제어·검사** | 없음 | NaVQA 활성 온톨로지(생성 전), OBQC 형 검사(생성 후) | 구성 검증, 정적 검사기 |
| **답하지 못하면 거절** | 없음 | OBQC '모름' 반환 | 범위 밖 질문 거절 |

### 3단계: 비정형 근거(GraphRAG) 연결과 하이브리드 결합 3패턴

테이블과 규칙만으로 닫히지 않는 질문(Q2의 메모 전용 정비업체, Q3의 고의·경주 약관 단서, Q4의 사기 수법 발견)은 문서 추출 그래프(경로 B, GraphRAG)로 넘어갑니다. 통제 벤치마크가 보여 준 설계 교훈은 세 가지입니다(세부 알고리즘과 수치는 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 다룹니다).

1. **검색 토큰 예산을 맞추면 벡터 RAG와의 격차가 크게 줄어듭니다.** 단순 사실 조회는 재순위 벡터 RAG가 유리하고, 멀티홉 추론과 전역 요약 다양성에서 GraphRAG가 강점을 냅니다([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371); [GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)).
2. **집계와 빠짐없는 목록은 경로 B에 맡기지 않습니다.** 추출 누락과 LLM의 낮은 zero-shot 그래프 개수 세기 정확도(PaLM 62B 노드·간선 세기 25% 미만, [Talk like a Graph, 2023](https://arxiv.org/abs/2310.04560)) 때문에 경로 B는 순위 기반 근거 발굴과 정형 필터 후 문서 요약에만 써야 합니다.
3. **실무에서는 정형(경로 A)과 비정형(경로 B)을 세 패턴으로 결합합니다.** ① 질문 의도에 따라 경로를 나누는 **질문 유형 라우팅**(예: AWS COA 라우터), ② 필터·집계는 SQL이 맡고 텍스트 판독만 LLM에 넘기는 **한 질의 안의 연산 분리**([SUQL, 2023](https://arxiv.org/abs/2311.09818)), ③ 여러 문서에서 사실을 구조화된 표로 뽑아낸 뒤 SQL로 집계하는 **추출 후 SQL 집계**([SRAG, 2025](https://arxiv.org/abs/2503.01346))입니다.

## 8. 실전 설계 청사진과 5단계 도입 전략

경로 A(검증된 정형 축)와 경로 B(문서 추출 그래프 검색)는 경쟁 관계가 아니라 상호 보완 관계입니다. 확률적 경계를 가능한 한 앞단으로 밀어 올리고, 그 지점에서 모델의 선택 범위를 좁히며, 질문 유형에 맞춰 두 경로를 조합합니다.

### 경로 A vs 경로 B 한눈에 비교하기

| 비교 기준 | 정형 데이터 질의 (경로 A: 카탈로그·시맨틱·온톨로지·매핑 KG) | 그래프 검색 (경로 B: 문서 추출 KG·GraphRAG) |
|---|---|---|
| **지식의 출처** | 사람이 설계·검증한 카탈로그, 지표, 온톨로지, 매핑 | LLM이 문서에서 추출한 엔티티, 간선, 요약 |
| **구축 시점 경계** | 없음(규칙 매핑) 또는 사람 검토 앞 | 구축의 맨 끝(재구축 시 결과 변동) |
| **질의 시점 경계** | 질의 직후(A-1·A-2) 또는 이름 선택 직후(A-3) | 최종 답변 작성 뒤 |
| **집계와 필터링** | 엔진의 정확한 전수 계산 | 취약(엔티티 누락 + LLM 세기 오류) |
| **다중 홉 관계** | 모델링된 테이블 경로의 빠짐없는 집합 | 문서 전용 연결의 순위 기반 후보 |
| **규칙 판정** | 결정론적 SHACL·규칙 검사 | 근거 문단 검색(해석 판정은 LLM·사람) |
| **말뭉치 전체 요약** | 범위 밖 | 주 용도(정형 필터로 대상 선행 축소 필요) |
| **실패 양상** | 거절 또는 빈 결과(미매핑 조용한 실패 주의) | 일부 근거로 그럴듯하게 쓴 문장 |

### 보험사 Q1~Q4 최종 청사진과 Q4 7단계 파이프라인

네 질문 가운데 단일 경로로 끝나는 것은 Q1뿐입니다. Q2, Q3, Q4는 모두 경로 A로 범위를 먼저 확정하고 경로 B로 문서 근거를 채웁니다.

| 질문 | 유형 | 최종 선택 경로 | 근거 |
|---|---|---|---|
| **Q1.** 지난 분기 지역별 지급 보험금 합계 | 집계 | A-3 시맨틱 레이어 컴파일 | LLM은 지표·차원 이름만 선택, 조인·그레인·합계는 엔진 고정 |
| **Q2.** 기준 청구(`CL00044`) 연관 청구(±365일) | 관계 | A-1 `graph/mapped` + 메모 엔티티 연결(`graph/extracted`) | 검증된 테이블 47건 + 출처 태그 메모 9건 = 56건 |
| **Q3.** 보통약관 제4조 보상 대상 여부 | 규칙 판정 | SHACL-SPARQL(날짜) + 출처 SHACL(면허) + 경로 B 근거 → 사람(고의·경주) | 결정론적 검사와 약관 해석 분리, 보류 사유 명시 |
| **Q4.** 올해 사기 의심 청구의 반복 수법 | 전체 요약 | SQL 필터(A) → 수법 발견(B) → 사람 승인 → LLM 라벨링 → 사람 감사 → SQL 집계(A) | 116건으로 먼저 좁히고 건수는 SQL로만 계산 |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Q4를 엔진, LLM, 사람 단계로 나눈 7단계 하이브리드 파이프라인. 질의 시점 경계는 4단계 메모 라벨링 뒤에 놓이고, 최종 건수는 감사된 라벨을 SQL로 집계합니다(총 116건)">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Q4 7단계 하이브리드 흐름도. (1) SQL로 116건 필터링, (2) LLM 후보 사기 수법 도출, (3) 사람 SKOS 분류 승인, (4) LLM 메모별 라벨과 근거 인용문 부여, (5) 사람 라벨 감사, (6) SQL로 33·36·47건 집계, (7) 코드로 요약 숫자와 인용문 대조." />
</a>

1. **정형 필터(엔진):** `loss_date`가 2026년이고 `fraud_suspect = true`인 청구 116건을 SQL로 먼저 추립니다.
2. **후보 수법 발견(LLM):** 116건의 메모를 직접 읽거나 map-reduce로 후보 수법을 뽑습니다(필터링된 대상이 수만 건일 때만 전역 GraphRAG 적용).
3. **분류 승인(사람):** 승인된 수법 목록을 SKOS 개념 체계로 고정합니다.
4. **메모별 라벨링(LLM, 질의 시점 경계):** 승인 목록 중 하나와 원문 근거 문장을 붙입니다.
5. **라벨 감사(사람):** 116건 전체(대규모는 층화 표본)를 감사하고 라벨 정확도를 함께 보고합니다.
6. **집계(SQL):** 감사된 라벨을 SQL `GROUP BY`로 결정론적으로 셉니다.
7. **요약 + 코드 검증(LLM + 코드):** 최종 요약 문장의 숫자·수법 이름·인용문이 4·6단계 행과 일치하는지 코드로 대조합니다.

| 승인된 사기 수법 | SQL 건수 | 손해사정 메모 근거 인용 예시 |
|---|---|---|
| 고의 급제동 추돌 유도 | 33 | 급정거 직후 후방 추돌 발생, 상대 차량 탑승자 3명 동일 한방병원 동시 입원 |
| 부품 교체 과다 청구 | 36 | 입고 검수 사진의 손상 범위를 넘는 부품 교체가 견적서에 다수 포함됨 |
| 렌터카 대여 기간 부풀리기 | 47 | 정비 완료 후에도 대여 기간이 9일 더 청구됐고 렌터카와 정비업체 주소가 같음 |
| **합계** | 116 | *(합성 데이터는 청구당 1수법; 실무에서는 중복 라벨과 미분류 건수를 함께 대사)* |

*(참고: 고의 급제동 추돌 유도 33건은 제3자 보험사기 정황이며, Q3의 피보험자 고의 사고 면책 단서와는 별개입니다.)*

### 실무 5단계 도입 순서와 마무리 판단

실무에서 가장 먼저 확실한 성과를 낼 수 있는 영역은 경로 A(검증된 카탈로그·시맨틱 레이어·온톨로지/SHACL)입니다. 반면 사람 검토 없는 LLM 생성 모델, 토큰 통제 없는 GraphRAG 만능론, 그리고 영어 중심 추출기의 한국어 적용은 반드시 표본 검증을 거쳐야 합니다.

실무 팀이 바로 밟을 수 있는 5단계 도입 순서는 다음과 같습니다.

1. **질문 수집과 평가 세트 구축:** 사내 질의 로그를 네 유형(Q1~Q4)으로 분류하고 사람이 정답을 확인한 평가 세트를 먼저 만듭니다.
2. **카탈로그·용어집 정비와 집계 지표 고정:** 핵심 테이블 설명·동의어·계보를 정리하고 재무와 대사할 집계 지표부터 시맨틱 레이어로 선언합니다.
3. **관계·규칙 판정은 CQ 기반 온톨로지 + SHACL:** 필요한 질문만큼만 CQ로 범위를 좁혀 온톨로지와 매핑을 만들고, CQ SPARQL 테스트와 SHACL을 CI 관문에 넣습니다.
4. **문서 관계·요약은 정형 필터 + 그래프 검색:** 경로 A로 대상을 먼저 좁힌 뒤 경로 B를 붙이고, 같은 토큰 예산의 벡터 RAG와 나란히 비교합니다.
5. **권한은 바깥 데이터 엔진에서 강제:** 카탈로그, OWL·SHACL, 시맨틱 레이어 자체에는 행·열 권한 의미론이 없고 원시 SQL 도구나 쓰기 자격으로 우회할 수 있으므로, 접근 제어는 질문한 사용자의 신원을 기준으로 데이터베이스와 실행 엔진에서 강제합니다.

세상 전체를 한 번에 모델링하려는 시도는 끝나지 않습니다. 답해야 할 질문부터 정하고 그 질문에 필요한 업무 의미만 네 구성요소에 나누어 검증하는 순서가 가장 안전하고 빠른 길입니다.

이제 이 네 구성요소가 실제 클라우드 서비스와 오픈소스에서 어떤 아키텍처로 구현되는지 확인할 차례입니다. [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서는 AWS Glue 비즈니스 컨텍스트, SageMaker Catalog, dbt MetricFlow on Redshift, Bedrock KB 정형 검색, Neptune, COA, AWS Context의 동작 원리와 조합 전략을 해부합니다. 또한 지식 그래프와 Graph DB 기초, GraphRAG 네 계열 알고리즘과 AWS 구현은 [AI-Ready Data의 네 가지 축: 지식 그래프와 GraphRAG, Graph DB부터 AWS 구현까지 (파트 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 다룹니다.

## 참고문헌

### 1. 스키마만 받은 에이전트가 기업 데이터에서 헤매는 이유

- [A Benchmark to Understand the Role of Knowledge Graphs on Large Language Model's Accuracy for Question Answering on Enterprise SQL Databases](https://arxiv.org/abs/2311.07509) — data.world, 2023
- [BEAVER: An Enterprise Benchmark for Text-to-SQL (v3)](https://arxiv.org/abs/2409.02038) — MIT, Harvard, TU Munich, Greenshoe, Intel, AWS AI, 2026
- [Gartner Says Lack of Semantics Causes Inaccurate AI Agents and Wasted Spending](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending) — Gartner, 2026

### 2. AI-Ready Data의 네 구성요소 한눈에 보기

- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. 카탈로그와 용어집: 에이전트 탐색의 출발선

- [OpenLineage](https://openlineage.io/docs/spec/object-model/) — OpenLineage specification, Object model
- [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/) — Open Data Contract Standard v3.1, Data quality
- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [An Agentic Approach to Metadata Reasoning (v3)](https://arxiv.org/abs/2604.20144) — Google, 2026

### 4. 조인과 그레인을 코드에 고정하는 시맨틱 레이어

- [dbt join logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs, checked 2026-12-14
- [LookML](https://cloud.google.com/looker/docs/what-is-lookml) — Looker documentation, What is LookML?
- [Cube](https://cube.dev/docs/product/data-modeling/overview) — Cube documentation, Data modeling
- [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake documentation, Overview of semantic views
- [dbt MCP 도구 목록](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt documentation, Available tools in the dbt MCP server
- [dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt documentation, Dimensions
- [dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt documentation, MetricFlow commands
- [Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube documentation, REST API query format
- [SAP BusinessObjects, Universe Design Tool User Guide: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP BusinessObjects, Chasm traps
- [Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Additive, semi-additive, non-additive facts
- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions](https://arxiv.org/abs/2608.26157) — Cox Automotive, 2026
- [dbt, Validations](https://docs.getdbt.com/docs/build/validation) — dbt documentation, Validations
- [dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests) — dbt documentation, Data tests
- [dbt, Groups](https://docs.getdbt.com/docs/build/groups) — dbt documentation, Groups

### 5. 열린 세계 추론과 닫힌 세계 검증: 온톨로지와 SHACL

- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Studer et al., Data & Knowledge Engineering, 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Krötzsch et al., 2012
- [OWL 2 Web Ontology Language Profiles (Second Edition)](https://www.w3.org/TR/owl2-profiles/) — W3C, 2012
- [GraphDB Reasoning](https://graphdb.ontotext.com/documentation/11.2/reasoning.html) — Graphwise, 2026
- [RDFox Reasoning](https://docs.oxfordsemantic.tech/reasoning.html) — Oxford Semantic Technologies, 2026
- [Ontop Guide](https://ontop-vkg.org/guide/) — Free Univ. of Bozen-Bolzano, Ontopic, 2026
- [W3C SHACL](https://www.w3.org/TR/shacl/) — W3C, 2017
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013
- [A Review of the Semantic Web Field](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/) — Hitzler, CACM 2021
- [Methodology for the Design and Evaluation of Ontologies](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) — Grüninger & Fox, 1995
- [Engineering Ontologies with Patterns: The eXtreme Design Methodology](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf) — Blomqvist et al., 2016
- [CQ4OE](https://arxiv.org/abs/2609.26029) — Universidad Politécnica de Madrid, 2026
- [Ontology Generation using Large Language Models](https://arxiv.org/abs/2503.05388) — Lippolis et al., ESWC 2025
- [OOPS! Pitfall Catalogue](https://oops.linkeddata.es/catalogue.jsp) — Universidad Politécnica de Madrid

### 6. 테이블 매핑과 문서 추출로 갈리는 지식 그래프

- [R2RML: RDB to RDF Mapping Language](https://www.w3.org/TR/r2rml/) — W3C, 2012
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Calvanese et al., JAR 2007
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Xiao et al., IJCAI 2026
- [Increasing the LLM Accuracy for Question Answering: Ontologies to the Rescue!](https://arxiv.org/abs/2405.11706) — Allemang & Sequeda, 2024
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — Tsaneva et al., IP&M 2025
- [What is a Semantic Layer?](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/) — Enterprise Knowledge, checked 2026-12-14
- [Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering](https://arxiv.org/abs/2404.17723) — LinkedIn, SIGIR 2024

### 7. 두 설계 기준과 질문 하나의 전체 여정

- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — SPC, 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Han et al., KDD 2026
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — ICLR 2026
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023
- [SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models](https://arxiv.org/abs/2311.09818) — Stanford, 2023
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
