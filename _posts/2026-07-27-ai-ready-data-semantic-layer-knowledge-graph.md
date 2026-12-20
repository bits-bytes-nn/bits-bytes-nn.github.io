---
layout: post
title: "AI-Ready Data의 네 가지 축: 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프 (파트 1)"
seo_title: "AI-Ready Data의 네 가지 축: 카탈로그·시맨틱·온톨로지·지식 그래프 (파트 1)"
description: >-
  카탈로그·용어집, 시맨틱 레이어, 온톨로지, 지식 그래프 네 가지 축이 AI-Ready Data를 어떻게 이루고,
  업무 질문이 탐색부터 SQL 컴파일·온톨로지 재작성·문서 근거 결합까지 네 축을 어떻게 흐르는지 자동차 보험 예제로 풀어냅니다.
date: 2026-07-27 12:00:00
modified: 2026-12-20
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: ko
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 2026년 7월에 게시한 글을 2026년 12월에 네 가지 축 중심으로 전면 개편했습니다. AWS 서비스와 오픈 소스 구현은 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서, Graph DB 기초와 GraphRAG 알고리즘·벤치마크·AWS 구현은 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 따로 다룹니다.*

## TL;DR

- 기업 데이터에 AI 에이전트를 붙일 때 가장 자주 막히는 지점은 모델 성능보다 업무 의미의 부재입니다. 데이터베이스 스키마에는 테이블과 열 이름만 있을 뿐, 어떤 코드가 무엇을 뜻하고 어떤 테이블을 어떻게 합쳐야 하는지 적혀 있지 않습니다.
- AI-Ready Data는 서로 다른 일을 맡는 네 가지 축으로 구성됩니다. 카탈로그·용어집은 테이블과 사내 용어를 연결해 탐색 출발점을 좁히고, 시맨틱 레이어는 합의된 지표와 조인을 SQL로 컴파일하며, 온톨로지(OWL+SHACL)는 개념·관계 규칙과 무결성을 형식화하고, 지식 그래프는 개별 사실의 연결망(매핑 그래프 또는 문서 추출 그래프)을 담습니다.
- 아키텍처를 고를 때는 두 가지 기준을 봅니다. 첫째, 그 지식을 사람이나 실행 가능한 검사가 검증했는지입니다. 둘째, LLM 판단이 결과를 바꿀 수 있는 마지막 지점(확률적 경계)이 구축 시점과 질의 시점에 각각 어디에 놓이고, 그 지점에서 LLM의 선택 범위가 얼마나 넓은지입니다.
- 업무 질문은 카탈로그의 스키마 연결에서 출발해 질문 유형에 따라 갈라집니다. 집계는 시맨틱 레이어 컴파일로, 관계와 규칙 판정은 매핑 지식 그래프·OBDA·SHACL로, 문서에만 남은 단서와 말뭉치 요약은 정형 필터로 범위를 좁힌 뒤 GraphRAG 경로로 보냅니다.
- 온톨로지 표준 OWL은 기록되지 않은 사실을 "알 수 없음"으로 취급하는 열린 세계 가정을 따르므로 누락이나 중복을 오류로 잡지 못합니다. 무결성 검사는 닫힌 세계 언어 SHACL이 맡아야 하며, LLM이 만든 온톨로지나 시맨틱 모델도 기계 검사와 사람 검토를 통과해야 검증된 지식이 됩니다.

*읽는 길잡이: 네 축의 큰 그림과 설계 원칙부터 잡으려면 1~2장, 3장(카탈로그), 4장(시맨틱 레이어), 7장의 질문 흐름도와 '정확도를 지키는 다섯 장치', 8장의 설계 청사진 순서로 읽으면 됩니다. 기술 논리(DL) 기호, SHACL 코드, 가상 지식 그래프의 SQL 재작성 원리는 각 층의 내부 동작이 궁금할 때 5~7장으로 돌아와 확인하면 됩니다.*

## 1. AI-Ready Data의 네 가지 축과 스키마만 준 LLM의 한계

LLM에게 사내 데이터베이스 스키마를 통째로 주고 "지난 분기 지역별 지급 보험금 합계를 구해 줘"라고 물으면 문법적으로 멀쩡한 SQL이 나오지만, 재무팀이 결산한 숫자와는 전혀 다른 결과가 나오는 경우가 많습니다. 모델이 SQL 문법을 몰라서가 아니라 회사 안에서 합의된 업무 의미(business semantics)가 테이블 스키마에 적혀 있지 않기 때문입니다.

카탈로그·용어집, 시맨틱 레이어, 온톨로지, 지식 그래프 네 구성요소가 AI-Ready Data 논의에 함께 등장하는 이유는 스키마에 빠진 업무 의미를 층마다 다른 방식으로 채우기 위해서입니다. 먼저 가상 자동차 보험사 예제로 문제의 모습을 보고, 네 영역이 무엇을 해결하는지 정리하겠습니다.

### 스키마만 받은 에이전트가 헤매는 이유와 보험 예제

이 글 전체에서는 가상의 자동차 보험사를 예제로 사용합니다. 테이블, 데이터, 약관, 손해사정 메모와 그 위에서 실행한 질의 결과는 모두 설명을 위해 만든 합성 데이터이며 이후로는 따로 밝히지 않습니다. 이 보험사의 정형 데이터는 여덟 개 테이블에 담겨 있습니다.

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

여기에 비정형 문서 세 종류가 함께 있습니다. 보통약관(제1~5조), 손해사정 메모, 사고 보고서입니다. 보통약관 제4조는 보상하지 않는 손해(면책 사유)로 고의 사고, 무면허 운전, 경주·시험 운전, 보험기간 밖의 사고 네 가지를 듭니다. 또 일부 청구는 정비업체 코드(`shop_id`)가 테이블에서 비어 있고, "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술함."처럼 손해사정 메모에만 적혀 있습니다.

이제 여덟 테이블의 DDL(테이블 정의문)만 받은 에이전트에게 "지난 분기 지역별 지급 보험금 합계"를 물어보겠습니다. 에이전트는 곧장 네 갈림길에 섭니다.

1. **어느 금액을 더할까?** 실제 지급액(`payment.paid_amount`)과 고객이 청구한 금액(`claim.claimed_amount`) 중 어느 열이 '지급 보험금'인지 스키마만 봐서는 알 수 없습니다.
2. **어느 지역으로 묶을까?** 사고 지역(`claim.loss_region`), 고객 거주 지역(`customer.region`), 정비업체 지역(`repair_shop.region`), 대리점 지역(`agent.branch_region`) 네 후보가 모두 '지역'처럼 보입니다.
3. **분기를 어느 날짜로 자를까?** 지급일(`payment.paid_date`) 기준인지 사고일(`claim.loss_date`) 기준인지에 따라 분기 경계에 걸친 건수가 바뀝니다.
4. **어떤 상태만 셀까?** `claim.status`에 들어 있는 `'지급완료'`, `'심사중'`, `'부지급'` 가운데 무엇을 포함할지도 회사 규칙에 따라 다릅니다.

현업 질문은 단순 합계에 그치지 않습니다. 원하는 답의 형태에 따라 크게 네 유형으로 나뉘며, 유형마다 정답의 조건이 다릅니다.

| 유형 | 보험 예제 질문 | 정답이 갖춰야 할 조건 |
|---|---|---|
| **집계** | Q1. 지난 분기 지역별 지급 보험금 합계는? | 합의된 정의대로 모든 행을 빠짐없이 센 정확한 숫자 |
| **관계** | Q2. 기준 청구(`CL00044`)와 정비업체·손해사정인이 모두 같고, 접수일(`report_date`) 차이가 365일 이내(앞뒤 모두)인 다른 청구는? | 조건을 만족하는 청구의 빠짐없는 목록(집합) |
| **규칙 판정** | Q3. 이 사고는 보통약관상 보상 대상인가? | 약관 조항과 사실 근거를 함께 제시하는 판정 |
| **전체 요약** | Q4. 올해 사기 의심 청구에서 반복되는 수법은? | 수많은 메모에 흩어진 패턴을 묶어 정리한 요약 |

Q1은 계산된 숫자가 재무 결산과 일치하는지 곧바로 채점할 수 있습니다. 반면 Q4는 애초에 어떤 수법이 존재하는지부터 메모를 읽고 찾아야 하므로 미리 정해진 정답 집합이 없습니다. 찾아낸 수법 목록을 사람이 승인한 뒤에야 수법별 건수를 셀 수 있고, 그 건수도 메모마다 붙인 라벨의 정확도에 좌우됩니다. Q2와 Q3는 그 중간에 있습니다. Q2는 테이블에 기록된 연결은 빠짐없이 구할 수 있지만 메모에만 남은 연결은 문서를 읽어야 하고, Q3는 날짜 비교처럼 규칙으로 딱 떨어지는 조건과 약관 문장을 해석해야 하는 조건이 섞여 있습니다.

### AI-Ready Data의 네 가지 축 한눈에 구분하기

이제 이 글이 다루는 AI-Ready Data의 네 가지 축이 앞의 보험 예제에서 각각 어떤 일을 맡는지 한 표로 구분해 보겠습니다.

| 축 | 쉬운 비유 | 실제로 하는 일 | 보험 예제에서 맡는 역할 |
|---|---|---|---|
| **1. 카탈로그·용어집(Catalog & Glossary)** | 도서관 목록 + 사내 동의어 사전 | 테이블·열 메타데이터, 계보, 품질 계약, 소유자, 사내 동의어(SKOS)를 관리해 탐색 출발점을 좁힘 | "지급 보험금 = 보험금 지급액 = `payment.paid_amount`"를 묶어 후보 테이블과 열을 찾게 지원 |
| **2. 시맨틱 레이어(Semantic Layer)** | 합의된 지표 계산기 | 웨어하우스 테이블 위에 지표·차원·그레인·조인 경로를 선언해 두고 요청 시 결정적 SQL로 컴파일 | "지급 보험금 합계 = `SUM(payment.paid_amount)`, 기준 지역 = `claim.loss_region`"을 코드로 고정 |
| **3. 온톨로지(Ontology, OWL + SHACL)** | 업무 사전 + 논리·무결성 규칙집 | 업무 개념(클래스), 관계(속성), 논리 규칙(OWL)과 닫힌 세계 데이터 제약(SHACL)을 형식 언어로 정의 | "모든 청구는 계약에 속한다", "사고일은 보험기간 안이어야 한다" 같은 개념과 규칙 정의·검증 |
| **4. 지식 그래프(Knowledge Graph)** | 개체와 관계를 실로 이은 사실망 | 실제 개별 데이터(노드)와 연결(간선)을 그래프 형태로 저장·조회(테이블 매핑 또는 문서 추출) | `청구 CL00044` →(입고)→ `대성모터스 7호점`, `청구 CL00044` →(담당)→ `손해사정인 AJ03` 같은 사실망 |

여기서 자주 함께 언급되는 GraphRAG는 독립된 다섯 번째 데이터 축이라기보다, 네 번째 축(지식 그래프) 가운데 비정형 문서에서 LLM으로 추출한 그래프를 길잡이 삼아 근거 문단을 찾는 검색 기법입니다. 지식 그래프 자체가 테이블을 규칙으로 옮긴 매핑 지식 그래프와 문서에서 LLM이 뽑은 문서 추출 지식 그래프로 완전히 갈리므로, 이 글에서는 둘을 끝까지 분리해서 다루고 GraphRAG 알고리즘과 Graph DB 기초의 상세 내용은 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)로 연결합니다.

### 실증 근거: 스키마만 준 LLM은 실제 기업 데이터에서 얼마나 틀릴까

최근 3년간 나온 실증 연구들은 프런티어 모델이라 해도 스키마만 주어졌을 때 기업 데이터에서 정확도가 크게 떨어진다는 사실을 숫자로 보여 줍니다.

#### 1) 16.7% vs 54.2%: 매핑 파일 안에 숨어 있던 업무 의미

데이터 카탈로그 기업 data.world 연구진은 2023년 이 글과 같은 손해보험 도메인으로 실험했습니다([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). OMG(Object Management Group)의 손해보험 표준 모델에서 청구·지급·준비금·담보·계약·계약 당사자 역할 등 13개 테이블을 가져와 질문 43개(단순 조회 vs 집계·지표, 테이블 4개 이하 vs 5개 이상)를 GPT-4에게 물었습니다.

- **SQL 경로:** GPT-4에 테이블 정의문(DDL)과 질문만 주고 SQL을 생성하게 했습니다.
- **지식 그래프(SPARQL) 경로:** 같은 모델에 OWL 온톨로지(개념과 관계의 이름·연결 규칙)와 질문을 주고 그래프 질의어 SPARQL을 생성하게 한 뒤, data.world의 가상화 엔진이 이를 SQL로 바꿔 실행했습니다.

실행 정확도는 SQL 16.7%, SPARQL 54.2%였습니다. 테이블 5개 이상을 조인해야 하는 복잡한 질문에서는 SQL이 한 문제도 맞히지 못했지만(0%), SPARQL은 단순 조회 35.7%와 지표·집계 38.5%를 기록했습니다.

격차의 배경에는 가상화 엔진 뒤의 R2RML 매핑 파일이 있었습니다. R2RML(W3C, 2012)은 관계형 테이블의 행과 열을 그래프의 개념·관계로 번역하는 규칙 언어입니다. 논문 부록에서 '대리점(`Agent`)'을 정의한 매핑 규칙을 보면, 대리점은 별도 테이블이 아니라 계약 당사자 역할 테이블에서 역할 코드가 `'AG'`인 행만 걸러낸 결과입니다.

```turtle
# Sequeda et al.(2023) 부록의 R2RML 매핑 일부 (이해를 위해 주석 보강)
# 아래 규칙은 SQL 결과를 그래프의 Agent 클래스로 매핑합니다.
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

이런 SQL 매핑이 부록에 총 17개 들어 있었습니다. SPARQL 쪽 모델은 `Agent`라는 이름만 고르면 엔진이 조인과 `'AG'` 필터를 자동으로 붙여 주었습니다. 반면 DDL만 받은 SQL 쪽 모델은 코드 값 `'AG'`가 스키마에 아예 없으니 추측할 수밖에 없었고, 오류의 대부분이 없는 열 이름, 틀린 필터 값, 잘못된 조인이었습니다. 다만 DDL 쪽에 같은 매핑 정보를 텍스트로 준 절제 비교(ablation)는 논문에 없으므로, 이 결과는 업무 의미를 미리 구조화해 제공한 효과로 읽어야 타당합니다.

같은 팀은 2024년 후속 연구에서 LLM이 만든 SPARQL을 온톨로지 규칙 검사기(OBQC, Ontology-based Query Check)로 결정적으로 검사하고 틀리면 최대 세 번 고치게 했습니다([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). 세 번 안에 못 고치면 실행하지 않고 '모름'으로 답하게 하자 정확도가 72.55%('모름' 8%, 오답 19.44%)까지 올랐습니다. 다만 2024년 실험에서 검사 없이 첫 시도에 맞힌 기준선은 42.88%(2023년의 54.2%보다 11%포인트 이상 낮음)였고, 논문도 개선 폭(+29.67%포인트)을 42.88% 기준으로 계산했습니다. 같은 GPT-4 zero-shot 설정이라도 실행 시점에 따라 크게 흔들릴 수 있습니다.

#### 2) 실제 기업 웨어하우스에서는 10%대: BEAVER와 공개 벤치마크의 함정

13개 테이블에 몇 행씩만 넣은 실험은 실제 기업 환경보다 훨씬 단출합니다. MIT, Harvard, TU Munich, Intel, AWS AI 등이 만든 BEAVER v3(2026-05-13 공개)는 대학 IT 부서, 연구실 컴퓨팅 클러스터, 기숙사 운영 웨어하우스 등 실제 비공개 기업 웨어하우스 세 곳에서 질문-SQL 9,128쌍(실제 로그·보고서 254쌍 + 전문가 검증 템플릿 합성)을 모았습니다([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). 데이터베이스당 평균 테이블 수는 101.5개입니다.

- GPT-5.2 기반 에이전트의 실행 정확도는 10.8%, 전체 최고 기록인 ReFoRCE + Claude 4.5 Sonnet 조합도 11.4%에 머물렀습니다. 같은 방법이 공개 벤치마크 Spider 2.0에서는 62.9%를 기록했는데도 실제 웨어하우스에서는 약 5.5분의 1 수준으로 떨어졌습니다.
- 필요한 테이블, 조인 키, 열, 도메인 지식, 질문 분해를 정답 힌트로 모두 주어도 GPT-5.2 에이전트는 30.1%였습니다.
- ReFoRCE의 세부 점수를 보면 테이블 고르기(70.1%)나 열 고르기(61.6%)보다 조인 키 찾기(35.5%)와 도메인 지식 적용(20.4%)이 훨씬 낮았습니다. 실제 기업 DB에서는 외래 키가 명시적으로 선언되지 않고 암묵적으로 쓰이는 경우가 많기 때문입니다. (단, 스키마 전체가 프롬프트에 다 들어가지 않아 임베딩 검색으로 추린 상위 테이블만 받았다는 실험 조건을 함께 고려해야 합니다.)

공개 벤치마크 리더보드의 80~90%대 점수도 그대로 믿기 어렵습니다. UIUC 연구진은 CIDR 2026 논문에서 BIRD Mini-Dev의 52.8%, Spider 2.0-Snow 공개 정답 121문제의 66.1%에 주석 오류가 있다고 보고했습니다([Jin et al., 2026](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf)). 주석자 본인도 업무 의미를 오해해 정답 SQL을 틀리게 쓴 사례가 포함돼 있었고, BIRD Dev 100문제의 오류를 바로잡자 상위 에이전트 다섯 개의 순위가 최대 세 계단까지 뒤바뀌었습니다.

SQL을 쓰기 전 단계인 테이블 탐색도 만만치 않습니다. Google 연구진의 Metadata Reasoner(v3, 2026-10-22)는 단순 검색으로 후보 테이블을 받은 뒤 에이전트가 계보(lineage)·품질 지표·사용 패턴·용어집·온톨로지를 직접 조회하며 후보를 좁혀 나가는 방식을 제안했고([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)), 실제 데이터 레이크 기반 KramaBench에서 평균 F1 88.63%로 가장 강한 기준선(Agentic SQL)보다 10.73%포인트 높았습니다.

#### 3) 'AI-Ready Data'는 무엇을 뜻하는가

업계에서 말하는 AI-Ready Data는 막연히 "깨끗한 데이터"가 아닙니다. Gartner는 2025년 보도자료에서 AI-ready 데이터가 특정 용도를 대표하고 그 용도에 필요한 패턴·오류·이상값까지 담아야 하며 준비 상태를 메타데이터로 입증해야 한다고 정의했고([Gartner, 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)), 2026년 5월에는 전통적 스키마 모델만으로는 업무 맥락과 데이터 의미가 빠져 있어 에이전틱 AI에 부족하다고 초점을 의미로 옮겼습니다([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)). 두 보도자료의 60% 프로젝트 중단 전망이나 정확도·비용 개선 수치는 실측이 아닌 예측이므로 수치 자체보다 문제 정의에 주목하면 됩니다.

데이터의 준비 상태를 메타데이터로 남기는 개방 표준은 이미 나와 있습니다. 데이터 계약의 품질 규칙을 정의하는 ODCS(Open Data Contract Standard, [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)), 작업의 입출력 계보를 기록하는 OpenLineage([OpenLineage](https://openlineage.io/docs/spec/object-model/)), 소유 도메인이 이해·신뢰할 수 있는 형태로 데이터를 제공하라는 데이터 메시의 데이터 제품 원칙([Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html))이 대표적입니다. 이 글에서는 AI-Ready Data를 "정해 둔 업무 질문에 답하는 데 필요한 업무 의미가 기계가 읽을 수 있는 형태로 데이터 옆에 정의되고 검증된 데이터"로 규정하고 네 구성요소를 차례대로 살펴봅니다.

## 2. 아키텍처를 고르는 두 기준: 검증 여부와 확률적 경계

에이전트에 업무 의미를 넣어 주는 방법은 카탈로그, 시맨틱 레이어, 온톨로지, 지식 그래프, GraphRAG까지 다양합니다. 제품 이름이나 유행어를 외우기보다 두 가지 질문으로 모든 구성 요소를 분류하면 어떤 조합을 골라야 할지 훨씬 또렷해집니다.

1. **검증 여부:** 그 지식은 사람이나 실행 가능한 검사가 참이라고 확인했는가, 아니면 LLM이 추출한 초안을 그대로 쓰는가?
2. **확률적 경계(stochastic boundary):** LLM이 결과를 좌우하는 마지막 판단이 어디서 끝나고, 그 지점에서 LLM이 결정하는 선택 범위가 얼마나 넓은가?

### Q1으로 체감하는 두 기준의 차이

보험 예제의 Q1("지난 분기 지역별 지급 보험금 합계")을 두 가지 방식으로 풀어 보면 두 기준의 차이가 바로 드러납니다.

- **방식 1 (DDL만 주는 text-to-SQL):** LLM이 질문과 테이블 스키마를 보고 SQL 문장 전체를 처음부터 끝까지 작성합니다. 어떤 금액 열을 더할지, 어느 지역 열을 쓸지, `payment`와 `claim`을 어떻게 조인할지, 어떤 `status`를 거를지가 모두 LLM 판단에 달렸습니다. 데이터베이스는 그 SQL을 받아 실행할 뿐입니다.
- **방식 2 (시맨틱 레이어):** 데이터 팀이 미리 "지급 보험금 합계(`total_paid_amount`) = `payment.paid_amount` 합계", "사고 지역(`claim__loss_region`) = `claim.loss_region`"과 조인 규칙을 코드로 정의해 검증해 둡니다. 질문이 오면 LLM은 미리 등록된 목록에서 지표 이름과 차원 이름만 고르고, 실제 SQL은 시맨틱 레이어 엔진이 정의대로 결정적으로 생성합니다.

text-to-SQL에서는 LLM 판단이 SQL을 완성한 뒤에 끝나지만, 시맨틱 레이어에서는 SQL을 만들기 전에 끝납니다. 설령 엔진이 돌려준 지역별 합계 일곱 행을 보고 LLM이 최종 답변 문장을 매끄럽게 다듬더라도, 원본 행을 답변과 함께 반환하고 문장 속 숫자를 코드로 대조하면 LLM이 숫자를 바꿀 여지는 사라집니다.

### 첫 번째 기준: 검증된 지식 vs 검증되지 않은 추출

**검증된 지식**은 사람이 참이라고 보증했거나, 실제 데이터를 대상으로 실행하는 검사에서 참·거짓이 판정되는 지식입니다. 업무 담당자가 직접 설계했거나 LLM이 만든 초안을 사람이 검토해 승인한 모델이 전자이고, 테이블의 사고일과 계약 기간을 비교해 판정하는 보험기간 조건이 후자입니다.

반대로 **검증되지 않은 추출**은 LLM이 문서나 테이블에서 뽑아낸 결과를 사람 검토 없이 그대로 질의 대상으로 쓰는 지식입니다. 누가 초안을 만들었느냐가 아니라 검증을 통과했느냐가 기준이므로, LLM이 만든 초안이라도 사람이 검토해 승인하면 검증된 지식이 됩니다. 다만 형식 검사(예: SHACL 셰이프)는 "문법과 필수 항목이 빠지지 않았다"는 일관성만 확인할 뿐 "추출된 사실이 실제로 참이다"까지 보증하지는 않습니다. 메모에서 뽑은 "무면허 여부"에 출처 문서가 달려 형식 검사를 통과했더라도, 사람이 원문과 대조하기 전에는 검증되지 않은 추출입니다.

HKUST와 홍콩침례대학 연구진의 프리프린트 OntologyBench(2026-12)에서도 이 차이가 확인됩니다. 테이블과 업무 개념을 YAML로 적은 시맨틱 모델을 사람이 검증해 제공하자 문제 풀이 에이전트의 정확도가 원본 데이터만 줄 때보다 8.2~13.2점 올랐지만, 에이전트가 스스로 만든 미검증 모델을 썼을 때는 통계적으로 유의한 향상이 한 번도 없었습니다([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). (검증된 모델의 초안은 질문까지 보고 만들었으므로 정보량 차이도 일부 함께 반영돼 있습니다.)

### 두 번째 기준: 확률적 경계(구축 시점과 질의 시점)

LLM은 같은 질문을 넣어도 표현이나 판단이 달라질 수 있는 확률적 모델입니다. **확률적 경계**는 LLM 판단이 최종 결과(숫자, 목록, 판정, 근거)를 바꿀 수 있는 마지막 지점입니다. 이 경계를 지나고 나면 같은 입력에 항상 같은 결과를 내는 결정적 코드나, 이력이 남는 사람의 승인만 결과를 다룹니다. (사람 승인은 자동 재실행으로 재현할 수 없으므로 승인된 결과물 버전을 그대로 보관해야 합니다.)

실무에서는 이 경계를 두 시점으로 나누어 봅니다.

- **구축 시점 경계:** 지식을 미리 만들어 저장하는 과정에서 LLM이 마지막으로 개입하는 지점입니다. 원본이 바뀌어 다시 구축했을 때 같은 결과가 나오는지 결정합니다.
- **질의 시점 경계:** 사용자가 질문했을 때 LLM이 답의 숫자·목록·판정·근거를 마지막으로 바꿀 수 있는 지점입니다. 같은 질문을 다시 던졌을 때 재현되는지, 답이 틀렸을 때 어느 단계부터 디버깅할지가 이 경계 위치에 따라 달라집니다.

경계의 위치가 같더라도, 그 지점에서 LLM이 결정하는 선택 범위(자유도)가 얼마나 넓은지도 함께 봐야 합니다. 온톨로지 매핑 위에서 LLM이 SPARQL을 작성하고 엔진이 SQL로 바꾸는 방식(OBDA)과 시맨틱 레이어는 둘 다 경계가 SQL 생성 앞에 있습니다. 하지만 OBDA에서 LLM은 조인과 필터를 포함한 자유 질의를 직접 작성하는 반면, 시맨틱 레이어에서 LLM은 관리되는 목록에서 이름 몇 개만 고릅니다. 경계 위치가 같다면 선택 범위가 좁을수록 오류가 적고 원인 추적도 쉽습니다. (뒤에서 보는 벤치마크는 시스템 전체 비교라서 선택 범위의 효과만 단독으로 분리해 측정한 결과는 아닙니다.)

구축 단계에도 같은 기준이 적용됩니다. 테이블의 외래 키를 읽어 코드로 매핑을 생성하면(W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/), 2012) 구축 시점 경계가 없어 매번 똑같은 그래프가 나오지만 `'AG'` 같은 역할 코드의 업무 의미는 담지 못합니다. LLM이 초안을 만들고 사람이 검토해 확정하면 경계가 검토 앞에 놓이고, LLM이 손해사정 메모에서 트리플(주어·관계·목적어 사실 하나)을 뽑아 그대로 그래프에 넣으면 경계가 구축의 맨 끝에 남습니다. 그래프에 필요한 사실이 빠짐없이 들어 있는지(완전성)는 두 기준과 별개로 원본과 대조해 확인해야 합니다.

두 기준(검증 여부 × 구축 시 LLM 개입)은 서로 독립이므로 네 칸으로 나뉩니다.

| 구축에 LLM 판단 | 검증됨 | 검증되지 않음 |
|---|---|---|
| **없음** | 외래 키에서 코드로 만들고 사람이 검토한 R2RML 매핑 | 정규식 규칙으로 뽑아 검토 없이 넣은 손해사정 메모 머리말(계약·사고일·담당) |
| **있음** | LLM이 초안을 쓰고 데이터 담당자(steward)가 승인한 카탈로그 열 설명(경계가 검토 앞) | LLM이 문서에서 추출해 그대로 적재한 트리플(경계가 구축 끝) |

정규식으로 뽑은 메모 머리말은 다시 돌려도 같은 값이 나오지만 아무도 참이라고 보증하지 않았고, 승인된 열 설명은 믿을 수 있지만 다시 생성하면 문장이 달라집니다. 요약하면 결과를 믿을 수 있는지는 검증 여부가, 재현 가능성과 디버깅 지점은 확률적 경계의 위치와 선택 범위가 결정합니다.

학계에서도 비슷한 용어가 정착하고 있습니다. Srinivasan(2026)은 LLM 출력이 시스템 행동으로 넘어가는 지점을 'stochastic-deterministic boundary(SDB)'라 부르며 제안자·검증자·확정 단계·거부 신호의 계약으로 정의했고([Srinivasan, 2026](https://arxiv.org/abs/2605.20173)), SPC(Bounded Semantic Planning and Deterministic Compilation 논문에서 제안한 플래너·컴파일러 설계, 2026-08) 역시 'stochastic boundary'라는 표현을 씁니다([Ai, 2026](https://arxiv.org/abs/2608.16663)). 이 글은 질의 시점에 초점을 맞춘 두 논문의 개념을 구축 시점까지 확장해 적용합니다.

### 네 축의 배치 지도와 두 경로(A·B)

네 가지 축을 검증 여부(세로)와 데이터 형태(가로: 정형 vs 비정형) 위에 배치하면 아래 지도가 됩니다. **경로 A**는 검증된 모델 위에서 엔진이 답을 계산하는 정형 데이터 질의(A-1은 OBDA), **경로 B**는 문서에서 추출한 그래프에서 근거를 찾아 LLM이 답을 쓰는 그래프 검색입니다.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 구성 요소마다 지식을 검증했는지, 데이터가 정형인지 비정형인지, 두 확률적 경계가 어디 있는지를 한 장에 정리한 지도. 그림의 A와 B는 두 경로(정형 데이터 질의, 그래프 검색)이고, A-1은 경로 A 가운데 매핑 위에서 LLM이 SPARQL을 작성하는 방식(OBDA)입니다. Q2의 메모에만 있는 연결은 구축할 때 메모마다 추출하는데, 메모에 코드가 있으면 규칙으로, 이름만 있으면 LLM으로 잇고 A-1로 조회합니다. Q4의 질의 시점 경계는 메모에 라벨을 붙인 뒤에 있습니다">
  <img src="/assets/images/ai-ready-map.png" alt="검증 여부를 세로로, 정형과 비정형을 가로로 나눈 지도. 정형·검증 영역에 시맨틱 레이어와 테이블에서 매핑한 지식 그래프가, 비정형·미검증 영역에 문서에서 추출한 지식 그래프가 있고, 온톨로지는 위쪽 두 영역에, 카탈로그·용어집은 두 행 사이에 걸쳐 있다. 구성 요소마다 두 경계의 위치와 맡는 질문(Q1~Q4)이 적혀 있고, 범례는 질의 시점 경계를 LLM의 판단이 답의 숫자·목록·판정·근거를 바꿀 수 있는 마지막 지점으로 풀이한다." />
</a>

이 지도에서 세 가지를 읽어 둘 수 있습니다.

1. **지식 그래프가 대각선 양쪽에 갈려 있습니다.** 왼쪽 위(정형·검증)에는 테이블 매핑 지식 그래프가 시맨틱 레이어와 나란히 있고, 오른쪽 아래(비정형·미검증)에는 문서 추출 지식 그래프(GraphRAG)가 놓입니다.
2. **카탈로그·용어집은 검증 경계에 걸치고, 온톨로지는 위쪽에서 정형·비정형을 가로지릅니다.** 카탈로그는 자동 수집된 스키마에 LLM 초안과 담당자 승인 설명이 섞이는 출발층이고, 온톨로지는 테이블과 문서가 공유하는 개념·규칙층입니다.
3. **실무 질문 대부분은 경로 A와 B를 섞습니다.** Q2의 메모 연결을 경로 A 질의에 합칠 때는 출처를 붙여 "검증되지 않은 추출"로 따로 표시하고, Q4는 경로 A로 사기 의심 청구만 먼저 거른 뒤 그 메모 집합에만 경로 B를 적용합니다.

### 온톨로지(열린 세계) vs 시맨틱 레이어(닫힌 세계)

"온톨로지에도 업무 개념과 관계가 있고 시맨틱 레이어에도 있는데 무엇이 다른가?"라는 질문은 **열린 세계의 개념 모델 vs 닫힌 세계의 계산 모델**로 구분하면 깔끔합니다.

- **열린 세계 가정(Open-World Assumption):** 데이터에 적혀 있지 않은 사실을 "거짓(없다)"이 아니라 "아직 모른다"로 봅니다. 온톨로지 표준 언어 OWL이 이 가정을 따릅니다([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)). "모든 청구(`ins:Claim`)는 계약(`ins:Policy`)을 정확히 하나 가진다"고 적어 두어도 계약 번호가 비어 있는 청구가 들어왔을 때 OWL 추론기는 오류를 내지 않고 "어딘가 존재하는데 아직 안 적혔을 뿐"이라고 해석합니다.
- **닫힌 세계 가정(Closed-World Assumption):** 지금 데이터베이스에 적혀 있지 않은 사실은 "없다(거짓)"로 봅니다. SQL, 시맨틱 레이어, 그리고 뒤에서 볼 SHACL이 이 가정을 따릅니다. 시맨틱 레이어에서 "지급 보험금 합계 = `payment.paid_amount`의 합"이라 정의하면 엔진은 지금 `payment` 테이블에 들어 있는 행만 정확히 더합니다.

최근에는 두 세계를 한 규격 안에서 연결하려는 시도도 나왔습니다. Apache Ossie(인큐베이팅)는 지표 정의(시맨틱 레이어)와 개념 정의(온톨로지)를 하나의 개방 YAML 규격 안에 나란히 두며([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)), 앞서 언급한 OntologyBench도 이 규격을 따릅니다.

## 3. 첫 번째 축, 카탈로그와 용어집: 발견과 스키마 연결의 출발선

에이전트가 질문을 받았을 때 가장 먼저 부딪히는 관문은 SQL 작성이 아니라 "수백 개 테이블 가운데 어느 테이블과 열을 읽어야 하는가?"입니다. 이 첫 구간을 담당하는 축이 데이터 카탈로그와 비즈니스 용어집입니다.

### 기술 메타데이터와 비즈니스 컨텍스트의 차이

전통적인 데이터 카탈로그는 테이블 이름, 열 타입, 파티션 키, 저장 위치 같은 **기술 메타데이터(technical metadata)**를 자동 수집하는 데 집중했습니다. 하지만 앞의 보험 예제에서 보았듯, `payment.paid_amount`와 `claim.claimed_amount`가 둘 다 `DECIMAL` 금액 열이라는 기술 정보만으로는 에이전트가 어느 열을 골라야 할지 알지 못합니다.

AI 에이전트가 실제로 필요로 하는 것은 그 위에 더해지는 **비즈니스 컨텍스트(business context)** 네 가지입니다.

- **설명과 동의어:** 열과 테이블의 업무 정의, 부서별 별칭("지급 보험금" = "보험금 지급액" = `paid_amount`), 코드 값의 뜻(`party_role_code = 'AG'`는 대리점).
- **계보(Lineage):** 이 테이블이 어떤 원천과 변환 작업을 거쳐 만들어졌는지 기록합니다([OpenLineage](https://openlineage.io/docs/spec/object-model/)). 이름이 비슷한 `claim_raw`와 `claim_mart` 중 무엇이 결산 기준 테이블인지 가르는 근거가 됩니다.
- **데이터 계약과 품질 규칙:** NULL 허용 여부, 유일성, 신선도 SLA(예: 매일 오전 6시 적재 완료)를 기계가 읽는 계약으로 명시합니다([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)).
- **소유자와 접근 범위:** 이 테이블의 정의 변경을 승인할 담당 부서(data steward)와 조회 가능한 권한 범위입니다.

### 업무 어휘 형식화의 세 단계: 택소노미, SKOS, 온톨로지

카탈로그의 비즈니스 용어집을 기계가 읽게 만드는 방식은 엄격한 정도에 따라 세 단계로 나뉩니다. 모든 조직이 처음부터 무거운 온톨로지를 세울 필요는 없습니다.

1. **택소노미(Taxonomy):** "담보 > 배상책임 > 대물배상"처럼 상하 분류 계층만 정리한 나무 구조입니다. 검색 필터나 데이터 분류에는 충분하지만 논리 추론 규칙은 없습니다.
2. **SKOS(Simple Knowledge Organization System, W3C 권고안 2009):** 사내 용어집과 동의어 사전을 RDF(Resource Description Framework, 사실을 주어·술어·목적어 세 덩어리로 적는 W3C 표준 모델) 형식으로 교환하는 어휘입니다. 개념 하나마다 대표 이름(`skos:prefLabel`), 동의어(`skos:altLabel`), 상위 개념(`skos:broader`), 연관 개념(`skos:related`)을 붙입니다. 아래처럼 사내 용어를 `payment.paid_amount` 열 개념에 묶어 두면 에이전트가 자연어 표현을 올바른 열로 연결합니다. 다만 SKOS 명세 자체도 형식 지식 표현 언어가 아니라고 밝히며([W3C, 2009](https://www.w3.org/TR/skos-reference/)), `skos:broader`를 적었다고 자동 논리 추론이 일어나지는 않습니다.

```turtle
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix glos: <https://example.com/insurance/glossary/> .

glos:PaidClaimAmount a skos:Concept ;
    skos:prefLabel "지급 보험금"@ko , "Paid Claim Amount"@en ;
    skos:altLabel  "보험금 지급액"@ko , "실지급액"@ko ;
    skos:scopeNote "payment.paid_amount 합계로 집계하며 claim.claimed_amount와 구분합니다."@ko .
```

3. **온톨로지(Ontology):** 개념(클래스), 관계(속성), 논리 규칙(공리)을 엄밀하게 적어 추론기가 숨은 사실(함의)을 자동으로 도출하게 만든 모델입니다(뒤의 온톨로지 장에서 상세히 다룹니다).

### 카탈로그 품질이 스키마 연결 정확도를 좌우하는 근거

카탈로그와 용어집을 "있으면 좋은 문서화" 정도로 넘기기 쉽지만, 실증 연구들은 첫 단계인 스키마 연결(schema linking, 질문 단어를 올바른 테이블·열·코드 값에 잇는 작업)이 전체 정확도를 크게 좌우한다는 점을 보여 줍니다.

- **식별자 이름 개선(SNAILS, SIGMOD 2025):** 비전문가가 뜻을 알기 어려운 약어·불투명 열 이름을 LLM으로 자연스러운 식별자로 바꾼 뷰로 제공하자, 9개 실제 DB(약 500문항)에서 LLM의 스키마 연결과 SQL 실행 정확도가 함께 올랐습니다([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)).
- **열 설명 보강(Wretblad et al., 2024):** BIRD 벤치마크에서 Qwen2 72B가 만든 열 설명을 스키마에 붙이자 GPT-4o의 정확도가 0.3013에서 0.3678로 올랐습니다([Wretblad et al., 2024](https://arxiv.org/abs/2408.04691)). 다만 스키마 이름만으로 뜻을 유추할 수 없는 모호한 열은 LLM 설명도 부정확하므로 도메인 담당자가 직접 써야 합니다.
- **스키마 연결 실패 비중(BEAVER v3, 2026):** 실제 기업 웨어하우스 실패 사례 275건을 분류한 결과 35.2%가 스키마 연결 오류였습니다. 테이블·조인 키·열 정답 힌트를 제공하자 ReFoRCE 모델 평균 정확도가 9.5%에서 18.9%로 두 배가 됐습니다([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)).
- **메타데이터 추론(Metadata Reasoner, 2026):** 앞서 본 KramaBench 결과처럼, 단순 벡터 검색 대신 계보·품질 지표·사용 패턴·용어집을 에이전트가 직접 조회해 후보를 좁히는 편이 테이블 탐색 정확도를 크게 끌어올립니다([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)).

### 카탈로그만으로 해결되지 않는 세 가지

카탈로그와 용어집은 탐색의 첫 관문을 열어 주지만, 거기서 멈추면 세 가지 문제가 남습니다. 첫째, 카탈로그는 "이 열이 무엇을 뜻하는지" 설명할 뿐 `policy`와 `payment`를 합칠 때 발생하는 팬 트랩(일대다 조인으로 한 행이 여러 번 복제돼 합계가 부풀어 오르는 오류)이나 집계 식을 강제하지 못합니다. 둘째, 카탈로그의 용어 설명은 자연어 힌트라서 SQL을 직접 쓰는 LLM이 조건을 빠뜨리거나 다르게 해석할 여지가 남습니다. 셋째, 문서 본문 안에만 숨어 있는 개체 간 관계는 테이블 카탈로그가 알지 못합니다. 이 세 빈칸을 메우기 위해 시맨틱 레이어, 온톨로지, 지식 그래프가 차례대로 필요합니다.

## 4. 두 번째 축, 시맨틱 레이어: Q1을 지표 컴파일로 고정하기

카탈로그가 "어느 테이블과 열을 볼지" 안내한다면, 시맨틱 레이어는 웨어하우스 테이블 위에 지표(metric, 집계 식), 차원(dimension, 묶고 거르는 기준), 엔티티(entity, 조인 키가 되는 대상)와 조인 경로를 코드로 선언해 두는 축입니다. 질문이 들어오면 LLM은 관리 목록에서 이름만 고르고, 엔진이 DB 방언에 맞는 SQL을 결정적으로 컴파일합니다.

2026년 12월 기준 주요 시맨틱 레이어 도구들은 선언 방식에 따라 세 부류로 나뉩니다.

| 방식 | 조인과 지표를 선언하는 곳 | LLM이 고르는 것 | 대표 한계 |
|---|---|---|---|
| **지표 중심:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | 시맨틱 모델의 엔티티와 지표(엔진이 요청마다 조인 탐색) | 지표·차원·필터 이름 | 조인 최대 2홉(3테이블) |
| **모델 중심:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | 모델·큐브 파일에 미리 적은 조인(explore·뷰로 노출) | explore·뷰 안의 필드 | 미리 정한 뷰 밖 조합 불가 |
| **웨어하우스 내장:** [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | 논리 테이블·관계·차원·지표를 담은 스키마 객체 | SELECT 문의 지표·차원 | 해당 웨어하우스 종속 |

에이전트는 이 목록을 API나 MCP(Model Context Protocol) 도구로 읽습니다. 예를 들어 dbt MCP 서버는 `list_metrics`, `get_dimensions`로 목록을 보여 주고, `query_metrics`로 실행하며, `get_metrics_compiled_sql`로 컴파일된 SQL만 꺼내 재실행·감사할 수 있게 합니다([dbt MCP 도구 목록](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)).

### Q1 풀이: dbt MetricFlow YAML이 SQL로 바뀌는 과정

보험 예제의 Q1("지난 분기 지역별 지급 보험금 합계")을 dbt MetricFlow(v1.12 문법 기준, 실행 미검증)로 정의하면 아래와 같습니다. `payment`와 `claim`의 기본·외래 키(`claim_id`), 기준 시간(`paid_date`), 지표(`total_paid_amount`), 사고 지역 차원(`loss_region`, [dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions))이 코드에 고정됩니다.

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

이제 Q1이 들어오면 LLM은 `total_paid_amount`, `claim__loss_region`, 분기 단위 `metric_time` 세 이름만 고릅니다. (예제에서 `payment` 테이블은 실제 지급이 완료된 건만 담으므로 별도 `claim.status` 필터 없이도 지급 완료 청구만 집계됩니다. 단, MetricFlow는 기간을 ISO 8601 타임스탬프나 {% raw %}`{{ TimeDimension('metric_time', 'quarter') }} >= '2026-07-01'`{% endraw %} 식으로 받으므로 "지난 분기"를 2026년 12월 14일 기준 2026년 3분기로 바꾸는 일은 LLM에 남습니다([MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format)처럼 `last quarter` 상대 기간을 엔진이 직접 해석하는 도구를 쓰면 이 판단도 이름 고르기로 줄어듭니다.) 컴파일러가 생성하는 SQL은 아래와 같습니다.

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

이 모델에는 지역 차원이 `claim__loss_region` 하나뿐이라 LLM이 고객 지역이나 정비업체 지역으로 헷갈릴 여지가 사라집니다. 만약 고객 지역을 쓰고 싶다면 `payment → claim → policy → customer`(3홉)가 필요해 MetricFlow의 2홉 제한에 걸리므로 `claim` 모델에 고객 지역을 미리 붙여 두어야 합니다([dbt join logic](https://docs.getdbt.com/docs/build/join-logic)). 또 모델에 정의하지 않은 질문에는 추측하지 않고 거절합니다([SPC, 2026](https://arxiv.org/abs/2608.16663)).

### 집계 버그의 근원: 그레인, 팬 트랩, 캐즘 트랩, 가산성

시맨틱 레이어가 꼭 필요한 이유는 **그레인(grain, 테이블 한 행이 뜻하는 단위)**이 다른 테이블을 함께 집계할 때 생기는 중복 합산 때문입니다. `policy`는 계약당 1행이지만, `payment`는 지급당 1행입니다.

예제 데이터의 계약 `P00003`은 연 보험료(`annual_premium`)가 120만 원이고, 이 계약 아래 청구 두 건(`CL00710`, `CL00846`)에 지급이 한 번씩 있어 총 지급액은 10,023,366원입니다. LLM이 `policy`, `claim`, `payment`를 단순 `JOIN`해 보험료 합계와 지급액 합계를 한꺼번에 구하면 지급 행이 두 개라서 계약 `P00003` 행이 두 번 복제되고, 보험료가 120만 원이 아니라 240만 원으로 두 배 부풀어 오릅니다. 이것이 **팬 트랩(fan trap)**입니다.

```sql
-- 잘못된 단순 조인: 지급이 2행이라 보험료 1,200,000이 두 번 더해져 2,400,000으로 부풀어 오름
SELECT p.policy_id,
       SUM(p.annual_premium) AS premium,
       SUM(y.paid_amount)    AS paid
FROM policy p
JOIN claim   c ON c.policy_id = p.policy_id
JOIN payment y ON y.claim_id  = c.claim_id
WHERE p.policy_id = 'P00003'
GROUP BY p.policy_id;

-- 그레인 안전 질의(스파인 + 위성 공통 테이블 식 CTE): 보험료 1,200,000 / 지급액 10,023,366 정확히 산출
WITH spine AS (          -- 기준 테이블(스파인): 출력 단위인 계약당 정확히 1행 유지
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

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 팬 트랩과 고치는 법. 단순 조인에서는 계약 P00003 한 행이 지급 두 행과 이어져 보험료 1,200,000이 두 번 더해지고, 스파인과 위성 CTE로 그레인을 맞추면 보험료는 1,200,000, 지급액은 10,023,366으로 맞게 나옵니다">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="두 단 비교도. 왼쪽 단순 조인에서는 계약 P00003 한 행이 청구 두 건을 거쳐 지급 두 행과 조인돼 두 행으로 복제되고 보험료 합계가 2,400,000으로 표시된다. 오른쪽 그레인 안전 질의에서는 계약당 한 행인 스파인에 계약별로 먼저 합친 지급액 10,023,366을 붙여 행이 하나로 유지된다." />
</a>

비슷한 함정이 **캐즘 트랩(chasm trap)**입니다([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). 계약 하나에 청구가 2건, 담보(`coverage`)가 3건 붙어 있을 때 `claim ⋈ policy ⋈ coverage`처럼 `policy`를 거쳐 양쪽 일대다 테이블을 함께 조인하면 `2 × 3 = 6행`이 만들어져 청구 금액은 3배, 담보 한도는 2배로 부풀려집니다. 시맨틱 레이어는 지표마다 위성 CTE로 먼저 집계한 뒤 스파인에 붙여 두 함정을 구조적으로 차단합니다.

지표의 **가산성(additivity)**도 모델에 적어 두어야 합니다([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)). 지급액은 어느 차원으로든 더할 수 있는 가산(additive) 지표지만, 월말 준비금 잔액은 시간축으로 더하면 안 되는 준가산(semi-additive), 손해율(지급액 ÷ 보험료)은 합계를 다시 더하면 틀리는 비가산(non-additive) 지표입니다. 분류 집계 역시 항목끼리 겹치면(예: 한 청구에 사기 수법 2개 중복 부여) 부분합이 전체를 초과합니다([Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175)).

### 실증 연구, 이름 선택 위험, 그리고 모델 검증 4단계

- **SPC(2026-08 프리프린트):** LLM 플래너가 테이블·열·조인·SQL 조각을 아예 언급하지 못하게 막고, 미리 선언된 개념·지표·경로 핸들만 고르면 컴파일러가 팬아웃을 검사해 위성 CTE를 생성(불가능하면 거절)하게 설계했습니다([SPC, 2026](https://arxiv.org/abs/2608.16663)). ACME 보험 벤치마크 38문항(문항당 3회, `gpt-5.6-luna`)에서 3회 모두 맞힌 문항이 SPC 37개(97.4%) vs DDL 기준선 21개(55.3%)였고, 실행됐지만 틀린 답은 SPC 0회 vs 기준선 29회였습니다. (저자도 밝히듯 기준선은 의미 산출물을 받지 못했고, 컴파일러를 벤치마크에 맞춰 제작했으며 현재 공개 스냅숏만으로 완전 재현은 어렵습니다.)
- **OntologyBench(2026-12 프리프린트):** Apache Ossie YAML 시맨틱 모델(키·그레인·조인·지표)을 코딩 에이전트 5종(Codex·Claude Code 기반, 311문항)에 제공했습니다([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). 사람이 검토·수정한(검토한 고위험 항목 2,105건 중 34.3%인 722건 수정·삭제, 전체 초안 기준 기록 오류 2.6%·337건) 정답 모델은 정확도를 8.2~13.2점 올렸지만, 에이전트가 직접 만든 모델은 유의한 향상이 없었습니다. 특히 조인 정밀도가 0.80 미만인 모델은 에이전트가 틀린 조인을 맹신해 원본만 볼 때보다 점수가 떨어지는 음의 전이를 일으켰습니다.
- **여전히 LLM에 남는 이름 선택 문제:** 조인과 집계는 엔진이 막아 주더라도, 사고 지역과 고객 지역처럼 비슷한 차원 둘 중 무엇을 고를지는 LLM의 몫입니다. Cube 연구(2026)는 "region"이나 "last quarter"의 해석 규칙을 담은 4KB 문서만 덧붙여도 3개 모델 정확도가 17~23%p 올랐다고 보고했습니다([Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149)). 반면 Cox Automotive의 GROUND(2026) 적대적 문항 40개에서는 정의되지 않은 지표를 거절하거나 모호할 때 되묻는 비율이 Claude Opus 4.8조차 0.86에 그쳤고 없는 전년 대비 증감 지표를 3회 연속 지어냈습니다([Pillai, 2026](https://arxiv.org/abs/2608.26157)). 따라서 질문마다 기대하는 지표·차원·기간·행동(실행/되묻기/거절)을 적은 이름 선택 시험 세트를 따로 돌려야 합니다.

틀린 정의가 들어간 시맨틱 모델은 매번 똑같이 틀린 숫자를 양산합니다. dbt를 예로 들면 네 가지 검증이 필수입니다.

1. **구성 검증:** `dbt sl validate`(`mf validate-configs`)로 기본 엔티티 유일성·지표명 중복·웨어하우스 SQL 실행 여부를 CI에서 확인합니다([dbt Validations](https://docs.getdbt.com/docs/build/validation)).
2. **데이터 테스트:** `unique`, `not_null`, `accepted_values`, `relationships`로 조인 키와 그레인 가정을 지킵니다(`claim.claim_id`의 `unique`가 깨지면 팬 트랩이 생깁니다, [dbt Data tests](https://docs.getdbt.com/docs/build/data-tests)).
3. **재무 수치 대사(Reconciliation):** 분기별 `total_paid_amount`를 재무 결산액과 대조하는 단일 테스트를 둡니다. 도구를 옮길 때도 대사가 필수입니다. Snowflake의 Apache OSI(Open Semantic Interchange, 인큐베이션 과정에서 현재의 Apache Ossie로 개칭) 가이드(미리 보기, OSI 0.1.1)에서는 물리 테이블에 바로 묶은 TPC-H 모델을 dbt로 왕복시키자 관계 네 개가 사라졌지만, 키 이름을 맞춘 인터페이스 뷰 위에 묶자 모두 살아남았습니다([Snowflake OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi)).
4. **소유자 지정:** dbt `group`에 소유자(이름·이메일)를 지정해 지표 정의 변경 PR의 승인 주체를 분명히 합니다([dbt Groups](https://docs.getdbt.com/docs/build/groups)).

## 5. 세 번째 축, 온톨로지와 SHACL: 개념 설계, 추론, 실무 검증

시맨틱 레이어가 테이블 위의 지표 계산에 집중한다면, 온톨로지는 정형 테이블과 비정형 문서 전체를 관통하는 공통 개념(클래스), 관계(속성), 논리 규칙(공리)을 정의하는 축입니다. 학계에서는 Tom Gruber(1993)의 "개념화의 명시적 명세" 정의([Gruber, 1993](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf))에 '형식적(formal)'과 '공유된(shared)' 조건을 더한 Studer 등(1998)의 정의를 널리 씁니다([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

### 30초로 익히는 RDF와 Turtle 문법

온톨로지 코드를 읽기 전에 세 가지 표기만 익혀 두면 편합니다.

- **RDF:** 모든 사실을 "주어 · 술어(관계) · 목적어" 세 덩어리(트리플, triple)로 적는 W3C 표준 모델입니다. 예: `(청구 CL00044) → (속한 계약) → (계약 P00757)`.
- **IRI:** 겹칠 수 있는 문자열 대신 웹 주소 모양의 전역 고유 식별자(예: `https://example.com/insurance#Claim`)를 쓰고, `@prefix ins: <...>`처럼 짧은 접두어를 선언해 `ins:Claim`으로 줄여 적습니다.
- **Turtle 문법 기호:** `a`는 "타입이 ~이다"(`rdf:type`), 마침표(`.`)는 문장 끝, 세미콜론(`;`)은 "방금 쓴 주어를 그대로 이어서 다음 속성을 적는다", 대괄호(`[ ... ]`)는 이름을 따로 붙이지 않은 익명 묶음을 뜻합니다.

### 보험 예제의 T-Box, R-Box, A-Box

OWL 2 DL(Description Logic, 기술 논리)에서는 온톨로지 내용을 세 상자(Box)로 나눕니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). **T-Box(Terminological Box)**는 클래스·속성·제약(스키마에 가까움), **R-Box(Role Box)**는 속성끼리의 연결 규칙, **A-Box(Assertional Box)**는 개별 개체의 실제 사실(테이블 행에 가까움)입니다.

먼저 보험 예제의 T-Box입니다. 맨 아래 대괄호 블록이 "모든 청구(`ins:Claim`)는 계약(`ins:Policy`)을 정확히 1개 가진다"는 규칙입니다.

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

# 1) 클래스 선언 (계약과 고객은 서로 겹칠 수 없는 서로소 관계)
ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:RepairShop a owl:Class .
ins:Adjuster   a owl:Class .

# 2) 객체 속성(개체-개체 연결)과 데이터 속성(개체-값 연결)
ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .
ins:repairedAt a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:RepairShop .
ins:handledBy  a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Adjuster .
ins:lossDate   a owl:DatatypeProperty ; rdfs:domain ins:Claim  ; rdfs:range xsd:date .
ins:reportDate a owl:DatatypeProperty ; rdfs:domain ins:Claim  ; rdfs:range xsd:date .
ins:startDate  a owl:DatatypeProperty ; rdfs:domain ins:Policy ; rdfs:range xsd:date .
ins:endDate    a owl:DatatypeProperty ; rdfs:domain ins:Policy ; rdfs:range xsd:date .
ins:licenseFinding a owl:ObjectProperty ; rdfs:domain ins:Claim .  # 뒤의 Q3 무면허 단서 SHACL 검사에서 사용
ins:driverLicensed a owl:DatatypeProperty ; rdfs:range xsd:boolean .  # 뒤의 Q3 무면허 단서 SHACL 검사에서 사용

# 3) 카디널리티 제약: 모든 청구는 계약을 정확히 1개 가진다
ins:Claim rdfs:subClassOf [
    a owl:Restriction ;
    owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ;
    owl:onClass ins:Policy
] .
```

R-Box에는 두 규칙을 넣습니다. `ins:claimant`(청구인)는 "청구가 속한 계약(`claimOf`)의 계약자(`heldBy`)"를 따라 자동 도출되는 속성 체인이고, 정비업체 입고(`repairedAt`)와 손해사정인 배정(`handledBy`)은 모두 "청구에 관여함(`involves`)"의 하위 속성입니다.

```turtle
# 접두어 ins:, owl:, rdfs:는 위 T-Box 블록의 선언을 그대로 씁니다.
ins:claimant a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

ins:involves   a owl:ObjectProperty .
ins:repairedAt rdfs:subPropertyOf ins:involves .
ins:handledBy  rdfs:subPropertyOf ins:involves .
```

A-Box에는 정상 청구 `CL00044`와 함께 실무에서 흔히 생기는 오류 두 건(`CL09001` 계약 링크 누락, `CL09002` 계약 두 개 연결·`P00557` 타입 미선언)을 넣습니다. (Turtle 약칭의 로컬 이름에는 `/`를 이스케이프 없이 넣을 수 없어 테이블마다 접두어를 따로 둡니다.)

```turtle
# 접두어 ins:와 xsd:는 위 T-Box 블록의 선언을 그대로 씁니다.
@prefix customer: <https://example.com/insurance/customer/> .
@prefix policy:   <https://example.com/insurance/policy/> .
@prefix claim:    <https://example.com/insurance/claim/> .

customer:C0034 a ins:Customer .
policy:P00757 a ins:AutoPolicy ;
    ins:heldBy customer:C0034 ;
    ins:startDate "2025-01-13"^^xsd:date ;
    ins:endDate   "2026-01-13"^^xsd:date .

# 정상 청구: 계약 P00757 하나에 연결
claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-01-11"^^xsd:date ; ins:reportDate "2026-01-14"^^xsd:date .
# 오류 사례 1: 계약 링크 누락
claim:CL09001 a ins:Claim ; ins:lossDate "2026-05-10"^^xsd:date .
# 오류 사례 2: 계약이 두 개 연결됨 (P00557은 타입 선언도 없음)
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .
```

참고로 T-Box와 A-Box의 구분은 논리적 경계라기보다 공학적 관례이며([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)), 실제로는 세 상자가 한 그래프 위에서 함께 작동합니다.

### OWL의 열린 세계·비고유 이름 가정과 DL 프로파일

위 데이터에 OWL 추론기를 돌리면 관계형 DB 엔지니어가 예상하기 어려운 결과가 나옵니다. "청구마다 계약은 정확히 하나"라고 선언했는데도 계약이 없는 `CL09001`과 계약이 둘인 `CL09002` 모두 오류로 보고되지 않습니다. OWL은 열린 세계 가정에 더해 고유 이름 가정(Unique Name Assumption, UNA)도 두지 않아, 이름이 다른 두 식별자(`P00757`과 `P00557`)도 같은 개체의 별칭일 수 있다고 보기 때문입니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **`CL09001`(계약 링크 없음):** 추론기는 오류가 아니라 "지금 파일에 안 적혔을 뿐 어딘가 계약이 하나 존재한다"고 해석합니다.
- **`CL09002`(계약 링크 두 개):** "계약이 많아야 하나인데 둘이 붙었으니 `P00757 owl:sameAs P00557`이다"라고 도출하고, 타입이 없던 `P00557`에도 `ins:Policy`와 `ins:AutoPolicy`를 자동으로 부여합니다.

W3C OWL 2 입문서도 "특정 정보가 구문상 반드시 존재하도록 강제할 방법은 없다"고 경고합니다([W3C, 2012](https://www.w3.org/TR/owl2-primer/)). OWL이 오류(비일관성)로 잡는 것은 논리적 모순입니다. 검사용 청구 `CL09005`가 계약 대신 고객 `C0034`를 가리키면 `claimOf`의 치역 규칙으로 `C0034`가 `ins:Policy`로 추론돼 `owl:disjointWith ins:Customer`와 충돌하면서 모순을 보고합니다. `CL09002` 역시 `P00757 owl:differentFrom P00557`을 명시해야 모순으로 잡힙니다.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 보험 예제의 T-Box, R-Box, A-Box. 빨간 점선은 데이터에 없지만 온톨로지가 함의하는 사실입니다">
  <img src="/assets/images/insurance-tbox-abox.png" alt="T-Box, R-Box, A-Box를 세 단으로 쌓은 도식. 위 두 단에는 Claim, Policy, Customer, RepairShop, Adjuster 사이의 속성과 속성 체인 claimant, 상위 속성 involves가 있고, 맨 아래 단에는 CL00044, CL09001, CL09002와 계약 P00757, P00557, 고객 C0034가 있다. 빨간 점선은 데이터에 없지만 함의되는 CL00044 claimant C0034와 P00757 owl:sameAs P00557이다." />
</a>

OWL 추론의 엄밀한 기준은 **함의(entailment)**입니다. 모든 공리를 만족하는 해석을 모델(model)이라 부르고, 가능한 모든 모델에서 예외 없이 성립하는 사실을 온톨로지가 함의한다고 말합니다. 모델이 하나도 없는 비일관적 온톨로지는 아무 문장이나 참으로 도출하므로 일관성 검사를 CI 첫 관문에 두어야 합니다. 기본 SPARQL은 그래프에 적힌 트리플만 맞추므로 추론된 함의까지 포함하려면 엔진이 [SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/)를 지원해야 합니다. 뒤의 가상 지식 그래프 SQL 재작성에 나오는 기술 논리 기호는 네 가지입니다($$\top$$는 모든 원소의 집합).

| 기호 | 뜻 | 보험 예제에서의 의미 |
|---|---|---|
| $$C \sqsubseteq D$$ | $$C$$에 속하면 모두 $$D$$에도 속함 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ (자동차 계약은 계약) |
| $$\exists R.C$$ | $$R$$로 연결된 상대 중 $$C$$가 하나 이상 있는 원소 | $$\exists \mathsf{claimOf}.\mathsf{AutoPolicy}$$ (자동차 계약에 걸린 청구) |
| $$\exists R$$ | $$\exists R.\top$$의 약칭. $$R$$로 이어진 상대가 하나라도 있음 | $$\exists \mathsf{claimOf}$$ (어떤 계약이든 가리키는 원소) |
| $$R^-$$ | $$R$$의 역방향 관계 | $$\exists \mathsf{claimOf}^-$$ (청구가 하나 이상 걸린 계약) |

속성 체인 규칙 $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$(여기서 $$\circ$$는 속성 합성)에 따라 `CL00044 claimOf P00757`과 `P00757 heldBy C0034`에서 `CL00044 claimant C0034`가 자동으로 성립합니다. W3C는 추론 비용을 조절하기 위해 세 가지 **OWL 2 프로파일**을 둡니다([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)).

- **OWL 2 EL:** 의료 용어처럼 클래스가 수십만 개인 거대 계층(T-Box)을 다항 시간에 분류할 때 씁니다. 속성 체인을 지원합니다.
- **OWL 2 QL:** 데이터를 관계형 DB에 두고 SPARQL을 SQL로 바꿔 답할 때(뒤에서 다룰 OBDA) 씁니다. 속도를 위해 속성 체인, 함수형·전이 속성, `owl:sameAs`를 뺐습니다.
- **OWL 2 RL:** 규칙 엔진으로 구현하기 좋게 추린 부분집합입니다. 속성 체인을 지원하며, 추론 결과를 미리 계산해 저장하는 트리플 저장소가 주로 씁니다.

### 닫힌 세계의 검사관 SHACL과 Q3 약관 판정

누락과 중복을 DB 제약처럼 잡아내는 일은 닫힌 세계 검증 언어 **SHACL(Shapes Constraint Language, W3C 권고안 2017)**이 맡습니다([W3C SHACL](https://www.w3.org/TR/shacl/)). "청구마다 계약은 정확히 하나" 조건을 SHACL 셰이프로 옮기면 아래와 같습니다.

```turtle
@prefix ins: <https://example.com/insurance#> .
@prefix sh:  <http://www.w3.org/ns/shacl#> .

ins:ClaimShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:claimOf ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:class ins:Policy ;
        sh:message "청구마다 계약은 정확히 하나여야 합니다."@ko
    ] .
```

같은 데이터에 OWL 2 RL 규칙 엔진(Python `owlrl` 7.6.2, RL이 정확 카디널리티를 빼므로 `owl:maxQualifiedCardinality` 사용, 비일관성 `CL09005`는 별도 실행)과 SHACL 검증기(`pyshacl` 0.40.2, `sh:class`가 `rdfs:subClassOf`를 따라가도록 T-Box 포함)를 나란히 돌리면 분업이 선명해집니다.

| 청구 | 넣은 데이터 | OWL 2 RL 추론기 | SHACL 검증기 |
|---|---|---|---|
| `CL00044` | 계약 `P00757` 하나(정상) | `CL00044 claimant C0034` 도출, 오류 없음 | 위반 없음 |
| `CL09001` | 계약 링크 누락 | 도출 없음, 오류 없음 | `sh:minCount` 위반 |
| `CL09002` | 계약 `P00757`, `P00557` 둘 | `P00757 owl:sameAs P00557` 도출, 오류 없음 | `sh:maxCount` 위반, `sh:class` 위반(`P00557` 타입 없음) |
| `CL09005` | 계약 대신 고객 `C0034` | 비일관성 1건(`Policy`·`Customer` 서로소 충돌) | `sh:class` 위반 |

이제 Q3("이 사고는 보통약관상 보상 대상인가?")를 풀어 보겠습니다. 제4조 면책 사유 네 가지는 사실의 위치에 따라 세 갈래로 나뉩니다(합성 데이터에서 면책 단서 42건, 즉 무면허 9·경주 21·고의 12건은 모두 손해사정 메모에 들어 있습니다).

| 제4조 면책 사유 | 필요한 사실 | 사실이 있는 곳 | 판정 방법 |
|---|---|---|---|
| **보험기간 외** | 사고일, 보험 시작·종료일 | 테이블(`claim`, `policy`) | 테이블 데이터에 대한 SHACL-SPARQL 제약 |
| **무면허 운전** | 사고 당시 면허 상태 | 손해사정 메모, 사고 보고서 | 문서에서 뽑아 출처를 붙인 사실에 대한 SHACL 검사 |
| **경주·시험 운전** | 사고 당시 운행 목적 | 손해사정 메모, 사고 보고서 | 약관과 문서를 읽는 판단(LLM 근거 제시 → 손해사정인 확정) |
| **고의 사고** | 사고 유발 의도 | 손해사정 메모 | 약관과 문서를 읽는 판단(LLM 근거 제시 → 손해사정인 확정) |

앞의 두 사유를 SHACL로 쓰면 날짜가 비었을 때 판정 보류 경고(`sh:Warning`)를 내고, 문서에서 뽑은 면허 사실에 W3C 출처 어휘 [PROV-O(2013)](https://www.w3.org/TR/prov-o/)의 `prov:wasDerivedFrom`이 없으면 위반으로 걸러냅니다. (SPARQL 1.1 표준 연산자 표는 `xsd:dateTime` 비교만 정의하므로 `xsd:date`의 `<` 비교는 엔진 확장 기능이며([SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping)), `pyshacl`은 지원하지만 다른 엔진에서는 `xsd:dateTime`으로 맞춰야 할 수 있습니다.)

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

<https://example.com/insurance> a owl:Ontology ;
    sh:declare [ sh:prefix "ins" ;
                 sh:namespace "https://example.com/insurance#"^^xsd:anyURI ] .

ins:LossInPeriodShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:sparql [
        sh:message "사고일이 보험기간 밖입니다(보통약관 제4조)."@ko ;
        sh:prefixes <https://example.com/insurance> ;
        sh:select """
            SELECT $this ?value WHERE {
                $this ins:claimOf ?p ; ins:lossDate ?value .
                ?p ins:startDate ?s ; ins:endDate ?e .
                FILTER (?value < ?s || ?value > ?e)
            }
        """
    ] ;
    sh:property [
        sh:path ins:lossDate ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "사고일이 없어 보험기간을 판정하지 못합니다."@ko
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:startDate ) ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "계약이나 보험 시작일이 없어 보험기간을 판정하지 못합니다."@ko
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:endDate ) ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "계약이나 보험 종료일이 없어 보험기간을 판정하지 못합니다."@ko
    ] .

ins:LicenseShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:licenseFinding ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "운전자 면허 여부의 근거가 없어 판정을 보류합니다."@ko
    ] ;
    sh:property [
        sh:path ( ins:licenseFinding ins:driverLicensed ) ; sh:in ( true ) ;
        sh:message "무면허 운전은 보상하지 않는 손해입니다(보통약관 제4조)."@ko
    ] .

ins:LicenseFindingShape a sh:NodeShape ;
    sh:targetObjectsOf ins:licenseFinding ;
    sh:property [
        sh:path prov:wasDerivedFrom ; sh:minCount 1 ;
        sh:message "출처 문서가 없는 사실은 판정에 쓰지 않습니다."@ko
    ] ;
    sh:property [
        sh:path ins:driverLicensed ; sh:minCount 1 ; sh:maxCount 1 ;
        sh:datatype xsd:boolean
    ] .
```

보험기간이 `2025-01-13 ~ 2026-01-13`인 계약 `P00757`에 검사용 청구 두 건을 넣어 실행하면 `CL09003`은 보험기간 위반과 면허 근거 누락 보류 경고(`LicenseShape`)를 함께 받고, `CL09004`는 무면허 위반으로 잡히며, 면허 사실이 없는 `CL00044`는 보류 경고를 받습니다.

```turtle
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix note: <https://example.com/insurance/doc/note/> .

claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-02-01"^^xsd:date .
claim:CL09004 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2025-06-10"^^xsd:date ;
    ins:licenseFinding [ ins:driverLicensed false ;
                         prov:wasDerivedFrom note:CL09004 ] .
```

다만 SHACL은 위반 보고서만 낼 뿐 새 사실을 그래프에 쓰지 않습니다(규칙 언어 [SWRL](https://www.w3.org/submission/SWRL/)은 결정 불가능 한계가 있고, Datalog 형식 규칙을 표준화하려는 [SPARQL 1.2 RL](https://www.w3.org/TR/sparql12-rl/)은 아직 작업 초안입니다). 또한 LLM이 뽑은 면허 사실의 진위, "면허 정지 중 운전" 같은 약관 해석, 고의·경주 판단은 사람과 근거 인용 영역에 남습니다. 따라서 Q3의 올바른 답은 "보상 대상" 단정 한 줄이 아니라, 판정된 사유·보류된 사유·약관 원문과 근거 문장의 묶음이어야 합니다.

### 추론 계산 시점(물질화 vs 질의 재작성)과 표준 재사용 순서

추론된 사실은 계산 시점에 따라 두 방식으로 처리합니다. 둘 다 LLM이 개입하지 않아 결정적입니다.

| 비교 기준 | 물질화 ([GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html), [RDFox](https://docs.oxfordsemantic.tech/reasoning.html)) | 질의 재작성 ([Ontop](https://ontop-vkg.org/guide/)) |
|---|---|---|
| **데이터 신선도** | 마지막 적재·갱신 시점 | 질의 시점의 최신 원본 |
| **비용이 드는 곳** | 적재·삭제 시점과 저장 공간 | 질의 시점(펼쳐진 SQL 크기) |
| **지원 표현력** | OWL 2 RL, Datalog | OWL 2 QL |
| **데이터 이동** | 트리플 저장소로 복제 필요 | 원본 DB에 그대로 유지 |

2026년 12월 기준 W3C 정식 권고안은 SKOS(2009), OWL 2·R2RML(2012), SPARQL 1.1·PROV-O(2013), SHACL(2017)이며, [RDF 1.2](https://www.w3.org/TR/rdf12-concepts/)·SPARQL 1.2·[SHACL 1.2](https://www.w3.org/TR/shacl12-core/)는 후보 권고안이나 작업 초안입니다. 온톨로지는 백지에서 쓰지 말고 ① W3C 공통 어휘(SKOS, PROV-O) → ② 업계 도메인 온톨로지([FIBO](https://github.com/edmcouncil/fibo), OMG 손해보험 모델) + 회사 고유 개념 → ③ 여러 도메인 온톨로지를 정렬할 때만 상위 온톨로지(BFO [ISO/IEC 21838-2:2021](https://www.iso.org/standard/74572.html), DOLCE [ISO/IEC 21838-3:2023](https://www.iso.org/standard/78927.html)) 순서로 재사용합니다.

### 실무 구축과 5단계 릴리스 관문: CQ, 품질 도구, LLM 초안의 한계

세상 전체를 한 번에 모델링하려는 시도는 실패하기 쉽습니다. 상식 전체를 공리화하려던 Cyc는 2002년까지 600인년과 6,000만 달러를 들였고([Wikipedia](https://en.wikipedia.org/wiki/Cyc)), Hitzler(2021)도 즉흥적 모델링 때문에 2000년대 중반 온톨로지들이 유지보수에 실패했다고 진단했습니다([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). 실무에서는 TDD의 단위 테스트처럼 **역량 질문(Competency Question, CQ)**으로 범위를 고정합니다.

| 방법론 | 조직·연도 | CQ를 다루는 방식 |
|---|---|---|
| [Grüninger & Fox](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) | Univ. of Toronto, 1995 | 요구사항이자 논리적으로 증명할 정리($$T_{\text{ontology}} \cup T_{\text{ground}} \models Q$$) |
| [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) | ISTC-CNR 등, 2006 | 질의 언어로 실행하는 단위 테스트 제안 |
| [NeOn](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) | UPM, 2009 | 온톨로지 요구사항 명세서(ORSD)의 핵심 형식 |
| [eXtreme Design(XD)](https://ceur-ws.org/Vol-516/pap21.pdf) | ISTC-CNR, 2009 | 스토리마다 실행하는 SPARQL 단위 테스트 |
| [LOT](https://lot.linkeddata.es/) | UPM, 2022 | 요구사항 명세 권장 + 이슈 트래커 기반 유지보수 |

Grüninger와 Fox(1995)의 표기에서 $$T_{\text{ontology}}$$는 온톨로지 공리, $$T_{\text{ground}}$$는 사례 사실, $$Q$$는 역량 질문, $$\models$$는 논리적 함의를 뜻합니다. eXtreme Design(2016 개정판)은 이를 CQ 테스트(작은 픽스처에 SPARQL 실행), 추론 요구사항 테스트, 맥락 문장(일부러 모순 입력) 테스트 세 가지로 정리했습니다([Blomqvist et al., 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)). 보험 예제의 CQ 다섯 개와 CQ2·CQ3 실행 픽스처는 아래와 같습니다.

| CQ | 계층 | 연결되는 업무 질문 |
|---|---|---|
| **CQ1.** 이 청구는 어느 계약과 담보에 속하고, 계약자는 누구인가? | 하위 | Q2, Q3의 전제 |
| **CQ2.** 사고일이 계약의 보험기간 밖인 청구는? | 중간 | Q3 |
| **CQ3.** 같은 계약자의 청구 가운데 같은 정비업체와 같은 손해사정인을 거친 앞뒤 청구 쌍은? | 중간 | Q2의 변형 |
| **CQ4.** 지급 건마다 청구·사고 지역·지급일로 이어지는 경로가 있는가? | 하위 | Q1 |
| **CQ5.** 보통약관 제4조 면책 사유 중 사실이 없어 보류되는 사유는? | 상위 | Q3 |

```turtle
@prefix ins:      <https://example.com/insurance#> .
@prefix xsd:      <http://www.w3.org/2001/XMLSchema#> .
@prefix customer: <https://example.com/insurance/customer/> .
@prefix policy:   <https://example.com/insurance/policy/> .
@prefix claim:    <https://example.com/insurance/claim/> .
@prefix shop:     <https://example.com/insurance/repair_shop/> .
@prefix adj:      <https://example.com/insurance/adjuster/> .

policy:P00757 a ins:AutoPolicy ; ins:heldBy customer:C0034 ;
    ins:startDate "2025-01-13"^^xsd:date ; ins:endDate "2026-01-13"^^xsd:date .
policy:P00557 a ins:AutoPolicy ; ins:heldBy customer:C0034 ;
    ins:startDate "2025-12-26"^^xsd:date ; ins:endDate "2026-12-26"^^xsd:date .

claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2026-01-11"^^xsd:date ;
    ins:repairedAt shop:S07 ; ins:handledBy adj:AJ03 .
claim:CL00173 a ins:Claim ; ins:claimOf policy:P00557 ; ins:lossDate "2026-06-18"^^xsd:date ;
    ins:repairedAt shop:S07 ; ins:handledBy adj:AJ03 .
claim:CL00438 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2025-03-15"^^xsd:date ;
    ins:repairedAt shop:S21 ; ins:handledBy adj:AJ04 .
claim:CL00311 a ins:Claim ; ins:claimOf policy:P00557 ; ins:lossDate "2026-03-31"^^xsd:date ;
    ins:repairedAt shop:S08 ; ins:handledBy adj:AJ04 .
claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2026-02-01"^^xsd:date ;
    ins:repairedAt shop:S08 ; ins:handledBy adj:AJ12 .
```

```sparql
# CQ2 테스트 (기대 결과: CL09003)
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

```sparql
# CQ3 테스트 (기대 결과: (CL00044, CL00173); 추론기 독립성을 위해 직접 경로 사용, Q2의 ±365일 범위는 질의 밖 날짜 상수로 계산)
PREFIX ins: <https://example.com/insurance#>
SELECT ?first ?second WHERE {
  ?first  ins:claimOf/ins:heldBy ?cust ; ins:lossDate ?d1 ;
          ins:repairedAt ?shop ; ins:handledBy ?adj .
  ?second ins:claimOf/ins:heldBy ?cust ; ins:lossDate ?d2 ;
          ins:repairedAt ?shop ; ins:handledBy ?adj .
  FILTER (?d1 < ?d2)
}
```

CQ 테스트 옆에는 세 가지 모델 품질 도구를 함께 둡니다. 재사용 패턴 ODP([Gangemi, 2005](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf)), 강성(`Person`)과 반강성(`Customer`) 계층 오류를 잡는 OntoClean([Guarino & Welty, 2004](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf)), 그리고 열린 세계 함정 41종을 검사하는 **OOPS!**([Poveda-Villalón et al.](https://www.semantic-web-journal.net/system/files/swj989.pdf); [목록](https://oops.linkeddata.es/catalogue.jsp))입니다. 특히 여러 `rdfs:domain` 선언이 합집합이 아니라 교집합이 되는 P19와, 연결된 상대가 0개여도 참으로 통과해 버리는 P14(`owl:allValuesFrom` 오용)는 가장 흔한 함정입니다.

LLM에게 온톨로지 생성을 맡겨 보면 용어 초안 속도는 빠르지만 깊은 계층과 정의역·치역에서는 아직 약합니다.

- **CQ4OE(UPM, 2026-09):** 6개 온톨로지·118개 CQ·9개 LLM 평가에서 클래스 F1 59.7%, 속성 F1 31.8%, 계층 폐포(closure) F1 16.7%, CQ당 전체 공리 일치율 2.1%였습니다([CQ4OE, 2026](https://arxiv.org/abs/2609.26029)). RDFLib → HermiT → OOPS! 자동 수리 파이프라인([MASEO](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md))도 CQ 공리 포괄률을 18.3% → 24.2%로 높였을 뿐 빠진 계층 사슬은 추가하지 못했습니다.
- **CQ 하나씩 모델링(Lippolis et al., ESWC 2025):** GPT-4의 전체 CQ 모델링 정확도는 0.91(Memoryless CQbyCQ)·0.84(Ontogenia)였으나 복잡한 CQ에서는 0·0.66으로 떨어졌고, P19가 치명 함정 1위였으며 모든 생성 파일에서 정의역·치역 오류가 나왔습니다([Lippolis et al., 2025](https://arxiv.org/abs/2503.05388)).
- **CQ 작성·평가 보조:** ESWC 2026에서 LLM CQ 채택률은 GPT-4.1 85%·Gemini 2.5 Pro 67%(엔지니어 98%·91%)였고 길이가 약 두 배 길었으며([Alharbi et al., 2026](https://arxiv.org/abs/2507.02989)), OE-Assist(2025)에서 o1-preview의 CQ 만족 판정 macro-F1은 0.66으로 사람 개선 효과가 통계적으로 유의하지 않았습니다([OE-Assist, 2025](https://arxiv.org/abs/2507.14552)).

따라서 실무에서는 ① CQ 수집·정리 → ② CQ별 무상태 LLM 초안 → ③ 기계 관문 5종(RDF 구문 → HermiT 일관성·만족 불가능 클래스 → OOPS! 치명·중요 함정 0건 → CQ SPARQL 테스트 → 표본 SHACL) → ④ 사람 검토(계층 사슬, 정의역·치역, OntoClean, 누락 공리) → ⑤ 분기 릴리스 태그(`2026Q3`)와 소유 부서 지정의 5단계 관문을 CI에 묶어 운영합니다.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 온톨로지 릴리스 관문. LLM 초안은 기계 관문 다섯 개와 사람 검토를 모두 통과해야 릴리스 태그를 받고, 실패하면 초안으로 돌아갑니다">
  <img src="/assets/images/ontology-release-gates.png" alt="온톨로지 릴리스 관문 흐름도. 사람이 다듬은 CQ와 LLM 초안이 RDF 구문, 추론기 일관성, OOPS! 함정, CQ별 SPARQL 테스트, 표본 데이터 SHACL 검사의 기계 관문 다섯 개와 사람 검토를 차례로 지나 2026Q3 같은 릴리스 태그를 받습니다. 어느 단계에서든 실패하면 빨간 점선을 따라 초안으로 돌아가 첫 관문부터 다시 돕니다." />
</a>

## 6. 네 번째 축, 지식 그래프: 테이블 매핑과 문서 추출의 갈림길

온톨로지 위에 실제 개체와 관계를 올리는 네 번째 구성요소가 지식 그래프입니다. 지식 그래프는 구축 경로에 따라 신뢰도와 검증 방식이 정반대인 두 방식으로 나뉩니다.

- **갈래 1(테이블 매핑 지식 그래프):** 사람이 검토한 규칙(R2RML)으로 DB 행을 기계적으로 옮깁니다. 구축 시점 경계가 없고 검증된 지식이 되며 재구축해도 동일하지만, 테이블에서 빠진 채 메모에만 적힌 관계는 담지 못합니다.
- **갈래 2(문서 추출 지식 그래프):** LLM이 손해사정 메모 같은 문서를 읽어 개체와 관계를 뽑습니다. 테이블에 없는 숨은 관계까지 포착하지만 구축 시점 경계가 그래프 안에 남고 누락·중복·단절이 생깁니다.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 데이터에서 매핑 그래프와 추출 그래프가 만들어지는 두 경로. 메모의 연결은 코드가 있으면 규칙으로, 이름만 있으면 LLM으로 잇고, 어느 쪽이든 출처와 함께 연결 테이블에 쓴 뒤 graph/extracted로 매핑합니다. 물질화할 때는 구체화자와 PROV-O 출처를 붙여 단언합니다">
  <img src="/assets/images/kg-two-routes.png" alt="같은 보험 데이터에서 그래프를 만드는 두 경로 도식. 왼쪽은 claim, repair_shop, adjuster 테이블이 사람이 검토한 R2RML 매핑만 거쳐 graph/mapped가 되고, shop_id가 NULL인 청구에는 repairedAt 엣지가 없습니다. 오른쪽은 이름 옆에 코드(S07)가 적힌 손해사정 메모를 파싱한 뒤 규칙 또는 LLM 추출로 정비업체를 잇습니다. 이름을 repair_shop.shop_name과 대조해 shop:S07로 잇는 엔티티 연결과, 이름 옆 코드를 읽어 shop:S07로 잇는 규칙이 나란히 있고, 빨간 점선은 LLM이 그래프에 넣을 것을 정한 구축 시점 경계입니다. 두 길 모두 연결 테이블을 거쳐 graph/extracted로 매핑되고, 물질화할 때는 사실마다 단언된 트리플에 구체화자와 PROV-O 출처(메모, 실행)가 붙습니다. 사람 검토 큐에서 확인한 연결은 claim.shop_id를 채워 다음 매핑부터 graph/mapped에 들어갑니다." />
</a>

저장 모델은 W3C **RDF**와 **속성 그래프(Labeled Property Graph, LPG)** 두 진영으로 나뉩니다. Hogan 등(2021)이 정리했듯 두 모델의 이론적 표현력 차이는 작아 무손실 상호 변환이 가능하며([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)), 선택은 표준과 도구 생태계로 결정합니다. OWL 추론·SHACL 검증·다조직 어휘 통합·문장 단위 출처가 중요하면 RDF(작업 중인 [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)의 `{| … |}` 문법으로 엣지 속성도 간결히 표현)를, 개발자 친숙한 순회 질의와 앱 연동이 중요하면 LPG(GQL [ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html), SQL/PGQ [ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html), [Spanner Graph](https://cloud.google.com/spanner/docs/graph/overview) 등)를 씁니다. RDB vs Graph DB 비교와 Cypher·SPARQL·Gremlin 동시 질의 예제는 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 별도로 다룹니다.

### 갈래 1: R2RML 매핑과 Q2 풀이 1단계

테이블 데이터를 RDF로 옮기는 표준이 [R2RML(W3C, 2012)](https://www.w3.org/TR/r2rml/)(CSV·JSON·XML 확장은 [RML-Core](https://kg-construct.github.io/rml-core/spec/docs/))입니다. 아래 규칙은 `claim` 테이블의 모든 행을 `graph/mapped` 네임드 그래프에 옮깁니다.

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
    rr:objectMap [
      rr:parentTriplesMap <#RepairShopMap> ;
      rr:joinCondition [ rr:child "shop_id" ; rr:parent "shop_id" ]
    ]
  ] ;
  rr:predicateObjectMap [
    rr:predicate ins:handledBy ;
    rr:objectMap [
      rr:parentTriplesMap <#AdjusterMap> ;
      rr:joinCondition [ rr:child "adjuster_id" ; rr:parent "adjuster_id" ]
    ]
  ] .

<#RepairShopMap>
  rr:logicalTable [ rr:tableName "repair_shop" ] ;
  rr:subjectMap [
    rr:template "https://example.com/insurance/repair_shop/{shop_id}" ;
    rr:class ins:RepairShop
  ] .

<#AdjusterMap>
  rr:logicalTable [ rr:tableName "adjuster" ] ;
  rr:subjectMap [
    rr:template "https://example.com/insurance/adjuster/{adjuster_id}" ;
    rr:class ins:Adjuster
  ] .
```

이 매핑 위에서 Q2("기준 청구 `CL00044`와 정비업체·손해사정인이 같고 접수일 차이가 365일 이내인 다른 청구")를 SPARQL로 돌리면 `graph/mapped`에 기록된 47건(`CL00061`, `CL00086` 등)이 빠짐없이 결정적으로 반환됩니다(`morph-kgc` + `pyoxigraph` 확인).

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

한계는 `NULL`입니다. R2RML은 값이 빈 열에서 트리플을 만들지 않습니다. 합성 데이터 청구 1,200건 중 184건(약 15%, 15.3%)이 `shop_id`가 비어 있고 메모에만 정비업체가 적혀 있어, Q2 조건을 만족하는 9건(`CL00023` 등)이 `graph/mapped`에서는 보이지 않습니다.

### 갈래 2: 문서 추출 그래프의 세 결함과 운영 안전장치

문서에서 LLM으로 뽑은 지식 그래프에는 실증 연구들이 반복해 보고한 세 가지 구조적 결함이 있습니다(세부 수치와 모델별 표는 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 다룹니다).

1. **스키마 폭발:** 고정 스키마 없이 추출하면 문장마다 새 관계 이름이 생겨나고([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868); [Mo et al., 2025](https://arxiv.org/abs/2502.09956)), 그래프가 정규화되지 않습니다.
2. **그래프 단절($$F_{GC}$$):** 문장에 충실하게 구체적 명사구를 그대로 노드로 삼을수록 노드 이름이 서로 겹치지 않아 가장 큰 연결 요소 비율 $$F_{GC} = \lvert C_{\max} \rvert / \lvert V \rvert$$가 0.004~0.15 수준까지 쪼개집니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297)).
3. **정답 엔티티 누락:** 추출 단계에서 정답에 필요한 엔티티의 약 3분의 1이 아예 그래프에 들어가지 못합니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)).

이런 추출 그래프를 실무에서 안전하게 쓰려면 네 가지 장치가 필요합니다.

- **마스터 엔티티 연결(Entity Linking):** 문자열 정확 일치나 임베딩+LLM 병합보다, `repair_shop` 마스터 테이블이 이미 있다면 기존 마스터 IRI(`shop:S07`)에 직접 연결하는 편이 안전합니다([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167)).
- **불일치 항목 중심의 사람 검토 큐:** 모든 트리플을 사람이 검토할 수 없으므로 자동 추출기와 LLM의 판정이 갈린 항목만 검토 큐로 보냅니다. Tsaneva 등(2025) 실험에서도 기존 온톨로지 추출기(SCICERO)와 LLM의 판정이 엇갈린 트리플(전체의 13% 미만)만 사람에게 보낸 워크플로가 F1 82%(모의)·79%(박사 평가자)로 가장 안정적이었습니다([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)).
- **네임드 그래프와 사실 단위 출처 격리:** 가상 A-Box(OBDA)에서는 `claim_shop_link(claim_id, shop_id, note_id, run_id)` 테이블을 `graph/extracted`로 매핑해 `graph/mapped`와 격리하고, 물질화 저장소에서는 RDF 1.2 주석 문법 `{| … |}`와 `PROV-O`로 단언과 동시에 구체화자(`~ stmt:...`)에 메모·실행 출처를 붙입니다.

```turtle
VERSION "1.2"
PREFIX ins:   <https://example.com/insurance#>
PREFIX prov:  <http://www.w3.org/ns/prov#>
PREFIX claim: <https://example.com/insurance/claim/>
PREFIX shop:  <https://example.com/insurance/repair_shop/>
PREFIX note:  <https://example.com/insurance/doc/note/>
PREFIX stmt:  <https://example.com/insurance/stmt/>
PREFIX run:   <https://example.com/insurance/run/>

claim:CL00023 ins:repairedAt shop:S07 ~ stmt:CL00023-repairedAt-S07 {|
    prov:wasDerivedFrom note:CL00023 ;
    prov:wasGeneratedBy run:extract-20261214 |} .
```

- **이중 시간(Bi-temporal) 관리:** 계약이나 담당자처럼 시간에 따라 바뀌는 사실은 옛 엣지를 지우지 않고 유효 시간(`valid_at`, `invalid_at`)과 기록 시간(`created_at`, `expired_at`)을 분리해 닫습니다([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)).

### 비정형 데이터의 시맨틱 레이어와 Q2 풀이 2단계

문서의 머리말 메타데이터와 본문 개체를 기존 온톨로지·카탈로그 IRI에 연결하는 작업을 "비정형 데이터의 시맨틱 레이어"라고 부릅니다([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). 보험 예제에서는 메모 머리말(`계약: P00757`, `담당: AJ03`)과 코드가 적힌 정비업체(`S07`)를 규칙으로 연결하고, 상호만 적힌 메모에만 `repair_shop.shop_name` 대조 LLM을 씁니다.

이렇게 만든 `graph/extracted`를 `graph/mapped`와 함께 조회(`FROM NAMED` + `GRAPH ?g`로 출처 구분)하면 테이블 47건 + 메모 9건 = 총 56건이 나옵니다(`morph-kgc` + `pyoxigraph` 확인, `shop_id` 공백 184건 중 미연결 0건). 실무에서는 표본 감사 연결 정밀도와 미연결 메모 수를 답에 함께 보고하고, 사람이 확인한 연결은 원본 `claim.shop_id`에 반영해 다음 주기부터 검증된 `graph/mapped`로 승격합니다.

운영 환경에서 이런 구조 결합이 효과를 낸 사례가 LinkedIn의 고객 지원 티켓 그래프(SIGIR 2024)입니다([Xu et al., 2024](https://arxiv.org/abs/2404.17723)). 정해진 티켓 필드는 규칙으로, 본문은 LLM으로 파싱해 연결한 뒤 Cypher로 조회하자 MRR(첫 정답 순위 역수의 평균)이 0.522에서 0.927(+77.6%)로 오르고 지원팀 무작위 A/B 테스트에서 이슈 해결 시간 중앙값이 7시간에서 5시간(-28.6%)으로 줄었습니다. (단일 기업 내부 사례이며, 정형 필드를 규칙으로 옮긴 구조화 효과와 전체 시스템 변화가 함께 반영돼 있습니다.)

## 7. 네 가지 축을 거치는 질문의 흐름: 탐색에서 실행·검증까지

지금까지 카탈로그·시맨틱 레이어·온톨로지·지식 그래프 네 구성요소를 하나씩 살펴보았습니다. 이제 실제 업무 질문(Q1~Q4)이 들어왔을 때 에이전트가 네 층을 어떤 순서로 거쳐 답을 만드는지 흐름 전체를 정리합니다(아래 도식은 실행 흐름에 맞춰 4축 지식 그래프의 매핑 경로를 3축 온톨로지와, 문서 추출 경로를 별도 4번 가지로 묶어 표시했습니다).

<a href="/assets/images/question-four-pillars-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 업무 질문이 AI-Ready Data의 네 가지 축을 흐르는 전체 경로. 첫 단계는 카탈로그·용어집의 탐색과 스키마 연결이며, 이후 질문 유형(Q1~Q4)에 따라 시맨틱 레이어 컴파일, 온톨로지·매핑 그래프(OBDA/SHACL), 문서 추출 그래프(GraphRAG)로 갈라집니다">
  <img src="/assets/images/question-four-pillars-flow.png" alt="사용자 질문이 1. 카탈로그·용어집의 발견 및 스키마 연결을 거친 뒤, 2. 시맨틱 레이어(집계 Q1), 3. 온톨로지+매핑 지식 그래프(4축 매핑 경로: A-1 OBDA, A-2 NaVQA 활성 온톨로지·OBQC 사후 검사, SHACL), 4. 추출 지식 그래프/GraphRAG(4축 문서 경로: 근거 및 Q4) 세 실행 가지로 분기하는 흐름도. 왼쪽 빨간 점선 상자는 1~3축 없이 DDL만으로 Text-to-SQL을 실행할 때 Sequeda 16.7%, BEAVER v3 약 11%로 실패하는 이유를, 아래 범례는 1축(탐색·혼합 검증), 2~3축(결정적 실행·SQL 집계), 4축(순위 근거·필터 요약)의 역할 차이를 요약한다." />
</a>

### 1단계(카탈로그·용어집): 탐색과 스키마 연결

질문이 들어오면 에이전트는 곧바로 SQL을 쓰지 않고 카탈로그에서 세 가지를 먼저 확인합니다. ① SKOS 용어집에서 "지급 보험금", "지난 분기", "사기 의심"이 어느 개념·열·지표와 연결되는지 조회합니다. ② 계보(OpenLineage)와 데이터 계약(ODCS)을 보고 원시 적재 테이블(`claim_raw`)을 걸러낸 뒤 검증된 `claim`·`payment` 테이블로 후보를 좁힙니다. ③ 질문이 이미 시맨틱 레이어에 등록된 지표인지, 관계·규칙 탐색인지, 문서 근거가 필요한지 판별해 실행 경로로 넘깁니다. 1~3축(카탈로그·시맨틱 레이어·온톨로지/매핑 지식 그래프)을 건너뛰고 DDL만으로 바로 Text-to-SQL로 점프하면 앞에서 본 Sequeda 16.7%, BEAVER v3 약 11%의 함정에 빠집니다.

### 2단계(정형 실행 경로 A): Text-to-SQL vs OBDA vs 지표 컴파일

정형 데이터가 필요한 질문(Q1, Q2, Q3의 날짜 조건, Q4의 1차 필터)은 경로 A로 들어옵니다. 경로 A 안에서 LLM에게 얼마나 넓은 자유를 허용하느냐에 따라 A-1 OBDA, A-2 온톨로지 기반 질의 제어·검증, A-3 시맨틱 레이어 지표 컴파일 세 방식으로 나뉩니다.

| 방식 | LLM이 작성하는 것 | 실행 전 제약·검사 | 질의 시점 경계와 선택 범위 | 대표 근거 |
|---|---|---|---|---|
| **A-1. OBDA(가상 지식 그래프)** | SPARQL 질의 전체 | 없음(매핑 없는 개념은 빈 결과 반환) | LLM이 SPARQL 작성 직후(조인·필터 포함 자유 질의) | [Sequeda et al.(2023)](https://arxiv.org/abs/2311.07509) (54.2% vs 16.7%) |
| **A-2. 온톨로지 기반 질의 제어·검증** | SPARQL 또는 SQL 질의 전체 | 생성 후 결정적 검사·재작성(OBQC) 또는 생성 전 활성 온톨로지 범위 제한(NaVQA) | 검사 통과한 마지막 재작성·생성 직후(자유 질의) | OBQC(72.55%), NaVQA(GPT-5 F1 52.94%) |
| **A-3. 시맨틱 레이어 지표 컴파일** | 관리 목록 속 지표·차원·필터 이름 | 이름·조인·그레인 정적 검증(범위 밖 질문은 거절) | 이름 선택 직후, SQL 생성 전(제한된 목록 선택) | dbt MetricFlow, SPC·OntologyBench(프리프린트) |

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 테이블 위의 세 정형 경로. A-1에서는 LLM이 SPARQL 자유 질의를 작성하고, A-3에서는 관리되는 목록에서 지표와 차원 이름을 고르므로 조인과 SQL을 LLM이 정하지 않습니다. 다만 MetricFlow에서는 '지난 분기'를 날짜 범위로 바꾸는 일이 LLM에 남습니다. A-2는 실행 전에 검사기가 질의를 검증하고 실패하면 LLM이 최대 세 번 다시 작성하므로, 경계가 검사를 통과한 마지막 재작성 뒤에 있습니다">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="세 정형 경로를 나란히 그린 흐름도. 왼쪽 A-1 OBDA에서는 LLM이 Q2의 SPARQL을 자유 질의로 작성하고, 질의 시점 경계 뒤에서 엔진이 T-Box 재작성과 R2RML 펼치기로 claim 자기 조인 SQL을 만들며, 옆의 점선 상자 A-2는 실행 전 검사와 최대 세 번의 재작성을 더한다. 오른쪽 A-3 시맨틱 레이어에서는 LLM이 Q1의 지표와 차원 이름을 관리되는 목록에서 고르고 지난 분기를 2026-07-01부터 2026-09-30까지의 날짜 범위로 쓰며, 경계 뒤에서 컴파일러가 payment와 claim의 조인과 SUM 집계 SQL을 만든다." />
</a>

#### OBDA가 SPARQL을 SQL로 재작성하고 검증하는 원리

A-1(OBDA)에서는 데이터를 그래프 DB로 복사하지 않고 가상 지식 그래프 $$P = (\mathcal{T}, \mathcal{M}, \Sigma)$$(온톨로지, 매핑, DB 스키마) 위에서 두 단계로 SQL을 만들어 냅니다([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455); [Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)). ① **재작성(PerfectRef)**이 OWL 2 QL 공리를 거꾸로 따라가 질의를 `UNION` 조건으로 넓히고, ② **펼치기·최소화**가 R2RML 매핑대로 SQL로 바꾼 뒤 중복 줄을 지웁니다.

보험 예제의 공리 여섯 개(I1~I6)에 "모든 계약" 질의 $$q(x) \leftarrow \mathsf{Policy}(x)$$(규칙 기반 논리 질의어 Datalog 표기에서 $$\leftarrow$$는 도출, $$\ast$$는 임의 존재 값)를 넣으면 I1·I2·I5로 세 가지가 추가되고 I6이 다시 $$\mathsf{Policy}(x)$$로 돌아가 멈춥니다.

| 번호 | 공리 | 쉬운 뜻 |
|---|---|---|
| I1 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ | 자동차보험 계약은 계약입니다. |
| I2 | $$\exists \mathsf{claimOf}^{-} \sqsubseteq \mathsf{Policy}$$ | 청구가 가리키는 대상은 계약입니다(`claimOf` 치역). |
| I3 | $$\exists \mathsf{claimOf} \sqsubseteq \mathsf{Claim}$$ | `claimOf`의 출발점은 청구입니다(`claimOf` 정의역). |
| I4 | $$\exists \mathsf{heldBy}^{-} \sqsubseteq \mathsf{Customer}$$ | 계약의 소유자는 고객입니다(`heldBy` 치역). |
| I5 | $$\exists \mathsf{heldBy} \sqsubseteq \mathsf{Policy}$$ | 소유자를 가진 대상은 계약입니다(`heldBy` 정의역). |
| I6 | $$\mathsf{Policy} \sqsubseteq \exists \mathsf{heldBy}$$ | 모든 계약에는 계약자가 있습니다. |

```sql
SELECT policy_id FROM policy                                         -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product LIKE '%자동차보험%'   -- AutoPolicy(x)
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL        -- claimOf(*, x)
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;    -- heldBy(x, *)
```

둘째·넷째 줄은 첫째 줄에 포함돼 지워지고, 셋째 줄(`claim.policy_id`)은 살아남아 마스터 테이블에서 누락된 계약 번호까지 치역 공리 I2로 드러냅니다.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 질의 A의 재작성 트리. 원자 Policy(x)에 공리 I1, I2, I5를 거꾸로 적용해 새 원자가 생기고, I6은 Policy(x)로 되돌아가 재작성이 멈춥니다. 네 원자가 UNION SQL의 네 줄이 됩니다. 그림의 product = 'AUTO'는 본문 SQL의 product LIKE '%자동차보험%' 조건을 줄여 쓴 것입니다">
  <img src="/assets/images/perfectref-tree.png" alt="뿌리 원자 Policy(x)가 I1, I2, I5에 따라 AutoPolicy(x), claimOf(*, x), heldBy(x, *)의 세 가지로 나뉘고, heldBy(x, *)에 I6을 적용하면 Policy(x)로 돌아가 멈추는 재작성 트리. 아래에는 네 원자에 대응하는 SELECT 네 줄을 UNION으로 묶은 SQL이 있고, 최소화하면 policy 테이블을 읽는 첫째 줄과 claim 테이블을 읽는 셋째 줄만 남는다고 표시돼 있다." />
</a>

이론상 최악의 경우 재작성 길이가 지수적으로 커질 수 있지만([Kikot et al., 2012](https://arxiv.org/abs/1202.4193); [Gottlob et al., 2014](https://doi.org/10.1016/j.artint.2014.04.004)), Ontop은 온톨로지 공리를 매핑 자체에 미리 녹여 두는 T-매핑으로 실무 질의 대부분을 두 개 이하의 결합 질의로 압축합니다([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)). Q2의 SPARQL도 `claim` 자기 조인 SQL 한 번으로 펼쳐집니다(손으로 옮긴 동치 SQL).

```sql
SELECT c1.claim_id, c1.report_date
FROM claim c0
JOIN claim c1
  ON c1.shop_id = c0.shop_id
 AND c1.adjuster_id = c0.adjuster_id
WHERE c0.claim_id = 'CL00044'
  AND c1.claim_id <> c0.claim_id
  AND c1.report_date BETWEEN c0.report_date - INTERVAL '365' DAY
                         AND c0.report_date + INTERVAL '365' DAY;
```

OBDA의 제약은 두 가지입니다. OWL 2 QL은 추이적 속성(`subsidiaryOf`)과 `owl:sameAs`를 금지하므로 필요 시 SQL `WITH RECURSIVE` CTE나 물질화를 써야 하고([Artale et al., 2009](https://arxiv.org/abs/1401.3487)), SQL의 3값 논리(`NULL = 'S07'`은 `UNKNOWN`) 때문에 `NULL` 열과 `NOT IN` 부정 질의를 미리 점검해야 합니다([Libkin, 2015](https://doi.org/10.4230/LIPIcs.ICDT.2015.1)).

A-2는 자유 질의 오류를 막기 위해 생성 뒤 결정적 검사기를 두거나(OBQC), 생성 전 단계에서 허용 온톨로지 범위를 미리 좁힙니다(NaVQA).
- **OBQC(생성 후 결정적 검사·수리, [Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)):** LLM이 작성한 SPARQL에 8가지 형 검사 규칙을 돌려 최대 세 번 수리하고, 실패하면 '모름'을 반환해 정확도를 42.88% → 72.55%로 올렸습니다. 다만 필터·집계 논리는 검사하지 못하고, 하위 클래스 관계가 없는 두 클래스를 서로소로 간주해 `Adjuster`이면서 `Customer`인 교차 질의를 거짓 오류로 잡을 수 있습니다.

| 규칙 | 무엇을 검사하는가 | 수리 루프에서 작동한 비율 |
|---|---|---|
| Double Domain | 같은 주어를 공유하는 두 속성의 정의역이 양립하는가 | 37.47% |
| Domain Range | 앞 트리플의 목적어(치역)가 다음 트리플의 주어(정의역)와 맞는가 | 22.78% |
| IRI / Subject Output | 사람이 읽을 값이 아니라 내부 IRI나 주어를 SELECT 했는가 | 18.40% / 11.91% |
| Domain / Range | 주어·목적어가 정의역·치역에 맞는가 | 4.69% / 0.43% |
| Incorrect Property | 온톨로지에 실제로 선언된 속성인가 | 4.26% |
| Double Range | 같은 목적어를 공유하는 두 속성의 치역이 양립하는가 | 0.06% |

- **NaVQA(생성 전 활성 온톨로지 제한, IJCAI 2026):** 매핑이 없는 온톨로지 개념으로 SPARQL을 쓰면 에러 없이 0건이 반환됩니다. NaVQA는 사후 검사 대신 실제 매핑된 요소와 상위 계층만 추린 '활성 온톨로지(Active Ontology Construction)'와 반복 부분 그래프 확장(Iterative Subgraph Expansion)으로 생성 단계 자체를 매핑 범위 안으로 제한합니다. 비교 기준(SPARQLGEN) 대비 조용한 실패를 1홉 7%→1%, 2홉 38%→3%, 3홉 이상 60%→6%로 낮추고 GPT-5 평균 F1을 31.07%(CoT-SPARQL)에서 52.94%로 높였습니다([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)).

#### 정형 질의의 정확도를 지키는 다섯 장치

| 보호 장치 | A-1 OBDA | A-2 온톨로지 질의 제어·검증 | A-3 시맨틱 레이어 |
|---|---|---|---|
| **조인을 모델에서 가져옴** | 매핑이 속성을 조인으로 변환(어느 속성을 이을지는 LLM 작성) | SPARQL은 A-1과 동일, SQL은 LLM이 직접 작성 | 엔티티 선언(MetricFlow), 선언된 엣지(SPC) |
| **지표를 생성 대신 컴파일** | 없음 | 없음 | 정의가 한 곳에만 존재 |
| **원본 저장소 전수 실행** | 있음 | 있음 | 있음 |
| **실행 전 정적 제어·검사** | 없음 | NaVQA 활성 온톨로지 제한(생성 전), OBQC 정의역·치역 규칙(생성 후) | 구성 검증, SPC 정적 검사기 |
| **답하지 못하면 거절** | 없음 | OBQC '모름' 반환 | 범위 밖 질문 오류, SPC 거절 |

"실행은 됐는데 틀린 답"을 막으려면 거절이 필수이며, 평가 지표도 정답·오답·거절 세 숫자를 따로 집계해야 합니다. AWS 서비스들이 이 다섯 장치를 어디까지 구현했는지는 [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서 공식 문서와 코드로 확인합니다.

### 3단계(비정형 근거와 GraphRAG 연결): 경로 B가 들어오는 자리

테이블과 규칙만으로 닫히지 않는 질문(Q2의 메모 전용 정비업체, Q3의 고의·경주 약관 단서, Q4의 사기 수법 발견)은 문서 추출 그래프(경로 B, GraphRAG)로 넘어갑니다.

여기서 기억해야 할 실증 결론은 세 가지뿐입니다(Microsoft GraphRAG, LightRAG, HippoRAG 2, Zep/Graphiti와 비그래프 트리 대안 RAPTOR의 상세 알고리즘·수식·AWS 구현은 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 완결합니다).

1. **토큰 예산을 맞추면 격차가 크게 줄어듭니다.** Han 등(KDD 2026, Llama-3.1-70B 부록 C) 통제 실험에서 Community-GraphRAG는 벡터 RAG보다 토큰을 2.7~4.5배 더 읽어 유리했고, 벡터 RAG에 같은 토큰 예산을 주자 MultiHop-RAG 전체 정확도가 65.77에서 71.01로 뛰어 GraphRAG(71.17)와 거의 같아졌습니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)).
2. **질문 난이도와 판정자 편향을 구분해야 합니다.** GraphRAG-Bench(ICLR 2026) 소설 데이터셋에서 단순 사실 검색은 재순위 벡터 RAG가, 복합 추론은 HippoRAG 2가, 문맥 요약은 GraphRAG Local이 앞섰습니다([GraphRAG-Bench, 2026](https://arxiv.org/abs/2506.05690)). 한편 QMSum 요약 평가에서 A/B 제시 순서를 뒤집자 GPT-4o 판정자의 GraphRAG-Local 포괄성 승률이 0.97에서 0.12로 뒤집혔고 순서 평균은 0.54에 머물렀습니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)).
3. **집계와 빠짐없는 목록은 경로 B에 맡기지 않습니다.** 그래프 추출 누락(정답 엔티티 약 3분의 1 누락, [Han et al., 2026](https://arxiv.org/abs/2502.11371))과 LLM의 그래프 세기 한계(PaLM 62B 기준 어떤 텍스트 직렬화도 zero-shot 개수 세기 정확도 25% 미만, 노드 21.7%·간선 12.4%, [Talk like a Graph, 2023](https://arxiv.org/abs/2310.04560)) 때문에 경로 B는 "순위 기반 근거·후보 발굴"과 "정형 필터로 미리 좁힌 문서 요약"에만 써야 합니다.

### 정형(경로 A)과 비정형(경로 B)을 섞는 세 패턴

1. **질문 유형 라우팅:** 질문 의도를 분류해 통계·집계는 시맨틱 레이어·SQL로, 문서 종합은 그래프로 보냅니다([StructRAG, 2024](https://arxiv.org/abs/2410.08815); AWS의 개방형 온톨로지 에이전트 참조 구현인 COA(Cloud Ontology Agent)의 계층 라우터). 라우터 오분류가 곧바로 오답 경로로 이어지므로 라우터 정확도를 별도로 측정해야 합니다.
2. **한 질의 안의 연산 분리:** 필터와 집계는 SQL이, 텍스트 판독은 LLM이 맡습니다. SUQL([Stanford, 2023](https://arxiv.org/abs/2311.09818))은 다중 조건 식당 QA 정확도를 63.4% → 90.3%로 높였고, TAG([UC Berkeley & Stanford, 2024](https://arxiv.org/abs/2408.14717))는 BIRD 파생 80문항에서 정확 일치 0.55(text-to-SQL 0.17, 행 임베딩 RAG 0.00)를 기록했습니다(단, 0.55는 자동 플래너가 아니라 문항별 수동 파이프라인 결과입니다).
3. **문서에서 사실을 뽑아 테이블로 모은 뒤 SQL 집계:** SRAG([HKUST(GZ), 2025](https://arxiv.org/abs/2503.01346))는 다중 개체 사실을 표로 정리한 뒤 SQL을 돌려 [MEBench](https://arxiv.org/abs/2502.18993) 전체 88.9%(최강 기준선 GPT-4 RAG 전체 59.3%), 통계 질문 90.8%를 기록했습니다. (반면 [HybridRAG](https://arxiv.org/abs/2408.04948)는 벡터와 KG 텍스트 조각을 경로 B 안에서 합칠 뿐이므로 질의 시점 경계가 답변 뒤에 그대로 남습니다.)

## 8. 실전 설계 청사진과 결론: Q1~Q4 조합과 5단계 도입 순서

경로 A(검증된 정형 축)와 경로 B(비정형 그래프 검색)는 경쟁 관계가 아니라 상호 보완 관계입니다. 설계 원칙은 단순합니다. 확률적 경계를 최대한 앞단으로 밀어 올리고, 그 지점에서 LLM의 선택 범위를 좁히며, 질문 유형에 따라 두 경로를 조합합니다.

### 경로 A vs 경로 B 한눈에 비교하기

| 비교 기준 | 정형 데이터 질의 (경로 A: 카탈로그·시맨틱·온톨로지·매핑 KG) | 그래프 검색 (경로 B: 문서 추출 KG·GraphRAG) |
|---|---|---|
| **지식의 출처** | 사람이 설계·검증한 카탈로그, 지표, 온톨로지, 매핑 | LLM이 문서에서 추출한 엔티티, 간선, 요약 |
| **구축 시점 경계** | 없음(규칙 매핑) 또는 사람 검토 앞 | 구축의 맨 끝(재구축 시 결과 변동) |
| **질의 시점 경계** | 질의 직후(A-1·A-2) 또는 이름 선택 직후(A-3) | 최종 답변 작성 뒤 |
| **집계와 필터링** | 엔진의 정확한 전수 계산 | 취약(엔티티 누락 + LLM 세기 오류) |
| **다중 홉 관계** | 모델링된 테이블 경로의 빠짐없는 집합 | 문서 전용 연결의 순위 기반 후보 |
| **규칙 판정** | 결정적 SHACL·규칙 검사 | 근거 문단 검색(해석 판정은 LLM·사람) |
| **말뭉치 전체 요약** | 범위 밖 | 주 용도(정형 필터로 대상 선행 축소 필요) |
| **실패 양상** | 거절 또는 빈 결과(미매핑 조용한 실패 주의) | 일부 근거로 그럴듯하게 쓴 문장 |
| **평가 지표** | 실행 정확도 + 거절률 | 정답 F1 또는 순서 편향 보정 판정자 |

### 보험사 Q1~Q4 최종 청사진과 Q4 7단계 하이브리드 파이프라인

네 질문 가운데 단일 경로로 끝나는 것은 Q1뿐입니다. Q2, Q3, Q4는 모두 경로 A로 범위를 확정하고 경로 B로 문서 근거를 채웁니다.

| 질문 | 유형 | 최종 선택 경로 | 근거 |
|---|---|---|---|
| **Q1.** 지난 분기 지역별 지급 보험금 합계 | 집계 | A-3 시맨틱 레이어 컴파일 | LLM은 지표·차원 이름만 선택, 조인·그레인·합계는 엔진 고정 |
| **Q2.** 기준 청구(`CL00044`) 연관 청구(±365일) | 관계 | A-1 `graph/mapped` + 메모 엔티티 연결(`graph/extracted`) | 검증된 테이블 47건 + 출처 태그 메모 9건 = 56건(정밀도·미연결 건수 병기) |
| **Q3.** 보통약관 제4조 보상 대상 여부 | 규칙 판정 | SHACL-SPARQL(날짜) + 출처 SHACL(면허) + 경로 B 근거 → 사람(고의·경주) | 결정적 검사와 약관 해석 분리, 보류 사유 명시 |
| **Q4.** 올해 사기 의심 청구의 반복 수법 | 전체 요약 | SQL 필터(A) → 수법 발견(B) → 사람 승인 → LLM 라벨링 → 사람 감사 → SQL 집계(A) | 116건으로 먼저 좁히고 건수는 SQL로만 계산 |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Q4를 엔진, LLM, 사람 단계로 나눈 7단계 하이브리드 파이프라인. 질의 시점의 확률적 경계는 4단계(메모 라벨링) 뒤에 있고, 최종 건수는 감사된 라벨을 SQL로 집계합니다(합성 데이터 총 116건)">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Q4 7단계 하이브리드 흐름도. (1) SQL로 116건 필터링, (2) LLM이 후보 사기 수법 도출, (3) 사람이 SKOS 분류 승인, (4) LLM이 메모마다 라벨과 근거 인용문 부여(확률적 경계), (5) 사람이 라벨 감사, (6) SQL로 33·36·47건 집계, (7) 코드가 LLM 요약의 숫자와 인용문을 원본 행과 대조한다." />
</a>

1. **정형 필터(엔진):** 2026년 `fraud_suspect = true` 청구 116건을 SQL로 먼저 추립니다.
2. **후보 수법 발견(LLM):** 116건의 짧은 메모를 직접 읽거나 map-reduce로 후보 수법을 뽑습니다(필터링된 대상이 수만 건일 때만 전역 GraphRAG 적용).
3. **분류 승인(사람):** 승인된 수법 목록을 SKOS 개념 체계로 고정합니다.
4. **메모별 라벨링(LLM, 질의 시점 경계):** 승인 목록 중 하나와 원문 근거 문장을 붙입니다(불명확하거나 복수면 미분류).
5. **라벨 감사(사람):** 116건 전체(대규모는 층화 표본)를 감사하고 라벨 정확도를 함께 보고합니다.
6. **집계(SQL):** 감사된 라벨을 SQL `GROUP BY`로 결정적으로 셉니다.
7. **요약 + 코드 검증(LLM + 코드):** 최종 요약 문장의 숫자·수법 이름·인용문이 4·6단계 행과 일치하는지 코드로 대조합니다.

| 승인된 사기 수법 | SQL 건수 | 손해사정 메모 근거 인용 예시 |
|---|---|---|
| 고의 급제동 추돌 유도 | 33 | 급정거 직후 후방 추돌 발생, 상대 차량 탑승자 3명 동일 한방병원 동시 입원 |
| 부품 교체 과다 청구 | 36 | 입고 검수 사진의 손상 범위를 넘는 부품 교체가 견적서에 다수 포함됨 |
| 렌터카 대여 기간 부풀리기 | 47 | 정비 완료 후에도 대여 기간이 9일 더 청구됐고 렌터카와 정비업체 주소가 같음 |
| **합계** | 116 | *(합성 데이터는 청구당 1수법; 실무에서는 중복 라벨과 미분류 건수를 함께 대사)* |

*(참고: 고의 급제동 추돌 유도 33건은 제3자 보험사기 정황을 뜻하며, Q3에서 센 피보험자 고의 사고 면책 12건과는 별개입니다.)*

### 결론: 증명된 것, 증명되지 않은 것, 그리고 5단계 도입 순서

재현 가능하고 검증할 수 있는 에이전트 답변은 검증된 업무 의미와 앞단에 좁게 고정한 확률적 경계에서 나옵니다.

근거가 탄탄히 쌓인 영역은 경로 A입니다. (주요 수치가 Sequeda 손해보험 벤치마크와 SPC·OntologyBench 프리프린트 중심이고 운영 시맨틱 레이어의 독립 측정은 아직 부족하지만 방향은 일관됩니다.) 지표를 코드로 정의하고 LLM이 이름만 고르게 하면 숫자는 엔진이 재현 가능하게 계산하고, 검토된 R2RML 매핑은 테이블 관계를 빠짐없이 돌려주며, SHACL은 OWL이 열린 세계 때문에 지나치는 누락과 중복을 닫힌 세계에서 잡아냅니다.

반면 아직 증명되지 않았거나 주의해야 할 네 가지도 명확합니다.

1. **무검증 LLM 모델 생성:** OWL(CQ4OE)과 시맨틱 레이어 YAML(OntologyBench) 모두 사람 검증 없는 LLM 생성 모델이 정확도를 높인다는 근거가 없으며, 조인 오류가 있으면 오히려 성능을 깎아먹습니다.
2. **GraphRAG의 보편적 우위:** 검색 토큰을 맞추고 판정자 순서 편향을 보정하면 벡터 RAG와의 격차가 크게 줄어들어, GraphRAG는 시간·복합 멀티홉 추론과 요약 다양성 같은 특정 영역에서 강점이 남습니다.
3. **실무 라우터 정확도:** 질문을 경로 A와 B로 나누는 라우터의 실제 서비스 정확도를 공개 측정한 연구는 아직 부족합니다.
4. **한국어 추출 품질:** 영어 중심 벤치마크 탓에 한국어 문서에서는 직접 표본 검증과 엔티티 정규화 없이는 기대치를 낮게 잡아야 합니다.

실무 팀이 바로 적용할 수 있는 5단계 도입 순서는 다음과 같습니다.

1. **질문 수집과 평가 세트 구축:** 사내 질의 로그를 네 유형(Q1~Q4)으로 분류하고 사람이 정답을 확인한 평가 세트를 먼저 만듭니다.
2. **카탈로그·용어집 정비 + 집계부터 시맨틱 레이어 고정:** 핵심 테이블 설명·동의어·계보를 정리하고 집계 지표는 시맨틱 레이어로 선언해 재무 결산과 대사합니다.
3. **관계·규칙 판정은 CQ 기반 온톨로지 + SHACL:** 필요한 질문만큼만 CQ로 범위를 좁혀 온톨로지와 매핑을 만들고, CQ SPARQL 테스트와 SHACL을 CI 관문에 넣습니다.
4. **문서 관계·요약은 정형 필터 + 그래프 검색:** 경로 A로 대상을 먼저 좁힌 뒤 경로 B를 붙이고, 같은 토큰 예산의 벡터 RAG와 나란히 비교합니다.
5. **권한은 바깥 엔진에서 강제:** 카탈로그, OWL·SHACL, 시맨틱 레이어에는 행·열 권한 의미론이 없고 원시 SQL 도구나 쓰기 자격으로 우회할 수 있으므로, 접근 제어는 질문한 사용자의 신원을 기준으로 데이터베이스와 실행 엔진에서 강제합니다.

Cyc와 시맨틱 웹의 20년 교훈은 지금도 같습니다. 세상 전체를 한 번에 모델링하려 들면 끝나지 않습니다. 답해야 할 질문부터 정하고, 그 질문에 필요한 업무 의미만 네 영역에 나누어 검증하는 순서가 가장 안전하고 빠른 길입니다.

이제 이 네 영역이 실제 클라우드 서비스에서 어떻게 구현돼 있는지 확인할 차례입니다. [AI-Ready Data의 네 가지 축: AWS Glue·SageMaker Catalog부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html)에서는 AWS Glue 비즈니스 컨텍스트, Amazon SageMaker Catalog, Bedrock Knowledge Bases 정형 검색, COA, AWS Context의 내부 구조와 경계를 공식 문서와 고정 커밋 코드로 해부합니다. 또한 지식 그래프와 Graph DB 기초, GraphRAG 네 계열 알고리즘과 AWS 구현은 [지식 그래프와 GraphRAG 완전 가이드: Graph DB 기초부터 알고리즘, 통제 벤치마크, AWS 구현까지](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html)에서 이어서 다룹니다.

## 참고문헌

### 1. AI-Ready Data의 네 가지 축과 스키마만 준 LLM의 한계

- [A Benchmark to Understand the Role of Knowledge Graphs on Large Language Model's Accuracy for Question Answering on Enterprise SQL Databases](https://arxiv.org/abs/2311.07509) — data.world, 2023
- [Increasing the LLM Accuracy for Question Answering: Ontologies to the Rescue!](https://arxiv.org/abs/2405.11706) — data.world AI Lab, 2024
- [BEAVER: An Enterprise Benchmark for Text-to-SQL (v3)](https://arxiv.org/abs/2409.02038) — MIT, Harvard, TU Munich, Greenshoe, Intel, AWS AI, 2026
- [Text-to-SQL Benchmarks are Broken: An In-Depth Analysis of Annotation Errors](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf) — UIUC, CIDR 2026
- [An Agentic Approach to Metadata Reasoning (v3)](https://arxiv.org/abs/2604.20144) — Google, 2026
- [Lack of AI-Ready Data Puts AI Projects at Risk](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk) — Gartner, 2025
- [Gartner Says Lack of Semantics Causes Inaccurate AI Agents and Wasted Spending](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending) — Gartner, 2026
- [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/) — Open Data Contract Standard v3.1, Data quality
- [OpenLineage](https://openlineage.io/docs/spec/object-model/) — OpenLineage specification, Object model
- [Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html) — Data Mesh Principles and Logical Architecture

### 2. 아키텍처를 고르는 두 기준: 검증 여부와 확률적 경계

- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/) — W3C, 2012
- [A Methodology for Selecting and Composing Runtime Architecture Patterns for Production LLM Agents](https://arxiv.org/abs/2605.20173) — single-author preprint, 2026
- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — single-author preprint, 2026
- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. 첫 번째 축, 카탈로그와 용어집: 발견과 스키마 연결의 출발선

- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [Wretblad et al., 2024](https://arxiv.org/abs/2408.04691) — Synthetic SQL Column Descriptions and Their Impact on Text-to-SQL Performance

### 4. 두 번째 축, 시맨틱 레이어: Q1을 지표 컴파일로 고정하기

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
- [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175) — Summarizability in OLAP and Statistical Data Bases (SSDBM 1997)
- [Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149) — Semantic Layers for Reliable LLM-Powered Data Analytics
- [Pillai, 2026](https://arxiv.org/abs/2608.26157) — GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions
- [dbt, Validations](https://docs.getdbt.com/docs/build/validation) — dbt documentation, Validations
- [dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests) — dbt documentation, Data tests
- [Getting Started with Apache OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi) — Snowflake, 2026
- [dbt, Groups](https://docs.getdbt.com/docs/build/groups) — dbt documentation, Groups

### 5. 세 번째 축, 온톨로지와 SHACL: 개념 설계, 추론, 실무 검증

- [A Translation Approach to Portable Ontology Specifications](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf) — Stanford KSL, 1993
- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Data & Knowledge Engineering 25(1-2), 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Univ. of Oxford 외, 2012
- [SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/) — W3C, 2013
- [OWL 2 Web Ontology Language Profiles (Second Edition)](https://www.w3.org/TR/owl2-profiles/) — W3C, 2012
- [W3C SHACL](https://www.w3.org/TR/shacl/) — W3C, 2017
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013
- [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping) — W3C, 2013, Operator Mapping
- [W3C SWRL](https://www.w3.org/submission/SWRL/) — W3C Member Submission, 2004
- [SPARQL 1.2 RL](https://www.w3.org/TR/sparql12-rl/) — W3C, 2026
- [GraphDB Reasoning](https://graphdb.ontotext.com/documentation/11.2/reasoning.html) — Graphwise, 2026
- [RDFox Reasoning](https://docs.oxfordsemantic.tech/reasoning.html) — Oxford Semantic Technologies, 2026
- [Ontop Guide](https://ontop-vkg.org/guide/) — Free Univ. of Bozen-Bolzano, Ontopic, 2026
- [RDF 1.2 Concepts and Abstract Data Model](https://www.w3.org/TR/rdf12-concepts/) — W3C, 2026
- [SHACL 1.2 Core](https://www.w3.org/TR/shacl12-core/) — W3C, 2026
- [FIBO](https://github.com/edmcouncil/fibo) — EDM Council, 2026
- [ISO/IEC 21838-2:2021 (BFO)](https://www.iso.org/standard/74572.html) — ISO/IEC, 2021
- [ISO/IEC 21838-3:2023 (DOLCE)](https://www.iso.org/standard/78927.html) — ISO/IEC, 2023
- [Cyc](https://en.wikipedia.org/wiki/Cyc) — Wikipedia
- [A Review of the Semantic Web Field](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/) — Kansas State Univ., 2021
- [Methodology for the Design and Evaluation of Ontologies](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) — Univ. of Toronto, 1995
- [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) — Unit Tests for Ontologies (OTM 2006 Workshops)
- [NeOn Methodology for Building Ontology Networks](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) — Universidad Politécnica de Madrid, 2009
- [eXtreme Design with Content Ontology Design Patterns](https://ceur-ws.org/Vol-516/pap21.pdf) — ISTC-CNR, Jönköping Univ., 2009
- [LOT: Linked Open Terms](https://lot.linkeddata.es/) — Universidad Politécnica de Madrid, 2022
- [Engineering Ontologies with Patterns: The eXtreme Design Methodology](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf) — Linköping Univ., Jönköping Univ., ISTC-CNR, 2016
- [Ontology Design Patterns for Semantic Web Content](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf) — ISTC-CNR, 2005
- [An Overview of OntoClean](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf) — ISTC-CNR, IBM Watson Research, 2004
- [OOPS! (OntOlogy Pitfall Scanner!)](https://www.semantic-web-journal.net/system/files/swj989.pdf) — Universidad Politécnica de Madrid
- [OOPS! Pitfall Catalogue](https://oops.linkeddata.es/catalogue.jsp) — Universidad Politécnica de Madrid
- [CQ4OE](https://arxiv.org/abs/2609.26029) — Universidad Politécnica de Madrid, 2026
- [MASEO README](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md) — MASEO repository README (commit d2b2aa3)
- [Ontology Generation using Large Language Models](https://arxiv.org/abs/2503.05388) — Univ. of Bologna, ISTC-CNR, Linköping Univ., 2025
- [A Comparative Study of Competency Question Elicitation Methods from Ontology Requirements](https://arxiv.org/abs/2507.02989) — Taibah Univ., Univ. of Liverpool, 2026
- [Large Language Models Assisting Ontology Evaluation](https://arxiv.org/abs/2507.14552) — Linköping Univ., Univ. of Bologna 외, 2025

### 6. 네 번째 축, 지식 그래프: 테이블 매핑과 문서 추출의 갈림길

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al., ACM Computing Surveys, 2021
- [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) — W3C, 2026
- [ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html) — Information technology, Database languages, GQL
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO, 2023
- [Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview) — Google Cloud, checked 2026-12-14
- [R2RML: RDB to RDF Mapping Language](https://www.w3.org/TR/r2rml/) — W3C, 2012
- [RML-Core](https://kg-construct.github.io/rml-core/spec/docs/) — W3C KG-Construct Community Group, 2026
- [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://arxiv.org/abs/2404.03868) — NUS, EMNLP 2024
- [KGGen: Extracting Knowledge Graphs from Plain Text with Language Models](https://arxiv.org/abs/2502.09956) — Stanford, University of Toronto, FAR AI, NeurIPS 2025
- [Are Large Language Models Effective Knowledge Graph Constructors? (v2)](https://arxiv.org/abs/2510.11297) — A*STAR et al., 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Michigan State University et al., KDD 2026
- [Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049) — A Theory for Record Linkage
- [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167) — A Survey of Blocking and Filtering Techniques for Entity Resolution
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — WU Vienna, The Open University et al., IP&M 2025
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) — Zep AI, 2025
- [What is a Semantic Layer?](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/) — Enterprise Knowledge, checked 2026-12-14
- [Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering](https://arxiv.org/abs/2404.17723) — LinkedIn, SIGIR 2024

### 7. 네 가지 축을 거치는 질문의 흐름: 탐색에서 실행·검증까지

- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Southeast University, Free University of Bozen-Bolzano, Hohai University, IJCAI 2026
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Sapienza University of Rome, Free University of Bozen-Bolzano, JAR 2007
- [Exponential Lower Bounds and Separation for Query Rewriting](https://arxiv.org/abs/1202.4193) — Kikot, Kontchakov, Podolskii & Zakharyaschev, 2012
- [The Price of Query Rewriting in Ontology-Based Data Access](https://doi.org/10.1016/j.artint.2014.04.004) — Gottlob et al., Artificial Intelligence, 2014
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [The DL-Lite Family and Relations](https://arxiv.org/abs/1401.3487) — Free University of Bozen-Bolzano, Birkbeck et al., JAIR 2009
- [SQL's Three-Valued Logic and Certain Answers](https://doi.org/10.4230/LIPIcs.ICDT.2015.1) — Libkin, ICDT 2015
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiamen University, Hong Kong Polytechnic University, ICLR 2026
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023
- [StructRAG: Boosting Knowledge Intensive Reasoning of LLMs via Inference-time Hybrid Information Structurization](https://arxiv.org/abs/2410.08815) — ISCAS, Alibaba, 2024
- [Liu et al., 2023](https://arxiv.org/abs/2311.09818) — SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models
- [Text2SQL is Not Enough: Unifying AI and Databases with TAG](https://arxiv.org/abs/2408.14717) — UC Berkeley, Stanford University, 2024
- [MEBench: Benchmarking Large Language Models for Cross-Document Multi-Entity Question Answering](https://arxiv.org/abs/2502.18993) — HKUST(GZ), China Mobile, 2025
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
- [Sarmah et al., 2024](https://arxiv.org/abs/2408.04948) — HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction
