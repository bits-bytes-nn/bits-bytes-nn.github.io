---
layout: post
title: "온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법 (파트 1)"
seo_title: "온톨로지·지식 그래프·GraphRAG·시맨틱 레이어: 이론과 방법 (파트 1)"
description: >-
  온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어의 차이와 동작 원리를 자동차 보험 예제로
  단계별로 풀어냅니다. 검증 여부와 확률적 경계라는 두 기준으로 실무 선택 원칙을 정리합니다.
date: 2026-07-27 12:00:00
modified: 2026-12-16
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Ontology", "Knowledge-Graph", "GraphRAG", "Semantic-Layer", "Retrieval-Augmented-Generation", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: ko
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*공개(Disclosure): 글쓴이는 AWS(Amazon Web Services)에 소속돼 있습니다. 이 글의 해석과 평가는 개인 의견이며 AWS의 공식 입장이 아닙니다. 2026년 7월에 게시한 글을 2026년 12월에 전면 개정했고, AWS 구현은 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서 따로 다룹니다.*

## TL;DR

- 기업 데이터에 AI 에이전트를 붙일 때 가장 자주 막히는 지점은 모델 성능보다 업무 의미의 부재입니다. 데이터베이스 스키마에는 테이블과 열 이름만 있을 뿐, 어떤 코드가 무엇을 뜻하고 어떤 테이블을 어떻게 합쳐야 하는지 적혀 있지 않습니다.
- 흔히 함께 거론되는 네 가지 개념은 각자 맡는 일이 다릅니다. 온톨로지는 업무 개념과 논리 규칙의 사전, 지식 그래프는 개체와 관계를 실로 이은 데이터망, 시맨틱 레이어는 합의된 지표와 조인을 SQL로 계산하는 계산기, GraphRAG는 문서에서 뽑은 그래프를 길잡이 삼아 근거 문단을 찾는 검색 기법입니다.
- 실무에서 아키텍처를 고를 때는 두 가지 질문을 던지면 기준이 선명해집니다. 첫째, 그 지식을 사람이나 실행 가능한 검사가 검증했는가입니다. 둘째, LLM의 판단이 결과를 바꿀 수 있는 마지막 지점(확률적 경계)이 구축 시점과 질의 시점에 각각 어디에 놓이고, 그 지점에서 LLM이 결정하는 범위가 얼마나 넓은가입니다.
- 정확한 숫자와 목록이 필요한 질문은 검증된 모델(시맨틱 레이어·매핑 지식 그래프) 위에서 엔진이 계산하고 LLM은 개념 선택만 맡아야 재현과 검증이 쉽습니다. 반면 문서에만 남아 있는 관계나 말뭉치 전체 요약에는 그래프 검색(GraphRAG)을 쓰되, 정형 필터로 탐색 범위를 먼저 좁혀야 비용과 오류를 줄일 수 있습니다.
- 온톨로지 표준 OWL은 기록되지 않은 사실을 "알 수 없음"으로 취급하는 열린 세계 가정을 따르므로 데이터 누락이나 중복을 오류로 잡지 못합니다. 무결성 검사는 닫힌 세계 언어 SHACL이 맡아야 하며, LLM이 만든 온톨로지나 시맨틱 모델도 기계 검사와 사람 검토를 통과해야 검증된 지식이 됩니다.

*읽는 길잡이: 처음 접하는 분이라면 1~2장에서 네 개념의 차이와 두 기준(검증 여부·확률적 경계)을 먼저 익힌 뒤, 5장의 '비정형 데이터의 시맨틱 레이어', 6장의 정형 질의 세 경로 표와 '정확도를 지키는 다섯 장치', 9장의 설계 기준과 결론으로 이어서 읽어도 전체 그림이 잡힙니다. 기술 논리(DL) 기호, 가상 지식 그래프의 SQL 재작성, GraphRAG의 알고리즘 수식은 각 방식의 내부 원리가 궁금할 때 돌아와 차근차근 확인하면 됩니다.*

## 1. 왜 지금 이 네 가지 개념을 함께 알아야 하는가

LLM에게 사내 데이터베이스 스키마를 통째로 주고 "지난 분기 지역별 지급 보험금 합계를 구해 줘"라고 물으면 어떤 일이 벌어질까요. 문법적으로 멀쩡한 SQL이 나오지만, 실제 재무팀이 결산한 숫자와는 전혀 다른 결과가 나오는 경우가 허다합니다. 모델이 SQL 문법을 몰라서가 아니라, 회사 안에서 합의된 업무 의미(business semantics)가 테이블 스키마에 적혀 있지 않기 때문입니다.

온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어가 요즘 AI 에이전트 논의에서 한꺼번에 등장하는 이유도 바로 이 빈칸을 메우기 위해서입니다. 먼저 구체적인 자동차 보험사 예제로 문제의 모습을 보고, 네 개념이 각각 무엇을 해결하는지 한눈에 정리하겠습니다.

### 스키마만 받은 에이전트가 헤매는 이유와 보험 예제

이 글 전체에서는 가상의 자동차 보험사를 예제로 사용합니다. 테이블, 데이터, 약관, 손해사정 메모와 그 위에서 실행한 질의 결과는 모두 설명을 위해 만든 합성 데이터이며 이후로는 따로 밝히지 않습니다. 이 보험사의 정형 데이터는 다음 여덟 개 테이블에 담겨 있습니다.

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

여기에 비정형 문서도 세 종류가 있습니다. 보통약관(제1~5조), 손해사정 메모, 사고 보고서입니다. 보통약관 제4조는 보상하지 않는 손해(면책 사유)로 고의 사고, 무면허 운전, 경주·시험 운전, 보험기간 밖의 사고 네 가지를 듭니다. 또 일부 청구는 정비업체 코드(`shop_id`)가 테이블에서 비어 있고, "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술함."처럼 손해사정 메모에만 적혀 있습니다.

이제 위 여덟 테이블의 DDL(테이블 정의문)만 받은 에이전트에게 "지난 분기 지역별 지급 보험금 합계"를 물어봅시다. 에이전트는 순식간에 네 가지 갈림길에 섭니다.

1. **어느 금액을 더할까?** 실제 지급액(`payment.paid_amount`)과 고객이 청구한 금액(`claim.claimed_amount`) 중 어느 열이 '지급 보험금'인지 스키마만 봐서는 알 수 없습니다.
2. **어느 지역으로 묶을까?** 사고 지역(`claim.loss_region`), 고객 거주 지역(`customer.region`), 정비업체 지역(`repair_shop.region`), 대리점 지역(`agent.branch_region`) 네 후보가 모두 '지역'처럼 보입니다.
3. **분기를 어느 날짜로 자를까?** 지급일(`payment.paid_date`) 기준인지 사고일(`claim.loss_date`) 기준인지에 따라 분기 경계에 걸친 건수가 바뀝니다.
4. **어떤 상태만 셀까?** `claim.status`에 들어 있는 `'지급완료'`, `'심사중'`, `'부지급'` 가운데 무엇을 포함할지도 회사 규칙에 따라 다릅니다.

에이전트가 마주하는 업무 질문은 이처럼 단순한 숫자 합계만 있지 않습니다. 원하는 답의 형태에 따라 크게 네 유형으로 나눌 수 있으며, 유형마다 정답의 조건이 달라집니다.

| 유형 | 보험 예제 질문 | 정답이 갖춰야 할 조건 |
|---|---|---|
| **집계** | Q1. 지난 분기 지역별 지급 보험금 합계는? | 합의된 정의대로 모든 행을 빠짐없이 센 정확한 숫자 |
| **관계** | Q2. 기준 청구(`CL00044`)와 정비업체·손해사정인이 모두 같고, 접수일(`report_date`) 차이가 365일 이내(앞뒤 모두)인 다른 청구는? | 조건을 만족하는 청구의 빠짐없는 목록(집합) |
| **규칙 판정** | Q3. 이 사고는 보통약관상 보상 대상인가? | 약관 조항과 사실 근거를 함께 제시하는 판정 |
| **전체 요약** | Q4. 올해 사기 의심 청구에서 반복되는 수법은? | 수많은 메모에 흩어진 패턴을 묶어 정리한 요약 |

네 질문을 나란히 보면 성격 차이가 또렷합니다. Q1은 계산된 숫자가 재무 결산과 일치하는지 곧바로 채점할 수 있습니다. 반면 Q4는 애초에 어떤 수법이 존재하는지부터 메모를 읽고 찾아야 하므로 미리 정해진 정답 집합이 없습니다. 찾아낸 수법 목록을 사람이 승인한 뒤에야 수법별 건수를 셀 수 있고, 그 건수도 메모마다 붙인 라벨의 정확도에 좌우됩니다. Q2와 Q3는 그 중간에 있습니다. Q2는 테이블에 기록된 연결은 빠짐없이 구할 수 있지만 메모에만 남은 연결은 문서를 읽어야 하고, Q3는 날짜 비교처럼 규칙으로 딱 떨어지는 조건과 약관 문장을 해석해야 하는 조건이 섞여 있습니다.

### 온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어 한눈에 구분하기

이제 이 글의 제목에 나온 네 개념(그리고 바탕이 되는 카탈로그·용어집)이 앞의 보험 예제에서 각각 어떤 역할을 맡는지 먼저 쉬운 비유로 구분해 보겠습니다.

| 개념 | 쉬운 비유 | 실제로 하는 일 | 보험 예제에서 맡는 역할 |
|---|---|---|---|
| **온톨로지(Ontology)** | 업무 사전 + 논리 규칙집 | 업무 개념(클래스), 개념 간 관계(속성), 지켜야 할 논리 규칙(공리)을 기계가 읽는 언어로 정의 | "모든 청구는 계약에 속한다", "청구의 계약자가 곧 청구인이다" 같은 개념과 규칙 정의 |
| **지식 그래프(Knowledge Graph)** | 개체와 관계를 실로 이은 관계망 | 실제 개별 데이터(노드)와 그 사이의 연결(간선)을 그래프 형태로 저장·조회 | `청구 CL00044` →(입고)→ `대성모터스 7호점`, `청구 CL00044` →(담당)→ `손해사정인 AJ03` 같은 사실 연결망 |
| **시맨틱 레이어(Semantic Layer)** | 합의된 지표 계산기 | 웨어하우스 테이블 위에 지표·차원·조인 경로를 선언해 두고, 요청이 오면 정해진 SQL로 컴파일 | "지급 보험금 합계 = `payment.paid_amount`의 합, 기준 지역 = `claim.loss_region`"을 코드로 고정 |
| **GraphRAG** | 그래프 길잡이를 단 문서 검색법 | 비정형 문서에서 LLM으로 엔티티·관계 그래프(또는 요약 트리)를 미리 만들어 두고, 질문 시 관련 근거를 찾아 답을 생성 | 손해사정 메모 1,000건에서 비슷한 수법이나 숨은 연관 관계를 찾아 요약·후보 제시 |
| **카탈로그·용어집(Catalog & Glossary)** | 도서관 목록 + 사내 동의어 사전 | 어떤 테이블이 어디 있고 누가 관리하는지, 부서마다 다르게 부르는 용어가 어떤 열을 가리키는지 정리 | "지급 보험금 = 보험금 지급액 = `paid_amount`"를 묶어 다른 세 층이 올바른 테이블을 찾게 지원 |

여기서 한 가지 미리 구분해 둘 점이 있습니다. 지식 그래프는 만드는 방식에 따라 성격이 완전히 다른 두 종류로 나뉩니다. 첫째는 데이터베이스 테이블의 행을 규칙(매핑)으로 옮겨 만든 매핑 지식 그래프이고, 둘째는 손해사정 메모 같은 문서에서 LLM이 개체와 관계를 뽑아 만든 문서 추출 지식 그래프입니다. GraphRAG는 주로 두 번째(문서 추출 그래프) 위에서 동작하는 검색 기법을 가리킵니다. 이름은 모두 '지식 그래프'지만 신뢰도와 검증 방법이 전혀 다르므로, 이 글에서는 끝까지 둘을 분리해서 다룹니다.

### 실증 근거: 스키마만 준 LLM은 실제 기업 데이터에서 얼마나 틀릴까

"요즘 모델이 좋아졌는데 스키마만 잘 줘도 알아서 SQL을 짜지 않을까?"라는 의문이 들 수 있습니다. 최근 3년간 나온 실증 연구들은 스키마만으로는 한계가 뚜렷하다는 점을 구체적인 숫자로 보여 줍니다.

#### 1) 16.7% vs 54.2%: 매핑 파일 안에 숨어 있던 업무 의미

데이터 카탈로그 기업 data.world 연구진은 2023년 바로 이 글과 같은 손해보험 도메인으로 실험했습니다([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). OMG(Object Management Group)의 손해보험 표준 모델에서 청구·지급·준비금·담보·계약·계약 당사자 역할 등 13개 테이블을 가져와 질문 43개(단순 조회 vs 집계·지표, 테이블 4개 이하 vs 5개 이상)를 GPT-4에게 물었습니다.

비교 조건은 두 가지였습니다.
- **SQL 경로**: GPT-4에 테이블 정의문(DDL)과 질문만 주고 SQL을 생성하게 했습니다.
- **지식 그래프(SPARQL) 경로**: 같은 모델에 OWL 온톨로지(개념과 관계의 이름·연결 규칙)와 질문을 주고 그래프 질의어인 SPARQL을 생성하게 한 뒤, data.world의 가상화 엔진이 이를 SQL로 바꿔 실행했습니다.

결과는 실행 정확도 기준 SQL 16.7%, SPARQL 54.2%였습니다. 특히 테이블 5개 이상을 조인해야 하는 복잡한 질문에서는 SQL이 단 한 문제도 맞히지 못했지만(0%), SPARQL은 단순 조회 35.7%와 지표·집계 38.5%를 기록했습니다.

왜 이렇게 큰 차이가 났을까요. 비밀은 가상화 엔진 뒤에 숨어 있던 R2RML 매핑 파일에 있었습니다. R2RML(W3C, 2012)은 관계형 테이블의 행과 열을 그래프의 개념·관계로 번역해 주는 규칙 언어입니다. 예를 들어 논문 부록에서 '대리점(`Agent`)'이라는 개념을 정의한 매핑 규칙을 보면, 대리점은 별도 테이블이 아니라 계약 당사자 역할 테이블에서 역할 코드가 `'AG'`인 행만 걸러낸 결과입니다.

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

이 코드가 하는 일은 단순합니다. `agreement_party_role`과 `policy`를 조인해 `party_role_code = 'AG'`인 행을 꺼낸 뒤, 각 행을 `Agent`라는 개념으로 묶어 둡니다. 이런 SQL 매핑이 부록에 총 17개 들어 있었습니다. SPARQL 쪽 모델은 `Agent`라는 이름만 고르면 엔진이 이 조인과 `'AG'` 필터를 자동으로 붙여 주었습니다. 반면 DDL만 받은 SQL 쪽 모델은 코드 값 `'AG'`가 스키마에 아예 적혀 있지 않으니 스스로 추측할 수밖에 없었습니다. 실제로 SQL 오류의 대부분은 없는 열 이름, 틀린 필터 값, 잘못된 조인이었습니다.

저자들도 SPARQL 쪽에 필요한 맥락이 이미 담겨 있다는 반론이 가능하다고 인정하며, 정확도의 핵심은 맥락 제공이라고 정리했습니다. 다만 DDL 쪽에 같은 매핑 정보를 텍스트로 준 절제 비교(ablation)는 논문에 없으므로, 이 결과를 질의 언어 자체의 우열로 보기보다 업무 의미를 한쪽에 미리 구조화해 제공한 효과로 읽는 해석이 타당합니다.

같은 팀은 2024년 후속 연구에서 LLM이 만든 SPARQL을 온톨로지 규칙 검사기(OBQC, Ontology-based Query Check)로 결정적으로 검사하고, 틀리면 최대 세 번까지 고치게 했습니다([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). 세 번 안에 못 고치면 아예 실행하지 않고 '모름'으로 답하게 하자 정확도가 72.55%('모름' 8%, 오답 19.44%)까지 올랐습니다. 다만 주의할 점이 있습니다. 2024년 실험에서 검사 없이 첫 시도에 맞힌 비율은 54.2%가 아니라 42.88%였고, 논문도 개선 폭(+29.67%포인트)을 42.88% 기준으로 계산했습니다. 같은 GPT-4 zero-shot 설정이라도 실행 시점에 따라 11%포인트 이상 흔들릴 수 있다는 뜻입니다.

#### 2) 실제 기업 웨어하우스에서는 10%대: BEAVER와 공개 벤치마크의 함정

13개 테이블에 몇 행씩만 넣은 실험은 실제 기업 환경보다 훨씬 단출합니다. MIT, Harvard, TU Munich, Intel, AWS AI 등이 만든 BEAVER v3(2026-05-13 공개)는 대학 IT 부서, 연구실 컴퓨팅 클러스터, 기숙사 운영 웨어하우스 등 실제 비공개 기업 웨어하우스 세 곳에서 질문-SQL 9,128쌍(실제 로그·보고서 254쌍 + 전문가 검증 템플릿 합성)을 모았습니다([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). 데이터베이스당 평균 테이블 수는 101.5개입니다.

결과는 냉정했습니다.
- GPT-5.2 기반 에이전트의 실행 정확도는 10.8%, 전체 최고 기록인 ReFoRCE + Claude 4.5 Sonnet 조합도 11.4%에 머물렀습니다. 같은 방법이 공개 벤치마크 Spider 2.0에서는 62.9%를 기록했는데도 실제 웨어하우스에서는 6분의 1 수준으로 떨어졌습니다.
- 심지어 필요한 테이블, 조인 키, 열, 도메인 지식, 질문 분해를 정답 힌트로 모두 주어도 GPT-5.2 에이전트는 30.1%였습니다.
- ReFoRCE의 세부 점수를 뜯어보면 테이블 고르기(70.1%)나 열 고르기(61.6%)보다 조인 키 찾기(35.5%)와 도메인 지식 적용(20.4%)이 훨씬 낮았습니다. 실제 기업 DB에서는 외래 키가 명시적으로 선언되지 않고 암묵적으로 쓰이는 경우가 많기 때문입니다. (단, 스키마 전체가 프롬프트에 다 들어가지 않아 임베딩 검색으로 추린 상위 테이블만 받았다는 실험 조건은 함께 고려해야 합니다.)

그렇다면 공개 벤치마크 리더보드의 80~90%대 점수는 어떻게 봐야 할까요. UIUC 연구진은 CIDR 2026 논문에서 BIRD Mini-Dev의 52.8%, Spider 2.0-Snow 공개 정답 121문제의 66.1%에 주석 오류가 있다고 보고했습니다([Jin et al., 2026](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf)). 주석자 본인도 업무 의미를 오해해 정답 SQL을 틀리게 쓴 사례가 포함돼 있었습니다. BIRD Dev 100문제의 오류를 바로잡자 상위 에이전트 다섯 개의 순위가 최대 세 계단까지 뒤바뀌었습니다. 공개 리더보드 점수를 사내 데이터 기대치로 그대로 옮겨서는 안 됩니다.

SQL을 쓰기 전 단계인 테이블 고르기도 만만치 않습니다. Google 연구진의 Metadata Reasoner(v3, 2026-10-22)는 단순 검색으로 후보 테이블을 받은 뒤, 에이전트가 계보(lineage)·품질 지표·사용 패턴·용어집·온톨로지를 직접 조회하며 후보를 좁혀 나가는 방식을 제안했습니다([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)). 실제 데이터 레이크 기반 KramaBench에서 평균 F1 88.63%로 가장 강한 기준선(Agentic SQL)보다 10.73%포인트 높았습니다. 공유 키가 있더라도 고객 테이블을 주문과 이을지 반품과 이을지는 결국 관계의 업무 의도를 따져야 알 수 있습니다.

#### 3) 'AI-ready 데이터'는 결국 무엇을 뜻하는가

업계에서 자주 쓰는 'AI-ready 데이터'는 막연히 "깨끗한 데이터"를 뜻하지 않습니다. Gartner는 2025년 보도자료에서 AI-ready 데이터가 특정 용도를 대표하고 그 용도에 필요한 패턴·오류·이상값까지 담아야 하며 준비 상태를 메타데이터로 입증해야 한다고 정의했고([Gartner, 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)), 2026년 5월에는 전통적 스키마 모델만으로는 업무 맥락과 데이터 의미가 빠져 있어 에이전틱 AI에 부족하다고 초점을 의미로 옮겼습니다([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)). 두 보도자료의 "60% 프로젝트 중단"이나 정확도·비용 개선 수치는 실측이 아닌 예측이므로 수치 자체보다 문제 정의에 주목하면 됩니다.

데이터의 준비 상태를 메타데이터로 남기는 개방 표준은 이미 여럿 나와 있습니다. 데이터 계약의 품질 규칙을 정의하는 ODCS(Open Data Contract Standard, [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)), 작업의 입출력 계보를 기록하는 OpenLineage([OpenLineage](https://openlineage.io/docs/spec/object-model/)), 소유 도메인이 이해·신뢰할 수 있는 형태로 데이터를 제공하라는 데이터 메시의 데이터 제품 원칙([Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html))이 대표적입니다.

흔히 말하는 analytics-ready, ML-ready, AI-ready의 구분은 표준 기구가 정한 용어가 아니라, 업무 맥락이 분석가 머릿속(analytics)에 있는지, 피처 정의(ML)에 있는지, 데이터 옆에 기계가 읽는 형태(AI)로 붙어 있는지를 설명하는 틀입니다. 이 글에서는 AI-ready 데이터를 "정해 둔 업무 질문에 답하는 데 필요한 업무 의미가 기계가 읽을 수 있는 형태로 데이터 옆에 정의되고 검증된 데이터"로 규정하고 논의를 이어 갑니다.

## 2. 아키텍처를 고르는 두 기준: 검증 여부와 확률적 경계

에이전트에 업무 의미를 넣어 주는 방법은 온톨로지, 지식 그래프, 시맨틱 레이어, GraphRAG, 카탈로그까지 다양합니다. 제품 이름이나 유행어를 외우기보다, 단 두 가지 질문으로 모든 구성 요소를 분류하면 어떤 조합을 골라야 할지 훨씬 또렷해집니다.

1. **검증 여부:** 그 지식은 사람이나 실행 가능한 검사가 참이라고 확인했는가, 아니면 LLM이 추출한 초안을 그대로 쓰는가?
2. **확률적 경계(stochastic boundary):** LLM이 결과를 좌우하는 마지막 판단이 어디서 끝나고, 그 지점에서 LLM이 결정하는 자유도가 얼마나 넓은가?

먼저 보험 예제의 Q1("지난 분기 지역별 지급 보험금 합계")을 두 가지 방식으로 풀어 보면서 이 두 기준이 실무에서 어떤 차이를 만드는지 감을 잡아 보겠습니다.

### Q1으로 체감하는 두 기준의 차이

- **방식 1 (DDL만 주는 text-to-SQL):** LLM이 질문과 테이블 스키마를 보고 SQL 문장 전체를 처음부터 끝까지 작성합니다. 어떤 금액 열을 더할지, 어느 지역 열을 쓸지, `payment`와 `claim`을 어떻게 조인할지, 어떤 `status`를 거를지가 모두 LLM의 판단에 달렸습니다. 데이터베이스는 그 SQL을 받아 실행할 뿐입니다.
- **방식 2 (시맨틱 레이어):** 데이터 팀이 미리 "지급 보험금 합계(`total_paid_amount`) = `payment.paid_amount` 합계", "사고 지역(`claim__loss_region`) = `claim.loss_region`"과 조인 규칙을 코드로 정의해 검증해 둡니다. 질문이 오면 LLM은 미리 등록된 목록에서 지표 이름과 차원 이름만 고르고, 실제 SQL은 시맨틱 레이어 엔진이 정의대로 결정적으로 생성합니다. ('지난 분기'처럼 상대 기간 이름이 레이어에 있으면 선택만 하면 되고, 없으면 날짜 범위 조건만 LLM이 적습니다.)

두 방식의 차이는 명확합니다. text-to-SQL에서는 LLM의 판단이 SQL을 완성한 뒤에 끝나지만, 시맨틱 레이어에서는 SQL을 만들기 전에 끝납니다. 설령 엔진이 돌려준 지역별 합계 일곱 행을 보고 LLM이 최종 답변 문장을 매끄럽게 다듬더라도, 원본 행을 답변과 함께 반환하고 문장 속 숫자를 코드로 대조하면 LLM이 숫자를 바꿀 여지는 사라집니다.

### 첫 번째 기준: 검증된 지식 vs 검증되지 않은 추출

검증된 지식은 사람이 참이라고 보증했거나, 실제 데이터를 대상으로 실행하는 검사에서 참·거짓이 판정되는 지식입니다. 업무 담당자가 직접 설계했거나 LLM이 만든 초안을 사람이 검토해 승인한 모델이 전자이고, 테이블의 사고일과 계약 기간을 비교해 판정하는 보험기간 조건이 후자입니다.

반대로 검증되지 않은 추출은 LLM이 문서나 테이블에서 뽑아낸 결과를 사람 검토 없이 그대로 질의 대상으로 쓰는 지식입니다. 누가 초안을 만들었느냐가 아니라 검증을 통과했느냐가 기준이므로, LLM이 만든 초안이라도 사람이 검토해 승인하면 검증된 지식이 됩니다. 주의할 점은 형식 검사(예: SHACL 셰이프)가 "문법과 필수 항목이 빠지지 않았다"는 일관성만 확인할 뿐 "추출된 사실이 실제로 참이다"까지 보증하지는 않는다는 점입니다. 메모에서 뽑은 "무면허 여부"에 출처 문서가 달려 형식 검사를 통과했더라도, 사람이 원문과 대조하기 전에는 검증되지 않은 추출입니다.

이 기준의 중요성은 실험에서도 확인됩니다. HKUST와 홍콩침례대학 연구진의 프리프린트 OntologyBench(2026-12)에서는 테이블과 업무 개념을 YAML로 적은 시맨틱 모델을 사람이 검증해 제공하자 문제 풀이 에이전트의 정확도가 원본 데이터만 줄 때보다 8.2~13.2점 올랐습니다. 반면 에이전트가 스스로 만든 미검증 모델을 썼을 때는 통계적으로 유의한 향상이 한 번도 없었습니다([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). 다만 검증된 모델의 초안은 질문까지 보고 만들었으므로 정보량 차이도 일부 함께 반영돼 있습니다.

### 두 번째 기준: 확률적 경계(구축 시점과 질의 시점)

LLM은 같은 질문을 넣어도 표현이나 판단이 달라질 수 있는 확률적 모델입니다. 확률적 경계란 LLM의 판단이 최종 결과(숫자, 목록, 판정, 근거)를 바꿀 수 있는 마지막 지점을 뜻합니다. 이 경계를 지나고 나면 같은 입력에 항상 같은 결과를 내는 결정적 코드나, 이력이 남는 사람의 승인만 결과를 다룹니다. (사람의 승인은 다시 실행해 자동 재현할 수는 없으므로 승인된 결과물 버전을 그대로 보관해야 합니다.)

실무에서는 이 경계를 두 시점으로 나누어 봐야 합니다.

- **구축 시점 경계:** 지식을 미리 만들어 저장하는 과정에서 LLM이 마지막으로 개입하는 지점입니다. 이 경계의 위치에 따라 원본이 바뀌어 다시 구축했을 때 같은 결과가 나오는지 결정됩니다.
- **질의 시점 경계:** 사용자가 질문했을 때 LLM이 답의 숫자·목록·판정·근거를 마지막으로 바꿀 수 있는 지점입니다. 같은 질문을 다시 던졌을 때 재현되는지, 답이 틀렸을 때 어느 단계부터 디버깅할지가 이 경계에 따라 달라집니다.

한 가지 더 살펴야 할 요소가 있습니다. 경계의 위치가 같더라도, 그 지점에서 LLM이 결정하는 자유도(범위)가 얼마나 넓은가입니다. 예를 들어 온톨로지 매핑 위에서 LLM이 SPARQL을 작성하고 엔진이 SQL로 바꾸는 방식(OBDA)과 시맨틱 레이어는 둘 다 경계가 SQL 생성 앞에 있습니다. 하지만 OBDA에서 LLM은 조인과 필터를 포함한 자유 질의를 직접 작성하는 반면, 시맨틱 레이어에서 LLM은 관리되는 목록에서 이름 몇 개만 고릅니다. 경계 위치가 같다면 LLM의 선택 범위가 좁을수록 오류가 적고 원인 추적도 쉽습니다. (뒤에서 보는 벤치마크는 시스템 전체 비교라서 범위의 효과만 단독으로 분리해 측정한 결과는 아닙니다.)

구축 단계에도 같은 기준이 그대로 적용됩니다.
- 테이블의 외래 키를 읽어 코드로 매핑을 생성하면(W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/), 2012) 구축 시점 경계가 없습니다. 다시 실행해도 매번 똑같은 그래프가 나옵니다. 대신 `'AG'` 같은 역할 코드의 업무 의미는 담지 못합니다.
- LLM이 초안을 만들고 사람이 검토해 확정하면 LLM 판단은 검토 전에 끝나므로 경계가 검토 앞에 놓입니다.
- LLM이 손해사정 메모에서 트리플(주어·관계·목적어로 된 사실 하나)을 뽑아 그대로 그래프에 넣으면 경계가 구축의 맨 끝에 남습니다. 같은 메모를 다시 넣어도 다른 관계 이름이 나올 수 있어 재구축 시 동일성을 보장하지 못합니다.

또 하나, 그래프에 필요한 사실이 빠짐없이 들어 있는지(완전성)는 두 기준과 별개로 원본과 대조해 확인해야 합니다. 테이블 매핑은 모든 행을 기계적으로 옮기므로 테이블에 있는 사실은 빠뜨리지 않지만, 문서 추출은 원본과 대조해 누락과 오연결을 따로 측정해야 합니다.

두 기준(검증 여부 × 구축 시 LLM 개입)은 서로 독립이므로 아래처럼 네 칸으로 나뉩니다.

| 구축에 LLM 판단 | 검증됨 | 검증되지 않음 |
|---|---|---|
| **없음** | 외래 키에서 코드로 만들고 사람이 검토한 R2RML 매핑 | 정규식 규칙으로 뽑아 검토 없이 넣은 손해사정 메모 머리말(계약·사고일·담당) |
| **있음** | LLM이 초안을 쓰고 데이터 담당자(steward)가 승인한 카탈로그 열 설명(경계가 검토 앞) | LLM이 문서에서 추출해 그대로 적재한 트리플(경계가 구축 끝) |

정규식으로 뽑은 메모 머리말은 다시 돌려도 같은 값이 나오지만 아무도 참이라고 보증하지 않았고, 승인된 열 설명은 믿을 수 있지만 다시 생성하면 문장이 달라집니다. 요약하면 결과를 믿을 수 있는지는 '검증 여부'가, 재현 가능성과 디버깅 지점은 '확률적 경계의 위치와 선택 범위'가 결정합니다.

그래프 검색 알고리즘을 이해할 때도 이 기준이 유용합니다. 예를 들어 HippoRAG([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831))는 개인화 PageRank(PPR, 시드 노드에서 그래프를 따라 관련도를 퍼뜨리는 결정적 수학 계산)로 문단 순위를 매깁니다. 하지만 그 그래프 자체는 LLM이 OpenIE(미리 정한 스키마 없이 문장에서 트리플을 자유롭게 뽑는 추출)로 만들었고, 질문에서 출발 개체를 고르는 일과 최종 답을 쓰는 일도 LLM이 맡습니다. 즉 구축 경계는 OpenIE 추출 뒤에(이후 동의어 간선 추가는 결정적), 질의 경계는 최종 답변 뒤에 놓입니다. 그래서 7장에서는 그래프 검색 기법들을 "검색 단계에서 LLM이 몇 번 판단하는가"로 비교합니다.

학계에서도 비슷한 용어가 정착하고 있습니다. Srinivasan(2026)은 LLM 출력이 시스템 행동으로 넘어가는 지점을 'stochastic-deterministic boundary(SDB)'라 부르며 제안자·검증자·확정 단계·거부 신호의 계약으로 정의했고([Srinivasan, 2026](https://arxiv.org/abs/2605.20173)), SPC(Bounded Semantic Planning and Deterministic Compilation 논문에서 제안한 플래너·컴파일러 설계, 2026-08) 역시 'stochastic boundary'라는 표현을 씁니다([Ai, 2026](https://arxiv.org/abs/2608.16663)). 두 논문이 질의 시점에 초점을 맞춘 개념을 이 글에서는 구축 시점까지 확장해 함께 적용합니다.

### 두 기준으로 그린 네 구성 요소의 지도와 두 경로(A·B)

이제 1장에서 소개한 네 구성 요소(온톨로지, 지식 그래프, 시맨틱 레이어, 카탈로그·용어집)를 검증 여부(세로)와 데이터 형태(가로: 정형 vs 비정형) 위에 배치해 보겠습니다. 아래 그림에서 경로 A는 검증된 모델 위에서 엔진이 답을 계산하는 정형 데이터 질의, 경로 B는 문서에서 추출한 그래프에서 근거를 찾아 LLM이 답을 쓰는 그래프 검색입니다. 그림의 A-1은 경로 A 가운데 온톨로지와 매핑을 거쳐 원본 데이터베이스를 직접 질의하는 OBDA(ontology-based data access) 방식을 뜻합니다.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 구성 요소마다 지식을 검증했는지, 데이터가 정형인지 비정형인지, 두 확률적 경계가 어디 있는지를 한 장에 정리한 지도. 그림의 A와 B는 두 경로(정형 데이터 질의, 그래프 검색)이고, A-1은 경로 A 가운데 매핑 위에서 LLM이 SPARQL을 작성하는 방식(OBDA)입니다. Q2의 메모에만 있는 연결은 구축할 때 메모마다 추출하는데, 메모에 코드가 있으면 규칙으로, 이름만 있으면 LLM으로 잇고 A-1로 조회합니다. Q4의 질의 시점 경계는 메모에 라벨을 붙인 뒤에 있습니다">
  <img src="/assets/images/ai-ready-map.png" alt="검증 여부를 세로로, 정형과 비정형을 가로로 나눈 지도. 정형·검증 영역에 시맨틱 레이어와 테이블에서 매핑한 지식 그래프가, 비정형·미검증 영역에 문서에서 추출한 지식 그래프가 있고, 온톨로지는 위쪽 두 영역에, 카탈로그·용어집은 두 행 사이에 걸쳐 있다. 구성 요소마다 두 경계의 위치와 맡는 질문(Q1~Q4)이 적혀 있고, 범례는 질의 시점 경계를 LLM의 판단이 답의 숫자·목록·판정·근거를 바꿀 수 있는 마지막 지점으로 풀이한다." />
</a>

이 지도를 읽을 때 세 가지 포인트를 눈여겨보세요.

1. **지식 그래프가 대각선 양쪽에 갈려 있습니다.** 왼쪽 위(정형·검증)에는 테이블 매핑으로 만든 지식 그래프가 시맨틱 레이어와 나란히 있고, 오른쪽 아래(비정형·미검증)에는 문서에서 추출한 지식 그래프(GraphRAG)가 놓입니다. 문서 추출 그래프도 사람이 모두 검토하면 위쪽으로 올라오지만, 검토 비용이 문서 수에 비례해 커집니다.
2. **온톨로지는 위쪽(검증됨)에서 정형과 비정형을 모두 가로지릅니다.** 질문 속 사고를 청구 `CL00044`에 연결하고 검사할 면책 사유를 고르는 일은 LLM이 맡더라도, 규칙으로 표현할 수 있는 사유(예: 보험기간 외)의 판정은 그 뒤 결정적으로 돌아갑니다. 반면 고의나 경주처럼 문서를 해석해야 하는 사유는 LLM이 근거를 고르는 판단이 끝까지 남습니다.
3. **실제 질문은 경로 A와 B가 섞이는 경우가 많습니다.** Q2의 메모 연결처럼 추출 사실을 경로 A 질의에 합칠 때는 출처를 붙여 "검증되지 않은 추출"로 따로 표시합니다. Q4는 경로 A로 사기 의심 청구만 먼저 거른 뒤 그 메모 집합에만 경로 B를 적용합니다(구체 절차는 9장에서 다룹니다).

### 자주 헷갈리는 두 개념: 온톨로지(열린 세계) vs 시맨틱 레이어(닫힌 세계)

실무에서 가장 자주 받는 질문 중 하나가 "온톨로지에도 업무 개념과 관계가 있고 시맨틱 레이어에도 있는데, 둘이 도대체 뭐가 다른가?"입니다. 가장 명쾌한 구분은 온톨로지는 열린 세계의 개념 모델, 시맨틱 레이어는 닫힌 세계의 계산 모델이라는 점입니다.

- **열린 세계 가정(Open-World Assumption):** 데이터에 적혀 있지 않은 사실을 "거짓(없다)"이 아니라 "아직 모른다"로 봅니다. 온톨로지 표준 언어 OWL이 이 가정을 따릅니다([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)).
- **닫힌 세계 가정(Closed-World Assumption):** 지금 데이터베이스에 적혀 있지 않은 사실은 "없다(거짓)"로 봅니다. SQL과 관계형 데이터베이스, 그리고 시맨틱 레이어가 이 가정을 따릅니다.

보험 예제로 바로 비교해 봅시다.
- **온톨로지**에 "모든 청구(`ins:Claim`)는 계약(`ins:Policy`)을 정확히 하나 가진다"고 적어 두었는데, 실제 데이터에 계약 번호가 비어 있는 청구가 들어왔다고 합시다. 데이터베이스라면 외래 키 제약 위반 에러가 터지겠지만, OWL 추론기(공리에서 논리적 결론을 계산하는 프로그램)는 오류를 내지 않습니다. "계약이 없는 게 아니라, 어딘가 존재하는데 아직 이 파일에 안 적혔을 뿐"이라고 해석하기 때문입니다.
- 반면 시맨틱 레이어에서 "지급 보험금 합계 = `payment.paid_amount`의 합"이라고 정의하면 엔진은 지금 `payment` 테이블에 들어 있는 행만 정확히 더합니다. 지급 행이 없는 청구는 당연히 합계에 들어가지 않으며, 결과는 지금 데이터 기준의 확정된 숫자 하나입니다.

정리하면 온톨로지는 정형·비정형 데이터 전체를 관통하는 공통 개념과 논리 관계를 정의하고 추론하는 층이고, 시맨틱 레이어는 테이블에서 지표를 중복 없이 정확하게 집계하는 계산 층입니다. 온톨로지 쪽에서 데이터베이스처럼 "빠진 값·중복 값 잡아내기(닫힌 세계 검사)"가 필요할 때는 다음 장에서 볼 SHACL을 함께 씁니다.

최근에는 두 세계를 한 규격 안에서 연결하려는 시도도 나왔습니다. Apache Ossie(인큐베이팅)는 지표 정의(시맨틱 레이어)와 개념 정의(온톨로지)를 하나의 개방 YAML 규격 안에 나란히 두며([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)), 앞에서 언급한 OntologyBench도 이 규격을 따릅니다.

## 3. 온톨로지(OWL)와 데이터 검증(SHACL): 왜 둘을 함께 써야 하는가

2장에서 OWL이 열린 세계 가정 때문에 "계약이 빠진 청구"를 오류로 잡지 않는다는 점을 잠시 봤습니다. 이 장에서는 온톨로지가 실제로 어떻게 쓰이고 작동하는지, 왜 실무에서는 OWL 단독이 아니라 SHACL과 짝을 이뤄야 하는지를 보험 예제와 실행 결과로 차근차근 따라가 보겠습니다.

### 용어 정리에서 온톨로지까지: 형식화의 세 단계

업무 의미를 기계가 읽게 만드는 방법은 엄격한 정도(형식화 수준)에 따라 세 단계로 나뉩니다. 모든 문제에 무거운 온톨로지가 필요한 것은 아닙니다.

1. **택소노미(Taxonomy):** "담보 > 배상책임 > 대물배상"처럼 상하 분류 계층만 정리한 나무 구조입니다. 검색 필터나 메뉴 분류에는 충분하지만 논리 추론 규칙은 없습니다.
2. **SKOS(Simple Knowledge Organization System, W3C 권고안 2009):** 사내 용어집과 동의어 사전을 표준 형식(RDF, Resource Description Framework)으로 교환하는 언어입니다. 개념 하나마다 대표 이름(`skos:prefLabel`), 동의어(`skos:altLabel`), 상위 개념(`skos:broader`), 연관 개념(`skos:related`)을 붙입니다. 예를 들어 부서마다 "지급 보험금", "보험금 지급액", "`paid_amount`"로 제각각 부르는 표현을 한 개념에 묶어 열과 연결해 두면 에이전트가 자연어 표현을 올바른 열로 연결할 수 있습니다. 다만 SKOS 명세 자체도 형식 지식 표현 언어가 아니라고 밝히며([W3C, 2009](https://www.w3.org/TR/skos-reference/)), `skos:broader`로 상위 개념을 적었다고 해서 자동 논리 추론이 일어나지는 않습니다.
3. **온톨로지(Ontology):** 개념(클래스), 관계(속성), 논리 규칙(공리)을 엄밀하게 적어 추론기가 숨은 사실(함의)을 자동으로 도출하게 만든 모델입니다. 학계에서는 Tom Gruber(1993)의 "개념화의 명시적 명세" 정의([Gruber, 1993](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf))에 '형식적(formal)'과 '공유된(shared)' 조건을 더한 Studer 등(1998)의 정의를 널리 씁니다([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)). 즉 논리로 적고 업무 담당자들이 합의한 모델입니다.

### 코드 보기 전에 30초로 익히는 RDF와 Turtle 문법

온톨로지 예제를 읽기 전에 문법 세 가지만 알면 코드가 훨씬 편하게 읽힙니다.

- **RDF:** 모든 사실을 "주어 · 술어(관계) · 목적어" 세 덩어리(트리플, triple)로 적는 W3C 표준 모델입니다. 예: `(청구 CL00044) → (속한 계약) → (계약 P00757)`.
- **IRI:** 사람 이름처럼 겹칠 수 있는 문자열 대신, 웹 주소 모양의 전역 고유 식별자(예: `https://example.com/insurance#Claim`)를 씁니다. 매번 길게 쓰기 번거로우므로 `@prefix ins: <...>`처럼 짧은 접두어를 선언해 `ins:Claim`으로 줄여 씁니다.
- **Turtle 문법 기호:** `a`는 "타입이 ~이다"(`rdf:type`), 마침표(`.`)는 문장 끝, 세미콜론(`;`)은 "방금 쓴 주어를 그대로 이어서 다음 속성을 적는다", 대괄호(`[ ... ]`)는 따로 이름을 붙이지 않은 익명 묶음을 뜻합니다.

### 보험 예제로 이해하는 T-Box, R-Box, A-Box

OWL 2 DL(Description Logic, 기술 논리)에서는 온톨로지 내용을 역할에 따라 세 상자(Box)로 나눕니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). 데이터베이스에 빗대면 바로 감이 옵니다.

- **T-Box(Terminological Box, 개념 설계도):** 어떤 클래스(고객, 계약, 청구)와 속성이 있고 어떤 제약을 따르는지 적습니다. 데이터베이스의 스키마에 가깝습니다.
- **R-Box(Role Box, 관계 규칙):** 속성끼리의 연결 규칙을 적습니다. 예를 들어 "A가 B와 이어지고 B가 C와 이어지면 A는 C와 이런 관계다(속성 체인)" 같은 규칙입니다.
- **A-Box(Assertional Box, 실제 사실 데이터):** 고객 `C0034`, 청구 `CL00044` 같은 개별 개체의 사실입니다. 데이터베이스의 테이블 행에 가깝습니다.

먼저 보험 예제의 T-Box를 보겠습니다. 고객·계약·자동차보험계약·청구·정비업체·손해사정인 클래스를 선언하고, 각 속성이 어떤 클래스에서 출발해(정의역, domain) 어떤 클래스로 향하는지(치역, range) 적었습니다. 맨 아래 대괄호 블록이 바로 "모든 청구(`ins:Claim`)는 계약(`ins:Policy`)을 정확히 1개 가진다"는 규칙입니다.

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

다음은 R-Box입니다. 여기에는 두 가지 유용한 규칙을 넣었습니다. 첫째, `ins:claimant`(청구인)는 데이터에 직접 적혀 있지 않아도 "청구가 속한 계약(`claimOf`)의 계약자(`heldBy`)"를 따라가면 자동으로 도출되는 속성 체인입니다. 둘째, 정비업체 입고(`repairedAt`)와 손해사정인 배정(`handledBy`)을 모두 "청구에 관여함(`involves`)"의 하위 속성으로 묶어 두어 Q2처럼 연관 당사자를 한 번에 탐색할 수 있게 했습니다.

```turtle
# 접두어 ins:, owl:, rdfs:는 위 T-Box 블록의 선언을 그대로 씁니다.
ins:claimant a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

ins:involves   a owl:ObjectProperty .
ins:repairedAt rdfs:subPropertyOf ins:involves .
ins:handledBy  rdfs:subPropertyOf ins:involves .
```

이제 실제 데이터가 담긴 A-Box를 봅시다. 정상적인 청구 `CL00044` 외에, 실무 데이터에서 흔히 생기는 오류 두 가지를 일부러 넣었습니다. `CL09001`은 계약 링크가 누락된 청구이고, `CL09002`는 계약이 두 개(`P00757`, `P00557`)나 연결된 청구입니다. (Turtle 약칭의 로컬 이름에는 `/`를 이스케이프 없이 넣을 수 없어 테이블마다 접두어를 따로 둡니다.)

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

참고로 T-Box와 A-Box의 구분은 논리적 경계라기보다 공학적 관례입니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). "온톨로지는 스키마, 지식 그래프는 데이터"라는 말은 입문 출발점으로는 좋지만, 실제로는 T-Box·R-Box·A-Box가 한 그래프 위에서 함께 작동합니다.

### OWL이 데이터베이스 직관과 다르게 움직이는 이유

이제 방금 만든 데이터에 OWL 추론기를 돌리면 어떤 일이 일어날까요. 관계형 데이터베이스에 익숙한 엔지니어라면 깜짝 놀랄 결과가 나옵니다. "청구마다 계약은 정확히 하나"라고 선언했는데도, OWL은 계약이 없는 `CL09001`도, 계약이 둘인 `CL09002`도 오류로 보고하지 않습니다.

그 이유는 OWL의 두 가지 기본 가정 때문입니다. 하나는 앞에서 본 열린 세계 가정(없는 사실 = 모름)이고, 다른 하나는 고유 이름 가정(Unique Name Assumption, UNA)이 없다는 점입니다. 즉 이름이 다른 두 식별자(`P00757`과 `P00557`)도 사실은 같은 계약의 별칭일 수 있다고 봅니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **`CL09001`(계약 링크 없음):** 추론기는 "계약이 정확히 하나 있다고 했으니, 지금 파일에 이름은 안 적혔지만 어딘가 계약이 하나 존재하겠구나"라고 해석합니다. 오류 대신 오히려 계약이 존재한다는 쪽으로 결론을 내립니다.
- **`CL09002`(계약 링크 두 개):** 추론기는 "계약이 많아야 하나인데 `P00757`과 `P00557`이 둘 다 붙어 있네? 그렇다면 둘은 서로 같은 개체(`P00757 owl:sameAs P00557`)구나!"라고 도출합니다. 게다가 타입이 없던 `P00557`은 `claimOf`의 치역 규칙 덕분에 `ins:Policy`가 되고, `P00757`과 같은 개체이므로 `ins:AutoPolicy`까지 자동으로 물려받습니다.

W3C OWL 2 입문서조차 "특정 정보가 구문상 반드시 존재하도록 강제할 방법은 없다"고 분명히 경고합니다([W3C, 2012](https://www.w3.org/TR/owl2-primer/)). OWL이 오류(비일관성)로 잡아내는 것은 누락이나 중복이 아니라 논리적 모순입니다. 예를 들어 검사용 청구 `CL09005`가 계약 대신 고객 `C0034`를 가리키면, `claimOf`의 치역 규칙 때문에 `C0034`가 `ins:Policy`로 추론되는데, 앞서 `Policy`와 `Customer`가 서로소(`owl:disjointWith`)라고 선언했으므로 그제야 모순이 발생해 오류를 보고합니다. `CL09002` 역시 `P00757`과 `P00557`이 서로 다르다(`owl:differentFrom`)고 명시해야 모순으로 잡힙니다.

아래 그림은 지금까지 살펴본 T-Box·R-Box·A-Box와, 데이터에는 적혀 있지 않지만 추론기가 새로 이끌어 내는 사실(빨간 점선)을 한눈에 보여 줍니다.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 보험 예제의 T-Box, R-Box, A-Box. 빨간 점선은 데이터에 없지만 온톨로지가 함의하는 사실입니다">
  <img src="/assets/images/insurance-tbox-abox.png" alt="T-Box, R-Box, A-Box를 세 단으로 쌓은 도식. 위 두 단에는 Claim, Policy, Customer, RepairShop, Adjuster 사이의 속성과 속성 체인 claimant, 상위 속성 involves가 있고, 맨 아래 단에는 CL00044, CL09001, CL09002와 계약 P00757, P00557, 고객 C0034가 있다. 빨간 점선은 데이터에 없지만 함의되는 CL00044 claimant C0034와 P00757 owl:sameAs P00557이다." />
</a>

#### 깊이 보기: 함의, DL 기호, 그리고 OWL 2 프로파일(EL·QL·RL)

OWL 추론의 엄밀한 기준은 함의(entailment)입니다. 온톨로지의 모든 공리를 만족하는 해석을 모델(model)이라 부르며, 어떤 사실이 가능한 모든 모델에서 예외 없이 성립하면 온톨로지가 그 사실을 함의한다고 말합니다. 모델이 하나라도 존재하면 일관적(consistent)이고, 모순 때문에 모델이 하나도 없는 비일관적 온톨로지는 아무 문장이나 다 참으로 도출해 버리므로 추론 결과를 믿을 수 없습니다. 그래서 일관성 검사는 CI에서 가장 먼저 돌려야 합니다.

참고로 기본 SPARQL은 그래프에 적힌 트리플만 그대로 맞추므로, 추론된 함의까지 결과에 포함하려면 엔진이 SPARQL 1.1 Entailment Regimes(W3C, 2013)를 지원해야 합니다([SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/)). 6장의 SQL 재작성 원리를 읽을 때 필요한 기술 논리 기호는 네 가지뿐입니다($$\top$$는 모든 원소의 집합).

| 기호 | 뜻 | 보험 예제에서의 의미 |
|---|---|---|
| $$C \sqsubseteq D$$ | $$C$$에 속하면 모두 $$D$$에도 속함 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ (자동차 계약은 계약) |
| $$\exists R.C$$ | $$R$$로 연결된 상대 중 $$C$$가 하나 이상 있는 원소 | $$\exists \mathsf{claimOf}.\mathsf{AutoPolicy}$$ (자동차 계약에 걸린 청구) |
| $$\exists R$$ | $$\exists R.\top$$의 약칭. $$R$$로 이어진 상대가 하나라도 있음 | $$\exists \mathsf{claimOf}$$ (어떤 계약이든 가리키는 원소) |
| $$R^-$$ | $$R$$의 역방향 관계 | $$\exists \mathsf{claimOf}^-$$ (청구가 하나 이상 걸린 계약) |

속성 체인 규칙 $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$(여기서 $$\circ$$는 속성 합성을 뜻합니다)에 따라, A-Box에 `CL00044 claimOf P00757`과 `P00757 heldBy C0034`가 있으면 모든 모델에서 `CL00044 claimant C0034`가 자동으로 성립합니다.

한편 공리 표현력을 무한정 넓히면 추론 시간이 기하급수적으로 커집니다. 그래서 W3C는 용도에 따라 표현력을 조절한 세 가지 OWL 2 프로파일을 둡니다([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)).

- **OWL 2 EL:** 의료 용어처럼 클래스가 수십만 개인 거대 계층(T-Box)을 다항 시간에 빠르게 분류할 때 씁니다. 속성 체인을 지원합니다.
- **OWL 2 QL:** 데이터를 관계형 DB에 그대로 두고 SPARQL 질의를 SQL로 바꿔 답할 때(6장의 OBDA) 씁니다. 속도를 위해 속성 체인, 함수형 속성, 전이 속성, `owl:sameAs`를 뺐기 때문에 예제의 `ins:claimant`나 카디널리티 규칙은 QL 밖입니다.
- **OWL 2 RL:** 규칙 엔진으로 구현하기 좋게 추린 부분집합입니다. 속성 체인을 지원하며, 추론 결과를 미리 계산해 저장하는 트리플 저장소가 주로 씁니다.

### 닫힌 세계의 검사관 SHACL: 누락과 중복을 잡아내는 법

OWL이 "규칙으로 새 사실을 추론하는 역할"이라면, "지금 들어온 데이터에 빠진 값이나 중복이 없는지 검사하는 역할"은 SHACL(Shapes Constraint Language, W3C 권고안 2017)이 맡습니다([W3C SHACL](https://www.w3.org/TR/shacl/)). SHACL은 데이터베이스의 무결성 제약처럼 지금 그래프에 적힌 트리플만 보고 닫힌 세계에서 판정합니다.

앞의 "청구마다 계약은 정확히 하나" 조건을 SHACL 셰이프(shape, 데이터가 지켜야 할 틀)로 옮기면 직관적입니다.

```turtle
@prefix ins: <https://example.com/insurance#> .
@prefix sh:  <http://www.w3.org/ns/shacl#> .

ins:ClaimShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;                  # 모든 ins:Claim 개체를 대상으로 검사
    sh:property [
        sh:path ins:claimOf ;                   # ins:claimOf 속성이
        sh:minCount 1 ;                         # 최소 1개 이상,
        sh:maxCount 1 ;                         # 최대 1개 이하이고,
        sh:class ins:Policy ;                   # 그 대상이 ins:Policy 타입이어야 함
        sh:message "청구마다 계약은 정확히 하나여야 합니다."@ko
    ] .
```

실제로 같은 데이터에 OWL 2 RL 규칙 엔진(Python `owlrl` 7.6.2)과 SHACL 검증기(`pyshacl` 0.40.2)를 나란히 실행해 보면 역할 차이가 한눈에 드러납니다. (RL은 "정확히 하나"를 표현하지 못해 "많아야 하나" `owl:maxQualifiedCardinality`로 바꿨고, SHACL은 T-Box와 A-Box를 함께 넣었으며, 비일관성을 유발하는 `CL09005`는 OWL에서 별도 실행했습니다.)

| 청구 | 넣은 데이터 | OWL 2 RL 추론기 | SHACL 검증기 |
|---|---|---|---|
| `CL00044` | 계약 `P00757` 하나(정상) | `CL00044 claimant C0034` 도출, 오류 없음 | 위반 없음 |
| `CL09001` | 계약 링크 누락 | 도출 없음, 오류 없음 | `sh:minCount` 위반 |
| `CL09002` | 계약 `P00757`, `P00557` 둘 | `P00757 owl:sameAs P00557` 도출, 오류 없음 | `sh:maxCount` 위반, `sh:class` 위반(`P00557` 타입 없음) |
| `CL09005` | 계약 대신 고객 `C0034` | 비일관성 1건(`Policy`·`Customer` 서로소 충돌) | `sh:class` 위반 |

표가 말해 주듯 OWL은 빈칸을 추론으로 메우고, SHACL은 빈칸과 중복을 위반으로 잡아냅니다. 두 도구가 함께 잡은 것은 타입이 아예 틀린 `CL09005`뿐입니다. 한 가지 실무 팁을 덧붙이면, SHACL은 완전한 RDFS 추론을 필수로 요구하지 않지만 `sh:class` 검사 시 그래프 안의 `rdfs:subClassOf` 트리플은 따라갑니다([W3C SHACL](https://www.w3.org/TR/shacl/)). 따라서 `ins:AutoPolicy`로만 적힌 `P00757`이 `sh:class ins:Policy`를 통과하려면 T-Box를 데이터 그래프에 함께 넣어 검사해야 합니다.

### Q3 풀이: 약관 보상 대상 판정에서 셰이프가 맡는 일과 남는 일

이제 보험 예제의 Q3("이 사고는 약관상 보상 대상인가?")를 풀어 보겠습니다. 보통약관 제4조의 면책 사유 네 가지는 판단에 필요한 사실이 어디에 있느냐에 따라 처리 방법이 세 가지로 나뉩니다.

| 제4조 면책 사유 | 필요한 사실 | 사실이 있는 곳 | 판정 방법 |
|---|---|---|---|
| **보험기간 외** | 사고일, 보험 시작·종료일 | 테이블(`claim`, `policy`) | 테이블 데이터에 대한 SHACL-SPARQL 제약 |
| **무면허 운전** | 사고 당시 면허 상태 | 손해사정 메모, 사고 보고서 | 문서에서 뽑아 출처를 붙인 사실에 대한 SHACL 검사 |
| **경주·시험 운전** | 사고 당시 운행 목적 | 손해사정 메모, 사고 보고서 | 약관과 문서를 읽는 판단(LLM 근거 제시 → 손해사정인 확정) |
| **고의 사고** | 사고 유발 의도 | 손해사정 메모 | 약관과 문서를 읽는 판단(LLM 근거 제시 → 손해사정인 확정) |

합성 데이터에서는 면책 단서 42건(무면허 9, 경주 21, 고의 12)이 모두 손해사정 메모에 들어 있습니다. 이 중 앞의 두 사유를 SHACL로 옮겨 보겠습니다.
- **보험기간 외(`LossInPeriodShape`):** 날짜 범위 비교는 SHACL 안에 SPARQL 질의를 넣는 SHACL-SPARQL로 씁니다. 만약 사고일이나 계약 기간 자체가 비어 있으면 SPARQL 필터가 아예 걸리지 않으므로, 날짜 누락을 잡아내는 경고(`sh:Warning`) 규칙을 함께 두어 "판정 보류"를 표시합니다.
- **무면허(`LicenseShape`, `LicenseFindingShape`):** 문서에서 뽑은 면허 사실에는 반드시 출처 문서(`prov:wasDerivedFrom`, W3C 출처 어휘 [PROV-O, 2013](https://www.w3.org/TR/prov-o/))가 붙어야 합니다. 면허 사실이 아예 없으면 경고(보류), 면허가 `false`이면 위반(면책), 출처 없이 덩그러니 넣은 사실도 위반으로 걸러냅니다.

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

<https://example.com/insurance> a owl:Ontology ;
    sh:declare [ sh:prefix "ins" ;
                 sh:namespace "https://example.com/insurance#"^^xsd:anyURI ] .

# 1) 보험기간 외 검사 + 날짜 누락 시 경고(판정 보류)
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

# 2) 무면허 운전 검사 + 사실 누락 시 경고(보류)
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

# 3) 문서에서 뽑은 사실에는 반드시 출처(prov:wasDerivedFrom) 필수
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

(기술 참고: SPARQL 1.1 표준 연산자 표는 `xsd:dateTime` 비교만 정의하므로 `xsd:date`의 `<` 비교는 엔진 확장 기능입니다([SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping)). `pyshacl`은 지원하지만 다른 엔진에서는 `xsd:dateTime`으로 맞춰야 할 수 있습니다.)

보험기간이 `2025-01-13 ~ 2026-01-13`인 계약 `P00757`에 검사용 청구 두 건을 넣어 실행해 보았습니다.

```turtle
# 접두어 ins:, xsd:, claim:, policy:는 앞 블록의 선언을 그대로 씁니다.
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix note: <https://example.com/insurance/doc/note/> .

# 기간 밖 사고 (2026-02-01)
claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-02-01"^^xsd:date .
# 무면허 사고 (출처 메모 첨부)
claim:CL09004 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2025-06-10"^^xsd:date ;
    ins:licenseFinding [ ins:driverLicensed false ;
                         prov:wasDerivedFrom note:CL09004 ] .
```

실행 결과 `CL09003`은 보험기간 위반, `CL09004`는 무면허 위반으로 정확히 잡혔고, 면허 사실이 없는 `CL00044` 등은 보류 경고를, 계약이나 사고일이 빠진 `CL09001`·`CL09002`는 보험기간 쪽 보류 경고를 받았습니다. 출처 없이 `driverLicensed true`만 넣은 청구도 `LicenseFindingShape` 위반으로 걸렸습니다.

하지만 SHACL만으로 Q3가 완전히 끝나지는 않습니다. 세 영역이 남습니다.
- **추출 사실의 참·거짓 검증:** 출처 링크가 달려 있어도 LLM이 뽑은 면허 여부는 여전히 검증되지 않은 추출입니다. 사람이 원문 메모와 대조했는지도 함께 기록해야 합니다.
- **약관 문구의 해석:** "면허 정지 중 운전이 제4조의 무면허에 해당하는가"는 데이터만으로 결론이 나지 않습니다. 셰이프 메시지가 가리키는 약관 원문과 근거 문장을 함께 보여 주어야 합니다.
- **문서 해석이 필요한 사유:** 고의 사고와 경주·시험 운전은 테이블에 옮길 정형 사실이 없으므로, LLM이 메모에서 단서를 찾아 조항과 함께 제시하고 최종 판정은 손해사정인이 확정합니다.

또한 SHACL은 위반 보고서만 낼 뿐, "`CL09003`은 제4조 면책이다"라는 새 사실을 그래프에 써넣지는 않습니다. 판정 결과를 다시 질의해야 한다면 추론 규칙 언어가 필요한데, SWRL(W3C, 2004)은 모든 입력에 유한 시간 판정을 보장하지 못하는 결정 불가능(undecidable) 한계가 있고([W3C SWRL](https://www.w3.org/submission/SWRL/)), RDF 위의 Datalog 형식 규칙을 표준화하려는 SPARQL 1.2 RL은 아직 작업 초안(2026-12-07)입니다([W3C, 2026](https://www.w3.org/TR/sparql12-rl/)). 따라서 실무에서는 판정을 SHACL-SPARQL로 보고하고, 판정 결과를 사실로 저장해 재질의해야 할 때만 규칙 엔진을 더하기를 권합니다.

결국 Q3의 올바른 답은 "보상 대상입니다"라는 단정 한 줄이 아니라, ① 셰이프가 판정한 사유, ② 사실 부족으로 보류된 사유, ③ 각 사유의 약관 원문과 근거 문장의 묶음입니다. 보류된 사유가 남아 있는데 걸린 위반이 없다고 보상 대상으로 단정하면 안 됩니다.

### 추론 결과를 언제 계산할까(물질화 vs 질의 재작성)와 표준 재사용 순서

`CL00044 claimant C0034`처럼 온톨로지 규칙에서 따라 나오는 사실은 계산 시점에 따라 두 방식으로 처리합니다.

- **물질화(Materialization):** 데이터를 적재할 때 규칙을 미리 다 돌려 추론된 트리플을 저장해 둡니다. GraphDB는 적재 시 정방향 추론을 수행해 질의가 빠른 대신 적재가 느리고 삭제 시 파생 사실 재계산이 까다롭습니다([GraphDB 문서](https://graphdb.ontotext.com/documentation/11.2/reasoning.html)). RDFox는 인메모리에서 Datalog·OWL 2 RL을 물질화하고 추가·삭제에 맞춰 증분 갱신합니다([RDFox 문서](https://docs.oxfordsemantic.tech/reasoning.html)).
- **질의 재작성(Query Rewriting):** 추론 결과를 미리 저장하지 않고, 질의가 들어올 때마다 공리를 질의 안으로 펼쳐 원본 데이터베이스에서 SQL로 실행합니다. Ontop이 대표적입니다([Ontop](https://ontop-vkg.org/guide/)). 항상 최신 원본을 읽는 대신 표현력이 OWL 2 QL로 제한돼, `ins:claimant` 같은 속성 체인은 매핑의 조인으로 직접 써야 합니다.

| 비교 기준 | 물질화 (GraphDB, RDFox) | 질의 재작성 (Ontop) |
|---|---|---|
| **데이터 신선도** | 마지막 적재·갱신 시점 | 질의 시점의 최신 원본 |
| **비용이 드는 곳** | 적재·삭제 시점과 저장 공간 | 질의 시점(펼쳐진 SQL 크기) |
| **지원 표현력** | OWL 2 RL, Datalog | OWL 2 QL |
| **데이터 이동** | 트리플 저장소로 복제 필요 | 원본 DB에 그대로 유지 |

두 방식 모두 LLM이 개입하지 않으므로 같은 입력에는 항상 같은 답이 나옵니다. 청구가 매일 쌓이는 보험사라면 갱신 주기(물질화)와 질의 시 SQL 크기(재작성) 사이의 균형을 보고 고릅니다.

마지막으로 표준 현황과 온톨로지 재사용 순서입니다. 2026-12-14 기준 W3C 정식 권고안은 SKOS(2009), OWL 2·R2RML(2012), SPARQL 1.1·PROV-O(2013), SHACL(2017)이며, RDF 1.2·SPARQL 1.2·SHACL 1.2는 아직 후보 권고안이나 작업 초안입니다([RDF 1.2 Concepts](https://www.w3.org/TR/rdf12-concepts/), [SHACL 1.2 Core](https://www.w3.org/TR/shacl12-core/)). 이 장의 예제는 정식 권고안만 썼습니다.

온톨로지를 처음부터 백지에서 만들 필요는 없습니다.
1. **W3C 공통 어휘 재사용:** 용어집은 SKOS, 출처는 PROV-O를 그대로 씁니다.
2. **업계 도메인 온톨로지 참고:** 금융의 [FIBO](https://github.com/edmcouncil/fibo)나 손해보험의 OMG 데이터 모델처럼 업계 표준 개념을 먼저 가져오고, 회사 고유 개념만 덧붙입니다.
3. **상위 온톨로지(Upper Ontology)는 꼭 필요할 때만:** 객체·과정·역할처럼 분야를 초월한 철학적 범주를 정한 BFO([ISO/IEC 21838-2:2021](https://www.iso.org/standard/74572.html))나 DOLCE([ISO/IEC 21838-3:2023](https://www.iso.org/standard/78927.html))는 서로 다른 도메인 온톨로지 여러 개를 정렬할 때 기준점이 되지만, 학습 비용이 커서 첫 업무 질문에 답하는 단계에서는 대개 필요하지 않습니다.

## 4. 온톨로지를 실무에서 만들고 검증하는 법: CQ와 릴리스 관문

온톨로지 프로젝트가 실패하는 가장 흔한 원인은 "우리 회사 도메인 전체를 한 번에 완벽하게 모델링하겠다"는 욕심입니다. 세상의 모든 개념을 다 담으려다 끝내 완성하지 못하거나, 너무 복잡해져서 아무도 고치지 못하는 유물이 되기 쉽습니다.

대표적인 반면교사가 상식 전체를 손으로 공리화하려 했던 Cyc 프로젝트입니다. 2002년까지 600인년과 6,000만 달러를 쏟아부었습니다([Wikipedia](https://en.wikipedia.org/wiki/Cyc)). 시맨틱 웹 20년을 돌아본 Hitzler(2021) 역시 2000년대 중반 온톨로지들이 즉흥적인 모델링 때문에 유지보수와 재사용에 실패했다고 진단했습니다([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). 그래서 온톨로지 공학에서는 처음부터 범위를 좁히는 장치, 즉 역량 질문(Competency Question, CQ)으로 시작합니다.

### 왜 "세상 전체"가 아니라 질문(CQ)부터 정해야 하는가

역량 질문(CQ)은 간단히 말해 "이 온톨로지가 반드시 답할 수 있어야 하는 실제 업무 질문 목록"입니다. 소프트웨어 개발에서 요구사항을 먼저 적고 테스트 코드를 짜는 테스트 주도 개발(TDD)과 똑같습니다. CQ 목록에 없는 개념은 넣지 않고, 새로운 질문이 생길 때마다 온톨로지를 한 조각씩 넓힙니다.

CQ 방법론은 지난 30년간 "1차 논리 증명"에서 실무 친화적인 "실행 가능한 질의 단위 테스트"로 진화해 왔습니다.

| 방법론 | 조직·연도 | CQ를 다루는 방식 |
|---|---|---|
| [Grüninger & Fox](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) | Univ. of Toronto, 1995 | 요구사항이자 논리적으로 증명해야 할 정리 |
| [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) | ISTC-CNR 등, 2006 | 질의 언어로 실행하는 단위 테스트 제안 |
| [NeOn](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) | UPM, 2009 | 온톨로지 요구사항 명세서(ORSD)의 핵심 형식 |
| [eXtreme Design(XD)](https://ceur-ws.org/Vol-516/pap21.pdf) | ISTC-CNR, 2009 | 스토리마다 실행하는 SPARQL 단위 테스트 |
| [LOT](https://lot.linkeddata.es/) | UPM, 2022 | 요구사항 명세 권장 + 이슈 트래커 기반 유지보수 |

Grüninger와 Fox(1995)는 기업 모델링 프로젝트 TOVE에서 온톨로지 공리 $$T_{\text{ontology}}$$와 사례 사실 $$T_{\text{ground}}$$가 질문 $$Q$$를 함의하는지($$T_{\text{ontology}} \cup T_{\text{ground}} \models Q$$) 묻는 형식으로 CQ를 처음 정의했습니다. 이들은 온톨로지를 확장해도 기존 CQ 답이 깨지지 않아야 한다는 원칙(오늘날의 회귀 테스트)과, 단순 조회 질문만 나열하지 말고 하위 CQ가 모여 상위 CQ에 답하는 계층을 이루어야 한다는 기준을 세웠습니다. 다만 1차 논리 증명을 실무 팀이 직접 돌리기는 어려웠기에, Vrandečić와 Gangemi(2006)가 소프트웨어 단위 테스트 개념을 빌려 왔고, eXtreme Design(XD)(2009)이 이를 SPARQL 단위 테스트 루프로 완성했습니다([Presutti et al., 2009](https://ceur-ws.org/Vol-516/pap21.pdf)).

### eXtreme Design과 보험 예제의 CQ 단위 테스트

eXtreme Design(XD)의 규칙은 명쾌합니다. 두 사람이 짝을 이뤄 업무 스토리 하나를 CQ와 맥락 문장으로 바꾼 뒤, 그 CQ를 풀기 위한 온톨로지 설계 패턴을 골라 구현하고 단위 테스트를 돌립니다. 현재 스토리의 테스트를 모두 통과해야만 다음 스토리로 넘어갑니다.

2016년 개정판은 테스트를 세 종류로 정리했습니다([Blomqvist et al., 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)).
1. **CQ 테스트:** 작은 예시 데이터(픽스처) 위에 CQ를 SPARQL로 실행해 기대 결과가 정확히 나오는지 확인합니다. 질의가 억지로 복잡해지거나 숨은 가정이 필요하면 모델 설계부터 다시 봅니다.
2. **추론 요구사항 테스트:** 추론기를 실행해 의도하지 않은 이상한 사실이 도출되지 않는지 확인합니다.
3. **맥락 문장 테스트:** 일부러 모순 데이터를 넣어 예상대로 비일관성이 감지되는지 확인합니다.

보험 예제에 맞춰 CQ 다섯 개를 계층별로 써 보겠습니다.

| CQ | 계층 | 연결되는 업무 질문 |
|---|---|---|
| **CQ1.** 이 청구는 어느 계약과 담보에 속하고, 계약자는 누구인가? | 하위 | Q2, Q3의 전제 |
| **CQ2.** 사고일이 계약의 보험기간 밖인 청구는? | 중간 | Q3 |
| **CQ3.** 같은 계약자의 청구 가운데 같은 정비업체와 같은 손해사정인을 거친 앞뒤 청구 쌍은? | 중간 | Q2의 변형 |
| **CQ4.** 지급 건마다 청구·사고 지역·지급일로 이어지는 경로가 있는가? | 하위 | Q1 |
| **CQ5.** 보통약관 제4조 면책 사유 중 사실이 없어 보류되는 사유는? | 상위 | Q3 |

여기서 CQ2와 CQ3을 실제 SPARQL 단위 테스트로 옮겨 보겠습니다. 먼저 고객 `C0034`의 계약 두 건과 청구 다섯 건(보험기간 밖 테스트용 `CL09003` 포함, `shop_id`가 빈 `CL00358`은 결과에 영향 없어 제외)으로 작은 픽스처를 만듭니다.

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

CQ2 테스트의 기대 결과는 `CL09003` 단 한 건입니다.

```sparql
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

CQ3 테스트의 기대 결과는 정비업체(`S07`)와 손해사정인(`AJ03`)이 모두 겹치는 `(CL00044, CL00173)` 한 쌍입니다(`CL00438`·`CL00311`은 손해사정인만, `CL00311`·`CL09003`은 정비업체만 같습니다).

```sparql
PREFIX ins: <https://example.com/insurance#>
SELECT ?first ?second WHERE {
  ?first  ins:claimOf/ins:heldBy ?cust ; ins:lossDate ?d1 ;
          ins:repairedAt ?shop ; ins:handledBy ?adj .
  ?second ins:claimOf/ins:heldBy ?cust ; ins:lossDate ?d2 ;
          ins:repairedAt ?shop ; ins:handledBy ?adj .
  FILTER (?d1 < ?d2)
}
```

Python `rdflib`로 두 질의를 실행하면 정확히 기대한 행이 나옵니다. 여기서 눈여겨볼 설계 판단이 두 가지 있습니다. 첫째, 추론이 필요한 `ins:claimant` 대신 직접 경로 `ins:claimOf/ins:heldBy`를 써서 테스트가 추론기 유무에 휘둘리지 않게 했습니다. 둘째, CQ3에는 Q2의 "365일 차이" 조건을 뺐습니다. 날짜 뺄셈 자체가 SPARQL 1.1 표준 연산자에 없어 특정 엔진 확장에 묶이기 때문입니다([W3C SPARQL 1.1, 17.3](https://www.w3.org/TR/sparql11-query/#OperatorMapping)). 실제 Q2를 돌릴 때는 기준 청구의 앞뒤 365일 경계 날짜를 질의 밖에서 계산해 상수로 넘깁니다.

### 모델 품질을 점검하는 세 가지 도구: ODP, OntoClean, OOPS!

CQ 테스트를 통과했다고 해서 온톨로지가 깔끔하게 설계됐다고 장담할 수는 없습니다. 실무에서는 세 가지 품질 점검 도구를 함께 씁니다.

- **온톨로지 설계 패턴(ODP):** 소프트웨어의 디자인 패턴처럼, 자주 나오는 모델링 문제의 검증된 해법입니다([Gangemi, 2005](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf)). 보험 청구 한 건에 정비업체·손해사정인·견인 기사가 각자 다른 역할로 관여하는 구조는 '참여(participation)'나 '상황(situation)' 패턴을 가져다 쓰면 깔끔합니다.
- **OntoClean(강성·반강성 검사):** 클래스 상하 관계(`is-a`)가 철학적·논리적으로 타당한지 검사합니다([Guarino & Welty, 2004](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf)). 핵심 개념은 강성(rigidity)입니다. '사람'은 태어나 죽을 때까지 바뀌지 않는 본질(강성)이지만, '고객'이나 '학생'은 계약을 해지하거나 졸업하면 사라지는 일시적 역할(반강성)입니다. 반강성 클래스는 강성 클래스의 상위가 될 수 없으므로 `ins:Person rdfs:subClassOf ins:Customer`는 잘못된 설계입니다. 고객은 사람이나 법인이 맡는 역할로 따로 모델링해야 합니다. 이런 오류는 논리적 모순이 아니어서 OWL 추론기가 잡아 주지 못합니다.
- **OOPS!(함정 검사기):** 열린 세계 의미론에서 DB 엔지니어가 자주 빠지는 모델링 함정 41종(P01~P41)을 자동 검사합니다([Poveda-Villalón et al.](https://www.semantic-web-journal.net/system/files/swj989.pdf); [OOPS! 목록](https://oops.linkeddata.es/catalogue.jsp)). 가장 흔한 두 함정은 꼭 기억해 두어야 합니다.
  - **P19 여러 정의역·치역:** `ins:handledBy`에 `rdfs:domain`으로 `ins:Claim`과 `ins:Payment`를 나란히 적으면 "청구 또는 지급"이 아니라 "청구이면서 동시에 지급"이라는 교집합으로 해석됩니다.
  - **P14 `owl:allValuesFrom` 오용:** "연결된 상대가 있다면 모두 C여야 한다"는 조건이라서, 연결된 상대가 아예 0개여도 참으로 통과해 버립니다. 존재를 강제할 자리에 잘못 쓰면 아무것도 막지 못합니다.

### LLM으로 온톨로지를 만들면 어디까지 될까

최근에는 "LLM에게 문서를 주고 온톨로지를 자동으로 만들게 하면 되지 않을까?"라는 시도가 활발합니다. 결론부터 말하면 LLM은 용어 후보를 뽑는 초안 속도는 크게 높이지만, 깊은 계층 구조와 공리·정의역·치역을 정확히 맞추는 데는 아직 약합니다.

- **CQ4OE(UPM, 2026-09):** 공개 온톨로지 6개·CQ 118개를 대상으로 LLM 9종(DeepSeek, Qwen, Gemma 계열)을 평가했습니다([CQ4OE, 2026](https://arxiv.org/abs/2609.26029)). 클래스 이름 F1은 평균 59.7%, 속성 F1은 31.8%였지만, 깊은 상하 관계를 잇는 계층 폐포(closure) F1은 16.7%에 그쳤습니다. 예를 들어 `Sensor ⊑ Asset` 같은 평평한 1단계 관계는 곧잘 맞히지만 `WaterMeter ⊑ Meter ⊑ Sensor ⊑ Device` 같은 사슬은 놓쳤습니다. CQ 하나에 필요한 공리를 모두 맞힌 비율은 2.1%였습니다.
- **다중 에이전트 자동 수리(MASEO):** 같은 연구에서 RDFLib(구문) → HermiT(일관성) → OOPS!(함정)로 최대 세 번 자동 수리하는 [MASEO](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md) 파이프라인을 돌렸더니 CQ 평균 공리 포괄률이 18.3%에서 24.2%로 올랐지만, 논문은 여전히 "새로운 계층 사슬을 추가하지 못했다"고 밝힙니다. 기계 검사기는 틀린 것을 고칠 뿐 빠진 계층을 채워 넣지 못합니다.
- **CQ 하나씩 모델링(Lippolis et al., ESWC 2025):** GPT-4로 CQ 100개를 하나씩 모델링했을 때(Memoryless CQbyCQ는 이전 문맥을 비우고 생성 후 병합, Ontogenia는 XD 단계 + ODP 제공), 전체 CQ 중 올바르게 모델링된 비율은 0.91·0.84였으나 복잡한 CQ에서는 0과 0.66으로 떨어졌습니다([Lippolis et al., 2025](https://arxiv.org/abs/2503.05388)). 특히 OOPS! 치명 함정 1위는 P19(여러 정의역·치역)였고, 전문가 검토에서 생성된 파일 전부에서 정의역·치역 오류가 발견됐습니다.
- **CQ 작성·평가 보조:** 사용자 스토리에서 CQ를 뽑게 한 실험(ESWC 2026)에서 전문가 채택률은 숙련 엔지니어 98%·91%, GPT-4.1 85%, Gemini 2.5 Pro 67%였으며 LLM이 쓴 CQ는 길이가 약 두 배 길어 여러 요구가 섞였습니다([Alharbi et al., 2026](https://arxiv.org/abs/2507.02989)). 온톨로지가 CQ를 만족하는지 판정하게 한 OE-Assist(2025)에서도 최고 모델(o1-preview)의 macro-F1이 0.66이었고, 틀린 제안 때문에 사람에게 보여 주었을 때 전체 개선 효과가 통계적으로 유의하지 않았습니다([OE-Assist, 2025](https://arxiv.org/abs/2507.14552)).

### 실무 5단계 릴리스 관문과 운영 원칙

이상의 근거를 실무 개발 절차로 옮기면 5단계 릴리스 관문이 됩니다. 온톨로지는 만드는 기간보다 운영하는 기간이 훨씬 길므로, Git에 두고 변경할 때마다 CI에서 이 관문을 회귀 테스트로 돌려야 합니다. 모듈마다 URI 버전을 두거나(XD) 분기 태그(`master_2026Q3`, FIBO)를 붙이고, 청구 클래스는 보상 부서·계약 클래스는 상품 부서처럼 클래스와 셰이프마다 승인 책임 부서(소유자)를 지정해야 변경 검토가 굴러갑니다.

1. **질문 수집:** 업무 담당자의 실제 질문을 모아 CQ로 다듬습니다. LLM으로 후보를 뽑더라도 사람이 길이를 줄이고 계층을 정리합니다.
2. **LLM 초안 작성:** CQ 하나씩 이전 온톨로지 문맥을 비운 채 생성해 병합합니다. 여기까지는 아직 검증되지 않은 추출입니다.
3. **기계 관문 5종:** ① RDF 구문 검사(RDFLib) → ② 추론기 일관성 및 만족 불가능 클래스(공리 충돌로 인스턴스가 하나도 생길 수 없는 클래스) 검사(HermiT) → ③ OOPS! 치명·중요 함정 0건 → ④ CQ별 SPARQL 단위 테스트 통과 → ⑤ 표본 데이터 SHACL 검사. 하나라도 실패하면 초안 단계로 돌려보내고 첫 관문부터 다시 돕니다.
4. **사람 검토 관문:** 기계가 못 잡는 네 가지(클래스 계층 사슬, 정의역·치역 정확성, OntoClean 강성 제약, CQ별 누락 공리)를 도메인 전문가가 검토합니다.
5. **릴리스 태그:** 모든 관문을 통과한 버전에만 `2026Q3` 같은 태그를 붙여 검증된 지식으로 승격합니다.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 온톨로지 릴리스 관문. LLM 초안은 기계 관문 다섯 개와 사람 검토를 모두 통과해야 릴리스 태그를 받고, 실패하면 초안으로 돌아갑니다">
  <img src="/assets/images/ontology-release-gates.png" alt="온톨로지 릴리스 관문 흐름도. 사람이 다듬은 CQ와 LLM 초안이 RDF 구문, 추론기 일관성, OOPS! 함정, CQ별 SPARQL 테스트, 표본 데이터 SHACL 검사의 기계 관문 다섯 개와 사람 검토를 차례로 지나 2026Q3 같은 릴리스 태그를 받습니다. 어느 단계에서든 실패하면 빨간 점선을 따라 초안으로 돌아가 첫 관문부터 다시 돕니다." />
</a>

## 5. 지식 그래프 구축의 두 갈래: 테이블 매핑 vs 문서 추출

이제 개념 설계도(온톨로지) 위에 실제 데이터를 올려 지식 그래프를 만들 차례입니다. 1장에서 예고했듯 지식 그래프를 만드는 길은 크게 두 갈래이며, 두 길은 신뢰도와 한계가 정반대입니다.

- **길 1(테이블 매핑 그래프):** 사람이 검토한 규칙(R2RML)으로 데이터베이스 행을 기계적으로 옮깁니다. 구축 시점의 확률적 경계가 없고 검증된 지식이 되며, 다시 만들어도 매번 똑같습니다. 대신 테이블에서 빠진 채 메모에만 적힌 관계는 담지 못합니다.
- **길 2(문서 추출 그래프):** LLM이 손해사정 메모 같은 비정형 문서를 읽어 개체와 관계를 뽑습니다. 테이블에 없는 숨은 관계까지 포착하는 대신, 무엇을 뽑아 연결할지 LLM이 결정하므로 구축 시점 경계가 그래프 안에 남고 누락·중복·단절이 생깁니다.

아래 그림은 같은 보험 데이터에서 두 갈래가 어떻게 갈라지고, 마지막에 어떻게 출처를 달아 나란히 합쳐지는지 보여 줍니다.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 데이터에서 매핑 그래프와 추출 그래프가 만들어지는 두 경로. 메모의 연결은 코드가 있으면 규칙으로, 이름만 있으면 LLM으로 잇고, 어느 쪽이든 출처와 함께 연결 테이블에 쓴 뒤 graph/extracted로 매핑합니다. 물질화할 때는 구체화자와 PROV-O 출처를 붙여 단언합니다">
  <img src="/assets/images/kg-two-routes.png" alt="같은 보험 데이터에서 그래프를 만드는 두 경로 도식. 왼쪽은 claim, repair_shop, adjuster 테이블이 사람이 검토한 R2RML 매핑만 거쳐 graph/mapped가 되고, shop_id가 NULL인 청구에는 repairedAt 엣지가 없습니다. 오른쪽은 이름 옆에 코드(S07)가 적힌 손해사정 메모를 파싱한 뒤 규칙 또는 LLM 추출로 정비업체를 잇습니다. 이름을 repair_shop.shop_name과 대조해 shop:S07로 잇는 엔티티 연결과, 이름 옆 코드를 읽어 shop:S07로 잇는 규칙이 나란히 있고, 빨간 점선은 LLM이 그래프에 넣을 것을 정한 구축 시점 경계입니다. 두 길 모두 연결 테이블을 거쳐 graph/extracted로 매핑되고, 물질화할 때는 사실마다 단언된 트리플에 구체화자와 PROV-O 출처(메모, 실행)가 붙습니다. 사람 검토 큐에서 확인한 연결은 claim.shop_id를 채워 다음 매핑부터 graph/mapped에 들어갑니다." />
</a>

### RDF vs 속성 그래프(LPG): 무엇을 기준으로 고를까

두 갈래 중 어느 쪽을 택하든 먼저 그래프 저장 모델을 골라야 합니다. 시장은 RDF와 속성 그래프(Labeled Property Graph, LPG) 두 진영으로 나뉩니다.

- **RDF:** 모든 개체를 전역 주소(IRI)로 부르고 사실을 트리플로 적습니다. 트리플 묶음에 이름을 붙인 네임드 그래프(named graph)로 출처를 분리하기 좋고, OWL·SHACL·SPARQL 같은 W3C 표준 생태계가 바로 올라갑니다.
- **속성 그래프(LPG):** 노드와 엣지에 라벨과 키-값 속성을 자유롭게 붙입니다. Neo4j, Amazon Neptune 속성 그래프, Spanner Graph, Microsoft Fabric 그래프가 이 모델을 씁니다. 질의 표준은 전용 언어 GQL([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html))과 기존 SQL 안에서 그래프 패턴을 찾는 SQL/PGQ([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html))로 정리됐으며, Spanner Graph는 두 방식을 함께 지원합니다([Spanner Graph 개요](https://cloud.google.com/spanner/docs/graph/overview), [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries)).

의외로 두 모델의 이론적 표현력 차이는 작습니다. Hogan 등(2021)의 서베이는 속성 그래프와 방향성 엣지 라벨 그래프 사이에 정보 손실 없이 상호 변환이 가능하다고 정리합니다([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). 그래서 선택 기준은 표준과 도구입니다. OWL 추론·SHACL 검증·다조직 어휘 통합·문장 단위 출처 관리가 중요하면 RDF, 개발자에게 친숙한 순회 질의와 앱 로직 연동이 중요하면 속성 그래프가 편합니다.

실무에서 눈에 띄는 문법 차이는 엣지에 속성(예: 입고일)을 붙이는 방법입니다. "청구 CL00044가 대성모터스 7호점에 1월 12일 입고됐다"를 속성 그래프(Cypher)에서는 엣지 안에 곧바로 적습니다([Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/clauses/create/)).

```cypher
MATCH (c:Claim {claim_id: 'CL00044'}), (s:RepairShop {shop_id: 'S07'})
CREATE (c)-[:REPAIRED_AT {since: date('2026-01-12')}]->(s)
```

기존 RDF 1.1에서는 트리플 하나를 가리키기 위해 트리플 네 개로 풀어 써야 하는 번거로움이 있었지만, 작업 중인 RDF 1.2의 Turtle 주석 문법 `{| … |}`를 쓰면 트리플을 단언하면서 곧바로 엣지 속성을 붙일 수 있습니다([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)).

```turtle
VERSION "1.2"
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>
PREFIX shop:  <https://example.com/insurance/repair_shop/>

claim:CL00044 ins:repairedAt shop:S07 {| ins:since "2026-01-12"^^xsd:date |} .
```

Amazon Neptune에서 두 모델을 함께 운용할 때의 제약과 AWS 구현은 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서 자세히 다룹니다.

### 길 1: R2RML 매핑으로 만드는 검증된 그래프와 Q2 풀이 1단계

테이블 데이터를 RDF 그래프로 옮기는 W3C 표준이 R2RML(2012)입니다([W3C](https://www.w3.org/TR/r2rml/), CSV·JSON·XML까지 넓힌 상위 초안은 [RML-Core](https://kg-construct.github.io/rml-core/spec/docs/)). 원리는 간단합니다. 테이블(또는 SQL 뷰) 하나를 받아 주어 맵으로 각 행의 고유 IRI를 만들고, 술어-목적어 맵으로 열 값이나 외래 키 조인을 그래프 간선으로 바꿉니다.

아래 R2RML 규칙은 `claim` 테이블의 모든 행을 `graph/mapped`라는 네임드 그래프에 `ins:Claim`으로 옮기고, `shop_id`와 `adjuster_id`로 정비업체·손해사정인을 연결합니다.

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

1장에서 본 `'AG'` 역할 코드처럼 DDL에 없는 업무 규칙도 `rr:sqlQuery` 안에 한 번 적어 두면 이후 모든 질의가 일관되게 따릅니다([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). 반면 외래 키만 기계적으로 옮기는 W3C Direct Mapping([2012](https://www.w3.org/TR/rdb-direct-mapping/))은 이런 값 기반 업무 규칙을 담지 못합니다.

매핑을 실행하는 방법은 두 가지입니다.
- **가상 A-Box(OBDA, Virtual Knowledge Graph):** 데이터를 옮기지 않고 원본 DB에 둔 채, Ontop 같은 엔진이 SPARQL 질의를 SQL로 바꿔 실시간 실행합니다([Ontop](https://ontop-vkg.org/guide/)). 최신 데이터와 원본 권한을 그대로 유지하는 대신 추론 범위가 RDFS·OWL 2 QL로 제한됩니다.
- **물질화한 A-Box:** 매핑 결과를 트리플 저장소에 미리 적재합니다. 그래프 질의가 빠르고 규칙 추론이 자유롭지만, 적재 주기만큼 데이터가 낡고 접근 권한을 저장소에 다시 설정해야 합니다.

이제 이 매핑 그래프 위에서 Q2("기준 청구 `CL00044`와 정비업체·손해사정인이 모두 같고 접수일이 앞뒤 365일 이내인 다른 청구")를 SPARQL 한 번으로 풀어 봅시다.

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

합성 데이터를 매핑해 `graph/mapped`에 이 질의를 실행하면 `CL00061`, `CL00086` 등 47건이 정확히 나옵니다(`morph-kgc`와 `pyoxigraph`로 확인). 테이블에 기록된 관계는 단 한 건도 빠짐없이 나오며, 다시 실행해도 매번 똑같습니다.

그런데 여기에 중요한 사각지대가 있습니다. R2RML 규칙상 열 값이 `NULL`이면 트리플을 만들지 않습니다. 합성 데이터 청구 1,200건 중 184건(15%)은 `shop_id`가 비어 있고 정비업체 이름이 손해사정 메모에만 적혀 있습니다. 그래서 Q2 조건에 해당하는 청구 중 `CL00023`을 포함한 9건이 위 질의에서 아무 경고 없이 조용히 빠집니다. 바로 이 빈칸 때문에 문서에서 관계를 뽑는 두 번째 길이 필요합니다.

### 길 2: 문서에서 LLM으로 추출하는 그래프의 세 가지 결함

고전 정보 추출 파이프라인은 라벨 데이터로 개체 탐지·관계 분류 모델을 따로 학습해야 해서 스키마가 바뀔 때마다 재학습이 필요했습니다. LLM 추출은 프롬프트만으로 곧바로 시작할 수 있다는 매력이 있지만, 2024년 이후 실증 연구들은 LLM이 만든 그래프에 세 가지 구조적 결함이 반복된다고 보고합니다.

#### 결함 1. 스키마 폭증: 같은 관계가 수백 개 이름으로 갈라짐

LLM에게 스키마 없이 관계를 뽑으라 하면 문장마다 비슷한 뜻을 제각각 다른 이름으로 짓고, 반대로 큰 스키마를 통째로 프롬프트에 넣으면 컨텍스트 창 한도에 금세 부딪힙니다([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)).

실제로 KGGen(Stanford·토론토대·FAR AI, NeurIPS 2025) 논문이 100만 자 소설 한 권에 Microsoft GraphRAG 추출을 돌리자 관계 981개에 관계 유형이 무려 966개나 나왔습니다. 표본 100개 중 형식이 맞는 트리플은 GraphRAG 0개(술어 대신 긴 설명문을 남기기 때문), OpenIE 55개, KGGen 98개였습니다([Mo et al., 2025](https://arxiv.org/abs/2502.09956)).

이를 줄이려는 시도가 두 방향입니다.
- **KGGen(추출 후 LLM 군집 병합):** 엔티티를 먼저 뽑고 관계를 추출한 뒤, 임베딩으로 비슷한 후보를 묶어 LLM이 시제·단복수·약어를 대표 이름으로 합칩니다. 소설 100만 자에서 엔티티를 22.4% 줄였지만, 병합에 든 토큰(315만)이 추출 자체(222만)보다 많았고 과잉 병합과 미병합이 모두 남았습니다. 또 기사 100편에서 추출 KG의 사실 보존율을 QA로 재는 MINE-1 벤치마크에서 점수가 추출 모델에 따라 Claude 3.5 Sonnet 73% ~ Gemini 2.0 Flash 44%(29%p 차이), GPT-4o 고정 시 방법별 KGGen 66% / GraphRAG 48% / OpenIE 30%(36%p 차이)로 크게 출렁였습니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297)).
- **EDC(Extract-Define-Canonicalize, NUS, EMNLP 2024):** OpenIE로 뽑은 관계마다 LLM이 자연어 정의를 먼저 쓰고, 그 정의의 임베딩으로 기존 스키마 후보와 맞춰 LLM이 동일 여부를 확정합니다([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)). "is brother of"와 "is main villain of"를 단어 유사도 때문에 잘못 합치던 기존 CESI보다 정밀도가 크게 올라, WebNLG에서 관계 유형 529개를 200개로 줄이며 정밀도 0.956(CESI 0.724)을 얻었습니다. 다만 관계 정규화만 다루며 엔티티 중복 제거는 별개입니다.

#### 결함 2. 그래프 단절: 개별 사실은 정확한데 조각조각 끊겨 있음

문장 하나하나에서 정확한 트리플을 뽑았더라도 그래프 전체가 이어지지 않으면 멀티홉 탐색이 작동하지 않습니다. Chen 등(A*STAR 등, 2026)은 최대 약연결 성분 비율($$F_{GC}$$)로 그래프 연결성을 측정했습니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297)).

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

$$V$$는 전체 노드 집합, $$C_{\max}$$는 엣지 방향을 무시했을 때 가장 크게 하나로 이어진 덩어리입니다. 예를 들어 노드 1,000개짜리 청구 그래프에서 가장 큰 덩어리가 150개뿐이라면 $$F_{GC} = 0.15$$이고, 나머지 850개 노드에서 출발한 탐색은 그 덩어리에 영영 닿지 못합니다. (단, `"it"` 같은 허브 노드 하나가 값을 인위적으로 끌어올릴 수 있어 단독 품질 지표로는 쓰지 않습니다.)

아동 정신 건강 논문 17편을 2026년 모델들로 추출한 v2(2026-08) 결과를 보면 놀라운 현상이 드러납니다.

| 추출 모델 (v2) | 초기 추출 $$F_{GC}$$ | 복합 노드 분할 후 | 분할 + 상위 개념 추상화 후 |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

개별 트리플의 의미 정확도가 가장 높았던 GPT-5.4(4.83/5점)의 그래프가 오히려 가장 잘게 끊겨 있었습니다(0.004). 문장에 충실하게 구체적인 명사구를 그대로 노드로 삼을수록 노드 이름이 서로 겹치지 않아 그래프가 조각나기 때문입니다. 복합 노드를 쪼개고 상위 개념으로 묶어 주는 후처리 없이는 멀티홉 그래프가 만들어지지 않습니다.

#### 결함 3. 정답 엔티티 누락: 아예 그래프에 안 들어간 사실

Han 등(Michigan State Univ. 등, KDD 2026 v4)이 LlamaIndex KG 추출기로 만든 그래프를 조사한 결과, 정답에 필요한 엔티티가 HotPotQA에서 65.8%, NQ에서 65.5%만 그래프에 들어 있었습니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)). 정답 엔티티의 약 3분의 1이 추출 단계에서 아예 사라졌고, 그래프에 없는 사실은 아무리 좋은 그래프 탐색기를 돌려도 찾을 수 없습니다.

### 같은 대상을 묶고(엔티티 해소), 출처와 시간을 남기는 법

문서 추출 그래프를 실무에서 쓸 수 있게 다듬으려면 엔티티 해소, 사실 단위 출처, 사람 검토, 시간 관리 네 장치가 필요합니다.

#### 1) 엔티티 해소(Entity Resolution): 세 가지 수준

메모에 "대성모터스 7호점", "대성 모터스 7호점", "대성모터스(7호점)"이 섞여 있을 때 하나로 합치지 못하면 Q2 결과가 세 덩어리로 갈라집니다. 통계학의 레코드 연결([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049))과 블로킹 기법([Papadakis et al., 2019](https://arxiv.org/abs/1905.06167))에서 이어져 온 실무 해법은 비용과 정확도 순으로 세 단계입니다.

- **문자열 정확 일치:** Microsoft GraphRAG([Edge et al., 2024](https://arxiv.org/abs/2404.16130))와 LightRAG([Guo et al., 2024](https://arxiv.org/abs/2410.05779))가 기본으로 씁니다. 싸고 결정적이지만 띄어쓰기 하나만 달라도 별도 노드가 됩니다.
- **임베딩 후보 + LLM 병합:** KGGen이나 Zep의 Graphiti([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956))가 씁니다. 별칭을 잡는 대신 해소 자체가 또 하나의 확률적 경계가 되며 토큰 비용이 큽니다.
- **마스터 연결 + 사람 검토 큐:** 보험 예제처럼 `repair_shop` 마스터 테이블이 이미 있다면 메모 표기끼리 합치려 애쓰기보다 기존 마스터 IRI(`shop:S07`)에 직접 연결(엔티티 연결)하고, 자동 판정이 엇갈리는 항목만 사람 검토 큐로 보냅니다.

실제로 사람과 LLM을 어떻게 섞어야 가장 효율적인지 검증한 Tsaneva 등(WU Vienna 등, 2025)의 연구가 명확한 답을 줍니다([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)). 컴퓨터 과학 그래프 추출기 SCICERO(도메인 온톨로지 타입 검사 포함, 모의 실험 A 기준선 F1 77%)를 바탕으로 9개 워크플로를 비교한 결과:
- LLM만으로 검증하면(Claude Sonnet) F1이 71%로 오히려 떨어졌습니다.
- SCICERO와 LLM의 판정이 엇갈린 트리플(전체의 13% 미만)만 사람에게 보내는 워크플로 5가 실험 A F1 82%, 박사 과정 연구자 4명이 직접 평가한 실험 B에서도 F1 79%(기준선 75%)로 가장 안정적이었습니다. (사람이 전체를 다 본 워크플로 2는 평가자 편차 때문에 재현율이 77% → 42%로 급락했고, 완전 자동 워크플로 8은 모델에 따라 들쭉날쭉했습니다.)
즉 LLM은 기존 검사기 옆의 '둘째 의견'으로 쓰고, 사람의 시간은 의견이 갈린 항목에 집중하는 편이 가장 효과적입니다.

#### 2) 사실 단위 출처: 검증된 지식과 섞이지 않게 격리하기

검증된 테이블 매핑과 검증되지 않은 문서 추출을 같은 시스템에 두려면 출처(provenance)로 철저히 격리해야 합니다.
- **네임드 그래프:** 테이블 매핑은 `graph/mapped`, 문서 추출은 `graph/extracted`에 담아 질의 시 원하는 층만 선택하거나 둘을 구분해 읽습니다.
- **가상 A-Box(OBDA)에서 쓰는 방식:** 메모에서 뽑은 연결을 `claim_shop_link(claim_id, shop_id, note_id, run_id)` 테이블에 적재한 뒤, 아래와 같이 `graph/extracted`로 R2RML 매핑 하나를 추가합니다.

```turtle
@prefix rr:  <http://www.w3.org/ns/r2rml#> .
@prefix ins: <https://example.com/insurance#> .

<#ClaimShopLinkMap>
  rr:logicalTable [ rr:tableName "claim_shop_link" ] ;
  rr:subjectMap [
    rr:template "https://example.com/insurance/claim/{claim_id}" ;
    rr:graphMap [ rr:constant <https://example.com/insurance/graph/extracted> ]
  ] ;
  rr:predicateObjectMap [
    rr:predicate ins:repairedAt ;
    rr:objectMap [ rr:template "https://example.com/insurance/repair_shop/{shop_id}" ]
  ] .
```

- **트리플 저장소에 물질화할 때:** RDF 1.2의 주석 문법 `{| … |}`와 [PROV-O](https://www.w3.org/TR/prov-o/)로 트리플을 단언하면서 동시에 구체화자(`~ stmt:...`)에 메모 ID와 추출 실행 ID를 붙입니다. (`<< … >>`만 쓰면 트리플이 단언되지 않아 일반 패턴 검색에 안 걸리므로 주의해야 합니다.) 검토자가 "메모 CL00023의 첫 문장에서 나왔다"까지 바로 확인할 수 있어야 사람 검토 큐가 굴러갑니다.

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

#### 3) 시간 그래프: 변하는 사실을 덮어쓰지 않기

보험 계약이나 담당자는 시간에 따라 바뀝니다. Zep의 Graphiti(2025)는 엣지마다 유효 시간(`valid_at`, `invalid_at`)과 기록 시간(`created_at`, `expired_at`)을 분리해 저장합니다([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)). 새 사실이 기존 사실과 충돌하면 옛 엣지를 지우는 대신 `invalid_at`을 닫아, "1월에 유효했던 사실"과 "2월 15일 당시 시스템이 알고 있던 사실"을 모두 조회할 수 있습니다. 다만 무엇이 모순인지는 LLM이 판단하므로 시간 갱신에도 구축 시점 경계가 남습니다.

### 비정형 데이터의 시맨틱 레이어와 Q2 풀이 2단계

"비정형 데이터의 시맨틱 레이어"는 문서의 메타데이터와 본문 속 개체를 기존 온톨로지·카탈로그 식별자에 연결해 정형 데이터와 한 축으로 잇는 작업을 뜻합니다([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). 보험 예제에서는 두 층으로 나뉩니다.

1. **문서 머리말 메타데이터(규칙):** 메모 상단의 `"계약: P00757"`, `"담당: AJ03"`은 LLM 없이 규칙으로 `ins:Policy`·`ins:Adjuster` IRI에 연결합니다. 결정적이지만 검토 전에는 미검증 추출입니다.
2. **본문 엔티티 연결(규칙 + LLM):** `"대성모터스 7호점(S07)으로 안내"`처럼 코드가 함께 적힌 메모는 규칙으로 `shop:S07`에 잇고, 코드 없이 상호만 적힌 메모에만 `repair_shop.shop_name`과 대조하는 LLM을 씁니다. (실제 현업 메모는 코드 없이 이름만 적힌 경우가 많을 것으로 추정합니다.)

이렇게 뽑은 결과를 `claim_shop_link` → `graph/extracted`로 매핑한 뒤, 앞서 본 Q2 SPARQL 질의를 실행해 보겠습니다.
- `FROM <.../graph/mapped>`만 주면 테이블에 기록된 47건이 나옵니다.
- `graph/extracted`를 함께 포함하면 메모에만 있던 `CL00023` 등 9건이 더해져 총 56건의 빠짐없는 후보 집합이 됩니다(`morph-kgc` + `pyoxigraph` 확인). 행마다 어느 층에서 왔는지 구분하려면 `FROM NAMED`와 `GRAPH ?g`를 함께 씁니다(`FROM`만 주면 이름이 합쳐져 `GRAPH ?g`가 매칭되지 않습니다).
- 추출에는 누락 보장이 없으므로, 예제에서는 `shop_id`가 빈 184건 대비 연결 건수(못 이은 메모 0건)를 대조했고, 실무에서는 표본 감사로 확인한 연결 정확도와 못 이은 메모 수를 답과 함께 보고해야 합니다. 사람이 확인한 연결은 원본 `claim.shop_id`에 반영해 다음 주기부터 검증된 `graph/mapped`로 승격합니다.

운영 환경에서 이런 구조적 결합이 효과를 낸 대표 사례가 LinkedIn의 고객 지원 티켓 그래프(SIGIR 2024)입니다([Xu et al., 2024](https://arxiv.org/abs/2404.17723)). 티켓의 요약·설명·우선순위 같은 정해진 필드는 규칙으로, 나머지는 LLM으로 파싱해 트리 노드로 만들고 티켓 간 링크 필드와 임베딩으로 연결한 뒤 LLM이 Cypher로 조회했습니다. 그 결과 MRR(첫 정답 순위 역수의 평균)이 0.522에서 0.927(+77.6%)로 올랐고, 지원팀 무작위 A/B 테스트에서 이슈 해결 시간 중앙값이 7시간에서 5시간으로 28.6% 단축됐습니다. (단일 기업 내부 사례이며, 정형 필드를 규칙으로 옮긴 구조화 효과가 크게 기여한 것으로 보입니다.)

## 6. 정형 데이터 질의(경로 A): LLM이 고르고 엔진이 계산하게 만드는 세 방식

이제 검증된 모델 위에서 데이터베이스 엔진이 답을 계산하는 경로 A(정형 데이터 질의)를 깊이 살펴보겠습니다. 경로 A는 LLM에게 얼마나 넓은 자유를 허용하느냐에 따라 A-1 OBDA, A-2 온톨로지 기반 text-to-SQL·SPARQL, A-3 시맨틱 레이어 지표 컴파일 세 가지로 나뉩니다. 아래 표에서 A-1에서 A-3으로 갈수록 LLM이 직접 작성하는 범위가 좁아지고 엔진과 검사기의 책임이 커지는 흐름을 먼저 확인하세요.

| 방식 | LLM이 작성하는 것 | 실행 전 검사 | 질의 시점 경계와 선택 범위 | 대표 근거 |
|---|---|---|---|---|
| **A-1. OBDA(가상 지식 그래프)** | SPARQL 질의 전체 | 없음(매핑 없는 개념은 빈 결과 반환) | LLM이 SPARQL 작성 직후(조인·필터 포함한 자유 질의) | [Sequeda et al.(2023)](https://arxiv.org/abs/2311.07509) (SPARQL 54.2% vs DDL SQL 16.7%) |
| **A-2. 온톨로지 기반 text-to-SQL·SPARQL** | SPARQL 또는 SQL 질의 전체 | 온톨로지 규칙 기반 결정적 검사기(위반 시 재작성) | 검사 통과한 마지막 재작성 직후(자유 질의) | OBQC(72.55%), NaVQA |
| **A-3. 시맨틱 레이어 지표 컴파일** | 관리 목록 속 지표·차원·필터 이름 | 이름·조인·그레인(행 하나가 뜻하는 단위) 정적 검증(범위 밖 질문은 거절) | 이름 선택 직후, SQL 생성 전(제한된 목록 선택) | dbt MetricFlow, SPC·OntologyBench(프리프린트) |

아래 그림은 같은 보험 테이블 위에서 A-1·A-2와 A-3의 확률적 경계가 어디에 놓이는지 나란히 비교합니다. A-1과 A-3 모두 최종 SQL은 엔진이 만들지만, A-1은 LLM이 자유로운 SPARQL을 직접 짜는 반면 A-3은 LLM이 지표·차원 이름만 고르고 조인·그레인·집계는 컴파일러가 고정합니다.

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 테이블 위의 세 정형 경로. A-1에서는 LLM이 SPARQL 자유 질의를 작성하고, A-3에서는 관리되는 목록에서 지표와 차원 이름을 고르므로 조인과 SQL을 LLM이 정하지 않습니다. 다만 MetricFlow에서는 '지난 분기'를 날짜 범위로 바꾸는 일이 LLM에 남습니다. A-2는 실행 전에 검사기가 질의를 검증하고 실패하면 LLM이 최대 세 번 다시 작성하므로, 경계가 검사를 통과한 마지막 재작성 뒤에 있습니다">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="세 정형 경로를 나란히 그린 흐름도. 왼쪽 A-1 OBDA에서는 LLM이 Q2의 SPARQL을 자유 질의로 작성하고, 질의 시점 경계 뒤에서 엔진이 T-Box 재작성과 R2RML 펼치기로 claim 자기 조인 SQL을 만들며, 옆의 점선 상자 A-2는 실행 전 검사와 최대 세 번의 재작성을 더한다. 오른쪽 A-3 시맨틱 레이어에서는 LLM이 Q1의 지표와 차원 이름을 관리되는 목록에서 고르고 지난 분기를 2026-07-01부터 2026-09-30까지의 날짜 범위로 쓰며, 경계 뒤에서 컴파일러가 payment와 claim의 조인과 SUM 집계 SQL을 만든다. 빨간 주석은 LLM이 SQL을 작성하지 않으므로 조인, 그레인, 집계를 정하지 않지만 날짜 범위는 여전히 쓴다고 적는다." />
</a>

### A-1. OBDA(가상 지식 그래프): SPARQL이 SQL로 펼쳐지는 원리

"데이터를 그래프 DB로 옮기지 않고도 온톨로지 추론이 반영된 질의를 SQL 데이터베이스에서 바로 돌릴 수 있을까?" 이 질문의 해답이 OBDA(Ontology-Based Data Access), 즉 가상 지식 그래프(Virtual Knowledge Graph, VKG)입니다.

원리는 두 단계로 이해하면 쉽습니다.
1. **재작성(Rewriting):** 사용자가 "모든 계약(`Policy`)을 찾아 줘"라고 물으면, 엔진이 온톨로지 규칙을 거꾸로 따라가며 "자동차보험(`AutoPolicy`)도 계약이고, 청구가 가리키는 대상(`claimOf`의 치역)도 계약이고, 고객을 가진 대상(`heldBy`의 정의역)도 계약이네"라고 질의를 여러 조건의 합집합(`UNION`)으로 넓힙니다.
2. **펼치기(Unfolding)와 최소화:** 넓힌 질의의 각 조각을 R2RML 매핑 규칙대로 SQL로 바꾼 뒤, 서로 포함되는 중복 줄을 지워 간결한 SQL을 DB에서 실행합니다.

형식적으로 가상 지식 그래프는 온톨로지 $$\mathcal{T}$$, 매핑 $$\mathcal{M}$$, DB 스키마 $$\Sigma$$의 묶음 $$P = (\mathcal{T}, \mathcal{M}, \Sigma)$$이며([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)), 모든 모델에서 참인 확실한 답(certain answer)을 구합니다. 이를 SQL로 바꿀 수 있는 수학적 근거가 DL-Lite(OWL 2 QL의 바탕)의 1차 논리 재작성 가능성이며, 대표 알고리즘이 PerfectRef입니다([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x); [W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)).

보험 예제의 공리 여섯 개로 실제 SQL이 어떻게 만들어지는지 따라가 보겠습니다.

| 번호 | 공리 | 쉬운 뜻 |
|---|---|---|
| I1 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ | 자동차보험 계약은 계약입니다 |
| I2 | $$\exists \mathsf{claimOf}^{-} \sqsubseteq \mathsf{Policy}$$ | 청구가 가리키는 대상은 계약입니다(`claimOf` 치역) |
| I3 | $$\exists \mathsf{claimOf} \sqsubseteq \mathsf{Claim}$$ | `claimOf`로 계약을 가리키는 출발점은 청구입니다(`claimOf` 정의역) |
| I4 | $$\exists \mathsf{heldBy}^{-} \sqsubseteq \mathsf{Customer}$$ | 계약의 소유자는 고객입니다(`heldBy` 치역) |
| I5 | $$\exists \mathsf{heldBy} \sqsubseteq \mathsf{Policy}$$ | 소유자를 가진 대상은 계약입니다(`heldBy` 정의역) |
| I6 | $$\mathsf{Policy} \sqsubseteq \exists \mathsf{heldBy}$$ | 모든 계약에는 계약자가 있습니다 |

"모든 계약" 질의($$q(x) \leftarrow \mathsf{Policy}(x)$$, Datalog 표기에서 $$\leftarrow$$는 오른쪽 조건으로 왼쪽 결과를 도출함을, $$\ast$$는 임의의 존재 값을 뜻합니다)에 I1·I2·I5를 거꾸로 적용하면 $$\mathsf{AutoPolicy}(x)$$, $$\mathsf{claimOf}(\ast, x)$$, $$\mathsf{heldBy}(x, \ast)$$ 세 가지가 추가되고, I6은 다시 $$\mathsf{Policy}(x)$$로 돌아오므로 재작성이 끝납니다. 이를 SQL로 펼치면 네 줄의 `UNION`이 됩니다.

```sql
SELECT policy_id FROM policy                                         -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product LIKE '%자동차보험%'   -- AutoPolicy(x)
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL        -- claimOf(*, x)
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;    -- heldBy(x, *)
```

여기서 재미있는 점이 두 가지 드러납니다. 둘째·넷째 줄은 첫째 줄(`SELECT policy_id FROM policy`)에 포함되므로 최소화 단계에서 깔끔하게 지워집니다. 반면 셋째 줄(`claim` 테이블의 `policy_id`)은 살아남습니다. 만약 `policy` 마스터 테이블에서 계약 행이 누락됐더라도 `claim`이 그 계약 번호를 참조하고 있으면, 치역 공리 I2에 따라 "그 번호도 계약"이라는 사실이 결과에 포함됩니다. 열린 세계의 추론이 마스터 데이터 누락까지 드러내는 순간입니다.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 질의 A의 재작성 트리. 원자 Policy(x)에 공리 I1, I2, I5를 거꾸로 적용해 새 원자가 생기고, I6은 Policy(x)로 되돌아가 재작성이 멈춥니다. 네 원자가 UNION SQL의 네 줄이 됩니다. 그림의 product = 'AUTO'는 본문 SQL의 product LIKE '%자동차보험%' 조건을 줄여 쓴 것입니다">
  <img src="/assets/images/perfectref-tree.png" alt="뿌리 원자 Policy(x)가 I1, I2, I5에 따라 AutoPolicy(x), claimOf(*, x), heldBy(x, *)의 세 가지로 나뉘고, heldBy(x, *)에 I6을 적용하면 Policy(x)로 돌아가 멈추는 재작성 트리. 아래에는 네 원자에 대응하는 SELECT 네 줄을 UNION으로 묶은 SQL이 있고, 최소화하면 policy 테이블을 읽는 첫째 줄과 claim 테이블을 읽는 셋째 줄만 남는다고 표시돼 있다." />
</a>

최소화 효과는 조인 질의에서 더 크게 나타납니다. "청구가 있는 계약" $$q(x) \leftarrow \mathsf{Policy}(x), \mathsf{claimOf}(y, x), \mathsf{Claim}(y)$$는 정의역·치역 공리 I2·I3 덕분에 앞뒤 타입 조건이 중복으로 판명돼 `SELECT DISTINCT policy_id FROM claim WHERE policy_id IS NOT NULL` 단 한 줄로 줄어듭니다. 이론상 최악의 경우 재작성된 SQL 길이가 지수적으로 길어질 수 있지만([Kikot et al., 2012](https://arxiv.org/abs/1202.4193); [Gottlob et al., 2014](https://doi.org/10.1016/j.artint.2014.04.004)), Ontop은 클래스·속성 계층을 매핑에 미리 합쳐 두는 T-매핑으로 실무 질의 대부분을 두 개 이하의 결합 질의(`UNION` 없는 단일 `SELECT ... WHERE` 블록)로 압축합니다([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)).

Q2의 SPARQL도 같은 원리로 펼치면 `claim` 테이블의 깔끔한 자기 조인 SQL 한 번이 됩니다(이해를 위해 손으로 옮긴 동치 SQL).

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

OBDA를 쓸 때 알아야 할 제약은 두 가지입니다. 첫째, SQL 재작성은 OWL 2 QL 안에서만 성립하므로 추이적 속성(`subsidiaryOf`)이나 `owl:sameAs`가 필요하면 SQL `WITH RECURSIVE` 공통 테이블 식(Common Table Expression, CTE)이나 물질화를 따로 써야 합니다([Artale et al., 2009](https://arxiv.org/abs/1401.3487)). 둘째, SQL의 3값 논리(`NULL = 'S07'`은 `UNKNOWN`) 때문에 `shop_id`가 빈 청구는 조인에서 빠지고, `NOT IN` 같은 부정 질의는 NULL 하나만 섞여도 빈 결과를 낼 수 있어 NULL 열을 먼저 점검해야 합니다([Libkin, 2015](https://doi.org/10.4230/LIPIcs.ICDT.2015.1)).

### A-2. 온톨로지 기반 질의 생성·검증: LLM이 짜고 규칙이 걸러 내기

A-1에서는 LLM이 문법은 맞지만 온톨로지 관계 방향이 틀린 SPARQL을 써도 그대로 실행됩니다. A-2는 실행 직전에 결정적 검사기를 세워 오류를 걸러 내고 LLM에게 고치게 합니다.

#### 1) OBQC: 온톨로지 규칙 8개로 SPARQL 형 검사하기

Allemang & Sequeda(2024)가 손해보험 벤치마크의 정확도를 42.88%에서 72.55%로 끌어올린 핵심이 OBQC(Ontology-based Query Check)입니다([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). OBQC는 LLM을 쓰지 않고, 생성된 SPARQL의 그래프 패턴에 8가지 규칙을 돌려 위반 사항을 최대 세 번 LLM에 돌려보냅니다.

| 규칙 | 무엇을 검사하는가 | 수리 루프에서 작동한 비율 |
|---|---|---|
| Domain / Range | 주어·목적어가 정의역·치역에 맞는가 | 4.69% / 0.43% |
| **Double Domain** | 같은 주어를 공유하는 두 속성의 정의역이 양립하는가 | 37.47% |
| Double Range | 같은 목적어를 공유하는 두 속성의 치역이 양립하는가 | 0.06% |
| **Domain Range** | 앞 트리플의 목적어(치역)가 다음 트리플의 주어(정의역)와 맞는가 | 22.78% |
| Incorrect Property | 온톨로지에 실제로 선언된 속성인가 | 4.26% |
| **IRI / Subject Output** | 사람이 읽을 값이 아니라 내부 IRI나 주어를 SELECT 했는가 | 18.40% / 11.91% |

예를 들어 LLM이 배경 지식만 믿고 청구를 계약(`Policy`)에 바로 연결하면, 실제 온톨로지에서는 청구가 계약 담보 상세(`PolicyCoverageDetail`)에 붙으므로 치역 규칙에 즉시 걸립니다. 세 번 안에 못 고치면 실행하지 않고 '모름'을 돌려줍니다.

다만 OBQC에는 숨은 한계가 있습니다. 첫째, 형 검사만 하므로 필터 조건이나 집계 함수가 틀린 질의는 그대로 통과합니다. 둘째, 공개 검사기가 하위 클래스 관계가 없는 클래스를 서로소로 간주해 버려, 손해사정인이 자기 차를 자사 보험에 든 경우(`Adjuster`이면서 동시에 `Customer`) 같은 정당한 교차 질의를 거짓 오류로 잡을 수 있습니다.

#### 2) 조용한 실패(Silent Failure)와 NaVQA

실무에서 가장 위험한 오류 중 하나는 에러가 나지 않고 빈 결과(`0건`)가 돌아오는 경우입니다. 표준 온톨로지를 들여오면 클래스가 수백 개인데 실제 DB에 매핑된 요소는 일부뿐입니다. LLM이 매핑되지 않은 그럴듯한 개념으로 SPARQL을 쓰면 문법도 맞고 실행도 되지만 결과는 빈 목록이 나오고, 사용자는 "해당 청구가 없구나"라고 오해합니다.

NaVQA(IJCAI 2026)는 매핑이 실제로 연결된 요소와 그 상위 계층·정의역·치역만 추린 '활성 온톨로지' 안에서만 LLM이 질의를 짜게 제한했습니다([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)). 비교 기준(SPARQLGEN)은 조용한 실패가 1홉 7% → 2홉 38% → 3홉 이상 60%로 치솟았지만, NaVQA는 1% → 3% → 6%에 묶었고 GPT-5의 세 데이터셋 평균 F1도 52.94%(CoT-SPARQL 31.07%)로 높였습니다.

#### 3) 스키마 위생과 스키마 연결(Schema Linking)

A-2의 출발선은 원본 스키마 자체의 가독성입니다.
- **식별자 이름:** 비전문가가 뜻을 알기 어려운 약어 열 이름을 자연스러운 이름의 뷰로 바꾸는 것만으로 정확도가 오릅니다([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)).
- **힌트와 열 설명:** BEAVER에서 테이블·조인 키·열 정답 힌트를 주자 ReFoRCE 모델 평균 정확도가 9.5% → 18.9%로 두 배가 됐고([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)), BIRD 실험에서도 Qwen2 72B가 만든 열 설명을 붙이자 GPT-4o 정확도가 0.3013 → 0.3678로 올랐습니다([Wretblad et al., 2024](https://arxiv.org/abs/2408.04691)). 다만 스키마만으로 뜻을 알 수 없는 모호한 열은 LLM 설명도 부정확하므로 도메인 전문가가 직접 써야 합니다.
- **스키마 연결 오류:** 질문 단어를 테이블·열·값에 연결하는 단계(schema linking)가 BEAVER 실패 사례 275건 중 35.2%를 차지했습니다. 이 선택 자체를 관리되는 이름 목록으로 좁히는 해법이 바로 A-3 시맨틱 레이어입니다.

### A-3. 시맨틱 레이어: Q1을 지표 컴파일로 고정하기

시맨틱 레이어는 웨어하우스 테이블 위에 지표(metric, 집계 식), 차원(dimension, 묶고 거르는 기준), 엔티티(entity, 조인 키가 되는 대상)와 조인 경로를 미리 선언해 두는 층입니다. 질문이 들어오면 LLM은 관리 목록에서 이름만 고르고, 엔진이 DB 방언에 맞는 SQL을 결정적으로 컴파일합니다.

2026년 12월 기준 주요 제품들은 선언 방식에 따라 세 부류로 나뉩니다.

| 방식 | 조인과 지표를 선언하는 곳 | LLM이 고르는 것 | 대표 한계 |
|---|---|---|---|
| **지표 중심:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | 시맨틱 모델의 엔티티와 지표(엔진이 요청마다 조인 탐색) | 지표·차원·필터 이름 | 조인 최대 2홉(3테이블) |
| **모델 중심:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | 모델·큐브 파일에 미리 적은 조인(explore·뷰로 노출) | explore·뷰 안의 필드 | 미리 정한 뷰 밖 조합 불가 |
| **웨어하우스 내장:** [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | 논리 테이블·관계·차원·지표를 담은 스키마 객체 | SELECT 문의 지표·차원 | 해당 웨어하우스 종속 |

에이전트는 이 목록을 API나 MCP 도구로 읽습니다. 예를 들어 dbt MCP 서버는 `list_metrics`, `get_dimensions`로 목록을 보여 주고, `query_metrics`로 실행하며, `get_metrics_compiled_sql`로 컴파일된 SQL만 꺼내 재실행·감사할 수 있게 합니다([dbt MCP 도구 목록](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)).

#### Q1 풀이: dbt MetricFlow YAML이 SQL로 바뀌는 과정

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

이제 Q1이 들어오면 LLM은 `total_paid_amount`, `claim__loss_region`, 분기 단위 `metric_time` 세 이름만 고릅니다. (예제에서 `payment` 테이블은 실제 지급이 완료된 건만 담으므로 별도 `claim.status` 필터 없이도 지급 완료 청구만 집계됩니다. 단, MetricFlow는 기간을 ISO 8601 타임스탬프나 {% raw %}`{{ TimeDimension('metric_time', 'quarter') }} >= '2026-07-01'`{% endraw %} 식으로 받으므로 "지난 분기"를 2026년 12월 14일 기준 2026년 3분기로 바꾸는 일은 LLM에 남습니다([MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format)처럼 `last quarter` 상대 기간을 엔진이 직접 해석하는 도구를 쓰면 이 판단도 이름 고르기로 줄어듭니다.) 컴파일러가 만들어 내는 SQL은 아래와 같습니다.

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

이 모델에는 지역 차원이 `claim__loss_region` 하나뿐이라 LLM이 고객 지역이나 정비업체 지역으로 헷갈릴 여지가 아예 사라집니다. 만약 고객 지역을 쓰고 싶다면 `payment → claim → policy → customer`(3홉)가 필요해 MetricFlow의 2홉 제한에 걸리므로 `claim` 모델에 고객 지역을 미리 붙여 두어야 합니다([dbt join logic](https://docs.getdbt.com/docs/build/join-logic)). 또 모델에 정의하지 않은 질문에는 아예 답하지 않습니다([SPC, 2026](https://arxiv.org/abs/2608.16663)).

#### 실무에서 가장 자주 터지는 집계 버그: 그레인, 팬 트랩, 캐즘 트랩

시맨틱 레이어가 진짜 빛을 발하는 순간은 그레인(grain, 테이블 한 행이 뜻하는 단위)이 다른 테이블을 함께 집계할 때입니다. `policy`는 계약당 1행이지만, `payment`는 지급당 1행입니다.

예제 데이터의 계약 `P00003`을 봅시다. 연 보험료(`annual_premium`)는 120만 원이고, 이 계약 아래 청구 두 건(`CL00710`, `CL00846`)에 지급이 한 번씩 있어 총 지급액은 10,023,366원입니다. 만약 LLM이 `policy`, `claim`, `payment`를 단순 `JOIN`해서 보험료 합계와 지급액 합계를 한꺼번에 구하면 어떤 일이 벌어질까요? 지급 행이 두 개라서 계약 `P00003` 행이 두 번 복제되고, 보험료가 120만 원이 아니라 240만 원으로 두 배 뻥튀기됩니다. 이것이 악명 높은 팬 트랩(fan trap)입니다.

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

아래 그림이 단순 조인의 행 복제와 스파인(spine)·위성(satellite) CTE의 해법을 한눈에 보여 줍니다.

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 팬 트랩과 고치는 법. 단순 조인에서는 계약 P00003 한 행이 지급 두 행과 이어져 보험료 1,200,000이 두 번 더해지고, 스파인과 위성 CTE로 그레인을 맞추면 보험료는 1,200,000, 지급액은 10,023,366으로 맞게 나옵니다">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="두 단 비교도. 왼쪽 단순 조인에서는 계약 P00003 한 행이 청구 두 건을 거쳐 지급 두 행과 조인돼 두 행으로 복제되고 보험료 합계가 2,400,000으로 표시된다. 오른쪽 그레인 안전 질의에서는 계약당 한 행인 스파인에 계약별로 먼저 합친 지급액 10,023,366을 붙여 행이 하나로 유지된다." />
</a>

비슷한 형제 함정이 캐즘 트랩(chasm trap)입니다([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). 계약 하나에 청구가 2건, 담보(`coverage`)가 3건 붙어 있을 때 `claim ⋈ policy ⋈ coverage`처럼 `policy`를 거쳐 양쪽 일대다 테이블을 함께 조인하면 `2 × 3 = 6행`이 만들어져 청구 금액은 3배, 담보 한도는 2배로 부풀려집니다. 시맨틱 레이어는 지표마다 위성 CTE로 각자 먼저 집계한 뒤 스파인에 붙여 두 함정을 구조적으로 차단합니다.

지표 자체의 가산성(additivity)도 모델에 적어 두어야 합니다([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)). 지급액은 어느 차원으로든 더할 수 있는 가산(additive) 지표지만, 월말 준비금 잔액은 시간축으로 더하면 안 되는 준가산(semi-additive), 손해율(지급액 ÷ 보험료)은 합계를 다시 더하면 틀리는 비가산(non-additive) 지표입니다. 분류 집계 역시 항목끼리 겹치면(예: 한 청구에 사기 수법 2개 중복 부여) 부분합이 전체를 초과합니다([Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175)).

#### 최신 실증 연구: SPC, OntologyBench, 그리고 여전히 남는 이름 선택

- **SPC(2026-08 프리프린트):** LLM 플래너가 테이블·열·조인·SQL 조각을 아예 언급하지 못하게 막고, 미리 선언된 개념·지표·경로 핸들만 고르면 컴파일러가 팬아웃을 검사해 위성 CTE를 생성(불가능하면 거절)하게 설계했습니다([SPC, 2026](https://arxiv.org/abs/2608.16663)). ACME 보험 벤치마크 38문항(문항당 3회, `gpt-5.6-luna`)에서 3회 모두 맞힌 문항이 SPC 37개(97.4%) vs DDL 기준선 21개(55.3%)였고, 실행됐지만 틀린 답은 SPC 0회 vs 기준선 29회였습니다. (단, 저자도 밝히듯 기준선은 의미 산출물을 받지 못했고, 컴파일러를 벤치마크에 맞춰 제작했으며 현재 공개 스냅숏만으로 완전 재현은 어렵습니다.)
- **OntologyBench(2026-12 프리프린트):** Apache Ossie YAML 시맨틱 모델(키·그레인·조인·지표)을 코딩 에이전트 5종(Codex·Claude Code 기반, 311문항)에 제공했습니다([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). 사람이 검토·수정한(초안의 34.3% 수정·삭제) 정답 모델은 정확도를 8.2~13.2점 올렸지만, 에이전트가 직접 만든 모델은 유의한 향상이 없었습니다. 특히 조인 정밀도가 0.80 미만인 모델은 에이전트가 틀린 조인을 맹신해 원본만 볼 때보다 점수가 떨어지는 음의 전이를 일으켰습니다.
- **여전히 LLM에 남는 '이름 선택' 문제:** 조인과 집계는 엔진이 막아 주더라도, 사고 지역과 고객 지역처럼 비슷한 차원 둘 중 무엇을 고를지는 LLM의 몫입니다. Cube 연구(2026)는 "region"이나 "last quarter"의 해석 규칙을 담은 4KB 문서만 덧붙여도 3개 모델 정확도가 17~23%p 올랐다고 보고했습니다([Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149)). 반면 Cox Automotive의 GROUND(2026) 적대적 문항 40개에서는 정의되지 않은 지표를 거절하거나 모호할 때 되묻는 비율이 Claude Opus 4.8조차 0.86에 그쳤고 없는 전년 대비 증감 지표를 3회 연속 지어냈습니다([Pillai, 2026](https://arxiv.org/abs/2608.26157)). 따라서 질문마다 기대하는 지표·차원·기간·행동(실행/되묻기/거절)을 적은 이름 선택 시험 세트를 따로 돌려야 합니다.

#### 시맨틱 모델 검증 4단계

틀린 정의가 들어간 시맨틱 모델은 매번 똑같이 틀린 숫자를 양산합니다. dbt를 예로 들면 네 가지 검증이 필수입니다.
1. **구성 검증:** `dbt sl validate`(`mf validate-configs`)로 기본 엔티티 유일성·지표명 중복·웨어하우스 SQL 실행 여부를 CI에서 확인합니다([dbt Validations](https://docs.getdbt.com/docs/build/validation)).
2. **데이터 테스트:** `unique`, `not_null`, `accepted_values`, `relationships`로 조인 키와 그레인 가정을 지킵니다(`claim.claim_id`의 `unique`가 깨지면 팬 트랩이 생깁니다, [dbt Data tests](https://docs.getdbt.com/docs/build/data-tests)).
3. **재무 수치 대사(Reconciliation):** 분기별 `total_paid_amount`를 재무 결산액과 대조하는 단일 테스트를 둡니다. 도구를 옮길 때도 대사가 필수입니다. Snowflake의 Apache OSI(Open Semantic Interchange) 가이드(미리 보기, OSI 0.1.1)에서는 물리 테이블에 바로 묶은 TPC-H 모델을 dbt로 왕복시키자 관계 네 개가 사라졌지만, 키 이름을 맞춘 인터페이스 뷰 위에 묶자 모두 살아남았습니다([Snowflake OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi)).
4. **소유자 지정:** dbt `group`에 소유자(이름·이메일)를 지정해 지표 정의 변경 PR의 승인 주체를 분명히 합니다([dbt Groups](https://docs.getdbt.com/docs/build/groups)).

### 정형 질의의 정확도를 지키는 다섯 장치

지금까지 본 A-1, A-2, A-3을 관통하는 정확도 보호 장치는 다섯 가지입니다. 빈 칸이 있는 영역은 그대로 LLM의 확률적 판단으로 남습니다.

| 보호 장치 | A-1 OBDA | A-2 text-to-SQL·SPARQL | A-3 시맨틱 레이어 |
|---|---|---|---|
| **조인을 모델에서 가져옴** | 매핑이 속성을 조인으로 변환(어느 속성을 이을지는 LLM 작성) | SPARQL은 A-1과 동일, SQL은 LLM이 직접 작성 | 엔티티 선언(MetricFlow), 선언된 엣지(SPC) |
| **지표를 생성 대신 컴파일** | 없음 | 없음 | 정의가 한 곳에만 존재 |
| **원본 저장소 전수 실행** | 있음 | 있음 | 있음 |
| **실행 전 정적 검사** | 없음 | OBQC 정의역·치역 규칙 | 구성 검증, SPC 정적 검사기 |
| **답하지 못하면 거절** | 없음 | OBQC '모름' 반환 | 범위 밖 질문 오류, SPC 거절 |

"실행은 됐는데 틀린 답"을 막으려면 거절이 필수이며, 평가 지표도 정답·오답·거절 세 숫자를 따로 집계해야 합니다. AWS 서비스들이 이 다섯 장치를 어디까지 구현했는지는 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서 공식 문서와 코드로 검증합니다.

## 7. 비정형 문서의 그래프 검색(경로 B): 네 가지 GraphRAG의 원리와 차이

일반 벡터 RAG(문서를 작은 청크로 쪼개 임베딩 유사도 상위 k개를 찾는 방식)가 있는데 왜 굳이 그래프를 만들까요. 벡터 RAG는 두 가지 질문 앞에서 자주 힘을 잃습니다.

1. **징검다리(멀티홉) 질문:** "A 정비업체와 연결된 B 손해사정인이 맡은 다른 사건"처럼 문서 A를 읽어야 B의 단서가 나오고, 그 단서로 문서 C를 찾아야 하는 질문에서는 최종 근거 문서가 애초의 질문 문장과 단어 유사도가 낮아 벡터 검색에 잘 걸리지 않습니다.
2. **말뭉치 전체(전역) 요약 질문:** "올해 사기 의심 메모 1,000건에서 반복되는 수법은?"처럼 전체를 조망해야 하는 질문에 상위 10개 청크만 꺼내면 숲을 보지 못하고, 매 질문마다 문서 전체를 LLM에 읽히자니 비용과 시간이 감당되지 않습니다.

GraphRAG(여기서는 그래프나 트리로 검색 단위·경로를 미리 만들어 두는 RAG 기법을 통틀어 부릅니다; 세부 분류 서베이는 [Peng et al., 2024](https://arxiv.org/abs/2408.08921)와 [Han et al., 2025](https://arxiv.org/abs/2501.00309) 참고)는 문서를 미리 구조화해 이 두 약점을 풀려 합니다. 대표적인 네 기법(Microsoft GraphRAG, LightRAG, HippoRAG 1·2, RAPTOR)은 모두 LLM이 인덱스를 구축하는 검증되지 않은 추출이고, 최종 답변도 LLM이 작성하므로 질의 시점 경계가 답변 뒤에 놓입니다.

네 기법의 중요한 차이는 딱 두 가지입니다. ① 인덱싱 때 무엇을 미리 만들어 두는가, ② 검색 단계에서 LLM이 몇 번 판단하는가입니다. 이 두 차이를 기준으로 네 기법을 차례대로 살펴보겠습니다.

### 1) Microsoft GraphRAG: 커뮤니티 요약 보고서

Microsoft GraphRAG([Edge et al., 2024](https://arxiv.org/abs/2404.16130))는 말뭉치 전체를 묻는 전역 질문에 답하려고, 인덱싱 시점에 그래프 속 밀집 묶음(커뮤니티)마다 LLM이 계층 요약 보고서를 미리 써 둡니다. (공식 저장소는 2026년 8월부터 유지보수 모드로 전환돼 새 기능을 받지 않습니다([README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md)).)

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Microsoft GraphRAG의 인덱싱(왼쪽·보라색)과 질의(오른쪽·초록색) 파이프라인. 원문 청크에서 엔티티·관계와 요약을 뽑고 커뮤니티 탐지로 계층 요약 보고서를 미리 만든 뒤, 질의 시점에 보고서에서 부분 답을 모아 전역 답을 합성합니다">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG 논문 Figure 1 파이프라인 도식. Indexing Time은 Source Documents에서 Text Chunks, Element Instances, Element Summaries를 거쳐 community detection으로 Graph Communities와 Community Summaries를 생성한다. Query Time은 미리 만든 Community Summaries에서 질의 중심 요약(query-focused summarization)으로 Community Answers를 만들고 다시 합쳐 Global Answer를 생성한다." />
</a>

*그림: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)(2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

인덱싱 과정은 여덟 단계로 이어집니다.
1. 문서를 텍스트 단위(TextUnit)로 자릅니다(논문 실험은 600토큰·100토큰 겹침; GPT-4는 600토큰 청크에서 2,400토큰 청크보다 엔티티를 거의 두 배 많이 뽑았습니다).
2. 청크마다 LLM이 엔티티(이름·유형·설명)와 관계(출발·도착·설명·강도)를 뽑습니다.
3. 놓친 엔티티가 없는지 LLM에 되묻는 글리닝(gleaning)으로 빠진 항목을 보강합니다.
4. 이름과 유형이 문자열로 정확히 일치하는 엔티티끼리 합칩니다.
5. 엔티티와 관계마다 쌓인 설명을 LLM으로 한 문단씩 요약합니다.
6. **계층 Leiden 알고리즘**으로 연결이 촘촘한 노드 묶음(커뮤니티)을 최상위 뿌리 층(C0)부터 가장 세밀한 층(C3)까지 재귀적으로 나눕니다.
7. 커뮤니티마다 아래층부터 위로 올라가며 LLM이 커뮤니티 보고서(제목·요약·0~10점 영향도·세부 발견)를 작성합니다.
8. 엔티티 설명, 텍스트 단위, 보고서를 임베딩합니다.

질의 방식은 세 가지입니다.
- **전역 검색(Global Search):** 선택한 층(예: C0~C3)의 커뮤니티 보고서를 무작위로 섞어 묶음으로 나눈 뒤, map 단계에서 묶음마다 LLM이 중간 답과 도움 점수(0~100점)를 매기고, reduce 단계에서 높은 점수순으로 합쳐 최종 답을 씁니다. Podcast 말뭉치(100만 토큰) 기준 한 질의에 읽는 토큰이 원문 전체는 101만 토큰이지만 C0는 2.7만 토큰(97% 이상 절감, 8,000토큰 묶음 기준 map 4회), C3는 74.6만 토큰(map 94회)으로 층 선택이 곧 비용입니다.
- **지역 검색(Local Search):** 질문과 비슷한 상위 엔티티에서 출발해 이웃 엔티티·관계·원문·보고서를 결정적으로 긁어와 LLM을 딱 한 번 부릅니다.
- **DRIFT 검색:** 커뮤니티 보고서로 첫 답과 후속 질문을 만든 뒤 후속 질문마다 지역 검색을 반복해 합치므로 LLM 호출이 가장 많습니다([DRIFT 소개](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)).

질의·인덱싱 비용을 낮추려는 변형도 나왔습니다. 동적 커뮤니티 선택(2024-11)은 뿌리 층부터 LLM이 보고서 관련도(0~5점)를 매겨 무관한 가지를 통째로 건너뛰어, AP 기사 전역 질문 50개에서 C1 고정 전역 검색 대비 비용을 77% 줄이면서 승률을 비슷하게 유지했습니다([소개](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/)). LazyGraphRAG(2024-11)는 인덱싱 때 LLM 없이 명사구 동시 출현 그래프만 만들어 구축 비용과 구축 시점 경계를 없애고 질의 때 예산 안에서 탐색하는 설계지만, 2026-12-14 기준 오픈소스로 공개되지 않아 재현할 수 없습니다([소개](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/), [이슈 #1512](https://github.com/microsoft/graphrag/issues/1512)).

원 논문의 평가 조건도 확인해야 합니다. Podcast(100만 토큰)와 News(170만 토큰)에서 단순 사실 검색을 처음부터 제외한 LLM 생성 질문 125개씩을 두고 정답 없이 LLM 판정자 승률로 비교했습니다. 전역 검색은 벡터 RAG에 포괄성 승률 72~83%(Podcast)·72~80%(News)로 앞섰지만 직접성은 벡터 RAG가 늘 높았고, 원문 전체 map-reduce와 비교하면 개별 사실 주장(claim) 단위 대조에서는 유의한 차이가 없었습니다. 즉 전역 검색의 가장 확실한 장점은 원문 전체를 매번 읽는 것보다 훨씬 저렴하다는 점입니다.

### 2) LightRAG: 두 층 키워드와 증분 갱신

LightRAG([HKU·BUPT, 2024](https://arxiv.org/abs/2410.05779))는 "문서가 하나 추가될 때마다 커뮤니티를 다시 계산하고 보고서 수백 개를 읽는 Microsoft GraphRAG가 너무 무겁다"는 문제의식에서 출발했습니다. 커뮤니티를 아예 만들지 않고, 엔티티와 관계 자체에 검색용 키-값 프로필을 붙여 두고 벡터 검색과 1홉 이웃 확장으로 빠르게 답을 찾습니다.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: LightRAG 공식 아키텍처(Figure 1). 왼쪽 인덱싱 단계에서 엔티티·관계 추출과 LLM 키-값 프로파일링·중복 제거로 인덱스 그래프를 만들고, 오른쪽 질의 단계에서 저수준·고수준 키워드로 엔티티·관계와 원문 청크를 함께 검색합니다">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG 논문 Figure 1 아키텍처 도식. 왼쪽 Graph-based Text Indexing에서는 원문에서 Deduplication, LLM Profiling, Entity & Rel Extraction을 거쳐 엔티티 프로필과 관계 프로필(키워드·설명·원문 청크 ID 포함)이 달린 Index Graph를 만든다. 오른쪽 Dual-level Retrieval Paradigm에서는 Query + LLM이 Low-level Keys와 High-level Keys를 뽑아 Entities, Relations, Original Text를 회수해 최종 컨텍스트를 구성한다." />
</a>

*그림: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)(2024), Figure 1([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)). [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

- **인덱싱:** 청크마다 LLM이 엔티티·관계를 뽑고, 각 엔티티(이름이 키)와 관계(주제별 고수준 키워드까지 키로 부여)에 키-값 요약 프로필을 만든 뒤 같은 이름끼리 합쳐 벡터 저장소에 넣습니다.
- **이중 수준(Dual-level) 질의:** LLM을 한 번 불러 질문에서 저수준 키워드(구체적 개체)와 고수준 키워드(넓은 주제)를 뽑습니다. 저수준 키워드는 엔티티 벡터에서, 고수준 키워드는 관계 벡터에서 매칭한 뒤 1홉 이웃과 원문 청크를 묶어 최종 LLM에 넘깁니다. 검색 단계 LLM 판단은 키워드 추출 딱 한 번뿐입니다.
- **증분 갱신의 이면:** 새 문서가 들어오면 기존 그래프에 합집합으로 붙이므로 전체 재계산이 필요 없습니다. 다만 한 엔티티·관계에 설명이 쌓이면 LLM이 기존 설명을 다시 요약해 덮어쓰므로([operate.py](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py)), 문서를 넣을 때마다 기존 지식 표현도 확률적으로 변합니다. UltraDomain 4개 세트(각 125문항, GPT-4o-mini 생성·판정)에서 Microsoft GraphRAG와 종합 승률은 49.6~54.8%로 거의 비겼습니다.

### 3) HippoRAG 1·2: 개인화 PageRank(PPR)로 멀티홉 문단 찾기

멀티홉 질문에서 두 번째 징검다리 문단을 찾으려면 보통 LLM을 여러 번 불러 검색어를 바꿔 가며 재검색(IRCoT)해야 합니다. HippoRAG([Ohio State Univ., NeurIPS 2024](https://arxiv.org/abs/2405.14831))는 LLM을 반복 호출하는 대신, 그래프 위의 무작위 보행(개인화 PageRank, PPR) 한 번으로 여러 홉 떨어진 관련 문단까지 점수를 퍼뜨립니다.

직관적으로 비유하면 이렇습니다. 그래프 위에서 질문 속 핵심 단어(시드 노드)에 물감을 붓고 간선을 따라 사방으로 흘려보내되, 매 걸음마다 50% 확률로 다시 시드로 돌아오게 합니다. 그러면 시드 단어 두 개와 동시에 가깝게 연결된 문단에 물감이 가장 진하게 고이게 되고, 그 농도 순으로 상위 문단을 꺼냅니다.

- **HippoRAG 1:** 인덱싱 때 문단마다 LLM으로 NER(고유명사 추출) → OpenIE(트리플 추출)를 돌리고, 임베딩이 비슷한 명사구 사이에 동의어 간선을 붙입니다. 질의 때는 질문의 NER 결과를 시드로 삼되, 너무 많은 문단에 흔하게 나오는 단어의 영향력을 줄이려고 노드 특이성 $$s_i = \lvert D_i \rvert^{-1}$$ ($$D_i$$는 노드 $$i$$가 나온 문단 집합)을 곱한 뒤 재시작 확률 0.5로 PPR을 실행합니다. 노드 점수 $$\vec{n}'$$에 출현 행렬 $$\mathbf{C}$$를 곱해 문단 점수 $$\vec{d} = \vec{n}'\mathbf{C}$$를 구하고 상위 5개 문단을 넘깁니다. MuSiQue·2Wiki·HotpotQA 평균 R@5는 72.9로 ColBERTv2(65.6)를 앞섰지만, 오류 100건 중 76%가 초기 추출(NER 48%, OpenIE 28%)에서 발생했습니다.
- **HippoRAG 2([ICML 2025](https://arxiv.org/abs/2502.14802)):** 세 곳을 개선했습니다. ① 문단 자체를 문단 노드로 그래프에 통합하고(`contains` 간선), ② 질문 NER 대신 질문 임베딩으로 상위 5개 트리플을 바로 찾으며(`query-to-triple`), ③ 인지 기억(recognition memory) LLM 호출 한 번으로 무관한 트리플을 걸러 냅니다(모두 걸러지면 밀집 검색 결과로 폴백).

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: HippoRAG 2 공식 방법론 도식. 오프라인 인덱싱에서 OpenIE 트리플·동의어 간선·문단 노드를 통합하고, 온라인 질의에서 트리플·문단 검색 뒤 인지 기억(recognition memory) 필터와 시드 가중치 부여, PPR 그래프 탐색을 거쳐 답을 생성합니다">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 공식 방법론 도식. 상단 Offline Indexing은 Passages에서 OpenIE by LLM으로 Triples를 뽑고 임베딩 동의어 탐지로 Knowledge Graph를 만든 뒤 문단 노드(Passage Node)와 Context Edge로 통합한다. 하단 Online Retrieval & QA는 Query로 Ranked Passages와 Ranked Triples를 찾고, Recognition memory로 트리플을 거른 뒤 시드 가중치를 부여해 PPR graph search를 돌려 선택된 문단으로 Answer를 생성한다." />
</a>

*그림: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802)(ICML 2025)([OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG)). [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

질문과의 임베딩 유사도를 $$\hat{\sigma}$$라 할 때, 구절 $$p$$는 자기를 포함한 남은 트리플 $$T'_p$$의 평균 점수를, 문단 $$d$$는 유사도에 0.05를 곱한 작은 가중치를 시드 점수로 받습니다.

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

여기서 $$r_p$$는 구절 $$p$$의 시드 가중치, $$r_d$$는 문단 $$d$$의 시드 가중치, $$T'_p$$는 $$p$$를 포함한 남은 트리플 집합, $$q$$는 질문, $$\hat{\sigma}(q, t)$$와 $$\hat{\sigma}(q, d)$$는 $$q$$와 트리플 $$t$$ 또는 문단 $$d$$ 사이의 정규화된 밀집 유사도입니다. Llama-3.3-70B-Instruct + NV-Embed-v2 통일 조건에서 평균 QA F1이 59.8(NV-Embed-v2 단독 57.0)로 올랐고, 절제 실험상 이득의 대부분은 트리플 단위 연결과 문단 노드 통합에서 나왔습니다. 다만 커뮤니티 요약이 없어 NarrativeQA 같은 긴 요약 과제에서는 F1 25.9 vs 25.7로 벡터 검색과 차이가 없었습니다.

### 4) RAPTOR: 재귀적으로 묶어 쌓는 요약 트리

RAPTOR([Stanford Univ., ICLR 2024](https://arxiv.org/abs/2401.18059))는 그래프 대신 요약 트리를 만듭니다. 긴 보고서나 약관 한 편에서 세부 문장과 전체 맥락을 동시에 묻는 질문에 강합니다.

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: RAPTOR의 재귀 요약 트리 구조. 원문 청크를 임베딩·군집화해 LLM으로 요약 노드를 만들고, 같은 과정을 반복해 뿌리 층까지 쌓은 뒤 모든 층의 노드를 함께 검색합니다">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR 논문 Figure 1 도식. 왼쪽은 Leaf layer부터 Root layer까지 쌓인 요약 트리, 가운데는 Text chunks를 군집화(Clustering)하고 LLM으로 요약(Summarization)해 상위 층 노드를 만드는 과정, 오른쪽은 요약 노드 하나에 담긴 인덱스 번호, 자식 노드 ID, 요약 텍스트, 텍스트 임베딩을 보여 준다." />
</a>

*그림: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)(ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

- **인덱싱:** 약 100토큰 청크를 SBERT(Sentence-BERT)로 임베딩하고, UMAP(비선형 차원 축소)과 GMM(가우스 혼합 모델, 한 청크가 여러 군집에 동시 소속되는 연성 군집)으로 묶어 LLM으로 요약합니다. 이 요약들을 다시 군집화·요약하는 과정을 뿌리 층까지 반복합니다.
- **검색:** 모든 층(원문 청크 + 중간 요약 + 최상위 요약)을 한 바구니에 펼쳐 코사인 유사도순으로 토큰 예산까지 꺼내는 접힌 트리(collapsed tree) 방식이 가장 좋았습니다. 검색 단계에 LLM 호출이 없어 최종 답변 생성 1회로 끝납니다.
- **성과 해석 주의:** 흔히 인용되는 "QuALITY 정확도 +20%p"는 GPT-4 생성기를 쓴 RAPTOR(82.6%)를 구세대 DeBERTaV3 기반 CoLISA(62.3%)와 비교한 숫자입니다. 같은 GPT-3 생성기로 맞추면 RAPTOR 62.4% vs DPR 60.4% vs BM25 57.3%로 격차가 작아집니다. 또한 평가 3개 데이터셋 모두 단일 문서 QA여서 여러 문서를 섞은 대규모 말뭉치 효과는 검증되지 않았습니다.

### 깊이 보기: 네 방법이 공유하는 기반 기술과 구조적 한계

네 기법의 바닥에는 오래된 그래프·검색 알고리즘 네 가지가 깔려 있고, 그 알고리즘의 한계는 도구 이름을 바꿔도 그대로 남습니다.

- **Leiden 군집과 해상도 한계:** 커뮤니티 탐지는 묶음 내부 간선 밀도가 무작위 그래프 기대치보다 얼마나 높은지 재는 모듈러리티($$Q$$)를 최대화합니다.

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

  $$A_{ij}$$는 간선 가중치, $$k_i$$는 노드 차수, $$m$$은 전체 간선 가중치 합, $$\delta(c_i, c_j)$$는 같은 커뮤니티 여부(1/0), $$\gamma$$는 해상도 매개변수입니다. Louvain([2008](https://arxiv.org/abs/0803.0476))의 내부 단절 문제를 정제 단계로 고친 알고리즘이 Leiden([2019](https://arxiv.org/abs/1810.08473))이며 Microsoft GraphRAG는 $$\gamma = 1$$로 계층 실행합니다([hierarchical_leiden.py](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26)). 다만 모듈러리티에는 작은 군집이 큰 군집에 흡수되는 해상도 한계(resolution limit)가 있어([Fortunato & Barthélemy, 2007](https://doi.org/10.1073/pnas.0605965104)), 드문 사기 수법이 상위 층 보고서에 묻힐 수 있습니다.
- **개인화 PageRank(PPR):** 전이 행렬 $$P$$, 시드 벡터 $$\mathbf{v}$$, 감쇠 계수 $$c$$(재시작 확률 $$1-c$$), 단위 행렬 $$I$$에 대해 정상 분포 $$\mathbf{x}$$는 아래 선형 방정식의 해입니다([Haveliwala et al., 2003](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf)).

$$\mathbf{x} = c\,P^{\top}\mathbf{x} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

  선형 계산 한 번으로 멀티홉 관련도를 얻지만, 간선이 많은 허브 노드로 점수가 쏠리는 성질이 있어 HippoRAG는 노드 특이성으로 이를 억제합니다.
- **질의 중심 요약(QFS):** 전역 질문은 상위 k 청크 검색이 아니라 말뭉치 전체를 질문 관점으로 압축하는 QFS 과제이며, 매번 원문을 읽는 비용을 줄이려고 요약을 미리 계산해 둡니다([Edge et al., 2024](https://arxiv.org/abs/2404.16130)).
- **그래프 텍스트 직렬화와 개수 세기 한계:** 그래프를 텍스트로 풀어 LLM에 넘길 때 인코딩 형식 $$g(G)$$만 잘 골라도 과제에 따라 성능이 4.8%에서 61.8%까지 오릅니다([Talk like a Graph, Google Research, 2023](https://arxiv.org/abs/2310.04560)). 특히 노드·간선 개수 세기는 PaLM 62B zero-shot에서 어떤 인코딩으로도 25%를 넘지 못했습니다(노드 평균 21.7%, 간선 12.4%). 그래프를 프롬프트에 넣어도 LLM은 숫자를 정확히 세지 못합니다.

### 한눈에 비교 + 보험 예제(Q2·Q4)에 대입해 보기

네 기법의 구조, LLM 호출 수, 잘 맞는 질문 유형, 그리고 HippoRAG 2 논문이 동일 조건(Llama-3.3-70B-Instruct, MuSiQue 1.1만 문단, GraphRAG·LightRAG는 Local 모드)에서 실측한 비용을 한 표에 모았습니다([Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)).

| 방법 | 미리 만드는 인덱스 | 검색 단계 LLM 판단 | 질의당 LLM 호출 | 잘 맞는 질문 유형 | 실측 비용(MuSiQue 1.1만 문단) |
|---|---|---|---|---|---|
| **Microsoft GraphRAG** | LLM 추출 그래프 + 계층 Leiden 커뮤니티 보고서 | 전역: 묶음마다 map 판단 / 지역: 없음 | 지역 1회 / 전역: map 다수 + reduce 1회 | 말뭉치 전체 요약(전역), 특정 개체 주변(지역) | 입력 1억 1,550만 토큰, 277분, 질의 10.7초 |
| **LightRAG** | LLM 추출 그래프 + 키-값 프로필 + 벡터 3종 | 키워드 추출 1회 | 2회 | 자주 갱신되는 말뭉치의 구체·주제 혼합 질문 | 입력 6,850만 토큰, 235분, 질의 13.3초 |
| **HippoRAG 2** | OpenIE 구절 그래프 + 문단 노드 | 트리플 필터 1회(순위는 PPR) | 2회 | 멀티홉 관계 후보 찾기, 단순 사실 질문 | 입력 920만 토큰, 99.5분, 질의 1.2초 |
| **RAPTOR** | 재귀 요약 트리 | 없음 | 1회 | 긴 문서 한 편의 세부 사실 + 전체 흐름 | 입력 170만 토큰, 100.5분, 질의 0.6초 |

네 방법 모두 집계(Q1)와 규칙 판정(Q3)에는 맞지 않습니다. 아래 그림은 같은 보험 메모 그래프 위에서 네 기법이 질의 한 번으로 가져오는 범위가 어떻게 다른지 보여 줍니다.

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 네 GraphRAG 방법이 같은 보험 메모 그래프에서 질의 한 번으로 가져오는 범위와 LLM 호출 수. 한 층의 보고서를 모두 읽는 것은 전역 검색뿐이고, HippoRAG 2는 모든 문단을 작은 가중치(0.05)의 시드로 함께 넣고, 점수가 있는 메모도 상위 5개 밖이면 잘라 냅니다">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="네 칸 비교도로, 같은 보험 메모 그래프에서 Microsoft GraphRAG(전역과 지역), LightRAG, HippoRAG 2, RAPTOR가 질의 한 번에 가져오는 노드와 문단은 색으로, 가져오지 않는 것은 회색으로 표시한다. HippoRAG 2 칸에서는 두 이름의 구절 시드와 함께 모든 문단이 가중치 0.05의 시드로 들어가고, 점수가 0이 아닌 메모도 상위 5개 밖이면 잘린다. 칸마다 아래에 인덱싱 LLM 호출(LightRAG는 청크 추출, 엔티티·관계 프로필, 병합 요약)과 질의당 LLM 호출이 적혀 있다." />
</a>

#### 보험 예제 Q2: "순위(Ranking)"와 "빠짐없는 집합(Set)"의 분명한 차이

메모에 업체 코드가 없어 여러 문서를 뒤져야 할 때 HippoRAG 2의 PPR이 어떻게 작동하는지 작은 4건 메모 예제로 직접 계산해 봅시다. 구절 노드 3개(`S` 대성모터스 7호점, `K` 김주원 손해사정인, `T` 견인 기사)와 메모 4건(`M1`~`M4`)이 무방향 간선 6개(`M1–T`, `M1–S`, `M2–S`, `M2–K`, `M3–K`, `M4–T`)로 이어져 있고, 시드 `S`·`K`에 질량 0.5씩·재시작 확률 0.5로 PPR을 풀면(구절 노드 점수 `S 0.311, K 0.332, T 0.024`) 메모별 점수는 아래와 같습니다.

| 메모 문단 | 포함한 구절 | PPR 점수 |
|---|---|---|
| **M2** "대성모터스 7호점 입고 차량, 김주원 손해사정인 현장 확인" | S, K | 0.161 |
| **M1** "견인 기사가 차량을 대성모터스 7호점으로 안내" | T, S | 0.084 |
| **M3** "김주원 손해사정인, 부품 단가 재확인 요청" | K | 0.083 |
| **M4** "견인 기사 도착 지연" | T | 0.006 |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 설명용으로 만든 구절-문단 그래프의 PPR 점수(S 대성모터스 7호점, K 김주원 손해사정인, T 견인 기사). 두 시드에 모두 닿는 M2가 가장 높고, 시드에서 세 홉 떨어진 M4도 점수가 0은 아닙니다">
  <img src="/assets/images/ppr-example.png" alt="구절 노드 S, K, T와 메모 문단 M1~M4를 간선 여섯 개로 이은 이분 그래프로, S와 K가 재시작 확률 0.5의 시드로 표시돼 있다. 문단마다 PPR 점수(M2 0.161, M1 0.084, M3 0.083, M4 0.006)가 적혀 있고, PPR은 완전한 집합이 아니라 순위를 돌려준다는 설명 상자가 붙어 있다." />
</a>

두 시드(`S`, `K`)에 모두 닿는 `M2`가 1위로 올라오는 모습은 훌륭합니다. 하지만 분명한 한계가 있습니다. 시드에서 세 홉 떨어진 무관한 `M4`도 점수가 0이 아니고(0.006), 반대로 HippoRAG 2는 상위 5개 문단만 LLM에 넘기므로 실제 메모에만 연결된 9건 중 최소 4건은 조용히 잘려 나갑니다. 게다가 365일 날짜 범위 비교도 그래프 연산으로 처리하지 못해 LLM이 문장을 읽고 짐작해야 합니다. 즉 그래프 검색은 빠짐없는 집합 대신 가능성 높은 후보 순위를 돌려주는 도구입니다.

Q4("올해 사기 의심 청구에서 반복되는 수법") 역시 마찬가지입니다. 전체 메모로 커뮤니티 보고서를 미리 만들어 두면 보고서 안에 연도나 `fraud_suspect` 조건 필터가 없어 "올해 사기 의심 청구 116건"만 골라낼 수 없습니다. 먼저 정형 엔진으로 116건을 거른 뒤, 그 규모라면 원문을 직접 읽거나 map-reduce로 읽는 편이 훨씬 단순하고 정확합니다. 전역 검색은 걸러 낸 메모가 수만 건에 달할 때만 따로 색인해 고려합니다.

## 8. GraphRAG의 이점은 언제 진짜인가: 통제 실험이 보여 준 진실

GraphRAG 관련 논문들은 종종 벡터 RAG 대비 큰 폭의 승률을 보고합니다. 그런데 비교 조건을 공정하게 맞춘 독립 연구들을 살펴보면, 그 이점의 상당 부분은 그래프 자체보다 비교 조건의 차이에서 나왔다는 사실이 드러납니다.

| 논문에서 GraphRAG가 크게 앞섰던 조건 | 조건을 공정하게 맞추면 생기는 변화 |
|---|---|
| **검색 토큰을 벡터 RAG보다 3~4배 더 투입** | 토큰 수를 맞추면 MultiHop-RAG 전체 정확도가 비슷해지고(시간 질문은 GraphRAG, 추론 질문은 RAG 우세), 요약 과제(ODSum-Story)는 RAG가 계속 우세([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371)) |
| **LLM 판정자에 늘 같은 순서로 답을 제시** | A/B 순서를 뒤집어 평균을 내면 포괄성 우위가 사라짐(GPT-4o 승률 0.97 → 0.12, 평균 0.54)([Han et al.](https://arxiv.org/abs/2502.11371)) |
| **단순 사실 검색 vs 복합 추론·요약 혼재** | 단순 사실 검색은 재순위화 벡터 RAG가 앞서고, 복합 추론(HippoRAG 2)과 맥락 요약(GraphRAG Local)에서만 그래프 우세([GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)) |
| **사람이 설계한 KG + 전용 학습 검색기** | 학습 없이 LLM 추출 그래프를 쓴 GraphRAG·HippoRAG 2는 오히려 벡터 RAG보다 낮은 결과도 존재([Graph-R1, ICML 2026](https://arxiv.org/abs/2507.21892)) |

### 1) 검색 토큰을 맞추면 줄어드는 격차 (Han et al., KDD 2026)

[Han 등(Michigan State Univ.·Meta·IBM Research, KDD 2026 v4)](https://arxiv.org/abs/2502.11371)은 청크 크기(약 256토큰), 임베딩(`text-embedding-ada-002`), 상위 10개, 그래프 구축기(`GPT-4o-mini`), 생성기(`Llama-3.1-8B/70B-Instruct`)를 모두 통일해 벡터 RAG, KG-GraphRAG, Community-GraphRAG(Local·Global), HippoRAG 2, RAPTOR를 비교했습니다.

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Han et al.(KDD 2026)의 단일 홉(NQ)과 멀티홉(MultiHop-RAG) 통제 비교. 단일 홉에서는 벡터 RAG가 모든 변형(Rerank, Vanilla, IRCoT)에서 앞섰고, 멀티홉에서는 HippoRAG 2가 가장 높았습니다">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1 그래프. 왼쪽 NQ(Single-hop QA)에서는 RAG가 Rerank, Vanilla, IRCoT 세 조건 모두에서 RaptorRAG, Community-GraphRAG(Local), HippoRAG 2보다 Overall F1이 높다. 오른쪽 MultiHop-RAG(Multi-hop QA)에서는 HippoRAG 2가 세 조건 모두에서 가장 높고, Rerank를 적용하면 네 방법 모두 Vanilla보다 정확도가 오른다." />
</a>

*그림: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371)(KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

- **기본 설정(Llama-3.1-8B):** 단일 홉(NQ)에서는 벡터 RAG(64.78)가 Local(63.01)을 앞섰고, 멀티홉(MultiHop-RAG)에서는 HippoRAG 2(70.27) > Local(69.01) > RAPTOR(68.78) > RAG(67.02) > Global(64.40) 순이었습니다. 특히 Global은 답이 없는 질문(Null)에서 19.27(RAG 96.01)로 환각 위험이 컸습니다.
- **검색 토큰을 맞춘 부록 C 실험(Llama-3.1-70B):** 기본 설정에서 Community-GraphRAG는 질문당 벡터 RAG보다 토큰을 2.7~4.5배 더 가져왔습니다(MultiHop-RAG 9,770 vs 3,631; ODSum-Story 10,244 vs 2,279). 벡터 RAG가 청크를 더 가져와 토큰을 맞추자 MultiHop-RAG 전체 정확도가 RAG 71.01 vs GraphRAG 71.17로 사실상 같아졌습니다(맞추기 전 RAG 65.77). 세부적으로는 시간 질문(49.06 vs 43.74)에서 GraphRAG가, 추론 질문(95.96 vs 92.03)에서 RAG가 앞섰고, 요약 과제(ODSum-Story)는 ROUGE-2(11.34 vs 9.61)·BERTScore(85.73 vs 84.71) 모두 RAG가 앞섰습니다.
- **구축 비용 격차는 그대로:** MultiHop-RAG 인덱싱 시간은 Community-GraphRAG가 5,560초로 벡터 RAG(135초)의 약 41배였습니다. (단, 토큰 맞춤 실험은 데이터셋 두 개·구축기 하나·생성기 하나 조건의 결과입니다.)

### 2) 질문 난이도별 승자와 LLM 판정자 편향

- **GraphRAG-Bench([ICLR 2026](https://arxiv.org/abs/2506.05690)):** NCCN 임상 지침과 구텐베르크 소설을 4단계 난이도로 나눈 벤치마크 가운데 소설 데이터(GPT-4o-mini)에서는 단순 사실 검색이 재순위화 RAG(60.92) > HippoRAG 2(60.14) > GraphRAG Local(49.29)로 벡터 RAG가 앞섰고, 복합 추론(HippoRAG 2 53.38 vs RAG 42.93)과 맥락 요약(GraphRAG Local 64.40 vs RAG 51.30)에서만 그래프가 이겼습니다.
- **LLM 판정자 순서 편향:** Han 등 v4가 QMSum 요약 과제에서 같은 답 쌍의 제시 순서만 뒤집자 GPT-4o 판정자의 GraphRAG-Local 포괄성 승률이 0.97에서 0.12로 급락했습니다(양쪽 평균 0.54, 무승부; 더 강한 GPT-5.4 판정자에서도 편향이 남았습니다). 순서를 보정하면 다양성만 Global이 앞서고 포괄성은 오히려 벡터 RAG가 앞섰습니다. 따라서 순서 편향을 보정하지 않은 LLM 판정자 승률만으로 PathRAG·LightRAG·LazyGraphRAG의 우위를 단정하면 안 됩니다.

### 3) 설계된 KG·학습 검색기와 KAG

그래프 방법이 매우 높은 점수를 낸 연구 상당수는 LLM 추출 그래프가 아니라 사람이 이미 만들어 둔 KG(Freebase·Wikidata)를 쓰거나 전용 검색기를 학습시킨 조건입니다. (표의 PCST는 노드·간선 상금 합에서 간선 비용을 뺀 값이 최대인 연결 부분 그래프를 고르는 최적화, GRPO는 응답 무리 내 상대 보상으로 정책을 갱신하는 강화학습입니다.)

| 방법 | 그래프 출처 | LLM이 판단하는 지점 | 별도 학습 |
|---|---|---|---|
| **ToG**([ICLR 2024](https://arxiv.org/abs/2307.07697)) / **ToG-2**([2024](https://arxiv.org/abs/2407.10805)) | 설계된 KG (+ 문서 청크) | 홉마다 가지치기·종료 판정·답변(질문당 최대 22회 / 9회 호출) | 없음 |
| **RoG**([ICLR 2024](https://arxiv.org/abs/2310.01061)) | 설계된 KG | 파인튜닝 LLM이 관계 경로 계획(탐색은 너비 우선 탐색 BFS) | LLaMA2-7B 38시간 |
| **G-Retriever**([NeurIPS 2024](https://arxiv.org/abs/2402.07630)) | 텍스트 속성 그래프 | 답변만(부분 그래프 선택은 PCST) | GNN(그래프 신경망) + 투영층 |
| **GNN-RAG**([2024](https://arxiv.org/abs/2405.20139)) | 설계된 KG | 답변만(후보 선택은 학습된 GNN) | GNN |
| **Graph-R1**([ICML 2026](https://arxiv.org/abs/2507.21892)) | GPT-4o-mini 추출 하이퍼그래프 | 강화학습 Qwen2.5 정책이 다턴 추론·질의 | 데이터셋별 GRPO |

ToG는 GPT-4로 WebQSP에서 첫 답이 정답과 정확히 일치한 비율(Hits@1) 82.6을 기록했지만, 세 데이터셋에서 맞힌 답의 약 20%는 그래프 탐색 없이 LLM 자체 지식으로 맞힌 것이었고 ChatGPT 기반 ToG에서 가지치기를 BM25/SBERT로 바꾸면 CWQ·WebQSP 일부 세트에서 평균 8.4%, 15.1% 떨어져 성능 상당 부분이 LLM 자체 판단에서 나왔습니다. Graph-R1(7B)은 6개 QA 평균 F1 57.82로 Search-R1(46.19)을 앞섰지만, 같은 표에서 학습 없는 GraphRAG(24.87)와 HippoRAG 2(25.49)는 벡터 RAG(32.05)보다 낮았습니다. 그 밖에 PathRAG([2025](https://arxiv.org/abs/2502.14902)), KET-RAG([2025](https://arxiv.org/abs/2502.09304)), MiniRAG([2025](https://arxiv.org/abs/2501.06713)), Amazon 렉시컬 그래프([2025](https://arxiv.org/abs/2506.08074))도 각각 비용이나 회수 범위를 다듬었지만 근거는 주로 저자 자체 평가에 머뭅니다.

흥미로운 시도는 KAG(Knowledge Augmented Generation, [Ant Group, 2024](https://arxiv.org/abs/2409.13731))입니다. 전문가 스키마 층, 스키마 없는 OpenIE 층, 원문 청크 세 층을 한 체계에 묶고 질문을 조회·계산·추론 논리식으로 나눠 풉니다. 다만 공개 벤치마크 2Wiki 스키마에는 범용 엔티티만 들어 있고([TwoWiki.schema](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema)), 전문가 층 효과는 비공개 사내 사례 두 건(전자 정부 492건 정밀도 91.6% vs NaiveRAG 66.5%, 전자 보건은 기준선 없음)에서만 보고됐습니다. 또한 계산 연산자가 있어도 입력이 추출 그래프에서 오면 누락된 사실은 합계에서도 빠집니다.

### 4) 집계 질문의 약점과 한국어 문서의 현실

- **집계 질문:** GraphRAG·LightRAG·렉시컬 그래프를 DB 정답이 있는 `GROUP BY` 질문으로 직접 측정한 공개 연구는 아직 없지만, Talk like a Graph의 개수 세기 25% 미만 정확도와 추출 그래프의 정답 엔티티 3분의 1 누락이 구조적 취약점을 뒷받침합니다. 한편 StructRAG([2024](https://arxiv.org/abs/2410.08815))의 다문서 과제(Loong)에서 Microsoft GraphRAG(Qwen-72B-Instruct)가 특정 항목 찾기와 비교 전 구간 정확 일치(EM) 0.00을 기록했으나 두 과제는 집계가 아니므로 집계 약점의 근거는 아니며, 집계에 가장 가까운 군집 과제에서는 가장 짧은 Set 1에서 GraphRAG가 0.14(RAG 0.05)로 앞섰다가 더 긴 세 세트에서는 0.00으로 떨어졌습니다. 숫자 합계·개수는 반드시 엔진에 맡겨야 합니다.
- **한국어 문서 추출의 공백:** 위 벤치마크 대부분은 영어 말뭉치입니다. Microsoft GraphRAG 공식 문서도 FastGraphRAG 모드의 기본 명사구 추출기(NLTK·정규식)가 주로 영어에 맞다고 적습니다([Indexing Methods](https://microsoft.github.io/graphrag/index/methods/)). 문자열 정확 일치 병합까지 겹치면 한국어에서는 `'대성모터스 7호점'`, `'대성모터스7호점'`, `'대성모터스 7호 정비소'`가 제각각 다른 노드로 쪼개질 위험이 큽니다. 한국어 문서에 GraphRAG를 도입하려면 전체 색인 전에 샘플 문서로 추출 품질을 사람이 확인하고 별도 엔티티 정규화 규칙을 반드시 두어야 합니다.

## 9. 실전 설계: 두 경로를 고르고 섞는 법, 그리고 결론

정형 데이터 질의(경로 A)와 그래프 검색(경로 B)은 서로 경쟁하는 대체재가 아닙니다. 잘 푸는 질문과 실패하는 방식, 평가 기준이 완전히 다릅니다. 실무 설계의 핵심 원칙은 한 문장으로 요약됩니다. 확률적 경계를 가능한 한 앞쪽에 두고, 그 지점에서 LLM이 결정하는 범위를 좁히며, 두 경로를 질문 성격에 맞게 섞어 쓰는 것입니다.

### 정형 데이터 질의(경로 A) vs 그래프 검색(경로 B) 한눈에 비교

| 비교 기준 | 정형 데이터 질의 (경로 A: A-1/A-2/A-3) | 그래프 검색 (경로 B: GraphRAG 계열) |
|---|---|---|
| **지식의 출처** | 사람이 설계·검증한 온톨로지·매핑·지표 정의 | LLM이 문서에서 뽑은 엔티티·관계·요약 |
| **구축 시점 경계** | 없음(규칙 매핑) 또는 사람 검토 앞 | 구축 맨 끝(다시 만들면 다른 그래프 가능) |
| **질의 시점 경계** | SPARQL/SQL 작성 직후(A-1/A-2) 또는 이름 선택 직후(A-3). 이후 실행은 결정적 | 최종 답변 작성 뒤(검색·해석·서술 모두 LLM) |
| **데이터 이동** | 없음(VKG·시맨틱 레이어) 또는 선택적 물질화 | 청크·엔티티·요약·임베딩으로 복제 |
| **집계·필터** | 엔진이 전수 계산(정확·재현 가능) | 취약(직접 벤치마크 없음, 누락·계수 오류 위험) |
| **관계(멀티홉)** | 테이블에 기록된 경로의 빠짐없는 집합 | 테이블에 없는 연결의 후보 순위 |
| **규칙 판정** | SHACL·규칙으로 결정적 데이터 검사 | 근거 문단 검색(조항 해석은 LLM·사람) |
| **전체 요약** | 범위 밖(모델링한 것만 응답) | 원래 겨냥한 강점(단, 정형 필터 별도 필요) |
| **신선도 / 갱신 비용** | 최신 원본 즉시 반영 / 사람이 모델 수정 | 재색인 전까지 구버전 / 바뀐 청크마다 LLM 호출 |
| **실패의 모양** | 거절 또는 빈 결과(미매핑 시 조용한 빈 결과 주의) | 빠진 근거를 모른 채 그럴듯하게 쓴 답 |
| **평가 지표** | 실행 정확도 + 거절률 | 정답 집합 F1 또는 순서 편향 보정 판정 |

### 두 경로를 섞는 세 가지 혼합 패턴

연구와 실무에서 검증된 혼합 패턴은 크게 세 가지입니다. 모두 "계산은 엔진, 선택과 독해는 LLM"이라는 같은 원리를 따릅니다.

1. **질문 유형 라우팅:** 질문 성격을 먼저 판별해 통계는 표/지표 컴파일로, 긴 관계는 그래프로, 문서 요약은 검색으로 보냅니다([StructRAG, 2024](https://arxiv.org/abs/2410.08815)). AWS의 COA(Context Ontology Accelerator, [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) 상세 분석)도 저장된 질의 → 질의 생성 → 문서 검색 순의 단계형 라우터를 씁니다. 다만 라우터 자체가 잘못 보내면 뒤가 모두 틀리므로, 라우팅 정확도를 별도 지표로 먼저 측정해야 합니다.
2. **한 질의 안에서 연산 분리:** 필터링·집계는 SQL이, 비정형 텍스트 해석은 LLM이 나눠 맡습니다. SUQL([Stanford, 2023](https://arxiv.org/abs/2311.09818))은 SQL에 `SUMMARY`·`ANSWER` 연산을 넣어 대화형 식당 검색 조건 충족률을 63.4%(행 텍스트 RAG)에서 90.3%로 끌어올렸습니다. TAG([UC Berkeley·Stanford, 2024](https://arxiv.org/abs/2408.14717))도 BIRD 파생 80문항에서 질의·실행·생성 분리 파이프라인이 정확 일치 0.55(text-to-SQL 0.17, 행 임베딩 RAG 0.00)를 기록했습니다(단, 0.55는 문항별 수작업 파이프라인 점수).
3. **문서에서 뽑은 사실을 표로 만들어 SQL로 계산:** SRAG([HKUST 광저우, 2025](https://arxiv.org/abs/2503.01346))는 다중 엔티티 통계 벤치마크 MEBench([2025](https://arxiv.org/abs/2502.18993))에서 문서에서 꺼낸 사실을 먼저 표로 정리한 뒤 SQL로 집계해 전체 88.9%, 통계 문항 90.8%(GPT-4 RAG 59.3%)를 기록했습니다. (참고로 벡터 검색과 KG 검색 결과를 단순 합치는 HybridRAG([2024](https://arxiv.org/abs/2408.04948))는 질의 경계가 여전히 답변 뒤에 남는 경로 B 내부 결합입니다.)

### 보험 예제 Q1~Q4 최종 풀이표와 Q4 7단계 파이프라인

1장에서 던졌던 보험사의 네 질문이 지금까지 배운 모든 구성 요소로 어떻게 풀리는지 최종 정리해 보겠습니다. 네 질문 중 단일 경로로 끝나는 것은 Q1뿐이고, 나머지 셋은 경로 A로 범위를 좁히고 경로 B로 문서 근거를 채우는 혼합 구조로 풀립니다.

| 질문 | 유형 | 최종 선택 경로 | 핵심 이유 |
|---|---|---|---|
| **Q1.** 지난 분기 지역별 지급 보험금 합계 | 집계 | A-3 시맨틱 레이어 지표 컴파일 | LLM은 지표·차원 이름만 고르고 조인·그레인·합계는 엔진이 결정적으로 계산 |
| **Q2.** `CL00044`와 정비업체·손해사정인 동일 + 접수일 ±365일 청구 | 관계 | A-1 매핑 그래프(`graph/mapped`) 기본 + 메모 엔티티 연결(`graph/extracted`) 병합 | 테이블 47건은 빠짐없이 보장, 메모 9건은 출처와 "미검증 추출" 표시를 달고 합쳐 총 56건 제시(연결 정확도·미연결 수 함께 보고) |
| **Q3.** 보통약관 제4조상 보상 대상 판정 | 규칙 판정 | 보험기간(SHACL-SPARQL) + 무면허(출처 포함 SHACL) + 고의·경주(경로 B 근거 검색 → 사람 확정) | 데이터로 떨어지는 조건과 문서 해석이 필요한 조건 분리, 보류 사유 명시 |
| **Q4.** 올해 사기 의심 청구에서 반복되는 수법 | 전체 요약 | 정형 필터(A) → 메모 수법 후보 도출(B) → 사람 승인 → LLM 라벨링 → 사람 감사 → SQL 집계(A) | 정형 필터로 대상(116건)을 먼저 좁히고, 숫자는 반드시 SQL이 집계 |

특히 Q4를 7단계로 나누어 처리하는 흐름은 실무에서 "비정형 요약 + 정량 집계"를 안전하게 결합하는 모범 패턴입니다. 아래 그림을 보며 1~7단계를 따라가 보세요.

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Q4를 엔진, LLM, 사람 단계로 나눠 푸는 일곱 단계(번호는 본문과 같습니다). 질의 시점 경계는 LLM이 메모에 라벨을 다는 4단계 뒤에 있고, 건수는 사람이 감사한 라벨을 SQL로 센 값입니다. 수치는 합성 보험 데이터의 값이며, 이 데이터에서는 청구마다 수법이 정확히 하나라 합계가 116입니다">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Q4 처리 흐름도로, 1~7단계에 번호가 붙어 있다. 왼쪽 열에서 엔진이 청구 116건을 거르고(1), LLM이 그 116건의 메모를 직접 또는 map-reduce로 읽어 수법 후보를 찾는다(2, GraphRAG 전역 검색은 메모가 수만 건일 때만). 사람이 수법 목록을 승인하고(3), LLM이 메모마다 그 목록에서 라벨과 근거 문장을 고른다(4). 세로 점선인 질의 시점 경계를 지나 오른쪽 열에서 사람이 라벨을 감사하고(5, 여기서는 116건 전부, 규모가 크면 표본이나 두 라벨러), SQL이 라벨별 건수 33, 36, 47을 내며(6), LLM이 쓴 요약의 숫자, 수법 이름, 인용한 근거 문장은 코드가 행과 대조한다(7). 범례는 질의 시점 경계를 LLM의 판단이 숫자·목록·판정·근거를 바꿀 수 있는 마지막 지점으로 풀이한다." />
</a>

1. **정형 필터(엔진):** `fraud_suspect = true`이고 사고일이 2026년인 청구 116건을 먼저 정확히 거릅니다.
2. **수법 후보 탐색(LLM):** 세 줄짜리 메모 116건은 LLM이 원문을 직접 또는 map-reduce로 읽으면 충분합니다(수만 건일 때만 걸러 낸 메모로 GraphRAG 전역 검색 색인).
3. **수법 목록 승인(사람):** 찾아낸 후보를 사람이 확정해 SKOS 용어집으로 고정합니다.
4. **메모별 라벨링(LLM, 질의 시점 경계):** LLM이 메모마다 승인된 목록에서 라벨 하나와 근거 문장을 고릅니다(애매하면 미분류).
5. **라벨 감사(사람):** 116건이면 전수 검토, 수만 건이면 수법별 층화 표본 감사나 이중 라벨링으로 정확도를 측정해 함께 보고합니다.
6. **수법별 집계(SQL):** 감사된 라벨 테이블을 SQL이 정확히 셉니다.
7. **요약 작성 및 코드 대조(LLM + 코드):** LLM이 최종 요약을 쓰되, 요약 속 숫자·수법명·인용 문장을 코드가 4·6단계 결과 행과 자동 대조합니다.

| 승인된 수법 | SQL 집계 건수 | 메모의 근거 문장 예시 |
|---|---|---|
| 고의 후미 추돌 | 33 | 급정거 직후 후미 추돌, 상대 차량 탑승자 3명이 같은 한의원에서 통원 치료 |
| 부품 과다 청구 | 36 | 견적서의 교환 부품 수가 사진상 파손 범위보다 많음 |
| 허위 렌트 기간 | 47 | 대차 기간이 수리 기간보다 9일 김, 렌트 업체가 정비업체와 같은 주소 |
| **합계** | 116 | *(합성 데이터는 청구당 수법 1개 기준; 실무에서는 다중·미분류 여부로 합계 대조)* |

(참고: 여기서 '고의 후미 추돌' 33건은 상대 차량의 사기 정황이고, Q3의 피보험자 고의 면책 12건과는 기준이 다른 별개 집계입니다.)

### 결론: 검증된 사실, 아직 증명되지 않은 것, 그리고 실무 도입 5단계

지금까지의 이론과 실증 근거를 종합하면 결론은 분명합니다. 에이전트의 답변을 다시 실행해 믿고 검증할 수 있는지는 의미가 검증됐는지와 LLM의 확률적 경계가 어디서 얼마나 좁게 끝나는지에 달렸습니다.

근거가 탄탄히 쌓인 영역은 경로 A입니다. (비록 주요 수치가 Sequeda 손해보험 벤치마크와 SPC·OntologyBench 프리프린트 중심이고 운영 시맨틱 레이어의 독립 측정은 아직 부족하지만 방향은 일관됩니다.) 지표를 코드로 정의하고 LLM이 이름만 고르게 하면 숫자는 엔진이 재현 가능하게 계산하고, 검토된 R2RML 매핑은 테이블 관계를 빠짐없이 돌려주며, SHACL은 OWL이 열린 세계 때문에 지나치는 누락과 중복을 닫힌 세계에서 잡아냅니다. 경로 B(GraphRAG)는 문서에만 숨어 있는 연결 후보 찾기와 정형 필터로 미리 좁힌 대규모 문서 요약에 뚜렷한 쓰임이 있습니다.

아직 증명되지 않았거나 주의해야 할 네 가지도 명확히 구분해야 합니다.
1. **무검증 LLM 모델 생성:** OWL(CQ4OE)과 시맨틱 레이어 YAML(OntologyBench) 모두 사람 검증 없는 LLM 생성 모델이 정확도를 높인다는 근거가 없으며, 조인 오류가 있으면 오히려 성능을 깎아먹습니다.
2. **GraphRAG의 보편적 우위:** 검색 토큰을 맞추고 판정자 순서 편향을 보정하면 벡터 RAG와의 격차가 크게 줄어들며, 요약 포괄성에서는 오히려 벡터 RAG가 앞서는 결과도 있습니다(단, 시간·일부 멀티홉 질문과 요약 다양성에서는 GraphRAG 강점이 남습니다).
3. **실무 라우터 정확도:** 질문을 경로 A와 B로 나누는 라우터의 실제 서비스 정확도를 공개 측정한 연구는 아직 없습니다.
4. **한국어 추출 품질:** 영어 중심 벤치마크와 영어 편향 추출기 탓에 한국어 문서에서는 직접 표본 검증과 엔티티 정규화 없이는 기대치를 낮게 잡아야 합니다.

실무 팀이 오늘 바로 적용할 수 있는 5단계 도입 순서를 제안합니다.

1. **질문 수집과 평가 세트 구축:** 사내 질의 로그를 네 유형(집계·관계·규칙 판정·전체 요약)으로 분류하고, 사람이 정답을 확인한 평가 세트를 먼저 만듭니다.
2. **집계부터 시맨틱 레이어로 고정:** 집계 질문 비중이 크다면 핵심 지표부터 시맨틱 레이어로 정의하고 재무 결산 수치와 대사해 검증합니다.
3. **관계·규칙 판정은 CQ 기반 온톨로지 + SHACL:** 필요한 질문만큼만 CQ로 범위를 좁혀 온톨로지와 매핑을 만들고, CQ는 SPARQL 테스트로, 데이터 무결성은 SHACL로 묶어 CI 관문에 넣습니다. LLM은 초안 속도를 높이는 도구로만 씁니다.
4. **문서 관계·요약은 정형 필터 + 그래프 검색:** 경로 A로 대상을 먼저 좁힌 뒤 경로 B를 붙이고, 반드시 같은 토큰 예산의 벡터 RAG와 나란히 비교해 실제 이득이 있는지 확인합니다.
5. **권한은 바깥 엔진에서 강제:** OWL·SHACL과 시맨틱 레이어에는 행·열 권한 의미론이 없고 원시 SQL 도구나 쓰기 권한 자격 증명으로 우회할 수 있으므로, 접근 제어는 질의하는 사용자의 신원을 기준으로 데이터베이스와 실행 엔진에서 강제합니다.

Cyc와 시맨틱 웹의 20년 교훈은 지금도 유효합니다. 세상 전체를 모델링하려 들면 끝나지 않습니다. 무엇을 물을지 먼저 정하고, 그 질문에 답하는 데 필요한 업무 의미만 검증해서 데이터 옆에 두는 순서가 가장 안전하고 빠른 길입니다.

이제 이 이론과 기준이 실제 클라우드 서비스에서는 어떻게 구현돼 있는지 확인할 차례입니다. [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서는 Amazon Neptune, Bedrock Knowledge Bases, `graphrag-toolkit`, COA, AWS Context가 구축과 질의의 어느 지점에 확률적 경계를 두고 있는지 공식 문서와 고정 커밋 코드로 확인합니다.

## 참고문헌

### 1. 왜 지금 이 네 가지 개념을 함께 알아야 하는가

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
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Ohio State University, Stanford University, 2024
- [A Methodology for Selecting and Composing Runtime Architecture Patterns for Production LLM Agents](https://arxiv.org/abs/2605.20173) — single-author preprint, 2026
- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — single-author preprint (no affiliation given), 2026
- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. 온톨로지(OWL)와 데이터 검증(SHACL): 왜 둘을 함께 써야 하는가

- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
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
- [ISO/IEC 21838-2:2021 (BFO)](https://www.iso.org/standard/74572.html) — ISO/IEC, 2021
- [ISO/IEC 21838-3:2023 (DOLCE)](https://www.iso.org/standard/78927.html) — ISO/IEC, 2023
- [FIBO](https://github.com/edmcouncil/fibo) — EDM Council, 2026

### 4. 온톨로지를 실무에서 만들고 검증하는 법: CQ와 릴리스 관문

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
- [Cyc](https://en.wikipedia.org/wiki/Cyc) — Wikipedia
- [A Review of the Semantic Web Field](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/) — Kansas State Univ., 2021

### 5. 지식 그래프 구축의 두 갈래: 테이블 매핑 vs 문서 추출

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al. (multi-university, data.world), ACM Computing Surveys, 2021
- [ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html) — Information technology, Database languages, GQL
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO, 2023
- [Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview) — Google Cloud, checked 2026-12-14
- [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries) — Spanner documentation, GRAPH_TABLE and graph queries in GoogleSQL
- [Neo4j Cypher Manual, CREATE](https://neo4j.com/docs/cypher-manual/current/clauses/create/) — Neo4j Cypher Manual, CREATE clause
- [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) — W3C, 2026
- [R2RML: RDB to RDF Mapping Language](https://www.w3.org/TR/r2rml/) — W3C, 2012
- [RML-Core](https://kg-construct.github.io/rml-core/spec/docs/) — W3C KG-Construct Community Group, 2026
- [Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction](https://arxiv.org/abs/2404.03868) — NUS, EMNLP 2024
- [KGGen: Extracting Knowledge Graphs from Plain Text with Language Models](https://arxiv.org/abs/2502.09956) — Stanford, University of Toronto, FAR AI, NeurIPS 2025
- [Are Large Language Models Effective Knowledge Graph Constructors? (v2)](https://arxiv.org/abs/2510.11297) — A*STAR et al., 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Michigan State University et al., KDD 2026
- [Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049) — A Theory for Record Linkage
- [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167) — A Survey of Blocking and Filtering Techniques for Entity Resolution
- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) — Microsoft, 2024
- [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) — HKU et al., 2024
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) — Zep AI, 2025
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — WU Vienna, The Open University et al., IP&M 2025
- [What is a Semantic Layer?](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/) — Enterprise Knowledge, checked 2026-12-14
- [Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering](https://arxiv.org/abs/2404.17723) — LinkedIn, SIGIR 2024

### 6. 정형 데이터 질의(경로 A): LLM이 고르고 엔진이 계산하게 만드는 세 방식

- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Southeast University, Free University of Bozen-Bolzano, Hohai University, IJCAI 2026
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Sapienza University of Rome, Free University of Bozen-Bolzano, Journal of Automated Reasoning, 2007
- [Exponential Lower Bounds and Separation for Query Rewriting](https://arxiv.org/abs/1202.4193) — Kikot, Kontchakov, Podolskii & Zakharyaschev, 2012
- [The Price of Query Rewriting in Ontology-Based Data Access](https://doi.org/10.1016/j.artint.2014.04.004) — Gottlob et al., Artificial Intelligence, 2014
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [The DL-Lite Family and Relations](https://arxiv.org/abs/1401.3487) — Free University of Bozen-Bolzano, Birkbeck et al., JAIR 2009
- [SQL's Three-Valued Logic and Certain Answers](https://doi.org/10.4230/LIPIcs.ICDT.2015.1) — Libkin, ICDT 2015
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [Wretblad et al., 2024](https://arxiv.org/abs/2408.04691) — Synthetic SQL Column Descriptions and Their Impact on Text-to-SQL Performance
- [dbt join logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs, checked 2026-12-14
- [LookML](https://cloud.google.com/looker/docs/what-is-lookml) — Looker documentation, What is LookML?
- [Cube](https://cube.dev/docs/product/data-modeling/overview) — Cube documentation, Data modeling
- [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake documentation, Overview of semantic views
- [dbt MCP 도구 목록](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt documentation, Available tools in the dbt MCP server
- [dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt documentation, MetricFlow commands
- [Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube documentation, REST API query format
- [SAP BusinessObjects, Universe Design Tool User Guide: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP BusinessObjects Information Design Tool, Chasm traps
- [Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Kimball dimensional modeling techniques, Additive, semi-additive, non-additive facts
- [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175) — Summarizability in OLAP and Statistical Data Bases (SSDBM 1997)
- [dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt documentation, Dimensions
- [Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149) — Semantic Layers for Reliable LLM-Powered Data Analytics: A Paired Benchmark of Accuracy and Hallucination Across Three Frontier Models
- [Pillai, 2026](https://arxiv.org/abs/2608.26157) — GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions
- [dbt, Validations](https://docs.getdbt.com/docs/build/validation) — dbt documentation, Validations (semantic layer)
- [dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests) — dbt documentation, Data tests
- [Getting Started with Apache OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi) — Snowflake, 2026
- [dbt, Groups](https://docs.getdbt.com/docs/build/groups) — dbt documentation, Groups

### 7. 비정형 문서의 그래프 검색(경로 B): 네 가지 GraphRAG의 원리와 차이

- [Peng et al.(Peking University·Zhejiang University·Ant Group, 2024)](https://arxiv.org/abs/2408.08921) — Graph Retrieval-Augmented Generation: A Survey
- [Han et al.(Michigan State University 외, 2025)](https://arxiv.org/abs/2501.00309) — Retrieval-Augmented Generation with Graphs (GraphRAG)
- [Fast unfolding of communities in large networks](https://arxiv.org/abs/0803.0476) — Université catholique de Louvain, 2008
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473) — Leiden University CWTS, 2019
- [Microsoft GraphRAG 계층 Leiden 코드](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26) — Microsoft GraphRAG source, hierarchical_leiden.py (commit 51363e0)
- [Fortunato & Barthélemy, PNAS, 2007](https://doi.org/10.1073/pnas.0605965104) — Resolution limit in community detection (PNAS)
- [An Analytical Comparison of Approaches to Personalizing PageRank](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf) — Stanford University, 2003
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023
- [microsoft/graphrag README (@ 51363e0)](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md) — Microsoft, 2026
- [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/) — Microsoft Research, 2024
- [GraphRAG: Improving global search via dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) — Microsoft Research, 2024
- [LazyGraphRAG: Setting a new standard for quality and cost](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) — Microsoft Research, 2024
- [When will LazyGraphRAG arrive? (issue #1512)](https://github.com/microsoft/graphrag/issues/1512) — Microsoft, 2025
- [LightRAG 병합 코드](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py) — LightRAG source, operate.py (commit 8c75ca6)
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) — Ohio State University, 2025
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) — Stanford University, 2024

### 8. GraphRAG의 이점은 언제 진짜인가: 통제 실험이 보여 준 진실

- [Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph](https://arxiv.org/abs/2307.07697) — IDEA Research, 2023
- [Think-on-Graph 2.0: Deep and Faithful Large Language Model Reasoning with Knowledge-guided Retrieval Augmented Generation](https://arxiv.org/abs/2407.10805) — IDEA Research, 2024
- [Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning](https://arxiv.org/abs/2310.01061) — Monash University, Griffith University, 2023
- [G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering](https://arxiv.org/abs/2402.07630) — National University of Singapore, University of Notre Dame, Meta AI et al., 2024
- [GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning](https://arxiv.org/abs/2405.20139) — University of Minnesota, 2024
- [Luo et al., BUPT 외, 2025](https://arxiv.org/abs/2507.21892) — Graph-R1: Towards Agentic GraphRAG Framework via End-to-end Reinforcement Learning
- [PathRAG: Pruning Graph-based Retrieval Augmented Generation with Relational Paths](https://arxiv.org/abs/2502.14902) — BUPT, 2025
- [KET-RAG: A Cost-Efficient Multi-Granular Indexing Framework for Graph-RAG](https://arxiv.org/abs/2502.09304) — 2025
- [MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation](https://arxiv.org/abs/2501.06713) — HKU, 2025
- [Hierarchical Lexical Graph for Enhanced Multi-Hop Retrieval](https://arxiv.org/abs/2506.08074) — Amazon, 2025
- [KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation](https://arxiv.org/abs/2409.13731) — Ant Group, 2024
- [TwoWiki.schema (OpenSPG/KAG @ e162ce1)](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema) — Ant Group, 2025
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiamen University, Hong Kong Polytechnic University, 2025
- [StructRAG: Boosting Knowledge Intensive Reasoning of LLMs via Inference-time Hybrid Information Structurization](https://arxiv.org/abs/2410.08815) — ISCAS, Alibaba, 2024
- [GraphRAG Indexing Methods](https://microsoft.github.io/graphrag/index/methods/) — Microsoft, 2026

### 9. 실전 설계: 두 경로를 고르고 섞는 법, 그리고 결론

- [Liu et al., 2023](https://arxiv.org/abs/2311.09818) — SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models
- [Text2SQL is Not Enough: Unifying AI and Databases with TAG](https://arxiv.org/abs/2408.14717) — UC Berkeley, Stanford University, 2024
- [MEBench: Benchmarking Large Language Models for Cross-Document Multi-Entity Question Answering](https://arxiv.org/abs/2502.18993) — HKUST(GZ), China Mobile, 2025
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
- [Sarmah et al., 2024](https://arxiv.org/abs/2408.04948) — HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction
