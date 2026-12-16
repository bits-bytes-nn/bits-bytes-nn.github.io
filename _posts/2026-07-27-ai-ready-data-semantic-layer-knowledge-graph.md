---
layout: post
title: "온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: 에이전트에게 업무 의미를 주는 이론과 방법 (파트 1)"
seo_title: "온톨로지·지식 그래프·GraphRAG·시맨틱 레이어: 이론과 방법 (파트 1)"
description: >-
  온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어를 검증 여부와 확률적 경계라는 두 기준으로
  정리합니다. 보험 예제로 각 방식이 잘 답하는 질문과 틀리는 방식을 비교합니다.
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

- 검증된 업무 의미를 데이터 옆에 두고 숫자와 목록 계산은 엔진에 맡기되, LLM은 개념 선택과 문서 읽기만 담당하게 하면 에이전트의 답변을 다시 실행해 검증하기 쉬워집니다. 그래프 검색은 문서에만 남아 있는 관계나 전체 요약에 쓰고, 탐색 대상은 정형 필터로 먼저 좁힙니다.
- 여기서는 두 가지 기준으로 아키텍처 구성 요소를 고릅니다. 첫째는 사람이나 실행 가능한 검사가 그 지식을 **검증했는가**입니다. 둘째는 LLM의 판단이 결과를 바꿀 수 있는 마지막 지점(**확률적 경계**)이 지식을 구축할 때와 질의에 답할 때 어디에 있는지, 그리고 그 지점에서 LLM이 결정하는 범위가 얼마나 넓은지입니다.
- 스키마만 받은 LLM은 업무 질문에서 자주 틀립니다. 손해보험 벤치마크에서 GPT-4의 text-to-SQL 정확도는 16.7%였지만 매핑을 갖춘 지식 그래프 위에서는 54.2%로 올랐고(매핑 유무의 효과가 함께 반영된 비교입니다), 실제 기업 데이터 웨어하우스 질의로 만든 벤치마크에서는 가장 성능이 좋은 방법도 11.4%에 그쳤습니다.
- 온톨로지 언어 OWL은 기록되지 않은 사실을 거짓이 아니라 '알 수 없음'으로 보고, 서로 다른 이름도 같은 개체를 가리킬 수 있다고 가정합니다. 그래서 "청구마다 계약은 하나"라는 규칙을 어긴 데이터도 오류로 보고하지 않습니다. 이런 무결성 검사는 W3C 검증 언어 SHACL이 맡습니다. LLM이 생성한 온톨로지와 시맨틱 레이어 모델 역시 검증을 거쳐야 쓸 만한 초안 수준이었습니다.
- 네 가지 GraphRAG 기법은 미리 구축해 두는 인덱스 구조가 서로 다릅니다. 검색 토큰 수를 맞추자 벡터 RAG와의 정확도 격차가 크게 줄었다는 연구가 있지만, 데이터셋 두 개에서 그래프 구축 모델과 생성 모델을 각각 하나씩 써서 측정한 결과입니다. 숫자를 세는 집계 질문은 직접 측정한 연구가 없고 간접 근거상으로도 취약할 가능성이 커서, 개수와 합계 계산은 엔진에 맡겨야 합니다.

*처음 읽는다면 1~2장의 문제 정의와 두 기준(검증 여부·확률적 경계), 5장의 '비정형 데이터의 시맨틱 레이어', 6장의 정형 질의 세 경로 표와 '정확도를 지키는 다섯 장치', 그리고 9~10장의 '두 경로를 고르고 섞는 기준'과 결론을 먼저 읽어도 전체 흐름을 따라갈 수 있습니다. 논리 기호, 가상 지식 그래프 질의 재작성, GraphRAG 기반 기술과 수식은 각 방식이 왜 그렇게 동작하는지 깊이 보고 싶을 때 돌아와 읽으면 됩니다.*

## 1. 스키마만 받은 에이전트가 틀리는 업무 질문

테이블 스키마만 받은 에이전트는 업무 질문을 자주 틀립니다. 어떤 코드 값이 무엇을 뜻하는지, 어떤 테이블을 어떤 경로로 조인해야 하는지처럼 스키마에 드러나지 않는 업무 의미를 모르기 때문입니다.

### 보험 예제와 질문의 네 유형

본문 전체에서 가상의 자동차 보험사를 예제로 사용합니다. 테이블, 데이터, 약관, 메모와 그 위에서 실행한 질의 결과는 모두 설명을 위해 만든 합성 예제이며 이후로는 따로 밝히지 않습니다. 정형 데이터는 다음 여덟 개 테이블로 구성됩니다.

| 테이블 | 열 |
|---|---|
| `customer` | `customer_id`, `customer_name`, `birth_year`, `region`, `segment` |
| `agent` | `agent_id`, `agent_name`, `branch_region` |
| `repair_shop` | `shop_id`, `shop_name`, `region` |
| `adjuster` | `adjuster_id`, `adjuster_name`, `team` |
| `policy` | `policy_id`, `customer_id`, `agent_id`, `product`, `start_date`, `end_date`, `annual_premium` |
| `coverage` | `coverage_id`, `policy_id`, `coverage_type`, `limit_amount`, `deductible` |
| `claim` | `claim_id`, `policy_id`, `coverage_id`, `loss_date`, `report_date`, `loss_region`, `shop_id`, `adjuster_id`, `status`, `fraud_suspect`, `claimed_amount` |
| `payment` | `payment_id`, `claim_id`, `paid_date`, `paid_amount` |

비정형 데이터는 보통약관(제1~5조), 손해사정 메모, 사고 보고서입니다. 약관 제4조는 보상하지 않는 손해로 고의 사고, 무면허 운전, 경주·시험 운전, 보험기간 밖의 사고를 듭니다. 일부 청구는 정비업체와의 연결이 테이블에 없고 손해사정 메모에만 적혀 있습니다. 메모 원문은 이렇습니다. "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술함."

이 스키마만 받은 에이전트가 "지난 분기 지역별 지급 보험금 합계"를 계산한다고 가정해 봅시다. 지급 보험금은 `payment.paid_amount`의 합일 수도, `claim.claimed_amount`의 합일 수도 있습니다. 지역 기준 역시 사고 지역(`claim.loss_region`), 고객 거주 지역(`customer.region`), 정비업체 지역(`repair_shop.region`), 대리점 지역(`agent.branch_region`) 네 가지가 후보이고, 분기를 지급일로 나눌지 사고일로 나눌지도 정해야 합니다. 어느 쪽이 맞는지는 회사 내부의 업무 정의에 따라 달라지지만 스키마에는 그 정의가 없습니다. `status`의 값 '지급완료', '심사중', '부지급'이 각각 무엇을 뜻하고 집계에 포함할지도 마찬가지입니다.

업무 질문은 원하는 답의 형태에 따라 네 유형으로 나눌 수 있습니다. 유형마다 정답의 조건이 다르고, 그 조건에 따라 선택할 구성 요소와 처리 경로도 달라집니다.

| 유형 | 예제 질문 | 맞는 답의 조건 |
|---|---|---|
| 집계 | Q1 지난 분기 지역별 지급 보험금 합계 | 정의대로 모든 행을 빠짐없이 센 정확한 숫자 |
| 관계 | Q2 기준 청구(`CL00044`)와 정비업체와 손해사정인이 모두 같고, 접수일(`report_date`) 차이가 365일 이내(앞뒤 모두)인 다른 청구 | 조건에 맞는 청구의 빠짐없는 집합 |
| 규칙 판정 | Q3 이 사고는 약관상 보상 대상인가 | 약관 조항을 근거로 든 판정 |
| 전체 요약 | Q4 올해 사기 의심 청구에서 반복되는 수법 | 많은 문서에 흩어진 내용을 모은 요약 |

Q1은 산출된 숫자가 맞는지만 확인하면 채점할 수 있습니다. 반면 Q4는 어떤 수법이 존재하는지부터 메모를 읽어 찾아야 하므로 정답 집합이 미리 정해져 있지 않습니다. 찾아낸 수법 목록을 사람이 승인하면 수법별 건수를 집계할 수 있지만, 그 수치는 메모마다 붙인 라벨의 정확도에 좌우됩니다. Q2와 Q3는 그 중간에 있습니다. Q2는 연결 정보가 테이블에 있으면 빠짐없는 집합을 구할 수 있지만 메모에만 남아 있으면 문서를 읽어야 합니다. Q3는 판정 규칙을 형식화할 수 있는 조건과 약관 문장을 해석해야 하는 조건이 섞여 있습니다.

### 16.7%와 54.2%: 매핑에 숨은 조인과 역할 코드

데이터 카탈로그 회사 data.world의 연구진은 2023년에 이 문제를 수치로 입증했습니다([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). 실험 도메인은 앞의 예제와 같은 손해보험입니다. OMG(Object Management Group)의 손해보험 표준 데이터 모델에서 청구, 지급, 준비금, 담보, 계약, 계약 당사자 역할 등 13개 테이블을 가져왔고 데이터는 테이블마다 몇 행씩 직접 입력했습니다. 평가 질문 43개는 질문 복잡도(단순 조회, 집계·지표 계산)와 스키마 복잡도(테이블 4개 이하, 5개 이상)를 교차해 네 범주로 나눴습니다.

비교 조건은 두 가지입니다. SQL 쪽에서는 GPT-4에 DDL(테이블과 열을 정의하는 SQL 문)과 질문을 주고 zero-shot으로 SQL을 생성하게 했습니다. SPARQL(그래프 데이터를 위한 W3C 질의 언어) 쪽에서는 같은 모델에 OWL(Web Ontology Language, 개념과 관계를 논리로 기술하는 W3C 표준 언어) 온톨로지 파일과 질문을 주어 SPARQL을 작성하게 했고, 이 질의를 data.world의 가상화 엔진에서 실행했습니다. 이 엔진은 테이블을 옮기지 않고 SPARQL을 SQL로 변환해 데이터를 지식 그래프처럼 조회하게 해 줍니다. 평가 지표는 실행 정확도(모델이 작성한 질의의 실행 결과가 정답과 일치하는 비율을 질문마다 여러 번 측정한 평균)였습니다. 결과는 SQL 16.7%, SPARQL 54.2%였습니다. 특히 테이블이 5개 이상 필요한 두 범주에서는 SQL이 한 문제도 맞히지 못했지만(0%) SPARQL은 각각 35.7%와 38.5%를 기록했습니다.

이 격차는 실험 설계에서 비롯했습니다. 가상화 엔진은 R2RML 매핑으로 동작했습니다. **R2RML**(W3C, 2012)은 관계형 테이블과 그래프를 연결하는 매핑 규칙 언어입니다. 모델에 제공한 온톨로지에는 클래스·속성의 이름과 정의역(domain, 속성의 주어가 속하는 클래스)·치역(range, 속성의 목적어가 속하는 클래스) 선언 정도만 들어 있었고, 실제 업무 의미 대부분은 모델이 보지 못한 매핑 파일 안에 숨어 있었습니다. 논문 부록에서 대리점(Agent) 클래스를 정의한 매핑은 이렇습니다(Turtle 표기에서 `a`는 타입 선언, `;`는 같은 주어 이어 쓰기, `[...]`는 익명 노드를 뜻합니다).

```turtle
# Sequeda et al.(2023) 부록의 R2RML 매핑 일부.
# dwo:queryBase 줄은 생략하고, 템플릿 URL의 호스트는 "…"로 줄였습니다.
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

'대리점'은 계약 당사자 역할 테이블에서 역할 코드가 `'AG'`인 행을 뜻합니다. 이 코드는 데이터 값이라 DDL에는 드러나지 않습니다. 청구와 비용 지급을 잇는 관계(`hasExpensePayment`) 역시 매핑 안에서 `claim_amount`와 `expense_payment`를 조인해 정의했고, 이런 SQL 질의 매핑이 모두 17개였습니다. SPARQL 쪽 모델은 `Agent`라는 클래스 이름만 선택하면 조인과 코드 필터를 엔진이 매핑대로 붙여 주었지만, DDL만 받은 SQL 쪽 모델은 같은 조인과 코드 값을 스스로 추측해야 했습니다. 논문이 분류한 SQL 오류도 존재하지 않는 열 이름, 없는 필터 값, 잘못된 조인이었습니다. 저자들도 SPARQL 쪽에 필요한 맥락이 이미 모두 담겨 있다는 반론("contains all the required context")이 가능하다고 인정하며, 정확도에는 맥락이 핵심("context is crucial for accuracy")이라고 정리했습니다. 다만 매핑을 제외하거나 DDL 쪽에 같은 정보를 제공한 절제 비교(ablation)는 논문에 없으므로, 매핑이 격차를 키웠다는 설명은 실험 설계를 토대로 한 글쓴이의 해석입니다. 따라서 이 결과는 질의 언어의 우열이라기보다 업무 의미를 한쪽에만 미리 제공한 효과로 보는 편이 맞습니다.

### 후속 연구의 72.55%와 첫 시도 42.88%

같은 팀은 2024년에 동일 벤치마크로 후속 연구를 발표했습니다([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). 모델이 작성한 SPARQL을 온톨로지의 정의역·치역 규칙으로 결정적으로 검증하고, 위반이 있으면 LLM이 최대 세 번까지 수정하게 했습니다. 세 번 안에 고치지 못하면 질의를 실행하지 않고 '모름'으로 응답합니다. 결과는 정확도 72.55%, '모름' 8%, 오답률 19.44%였습니다.

이 수치를 2023년의 54.2%에서 바로 오른 결과로 해석해서는 안 됩니다. 2024년 실험에서 검사 없이 첫 시도에 맞힌 비율은 42.88%였고, 논문도 개선 폭(29.67%포인트)을 이 42.88% 기준으로 계산했습니다. 두 논문 모두 GPT-4 zero-shot 설정이었지만 첫 시도 정확도는 실행 시점에 따라 11%포인트 넘게 달라졌습니다.

### 기업 웨어하우스에서 10%대인 text-to-SQL

13개 테이블에 몇 행씩 들어 있는 데이터는 실제 데이터 웨어하우스와 거리가 멉니다. MIT, Harvard, TU Munich, Intel, AWS AI 등이 만든 BEAVER는 비공개 기업 웨어하우스에서 실제 질의를 수집했습니다([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). 2026-05-13에 공개된 v3는 대학 IT 부서, 연구실 컴퓨팅 클러스터, 기숙사 운영 웨어하우스 세 곳에서 질문-SQL 9,128쌍을 구축했습니다. 254쌍은 한 달 치 실제 질의 로그와 보고서에서 추출했고 나머지는 실제 질의의 구조 템플릿으로 합성한 뒤 전문가가 검증했습니다. 데이터베이스당 테이블 수는 평균 101.5개입니다.

이 벤치마크에서 GPT-5.2 기반 에이전트의 실행 정확도는 10.8%였고 end-to-end 설정의 최고 기록도 ReFoRCE와 Claude 4.5 Sonnet 조합의 11.4%였습니다. 같은 방법이 공개 벤치마크 Spider 2.0에서는 62.9%를 기록했습니다. 필요한 테이블, 조인 키, 열, 도메인 지식, 질문 분해를 정답 힌트로 모두 제공해도 GPT-5.2 에이전트는 30.1%에 머물렀습니다. ReFoRCE의 모델 평균 실행 정확도를 보면 스키마 선택의 세 하위 과제(테이블 70.1%, 조인 키 35.5%, 열 61.6%) 중 조인 키 찾기가 가장 낮았고, 도메인 지식 과제는 20.4%로 더 떨어졌습니다. 논문이 지적하듯 조인 관계가 명시적으로 선언되지 않고 암묵적으로 존재하는 경우가 많기 때문입니다("Join relationships are frequently implicit rather than explicitly declared"). 다만 스키마 전체가 프롬프트에 들어가지 않아 모든 방법이 임베딩 검색으로 추린 상위 테이블만 받았다는 실험 조건도 함께 고려해야 합니다.

### 주석 오류가 있는 문제가 절반 넘는 공개 벤치마크

공개 벤치마크의 높은 점수도 액면 그대로 믿기 어렵습니다. UIUC 연구진은 CIDR 2026 논문에서 BIRD Mini-Dev 문제의 52.8%, Spider 2.0-Snow에서 정답 SQL이 공개된 121문제의 66.1%에 주석 오류가 있다고 보고했습니다([Jin et al., 2026](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf)). 주석자가 도메인 지식을 오해해 생긴 오류도 포함돼 있었습니다. 정답을 작성하는 사람도 업무 의미를 모르면 틀립니다. BIRD Dev 100문제의 주석을 바로잡자 공개 에이전트 다섯 개의 순위가 최대 세 계단이나 바뀌었습니다. 리더보드의 90%대 점수를 사내 데이터에서 기대할 정확도로 그대로 받아들여서는 안 됩니다.

### 테이블 고르기에 필요한 메타데이터

에이전트는 SQL을 작성하기 전 단계에서도 실수합니다. Google 연구진의 [An Agentic Approach to Metadata Reasoning](https://arxiv.org/abs/2604.20144)(v3, 2026-10-22)은 분석 과제에 필요한 테이블을 빠짐없이, 그러면서도 최소한으로 골라내는 문제를 다룹니다. 이들이 제안한 Metadata Reasoner는 테이블 검색으로 후보를 먼저 받은 뒤 계보, 품질 지표, 사용 패턴, 용어집이나 온톨로지 같은 메타데이터를 에이전트가 직접 조회하며 후보를 좁혀 나갑니다. 실제 데이터 레이크 기반의 KramaBench에서 평균 F1 88.63%를 기록해 가장 강한 기준선(Agentic SQL)보다 10.73%포인트 높았습니다. 저자들은 기존 카탈로그가 사람이 읽는 용도로 만들어졌다고 지적합니다. 공유 키가 있더라도 고객 테이블을 주문과 이을지 반품과 이을지는 관계의 업무 의도를 따져야 알 수 있습니다.

### 용도에 따라 정해지는 'AI-ready 데이터'

'AI-ready 데이터'의 정의로는 Gartner의 정의가 자주 인용됩니다. Gartner는 2025-02-26 보도자료에서 AI-ready 데이터는 특정 용도를 대표해야 하고 그 용도에 필요한 패턴, 오류, 이상값까지 모두 담아야 하며 준비됐다는 사실을 메타데이터로 입증해야 한다고 밝혔습니다([Gartner, 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)). 이 정의에는 수치 기준이 없으므로 어떤 데이터가 AI-ready인지는 질문과 용도를 정해야 판단할 수 있습니다. 같은 보도자료의 "AI-ready 데이터가 뒷받침하지 않는 AI 프로젝트의 60%를 2026년까지 중단할 것"이라는 수치는 측정 결과가 아닌 예측입니다.

Gartner는 2026-05-11 보도자료에서 전통적인 스키마 기반 데이터 모델만으로는 업무 맥락과 데이터 의미가 빠져 있어 에이전틱 AI에 충분하지 않다("Traditional schema-based data models alone no longer suffice for agentic AI because they lack business context and data meaning")고 밝히며 초점을 의미로 옮겼습니다([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)). 이 자료의 정확도·비용 개선 수치 역시 산출 방법이 공개되지 않은 예측입니다.

용도와 메타데이터를 다루는 표준은 이미 나와 있습니다. 데이터 계약(data contract)의 개방 표준 ODCS는 품질 규칙을 정확성, 완전성, 적시성, 유일성 같은 차원으로 분류해 계약 안에 명시하게 합니다([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)). OpenLineage는 어떤 작업이 어떤 데이터셋을 읽고 써서 무엇을 만들었는지를 실행 이벤트로 남기는 계보(lineage) 표준입니다([OpenLineage](https://openlineage.io/docs/spec/object-model/)). 데이터 메시의 '데이터 제품' 원칙은 소유 도메인이 데이터를 찾고 이해하고 신뢰할 수 있게 만들어 제공하라고 요구합니다([Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html)). 셋 다 데이터가 준비됐다는 근거를 메타데이터로 남기는 방법이고, 어느 품질 차원과 계보가 필요한지는 역시 용도에 따라 달라집니다.

업계 글에서 자주 보는 analytics-ready, ML-ready, AI-ready의 구분은 표준 기구가 정한 용어가 아닙니다. 업무 맥락이 분석가의 머릿속에 있는지, 피처 정의에 있는지, 데이터 옆에 기계가 읽을 수 있는 형태로 붙어 있는지를 설명하는 틀입니다. Gartner 정의의 두 요소인 용도와 메타데이터를 바탕으로, 여기서는 AI-ready 데이터를 정해 둔 질문에 답하는 데 필요한 업무 의미가 기계가 읽을 수 있는 형태로 데이터 옆에 정의되고 검증된 데이터로 규정합니다.

## 2. 지식을 나누는 두 기준: 검증과 확률적 경계

에이전트에 제공하는 업무 의미에는 사람이 설계·검증한 지식과 LLM이 추출해 검토 없이 쓰는 지식이 섞여 있습니다. 온톨로지, 지식 그래프, 시맨틱 레이어, 카탈로그를 두 가지 기준으로 나눠 보겠습니다. 첫째는 지식을 검증했는지 여부이고, 둘째는 지식을 구축할 때와 질문에 답할 때 LLM의 판단이 어디서 끝나는지입니다.

### 첫 번째 기준: 검증

**검증된 지식**은 사람이 참이라고 보증한 지식이거나, 데이터를 대상으로 실행하는 검사로 참·거짓이 판정되는 지식입니다. 사람이 설계했거나 기계의 제안을 사람이 검토해 승인한 지식이 전자이고, 테이블의 날짜로 계산해 확인하는 보험기간 조건이 후자입니다. **검증되지 않은 추출**은 LLM이 문서나 데이터에서 뽑은 결과를 검토 없이 그대로 질의 대상으로 쓰는 지식입니다. 이 기준은 누가 초안을 작성했는지 따지지 않으므로 LLM이 만든 초안도 사람이 검토해 승인하면 검증된 지식이 됩니다. SHACL 셰이프(데이터 그래프가 지켜야 할 조건) 검사는 형식과 일관성을 확인할 뿐 추출한 사실이 참인지는 판정하지 않습니다. 메모에서 추출한 면허 여부는 출처가 붙어 셰이프를 통과하더라도 검증되지 않은 추출입니다.

HKUST와 홍콩침례대학 연구진의 프리프린트 OntologyBench(2026-12)에서는 테이블과 업무 개념을 YAML로 적은 시맨틱 레이어를 검증해 제공하자 문제 풀이 에이전트(solver agent)의 정확도가 원본 데이터만 줄 때보다 8.2~13.2점 올랐고, 에이전트가 스스로 만든 모델로는 통계적으로 유의한 차이가 없었습니다([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). 다만 검증된 모델의 초안은 질문까지 보고 만들었으므로 정보량 차이도 함께 섞여 있습니다.

### 두 번째 기준: 확률적 경계

Q1 "지난 분기 지역별 지급 보험금 합계"를 두 방식으로 풀어 보면 이 기준이 무엇을 가리키는지 분명해집니다. DDL을 받는 text-to-SQL에서는 LLM이 SQL 전체를 작성합니다. 어느 지역 열을 쓰고 `payment`를 어떻게 조인하며 어떤 `status`를 거를지가 모두 LLM의 판단이고, 데이터베이스는 그 SQL을 실행할 뿐입니다. 반면 시맨틱 레이어에서는 LLM이 '지급 보험금 합계'라는 지표와 '사고 지역'이라는 차원의 이름만 고르고, SQL은 엔진이 정의대로 생성합니다. '지난 분기'도 레이어가 상대 기간을 이름으로 제공하면 선택만 하면 되지만, 그런 이름이 없으면 날짜 조건은 LLM이 직접 적습니다. text-to-SQL에서는 LLM의 판단이 SQL을 완성한 뒤에 끝나고 시맨틱 레이어에서는 SQL을 생성하기 전에 끝납니다. 엔진이 돌려준 지역별 합계 일곱 행으로 LLM이 답변 문장을 작성하더라도, 행을 답변과 함께 반환하고 문장 속 숫자를 코드로 행과 대조하면 LLM의 마지막 판단 지점은 여전히 SQL 생성 전에 머뭅니다.

이처럼 LLM의 판단이 결과(숫자, 목록, 판정, 근거)를 바꿀 수 있는 마지막 지점을 **확률적 경계**라고 부르겠습니다. 그 뒤에서는 같은 입력에 같은 결과를 내는 결정적 코드나, 기록으로 남는 사람의 승인만 결과를 다룹니다. 사람의 승인은 다시 실행해 재현할 수 없으므로 같은 결과를 다시 얻으려면 승인한 결과물을 보관해야 합니다. 경계는 두 곳에 놓입니다.

- **구축 시점 경계**는 지식을 만드는 과정에서 LLM이 마지막으로 판단하는 지점입니다. 이 경계의 위치에 따라 다시 구축했을 때 같은 결과물이 나오는지가 달라집니다.
- **질의 시점 경계**는 질문에 답하는 과정에서 LLM의 판단이 답의 숫자·목록·판정·근거를 마지막으로 바꿀 수 있는 지점입니다. 이 경계에 따라 같은 질문을 다시 실행했을 때 같은 답이 나오는지, 답이 틀렸을 때 어느 단계부터 점검할지가 달라집니다.

경계를 볼 때는 위치와 함께 그 지점에서 LLM이 결정하는 범위도 살핍니다. 온톨로지와 매핑 위에서 LLM이 SPARQL을 작성하고 엔진이 SQL로 변환하는 방식도 경계가 SQL 앞에 있지만, 그 SPARQL은 LLM이 자유롭게 작성한 질의입니다. 시맨틱 레이어에서 LLM이 내놓는 것은 관리되는 목록에서 고른 이름뿐입니다. 경계의 위치가 같다면 LLM이 고를 수 있는 범위가 좁을수록 오류가 적고 원인도 찾기 쉽다는 점을 구성 요소 선택의 원칙으로 삼습니다. 뒤에서 다룰 근거는 시스템 전체를 비교한 결과라서 범위의 효과만 떼어내 측정한 것은 아닙니다.

구축 쪽도 같은 기준을 적용합니다. 외래 키를 읽어 코드로 매핑을 만들면(W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/), 2012) 구축 시점 경계가 없고, 원본이 바뀌어 다시 색인해도 같은 입력에서는 같은 그래프가 나옵니다. 다만 이런 매핑은 `'AG'` 같은 역할 코드의 뜻을 담지 못합니다. LLM이 초안을 작성하고 사람이 검토해 확정하면 LLM의 판단은 검토 전에 끝나므로 경계는 검토 앞에 놓입니다. LLM이 문서에서 뽑은 트리플(주어, 관계, 목적어로 된 사실 하나)을 그대로 그래프에 넣으면 경계는 구축의 맨 끝에 남고, 같은 메모를 다시 넣어도 다른 관계 이름이 나올 수 있습니다. 저장해 둔 스냅숏은 점검할 수 있어도 다시 구축한 그래프가 같다는 보장은 없습니다.

그래프에 필요한 사실이 빠짐없이 들어 있는지는 두 기준과 별개로 원본과 대조해 따로 측정해야 합니다. 매핑으로 구축한 그래프는 매핑이 테이블의 모든 행을 결정적으로 옮기므로 테이블에 있는 사실은 빠뜨리지 않습니다. 추출한 그래프는 원본과 맞춰 봐야 알 수 있고, 빠진 것이 없더라도 연결 자체가 맞는지는 따로 확인해야 합니다. 보험 예제에서 이 두 가지를 어떻게 확인하는지는 Q2의 메모 연결을 다룰 때 살펴봅니다.

두 기준은 서로 독립입니다.

| 구축에 LLM 판단 | 검증됨 | 검증되지 않음 |
|---|---|---|
| 없음 | 키에서 코드로 만들고 사람이 외래 키를 검토한 R2RML 매핑 | 정해 둔 규칙으로 추출해 검토 없이 넣은 손해사정 메모의 머리말(계약, 사고일, 담당) |
| 있음 | LLM이 작성하고 데이터 담당자(steward)가 승인한 카탈로그 열 설명(LLM 판단은 검토 전에 끝남) | LLM이 문서에서 추출해 그대로 넣은 트리플(LLM 판단이 구축 끝까지 남음) |

메모 머리말은 다시 처리해도 같은 값이 나오지만 아무도 참이라고 보증하지 않았고, 열 설명은 승인됐지만 다시 생성하면 다른 문장이 나옵니다. 결과를 믿을 수 있는지는 검증 여부가 결정합니다. 다시 실행해 같은 결과가 나오는지, 틀렸을 때 어느 단계를 점검할지는 경계의 위치와 그 지점에서 LLM이 결정하는 범위에 달렸습니다.

그래프 검색에서는 HippoRAG(Ohio State University 등, 2024) 계열이 좋은 예입니다([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831)). 이 방법은 개인화 PageRank(PPR)로 문단의 순위를 매깁니다. PPR은 질문에 나온 개체 노드에서 출발해 그래프를 따라 이동하다가 일정 확률로 출발점으로 돌아오는 방식으로 노드의 중요도를 계산하며, 같은 그래프와 출발점이면 항상 같은 결과를 냅니다. 하지만 그 그래프는 LLM이 OpenIE(정해 둔 관계 목록 없이 문장에서 트리플을 추출하는 방식)로 만들었고, 질문에서 출발 개체를 고르는 일과 찾은 문단을 읽고 답을 작성하는 일도 LLM이 합니다. 구축 시점 경계는 OpenIE 추출 뒤에 있습니다. 임베딩이 비슷한 명사구끼리 잇는 동의어 간선을 그다음에 붙이는데, 이 과정은 결정적입니다. LLM이 작성한 답 자체가 최종 결과이므로 질의 시점 경계는 답변 뒤에 있습니다. 그래서 그래프 검색 기법은 검색 단계에서 LLM이 몇 번 판단하는지로 비교합니다.

같은 개념을 가리키는 용어가 이미 있습니다. Srinivasan의 프리프린트(2026)는 LLM 출력이 시스템의 행동이 되는 지점을 'stochastic-deterministic boundary(SDB)'라고 부르고, 제안자·검증자·확정 단계·거부 신호로 된 계약으로 정의합니다([Srinivasan, 2026](https://arxiv.org/abs/2605.20173)). 단독 저자의 프리프린트 SPC("Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL", 2026-08)도 'stochastic boundary'라는 표현을 씁니다([Ai, 2026](https://arxiv.org/abs/2608.16663)). 두 논문의 경계는 질의 시점 경계에 해당하며, 여기서는 같은 개념을 구축 단계에도 따로 적용합니다.

### 두 기준으로 배치한 네 가지 구성 요소

에이전트에 업무 의미를 공급하는 구성 요소는 네 가지입니다.

- **온톨로지(ontology)**: 업무 개념(클래스), 개념 사이의 관계(속성), 그 관계가 지켜야 할 조건(공리)을 논리로 기술한 모델입니다.
- **지식 그래프(knowledge graph)**: 개체와 관계를 노드와 간선으로 저장한 데이터입니다. 테이블 매핑으로 구축하는 지식 그래프와 문서에서 추출하는 지식 그래프가 있습니다.
- **시맨틱 레이어(semantic layer)**: 웨어하우스 테이블 위에 지표, 차원, 엔티티, 조인을 선언해 두고 요청이 오면 엔진이 그 선언대로 SQL을 생성하는 구성 요소입니다.
- **카탈로그(catalog)와 용어집(glossary)**: 어떤 데이터가 어디 있고 누가 만들었으며 누가 쓸 수 있는지, 업무 용어가 무엇을 뜻하는지 정리한 목록입니다.

제목의 GraphRAG는 문서에서 추출한 지식 그래프를 질문에 맞게 검색해 LLM에 건네는 기법들을 가리키므로 지식 그래프 범주에 넣었습니다. 카탈로그와 용어집은 제목에 없지만 다른 세 구성 요소가 맞는 테이블과 용어를 찾을 때 기대는 메타데이터라서 네 번째 구성 요소로 포함했습니다.

이 네 구성 요소를 두 기준과 데이터 형태(정형·비정형)에 따라 배치한 지도가 아래 그림입니다. 그림의 경계 위치는 각 요소를 일반적인 구성으로 쓸 때 기준입니다. 그림의 A·B는 바로 아래에서 정의하는 두 경로이고, A-1은 경로 A 가운데 온톨로지와 매핑을 거쳐 원본 데이터베이스를 질의하는 OBDA(ontology-based data access) 방식입니다.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 구성 요소마다 지식을 검증했는지, 데이터가 정형인지 비정형인지, 두 확률적 경계가 어디 있는지를 한 장에 정리한 지도. 그림의 A와 B는 바로 아래에서 정의하는 두 경로(정형 데이터 질의, 그래프 검색)이고, A-1은 경로 A 가운데 매핑 위에서 LLM이 SPARQL을 작성하는 방식(OBDA)입니다. Q2의 메모에만 있는 연결은 구축할 때 메모마다 추출하는데, 메모에 코드가 있으면 규칙으로, 이름만 있으면 LLM으로 잇고 A-1로 조회합니다. Q4의 질의 시점 경계는 메모에 라벨을 붙인 뒤에 있습니다">
  <img src="/assets/images/ai-ready-map.png" alt="검증 여부를 세로로, 정형과 비정형을 가로로 나눈 지도. 정형·검증 영역에 시맨틱 레이어와 테이블에서 매핑한 지식 그래프가, 비정형·미검증 영역에 문서에서 추출한 지식 그래프가 있고, 온톨로지는 위쪽 두 영역에, 카탈로그·용어집은 두 행 사이에 걸쳐 있다. 구성 요소마다 두 경계의 위치와 맡는 질문(Q1~Q4)이 적혀 있고, 범례는 질의 시점 경계를 LLM의 판단이 답의 숫자·목록·판정·근거를 바꿀 수 있는 마지막 지점으로 풀이한다." />
</a>

이 지도에서 지식 그래프는 두 곳에 배치됩니다. 테이블 매핑으로 구축한 그래프는 시맨틱 레이어와 같은 영역에, 문서에서 추출한 그래프는 반대편 영역에 있습니다. 둘 다 지식 그래프라고 부르지만 정확도와 검증 방법이 달라서 끝까지 구분해 다룹니다. 문서에서 추출한 그래프도 사람이 검토하면 검증된 지식 쪽으로 옮겨 가지만, 검토할 분량이 문서 수만큼 늘어납니다.

지도에서 온톨로지의 질의 시점 경계는 '사실을 개념에 대응시킨 뒤'에 있습니다. Q3라면 질문 속 사고를 청구 `CL00044`로 옮기고 검사할 면책 사유를 고르는 일까지는 LLM이 맡을 수 있지만, 그 뒤에 규칙을 적용하는 검사는 결정적입니다. 고의나 경주처럼 문서를 읽어야 판정할 수 있는 사유에서는 LLM이 근거를 고르는 일이 판정 직전까지 남으므로 지도의 위치는 규칙으로 적을 수 있는 사유에 한정됩니다.

검증된 모델 위에서 엔진이 답을 계산하는 길을 **정형 데이터 질의(경로 A)**, 문서에서 추출한 그래프에서 근거를 찾아 LLM이 답을 작성하는 길을 **그래프 검색(경로 B)**이라고 부르겠습니다. Q2의 메모 연결처럼 추출한 사실을 경로 A의 질의에 더할 때는 출처를 붙여 따로 두므로 답에서 그 행은 검증되지 않은 추출로 표시됩니다. Q4는 경로 A로 거른 청구의 메모에서만 경로 B로 수법을 찾는 식으로 두 경로를 함께 쓰며, 구체적인 절차는 두 경로를 섞는 방법을 다룰 때 살펴봅니다.

### 온톨로지와 시맨틱 레이어: 열린 세계와 닫힌 세계

온톨로지와 시맨틱 레이어는 둘 다 업무 개념과 관계를 선언해 자주 혼동됩니다. 여기서는 온톨로지를 열린 세계의 개념 모델로, 시맨틱 레이어를 닫힌 세계의 계산 모델로 구분합니다.

**열린 세계 가정(open-world assumption)**은 데이터에 없는 사실을 거짓으로 보지 않고 '알 수 없음'으로 보는 가정입니다. OWL이 이 가정을 따릅니다([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)). **닫힌 세계 가정(closed-world assumption)**은 데이터에 없는 사실을 거짓으로 보는 가정이며 SQL과 데이터베이스가 따릅니다.

보험 예제로 보면 차이가 분명합니다. 온톨로지에 "모든 청구(`ins:Claim`)는 계약(`ins:Policy`)을 정확히 하나 가진다"고 선언해도 계약이 비어 있는 청구가 있다고 해서 모순이 생기지는 않습니다. 추론기(reasoner, 공리에서 논리적으로 따라 나오는 사실인 함의를 계산하는 프로그램)는 기록되지 않은 계약이 어딘가 존재한다고 봅니다. 시맨틱 레이어에서 '지급 보험금 합계'를 `payment.paid_amount`의 합으로 정의하면 엔진은 `payment` 테이블에 있는 행만 더합니다. 지급 행이 없는 청구는 합계에 들어가지 않고 결과는 지금 있는 행으로 정확히 계산한 숫자 하나입니다. 온톨로지는 개념이 무엇이고 서로 어떻게 이어지는지를 정형·비정형 데이터에 공통으로 적고 그 위에서 추론하게 합니다. 시맨틱 레이어는 테이블에서 숫자를 어떻게 집계할지를 적습니다. 온톨로지 쪽에서 닫힌 세계의 검사가 필요하면 데이터가 정해 둔 조건을 지키는지 검사하는 W3C 표준 SHACL을 따로 씁니다.

Apache Ossie(인큐베이팅)는 스스로를 시맨틱 레이어와 온톨로지를 함께 다루는 개방 규격으로 소개하며, 지표 정의와 온톨로지를 한 규격 안에 나란히 둡니다([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)). 앞에서 본 OntologyBench의 YAML도 이 규격을 따릅니다.

## 3. 열린 세계의 OWL, 닫힌 세계의 SHACL

OWL은 무엇이 참인지 정의하고 거기서 새 사실을 추론하지만, 데이터가 누락되거나 중복됐다고 오류를 보고하지는 않습니다. 데이터가 규칙을 지키는지 검증하는 일은 SHACL이 맡습니다. Q3 같은 규칙 판정에는 두 표준이 모두 필요하며, 둘을 다 쓰더라도 약관 원문을 읽고 판단해야 할 부분은 남습니다.

### 형식화의 세 단계: 택소노미, SKOS, 온톨로지

업무 의미를 기계가 읽을 수 있게 적는 방법은 형식화 수준에 따라 세 단계로 나뉩니다.

- **택소노미(taxonomy)**는 상하 관계만 있는 분류 체계입니다. "담보 > 대물배상"처럼 계층을 나열할 뿐 추론 규칙은 없습니다.
- **SKOS**(Simple Knowledge Organization System, W3C 권고안 2009)는 용어집과 분류 체계를 RDF로 교환하는 표준입니다. **RDF**(Resource Description Framework)는 모든 사실을 트리플로 적는 W3C 데이터 모델이고, 트리플의 주어와 술어는 **IRI**(웹 주소 꼴의 전역 식별자)로 가리킵니다. SKOS는 개념 하나를 개체로 두고 `skos:prefLabel`(대표 표기), `skos:altLabel`(다른 표기), `skos:broader`(상위 개념), `skos:related`를 붙입니다. 명세 자체에서도 SKOS가 형식 지식 표현 언어가 아니라고 밝힙니다("SKOS is not a formal knowledge representation language", [W3C, 2009](https://www.w3.org/TR/skos-reference/)). `skos:broader`는 상위 개념을 표시할 뿐 대물배상 담보에 속한 계약이 배상책임 담보에도 속한다는 결론을 자동으로 이끌어 내지는 않습니다.
- **온톨로지(ontology)**는 클래스, 속성, 공리를 논리로 기술해 함의를 계산할 수 있게 한 모델입니다.

SKOS는 카탈로그 안에서 용어집을 맡습니다. 부서마다 "지급 보험금", "보험금 지급액", "paid_amount"로 부르는 지표를 한 개념의 `prefLabel`과 `altLabel`로 묶고 열(column)과 연결해 두면, 에이전트가 질문에 나온 표현을 해당 열에 매핑할 수 있습니다. 여기에 필요한 것은 추론보다 사람이 합의한 표기와 정의입니다.

온톨로지의 정의로 가장 많이 인용되는 문장은 Stanford KSL의 Tom Gruber(1993)가 쓴 "An ontology is an explicit specification of a conceptualization"이고([Gruber, 1993](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf)), Studer 등(1998)이 여기에 '형식적'과 '공유된'이라는 조건을 더했습니다([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)). 여기서는 뒤의 정의, 즉 논리로 기술하고 업무 담당자들이 합의한 모델을 온톨로지라고 부릅니다.

### 보험 예제의 T-Box, R-Box, A-Box

기술 논리(Description Logic, DL)는 OWL 2 DL의 바탕이 되는 논리이고 온톨로지의 공리를 세 묶음으로 나눕니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **T-Box**(terminological box): 클래스 사이의 관계와 제약입니다. 데이터베이스의 스키마에 해당합니다.
- **R-Box**(role box): 속성(DL에서는 역할, role) 사이의 관계입니다. 속성 계층, 속성 체인, 전이성 같은 속성의 성질을 적습니다.
- **A-Box**(assertional box): 개별 개체에 대한 사실입니다. 테이블의 행에 해당합니다.

아래는 보험 예제를 OWL 2로 적은 T-Box입니다. 표기는 RDF 트리플을 텍스트로 적는 W3C 문법 **Turtle**이고, `ins:Claim`처럼 접두어가 붙은 이름은 `@prefix`로 선언한 IRI의 약칭입니다. 청구(`claim.policy_id`)가 계약을, 계약(`policy.customer_id`)이 고객을 가리키는 테이블 관계를 옮겼습니다. 마지막 공리가 "청구마다 계약은 정확히 하나"입니다.

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:RepairShop a owl:Class .
ins:Adjuster   a owl:Class .

ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .
ins:repairedAt a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:RepairShop .
ins:handledBy  a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Adjuster .
ins:lossDate   a owl:DatatypeProperty ; rdfs:domain ins:Claim  ; rdfs:range xsd:date .
ins:reportDate a owl:DatatypeProperty ; rdfs:domain ins:Claim  ; rdfs:range xsd:date .
ins:startDate  a owl:DatatypeProperty ; rdfs:domain ins:Policy ; rdfs:range xsd:date .
ins:endDate    a owl:DatatypeProperty ; rdfs:domain ins:Policy ; rdfs:range xsd:date .
ins:licenseFinding a owl:ObjectProperty ; rdfs:domain ins:Claim .
ins:driverLicensed a owl:DatatypeProperty ; rdfs:range xsd:boolean .

ins:Claim rdfs:subClassOf [
    a owl:Restriction ;
    owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ;
    owl:onClass ins:Policy
] .
```

R-Box에는 두 가지를 둡니다. 속성 체인은 "청구가 속한 계약의 계약자가 그 청구의 청구인"이라는 규칙이고, 속성 계층은 정비업체와 손해사정인을 "청구에 관여한 상대"로 묶습니다. Q2처럼 같은 상대를 거친 청구를 찾을 때 두 속성을 한 번에 따라갈 수 있습니다.

```turtle
# 접두어 ins:, owl:, rdfs:는 위 T-Box 블록의 선언을 그대로 씁니다.
ins:claimant a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

ins:involves   a owl:ObjectProperty .
ins:repairedAt rdfs:subPropertyOf ins:involves .
ins:handledBy  rdfs:subPropertyOf ins:involves .
```

A-Box의 개체 IRI는 `https://example.com/insurance/<테이블>/<ID>` 꼴로 짓습니다. Turtle 약칭(prefixed name)의 로컬 이름에는 이스케이프(`\/`) 없이는 `/`를 넣을 수 없어 테이블마다 접두어를 둡니다. 고객 `C0034`, 계약 `P00757`, 청구 `CL00044`는 예제 데이터의 행 그대로입니다. 계약 링크가 없는 `CL09001`과 둘인 `CL09002`는 원본 데이터를 옮길 때 흔히 생기는 오류 사례를 보여 주려고 넣었습니다.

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

claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-01-11"^^xsd:date ; ins:reportDate "2026-01-14"^^xsd:date .
claim:CL09001 a ins:Claim ; ins:lossDate "2026-05-10"^^xsd:date .
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .
```

T-Box와 A-Box의 구분은 공학적인 관례입니다. DL 입문서 역시 A-Box와 T-Box의 구분에 깊은 논리적 의미는 없다고 설명합니다("the distinction between ABox and TBox does not have a deeper logical meaning", [Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). "온톨로지는 스키마, 지식 그래프는 데이터"라는 설명은 출발점으로만 쓸 만합니다.

### 함의: 모든 모델에서 성립하는 사실

OWL의 답이 무엇을 보장하는지는 DL의 의미론이 정합니다. 클래스와 속성과 개체를 실제 원소와 원소 쌍에 대응시킨 것 가운데 온톨로지의 공리를 모두 만족하는 것을 **모델(model)**이라 하고, 어떤 사실이 모든 모델에서 성립하면 온톨로지가 그 사실을 **함의(entail)**한다고 합니다. 모델이 하나라도 있으면 온톨로지는 **일관적(consistent)**입니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). 모델이 하나도 없는 비일관적 온톨로지는 서로 모순되는 결론까지 모두 함의하므로 공리 하나만 잘못돼도 추론기의 답을 믿을 수 없습니다. 그래서 일관성 검사는 CI에서 가장 먼저 실행합니다.

기본 SPARQL은 그래프에 적힌 트리플만 맞추므로 함의를 답에 포함하려면 엔진이 SPARQL 1.1 Entailment Regimes(W3C 권고안 2013)의 함의 체계를 지원해야 합니다([SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/)). 뒤의 정형 데이터 질의 재작성에서 쓰는 표기는 네 가지입니다($$\top$$는 모든 원소의 클래스).

| 표기 | 뜻 | 예제에서 |
|---|---|---|
| $$C \sqsubseteq D$$ | $$C$$인 원소는 모두 $$D$$ | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ |
| $$\exists R.C$$ | $$R$$로 이어진 상대 중 $$C$$인 것이 하나 이상 있는 원소 | $$\exists \mathsf{claimOf}.\mathsf{AutoPolicy}$$: 자동차 계약에 걸린 청구 |
| $$\exists R$$ | $$\exists R.\top$$의 약칭. $$R$$로 이어진 상대가 하나라도 있는 원소 | $$\exists \mathsf{claimOf}$$: 계약을 가리키는 원소 |
| $$R^-$$ | $$R$$의 역관계. $$x$$가 $$R$$로 $$y$$에 이어지면 $$y$$가 $$R^-$$로 $$x$$에 이어짐 | $$\exists \mathsf{claimOf}^-$$: 청구가 하나 이상 걸린 계약 |

속성 체인은 $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$입니다. A-Box에 `CL00044 claimOf P00757`과 `P00757 heldBy C0034`가 있으므로 모든 모델에서 `CL00044 claimant C0034`가 성립합니다.

### 표현력과 추론 비용: OWL 2 프로파일

표현력을 높이면 추론 비용이 커지므로 W3C OWL 2 Profiles 명세는 OWL 2 DL에서 표현력을 줄인 세 프로파일을 둡니다([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)).

- **EL:** 의료 용어 체계 같은 큰 T-Box를 다항 시간에 분류(숨은 포함 관계를 찾아 클래스 계층을 완성하는 일)합니다. 속성 체인을 허용합니다.
- **QL:** 데이터를 관계형 데이터베이스에 둔 채 질의를 SQL로 바꿔 답합니다. 속성 체인, 주어마다 값이 많아야 하나인 함수형 속성, 전이 속성, `owl:sameAs`를 허용하지 않아 예제의 `ins:claimant`와 카디널리티 공리는 QL 밖에 있습니다.
- **RL:** 규칙 엔진으로 구현할 수 있게 추린 부분집합입니다. 속성 체인을 허용하고, 추론 결과를 미리 계산해 저장하는 엔진이 주로 씁니다.

### OWL이 받아들이는 데이터 오류

"청구마다 계약은 정확히 하나"를 OWL로 선언해도 추론기는 `CL09001`과 `CL09002`를 받아들입니다. 데이터에 없는 사실을 '모름'으로 보는 열린 세계 가정에 더해, DL에는 **고유 이름 가정(unique name assumption, UNA)**도 없습니다. 이름이 다른 두 IRI도 같은 개체일 수 있습니다([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **`CL09001`(계약 링크 없음):** 카디널리티 공리는 "어떤 계약이 정확히 하나 있다"고만 말합니다. 이름 없는 계약이 하나 있는 모델이 존재하므로 온톨로지는 일관적이고, DL 추론기는 오히려 `CL09001`에 계약이 있다고 결론 내립니다.
- **`CL09002`(계약 링크 둘):** "많아야 하나"를 지키려면 `P00757`과 `P00557`이 같은 개체여야 합니다. UNA가 없으니 추론기는 `P00757 owl:sameAs P00557`을 도출합니다. 타입이 없던 `P00557`은 치역 공리로 `ins:Policy`가 되고, `P00757`과 같은 개체라서 `ins:AutoPolicy`까지 물려받습니다.

OWL 2 입문서에서도 특정 정보가 구문상 반드시 존재하도록 강제할 방법은 없다고 경고합니다("there is no way to enforce that a certain piece of information ... has to be syntactically present", [W3C, 2012](https://www.w3.org/TR/owl2-primer/)). OWL이 잡는 것은 모순입니다. 검사용 청구 `CL09005`가 계약 대신 고객 `C0034`를 가리키면 치역 공리 때문에 `C0034`가 `ins:Policy`가 되고, `ins:Customer`와 서로소(disjoint)라는 공리와 충돌해 비일관성이 보고됩니다. `owl:differentFrom`으로 `P00757`과 `P00557`이 다르다고 명시하면 그때는 `CL09002`에서도 모순을 감지합니다.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 보험 예제의 T-Box, R-Box, A-Box. 빨간 점선은 데이터에 없지만 온톨로지가 함의하는 사실입니다">
  <img src="/assets/images/insurance-tbox-abox.png" alt="T-Box, R-Box, A-Box를 세 단으로 쌓은 도식. 위 두 단에는 Claim, Policy, Customer, RepairShop, Adjuster 사이의 속성과 속성 체인 claimant, 상위 속성 involves가 있고, 맨 아래 단에는 CL00044, CL09001, CL09002와 계약 P00757, P00557, 고객 C0034가 있다. 빨간 점선은 데이터에 없지만 함의되는 CL00044 claimant C0034와 P00757 owl:sameAs P00557이다." />
</a>

### SHACL: 닫힌 세계의 무결성 검사

**SHACL**(Shapes Constraint Language, W3C 권고안 2017)은 데이터 그래프가 셰이프(shape)라는 조건을 만족하는지 검사하는 표준입니다([W3C SHACL](https://www.w3.org/TR/shacl/)). 데이터 그래프에 있는 트리플만 보고 판정하므로 데이터베이스의 무결성 제약처럼 닫힌 세계에서 동작합니다. 같은 조건을 셰이프로 적어 보겠습니다.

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

같은 데이터에 OWL 2 RL 규칙 엔진(Python `owlrl` 7.6.2)과 `pyshacl` 0.40.2를 적용해 실행했습니다. RL은 "정확히 하나"를 표현하지 못해 "많아야 하나"(`owl:maxQualifiedCardinality`)로 바꿨고, SHACL은 T-Box와 A-Box를 함께 검사했습니다. 그래프 전체를 비일관적으로 만드는 `CL09005`는 OWL 쪽에서 따로 넣어 실행했습니다.

| 청구 | 넣은 데이터 | OWL 2 RL 추론기 | SHACL 검증기 |
|---|---|---|---|
| `CL00044` | 계약 `P00757` 하나 | `CL00044 claimant C0034` 도출, 오류 없음 | 위반 없음 |
| `CL09001` | 계약 링크 없음 | 도출 없음, 오류 없음 | `sh:minCount` 위반 |
| `CL09002` | 계약 `P00757`, `P00557` | `P00757 owl:sameAs P00557` 도출, 오류 없음 | `sh:maxCount` 위반, `sh:class` 위반(`P00557`의 타입 없음) |
| `CL09005` | 계약 대신 고객 `C0034` | 비일관성 1건(`Policy`와 `Customer`가 서로소) | `sh:class` 위반 |

OWL은 빈칸을 추론으로 메우고 SHACL은 빈칸과 중복을 위반으로 보고합니다. 두 도구가 모두 잡은 청구는 `CL09005` 하나뿐이며, OWL은 비일관성으로, SHACL은 `sh:class` 위반으로 감지했습니다.

SHACL 권고안은 완전한 RDFS 추론이 필수는 아니라고 명시합니다("full RDFS inferencing is not required", [W3C SHACL](https://www.w3.org/TR/shacl/)). 그래도 `sh:class`는 데이터 그래프 안의 `rdfs:subClassOf` 트리플을 따라가므로 `ins:AutoPolicy`로만 적힌 `P00757`은 T-Box를 데이터 그래프에 함께 넣어야 `sh:class ins:Policy`를 통과합니다. 어떤 그래프를 검사 대상으로 넘길지도 미리 설계해야 합니다.

### Q3: 셰이프가 판정하는 사유와 남는 사유

Q3 "이 사고는 약관상 보상 대상인가"에서 보통약관 제4조의 네 면책 사유는 근거가 있는 곳이 달라 판정하는 방법도 다릅니다.

| 제4조 사유 | 판정에 필요한 사실 | 사실이 있는 곳 | 판정 방법 |
|---|---|---|---|
| 보험기간 외 | 사고일, 보험 시작일·종료일 | `claim.loss_date`, `policy.start_date`, `policy.end_date` | 테이블 데이터에 대한 SHACL-SPARQL 제약 |
| 무면허 | 사고 당시 운전자의 면허 상태 | 손해사정 메모, 사고 보고서 | 문서에서 뽑아 출처를 붙인 사실에 대한 셰이프 검사 |
| 경주·시험 운전 | 사고 당시 운행 목적 | 손해사정 메모, 사고 보고서 | 약관과 문서를 읽는 판단(LLM이 근거 제시, 손해사정인이 확정) |
| 고의 | 사고를 일으킨 의도 | 손해사정 메모 | 약관과 문서를 읽는 판단(LLM이 근거 제시, 손해사정인이 확정) |

합성 데이터에서는 면책 단서 42건(무면허 9, 경주 21, 고의 12)이 모두 손해사정 메모에 있고 사고 보고서에는 면허에 관한 내용이 없습니다. 보험기간 외 조건은 SPARQL 질의를 제약으로 쓰는 SHACL-SPARQL로 작성합니다. SPARQL 제약은 사고일이나 계약 날짜가 없으면 아무것도 보고하지 않으므로 그런 청구는 별도 경고로 표시합니다. 무면허는 메모나 보고서에서 면허 여부를 사실로 추출해 넣어야 검사할 수 있고, 그 사실에는 출처 문서를 PROV-O(W3C의 출처 기술 어휘, 2013)의 `prov:wasDerivedFrom`으로 붙입니다([W3C, 2013](https://www.w3.org/TR/prov-o/)). 아래 셰이프는 면허 사실이 없으면 경고로 판정을 보류하고, 면허가 없으면 위반으로, 출처가 빠진 사실도 위반으로 보고합니다.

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
        sh:path ins:lossDate ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "사고일이 없어 보험기간을 판정하지 못합니다."@ko
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:startDate ) ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "계약이나 보험 시작일이 없어 보험기간을 판정하지 못합니다."@ko
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:endDate ) ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "계약이나 보험 종료일이 없어 보험기간을 판정하지 못합니다."@ko
    ] .

ins:LicenseShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:licenseFinding ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "운전자 면허 여부의 근거가 없어 판정을 보류합니다."@ko
    ] ;
    sh:property [
        sh:path ( ins:licenseFinding ins:driverLicensed ) ;
        sh:in ( true ) ;
        sh:message "무면허 운전은 보상하지 않는 손해입니다(보통약관 제4조)."@ko
    ] .

ins:LicenseFindingShape a sh:NodeShape ;
    sh:targetObjectsOf ins:licenseFinding ;
    sh:property [
        sh:path prov:wasDerivedFrom ;
        sh:minCount 1 ;
        sh:message "출처 문서가 없는 사실은 판정에 쓰지 않습니다."@ko
    ] ;
    sh:property [
        sh:path ins:driverLicensed ;
        sh:minCount 1 ; sh:maxCount 1 ;
        sh:datatype xsd:boolean
    ] .
```

SPARQL 1.1의 연산자 표는 날짜·시간 형식 중 `xsd:dateTime`의 비교만 정의하므로 `xsd:date`끼리 `<`로 비교하는 기능은 엔진 확장에 속합니다([SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping)). `pyshacl`은 이를 지원하지만 다른 엔진에서는 지원 여부를 확인하거나 `xsd:dateTime`으로 적어야 합니다.

`P00757`(2025-01-13~2026-01-13)에 검사용 청구 두 건을 추가해 실행했습니다.

```turtle
# 접두어 ins:, xsd:, claim:, policy:는 앞 블록들의 선언을 그대로 씁니다.
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix note: <https://example.com/insurance/doc/note/> .

claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-02-01"^^xsd:date .
claim:CL09004 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2025-06-10"^^xsd:date ;
    ins:licenseFinding [ ins:driverLicensed false ;
                         prov:wasDerivedFrom note:CL09004 ] .
```

`CL09003`은 보험기간 위반, `CL09004`는 무면허 위반이었고, 면허 사실이 없는 `CL00044`와 나머지 청구는 경고(보류)였습니다. 계약 링크가 없는 `CL09001`과 사고일이 없는 `CL09002`는 보험기간 쪽에서도 판정을 보류한다는 경고를 받았습니다. 출처 없이 `ins:licenseFinding [ ins:driverLicensed true ]`만 붙인 청구를 하나 더 넣자 `LicenseFindingShape`가 그 사실을 위반으로 보고했습니다. 셰이프만으로 판정하지 못하고 남는 영역은 세 가지입니다.

- **사실의 검증:** 출처가 붙어도 LLM이 추출한 면허 여부는 검증되지 않은 추출입니다. 사람이 출처 문서와 대조했는지도 함께 남겨야 합니다.
- **약관의 해석:** "면허 정지 중 운전이 제4조의 무면허에 해당하는가"는 데이터만으로 답이 나오지 않습니다. `sh:message`는 조항을 가리킬 뿐이므로 답에 제4조 원문과 근거 문서의 문장을 함께 붙여야 합니다.
- **문서를 읽는 판단:** 고의와 경주·시험 운전은 셰이프로 옮길 사실이 테이블에 없습니다. LLM이 메모와 보고서에서 단서를 찾아 조항과 함께 제시할 수 있고, 최종 판정은 손해사정인이 확정합니다.

셰이프는 위반을 보고할 뿐 "`CL09003`은 제4조의 보험기간 외 사유로 면책"이라는 사실을 그래프에 남기지 않습니다. 판정 결과를 다시 질의하려면 규칙이 필요합니다. SWRL(W3C 회원 제출 문서, 2004)은 OWL에 Horn 규칙(조건이 모두 참이면 결론 하나가 참인 형태의 규칙)을 더하지만, 제출 문서 자체에서도 이 확장이 모든 입력에 대해 유한 시간 안에 참·거짓 판정을 보장할 수 없는 결정 불가능(undecidable) 상태라고 밝힙니다([W3C SWRL](https://www.w3.org/submission/SWRL/)). Datalog는 함수 기호 없는 Horn 규칙으로 결론 사실을 더해 가는 논리 규칙 언어입니다. SPARQL 1.2 RL(작업 초안, 2026-12-07)은 RDF 위의 Datalog 형식 규칙을 표준으로 적으려는 시도입니다([W3C, 2026](https://www.w3.org/TR/sparql12-rl/)). 판정은 SHACL-SPARQL로 보고하고, 판정 결과를 사실로 남겨 질의해야 할 때만 규칙을 추가하기를 권합니다.

그래서 Q3의 답은 "셰이프가 판정한 사유, 보류된 사유, 각 사유의 조항 원문과 증거 문장"의 묶음이 됩니다. 보류된 사유는 사실이 없어 검사하지 못한 사유이므로 걸린 면책 사유가 없다고 "보상 대상"으로 단정하면 안 됩니다.

### 물질화와 질의 재작성

`CL00044 claimant C0034` 같은 함의는 누군가 계산해야 하고, 계산 시점에 따라 두 방식이 있습니다.

**물질화(materialization)**는 규칙을 반복 적용해 도출되는 트리플을 모두 미리 계산해 저장합니다. GraphDB는 적재 시 정방향 추론(forward chaining)으로 결과를 함께 계산합니다. 질의가 빨라지는 대신 적재가 느리고, 삭제된 트리플에서 파생된 사실이 다른 근거로도 도출되는지 다시 확인해야 해서 삭제가 어렵습니다([GraphDB 문서](https://graphdb.ontotext.com/documentation/11.2/reasoning.html)). RDFox는 메모리 안에서 Datalog와 OWL 2 RL 규칙을 물질화하고 추가와 삭제에 맞춰 증분 갱신합니다([RDFox 문서](https://docs.oxfordsemantic.tech/reasoning.html)).

**질의 재작성(query rewriting)**은 추론 결과를 저장하지 않습니다. 질의가 들어오면 공리를 질의 안으로 펼쳐 원본 데이터베이스에서 실행합니다. Ontop은 SPARQL 질의를 R2RML 매핑과 RDFS·OWL 2 QL 온톨로지로 SQL로 바꿔 원본 데이터베이스에서 실행합니다([Ontop](https://ontop-vkg.org/guide/)). 대신 표현력이 제한돼 속성 체인이 없는 QL에서는 `ins:claimant`를 매핑의 조인으로 정의해야 합니다.

| 기준 | 물질화(GraphDB, RDFox) | 질의 재작성(Ontop) |
|---|---|---|
| 신선도 | 마지막 적재·갱신 시점의 데이터 | 질의 시점의 원본 데이터 |
| 비용의 위치 | 적재와 삭제 시점, 저장 공간 | 질의 시점, 재작성된 SQL의 크기 |
| 표현력 | 규칙 엔진의 범위(OWL 2 RL, Datalog) | OWL 2 QL |
| 데이터 이동 | 트리플 저장소로 옮김 | 옮기지 않음 |

두 방식 모두 LLM이 개입하지 않아 같은 입력에는 항상 같은 답이 나옵니다. 청구가 매일 쌓이는 보험사라면 물질화는 갱신 주기만큼 답이 늦고, 재작성은 질의할 때마다 계산 비용이 듭니다. 공리를 그대로 펼치는 단순 재작성에서는 한 클래스 아래 하위 클래스가 많을수록 SQL도 커집니다.

### 표준의 상태와 재사용 순서

2026-12-14에 W3C 문서에서 확인한 상태로, 이 장의 예제는 권고안만 씁니다. SKOS(2009), OWL 2와 R2RML(2012), SPARQL 1.1과 PROV-O(2013), SHACL(2017)이 권고안이고, RDF 1.2, SPARQL 1.2, SHACL 1.2는 아직 후보 권고안이나 작업 초안입니다([RDF 1.2 Concepts](https://www.w3.org/TR/rdf12-concepts/), [SHACL 1.2 Core](https://www.w3.org/TR/shacl12-core/)).

**상위 온톨로지(upper ontology)**는 객체, 과정, 성질, 역할처럼 분야와 무관한 범주를 정의합니다. BFO는 ISO/IEC 21838-2:2021로, DOLCE는 ISO/IEC 21838-3:2023으로 표준화됐습니다([ISO/IEC 21838-2:2021](https://www.iso.org/standard/74572.html), [ISO/IEC 21838-3:2023](https://www.iso.org/standard/78927.html)). **도메인 온톨로지**는 한 분야의 개념을 정의하며, 금융에서는 EDM Council의 FIBO가 대표적입니다([FIBO](https://github.com/edmcouncil/fibo)).

재사용은 이 순서를 권합니다. SKOS와 PROV-O 같은 W3C 어휘는 그대로 쓰고, 보험이라면 Sequeda 등이 쓴 OMG 손해보험 데이터 모델처럼 업계 도메인 모델을 먼저 찾은 뒤, 회사 고유의 개념만 직접 정의합니다. 상위 온톨로지는 여러 도메인 온톨로지를 정렬해야 할 때만 들여옵니다. 정렬의 기준점이 되지만 학습 비용이 크고, 고객이나 청구 같은 개념을 철학적 범주에 맞추는 일은 첫 질문에 답하는 데 대개 필요하지 않습니다.

## 4. CQ로 범위를 정하고 테스트로 확인하는 온톨로지 공학

온톨로지에 무엇을 넣을지는 그 온톨로지가 답해야 할 질문, 즉 역량 질문(competency question, CQ)이 결정합니다. CQ는 1995년에 1차 논리로 증명할 정리로 정의됐고 2006년에는 질의로 실행하는 단위 테스트로 제안됐으며 2009년 eXtreme Design이 이를 개발 루프에 넣었습니다. LLM은 초안을 빠르게 작성하지만 계층과 공리를 제대로 맞히지 못합니다. 추론기, SHACL 검사, 사람 검토를 모두 통과해야 LLM 초안이 검증된 지식이 됩니다.

### CQ 방법론의 계보: 정리에서 단위 테스트로

CQ는 1차 논리의 정리에서 출발해 점차 실행 가능한 질의 단위 테스트로 자리를 옮겨 왔습니다.

| 방법론 | 조직, 연도 | CQ의 역할 |
|---|---|---|
| [Grüninger & Fox](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) | Univ. of Toronto, 1995 | 요구사항이자 증명할 정리 |
| [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) | ISTC-CNR 등, 2006 | 질의 언어로 작성한 단위 테스트(제안) |
| [NeOn](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) | UPM, 2009 | 온톨로지 요구사항 명세서(ORSD)의 주된 형식 |
| [eXtreme Design(XD)](https://ceur-ws.org/Vol-516/pap21.pdf) | ISTC-CNR, 2009 | 스토리마다 실행하는 SPARQL 단위 테스트 |
| [LOT](https://lot.linkeddata.es/) | UPM, 2022 | 요구사항 명세에서 권장, 이슈 트래커로 유지보수 |

토론토 대학의 Grüninger와 Fox는 기업 모델링 프로젝트 TOVE에서 요구사항을 온톨로지가 답해야 할 질문으로 적고, 형식 CQ를 공리 $$T_{ontology}$$와 사례 사실 $$T_{ground}$$가 질문 $$Q$$를 함의하는지($$T_{ontology} \cup T_{ground} \models Q$$) 묻는 1차 논리 문제로 정의했습니다([Grüninger & Fox, 1995](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf)). 이들은 온톨로지를 확장해도 기존 CQ에 대한 보장이 유지돼야 한다고 요구했고(오늘날의 회귀 테스트), CQ는 하위 CQ의 답으로 상위 CQ에 답하는 층을 이뤄야 하며 모두 단순 조회라면 잘 설계된 온톨로지가 아니라고 봤습니다. 다만 논문에는 실증 평가가 없고 실무 팀이 1차 논리 증명을 직접 실행하기도 어려웠습니다. Vrandečić와 Gangemi(OTM 2006 워크숍)가 소프트웨어의 단위 테스트를 빌려 CQ를 질의로 확인하자고 제안했고([Vrandečić & Gangemi, 2006](https://link.springer.com/chapter/10.1007/11915072_2)), XD가 이를 픽스처 위의 SPARQL 테스트로 개발 절차에 넣었습니다.

### eXtreme Design: 스토리마다 실행하는 CQ 테스트

eXtreme Design(XD)은 ISTC-CNR 연구진이 2009년에 제안한 애자일 방법입니다([Presutti et al., 2009](https://ceur-ws.org/Vol-516/pap21.pdf)). 논문의 12개 작업을 요약하면 두 사람이 짝(pair)을 이뤄 고객 요구 스토리 하나를 CQ와 맥락 문장(contextual statement)으로 바꾸고, 그 CQ에 맞는 콘텐츠 설계 패턴(Content Ontology Design Pattern)을 골라 구체화한 뒤 테스트하고 수정하는 반복 과정입니다. 모듈을 통합할 때는 기존 테스트를 회귀 테스트로 다시 실행합니다.

원칙은 하나입니다. 현재 스토리의 단위 테스트를 모두 통과해야만 다음 스토리로 넘어갈 수 있습니다. 단위 테스트는 네 단계로 구성됩니다. (1) 스토리에서 뽑은 예시 사실을 데이터로 넣고, (2) CQ를 형식화한 SPARQL 질의를 하나 이상 작성하고, (3) 질의마다 기대 결과를 정한 뒤, (4) 실행해 비교합니다. XD는 T-Box와 A-Box를 구분하지 않고 사실도 온톨로지에 포함합니다.

2016년 개정판은 테스트를 셋으로 나눕니다([Blomqvist et al., 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)). CQ 테스트는 SPARQL로 확인하고, 질의를 작성할 수는 있어도 지나치게 복잡하거나 숨은 가정이 있으면 그것도 모델의 문제로 봅니다. 추론 요구사항 테스트는 테스트 데이터에 추론기를 실행해 예상하지 못한 추론을 찾고, 맥락 문장 테스트는 일부러 넣은 모순 데이터로 비일관성이 나는지 확인합니다. CQ 테스트에 대해서는 오류를 찾아냈을 때 성공한 테스트로 본다고 적었습니다("A test is considered successful if an error is found").

### 보험 예제의 CQ 다섯 개와 SPARQL 테스트 두 개

보험 예제에 맞춰 쓴 CQ입니다. 층은 Grüninger & Fox의 구분을 따랐습니다.

| CQ | 층 | 이어지는 질문 |
|---|---|---|
| CQ1 이 청구는 어느 계약과 담보에 속하고, 계약자는 누구인가? | 하위 | Q2, Q3의 전제 |
| CQ2 사고일이 계약의 보험기간 밖인 청구는? | 중간 | Q3 |
| CQ3 같은 계약자의 청구 가운데 같은 정비업체와 같은 손해사정인을 거친 앞뒤 청구 쌍은? | 중간 | Q2의 변형 |
| CQ4 지급 건마다 청구, 사고 지역, 지급일로 이어지는 경로가 있는가? | 하위 | Q1 |
| CQ5 보통약관 제4조의 면책 사유 중 판정할 사실이 없어 보류되는 사유는? | 상위 | Q3 |

CQ3은 Q2의 변형으로, 기준 청구 대신 같은 계약자를 조건으로 두고 365일 창이 없습니다. Q1의 합계는 시맨틱 레이어의 지표가 계산하고, CQ4는 지급에서 지역까지 가는 경로가 모델에 있는지만 봅니다. CQ5는 Q3의 셰이프를 설계할 때 본 것처럼 사실의 출처에 따라 답이 달라지는 질문입니다.

CQ2와 CQ3을 XD 방식의 테스트로 옮깁니다. 픽스처는 예제 데이터에서 고객 C0034의 계약 둘과 청구 다섯 중 넷을 가져왔습니다. `shop_id`가 비어 있는 `CL00358`은 넣어도 두 질의의 결과가 같아 뺐고, 보험기간 밖 사례가 데이터에 없어 테스트용 청구 `CL09003`을 더했습니다.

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

CQ2의 기대 결과는 `CL09003` 한 행입니다.

```sparql
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

CQ3의 기대 결과는 계약은 다르고 계약자가 같은 `(CL00044, CL00173)` 한 행입니다. `CL00438`과 `CL00311`은 손해사정인(AJ04)만, `CL00311`과 `CL09003`은 정비업체(S08)만 같아서 두 조건을 함께 만족하는 쌍은 이것뿐입니다.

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

Python `rdflib`로 두 질의를 픽스처에 실행해 기대 결과와 같은 행을 얻었습니다. 테스트를 작성하면서 두 가지를 정했습니다. 첫째, 계약자를 속성 체인으로 도출한 `ins:claimant` 대신 경로 `ins:claimOf/ins:heldBy`를 썼습니다. `ins:claimant`를 쓰면 테스트가 추론기나 물질화된 그래프를 전제로 하게 되므로 테스트 환경에서 추론을 켤지부터 정해야 합니다. 둘째, CQ3 테스트에는 Q2의 365일 창을 넣지 않았습니다. CQ2 질의의 날짜 비교 `<`도 이미 보험기간 셰이프에서 본 엔진 확장이고, 날짜끼리의 뺄셈은 SPARQL 1.1에 아예 없습니다([W3C SPARQL 1.1, 17.3](https://www.w3.org/TR/sparql11-query/#OperatorMapping)). 청구 쌍마다 날짜 차이를 계산하면 테스트가 특정 엔진의 확장 기능에 기대게 됩니다. XD는 질의가 이렇게 복잡해지는 것도 모델을 다시 검토하라는 신호로 봅니다. Q2 자체는 기준 청구 하나의 창 양 끝을 질의 밖에서 계산해 상수로 넣으면 날짜 비교만 남으므로 매핑으로 구축한 그래프 위의 SPARQL(뒤에서 볼 A-1)이나 테이블 위의 SQL로 실행합니다.

### 품질 점검: 설계 패턴, OntoClean, OOPS!

CQ 테스트를 통과해도 모델이 잘못 설계됐을 수 있어 품질 점검 도구 세 가지를 함께 씁니다.

**온톨로지 설계 패턴(ontology design pattern, ODP)**은 자주 나오는 모델링 문제의 검증된 해법입니다. ISTC-CNR의 Gangemi가 2005년에 콘텐츠 패턴을 정식화했습니다. 각 패턴은 OWL로 기술할 수 있고 해결하려는 일반 사용 사례(generic use case)가 함께 정의됩니다([Gangemi, 2005](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf)). XD는 이 사용 사례를 CQ로 적습니다. 보험 예제에서 청구 한 건에 정비업체, 손해사정인, 견인 기사가 각자 다른 역할로 관여하는 구조는 참여(participation)나 상황(situation) 패턴으로 볼 수 있습니다.

**OntoClean**은 ISTC-CNR과 IBM의 Guarino와 Welty가 만든, 클래스 계층의 is-a 관계가 타당한지 검증하는 방법입니다([Guarino & Welty, 2004](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf)). 중심이 되는 메타속성은 **강성(rigidity)**입니다. 강성 속성은 모든 인스턴스에 본질적이어서 인스턴스가 그 속성을 잃을 수 없습니다(예: 사람). 반강성(anti-rigid) 속성은 어떤 인스턴스에도 필수가 아닙니다(예: 학생). 이 제약에 따르면 반강성 속성은 강성 속성을 포괄할 수 없습니다("anti-rigid properties cannot subsume rigid properties"). 보험 예제에서 고객은 반강성입니다. 계약을 해지한 사람은 더는 고객이 아니어도 여전히 사람입니다. 그래서 `ins:Person rdfs:subClassOf ins:Customer`는 이 제약을 어기고, 고객은 사람이나 법인이 맡는 역할로 모델링해야 합니다. 추론기는 이런 오류를 찾지 못합니다. 논리적으로는 모순이 없기 때문입니다.

**OOPS!**(OntOlogy Pitfall Scanner!)는 UPM이 만든 함정 검사기로, 함정 목록(P01~P41)의 항목마다 중요도(치명, 중요, 경미)를 매기고 웹 서비스로 온톨로지를 검사합니다([Poveda-Villalón et al.](https://www.semantic-web-journal.net/system/files/swj989.pdf); [OOPS! 목록](https://oops.linkeddata.es/catalogue.jsp)). 열린 세계 의미론에서 데이터베이스식 직관으로 접근하면 빠지기 쉬운 함정이 여럿 들어 있습니다.

- **P19 여러 정의역·치역:** 한 속성에 `rdfs:domain`을 둘 적으면 둘의 교집합으로 해석됩니다. 보험 예제의 `ins:handledBy`에 정의역으로 `ins:Claim`과 `ins:Payment`를 함께 적으면 손해사정인이 처리한 대상은 모두 청구이면서 동시에 지급인 개체로 추론됩니다.
- **P14 `owl:allValuesFrom` 오용:** 전칭 제약은 "상대가 있다면 모두 C"라는 조건이라 상대가 하나도 없어도 만족됩니다. 존재 제약을 써야 할 곳에 쓰면 아무것도 강제하지 못합니다.

### LLM 보조: 초안까지만

최근 연구들의 결론은 같습니다. LLM은 어휘는 잘 찾지만 계층, 공리, 정의역·치역 같은 구조는 잘 맞히지 못합니다.

**CQ4OE**(UPM Ontology Engineering Group, arXiv 2026-09)는 CQ마다 그 CQ에 필요한 공리를 표시한 벤치마크입니다([CQ4OE, 2026](https://arxiv.org/abs/2609.26029)). 공리를 CQ에 연결하는 규칙은 "그 공리를 지우면 CQ에 답할 수 없게 되는가"입니다. 공개 온톨로지 6개에서 CQ 118개를 골랐고, LLM 9종(DeepSeek, Qwen, Gemma 계열)을 OpenRouter로 온도 0에서 실행했습니다.

- 전체 온톨로지 생성에서 클래스 F1은 평균 59.7%, 속성 F1은 31.8%였습니다.
- 계층 폐포(closure) F1은 평균 16.7%로, 예측한 계층이 얕았습니다. Water 도메인에서는 `Sensor ⊑ Asset` 같은 평평한 관계는 맞히고 `WaterMeter ⊑ Meter ⊑ Sensor ⊑ Device` 같은 사슬은 놓쳤습니다.
- CQ 단위로 보면 필요한 공리를 하나라도 맞힌 CQ가 평균 63.0%, 공리를 모두 맞힌 CQ는 2.1%였습니다.
- 성능은 모델보다 도메인에 따라 더 크게 갈렸습니다.

같은 논문은 다중 에이전트 수리도 시험했습니다. UPM의 MASEO 파이프라인을 써서 생성한 온톨로지를 RDFLib, HermiT, OOPS!로 검사하며 최대 세 번 고칩니다. MASEO 저장소는 이 원래 파이프라인이 구문, 논리적 일관성, 모델링 함정을 차례로 고친다고 설명합니다([MASEO README](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md)). 그 결과 CQ 단위 평균 공리 포괄률이 18.3%(제로샷)에서 24.2%로 올랐습니다. 논문은 이 수리가 새로운 계층 사슬을 추가하지 못한 채 이뤄졌다고 밝힙니다("without adding new chains"). 검사 도구는 찾아낸 함정과 모순만 고칠 뿐 빠진 계층을 채우지 못합니다. 세 생성 전략(제로샷, CQ를 차례로 넣는 반복, 다중 에이전트)의 구조 F1 차이는 3%포인트 안이었습니다.

**Lippolis et al.**(Univ. of Bologna, ISTC-CNR, Linköping Univ., ESWC 2025)는 CQ를 한 번에 하나씩 모델링하는 프롬프트 두 가지를 비교했습니다([Lippolis et al., 2025](https://arxiv.org/abs/2503.05388)). Memoryless CQbyCQ는 앞서 만든 온톨로지를 문맥에 넣지 않고 CQ마다 따로 생성한 뒤 병합하고, Ontogenia는 XD의 단계를 메타인지 프롬프트로 옮기고 ODP를 함께 줍니다. 평가에는 온톨로지 10개와 CQ 100개를 썼습니다.

- GPT-4로 CQ 하나씩 모델링했을 때 올바르게 모델링된 CQ의 비율은 Memoryless CQbyCQ 0.91, Ontogenia 0.84였습니다. 복잡한 CQ에서는 0과 0.66으로 떨어졌습니다. Memoryless CQbyCQ가 앞서 만든 온톨로지를 문맥에 넣던 이전 연구의 CQbyCQ보다 나았으므로 저자들은 문맥에 넣으면 성능이 떨어질 수 있다고 추정했습니다.
- OOPS!로 검사한 치명 함정은 P19(여러 정의역·치역)가 가장 많았고, 전문가 검토에서도 생성된 파일 전부에서 정의역과 치역 오류가 발견됐습니다("all the generated files showed incorrect domains and ranges").

CQ 작성과 판정 역시 LLM에 맡겨 본 연구가 있습니다. Taibah Univ.와 Univ. of Liverpool 연구진(ESWC 2026)은 사용자 스토리 하나에서 나온 CQ 204개를 전문가 세 명에게 평가받았습니다. 채택률은 숙련 엔지니어 두 명이 98%와 91%, GPT-4.1이 85%, Gemini 2.5 Pro가 67%였고, LLM이 작성한 CQ는 약 두 배 길어 한 질문에 여러 요구가 섞였습니다([Alharbi et al., 2026](https://arxiv.org/abs/2507.02989)). "이 온톨로지가 이 CQ를 모델링했는가"를 LLM에 판정하게 한 OE-Assist(Linköping Univ., Univ. of Bologna 등, 2025)에서는 o1-preview의 macro-F1(예와 아니요 두 판정의 F1을 따로 구해 평균한 값)이 0.66으로 가장 높았습니다. 그러나 그 판정을 사람에게 제안으로 보여 주자 틀린 제안에서 정확도가 크게 떨어져 전체 효과는 통계적으로 유의하지 않았습니다([OE-Assist, 2025](https://arxiv.org/abs/2507.14552)).

### 운영: 버전, 소유자, 변경 검토

온톨로지는 만드는 기간보다 운영하는 기간이 훨씬 깁니다. 운영 관행은 세 가지입니다.

- **버전:** XD는 모듈마다 URI를 두고 모든 단위 테스트를 통과한 뒤에만 새 버전을 냅니다. FIBO는 분기마다 릴리스 태그를 붙여 배포합니다(master_2026Q3).
- **변경 검토:** 온톨로지를 Git에 두고 변경마다 아래의 릴리스 관문을 CI에서 회귀 테스트로 다시 실행합니다.
- **소유자:** 클래스와 셰이프마다 책임지는 업무 부서를 둡니다(이 글의 권고). 청구 클래스는 보상 부서, 계약 클래스는 상품 부서가 승인하는 식입니다. 정의가 바뀔 때 누구의 합의가 필요한지 정해 두지 않으면 LLM 제안을 받아들일지 판단할 사람도 정해지지 않습니다.

Cyc는 범위를 정하지 않고 상식 전체를 손으로 공리화하려 한 프로젝트로, 2002년까지 600인년과 6,000만 달러를 들였습니다([Wikipedia](https://en.wikipedia.org/wiki/Cyc)). Kansas State Univ.의 Hitzler는 시맨틱 웹 20년을 돌아보며 2000년대 중반의 온톨로지가 즉흥적인 모델링 탓에 유지보수와 재사용이 어려웠다고 정리했습니다("difficult to maintain and re-use", [Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). CQ 방법론이 답할 질문부터 정하고 그만큼만 모델링하라고 강조하는 이유가 여기 있습니다.

### 릴리스 관문: LLM 초안에서 태그까지

위 근거로 정리한 절차입니다.

1. **질문 수집:** 업무 담당자에게서 실제 질문을 모아 CQ로 다듬습니다. LLM이 후보를 낼 수 있지만 채택률과 길이를 보면 사람이 고르고 줄여야 합니다. 층이 섞이게 구성하고 조회만 있는 CQ 목록은 다시 작성합니다.
2. **LLM 초안:** CQ 하나씩 앞서 만든 온톨로지를 문맥에 넣지 않고 생성한 뒤 병합합니다. 이 단계의 산출물은 검증되지 않은 추출입니다.
3. **기계 관문:** 다섯 가지 검사를 이 순서로 실행합니다. RDFLib 같은 파서의 RDF 구문 검사, HermiT 같은 추론기의 일관성과 인스턴스를 단 하나도 가질 수 없는 만족 불가능 클래스(unsatisfiable class) 검사, OOPS!의 치명·중요 함정 0건, CQ마다 하나씩 둔 SPARQL 테스트 통과, 표본 데이터에 대한 SHACL 검사입니다. 앞의 셋은 MASEO가 고치는 순서(구문, 일관성, 함정)와 같습니다. 하나라도 실패하면 오류 보고와 함께 초안으로 돌아가고, 고친 초안은 첫 관문부터 다시 검증합니다.
4. **사람 관문:** 기계 관문이 찾지 못하는 곳을 봅니다. 클래스 계층의 사슬, 정의역과 치역, OntoClean의 강성 제약, 그리고 CQ마다 필요한 공리가 모두 들어갔는지입니다. CQ4OE에서 LLM이 가장 약했고 수리 루프로도 채워지지 않은 부분입니다. 여기서 걸린 초안도 고친 뒤 첫 관문부터 다시 검증합니다.
5. **릴리스 태그:** 모든 관문을 통과한 버전에 `2026Q3` 같은 태그를 붙이고, 변경마다 같은 관문을 회귀 테스트로 실행합니다.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 온톨로지 릴리스 관문. LLM 초안은 기계 관문 다섯 개와 사람 검토를 모두 통과해야 릴리스 태그를 받고, 실패하면 초안으로 돌아갑니다">
  <img src="/assets/images/ontology-release-gates.png" alt="온톨로지 릴리스 관문 흐름도. 사람이 다듬은 CQ와 LLM 초안이 RDF 구문, 추론기 일관성, OOPS! 함정, CQ별 SPARQL 테스트, 표본 데이터 SHACL 검사의 기계 관문 다섯 개와 사람 검토를 차례로 지나 2026Q3 같은 릴리스 태그를 받습니다. 어느 단계에서든 실패하면 빨간 점선을 따라 초안으로 돌아가 첫 관문부터 다시 돕니다." />
</a>

이 절차를 거친 온톨로지만 검증된 지식으로 취급합니다. LLM 덕분에 2단계는 빨라지지만 3·4단계는 그대로 거쳐야 합니다.

## 5. 매핑으로 구축하는 지식 그래프와 문서에서 추출하는 지식 그래프

지식 그래프를 구축하는 방법은 크게 두 가지입니다. 매핑으로 구축하는 지식 그래프는 사람이 검토한 규칙으로 테이블 행을 옮기므로 검증된 지식이고, 같은 데이터로 다시 구축하면 같은 그래프가 나옵니다. 다만 메모에만 적힌 관계는 담지 못합니다. 문서에서 추출하는 지식 그래프는 그 관계까지 포착합니다. 대신 무엇을 넣을지 LLM이 결정하므로 구축 시점 경계가 그래프 안에 생기고, 엔티티가 누락되거나 쪼개지거나 여러 이름으로 남습니다.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 데이터에서 매핑 그래프와 추출 그래프가 만들어지는 두 경로. 메모의 연결은 코드가 있으면 규칙으로, 이름만 있으면 LLM으로 잇고, 어느 쪽이든 출처와 함께 연결 테이블에 쓴 뒤 graph/extracted로 매핑합니다. 물질화할 때는 구체화자와 PROV-O 출처를 붙여 단언합니다">
  <img src="/assets/images/kg-two-routes.png" alt="같은 보험 데이터에서 그래프를 만드는 두 경로 도식. 왼쪽은 claim, repair_shop, adjuster 테이블이 사람이 검토한 R2RML 매핑만 거쳐 graph/mapped가 되고, shop_id가 NULL인 청구에는 repairedAt 엣지가 없습니다. 오른쪽은 이름 옆에 코드(S07)가 적힌 손해사정 메모를 파싱한 뒤 규칙 또는 LLM 추출로 정비업체를 잇습니다. 이름을 repair_shop.shop_name과 대조해 shop:S07로 잇는 엔티티 연결과, 이름 옆 코드를 읽어 shop:S07로 잇는 규칙이 나란히 있고, 빨간 점선은 LLM이 그래프에 넣을 것을 정한 구축 시점 경계입니다. 두 길 모두 연결 테이블을 거쳐 graph/extracted로 매핑되고, 물질화할 때는 사실마다 단언된 트리플에 구체화자와 PROV-O 출처(메모, 실행)가 붙습니다. 사람 검토 큐에서 확인한 연결은 claim.shop_id를 채워 다음 매핑부터 graph/mapped에 들어갑니다." />
</a>

### RDF와 속성 그래프: 표현력보다 도구와 표준

두 방법 모두 그래프 데이터 모델을 먼저 골라야 합니다. **RDF**는 모든 자원을 IRI로 부르고, 사실 하나를 주어·술어·목적어의 트리플로 씁니다. 트리플 묶음에 이름을 붙이면 네임드 그래프(named graph)가 됩니다. SPARQL, OWL, SHACL이 이 모델 위에 있습니다. **속성 그래프**(labeled property graph, LPG)는 노드와 엣지에 라벨을 달고 양쪽 모두에 키-값 속성을 둡니다. 엣지에 속성을 바로 붙일 수 있어서 Neo4j, Amazon Neptune의 속성 그래프, Spanner Graph, Microsoft Fabric의 그래프가 이 모델을 씁니다.

표현력의 차이는 생각보다 작습니다. Hogan et al.의 지식 그래프 서베이(ACM Computing Surveys, 2021)는 속성 그래프와 방향성 엣지 라벨 그래프 사이에 정보 손실 없이 상호 변환이 가능하다고 정리합니다("property graphs can be translated to/from directed edge-labelled graphs without loss of information", [Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). 그래서 선택은 주변 도구와 표준에 달려 있습니다. 여러 조직의 어휘를 IRI로 합치고 OWL 추론과 SHACL 검증을 쓰며 문장 단위로 출처를 남겨야 하면 RDF가 맞습니다. 순회가 많은 애플리케이션 로직이고 개발자에게 익숙한 질의 언어가 중요하면 속성 그래프가 편합니다.

질의 언어 표준은 속성 그래프 전용인 **GQL**([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html))과, 기존 테이블 위에 속성 그래프 뷰를 정의하고 SQL 안의 `GRAPH_TABLE`로 패턴을 찾는 **SQL/PGQ**([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html))로 나뉘었습니다. 제품은 두 표준을 섞어 씁니다. 2026년 12월 기준으로 Spanner Graph는 GQL 호환 질의와 함께 SQL의 `FROM` 절에서 쓰는 `GRAPH_TABLE` 연산자도 지원합니다([Spanner Graph 개요](https://cloud.google.com/spanner/docs/graph/overview), [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries)). 제품마다 지원 범위가 달라 질의를 그대로 옮기기는 어렵습니다.

두 모델을 오갈 때 신경 써야 하는 부분은 엣지 속성입니다. "청구 CL00044가 대성모터스 7호점에 입고됐고 입고일은 1월 12일"이라는 사실은 속성 그래프에서 엣지 하나와 그 엣지의 속성 하나로 표현합니다([Neo4j Cypher Manual, CREATE](https://neo4j.com/docs/cypher-manual/current/clauses/create/)).

```cypher
MATCH (c:Claim {claim_id: 'CL00044'}), (s:RepairShop {shop_id: 'S07'})
CREATE (c)-[:REPAIRED_AT {since: date('2026-01-12')}]->(s)
```

RDF 1.1에도 트리플을 가리키는 구체화(reification) 어휘는 있지만 트리플을 그대로 항으로 쓸 수는 없어서, 트리플 하나를 `rdf:subject`, `rdf:predicate`, `rdf:object` 등 트리플 네 개로 풀어 써야 했습니다. RDF 1.2는 트리플을 다른 트리플의 항으로 쓰는 트리플 항(triple term)을 들였고, Turtle 1.2의 주석 문법 `{| … |}`는 트리플을 단언하면서 그 트리플을 가리키는 구체화자(reifier)에 속성을 붙입니다([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)).

```turtle
VERSION "1.2"
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>
PREFIX shop:  <https://example.com/insurance/repair_shop/>

claim:CL00044 ins:repairedAt shop:S07 {| ins:since "2026-01-12"^^xsd:date |} .
```

Amazon Neptune에서 두 모델을 어떻게 두는지를 포함한 AWS 구현은 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서 다룹니다.

### R2RML 매핑: 테이블 행에서 검증된 지식으로

매핑으로 구축하는 그래프는 사람이 규칙만 작성하면 사실은 테이블 행에서 기계적으로 생성됩니다. 검토된 규칙과 원본 데이터만큼 신뢰할 수 있으므로 검증된 지식이며, 구축 시점 경계는 그래프 바깥에 있습니다.

**R2RML**은 관계형 데이터베이스를 RDF로 옮기는 W3C 권고안입니다(2012년 9월 27일, [W3C](https://www.w3.org/TR/r2rml/)). 규칙의 단위인 트리플 맵(triples map)은 논리 테이블(테이블, 뷰, SQL 질의) 하나를 받아, 주어 맵으로 행마다 IRI를 만들고 술어-목적어 맵으로 열을 속성으로 바꿉니다. 외래 키는 부모 트리플 맵을 가리키는 `rr:parentTriplesMap`과 `rr:joinCondition`으로, 네임드 그래프는 그래프 맵으로 정합니다. CSV, JSON, XML까지 다루는 상위 집합 **RML**은 W3C 커뮤니티 그룹의 초안입니다([RML-Core](https://kg-construct.github.io/rml-core/spec/docs/)).

보험 예제의 `claim` 테이블을 `ins:Claim`으로 옮기고 정비업체와 손해사정인을 잇는 매핑입니다.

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

DDL에 없는 업무 규칙도 매핑에 적힙니다. 앞에서 본 Sequeda et al. 벤치마크처럼 역할 코드 `'AG'`를 거르는 `rr:sqlQuery`를 매핑에 한 번 적어 두면 그 뒤의 모든 질의가 같은 규칙을 따릅니다([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). 반면 R2RML과 같은 날 권고안이 된 W3C Direct Mapping은 테이블 이름과 기본·외래 키만으로 그래프를 자동 생성하므로([W3C Direct Mapping, 2012](https://www.w3.org/TR/rdb-direct-mapping/)) 이런 값 기반 업무 규칙은 담지 못합니다.

#### 가상 A-Box와 물질화한 A-Box

매핑을 실행하는 방법도 두 가지입니다. R2RML 명세는 처리기가 결과를 파일로 물질화해도 되고 원본 데이터베이스를 질의하는 가상 접근을 제공해도 된다고 열어 둡니다([W3C](https://www.w3.org/TR/r2rml/)).

- **가상 A-Box**: 데이터는 원본에 그대로 두고 SPARQL 질의를 매핑과 온톨로지로 SQL로 바꿔 원본 데이터베이스에서 실행합니다. 볼차노 자유대학과 Ontopic의 Ontop이 대표적인 가상 지식 그래프(virtual knowledge graph, VKG) 엔진입니다. 항상 최신 데이터를 읽고 원본의 접근 권한이 그대로 적용되지만 추론은 RDFS와 OWL 2 QL 범위로 제한됩니다([Ontop](https://ontop-vkg.org/guide/)). 이렇게 온톨로지와 매핑을 거쳐 원본 데이터베이스를 질의하는 방식을 OBDA(ontology-based data access, 온톨로지 기반 데이터 접근)라 부릅니다.
- **물질화한 A-Box**: 매핑 결과 트리플을 트리플 저장소에 적재합니다. 원본과 분리돼 그래프 질의가 빠르고 규칙 추론을 자유롭게 쓸 수 있지만, 적재 주기만큼 낡고 원본 데이터베이스의 접근 권한을 저장소에 다시 구성해야 합니다.

#### 매핑 경로의 Q2: 테이블에 있는 관계만

매핑 그래프 위에서 Q2는 SPARQL 한 번으로 풀립니다. 기준 청구 CL00044와 정비업체와 손해사정인이 모두 같고, 접수일이 기준 청구의 접수일(2026년 1월 14일)로부터 365일 안(앞뒤 모두)인 다른 청구를 찾습니다. 날짜 창의 양 끝은 질의 밖에서 계산해 상수로 넣었습니다.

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

날짜 비교는 보험기간 셰이프에서 본 엔진 확장이므로 지원하지 않는 엔진에서는 매핑에서 접수일을 `xsd:dateTime`으로 내보냅니다. 예제 데이터를 이 매핑으로 옮기고 청구 매핑이 트리플을 넣는 `graph/mapped`를 `FROM`으로 지정해 질의를 실행하면 CL00061, CL00086 등 47건이 나옵니다(morph-kgc와 `pyoxigraph`로 확인). 매핑은 테이블의 모든 행에 결정적으로 적용되므로 테이블에 기록된 관계라면 조건을 만족하는 청구를 하나도 빠뜨리지 않고 다시 실행해도 같은 답이 나옵니다. 이 완전성은 검증과는 별개의 성질입니다. 질의를 작성하는 단계에는 여전히 LLM이 끼어들 수 있지만 그래프를 구축하는 단계에는 확률적 경계가 없습니다.

다만 R2RML에서는 열 값이 NULL이면 RDF 항을 만들지 않으므로([W3C](https://www.w3.org/TR/r2rml/)) `shop_id`가 비어 있는 청구에는 `ins:repairedAt` 트리플이 아예 없습니다. 예제 데이터에서는 청구 1,200건 중 184건(15%)이 이런 경우로, 정비업체가 "견인 기사가 차량을 대성모터스 7호점(S07)으로 안내했다고 피보험자가 진술함" 같은 손해사정 메모에만 적혀 있습니다(합성 데이터의 생성 규칙). Q2의 조건에 맞는 청구 가운데 CL00023을 비롯한 9건이 이렇게 위 질의에서 조용히 빠집니다. 메모에 있는 관계까지 보려면 문서에서 추출하는 그래프가 필요합니다.

### LLM 추출 그래프의 세 결함

문서에서 추출하는 그래프는 구축 시점 경계가 그래프 안에 있습니다. 어떤 엔티티와 관계가 그래프에 들어갈지를 추출 모델이 정하기 때문입니다. 2024년 이후 논문들이 측정한 결함은 세 가지입니다. 같은 엔티티와 관계가 여러 이름으로 남고, 그래프가 작은 조각으로 끊기며, 정답에 필요한 엔티티가 처음부터 누락됩니다.

#### LLM 추출: 라벨 없는 시작과 불어나는 스키마

엔티티 탐지, 유형 분류, 관계 분류를 각각 학습한 모델로 잇는 고전 파이프라인은 정해 둔 스키마 안에서 정확하지만, 라벨 데이터가 있어야 하고 스키마를 바꾸면 다시 학습해야 합니다. LLM 추출은 프롬프트만으로 라벨 없이 시작합니다. 대신 관계 이름이 문장마다 달라져 스키마가 통일되지 않고, 큰 스키마를 프롬프트에 넣으면 LLM의 컨텍스트 창 길이를 쉽게 초과하는 문제가 생긴다고 EDC 저자들은 지적합니다("easily exceed the LLMs' context window length", [Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)).

스키마가 불어나는 정도는 숫자로 나와 있습니다. KGGen 논문이 소설 한 권(100만 자)에 Microsoft GraphRAG의 추출을 실행하자 관계 981개에 관계 유형이 966개 나왔습니다. 표본 100개 중 형식이 맞는 트리플은 GraphRAG 0개, OpenIE(open information extraction, 스키마 없이 문장에서 트리플을 뽑는 개방형 정보 추출) 55개, KGGen 98개였습니다([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). GraphRAG의 기본 추출이 재사용할 술어 대신 관계 설명문을 남기기 때문으로 보입니다.

#### KGGen: 추출보다 비싼 해소

KGGen(Stanford, University of Toronto, FAR AI, NeurIPS 2025)은 추출보다 엔티티 해소에 더 많은 단계를 쓴 방법입니다([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). 엔티티 목록을 먼저 뽑고 그 목록을 주어 관계를 뽑은 뒤 여러 문서의 결과를 합쳐 임베딩으로 군집을 만들고, 군집 안에서 LLM이 시제·단복수·약어만 다른 중복을 골라 대표 이름 하나로 합칩니다. 소설 한 권(100만 자)에서 이 해소 단계가 엔티티를 22.4% 줄였고, 해소에 든 토큰(315만)이 추출에 든 토큰(222만)보다 많았습니다. 저자들은 과도한 병합과 덜 된 병합이 모두 남는다고 밝혔습니다.

저자들이 만든 MINE-1 벤치마크는 LLM이 생성한 기사 100편마다 사람이 확인한 사실 15개를 두고 추출한 그래프에서 그 사실을 되찾을 수 있는지 LLM 판정자로 평가합니다. KGGen의 점수는 추출 모델에 따라 Claude 3.5 Sonnet 73%에서 Gemini 2.0 Flash 44%까지 29%포인트 벌어졌습니다. 추출 모델을 GPT-4o로 고정하고 방법만 바꾸면 KGGen 66%, GraphRAG 48%, OpenIE 30%로 36%포인트 차이가 납니다(아래에서 정의하는 연결 지표 $$F_{GC}$$를 제안한 Chen et al. v2의 표, [Chen et al., 2026](https://arxiv.org/abs/2510.11297)). 기사와 판정자가 모두 LLM이라 LLM 추출기에 유리할 수도 있습니다.

#### EDC: 관계 정의로 맞추는 스키마

EDC(Extract-Define-Canonicalize, NUS, EMNLP 2024)는 관계 이름을 맞추는 데 집중합니다([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)). OpenIE로 자유 트리플을 뽑고 LLM이 관계마다 자연어 정의를 작성한 뒤, 그 정의를 임베딩해 기존 스키마의 후보와 대조하고 LLM이 같은 관계인지 확인합니다. 정의가 보조 문맥으로 작용해 비슷한 단어끼리 묶다가 "is brother of"와 "is main villain of"를 한 군집에 넣던 CESI 같은 이전 방법의 과잉 병합을 피합니다. WebNLG에서 관계 유형 529개를 200개로 줄였고(CESI 280개) 사람이 판정한 정밀도는 0.956(CESI 0.724)이었습니다. 다만 맞추는 대상은 관계뿐이고 엔티티 중복 제거는 다루지 않습니다.

#### F_GC로 측정하는 그래프의 연결성

Chen et al.의 "Are Large Language Models Effective Knowledge Graph Constructors?"(A*STAR 등)는 추출의 의미 품질과 그래프의 구조를 따로 측정합니다([Chen et al., 2026](https://arxiv.org/abs/2510.11297)). 구조 지표는 가장 큰 약연결 성분(엣지 방향을 무시하고 이어진 노드 묶음)이 전체 노드에서 차지하는 비율입니다.

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

여기서 $$C_{\max}$$는 가장 큰 약연결 성분, $$V$$는 그래프의 모든 노드 집합입니다. 값은 0과 1 사이이고, 고립된 노드는 각자 하나의 성분이 됩니다. 노드 1,000개짜리 청구 그래프에서 가장 큰 덩어리가 150개라면 $$F_{GC} = 0.15$$이고, 나머지 850개 노드에서 출발한 멀티홉 탐색은 그 덩어리에 닿지 못합니다. 높을수록 대체로 좋지만 "it" 같은 허브 노드 하나가 값을 끌어올릴 수 있어 단독 품질 지표로 쓰지는 않습니다.

아래는 v2(2026년 8월)에서 아동 정신 건강 논문 17편을 2026년 모델 7개로 추출한 결과의 일부입니다(모델과 데이터가 다른 v1과는 섞지 않습니다).

| 추출 모델 (v2) | 초기 추출 | 분할 후 | 분할과 추상화 후 |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

분할은 "부모, 아동, 가족 변수" 같은 복합 노드를 셋으로 쪼개고, 추상화는 "영아의 미디어 노출" 같은 상위 개념을 붙여 조각을 잇습니다. 의미 점수가 가장 높은 GPT-5.4(초기 추출 정확도 4.83/5)의 그래프가 가장 잘게 끊겨 있습니다. 트리플 하나하나가 문서에 충실해도 그래프 전체가 이어진다는 보장은 없습니다.

#### 추출 범위: 그래프에 없는 정답 엔티티

추출이 빠뜨리는 양도 측정돼 있습니다. Han et al.(Michigan State University 등, KDD 2026, v4)은 LlamaIndex의 KG 추출로 만든 그래프(트리플만 검색하는 변형)에 정답 엔티티가 HotPotQA에서 약 65.8%, NQ에서 65.5%만 들어 있다고 보고했습니다([Han et al., 2026](https://arxiv.org/abs/2502.11371)). 정답 엔티티의 약 3분의 1이 그래프에 없었습니다(추출기 하나에서 측정한 값). 그런 엔티티가 필요한 질문은 그래프만 보는 검색으로는 답하기 어렵습니다.

### 엔티티 해소: 정확 일치에서 사람 검토까지

엔티티 해소(entity resolution)는 같은 대상을 가리키는 여러 표기를 노드 하나로 합치는 일입니다. 메모에 "대성모터스 7호점", "대성 모터스 7호점", "대성모터스(7호점)"가 섞여 있는데 셋을 합치지 못하면 Q2에서 같은 정비업체를 거친 청구가 세 덩어리로 나뉩니다. 이 문제는 통계의 레코드 연결(record linkage)에서 오래 다뤄졌습니다. Fellegi와 Sunter(JASA, 1969)는 레코드 쌍을 일치, 불일치, 사람이 판정할 보류의 셋으로 나누는 확률 모형을 세웠고, 실무에서는 정렬 키가 같은 쌍만 비교하는 블로킹(blocking)으로 비교 횟수를 줄입니다([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167)). 아래 세 방식은 비용과 정확도 순입니다.

- **정확 일치.** Microsoft GraphRAG 논문은 엔티티 매칭에 문자열 정확 일치를 사용했다고 밝혔고("our analysis uses exact string matching for entity matching", [Edge et al., 2024](https://arxiv.org/abs/2404.16130)), LightRAG도 같은 엔티티와 관계를 합치는 중복 제거 함수를 둡니다([Guo et al., 2024](https://arxiv.org/abs/2410.05779)). 싸고 결정적이지만 표기가 조금만 달라도 다른 노드가 됩니다.
- **임베딩과 LLM 군집.** KGGen처럼 임베딩으로 후보를 좁힌 뒤 LLM이 중복과 대표 이름을 고릅니다. 별칭은 잡지만 해소 자체가 LLM 판단이라 또 하나의 구축 시점 경계가 되고 토큰을 추출보다 많이 씁니다. Zep의 Graphiti도 엔티티 이름의 임베딩과 전문 검색으로 후보를 찾고 LLM이 결정합니다([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)).
- **사람 검토 큐.** 자동 판정끼리 엇갈리는 항목만 사람에게 보냅니다. 아래 Tsaneva et al.의 결과가 이 방식을 뒷받침합니다.

보험 예제처럼 정비업체 마스터 테이블(`repair_shop`)이 있으면 메모 속 표기끼리 합칠 필요 없이 이미 있는 IRI에 연결하면 됩니다.

### 사실 단위의 출처: 네임드 그래프와 트리플 항

검증된 지식과 검증되지 않은 추출을 한 저장소에 두려면 사실마다 어디서 왔는지 남겨야 합니다. 쓸 수 있는 단위는 세 가지입니다.

- **네임드 그래프.** 원본이나 추출 실행마다 그래프를 나눕니다. 매핑에서 나온 트리플은 `graph/mapped`, 메모 추출은 `graph/extracted`에 두면 질의할 때 어느 그래프를 볼지 고를 수 있습니다.
- **RDF 1.2 트리플 항과 구체화자.** 엣지 속성에서 본 구체화자에 속성 대신 출처를 붙입니다([W3C RDF 1.2 Concepts](https://www.w3.org/TR/rdf12-concepts/)). RDF 1.2는 2026년 12월 현재 아직 권고안이 아닙니다.
- **PROV-O.** W3C의 출처 온톨로지(2013년 권고안)로, `prov:wasDerivedFrom`(어떤 개체에서 나왔는지), `prov:wasGeneratedBy`(어떤 활동이 만들었는지) 같은 어휘를 제공합니다([W3C PROV-O](https://www.w3.org/TR/prov-o/)).

메모에서 뽑은 연결은 먼저 테이블 `claim_shop_link(claim_id, shop_id, note_id, run_id)`에 한 행씩 씁니다. 가상 A-Box로 질의하는 OBDA 엔진은 트리플 저장소의 네임드 그래프를 원본 데이터베이스 질의에 섞지 못하고, R2RML과 RDF 1.1 위의 Ontop에는 RDF 1.2 구체화자도 없기 때문입니다. 주어 맵에 `rr:graphMap`을 둔 트리플 맵을 하나 더하면 이 테이블의 행이 `graph/extracted`의 트리플이 되어 매핑 그래프와 같은 질의로 조회됩니다. 출처는 행의 `note_id`와 `run_id`에 남습니다. 앞의 `<#ClaimMap>`이 주어 맵의 `rr:graphMap`으로 `graph/mapped`를 지정하는 것과 같은 구조입니다.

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

그래프를 트리플 저장소에 물질화한다면 같은 사실을 엣지 속성에서 본 주석 문법 `{| … |}`로 단언하고, 그 구체화자에 출처를 붙여 `graph/extracted`에 적재합니다. `~` 뒤의 IRI는 구체화자에 이름을 붙여 검토 큐에서 가리킬 수 있게 합니다. 트리플이 단언되므로 Q2 질의의 `ins:repairedAt` 패턴이 이 관계를 찾습니다. `<< … >>` 문법만 쓰면 구체화자만 생기고 감싼 트리플은 단언되지 않아([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)) 같은 패턴으로는 찾지 못합니다. 두 형태 모두 검증된 지식과 섞이지 않게 하는 일은 네임드 그래프가 맡습니다.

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

출처의 단위가 문서보다 작을수록 검토가 쉽습니다. 앞에서 본 Chen et al.(2026)은 트리플마다 출처 정보를 기록했고, Graphiti는 사실 엣지마다 그 사실이 나온 에피소드(대화나 문서 조각) 목록을 남깁니다. 검토자가 "이 관계는 메모 CL00023의 첫 문장에서 나왔다"까지 볼 수 있어야 사람 검토 큐가 실제로 돌아갑니다.

### 사람 검증: 실제 평가자에서 줄어드는 이득

추출 그래프를 검증하는 방법을 가장 자세히 비교한 연구는 Tsaneva et al.(WU Vienna, The Open University 등, 2025)입니다([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)). 기준선은 컴퓨터 과학 논문에서 그래프 CS-KG를 추출하는 파이프라인 SCICERO입니다. SCICERO는 미세 조정한 트랜스포머로 불확실한 트리플을 판정하고 도메인 온톨로지의 정의역·치역에 어긋나는 트리플은 버립니다. "Material은 Method를 사용할 수 없다"는 공리로 `<dbpedia, uses, core_nlp>`를 떨어뜨리는 식이라 온톨로지가 타입 검사기로 쓰입니다.

연구진은 사람과 LLM이 나눠 맡는 정도를 달리한 워크플로 아홉 개(번호는 논문의 것)를 두 실험에서 시험했습니다. 실험 A는 트리플 3,600개에서 사람의 판정을 정답 주석으로 대신한 모의 실험이고, 실험 B는 트리플 600개를 박사 과정 연구자 네 명이 실제로 판정했습니다. 실험 A에서 SCICERO 기준선은 정밀도 75%, 재현율 79%, F1 77%였습니다.

- LLM만으로 검증하면(워크플로 9, Claude Sonnet) F1이 71%로 떨어졌습니다.
- LLM이 SCICERO의 판정을 다시 보고 둘이 엇갈린 트리플만 사람에게 보내는 워크플로 5가 F1 82%로 가장 좋았습니다. 사람이 검토한 트리플은 전체의 13% 미만이었습니다.

실제 평가자가 판정한 실험 B(기준선 재현율 77%, F1 75%)에서는 SCICERO가 거른 뒤 사람이 모두 보는 워크플로 2의 재현율이 77%에서 42%로, F1이 56%로 떨어졌습니다. 저자들은 평가자의 전문성 차이를 원인으로 꼽았습니다. 실험 B에서도 워크플로 5가 F1 79%(Claude Sonnet)로 가장 높았고, 그 사람 자리를 LLM이 맡는 완전 자동판 워크플로 8도 79%였습니다. 저자들은 워크플로 8의 결과가 모델마다 일관되지 않았고 사람 검토를 넣은 워크플로는 이득이 작아도 다른 지표를 희생하지 않았다고 정리합니다. 그래서 LLM은 다른 검증기 옆의 둘째 의견으로 쓰고, 사람의 시간은 판정이 엇갈린 트리플에 쓰는 편이 맞습니다.

### 시간 그래프: 유효 시간과 기록 시간

보험 데이터의 관계는 시간에 따라 바뀝니다. Zep의 Graphiti(arXiv 2025년 1월)는 사실 엣지마다 그 사실이 참이었던 기간(유효 시간 `valid_at`, `invalid_at`)과 시스템이 그 사실을 기록하고 폐기한 시각(기록 시간 `created_at`, `expired_at`)을 따로 둡니다([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)). 새 엣지가 기존 엣지와 모순되면 LLM이 판단해 옛 엣지의 `invalid_at`을 새 엣지의 `valid_at`으로 바꾸고 지우지는 않으므로, "1월에 유효했던 계약"과 "2월 15일에 시스템에 기록돼 있던 사실"을 모두 조회할 수 있습니다. 다만 무엇이 모순인지 판정하는 일은 LLM의 몫이라 시간 처리에도 구축 시점 경계가 남습니다.

### 비정형 데이터의 시맨틱 레이어

"비정형 데이터의 시맨틱 레이어"라는 말은 두 가지로 쓰입니다. 컨설팅사 Enterprise Knowledge는 메타데이터, 택소노미, 온톨로지, 지식 그래프로 정형·비정형 데이터를 업무 의미에 잇는 틀이라고 정의합니다([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). 벤더들은 문서 원본을 지표 정의 옆에 색인한 컨텍스트 그래프를 같은 이름으로 부릅니다. 여기서는 앞의 뜻으로 사용해, 문서의 메타데이터와 엔티티를 기존 온톨로지와 카탈로그의 식별자에 연결하는 작업을 가리킵니다.

보험 예제에서 이 연결은 두 층으로 나뉩니다.

1. **문서 메타데이터.** 손해사정 메모 머리에는 "계약: P00757", "담당: AJ03" 같은 줄이 있습니다. 이런 필드는 LLM 없이 규칙으로 `ins:Policy`와 `ins:Adjuster`의 IRI에 잇고, 문서 자체도 카탈로그에 출처, 문서 유형, 관련 청구 ID와 함께 등록합니다. 규칙이 결정적이라 구축 시점 경계는 없지만 사람이 규칙과 결과를 검토하기 전에는 검증되지 않은 추출입니다.
2. **본문 엔티티.** "견인 기사가 … 대성모터스 7호점(S07)으로 안내" 같은 문장의 정비업체를 `shop:S07`에 잇는 일입니다(엔티티 연결, entity linking). 예제 메모처럼 이름 옆에 코드가 있으면 규칙으로 잇고, 코드 없이 이름만 쓴 메모에만 `repair_shop.shop_name`과 대조하는 LLM을 씁니다. 실제 메모는 이름만 쓰는 경우가 많을 것으로 봅니다(추정).

Q2의 메모 경로는 이 연결로 풉니다. 메모마다 정비업체를 연결해 `claim_shop_link`에 쓰고 매핑 경로의 Q2 질의를 그대로 실행합니다. `FROM`으로 `graph/mapped`만 주면 테이블에 기록된 47건이, `graph/extracted`를 더하면 메모에만 있던 CL00023 등 9건이 붙은 56건이 순위 없는 집합으로 나옵니다(위 두 R2RML 매핑을 morph-kgc로 물질화해 `pyoxigraph`로 확인했고, 가상 A-Box에서 `FROM`이 되는지는 엔진마다 확인합니다). 9건은 추출된 사실이므로 검증되지 않은 결과라는 표시와 근거 메모를 달고 돌아옵니다. 행마다 출처 그래프를 보려면 두 그래프를 `FROM NAMED`로도 주고 `GRAPH ?g` 패턴을 더합니다. `FROM`만 주면 이름 붙은 그래프가 없어 `GRAPH ?g`는 한 행도 찾지 못합니다.

추출에는 매핑처럼 모든 행을 덮는다는 보장이 없으므로 빠짐없는지는 원본과 대조해 따로 측정합니다. 예제에서는 `shop_id`가 빈 청구 184건과 정비업체를 이은 메모 184건을 맞춰 보았고 이름 옆 코드 규칙만으로 못 이은 메모는 0건이었습니다. 다만 이 대조는 연결 개수만 볼 뿐 연결이 맞는지는 확인하지 않으므로, 엉뚱한 정비업체에 이어도 못 이은 메모는 여전히 0건입니다. 합성 예제에서는 메모에 실제 코드가 적혀 있어 추가된 9건이 정답 목록과 일치했지만, 실제 메모에는 그런 정답이 없으므로 표본 감사로 확인한 연결 정확도와 못 이은 메모 수를 답과 함께 보고합니다(Q4에서 라벨 정확도를 건수와 함께 보고하는 것과 같습니다). 그래프 검색은 코드나 정확한 이름 없이 여러 문서를 뒤져야 이어지는 연결에만 씁니다. 사람이 후보를 확인하면 원본 테이블의 `claim.shop_id`를 채우고 다음 매핑부터는 검증된 그래프에 들어갑니다.

### LinkedIn의 티켓 그래프: 해결 시간 28.6% 단축

운영에서 효과를 측정한 사례로는 LinkedIn의 고객 지원 시스템(SIGIR 2024)이 있습니다([Xu et al., 2024](https://arxiv.org/abs/2404.17723)). 과거 이슈 티켓마다 요약·설명·우선순위 같은 구획을 노드로 둔 트리를 만들고(정해진 필드는 규칙으로, 나머지는 LLM으로 파싱), 티켓 사이는 "복제됨" 같은 링크 필드와 임베딩 유사도로 이었습니다. 질문이 오면 관련 티켓을 찾고 LLM이 Cypher를 작성해 부분 그래프에서 답을 꺼냅니다.

선별한 정답 집합에서 MRR(mean reciprocal rank, 첫 정답이 나온 순위의 역수를 질문마다 평균한 값)이 0.522에서 0.927로 77.6% 올랐고, 고객 지원팀을 무작위로 둘로 나눈 운영 비교에서 이슈당 해결 시간 중앙값이 7시간에서 5시간으로 28.6% 줄었습니다. 한 회사의 내부 A/B 결과이고, 필드 구조를 규칙으로 옮긴 부분(매핑에 가까움)이 성과에 기여한 것으로 보입니다(글쓴이의 해석).

## 6. LLM이 고르고 엔진이 계산하는 정형 데이터 질의

정형 데이터 질의(경로 A)에서는 사람이 설계하고 검증한 의미 모델 위에서 LLM이 개념과 경로를 고르고, 조인과 집계와 실행은 결정적인 엔진이 맡습니다. 이 경로는 세 방식으로 나뉩니다. 근거 열의 OBQC(온톨로지 규칙으로 질의를 검사하는 검사기), NaVQA(매핑된 요소로만 질의를 작성하게 하는 방법), SPC(LLM이 이름만 고르는 지표 컴파일 설계), OntologyBench(검증된 시맨틱 모델의 효과를 측정한 벤치마크)는 이 장에서 차례로 다룹니다.

| 방식 | LLM이 작성하는 것 | 실행 전 검사 | 질의 시점 경계와 그 자리의 결정 | 대표 근거 |
|---|---|---|---|---|
| A-1 OBDA | SPARQL 질의 전체 | 없음. 엔진이 온톨로지와 매핑으로 SQL을 만들고, 매핑 없는 개념은 빈 결과로 돌아옵니다 | LLM이 질의를 작성한 뒤. 조인 경로와 필터를 담은 자유 질의 | [Sequeda et al.(2023)](https://arxiv.org/abs/2311.07509)의 가상화 엔진 실험(SPARQL 54.2%, DDL만 받은 SQL 16.7%) |
| A-2 온톨로지 기반 text-to-SQL·SPARQL | SPARQL이나 SQL 질의 전체 | 온톨로지 규칙을 쓰는 결정적 검사기. 걸리면 LLM이 다시 작성합니다 | 검사를 통과한 마지막 재작성 뒤. 자유 질의 | OBQC(정확도 72.55%), NaVQA |
| A-3 시맨틱 레이어의 지표 컴파일 | 지표·차원·필터 이름 | 이름이 모델에 있는지와 조인·그레인(행 하나가 뜻하는 단위)을 컴파일러가 확인하고, 모델 밖 질문은 거절합니다 | 이름을 고른 뒤, SQL을 만들기 전. 관리되는 목록에서 고른 이름 | dbt MetricFlow(설계), SPC·OntologyBench(프리프린트; OntologyBench는 의미 모델 제공 효과 측정이며 컴파일 실험 아님, 아래 한계 참고) |

A-1에서도 SQL은 엔진이 만들므로 경계의 위치만 봐서는 A-1과 A-3의 차이가 드러나지 않습니다. 차이는 그 지점에서 LLM이 결정하는 범위입니다. A-1과 A-2에서는 LLM이 조인 경로와 필터까지 포함한 자유 질의를 작성하지만, A-3에서는 관리되는 이름 목록 안에서 선택만 합니다.

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 같은 보험 테이블 위의 세 정형 경로. A-1에서는 LLM이 SPARQL 자유 질의를 작성하고, A-3에서는 관리되는 목록에서 지표와 차원 이름을 고르므로 조인과 SQL을 LLM이 정하지 않습니다. 다만 MetricFlow에서는 '지난 분기'를 날짜 범위로 바꾸는 일이 LLM에 남습니다. A-2는 실행 전에 검사기가 질의를 검증하고 실패하면 LLM이 최대 세 번 다시 작성하므로, 경계가 검사를 통과한 마지막 재작성 뒤에 있습니다">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="세 정형 경로를 나란히 그린 흐름도. 왼쪽 A-1 OBDA에서는 LLM이 Q2의 SPARQL을 자유 질의로 작성하고, 질의 시점 경계 뒤에서 엔진이 T-Box 재작성과 R2RML 펼치기로 claim 자기 조인 SQL을 만들며, 옆의 점선 상자 A-2는 실행 전 검사와 최대 세 번의 재작성을 더한다. 오른쪽 A-3 시맨틱 레이어에서는 LLM이 Q1의 지표와 차원 이름을 관리되는 목록에서 고르고 지난 분기를 2026-07-01부터 2026-09-30까지의 날짜 범위로 쓰며, 경계 뒤에서 컴파일러가 payment와 claim의 조인과 SUM 집계 SQL을 만든다. 빨간 주석은 LLM이 SQL을 작성하지 않으므로 조인, 그레인, 집계를 정하지 않지만 날짜 범위는 여전히 쓴다고 적는다." />
</a>

### OBDA: 질의를 SQL로 다시 쓰는 가상 지식 그래프

OBDA는 매핑으로 구축하는 지식 그래프를 가상으로 운영하는 방식입니다. NaVQA 논문(Southeast University 등, IJCAI 2026)의 정의를 빌리면 가상 지식 그래프는 온톨로지 $$\mathcal{T}$$, 매핑 $$\mathcal{M}$$, 데이터베이스 스키마 $$\Sigma$$의 세 요소 $$P = (\mathcal{T}, \mathcal{M}, \Sigma)$$로 구성되고, A-Box는 매핑을 데이터에 적용한 결과 $$\mathcal{M}(D)$$로 존재할 뿐 저장되지 않습니다([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)). 질의의 답은 확실한 답(certain answer), 즉 지식 베이스의 모든 모델에서 참인 튜플입니다.

엔진이 이 답을 SQL로 계산할 수 있는 근거는 DL-Lite의 1차 논리 재작성 가능성(first-order rewritability)입니다. DL-Lite는 공리의 형태를 제한해 온톨로지를 반영한 질의를 데이터만 보는 1차 논리 질의(SQL)로 바꿀 수 있게 만든 기술 논리 계열입니다. Calvanese et al.의 PerfectRef 알고리즘(Sapienza 대학과 볼차노 자유대학, Journal of Automated Reasoning, 2007)은 T-Box의 포함 공리를 오른쪽에서 왼쪽으로 재작성 규칙처럼 적용해 질의를 합집합 결합 질의(UCQ, 여러 SELECT 질의를 UNION으로 묶은 형태)로 넓히고, 그 뒤 T-Box를 버리고 데이터를 평범한 데이터베이스처럼 질의합니다([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)). OWL 2 QL은 이 계열 가운데 역할 포함 공리까지 허용하는 $$\text{DL-Lite}_{\mathcal{R}}$$을 바탕으로 한 프로파일입니다([W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)). 매핑이 UCQ를 다시 SQL로 펼치므로(unfolding) 데이터는 원본에 머문 채 질의마다 최신 행을 읽습니다.

#### 최소화하면 줄어드는 재작성

정의역(domain)과 치역(range) 공리는 재작성 단계에서는 질의를 늘리지만, 질의 포함 관계로 최소화하면 오히려 SQL을 줄이는 경우가 많습니다. OWL과 SHACL을 비교할 때 쓴 T-Box의 `claimOf`(청구 → 계약)와 `heldBy`(계약 → 고객)로 확인해 보겠습니다. $$\exists R$$과 $$R^{-}$$는 DL 표기를 정리할 때 정한 뜻 그대로입니다.

| 번호 | 공리 | 뜻 |
|---|---|---|
| I1 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ | 자동차보험 계약은 계약입니다 |
| I2 | $$\exists \mathsf{claimOf}^{-} \sqsubseteq \mathsf{Policy}$$ | claimOf의 치역은 Policy입니다 |
| I3 | $$\exists \mathsf{claimOf} \sqsubseteq \mathsf{Claim}$$ | claimOf의 정의역은 Claim입니다 |
| I4 | $$\exists \mathsf{heldBy}^{-} \sqsubseteq \mathsf{Customer}$$ | heldBy의 치역은 Customer입니다 |
| I5 | $$\exists \mathsf{heldBy} \sqsubseteq \mathsf{Policy}$$ | heldBy의 정의역은 Policy입니다 |
| I6 | $$\mathsf{Policy} \sqsubseteq \exists \mathsf{heldBy}$$ | 모든 계약에는 계약자가 있습니다 |

매핑은 `Policy(x)`를 `policy.policy_id`에, `AutoPolicy(x)`를 `product`가 자동차보험인 `policy` 행에, `claimOf(c, p)`를 `claim(claim_id, policy_id)`에, `heldBy(p, u)`를 `policy(policy_id, customer_id)`에 잇습니다.

**질의 A, "모든 계약".** $$q(x) \leftarrow \mathsf{Policy}(x)$$에 I1, I2, I5를 거꾸로 적용하면 $$\mathsf{AutoPolicy}(x)$$, $$\mathsf{claimOf}(\ast, x)$$, $$\mathsf{heldBy}(x, \ast)$$의 세 질의가 더해집니다. 별표는 질의의 다른 곳에 다시 나오지 않는 변수입니다. I6은 $$\mathsf{heldBy}(x, \ast)$$를 다시 $$\mathsf{Policy}(x)$$로 되돌릴 뿐이라 새 질의가 나오지 않고 재작성이 멈춥니다. 펼친 SQL은 네 줄의 UNION입니다.

```sql
SELECT policy_id FROM policy                                         -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product LIKE '%자동차보험%'   -- AutoPolicy(x)
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL        -- claimOf(*, x)
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;    -- heldBy(x, *)
```

둘째와 넷째 줄은 첫째 줄에 포함되지만 셋째 줄은 다릅니다. `policy` 마스터 테이블에 행이 없어도 청구가 그 계약 번호를 참조하면, 치역 공리 I2에 따라 그 번호도 계약이라는 것이 확실한 답입니다. 마스터 데이터 누락이라는 흔한 품질 문제가 이렇게 질의 결과에 드러납니다.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 질의 A의 재작성 트리. 원자 Policy(x)에 공리 I1, I2, I5를 거꾸로 적용해 새 원자가 생기고, I6은 Policy(x)로 되돌아가 재작성이 멈춥니다. 네 원자가 UNION SQL의 네 줄이 됩니다. 그림의 product = 'AUTO'는 본문 SQL의 product LIKE '%자동차보험%' 조건을 줄여 쓴 것입니다">
  <img src="/assets/images/perfectref-tree.png" alt="뿌리 원자 Policy(x)가 I1, I2, I5에 따라 AutoPolicy(x), claimOf(*, x), heldBy(x, *)의 세 가지로 나뉘고, heldBy(x, *)에 I6을 적용하면 Policy(x)로 돌아가 멈추는 재작성 트리. 아래에는 네 원자에 대응하는 SELECT 네 줄을 UNION으로 묶은 SQL이 있고, 최소화하면 policy 테이블을 읽는 첫째 줄과 claim 테이블을 읽는 셋째 줄만 남는다고 표시돼 있다." />
</a>

PerfectRef의 결과는 최소라는 보장이 없습니다(Calvanese et al.도 밝힙니다). "청구가 있는 계약" $$q(x) \leftarrow \mathsf{Policy}(x), \mathsf{claimOf}(y, x), \mathsf{Claim}(y)$$는 PerfectRef가 여러 결합 질의의 합집합으로 넓히지만, I2와 I3 덕분에 앞뒤 원자가 $$\mathsf{claimOf}(y, x)$$에서 따라 나오므로 최소화하면 `SELECT DISTINCT policy_id FROM claim WHERE policy_id IS NOT NULL` 한 줄이 됩니다. 최소화를 건너뛰는 엔진은 불필요한 조인이 붙은 UNION을 그대로 보냅니다. 최소화로도 줄지 않는 경우도 있어서, OWL 2 QL에는 어떤 UCQ 재작성도 원래 질의보다 지수적으로 길어지는 질의와 온톨로지가 있다는 하한이 증명됐습니다([Exponential Lower Bounds and Separation for Query Rewriting](https://arxiv.org/abs/1202.4193); [The Price of Query Rewriting in Ontology-Based Data Access](https://doi.org/10.1016/j.artint.2014.04.004)). Ontop은 클래스·속성 계층을 미리 매핑에 합쳐 두는 T-매핑(T-mapping)으로 계층 때문에 생기는 폭증을 피하고, 저자들의 실험에서 실제 질의의 재작성은 결합 질의(conjunctive query) 두 개 이하의 합집합이었습니다([Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35)). 어느 경우든 늘어나는 것은 SQL의 길이이고, 데이터 크기에 따른 계산 복잡도(데이터 복잡도)는 그대로입니다. 역할에 정의역과 치역을 붙여 두면 최소화로 유형 원자를 지울 수 있습니다.

#### 재작성이 깨지는 공리

이 성질은 OWL 2 QL 안에서만 지켜집니다. OWL 2 QL은 추이적 속성(예: 법인 고객의 `subsidiaryOf`)을 허용하지 않고, `owl:sameAs`를 더하면 1차 논리 재작성 가능성이 사라집니다([Artale et al., 2009](https://arxiv.org/abs/1401.3487), [W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)). Ontop도 RDFS와 OWL 2 QL 온톨로지만 지원합니다([Ontop](https://ontop-vkg.org/guide/)). 이런 공리가 필요하면 재귀 CTE(SQL의 `WITH RECURSIVE`로 쓰는 공통 테이블 식)나 물질화를 더하고, 더 풍부한 공리는 OWL 2 DL로 두고 따로 추론하거나, 닫힌 세계 검사가 필요한 조건은 SHACL로 옮깁니다.

#### Q2를 SQL 한 번으로 펼치기

매핑 그래프 위에서 작성한 Q2의 SPARQL을 OBDA에 넣으면 같은 원리가 작동합니다. T-Box에 $$\exists \mathsf{repairedAt} \sqsubseteq \mathsf{Claim}$$(정비업체 입고의 정의역은 청구)이 있으면 `?other a ins:Claim` 원자는 `?other ins:repairedAt ?shop`에서 따라 나오므로 최소화에서 빠집니다. 남은 패턴을 R2RML로 펼치면 `claim` 테이블의 자기 조인이 됩니다. 아래는 같은 결과를 내도록 손으로 쓴 SQL이며 Ontop의 실제 출력은 아닙니다.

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

SQL의 등호 조인에서 `NULL = 'S07'`의 값은 UNKNOWN이라 조인 조건을 통과하지 못하므로, `shop_id`가 빈 청구는 여기서도 빠집니다. 메모에만 정비업체가 적힌 청구가 매핑 그래프에 보이지 않던 것과 같은 한계이고, 이 경로는 그런 청구가 있다는 것도 알려 주지 않습니다. 메모에서 뽑은 연결을 `claim_shop_link(claim_id, shop_id, note_id, run_id)` 같은 테이블에 두고 R2RML 그래프 맵으로 `graph/extracted`에 매핑하면, `FROM NAMED`와 `GRAPH ?g`를 더한 같은 A-1 질의가 메모에서 뽑은 청구도 출처 그래프와 함께 후보로 돌려줍니다(물질화한 형태는 '사실 단위의 출처: 네임드 그래프와 트리플 항'에서 다룹니다).

SQL의 3값 논리는 확실한 답과도 어긋나서, 하위 질의에 NULL이 하나만 있어도 `NOT IN` 질의가 빈 결과를 내고 확실한 답이 없는 질의에서 행을 돌려주기도 합니다([SQL's Three-Valued Logic and Certain Answers](https://doi.org/10.4230/LIPIcs.ICDT.2015.1)). 부정이 들어간 질의를 펼칠 때는 NULL이 있는 열을 먼저 확인합니다.

### 온톨로지 기반 text-to-SQL·SPARQL: LLM이 작성하고 규칙이 검사

A-2는 LLM이 온톨로지나 스키마를 보고 작성한 SPARQL·SQL을 결정적인 검사기로 걸러 냅니다. 검사기는 LLM이 질의를 완성한 뒤 실행하기 전에 일부 오류를 잡습니다.

#### OBQC: 온톨로지로 하는 질의 형 검사

Allemang & Sequeda(data.world AI Lab, 2024)는 Sequeda et al.의 손해보험 벤치마크에 질의 검사기 OBQC(Ontology-based Query Check)와 LLM 수리 루프를 더했습니다([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). 검사기는 LLM을 쓰지 않습니다. 생성된 SPARQL의 기본 그래프 패턴(BGP)을 온톨로지와 함께 네임드 그래프에 넣고, RDFS 의미론의 일부를 SPARQL 규칙 여덟 개로 실행합니다.

| 규칙 | 검사하는 것 | 수리에서 쓰인 비율 |
|---|---|---|
| Domain | 속성의 주어가 정의역의 하위 클래스인가 | 4.69% |
| Range | 속성의 목적어가 치역의 하위 클래스인가 | 0.43% |
| Double Domain | 주어를 공유하는 두 트리플의 정의역이 양립하는가 | 37.47% |
| Double Range | 목적어를 공유하는 두 트리플의 치역이 양립하는가 | 0.06% |
| Domain Range | 한 트리플의 목적어가 다음 트리플의 주어일 때 치역과 정의역이 맞는가 | 22.78% |
| Incorrect Property | 온톨로지에 선언된 속성인가 | 4.26% |
| IRI Output | 선택한 변수가 사람이 읽을 값이 아니라 IRI인가 | 18.40% |
| Subject Output | 선택한 변수가 트리플의 주어(IRI)인가 | 11.91% |

전형적인 오류는 LLM이 배경 지식대로 청구를 계약(`Policy`)에 바로 붙이는 경우입니다. 이 온톨로지에서 청구는 계약의 담보 상세(`PolicyCoverageDetail`)에 붙으므로 치역 규칙에 걸립니다.

검사에 걸린 질의는 위반 내용과 함께 LLM으로 돌아가 최대 세 번까지 수정되고, 그래도 실패하면 실행하지 않고 '모름'을 돌려줍니다(정확도 72.55%는 이 루프까지 거친 값입니다). 실행될 질의를 LLM의 재작성이 결정하므로 질의 시점 경계는 검사를 통과한 마지막 재작성 뒤에 있습니다. 검사를 통과했지만 필터나 집계가 틀린 질의는 그대로 실행되고, SELECT 쪽 규칙은 IRI 여부만 봅니다.

검사기에는 숨은 가정이 하나 있습니다. 저자들은 서로 하위 클래스로 선언되지 않은 클래스를 서로소로 간주한다고 밝혔는데 OWL의 열린 세계 가정은 이를 허용하지 않습니다. 보험 예제의 T-Box에서 `ins:Adjuster`와 `ins:Customer`는 서로소로 선언되지 않았으므로 같은 사람을 가리킬 수 있습니다(손해사정인이 자기 차를 이 회사 보험에 든 경우). OBQC는 한 변수를 두 클래스로 동시에 쓰는 이런 질의를 오류로 보고 고치게 합니다. 공개된 검사기는 하위 클래스 관계만 보는 RDFS 규칙이라 `owl:AllDisjointClasses` 같은 서로소 선언을 읽지 않으므로 T-Box에 서로소를 선언해도 결과가 바뀌지 않습니다. 선언이 쓸모 있으려면 선언된 서로소만 쓰도록 검사기를 고쳐야 하고, 그대로 쓴다면 서로소가 아닌 클래스 쌍에서 거짓 양성이 나온다고 예상해야 합니다.

#### 조용한 실패: 매핑 없는 개념의 빈 결과

NaVQA는 문법은 맞지만 매핑이 없는 온톨로지 요소를 써서 빈 결과를 돌려주는 SPARQL을 조용한 실패(silent failure)라고 부릅니다([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)). 표준 온톨로지를 가져다 쓴 실무 온톨로지는 매핑된 요소가 일부뿐인데, LLM은 의미상 그럴듯한 미매핑 요소를 고르고 사용자는 빈 결과를 "그런 청구가 없다"로 읽습니다. 질의를 작성하는 LLM은 데이터베이스와 트리플을 볼 수 없으므로 빈 결과가 틀린 질의 때문인지 매핑이 없어서인지 가려내지 못합니다.

NaVQA는 매핑된 클래스와 속성에서 시작해 상위 클래스, 상위 속성, 정의역·치역 클래스를 고정점까지 더한 '활성 온톨로지'를 미리 만들고, LLM은 그 위에서만 부분 그래프를 넓혀 SPARQL을 작성합니다.

홉 수가 늘어날수록 이 실패는 급격히 커집니다. 비교 기준인 SPARQLGEN(질문과 관련된 온톨로지 요소를 검색해 원샷 프롬프트로 SPARQL을 작성하는 방법)은 조용한 실패가 1홉 질의 7%, 2홉 38%, 3홉 이상 60%로 늘었고 NaVQA는 1%, 3%, 6%에 머물렀습니다. 비어 있지 않은 결과도 틀릴 수 있습니다. 세 데이터셋과 모든 홉 수를 평균한 F1은 GPT-5로 NaVQA가 52.94%였고, 온톨로지 전체를 주고 사고 연쇄(chain-of-thought) 프롬프트로 SPARQL을 작성하게 한 CoT-SPARQL은 31.07%였습니다.

#### 출발선: 이름, 키, 스키마 연결

A-2의 정확도는 원본 스키마가 얼마나 잘 정리돼 있는지에 크게 좌우됩니다. SNAILS(UC San Diego, SIGMOD 2025)에서 식별자의 뜻을 비전문가가 추론하기 어려운 스키마는 식별자를 자연스러운 이름의 뷰로 바꾸면 정확도가 올랐습니다([Luoma & Kumar, 2025](https://doi.org/10.1145/3709727)). 어느 테이블과 키와 열을 쓸지도 출발선에 속합니다. BEAVER에서 테이블, 조인 키, 열을 한꺼번에 정답 힌트로 주자 ReFoRCE의 모델 평균 정확도가 9.5%에서 18.9%로 두 배가 됐습니다([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). 세 힌트를 함께 준 결과라 키 선언 하나의 효과로 읽을 수는 없습니다.

LLM이 작성한 열 설명을 붙여도 정확도가 오릅니다. Wretblad et al.(Linköping University, 2024)의 BIRD 개발 세트 실험에서 GPT-4o의 실행 정확도는 설명이 없을 때 0.3013, Qwen2 72B가 생성한 열 설명을 넣었을 때 0.3678이었습니다([Wretblad et al., 2024](https://arxiv.org/abs/2408.04691)). 다만 스키마와 데이터만으로 뜻을 알 수 없는 열에서는 모든 모델의 설명이 크게 나빠졌습니다. 저자들은 뜻이 분명한 열은 LLM에 맡기고 모호한 열은 도메인 전문가가 직접 쓰게 하라고 제안합니다.

LLM이 질의를 작성하기 전에 거치는 단계가 스키마 연결(schema linking)입니다. 질문의 단어를 테이블, 열, 값에 잇는 하위 과제로, 여기서 틀리면 뒤의 SQL이 모두 틀립니다. BEAVER의 실패 사례 275건 가운데 35.2%가 이 단계의 오류였습니다. 스키마 연결도 LLM의 판단이므로 질의 시점 경계보다 앞에 있습니다. 시맨틱 레이어는 이 단계를 관리되는 이름 목록에서 고르는 일로 좁힙니다.

### 시맨틱 레이어: 조인과 집계를 맡는 지표 컴파일

시맨틱 레이어는 웨어하우스 테이블 위에 지표(metric, 집계 규칙), 차원(dimension, 묶고 거르는 기준), 엔티티(entity, 조인 키가 되는 업무 대상)와 그 사이의 조인을 선언합니다. LLM은 지표와 차원과 필터의 이름만 고르고, 엔진이 방언에 맞는 SQL을 결정적으로 컴파일합니다.

2026년 12월 14일 공식 문서 기준으로 제품들은 조인과 지표를 어디에 선언하느냐에 따라 세 가지로 나뉩니다.

| 방식 | 조인과 지표를 선언하는 곳 | LLM이 고르는 것 | 한계 |
|---|---|---|---|
| 지표 중심: [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | 시맨틱 모델의 엔티티와 지표. 조인 경로는 엔진이 요청마다 엔티티 키로 찾습니다 | 지표, 차원, 필터 이름 | 조인은 두 홉까지입니다 |
| 모델 중심: [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | 모델 파일이나 큐브에 미리 적은 조인. 노출할 범위는 explore나 뷰로 정합니다 | explore·뷰 안의 필드 | 미리 정한 explore·뷰 밖의 조합은 물을 수 없습니다 |
| 웨어하우스 내장: [Snowflake 시맨틱 뷰](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | 논리 테이블, 관계, 사실, 차원, 지표를 담은 스키마 수준 객체 | SELECT 문에 쓰는 지표와 차원 | 정의가 그 웨어하우스 안에만 있습니다 |

에이전트는 이 이름들을 API나 MCP 도구로 받습니다(2026-12-14 확인). dbt MCP 서버는 `list_metrics`와 `get_dimensions`로 지표와 차원 목록을 주고, `query_metrics`로 고른 이름의 질의를 실행하며, `get_metrics_compiled_sql`로는 실행하지 않고 컴파일된 SQL만 돌려줍니다([dbt MCP 도구 목록](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)). 컴파일된 SQL을 남겨 두면 에이전트의 답을 나중에 다시 실행해 볼 수 있습니다.

#### Q1을 지표 하나로 고정하기

Q1("지난 분기 지역별 지급 보험금 합계")을 dbt MetricFlow 방식으로 정의합니다. dbt v1.12 문서의 문법을 따랐고 실행해 검증하지는 않았습니다.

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

에이전트는 `total_paid_amount`와 `claim__loss_region`, 분기 단위의 `metric_time`을 고르고, 엔진이 `payment`에서 `claim`으로 가는 조인과 `SUM`을 만듭니다. 다만 MetricFlow는 기간을 ISO 8601 타임스탬프(`--start-time`, `--end-time`)나 {% raw %}`{{ TimeDimension('metric_time', 'quarter') }} >= '2026-07-01'`{% endraw %} 같은 where 식으로 받으므로, "지난 분기"를 날짜 범위로 바꿔 적는 일은 LLM이 합니다([dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). Cube처럼 `last quarter` 같은 상대 기간을 엔진이 날짜로 바꿔 주는 제품이라야 이 결정도 이름 고르기로 줄어듭니다([Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format)). 2026년 12월 14일 기준 지난 분기는 2026년 3분기이고, 결과 SQL을 간추리면 이렇습니다.

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

이 모델에는 지역 차원이 사고 지역(`claim__loss_region`) 하나뿐이라 "지역"을 고객 거주 지역(`customer.region`)으로 읽을 여지가 LLM에 없습니다. 고객 지역으로 정의하려면 `payment`에서 `claim`, `policy`, `customer`로 세 번 건너가야 하는데, MetricFlow는 최대 세 테이블, 두 홉까지만 조인을 지원해("can join up to three tables, supporting multi-hop joins with a limit of two hops") 이 경로를 직접 처리하지 못합니다([dbt](https://docs.getdbt.com/docs/build/join-logic)). 이때는 `claim`에 고객 지역을 미리 붙인 모델을 만들어 두는데, 그러면 두 지역 차원 중 무엇을 고를지가 다시 LLM의 판단이 됩니다. 모델에 없는 질문에는 시맨틱 레이어가 답하지 않습니다. SPC 논문이 인용한 dbt의 2026년 실험에서도 시맨틱 레이어는 모델 범위 안의 질문에만 답했습니다("not those outside its modeled scope", [SPC, 2026](https://arxiv.org/abs/2608.16663)).

#### 그레인과 두 가지 함정

그레인(grain)은 테이블의 한 행이 무엇을 뜻하는지입니다. `policy`는 계약당 한 행, `payment`는 지급당 한 행입니다. 일대다 관계를 따라 조인한 뒤 위쪽 테이블의 값을 더하면 행이 복제된 만큼 합계가 부풀려지는데, 이를 팬 트랩(fan trap)이라고 부릅니다. 예제 데이터의 계약 P00003은 연 보험료가 120만 원이고, 청구 두 건(CL00710, CL00846)에 지급이 한 번씩 있습니다. 계약별 보험료와 지급액을 한 번에 구하는 두 SQL을 비교해 보겠습니다.

```sql
-- Naive: one row per payment, so the premium is summed twice -> 2,400,000
SELECT p.policy_id,
       SUM(p.annual_premium) AS premium,
       SUM(y.paid_amount)    AS paid
FROM policy p
JOIN claim   c ON c.policy_id = p.policy_id
JOIN payment y ON y.claim_id  = c.claim_id
WHERE p.policy_id = 'P00003'
GROUP BY p.policy_id;

-- Grain-safe: premium 1,200,000; paid 10,023,366 in both queries
WITH spine AS (          -- one row per output group (policy)
  SELECT policy_id, annual_premium AS premium
  FROM policy
  WHERE policy_id = 'P00003'
),
paid AS (                -- satellite: aggregated at its own grain first
  SELECT c.policy_id, SUM(y.paid_amount) AS paid
  FROM claim c
  JOIN payment y ON y.claim_id = c.claim_id
  GROUP BY c.policy_id
)
SELECT s.policy_id, s.premium, COALESCE(a.paid, 0) AS paid
FROM spine s
LEFT JOIN paid a ON a.policy_id = s.policy_id;
```

아래 그림은 두 질의에서 P00003의 행이 어떻게 달라지는지 보여 줍니다.

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 팬 트랩과 고치는 법. 단순 조인에서는 계약 P00003 한 행이 지급 두 행과 이어져 보험료 1,200,000이 두 번 더해지고, 스파인과 위성 CTE로 그레인을 맞추면 보험료는 1,200,000, 지급액은 10,023,366으로 맞게 나옵니다">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="두 단 비교도. 왼쪽 단순 조인에서는 계약 P00003 한 행이 청구 두 건을 거쳐 지급 두 행과 조인돼 두 행으로 복제되고 보험료 합계가 2,400,000으로 표시된다. 오른쪽 그레인 안전 질의에서는 계약당 한 행인 스파인에 계약별로 먼저 합친 지급액 10,023,366을 붙여 행이 하나로 유지된다." />
</a>

스파인(spine)은 출력 그룹마다 한 행만 두는 기준 테이블이고, 보험료는 그레인이 계약과 같아 스파인에서 바로 읽습니다. 위성 CTE는 그레인이 다른 지표(지급액)를 먼저 묶음 키마다 한 행으로 집계해 두므로, 스파인에 붙여도 행이 늘지 않습니다.

함정은 하나 더 있습니다. 두 일대다 관계가 한 테이블에서 만나는 경로에서 양쪽 '다' 테이블의 지표를 함께 물으면 두 쪽 행이 서로 곱해지는데, SAP BusinessObjects의 Universe Design Tool 문서는 이를 캐즘 트랩(chasm trap)이라고 부릅니다([SAP BusinessObjects, Universe Design Tool User Guide: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). `claim`에는 `coverage_id`가 있어 청구를 자기 담보에 바로 이으면 이 함정이 생기지 않습니다. 계약별 청구 금액과 담보 한도를 함께 구하느라 `claim ⋈ policy ⋈ coverage`처럼 `policy`를 거쳐 조인할 때 생깁니다. 계약 하나에 청구 두 건과 담보 세 건이 있으면 여섯 행이 만들어져 청구 금액은 세 번, 담보 한도는 두 번씩 더해집니다. 지표마다 위성 CTE를 따로 두면 두 함정이 같은 방식으로 막힙니다.

지표 자체에도 더할 수 있는 범위가 있습니다. Kimball Group은 측정값을 모든 차원으로 더할 수 있는 가산(additive), 시간처럼 일부 차원으로는 더할 수 없는 준가산(semi-additive), 비율처럼 어떤 차원으로도 더할 수 없는 비가산(non-additive)으로 나눕니다([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)). 지급액은 가산이고, 예제 테이블에는 없는 월말 준비금 잔액은 준가산이며, 손해율(지급액 ÷ 보험료)은 비가산입니다. 하위 집계를 더해 상위 집계를 구하려면 분류도 서로 겹치지 않고 빠짐이 없어야 하므로(요약 가능성, [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175)), 청구 하나가 사기 수법 두 개에 분류되면 수법별 건수의 합이 전체 건수를 넘습니다.

#### SPC: 테이블과 조인을 쓰지 못하는 플래너

"Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL"(SPC, 소속을 밝히지 않은 단독 저자, arXiv 2026년 8월)은 지표 컴파일을 가장 철저하게 적용한 설계로, 실행은 되지만 틀린 답(wrong-but-executed)을 겨냥합니다([SPC, 2026](https://arxiv.org/abs/2608.16663)). LLM 플래너가 계획에 넣을 수 있는 값은 그 질문에서 검색된 개념·지표 이름과, 엔진이 선언된 엣지로 미리 나열한 경로의 핸들뿐입니다. 논문에 따르면 플래너는 테이블, 열, 조인 조건, 역할 조건, SQL 조각을 아예 언급할 수 없습니다("cannot name a table, column, join predicate, role predicate, or SQL fragment"). 컴파일러는 엣지마다 선언된 팬아웃(fan-out, 그 엣지로 조인하면 한 행이 몇 행으로 늘어나는지)을 확인합니다. 그레인이 다른 지표는 P00003 예처럼 위성 CTE로 따로 집계하고 그렇게 할 수 없으면 거절합니다.

평가에는 dbt가 2026년 실험에 쓴 ACME 보험 벤치마크(Sequeda 벤치마크를 dbt가 옮긴 판)의 비교 문항 38개를 썼습니다. gpt-5.6-luna로 문항마다 세 번씩 실행하자 세 번 모두 맞힌 문항이 SPC 37개(97.4%), DDL만 받고 SQL을 작성하는 기준선 21개(55.3%)였습니다. 114회 실행 가운데 실행됐지만 틀린 답은 SPC 0회, 기준선 29회였습니다.

한계도 저자가 직접 밝힙니다. 이 결과는 시스템 전체의 비교이고, SPC는 기준선이 받지 못한 관리되는 의미 산출물까지 받으므로 이득을 컴파일 하나의 효과로 볼 수 없습니다("not a causal claim that compilation alone produced the gain, because SPC receives governed semantic artifacts that the DDL baseline does not"). 또 컴파일러를 이 벤치마크를 보면서 만들었고 6문항은 출력을 본 뒤 뺐으며, 공개 스냅숏만으로는 현재 종단 간 재현이 불가능합니다("not currently reproducible end to end"). 이 설계에서 비용은 모델링과 컴파일러를 만드는 개발 시점으로 옮겨 갑니다.

#### OntologyBench: 검증된 시맨틱 레이어의 효과

OntologyBench(HKUST, 홍콩침례대학, 2026년 12월 프리프린트)는 LLM이 만든 의미 모델이 분석 에이전트에 도움이 되는지 측정한 벤치마크입니다([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). 여기서 '온톨로지'는 OWL T-Box가 아니라, 시맨틱 레이어 정의를 도구 사이에 옮기는 공개 규격 Apache Ossie(옛 Open Semantic Interchange, 2026년 7월 Apache Incubator 입문)로 쓴 YAML 파일 세 개(키·그레인·조인·지표를 적은 시맨틱 층, 매핑 층, 개념 층)입니다([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)). 그러니 이 결과는 OWL보다 시맨틱 레이어에 대한 근거입니다.

Codex와 Claude Code 기반의 문제 풀이 에이전트 다섯 개가 데이터 단위 109개의 분석 질문 311개를 세 조건(원본 파일만 제공, 사람이 검증한 정답 모델 제공, 에이전트가 직접 만든 모델 제공)에서 풀었습니다. 정답 모델은 Claude Code의 초안을 사람이 검토해 만들었고 검토한 항목의 34.3%를 고치거나 버렸습니다.

결과는 뚜렷이 갈렸습니다. 정답 모델은 모든 에이전트의 정확도를 8.2~13.2점 올렸지만, 직접 만든 모델로는 통계적으로 유의한 향상이 한 번도 없었습니다. 조인 정밀도가 0.80에 못 미치는 모델은 오히려 정확도를 떨어뜨렸습니다. 에이전트가 그럴듯하지만 틀린 조인을 그대로 따라가 원본만으로는 맞히던 문제를 틀렸고(음의 전이), 정답 모델과의 격차 중 3분의 1 이상이 여기서 나왔습니다.

다만 이 에이전트들은 파일을 직접 탐색해 스키마를 스스로 찾는 코딩 에이전트라서 LLM이 이름만 고르는 시맨틱 레이어 사용과는 조건이 다릅니다. 동료 심사를 거치지 않은 프리프린트라는 점도 감안해야 합니다.

#### 여전히 LLM에 남는 이름 선택

시맨틱 레이어가 LLM 대신 처리하는 것은 조인과 집계이며, 겹치는 이름 중 무엇을 고를지는 여전히 남습니다. 고객 지역을 붙인 모델을 더하면 "지역별"에 사고 지역(`claim__loss_region`)과 고객 지역 차원이 모두 맞습니다. MetricFlow는 차원을 그 모델의 기본 엔티티에 묶어 `claim__` 같은 접두어로 이름을 구별합니다([dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions)). 그래도 질문의 "지역"이 어느 쪽인지는 LLM이 고릅니다. SPC도 허용된 경로가 여럿 남으면 그중 하나를 고르는 일은 플래너에 맡깁니다("the planner retains only the semantic decision of selecting among those returned alternatives").

이 판단은 정의에 적어 둘수록 줄어듭니다. Cube의 Rumiantsau & Fokeev(2026)는 "region"이 고객 지역인지 매장 지역인지, "last quarter"가 오늘 기준인지 데이터의 마지막 날짜 기준인지 같은 해석 규칙을 담은 4KB 문서를 스키마와 함께 주자 세 모델의 정확도가 17~23%p 올랐다고 보고했습니다([Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149)). LLM이 SQL을 직접 작성한 실험이고, 벤더가 질문 100개짜리 데이터셋 하나에서 측정한 결과입니다. 시맨틱 레이어에서는 같은 규칙을 차원의 `description`과 `label`에 적고, 기본값이 아닌 쪽은 이름만 봐도 구별되게 짓습니다.

이름 선택 단계에 남는 판단은 실행 결과와 떼어 따로 평가합니다. 질문마다 기대하는 지표, 차원, 기간과 기대 행동(실행, 되묻기, 거절)을 적은 이름 선택 시험 세트를 두고, 고른 이름을 실행 결과와 따로 채점합니다. GROUND(Cox Automotive, 2026)의 벤치마크가 문항마다 `required_metric`, `required_dimension`, `time_scope`, `expected_behavior`를 적습니다([Pillai, 2026](https://arxiv.org/abs/2608.26157)). 이 논문의 적대적 문항 40개에서 정의되지 않은 지표를 거절하거나 모호한 질문에 되묻는 판단은 검사기 없이 프롬프트로만 강제됐고, Claude Opus 4.8도 올바르게 되묻거나 거절한 비율이 0.86에 그쳤습니다. 같은 모델은 정의에 없는 전년 대비 증감 지표를 세 번 실행 모두 지어냈습니다. 지표의 이름이나 정의가 바뀌면 이 시험 세트를 다시 실행하고, 바뀐 정의의 승인자는 시맨틱 모델 검증의 소유자 항목이 정합니다.

#### 시맨틱 모델 검증

틀린 조인이나 지표 정의가 들어간 시맨틱 모델은 매번 같은 틀린 숫자를 냅니다. 온톨로지에 릴리스 관문이 있듯 시맨틱 모델에도 바뀔 때마다 실행하는 검사가 필요하고, dbt를 예로 들면 네 가지입니다.

- **구성 검증.** MetricFlow에는 파싱, 시맨틱, 데이터 플랫폼의 세 가지 검증이 내장돼 있습니다. 시맨틱 검증은 시맨틱 모델마다 기본 엔티티가 하나뿐인지, 지표 이름이 겹치지 않는지 같은 규칙을 보고, 데이터 플랫폼 검증은 정의한 열과 테이블이 있고 생성된 SQL이 실행되는지 웨어하우스에서 확인합니다. `dbt sl validate`(오픈 소스는 `mf validate-configs`)로 실행하며 CI에도 넣을 수 있습니다([dbt, Validations](https://docs.getdbt.com/docs/build/validation)).
- **데이터 테스트.** dbt의 데이터 테스트는 조건을 어기는 행을 찾는 SELECT 문이고, 한 행도 나오지 않으면 통과합니다. 기본 제공되는 `unique`, `not_null`, `accepted_values`, `relationships`로 그레인과 조인 키를 지킵니다([dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests)). 예제에서 `claim.claim_id`에 `unique`를 걸면 `payment`에서 `claim`으로 가는 조인이 지급 행을 불리지 않는다는 가정이 검사되고, `payment.claim_id`에 `relationships`를 걸면 없는 청구를 가리키는 지급이 드러납니다.
- **재무 수치와의 대사(reconciliation).** 분기별 `total_paid_amount`를 재무가 결산한 지급 보험금과 비교해 허용 오차를 넘는 분기를 돌려주는 단일 테스트(singular test)로 두기를 권합니다. 정의를 다른 도구로 옮길 때도 같은 질의를 양쪽에서 실행해 맞춰 봅니다. Snowflake의 안내서(미리 보기 기능, OSI 0.1.1 기준)에서는 물리 테이블에 바로 묶은 TPC-H 모델을 dbt MetricFlow로 보냈다가 다시 들여오자 엔티티 이름이 맞지 않아 관계 네 개가 모두 사라졌고, 키 이름을 맞춘 인터페이스 뷰 위에 묶자 모두 살아남았습니다([Snowflake, Getting Started with Apache OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi)).
- **소유자.** dbt의 그룹(group)은 모델과 지표를 묶고 반드시 소유자(이름이나 이메일)를 지정해야 합니다([dbt, Groups](https://docs.getdbt.com/docs/build/groups)). 지표마다 소유자를 정해 두면 "지급 보험금 합계"의 정의를 바꾸는 PR을 누가 승인할지 분명해집니다. 온톨로지의 사람 관문에 해당합니다.

이처럼 경로 A 안에서도 계산 모델(`total_paid_amount`는 있는 행만 합산)과 개념 모델(OBDA는 치역 공리로 마스터 누락 계약까지 반환하고 미매핑 개념에는 빈 결과 반환)은 닫힌 세계와 열린 세계의 차이를 그대로 드러냅니다.

### 정확도를 지키는 다섯 장치

세 방식에서 정확도를 지키는 장치를 모으면 다섯 가지입니다. A-1과 A-2에는 빠진 장치가 있고, 빠진 장치가 하던 일은 LLM의 판단으로 남습니다.

| 장치 | A-1 OBDA | A-2 text-to-SQL·SPARQL | A-3 시맨틱 레이어 |
|---|---|---|---|
| 조인을 모델에서 가져옴 | 매핑이 속성을 조인으로 바꿉니다. 어느 속성을 이을지는 LLM이 작성합니다 | SPARQL이면 A-1과 같고, SQL이면 LLM이 조인을 작성합니다 | 엔티티 선언(MetricFlow), 선언된 엣지(SPC) |
| 지표를 생성하지 않고 컴파일 | 없음 | 없음 | 정의가 한 곳에만 있습니다 |
| 원본 저장소의 모든 행에서 실행 | 있음 | 있음 | 있음 |
| 실행 전 검사 | 없음 | OBQC의 정의역·치역 규칙 | 구성 검증, SPC의 정적 검사기 |
| 답하지 못하면 거절 | 없음 | OBQC의 '모름' | 모델 범위 밖 질문의 오류, SPC의 거절 |

거절은 실행은 되지만 틀린 답이 나가는 것을 막아 주므로 평가할 때도 정답, 오답, 거절을 따로 셉니다. AWS 구성 요소들이 이 다섯 장치를 실제로 어디까지 구현했고 어느 단계에 빈틈이 남는지는 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서 공식 문서와 코드로 확인합니다.

다섯 장치는 의미 모델이 검증돼 있어야 효과가 있고, 그 검증은 시맨틱 모델 검증 같은 관문이 맡습니다.

## 7. 미리 계산해 두는 인덱스로 갈리는 네 가지 GraphRAG

Microsoft GraphRAG, LightRAG, HippoRAG, RAPTOR는 모두 문서에서 LLM으로 인덱스를 미리 만들어 두고 질의할 때 꺼내 씁니다. 네 인덱스는 모두 LLM이 만든 검증되지 않은 추출이라 다시 구축하면 같은 인덱스가 나온다는 보장이 없습니다. 그래프 검색에서는 LLM이 작성한 답 자체가 최종 결과라서 네 방법 모두 질의 시점 경계가 답변을 작성한 뒤에 있습니다. 방법마다 다른 것은 무엇을 미리 만들어 두는지, 그리고 검색 단계에서 LLM이 몇 번 판단하는지입니다. 이 두 가지에 따라 질의 한 번의 검색 범위와 비용이 달라지고 잘 맞는 질문 유형도 달라집니다.

Microsoft GraphRAG의 전역 검색은 큰 말뭉치의 전체 요약에, HippoRAG 2는 여러 문서를 거쳐야 닿는 관계의 후보 찾기에, LightRAG는 자주 갱신되는 말뭉치에서 구체적 질문과 주제 질문이 섞일 때, RAPTOR는 긴 문서 하나에서 세부와 흐름을 함께 물을 때 맞습니다. 네 방법 모두 집계 질문에는 맞지 않습니다. 이 판단은 방법의 구조에서 끌어낸 추론이고, 보험 예제로 네 방법을 직접 실행해 비교하지는 않았습니다. 보험 예제의 Q2와 Q4에 어떻게 대입되는지는 장 끝에서 살펴봅니다.

여기서는 검색 단위나 검색 경로를 그래프에서 얻는 RAG를 통틀어 GraphRAG라고 부릅니다. RAPTOR는 그래프가 아닌 트리를 쓰지만 미리 요약해 두는 인덱스라는 점이 같아서 함께 다룹니다. 여기서 다루지 않는 방법은 두 서베이에서 찾아볼 수 있습니다. [Peng et al.(Peking University·Zhejiang University·Ant Group, 2024)](https://arxiv.org/abs/2408.08921)은 GraphRAG를 그래프 인덱싱, 그래프 기반 검색, 그래프 강화 생성의 세 단계로, [Han et al.(Michigan State University 외, 2025)](https://arxiv.org/abs/2501.00309)은 질의 처리기, 검색기, 정리기, 생성기, 데이터 소스의 다섯 구성 요소로 나눠 정리합니다.

### Microsoft GraphRAG의 커뮤니티 보고서

Microsoft GraphRAG([Edge et al., Microsoft Research, 2024](https://arxiv.org/abs/2404.16130))는 '이 데이터셋의 주요 주제는 무엇인가' 같은 전역 질문에 답하려고 인덱싱 시점에 커뮤니티마다 LLM으로 보고서를 작성합니다. 원문 전체를 map-reduce(조각마다 부분 답을 만든 뒤 하나로 합치는 방식)로 요약하면 질문마다 원문 토큰을 모두 읽어야 하고, 벡터 검색은 일부 조각만 가져옵니다. 커뮤니티 보고서는 원문을 층별로 미리 압축해 두므로 질의 때는 보고서만 읽으면 됩니다. 저장소는 2026년 8월부터 유지보수 모드여서 새 기능을 받지 않습니다([Microsoft GraphRAG README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md)).

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Microsoft GraphRAG의 인덱싱(왼쪽·보라색)과 질의(오른쪽·초록색) 파이프라인. 원문 청크에서 엔티티·관계와 요약을 뽑고 커뮤니티 탐지로 계층 요약 보고서를 미리 만든 뒤, 질의 시점에 보고서에서 부분 답을 모아 전역 답을 합성합니다">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG 논문 Figure 1 파이프라인 도식. Indexing Time은 Source Documents에서 Text Chunks, Element Instances, Element Summaries를 거쳐 community detection으로 Graph Communities와 Community Summaries를 생성한다. Query Time은 미리 만든 Community Summaries에서 질의 중심 요약(query-focused summarization)으로 Community Answers를 만들고 다시 합쳐 Global Answer를 생성한다." />
</a>

*그림: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)(2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

#### 추출에서 보고서까지 이어지는 인덱싱

1. 문서를 텍스트 단위(TextUnit)로 자릅니다. 논문 실험은 600토큰에 100토큰 겹침을 썼고, GPT-4는 600토큰 청크에서 2,400토큰 청크보다 엔티티 참조를 거의 두 배 뽑았습니다.
2. 청크마다 LLM이 엔티티(이름, 유형, 설명)와 관계(출발, 도착, 설명, 강도)를 한 프롬프트로 뽑습니다.
3. 글리닝(gleaning)으로 빠뜨린 것을 다시 뽑습니다. LLM에 놓친 엔티티가 있는지 예/아니오로 묻고 '예'면 추출을 이어 가게 합니다.
4. 같은 이름과 유형의 엔티티를 하나로 합칩니다. 엔티티 해소에서 가장 단순한 방식인 문자열 정확 일치입니다. 같은 관계가 몇 번 나왔는지가 간선 가중치가 됩니다.
5. 엔티티와 관계마다 모인 설명 목록을 LLM이 하나로 요약합니다.
6. 계층 Leiden(내부 연결이 촘촘한 노드 묶음을 찾는 군집 알고리즘)으로 하위 커뮤니티를 재귀적으로 찾습니다. 각 층은 서로 겹치지 않고 전체를 덮는 분할입니다. 논문은 이 층을 C0부터 C3까지 부릅니다. C0는 커뮤니티가 가장 적은 뿌리 층이고, C3는 가장 잘게 나눈 층입니다.
7. 커뮤니티마다 LLM이 보고서를 아래층부터 작성합니다. 위층 보고서는 원소 요약이 토큰 한도를 넘으면 하위 커뮤니티의 보고서로 대신합니다. 보고서에는 제목, 요약, 0~10점 영향도와 세부 발견이 들어갑니다.
8. 엔티티 설명, 텍스트 단위, 보고서를 임베딩합니다.

#### 전역, 지역, DRIFT 검색

전역 검색(global search)은 논문의 방법입니다. 한 층을 골라 그 층의 커뮤니티 보고서를 무작위로 섞고 정해진 토큰 크기의 묶음으로 나눕니다. 관련 정보가 한 묶음에 몰려 잘리지 않게 하려고 섞습니다. map 단계에서 묶음마다 LLM이 중간 답과 0~100점의 도움 점수를 내고 0점은 버립니다. reduce 단계에서 남은 중간 답을 점수 내림차순으로 토큰 한도까지 채우고 최종 답을 작성합니다. reduce에 넘어갈 내용을 map 단계의 LLM이 정하므로 검색 단계에서 LLM이 묶음 수만큼 판단합니다.

map 호출 수는 고른 층의 보고서 분량에 비례하므로 층 선택이 비용을 정합니다. 논문의 Podcast 말뭉치(약 100만 토큰)에서 한 질의의 문맥 토큰은 C0 26,657개, C3 746,100개였고 원문 전체 map-reduce는 1,014,611개였습니다. 8,000토큰 묶음으로 단순히 나누면 C0는 map 4번, C3는 94번입니다.

지역 검색(local search)은 엔티티에서 출발합니다. 질의를 엔티티 설명 임베딩과 비교해 상위 엔티티를 고르고 거기서 텍스트 단위, 커뮤니티 보고서, 이웃 엔티티, 관계로 넓힌 뒤 정해진 문맥 크기에 맞춰 자릅니다. 검색은 임베딩 비교와 그래프 탐색만으로 결정적으로 이뤄지므로 LLM은 답을 작성할 때 한 번만 부릅니다.

DRIFT 검색([Microsoft Research의 DRIFT 소개](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/), 2024)은 커뮤니티 보고서로 첫 답과 후속 질문을 만들고 후속 질문마다 지역 검색을 반복해 합칩니다. 그래서 검색 단계의 LLM 판단과 호출이 지역 검색보다 훨씬 많습니다.

#### 질의 비용을 줄이는 변형

동적 커뮤니티 선택(2024년 11월)은 전역 검색 앞에 거르는 단계를 둡니다([Microsoft Research의 동적 커뮤니티 선택 소개](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/)). 뿌리 층부터 LLM이 보고서의 관련도를 0~5점으로 매기고, 관련 없는 보고서는 하위 커뮤니티와 함께 뺍니다. AP 기사의 전역 질문 50개에서 1층(C1) 고정 전역 검색보다 비용이 77% 줄었고, 포괄성·다양성·유용성 승률은 49.5%, 46.0%, 48.0%로 비슷했습니다. 거르는 판단도 LLM이 하므로 어떤 보고서가 검색 결과에 들어갈지를 LLM이 정한다는 점은 같습니다.

LazyGraphRAG(2024년 11월)는 비용을 인덱싱에서 질의로 옮깁니다([Microsoft Research의 LazyGraphRAG 소개](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)). 인덱싱은 LLM 없이 명사구 동시 출현 그래프와 계층 커뮤니티를 만들므로 구축 시점 경계가 없고, 질의 때 LLM이 예산 안에서 관련성을 검사하며 하위 커뮤니티로 내려가 map-reduce로 답합니다. Microsoft는 LLM 판정자 승률을 근거로 전역 질문에서 훨씬 적은 질의 비용으로 비슷한 품질을 낸다고 주장하지만 2026-12-14 기준 오픈소스로 나오지 않아 재현할 수 없습니다([GraphRAG 이슈 #1512](https://github.com/microsoft/graphrag/issues/1512)).

#### 평가: 사실 검색을 뺀 질문

논문의 평가 말뭉치는 Podcast(약 100만 토큰)와 News(MultiHop-RAG 말뭉치, 약 170만 토큰)입니다. 질문은 데이터셋마다 LLM이 생성한 125개이고, 처음부터 단순 사실 검색이 필요 없도록 만들게 했습니다. 정답 없이 LLM 판정자가 두 답을 비교해 포괄성, 다양성, 유용성(empowerment)과 대조 기준인 직접성(directness)을 매겼습니다. 전역 검색은 벡터 RAG에 포괄성 승률 72~83%(Podcast), 72~80%(News)로 앞섰고, 직접성은 모든 비교에서 벡터 RAG가 가장 높았습니다. 원문 map-reduce와 비교하면 LLM 판정 승률에서는 중간·하위 층 보고서가 포괄성 57%(Podcast), 64%(News)로 조금 앞섰지만 답변을 개별 사실 주장(claim) 문장으로 쪼개 대조하는 지표에서는 유의한 차이가 없었습니다. C0는 문맥 토큰을 97% 넘게 덜 썼습니다. 전역 검색의 이점은 주로 원문을 다 읽는 것보다 싸다는 데 있고, 품질 이득은 LLM 판정에서만 작게 나타났습니다.

### LightRAG의 두 층 키워드 검색

LightRAG([HKU·BUPT, 2024](https://arxiv.org/abs/2410.05779))는 커뮤니티를 만들지 않습니다. 커뮤니티 구조는 문서가 늘 때마다 다시 계산해야 하고, 전역 검색은 보고서 수백 개를 읽느라 LLM을 수백 번 부르기 때문입니다(LightRAG 논문의 Legal 데이터 비교). LightRAG는 엔티티와 관계 자체에 검색용 키와 값을 붙여 두고 질문에서 뽑은 키워드로 바로 찾습니다.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: LightRAG 공식 아키텍처(Figure 1). 왼쪽 인덱싱 단계에서 엔티티·관계 추출과 LLM 키-값 프로파일링·중복 제거로 인덱스 그래프를 만들고, 오른쪽 질의 단계에서 저수준·고수준 키워드로 엔티티·관계와 원문 청크를 함께 검색합니다">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG 논문 Figure 1 아키텍처 도식. 왼쪽 Graph-based Text Indexing에서는 원문에서 Deduplication, LLM Profiling, Entity & Rel Extraction을 거쳐 엔티티 프로필과 관계 프로필(키워드·설명·원문 청크 ID 포함)이 달린 Index Graph를 만든다. 오른쪽 Dual-level Retrieval Paradigm에서는 Query + LLM이 Low-level Keys와 High-level Keys를 뽑아 Entities, Relations, Original Text를 회수해 최종 컨텍스트를 구성한다." />
</a>

*그림: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)(2024), Figure 1([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)). [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

인덱싱은 청크마다 LLM이 엔티티와 관계를 뽑고 엔티티와 관계마다 LLM으로 키-값 프로필을 만든 뒤 같은 엔티티와 관계를 합치는 세 단계입니다. 엔티티의 키는 이름 하나이고, 관계에는 추출 프롬프트가 매긴 고수준 키워드까지 키가 여러 개 붙습니다. 엔티티·관계·청크는 각각 벡터 저장소에 들어갑니다.

질의 때는 LLM 호출 한 번으로 질문에서 저수준 키워드(구체적인 엔티티)와 고수준 키워드(주제)를 뽑습니다. 저수준 키워드는 엔티티 벡터와, 고수준 키워드는 관계 벡터와 맞춰 노드와 간선을 찾고 찾은 노드와 간선의 양 끝점에 붙은 1홉 이웃까지 넓힙니다. 이 프로필과 원문 발췌를 이어 붙여 LLM이 한 번 답합니다. 검색 단계의 LLM 판단은 키워드 추출 한 번이고 그 뒤의 검색은 결정적입니다.

LightRAG 논문이 가장 크게 내세우는 장점은 증분 갱신(incremental update)입니다. 새 문서를 같은 단계로 인덱싱해 노드 집합과 간선 집합의 합집합을 취하므로 전체를 다시 계산하지 않습니다. 다만 한 엔티티나 관계에 설명이 쌓이면 LLM이 설명을 다시 요약해 합칩니다([LightRAG 병합 코드](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py)). 문서를 넣을 때마다 이미 인덱싱한 지식의 설명문도 확률적으로 바뀌므로 같은 문서를 같은 순서로 다시 넣어도 같은 그래프가 나온다는 보장이 없습니다.

평가는 UltraDomain의 Agriculture, CS, Legal, Mix 네 세트에서 세트마다 생성한 전역 질문 125개로 했습니다. 정답 없이 GPT-4o-mini가 답도 만들고 판정도 했습니다. Microsoft GraphRAG와의 종합 승률은 54.8%, 52.0%, 52.8%, 49.6%로 거의 비겼고 Mix에서는 졌습니다.

### HippoRAG 1·2의 PPR 문단 순위

멀티홉 질문에서는 두 번째 단계의 근거 문단이 질문과 닮지 않아 벡터 검색에 잘 걸리지 않습니다. IRCoT(검색과 단계별 추론을 번갈아 하며 다음 검색어를 LLM이 정하는 방법)처럼 하면 LLM을 여러 번 불러야 합니다. HippoRAG([Ohio State University, NeurIPS 2024](https://arxiv.org/abs/2405.14831))는 스키마 없는 그래프를 미리 만들어 두고 질의 때는 질문의 엔티티에서 개인화 PageRank(Personalized PageRank, PPR: 시드 노드에서 무작위 보행으로 그래프에 관련도를 퍼뜨리는 점수)를 한 번 실행해 문단 점수를 얻습니다.

HippoRAG 1의 인덱싱은 문단마다 LLM을 두 번 부릅니다. 먼저 NER(named entity recognition, 개체명 인식: 문장에서 사람·조직·장소 같은 고유명사를 찾는 일)로 고유명사를 뽑고 그 결과를 넣어 개방형 정보 추출(OpenIE)로 트리플을 뽑습니다. 명사구가 노드, 관계가 간선입니다. 임베딩이 아주 비슷한 구절 사이에는 동의어 간선을 더하고 구절이 문단에 나온 횟수를 담은 '구절 수 × 문단 수' 크기의 행렬 $$\mathbf{C}$$를 만듭니다.

질의 때는 질문에서 NER로 엔티티를 뽑아 가장 비슷한 노드에 연결하고 그 노드들에 같은 질량을 둔 재시작 벡터를 만듭니다. 질량에는 노드 특이성(node specificity)을 곱합니다. $$D_i$$를 노드 $$i$$가 추출된 문단의 집합이라 할 때

$$s_i = \lvert D_i \rvert^{-1}$$

입니다. 많은 문단에 나오는 구절일수록 시드 가중치가 작아지는 국소적인 IDF입니다. 재시작 확률 0.5로 PPR을 실행해 노드 점수 $$\vec{n}'$$를 얻고 $$\vec{d} = \vec{n}'\mathbf{C}$$로 문단 점수를 계산해 상위 5개를 답변 생성 LLM(reader LLM)에 넘깁니다. 검색 단계의 LLM 판단은 질문의 NER 한 번이고 순위는 PPR이 결정적으로 매깁니다.

HippoRAG 2([Ohio State University, ICML 2025](https://arxiv.org/abs/2502.14802))는 세 곳을 바꿨습니다. 첫째, 문단마다 문단 노드를 만들고 그 문단에서 뽑은 구절과 'contains' 간선으로 잇습니다. 둘째, 질문의 NER 대신 질문 전체를 임베딩해 트리플 상위 5개를 찾습니다(query-to-triple). 셋째, 인지 기억(recognition memory)이라 부르는 LLM 호출 한 번으로 그 트리플 가운데 관련 있는 것만 남기고, 하나도 남지 않으면 그래프를 건너뛰고 밀집 검색 결과를 돌려줍니다. 시드는 남은 트리플에 나온 구절 노드와 모든 문단 노드입니다.

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: HippoRAG 2 공식 방법론 도식. 오프라인 인덱싱에서 OpenIE 트리플·동의어 간선·문단 노드를 통합하고, 온라인 질의에서 트리플·문단 검색 뒤 인지 기억(recognition memory) 필터와 시드 가중치 부여, PPR 그래프 탐색을 거쳐 답을 생성합니다">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 공식 방법론 도식. 상단 Offline Indexing은 Passages에서 OpenIE by LLM으로 Triples를 뽑고 임베딩 동의어 탐지로 Knowledge Graph를 만든 뒤 문단 노드(Passage Node)와 Context Edge로 통합한다. 하단 Online Retrieval & QA는 Query로 Ranked Passages와 Ranked Triples를 찾고, Recognition memory로 트리플을 거른 뒤 시드 가중치를 부여해 PPR graph search를 돌려 선택된 문단으로 Answer를 생성한다." />
</a>

*그림: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802)(ICML 2025)([OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG)). [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

$$\hat{\sigma}$$를 질문과의 임베딩 유사도라 하면 구절 $$p$$는 자기를 포함한 남은 트리플 $$T'_p$$의 평균 점수를, 문단 $$d$$는 유사도에 가중치 0.05를 곱한 점수를 받습니다.

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

그 뒤 구절과 문단 노드 전체에서 PPR을 실행하고 문단 노드의 점수로 바로 순위를 매깁니다. 검색 단계의 LLM 판단은 트리플 필터 한 번입니다.

GPT-3.5-turbo로 MuSiQue, 2WikiMultiHopQA, HotpotQA 각 1,000문항으로 평가했을 때 ColBERTv2를 검색기로 쓴 HippoRAG 1의 평균 R@5(정답 근거 문단 가운데 상위 5개 검색 결과에 든 비율)가 72.9로 ColBERTv2의 65.6보다 높았습니다. PPR 없이 질의 노드만 쓰면 56.2로 떨어졌습니다. 오류 100건 가운데 NER이 48%, OpenIE가 28%, PPR이 24%였습니다.

HippoRAG 2는 추출, 필터, QA를 모두 Llama-3.3-70B-Instruct로, 검색기를 NV-Embed-v2로 맞추고 기준 방법도 같은 조건으로 다시 실행했습니다. 평균 QA F1은 59.8로 NV-Embed-v2의 57.0보다 높았습니다. 자체 절제 실험에서 인지 기억 필터의 몫은 Recall@5 0.7점이었고, query-to-triple을 질의 노드 연결로 바꾸거나 문단 노드를 빼면 크게 떨어졌으므로 이득은 대부분 트리플 단위 연결과 문단 노드에서 나옵니다. 요약이나 커뮤니티가 없어서 전체 요약 질문에는 강하지 않습니다. NarrativeQA F1은 25.9로 NV-Embed-v2의 25.7과 같은 수준이었습니다.

### RAPTOR의 요약 트리

긴 문서 하나에 대한 질문은 세부 사실과 문서 전체의 흐름을 함께 요구할 때가 많습니다. 상위 k개 청크 검색은 짧고 연속된 조각만 돌려줍니다. RAPTOR([Stanford University, ICLR 2024](https://arxiv.org/abs/2401.18059))는 청크를 재귀적으로 묶어 요약한 트리를 만들고 질의 때 어느 층의 노드든 꺼냅니다.

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: RAPTOR의 재귀 요약 트리 구조. 원문 청크를 임베딩·군집화해 LLM으로 요약 노드를 만들고, 같은 과정을 반복해 뿌리 층까지 쌓은 뒤 모든 층의 노드를 함께 검색합니다">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR 논문 Figure 1 도식. 왼쪽은 Leaf layer부터 Root layer까지 쌓인 요약 트리, 가운데는 Text chunks를 군집화(Clustering)하고 LLM으로 요약(Summarization)해 상위 층 노드를 만드는 과정, 오른쪽은 요약 노드 하나에 담긴 인덱스 번호, 자식 노드 ID, 요약 텍스트, 텍스트 임베딩을 보여 준다." />
</a>

*그림: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)(ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

인덱싱은 약 100토큰 청크를 SBERT(문장 단위 임베딩 모델 Sentence-BERT)로 임베딩하는 데서 시작합니다. 군집은 UMAP(고차원 벡터를 저차원으로 줄이는 비선형 차원 축소)으로 차원을 줄인 뒤 가우스 혼합 모델(GMM, 데이터를 정규분포 여러 개의 합으로 보고 점마다 각 분포에 속할 확률을 주는 모델)로 연성 군집(soft clustering)하는 방식이라 한 청크가 여러 군집에 들어갈 수 있습니다. 군집마다 gpt-3.5-turbo로 요약하고 요약을 다시 임베딩해 군집이 더 이상 안 될 때까지 반복합니다.

검색은 모든 층의 노드를 한 집합으로 펼쳐 질문과의 코사인 유사도로 순위를 매기고 토큰 예산이 찰 때까지 담는 접힌 트리(collapsed tree) 방식이 더 나았습니다. 검색에는 LLM 호출이 없어서 Microsoft GraphRAG 지역 검색처럼 LLM은 답을 작성할 때 한 번만 부릅니다.

널리 인용되는 'QuALITY에서 절대 정확도 20% 향상'은 GPT-4를 답변 생성 모델(reader)로 쓴 RAPTOR(테스트 82.6%)를 DeBERTaV3-large 기반의 이전 최고 시스템 CoLISA(62.3%)와 비교한 값입니다. 생성 모델의 세대가 다르므로 차이의 대부분은 생성 모델 자체에서 왔다고 봅니다(글쓴이의 해석). 같은 GPT-3 생성 모델로 비교하면 RAPTOR 62.4%, DPR 60.4%, BM25 57.3%입니다. 평가한 세 데이터셋은 모두 문서 한 편에 대한 질문이고 층별 분석에서는 이야기마다 트리를 따로 만들었습니다. 여러 문서를 섞은 말뭉치에서의 동작은 이 논문에서 검증되지 않았습니다.

### 네 방법이 공유하는 기반 기술과 구조적 한계

네 방법은 군집 알고리즘, 확산 점수, 질의 중심 요약, 그래프의 텍스트 직렬화라는 오래된 기술 위에 있고 이 기술들의 한계는 방법을 바꿔도 남습니다.

#### Leiden 군집과 해상도 한계

커뮤니티 탐지(community detection)는 그래프를 안쪽 연결이 촘촘한 노드 묶음으로 나누는 일입니다. 가장 널리 쓰는 품질 함수인 모듈러리티(modularity)는 묶음 안의 간선이 무작위 그래프에서 기대되는 수보다 얼마나 많은지를 측정합니다.

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

$$A_{ij}$$는 노드 $$i$$와 $$j$$ 사이의 간선 가중치, $$k_i$$는 노드 $$i$$의 차수, $$m$$은 전체 간선 수이고 $$\delta(c_i, c_j)$$는 두 노드가 같은 커뮤니티에 있을 때 1입니다. $$\gamma$$는 해상도 매개변수로, 클수록 커뮤니티가 많고 작아집니다. $$Q$$를 탐욕적으로 올리는 Louvain([Université catholique de Louvain, 2008](https://arxiv.org/abs/0803.0476))은 내부 연결이 끊긴 커뮤니티를 만들 수 있습니다. Leiden([Leiden University CWTS, 2019](https://arxiv.org/abs/1810.08473))은 병합을 각 커뮤니티 안에서만 허용하는 정제(refinement) 단계를 넣어 모든 커뮤니티가 연결돼 있음을 증명합니다. Microsoft GraphRAG는 $$\gamma = 1$$(표준 모듈러리티)로 계층 Leiden을 실행합니다([Microsoft GraphRAG 계층 Leiden 코드](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26)).

모듈러리티를 최대로 하는 분할은 작은 커뮤니티를 큰 커뮤니티에 합쳐 버리는 해상도 한계(resolution limit)가 있어서([Fortunato & Barthélemy, PNAS, 2007](https://doi.org/10.1073/pnas.0605965104)) 메모 몇 건에만 나오는 드문 수법이 큰 커뮤니티의 보고서에 묻힐 수 있습니다. Microsoft GraphRAG는 노드가 10개를 넘는 커뮤니티를 다음 층에서 다시 나누므로(`max_cluster_size=10` 기본값) 이 문제는 주로 위쪽 층에서 생깁니다(추정).

#### 개인화 PageRank

개인화 PageRank(PPR)는 간선을 따라 이동하다가 일정 확률로 시드 노드로 돌아가는 무작위 보행의 정상 분포입니다. [Haveliwala 등(Stanford University, 2003)](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf)의 표기로 점수 벡터 $$\mathbf{x}$$는 아래 식을 만족합니다.

$$\mathbf{x} = c\,P^{\top}\mathbf{x} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

$$P$$는 행마다 합이 1인 전이 행렬이고, $$\mathbf{v}$$는 시드 노드에만 질량을 둔 재시작 벡터(personalization vector)이며 $$1-c$$가 재시작 확률입니다. 시드가 하나여도 여러 홉 떨어진 노드까지 점수가 퍼지므로 LLM을 반복해서 부르지 않고 선형 연립방정식 하나로 멀티홉 관련도를 얻습니다. 대신 간선이 많은 허브 노드에 점수가 몰립니다. HippoRAG는 이를 노드 특이성으로 누르고 재시작 확률을 0.5로 둡니다.

#### 전역 질문과 질의 중심 요약

질의 중심 요약(query-focused summarization, QFS)은 질문 하나에 맞춰 여러 문서를 하나의 답으로 합성하는 과제입니다. [Edge et al.(Microsoft Research, 2024)](https://arxiv.org/abs/2404.16130)은 '이 데이터셋의 주요 주제는 무엇인가' 같은 전역 질문을 검색 과제가 아닌 QFS 과제로 봅니다. 상위 k개 청크만 꺼내는 검색으로는 말뭉치 전체에 흩어진 신호를 모을 수 없고, 원문 전체를 매번 요약하기에는 너무 비쌉니다. 그래서 요약을 인덱싱 시점에 미리 작성해 두는 설계가 나왔습니다.

#### 그래프를 글로 옮기는 방식과 정확도

GraphRAG는 엔티티, 관계, 보고서를 마지막에 텍스트로 직렬화해 LLM에 넘깁니다. [Talk like a Graph(Google Research, 2023)](https://arxiv.org/abs/2310.04560)는 그래프를 토큰으로 바꾸는 인코딩 함수 $$g(G)$$를 바꾸는 것만으로 과제에 따라 성능이 4.8%에서 61.8%까지 향상된다고 보고했습니다. 개수를 세는 과제는 zero-shot에서 어떤 인코딩으로도 25%를 넘지 못했습니다. PaLM 62B zero-shot에서 인코딩 아홉 가지의 평균이 노드 개수 21.7%, 간선 개수 12.4%였습니다. few-shot에서는 한 인코딩의 노드 개수가 51.2%까지 올랐지만 간선 개수는 평균 12.0%에 머물렀습니다. 그래프를 프롬프트에 넣어도 LLM은 노드와 간선을 정확히 세지 못합니다. 그래프 검색이 집계 질문에 약할 수 있다고 보는 간접 근거 가운데 하나입니다.

### 네 방법의 경계와 맞는 질문 유형

| 방법 | 미리 만드는 것 | 검색 단계의 LLM 판단 | 질의당 LLM 호출 | 맞는 질문 유형 | 비용(MuSiQue 1.1만 문단) |
|---|---|---|---|---|---|
| Microsoft GraphRAG | LLM 추출 그래프, 계층 Leiden 커뮤니티와 층별 보고서 | 전역: 묶음마다 map 단계의 판단. 지역: 없음 | 지역 1회, 전역은 층 크기에 비례하는 map과 reduce 1회 | 전체 요약(전역), 특정 엔티티 주변의 관계(지역) | 입력 1억 1,550만 토큰, 인덱싱 277분, 질의당 10.7초 |
| LightRAG | LLM 추출 그래프와 키-값 프로필, 엔티티·관계·청크 벡터 | 키워드 추출 1회 | 2회 | 구체적 질문과 주제 질문이 섞인 경우 | 입력 6,850만 토큰, 235분, 13.3초 |
| HippoRAG 2 | OpenIE 구절 그래프와 문단 노드 | 트리플 필터 1회. 순위는 PPR | 2회 | 관계(멀티홉) 후보 찾기, 단순 사실 질문 | 입력 920만 토큰, 99.5분, 1.2초 |
| RAPTOR | 재귀 요약 트리 | 없음 | 1회 | 긴 문서 하나의 세부와 흐름 | 입력 170만 토큰, 100.5분, 0.6초 |

네 방법 모두 집계와 규칙 판정에는 맞지 않습니다. 그래프와 요약 어디에도 조건 필터와 계산이 없고 마지막 판단은 LLM이 문맥을 읽고 합니다. 비용 열은 HippoRAG 2 연구진이 Llama-3.3-70B-Instruct로 MuSiQue 1.1만 문단에서 직접 측정한 값입니다([Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)). 이 실험은 Microsoft GraphRAG와 LightRAG를 Local 모드로 실행했으므로 다른 연구의 비용과 섞어 비교하지 않습니다.

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 네 GraphRAG 방법이 같은 보험 메모 그래프에서 질의 한 번으로 가져오는 범위와 LLM 호출 수. 한 층의 보고서를 모두 읽는 것은 전역 검색뿐이고, HippoRAG 2는 모든 문단을 작은 가중치(0.05)의 시드로 함께 넣고, 점수가 있는 메모도 상위 5개 밖이면 잘라 냅니다">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="네 칸 비교도로, 같은 보험 메모 그래프에서 Microsoft GraphRAG(전역과 지역), LightRAG, HippoRAG 2, RAPTOR가 질의 한 번에 가져오는 노드와 문단은 색으로, 가져오지 않는 것은 회색으로 표시한다. HippoRAG 2 칸에서는 두 이름의 구절 시드와 함께 모든 문단이 가중치 0.05의 시드로 들어가고, 점수가 0이 아닌 메모도 상위 5개 밖이면 잘린다. 칸마다 아래에 인덱싱 LLM 호출(LightRAG는 청크 추출, 엔티티·관계 프로필, 병합 요약)과 질의당 LLM 호출이 적혀 있다." />
</a>

### 보험 예제: 순위와 집합의 차이

보험 예제의 Q2와 Q4에 그래프 검색을 대입해 보면, 순위를 돌려주는 검색과 빠짐없는 집합을 구하는 질의의 차이가 분명히 드러납니다.

#### Q2의 메모 경로: 엔티티 연결과 PPR 순위

테이블에 기록된 Q2 조건은 매핑으로 구축한 지식 그래프(`graph/mapped`)에서 정확히 풀립니다. 메모에만 정비업체 연결이 남은 9건은 앞에서 본 `claim_shop_link` → `graph/extracted` 경로로 조회할 수 있고, 그 결과는 출처가 붙은 검증되지 않은 추출로 돌아옵니다.

반면 코드나 정확한 업체명이 없어서 여러 문서를 뒤져야 하는 연결에는 그래프 검색을 씁니다. HippoRAG 2라면 질문 임베딩으로 두 이름이 들어간 트리플을 찾고 그 구절을 시드로 PPR을 실행해 두 구절에 함께 닿는 메모를 순위의 위로 올립니다.

아래는 설명용으로 만든 작은 예입니다. 구절 노드는 대성모터스 7호점(S), 김주원 손해사정인(K), 견인 기사(T)이고 메모 네 건(M1~M4)이 문단 노드입니다. 간선은 메모가 구절을 포함하는 관계 여섯 개로, M1–T, M1–S, M2–S, M2–K, M3–K, M4–T입니다. 간선은 방향이 없고 각 걸음에서 이웃 가운데 하나를 같은 확률로 고릅니다. 매 걸음 0.5의 확률로 시드로 돌아가며 시드 S와 K에 질량을 0.5씩 둡니다. 문단 노드의 시드 가중치와 노드 특이성은 빼고 Haveliwala 등의 식을 일곱 노드에 대해 풀었습니다. 점수의 합은 1이고, 문단 밖의 질량은 구절 노드(S 0.311, K 0.332, T 0.024)에 있습니다.

| 문단 | 포함한 구절 | PPR 점수 |
|---|---|---|
| M2 "대성모터스 7호점 입고 차량, 김주원 손해사정인 현장 확인" | S, K | 0.161 |
| M1 "견인 기사가 차량을 대성모터스 7호점으로 안내" | T, S | 0.084 |
| M3 "김주원 손해사정인, 부품 단가 재확인 요청" | K | 0.083 |
| M4 "견인 기사 도착 지연" | T | 0.006 |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 설명용으로 만든 구절-문단 그래프의 PPR 점수(S 대성모터스 7호점, K 김주원 손해사정인, T 견인 기사). 두 시드에 모두 닿는 M2가 가장 높고, 시드에서 세 홉 떨어진 M4도 점수가 0은 아닙니다">
  <img src="/assets/images/ppr-example.png" alt="구절 노드 S, K, T와 메모 문단 M1~M4를 간선 여섯 개로 이은 이분 그래프로, S와 K가 재시작 확률 0.5의 시드로 표시돼 있다. 문단마다 PPR 점수(M2 0.161, M1 0.084, M3 0.083, M4 0.006)가 적혀 있고, PPR은 완전한 집합이 아니라 순위를 돌려준다는 설명 상자가 붙어 있다." />
</a>

두 시드에 모두 닿는 M2가 1위이고 시드 하나에만 닿는 M1과 M3이 비슷한 점수로 뒤따릅니다. 시드에서 세 홉 떨어진 M4도 점수가 0은 아닙니다. Q2가 요구하는 것은 조건을 만족하는 청구의 빠짐없는 집합인데, 순위만으로는 어디까지가 정답인지 알 수 없습니다. HippoRAG 2는 상위 5개 문단만 생성 LLM에 넘기므로 메모에만 연결이 있는 9건 가운데 적어도 4건은 조용히 빠집니다. 추출 단계에서 '대성모터스 7호점'을 놓친 메모는 그 업체 노드와 이어지지 않아 검색에 걸리지 않습니다(HippoRAG 1 오류의 4분의 3이 NER과 OpenIE에서 났습니다). 접수일 365일이라는 조건도 그래프 연산이 아니어서 생성 LLM이 문단을 읽고 판단해야 합니다. 그래프 검색은 테이블에 없는 연결의 후보를 찾는 데까지 쓰고, 청구를 세고 날짜를 비교하는 일은 정형 데이터 질의에 맡깁니다.

#### Q4의 수법 후보 찾기와 전역 검색

Q4 "올해 사기 의심 청구에서 반복되는 수법은?"에서 그래프 검색은 흩어진 메모에서 수법 후보를 뽑아내는 단계만 맡습니다. 엔진이 `claim.fraud_suspect`와 `loss_date`로 거른 메모는 합성 데이터에서 116건이고, 세 줄짜리 메모 116건이면 LLM이 원문을 한 번에 읽거나 map-reduce로 읽는 편이 싸고 단순합니다. 전역 검색은 말뭉치가 커서 원문을 다 읽기 어려울 때 쓰고, 그때도 걸러 낸 메모만 따로 색인해야 합니다. 전체 메모로 만든 커뮤니티의 보고서에는 연도나 `fraud_suspect` 같은 속성이 없고 동적 커뮤니티 선택의 관련도 평가도 조건 필터가 아닌 LLM의 판단이기 때문입니다. 후보를 찾은 뒤 라벨을 달고 감사하고 세는 순서는 '보험 예제 네 질문의 경로'에서 다룹니다.

## 8. 조건을 맞추면 줄어드는 GraphRAG의 이점

논문이 보고하는 GraphRAG의 이점은 상당 부분 비교 조건에서 나옵니다. 독립 연구가 이 조건을 맞추자 차이는 일부 질문 유형에만 남았습니다. 아래 표가 이 장의 요약이고, 근거는 이어지는 절에 있습니다.

| 이점을 키우는 조건 | 조건을 맞추거나 빼면 |
|---|---|
| 사람이 설계한 KG, 학습한 검색기 | 학습 없이 LLM 추출 그래프를 쓴 GraphRAG와 HippoRAG 2가 벡터 RAG보다 낮은 결과도 있습니다(Graph-R1의 비교 표). |
| 벡터 RAG보다 많은 검색 토큰 | 토큰을 맞추면 MultiHop-RAG 전체 정확도가 비슷해지고(시간 질문은 GraphRAG, 추론 질문은 RAG가 앞섬), 요약 과제 ODSum-Story에서는 RAG가 계속 앞섭니다(Han et al.). |
| 판정자에 늘 같은 순서로 제시한 답 | 두 순서의 평균을 내면 포괄성 우위가 사라집니다(Han et al.). |
| 여러 사실을 잇거나 모으는 질문 | 사실 검색 질문에서는 RAG가 앞섭니다(GraphRAG-Bench). |

### 같은 토큰이면 비슷해지는 정확도

[Han et al.(Michigan State University 외, Meta·IBM Research 참여, 2025, v4 2026-11-07)](https://arxiv.org/abs/2502.11371)은 KDD '26에 실린, 가장 통제된 비교 가운데 하나입니다. 검색과 생성을 분리해 검색 결과를 저장한 뒤 같은 생성 스크립트로 답을 만들었습니다. 모든 방법이 약 256토큰 청크, text-embedding-ada-002, 상위 10개를 쓰고 그래프는 GPT-4o-mini로 만들며 생성기는 Llama-3.1-8B-Instruct와 70B-Instruct입니다. 비교 대상은 벡터 RAG, LlamaIndex의 KG-GraphRAG, Microsoft GraphRAG 구현의 Community-GraphRAG(Local, Global), HippoRAG 2, RAPTOR입니다.

기본 설정에서는 질문 유형마다 앞서는 방법이 달랐습니다(Llama-3.1-8B 생성기). 아래 논문 Figure 1(세로축은 NQ F1, MultiHop-RAG 정확도)에서 보듯 단일 홉인 NQ의 F1은 RAG 64.78, Local 63.01로 벡터 RAG가 앞섰고, MultiHop-RAG 전체 정확도는 HippoRAG 2 70.27, Local 69.01, RAPTOR 68.78, RAG 67.02, Global 64.40 순이었습니다. 재순위화(Rerank)를 붙이면 모든 방법의 점수가 함께 올랐고, Global은 답이 없는 질문(Null)에서 19.27로 RAG의 96.01보다 훨씬 낮아 연구진은 이를 환각 위험이 커진 신호로 봤습니다.

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Han et al.(KDD 2026)의 단일 홉(NQ)과 멀티홉(MultiHop-RAG) 통제 비교. 단일 홉에서는 벡터 RAG가 모든 변형(Rerank, Vanilla, IRCoT)에서 앞섰고, 멀티홉에서는 HippoRAG 2가 가장 높았습니다">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1 그래프. 왼쪽 NQ(Single-hop QA)에서는 RAG가 Rerank, Vanilla, IRCoT 세 조건 모두에서 RaptorRAG, Community-GraphRAG(Local), HippoRAG 2보다 Overall F1이 높다. 오른쪽 MultiHop-RAG(Multi-hop QA)에서는 HippoRAG 2가 세 조건 모두에서 가장 높고, Rerank를 적용하면 네 방법 모두 Vanilla보다 정확도가 오른다." />
</a>

*그림: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371)(KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

그런데 토큰 수를 맞춘 부록 실험(v4의 부록 C)을 보면 이 이점의 상당 부분은 검색 토큰의 양이었습니다. 기본 설정에서 Community-GraphRAG는 질문당 RAG보다 훨씬 많은 토큰을 가져왔습니다(MultiHop-RAG 9,770 대 3,631, ODSum-Story 10,244 대 2,279). RAG가 청크를 더 가져와 토큰을 맞추자 Llama-3.1-70B 생성기에서 MultiHop-RAG 전체 정확도가 RAG 71.01, Community-GraphRAG 71.17로 비슷해졌습니다. 맞추기 전 RAG는 65.77이었습니다. 질문 유형별로는 시간 질문(RAG 43.74 대 GraphRAG 49.06)에서 GraphRAG가, 추론 질문(RAG 95.96 대 GraphRAG 92.03)에서 RAG가 앞섰고 비교 질문(RAG 59.58 대 GraphRAG 60.16)은 비슷했습니다. 요약 데이터셋인 ODSum-Story에서는 토큰을 맞춘 RAG가 계속 앞섰습니다(ROUGE-2 F1 RAG 11.34 대 GraphRAG 9.61, BERTScore F1 RAG 85.73 대 GraphRAG 84.71). 연구진은 두 방식의 차이가 검색 입력의 길이만으로는 설명되지 않는다고 결론짓습니다("cannot be explained solely by retrieved input length"). 이 비교는 데이터셋 두 개, 그래프 구축 모델 하나(GPT-4o-mini), 생성기 하나(Llama-3.1-70B)에서만 진행했습니다. 비용 차이는 그대로 남습니다. MultiHop-RAG에서 Community-GraphRAG는 구축에 5,560초로 RAG(135초)의 약 41배를 썼습니다.

### 과제 수준으로 나눠 본 GraphRAG-Bench

GraphRAG-Bench([Xiang et al., Xiamen University·Hong Kong Polytechnic University, 2025](https://arxiv.org/abs/2506.05690), 저장소에 따르면 ICLR '26)는 질문을 사실 검색, 복합 추론(여러 문서의 사실 잇기), 맥락 요약(흩어진 조각을 구조화된 답으로), 창작 생성의 네 수준으로 나눕니다. 말뭉치는 NCCN 임상 지침과 20세기 이전 구텐베르크 소설이고 생성기는 기본으로 GPT-4o-mini입니다.

소설 데이터의 정확도는 수준마다 순위가 바뀝니다. 사실 검색은 재순위화를 붙인 RAG 60.92, HippoRAG 2 60.14, Microsoft GraphRAG(Local) 49.29로 RAG가 앞섰습니다. 복합 추론은 HippoRAG 2 53.38 대 RAG 42.93, 맥락 요약은 Microsoft GraphRAG(Local) 64.40 대 RAG 51.30으로 그래프가 앞섰습니다. 질문이 단순할수록 그래프의 이점이 없고 여러 사실을 잇거나 모아야 할 때 이점이 생깁니다. 네 GraphRAG 방법의 경계와 질문 유형을 비교한 표와 같은 방향입니다. 관계 질문에는 PPR 순위가, 전체 요약에는 미리 작성한 보고서가 도움이 됩니다.

### 답의 순서만 바꿔도 뒤집히는 판정

정답이 없는 요약 질문에서 GraphRAG의 우위는 대부분 LLM 판정자가 두 답을 비교한 승률로 보고됩니다. Han et al. v4가 이 판정을 양쪽 순서로 다시 실행했습니다. QMSum에서 GPT-4o 판정자는 같은 답 쌍의 순서만 바꿨는데 GraphRAG-Local의 포괄성 승률을 한 순서에서 0.97, 다른 순서에서 0.12로 매겼습니다. 두 순서의 평균은 0.54로 사실상 비긴 결과입니다. GPT-5.4 판정자는 치우침이 줄었지만 없어지지는 않았습니다. 연구진은 두 순서를 모두 평가해 평균 승률을 보고하라고 권하고, 그렇게 평균을 낸 요약 과제 결과에서는 다양성은 Global이, 포괄성은 RAG가 앞섰다고 정리합니다. 판정자 승률로만 보고된 PathRAG, LightRAG, LazyGraphRAG의 우위는 이 편향을 보정하기 전에는 비교의 근거가 되기 어렵습니다.

### 설계된 KG와 학습한 검색기

반대로 그래프 기반 방법이 큰 폭으로 앞선다고 보고하는 연구들은 대부분 조건이 다릅니다. 아래 표의 방법 가운데 Graph-R1을 뺀 나머지는 사람이 설계한 기존 그래프를 쓰므로 구축 시점 경계가 없습니다. 질의 시점 경계는 모두 LLM이 답을 작성한 뒤에 있고, 방법마다 다른 것은 LLM이 어디서 판단하는지와 학습이 필요한지입니다. 표에 나오는 PCST(Prize-Collecting Steiner Tree)는 질문과 비슷한 노드와 간선에 상금을 주고 상금 합에서 간선 비용을 뺀 값이 가장 큰 연결 부분 그래프를 고르는 문제입니다. GRPO(Group Relative Policy Optimization)는 같은 질문에 답을 여러 개 뽑아 그 무리 안의 상대 보상으로 정책을 갱신하는 강화학습 방법입니다.

| 방법 | 그래프의 출처 | LLM이 판단하는 곳 | 학습 |
|---|---|---|---|
| Think-on-Graph(ToG, [IDEA Research, 2023](https://arxiv.org/abs/2307.07697), ICLR 2024) | Freebase, Wikidata 같은 설계된 KG | 홉마다 관계와 이웃 엔티티 가지치기, 답할 수 있는지 판정, 답 | 없음 |
| ToG-2([IDEA Research, 2024](https://arxiv.org/abs/2407.10805)) | KG와 문서 청크 | ToG와 같되 엔티티 가지치기는 청크의 밀집 검색 점수로 | 없음 |
| RoG([Monash University·Griffith University, 2023](https://arxiv.org/abs/2310.01061), ICLR 2024) | 설계된 KG | 파인튜닝한 LLM의 관계 경로 계획. 탐색은 너비 우선으로 결정적 | LLaMA2-Chat-7B 38시간 |
| G-Retriever([National University of Singapore·University of Notre Dame·Meta AI 외, 2024](https://arxiv.org/abs/2402.07630), NeurIPS 2024) | 노드와 간선에 텍스트가 붙은 그래프 | 답. 부분 그래프 선택은 결정적인 PCST 최적화 | GNN과 투영층 |
| GNN-RAG([University of Minnesota, 2024](https://arxiv.org/abs/2405.20139)) | 설계된 KG | 답. 답 후보 선택은 학습한 GNN | GNN |
| Graph-R1([Luo et al., BUPT 외, 2025](https://arxiv.org/abs/2507.21892), ICML 2026) | GPT-4o-mini가 문서에서 뽑은 n항 사실의 하이퍼그래프(검증되지 않은 추출) | 강화학습한 Qwen2.5 정책이 생각, 그래프 질의, 답을 여러 턴 반복 | 데이터셋마다 학습 분할로 GRPO |

ToG는 GPT-4로 데이터셋 9개 중 6개에서 당시 최고 성능(WebQSP에서 첫 답이 정답과 정확히 일치한 비율인 Hits@1 82.6)을 냈습니다. 질문당 LLM 호출 상한은 $$2ND + D + 1$$(빔 너비 N = 깊이 D = 3에서 22번), CWQ 실측 평균은 14.3번이었습니다. ToG-2는 상한을 $$2D + (D-1) + 1$$(D = 3에서 9회)로 줄였고 HotpotQA 실측은 5.4번이었습니다. ChatGPT 기반 ToG에서 가지치기를 LLM 대신 BM25나 SentenceBERT로 하면 CWQ와 WebQSP 일부 테스트 세트에서 평균 8.4%, 15.1% 떨어졌고, 세 데이터셋에서 맞힌 답의 약 20%는 탐색한 경로와 상관없이 LLM이 원래 알던 지식으로만 답한 것이었습니다. ToG 성능의 상당 부분은 그래프보다 LLM의 판단에서 나옵니다.

RoG는 질문 엔티티가 KG에 정확히 연결돼 있다고 가정하고, GNN-RAG는 학습용 질문-답 쌍과 설계된 KG가 있어야 합니다. G-Retriever의 PCST는 상위 k개 트리플만 가져올 때 빠지는 다리 노드를 살립니다. 학습 없는 고정 Llama2-7b에 텍스트 그래프를 넣으면 WebQSP Hits@1이 41.06으로, 질문만 넣은 61.16보다 낮았습니다. Graph-R1은 여섯 QA 데이터셋 평균 F1 57.82(7B)로 청크 검색을 강화학습한 Search-R1(46.19)보다 높았고, 같은 표에서 학습 없는 GraphRAG(24.87)와 HippoRAG 2(25.49)는 벡터 RAG(32.05)보다 낮았습니다. 보상은 출력 형식과 정답과의 토큰 F1입니다. 학습이 필요한 방법을 쓰려면 도메인의 질문-답 쌍이 먼저 있어야 합니다.

네 GraphRAG 방법의 변형인 PathRAG([BUPT, 2025](https://arxiv.org/abs/2502.14902)), KET-RAG([2025](https://arxiv.org/abs/2502.09304)), MiniRAG([HKU, 2025](https://arxiv.org/abs/2501.06713)), Amazon의 렉시컬 그래프([2025](https://arxiv.org/abs/2506.08074))는 관계 경로만 골라 넣거나, 핵심 청크에만 LLM 그래프를 만들거나, 소형 언어 모델로도 돌게 하거나, 사실에서 원문 청크까지 거슬러 오르게 해서 회수 범위나 비용 하나를 고쳤고, 근거는 대부분 저자 자체 평가나 LLM 판정자 승률입니다.

### KAG: 검증된 층과 추출을 한 타입 체계에

KAG([Ant Group, 2024](https://arxiv.org/abs/2409.13731))는 문서에서 그래프를 만들면서 전문가가 정한 스키마 층을 함께 둡니다. 지식은 전문가가 다듬은 층, 스키마 없는 OpenIE 층, 원문 청크의 세 층이고, 검증된 지식과 검증되지 않은 추출을 한 타입 체계에 담으려 했다는 점이 앞에서 세운 첫 번째 기준과 가장 직접 관련됩니다. 질의는 플래너가 질문을 조회, 계산, 추론 연산자의 논리식(logical form)으로 나눠 풉니다. 계산 연산자가 있어도 그 입력은 그래프에서 조회한 집합이므로 추출에서 빠진 사실은 합계에서도 빠집니다. 2Wiki 같은 공개 벤치마크의 스키마에는 범용 엔티티 유형만 있고 도메인 관계가 없어서([KAG 2Wiki 스키마](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema)), 측정된 이득은 LLM의 지식 정렬과 논리식 분해에서 나왔습니다. 설계된 층의 효과는 Ant의 사내 사례 두 개에서만 보고됐습니다. 전자 정부 사례는 NaiveRAG와 비교했고(492건, 정밀도 NaiveRAG 66.5% 대 KAG 91.6%), 전자 보건 사례에는 비교 기준선이 없습니다. 둘 다 공개 데이터가 아닙니다.

### 집계 질문: 직접 측정한 연구가 없는 약점

Microsoft GraphRAG, LightRAG, 렉시컬 그래프를 데이터베이스의 정답이 있는 GROUP BY 질문으로 직접 측정한 연구는 찾지 못했습니다. 간접 근거로 보면 그래프 검색은 집계 질문에 약할 수 있습니다.

첫째, 그래프를 텍스트로 옮겨 넣으면 LLM이 노드와 간선 수를 세는 정확도가 PaLM 62B zero-shot에서 어떤 인코딩으로도 25%를 넘지 못했습니다(Talk like a Graph). 둘째, Han et al.이 LlamaIndex 추출기로 만든 그래프에는 정답 엔티티의 약 3분의 1이 없었고 그래프에 없는 사실은 셀 수도 없습니다. 다문서 과제의 결과는 이 약점의 근거가 되지 못합니다. StructRAG([ISCAS·Alibaba, 2024](https://arxiv.org/abs/2410.08815))가 금융·법률·논문 다문서 과제인 Loong에서 Microsoft GraphRAG 공식 패키지를 Qwen-72B-Instruct로 실행하자 특정 항목 찾기(spotlight locating)와 비교(comparison)의 정확 일치(EM)는 문서 길이 네 세트 모두에서 0.00이었습니다. 하지만 두 과제는 집계가 아니고, 집계에 가장 가까운 군집(clustering) 과제에서는 가장 짧은 Set 1에서 GraphRAG가 0.14로 RAG의 0.05보다 높았습니다(더 긴 세 세트에서는 GraphRAG가 0.00).

이 근거를 합치면 추출 그래프 위의 합계나 개수는 빠진 사실을 모른 채 틀릴 수 있습니다(추정). Q1 같은 집계는 시맨틱 레이어의 지표 컴파일로 보냅니다.

### 한국어 문서에서 아직 측정되지 않은 추출기

GraphRAG 방법들의 수치는 거의 모두 영어 데이터(MuSiQue, HotpotQA, MultiHop-RAG, UltraDomain)에서 나왔습니다. 한국어로 GraphRAG 방법을 비교한 벤치마크는 찾지 못했습니다. Microsoft GraphRAG 문서는 FastGraphRAG 모드의 기본 명사구 추출기(NLTK와 정규식)가 주로 영어에 맞는다고 적고 있습니다([Microsoft GraphRAG 인덱싱 방법 문서](https://microsoft.github.io/graphrag/index/methods/), 2026-12-14 확인). Microsoft GraphRAG와 LightRAG가 엔티티를 문자열 정확 일치로 합친다는 점까지 더하면, '대성모터스 7호점', '대성모터스7호점', '대성모터스 7호 정비소'처럼 띄어쓰기와 접미사가 다른 표기가 서로 다른 노드로 남을 위험이 큽니다(추정). 한국어 문서에 GraphRAG를 쓰려면 자기 문서 일부로 추출 결과를 먼저 사람이 확인하고, 엔티티 병합 규칙을 따로 정하기를 권합니다.

## 9. 두 경로를 고르고 섞는 기준

정형 데이터 질의(경로 A)와 그래프 검색(경로 B)은 같은 질문에 대한 대체 해법이 아닙니다. 잘 답하는 질문 유형, 실패 양상, 결과를 평가하는 방법이 서로 다릅니다. 따라서 질문 유형에 따라 경로를 고르고, 두 경로를 섞을 때는 확률적 경계를 가능한 한 앞쪽에 두며 그 지점의 LLM 판단 범위를 좁히는 방향으로 설계합니다.

### 두 경로 비교

아래 표는 지식 그래프, 정형 데이터 질의, GraphRAG를 다룬 앞의 근거를 두 경로로 묶어 정리했습니다. 경로 A에는 OBDA, 온톨로지 기반 text-to-SQL, 시맨틱 레이어의 지표 컴파일이 들어가고, 경로 B에는 LLM이 문서에서 추출한 그래프를 검색하는 방법들이 들어갑니다. 사람이 설계한 지식 그래프 위를 LLM이 탐색하는 Think-on-Graph 계열은 지식은 경로 A 쪽이고 검색 방식은 경로 B 쪽이라 둘 사이에 놓입니다.

| 기준 | 정형 데이터 질의(경로 A) | 그래프 검색(경로 B) |
|---|---|---|
| 지식의 출처 | 사람이 설계한 T-Box와 매핑, 또는 지표 정의 | LLM이 문서에서 뽑은 엔티티와 관계 |
| 구축 시점 경계 | 없음(키에서 규칙으로 만든 매핑) 또는 검토 앞(사람이 승인한 초안) | 구축의 맨 끝. 다시 만들면 다른 그래프가 나올 수 있습니다 |
| 질의 시점 경계 | LLM이 SPARQL을 작성한 직후(A-1), 검사를 통과한 마지막 질의를 작성한 직후(A-2), 또는 지표를 고른 직후(A-3). 그 뒤의 실행은 결정적 단계 | 답을 작성한 뒤. 답변 문장 자체가 결과이고, 검색 결과를 읽고 고르는 일도 LLM의 판단 |
| 데이터 이동 | 없음(가상 지식 그래프의 SQL 재작성) 또는 선택적 물질화 | 청크, 엔티티, 요약, 임베딩으로 복사 |
| 집계·필터 | 엔진의 계산 | 직접 측정한 연구가 없는 영역. 간접 근거는 그래프를 텍스트로 받은 LLM의 개수 세기 정확도와 추출 그래프의 정답 엔티티 누락 |
| 관계(멀티홉) | 모델링하고 테이블에 기록된 경로의 빠짐없는 답 | 테이블에 없는 연결의 후보. 결과는 빠짐없는 집합이 아닌 순위 |
| 규칙 판정 | SHACL과 규칙으로 하는 데이터 조건 검사 | 근거 문단의 검색. 조항 해석은 LLM의 몫 |
| 전체 요약 | 범위 밖. 모델링한 것만 답할 수 있습니다 | 원래 겨냥한 질문 유형. 조건 필터는 따로 필요합니다 |
| 신선도 | 질의할 때마다 원본을 읽음 | 다시 색인하기 전까지 낡은 상태 |
| 갱신 비용 | 사람이 고치는 매핑과 온톨로지 | 바뀐 청크마다 LLM 호출 |
| 출처 추적 | 실행한 SQL·SPARQL과 원본 행 | 청크와 문장 ID. 답 자체는 LLM이 작성한 글 |
| 실패의 모양 | 거절이나 빈 결과. 매핑 없는 개념에서는 조용한 빈 결과 | 일부 근거만으로 그럴듯하게 쓴 답 |
| 평가 방법 | 실행 정확도 | 정답 집합이 있으면 F1, 없으면 편향을 보정한 판정 |

두 열의 차이는 대부분 스키마를 누가 정하느냐에서 나옵니다. 경로 A에서는 사람이 스키마를 정하고 LLM은 그 안에서 고르기만 하므로 답은 데이터베이스가 계산하고 같은 질의를 다시 실행하면 같은 답이 나옵니다. 경로 B에서는 스키마와 사실을 LLM이 뽑고 답도 LLM이 작성하므로 모델링하지 않은 질문에도 답할 수 있지만 관련 사실을 다 찾았는지는 보장하지 못합니다. 문서에서 추출한 그래프를 다룰 때 본 정답 엔티티 누락이 그 예입니다.

### 두 경로를 섞는 세 방법

연구에서 시험한 혼합 방법은 크게 세 가지입니다. 세 방법 모두 계산은 결정적인 엔진에 맡기고 LLM에는 고르거나 읽는 일만 남기는 방향입니다.

첫째는 **질문 유형에 따라 경로를 고르는 라우팅**입니다. StructRAG(중국과학원 소프트웨어연구소·Alibaba, 2024)는 질문을 보고 표, 그래프, 알고리즘, 목록, 청크 가운데 어떤 구조로 지식을 정리할지 라우터가 고른 뒤 그 구조로 답합니다([Li et al., 2024](https://arxiv.org/abs/2410.08815)). 통계 질문은 표로, 긴 관계 사슬은 그래프로 보내는 식입니다. 지표 질문은 LLM 없이 저장된 질의나 지표 컴파일로 먼저 처리하고, 그다음 질의 생성, 마지막에 문서 검색으로 넘어가는 단계형 라우터도 같은 생각입니다. AWS가 공개한 온톨로지 구축 도구 COA(Context Ontology Accelerator, [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html))가 이런 단계형 라우터를 쓰며, 지표 경로에서는 컴파일러 대신 사람이 등록한 원시 SQL을 그대로 실행합니다. 다만 실제 서비스에서 라우터가 질문을 얼마나 정확히 나누는지 측정한 공개 자료는 찾지 못했습니다. 라우팅을 쓰면 라우터의 선택 정확도부터 따로 측정해야 합니다.

둘째는 **한 질의 안에서 연산을 나누는 방법**입니다. SUQL(Stanford, 2023)은 SQL에 `SUMMARY`, `ANSWER` 같은 자유 텍스트 연산을 더해 거르고 세는 일은 SQL이, 리뷰 글을 읽는 일은 LLM이 하게 했습니다. 대화 질의에서 돌려준 식당 가운데 사용자의 모든 조건을 만족한 비율이 90.3%였고 행을 텍스트로 풀어 검색에 넣는 방식은 63.4%였습니다([Liu et al., 2023](https://arxiv.org/abs/2311.09818)). TAG(UC Berkeley·Stanford, 2024)는 BIRD에서 파생한 질문 80개에서 질의 합성, 실행, 생성을 나눈 파이프라인이 정확 일치 0.55, text-to-SQL이 0.17, 행 임베딩을 검색하는 RAG가 0.00을 기록했다고 보고했습니다([Biswal et al., 2024](https://arxiv.org/abs/2408.14717)). 0.55는 사람이 질문마다 직접 짠 파이프라인의 점수이고 RAG의 0.00은 상위 10개 행을 찾는 방식의 결과라 집계 능력을 따로 측정한 숫자는 아닙니다.

셋째는 **문서에서 뽑은 사실을 표로 만든 뒤 SQL로 계산하는 방법**입니다. SRAG(HKUST 광저우, 2025)는 여러 엔티티에 걸친 통계 질문을 담은 MEBench에서 검색한 사실을 표로 정리하고 SQL로 계산해 전체 88.9%, 통계 질문 90.8%를 얻었습니다. 같은 벤치마크에서 GPT-4에 RAG를 붙인 방식은 59.3%였습니다([MEBench, 2025](https://arxiv.org/abs/2502.18993); [SRAG, 2025](https://arxiv.org/abs/2503.01346)). 추출은 여전히 LLM이 하지만 숫자를 더하는 순간부터는 결정적 코드가 맡습니다.

그래프를 함께 쓰면 낫다는 근거로 HybridRAG(BlackRock·NVIDIA, 2024)가 자주 인용되는데, 이 논문은 그렇게 읽기 어렵습니다. 실적 발표 녹취 50건에서 벡터 검색과 그래프 검색의 문맥을 이어 붙였고 평가는 GPT-3.5와 LLM이 매기는 RAGAS 지표로만 했습니다. 문맥 정밀도는 그래프 검색이 0.96으로 가장 높았고 둘을 합친 방식이 0.79로 가장 낮았습니다([Sarmah et al., 2024](https://arxiv.org/abs/2408.04948)). 합친 방식은 답 관련성(0.96)과 문맥 재현율(1.0)에서는 앞섰지만 이 숫자도 모두 LLM이 매긴 값입니다. 비교 대상도 텍스트 위의 벡터 검색과 그래프 검색뿐이고 SQL은 없었습니다.

섞을 필요가 없는 경우도 있습니다. 질문이 모두 테이블 위의 숫자라면 그래프 검색을 더해도 정확도를 보탤 근거가 없고 인덱싱 비용만 듭니다. 질문이 모두 서술형이라면 온톨로지는 모델링 비용이 들 뿐 답할 범위를 넓히지 못합니다.

### 질문 유형별 평가

두 경로는 결과를 평가하는 방법도 다릅니다. 하나의 정확도 숫자로 둘을 비교하면 한쪽 경로의 실패가 평균에 묻힙니다.

경로 A는 질의를 실행한 결과를 정답과 비교하는 실행 정확도로 측정합니다. 이때 세 가지를 따로 셉니다. 맞은 답, 거절이나 빈 결과, 그리고 실행은 됐지만 틀린 답입니다. 마지막이 가장 위험합니다. 거절은 사람이 보고 다른 길을 찾지만 실행된 틀린 숫자는 그대로 보고서에 들어갑니다. SPC가 '실행됐지만 틀린 답 0건'을 따로 보고한 이유이고 NaVQA가 비어 있지 않은 결과의 비율을 따로 측정한 이유입니다. 매핑으로 구축한 지식 그래프라면 가상 지식 그래프에서 빈 결과가 몇 건인지도 함께 봐야 합니다.

경로 B는 정답 집합이 있으면 정답 문자열 포함 여부나 F1로 측정합니다. 정답이 없는 전체 요약 질문은 LLM 판정자가 두 답을 비교하는데, 앞에서 본 것처럼 답의 순서만 바꿔도 같은 답의 포괄성 점수가 0.97과 0.12로 갈렸습니다. 순서를 바꿔 두 번 판정하고 판정자는 글을 쓴 모델과 다른 모델로 고르며 같은 토큰 예산으로 맞춘 기준선과 비교해야 숫자를 믿을 수 있습니다.

벤더가 내놓는 정확도도 같은 눈으로 읽습니다. 어떤 질문 세트로 평가했는지, 그 질문을 보고 시스템을 조정했는지, 정답은 누가 판정했는지, 실행됐지만 틀린 답을 따로 셌는지를 확인합니다. 가장 믿을 만한 평가 세트는 자기 회사의 질의 로그에서 뽑아 정답을 사람이 확인한 질문입니다. 공개 벤치마크의 주석부터 절반 넘게 틀린 경우가 있기 때문입니다.

### 권한은 시맨틱 레이어와 온톨로지 밖에서

시맨틱 레이어나 온톨로지를 두면 에이전트가 정해진 길로만 데이터에 접근할 것 같지만 시맨틱 레이어와 온톨로지는 권한 장치가 아닙니다. 지표 정의는 무엇을 어떻게 계산할지 정할 뿐 누가 볼 수 있는지 정하지 않고 OWL과 SHACL에는 접근 제어의 의미가 없습니다. 권한은 질의를 실행하는 엔진에서 에이전트가 아니라 질문한 사람의 신원으로 강제해야 합니다. 시맨틱 레이어 옆에 자유 SQL을 실행하는 도구가 함께 열려 있거나 생성한 그래프 질의가 쓰기 권한이 있는 자격 증명으로 실행되면 시맨틱 레이어와 온톨로지는 우회됩니다.

### 보험 예제 네 질문의 경로

앞서 다룬 기준을 보험 예제의 네 질문에 적용하면 질문마다 엔진과 LLM이 나눠 맡는 자리가 다음과 같이 정해집니다.

| 질문 | 유형 | 경로 | 이유 |
|---|---|---|---|
| Q1 지난 분기 지역별 지급 보험금 합계 | 집계 | A-3 지표 컴파일 | 지표와 차원만 고르면 조인과 그레인은 엔진이 처리 |
| Q2 기준 청구와 정비업체·손해사정인이 같은 연관 청구 | 관계 | A-1을 기본으로, 메모에만 있는 정비업체 연결은 메모마다 엔티티 연결로 뽑아(코드가 적힌 이름은 규칙, 나머지만 LLM) 출처와 함께 연결 테이블에 넣고, 이 테이블을 `graph/extracted`로 매핑해 같은 A-1 질의로 조회 | 매핑 경로는 행을 빠짐없이 덮습니다. 메모 경로의 9건은 추출된 사실이라는 표시와 출처를 달고 돌아오고, 빠짐없는지는 못 이은 메모 수와 감사한 연결 정확도로 따로 확인합니다 |
| Q3 약관상 보상 대상인가 | 규칙 판정 | 보험기간 외 여부는 데이터로, 무면허는 손해사정 메모에서 뽑은 사실(출처 포함)에 셰이프를 적용, 고의·경주는 B로 찾은 약관과 문서를 근거로 사람이 판단 | 데이터로 정해지는 조건과 문서 해석이 필요한 조건의 구분 |
| Q4 올해 사기 의심 청구에서 반복되는 수법 | 전체 요약 | 정형 필터로 대상을 좁히고(A), 그 메모에서만 수법 후보를 찾아(B) 사람이 승인한 목록으로 LLM이 메모마다 라벨을 달고, 사람이 라벨을 감사한 뒤 건수는 SQL로 집계(A) | 수법 목록이 미리 정해져 있지 않고, 전체 메모로 만든 커뮤니티 인덱스는 116건으로 좁힐 수 없습니다 |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Q4를 엔진, LLM, 사람 단계로 나눠 푸는 일곱 단계(번호는 본문과 같습니다). 질의 시점 경계는 LLM이 메모에 라벨을 다는 4단계 뒤에 있고, 건수는 사람이 감사한 라벨을 SQL로 센 값입니다. 수치는 합성 보험 데이터의 값이며, 이 데이터에서는 청구마다 수법이 정확히 하나라 합계가 116입니다">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Q4 처리 흐름도로, 1~7단계에 번호가 붙어 있다. 왼쪽 열에서 엔진이 청구 116건을 거르고(1), LLM이 그 116건의 메모를 직접 또는 map-reduce로 읽어 수법 후보를 찾는다(2, GraphRAG 전역 검색은 메모가 수만 건일 때만). 사람이 수법 목록을 승인하고(3), LLM이 메모마다 그 목록에서 라벨과 근거 문장을 고른다(4). 세로 점선인 질의 시점 경계를 지나 오른쪽 열에서 사람이 라벨을 감사하고(5, 여기서는 116건 전부, 규모가 크면 표본이나 두 라벨러), SQL이 라벨별 건수 33, 36, 47을 내며(6), LLM이 쓴 요약의 숫자, 수법 이름, 인용한 근거 문장은 코드가 행과 대조한다(7). 범례는 질의 시점 경계를 LLM의 판단이 숫자·목록·판정·근거를 바꿀 수 있는 마지막 지점으로 풀이한다." />
</a>

네 질문 가운데 경로 하나로 끝나는 것은 Q1뿐입니다. 나머지 셋은 경로 A가 범위를 정하고 경로 B가 문서 속 근거를 채우는 순서로 섞입니다.

Q4의 순서를 하나씩 따라가면 이렇습니다.

1. 엔진이 `fraud_suspect`가 참이고 사고일이 2026년인 청구 116건을 거릅니다.
2. 그 116건의 메모에서만 수법 후보를 찾습니다. 세 줄짜리 메모 116건이면 LLM이 원문을 한 번에, 또는 나눠 읽고 합치는(map-reduce) 정도로 충분합니다. GraphRAG 전역 검색은 메모가 수만 건일 때 고려하고, 그때도 걸러 낸 메모만 다시 색인해야 합니다. 전체 메모로 만든 커뮤니티 인덱스는 116건으로 좁힐 수 없습니다.
3. 사람이 수법 목록을 승인합니다. 목록은 SKOS 개념 체계로 남깁니다.
4. LLM이 메모마다 승인된 목록에서 라벨 하나와 근거 문장을 고릅니다. 애매하거나 둘 이상이면 미분류로 보냅니다. 질의 시점 경계는 이 단계 뒤에 있습니다.
5. 사람이 라벨을 감사합니다. 116건이면 전부 보면 되고, 수만 건이면 수법별로 층을 나눈 표본을 보거나 두 라벨러가 따로 단 뒤 엇갈린 메모만 봅니다. 감사한 라벨 정확도는 건수와 함께 보고합니다.
6. SQL이 라벨별 건수를 셉니다.
7. LLM이 요약을 작성합니다. 요약에는 승인된 수법 이름, SQL 건수, 4단계에서 고른 근거 문장만 인용합니다. 코드는 요약 속 숫자를 SQL 행과, 수법 이름과 인용한 근거 문장을 4단계의 행과 대조합니다.

합성 데이터에서 나온 건수는 다음 표와 같습니다. 이 데이터는 사기 의심 청구마다 수법을 정확히 하나씩 넣었으므로 합계가 116이 됩니다. 실제 메모에서는 한 청구에 수법이 둘 이상이거나 하나도 없을 수 있으므로, 라벨 합계가 필터 건수와 맞는지부터 확인합니다.

| 수법 | 건수 | 메모의 근거 문장 예 |
|---|---|---|
| 고의 후미 추돌 | 33 | 급정거 직후 후미 추돌, 상대 차량 탑승자 3명이 같은 한의원에서 통원 치료 |
| 부품 과다 청구 | 36 | 견적서의 교환 부품 수가 사진상 파손 범위보다 많음 |
| 허위 렌트 기간 | 47 | 대차 기간이 수리 기간보다 9일 김, 렌트 업체가 정비업체와 같은 주소 |
| 합계 | 116 | |

'고의 후미 추돌'은 메모의 정황으로 보아 상대 차량 쪽이 꾸몄다고 의심되는 사고입니다. 피보험자의 고의를 면책 사유로 드는 약관 제4조(Q3)와는 다른 경우이므로, 33건과 Q3의 고의 12건은 서로 다른 기준으로 센 숫자입니다. 이 순서를 지키면 숫자는 엔진이 세고, LLM의 판단은 사람이 감사할 수 있는 라벨 하나로 줄어듭니다.

## 10. 결론: 되는 것과 아직 증명되지 않은 것

지금까지 살펴본 근거를 두 기준으로 정리하면, 에이전트의 답변을 다시 실행해 검증할 수 있는지는 LLM의 판단이 어디서 끝나고 그 범위가 얼마나 넓은지에 달려 있습니다. 의미가 검증돼 있고 계산을 엔진이 맡을수록 같은 답을 다시 얻어 확인하기 쉬웠고, 그래프 검색은 문서에만 있는 관계를 찾거나 요약할 때 쓸모가 있었습니다. 아래는 근거가 쌓인 곳과 아직 비어 있는 곳에 대한 글쓴이의 판단입니다.

근거가 쌓인 쪽은 경로 A입니다. 다만 대부분 한 보험 벤치마크(Sequeda 계열)와 사전 공개 논문 두 편(SPC, OntologyBench)에서 나왔고, 실제 운영 중인 시맨틱 레이어를 독립적으로 측정한 자료는 아직 찾지 못했습니다. 그래도 방향은 일관됩니다. 지표를 코드로 정의하고 LLM이 지표와 차원만 고르게 하면 숫자는 엔진이 계산하고 같은 질의를 다시 실행해 확인할 수 있습니다. 키로 매핑을 만들고 사람이 외래 키를 검토해 두면 테이블에 기록된 관계에 한해 관계 질문에도 빠짐없는 목록으로 답할 수 있습니다. SHACL은 OWL이 열린 세계 가정 때문에 잡지 못하는 데이터 오류를 닫힌 세계에서 검사합니다. 경로 B가 지금 맡을 수 있는 일은 문서에만 있는 연결의 후보 찾기와 미리 좁힌 문서 집합의 요약입니다.

아직 증명되지 않은 것도 분명합니다. 첫째, LLM이 만든 온톨로지와 의미 모델이 검증 없이 도움이 된다는 근거는 없고 OWL 온톨로지를 본 CQ4OE와 시맨틱 레이어 YAML을 본 OntologyBench가 모두 반대 방향을 가리킵니다. OntologyBench의 문제 풀이 에이전트는 코드를 직접 작성하므로 이 결과는 검증된 의미를 맥락으로 주는 효과의 근거이지 결정적 컴파일의 근거는 아닙니다. 둘째, GraphRAG가 벡터 RAG보다 낫다는 주장은 검색 토큰을 맞추고 판정자 순서를 보정하면 줄어듭니다. 다만 근거는 데이터셋 두 개(멀티홉 질문과 요약)와 그래프 구축 모델 하나, 생성 모델 하나에서 나왔고 요약 데이터셋에서는 토큰을 맞춘 벡터 RAG가 계속 앞섰습니다. 저자들은 차이가 검색 토큰 수만으로 설명되지 않는다고 봅니다. 남는 차이는 시간 질문과 일부 멀티홉 질문, 요약의 다양성에 있었습니다. 순서를 보정한 포괄성에서는 GraphRAG의 우위가 확인되지 않았습니다. 셋째, 두 경로 사이에서 질문을 나누는 라우터가 실제 서비스에서 얼마나 정확한지 보여 주는 공개 측정은 없습니다. 넷째, 한국어 문서에서 엔티티와 관계를 뽑는 품질을 측정한 연구를 찾지 못했습니다. 영어 전용 추출기를 쓰는 방법이 많으므로 한국어 데이터에서는 직접 측정하기 전까지 기대를 낮게 잡는 것이 안전합니다.

실무 순서로 옮기면 이렇습니다.

1. 회사의 질의 로그에서 질문을 모아 네 유형(집계, 관계, 규칙 판정, 전체 요약)으로 나누고 정답을 사람이 확인한 평가 세트를 먼저 만듭니다.
2. 집계 질문이 많으면 시맨틱 레이어의 지표부터 정의합니다. 숫자는 재무 수치와 맞춰 보는 것만으로도 검증할 수 있습니다.
3. 관계와 규칙 판정 질문이 많으면 CQ로 범위를 정해 온톨로지와 매핑을 만들고 CQ를 SPARQL 테스트로, 데이터 조건을 SHACL로 묶어 CI에 넣습니다. 초안은 LLM에 맡겨도 되지만 통과 여부는 추론기와 SHACL과 사람이 정합니다.
4. 문서에만 있는 관계와 전체 요약 질문은 그래프 검색으로 다루되 정형 필터로 대상을 먼저 좁힙니다. 방법은 질문 유형에 맞춰 고르고 같은 토큰 예산의 벡터 RAG와 비교해 이득이 있는지 확인합니다.
5. 권한은 시맨틱 레이어와 온톨로지 바깥의 엔진에서 질문한 사람의 신원으로 강제합니다.

Cyc와 시맨틱 웹의 경험이 보여 주듯, 범위를 정하지 않고 세계 전체를 모델링하려 하면 만드는 비용과 유지하는 비용이 끝없이 늘어납니다. 질문으로 범위를 먼저 정하는 CQ 방법론은 모델링 범위를 답해야 할 질문까지로 한정합니다. 무엇을 물을지 먼저 정하고, 그 질문에 필요한 의미만 검증해서 데이터 옆에 두는 순서가 지금도 가장 안전합니다.

이 원칙을 AWS의 실제 구현으로 확인하는 내용은 [온톨로지, 지식 그래프, GraphRAG, 시맨틱 레이어: AWS Neptune부터 COA, AWS Context까지 (파트 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html)에서 이어집니다. Neptune, Bedrock Knowledge Bases, graphrag-toolkit, COA, AWS Context가 구축과 질의의 어느 단계에서 LLM에게 결과를 맡기는지 공식 문서와 고정한 커밋의 코드로 따라갑니다.

## 참고문헌

### 1. 스키마만 받은 에이전트가 틀리는 업무 질문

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

### 2. 지식을 나누는 두 기준: 검증과 확률적 경계

- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/) — W3C, 2012
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Ohio State University, Stanford University, 2024
- [A Methodology for Selecting and Composing Runtime Architecture Patterns for Production LLM Agents](https://arxiv.org/abs/2605.20173) — single-author preprint, 2026
- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — single-author preprint (no affiliation given), 2026
- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. 열린 세계의 OWL, 닫힌 세계의 SHACL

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

### 4. CQ로 범위를 정하고 테스트로 확인하는 온톨로지 공학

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

### 5. 매핑으로 구축하는 지식 그래프와 문서에서 추출하는 지식 그래프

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

### 6. LLM이 고르고 엔진이 계산하는 정형 데이터 질의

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

### 7. 미리 계산해 두는 인덱스로 갈리는 네 가지 GraphRAG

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

### 8. 조건을 맞추면 줄어드는 GraphRAG의 이점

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

### 9. 두 경로를 고르고 섞는 기준

- [Liu et al., 2023](https://arxiv.org/abs/2311.09818) — SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models
- [Text2SQL is Not Enough: Unifying AI and Databases with TAG](https://arxiv.org/abs/2408.14717) — UC Berkeley, Stanford University, 2024
- [MEBench: Benchmarking Large Language Models for Cross-Document Multi-Entity Question Answering](https://arxiv.org/abs/2502.18993) — HKUST(GZ), China Mobile, 2025
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
- [Sarmah et al., 2024](https://arxiv.org/abs/2408.04948) — HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction
