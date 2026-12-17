---
layout: post
title: "DSPy: Signatures, Modules, Tools and Optimizers for LM Programs"
date: 2026-12-17 23:10:44
description: "DSPy는 프롬프트 문자열 대신 시그니처로 LM 프로그램을 선언하는 프레임워크입니다. 모듈과 ReAct 도구, GEPA 같은 옵티마이저로 프로그램을 개선하는 방법을 차례로 살펴보고, 저장과 MLflow 트레이싱 설정까지 정리합니다."
categories: ["Tech Guides", "Language-Models"]
tags: ["Prompt-Optimization", "GEPA", "ReAct-Agents", "Declarative-LM-Programs", "Model-Distillation", "Agentic-AI"]
cover: /assets/images/language-models.jpg
---
## TL;DR

DSPy는 LM에 보낼 프롬프트를 직접 쓰는 대신, 작업의 입력과 출력을 구조화된 시그니처로 선언해 프로그램을 짜는 Stanford NLP 출신의 선언형 Python 프레임워크입니다. 시그니처는 `"subject -> haiku"` 같은 문자열이나 클래스로 정의합니다. 필드 이름은 LM이 읽고 의미를 추론하는 단서가 됩니다. 타입을 붙이면 DSPy가 출력을 그 타입으로 변환하고, 변환할 수 없을 때는 경고를 띄웁니다. 시그니처를 어떤 방식으로 실행할지는 모듈이 정합니다. 기초 모듈인 `Predict`를 쓰다가 작업 정의를 건드리지 않고 `ChainOfThought`로 바꾸면 추론 단계가 붙습니다. `ReAct`로 바꾸면 평범한 Python 함수로 만든 도구를 호출하는 에이전트 루프가 됩니다. 이 가이드는 네 줄짜리 Python 코드로 된 하이쿠 생성 프로그램에서 출발해, 도구를 쓰고 프롬프트가 최적화된 에이전트로 키워 가는 과정을 하나의 예제로 따라갑니다.

DSPy의 가장 큰 특징은 옵티마이저입니다. 예제와 메트릭 함수를 넘기면 옵티마이저가 품질이 수렴할 때까지 프로그램의 프롬프트를 자동으로 조정합니다. 이렇게 선택한 모델에 맞춰 튜닝하면, 작고 저렴한 모델이 손으로 프롬프트를 쓴 프런티어 모델과 비슷하거나 더 나은 결과를 내는 경우가 많습니다. 초기 논문의 `BootstrapFewShot`은 교사 프로그램(없으면 zero-shot 프로그램)을 훈련 입력에 실행합니다. 그 실행에서 각 모듈 호출이 남긴 입력·출력 기록, 즉 트레이스 가운데 메트릭을 통과한 다단계 트레이스만 골라 데모로 씁니다. 데모는 프롬프트에 넣는 few-shot 예시입니다. 이렇게 데모를 모아 프로그램을 다시 만드는 과정이 부트스트랩 컴파일입니다. 같은 논문의 GSM8K 실험에서는 모듈을 조합하고 부트스트랩 컴파일을 적용하자 여러 LM의 정확도가 4–20%에서 49–88%로 올랐습니다. DSPy 연구 타임라인에는 MIPROv2와 GEPA 같은 옵티마이저도 올라 있습니다. GEPA는 추론·도구 호출·도구 출력이 담긴 궤적을 샘플링해 자연어로 반성하고, 프롬프트 수정안을 제안하고 시험하는 프롬프트 옵티마이저입니다. GEPA 논문은 MIPROv2를 대표적인 프롬프트 옵티마이저로 소개합니다. 같은 트레이스를 파인튜닝 데이터로 쓰는 `BootstrapFinetune`도 있습니다. 프로덕션 사례로 DSPy 소개 페이지는 Shopify의 메타데이터 추출에서 약 550배 비용 절감을 내세웁니다. 이런 특성 때문에 DSPy는 출력을 함수로 채점할 수 있고 한 번 컴파일한 결과를 오래 재사용하는 다단계 LM 작업에 잘 맞습니다. 반대로 레이블이나 채점 기준을 세우기 어려운 작업에서는 옵티마이저의 이점이 크게 줄어듭니다.

## 프롬프트 문자열 대신 구조화된 시그니처로 선언하는 LM 프로그램

DSPy에서는 LM에 보낼 프롬프트를 사람이 직접 쓰지 않습니다. DSPy는 작업의 입력과 출력만 선언하면 프롬프트 구성과 최적화를 프레임워크가 처리하는, 언어 모델 프로그래밍용 선언형 Python 프레임워크입니다.

### 손으로 쓴 프롬프트 대신 맡기는 일

일반적인 LLM 애플리케이션에서는 개발자가 프롬프트 문자열을 직접 다듬습니다. 지시문, 출력 형식 안내, 예시, 입력값을 하나의 텍스트로 이어 붙이고, 응답에서 원하는 부분을 꺼내는 파싱도 따로 짭니다. 단계가 여러 개인 파이프라인이라면 단계마다 이런 문자열이 하나씩 생깁니다. DSPy는 이 작업 단위를 프롬프트가 아니라 구조화된 시그니처(Signature)로 표현합니다. 시그니처는 작업이 받을 입력 필드와 돌려줄 출력 필드를 이름 붙여 선언한 것으로, 프로그래밍 언어의 함수 시그니처와 비슷한 역할을 합니다. 가장 간단한 형태는 `"inputs -> outputs"` 꼴의 문자열이고, 이 가이드의 예제에서는 주제 `subject`를 받아 `haiku`를 돌려주는 `"subject -> haiku"`가 됩니다. 그 결과물은 유지보수할 수 있고, 모듈로 나뉘며, 최적화할 수 있는 프로그램이 됩니다. 시그니처만 작성하면 모델에 보낼 메시지는 DSPy가 대신 씁니다. 이 한 줄짜리 시그니처가 실제 프롬프트로 바뀌는 과정을 따라가 보면, DSPy가 대신 맡는 일이 무엇인지 구체적으로 드러납니다.

```python
# excerpt: 러닝 예제의 시그니처와 Predict 모듈 (import와 LM 설정 생략)
haiku_signature = "subject -> haiku"
haiku_generator = dspy.Predict(haiku_signature)
result = haiku_generator(subject="computer science")
print(result.haiku)
```

`dspy.Predict`에 문자열을 넘기면 이 문자열은 Signature 클래스로 파싱되고, 입력 필드와 출력 필드의 타입은 기본값인 `str`이 됩니다. 지시문도 자동으로 생성되는데, 이 예제에서는 "Given the fields `subject`, produce the fields `haiku`."입니다. 호출하는 시점에는 어댑터(Adapter)가 시그니처와 입력값을 LM이 읽을 수 있는 메시지로 렌더링합니다. 기본 어댑터인 `XMLAdapter`는 지시문, 입력·출력 필드 스키마, 형식 안내, 입력값을 담아 프롬프트를 만들고, 각 필드를 XML 태그로 구분합니다. 응답이 돌아오면 같은 어댑터가 태그를 파싱해 출력 필드를 꺼냅니다. `Predict`는 그 결과를 `result.haiku`로 읽을 수 있는 `Prediction` 객체로 돌려줍니다. 앞서 사람이 직접 하던 지시문 작성, 형식 안내, 응답 파싱이 모두 이 과정 안에 들어 있습니다.

필드 이름도 프롬프트의 일부입니다. `haiku`를 `limerick`으로 바꾸면 모델은 이 단서를 읽고 리머릭을 쓰고, 결과도 `result.limerick`으로 꺼내게 됩니다. 그래서 시그니처의 이름은 프로그램의 인터페이스이면서 동시에 모델에게 의도를 알려 주는 힌트가 됩니다.

여러 작업을 묶은 다단계 프로그램이나 에이전트에서도 같은 원칙이 적용됩니다. 각 단계는 독립적으로 들여다보고, 갈아 끼우고, 튜닝할 수 있는 부품으로 남습니다. DSPy가 맡는 최적화도 단계 단위로 진행되며, 목표는 개별 단계가 아니라 프로그램 전체의 성능입니다. 출력을 채점하는 함수를 정의하면 그 기준에 맞춰 더 나은 프로그램을 만들어 내고, 선택한 모델에 맞게 프롬프트를 튜닝합니다. 그래서 작고 저렴한 모델이 손으로 프롬프트를 쓴 프런티어 모델과 비슷하거나 더 나은 성능을 내는 경우가 많습니다.

이 가이드는 하나의 예제를 계속 키워 가며 진행합니다. 하이쿠를 쓰는 네 줄짜리 Python 프로그램에서 출발해, 도구를 쓰고 프롬프트가 최적화된 에이전트까지 발전시키면서 DSPy의 핵심 구성요소를 하나씩 다룹니다.

### Stanford NLP에서 이어진 연구 계보

DSPy는 Stanford NLP에서 시작해 연구 커뮤니티로 자랐습니다. 새로운 옵티마이저와 모듈은 이 커뮤니티에서 먼저 나온 뒤 기업의 프로덕션 시스템으로 옮겨 갑니다. DSPy 이전의 Demonstrate-Search-Predict부터 GEPA와 Recursive Language Models까지, 프로젝트가 꼽는 논문을 보면 옵티마이저와 모듈 연구가 꾸준히 이어져 왔습니다.

| 시기 | 연구 |
|---|---|
| 2022년 12월 | Demonstrate-Search-Predict |
| 2023년 10월 | DSPy: Compiling Declarative LM Calls |
| 2024년 2월 | STORM: Writing Wikipedia-like Articles |
| 2024년 6월 | MIPROv2: Optimizing Instructions & Demos |
| 2024년 7월 | BetterTogether: Fine-Tuning + Prompt Opt. |
| 2025년 7월 | GEPA: Reflective Prompt Evolution |
| 2025년 12월 | Recursive Language Models |

표에 등장하는 옵티마이저 가운데 GEPA와 MIPROv2의 동작 원리와 결과는 옵티마이저를 다루는 부분에서 설명합니다.

### 프로젝트가 소개하는 프로덕션 사례

DSPy 랜딩 페이지는 프로덕션 사용 기업으로 Databricks, Shopify, Dropbox의 로고를 내걸고 있습니다. 아래 표에는 이 세 곳과 함께 AWS 사례도 정리했습니다.

![Databricks 로고](https://dspy.ai/current/static/img/logos/databricks-wordmark.svg)

아래 수치와 용도는 DSPy 프로젝트가 직접 소개하는 내용입니다. 독립적으로 검증한 벤치마크가 아니라 각 기업의 보고로 읽어야 합니다.

| 기업 | 용도 |
|---|---|
| Shopify | 모든 상점의 메타데이터 추출, 약 550배 비용 절감 |
| Dropbox | 순위와 평가에 쓰는 Dash 관련성 판정기 최적화 |
| AWS | Amazon Nova에서 큰 모델의 프롬프트를 작은 모델로 이전 |
| Databricks | LM 판정기, RAG, 분류, 고객 솔루션 |

Shopify, Dropbox, AWS의 사례를 나란히 놓으면 공통점이 하나 보입니다. 메타데이터 추출, 관련성 판정, 모델 간 프롬프트 이전은 모두 출력이 맞았는지 따져 볼 수 있는 작업입니다. 정답 여부를 가릴 수 있어야 앞서 말한 출력 채점 함수, 곧 메트릭을 정의할 수 있습니다. 그리고 그 메트릭이 있어야 옵티마이저가 프로그램을 개선할 기준이 생깁니다.

## 함수 시그니처처럼 입출력을 정하는 시그니처와 이름·타입의 효과

시그니처의 필드 이름과 타입은 단순한 변수 선언에 그치지 않습니다. 모델이 읽는 의도이면서, DSPy가 출력에 거는 제약이기도 합니다. 시그니처는 함수 시그니처처럼 작업의 입력과 출력을 정의하고, 가장 간단한 형태는 `"inputs -> outputs"` 문자열입니다. 앞서 본 `"subject -> haiku"`처럼 문자열 시그니처의 필드는 기본적으로 `str` 타입이 됩니다. 시그니처는 *무엇을* 할지 정하고, 그 일을 *어떻게* 할지는 모듈이 정합니다. 하이쿠 예제는 시그니처를 다듬는 단계를 거치면서 `location`, `mood`, `season`을 받는 클래스 기반 `HaikuBot`으로 바뀝니다.

### LM도 읽는 필드 이름

전통적인 프로그래밍에서 변수 이름은 식별자일 뿐입니다. DSPy에서는 LM도 이 이름을 읽고, 각 입력과 출력이 무엇을 뜻하는지 이름에서 추론합니다. 이름을 의미 없는 기호로 바꿔 보면 차이가 바로 드러납니다.

```python
# excerpt: 의미 없는 필드 이름의 반례 (LM 설정은 끝난 상태로 가정)
import dspy

haiku_bot = dspy.Predict("a, b -> c")
result = haiku_bot(a="a quiet library", b="mysterious")
print(result.c)
```

이 호출은 하이쿠가 아닌 산문 한 문장을 돌려줍니다.

```text
In the quiet library, a mysterious presence seemed to linger between the shelves, as if it had been waiting for someone to notice.
```

모델은 사용자가 하이쿠를 원한다는 사실을 알 수 없어서 짐작으로 답했습니다. 반대로 이름을 잘 지으면 그만큼 결과가 좋아집니다. `a, b -> c` 대신 `location, mood -> haiku`처럼 다른 부분은 그대로 두고 필드 이름만 의미 있게 지어도 더 나은 응답이 나옵니다. 그래서 이름 짓기는 DSPy에서 가장 싼 최적화입니다.

### 쉼표로 늘리는 입력과 출력, 인라인 타입

문자열 시그니처에 필드를 더하려면 쉼표로 이름을 이어 쓰면 됩니다. 예제가 주제 하나 대신 장소 `location`과 분위기 `mood`를 받게 바꿔 봅니다.

```python
# excerpt: 입력 두 개와 출력 두 개를 쓰는 문자열 시그니처
import dspy

haiku_bot = dspy.Predict("location, mood -> haiku, haiku_title")
result = haiku_bot(location="a quiet library", mood="mysterious")
print(result.haiku_title)
print(result.haiku)
```

출력 쪽도 같은 방식으로 늘어나며, 늘어난 출력 필드는 `result.haiku_title`처럼 이름으로 꺼냅니다.

필드마다 `name: type` 형식으로 타입을 붙일 수도 있습니다. `"location, mood, contains_pun: bool -> haiku"`는 말장난을 넣을지 여부를 불리언으로 받습니다. 호출할 때는 `contains_pun=True`처럼 Python 값을 그대로 넘기면 됩니다. 타입은 출력 필드에서 특히 쓸모가 큽니다. 하이쿠를 여러 편 받고 싶다면 필드 이름을 복수형으로 바꾸고 `list[str]` 타입을 지정합니다.

```python
# excerpt: 리스트 타입 출력 필드
import dspy

haiku_bot = dspy.Predict("location, mood -> haikus:list[str]")
result = haiku_bot(location="a sunny beach", mood="relaxed")
print(f"Generated {len(result.haikus)} haikus, here's the first:")
print(result.haikus[0])
```

지금까지 다룬 문자열 시그니처를 호출 인자와 꺼내는 출력 기준으로 정리해 둡니다.

| 시그니처 문자열 | 호출 인자 | 꺼내는 출력 |
| --- | --- | --- |
| `"location, mood -> haiku"` | `location`, `mood` | `result.haiku` |
| `"location, mood -> haiku, haiku_title"` | `location`, `mood` | `result.haiku`, `result.haiku_title` |
| `"location, mood, contains_pun: bool -> haiku"` | `location`, `mood`, `contains_pun=True` | `result.haiku` |
| `"location, mood -> haikus:list[str]"` | `location`, `mood` | `result.haikus[0]` |

이 예시에는 이름과 타입이 함께 의도를 전하고 있습니다. 복수형 `haikus`는 여러 편이 필요하다고 알리고, `list[str]`는 그 결과를 실제 Python 리스트로 받겠다고 정합니다. 인라인 타입을 지정하면 DSPy는 LM 출력을 요청한 타입으로 강제 변환하고, 변환할 수 없을 때는 명확한 경고를 띄웁니다. 프롬프트만으로 동작하는 시스템에서는 이런 종류의 실패가 조용히 묻히기 쉬운데, 인라인 타입이 그 실패를 드러냅니다. 자연어로 풀어 쓰기보다 코드로 표현하기 쉬운 구조라면 Pydantic 모델, `TypedDict`, `dataclass` 같은 풍부한 타입을 써서 LM에 구조의 세부를 전달할 수도 있습니다.

### docstring과 desc를 더하는 클래스 기반 시그니처

필드가 여러 개로 늘어나거나 섬세한 지시가 필요해지면 클래스 기반 시그니처로 옮길 때가 된 것입니다. 클래스 기반 시그니처는 문자열 시그니처와 같은 구조를 표현합니다. 여기에 뉘앙스를 더하는 수단 두 가지가 추가됩니다. 하나는 클래스 첫머리의 docstring이고, DSPy는 프롬프트를 만들 때 이를 작업 지시문으로 씁니다. 다른 하나는 필드별 `desc`이며, 필드 설명으로 쓰입니다.

```python
# excerpt: 클래스 기반 HaikuBot 시그니처와 호출
import dspy

class HaikuBot(dspy.Signature):
    """
    Write a classical haiku given the provided inputs.
    """
    location: str = dspy.InputField(desc="The setting of the poem")
    mood: str = dspy.InputField()
    haiku: str = dspy.OutputField()

haiku_bot = dspy.Predict(HaikuBot)
result = haiku_bot(location="a quiet library", mood="mysterious")
print(result.haiku)
```

모듈에 넘기는 방식은 문자열 시그니처와 같습니다. 렌더링된 시스템 지시문에서 두 군데가 달라집니다. 필드 목록에는 `location` 옆에 "The setting of the poem"이 붙습니다. 마지막 목표 문장은 자동 생성 문구 대신 docstring 내용인 "Write a classical haiku given the provided inputs."가 됩니다.

처음의 `"subject -> haiku"` 문자열 시그니처와 비교하면 차이가 이렇게 나뉩니다.

| 시스템 지시문 요소 | 문자열 시그니처 `"subject -> haiku"` | 클래스 기반 `HaikuBot` |
| --- | --- | --- |
| 입력 필드 목록 | 1. `subject` (str): | 1. `location` (str): The setting of the poem |
| 목표 문장 | Given the fields `subject`, produce the fields `haiku`. | Write a classical haiku given the provided inputs. |

docstring과 `desc`는 모두 선택 사항입니다. 시그니처가 이미 말하는 내용을 되풀이하거나, 규칙과 주의사항을 길게 늘어놓는 데 쓰지 않는 편이 좋습니다. 그런 세부 지침은 옵티마이저(Optimizer)가 채울 몫입니다. 다만 잘못 지은 필드 이름은 옵티마이저가 바로잡을 수 없으므로 이름부터 신중하게 정해야 합니다.

### Literal로 좁히는 값의 범위

평범한 `str`은 허용 범위가 너무 넓을 때가 있습니다. 값이 작고 고정된 집합 안에서 나와야 한다면, 표준 라이브러리 `typing`의 타입으로 범위를 묶어 LM도 호출자도 그 밖으로 벗어나지 못하게 합니다. 하이쿠 예제에 계절 필드를 더하면 다음과 같습니다.

```python
# excerpt: Literal 타입 season 필드를 더한 HaikuBot
from typing import Literal

import dspy

Season = Literal[
    "spring", "summer", "autumn", "winter",
]

class HaikuBot(dspy.Signature):
    """
    Write a classical haiku given the provided inputs.
    """
    location: str = dspy.InputField()
    mood: str = dspy.InputField()
    season: Season = dspy.InputField()
    haiku: str = dspy.OutputField()

haiku_bot = dspy.Predict(HaikuBot)
result = haiku_bot(location="Bodega Bay", mood="mysterious", season="autumn")
print(result.haiku)
```

이제 네 값 밖의 값이 오면 DSPy가 경고를 띄웁니다. 이 검사는 호출 시점에도, LM 응답을 파싱할 때에도 똑같이 적용됩니다. 미국식 표현인 `season="fall"`을 넘기면 다음 경고가 출력됩니다.

```text
WARNING dspy.predict.predict: Type mismatch for field 'season': expected Literal['spring', 'summer', 'autumn', 'winter'] based on given Signature, but the provided value is incompatible: fall.
```

`Literal`은 출력 필드에도 똑같이 쓸 수 있습니다. 하이쿠 예제를 잠시 벗어나 보면, 지원 티켓을 받아 긴급도 `urgency`와 담당 팀 `team`을 내는 `Triage` 시그니처는 출력 필드 `urgency`를 `Literal["low", "high"]`로 묶습니다. 분류처럼 출력이 몇 개의 레이블로 정해지는 작업이라면 출력 타입이 곧 정답 공간이 되므로, 채점 함수도 그만큼 단순해집니다.

### 이미지까지 받는 시그니처 필드

필드 타입은 텍스트에만 한정되지 않습니다. `dspy.Image`를 입력 필드 타입으로 쓰면 차트 이미지를 받아 제목, 추세, 데이터 포인트를 뽑아내는 멀티모달 작업도 같은 방식으로 선언할 수 있습니다.

```python
# excerpt: dspy.Image 입력 필드를 쓰는 멀티모달 시그니처
import dspy

class AnalyzeChart(dspy.Signature):
    """Describe the trend and key data points in a chart."""
    chart: dspy.Image = dspy.InputField()
    title: str = dspy.OutputField()
    trend: str = dspy.OutputField()
    data_points: list[dict] = dspy.OutputField()

analyze = dspy.Predict(AnalyzeChart)
analyze(chart=dspy.Image("quarterly_revenue.png"))
```

입력은 이미지이고, 출력은 문자열 두 개와 `list[dict]`입니다. 이처럼 입력과 출력의 종류가 섞여도 선언 방식은 앞의 하이쿠 시그니처와 다르지 않습니다. 시그니처에는 이 밖에도 출력 검증기, 여러 출력의 조합, 더 정교한 Pydantic 패턴 같은 기능이 있습니다.

## 모듈 호출에서 어댑터와 lm15 엔진을 거쳐 제공자에 이르는 요청 경로

모듈을 한 번 호출하면 DSPy는 먼저 설정된 LM이 있는지 확인합니다. 이어서 어댑터가 시그니처와 입력을 메시지로 바꾸고, 엔진이 그 메시지를 제공자(provider)의 프로토콜로 옮깁니다. 앞서 만든 네 줄짜리 `"subject -> haiku"` 프로그램으로 이 경로를 따라가 봅니다.

### 생성 시점에 끝나는 준비, 호출 시점에 시작되는 요청

`dspy.Predict(haiku_signature)`를 만드는 순간 일어나는 일은 세 가지입니다. 문자열을 시그니처 클래스로 파싱하고, 그 시그니처에 기본 지시문을 생성하고, 이 시그니처로 `Predict` 모듈을 인스턴스화합니다. 앞서 문자열 시그니처의 목표 문장으로 본 "Given the fields …" 문구가 이 단계에서 만들어진 지시문입니다. 모델과 통신하는 단계는 아직 하나도 없습니다.

`haiku_generator(subject="computer science")`를 호출하면 그때부터 요청이 시작됩니다. 아래 도식은 요청이 거치는 단계를 순서대로 정리한 것입니다.

```text
haiku_generator(subject="computer science")
        │
        ▼
 [설정 확인]  dspy 설정에 LM이 구성되어 있는가
        │
        ▼
 [어댑터]     시그니처 + 입력 ──▶ 시스템 메시지, 사용자 메시지
        │
        ▼
 [LM]         캐시 조회 ──▶ 엔진(lm15 / LiteLLM / 커스텀) ──▶ 제공자
        │
        ▼
 [어댑터]     응답 파싱 ──▶ 출력 필드 haiku
        │
        ▼
 [Predict]    Prediction 반환, 호출은 LM 기록에 남음
```

### 시스템 메시지와 사용자 메시지로 나뉘는 렌더링

어댑터는 앞뒤 두 군데에 관여합니다. 보낼 때는 시그니처를 메시지로 렌더링하고, 받을 때는 응답에서 출력 필드를 파싱합니다. `dspy.configure`에서 `adapter`를 지정하지 않으면 모듈은 `dspy.XMLAdapter(use_native_function_calling=True)`를 씁니다. LM이 네이티브 도구 호출을 지원하면 그 방식을 쓰고, 지원하지 않으면 텍스트 방식으로 처리합니다. `XMLAdapter`가 만드는 프롬프트에는 시그니처 지시문, 입출력 필드 스키마, 형식 지침, 입력값이 들어가고, 필드는 태그로 구분됩니다. 하이쿠 프로그램에서 생성된 시스템 메시지는 이렇습니다.

```text
Your input fields are:
1. `subject` (str):
Your output fields are:
1. `haiku` (str):
Output format (replace placeholders):
<haiku>
{haiku}
</haiku>
In adhering to this structure, your objective is:
Given the fields `subject`, produce the fields `haiku`.
```

클래스 기반 `HaikuBot`의 docstring과 `desc`가 들어가는 자리도 이 시스템 메시지입니다. 입력값은 시스템 메시지가 아니라 별도의 사용자 메시지로 템플릿화됩니다.

```text
<subject>
computer science
</subject>

Output format (replace placeholders):
<haiku>
{haiku}
</haiku>

Use this format for text outputs. Put field tags on separate lines. Write string values literally, without XML or JSON escaping.
```

모델도 같은 태그로 감싼 응답을 돌려줍니다. 어댑터가 `<haiku>` 안의 세 줄을 꺼내 출력 필드로 채우면 `Predict`가 이를 `Prediction` 객체에 담아 반환하고, 사용자는 `result.haiku`로 값을 읽습니다. 렌더링 규칙이 시그니처에서 나오므로 필드를 하나 추가하면 시스템 메시지의 스키마와 형식 지침이 함께 바뀝니다. 프롬프트를 손으로 고칠 일이 없습니다.

### 기본으로 켜진 캐시와 호출 기록

메시지는 LM에 도달하기 전에 캐시를 거칩니다. 캐싱은 기본으로 켜져 있어서 똑같은 호출에는 캐시된 응답이 돌아옵니다. 따라서 같은 입력으로 다시 호출해도 새로운 하이쿠가 나오지 않습니다. 샘플링 결과의 다양성을 보고 싶다면 아래 커스텀 엔진 예제처럼 `dspy.LM(..., cache=False)`로 캐시를 끄면 됩니다. 호출은 LM 기록에도 남습니다. 이 기록을 조회하는 `dspy.inspect_history`는 설정 과정에서 따로 다룹니다.

### 제공자 프로토콜로 옮기는 lm15 엔진

메시지를 실제 제공자 API로 바꾸는 일은 엔진이 맡습니다. DSPy는 내장 네이티브 lm15 엔진으로 공통 요청/응답 계약을 각 제공자의 프로토콜로 변환하며, lm15는 따로 설치할 필요가 없습니다. `dspy.LM`의 `engine` 인자로 엔진 선택 방식을 정합니다.

| `engine` 값 | 동작 |
| --- | --- |
| `"auto"` (기본값) | 네이티브를 우선하고, 지원하지 않는 경로·설정·표현에서는 제공자 I/O 전에 선택적 LiteLLM을 고를 수 있습니다. |
| `"lm15"` | 네이티브 엔진을 요구합니다. |
| `"litellm"` | 호환 엔진을 명시적으로 선택합니다. |

`"auto"`가 엔진을 고르는 시점은 요청을 보내기 전뿐입니다. 인증 실패, 타임아웃 같은 제공자 쪽 실패가 났다고 백엔드가 바뀌지는 않습니다. 그래서 오류가 나면 그 원인은 처음 고른 엔진의 경로에서 찾으면 됩니다. 개발 버전(main)에서는 내장 LM이 제공자와 엔진의 실패를 구조화된 DSPy 예외로 감쌉니다. 개발 버전(main) 기준으로는 `dspy.LMError`로 실패 전체를 한 번에 잡거나, 더 구체적인 하위 클래스로 경우별로 처리할 수 있습니다.

### 목록에 없는 게이트웨이를 등록하는 register_provider

사내 게이트웨이처럼 lm15의 내장 목록에 없는 제공자는 엔진을 새로 짜지 않아도 됩니다. 프로세스 단위로 선언만 하면 됩니다. 아래 예는 OpenAI 호환 채팅 API를 제공하는 `company` 게이트웨이를 등록합니다. 선언은 접근 정책, 와이어 방언, 서버의 철자를 설명하는 compat 정책으로 이루어지며, 코드의 각 요소가 맡는 역할은 다음 표에 정리했습니다.

| 코드 요소 | 선언하는 내용 |
| --- | --- |
| `ProviderDefinition.chat(...)` | 채팅 방식의 와이어 방언으로 제공자를 정의합니다. |
| `AccessPolicy(provider=..., env_keys=..., base_url=...)` | 접근 정책으로, 제공자 이름과 키를 읽을 환경 변수, 주소를 정합니다. |
| `auth_modes=("bearer",)` | 자격 증명을 보내는 인증 방식입니다. |
| `EndpointSupport(complete=True, stream=True, models=True)` | 엔드포인트가 지원하는 기능으로, 완성(complete)과 스트리밍(stream), 모델 목록(models)을 지원한다고 밝힙니다. |
| `OpenAIChatCompat(max_tokens_field=..., thinking_format=...)` | 서버가 쓰는 철자로, 최대 토큰 필드 이름과 추론 설정 형식을 지정합니다. `thinking_format="none"`인 와이어에서는 추론이 없습니다. |
| `aliases=("company-ai",)` | 모델 접두사로 함께 받을 다른 철자입니다. |
| `supports=ModelSupport(function_calling=True)` | 제공자 전체의 모델 지원 진술입니다. 모델별 진술은 `models={"private-v1": ModelSupport(...)}`로 하며, 어디에도 진술하지 않은 기능은 미지원으로 처리됩니다. |

```python
import dspy
from dspy.lm15 import AccessPolicy, EndpointSupport, ModelSupport, OpenAIChatCompat, ProviderDefinition

dspy.lm15.register_provider(
    ProviderDefinition.chat(
        AccessPolicy(
            provider="company",
            supports=EndpointSupport(complete=True, stream=True, models=True),
            auth_modes=("bearer",),
            env_keys=("COMPANY_API_KEY",),
            base_url="https://models.company.example/v1",
        ),
        compat=OpenAIChatCompat(max_tokens_field="max_tokens", thinking_format="reasoning_effort"),
        aliases=("company-ai",),  # also accept company_ai/ as a model prefix
    ),
    supports=ModelSupport(function_calling=True),  # assert only features your server supports
)

lm = dspy.LM("company/private-v1")  # or company_ai/private-v1
```

등록은 애플리케이션의 import 시점에, 이 제공자를 쓰는 LM을 만들기 전에 해야 합니다. 각 `dspy.LM`은 생성 시점에 있던 등록 정보에 묶여 수명 내내 그 정보를 씁니다. 따라서 `replace=True`로 다시 등록해도 영향을 받는 것은 그 뒤에 만든 LM뿐입니다. 같은 id로 다른 정의를 등록하려면 `replace=True`가 필요하고, 내장 제공자의 이름은 다시 할당할 수 없습니다. 등록이 끝나면 `api_key`, `api_base`, `timeout` 인자가 그대로 적용되고, 키를 주지 않으면 `COMPANY_API_KEY`를 읽습니다. 반면 `COMPANY_API_BASE` 환경 변수로는 선언된 주소를 바꿀 수 없습니다. 비용 정보를 받으려면 선언에 `metadata_namespaces`를 주어 번들된 정적 모델 메타데이터 스냅샷을 상속해야 합니다. 위 예제의 선언처럼 이 값이 없으면 아무것도 상속되지 않고 비용은 알 수 없음으로 보고됩니다.

### 호출을 통째로 맡는 커스텀 엔진

응답을 만드는 방식 자체가 HTTP API와 다르다면 엔진을 직접 구현합니다. 아래 `PiEngine`은 Pi CLI를 서브프로세스로 실행합니다. 어댑터가 렌더링한 시스템 지시문은 `request.system`으로, 마지막 사용자 메시지는 `request.messages[-1].text`로 받아 CLI에 넘기고, 결과를 lm15 `Response`로 감싸 돌려줍니다.

```python
import subprocess
import dspy
from dspy.lm15 import Message, Response, Usage

class PiEngine:
    def __init__(self, provider="openai-codex", model="gpt-6-astra"):
        self.provider = provider
        self.model = model

    def complete(self, request):
        result = subprocess.run(
            ["pi", "--print", "--no-session",
             "--provider", self.provider, "--model", self.model,
             "--append-system-prompt", request.system or ""],
            input=request.messages[-1].text,
            text=True, capture_output=True, check=True, timeout=120,
        )
        return Response(
            id=None, model=request.model,
            message=Message.assistant(result.stdout.strip()),
            finish_reason="stop", usage=Usage(),
        )

    def dump_state(self):
        return {"provider": self.provider, "model": self.model}

    @classmethod
    def load_state(cls, state):
        return cls(**state)
```

`Usage()`는 사용량을 DSPy에 보고하지 않았다는 뜻일 뿐, 토큰을 하나도 쓰지 않았다는 뜻이 아닙니다. 앞의 블록에 이어서 엔진을 `dspy.LM`에 넣고, `set_lm`으로 모듈에 붙입니다.

이 데모는 기본 `XMLAdapter` 대신 `ChatAdapter`를 전역 어댑터로 지정합니다. `use_json_adapter_fallback=False`는 아래에서 말하는 어댑터 폴백을 끄고, `cache=False`와 `num_retries=0`은 캐시와 LM 재시도를 끕니다.

```python
import dspy

dspy.configure(adapter=dspy.ChatAdapter(use_json_adapter_fallback=False))

haiku_generator = dspy.Predict("subject -> haiku")
haiku_generator.set_lm(dspy.LM("pi", engine=PiEngine(), cache=False, num_retries=0))
haiku_generator(subject="computer science")
```

여기서 `"pi"`는 기록에 표시되는 모델 이름표일 뿐입니다. 실제 CLI 인자는 엔진이 가진 provider와 model로 정해집니다. 커스텀 엔진은 연결을 직접 소유하므로, `api_key`나 `timeout` 같은 연결 설정을 `dspy.LM`에 넘기면 `ValueError`가 납니다. 이런 값은 엔진 생성자에 넘겨야 합니다. 비동기 엔진은 `async def complete(request)`를 구현한 엔진이며, 커스텀 `engine=`과 함께 `async_engine=`으로 `dspy.LM`에 넘깁니다. 동기 엔진과 비동기 엔진은 한 쌍으로 다루며, 종류가 맞는지 생성 시점에 검증합니다. `lm.copy(engine=...)`는 두 엔진을 모두 교체하고, `engine`을 언급하지 않는 `copy`는 기존 쌍을 그대로 유지합니다. DSPy는 빌려 쓴 커스텀 엔진에 `close`나 `aclose`를 호출하지 않으므로 정리는 호출한 쪽의 책임입니다. `dump_state`와 `load_state`는 프로그램을 저장할 때 쓰이며, 저장과 로드의 신뢰 설정은 프로그램 저장 방식을 설명할 때 함께 다룹니다.

이 데모 엔진은 마지막 사용자 텍스트와 평문 시스템 프롬프트만 전달합니다. 이전 메시지, 생성 옵션, DSPy가 선언한 도구는 전달하지도 검증하지도 않습니다. 동기 방식만 지원합니다. `PiEngine`이 넘기는 `--print` 모드는 사용량, 비용, 도구 이벤트를 드러내지 않습니다. 정확한 종료 사유와 사용량 집계가 필요하면 `--mode json`을 써야 합니다. 앞서 본 메시지 렌더링 결과 중 이 엔진이 실제로 쓰는 것은 일부뿐입니다. 퓨 샷 데모나 대화 기록에 의존하는 프로그램을 이 엔진 위에서 돌리면 그 부분이 모델에 전달되지 않습니다.

## 작업은 그대로 두고 실행 전략만 바꾸는 모듈: Predict, ChainOfThought, ReAct

모듈은 시그니처가 실행되는 방식을 정합니다. 그래서 작업 정의는 그대로 둔 채 추론을 추가하거나, 앙상블을 돌리거나, 도구를 쓰도록 바꿀 수 있습니다. 지금까지 하이쿠 프로그램을 실행한 `Predict`가 기초 모듈입니다. 그 위에서 `ChainOfThought`와 `ReAct`가 어떻게 다르고 각각 언제 쓰는지가 모듈 계층을 이해하는 출발점입니다.

### 시그니처에 reasoning 필드를 덧붙이는 ChainOfThought

앞서 만든 클래스 기반 `HaikuBot`을 `Predict` 대신 `ChainOfThought`에 넘겨 봅니다. `ChainOfThought`는 최종 답을 내기 전에 LM이 먼저 추론하도록 유도하는 모듈입니다. 시그니처도 호출 방식도 `Predict`를 쓸 때와 같습니다.

```python
# excerpt: 앞서 정의한 HaikuBot 시그니처를 모듈만 바꿔 실행하는 부분
reasoning_haiku_bot = dspy.ChainOfThought(HaikuBot)
result = reasoning_haiku_bot(location="Bodega Bay", mood="mysterious", season="autumn")
print(result.haiku)
```

겉으로는 그대로지만 내부에서는 DSPy가 시그니처를 고쳐, 시를 쓰기 전에 추론하라고 모델에 지시합니다. 이때 새로 추가된 출력 필드 `reasoning`에 모델이 내놓은 근거가 담깁니다. `result.reasoning`을 출력하면 안개, 파도, 갈매기를 고른 이유와 5-7-5 음절 구성에 관한 설명을 볼 수 있습니다. 단순한 모듈이지만 전략을 바꾸려면 모듈만 교체하면 된다는 점을 잘 보여 줍니다.

### 이름과 docstring이 곧 스키마가 되는 Python 함수 도구

장소 이름만 받은 하이쿠 작성기는 보데가 베이의 가을 날씨를 그럴듯하게 짐작하다가 틀리기도 합니다. 도구를 주면 프로그램이 시를 쓰기 전에 장소를 조사하고, 그 결과를 근거로 표현을 고를 수 있습니다. DSPy의 도구는 매개변수에 타입 힌트가 있고 docstring이 달린 평범한 Python 함수입니다. DSPy는 함수 이름, 매개변수, docstring을 읽어 LM에 보낼 지시문을 만듭니다. 아래 두 함수는 `wikipedia` 라이브러리(`pip install wikipedia`)로 검색과 본문 조회를 맡습니다.

```python
import wikipedia

def wikipedia_search(query: str) -> list[str]:
    """Search Wikipedia for the given query and return a list of page titles."""
    return wikipedia.search(query)

def get_wikipedia_page(title: str) -> str:
    """Get the content of a Wikipedia page given its title."""
    return wikipedia.page(title).content
```

`dspy.ReAct`는 `wikipedia_search`라는 이름, 그 docstring, 필수 문자열 인자 `query`를 담은 도구 스키마를 모델에 제시합니다. 활성 어댑터는 이 스키마를 네이티브 함수 호출 메타데이터로 렌더링하거나, 형식을 갖춘 프롬프트 텍스트로 렌더링합니다. 기본 `XMLAdapter`가 네이티브 도구 호출과 텍스트 방식 가운데 하나를 고르는 규칙은 앞서 설명했습니다. 스키마가 이름에서 나오므로 도구 이름도 시그니처 필드처럼 신중하게 지어야 합니다. `wikipedia_search`와 `query`처럼 기능과 역할이 드러나는 이름이 좋습니다.

### Predict가 고르고 Python이 실행하는 ReAct 루프

ReAct는 추론 시점에 도는 루프 전략입니다. 모델은 추론한 뒤 도구로 행동하고, 한 턴에 도구 여러 개를 요청하면 DSPy가 이를 순서대로 실행합니다. 내부 구조는 단순합니다. `dspy.Predict` 모듈이 구조화된 도구 호출을 고르고, Python 코드가 제어 흐름을 맡아 그 호출을 순차 실행한 뒤 결과를 `dspy.History`에 기록합니다. 아래 도식은 이 흐름을 그린 예시입니다.

```text
            ┌──────────────────────────────────────────┐
            ▼                                          │
 [dspy.Predict]  History를 보고 다음 도구 호출 선택     │
            │                                          │
            ├── 일반 도구 호출 ──▶ [Python] 순차 실행 ──▶ History에 생각·호출·결과 기록
            │
            └── submit(haiku=...) ──▶ 루프 종료, 타입 있는 출력 반환
```

루프를 끝내는 장치는 ReAct가 추가하는 내부 `submit` 도구입니다. 이 도구의 인자는 시그니처의 타입 지정 출력 필드이고, 모델은 작업을 마치면 최종 출력을 넣어 `submit`을 호출합니다. 따로 추출하는 단계는 없습니다. `ChainOfThought`로 답을 다시 뽑아내는 패스도 없습니다. 따라서 `HaikuBot`의 경우 출력 필드 `haiku`가 `submit`의 인자가 됩니다. 앞서 만든 두 도구와 기존 `HaikuBot`이면 에이전트를 정의할 수 있습니다.

```python
# excerpt: 위의 두 도구와 앞서 정의한 HaikuBot으로 에이전트를 만드는 부분
haiku_bot = dspy.ReAct(HaikuBot, tools=[wikipedia_search, get_wikipedia_page])
result = haiku_bot(location="Camp Meeker", mood="pensive", season="summer")
print(result.haiku)
```

이 호출에서 에이전트는 세 단계를 거쳤습니다. 먼저 "Camp Meeker"를 검색해 "Camp Meeker, California"를 포함한 결과 아홉 개를 얻었습니다. 이어 그 페이지 본문을 가져온 뒤, 최종 `haiku`를 넣어 `submit`을 호출했습니다. 출력된 시는 이렇습니다.

```text
Redwood shadows breathe
Summer creek whispers old tales
Quiet mind lingers
```

### 모델 턴을 세는 max_iters와 마지막 제출 시도

루프를 몇 번 돌지는 모델이 정하지만, `max_iters`로 상한을 둘 수 있습니다.

```python
# excerpt: 루프를 모델 턴 4회로 제한한 에이전트
haiku_bot = dspy.ReAct(HaikuBot, tools=[wikipedia_search, get_wikipedia_page], max_iters=4)
```

`max_iters`가 세는 단위는 도구 호출 개수가 아니라 모델 턴입니다. 예를 들어 첫 턴에서 모델이 `wikipedia_search` 두 번과 `get_wikipedia_page` 한 번을 한꺼번에 요청했다면, 도구는 세 번 실행되지만 예산에서 빠지는 것은 1턴입니다. 네 턴이 지나도록 `submit`이 없으면 ReAct는 `submit`을 요청하는 마지막 호출을 한 번 더 보냅니다. 그것마저 실패하면 불완전한 출력을 돌려주지 않고 예외를 발생시킵니다. 그래서 에이전트를 감싸는 코드는 반쯤 채워진 `Prediction`이 아니라 예외를 처리하도록 짜야 합니다.

### 출력 필드와 함께 돌아오는 history와 termination_reason

ReAct의 반환값에는 `HaikuBot`에 선언한 출력 필드와 함께 `history`, `termination_reason`이 들어 있습니다. `ChainOfThought`와 달리 ReAct는 `reasoning` 필드를 따로 만들지 않습니다. 최종 설명까지 받고 싶다면 시그니처에 출력 필드로 직접 선언해야 합니다. `history`는 생각, 도구 호출, 결과를 구조화된 이벤트로 담은 `dspy.History`입니다. 에이전트가 예상과 다르게 움직였다면 가장 먼저 이것부터 읽어야 합니다.

```python
# excerpt: 위 에이전트 호출 결과의 이벤트를 하나씩 출력
for event in result.history.messages:
    print(event)
```

도구 중에 비동기 함수가 있으면 같은 에이전트를 `await haiku_bot.acall(location="Camp Meeker", mood="pensive", season="summer")`처럼 `acall`로 실행합니다. `ChainOfThought`로 바꿀 때는 시그니처와 호출 방식이 `Predict` 때와 같았고, `ReAct`로 바꿀 때도 기존 `HaikuBot` 시그니처를 그대로 쓰고 도구만 더했습니다.

## 메트릭으로 프로그램을 컴파일하는 옵티마이저: 부트스트랩 퓨 샷에서 GEPA까지

옵티마이저는 예제와 점수 함수를 받아 품질이 수렴할 때까지 프로그램의 프롬프트를 자동으로 조정합니다. 도구가 평범한 Python 함수였듯이 메트릭도 함수입니다. 출력을 채점하는 함수를 정의하면 DSPy가 그 점수에 맞춰 더 나은 프로그램을 만들어 냅니다. 이 과정을 컴파일이라고 부르며, 최적화 대상은 프롬프트에 그치지 않고 가중치까지 포함합니다.

조정은 사용자가 고른 모델을 기준으로 이루어집니다. 그래서 작고 저렴한 모델이 손으로 프롬프트를 쓴 프런티어 모델과 비슷한 성능을 내거나 앞서는 경우가 흔합니다. 하이쿠 프로그램의 메트릭을 예로 들어 보겠습니다. 생성된 시가 5-7-5 음절을 지키면 0.5점, 입력한 `season`의 계절감이 드러나면 0.5점을 주는 함수를 생각할 수 있습니다. 정답 하이쿠를 미리 써 둘 필요가 없고, 결과를 판정하는 규칙만 있으면 됩니다.

### 프로그램·훈련셋·메트릭을 받아 새 프로그램을 돌려주는 텔레프롬프터

DSPy 초기 논문은 옵티마이저를 텔레프롬프터(teleprompter)라고 불렀습니다. 텔레프롬프터는 프로그램, 훈련셋, 메트릭을 입력으로 받아 최적화된 새 프로그램을 반환합니다. 이때 중간 단계의 레이블은 요구하지 않습니다. 앞서 만든 ReAct 에이전트를 예로 들면, 어떤 검색어를 써야 했는지나 어느 페이지를 열어야 했는지를 일일이 적어 둘 필요가 없습니다. 최종 출력을 채점할 수 있으면 충분합니다.

교사 프로그램(teacher program)을 지정하는 방법도 있습니다. 비싼 프로그램이 교사가 되어 저렴한 프로그램을 지도하도록 둘을 묶는 방식입니다. 하이쿠 작성기라면 큰 모델로 돌리는 버전이 교사가 되고, 배포할 작은 모델 버전이 학생이 됩니다.

### 메트릭을 통과한 트레이스만 데모로 남기는 BootstrapFewShot

같은 논문은 컴파일러가 후보를 만드는 과정을 다음과 같이 설명합니다. 컴파일러는 먼저 프로그램 안의 고유한 `Predict` 모듈을 재귀적으로 모두 찾습니다. 이어 `BootstrapFewShot`이 교사 프로그램을 훈련 입력에 대해 실행합니다. 교사를 지정하지 않았다면 zero-shot 상태의 프로그램 자체가 교사가 됩니다. 실행 결과 가운데 메트릭을 통과한 다단계 트레이스만 골라 데모로 삼습니다. 나쁜 예는 버리고 좋은 예를 데모 후보로 쓰는 방식이라, 프로그램 안의 모든 시그니처에 대해 잠재적 레이블을 얻게 됩니다. 하이쿠 앙상블에 이 흐름을 적용하면 아래 도식과 같습니다.

```text
훈련 입력 (location, mood, season) × N
            │
            ▼
[교사 프로그램 실행] ── 모든 Predict 모듈의 입력·출력을 트레이스로 기록
            │
            ▼
[메트릭 채점] ──── 통과 ──▶ 트레이스 전체를 각 Predict의 퓨 샷 데모 후보로 저장
            │
            └──── 실패 ──▶ 폐기
```

흐름을 구체적으로 따라가 보겠습니다. 다음은 가상의 예입니다. 훈련 입력 여러 개로 교사를 돌렸더니 그중 일부가 메트릭을 통과했다고 합시다.

> **핵심:** 메트릭은 최종 출력만 채점하지만, 통과한 실행의 트레이스 전체를 남기기 때문에 레이블이 없던 중간 단계에도 예제가 생깁니다.

논문은 수학 문장제(GSM8K)로 이 방식의 효과를 측정했습니다. GPT-3.5와 llama2-13b-chat 등에서 일반 모듈을 조합하고 부트스트랩 컴파일을 적용하자 정확도가 4–20%에서 49–88%로 올랐습니다. 저자들은 이 향상이 문자열 프롬프트를 손보는 데서가 아니라 알맞은 일반 모듈을 조합하는 데서 나왔다고 설명합니다.

### 같은 트레이스를 가중치로 옮기는 BootstrapFinetune

`BootstrapFinetune`은 부트스트랩 퓨 샷 방식을 가중치 최적화 쪽으로 옮긴 변형입니다. 이름의 "bootstrapped"는 프로그램을 훈련 입력에 직접 실행하고, 모든 모듈에서 나온 트레이스를 기록해 파인튜닝에 쓴다는 뜻입니다. 동작은 이렇습니다. 레이블 없는 훈련셋의 각 질문마다 교사 프로그램이 추론을 생성하고 클래스를 고릅니다. 이 과정이 트레이스로 남고, 학생 프로그램의 각 모듈을 학습시키는 데이터가 됩니다. 퓨 샷 방식은 트레이스를 프롬프트 안의 데모로 붙였습니다. 이 방식은 같은 트레이스로 작은 모델의 가중치를 증류(distillation)한다는 점이 다릅니다.

레이블이 있으면 `metric`을 함께 넘길 수 있습니다. 그러면 파인튜닝 데이터를 만들기 전에 프로그램 실행 궤적을 그 메트릭으로 걸러냅니다. 메트릭이 하는 일은 `BootstrapFewShot`과 같아서, 실패한 실행을 버리는 필터입니다. 실험 플래그, 학습 설정, 분류 과제에서 나온 결과는 최적화·평가 워크플로에서 다룹니다.

### 실패한 궤적을 자연어로 반성해 프롬프트를 진화시키는 GEPA

GEPA(Genetic-Pareto)는 시행착오에서 상위 수준의 규칙을 자연어 반성(reflection)으로 학습하는 프롬프트 옵티마이저입니다. GEPA는 추론, 도구 호출, 도구 출력이 담긴 궤적을 샘플링합니다. 그 궤적을 자연어로 반성해 문제를 진단하고, 프롬프트 수정안을 제안한 뒤 직접 테스트합니다. 그리고 자신이 시도한 결과들의 파레토 프런티어(Pareto frontier)에서 서로 보완되는 교훈을 결합합니다.

하이쿠 에이전트에 대입해 보겠습니다. 다음은 가상의 상황입니다. 앞서 본 `history`에 검색은 했지만 본문을 읽지 않은 채 `submit`한 궤적이 있다고 합시다. 반성 단계에서는 "장소 페이지 본문을 확인한 뒤 계절 묘사를 고를 것" 같은 규칙이 수정안으로 나올 수 있습니다. 이런 수정안이 여러 개 쌓이면, 어떤 수정안은 음절 규칙에서 강하고 다른 수정안은 계절감에서 강할 수 있습니다. 하나의 최고점 후보만 남기지 않고 파레토 프런티어의 여러 후보에서 교훈을 합치는 이유가 이런 상호 보완에 있습니다.

GEPA 논문의 저자들은 희소한 스칼라 보상에서 얻는 정책 경사보다 언어의 해석 가능한 성질이 LLM에 훨씬 풍부한 학습 매체가 된다고 주장합니다. 비교 대상으로 든 GRPO 같은 강화학습은 새 과제를 배우는 데 수천 번의 롤아웃이 필요한 경우가 많다고 지적합니다. 논문 초록이 보고한 수치는 아래 표에 모았습니다.

| 비교 대상 | GEPA 결과 |
| --- | --- |
| GRPO (6개 과제) | 평균 6%, 최대 20% 높은 성능 |
| GRPO 롤아웃 수 | 최대 35x 적은 롤아웃 |
| MIPROv2 | 10% 넘게 앞섬 |
| MIPROv2, AIME-2025 | 정확도 +12% |

표를 보면 GEPA는 가중치를 바꾸는 강화학습보다 적은 실행 예산으로 더 높은 점수를 냈고, 기존 프롬프트 옵티마이저인 MIPROv2보다도 앞섰습니다. 어느 쪽이든 출발점은 같습니다. 출력을 채점하는 메트릭과 훈련 예제가 있어야 하고, DSPy에서는 이 둘을 `dspy.GEPA`에 넘겨 컴파일합니다. 하이쿠 앙상블에 실제로 `dspy.GEPA`를 호출하고 dev 세트로 점수를 재는 과정은 최적화·평가 워크플로에서 이어집니다.

## 설치, dspy.LM 연결, 전역 configure로 시작하는 네 줄 하이쿠 프로그램

첫 프로그램을 돌리는 데 필요한 설정은 셋입니다. 패키지를 설치하고, `dspy.LM` 객체를 만든 뒤, `dspy.configure`로 그 객체를 기본 LM으로 지정하면 됩니다.

### pip 한 줄로 끝나는 설치와 선택적 LiteLLM extra

DSPy는 Python 3.10 이상에서 동작하며, `pip install dspy`나 가상 환경에서 `uv add dspy`로 설치합니다. 앞서 본 네이티브 lm15 엔진은 패키지에 포함되어 있습니다. 선택적 LiteLLM 호환 엔진이 필요할 때만 `pip install "dspy[litellm]"`로 extra를 추가합니다. 네이티브 경로로 임포트하고 호출할 때는 LiteLLM이 필요하지 않습니다. extra를 설치하지 않은 상태에서 호출이 호환 엔진을 선택하면, DSPy는 설치 명령을 담은 오류를 냅니다.

### "provider/model" 문자열로 만드는 dspy.LM

모델 연결은 `dspy.LM` 클래스가 맡습니다. `"provider/model"` 형식의 문자열과 API 키를 넘겨 객체를 만듭니다. 키를 인자로 넘기지 않고 환경 변수로 줄 수도 있습니다. 제공자별 모델 문자열과 인증 방식은 아래 표에 정리했습니다.

| 서비스 | 예시 모델 | 설정 |
| --- | --- | --- |
| Anthropic | `anthropic/claude-sonnet-4-5-20250929` | `ANTHROPIC_API_KEY` or `api_key=` |
| Google AI Studio | `gemini/gemini-2.5-pro` | `GEMINI_API_KEY` or `api_key=` |
| Azure OpenAI | `azure/your-deployment-name` | `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` (resource root) |
| Vertex AI Gemini | `vertex:gemini-2.0-flash` | Application Default Credentials, `GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION` |
| Local Ollama | `ollama_chat/llama3.2:1b` | Start Ollama and pull the model; the native route supplies its local address and placeholder key |

Vertex는 다른 행과 구분자가 다릅니다. 네이티브 Vertex는 자체 경로인 `vertex:`를 쓰고, LiteLLM의 `vertex_ai/` 접두사나 `vertex_project`·`vertex_location` 인자는 쓰지 않습니다. `GOOGLE_CLOUD_LOCATION`의 기본값은 `global`이므로, 리전이 중요한 환경에서는 값을 명시해야 합니다. 네이티브 Responses 엔드포인트를 쓰려면 `model_type="responses"`를 지정합니다. `model_type="text"`는 선택적 LiteLLM 호환이 있어야 동작합니다.

표에 없는 서버라도 bearer 인증을 쓰는 OpenAI 호환 Chat Completions 서버라면 `api_base`를 지정해 연결할 수 있습니다. 사내 vLLM이나 게이트웨이가 여기에 해당합니다.

```python
import dspy

lm = dspy.LM(
    "openai/your-model-name",
    api_base="https://your-provider.example/v1",
    api_key="YOUR_PROVIDER_KEY",
)
```

목록에 없는 서비스는 앞서 본 `register_provider`로 등록하거나, 선택적 LiteLLM 호환이나 커스텀 엔진을 씁니다.

### 스크립트 상단에서 한 번 부르는 dspy.configure

`dspy.configure(lm=lm)`를 호출하면 그 LM이 프로세스 안의 모든 DSPy 프로그램이 쓰는 기본 제공자가 됩니다. 호출 위치는 스크립트나 노트북 상단이 적당합니다. 설정한 값은 `dspy.configure`를 다시 호출할 때까지 유지됩니다. `lm`에는 모델 문자열을 그대로 넘기면 안 되고, `dspy.LM` 객체를 넘겨야 합니다.

하이쿠 프로그램은 연결 확인부터 시작합니다. 아래 블록은 LM을 직접 호출해 연결을 점검한 뒤, 네 줄짜리 하이쿠 작성기를 실행하고, 실제로 오간 프롬프트를 출력합니다.

```python
import dspy

lm = dspy.LM("openai/gpt-5-nano", api_key="YOUR_OPENAI_API_KEY")
dspy.configure(lm=lm)

print(lm("What is the capital of France?"))

haiku_signature = "subject -> haiku"
haiku_generator = dspy.Predict(haiku_signature)
result = haiku_generator(subject="computer science")
print(result.haiku)

dspy.inspect_history(n=1)
```

LM을 직접 호출하면 `['The capital of France is Paris.']`처럼 문자열 리스트가 돌아옵니다. `dspy.inspect_history(n=1)`는 가장 최근 호출에서 포맷된 프롬프트와 LM이 반환한 문자열을 보여 줍니다. 앞서 본 XMLAdapter의 시스템·사용자 메시지가 여기서 그대로 출력됩니다.

같은 `dspy.configure`로 다른 설정도 지정합니다. 어댑터를 바꾸려면 `adapter=dspy.JSONAdapter()`를 함께 넘깁니다. 토큰 사용량을 보려면 다음 호출처럼 `track_usage`를 켭니다.

```python
import dspy

dspy.configure(
    lm=dspy.LM("gemini/gemini-3-flash-preview"),
    track_usage=True,
    async_max_workers=4,
)
```

`track_usage`의 기본값은 `False`이고, 켜면 LM 호출마다 토큰 수를 기록합니다. `async_max_workers`와 `dspy.Parallel`의 스레드 수인 `num_threads`는 둘 다 기본값이 `8`입니다. 호출 기록은 기본적으로 최대 `10000`개 항목까지 보관합니다(`max_history_size`).

### 블록 단위 재정의를 맡는 dspy.context와 스레드 제약

대부분의 코드에 같은 기본값을 적용할 때는 `configure`를 쓰고, 한 호출이나 한 블록에만 다른 설정을 적용할 때는 `dspy.context`를 씁니다. 멀티스레드 환경에서는 이 구분을 꼭 지켜야 합니다. `dspy.configure`를 다시 호출할 수 있는 스레드는 처음 호출한 스레드뿐이고, 다른 스레드가 호출하면 `RuntimeError`가 납니다. 워커 스레드, 비동기 태스크, `dspy.Parallel` 블록 안에서 설정을 잠시 바꾸려면 `dspy.context`를 씁니다. 개발 버전(main)에서 `dspy.configure`는 전역 변경, `dspy.context`는 블록 내 변경을 맡으며 둘 다 스레드 안전합니다. 하이쿠 작성기를 한 번만 다른 모델로 돌리고 싶다면, 다음처럼 호출을 `with dspy.context(...)` 블록으로 감쌉니다.

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-5-nano", api_key="YOUR_OPENAI_API_KEY"))
haiku_generator = dspy.Predict("subject -> haiku")

with dspy.context(lm=dspy.LM("openai/gpt-5-mini", api_key="YOUR_OPENAI_API_KEY")):
    result = haiku_generator(subject="computer science")
    print(result.haiku)

result = haiku_generator(subject="distributed systems")
print(result.haiku)
```

블록 안의 호출만 `gpt-5-mini`를 쓰고, 블록이 끝나면 이후 호출은 `configure`로 지정한 기본 LM으로 돌아갑니다.

## Python 제어 흐름으로 짜는 사용자 정의 모듈: 하이쿠 앙상블과 큰 모델 심판

여러 모듈을 하나로 묶을 때 별도의 체이닝 API는 필요하지 않습니다. `dspy.Module`을 상속한 클래스 안에서 평범한 Python 제어 흐름으로 시그니처들을 조합하면 새 모듈이 됩니다. 이렇게 만든 사용자 정의 모듈은 작업을 이름이 붙은 독립 단계로 나눕니다.

### `__init__`의 하위 모듈과 `forward`의 실행 순서

하이쿠 작성기에 앙상블이 필요한 이유는 품질의 편차입니다. LLM이 쓰는 시는 잘 나올 때도 있고 밋밋할 때도 있어서, 여러 번 생성한 뒤 가장 나은 후보를 고르면 성공할 확률이 올라갑니다. 모듈을 만들 때 작성할 함수는 둘입니다. `__init__`에서 초기 상태와 하위 모듈을 정의하고, `forward`에서 입력을 받아 하위 모듈들을 차례로 거친 뒤 조합한 출력을 반환합니다.

다음 `HaikuEnsemble`은 앞서 만든 Wikipedia 도구 두 개를 그대로 씁니다. 판정 단계에는 더 큰 모델을 지정했습니다.

```python
# excerpt: 앞서 ReAct 에이전트용으로 정의한 wikipedia_search, get_wikipedia_page 도구가 있어야 합니다
import dspy

class HaikuEnsemble(dspy.Module):
    def __init__(self, n: int = 3):
        super().__init__()
        self.n = n
        # Module 1 generates several haikus
        self.writer = dspy.ReAct(
            "location, season, mood, num_haikus: int -> haikus: list[str]",
            tools=[wikipedia_search, get_wikipedia_page],
            max_iters=5
        )
        # Module 2 picks the most evocative
        self.judge = dspy.ChainOfThought(
            "location, season, mood, candidates: list[str] -> most_evocative_index: int"
        )

    def forward(self, location: str, season: str, mood: str):
        candidates = self.writer(
            location=location, season=season, mood=mood, num_haikus=self.n,
        ).haikus
        # Call a much larger model to evaluate our haikus
        with dspy.context(lm=dspy.LM("openai/gpt-5.4")):
            verdict = self.judge(
                location=location, season=season, mood=mood, candidates=candidates,
            )
        return dspy.Prediction(
            haiku=candidates[verdict.most_evocative_index],
            candidates=candidates,
            reasoning=verdict.reasoning,
        )
```

`writer`는 앞서 만든 ReAct 프로그램과 거의 같습니다. 달라진 곳은 두 군데입니다. 초안 개수를 지정하는 입력 필드 `num_haikus`가 새로 생겼고, 출력 필드는 문자열 `list`로 바뀌어 후보를 여러 개 돌려줍니다. `judge`는 위치·계절·분위기와 후보 하이쿠를 받아 가장 인상적인 하이쿠의 인덱스를 고릅니다. `judge`가 ChainOfThought이므로 `verdict`에는 앞서 본 `reasoning` 필드가 함께 채워집니다. 실행 순서는 코드에 적힌 그대로입니다. `forward`가 두 모듈을 순서대로 실행하고, 고른 하이쿠와 전체 후보, 판정 근거를 하나의 `dspy.Prediction`으로 돌려줍니다.

호출은 다른 모듈과 똑같습니다. 이번에는 후보를 다섯 개 생성합니다.

```python
ensemble = HaikuEnsemble(n=5)
result = ensemble(location="Bodega Bay", season="autumn", mood="inspired")
```

이 호출에서 선택된 하이쿠는 다음과 같았습니다.

```text
Mist hugs the harbor
Crimson gulls glide over tide
Leaves whisper to fog
```

`result.reasoning`에는 심판이 이 후보를 고른 이유가 담깁니다. 이 실행에서는 항구의 안개와 갈매기, 가을 분위기를 한꺼번에 담아냈다는 근거를 들었습니다.

### 심판 호출에만 적용한 큰 모델

작성기와 심판에 서로 다른 모델을 쓰는 데는 `with dspy.context(lm=...)` 한 줄이면 충분합니다. 이 문이 새 컨텍스트를 열어 심판 호출에만 다른 모델을 지정합니다. 앞서 본 블록 단위 재정의를 그대로 `forward` 안에 넣은 형태입니다. 그래서 `writer`의 ReAct 루프는 `dspy.configure`로 설정한 기본 LM으로 돌고, 판정 한 번만 `openai/gpt-5.4`로 보냅니다. 후보를 여러 개 만드는 데는 호출이 많이 들고, 그중 하나를 고르는 데는 호출이 한 번뿐입니다. 어느 단계에 비싼 모델을 쓸지를 이 구분에 맞춰 정하면 됩니다.

### 분해로 얻는 격리, 재사용, 감사, 채점 가능성

하이쿠는 작은 예제지만, 프로그램이 복잡해지고 실패 양상이 드러날수록 분해할 이유가 늘어납니다. 사용자 정의 모듈로 얻는 이점은 다음과 같습니다.

- **컨텍스트 격리**: 조사 단계가 후보 주제를 여럿 검토하더라도 최종 작성 호출에는 고른 주제 하나만 보여 줍니다.
- **재사용**: 잘 튜닝한 Wikipedia 조사 하위 모듈은 하이쿠 전용이 아니어서, 근거가 필요한 다른 프로그램에도 붙일 수 있습니다.
- **값싼 모델로 라우팅**: 근거 수집처럼 쉬운 작업은 작은 모델이 여러 번 빠르게 처리하고, 섬세한 최종 작성은 강한 모델이 한 번 맡습니다.
- **사용자 정의 제어 흐름**: 예를 들어 NLP 라이브러리로 음절 수를 세어 운율이 맞지 않으면 작성기를 다시 부를 수 있습니다.
- **독립적인 감사**: 하위 모듈은 각각 별도 객체이고 호출도 `inspect_history`에 따로 기록되므로, 이상한 동작이 나오면 해당 하위 모듈만 따로 호출해 무엇을 반환했는지 확인할 수 있습니다.
- **평가와 최적화**: 하이쿠 하나를 단독으로 채점하기는 어렵지만, 셋 중 최선을 고르는 일은 훨씬 쉽습니다.

마지막 항목은 다음 단계인 최적화와 바로 이어집니다. 좋은 하이쿠의 기준은 차원이 너무 많아서 깔끔하게 점수를 매기기 어렵습니다. 분해하면 실제로 채점할 수 있는 하위 작업이 떨어져 나오고, 그 덕분에 평가와 최적화가 가능해집니다.

## GEPA 컴파일과 BootstrapFinetune 증류로 이어지는 최적화·평가 워크플로

최적화 절차는 세 단계입니다. 예제를 `dspy.Example`로 준비하고, 메트릭과 함께 옵티마이저에 넘겨 컴파일한 뒤, 따로 떼어 둔 dev 세트에서 `dspy.Evaluate`로 점수를 잽니다.

### 메트릭과 `auto` 예산만 받는 GEPA 컴파일

예시 호출에서 GEPA 생성자에는 메트릭과 `auto="medium"` 예산 수준만 넘어갑니다. `compile`에는 최적화할 프로그램과 훈련셋을 넘기고, 돌아온 프로그램은 JSON 파일 하나로 저장합니다. 아래 블록은 같은 호출에 하이쿠 앙상블의 이름을 넣었습니다.

```python
# excerpt: haiku_metric과 haiku_trainset은 미리 정의되어 있어야 합니다
optimizer = dspy.GEPA(metric=haiku_metric, auto="medium")

optimized = optimizer.compile(ensemble, trainset=haiku_trainset)

optimized.save("haiku_ensemble_v2.json")
```

훈련 예제는 `dspy.Example`로 만듭니다. `with_inputs`에는 입력으로 쓸 키를 적습니다. 예를 들어 하이쿠 예제는 `dspy.Example(location="Bodega Bay", season="autumn", mood="inspired").with_inputs("location", "season", "mood")`처럼 씁니다. 하이쿠에는 정답이 하나로 정해져 있지 않아서 정확 일치로는 채점할 수 없습니다. 그래서 `haiku_metric`은 LM 심판에게 점수를 매기게 하는 방식으로 짤 수 있습니다.

```python
import dspy

haiku_judge = dspy.ChainOfThought("location, season, mood, haiku -> score: int")

def haiku_metric(example, pred, trace=None):
    return haiku_judge(
        location=example.location, season=example.season, mood=example.mood, haiku=pred.haiku,
    ).score
```

이렇게 심판이 매긴 점수는 판단이 들어간 값이라 흔들릴 수 있습니다. 그래서 가중치까지 바꾸는 증류는 정확 일치로 채점할 수 있는 Banking77 의도 분류로 따라가겠습니다.

### 실험 플래그와 로컬 GPU가 필요한 BootstrapFinetune

이 분류 튜토리얼은 DSPy 2.6.0 이상과 `pip install datasets`를 요구하고, 현재는 추론에 로컬 GPU가 필요합니다. 로컬 추론 서버로는 SGLang을 씁니다. 파인튜닝 패키지는 `uv pip install -U torch transformers==4.48.3 accelerate trl peft`로 설치합니다. 분류기는 `text`를 받아 Banking77 클래스 중 하나를 `Literal` 라벨로 내는 ChainOfThought 문자열 시그니처입니다. 교사는 `gpt-4o-mini`, 학생은 `Llama-3.2-1B-Instruct`이고, 훈련셋은 레이블 없는 쿼리 500개입니다.

```python
import dspy
import random
from typing import Literal
from datasets import load_dataset
from dspy.datasets import DataLoader
from dspy.clients.lm_local import LocalProvider

CLASSES = load_dataset("PolyAI/banking77", split="train", trust_remote_code=True).features['label'].names
kwargs = dict(fields=("text", "label"), input_keys=("text",), split="train", trust_remote_code=True)
raw_data = [
    dspy.Example(x, label=CLASSES[x.label]).with_inputs("text")
    for x in DataLoader().from_huggingface(dataset_name="PolyAI/banking77", **kwargs)[:1000]
]
random.Random(0).shuffle(raw_data)

classify = dspy.ChainOfThought(f"text -> label: Literal{CLASSES}")

student_lm_name = "meta-llama/Llama-3.2-1B-Instruct"
student_lm = dspy.LM(model=f"openai/local:{student_lm_name}", provider=LocalProvider(), max_tokens=2000)
teacher_lm = dspy.LM('openai/gpt-4o-mini', max_tokens=3000)

student_classify = classify.deepcopy()
student_classify.set_lm(student_lm)
teacher_classify = classify.deepcopy()
teacher_classify.set_lm(teacher_lm)

unlabeled_trainset = [dspy.Example(text=x.text).with_inputs("text") for x in raw_data[:500]]

dspy.settings.experimental = True  # fine-tuning is an experimental feature

optimizer = dspy.BootstrapFinetune(num_threads=16)
classify_ft = optimizer.compile(student_classify, teacher=teacher_classify, trainset=unlabeled_trainset)
classify_ft.get_lm().launch()
```

파인튜닝은 실험 기능이어서 `dspy.settings.experimental = True`를 먼저 켭니다. `compile`은 교사 프로그램을 훈련 입력마다 실행해 학습 데이터를 만들고, 학생 프로그램의 LM을 파인튜닝한 새 LM 인스턴스로 교체합니다. 이때 원래의 `student_lm` 객체는 바뀌지 않습니다. 학습된 모델은 로컬 모델이므로 `launch()`로 직접 띄워야 합니다.

실제 학습 설정은 생성자의 `train_kwargs`로 조정합니다. 여기에는 `device`, `use_peft`, `num_train_epochs`, `per_device_train_batch_size`, `gradient_accumulation_steps`, `learning_rate`, `max_seq_length`, `packing`, `bf16`, `output_dir`을 넣을 수 있습니다. 체크포인트 위치는 `DSPY_FINETUNEDIR`로 정하고, 설정하지 않으면 `DSPY_CACHEDIR`를 씁니다. GPU는 `CUDA_VISIBLE_DEVICES`로 고릅니다. 이 값을 지정하지 않았는데 `transformers`의 기본 GPU가 이미 사용 중이면 `OutOfMemoryError`가 날 수 있습니다. 레이블이 있으면 `metric`을 생성자에 넘길 수 있습니다. 이 경우 옵티마이저는 파인튜닝 데이터를 만들기 전에 프로그램 실행 궤적을 메트릭으로 거르므로, 메트릭을 통과한 교사 궤적만 학습 데이터에 들어갑니다. 이때는 레이블이 있는 예제를 훈련셋으로 넘깁니다.

```python
# excerpt: metric은 아래 평가 단계에서 정의하는 정확 일치 메트릭
optimizer = dspy.BootstrapFinetune(num_threads=16, metric=metric)
classify_ft = optimizer.compile(student_classify, teacher=teacher_classify, trainset=raw_data[:500])
```

### `dspy.Evaluate`로 잰 dev 세트 점수

평가에는 추론은 무시하고 라벨의 정확 일치만 보는 메트릭을 씁니다.

```python
devset = raw_data[500:600]

metric = (lambda x, y, trace=None: x.label == y.label)
evaluate = dspy.Evaluate(devset=devset, metric=metric, display_progress=True, display_table=5, num_threads=16)
evaluate(classify_ft)
```

같은 dev 세트에서 잰 세 프로그램의 점수를 한 표에 모았습니다.

| 프로그램 | 학습 데이터 | dev 정확 일치 |
|---|---|---|
| 교사(`gpt-4o-mini`, 파인튜닝 없음) | 없음 | 55.00 / 100 (55.0%) |
| 1B 학생, 메트릭 없이 증류 | 레이블 없는 쿼리 500개 | 51.00 / 99 (51.5%) |
| 1B 학생, `metric`으로 궤적 필터링 | 레이블 있는 예제 500개 | 85.00 / 98 (86.7%) |

레이블 없이 증류한 1B 모델은 교사에 조금 못 미쳤습니다. 레이블 500개로 궤적을 거르자 교사의 기본 성능을 크게 넘었습니다. 학습이 끝난 모델이 실제로 어떤 프롬프트를 받는지 보려면 `classify_ft`를 한 번 호출하고 `dspy.inspect_history()`를 부릅니다. 이 함수는 가장 최근 LM 호출에서 오간 프롬프트와 응답을 출력합니다. 출력에는 `Literal` 제약이 붙은 출력 필드가 보이고, 모델은 먼저 추론을 적은 뒤 라벨을 냅니다.

점수를 시간에 따라 추적하려면 `mlflow.start_run` 안에서 평가를 실행합니다. `result = evaluate_correctness(classify_ft)`처럼 평가 객체가 돌려준 값을 `result`에 받은 다음, `mlflow.log_metric("exact_match", result.score)`로 점수를 기록합니다. 다음 실험으로 넘어가기 전에는 `classify_ft.get_lm().kill()`로 파인튜닝 모델을 종료해 GPU 메모리를 비웁니다.

## 상태 전용 JSON과 전체 프로그램 저장, 그리고 MLflow 트레이싱

최적화한 프로그램은 학습된 상태만 JSON으로 저장하는 방식이 기본입니다. 불러올 때는 클래스 정의를 가진 코드가 그 상태를 새 인스턴스에 다시 얹습니다.

### 경로 모양으로 정해지는 세 가지 저장 방식

`.save(path)`는 경로의 확장자로 모드를 정하고, 확장자가 없는 경로도 하나의 모드로 취급합니다.

| 구분 | 호출 | 저장 내용 | 불러오기 |
|---|---|---|---|
| 상태 전용 JSON | `save("haiku_ensemble.json")` | `dump_state(json_mode=True)` 결과와 의존성 버전 `metadata` 블록 | 같은 방식으로 만든 인스턴스의 `.load()` |
| 상태 전용 PKL | `save("haiku_ensemble.pkl")` | 같은 상태 dict의 cloudpickle | `.load(..., allow_pickle=True)` |
| 전체 프로그램 | `save("haiku_ensemble/", save_program=True)` | `program.pkl`(`self`의 cloudpickle)과 `metadata.json` | `dspy.load(..., allow_pickle=True)` |

JSON에는 최적화된 지시문과 퓨 샷 데모가 들어가고, 프로그램 구조는 들어가지 않습니다. 파일은 2칸 들여쓰기로 출력됩니다. 작고 사람이 읽을 수 있으며 공유해도 안전하고, 버전 관리에서 diff를 보기도 쉬워서 보통은 이 방식을 씁니다. 예측기 하나의 상태는 `traces`, `train`, `demos`, `signature`, `lm`으로 이루어지고, 데모 안의 Pydantic 객체는 일반 dict로 바뀌어 저장됩니다. 시그니처 상태의 `instructions`는 docstring이며, GEPA 같은 옵티마이저가 다시 쓰는 부분이 바로 이것입니다. 필드 이름과 타입은 파일에 저장되지 않고, 로드할 때 살아 있는 Signature 클래스에서 다시 만들어집니다. 그래서 상태를 적용하려면 먼저 코드에서 프로그램을 평소처럼 인스턴스화해야 합니다. PKL 형식은 상태 안에 JSON으로 왕복할 수 없는 객체가 있을 때 씁니다. 저장할 때 로드에 `allow_pickle=True`가 필요하다는 경고가 남습니다.

전체 프로그램 모드의 경로는 디렉터리 형태여야 합니다. 확장자가 붙은 경로를 넘기면 오류가 나고, 디렉터리가 없으면 새로 만듭니다. 개발 버전 문서는 프로그램과 함께 의존성 버전 같은 메타데이터도 저장해야 해서 디렉터리를 요구한다고 설명합니다. 최적화한 하이쿠 앙상블에 두 모드를 적용하면 이렇게 됩니다.

```python
# excerpt: optimized는 앞서 최적화한 HaikuEnsemble
# 상태 전용: 작은 파일, 로드 전에 프로그램을 다시 만들어야 함
optimized.save("haiku_ensemble.json")

# 전체 프로그램: 디렉터리, 클래스를 다시 정의하지 않고 복원
optimized.save("haiku_ensemble/", save_program=True)
```

전체 프로그램은 사전 인스턴스화 없이 복원됩니다.

```python
# excerpt: HaikuEnsemble 클래스는 앞서 정의한 사용자 정의 모듈
import dspy

program = HaikuEnsemble(n=5)  # 저장할 때와 같은 생성 방식
program.load("haiku_ensemble.json")

shipped = dspy.load("haiku_ensemble/", allow_pickle=True)

# 저장물에는 API 키가 없으므로 로드한 뒤 LM을 설정
dspy.configure(lm=dspy.LM("openai/gpt-5-nano", api_key="YOUR_OPENAI_API_KEY"))

result = program(location="Bodega Bay", season="autumn", mood="inspired")
print(result.haiku)

shipped_result = shipped(location="Bodega Bay", season="autumn", mood="inspired")
print(shipped_result.haiku)
```

상태 적용은 깊은 복사본에서 먼저 검증한 뒤 실제 모듈에 반영됩니다. 검증 단계에서 실패하면 실제 모듈은 바뀌지 않습니다. 전체 프로그램 저장은 로드하는 쪽에 Python 클래스 정의가 없을 때 고릅니다. 최적화한 프로그램을 다른 팀에 넘기거나, 개발한 저장소와 다른 저장소에서 서비스하는 경우가 여기에 해당합니다. 이때 `HaikuEnsemble`을 정의한 모듈을 `modules_to_serialize`에 넘기면 클래스가 값으로 피클링됩니다. 넘기지 않으면 피클에는 import 경로만 기록되어, 로더가 그 경로를 import하지 못할 때 로드가 깨집니다.

### LM 설정과 엔드포인트를 따로 다루는 보안 플래그

저장 파일에는 최적화된 지시문, 데모, 시그니처 메타데이터가 들어 있고, API 키, 제공자 선택, temperature 같은 LM 클라이언트 설정은 들어 있지 않습니다. 이 분리는 의도된 설계여서, 로드한 뒤 LM을 설정하면 같은 프로그램을 원하는 모델에 연결할 수 있습니다. 예외도 있습니다. `set_lm`으로 붙인 LM은 프로그램의 저장 상태에 포함됩니다. 이 경우에도 모델 이름, `model_type`, 캐시 여부, 재시도 횟수, kwargs는 저장되지만 `api_key`는 빠집니다. 이 제외는 코드에 고정되어 있어 되돌리는 플래그가 없습니다.

로드에는 플래그가 둘 있고, 각각 다른 위험을 막습니다. 기본값 `allow_pickle=False`는 `.pkl` 파일과 전체 프로그램 디렉터리의 로드를 거부합니다. 이 설정은 `Module.load`와 `dspy.load`에 모두 적용됩니다. 피클은 임의 코드를 실행할 수 있으므로, 이 플래그를 켜는 행위가 곧 파일을 신뢰한다는 호출자의 확인입니다. 저장된 디렉터리에는 실행 가능한 Python이 들어 있으니 신뢰할 수 있는 출처의 프로그램만 로드해야 합니다. 다른 하나인 기본값 `allow_unsafe_lm_state=False`는 상태를 로드할 때 LM 설정에서 `api_base`, `base_url`, `model_list`를 지웁니다. 저장된 엔드포인트가 사내 전용 URL이거나 폐기된 호스트일 수 있고, 모델 목록이 더는 유효하지 않을 수도 있기 때문입니다. 원래 엔드포인트 설정이 필요하면 `True`를 넘깁니다. 두 플래그 중 어느 쪽을 켜도 API 키는 복원되지 않으며, 자격 증명은 로드하는 쪽에서 새로 설정합니다.

모든 저장물에는 Python, DSPy, cloudpickle 버전이 기록됩니다. 로드할 때 현재 프로세스의 버전과 다르면 경고만 남기고 로드를 계속합니다. 저장 형식은 하위 호환을 목표로 하므로 이전 버전 DSPy로 만든 저장물도 새 버전에서 로드됩니다. 경고가 뜨면 릴리스 노트를 확인하는 계기로 삼으면 됩니다.

### MLflow 저장과 autolog 트레이싱

MLflow는 DSPy와 네이티브로 통합되며, 프롬프트와 최적화 진행 과정을 트레이스로 시각화합니다. 설정은 네 단계로, 마지막 단계에서 트레이싱을 켭니다.

```python
# 사전 준비: pip install "mlflow>=2.20", 별도 터미널에서 mlflow ui --port 5000
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("DSPy")
mlflow.dspy.autolog()
```

![DSPy 프로그램 실행을 보여주는 MLflow 트레이스 화면](https://dspy.ai/current/tutorials/classification_finetuning/mlflow-tracing-classification.png)

프로그램 자체를 MLflow에 저장하면 고정된 의존성 환경 메타데이터가 함께 기록되고, 성능과 비용도 프로그램과 나란히 추적되며, 실험을 공유하는 방식으로 팀과 결과를 나눌 수 있습니다.

```python
# excerpt: optimized는 앞서 컴파일한 HaikuEnsemble
import mlflow

with mlflow.start_run(run_name="optimized_haiku_ensemble"):
    model_info = mlflow.dspy.log_model(
        optimized,
        artifact_path="model",  # MLflow 안에서 쓸 임의의 이름
    )

loaded = mlflow.dspy.load_model(model_info.model_uri)
```

Databricks의 MLflow 트레이싱 통합 문서에 따르면, 컴파일은 DSPy 모듈을 수백에서 수천 번 호출할 수 있으므로 MLflow는 컴파일 중에 기본적으로 트레이스를 만들지 않습니다. 같은 문서는 자동 트레이싱이 켜진 상태에서 DSPy 내장 평가 스위트를 실행하면 트레이스가 자동으로 생기고, 관련 매개변수를 `False`로 두면 끌 수 있다고 설명합니다.

## 채점 가능한 단계에서 빛나고 레이블 없는 작업에서 약해지는 DSPy의 적용 범위

DSPy가 제값을 하는 작업은 두 조건을 갖춥니다. 출력을 함수로 채점할 수 있어야 하고, 한 번 컴파일한 결과를 오래 재사용해야 합니다.

### 메트릭과 데이터가 먼저 있어야 하는 최적화

앞서 본 옵티마이저는 프로그램, 훈련셋, 메트릭을 입력으로 받습니다. 세 입력 가운데 메트릭과 데이터가 빠지면 옵티마이저가 할 일이 사라집니다. 「DSPy vs LangChain: Programming Prompts vs Building Agents」는 레이블 데이터가 없거나 출력을 함수로 채점할 수 없으면 DSPy 최적화의 효과가 약하다고 보고, 데이터셋부터 만들라고 권합니다.

하이쿠 예제도 같은 경로를 거쳤습니다. 시 한 편의 좋고 나쁨을 점수로 매기기는 어렵습니다. 반면 후보 셋 중 최선을 고르는 일은 쉽습니다. 그래서 앙상블로 작업을 나눠 채점 가능한 하위 작업을 따로 떼어낸 것이 최적화의 출발점이 되었습니다. 레이블 없이 교사 프로그램의 트레이스로 학생 모델을 학습시키는 BootstrapFinetune 경로도 있습니다. 다만 Banking77 사례에서도 결과를 잴 때는 레이블과 정확 일치 메트릭으로 dev 세트를 평가했습니다. 학습 데이터에 레이블이 없어도 평가용 레이블은 따로 준비해야 합니다.

### 재사용으로 상쇄되는 컴파일 비용

같은 글은 컴파일 비용이 프로그램 버전마다 한 번 컴파일해 재사용할 때만 상쇄된다고 지적합니다. GEPA 논문은 강화학습 기반 미세조정 방법인 GRPO보다 롤아웃을 최대 35배 적게 썼다고 보고했지만, 컴파일에는 여전히 LM 호출 비용이 듭니다. 시그니처나 모듈 구성이 매주 바뀌는 초기 탐색 단계라면 바뀔 때마다 다시 컴파일해야 합니다. 구조가 안정된 뒤 컴파일하고, 그 결과를 앞서 설명한 상태 전용 JSON으로 고정해 배포하는 흐름이 비용 면에서 맞습니다.

### LangGraph와 나누는 역할

DSPy 모듈 안에서도 평범한 Python 제어 흐름으로 여러 단계를 엮을 수 있고, ReAct는 도구 호출 루프를 직접 돌립니다. 이미 LangGraph 같은 도구로 에이전트의 상태 전이와 분기를 짜 둔 시스템이라면 다른 조합을 고를 만합니다. 앞의 비교 글이 소개하는 패턴에서는 LangGraph가 제어 흐름을 맡고, DSPy는 점수화할 수 있는 한 단계의 프롬프트만 최적화합니다. 같은 글은 이 조합이 설계 패턴일 뿐 문서화된 통합이 아니어서 두 프로젝트를 직접 연결해야 한다고 덧붙입니다. 하이쿠 예제에 대입하면, 예를 들어 그래프의 한 노드가 컴파일된 심판 모듈을 불러 후보를 고르는 모습이 됩니다.

### 운영에서 부딪히는 실패 모드

앞선 내용에서 이미 본 동작 가운데 운영 중에 놓치기 쉬운 것을 모으면 다음과 같습니다.

- `Literal`에 없는 값은 예외 없이 타입 불일치 경고만 남깁니다. 엄격한 검증이 필요하면 로그를 감시해야 합니다.
- ReAct는 `max_iters` 안에 `submit`하지 못하면 마지막 제출을 한 번 더 시도하고, 그것도 실패하면 예외를 던집니다.
- 필드 이름은 옵티마이저가 고치지 않으므로, 이름을 잘못 지으면 컴파일로도 바로잡히지 않습니다.
- 상태를 로드하면 기본적으로 `api_base` 같은 엔드포인트 설정이 지워집니다. 버전이 달라도 경고만 내고 로드를 계속합니다.
- 디렉터리로 저장한 프로그램은 실행 가능한 Python을 담고 있으므로 신뢰할 수 있는 출처에서 온 것만 로드해야 합니다.

이 글의 판단은 이렇습니다. 분류, 추출, 판정처럼 정답이나 채점 기준을 코드로 쓸 수 있는 단계가 있고, 그 단계를 작은 모델로 옮겨 비용을 줄이고 싶다면 DSPy를 먼저 검토할 만합니다. 반대로 평가 데이터가 없고 품질을 사람의 감으로만 판단하는 작업이라면, 프레임워크를 고르기 전에 메트릭과 dev 세트부터 만드는 편이 낫습니다. 제어 흐름이 복잡한 에이전트라면 오케스트레이션은 기존 도구에 두고, 채점할 수 있는 노드만 DSPy로 컴파일하는 조합이 도입 위험이 가장 작습니다.

- - -

### Sources
* [DSPy: Program, don't prompt, your LLMs](https://dspy.ai/current/)
* [Program, don't prompt - DSPy](https://dspy.ai/current/getting-started/program-dont-prompt/)
* [Your first program - DSPy](https://dspy.ai/current/getting-started/first-program/)
* [Class-based signatures - DSPy](https://dspy.ai/current/getting-started/class-based-signatures/)
* [Expanding signatures - DSPy](https://dspy.ai/current/getting-started/expanding-signatures/)
* [Changing modules - DSPy](https://dspy.ai/current/getting-started/changing-modules/)
* [Tools with ReAct - DSPy](https://dspy.ai/current/getting-started/react-and-tools/)
* [Classification Finetuning - DSPy](https://dspy.ai/current/tutorials/classification_finetuning/)
* [Setting up DSPy - DSPy](https://dspy.ai/current/getting-started/installation/)
* [configure - DSPy](https://dspy.ai/current/api/utils/configure/)
* [Custom LM Engines - DSPy](https://dspy.ai/current/tutorials/custom_lm_engines/)
* [Composing modules - DSPy](https://dspy.ai/current/getting-started/composing-modules/)
* [Saving and loading - DSPy](https://dspy.ai/current/diving-deeper/saving-and-loading/)
* [Saving and loading - DSPy](https://dspy.ai/current/getting-started/saving-and-loading/)
* [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/html/2310.03714)
* [&#91;2507.19457&#93; GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457)
* [Traçage de DSPy &#124; Databricks on AWS](https://docs.databricks.com/aws/fr/mlflow3/genai/tracing/integrations/dspy)
* ["DSPy vs LangChain: Programming Prompts vs Building Agents"](https://resources.rework.com/tools/ai-data-infra/dspy-vs-langchain)
* [dspy/docs/docs/learn/programming/language_models.md at main · stanfordnlp/dspy · GitHub](https://github.com/stanfordnlp/dspy/blob/main/docs/docs/learn/programming/language_models.md)
* [dspy/docs/docs/tutorials/saving/index.md at main · stanfordnlp/dspy · GitHub](https://github.com/stanfordnlp/dspy/blob/main/docs/docs/tutorials/saving/index.md)
