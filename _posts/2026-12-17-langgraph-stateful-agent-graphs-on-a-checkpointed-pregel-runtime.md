---
layout: post
title: "LangGraph: Stateful Agent Graphs on a Checkpointed Pregel Runtime"
date: 2026-12-17 23:47:30
description: "LangGraph의 상태 그래프, 리듀서, 체크포인트, 인터럽트 기반 승인, 재시도와 타임아웃을 계산기 에이전트 예제로 단계별로 정리합니다. 대화 메모리와 스트리밍부터 PostgreSQL 영속성과 트레이싱 운영 구성까지 다룹니다."
categories: ["Tech Guides", "Agentic-AI"]
tags: ["Checkpointing", "Pregel-Supersteps", "Human-in-the-Loop-Interrupts", "Long-Term-Memory-Store", "Retry-and-Timeout-Policies", "Agentic-AI"]
cover: /assets/images/agentic-ai.jpg
use_math: true
---
## TL;DR

LangGraph는 장기 실행 상태 유지 에이전트를 위한 저수준 오케스트레이션 프레임워크이자 런타임입니다. 워크플로를 공유 상태·노드·엣지의 그래프로 정의하고, 결정론적 단계와 LLM 단계를 한 그래프 안에 섞을 수 있습니다. 노드는 상태를 받아 업데이트를 돌려주고, 상태 키에 붙은 리듀서가 그 업데이트를 현재 값과 합칩니다. 실행 중에야 모양이 정해지는 흐름은 두 객체가 맡습니다. 팬아웃은 `Send`가, 상태 갱신과 다음 노드 라우팅을 함께 하는 일은 `Command`가 처리합니다. 그래프는 노드를 하나씩 부르지 않고, Pregel 방식의 메시지 전달에 따라 슈퍼스텝 단위로 실행됩니다. 병렬 노드는 한 슈퍼스텝을 공유하고, 순차 노드는 슈퍼스텝을 따로 씁니다. 체크포인트는 이 슈퍼스텝의 경계마다 만들어집니다.

`thread_id`로 묶인 체크포인트는 대화 연속성, 사람 개입, 타임 트래블, 장애 허용에 쓰이고, 스토어는 사용자 선호 같은 데이터를 스레드를 넘어 보관합니다. `stream`과 `astream`은 실행 중의 출력을 이터레이터로 내보내며, 스트림 모드로 받을 데이터의 종류를 고릅니다. `interrupt()`는 그래프 상태를 저장한 뒤 재개될 때까지 무기한 기다리고, `Command`로 다시 호출하면 그 재개 값이 `interrupt()`의 반환값이 됩니다. 노드가 슈퍼스텝 중간에 실패해도 같은 스텝에서 성공한 노드의 쓰기는 남아 있어서, 재개할 때 그 노드들은 다시 실행되지 않습니다. Python SDK에서 실패한 노드는 재시도 정책이 먼저 처리하고, 재시도가 모두 소진된 뒤에야 오류 처리기가 실행되며, 노드별 타임아웃과 오류 처리기를 쓰려면 `langgraph>=1.2`가 필요합니다. 주의할 점도 하나 있습니다. interrupt나 재시도 뒤에는 노드가 함수 처음부터 다시 실행되므로, 그 앞에 둔 부수 효과는 재실행해도 안전하게 설계해야 합니다. 상태와 제어 흐름을 직접 다뤄야 하는 장기 실행 에이전트, 곧 체크포인트·사람 승인·재개가 필요한 경우라면 LangGraph를 고르는 편이 맞습니다. 한 번 호출하고 끝나는 단순한 체인이라면 LangGraph 위에 구축된 LangChain의 에이전트 추상화로 시작하는 편이 가볍습니다.

## 상태와 제어 흐름을 명시적으로 다루는 에이전트 오케스트레이션 계층

LangGraph는 장기 실행 상태 유지 에이전트를 위한 저수준 오케스트레이션 프레임워크이자 런타임이며, 워크플로를 공유 상태(state), 노드(node), 엣지(edge)로 이루어진 그래프로 정의합니다.

### 단순 호출 루프로는 버티기 어려운 장기 실행 에이전트

모델을 호출하고, 응답에 도구 호출이 있으면 실행하고, 그 결과를 넣어 다시 호출하는 `while` 루프는 데모용으로는 충분합니다. 그런데 에이전트가 실제 업무에 들어가면 요구가 늘어납니다. 대화가 여러 요청에 걸쳐 이어지면 이력을 프로세스 메모리 바깥 어딘가에 보관해야 합니다. 도구 실행 전에 사람이 승인해야 하는 경우도 있습니다. 이때 루프는 그 자리에서 멈춘 뒤, 몇 시간 뒤 다른 프로세스에서 같은 지점부터 다시 이어져야 합니다. 외부 API가 중간에 실패하면 앞서 끝낸 단계를 잃지 않고 실패한 단계만 다시 시도할 수 있어야 합니다. 이런 요구를 루프 안에서 직접 처리하다 보면 저장, 재개, 재시도 코드가 비즈니스 로직과 뒤섞입니다. 상태가 무엇이고 다음에 어느 단계로 가는지가 코드 곳곳에 흩어지기도 합니다.

이 글은 처음부터 끝까지 하나의 예제를 키워 갑니다. 모델 호출 노드와 도구 실행 노드가 조건부 엣지(conditional edge)로 이어진 계산기 에이전트에 "Add 3 and 4."를 묻는 예제입니다. 예를 들어 그 흐름은 다음과 같은 고리입니다.

```text
START ──▶ llm_call ──(도구 호출 있음)──▶ tool_node ──┐
             ▲                                      │
             └──────────────────────────────────────┘
          llm_call ──(도구 호출 없음)──▶ END
```

이 고리에 대화 메모리, 사용자별 선호 저장, 스트리밍, 도구 실행 전 승인, 재시도와 타임아웃을 차례로 붙이고, 마지막에는 운영용 영속성과 트레이싱까지 더합니다.

### 프롬프트가 아니라 실행을 다루는 런타임 기본 요소

LangGraph는 손으로 작성한 결정론적 단계와 LLM이 판단하는 단계를 같은 그래프 안에 섞도록 허용합니다. LangGraph의 관심사는 지속 실행(durable execution), 스트리밍, 휴먼 인 더 루프(human-in-the-loop) 같은 오케스트레이션 기능입니다. 프롬프트나 에이전트 아키텍처는 정해 두지 않습니다. 제공하는 런타임 기능은 다음과 같습니다.

- 영속성: 상태를 체크포인트(checkpoint)로 저장하고, 실패나 일시정지 뒤 그 지점부터 재개합니다.
- 휴먼 인 더 루프: 실행을 멈추고 상태를 확인하거나 수정한 뒤 계속 진행합니다.
- 메모리: 스레드(thread) 단위의 단기 상태와 세션을 넘나드는 장기 메모리를 다룹니다.
- 스트리밍: 그래프가 도는 동안 토큰, 상태 업데이트, 그 밖의 이벤트를 내보냅니다.

단순 호출 루프로는 버티기 어려웠던 세 가지 요구는 이 목록에 그대로 대응합니다. 대화 이력 보관은 메모리와 영속성이, 승인 대기는 휴먼 인 더 루프가, 실패 후 재개는 영속성이 맡습니다. 각 기능의 동작 원리와 코드는 체크포인트 구조, 메모리, 스트림 모드, 인터럽트, 장애 허용을 다루는 뒤쪽 절에서 하나씩 설명합니다.

### LangChain 제품군 안에서 LangGraph가 놓이는 자리

LangGraph는 단독으로 동작하며, 필요하면 다른 LangChain 제품과 함께 쓸 수 있습니다.

![LangChain 제품군과의 연동을 나타내는 LangChain 아이콘](https://mintcdn.com/langchain-5e9cc07a/nQm-sjd_MByLhgeW/images/brand/langchain-icon.png?fit=max&auto=format&n=nQm-sjd_MByLhgeW&q=85&s=663b30f85baf99ad708b97e05da2a5a4)

모델과 도구 연동에 LangChain을 함께 쓰는 경우가 많지만, LangGraph가 LangChain을 요구하지는 않습니다. 오픈소스 스택과 플랫폼에서 각 제품이 맡는 역할은 다음과 같습니다.

| 제품 | 역할 |
|---|---|
| Deep Agents | LangGraph 위에서 계획, 서브에이전트, 파일시스템 도구, 컨텍스트 관리를 제공하는 에이전트 하네스 |
| LangChain | 모델, 도구, 에이전트 루프를 위한 추상화와 통합을 제공하는 에이전트 프레임워크 |
| LangGraph | 지속 실행, 스트리밍, 휴먼 인 더 루프, 영속성을 맡는 오케스트레이션 런타임 |
| LangSmith | 프레임워크와 무관하게 트레이싱, 평가, 프롬프트, 배포를 다루는 플랫폼 |

상위 수준의 에이전트 루프부터 쓰고 싶다면 Deep Agents나 LangChain 에이전트로 시작하고, 상태와 제어 흐름을 명시적으로 통제해야 할 때 LangGraph를 고릅니다. 두 선택지를 어떤 기준으로 가를지는 마지막 절의 선택 기준에서 다룹니다.

## 공유 상태, 리듀서, 엣지, 그리고 Send·Command로 만드는 동적 제어 흐름

Graph API에서는 노드가 공유 상태를 받아 업데이트를 돌려주고, 엣지가 다음에 실행할 노드를 고릅니다. 실행 중에야 모양이 정해지는 흐름은 `Send`와 `Command`가 맡습니다. `Send`는 노드를 동적으로 호출해 팬아웃(fan-out)하고, `Command`는 상태를 업데이트하면서 다음 노드로 라우팅합니다. 인터럽트(interrupt) 이후의 재개도 `Command`가 맡습니다.

### 상태 스키마에서 compile까지 이어지는 최소 그래프

그래프는 상태를 정의하고 노드와 엣지를 추가한 뒤 컴파일하는 순서로 만듭니다. `invoke`나 `stream`을 호출하려면 그 전에 반드시 컴파일해야 합니다. 가장 작은 예시는 다음과 같습니다.

```python
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    text: str

def node_a(state: State):
    return {"text": state["text"] + "a"}

graph = (
    StateGraph(State)
    .add_node("node_a", node_a)
    .add_edge(START, "node_a")
    .add_edge("node_a", END)
    .compile()
)

graph.invoke({"text": ""})
# {'text': 'a'}
```

`TypedDict`로 선언한 `State`가 그래프 전체가 공유하는 상태 스키마입니다. 노드 `node_a`는 상태 전체를 받지만 바뀐 키만 담은 딕셔너리를 반환합니다. 계산기 에이전트도 같은 뼈대를 씁니다. 상태에는 메시지 목록이 들어가고, `llm_call`과 `tool_node`가 노드, 두 노드를 잇는 분기가 조건부 엣지가 됩니다. 실제 코드는 뒤의 첫 `invoke` 예제에서 작성합니다.

### 현재 값과 노드 업데이트를 합치는 리듀서

리듀서(reducer)는 인자가 둘인 함수입니다. 왼쪽 인자는 해당 키의 현재 상태 값이고, 오른쪽 인자는 노드가 그 키에 반환한 업데이트입니다. 런타임은 둘을 합친 결과를 새 값으로 씁니다.

```python
# excerpt: 리듀서가 새 값을 만드는 방식
new_value = reducer(left=current_state[key], right=node_update[key])
```

리듀서는 `Annotated`로 상태 키에 붙입니다.

```python
from typing import Annotated

from typing_extensions import TypedDict

def append_strings(left: list[str], right: list[str]) -> list[str]:
    """Combine the existing state value (left) with a node update (right)."""
    return left + right

class State(TypedDict):
    tags: Annotated[list[str], append_strings]
```

이 리듀서에 `left=["draft"]`, `right=["review"]`를 넣으면 `["draft", "review"]`가 나옵니다. 노드는 새로 생긴 항목만 반환하면 되고, 앞서 쌓인 값과 합치는 일은 리듀서가 처리합니다. 계산기 에이전트의 메시지 목록도 모델 응답과 도구 결과가 번갈아 쌓여야 하므로 이런 누적형 리듀서를 붙입니다. 여러 워커가 같은 키에 쓰는 팬아웃에서도 그 업데이트를 합치는 것이 리듀서이며, 아래 `Send` 설명에서 다시 이어집니다.

### invoke의 경계만 좁히는 입력·출력 스키마

대부분의 그래프는 상태 스키마 하나를 공유합니다. 스키마를 여럿 쓰는 경우는 두 가지입니다. 하나는 내부 노드끼리만 주고받고 그래프의 입력과 출력에는 드러내지 않을 비공개 채널이 필요할 때입니다. 다른 하나는 전체 내부 상태 중 일부만 입력과 출력 스키마로 명시하고 싶을 때입니다.

이 스키마들의 효력 범위는 좁습니다. 입력·출력 스키마가 제한하는 대상은 `invoke`가 받고 반환하는 값뿐이고, 기본 설정에서는 스트리밍에서 채널을 숨기지 않습니다. 노드도 선언된 입력 스키마 밖의 채널에 쓸 수 있습니다. 그래서 출력 스키마에서 뺀 중간 값이라도 스트림에는 나타날 수 있습니다. 외부에 보여서는 안 되는 값을 가리는 용도로 이 스키마에 기대면 안 됩니다.

### 컴파일이 잡아내는 오류와 놓치는 오류

컴파일 단계는 그래프 구조를 검사하고, 체크포인터(checkpointer)나 브레이크포인트 같은 런타임 옵션을 붙이는 자리이기도 합니다. 검사 항목은 `START`에서 시작하는 진입점이 있는지, 모든 엣지의 양 끝이 실제로 존재하는 노드인지입니다. 어떤 엣지도 닿지 않는 노드는 경고 없이 컴파일됩니다. 그런 노드도 런타임에 `Send`로 호출될 수 있기 때문입니다. 이 노드는 무언가가 그쪽으로 보낼 때만 실행됩니다. 노드 이름을 잘못 적어 고아 노드가 생겨도 컴파일은 통과하므로, 그래프를 시각화해 연결을 직접 확인하는 편이 안전합니다.

### 항목 수가 실행 중에 정해지는 팬아웃, Send

같은 노드를 항목마다 한 번씩, 항목마다 다른 입력으로 실행해야 하는데 항목 수를 런타임에야 안다면 `Send`를 씁니다. 한 노드가 목록을 만들고, 워커들이 각 항목을 병렬로 처리하고, 이후 노드가 합쳐진 결과를 읽는 구조입니다. 흔히 맵-리듀스 또는 오케스트레이터-워커라고 부릅니다. 일반 엣지로는 이 구조를 만들 수 없습니다. 일반 엣지가 고른 노드는 모두 같은 공유 상태를 받고, 토폴로지도 그래프를 만들 때 고정되기 때문입니다.

`Send` 객체는 조건부 엣지에서 하나 이상 반환합니다. 첫 번째 인자는 대상 노드 이름이고, 두 번째 인자는 그 호출에 넘길 상태 또는 부분 상태입니다.

```python
# excerpt: 조건부 엣지에서 항목마다 Send를 반환하는 부분 (OverallState와 graph는 별도 정의)
from langgraph.types import Send

def continue_to_jokes(state: OverallState):
    return [Send("generate_joke", {"subject": s}) for s in state["subjects"]]

graph.add_conditional_edges("node_a", continue_to_jokes)
```

LangGraph는 이렇게 만든 호출들을 병렬로 실행합니다. 워커가 공유 상태 키에 쓴 업데이트는 그 키의 리듀서가 합칩니다. 목록을 이어 붙이는 리듀서가 대표적인 예입니다. 예를 들어 `subjects`가 `["cats", "dogs", "owls"]`라면 `generate_joke` 호출이 각자 `{"subject": ...}`를 입력으로 받아 세 번 실행됩니다. 세 워커가 같은 목록 키에 농담을 하나씩 쓰면 이어 붙이는 리듀서가 길이 3인 목록으로 합칩니다. 빈 목록에서 시작하면 합쳐지는 과정을 이렇게 쓸 수 있습니다.

$$\text{jokes} = [\,] + [j_{\text{cats}}] + [j_{\text{dogs}}] + [j_{\text{owls}}] = [j_{\text{cats}}, j_{\text{dogs}}, j_{\text{owls}}]$$

### 상태 갱신과 다음 행선지를 함께 정하는 Command

보통은 업데이트와 라우팅을 따로 처리합니다. 노드는 상태 업데이트를 반환하고, 엣지나 조건부 엣지가 다음 노드를 고릅니다. 한 단계에서 두 가지를 함께 정해야 할 때는 `Command`를 씁니다. 방금 그 함수 안에서 한 작업에 따라 다음 행선지가 달라지는 경우가 여기에 해당합니다. 아래 노드는 앞의 최소 그래프에 나온 `State`를 갱신하는 동시에 다음 노드로 `node_a`를 지정합니다.

```python
# excerpt: 노드가 상태 갱신과 다음 행선지를 한 번에 반환하는 형태 (State는 앞의 최소 그래프에서 정의)
from typing import Literal

from langgraph.types import Command

def check(state: State) -> Command[Literal["node_a"]]:
    return Command(update={"text": state["text"] + "checked"}, goto="node_a")
```

`goto`에는 노드 이름 하나, 노드 이름의 시퀀스, `Send` 객체, `Send` 객체의 시퀀스를 넣을 수 있습니다. `Command`가 받는 인자는 넷입니다.

- `update`: 상태 업데이트입니다. 일반 노드의 반환값과 같습니다.
- `goto`: 다음에 실행할 노드입니다. 조건부 엣지와 같은 역할입니다.
- `graph`: 서브그래프 안에서 부모 그래프로 이동할 때의 대상입니다.
- `resume`: 인터럽트 이후 재개할 때 쓰는 값입니다.

쓰는 자리는 셋입니다. 노드의 반환값으로는 `update`, `goto`, `graph`를 쓰고, 인터럽트 뒤 `invoke`나 `stream`의 입력으로는 `resume`을 넘기며, 도구의 반환값으로는 도구 안에서 상태를 갱신하거나 라우팅할 때 씁니다. 라우팅만 필요하다면 조건부 엣지가 낫습니다. 업데이트와 라우팅이 함께 필요하거나, 인터럽트 재개 또는 도구 안에서의 갱신이 필요할 때 `Command`를 씁니다.

계산기 에이전트의 `llm_call`은 메시지를 추가하는 일만 하고, 도구로 갈지 끝낼지는 조건부 엣지가 판단합니다. 분기 조건이 상태만 보고 결정되므로 이 분리가 자연스럽습니다. 반면 도구 실행 전 승인 단계는 `Command(resume=...)`로 그래프를 다시 움직이며, 그 동작은 뒤의 인터럽트 설명에서 다룹니다.

네 가지 제어 방식을 나란히 놓으면 다음 노드를 고르는 시점과 입력이 어떻게 다른지 드러납니다.

| 구분 | 다음 노드를 정하는 시점 | 대상 노드가 받는 입력 | 상태 갱신 |
|---|---|---|---|
| 일반 엣지 | 그래프를 만들 때 고정됩니다 | 공유 상태 | 노드 반환값과 리듀서가 처리합니다 |
| 조건부 엣지 | 실행 중 함수가 고릅니다 | 공유 상태 | 노드 반환값과 리듀서가 처리합니다 |
| `Send` | 실행 중 조건부 엣지가 호출마다 정합니다 | 호출마다 지정한 상태 또는 부분 상태 | 워커 업데이트를 리듀서가 합칩니다 |
| `Command` | 노드나 도구가 `goto`로 정합니다 | `goto`에 `Send`를 넣으면 그 `Send`가 지정한 입력 | `update`로 같은 단계에서 반영합니다 |

## Pregel 슈퍼스텝 실행과 스레드별 체크포인트

LangGraph 그래프는 노드를 하나씩 차례로 호출하는 방식으로 돌지 않습니다. Pregel 방식의 메시지 전달을 따라, 이산적인 슈퍼스텝(superstep) 단위로 실행이 진행됩니다. 체크포인터는 이 슈퍼스텝의 경계마다 상태를 저장합니다. 그래서 그래프가 어떤 순서로 실행되는지 알면 상태가 언제 어떤 형태로 남는지도 함께 알 수 있습니다.

### 채널 버전을 비교해 다음 노드를 고르는 슈퍼스텝 루프

슈퍼스텝을 나누는 규칙은 간단합니다. 병렬로 실행되는 노드들은 한 슈퍼스텝을 공유하고, 순차로 실행되는 노드들은 각자 다른 슈퍼스텝을 씁니다. 노드는 들어오는 엣지로 입력을 받으면 활성화되고, 슈퍼스텝이 끝났을 때 대기 중인 메시지가 없으면 비활성화됩니다. 모든 노드가 비활성이고 전달 중인 메시지도 없으면 실행이 끝납니다.

계산기 에이전트에 이 규칙을 대입해 보면, `llm_call`과 `tool_node`는 앞뒤로 이어지므로 루프를 한 바퀴 돌 때마다 서로 다른 슈퍼스텝을 차지합니다. 반면 앞서 본 `Send` 팬아웃의 워커들은 병렬로 실행되므로 한 슈퍼스텝 안에 함께 들어갑니다.

노드 실행이 끝나면 그 스텝에서 노드들이 쓴 값으로 채널을 갱신합니다. BSP/Pregel 모델을 택한 이유는 동시성이 결정론적이고 루프(순환)를 온전히 지원하기 때문입니다.

### 배리어에 모두 도착해야 보이는 쓰기

한 슈퍼스텝은 계획, 실행, 업데이트의 세 단계로 나뉩니다. 선택된 액터가 하나도 없으면 실행이 종료됩니다. 실행 단계에서 일어난 채널 쓰기는 다음 스텝이 되기 전까지 어떤 액터에게도 보이지 않습니다.

![병렬 레인을 달린 작업자들이 하나의 관문 앞에 모두 도착할 때까지 짐이 보류되는 슈퍼스텝 배리어 개념도](https://media2.dev.to/dynamic/image/width=800%2Cheight=%2Cfit=scale-down%2Cgravity=auto%2Cformat=auto/https%3A%2F%2Fdev-to-uploads.s3.us-east-2.amazonaws.com%2Fuploads%2Farticles%2Fa3fx7v8621iznzq7xff2.png)

그림에서 레인을 달리는 작업자들이 한 슈퍼스텝의 노드입니다. 이들은 병렬로 실행되고, 각자 쓴 값은 전원이 관문, 즉 배리어에 닿을 때까지 붙잡혀 있습니다. 같은 슈퍼스텝의 두 노드가 서로의 출력을 읽으려 해도 읽을 수 없습니다. 상대의 쓰기는 배리어를 지나 리듀서가 병합한 다음에야 다음 슈퍼스텝의 입력으로 나타납니다.

### 슈퍼스텝 수에 거는 재귀 한도

에이전트 루프는 순환하는 그래프이므로 끝없이 돌 수 있습니다. 재귀 한도는 한 번의 실행이 거칠 수 있는 슈퍼스텝 수의 상한이고, 이를 넘으면 `GraphRecursionError`가 발생합니다. Python 1.1.4부터 기본값은 10,007 슈퍼스텝이며, 1.0.6부터 1.1.3까지는 10,000이었습니다. 한도는 `LANGGRAPH_DEFAULT_RECURSION_LIMIT` 환경 변수로 바꿉니다. 호출 config에 `recursion_limit`을 넣어도 되지만, 이 키는 `configurable` 아래가 아니라 config 최상위에 두어야 합니다. 계산기 에이전트에서 이 한도에 닿는다면 대개 모델이 도구 호출을 멈추지 않고 있다는 뜻입니다.

### thread_id로 묶이는 슈퍼스텝 경계의 스냅샷

체크포인터는 슈퍼스텝마다 그래프 상태의 스냅샷을 저장하고, 그 스냅샷들을 스레드 단위로 묶습니다.

![체크포인터가 슈퍼스텝마다 저장한 상태 스냅샷이 스레드별로 정리된 구조](https://mintcdn.com/langchain-5e9cc07a/-_xGPoyjhyiDWTPJ/oss/images/checkpoints.jpg?fit=max&auto=format&n=-_xGPoyjhyiDWTPJ&q=85&s=966566aaae853ed4d240c2d0d067467c)

그림에서 체크포인트가 한 줄로 늘어선 단위가 하나의 스레드라는 점을 보면 됩니다. 이 스냅샷 줄이 대화 연속성, 휴먼 인 더 루프, 타임 트래블(time travel), 장애 허용의 공통 기반입니다. 체크포인터를 붙여 호출할 때는 config의 `configurable`에 `thread_id`를 반드시 넣어야 합니다. 체크포인터는 이 값을 기본 키로 체크포인트를 저장하고 조회하므로, 값이 없으면 상태를 저장할 수도 없고 인터럽트 뒤에 재개할 수도 없습니다.

체크포인트가 실제로 몇 개 생기는지는 가장 작은 순차 그래프로 확인할 수 있습니다. `bar` 키에는 `operator.add` 리듀서를 붙였습니다.

```python
from operator import add
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

class State(TypedDict):
    foo: str
    bar: Annotated[list[str], add]

def node_a(state: State):
    return {"foo": "a", "bar": ["a"]}

def node_b(state: State):
    return {"foo": "b", "bar": ["b"]}

workflow = StateGraph(State)
workflow.add_node(node_a)
workflow.add_node(node_b)
workflow.add_edge(START, "node_a")
workflow.add_edge("node_a", "node_b")
workflow.add_edge("node_b", END)

checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)

config: RunnableConfig = {"configurable": {"thread_id": "1"}}
graph.invoke({"foo": "", "bar": []}, config)
```

노드는 둘뿐이지만 실행이 끝나면 체크포인트는 정확히 넷이 남습니다. 입력, `node_a`, `node_b`가 각각 별도의 슈퍼스텝이라 그 뒤마다 체크포인트가 생기고, 맨 앞에 빈 체크포인트가 하나 더 있기 때문입니다.

| 순서 | 저장된 상태 값 | 다음에 실행할 노드 |
|---|---|---|
| 1 | 비어 있음 | `START` |
| 2 | `{'foo': '', 'bar': []}` | `node_a` |
| 3 | `{'foo': 'a', 'bar': ['a']}` | `node_b` |
| 4 | `{'foo': 'b', 'bar': ['a', 'b']}` | 없음 |

마지막 행에서 `foo`는 `"b"`로 덮어써졌지만 `bar`에는 두 노드의 출력이 모두 남아 있습니다. `bar`에 리듀서가 붙어 있기 때문입니다.

저장된 스냅샷은 `graph.get_state(config)`로 읽습니다. `thread_id`만 넘기면 그 스레드의 최신 `StateSnapshot`이 오고, `checkpoint_id`를 함께 넘기면 해당 체크포인트의 스냅샷이 옵니다.

```python
# get the latest state snapshot
config = {"configurable": {"thread_id": "1"}}
graph.get_state(config)

# get a state snapshot for a specific checkpoint_id
config = {"configurable": {"thread_id": "1", "checkpoint_id": "1ef663ba-28fe-6528-8002-5a559208592c"}}
graph.get_state(config)
```

위 그래프에서 돌려받는 스냅샷은 아래 형태입니다.

```text
StateSnapshot(
values={'foo': 'b', 'bar': ['a', 'b']},
next=(),
config={'configurable': {'thread_id': '1', 'checkpoint_ns': '', 'checkpoint_id': '1ef663ba-28fe-6528-8002-5a559208592c'}},
metadata={'source': 'loop', 'step': 2, 'parents': {}},
created_at='2024-08-29T19:19:38.821749+00:00',
parent_config={'configurable': {'thread_id': '1', 'checkpoint_ns': '', 'checkpoint_id': '1ef663ba-28f9-6ec4-8001-31981c2c39f8'}},
tasks=()
)
```

`next=()`는 더 실행할 노드가 없다는 뜻이고, `parent_config`는 바로 앞 체크포인트를 가리킵니다. 타임 트래블은 이렇게 이어진 체크포인트 가운데 하나를 골라 그 지점부터 다시 실행하는 기능입니다. 재개할 수 있는 지점은 슈퍼스텝 경계에 있는 전체 체크포인트뿐입니다.

Python에서는 `from_pycryptodome_aes`로 만든 `EncryptedSerializer`를 쓰면 `LANGGRAPH_AES_KEY` 환경 변수에서 AES 키를 읽어 저장 상태를 암호화합니다.

### 전체 체크포인트보다 먼저 남는 태스크 단위 쓰기

슈퍼스텝이 끝나야 전체 스냅샷이 커밋되지만, 그 전에도 기록은 남습니다. 슈퍼스텝 안의 노드가 하나씩 끝날 때마다 그 출력이 체크포인터의 `checkpoint_writes` 테이블에 태스크 항목으로 기록되고, 진행 중인 체크포인트에 연결됩니다. 이 기록이 보류 중인 쓰기(pending writes)입니다. 한 노드가 슈퍼스텝 도중에 실패해도, 같은 슈퍼스텝에서 이미 성공한 노드들의 쓰기는 보존됩니다. 그 슈퍼스텝부터 재개하면 성공한 노드는 다시 실행되지 않습니다.

예를 들어 `Send`로 워커 세 개를 띄웠는데 그중 하나만 실패했다면, 재개할 때 다시 도는 워커는 실패한 하나뿐입니다. 다만 태스크 쓰기는 완전한 `StateSnapshot` 체크포인트가 아닙니다. 따라서 타임 트래블의 재개 지점으로는 쓸 수 없습니다.

### 함수 처음부터 다시 실행되는 노드

체크포인트는 슈퍼스텝 경계에서만 저장되고, 노드 함수 중간에서는 저장되지 않습니다. 그래서 인터럽트나 재시도 뒤에는 해당 노드가 함수 시작부터 다시 실행되고, 멈춘 지점 앞에 있던 부수 효과도 다시 일어납니다. 계산기 에이전트의 `tool_node`가 계산을 끝내고 외부 로그를 남긴 뒤 실패했다면, 재시도할 때 로그가 한 번 더 기록됩니다. 노드는 재실행되어도 안전하도록 설계해야 합니다. 멱등(idempotent) 키, upsert, 쓰기 전에 읽어 보는 확인이 그런 방법입니다. 인터럽트와 재시도 각각의 규칙은 뒤의 승인 단계와 재시도 설명에서 다룹니다.

### 서브그래프마다 따로 관리되는 체크포인트 네임스페이스

서브그래프는 각자 자체 체크포인트 네임스페이스(namespace)를 관리합니다. 그래서 서브그래프가 상태를 갱신해도 부모 그래프가 그 변화를 바로 보지 못할 수 있습니다. 그래프 경계를 넘어야 하는 데이터는 스토어(store)의 공유 상태에 두거나, 서브그래프가 부모 체크포인트에 쓰도록 설정하는 방법으로 해결합니다.

## 설치부터 첫 invoke까지 가는 계산기 에이전트 루프

이 글의 계산기 에이전트는 모델 노드와 도구 노드, 그리고 둘 사이를 오가게 하는 조건부 엣지 하나로 이루어집니다. 퀵스타트는 Graph API로 계산기 에이전트를 만들고, 다음 주제로 영속성·인터럽트·스트리밍을 안내합니다. 여기서 만드는 `agent.py`는 뒤에서 메모리, 승인 단계, 재시도를 덧붙여 나갈 출발점입니다.

### 패키지 세 개와 API 키 하나

필요한 패키지는 `langgraph`, `langchain`, `langchain-anthropic`입니다.

```bash
pip install -U langgraph langchain langchain-anthropic
```

uv를 쓴다면 `uv add langgraph langchain langchain-anthropic`으로 같은 패키지를 설치합니다. 예제 모델은 Anthropic이라서 API 키가 필요합니다. 키는 셸 환경 변수로 지정하거나 `.env` 파일에 `ANTHROPIC_API_KEY=your-api-key` 한 줄로 넣습니다.

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

다른 제공자를 쓰려면 해당 제공자의 채팅 모델 통합을 참고해 아래의 모델 초기화 부분을 그 제공자에 맞게 고칩니다.

### 도구가 바인딩된 모델

`init_chat_model`로 Claude Sonnet 모델을 만들고, 덧셈·곱셈·나눗셈 도구 세 개를 `bind_tools`로 모델에 붙입니다. `tools_by_name` 딕셔너리는 도구 노드가 도구 호출 이름으로 실제 함수를 찾을 때 씁니다. 아래 블록에서는 docstring을 한 줄로 줄였습니다.

```python
from langchain.tools import tool
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "claude-sonnet-4-6",
    temperature=0
)

@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`."""
    return a + b

@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`."""
    return a / b

tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)
```

### 메시지 목록과 호출 횟수를 담는 상태, 그리고 두 노드

상태에는 키가 둘 있습니다. `messages`는 대화 메시지 목록이고, `llm_calls`는 LLM을 부른 횟수입니다. `messages`에는 앞서 본 `Annotated` 리듀서 방식으로 `operator.add`를 붙였습니다. 그래서 노드가 돌려준 새 메시지가 기존 목록을 덮어쓰지 않고 뒤에 이어 붙습니다.

모델 노드 `llm_call`은 시스템 메시지를 상태의 메시지 앞에 붙여 도구가 바인딩된 모델을 호출하고, `llm_calls`를 1 늘립니다. 도구 노드 `tool_node`는 마지막 메시지의 `tool_calls`를 하나씩 실행하고, 결과를 `ToolMessage` 목록으로 돌려줍니다.

```python
import operator

from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from typing_extensions import TypedDict, Annotated

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

def llm_call(state: MessagesState):
    """LLM decides whether to call a tool or not"""
    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="You are a helpful assistant tasked with performing arithmetic on a set of inputs."
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }

def tool_node(state: MessagesState):
    """Performs the tool call"""
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}
```

### should_continue가 닫는 루프

루프가 언제 끝날지는 조건부 엣지 함수 `should_continue`가 결정합니다. 마지막 메시지에 도구 호출이 있으면 `"tool_node"`를, 없으면 `END`를 반환합니다. 그래프에서는 `START`에서 `llm_call`로 들어가고, `llm_call` 뒤에 이 조건부 엣지를 둡니다. 그리고 `tool_node`에서 다시 `llm_call`로 돌아가는 일반 엣지를 연결한 뒤 `compile()`합니다.

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tool_node"
    return END

agent_builder = StateGraph(MessagesState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
agent_builder.add_edge("tool_node", "llm_call")

agent = agent_builder.compile()
```

`add_conditional_edges`의 세 번째 인자 `["tool_node", END]`에는 라우팅 함수가 갈 수 있는 목적지를 나열합니다. 반환 타입 `Literal["tool_node", END]`에도 같은 두 목적지가 들어 있습니다. 루프의 경로를 그려 보면:

```text
START ──▶ llm_call ──(tool_calls 있음)──▶ tool_node
             ▲                               │
             └───────────────────────────────┘
          llm_call ──(tool_calls 없음)──▶ END
```

### "Add 3 and 4."로 도는 첫 실행

사람 메시지 하나를 담은 입력으로 `invoke`를 호출하고, 반환된 상태의 메시지를 차례로 출력합니다.

```python
from langchain.messages import HumanMessage

messages = [HumanMessage(content="Add 3 and 4.")]
messages = agent.invoke({"messages": messages})
for m in messages["messages"]:
    m.pretty_print()
```

`python agent.py`로 실행하면 메시지가 네 개 출력됩니다. 순서대로 사람 메시지, `add` 도구 호출, 도구 결과 `7`, 최종 어시스턴트 응답입니다. 문장은 모델에 따라 달라지지만 도구 결과는 언제나 `7`입니다. 출력 순서는 루프가 실제로 돈 경로와 같습니다. 첫 `llm_call`이 도구 호출을 만들고, `should_continue`가 `tool_node`로 보내 `7`을 얻습니다. 다시 돌아온 `llm_call`이 도구 호출 없이 답하면 `END`로 빠져나갑니다.

이 그래프는 체크포인터 없이 컴파일했습니다.

## thread_id 단기 메모리와 스토어 기반 스레드 간 장기 메모리

계산기 에이전트에 기억을 붙이는 수단은 두 가지입니다. 체크포인터는 한 스레드 안의 대화를 이어 주고, 스토어는 스레드가 달라도 사용자에 대한 사실을 꺼내 쓰게 합니다. 앞에서 만든 `agent`는 체크포인터 없이 컴파일했습니다. 그래서 `invoke`를 두 번 부르면 두 번째 호출은 첫 번째 대화를 전혀 모릅니다.

### 체크포인터 하나로 이어지는 한 스레드의 대화

단기 메모리는 스레드 수준의 영속성이고, 여러 턴에 걸친 대화를 추적합니다. 붙이는 방법은 간단합니다. 체크포인터를 넣어 컴파일하고, 호출할 때 `configurable`에 `thread_id`를 넘깁니다. 앞서 정의한 `agent_builder`를 그대로 다시 컴파일하면 됩니다.

```python
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
agent = agent_builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "1"}}
agent.invoke({"messages": [HumanMessage(content="Add 3 and 4.")]}, config)
result = agent.invoke(
    {"messages": [HumanMessage(content="Now multiply that by 2.")]},
    config,
)
for m in result["messages"]:
    m.pretty_print()
```

두 번째 호출에서는 같은 `thread_id`의 최신 체크포인트가 복원됩니다. 새로 들어온 사람 메시지는 `operator.add` 리듀서가 복원된 목록 뒤에 붙입니다. 그래서 모델은 "that"이 앞서 계산한 `7`이라는 맥락을 볼 수 있습니다. 체크포인트가 `thread_id`를 기본 키로 저장된다는 내용은 앞서 다뤘습니다. `thread_id`를 `"2"`로 바꾸면 빈 대화에서 다시 시작합니다.

### 스레드 범위와 사용자 범위의 차이

체크포인터와 스토어는 저장하는 대상도, 미치는 범위도 다릅니다.

| 구분 | 체크포인터 | 스토어 |
| --- | --- | --- |
| 저장 대상 | 그래프 상태 스냅샷 | 애플리케이션 정의 키-값 데이터 |
| 범위 | 단일 스레드 | 스레드 간 |
| 접근 방식 | 그래프 config에 `thread_id` 전달 | 노드나 애플리케이션 코드에서 항목 읽기·쓰기 |

스토어에는 그래프 상태 밖에 두어야 하는 정보가 들어갑니다. 사용자 선호, 사실, 공유 지식이 대표적이고, 대부분의 앱은 두 가지를 함께 씁니다. 아래 그림에서는 각 스레드가 저마다의 체크포인트를 쌓는 동안 스토어 하나를 모든 스레드가 함께 읽는 구조를 보면 됩니다.

![여러 스레드가 하나의 스토어를 공유하는 구조도](https://mintcdn.com/langchain-5e9cc07a/dL5Sn6Cmy9pwtY0V/oss/images/shared_state.png?fit=max&auto=format&n=dL5Sn6Cmy9pwtY0V&q=85&s=354526fb48c5eb11b4b2684a2df40d6c)

### 네임스페이스 튜플 아래의 put과 search

스토어의 메모리는 `(user_id, "memories")` 같은 튜플 네임스페이스 아래에 놓입니다. `store.put`에 네임스페이스, 고유 키, 딕셔너리 값을 넘겨 저장합니다. 읽을 때는 `store.search`를 씁니다. 결과는 `limit`(기본 `10`)개까지 리스트로 돌아오고, `InMemoryStore`에서는 삽입 순서라서 가장 최근 메모리가 맨 뒤에 옵니다.

검색에는 놓치기 쉬운 동작이 세 가지 있습니다. 첫째, `namespace_prefix`는 접두사로 매칭합니다. 그래서 `("alice",)`로 찾으면 `("alice", "memories")`와 `("alice", "preferences")` 아래 항목까지 함께 나옵니다. 둘째, `limit`를 넘는 결과는 아무 신호 없이 잘립니다. 셋째, 기본 정렬은 백엔드마다 다릅니다. `PostgresStore`는 `updated_at` 내림차순으로 돌려주므로 특정 순서에 의존하면 안 되고, 순서가 중요하면 클라이언트에서 `item.updated_at`으로 정렬해야 합니다. 항목이 많은 네임스페이스는 `offset`으로 페이지를 넘기며 순회합니다.

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

page_size = 50
offset = 0
while True:
    page = store.search(("user-1", "memories"), limit=page_size, offset=offset)
    if not page:
        break
    for item in page:
        print(item.key, item.value)
    offset += page_size
```

### 임베딩 인덱스로 켜는 시맨틱 검색

정확한 키 대신 의미로 메모리를 찾으려면 스토어를 만들 때 `index`에 임베딩 모델을 지정합니다. `embed`는 임베딩 제공자, `dims`는 차원, `fields`는 임베딩할 필드입니다. 이렇게 만든 스토어에 `query`를 주어 검색하면 의미가 가까운 항목이 나옵니다. 예를 들어 "I love pizza"와 "I am a plumber"를 저장해 둔 네임스페이스에서 `query="I'm hungry"`, `limit=1`로 검색할 수 있습니다. 저장할 때 `put`의 `index` 인자로 임베딩 대상을 항목마다 따로 정할 수도 있습니다. `index=False`로 저장한 항목은 임베딩되지 않아 시맨틱 검색에는 걸리지 않지만, 키로 조회하는 것은 여전히 가능합니다.

### Runtime으로 스토어를 읽는 모델 노드

스토어를 붙여 컴파일하면 LangGraph가 스토어를 노드 함수에 자동으로 주입하며, 권장하는 접근 경로는 `Runtime` 객체입니다. 노드 함수에 `Runtime[Context]` 파라미터를 추가하면 `runtime.context.user_id`와 `runtime.store`를 함께 쓸 수 있습니다. 그래프는 `context_schema`를 지정해 만들고, 체크포인터와 스토어를 함께 넣어 컴파일합니다.

아래 코드는 계산기 에이전트의 `llm_call`을 비동기 버전으로 다시 정의합니다. 바뀐 점은 사용자 메모리를 검색해 시스템 메시지에 덧붙이는 부분입니다. `tool_node`와 `should_continue`는 앞의 것을 그대로 씁니다. 임베딩 모델을 OpenAI로 쓰므로 OpenAI 통합 패키지를 먼저 설치하고 API 키를 설정합니다.

```bash
pip install -U "langchain[openai]"
export OPENAI_API_KEY="your-api-key"
```

```python
import asyncio
from dataclasses import dataclass

from langchain.embeddings import init_embeddings
from langchain.messages import HumanMessage, SystemMessage
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

@dataclass
class Context:
    user_id: str

store = InMemoryStore(
    index={
        "embed": init_embeddings("openai:text-embedding-3-small"),
        "dims": 1536,
        "fields": ["memory"],
    }
)
store.put(("user-1", "memories"), str(uuid7()),
          {"memory": "Prefers answers that show each arithmetic step."})

async def llm_call(state: MessagesState, runtime: Runtime[Context]):
    namespace = (runtime.context.user_id, "memories")
    memories = await runtime.store.asearch(
        namespace, query=state["messages"][-1].content, limit=3
    )
    info = "\n".join([d.value["memory"] for d in memories])
    system = SystemMessage(
        content="You are a helpful assistant tasked with performing arithmetic on a set of inputs.\n" + info
    )
    response = await model_with_tools.ainvoke([system] + state["messages"])
    return {"messages": [response], "llm_calls": state.get("llm_calls", 0) + 1}

agent_builder = StateGraph(MessagesState, context_schema=Context)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
agent_builder.add_edge("tool_node", "llm_call")
agent = agent_builder.compile(checkpointer=InMemorySaver(), store=store)

async def main():
    for thread_id in ["1", "2"]:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content="Add 3 and 4.")]},
            {"configurable": {"thread_id": thread_id}},
            context=Context(user_id="user-1"),
        )
        result["messages"][-1].pretty_print()

asyncio.run(main())
```

두 호출은 `thread_id`가 달라 대화 이력을 공유하지 않습니다. 반면 `user_id`가 같으므로 둘 다 같은 메모리를 읽습니다. 노드 안에서 새로 알게 된 사실은 `await runtime.store.aput(namespace, str(uuid7()), {"memory": ...})`로 같은 네임스페이스에 써 넣으면 됩니다.

### 길어지는 이력을 다루는 트리밍, 삭제, 요약

같은 스레드에 턴이 쌓일수록 `messages`도 계속 길어집니다. 이를 다루는 방법은 세 가지입니다.

트리밍은 `trim_messages`로 토큰 수 기준 최근 메시지만 골라 모델에 넘깁니다. 상태에 저장된 메시지는 그대로 남습니다. 계산기 에이전트라면 `llm_call`에서 `state["messages"]` 대신 아래 결과를 모델에 전달합니다.

```python
# excerpt: llm_call 안에서 모델에 넘길 메시지를 자르는 부분
from langchain_core.messages.utils import trim_messages, count_tokens_approximately

messages = trim_messages(
    state["messages"],
    strategy="last",
    token_counter=count_tokens_approximately,
    max_tokens=128,
    start_on="human",
    end_on=("human", "tool"),
)
```

삭제는 상태에서 메시지 자체를 지웁니다. 노드가 `RemoveMessage(id=m.id)`를 반환하는 방식인데, 이것이 동작하려면 상태 키에 `add_messages` 리듀서가 붙어 있어야 합니다. 계산기 에이전트의 `messages`는 `operator.add`를 쓰므로, 삭제를 쓰려면 리듀서부터 `add_messages`로 바꿔야 합니다. 지운 뒤에도 이력이 제공자 규칙에 맞아야 합니다. 어떤 제공자는 이력이 `user` 메시지로 시작해야 하고, 대부분의 제공자는 도구 호출이 담긴 `assistant` 메시지 바로 뒤에 해당 `tool` 결과 메시지가 와야 합니다. 계산기 루프에서 `add` 호출 메시지만 남기고 결과 `7`을 지우면 이 규칙을 어기게 됩니다.

트리밍과 삭제는 정보를 잃습니다. 요약은 채팅 모델로 이력을 줄여 이 손실을 덜어 줍니다. 아래 그림에서는 오래된 메시지가 요약 하나로 바뀌고 최근 메시지만 그 뒤에 남는 흐름을 보면 됩니다.

![채팅 모델로 이전 메시지를 요약하고 최근 메시지만 남기는 흐름도](https://mintcdn.com/langchain-5e9cc07a/ybiAaBfoBvFquMDz/oss/images/summary.png?fit=max&auto=format&n=ybiAaBfoBvFquMDz&q=85&s=c8ed3facdccd4ef5c7e52902c72ba938)

구현할 때는 `MessagesState`에 `summary` 키를 추가합니다. 메시지가 어느 정도 쌓이면 요약 노드를 실행합니다. 이 노드는 기존 요약을 맥락으로 새 요약을 만들고, 최근 두 개를 뺀 메시지를 `RemoveMessage`로 지웁니다.

### 직접 구현하는 커스텀 스토어

제공되는 백엔드가 맞지 않으면 `BaseStore`를 직접 구현할 수 있습니다. 이때 `aput`, `aget`, `adelete`, `asearch`, `alist_namespaces` 다섯 비동기 메서드는 반드시 구현해야 합니다. 동기 메서드는 선택이지만, 동기 그래프 실행과 호환하려면 구현해 두는 편이 좋습니다. 구현은 네임스페이스 접두사 매칭을 지원해야 하고, 정확한 키 조회는 O(1)에 가깝게 동작해야 합니다.

## 스트림 모드로 받는 상태 업데이트, LLM 토큰, 커스텀 데이터

최종 응답을 기다리지 않고 진행 상황을 보여 주려면 `invoke` 대신 `stream`(동기)이나 `astream`(비동기)을 호출합니다. 두 메서드는 실행 중에 나오는 출력을 이터레이터로 돌려주고, 하나 이상의 스트림 모드로 받을 데이터의 종류를 고릅니다.

### 데이터 종류별로 나뉜 일곱 가지 스트림 모드

모드는 리스트로 여러 개를 함께 넘길 수 있습니다. 모드마다 청크 타입이 따로 정해져 있습니다.

| 모드 | 내보내는 데이터 | 조건 |
| --- | --- | --- |
| `values` | 각 스텝 이후의 전체 상태 | 없음 |
| `updates` | 각 스텝 이후의 상태 업데이트(같은 스텝의 여러 업데이트는 따로 전송) | 없음 |
| `messages` | LLM 호출에서 나온 (LLM 토큰, 메타데이터) 2-튜플 | 없음 |
| `custom` | 노드에서 `get_stream_writer`로 내보낸 커스텀 데이터 | 없음 |
| `checkpoints` | 체크포인트 이벤트(`get_state()`와 같은 형식) | 체크포인터 필요 |
| `tasks` | 결과와 오류를 담은 태스크 시작·종료 이벤트 | 체크포인터 필요 |
| `debug` | `checkpoints`와 `tasks`에 추가 메타데이터를 더한 전체 정보 | 결합하는 `checkpoints`·`tasks`는 각각 체크포인터 필요 |

한 서드파티 블로그 글은 챗봇에는 `messages`, 오래 실행되는 에이전트에는 `updates`를 쓰는 예를 듭니다. 계산기 에이전트는 두 경우에 모두 해당하므로 둘을 함께 받습니다.

### 모드 조합과 무관하게 같은 v2 청크 모양

기본값인 v1에서는 옵션에 따라 출력 형식이 달라집니다. 단일 모드면 원시 데이터, 다중 모드면 `(mode, data)` 튜플, 서브그래프면 `(namespace, data)` 튜플이 나옵니다. `version="v2"`를 넘기면 청크가 언제나 `StreamPart` 딕셔너리로 옵니다. 키는 셋입니다. `"type"`은 모드 이름, `"ns"`는 서브그래프 이벤트일 때 채워지는 네임스페이스 튜플, `"data"`는 모드별 페이로드입니다. `part["type"]`으로 분기하면 에디터와 타입 검사기가 `part["data"]`의 타입을 해당 모드의 타입으로 좁혀 줍니다. 모드를 나중에 추가해도 소비 코드는 `if` 분기 하나만 늘리면 됩니다.

### updates와 messages를 함께 받는 계산기 에이전트

`messages` 모드는 노드, 도구, 서브그래프, 태스크 등 그래프 어디서 호출된 LLM이든 그 출력을 토큰 단위로 흘려보냅니다. 청크의 `data`는 `(message_chunk, metadata)` 튜플이며, `metadata`에는 그래프 노드와 LLM 호출에 대한 정보가 담깁니다. 노드가 모델을 `.stream`이 아니라 `.invoke`로 불러도 메시지 이벤트는 나옵니다. 그래서 앞서 정의한 비동기 `llm_call`의 `ainvoke`를 고치지 않아도 토큰이 흘러나옵니다. 다만 Python 3.11 미만의 비동기 코드라면 제대로 스트리밍하기 위해 `ainvoke()`에 `RunnableConfig`를 명시적으로 넘겨야 합니다.

아래 코드는 앞서 컴파일한 `agent`와 `Context`를 그대로 씁니다. 새 대화를 시작하려고 `thread_id`만 바꿨습니다.

```python
import asyncio
from langchain.messages import HumanMessage

async def stream_agent():
    async for chunk in agent.astream(
        {"messages": [HumanMessage(content="Add 3 and 4.")]},
        {"configurable": {"thread_id": "3"}},
        context=Context(user_id="user-1"),
        stream_mode=["updates", "messages"],
        version="v2",
    ):
        if chunk["type"] == "messages":
            message_chunk, metadata = chunk["data"]
            if message_chunk.content:
                print(message_chunk.content, end="|", flush=True)
        elif chunk["type"] == "updates":
            for node_name, state in chunk["data"].items():
                print(f"\nNode {node_name} updated: {state}")

asyncio.run(stream_agent())
```

`updates` 청크의 `data`는 `{노드 이름: 그 노드가 반환한 업데이트}` 형태입니다. 두 모드의 청크는 하나의 스트림에 섞여 들어오므로 `chunk["type"]`으로 갈라 처리합니다.

### get_stream_writer로 내보내는 도구 실행 상태

토큰도 상태도 아닌 데이터, 예를 들어 "도구 실행 중" 같은 표시는 노드나 도구 안에서 `get_stream_writer()`로 얻은 writer에 딕셔너리를 넘겨 내보냅니다. 호출하는 쪽에서는 `stream_mode`에 `"custom"`을 넣습니다. 다른 모드와 섞어도 되지만, 커스텀 데이터를 받으려면 그중 하나는 반드시 `"custom"`이어야 합니다. 아래 코드는 계산기 에이전트의 `tool_node`가 도구를 실행하기 직전에 상태를 알리도록 다시 정의하고 그래프를 다시 조립합니다.

```python
import asyncio
from langchain.messages import HumanMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.graph import StateGraph, START, END

def tool_node(state: MessagesState):
    writer = get_stream_writer()
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        writer({"status": f"running {tool_call['name']} with {tool_call['args']}"})
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

agent_builder = StateGraph(MessagesState, context_schema=Context)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
agent_builder.add_edge("tool_node", "llm_call")
agent = agent_builder.compile(checkpointer=checkpointer, store=store)

async def stream_status():
    async for chunk in agent.astream(
        {"messages": [HumanMessage(content="Add 3 and 4.")]},
        {"configurable": {"thread_id": "4"}},
        context=Context(user_id="user-1"),
        stream_mode=["updates", "custom"],
        version="v2",
    ):
        if chunk["type"] == "custom":
            print(f"Status: {chunk['data']['status']}")
        elif chunk["type"] == "updates":
            for node_name, state in chunk["data"].items():
                print(f"Node {node_name} updated: {state}")

asyncio.run(stream_status())
```

Python 3.11 미만의 비동기 코드에서는 `get_stream_writer`가 동작하지 않습니다. 이 경우에는 노드나 도구에 `writer` 매개변수를 추가해 직접 받아야 합니다. 같은 방식으로 LangChain 채팅 모델 인터페이스를 구현하지 않은 LLM API의 출력도 흘려보낼 수 있습니다. 노드 안에서 원시 클라이언트의 청크를 받는 대로 writer에 넘기면 됩니다.

## interrupt와 Command(resume)로 구현하는 사람 승인 단계

도구 실행 전에 사람의 승인을 받으려면 도구 노드 안에서 `interrupt()`를 호출하고, 같은 `thread_id`로 `Command(resume=...)`를 보내 재개합니다. `interrupt()`가 호출되면 LangGraph는 영속성 계층에 그래프 상태를 저장하고, 재개될 때까지 무기한 기다립니다. 재개할 때 `Command`에 담아 보낸 값은 노드 안에서 `interrupt()`의 반환값이 됩니다. 노드 앞이나 뒤에 고정해 두는 정적 브레이크포인트와 달리, 인터럽트는 코드 어디에나 둘 수 있고 애플리케이션 로직에 따라 조건부로 걸 수도 있습니다.

### 체크포인터, thread_id, JSON 페이로드라는 세 가지 요건

인터럽트에는 세 가지가 필요합니다. 그래프 상태를 저장할 체크포인터(프로덕션에서는 영속형), 어느 상태에서 재개할지 알려 줄 config의 스레드 ID, 그리고 멈추려는 지점의 `interrupt()` 호출입니다. 이때 넘기는 페이로드는 JSON으로 직렬화할 수 있어야 합니다. 계산기 에이전트에는 앞서 `InMemorySaver`를 붙였고 매번 `thread_id`를 넘겨 왔으므로, 앞의 두 요건은 이미 갖춰져 있습니다. 같은 `thread_id`를 다시 쓰면 같은 체크포인트에서 재개합니다. 새 값을 쓰면 빈 상태의 새 스레드가 시작됩니다.

호출자가 페이로드를 받는 위치는 출력 형식에 따라 다릅니다. `version="v2"`에서는 `result.interrupts`로 받고, 기본 v1 `invoke`에서는 `__interrupt__` 키 아래로 받습니다. v2의 `invoke`는 `GraphOutput`을 돌려줍니다. 그래프 상태는 `.value`에, `interrupt()`에 넘긴 페이로드는 `.interrupts`에 들어 있습니다. 최소 형태는 노드 안의 호출 한 줄입니다.

```python
from langgraph.types import interrupt

def approval_node(state: State):
    # Pause and ask for approval
    approved = interrupt("Do you approve this action?")

    # When you resume, Command(resume=...) returns that value here
    return {"approved": approved}
```

### 계산기 에이전트의 도구 실행 앞에 놓인 승인 관문

계산기 에이전트에서는 `tool_node`가 도구를 실행하기 전에 멈추도록 다시 정의합니다. 대기 중인 tool call의 이름과 인자를 딕셔너리 목록으로 만들어 페이로드로 보내고, 재개 값이 참일 때만 도구를 실행합니다. 거절하면 도구 대신 거절 사실을 담은 `ToolMessage`를 돌려줍니다. 그러면 모델이 그 결과를 보고 다음 응답을 이어 갑니다. 그래프 조립 코드는 앞의 get_stream_writer 예제와 같아서 블록에서 뺐습니다.

```python
# excerpt: 바뀐 tool_node와 승인 후 재개 호출 (그래프 조립은 앞서와 같음)
import asyncio
from langchain.messages import HumanMessage, ToolMessage
from langgraph.types import Command, interrupt

def tool_node(state: MessagesState):
    tool_calls = state["messages"][-1].tool_calls
    approved = interrupt(
        {"pending_tool_calls": [{"name": c["name"], "args": c["args"]} for c in tool_calls]}
    )
    result = []
    for tool_call in tool_calls:
        if approved:
            tool = tools_by_name[tool_call["name"]]
            observation = tool.invoke(tool_call["args"])
        else:
            observation = "The user rejected this tool call."
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

async def approve_and_resume():
    config = {"configurable": {"thread_id": "5"}}
    context = Context(user_id="user-1")
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Add 3 and 4.")]},
        config=config, context=context, version="v2",
    )
    print(result.interrupts)

    resumed = await agent.ainvoke(
        Command(resume=True), config=config, context=context, version="v2"
    )
    print(resumed.value["messages"][-1].content)

asyncio.run(approve_and_resume())
```

실행이 `tool_node`의 `interrupt()`에 이르면 그래프는 상태를 저장하고 멈추며, 앞서 본 `.interrupts`에는 tool call 목록 페이로드가 담깁니다. 실제 서비스에서는 이 페이로드를 화면에 띄우고, 사람이 버튼을 누를 때 두 번째 호출을 보냅니다. 그 사이에 프로세스가 재시작될 수 있으니 운영 환경에서는 영속형 체크포인터를 쓰고, `thread_id`도 안정적인 값으로 저장해 두어야 합니다. v2 스트리밍에서 `stream_mode`에 `"values"`를 넣으면 `interrupt()`에 넘긴 값이 `values` 스트림 파트의 `interrupts` 필드에 나타납니다.

### 병렬 분기의 인터럽트를 한 번에 푸는 ID 매핑

팬아웃으로 여러 노드가 동시에 `interrupt()`를 호출하면, 대기 중인 인터럽트 여러 개를 한 번의 호출로 재개해야 할 수 있습니다. 이때는 각 인터럽트의 ID를 재개 값에 매핑한 딕셔너리를 `Command(resume=...)`에 넘깁니다. 그래야 런타임이 응답마다 맞는 인터럽트를 짝지어 줍니다.

```python
# excerpt: 병렬 노드 a, b가 각각 interrupt한 뒤 한 번에 재개하는 부분
interrupted_result = graph.invoke({"vals": []}, config, version="v2")
resume_map = {
    i.id: f"answer for {i.value}" for i in interrupted_result.interrupts
}
result = graph.invoke(Command(resume=resume_map), config, version="v2")
```

### 처음부터 다시 실행되는 노드와 세 가지 규칙

인터럽트는 특별한 예외를 던져 실행을 멈춥니다. 재개할 때 런타임은 `interrupt`를 호출한 줄이 아니라 노드의 첫 줄부터 다시 실행하므로, `interrupt` 앞에 있던 코드도 한 번 더 돕니다. 앞서 설명한 슈퍼스텝 경계 체크포인트에서 나오는 성질이고, 아래 규칙은 모두 여기서 나옵니다.

첫째, 인터럽트 앞의 부작용은 멱등이어야 합니다. 레코드를 새로 만들거나 이력에 항목을 덧붙이는 코드가 `interrupt` 앞에 있으면, 재개할 때마다 중복 레코드가 생깁니다. upsert 같은 멱등 연산을 쓰거나, 부작용을 `interrupt` 뒤 또는 별도 노드로 옮깁니다. 위의 `tool_node`에서 `tool.invoke`를 `interrupt` 뒤에 둔 이유도 이것입니다. 승인 대기가 길었다면 값을 바꾸는 부작용을 실행하기 직전에 가격, 재고, 정책 같은 외부 상태를 다시 읽어야 합니다. 멈추기 전의 상태가 그대로라고 가정하면 안 됩니다. 승인 뒤에 부작용을 커밋하고 노드가 끝나기 전에 실패하면, 재시도가 그 부작용을 반복할 수도 있습니다. 재시도 동작은 장애 허용을 다루는 운영 설정에서 이어서 봅니다.

둘째, `interrupt` 호출을 bare `try/except`로 감싸지 않습니다. 감싸면 멈춤을 알리는 예외를 그 블록이 잡아 버려서, 인터럽트가 그래프에 전달되지 않습니다. 오류가 날 수 있는 코드는 `interrupt`와 분리하거나, `except`에 구체적인 예외 타입만 적습니다. 계산기 에이전트라면 `divide`의 실패를 처리하는 `try`는 `interrupt` 호출 아래, 도구 실행 부분에만 둡니다.

셋째, 한 노드 안의 인터럽트는 호출 순서가 실행마다 같아야 합니다. LangGraph는 노드를 실행하는 태스크마다 재개 값 목록을 들고 있다가, 노드를 처음부터 다시 돌면서 만나는 `interrupt`에 그 목록의 값을 엄격하게 인덱스 순서대로 대응시킵니다. 그래서 호출 순서를 바꾸거나, 조건에 따라 일부를 건너뛰거나, 실행마다 반복 횟수가 달라지는 루프로 호출하면 안 됩니다. 입력을 검증하는 `while True` 루프도 여기에 해당합니다. 위 예제에서 tool call마다 따로 묻지 않고 대기 중인 호출 전체를 한 번에 묻는 구조도 이 규칙을 지키려는 것입니다. 반복 횟수를 tool call 개수에 묶어 두지 않으므로 인덱스가 어긋날 여지가 없습니다.

### 타입 지정 응답 스키마와 Studio 입력 폼

`interrupt`에 `response_schema` 인자를 주면 재개할 때 기대하는 입력의 형식을 선언할 수 있습니다. Pydantic 모델, `TypedDict`, dataclass를 넘기면 LangGraph가 이를 JSON Schema로 바꿔 `Interrupt.response_schema`에 담고, 재개 값을 검증합니다. 이 기능에는 `langgraph>=1.2.12`가 필요합니다. 검증에 실패하면 `pydantic.ValidationError`가 발생하며, 같은 스레드 ID로 고친 `Command(resume=...)`를 다시 보내면 됩니다. Studio는 이 스키마를 JSON 편집기 대신 타입이 있는 입력 필드로 그립니다. 아래 미리보기에서는 승인 여부가 토글로, 메모가 텍스트 칸으로, 금액이 125.50을 받은 숫자 칸으로 나타납니다.

![승인 토글, 메모 입력란, 125.50이 입력된 숫자 금액 필드로 구성된 Studio 인터럽트 응답 폼](https://mintcdn.com/langchain-5e9cc07a/u62GP5wl5NeQqwjE/images/langgraph-interrupt-response-schema.png?fit=max&auto=format&n=u62GP5wl5NeQqwjE&q=85&s=b10304786d356849862616a60b74aa3d)

계산기 에이전트의 승인 단계에 `approved`와 `note` 필드를 가진 스키마를 붙이면, 검토자는 원시 JSON을 직접 쓰지 않고 이 폼에서 승인 여부와 사유를 입력할 수 있습니다. Pydantic 모델을 스키마로 주면 `interrupt()`는 검증된 모델 인스턴스를 돌려줍니다. 따라서 `tool_node`는 bool 대신 그 인스턴스의 `approved` 필드로 분기합니다.

```python
# excerpt: tool_node의 승인 호출에 응답 스키마를 붙이고 재개하는 부분
from pydantic import BaseModel
from langgraph.types import Command, interrupt

class Decision(BaseModel):
    approved: bool
    note: str | None = None

# inside tool_node
decision = interrupt(
    {"pending_tool_calls": [{"name": c["name"], "args": c["args"]} for c in tool_calls]},
    response_schema=Decision,
)
approved = decision.approved  # the rest of tool_node keeps `if approved:`

# inside approve_and_resume
resumed = await agent.ainvoke(
    Command(resume={"approved": True, "note": "Checked the numbers."}),
    config=config, context=context, version="v2",
)
```

## 재시도, 타임아웃, 오류 처리기의 고정된 조합 순서

노드가 실패하면 재시도, 타임아웃, 오류 처리라는 세 메커니즘이 항상 같은 순서로 맞물립니다. 재시도 정책이 먼저 판단하고, 재시도가 모두 소진된 뒤에야 오류 처리기가 실행됩니다. 노드별 타임아웃과 노드 단위 오류 처리기도 앞서 맞춰 둔 `langgraph` 버전 요건을 따릅니다.

### 예외 하나가 거치는 경로

타임아웃은 별도 경로로 처리되지 않습니다. 한도를 넘기면 `NodeTimeoutError`라는 예외가 발생하고, 이 예외도 다른 예외와 똑같이 재시도 정책의 판단을 받습니다. 아래 그림은 이 순서를 상자와 화살표로 정리한 예시입니다.

```text
[노드 시도 시작]
      |
      v
 예외 발생 (일반 예외 또는 timeout에서 온 NodeTimeoutError)
      |
      v
[RetryPolicy: retry_on에 맞는가? 시도가 남았는가?] --예--> 백오프 대기 --> [노드 시도 시작]
      |
     아니오 (소진 또는 비대상)
      v
[error_handler(state, error)] --> Command(update=..., goto=...)
```

재시도 정책이 없으면 오류 처리기가 즉시 실행됩니다. 두 설정은 서로 묶여 있지 않아서, 언제 다시 시도할지와 언제 보상할지를 따로 정할 수 있습니다.

### 처음부터 다시 도는 at-least-once 재시도

재시도는 노드 함수 전체를 첫 줄부터 다시 실행합니다. 정책이 맞으면 LangGraph는 노드를 한 번 더 호출할 뿐이고, 외부 부작용이 정확히 한 번만 일어나도록 보장하지는 않습니다. 노드 실행은 at-least-once 의미론을 따릅니다. 결제 API를 예로 들면 이런 일이 생깁니다.

```text
attempt 1: node starts -> call payment API -> payment succeeds -> process crashes
attempt 2: node starts -> call payment API -> payment succeeds again
```

실패한 시도가 그래프에 쓴 값은 폐기됩니다. 하지만 결제, 이메일, 외부 저장소 쓰기는 체크포인트 경계 밖의 일이므로 애플리케이션 코드가 멱등하게 만들어야 합니다. 재시도도 앞서 인터럽트에서 본 것과 같은 재실행 모델을 따릅니다.

### RetryPolicy 기본값과 백오프 계산

`RetryPolicy`의 매개변수와 기본값을 표로 옮깁니다.

| 매개변수 | 타입 | 기본값 | 설명 |
| --- | --- | --- | --- |
| `max_attempts` | `int` | `3` | 첫 시도를 포함한 최대 시도 횟수 |
| `initial_interval` | `float` | `0.5` | 첫 재시도 전 대기 초 |
| `backoff_factor` | `float` | `2.0` | 재시도마다 간격에 곱하는 배수 |
| `max_interval` | `float` | `128.0` | 재시도 사이 최대 대기 초 |
| `jitter` | `bool` | `True` | 간격에 무작위 지터 추가 |
| `retry_on` | `type[Exception] \| Sequence[type[Exception]] \| Callable[[Exception], bool]` | `default_retry_on` | 재시도할 예외, 또는 재시도 대상이면 `True`를 돌려주는 호출 가능 객체 |

타임아웃에서 나오는 `NodeTimeoutError`는 내장 `TimeoutError`(`OSError`의 하위 클래스)를 상속하지 않습니다. 그래서 `retry_on`을 바꾸지 않은 기본 `RetryPolicy`는 이 예외를 재시도 대상으로 취급합니다.

기본값만 쓰면 `max_attempts=3`에 첫 시도가 포함되므로 실제 재시도는 두 번입니다. 첫 시도가 실패하면 약 0.5초, 두 번째 실패 뒤에는 $$0.5 \times 2.0 = 1.0$$초를 기다린 다음 세 번째 시도를 합니다. 실제 대기 시간은 지터 때문에 조금씩 흔들리고, 간격이 128초 상한에 닿으려면 재시도가 훨씬 많아야 합니다. 세 번째 시도까지 실패하면 오류 처리기로 넘어갑니다.

### 한 시도의 시간을 자르는 run_timeout과 idle_timeout

`add_node`의 `timeout=`은 노드 한 번의 시도가 얼마나 오래 돌 수 있는지를 제한합니다. 값으로는 초 단위 숫자, `timedelta`, 또는 run 한도와 idle 한도를 따로 주는 `TimeoutPolicy`를 받습니다.

```python
# excerpt: timeout 인자 형태
from datetime import timedelta
from langgraph.types import TimeoutPolicy

# Simple wall-clock cap
builder.add_node("call_model", call_model, timeout=60)
builder.add_node("call_model", call_model, timeout=timedelta(minutes=2))

# Separate run and idle limits
builder.add_node(
    "call_model",
    call_model,
    timeout=TimeoutPolicy(run_timeout=120, idle_timeout=30),
)
```

`run_timeout`은 한 시도에 거는 고정된 벽시계 한도입니다. 노드가 무엇을 하든 시계가 다시 시작되지 않습니다. 한도를 넘기면 LangGraph가 `NodeTimeoutError`를 발생시키고, 실패한 시도의 쓰기를 지운 다음, 재시도 여부를 재시도 정책에 맡깁니다. `idle_timeout`은 노드가 진행 신호를 낼 때마다 시계를 되돌리기 때문에, 지정한 시간 동안 관측 가능한 진행이 없을 때만 발동합니다. 무엇이 진행 신호인지는 `TimeoutPolicy`의 `refresh_on`이 정합니다. 기본값 `"auto"`는 표준 그래프 진행 신호와 명시적 `runtime.heartbeat()` 호출에 시계를 되돌리고, 노드나 그 하위 실행에서 일어나는 콜백 이벤트에도 되돌립니다. `"heartbeat"`로 두면 `runtime.heartbeat()` 호출에만 되돌립니다. 두 한도를 함께 설정하면 먼저 걸리는 쪽이 시도를 취소합니다. 위 설정이라면 30초 동안 아무 진행이 없을 때, 또는 진행이 있더라도 시작한 지 120초가 지났을 때 시도가 끊깁니다.

노드 타임아웃은 async 노드에만 적용되며, `timeout`을 단 sync 노드는 컴파일 단계에서 거부됩니다. 블로킹 I/O를 감싸야 하면 async 노드 안에서 `asyncio.to_thread`를 씁니다.

> **핵심:** 타임아웃은 실패를 끝내는 장치가 아니라 실패를 만드는 장치입니다. 한도를 넘긴 시도는 `NodeTimeoutError`가 되어 재시도 정책으로 돌아갑니다. 기본 `retry_on`은 이 예외를 재시도하지만, `retry_on`을 직접 지정한다면 이 예외를 넣어야 타임아웃도 재시도됩니다.

### Command로 보상 경로를 여는 오류 처리기

오류 처리기는 노드가 실패하고 재시도가 모두 소진된 뒤 실행됩니다. 현재 상태와 `NodeError`를 받아 `Command`로 상태를 고치거나 다른 노드로 보낼 수 있습니다. `NodeError`에는 두 가지 실패 정보가 들어 있습니다. `.node`는 실패한 노드의 이름이고 `.error`는 그 노드가 던진 원래 예외입니다. 그래프 전체를 중단하지 않고 보상 흐름(Saga 패턴)으로 수습할 때 유용합니다. 결제 노드라면 처리기가 `Command(update={"status": f"compensated: {error.error}"}, goto="finalize")`를 돌려주는 식입니다.

### 계산기 에이전트에 붙이는 장애 허용 설정

계산기 에이전트의 `tool_node`는 앞서 승인 인터럽트를 넣은 본문을 그대로 유지합니다. 타임아웃을 걸 수 있도록 `async def tool_node(state: MessagesState)`로 바꾸고, 도구 호출 한 줄만 `observation = await asyncio.to_thread(tool.invoke, tool_call["args"])`로 고칩니다. 모든 시도가 실패하면 오류 처리기가 tool call마다 실패를 알리는 `ToolMessage`를 상태에 넣고 `llm_call`로 돌려보냅니다. 그러면 모델이 실패 사실을 보고 다음 답을 정합니다. 실패한 시도의 쓰기는 폐기되므로, 처리기가 받는 상태의 마지막 메시지는 여전히 tool call이 담긴 모델 응답입니다.

그래프 전체에는 `set_node_defaults`로 재시도와 타임아웃을 한 번에 겁니다. 이 메서드는 `retry_policy`, `error_handler`, `timeout`(그리고 `cache_policy`)을 모든 노드의 기본값으로 설정합니다. `add_node()`에 직접 준 값은 언제나 이 기본값보다 우선합니다. 기본값은 `compile()` 시점에 결정되므로 `set_node_defaults()`를 `add_node()` 앞에 부르든 뒤에 부르든 상관없습니다. 기본 timeout이 모든 노드에 적용되므로 `llm_call`과 `tool_node`는 둘 다 async여야 합니다.

아래 블록에는 async로 바꾼 `tool_node` 본문을 다시 싣지 않았습니다. 앞서 설명한 두 줄만 바뀌고 나머지는 승인 인터럽트 본문과 같으며, 블록은 오류 처리기와 그래프 조립만 보여 줍니다.

```python
# excerpt: 오류 처리기와 장애 허용 설정을 붙인 그래프 조립 (async tool_node는 위 설명대로 정의되어 있다고 가정)
from langchain.messages import ToolMessage
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, RetryPolicy, TimeoutPolicy

def tool_error_handler(state: MessagesState, error: NodeError) -> Command:
    tool_calls = state["messages"][-1].tool_calls
    return Command(
        update={"messages": [
            ToolMessage(content=f"Tool failed: {error.error}", tool_call_id=c["id"])
            for c in tool_calls
        ]},
        goto="llm_call",
    )

agent_builder = (
    StateGraph(MessagesState, context_schema=Context)
    .set_node_defaults(
        retry_policy=RetryPolicy(max_attempts=3),
        timeout=TimeoutPolicy(run_timeout=60),
    )
    .add_node("llm_call", llm_call)
    .add_node(
        "tool_node",
        tool_node,
        retry_policy=RetryPolicy(max_attempts=3, retry_on=[ConnectionError, NodeTimeoutError]),
        timeout=TimeoutPolicy(run_timeout=120, idle_timeout=30),
        error_handler=tool_error_handler,
    )
    .add_edge(START, "llm_call")
    .add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    .add_edge("tool_node", "llm_call")
)
agent = agent_builder.compile(checkpointer=checkpointer, store=store)
```

`llm_call`은 그래프 기본값인 세 번 시도와 60초 run 한도를 따릅니다. `tool_node`는 노드별 값이 우선하므로 연결 오류와 타임아웃만 재시도하고, 자기 `timeout` 한도를 쓰며, 소진되면 `tool_error_handler`로 넘어갑니다. `divide`의 0 나누기처럼 `retry_on`에 없는 예외는 재시도 없이 곧장 처리기로 갑니다. 다만 `tool_node`는 재시도될 때마다 처음부터 다시 돕니다. 계산 도구는 결과가 늘 같아서 문제가 없지만, 외부에 쓰는 도구로 바꾼다면 앞서 정리한 멱등성 규칙을 이 재시도에도 똑같이 적용해야 합니다.

## InMemorySaver를 PostgresSaver로 바꾸고 트레이스로 관측하는 운영 구성

개발용 계산기 에이전트를 운영으로 옮길 때 바꿀 것은 체크포인터 백엔드이고, 새로 붙일 것은 관측 장치입니다. 앞서 붙인 `InMemorySaver`는 체크포인트를 RAM에 두기 때문에 프로세스가 재시작되면 모든 체크포인트가 사라집니다. 운영에는 `PostgresSaver`를 쓰고, 개발 중 로컬에 남겨 두려면 파일 기반 `SqliteSaver`를 씁니다.

### 재시작에도 남는 PostgresSaver와 따로 돌리는 마이그레이션

Postgres 체크포인터는 별도 패키지로 설치합니다.

```bash
pip install -U "psycopg[binary,pool]" langgraph langgraph-checkpoint-postgres
```

DB 기반 영속성은 쓰기 전에 마이그레이션으로 스키마를 만들어야 합니다. 대부분의 구현에서는 체크포인터나 스토어 인스턴스의 `setup()`이 이 작업을 맡습니다. 마이그레이션은 전용 배포 단계로 실행하거나 서버 시작 과정에 넣는 방법이 권장됩니다. Postgres 체크포인터를 처음 쓸 때는 반드시 `checkpointer.setup()`을 호출해야 합니다. 아래 스크립트는 비동기판 `AsyncPostgresSaver`로 이 작업을 하며, 배포 파이프라인에서 한 번만 실행합니다.

```python
import asyncio
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable"

async def migrate():
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer:
        await checkpointer.setup()

asyncio.run(migrate())
```

스토어도 DB 기반 구현으로 바꾼다면 같은 규칙이 적용되므로, 그 구현의 마이그레이션 메서드도 이 단계에 함께 넣습니다.

### 255자 미만의 thread_id와 쌓여 가는 체크포인트

`PostgresSaver`와 `AsyncPostgresSaver`는 `thread_id`를 길이가 제한된 컬럼에 저장합니다. 컬럼 크기를 넘는 값을 넣으면 데이터베이스 오류가 나므로 255자 미만으로 유지합니다. 결정적인 ID가 필요하면 UUID나 해시를 쓰면 되고, 아래 응용 코드에서는 `uuid7`로 만든 값을 잘라 씁니다.

긴 대화에서는 체크포인트가 계속 쌓입니다. 그만큼 지연 시간과 저장 비용이 늘 수 있으므로, 오래된 체크포인트를 주기적으로 정리하거나 보존 정책을 정해 둡니다. N일이 지난 체크포인트를 지우는 cron 작업이 한 예입니다. 타임 트래블은 남아 있는 체크포인트로만 할 수 있으니, 보존 기간은 되돌려 볼 일이 생길 수 있는 기간에 맞춰 정합니다.

### 영속성 인프라를 서버에 맡기는 Agent Server

LangSmith Agent Server는 상태 유지 에이전트를 배포하고 확장하며, Studio에서 시각적으로 프로토타이핑할 수 있게 해 줍니다. 아래 카드 아이콘이 가리키는 범위도 배포, 확장, Studio 프로토타이핑입니다.

![LangSmith Agent Server 카드 아이콘](https://mintcdn.com/langchain-5e9cc07a/nQm-sjd_MByLhgeW/images/brand/observability-icon-dark.png?fit=max&auto=format&n=nQm-sjd_MByLhgeW&q=85&s=ccbc183bca2a5e4ca78d30149e3836cc)

Agent Server를 쓰면 체크포인터와 스토어를 직접 구현하거나 설정하지 않아도 됩니다. 영속성 인프라는 서버가 처리합니다. Agent Server 설정을 다룬 외부 페이지는 서버 체크포인터 설정의 `backend`가 `"default"`, `"mongo"`, `"custom"` 중 하나이고 기본값 `"default"`가 PostgreSQL이라고 설명합니다. 같은 페이지에 따르면 스토어 항목 TTL의 `default_ttl`은 분 단위이며 새로 만든 항목에만 적용되고 기존 항목은 그대로입니다. 이 페이지는 `default_ttl`의 기본값을 만료 없음으로, 읽을 때 TTL을 갱신하는 `refresh_on_read`의 기본값을 `true`로 적고 있습니다. 자체 호스팅 LangSmith 배포를 다룬 외부 페이지는 Agent Server 호스팅을 켜면 컨트롤 플레인, 데이터 플레인 리스너, 클러스터에 Agent Server를 프로비저닝하는 오퍼레이터가 추가된다고 설명합니다. 이 페이지는 배포에 몇 분까지 걸릴 수 있고, 첫 배포는 데이터베이스를 만드느라 더 오래 걸린다고 적고 있습니다.

### 단계마다 run으로 남는 LangSmith 트레이스와 가려 둘 민감 데이터

트레이스는 에이전트가 입력에서 출력까지 거치는 단계의 연속이고, 각 단계는 run 하나로 표현됩니다. 준비물은 LangSmith 계정과 API 키입니다. 트레이스를 보내기 전에 에이전트를 한 번 만들어 두어야 합니다.

```bash
export LANGSMITH_AGENT_ID="<your-agent-id>"
export LANGSMITH_AGENT_ENVIRONMENT="local"
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-api-key>
```

`LANGSMITH_AGENT_ID`와 `LANGSMITH_AGENT_ENVIRONMENT`는 등록된 에이전트와 환경을 고릅니다. 퀵스타트는 선택 단계로 `LANGSMITH_TRACING`과 `LANGSMITH_API_KEY` 두 변수만 보여 주고, 관측 문서는 여기에 에이전트·환경 변수를 더합니다.

`LANGSMITH_TRACING`을 켜지 않은 상태에서도 `ls.tracing_context(enabled=True)`로 감싼 호출은 추적됩니다. 이 컨텍스트 매니저는 `tags`와 `metadata`도 받습니다. 같은 값을 invoke의 `config`에 넣어도 됩니다. 민감 데이터는 익명화기로 가립니다. 아래 예의 익명화기는 SSN 형식과 맞는 문자열을 LangSmith로 보내기 전에 `<ssn>`으로 바꾸며, 그래프에는 `with_config`의 callbacks로 붙입니다. 운영 진입점은 앞서 조립한 `agent_builder`와 `store`를 그대로 쓰고, 체크포인터만 Postgres로 바꿉니다.

```python
# excerpt: 운영 진입점 (agent_builder, store, Context, DB_URI는 앞서 정의)
import asyncio
from langchain.messages import HumanMessage
from langchain_core.tracers.langchain import LangChainTracer
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langsmith import Client
from langsmith.anonymizer import create_anonymizer

anonymizer = create_anonymizer([
    {"pattern": r"\b\d{3}-?\d{2}-?\d{4}\b", "replace": "<ssn>"}
])
tracer = LangChainTracer(client=Client(anonymizer=anonymizer))

async def serve():
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer:
        agent = agent_builder.compile(checkpointer=checkpointer, store=store).with_config(
            {"callbacks": [tracer]}
        )
        config = {
            "configurable": {"thread_id": str(uuid7())[:255]},
            "tags": ["production", "calculator-agent", "v1.0"],
            "metadata": {"user_id": "user_123", "environment": "production"},
        }
        return await agent.ainvoke(
            {"messages": [HumanMessage(content="Add 3 and 4.")]},
            config,
            context=Context(user_id="user_123"),
        )

asyncio.run(serve())
```

이 진입점에는 `setup()` 호출이 없습니다. 스키마는 앞의 마이그레이션 단계가 이미 만들어 두었기 때문입니다. 태그와 메타데이터는 LangSmith의 해당 트레이스에 붙습니다. `user_id`를 메타데이터로 남겨 두면 특정 사용자의 실패한 실행을 찾아 같은 `thread_id`의 체크포인트와 맞춰 볼 수 있습니다.

## 명시적 제어가 필요할 때의 LangGraph와 상위 추상화 사이의 선택

상태와 제어 흐름을 직접 설계해야 하는 애플리케이션이면 LangGraph를 직접 쓰고, 검증된 에이전트 루프를 빨리 얻는 것이 목적이면 그 위에 올라간 계층에서 시작합니다. LangGraph는 프롬프트나 에이전트 아키텍처를 정해 두지 않고 LangChain 없이도 동작합니다. 상위 수준의 에이전트 루프부터 갖추려면 Deep Agents나 LangChain 에이전트가 더 빠릅니다.

### 같은 LangGraph 위에 쌓인 세 계층

세 제품은 서로 대체재라기보다 한 스택의 층이며, 위층일수록 미리 정해진 것이 많습니다.

| 구분 | 성격 | 제공하는 것 |
|---|---|---|
| Deep Agents | 에이전트 하니스 | LangGraph 위의 계획, 서브에이전트, 파일시스템 도구, 컨텍스트 관리 |
| LangChain | 에이전트 프레임워크 | 모델, 도구, 에이전트 루프를 위한 추상화와 통합 |
| LangGraph | 오케스트레이션 런타임 | 지속 실행, 스트리밍, 휴먼 인 더 루프, 영속성 |

LangChain의 통합과 에이전트 추상화는 LangGraph 위에 구축되어 있습니다. 그래서 상위 계층에서 시작한 뒤에도 체크포인트나 인터럽트 같은 런타임 기능은 같은 기반에서 나옵니다.

### 계산기 에이전트로 본 판단 기준

지금까지 키운 계산기 에이전트를 기준으로 보면 선택이 분명해집니다. "Add 3 and 4."를 받아 도구를 부르고 답하는 루프만 필요했다면 직접 짠 `llm_call`, `should_continue`, `tool_node`는 상위 계층의 에이전트 루프가 대신해 줄 수 있습니다. 이후에 붙인 요소는 성격이 다릅니다. 도구를 실행하기 전에 인터럽트로 승인을 받고, 도구 노드에만 재시도 정책과 타임아웃, 오류 처리기를 걸고, `user_id`별 선호를 스토어 네임스페이스에 나눠 담았습니다. 이런 것은 어느 노드에서 무엇을 멈추고 어떤 경로로 보상할지를 애플리케이션이 정하는 설계입니다. 노드와 엣지 단위로 이런 결정을 내려야 하는 일이 많아질수록 LangGraph를 직접 다룰 가치가 커집니다.

### 직접 쓰면 떠안는 비용

저수준 런타임을 직접 쓰면 그 의미론도 직접 감당해야 합니다. 가장 큰 비용은 앞서 다룬 노드 재실행이며, Python SDK에서 재시도는 노드 실행에 at-least-once 의미론만 줄 뿐 외부 부수 효과를 정확히 한 번으로 만들지 않습니다. 결제나 이메일 발송을 노드 안에 둔다면 멱등성 키나 upsert로 설계하는 일은 프레임워크가 아니라 애플리케이션의 몫입니다.

서브그래프로 구조를 나누면 상태 가시성 문제가 생깁니다. 서브그래프는 부모 그래프 안에 노드로 들어가는 그래프입니다. 서브그래프마다 자체 체크포인트 네임스페이스를 관리하므로 그 갱신이 부모 그래프에 바로 보이지 않을 수 있습니다. 경계를 넘는 데이터는 스토어로 공유하거나 부모 체크포인트에 쓰도록 따로 설정해야 합니다.

스토어 검색은 결과가 조용히 잘립니다. `limit`를 넘는 결과는 아무 신호 없이 빠지고 기본 정렬도 백엔드마다 다르므로, 기억이 많은 사용자에게는 페이지 순회를 직접 넣어야 합니다. 개발 중에 쓰던 `InMemorySaver`가 재시작 때 모든 체크포인트를 잃는다는 사실도 운영 전환 전에 챙길 항목입니다.

> **핵심:** LangGraph의 장점과 비용은 같은 곳에서 나옵니다. 노드를 처음부터 다시 실행하는 단순한 재개 모델 덕분에 인터럽트, 재시도, 장애 복구가 하나의 체크포인트 구조로 통일되지만, 그 대가로 모든 노드를 재실행에 안전하게 짜야 합니다.

이 글의 판단은 다음과 같습니다. 새 프로젝트는 상위 계층으로 루프를 먼저 세우고, 승인 지점, 노드별 실패 처리, 스레드 경계를 넘는 메모리처럼 제어 흐름을 직접 그려야 하는 요구가 생기는 시점에 해당 부분을 LangGraph 그래프로 내려 짜는 편이 효율적입니다. 처음부터 LangGraph로 가는 것이 맞는 경우는 이런 요구가 출발점에서 이미 분명할 때입니다. 그 경우 앞서 말한 재실행 안전성 규율을 팀이 감당할 수 있는지 먼저 확인해야 합니다.

- - -

### Sources
* [LangGraph overview - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/overview)
* [Graph API overview - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/graph-api)
* [Checkpointers - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/checkpointers)
* [Persistence - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/persistence)
* [Streaming - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/streaming)
* [Interrupts - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/interrupts)
* [Fault tolerance - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
* [Quickstart - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/quickstart)
* [Memory - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/add-memory)
* [Stores - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/stores)
* [LangSmith Observability - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/observability)
* [Building LangGraph: Designing an Agent Runtime from first principles](https://www.langchain.com/blog/building-langgraph)
* [LangGraph.js Runs on a Class Named Pregel. Google's 2010 Paper Explains Your Graph - DEV Community](https://dev.to/gabrielanhaia/langgraphjs-runs-on-a-class-named-pregel-googles-2010-paper-explains-your-graph-4473)
* [LangGraph CLI - Docs by LangChain](https://docs.langchain.com/langsmith/cli)
* [Deploy with control plane - Docs by LangChain](https://docs.langchain.com/langsmith/deploy-with-control-plane)
