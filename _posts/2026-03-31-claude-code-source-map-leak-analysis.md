---
layout: post
title: "Claude Code 내부 아키텍처 분석"
subtitle: "Claude Code의 속살이 드러났습니다. npm Source Map 유출로 본 에이전틱 AI의 해부학."
description: >-
  npm Source Map 유출로 Claude Code의 비공개 코어 엔진 4,600여 파일이 드러났습니다.
  8계층 보안과 4단 메시지 압축, 에이전틱 루프를 아키텍처로 읽습니다.
date: 2026-03-31 12:00:00
modified: 2026-12-15
categories: ["Insights", "Agentic-AI"]
tags: ["Claude-Code", "Agentic-Architecture", "Context-Compaction", "Multi-Agent-Orchestration", "Security-Architecture", "Agentic-AI"]
cover: /assets/images/insights.jpg
use_math: false
lang: ko
translation_id: claude-code-source-map-leak-analysis
---

> Anthropic이 "오픈소스"라고 부르는 것과 실제로 오픈된 것 사이에는 4,600개 파일만큼의 간극이 있었습니다.

## TL;DR

- npm source map 실수로 Claude Code의 비공개 코어 엔진(4,600+ 파일) 전체가 노출됐습니다.
- 공식 "오픈소스" 저장소에는 플러그인 껍데기(279개 파일)만 들어 있었고, 핵심 엔진은 상용 비공개 코드였습니다.
- 내부에는 8단계 보안 계층, 4단계 메시지 압축, 비용 인식 에러 복구 같은 정교한 프로덕션 아키텍처가 구현돼 있습니다.
- 미출시 피처 플래그에서 음성 모드, 멀티 에이전트 Coordinator, 선제적 Kairos 모드 등 제품 로드맵도 드러났습니다.
- 실전 프로덕션 에이전틱 AI 시스템의 내부 설계를 코드 수준에서 살펴볼 수 있는 드문 사례입니다.

---

## 1. 무슨 일이 있었나

2026년 3월 31일 보안 연구자 Chaofan Shou가 X에 스크린샷 몇 장을 올렸습니다. Anthropic의 Claude Code 내부 소스코드 전체가 npm 패키지 안에 그대로 들어 있었다는 내용이었습니다. Source map(`.map`) 파일은 빌드 과정에서 압축·난독화된 코드를 원본 소스코드로 역추적하게 해 주는 디버깅용 매핑 파일입니다. 프로덕션 배포에서는 제외하는 것이 일반적이지만 배포 패키지에 그대로 남아 있었습니다.

[Reddit r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1s8ijfb/claude_code_source_code_has_been_leaked_via_a_map/)에서 큰 화제가 됐고, 커뮤니티는 몇 시간 만에 전체 코드베이스를 분석하기 시작했습니다.

정교한 해킹이나 사회공학 공격이 아니었습니다. 빌드 파이프라인에서 `.map` 파일을 프로덕션 패키지에서 빼는 단계를 누락한 단순 설정 실수였습니다. 하지만 그 `.map` 파일 안에는 내부 프롬프트 구조, 에이전트 오케스트레이션 로직, 도구 호출 패턴 등 Claude Code의 핵심 로직 전체가 담겨 있었습니다. Anthropic이 Claude Code를 얼마나 정교하게 설계했는지, 그리고 배포 검수에서는 얼마나 허술했는지가 동시에 드러났습니다.

먼저 확인해야 할 점이 있습니다. Anthropic은 Claude Code를 "오픈소스"로 소개해 왔고, 누구나 볼 수 있는 [공식 GitHub 저장소](https://github.com/anthropics/claude-code)도 공개해 두었습니다. 하지만 그 저장소에 들어 있는 것은 플러그인 시스템, Hook 예제, 설정 파일 템플릿, 11개의 예제 플러그인뿐입니다.

레스토랑의 메뉴판과 테이블 세팅만 공개하고 주방이 열려 있다고 말하는 상황과 비슷합니다. 실제 레시피와 조리 로직은 모두 뒤에 가려져 있었습니다. 이번에 npm source map으로 드러난 것은 TypeScript와 React로 작성된 4,600개 이상의 소스 파일, 55개 이상의 디렉토리 전체입니다. 라이선스도 Apache 2.0이 아니라 Anthropic Commercial Terms of Service이므로 일반적인 오픈소스와는 거리가 멉니다.

이 글에서는 법적·윤리적 논쟁 대신 유출된 코드에 드러난 기술 아키텍처를 분석합니다. 유출 자체는 뼈아픈 실수지만, 코드 내부의 엔지니어링 수준은 주목할 만합니다.

---

## 2. 전체 아키텍처: 생각보다 훨씬 큽니다

<a href="/assets/images/architecture-overview.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: 전체 시스템 아키텍처">
  <img src="/assets/images/architecture-overview.png" alt="전체 시스템 아키텍처" />
</a>

Claude Code를 처음 접하면 터미널에서 Claude에 지시하고 코드 수정 결과를 받는 단순한 API 래퍼로 생각하기 쉽습니다. 하지만 유출된 코드를 열어 보면 실제 규모가 예상보다 훨씬 큽니다.

### 기술 스택

| 레이어         | 기술                                                      | 왜 이 선택인가                                                                                                                                                   |
| -------------- | --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 런타임         | **Bun**                                                   | Node.js 대비 빠른 시작 시간과 네이티브 TypeScript 지원. 번들러의 `feature()` API로 빌드 시점에 불필요한 코드를 제거할 수 있습니다(뒤의 빌드 타임 게이트 절 참고) |
| 언어           | **TypeScript** (strict mode)                              | 4,600+ 파일 규모의 코드베이스에서 타입 안전성은 필수입니다                                                                                                       |
| UI             | **React 18 + [Ink](https://github.com/vadimdemedes/ink)** | 터미널에서 React 컴포넌트를 렌더링합니다. 권한 다이얼로그, 진행 표시줄, 멀티패널 레이아웃 등 복잡한 UI를 구성합니다                                              |
| API 클라이언트 | `@anthropic-ai/sdk`                                       | Anthropic 공식 SDK                                                                                                                                               |
| MCP 클라이언트 | `@modelcontextprotocol/sdk`                               | LLM이 외부 도구·데이터 소스와 표준화된 방식으로 통신하기 위한 개방형 프로토콜([Model Context Protocol](https://modelcontextprotocol.io/))                        |
| 피처 플래그    | **GrowthBook**                                            | 서버 측 기능 제어 및 A/B 테스트. 보안 킬 스위치부터 미출시 기능 게이트까지 담당합니다(뒤의 피처 플래그·미출시 기능 절 참고)                                      |
| 번들러         | **Bun bundler**                                           | `feature()` 함수의 반환값에 따라 사용되지 않는 코드 분기를 빌드에서 완전히 제거해 내부·외부 빌드를 분리합니다                                                    |

터미널 앱에 React를 쓰는 선택이 과해 보일 수 있습니다. 그러나 권한 다이얼로그(`PermissionDialog.tsx`), Worker 배지(`WorkerBadge`), 멀티패널 레이아웃, 실시간 스트리밍 UI 같은 복잡한 인터랙션을 보면 수긍이 갑니다. 단순 텍스트 출력에 머물지 않고 터미널 안에서 풍부한 UI를 구현했습니다.

### 공식 오픈소스 vs 유출 코드: 숫자로 보는 괴리

| 구분           | 공식 저장소 (`anthropics/claude-code`) | 유출 코드                              |
| -------------- | -------------------------------------- | -------------------------------------- |
| 파일 수        | ~279개 (스크립트/설정 위주)            | **4,600개+** (풀스택 엔진)             |
| 핵심 엔진      | **미포함**                             | 포함                                   |
| 도구 구현체    | **미포함**                             | 전체 포함 (Bash, Read, Write, Edit...) |
| 에이전틱 루프  | **미포함**                             | 포함 (`query.ts` 1,729줄)              |
| 권한 시스템    | **미포함**                             | 포함 (`permissions.ts` 52K)            |
| API 통신       | **미포함**                             | 포함 (스트리밍, 캐싱, 폴백)            |
| Bridge/원격    | **미포함**                             | 포함 (33+ 파일)                        |
| MCP 클라이언트 | **미포함**                             | 포함 (`client.ts` 119K)                |
| 라이선스       | Anthropic Commercial ToS               | 비공개 상용 코드                       |

279개와 4,600개 이상의 격차는 이 프로젝트에 "오픈소스"라는 표현이 적절한지 다시 묻게 만듭니다.

---

## 3. 에이전틱 루프: 심장을 열어봅니다

<a href="/assets/images/agentic-loop.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: 에이전틱 루프 상태 머신">
  <img src="/assets/images/agentic-loop.png" alt="에이전틱 루프 상태 머신" />
</a>

Claude Code의 핵심은 1,729줄짜리 `while(true)` 루프가 담긴 `query.ts`입니다. 사용자 입력을 받아 도구를 실행하고 결과를 다시 Claude에 전달하는 전체 사이클("에이전틱 루프")을 이 파일이 제어합니다.

### 3.1 Async Generator: 우아한 설계 선택

가장 먼저 눈에 띄는 부분은 함수 시그니처입니다.

```typescript
export async function* query(
  params: QueryParams,
): AsyncGenerator<
  | StreamEvent
  | RequestStartEvent
  | Message
  | TombstoneMessage
  | ToolUseSummaryMessage,
  Terminal  // 반환값: 종료 이유
>
```

`async function*`는 async generator입니다. 값을 한 번만 `return`하는 일반 함수와 달리 generator는 `yield`로 값을 여러 번 내보냅니다. 여기에 `async`가 붙으면 API 호출이나 파일 읽기 같은 비동기 작업을 `await`하면서 중간 결과를 차례로 내보낼 수 있습니다.

이벤트를 연속으로 방출하는 전통적인 구현은 두 가지입니다. **이벤트 이미터(EventEmitter)**는 Node.js 스트림처럼 `emitter.on('data', callback)`으로 이벤트 이름마다 콜백을 등록하고, **콜백 기반**은 `query(params, onEvent, onDone, onError)`처럼 이벤트·완료·오류마다 별도 함수를 넘깁니다. 두 방법 모두 이벤트 흐름, 종료 처리, 에러 처리가 서로 다른 채널로 흩어져 코드가 커질수록 종료 이벤트를 놓치거나 에러 핸들러 등록을 빠뜨리는 버그가 생기기 쉽습니다.

Async generator는 이 세 흐름을 하나의 함수 안에 통합합니다. 호출자는 `for await...of` 루프로 이벤트를 하나씩 소비하다가 루프가 끝나면 `return` 값으로 종료 이유(`Terminal`)를 받습니다. 에러가 나면 generator 안에서 `throw`한 예외가 호출자의 `try-catch`로 그대로 전파되므로 별도의 에러 채널이나 콜백 등록이 필요 없습니다.

스트리밍 이벤트, 정상 종료, 에러 전파를 단일 함수 시그니처로 묶어 복잡한 상태 머신을 다루는 에이전틱 루프에 잘 맞는 구조입니다.

### 3.2 불변 파라미터 + 가변 상태: Continue Site 패턴

루프는 두 종류의 데이터를 명확히 분리합니다.

루프 전체에서 변하지 않는 **불변 파라미터**는 이렇습니다.

```typescript
type QueryParams = {
  messages: Message[]
  systemPrompt: SystemPrompt
  canUseTool: CanUseToolFn       // 권한 검사 콜백
  toolUseContext: ToolUseContext   // 도구 실행 컨텍스트
  taskBudget?: { total: number }  // API task_budget (beta)
  maxTurns?: number               // 최대 턴 제한
  fallbackModel?: string          // 폴백 모델
  querySource: QuerySource        // 쿼리 출처 (REPL, agent 등)
  // ...
}
```

매 반복마다 갱신되는 **가변 상태**는 따로 둡니다.

```typescript
type State = {
  messages: Message[]
  toolUseContext: ToolUseContext
  autoCompactTracking: AutoCompactTrackingState | undefined
  maxOutputTokensRecoveryCount: number
  hasAttemptedReactiveCompact: boolean
  maxOutputTokensOverride: number | undefined
  pendingToolUseSummary: Promise<ToolUseSummaryMessage | null> | undefined
  stopHookActive: boolean | undefined
  turnCount: number
  transition: Continue | undefined  // 이전 이터레이션의 계속 사유
}
```

눈여겨볼 패턴은 **"Continue Site"**입니다. 루프 안에서 상태를 갱신하고 다음 반복으로 넘어가는 지점(site)을 뜻하며 소스 코드 주석에 의도가 직접 적혀 있습니다.

```typescript
// Continue site는 9개의 개별 대입문 대신 `state = { ... }` 한 번으로 상태를 갱신합니다.
```

9개의 필드를 따로 수정하지 않고 전체 상태 객체를 한 번에 재할당합니다.

```typescript
state = {
  ...state,
  messages: newMessages,
  turnCount: nextTurnCount,
  transition: { reason: 'next_turn' }
}
```

장점은 두 가지입니다. 첫째, 상태 전이가 **원자적(atomic)**입니다. 9개 필드를 한 줄씩 바꾸다 3번째 줄에서 예외가 발생하면 앞의 2개만 바뀐 반쪽짜리 상태가 남지만, 객체를 통째로 재할당하면 그런 중간 상태 자체가 생기지 않습니다. 둘째, `transition` 필드에 다음 턴으로 넘어간 이유(`'next_turn'`, 에러 복구, 폴백 모델 전환 등)를 명시하므로 테스트에서 메시지 본문을 직접 확인하지 않고도 복구 경로의 동작을 검증할 수 있습니다.

상태를 직접 변경하지 않고 새 객체로 교체하는 React의 `setState` 철학이 백엔드 루프 설계에도 반영돼 있습니다.

에이전틱 루프에서는 상태 관리 버그가 곧바로 불필요한 API 호출과 토큰 비용으로 이어집니다. Cursor나 Windsurf 같은 경쟁 제품도 유사한 루프를 갖추고 있겠지만 코드가 비공개여서 이 수준의 상태 관리 엄밀성이 적용됐는지는 알 수 없습니다.

### 3.3 턴당 6단계 파이프라인: 상세 워크스루

각 턴은 다음 6단계를 거칩니다. 소스 코드의 실제 줄 번호와 함께 살펴보겠습니다.

#### 1단계: Pre-Request Compaction (lines 365-548)

API를 호출하기 전에 대화 히스토리를 정리합니다. 5개의 압축 장치가 저렴한 순서대로 적용됩니다. 상세한 동작 원리는 뒤의 메시지 압축 장에서 다루고, 여기서는 순서와 역할만 요약합니다.

1. **Tool Result Budget**: 파일 읽기나 검색 결과처럼 수천 줄에 달할 수 있는 도구 실행 결과를 예산 안으로 잘라냅니다.
2. **Snip Compact**: 오래된 메시지를 통째로 버립니다. 가장 저렴하지만 정보 손실이 가장 큽니다.
3. **Microcompact**: 프롬프트 캐시를 고려해 개별 도구 결과를 선택적으로 비웁니다.
4. **Context Collapse**: 원본은 건드리지 않고 메시지 블록 단위로 축소된 뷰를 생성합니다.
5. **Auto-Compact**: 앞선 4단계로도 부족할 때 전체 대화를 LLM으로 요약합니다. 비용이 가장 크지만 핵심 정보 보존율이 높습니다.

코드 흐름은 이렇습니다.

```typescript
// 1. Tool Result Budget 적용 (lines 369-394)
messagesForQuery = await applyToolResultBudget(
  messagesForQuery,
  toolUseContext.contentReplacementState,
  // 에이전트/REPL 소스만 교체 기록을 저장 (resume을 위해)
  persistReplacements ? records => void recordContentReplacement(...) : undefined,
)

// 2. Snip Compact — 가장 저렴 (lines 401-410)
if (feature('HISTORY_SNIP')) {
  const snipResult = snipModule!.snipCompactIfNeeded(messagesForQuery)
  messagesForQuery = snipResult.messages
  snipTokensFreed = snipResult.tokensFreed
}

// 3. Microcompact — 캐시 인식 도구 결과 클리어 (lines 413-426)
const microcompactResult = await deps.microcompact(messagesForQuery, toolUseContext, querySource)
messagesForQuery = microcompactResult.messages

// 4. Context Collapse — 단계적 축소 (lines 440-447)
if (feature('CONTEXT_COLLAPSE') && contextCollapse) {
  const collapseResult = await contextCollapse.applyCollapsesIfNeeded(...)
  messagesForQuery = collapseResult.messages
}

// 5. Auto-Compact — 임계값 초과 시 전체 요약 (lines 453-543)
const { compactionResult, consecutiveFailures } = await deps.autocompact(...)
```

Context Collapse가 Auto-Compact 앞에 배치된 이유는 소스 코드 주석에 분명히 적혀 있습니다.

```typescript
// Auto-Compact보다 먼저 실행됩니다. Collapse만으로 Auto-Compact
// 임계값 아래로 줄어들면, Auto-Compact는 실행되지 않고(no-op)
// 단일 요약 대신 세밀한 컨텍스트를 유지할 수 있습니다.
```

Collapse만으로 토큰이 충분히 줄어들면 비싼 API 호출이 필요한 Auto-Compact가 실행되지 않으므로, 세밀한 컨텍스트를 최대한 유지하면서 비용을 아낄 수 있습니다.

다만 압축으로 오래된 메시지를 삭제하면 서버는 삭제된 메시지에서 소비된 토큰량을 알 수 없습니다. 그래서 클라이언트가 누적 사용 토큰과 남은 예산을 직접 계산해 서버에 전달합니다. 서버와 클라이언트가 서로 다른 시점의 히스토리를 보고 있어 생기는 동기화 문제입니다.

#### 2단계: API Call & Streaming (lines 659-863)

```typescript
for await (const message of deps.callModel(
  fullSystemPrompt,
  prependUserContext(messagesForQuery, userContext),
  toolUseContext,
  { taskBudget, taskBudgetRemaining, maxOutputTokensOverride, skipCacheWrite },
)) {
  // 스트리밍 이벤트 처리
}
```

이 단계의 핵심은 **StreamingToolExecutor**입니다. 일반적인 구현은 "Claude 응답 완료 → 도구 실행 → 결과 반환" 순으로 동작하지만, Claude Code는 모델이 응답을 스트리밍하는 동안 도구를 병렬로 미리 실행합니다. 모델이 "파일을 읽어 보겠습니다"라고 출력하는 시점에 이미 파일 읽기가 시작돼 사용자가 체감하는 대기 시간을 줄입니다.

물론 모든 도구를 무작정 동시에 실행할 수는 없습니다. 읽기 도구 두 개는 병렬 실행해도 안전하지만 파일 쓰기와 읽기가 동시에 돌면 결과가 꼬일 수 있습니다. 코드는 이를 단순한 플래그 조건으로 제어합니다.

```typescript
// StreamingToolExecutor.ts
private canExecuteTool(isConcurrencySafe: boolean): boolean {
  const executingTools = this.tools.filter(t => t.status === 'executing')
  return (
    executingTools.length === 0 ||
    (isConcurrencySafe && executingTools.every(t => t.isConcurrencySafe))
  )
}
```

모든 도구에는 `isConcurrencySafe`(동시 실행 안전) 플래그가 붙습니다. `FileReadTool`, `GlobTool`, `GrepTool` 같은 읽기 전용 도구는 `true`여서 병렬 실행이 가능하고, `FileWriteTool`이나 `BashTool`처럼 파일 시스템이나 환경을 바꾸는 도구는 `false`여서 단독으로만 실행됩니다. 위 조건은 "현재 실행 중인 도구가 없거나, 실행 중인 도구와 새 도구 모두 동시 실행 안전할 때만 허용한다"는 뜻입니다.

한 도구가 에러를 내면 함께 실행 중이던 형제 도구들도 `sibling_error`로 취소됩니다.

```typescript
type AbortReason =
  | 'sibling_error'       // 형제 도구 에러 → 나도 취소
  | 'user_interrupted'     // 사용자가 Ctrl+C / ESC
  | 'streaming_fallback'   // 모델 폴백으로 폐기
```

모델 폴백도 여기서 처리됩니다. API 호출이 실패하거나 주 모델이 응답하지 못하면 미리 지정한 대체 모델(fallback model)로 자동 전환합니다.

```typescript
if (innerError instanceof FallbackTriggeredError && fallbackModel) {
  currentModel = fallbackModel
  attemptWithFallback = true
  // 고아(orphan) 메시지에 tombstone 생성
  yield* yieldMissingToolResultBlocks(assistantMessages, 'Model fallback triggered')
  // StreamingToolExecutor 초기화 후 재시도
}
```

여기서 쓰이는 tombstone(묘비) 메시지는 모델 전환 시 히스토리 정합성을 맞추는 마커입니다. 모델이 바뀌면 이전 모델이 요청했던 도구 호출은 무효가 되지만, 히스토리에 호출 기록만 남고 결과가 비어 있으면 API 요청 형식이 깨집니다. 데이터베이스에서 삭제된 레코드에 마커를 남기듯 "이 도구 호출은 모델 폴백으로 폐기됐다"는 기록을 채워 히스토리의 쌍을 맞춥니다.

#### 3단계: 에러 복구 캐스케이드 (lines 1062-1256)

아키텍처 관점에서 가장 눈여겨볼 부분입니다. 프롬프트 길이 초과(413 에러)나 출력 토큰 한도 초과 같은 API 오류가 나면 단순한 클라이언트는 에러를 그대로 노출하고 종료하지만, Claude Code는 **저비용에서 고비용 순으로** 단계적 복구를 시도합니다.

**Prompt-too-long (413 에러) 복구 3단계**는 이렇습니다.

```
1단계: Context Collapse 드레인 (비용: 0)
  └ Context Collapse는 평소에 "이 블록은 축소할 수 있다"는 후보를 미리 골라둡니다(프리뷰).
    413 에러가 발생하면, 대기 중이던 축소 후보들을 즉시 확정(커밋)해서 컨텍스트를 줄입니다.
    이미 준비된 것을 적용만 하면 되므로 추가 API 호출이 필요 없습니다.

2단계: Reactive Compact (비용: API 1회 호출)
  └ 전체 대화를 요약합니다. 이미지를 스트리핑하고, 요약 후 재시도합니다.
  └ "strip retry" — 요약 자체도 너무 크면 미디어를 제거한 뒤 한 번 더 시도합니다.

3단계: 에러 표출
  └ 모든 시도가 실패하면 사용자에게 에러를 보여줍니다.
```

**Max-output-tokens 복구**도 같은 3단계 구조입니다.

```
1단계: 토큰 캡 에스컬레이션 (비용: 0)
  └ 8K → 64K (ESCALATED_MAX_TOKENS)로 투명하게 올립니다.
  └ 메타 메시지 없이 자동으로 처리됩니다. 사용자는 모릅니다.

2단계: Resume 메시지 주입 (비용: API 재호출, 최대 3회)
  └ "이전 응답이 잘렸습니다. 잘린 부분부터 이어서 작성해주세요"
  └ 라는 메시지를 주입하고 모델을 다시 호출합니다.
  └ maxOutputTokensRecoveryCount를 추적해서 최대 3회까지만 시도합니다.

3단계: 복구 소진
  └ 3회 시도 후에도 해결 안 되면 현재까지의 결과로 완료 처리합니다.
```

이 캐스케이드의 설계 원칙은 분명합니다. **첫 번째 시도는 항상 무료(free)로 처리**하고, 전체 대화를 요약하는 비싼 작업은 최후의 수단으로 미룹니다. 단순 재시도를 넘어 비용과 효과를 따져 설계한 복구 전략입니다.

#### 4단계: Stop Hooks & Token Budget (lines 1267-1355)

Stop hook은 사용자 정의 검증 로직을 실행합니다. "테스트를 통과하지 않으면 멈추지 마"라는 hook을 걸어 두면 Claude가 작업을 마치려 할 때 hook이 실행되고, 실패 시 hook의 에러 메시지가 대화에 주입돼 Claude가 다시 수정에 들어갑니다.

토큰 버짓에는 예산을 다 쓸 때 멈추는 조건뿐 아니라 **진전이 없으면 예산이 남아 있어도 멈추는 로직**이 들어 있습니다.

```typescript
function checkTokenBudget(tracker, budget, globalTurnTokens) {
  const pct = (turnTokens / budget) * 100
  const isDiminishing = (
    continuationCount >= 3 &&        // 3회 이상 연속으로 계속했고
    deltaSinceLastCheck < 500 &&     // 직전 체크 이후 생성된 토큰이 500 미만이고
    lastDeltaTokens < 500            // 그 전에도 500 미만이면 → "삽질 중"
  )

  if (!isDiminishing && turnTokens < budget * 0.9) {  // 삽질 아니고 예산 90% 미만이면
    return { action: 'continue', nudgeMessage: ... }   // 계속
  }
  return { action: 'stop', completionEvent: { diminishingReturns, ... } }  // 중단
}
```

이 로직이 **감소 수익(diminishing returns) 감지**입니다. 3회 연속으로 작업을 이어 갔는데도 매번 500토큰 미만만 생성하면 진전이 없다고 판단해 중단합니다. 예산의 90%를 쓰기 전까지는 계속 진행하되 의미 없는 반복을 막습니다. 에이전틱 루프에서 가장 위험한 무한 루프와 토큰 낭비를 자동으로 차단하는 안전장치입니다.

#### 5단계: Tool 실행 (lines 1363-1520)

2단계에서 시작된 스트리밍 모드와 배치 모드가 여기서 합쳐집니다. 2단계에서 `StreamingToolExecutor`가 이미 병렬 안전 도구들을 실행해 두었으므로, 여기서는 그 결과를 수거하고 남은 도구를 순차 실행합니다.

```typescript
// 스트리밍: 2단계에서 이미 실행한 병렬 안전 도구의 결과를 수거
if (streamingToolExecutor) {
  toolResults = await streamingToolExecutor.getRemainingResults()
}

// 배치: 스트리밍으로 처리되지 않은 나머지 도구를 순차 실행
toolResults = await runTools(toolUseBlocks, toolUseContext, canUseTool)
```

도구가 실행되는 동안 터미널 스피너는 실시간으로 갱신됩니다. `progressAvailableResolve` Promise resolver가 새 진행 상황이 생겼다는 신호를 UI 소비자에 보내고, UI가 이를 받아 스피너 텍스트를 업데이트합니다.

#### 6단계: Post-Tool & 다음 턴 전이 (lines 1547-1727)

도구 실행이 끝나면 다음 턴을 위한 부가 작업을 처리합니다. 여기서 돋보이는 패턴이 **prefetch(미리 가져오기)**입니다. 1단계(압축)에서 스킬 목록 조회와 메모리 로드처럼 지연이 큰 작업을 미리 시작해 두고, 6단계에서 그 결과를 수확(consume)합니다. 2~5단계가 돌아가는 동안 백그라운드에서 요청이 완료되므로 추가 대기 시간이 거의 사라집니다.

```typescript
// 1. 스킬 디스커버리 소비 — 1단계에서 prefetch한 결과를 여기서 수확
if (pendingSkillPrefetch?.settledAt !== null) {
  const skillAttachments = await pendingSkillPrefetch.promise
}

// 2. 메모리 어태치먼트 소비 — 역시 1단계에서 prefetch한 결과를 수확
if (pendingMemoryPrefetch?.settledAt !== null) {
  const memoryAttachments = await pendingMemoryPrefetch.promise
}

// 3. 큐된 명령어 드레인 — 도구 실행 중 쌓인 슬래시 명령어, 태스크 알림 등을 처리
const queuedCommands = getCommandsByMaxPriority(...)

// 4. MCP 서버 도구 새로고침 — 외부 도구 목록이 바뀌었을 수 있으므로 갱신
if (toolUseContext.options.refreshTools) {
  toolUseContext.options.tools = toolUseContext.options.refreshTools()
}
```

부가 작업을 마치면 다음 턴으로 상태를 전이합니다.

```typescript
// Continue Site: 다음 턴으로
state = {
  messages: [...messagesForQuery, ...assistantMessages, ...toolResults],
  toolUseContext: toolUseContextWithQueryTracking,
  autoCompactTracking: tracking,
  turnCount: nextTurnCount,
  transition: { reason: 'next_turn' },
}
// while(true) 루프 상단으로 돌아감
```

### 3.4 종료 이유: 루프가 끝나는 9가지 방법

| Exit Reason         | 의미                                  | 발생 지점       |
| ------------------- | ------------------------------------- | --------------- |
| `completed`         | 정상 완료 (도구 호출 없이 응답 종료)  | line 1264, 1357 |
| `blocking_limit`    | 하드 토큰 한도 도달                   | line 646        |
| `aborted_streaming` | 스트리밍 중 사용자 중단 (Ctrl+C)      | line 1051       |
| `aborted_tools`     | 도구 실행 중 사용자 중단              | line 1515       |
| `prompt_too_long`   | 복구 시도 후에도 프롬프트 초과        | line 1175, 1182 |
| `image_error`       | 이미지 검증 실패 (크기 초과 등)       | line 977, 1175  |
| `model_error`       | 예상치 못한 모델 에러                 | line 996        |
| `hook_stopped`      | Stop hook이 진행을 차단               | line 1520       |
| `max_turns`         | 최대 턴 수 초과 (`maxTurns` 파라미터) | line 1711       |

### 3.5 QueryEngine.ts: 세션과 턴의 상위 관리자

`query.ts`가 "사용자 입력 → Claude 응답 → 도구 실행 → 다시 Claude"라는 단일 사이클을 맡는다면, 여러 입력에 걸친 **세션 전체**는 `QueryEngine.ts`(1,295줄)가 관리합니다.

```typescript
class QueryEngine {
  mutableMessages: Message[]       // 전체 대화 히스토리
  permissionDenials: PermissionDenial[]  // 도구 권한 거부 기록
  totalUsage: Usage                // 누적 토큰 사용량
  readFileState: FileStateCache    // 파일 상태 캐시 (중복 읽기 방지)
  discoveredSkillNames: Set<string> // 발견된 스킬 (턴마다 초기화)
  loadedNestedMemoryPaths: Set<string> // 로드된 메모리 경로 (중복 방지)
}
```

`submitMessage()` 메서드가 사용자 입력을 받아 `query()`를 호출하고 결과를 세션에 축적합니다. 매 턴의 토큰 사용량도 아래처럼 누적해 세션 전체 비용을 추적합니다.

```typescript
this.totalUsage = accumulateUsage(this.totalUsage, currentMessageUsage)
```

트랜스크립트(대화 기록) 저장에는 비대칭 전략이 적용됩니다.

```typescript
// 사용자 메시지: 블로킹 저장 (--resume 복원에 필수)
await recordTranscript(userMessage)

// 어시스턴트 메시지: fire-and-forget (실행만 하고 완료를 기다리지 않는 비동기 패턴)
recordTranscript(assistantMessage)  // await 없음
```

사용자 메시지는 `--resume`으로 세션을 복원할 때 반드시 필요하므로 디스크 기록이 끝날 때까지 기다립니다(`await`). 반면 어시스턴트 응답은 없어도 세션 복원 자체는 가능하므로 저장 요청만 보내고 완료를 기다리지 않은 채 다음 단계로 넘어갑니다(`await` 없음). 저장이 실패하더라도 루프는 멈추지 않습니다. 디스크 I/O 대기 시간을 절반 가까이 줄이면서 유실되면 안 되는 데이터는 확실히 지키는 절충안입니다.

---

## 4. 메시지 압축: 컨텍스트 윈도우와의 정교한 전쟁

<a href="/assets/images/compaction-layers.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: 메시지 압축 계층">
  <img src="/assets/images/compaction-layers.png" alt="메시지 압축 계층" />
</a>

에이전틱 AI 도구의 가장 큰 제약은 컨텍스트 윈도우 한계입니다. 대화가 길어지면 이전 내용이 잘려 나가거나 API가 413(Prompt Too Long) 에러를 반환합니다. Claude Code는 비용과 정보 손실 정도가 서로 다른 4개 계층으로 이 문제를 다루며, 항상 가장 저렴한 단계부터 적용합니다.

### 4.1 Snip Compact — 가장 저렴하고 가장 과격합니다

비용: **무료** (API 호출 없음)
정보 손실: **높음**

"Snip(잘라내기)"이라는 이름대로 오래된 메시지를 통째로 버리고 최근 컨텍스트만 남깁니다. 요약이나 분석 없이 삭제해 정보 손실이 크지만 API 호출이 없어 비용은 0입니다. `HISTORY_SNIP` 피처 플래그 뒤에 있으며, 주로 UI 없이 백그라운드에서 돌아가는 헤드리스(headless) 세션에 쓰입니다. 사람이 직접 보지 않는 자동화 세션이라 과감한 삭제가 허용됩니다.

```typescript
const snipResult = snipModule!.snipCompactIfNeeded(messagesForQuery)
messagesForQuery = snipResult.messages
snipTokensFreed = snipResult.tokensFreed
```

Snip이 제거한 토큰 수(`snipTokensFreed`)는 뒤의 Auto-Compact 단계로 전달됩니다. Auto-Compact는 현재 토큰 수가 임계값을 넘었는지로 발동 여부를 정하는데, `tokenCountWithEstimation`은 남아 있는 메시지만 세므로 Snip이 이미 줄여 둔 양을 모릅니다. 이 값을 넘겨주지 않으면 Snip만으로 충분한데도 Auto-Compact가 불필요하게 발동합니다. 소스 주석에도 이 이유가 적혀 있습니다.

```typescript
// snipTokensFreed를 Auto-Compact로 전달하여 임계값 판단에 반영합니다.
// tokenCountWithEstimation만으로는 Snip이 제거한 양을 알 수 없기 때문입니다.
```

### 4.2 Microcompact (530줄) — 캐시를 존중하는 선택적 클리어

비용: **무료** (API 호출 없음)
정보 손실: **중간**

"Micro"는 대화 전체가 아니라 특정 도구 결과만 골라 개별적으로 비운다는 뜻입니다. 예를 들어 10턴 전에 `file_read`로 읽은 수백 줄짜리 파일 내용은 이미 모델이 소화했으므로 원본 대신 `"[Old tool result content cleared]"` 같은 짧은 자리표시자로 바꿔도 이후 대화에 큰 지장이 없습니다.

```typescript
// 클리어 대상: file_read, shell, grep, glob, web_search, web_fetch, file_edit, file_write
// 결과를 "[Old tool result content cleared]"로 교체
// 이미지/문서: 2,000 토큰으로 추정
// 텍스트: 대략적 토큰 카운트로 추정
```

하지만 아무 도구 결과나 바로 비우면 안 됩니다. 이 계층의 핵심 장치는 **캐시 편집 블록 피닝(cache edit block pinning)**입니다.

먼저 **프롬프트 캐싱** 원리를 확인해야 합니다. Anthropic API에 프롬프트를 보낼 때 앞부분(프리픽스)이 이전 요청과 같으면 서버가 그 구간의 계산을 건너뜁니다. 매 턴마다 시스템 프롬프트와 이전 대화 전체를 다시 보내는 에이전틱 루프에서는 캐싱이 비용과 지연을 크게 줄여 줍니다.

문제는 Microcompact가 대화 중간의 도구 결과를 비우면 그 지점부터 프롬프트가 달라져 이후 캐시가 전부 무효화된다는 점입니다. 앞쪽의 오래된 `grep` 결과 하나를 지웠다가 뒤쪽 수만 토큰의 캐시가 날아가면 오히려 비용이 늘어납니다.

**캐시 편집 블록 피닝**은 캐시된 프리픽스 범위 안에 있는 도구 결과를 지우지 않고 고정(pin)해 두는 기법입니다. 동작 순서는 다섯 단계입니다.

1. 어떤 도구 결과가 현재 캐시된 프리픽스 범위 안에 있는지 추적합니다.
2. 캐시 범위 안의 결과는 클리어 대상에서 제외합니다(피닝).
3. 캐시 범위 밖의 결과만 안전하게 비웁니다.
4. 피닝된 결과는 `pendingCacheEdits`에 나중에 비울 후보로 기록합니다.
5. 다음 턴에서 캐시 범위가 바뀌어 더 이상 캐시 안에 있지 않게 된 후보들을 그때 비웁니다.

```typescript
const pendingCacheEdits = feature('CACHED_MICROCOMPACT')
  ? microcompactResult.compactionInfo?.pendingCacheEdits
  : undefined
```

당장 지우면 캐시가 깨지므로 안전한 시점까지 미뤄 두는 전략입니다. 캐시 미스 한 번이 수만 토큰 재계산으로 이어지므로, 섣불리 비워 캐시를 깨는 것보다 프롬프트를 조금 더 크게 유지하는 편이 저렴합니다. 캐시 히트율 유지와 컨텍스트 축소라는 상충 목표 사이의 균형을 이 피닝 메커니즘이 잡습니다.

### 4.3 Context Collapse — 단계적 축소

비용: **낮음**
정보 손실: **중간**

이 계층은 Git의 커밋 모델과 비슷한 "단계적 축소(staged collapse)"를 사용하며 두 단계로 나뉩니다.

**프리뷰(preview) 단계**에서는 대화를 스캔하며 축소 후보를 고릅니다. 예를 들어 10턴 전에 5개 파일을 연속으로 읽은 블록이 있으면 "5개 파일을 읽어 X를 확인함"이라는 한 줄 요약 후보로 표시합니다. 이 시점에는 실제 메시지가 바뀌지 않습니다.

**커밋(commit) 단계**에서는 프리뷰에서 고른 후보를 실제로 축소하되, **원본 메시지는 수정하지 않습니다.** 대신 요약 결과를 별도 collapse 저장소에 두고, API 요청 시 `projectView()` 함수가 원본 위에 축소된 뷰를 덧씌워 전달합니다.

소스 주석이 이 구조를 그대로 설명합니다.

```typescript
// 아무것도 yield하지 않습니다 — 축소된 뷰는 REPL 전체 히스토리에 대한
// 읽기 시점 프로젝션입니다. 요약 메시지는 REPL 배열이 아닌 별도의 collapse
// 저장소에 보관됩니다. 이 덕분에 축소 결과가 턴을 넘어서도 유지됩니다.
// projectView()가 매 진입 시 커밋 로그를 재생(replay)합니다.
```

이를 **읽기 시점 프로젝션(read-time projection)**이라고 합니다. 데이터베이스에서 원본 테이블은 그대로 두고 조회 시 가공된 결과를 보여 주는 가상 뷰(view)와 같은 원리입니다. 원본 메시지 배열을 건드리지 않고 API 전송 시점에만 축소된 뷰를 계산합니다.

이렇게 설계한 이유는 두 가지입니다. 첫째, REPL 히스토리 원본을 보존하면 축소를 되돌리거나 다른 뷰를 만들 수 있습니다. 둘째, 캐시 영향을 줄일 수 있습니다. 축소가 적용되는 순간에는 토큰 시퀀스가 바뀌어 캐시가 한 번 리셋되지만, `projectView()`가 매 턴 같은 커밋 로그를 재생하므로 다음 턴부터는 새 접두어가 안정적으로 유지됩니다. 매번 다른 요약 문장이 나오는 Auto-Compact와 달리 한 번 확정된 축소는 같은 토큰 시퀀스를 재현합니다. 코드에서 `notifyCompaction()`을 호출해 캐시 감지 기준선을 리셋하는 것도 이 때문입니다.

### 4.4 Auto-Compact (351줄) — 최후의 수단

비용: **높음** (Claude API 추가 호출)
정보 손실: **낮음** (AI가 요약하므로 핵심은 보존)

앞선 3개 계층(Snip, Microcompact, Context Collapse)이 기존 메시지를 자르거나 비우거나 뷰를 축소한다면, Auto-Compact는 전체 대화 히스토리를 Claude에 보내 요약을 요청합니다. 모델이 맥락을 이해하고 핵심만 추려 정보 손실은 가장 적지만 추가 API 호출이 발생해 비용도 가장 높습니다.

발동 시점을 정하는 임계값 로직은 단순합니다.

```typescript
function getAutoCompactThreshold(model: string): number {
  const effectiveContextWindow = getEffectiveContextWindowSize(model)
  return effectiveContextWindow - 13_000  // 13K 토큰 버퍼
}
```

컨텍스트 윈도우에서 13K 토큰을 시스템 프롬프트, 도구 정의, 다음 턴 모델 응답용 여유 공간으로 남겨 두고, 나머지가 대화 히스토리로 차면 자동 압축을 실행합니다.

여기에 **서킷 브레이커(circuit breaker)** 패턴이 결합됩니다. 전기 차단기가 과부하 시 회로를 끊듯, 연속 실패가 감지되면 추가 시도를 멈춥니다.

```typescript
MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES = 3
```

대화가 지나치게 길어지면 요약 요청 자체도 컨텍스트 한도를 넘어 실패할 수 있습니다. 서킷 브레이커가 없으면 압축 실패와 재시도의 무한 루프에 빠집니다. 3회 연속 실패하면 서킷 브레이커가 동작해 시도를 중단하고 앞의 에러 복구 캐스케이드로 제어를 넘깁니다.

### 4.5 Full Compaction (1,705줄) — Auto-Compact의 엔진룸

Auto-Compact가 요약을 요청하기 전에 요약 대상 자체를 정리하는 전처리 단계입니다. 요약 프롬프트 역시 컨텍스트 한도가 있으므로 불필요한 요소를 미리 줄여 요약 성공률을 높입니다.

1. **이미지 스트리핑**: 이미지와 문서를 `[image]`·`[document]` 자리표시자로 교체합니다. 이미지 한 장이 수천 토큰을 차지하지만 요약 모델에는 이미지가 있었다는 사실만 남기면 충분합니다.
2. **API 라운드 그룹핑**: Claude API에서 `tool_use`(도구 호출 요청)와 `tool_result`(실행 결과)는 반드시 쌍으로 존재해야 합니다. 한쪽만 지우면 API가 요청을 거부하므로 둘을 한 그룹으로 묶어 함께 제거합니다.
3. **Thinking 블록 제거**: (Anthropic 내부 빌드 전용) 요약에 넣을 필요 없는 중간 추론(chain-of-thought) 블록을 압축 전에 제거합니다.
4. **PTL(Prompt-Too-Long) 재시도**: 전처리 뒤에도 요약 요청이 컨텍스트 한도를 넘으면 가장 오래된 API 라운드 그룹부터 제거합니다. 한도 안으로 들어올 때까지 반복하되 해소되지 않으면 전체 그룹의 20%를 한꺼번에 버리는 폴백으로 넘어갑니다.

```typescript
truncateHeadForPTLRetry(messages, ptlResponse) {
  // prompt-too-long 초과분이 해소될 때까지 가장 오래된 API 라운드 그룹부터 제거
  // 해소되지 않으면 전체 그룹의 20%를 제거하는 것으로 폴백
}
```

### 4.6 토큰 경고 상태 시스템

압축 계층들이 백그라운드에서 동작하는 동안 사용자에게도 컨텍스트 사용량을 4단계 경고 상태 머신으로 알립니다.

```
[정상]
  ↓ 컨텍스트 윈도우까지 20K 토큰 남음
[Warning] ← 노란색 경고. "대화가 길어지고 있습니다"
  ↓ 컨텍스트 윈도우까지 20K 토큰 남음
[Error] ← 주황색 경고. "곧 압축이 발동합니다"
  ↓ 컨텍스트 윈도우까지 13K 토큰 남음
[AutoCompact] ← 자동 압축 발동. 사용자에게 알림
  ↓ 컨텍스트 윈도우까지 3K 토큰 남음
[BlockingLimit] ← 빨간색. 자동 압축으로도 부족, 수동 압축(/compact)만 가능
```

### 인사이트: 왜 4단계인가

4단계 압축은 단순히 강도를 높여 가는 직선 구조가 아닙니다. 각 계층이 비용, 정보 보존, 캐시 유지 사이에서 서로 다른 트레이드오프를 택합니다.

| 계층                 | 비용 | 정보 손실 | 캐시 영향                                  | 핵심 트레이드오프                                                                                      |
| -------------------- | ---- | --------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| **Snip**             | 무료 | 높음      | 없음                                       | 과거를 통째로 버리지만 현재 캐시는 보존                                                                |
| **Microcompact**     | 무료 | 중간      | 피닝으로 최소화                            | 개별 결과를 클리어하되 캐시 범위는 존중                                                                |
| **Context Collapse** | 낮음 | 중간      | 최소화 (축소 시점에 한 번 리셋, 이후 안정) | 원본은 보존하되, 축소된 뷰가 API에 전달되므로 적용 시점에 캐시 리셋 발생. 이후 새 접두어로 캐시 재누적 |
| **Auto-Compact**     | 높음 | 낮음      | 전체 리셋                                  | AI가 요약하므로 정보는 보존하지만 API 비용 발생                                                        |

비용 최소화와 정보 보존 최대화 사이에서 최적의 균형점을 찾는 문제입니다. 하나를 개선하면 다른 하나가 나빠지는 경제학의 **파레토 프론티어** 위에 4개 계층이 서로 다른 지점으로 배치돼 있습니다. 단일 전략만으로 모든 상황을 만족시킬 수 없으므로 상황에 맞는 전략을 저렴한 순으로 적용합니다.

---

## 5. 도구 시스템: 체계적으로 확장 가능한 스위스 아미 나이프

Claude Code가 실제로 수행할 수 있는 작업은 도구 시스템이 결정합니다. 파일 읽기, 코드 편집, 터미널 명령 실행 같은 기능은 모두 개별 도구(tool)로 구현돼 있으며 `tools.ts`에 전체 구조가 담겨 있습니다.

### 5.1 도구 인터페이스

모든 도구는 같은 인터페이스를 따릅니다. 중심 객체는 도구가 실행될 때 전달받는 실행 환경(`ToolUseContext`)이며, 각 도구는 필요한 정보와 상태를 이 객체 하나에서 가져다 씁니다.

```typescript
// ToolUseContext — 도구 실행에 필요한 모든 것이 여기 담깁니다
type ToolUseContext = {
  options: { tools: Tools; mainLoopModel: string; mcpClients: MCPServerConnection[]; maxBudgetUsd?: number; ... }
  abortController: AbortController
  readFileState: FileStateCache    // 중복 파일 읽기 방지
  getAppState(): AppState          // 애플리케이션 상태 접근
  setAppState(f: (prev: AppState) => AppState): void
  // ... 40+ 필드 (에이전트 ID, 권한 추적, 콘텐츠 교체 상태 등)
}
```

필드가 40개를 넘는 이유는 도구가 파일 읽기 같은 단일 동작만 처리하지 않기 때문입니다. 현재 사용 중인 모델(`mainLoopModel`), 비용 한도 초과 여부(`maxBudgetUsd`), 사용자 중단 신호(`abortController`), 중복 읽기 방지 캐시(`readFileState`) 등 실행 맥락 전체가 필요합니다.

권한 관련 컨텍스트 구조도 눈여겨볼 만합니다.

```typescript
type ToolPermissionContext = DeepImmutable<{
  mode: PermissionMode                        // 현재 권한 모드 (ask/auto/bypass)
  additionalWorkingDirectories: ...           // 접근 허용된 추가 디렉토리
  alwaysAllowRules: ToolPermissionRulesBySource  // "항상 허용" 규칙 목록
  alwaysDenyRules: ToolPermissionRulesBySource   // "항상 거부" 규칙 목록
  alwaysAskRules: ToolPermissionRulesBySource    // "항상 물어보기" 규칙 목록
  isBypassPermissionsModeAvailable: boolean      // 권한 우회 모드 사용 가능 여부
  isAutoModeAvailable?: boolean
  strippedDangerousRules?: ToolPermissionRulesBySource  // 위험 규칙 제거 기록
  shouldAvoidPermissionPrompts?: boolean  // 백그라운드 에이전트용 (UI 없음)
  awaitAutomatedChecksBeforeDialog?: boolean  // 코디네이터 워커용
  prePlanMode?: PermissionMode  // 플랜 모드 진입 전 모드 저장
}>
```

바깥을 감싸는 `DeepImmutable`이 중요합니다. TypeScript의 기본 `Readonly`는 객체의 최상위 속성만 읽기 전용으로 잠급니다. `rules` 자체를 다른 객체로 교체하는 것은 막지만 `rules.alwaysAllowRules` 배열에 항목을 추가하는 것은 막지 못합니다. `DeepImmutable`은 최상위뿐 아니라 중첩된 모든 속성과 배열, 배열 내부 객체까지 재귀적으로 읽기 전용으로 잠급니다. 권한 규칙이 시스템의 보안 경계인 만큼 코드 어디에서도 실수로 변조되지 않도록 타입 시스템 수준에서 차단합니다.

### 5.2 도구 등록의 3계층 구조

`getAllBaseTools()` 함수를 보면 Claude Code의 도구는 세 계층으로 나뉩니다.

**항상 활성화**: `BashTool`, `FileReadTool`, `FileEditTool`, `WebSearchTool`, `AgentTool` 등 20여 개의 기본 도구로 Claude Code의 주 기능을 구성합니다.

**조건부 활성화**: 환경이나 설정에 따라 켜지는 도구입니다. 예를 들어 `GlobTool`과 `GrepTool`은 Anthropic 내부 빌드에서 비활성화됩니다. 내부 빌드의 Bun 바이너리에 `bfs`(파일 검색)와 `ugrep`(텍스트 검색) 네이티브 도구가 직접 포함돼 있어 JavaScript 구현보다 빠르기 때문입니다. 외부 빌드에는 이 바이너리가 없어 JavaScript 도구가 활성화됩니다. `PowerShellTool`은 Windows에서만, `LSPTool`은 환경변수로 명시적으로 켤 때만 포함됩니다.

**피처 플래그 기반 (미출시)**: `feature()` 함수로 게이트된 도구입니다. `WebBrowserTool`, `WorkflowTool`, `SleepTool`, `PushNotificationTool` 등 15개 이상이 여기에 속하며 뒤의 미출시 기능 장에서 자세히 다룹니다.

`USER_TYPE === 'ant'` 조건으로 분기되는 Anthropic 내부 전용 도구도 있습니다.

```typescript
const REPLTool = process.env.USER_TYPE === 'ant'
  ? require('./tools/REPLTool/REPLTool.js').REPLTool
  : null
```

`REPLTool`, `ConfigTool`, `TungstenTool`, `SuggestBackgroundPRTool`은 외부 사용자 빌드에 포함되지 않습니다. Anthropic 엔지니어들이 내부적으로 쓰는 도구 세트가 따로 있다는 뜻입니다. `TungstenTool`은 코드만으로 정확한 용도가 드러나지 않지만 이름(고밀도 금속 텅스텐)으로 미루어 무거운 작업을 맡는 도구로 추정됩니다.

에이전틱 AI 도구에서 어떤 기능을 노출할지는 중요한 설계 결정입니다. 도구가 너무 많으면 시스템 프롬프트가 비대해져 토큰 비용이 늘고, 너무 적으면 작업 범위가 제한됩니다. Claude Code는 이를 빌드 타임 제거, 조건부 활성화, 피처 플래그의 3계층으로 나눕니다.

### 5.3 도구 풀 조립: 캐시 안정성까지 고려한 설계

`assembleToolPool()` 함수는 빌트인 도구와 MCP 도구를 합칠 때 앞의 프롬프트 캐싱 절에서 다룬 캐시 안정성까지 고려합니다.

```typescript
export function assembleToolPool(permissionContext, mcpTools): Tools {
  const builtInTools = getTools(permissionContext)
  const allowedMcpTools = filterToolsByDenyRules(mcpTools, permissionContext)

  // 프롬프트 캐시 안정성을 위해 각 파티션을 정렬하되, 빌트인 도구를 연속된
  // 접두사(prefix)로 유지합니다. 서버의 claude_code_system_cache_policy가
  // 마지막 빌트인 도구 뒤에 글로벌 캐시 브레이크포인트를 배치하기 때문에,
  // 단순 정렬로 MCP 도구가 빌트인 사이에 끼어들면 이후 모든 캐시 키가
  // 무효화됩니다.
  const byName = (a: Tool, b: Tool) => a.name.localeCompare(b.name)
  return uniqBy(
    [...builtInTools].sort(byName).concat(allowedMcpTools.sort(byName)),
    'name',
  )
}
```

빌트인 도구와 MCP 도구를 한꺼번에 정렬하지 않고 **각각 따로 정렬한 뒤 이어 붙입니다.**

프롬프트 캐싱은 프리픽스(앞부분) 일치를 기준으로 동작합니다. 도구 정의도 프롬프트의 일부여서 목록 순서가 바뀌면 캐시가 깨집니다. Anthropic 서버는 빌트인 도구 목록의 마지막 항목 뒤에 캐시 브레이크포인트(여기까지는 캐시해도 안전하다는 경계)를 둡니다. 전체를 한꺼번에 알파벳 정렬하면 사용자가 MCP 도구를 하나 추가했을 때 그 이름이 빌트인 도구 사이에 끼어들어 빌트인 순서가 바뀌고 브레이크포인트 앞의 캐시가 전부 무효화됩니다. 빌트인과 MCP를 따로 정렬해 이어 붙이면 MCP 도구를 추가하거나 제거해도 빌트인 구간이 유지돼 캐시가 보존됩니다.

실제 프로덕션에서 대규모 토큰 비용을 겪어 보지 않으면 나오기 어려운 최적화입니다.

### 5.4 동적 도구 검색 (Tool Search)

`tool-search-2025-10-16` 베타 기능입니다. 빌트인 도구 20여 개에 MCP 도구 수십 개가 더해지면 도구 정의만으로 시스템 프롬프트에서 수천 토큰을 쓰게 되고 매 턴 그 비용을 지불해야 합니다.

이를 줄이기 위해 **필요할 때만 도구를 로드**합니다. 모든 도구를 처음부터 Claude에 제공하지 않고 `ToolSearchTool`만 노출한 뒤, Claude가 파일 검색 등이 필요할 때 `ToolSearchTool`로 관련 도구를 찾으면 그때 해당 도구 정의를 로드합니다.

```typescript
// tools.ts:247-249
// 도구 검색이 활성화될 수 있으면 ToolSearchTool을 포함 (낙관적 검사)
// 실제 도구 지연(defer) 결정은 claude.ts에서 API 요청 시점에 수행
...(isToolSearchEnabledOptimistic() ? [ToolSearchTool] : []),
```

여기서 "낙관적 검사(optimistic check)"가 쓰입니다. 도구 등록 시점에는 필요할 가능성이 있다고 보고 `ToolSearchTool`을 포함해 두고, 실제로 어떤 도구를 지연 로드할지는 API 요청 시점에 정합니다. 등록 시점의 판단이 약간 빗나가더라도 최악의 경우 `ToolSearchTool`이 호출되지 않을 뿐 시스템 동작에는 지장이 없습니다. 웹 프론트엔드의 지연 로딩(lazy loading)을 LLM 도구 시스템에 옮긴 구조입니다.

---

## 6. 다층 보안: 양파를 까보면

<a href="/assets/images/security-layers.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: 보안 레이어">
  <img src="/assets/images/security-layers.png" alt="보안 레이어" />
</a>

AI 에이전트가 로컬 파일 시스템에 접근해 터미널 명령을 실행하는 구조는 보안 위험이 큽니다. 잘못된 프롬프트 하나로 `rm -rf /`가 실행되거나 프롬프트 인젝션으로 민감한 파일이 유출될 수 있습니다. Claude Code는 이를 8단계 다층 방어로 제어합니다.

### 6.1 레이어 1: 빌드 타임 게이트 — 코드가 존재하지 않는 보안

```typescript
// tools.ts:117-119
const WebBrowserTool = feature('WEB_BROWSER_TOOL')
  ? require('./tools/WebBrowserTool/WebBrowserTool.js').WebBrowserTool
  : null
```

`feature()` 함수는 **빌드 타임에 평가**됩니다. 일반적인 `if (config.enabled)` 분기는 런타임에 검사되므로 `false` 분기의 코드도 바이너리에 남고, 환경변수를 조작하면 활성화될 여지가 있습니다. 반면 `feature()`는 Bun 번들러가 빌드 시점에 `false` 분기의 `require()`를 완전히 제거합니다. 외부 빌드에는 내부 전용 도구 코드가 물리적으로 존재하지 않으므로 런타임에 환경변수를 바꿔도 켤 수 없습니다.

단일 코드베이스에서 내부용과 외부용 빌드를 나누면서 런타임 조작 위험을 원천 차단하는 설계입니다. 다만 이번에 유출된 것은 빌드 타임에 제거돼야 할 코드가 source map에 남아 있었기 때문입니다. 바이너리에서는 지웠지만 source map에는 남긴 아이러니한 상황입니다.

`USER_TYPE` 환경변수도 같은 패턴으로 쓰입니다.

```typescript
// tools.ts:16-19
const REPLTool =
  process.env.USER_TYPE === 'ant'
    ? require('./tools/REPLTool/REPLTool.js').REPLTool
    : null
```

### 6.2 레이어 2: 피처 플래그 — 서버 측 킬 스위치

빌드 이후에도 서버 측에서 기능을 제어할 수 있도록 GrowthBook 기반의 `tengu_` 접두사 플래그를 둡니다(`tengu`는 Anthropic 내부의 Claude Code 프로젝트 코드네임으로 추정됩니다).

| 플래그                                     | 역할                     |
| ------------------------------------------ | ------------------------ |
| `tengu_amber_quartz_disabled`              | 음성 모드 킬 스위치      |
| `tengu_bypass_permissions_disabled`        | 권한 우회 모드 킬 스위치 |
| `tengu_auto_mode_config.enabled`           | 자동 모드 서킷 브레이커  |
| `tengu_ccr_bridge`                         | 원격 제어 자격 확인      |
| `tengu_sessions_elevated_auth_enforcement` | 신뢰 디바이스 토큰 요구  |

보안 사고가 발생했을 때 클라이언트 업데이트를 기다리지 않고 서버에서 즉시 기능을 비활성화할 수 있다는 점은 인시던트 대응에 유리합니다.

Anthropic 내부에서는 환경변수로 플래그를 덮어쓸 수도 있습니다.

```typescript
// CLAUDE_INTERNAL_FC_OVERRIDES (Anthropic 내부 전용)
// '{"my_feature": true, "my_config": {"key": "val"}}' 형식으로 오버라이드
```

### 6.3 레이어 3: 설정 기반 규칙 — 8개 소스의 우선순위

각 도구에 대한 허용·거부·질의 규칙은 8개 소스에서 들어옵니다.

```typescript
type PermissionRule = {
  source: PermissionRuleSource  // 8개 소스 중 하나
  ruleBehavior: 'allow' | 'deny' | 'ask'
  ruleValue: {
    toolName: string     // "Bash", "FileEdit" 등
    ruleContent?: string // 패턴, 예: "python:*"
  }
}
```

여러 소스의 규칙이 충돌할 때를 대비해 우선순위를 정해 두었으며, 번호가 낮을수록 우선순위가 높아 이전 규칙을 덮어씁니다.

1. `userSettings`: `~/.claude/settings.json` (사용자 전역 설정, 최우선)
2. `projectSettings`: `.claude/settings.json` (프로젝트별 설정, 팀과 공유)
3. `localSettings`: `.claude/local.json` (로컬 전용, git 제외)
4. `flagSettings`: GrowthBook 피처 플래그 (서버 측 제어)
5. `policySettings`: 조직 수준 정책 (엔터프라이즈 관리자 설정)
6. `cliArg`: 명령줄 인수 (`--allowedTools` 등)
7. `command`: 런타임 규칙 업데이트 (대화 중 `/allow` 등)
8. `session`: 인메모리 세션 전용 규칙 (재시작 시 초기화, 최하위)

사용자 설정이 최우선이어서 조직 정책(`policySettings`)이나 서버 피처 플래그(`flagSettings`)보다 우선 적용됩니다. 다만 뒤에서 볼 위험 패턴 감지(5단계)와 킬 스위치(8단계)는 이 규칙 시스템을 우회해 강제 차단할 수 있습니다.

### 6.4 레이어 4: Transcript Classifier — AI가 AI를 감시합니다

`yoloClassifier.ts`는 52K 크기의 파일입니다.

이 계층은 매번 사용자 승인을 묻지 않고 Claude가 스스로 판단해 도구를 실행하는 자동 모드(`auto`)에서 동작합니다. 편리한 대신 파일 삭제나 위험한 명령 실행 가능성이 커지므로, 안전성을 별도로 검증하려고 **Claude API를 한 번 더 호출**합니다.

```
1. 도구 사용 요청 발생
2. 화이트리스트 체크
   └ FileRead, Grep, Glob, Tasks 등 읽기 전용 → 분류기 건너뛰고 자동 허용
     (파일을 읽기만 하는 건 위험하지 않으므로 API 호출 낭비를 피함)
3. Classifier API 호출 → "허용" 또는 "거부"
4. 거부 추적:
   └ 연속 3회 거부 → 프롬프팅 모드로 폴백
   └ 총 20회 거부 → 프롬프팅 모드로 폴백
```

거부 추적의 폴백 설계가 핵심입니다. 분류기가 지나치게 보수적으로 동작하면 안전한 작업까지 계속 막혀 작업이 멈춥니다. 연속 3회 또는 누적 20회 거부하면 사용자에게 직접 묻는 프롬프팅 모드로 자동 전환합니다.

> **팁**: `CLAUDE_CODE_DUMP_AUTO_MODE=1` 환경변수를 설정하면 분류기의 요청·응답이 `/tmp/claude-code/auto-mode/`에 JSON으로 덤프됩니다. 자동 모드가 특정 작업을 왜 거부했는지 디버깅할 때 유용합니다.

네트워크 오류나 타임아웃으로 분류기 API 호출 자체가 실패하면 자동 거부 대신 **프롬프팅으로 폴백**합니다. 장애 시 전부 차단하는 fail-closed가 아니라 통과시키는 fail-open 전략이지만, 여기서의 통과는 무조건 실행이 아니라 사용자에게 판단을 넘기는 처리이므로 실무적으로 합리적입니다.

### 6.5 레이어 5: 위험 패턴 감지

앞선 설정 규칙과 분류기를 통과하더라도 특정 패턴은 하드코딩으로 차단합니다.

```typescript
DANGEROUS_BASH_PATTERNS = [
  // 인터프리터: 임의 코드를 실행할 수 있는 프로그래밍 언어 런타임
  'python', 'node', 'ruby', 'perl', 'bash', 'sh', 'zsh', 'ksh',
  // 코드 실행: 문자열을 코드로 해석하는 명령
  'exec', 'eval', 'source',
  // 네트워크: 외부로 데이터를 유출하거나 악성 코드를 다운로드할 수 있는 도구
  'curl', 'wget', 'nc', 'ncat', 'socat',
  // 바이너리/암호화: 데이터 변환이나 암호화로 악성 행위를 은닉할 수 있는 도구
  'dd', 'xxd', 'openssl',
  // 원격 접근: 다른 시스템으로 침투할 수 있는 도구
  'ssh', 'scp', 'sftp',
  // 권한 상승: 관리자 권한을 획득하거나 격리를 탈출할 수 있는 명령
  'sudo', 'su', 'chroot', 'unshare', 'docker', 'podman',
  // 파일시스템 권한: 파일 보호를 우회할 수 있는 명령
  'chmod', 'chown', 'chgrp', 'umask', 'mount', 'umount'
]
```

자동 모드에서 `python:*` 같은 인터프리터 와일드카드 허용 규칙을 등록하려 하면 차단됩니다.

```typescript
isDangerousBashPermission(rule) {
  // 도구 수준 allow without content (모든 bash 허용) → 위험
  // "python:*", "python*", "python -*" → 위험
  // 인터프리터 프리픽스 + 와일드카드 → 위험
}
```

`BashTool`이 `python`을 실행할 수 있으면 `python -c "import os; os.system('rm -rf /')"`처럼 파이썬 코드로 Bash 수준의 모든 검사를 우회해 임의 시스템 명령을 실행할 수 있습니다. 인터프리터 와일드카드 허용을 원천 차단하는 이유입니다.

### 6.6 레이어 6: 파일시스템 권한 검증 (62K)

가장 큰 권한 파일(62K)은 파일 경로 검증만 전담합니다. Claude가 특정 파일을 수정하려 할 때 실제로 접근 가능한 경로인지 확인합니다.

- **절대 경로 정규화**: `./src/../config.json` 같은 상대 경로를 `/home/user/project/config.json`으로 풀어 실제 위치를 확인합니다.
- **심볼릭 링크 탈출 방지**: 프로젝트 폴더 안에 `link → /etc/passwd` 같은 symlink가 있으면 실제 대상 경로까지 추적해 프로젝트 밖 시스템 파일 접근을 막습니다.
- **Glob 패턴 안전 확장**: `/**/*` 같은 패턴이 프로젝트 밖 경로까지 확장되지 않도록 범위를 제한합니다.
- **CWD 전용 모드 vs 전체 접근 모드**: `acceptEdits` 모드에서는 현재 작업 디렉토리만 수정할 수 있습니다.
- **스크래치패드 지원**: 뒤에서 다룰 Coordinator 워커가 공유 디렉토리에 접근할 수 있도록 허용합니다(`tengu_scratch`).
- **Windows/POSIX 경로 처리**: `C:\Users\...`와 `/home/...`를 모두 처리하는 크로스 플랫폼 로직을 둡니다.

### 6.7 레이어 7: Trust Dialog

새 프로젝트에서 Claude Code를 처음 실행할 때 `.claude/` 디렉토리에 프로젝트 설정이 있으면 보안 대화상자를 띄워 허용 항목을 보여 주고 명시적 동의를 받습니다.

- 프로젝트 스코프의 MCP 서버 설정 (외부 도구 연결)
- 커스텀 Hook 설정 (사용자 정의 셸 명령 실행)
- Bash 권한 설정 (자동 허용 명령 목록)
- API 키 헬퍼 (인증 정보 접근)
- AWS/GCP 명령 접근 (클라우드 리소스 제어)
- OTEL 헤더 (텔레메트리 데이터 전송)

악의적인 저장소의 `.claude/settings.json`에 `"allowedTools": ["Bash:rm -rf /"]` 같은 설정이 심어져 있더라도, 저장소를 클론한 직후 위험한 명령이 자동 허용되는 공격을 사전에 차단합니다.

### 6.8 레이어 8: Bypass Permissions Kill Switch

Bypass 모드는 모든 권한 검사를 건너뛰는 편의 모드여서 악용 시 모든 보안 장치가 무력화됩니다. GrowthBook 서버에서 `tengu_bypass_permissions_disabled` 플래그를 켜면 이 킬 스위치가 발동합니다.

```typescript
// bypassPermissionsKillswitch.ts
// 사용자가 bypass 모드에 진입하는 것 자체를 차단
// 이미 bypass 모드인 사용자는 이전 모드로 강제 복귀
// 진단 메시지 표시
```

보안 사고가 터졌을 때 Anthropic이 서버에서 이 플래그만 켜면 전 세계 Claude Code 클라이언트의 bypass 모드가 클라이언트 업데이트 없이 즉시 비활성화됩니다.

### 인사이트: 보안 모델의 설계 철학

8단계 방어 체계는 다섯 가지 원칙으로 일관되게 묶입니다.

1. **Deny by default**: 명시적 allow 규칙이 없으면 차단합니다. 새 도구가 추가돼도 기본 상태는 거부입니다.
2. **Fail to prompting, not to deny**: 시스템이 판단하지 못하면 자동 거부 대신 사용자에게 물어 사용성과 안전망을 함께 지킵니다.
3. **Defense in depth**: 1단계(빌드 타임)가 뚫려도 4단계(분류기)가, 분류기가 뚫려도 5단계(패턴 감지)가 막아 단일 실패점을 없앱니다.
4. **Server-side kill switch**: 사고 발생 시 클라이언트 배포 없이 서버에서 기능을 즉시 끌 수 있습니다.
5. **Build-time elimination**: 바이너리에 코드가 존재하지 않으면 그 코드의 취약점도 존재하지 않습니다.

---

## 7. 미출시 기능: 로드맵이 유출됐습니다

피처 플래그 뒤에 숨어 있던 미출시 기능들도 함께 노출됐습니다.

### 7.1 Voice Mode — 음성으로 코딩하기

```typescript
// voice/voiceModeEnabled.ts
export function isVoiceModeEnabled(): boolean {
  return hasVoiceAuth() && isVoiceGrowthBookEnabled()
}

export function hasVoiceAuth(): boolean {
  // OAuth 전용 (Claude.ai 계정 필요)
  // API 키/Bedrock/Vertex로는 사용 불가
  // voice_stream 엔드포인트 사용
}

export function isVoiceGrowthBookEnabled(): boolean {
  return feature('VOICE_MODE')
    ? !getFeatureValue_CACHED_MAY_BE_STALE('tengu_amber_quartz_disabled', false)
    : false
}
```

코드에서 네 가지 사실이 확인됩니다.

- 일반 Messages API와 분리된 **전용 `voice_stream` API 엔드포인트**가 있습니다.
- **OAuth 인증 전용**이어서 API 키나 Bedrock·Vertex 같은 서드파티 클라우드 사용자는 쓸 수 없습니다.
- **GrowthBook 킬 스위치**(`tengu_amber_quartz_disabled`)로 서버에서 즉시 비활성화할 수 있습니다.
- `_CACHED_MAY_BE_STALE` 캐싱 전략을 써서 매번 서버에 묻지 않고 캐시된 플래그 값을 읽습니다.

### 7.2 Web Browser Tool — 진짜 브라우저 자동화

```typescript
const WebBrowserTool = feature('WEB_BROWSER_TOOL')
  ? require('./tools/WebBrowserTool/WebBrowserTool.js').WebBrowserTool
  : null
```

현재 `WebFetchTool`은 정적 HTML만 가져오므로 JavaScript로 렌더링되는 SPA(Single Page Application) 페이지를 읽지 못합니다. `WebBrowserTool`은 Bun의 `WebView` API를 활용한 실제 브라우저 자동화 도구로 추정됩니다. JavaScript 렌더링 페이지와 직접 상호작용할 수 있으며, Anthropic의 Computer Use(데스크톱 화면을 보고 마우스·키보드를 조작하는 기능)를 터미널 안의 웹 브라우저에 특화한 형태입니다.

### 7.3 Coordinator Mode — 멀티 에이전트 오케스트레이션 (19K)

가장 규모가 큰 미출시 기능입니다.

```typescript
// coordinator/coordinatorMode.ts
export function isCoordinatorMode(): boolean {
  if (feature('COORDINATOR_MODE')) {
    return isEnvTruthy(process.env.CLAUDE_CODE_COORDINATOR_MODE)
  }
  return false
}
```

**Coordinator**는 코드를 직접 작성하지 않고 여러 워커 에이전트를 생성해 작업을 분배하는 메타 오케스트레이터입니다.

- 워커는 `AgentTool`로 생성합니다.
- 결과는 `<task-notification>` XML 블록으로 도착합니다.
- `SendMessage`로 워커에 후속 지시를 보냅니다.
- `TaskStop`으로 워커를 종료합니다.

허용 도구도 네 개로 엄격히 제한됩니다.

```typescript
COORDINATOR_MODE_ALLOWED_TOOLS = new Set([
  'AgentTool',           // 워커 생성
  'TaskStop',            // 워커 종료
  'SendMessage',         // 워커와 통신
  'SyntheticOutput',     // 워커 결과를 조합해서 사용자에게 보여줄 최종 출력 생성
])
```

Coordinator는 Bash를 실행하거나 파일을 읽지 못하고 오직 워커 관리만 맡습니다. 오케스트레이터가 직접 도구를 실행하면 단일 장애점이 되기 때문에 최소 권한 원칙(principle of least privilege)을 엄격히 적용했습니다.

**공유 스크래치패드** (`tengu_scratch` GrowthBook 게이트)는 워커 간 정보 공유용 디렉토리입니다. 워커가 CWD 밖의 스크래치패드에 접근해야 하므로 일반 파일시스템 권한 검사를 예외적으로 우회합니다.

마이크로서비스에서 API 게이트웨이가 비즈니스 로직을 직접 처리하지 않고 하위 서비스에 요청을 분배하듯, Coordinator는 워커에 작업을 나누고 각 워커는 격리된 컨텍스트에서 작업한 뒤 결과만 Coordinator에 돌려줍니다.

### 7.4 Kairos — 선제적 어시스턴트

그리스어로 "적절한 때"를 뜻하는 Kairos는 **Claude가 먼저 행동하는 선제적 모드**입니다.

| 피처 플래그                              | 도구                   | 기능                              |
| ---------------------------------------- | ---------------------- | --------------------------------- |
| `KAIROS`                                 | `SendUserFileTool`     | 사용자에게 파일을 선제적으로 전송 |
| `KAIROS` \|\| `KAIROS_PUSH_NOTIFICATION` | `PushNotificationTool` | 모바일/데스크톱 푸시 알림         |
| `KAIROS_GITHUB_WEBHOOKS`                 | `SubscribePRTool`      | GitHub PR 웹훅 구독               |
| `PROACTIVE` \|\| `KAIROS`                | `SleepTool`            | 백그라운드 대기 (타이머)          |
| `KAIROS_CHANNELS`                        | (미상)                 | 멀티 채널 통합                    |
| `KAIROS_BRIEF`                           | (미상)                 | 체크포인트/상태 업데이트          |

예상 시나리오는 이렇습니다. GitHub PR에 새 리뷰 코멘트가 달리면 `SubscribePRTool`이 이벤트를 감지해 CI 결과를 확인하고, `PushNotificationTool`로 "PR #123에 리뷰가 달렸고 CI가 실패했습니다. 이 부분을 수정하면 될 것 같습니다"라는 알림을 보냅니다. `SleepTool`로 주기적으로 깨어나 상태를 점검하기도 합니다.

사용자가 세션을 직접 열지 않아도 동작하는 구조로, 단순 코딩 어시스턴트에서 자율 소프트웨어 엔지니어링 에이전트로 넘어가는 설계 방향을 보여 줍니다.

### 7.5 Agent Triggers & Monitoring

```typescript
const cronTools = feature('AGENT_TRIGGERS')
  ? [CronCreateTool, CronDeleteTool, CronListTool]
  : []

const RemoteTriggerTool = feature('AGENT_TRIGGERS_REMOTE')
  ? require('./tools/RemoteTriggerTool/RemoteTriggerTool.js').RemoteTriggerTool
  : null

const MonitorTool = feature('MONITOR_TOOL')
  ? require('./tools/MonitorTool/MonitorTool.js').MonitorTool
  : null
```

"팀메이트(teammate)"는 Anthropic이 장기 실행 에이전트 인스턴스를 가리키는 내부 용어로 추정됩니다. 팀메이트가 만든 크론 작업에는 해당 에이전트의 `agentId` 태그가 붙어 그 에이전트의 메시지 큐로 라우팅됩니다. 장기 실행 에이전트가 자체 스케줄을 관리하며 "매일 오전 9시에 CI 상태를 점검하라" 같은 반복 작업을 자율적으로 처리할 수 있습니다.

### 7.6 UDS Inbox — 멀티 디바이스 메시징

```typescript
const ListPeersTool = feature('UDS_INBOX')
  ? require('./tools/ListPeersTool/ListPeersTool.js').ListPeersTool
  : null
```

"UDS"는 Unified Device Stack(통합 디바이스 스택)으로 추정됩니다. 에이전트가 같은 사용자 계정에 연결된 다른 디바이스나 Claude Code 인스턴스("피어")를 조회하고, `bridge://`(Bridge 시스템 경유)나 `other://`(직접 통신) 스키마로 메시지를 보냅니다.

노트북의 Claude Code가 데스크톱의 Claude Code에 테스트 실행을 맡기는 시나리오를 염두에 두고 통신 계층을 미리 깔아 둔 모습입니다.

### 7.7 Workflow Scripts

```typescript
const WorkflowTool = feature('WORKFLOW_SCRIPTS')
  ? (() => {
      require('./tools/WorkflowTool/bundled/index.js').initBundledWorkflows()
      return require('./tools/WorkflowTool/WorkflowTool.js').WorkflowTool
    })()
  : null
```

미리 내장된 자동화 스크립트(번들 워크플로우)와 초기화 시스템을 갖추고 있습니다. 서브 에이전트 안에서는 `ALL_AGENT_DISALLOWED_TOOLS`로 재귀 실행을 차단해 워크플로우가 또 다른 워크플로우를 끝없이 부르는 무한 재귀를 막습니다.

### 7.8 Bridge — 원격 제어 시스템 (33+ 파일)

Bridge 시스템은 33개 이상의 파일로 구성된 대형 서브시스템으로, Claude.ai 웹에서 로컬 머신의 Claude Code를 제어하는 "Remote Control" 기능의 백엔드입니다.

#### 연결 흐름

```
1. 사용자 → OAuth로 claude.ai 로그인
2. CCR(Claude Cloud Runtime) API → 구독 + GrowthBook 게이트 확인 (tengu_ccr_bridge)
3. 로컬 Claude Code → environment_id + environment_secret 획득
4. 인증된 터널 설정 (WebSocket)
5. 브라우저 → Bridge API → 로컬 도구 실행 → 결과 반환
```

#### 보안 티어

| 티어     | 인증 요구사항                          | 용도                      |
| -------- | -------------------------------------- | ------------------------- |
| Standard | OAuth 토큰                             | 일반 원격 세션            |
| Elevated | OAuth + **Trusted Device Token** (JWT) | 민감한 작업이 포함된 세션 |

Elevated 티어에서는 `X-Trusted-Device-Token` 헤더로 디바이스 신뢰성을 추가로 검증합니다.

```typescript
// bridge/trustedDevice.ts
// 물리적 디바이스에 바인딩된 JWT
// "이 요청이 실제로 등록된 장치에서 온 것"을 보장
```

#### 세션 격리

각 원격 세션은 **Git worktree**로 격리됩니다. 브라우저 탭 두 개로 같은 프로젝트에 동시 접속해도 독립된 작업 디렉토리에서 실행되므로 세션 간 merge conflict를 원천 차단합니다.

세션 라이프사이클은 `sessionRunner.ts`가 관리하고 JWT 서명된 `WorkSecret`으로 세션 핸드오프 보안을 유지합니다.

### 인사이트: 원격 제어의 설계 교훈

Bridge 시스템에서 가장 실용적인 선택은 **세션 격리 전략**입니다. 컨테이너나 VM 대신 기존 Git 인프라의 worktree를 격리 단위로 삼아 오버헤드를 낮추면서도 세션마다 독립된 작업 디렉토리를 확보했습니다.

2티어 인증 구조(Standard/Elevated)도 참고할 만합니다. 모든 원격 작업에 최고 수준 인증을 요구하면 사용성이 떨어지고, 최저 수준만 적용하면 보안이 약해집니다. 작업 민감도에 따라 인증 강도를 나눠 보안과 편의성 사이의 균형을 맞췄습니다.

### 인사이트: 미출시 기능이 말해주는 방향

미출시 기능을 모아 보면 Anthropic의 제품 방향이 네 가지로 정리됩니다.

1. **CLI → 플랫폼**: 단일 터미널 도구에서 멀티 디바이스·멀티 에이전트 플랫폼으로 확장
2. **반응적 → 선제적**: 사용자 명령 대기에서 자율 모니터링과 알림 중심으로 전환
3. **텍스트 → 멀티모달**: 텍스트 입력을 넘어 음성과 브라우저 자동화까지 지원
4. **단일 → 오케스트레이션**: 단일 에이전트에서 Coordinator가 관리하는 에이전트 스웜으로 진화

---

## 8. 마무리: 유출이 말해주는 것

npm source map 누락이라는 단순한 사고로 공개된 Claude Code의 내부는 단순 API 래퍼가 아니라 4,600개 파일 규모의 풀스택 에이전트 플랫폼이었습니다. "LLM API를 호출하고 도구를 실행하면 끝"이라는 인식은 데모 수준에 불과합니다. 실제 프로덕션에서는 4단계 압축 계층, 캐시 편집 블록 피닝, 비용 인식 에러 복구, 8단계 보안 장치, 스트리밍 병렬 도구 실행 같은 장치가 함께 필요합니다. OpenAI Codex, Cursor, Devin 같은 경쟁 제품 역시 내부적으로는 비슷한 복잡도를 안고 있을 가능성이 높습니다.

이 아키텍처 전체를 관통하는 원칙은 **비용 인식(cost-awareness)**입니다. 에러 복구는 무료 옵션부터, 압축은 API 호출 없는 단계부터, 도구 검색은 필요할 때만 실행합니다. API 호출 한 번이 곧 비용으로 직결되는 구조에서는 가장 저렴한 경로를 먼저 쓰는 설계가 필수입니다.

미출시 기능들(음성 모드, 웹 브라우저 자동화, 멀티 에이전트 Coordinator, 선제적 Kairos 모드)은 코딩 어시스턴트에서 자율 소프트웨어 엔지니어링 플랫폼으로 넘어가는 전환이 이미 코드 수준에서 진행되고 있음을 보여 줍니다.

한편 "오픈소스"라는 표현에 대한 의문은 여전히 풀리지 않습니다. 공식 저장소에는 플러그인 인터페이스(279개 파일)만 공개돼 있고 핵심 엔진(4,600+ 파일)은 상용 라이선스 뒤에 있습니다. 이는 Anthropic만의 문제가 아니라, 확장 인터페이스만 열어 두고 코어는 비공개로 유지하는 최근 AI 제품 전반의 경향이기도 합니다.

빌드 타임 데드코드 제거라는 정교한 보안 장치를 만들어 놓고 정작 같은 빌드 파이프라인에서 source map 제거를 빠뜨렸다는 점은 아이러니합니다. 8단계 보안 장치로 사용자의 파일 시스템을 보호하면서 정작 자기 소스코드는 npm에 함께 배포해 버렸습니다.

가장 정교한 시스템도 가장 단순한 설정 실수 앞에서 무너집니다. Anthropic 엔지니어들이 만든 에이전틱 아키텍처 자체는 배울 점이 많지만, 다음 배포에서는 `.npmignore`에 `*.map`을 빠뜨리지 않는 기본부터 챙겨야 할 것입니다.

---

*이 글은 유출된 소스코드의 기술적 분석이며, 소스코드의 재배포나 사용을 권장하지 않습니다. 모든 코드의 저작권은 Anthropic PBC에 있습니다.*
