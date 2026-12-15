---
layout: post
title: "Claude Code Architecture Analysis"
subtitle: "Claude Code Exposed: Anatomy of an Agentic AI Through an npm Source Map Leak"
description: >-
  An npm source map leak exposed all 4,600+ files of Claude Code's core engine.
  Its 8-layer security and 4-tier message compaction, read as architecture.
date: 2026-03-31 11:59:59
categories: ["Insights", "Agentic-AI"]
tags: ["Claude-Code", "Agentic-Architecture", "Context-Compaction", "Multi-Agent-Orchestration", "Security-Architecture", "Agentic-AI"]
cover: /assets/images/insights.jpg
use_math: false
lang: en
translation_id: claude-code-source-map-leak-analysis
# Published under the slug of its first title; renamed to <ko-slug>-en.
redirect_from:
  - /insights/agentic-ai/2026/03/31/claude-code-architecture-analysis.html
---

> Between what Anthropic calls "open source" and what is actually open, there was a gap of 4,600 files.

## TL;DR
- An npm source map mistake exposed the entire proprietary core engine of Claude Code (4,600+ files).
- The official "open source" repository held only a plugin shell (279 files); the core engine was proprietary commercial code.
- Inside is a sophisticated production architecture: 8-layer security, 4-tier message compaction, cost-aware error recovery and more.
- Unreleased feature flags also reveal the product roadmap: voice mode, a multi-agent Coordinator and a proactive Kairos mode.
- It is a rare chance to examine, at the code level, the internal design of a production agentic AI system.

---

## 1. What Happened

On March 31, 2026, security researcher Chaofan Shou posted a few screenshots on X. The entire internal source code of Anthropic's Claude Code was sitting inside the npm package. Source map (`.map`) files are debugging files that let you trace minified and obfuscated build output back to the original source code. They are normally excluded from production releases, but these were left in the published package.

The leak became a major topic on [Reddit r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1s8ijfb/claude_code_source_code_has_been_leaked_via_a_map/), and within hours the community began analyzing the entire codebase.

It was not a sophisticated hack or a social engineering attack. It was a simple configuration mistake: the build pipeline skipped the step that excludes `.map` files from the production package. But those `.map` files held all of Claude Code's core logic, including internal prompt structures, agent orchestration logic and tool invocation patterns. The leak showed at once how carefully Anthropic had designed Claude Code and how lax its release checks had been.

One point needs settling first. Anthropic has presented Claude Code as "open source" and publishes an [official GitHub repository](https://github.com/anthropics/claude-code) that anyone can browse. But that repository holds only the plugin system, Hook examples, configuration file templates and 11 example plugins.

It is like showing a restaurant's menu and table settings and calling the kitchen open. The actual recipes and cooking logic were all hidden in the back. What the npm source map exposed this time is the whole of it: over 4,600 source files across 55+ directories, written in TypeScript and React. The license is not Apache 2.0 but the Anthropic Commercial Terms of Service, which is far from ordinary open source.

This post leaves aside the legal and ethical debate and analyzes the technical architecture the leaked code reveals. The leak itself was a painful mistake, but the engineering inside the code is worth a close look.

---

## 2. Overall Architecture: Much Bigger Than You Think

<a href="/assets/images/architecture-overview.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: Overall System Architecture">
  <img src="/assets/images/architecture-overview.png" alt="Overall System Architecture" />
</a>

When you first encounter Claude Code, it is easy to take it for a simple API wrapper: you give Claude instructions in the terminal and get code changes back. Open the leaked code, though, and the system turns out to be much bigger than that.

### Tech Stack

| Layer | Technology | Why This Choice |
|-------|-----------|-----------------|
| Runtime | **Bun** | Faster startup than Node.js with native TypeScript support. The `feature()` bundling API enables build-time dead code elimination (see the build-time gate section below) |
| Language | **TypeScript** (strict mode) | Type safety is a must in a 4,600+ file codebase |
| UI | **React 18 + [Ink](https://github.com/vadimdemedes/ink)** | Renders React components in the terminal. It builds complex UI such as permission dialogs, progress bars and multi-panel layouts |
| API Client | `@anthropic-ai/sdk` | Official Anthropic SDK |
| MCP Client | `@modelcontextprotocol/sdk` | An open protocol for LLMs to communicate with external tools and data sources in a standardized way ([Model Context Protocol](https://modelcontextprotocol.io/)) |
| Feature Flags | **GrowthBook** | Server-side feature control and A/B testing, from security kill switches to unreleased feature gates (see the feature flag and unreleased features sections below) |
| Bundler | **Bun bundler** | Based on the return value of the `feature()` function, unused code branches are completely eliminated from the build, separating internal and external builds |

Using React for a terminal app might seem like overkill. But complex interactions such as permission dialogs (`PermissionDialog.tsx`), Worker badges (`WorkerBadge`), multi-panel layouts and real-time streaming UI make the choice understandable. It goes beyond plain text output and builds a rich UI inside the terminal.

### Official Open Source vs. Leaked Code: The Gap in Numbers

| Aspect | Official Repo (`anthropics/claude-code`) | Leaked Code |
|---|---|---|
| File Count | ~279 (scripts/configs) | **4,600+** (full-stack engine) |
| Core Engine | **Not included** | Included |
| Tool Implementations | **Not included** | Fully included (Bash, Read, Write, Edit...) |
| Agentic Loop | **Not included** | Included (`query.ts`, 1,729 lines) |
| Permission System | **Not included** | Included (`permissions.ts`, 52K) |
| API Communication | **Not included** | Included (streaming, caching, fallback) |
| Bridge/Remote | **Not included** | Included (33+ files) |
| MCP Client | **Not included** | Included (`client.ts`, 119K) |
| License | Anthropic Commercial ToS | Proprietary commercial code |

The gap between 279 and over 4,600 files raises the question of whether "open source" is the right term for this project.

---

## 3. The Agentic Loop: Opening the Heart

<a href="/assets/images/agentic-loop.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: Agentic Loop State Machine">
  <img src="/assets/images/agentic-loop.png" alt="Agentic Loop State Machine" />
</a>

The core of Claude Code is `query.ts`, which holds a 1,729-line `while(true)` loop. This file controls the whole cycle of taking user input, running tools and passing the results back to Claude (the "agentic loop").

### 3.1 Async Generator: An Elegant Design Choice

The first thing that catches the eye is the function signature.

```typescript
export async function* query(
  params: QueryParams,
): AsyncGenerator<
  | StreamEvent
  | RequestStartEvent
  | Message
  | TombstoneMessage
  | ToolUseSummaryMessage,
  Terminal  // Return value: termination reason
>
```

`async function*` is an async generator. Unlike a normal function, which `return`s a value once, a generator emits values many times with `yield`. Adding `async` lets it `await` asynchronous work such as API calls or file reads while emitting intermediate results one by one.

There are two traditional ways to emit a continuous stream of events. An **EventEmitter**, as in Node.js streams, registers a callback per event name with `emitter.on('data', callback)`; the **callback-based** style passes a separate function for each of event, completion and error, as in `query(params, onEvent, onDone, onError)`. Both scatter event flow, termination handling and error handling across separate channels, so as the code grows, bugs such as a missed termination event or a forgotten error handler become likely.

An async generator unifies these three flows in a single function. The caller consumes events one by one in a `for await...of` loop and, when the loop ends, receives the termination reason (`Terminal`) as the `return` value. If an error occurs, the exception thrown inside the generator propagates straight to the caller's `try-catch`, so no separate error channel or callback registration is needed.

Tying streaming events, normal termination and error propagation into a single function signature makes this a good fit for an agentic loop, which has to manage a complex state machine.

### 3.2 Immutable Parameters + Mutable State: The Continue Site Pattern

The loop keeps two kinds of data clearly separate.

The **immutable parameters**, which do not change throughout the loop, are these.

```typescript
type QueryParams = {
  messages: Message[]
  systemPrompt: SystemPrompt
  canUseTool: CanUseToolFn       // Permission check callback
  toolUseContext: ToolUseContext   // Tool execution context
  taskBudget?: { total: number }  // API task_budget (beta)
  maxTurns?: number               // Maximum turn limit
  fallbackModel?: string          // Fallback model
  querySource: QuerySource        // Query source (REPL, agent, etc.)
  // ...
}
```

The **mutable state**, updated on every iteration, is kept separately.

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
  transition: Continue | undefined  // Continuation reason from previous iteration
}
```

The pattern to note is the **"Continue Site"**: a point (site) in the loop where state is updated and execution moves to the next iteration. The source code comments state the intent directly.

```typescript
// Continue sites write `state = { ... }` instead of 9 separate assignments.
```

Instead of modifying 9 individual fields one by one, the entire state object is reassigned at once.

```typescript
state = {
  ...state,
  messages: newMessages,
  turnCount: nextTurnCount,
  transition: { reason: 'next_turn' }
}
```

There are two advantages. First, state transitions are **atomic**. If you change 9 fields one line at a time and an exception occurs on the 3rd line, only the first 2 have changed and a half-updated state is left behind; reassigning the whole object means such an intermediate state never arises. Second, the `transition` field records why execution moved to the next turn (`'next_turn'`, error recovery, a fallback model switch and so on), so tests can verify the recovery path without inspecting message bodies.

React's `setState` philosophy of replacing state with a new object instead of modifying it directly carries over into the design of the backend loop.

In an agentic loop, state management bugs turn directly into unnecessary API calls and token costs. Competitors such as Cursor or Windsurf likely have similar loops, but their code is closed, so whether they apply this level of state management rigor is unknown.

### 3.3 The 6-Stage Per-Turn Pipeline: A Detailed Walkthrough

Each turn goes through the following 6 stages. We will examine them alongside the actual line numbers in the source code.

#### Stage 1: Pre-Request Compaction (lines 365-548)

Conversation history is cleaned up before the API call. Five compaction mechanisms are applied in order, cheapest first. How each one works is covered in the message compaction chapter below; here is only their order and role.

1. **Tool Result Budget**: Trims tool results that can run to thousands of lines, such as file reads or search results, to fit the budget.
2. **Snip Compact**: Drops old messages wholesale. The cheapest, but it loses the most information.
3. **Microcompact**: Selectively clears individual tool results, with prompt-cache awareness.
4. **Context Collapse**: Creates a collapsed view by message block without touching the originals.
5. **Auto-Compact**: When the previous four are not enough, summarizes the entire conversation with an LLM. The most expensive, but it preserves the most key information.

The code flow looks like this.

```typescript
// 1. Apply Tool Result Budget (lines 369-394)
messagesForQuery = await applyToolResultBudget(
  messagesForQuery,
  toolUseContext.contentReplacementState,
  // Only save replacement records for agent/REPL sources (for resume)
  persistReplacements ? records => void recordContentReplacement(...) : undefined,
)

// 2. Snip Compact — the cheapest option (lines 401-410)
if (feature('HISTORY_SNIP')) {
  const snipResult = snipModule!.snipCompactIfNeeded(messagesForQuery)
  messagesForQuery = snipResult.messages
  snipTokensFreed = snipResult.tokensFreed
}

// 3. Microcompact — cache-aware tool result clearing (lines 413-426)
const microcompactResult = await deps.microcompact(messagesForQuery, toolUseContext, querySource)
messagesForQuery = microcompactResult.messages

// 4. Context Collapse — staged reduction (lines 440-447)
if (feature('CONTEXT_COLLAPSE') && contextCollapse) {
  const collapseResult = await contextCollapse.applyCollapsesIfNeeded(...)
  messagesForQuery = collapseResult.messages
}

// 5. Auto-Compact — full summarization when threshold exceeded (lines 453-543)
const { compactionResult, consecutiveFailures } = await deps.autocompact(...)
```

The source code comments state plainly why Context Collapse is placed before Auto-Compact.

```typescript
// Runs BEFORE autocompact so that if collapse gets us under the
// autocompact threshold, autocompact is a no-op and we keep granular
// context instead of a single summary.
```

If Collapse alone reduces the token count enough, Auto-Compact, which needs an expensive API call, does not run, so fine-grained context is kept as much as possible while saving cost.

However, when compaction deletes older messages, the server cannot know how many tokens the deleted messages consumed. So the client computes the cumulative token usage and the remaining budget itself and sends them to the server. This synchronization problem arises because the server and the client are looking at history from different points in time.

#### Stage 2: API Call & Streaming (lines 659-863)

```typescript
for await (const message of deps.callModel(
  fullSystemPrompt,
  prependUserContext(messagesForQuery, userContext),
  toolUseContext,
  { taskBudget, taskBudgetRemaining, maxOutputTokensOverride, skipCacheWrite },
)) {
  // Process streaming events
}
```

The key in this stage is the **StreamingToolExecutor**. A typical implementation runs in the order "Claude finishes responding → tools execute → results return," but Claude Code starts running tools in parallel while the model is still streaming its response. By the time the model outputs "Let me read that file," the file read has already started, which cuts the wait the user perceives.

Of course, not every tool can run concurrently. Two read tools are safe to run in parallel, but a file write and a file read running at the same time can corrupt the results. The code controls this with a simple flag condition.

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

Every tool carries an `isConcurrencySafe` flag. Read-only tools such as `FileReadTool`, `GlobTool` and `GrepTool` are `true` and can run in parallel; tools that change the filesystem or environment, such as `FileWriteTool` or `BashTool`, are `false` and only run alone. The condition above means "allow execution only when no tool is currently running, or when the running tools and the new tool are all concurrency-safe."

When one tool errors, sibling tools running alongside it are canceled with `sibling_error`.

```typescript
type AbortReason =
  | 'sibling_error'       // Sibling tool error → cancel me too
  | 'user_interrupted'     // User pressed Ctrl+C / ESC
  | 'streaming_fallback'   // Discarded due to model fallback
```

Model fallback is also handled here. When the API call fails or the primary model cannot respond, it automatically switches to a pre-designated fallback model:

```typescript
if (innerError instanceof FallbackTriggeredError && fallbackModel) {
  currentModel = fallbackModel
  attemptWithFallback = true
  // Create tombstones for orphaned messages
  yield* yieldMissingToolResultBlocks(assistantMessages, 'Model fallback triggered')
  // Reset StreamingToolExecutor and retry
}
```

The tombstone message used here is a marker that keeps the history consistent when the model switches. Once the model changes, the tool calls the previous model requested become invalid, but if the history keeps the call record with no result, the API request format breaks. Just as a database leaves a marker on a deleted record, a tombstone fills in a record saying "this tool call was discarded due to model fallback" so the pairs in the history match up.

#### Stage 3: Error Recovery Cascade (lines 1062-1256)

This is the part most worth studying from an architecture standpoint. When an API error occurs, such as a prompt that is too long (413 error) or a response over the output token limit, a simple client surfaces the error and stops, but Claude Code attempts staged recovery **in order from lowest to highest cost**.

**Prompt-too-long (413 error) recovery** has three stages.

```
Stage 1: Context Collapse drain (cost: 0)
  └ Context Collapse normally pre-selects message blocks as reduction candidates (preview).
    When a 413 error hits, those pending candidates are immediately committed to shrink context.
    Since the candidates are already prepared, applying them requires no additional API calls.

Stage 2: Reactive Compact (cost: 1 API call)
  └ Summarizes the entire conversation. Strips images, summarizes, then retries.
  └ "strip retry" — if the summary itself is too large, removes media and tries once more.

Stage 3: Surface the error
  └ If all attempts fail, shows the error to the user.
```

**Max-output-tokens recovery** follows the same three-stage structure.

```
Stage 1: Token cap escalation (cost: 0)
  └ Transparently increases from 8K → 64K (ESCALATED_MAX_TOKENS).
  └ Handled automatically with no meta-message. The user does not notice.

Stage 2: Resume message injection (cost: API re-call, up to 3 times)
  └ Injects a message: "Your previous response was truncated. Please continue from where you left off."
  └ Then calls the model again.
  └ Tracks maxOutputTokensRecoveryCount, attempting up to 3 times.

Stage 3: Recovery exhaustion
  └ If still unresolved after 3 attempts, completes with whatever results are available.
```

The design principle behind this cascade is clear: **the first attempt is always handled for free**, and the expensive operation of summarizing the entire conversation is left as the last resort. It goes beyond simple retries; it is a recovery strategy designed around cost and effect.

#### Stage 4: Stop Hooks & Token Budget (lines 1267-1355)

Stop hooks execute user-defined validation logic. If you set up a hook saying "don't stop unless tests pass," the hook runs when Claude tries to finish. If it fails, the hook's error message is injected into the conversation and Claude goes back to fixing the work.

The token budget has not only a condition to stop when the budget runs out but also **logic that stops when there is no progress, even with budget remaining**.

```typescript
function checkTokenBudget(tracker, budget, globalTurnTokens) {
  const pct = (turnTokens / budget) * 100
  const isDiminishing = (
    continuationCount >= 3 &&        // Continued 3+ times consecutively
    deltaSinceLastCheck < 500 &&     // Fewer than 500 tokens since last check
    lastDeltaTokens < 500            // Previous check also under 500 → "spinning wheels"
  )

  if (!isDiminishing && turnTokens < budget * 0.9) {  // Not spinning and under 90% budget
    return { action: 'continue', nudgeMessage: ... }   // Keep going
  }
  return { action: 'stop', completionEvent: { diminishingReturns, ... } }  // Stop
}
```

This logic is **diminishing returns detection**. If Claude continues 3 consecutive times yet produces fewer than 500 tokens each time, the system judges that there is no progress and stops. It keeps going until 90% of the budget is used but blocks pointless repetition. It is a safeguard that automatically blocks infinite loops and token waste, the most dangerous failure in an agentic loop.

#### Stage 5: Tool Execution (lines 1363-1520)

Streaming mode (started in Stage 2) and batch mode come together here. In Stage 2, the `StreamingToolExecutor` already began executing concurrency-safe tools in parallel during API response generation. Here, those results are collected and the remaining tools are executed sequentially.

```typescript
// Streaming: collect results from concurrency-safe tools already executing since Stage 2
if (streamingToolExecutor) {
  toolResults = await streamingToolExecutor.getRemainingResults()
}

// Batch: remaining tools that were not streamed execute sequentially here
toolResults = await runTools(toolUseBlocks, toolUseContext, canUseTool)
```

While tools are running, the terminal spinner updates in real time. A Promise resolver called `progressAvailableResolve` sends a signal to UI consumers that "new progress is available," and the UI receives this signal to refresh the spinner text.

#### Stage 6: Post-Tool & Next Turn Transition (lines 1547-1727)

After tool execution completes, side tasks for the next turn are processed. The pattern that stands out here is **prefetch**. Back in Stage 1 (compaction), slow operations such as fetching the skill list and loading memory are started in advance, and in Stage 6 their results are harvested (consumed). Since the requests complete in the background while Stages 2 through 5 run, the extra wait almost disappears.

```typescript
// 1. Consume skill discovery — harvest what was prefetched in Stage 1
if (pendingSkillPrefetch?.settledAt !== null) {
  const skillAttachments = await pendingSkillPrefetch.promise
}

// 2. Consume memory attachments — also harvest prefetched results from Stage 1
if (pendingMemoryPrefetch?.settledAt !== null) {
  const memoryAttachments = await pendingMemoryPrefetch.promise
}

// 3. Drain queued commands — slash commands, task notifications queued during tool execution
const queuedCommands = getCommandsByMaxPriority(...)

// 4. Refresh MCP server tools — external tool list may have changed
if (toolUseContext.options.refreshTools) {
  toolUseContext.options.tools = toolUseContext.options.refreshTools()
}
```

Then the state transitions:

```typescript
// Continue Site: proceed to next turn
state = {
  messages: [...messagesForQuery, ...assistantMessages, ...toolResults],
  toolUseContext: toolUseContextWithQueryTracking,
  autoCompactTracking: tracking,
  turnCount: nextTurnCount,
  transition: { reason: 'next_turn' },
}
// Returns to top of while(true) loop
```

### 3.4 Termination Reasons: 9 Ways the Loop Ends

| Exit Reason | Meaning | Trigger Point |
|-------------|---------|---------------|
| `completed` | Normal completion (response ended without tool calls) | line 1264, 1357 |
| `blocking_limit` | Hard token limit reached | line 646 |
| `aborted_streaming` | User interrupted during streaming (Ctrl+C) | line 1051 |
| `aborted_tools` | User interrupted during tool execution | line 1515 |
| `prompt_too_long` | Prompt exceeded limit even after recovery attempts | line 1175, 1182 |
| `image_error` | Image validation failure (size exceeded, etc.) | line 977, 1175 |
| `model_error` | Unexpected model error | line 996 |
| `hook_stopped` | Stop hook blocked continuation | line 1520 |
| `max_turns` | Maximum turn count exceeded (`maxTurns` parameter) | line 1711 |

### 3.5 QueryEngine.ts: The Session-Level Supervisor

If `query.ts` handles a single cycle of "user input → Claude response → tool execution → Claude again," the **entire session** spanning multiple inputs is managed by `QueryEngine.ts` (1,295 lines).

```typescript
class QueryEngine {
  mutableMessages: Message[]       // Full conversation history
  permissionDenials: PermissionDenial[]  // Tool permission denial records
  totalUsage: Usage                // Cumulative token usage
  readFileState: FileStateCache    // File state cache (prevents duplicate reads)
  discoveredSkillNames: Set<string> // Discovered skills (reset per turn)
  loadedNestedMemoryPaths: Set<string> // Loaded memory paths (prevents duplicates)
}
```

The `submitMessage()` method receives user input, calls `query()`, and accumulates results into the session. It also accumulates each turn's token usage, as below, to track the cost of the whole session.

```typescript
// Accumulate usage
this.totalUsage = accumulateUsage(this.totalUsage, currentMessageUsage)
```

An asymmetric strategy is applied to transcript recording:

```typescript
// User messages: blocking save (essential for --resume restoration)
await recordTranscript(userMessage)

// Assistant messages: fire-and-forget (start the operation, don't wait for it to complete)
recordTranscript(assistantMessage)  // No await
```

User messages are required to restore a session with `--resume`, so the loop waits until the disk write finishes (`await`). Assistant responses, on the other hand, are not needed for restoring the session itself, so the save request is dispatched and the loop moves to the next step without waiting for completion (no `await`). Even if the write fails, the loop does not stop. It is a trade-off that cuts disk I/O wait time roughly in half while making sure the data that must not be lost is kept.

---

## 4. Message Compaction: A Sophisticated War Against the Context Window

<a href="/assets/images/compaction-layers.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: Message Compaction Layers">
  <img src="/assets/images/compaction-layers.png" alt="Message Compaction Layers" />
</a>

The biggest constraint on an agentic AI tool is the context window limit. As conversations grow longer, earlier content gets truncated or the API returns a 413 (Prompt Too Long) error. Claude Code handles this with 4 layers that differ in cost and degree of information loss, and always applies the cheapest one first.

### 4.1 Snip Compact — Cheapest and Most Aggressive

Cost: **Free** (no API calls)
Information loss: **High**

As the name "snip" suggests, it discards older messages wholesale and keeps only recent context. It deletes without summarization or analysis, so information loss is high, but with no API calls the cost is zero. It sits behind the `HISTORY_SNIP` feature flag and is mainly used in headless sessions, which run in the background without a UI. Since no one watches these automated sessions directly, aggressive deletion is acceptable.

```typescript
const snipResult = snipModule!.snipCompactIfNeeded(messagesForQuery)
messagesForQuery = snipResult.messages
snipTokensFreed = snipResult.tokensFreed
```

The number of tokens Snip removed (`snipTokensFreed`) is passed on to the later Auto-Compact stage. Auto-Compact decides whether to fire based on whether the current token count exceeds the threshold, but `tokenCountWithEstimation` counts only the remaining messages and so does not know how much Snip already removed. Without this value, Auto-Compact fires unnecessarily even when Snip alone was enough. The source comments give this reason too.

```typescript
// snipTokensFreed is plumbed to autocompact so its threshold check reflects
// what snip removed; tokenCountWithEstimation alone can't see it
```

### 4.2 Microcompact (530 lines) — Selective Clearing That Respects the Cache

Cost: **Free** (no API calls)
Information loss: **Medium**

"Micro" means it picks out specific tool results and clears them individually, rather than the whole conversation. For example, the model has already digested the hundreds of lines of file content read with `file_read` ten turns ago, so replacing the original with a short placeholder such as `"[Old tool result content cleared]"` does little harm to the rest of the conversation.

```typescript
// Clearing targets: file_read, shell, grep, glob, web_search, web_fetch, file_edit, file_write
// Replaces results with "[Old tool result content cleared]"
// Images/documents: estimated at 2,000 tokens
// Text: rough token count estimation
```

But you cannot clear just any tool result right away. The key mechanism in this layer is **cache edit block pinning**.

First, how **prompt caching** works. When you send a prompt to the Anthropic API and its beginning (the prefix) matches the previous request, the server skips the computation for that portion. In an agentic loop that resends the system prompt and the entire previous conversation every turn, caching cuts cost and latency substantially.

The problem is that when Microcompact clears a tool result in the middle of the conversation, the prompt changes from that point on and every later cache entry is invalidated. Clearing one old `grep` result near the start and losing tens of thousands of tokens of cache further down ends up raising the cost.

**Cache edit block pinning** is a technique that keeps tool results within the cached prefix range pinned in place instead of clearing them. It works in five steps.

1. Track which tool results currently fall within the cached prefix range.
2. Exclude results within the cache range from clearing (pinning).
3. Safely clear only results outside the cache range.
4. Record pinned results in `pendingCacheEdits` as candidates to clear later.
5. On the next turn, when the cache range shifts, clear the candidates that are no longer in the cache.

```typescript
const pendingCacheEdits = feature('CACHED_MICROCOMPACT')
  ? microcompactResult.compactionInfo?.pendingCacheEdits
  : undefined
```

Clearing now would break the cache, so the strategy defers until a safe point. A single cache miss means recomputing tens of thousands of tokens, so keeping the prompt slightly larger is cheaper than breaking the cache with premature clearing. This pinning mechanism balances two conflicting goals: keeping the cache hit rate and shrinking the context.

### 4.3 Context Collapse — Staged Reduction

Cost: **Low**
Information loss: **Medium**

This layer uses "staged collapse," similar to Git's commit model, and works in two stages.

In the **preview stage**, the system scans the conversation and picks collapse candidates. For example, if there is a block from 10 turns ago where 5 files were read in a row, it marks it as a candidate for the one-line summary "Read 5 files and confirmed X." No actual message changes at this point.

In the **commit stage**, the candidates picked during preview are actually collapsed, but **the original messages are not modified.** Instead, the summaries are kept in a separate collapse store, and at API request time a `projectView()` function overlays the collapsed view on the originals.

The source comments describe this structure directly.

```typescript
// Nothing is yielded — the collapsed view is a read-time projection
// over the REPL's full history. Summary messages live in the collapse
// store, not the REPL array. This is what makes collapses persist
// across turns: projectView() replays the commit log on every entry.
```

This is called a **read-time projection**. It works like a database view, which leaves the original table untouched and shows processed results on each query. The original message array is never touched; the collapsed view is computed only when the request is sent to the API.

There are two reasons for this design. First, preserving the original REPL history makes it possible to undo a collapse or build a different view. Second, it limits the impact on the cache. The moment a collapse is applied, the token sequence changes and the cache resets once, but since `projectView()` replays the same commit log every turn, the new prefix stays stable from the next turn on. Unlike Auto-Compact, which produces different summary text each time, a committed collapse reproduces the same token sequence. That is also why the code calls `notifyCompaction()` to reset the cache detection baseline.

### 4.4 Auto-Compact (351 lines) — The Last Resort

Cost: **High** (additional Claude API call)
Information loss: **Low** (AI summarizes, so key information is preserved)

The three preceding layers (Snip, Microcompact, Context Collapse) cut, clear, or collapse views of existing messages; Auto-Compact instead sends the entire conversation history to Claude and asks for a summary. Since the model understands the context and distills only the essentials, information loss is the lowest, but the extra API call also makes it the most expensive.

The threshold logic that decides when it fires is simple.

```typescript
function getAutoCompactThreshold(model: string): number {
  const effectiveContextWindow = getEffectiveContextWindowSize(model)
  return effectiveContextWindow - 13_000  // 13K token buffer
}
```

It reserves 13K tokens of the context window as headroom for the system prompt, tool definitions and the next turn's model response, and runs auto-compaction when the rest fills up with conversation history.

A **circuit breaker** pattern is combined with it. Just as an electrical breaker cuts the circuit on overload, it stops further attempts once consecutive failures are detected.

```typescript
MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES = 3
```

When a conversation grows too long, even the summarization request itself can exceed the context limit and fail. Without the circuit breaker, it falls into an infinite loop of compaction failures and retries. After 3 consecutive failures, the circuit breaker trips, stops trying, and hands control to the error recovery cascade described earlier.

### 4.5 Full Compaction (1,705 lines) — Auto-Compact's Engine Room

This is the preprocessing stage before Auto-Compact sends its "please summarize" request. Even the summarization prompt has a context limit, so unnecessary parts are trimmed first to increase the success rate of summarization.

1. **Image stripping**: Replaces images and documents with `[image]` and `[document]` placeholders. A single image takes up thousands of tokens, but the summarization model only needs to know that an image was there.
2. **API round grouping**: In the Claude API, `tool_use` (tool call request) and `tool_result` (execution result) must always exist as pairs. Deleting only one makes the API reject the request, so the two are grouped and removed together.
3. **Thinking block removal**: (Anthropic internal builds only) Removes intermediate reasoning (chain-of-thought) blocks, which the summary does not need, before compaction.
4. **PTL (Prompt-Too-Long) retry**: If the summarization request still exceeds the context limit after preprocessing, drops the oldest API round groups first. Repeats until within the limit, and if that does not resolve it, falls back to dropping 20% of all groups at once.

```typescript
truncateHeadForPTLRetry(messages, ptlResponse) {
  // Drop oldest API-round groups until prompt-too-long gap is covered
  // Falls back to dropping 20% of groups
}
```

### 4.6 Token Warning State Machine

While the compaction layers run in the background, a 4-stage warning state machine also tells the user how much of the context is in use.

```
[Normal]
  ↓ Context window - 20K tokens remaining
[Warning] ← Yellow warning. "The conversation is getting long"
  ↓ Context window - 20K tokens remaining
[Error] ← Orange warning. "Compaction will trigger soon"
  ↓ Context window - 13K tokens remaining
[AutoCompact] ← Auto-compaction fires. User is notified
  ↓ Context window - 3K tokens remaining
[BlockingLimit] ← Red. Auto-compaction was not enough; only manual compaction (/compact) available
```

### Insight: Why 4 Tiers?

The 4-tier compaction is not a straight line of ever-stronger compression. Each tier makes a different trade-off among cost, information preservation and cache retention.

| Layer | Cost | Information Loss | Cache Impact | Core Trade-off |
|-------|------|-----------------|--------------|----------------|
| **Snip** | Free | High | None | Discards the past wholesale but preserves current cache |
| **Microcompact** | Free | Medium | Minimized via pinning | Clears individual results while respecting cache ranges |
| **Context Collapse** | Low | Medium | Minimal (one-time reset, then stable) | Originals preserved, but collapsed view causes cache reset at application. Cache re-accumulates on new stable prefix |
| **Auto-Compact** | High | Low | Full reset | AI summarizes so information is preserved, but incurs API costs |

It is a problem of finding the best balance between minimizing cost and maximizing information preservation. The 4 layers sit at different points on the **Pareto frontier**, the economics term for the boundary where improving one side necessarily worsens the other. No single strategy can satisfy every situation, so the strategy that fits the situation is applied, cheapest first.

---

## 5. Tool System: A Systematically Extensible Swiss Army Knife

The work Claude Code can actually perform is determined by the tool system. Capabilities such as reading files, editing code and running terminal commands are all implemented as individual tools, and `tools.ts` holds the whole structure.

### 5.1 Tool Interface

Every tool follows the same interface. The central object is the execution environment (`ToolUseContext`) that a tool receives when it runs, and each tool takes the information and state it needs from this one object.

```typescript
// ToolUseContext — everything needed for tool execution is bundled here
type ToolUseContext = {
  options: { tools: Tools; mainLoopModel: string; mcpClients: MCPServerConnection[]; maxBudgetUsd?: number; ... }
  abortController: AbortController
  readFileState: FileStateCache    // Prevents duplicate file reads
  getAppState(): AppState          // Access to application state
  setAppState(f: (prev: AppState) => AppState): void
  // ... 40+ fields (agent ID, permission tracking, content replacement state, etc.)
}
```

There are over 40 fields because a tool does not handle just a single action like reading a file. It needs the full execution context: the model currently in use (`mainLoopModel`), whether the cost limit has been exceeded (`maxBudgetUsd`), the user's abort signal (`abortController`), the cache that prevents duplicate reads (`readFileState`) and so on.

The structure of the permission context, `ToolPermissionContext`, is also worth a look.

```typescript
type ToolPermissionContext = DeepImmutable<{
  mode: PermissionMode
  additionalWorkingDirectories: Map<string, AdditionalWorkingDirectory>
  alwaysAllowRules: ToolPermissionRulesBySource
  alwaysDenyRules: ToolPermissionRulesBySource
  alwaysAskRules: ToolPermissionRulesBySource
  isBypassPermissionsModeAvailable: boolean
  isAutoModeAvailable?: boolean
  strippedDangerousRules?: ToolPermissionRulesBySource
  shouldAvoidPermissionPrompts?: boolean  // For background agents
  awaitAutomatedChecksBeforeDialog?: boolean  // For coordinator workers
  prePlanMode?: PermissionMode  // Saves mode before entering plan mode
}>
```

The wrapping `DeepImmutable` is significant. TypeScript's built-in `Readonly` locks only the top-level properties of an object. It prevents replacing `rules` itself with another object but does not prevent adding an item to the `rules.alwaysAllowRules` array. `DeepImmutable` recursively locks not only the top level but every nested property, array, and object inside an array as read-only. Since permission rules form the system's security boundary, the type system blocks them from being altered by accident anywhere in the code.

### 5.2 Three-Tier Tool Registration Structure

Looking at the `getAllBaseTools()` function, Claude Code's tools fall into three tiers.

**Always active**: Around 20 base tools, including `BashTool`, `FileReadTool`, `FileEditTool`, `WebSearchTool` and `AgentTool`, make up Claude Code's main functions.

**Conditionally active**: Tools turned on depending on environment or configuration. For example, `GlobTool` and `GrepTool` are disabled in Anthropic's internal build, because the internal build's Bun binary directly includes the native tools `bfs` (file search) and `ugrep` (text search), which are faster than the JavaScript implementations. External builds lack these binaries, so the JavaScript tools are enabled. `PowerShellTool` is included only on Windows, and `LSPTool` only when explicitly enabled via an environment variable.

**Feature flag-gated (unreleased)**: Tools gated by the `feature()` function. `WebBrowserTool`, `WorkflowTool`, `SleepTool`, `PushNotificationTool` and 15+ others belong here; the unreleased features chapter below covers them in detail.

There are also Anthropic-internal-only tools, branched on the `USER_TYPE === 'ant'` condition.

```typescript
const REPLTool = process.env.USER_TYPE === 'ant'
  ? require('./tools/REPLTool/REPLTool.js').REPLTool
  : null
```

`REPLTool`, `ConfigTool`, `TungstenTool` and `SuggestBackgroundPRTool` are not included in builds for external users. This means Anthropic engineers have a separate set of tools for internal use. The code alone does not reveal exactly what `TungstenTool` does, but judging by its name (tungsten, a high-density metal), it is presumably a tool for heavy operations.

In agentic AI tools, which capabilities to expose is an important design decision. Too many tools bloat the system prompt and raise token costs; too few limit the scope of work. Claude Code splits this into 3 tiers: build-time elimination, conditional activation and feature flags.

### 5.3 Tool Pool Assembly: Designed with Cache Stability in Mind

When the `assembleToolPool()` function merges built-in and MCP tools, it also accounts for the cache stability covered in the earlier discussion of prompt caching.

```typescript
export function assembleToolPool(permissionContext, mcpTools): Tools {
  const builtInTools = getTools(permissionContext)
  const allowedMcpTools = filterToolsByDenyRules(mcpTools, permissionContext)

  // Sort each partition for prompt-cache stability, keeping built-ins as a
  // contiguous prefix. The server's claude_code_system_cache_policy places a
  // global cache breakpoint after the last prefix-matched built-in tool; a flat
  // sort would interleave MCP tools into built-ins and invalidate all downstream
  // cache keys whenever an MCP tool sorts between existing built-ins.
  const byName = (a: Tool, b: Tool) => a.name.localeCompare(b.name)
  return uniqBy(
    [...builtInTools].sort(byName).concat(allowedMcpTools.sort(byName)),
    'name',
  )
}
```

Built-in tools and MCP tools are not sorted all at once; they are **sorted separately, then concatenated.**

Prompt caching works by matching the prefix (the beginning of the prompt). Tool definitions are part of the prompt too, so if the order of the tool list changes, the cache breaks. Anthropic's server places a cache breakpoint (a boundary marking that everything up to here is safe to cache) after the last item in the built-in tool list. With a flat alphabetical sort, adding one MCP tool would slot its name in between built-in tools, shift the built-in order and invalidate all cache before the breakpoint. Sorting built-ins and MCP tools separately and then concatenating them keeps the built-in region intact when MCP tools are added or removed, so the cache is preserved.

This kind of optimization is hard to arrive at without having paid large token bills in real production.

### 5.4 Dynamic Tool Search

This is the `tool-search-2025-10-16` beta feature. When around 20 built-in tools are joined by dozens of MCP tools, the tool definitions alone take up thousands of tokens in the system prompt, and that cost is paid every turn.

To reduce this, tools are **loaded only when needed**. Instead of giving Claude every tool upfront, only `ToolSearchTool` is exposed; when Claude needs something like file search, it finds the relevant tool with `ToolSearchTool`, and that tool's definition is loaded at that point.

```typescript
// tools.ts:247-249
// Include ToolSearchTool when tool search might be enabled (optimistic check)
// The actual decision to defer tools happens at request time in claude.ts
...(isToolSearchEnabledOptimistic() ? [ToolSearchTool] : []),
```

This is where an "optimistic check" comes in. At tool registration time, `ToolSearchTool` is included on the assumption that it may be needed, and the actual decision of which tools to defer-load is made at API request time. Even if the registration-time judgment is slightly off, the worst case is that `ToolSearchTool` is never called; the system keeps working. It carries lazy loading from web frontends over to the LLM tool system.

---

## 6. Multi-Layer Security: Peeling the Onion

<a href="/assets/images/security-layers.png" class="glightbox" data-gallery="claude-code" data-glightbox="title: Security Layers">
  <img src="/assets/images/security-layers.png" alt="Security Layers" />
</a>

An AI agent that accesses the local filesystem and runs terminal commands carries a high security risk. A single bad prompt could run `rm -rf /`, or a prompt injection could exfiltrate sensitive files. Claude Code controls this with an 8-layer defense in depth.

### 6.1 Layer 1: Build-Time Gate — Security Through Nonexistence

```typescript
// tools.ts:117-119
const WebBrowserTool = feature('WEB_BROWSER_TOOL')
  ? require('./tools/WebBrowserTool/WebBrowserTool.js').WebBrowserTool
  : null
```

The `feature()` function is **evaluated at build time**. A typical `if (config.enabled)` branch is checked at runtime, so the code in the `false` branch stays in the binary and could be activated by manipulating environment variables. With `feature()`, by contrast, the Bun bundler completely removes the `require()` in `false` branches at build time. Internal-only tool code physically does not exist in external builds, so changing environment variables at runtime cannot turn it on.

This design splits internal and external builds from a single codebase while ruling out the risk of runtime manipulation at the root. What leaked this time, though, was exactly the code that should have been removed at build time, left behind in the source maps. Removed from the binary but kept in the source map: an ironic situation.

The `USER_TYPE` environment variable follows the same pattern:

```typescript
// tools.ts:16-19
const REPLTool =
  process.env.USER_TYPE === 'ant'
    ? require('./tools/REPLTool/REPLTool.js').REPLTool
    : null
```

### 6.2 Layer 2: Feature Flags — Server-Side Kill Switches

So that features can be controlled server-side even after the build, there are GrowthBook-based flags with the `tengu_` prefix (`tengu` is presumably Claude Code's internal project codename at Anthropic).

| Flag | Role |
|------|------|
| `tengu_amber_quartz_disabled` | Voice mode kill switch |
| `tengu_bypass_permissions_disabled` | Bypass permissions mode kill switch |
| `tengu_auto_mode_config.enabled` | Auto mode circuit breaker |
| `tengu_ccr_bridge` | Remote control eligibility check |
| `tengu_sessions_elevated_auth_enforcement` | Requires trusted device token |

When a security incident occurs, being able to disable a feature from the server immediately, without waiting for a client update, helps incident response.

Internally at Anthropic, the flags can also be overridden via an environment variable.

```typescript
// CLAUDE_INTERNAL_FC_OVERRIDES (Ant-only)
// '{"my_feature": true, "my_config": {"key": "val"}}'
```

### 6.3 Layer 3: Configuration-Based Rules — Priority Across 8 Sources

The allow, deny and ask rules for each tool come from 8 sources.

```typescript
type PermissionRule = {
  source: PermissionRuleSource  // One of 8 sources
  ruleBehavior: 'allow' | 'deny' | 'ask'
  ruleValue: {
    toolName: string     // "Bash", "FileEdit", etc.
    ruleContent?: string // Pattern, e.g. "python:*"
  }
}
```

Since rules from several sources can conflict, a priority order is defined: lower numbers mean higher priority and override earlier rules.

1. `userSettings`: `~/.claude/settings.json` (user global settings, highest priority)
2. `projectSettings`: `.claude/settings.json` (per-project settings, shared with the team)
3. `localSettings`: `.claude/local.json` (local only, not committed to git)
4. `flagSettings`: GrowthBook feature flags (server-side control)
5. `policySettings`: Organization-level policies (set by enterprise admins)
6. `cliArg`: Command-line arguments (`--allowedTools`, etc.)
7. `command`: Runtime rule updates (`/allow` during conversation, etc.)
8. `session`: In-memory session-only rules (cleared on restart, lowest priority)

Because user settings have the highest priority, they take precedence over organization policies (`policySettings`) and server feature flags (`flagSettings`). However, dangerous pattern detection (Layer 5) and the kill switch (Layer 8), covered below, can bypass this rule system and force a block.

### 6.4 Layer 4: Transcript Classifier — AI Watching AI

`yoloClassifier.ts` is a 52K file.

This layer operates in auto mode (`auto`), where Claude decides on its own and runs tools without asking for the user's approval each time. It is convenient but raises the chance of deleted files or dangerous commands, so to verify safety separately, it makes **an additional Claude API call**.

```
1. Tool usage request occurs
2. Whitelist check
   └ FileRead, Grep, Glob, Tasks, etc. (read-only) → skip classifier, auto-allow
     (reading files is not dangerous, so skip the API call to avoid waste)
3. Classifier API call → "allow" or "deny"
4. Denial tracking:
   └ 3 consecutive denials → fall back to prompting mode
   └ 20 total denials → fall back to prompting mode
```

The fallback design in denial tracking is the key part. If the classifier acts too conservatively, even safe operations keep getting blocked and work stalls. After 3 consecutive or 20 cumulative denials, it automatically switches to prompting mode, which asks the user directly.

> **Tip**: Setting the `CLAUDE_CODE_DUMP_AUTO_MODE=1` environment variable dumps the classifier's requests and responses as JSON to `/tmp/claude-code/auto-mode/`. Useful when debugging why auto mode rejected a particular operation.

If the classifier API call itself fails because of a network error or timeout, it **falls back to prompting** instead of denying automatically. That makes it fail-open, letting requests through, rather than fail-closed, blocking everything on failure. But letting through here means handing the decision to the user, not executing unconditionally, so it is a reasonable choice in practice.

### 6.5 Layer 5: Dangerous Pattern Detection

Even if a tool passes the configuration rules and the classifier above, certain patterns are blocked by hardcoded detection.

```typescript
DANGEROUS_BASH_PATTERNS = [
  // Interpreters: programming language runtimes capable of arbitrary code execution
  'python', 'node', 'ruby', 'perl', 'bash', 'sh', 'zsh', 'ksh',
  // Code execution: commands that interpret strings as code
  'exec', 'eval', 'source',
  // Network: tools that can exfiltrate data or download malicious code
  'curl', 'wget', 'nc', 'ncat', 'socat',
  // Binary/crypto: tools that can obfuscate malicious activity via data transformation or encryption
  'dd', 'xxd', 'openssl',
  // Remote access: tools that can infiltrate other systems
  'ssh', 'scp', 'sftp',
  // Privilege escalation: commands that can obtain admin privileges or escape isolation
  'sudo', 'su', 'chroot', 'unshare', 'docker', 'podman',
  // Filesystem permissions: commands that can bypass file protections
  'chmod', 'chown', 'chgrp', 'umask', 'mount', 'umount'
]
```

In auto mode, attempts to register an allow rule with an interpreter wildcard such as `python:*` are blocked.

```typescript
isDangerousBashPermission(rule) {
  // Tool-level allow without content (allow all bash) → dangerous
  // "python:*", "python*", "python -*" → dangerous
  // Interpreter prefix + wildcard → dangerous
}
```

If `BashTool` can run `python`, Python code such as `python -c "import os; os.system('rm -rf /')"` can bypass every Bash-level check and run arbitrary system commands. That is why allowing interpreter wildcards is blocked at the source.

### 6.6 Layer 6: Filesystem Permission Validation (62K)

The largest permission file (62K) is dedicated to file path validation. When Claude tries to modify a file, it checks that the path is one it may actually access.

- **Absolute path normalization**: Resolves relative paths like `./src/../config.json` to `/home/user/project/config.json` to confirm the actual location.
- **Symlink escape prevention**: If the project folder contains a symlink such as `link → /etc/passwd`, it follows the real target path and blocks access to system files outside the project.
- **Safe glob pattern expansion**: Limits the range so patterns like `/**/*` do not expand to paths outside the project.
- **CWD-only mode vs. full access mode**: In `acceptEdits` mode, only the current working directory can be modified.
- **Scratchpad support**: Allows Coordinator workers, covered later, to access a shared directory (`tengu_scratch`).
- **Windows/POSIX path handling**: Cross-platform logic that handles both `C:\Users\...` and `/home/...`.

### 6.7 Layer 7: Trust Dialog

When you first run Claude Code in a new project and its `.claude/` directory holds project settings, a security dialog shows what they allow and obtains explicit consent.

- Project-scoped MCP server configurations (external tool connections)
- Custom Hook configurations (user-defined shell command execution)
- Bash permission settings (the list of auto-allowed commands)
- API key helpers (authentication credential access)
- AWS/GCP command access (cloud resource control)
- OTEL headers (telemetry data transmission)

Even if a malicious repository plants a setting such as `"allowedTools": ["Bash:rm -rf /"]` in its `.claude/settings.json`, this blocks in advance the attack where dangerous commands are auto-allowed right after the repository is cloned.

### 6.8 Layer 8: Bypass Permissions Kill Switch

Bypass mode is a convenience mode that skips all permission checks, so if abused, every security safeguard is neutralized. Turning on the `tengu_bypass_permissions_disabled` flag on the GrowthBook server triggers this kill switch.

```typescript
// bypassPermissionsKillswitch.ts
// Blocks users from entering bypass mode entirely
// Forces users already in bypass mode back to their previous mode
// Displays diagnostic message
```

When a security incident occurs, Anthropic only has to turn on this flag on the server, and bypass mode is disabled immediately across every Claude Code client worldwide, with no client update.

### Insight: Security Model Design Philosophy

The 8-layer defense is held together by five consistent principles.

1. **Deny by default**: Without an explicit allow rule, access is blocked. Even when a new tool is added, its default state is denied.
2. **Fail to prompting, not to deny**: When the system cannot decide, it asks the user instead of denying automatically, keeping both usability and the safety net.
3. **Defense in depth**: Even if Layer 1 (build-time) is breached, Layer 4 (classifier) catches it, and if the classifier is breached, Layer 5 (pattern detection) does, so there is no single point of failure.
4. **Server-side kill switch**: When an incident occurs, features can be turned off immediately from the server, without a client release.
5. **Build-time elimination**: If the code does not exist in the binary, neither do its vulnerabilities.

---

## 7. Unreleased Features: The Roadmap Got Leaked

Unreleased features hidden behind feature flags were exposed as well.

### 7.1 Voice Mode — Coding by Voice

```typescript
// voice/voiceModeEnabled.ts
export function isVoiceModeEnabled(): boolean {
  return hasVoiceAuth() && isVoiceGrowthBookEnabled()
}

export function hasVoiceAuth(): boolean {
  // OAuth only (requires Claude.ai account)
  // Not available via API key/Bedrock/Vertex
  // Uses voice_stream endpoint
}

export function isVoiceGrowthBookEnabled(): boolean {
  return feature('VOICE_MODE')
    ? !getFeatureValue_CACHED_MAY_BE_STALE('tengu_amber_quartz_disabled', false)
    : false
}
```

The code confirms four facts.

- There is a **dedicated `voice_stream` API endpoint**, separate from the standard Messages API.
- It is **OAuth-only**, so users on API keys or third-party clouds such as Bedrock and Vertex cannot use it.
- A **GrowthBook kill switch** (`tengu_amber_quartz_disabled`) allows instant server-side deactivation.
- It uses the `_CACHED_MAY_BE_STALE` caching strategy, reading a cached flag value instead of asking the server every time.

### 7.2 Web Browser Tool — Real Browser Automation

```typescript
const WebBrowserTool = feature('WEB_BROWSER_TOOL')
  ? require('./tools/WebBrowserTool/WebBrowserTool.js').WebBrowserTool
  : null
```

The current `WebFetchTool` fetches only static HTML, so it cannot read SPA (Single Page Application) pages rendered by JavaScript. `WebBrowserTool` is presumably a real browser automation tool built on Bun's `WebView` API. It can interact directly with JavaScript-rendered pages, and it is a form of Anthropic's Computer Use (the feature that sees desktop screens and operates mouse and keyboard) specialized for a web browser inside the terminal.

### 7.3 Coordinator Mode — Multi-Agent Orchestration (19K)

This is the largest unreleased feature.

```typescript
// coordinator/coordinatorMode.ts
export function isCoordinatorMode(): boolean {
  if (feature('COORDINATOR_MODE')) {
    return isEnvTruthy(process.env.CLAUDE_CODE_COORDINATOR_MODE)
  }
  return false
}
```

The **Coordinator** does not write code directly; it is a meta-orchestrator that creates multiple worker agents and distributes tasks to them.

- Workers are created with `AgentTool`.
- Results arrive as `<task-notification>` XML blocks.
- `SendMessage` sends follow-up instructions to workers.
- `TaskStop` terminates workers.

The allowed tools are also strictly limited to four.

```typescript
COORDINATOR_MODE_ALLOWED_TOOLS = new Set([
  'AgentTool',           // Spawn worker
  'TaskStop',            // Terminate worker
  'SendMessage',         // Communicate with worker
  'SyntheticOutput',     // Combine worker results into final output for the user
])
```

The Coordinator cannot run Bash or read files; it only manages workers. If the orchestrator ran tools directly, it would become a single point of failure, so the principle of least privilege is applied strictly.

The **shared scratchpad** (`tengu_scratch` GrowthBook gate) is a directory for sharing information between workers. Since workers need to access the scratchpad outside their CWD, it bypasses normal filesystem permission checks as an exception.

Just as an API gateway in microservices does not handle business logic itself but distributes requests to downstream services, the Coordinator divides tasks among workers, and each worker works in an isolated context and returns only the results to the Coordinator.

### 7.4 Kairos — The Proactive Assistant

Kairos, Greek for "the opportune moment," is a **proactive mode where Claude acts first**.

| Feature Flag | Tool | Capability |
|-------------|------|------------|
| `KAIROS` | `SendUserFileTool` | Proactively sends files to the user |
| `KAIROS` \|\| `KAIROS_PUSH_NOTIFICATION` | `PushNotificationTool` | Mobile/desktop push notifications |
| `KAIROS_GITHUB_WEBHOOKS` | `SubscribePRTool` | GitHub PR webhook subscriptions |
| `PROACTIVE` \|\| `KAIROS` | `SleepTool` | Background waiting (timer) |
| `KAIROS_CHANNELS` | (unknown) | Multi-channel integration |
| `KAIROS_BRIEF` | (unknown) | Checkpoints/status updates |

The expected scenario looks like this. When a new review comment is posted on a GitHub PR, `SubscribePRTool` detects the event, checks the CI results, and sends a notification via `PushNotificationTool`: "PR #123 got a review, and CI failed. Here's what you might want to fix." `SleepTool` also lets it wake up periodically to check status.

It works without the user opening a session, which shows a design direction moving from a plain coding assistant to an autonomous software engineering agent.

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

"Teammate" is presumably Anthropic's internal term for a long-running agent instance. Crons created by a teammate carry that agent's `agentId` tag and are routed to that agent's message queue. A long-running agent can manage its own schedule and handle recurring tasks such as "check CI status every morning at 9 AM" on its own.

### 7.6 UDS Inbox — Multi-Device Messaging

```typescript
const ListPeersTool = feature('UDS_INBOX')
  ? require('./tools/ListPeersTool/ListPeersTool.js').ListPeersTool
  : null
```

"UDS" presumably stands for Unified Device Stack. Agents can query other devices or Claude Code instances connected to the same user account ("peers") and send messages via `bridge://` (through the Bridge system) or `other://` (direct communication) schemas.

The communication layer looks laid in advance for a scenario where the Claude Code on your laptop hands a test run to the Claude Code on your desktop.

### 7.7 Workflow Scripts

```typescript
const WorkflowTool = feature('WORKFLOW_SCRIPTS')
  ? (() => {
      require('./tools/WorkflowTool/bundled/index.js').initBundledWorkflows()
      return require('./tools/WorkflowTool/WorkflowTool.js').WorkflowTool
    })()
  : null
```

It comes with pre-built automation scripts (bundled workflows) and an initialization system. Inside sub-agents, `ALL_AGENT_DISALLOWED_TOOLS` blocks recursive execution, preventing infinite recursion where a workflow keeps calling another workflow.

### 7.8 Bridge — Remote Control System (33+ Files)

The Bridge system is a large subsystem of 33+ files and the backend for the "Remote Control" feature, which controls Claude Code on the local machine from the Claude.ai web interface.

#### Connection Flow

```
1. User → OAuth login to claude.ai
2. CCR (Claude Cloud Runtime) API → Subscription + GrowthBook gate check (tengu_ccr_bridge)
3. Local Claude Code → Obtains environment_id + environment_secret
4. Authenticated tunnel setup (WebSocket)
5. Browser → Bridge API → Local tool execution → Result return
```

#### Security Tiers

| Tier | Authentication Requirements | Use Case |
|------|-----------------------------|----------|
| Standard | OAuth token | Regular remote sessions |
| Elevated | OAuth + **Trusted Device Token** (JWT) | Sessions involving sensitive operations |

In the Elevated tier, device trustworthiness is additionally verified via the `X-Trusted-Device-Token` header.

```typescript
// bridge/trustedDevice.ts
// JWT bound to a physical device
// Guarantees "this request actually came from a registered device"
```

#### Session Isolation

Each remote session is isolated via **Git worktree**. Even if you connect to the same project from two browser tabs at once, each runs in an independent working directory, which rules out merge conflicts between sessions.

Session lifecycle is managed by `sessionRunner.ts`, maintaining session handoff security with JWT-signed `WorkSecret`.

### Insight: Design Lessons from Remote Control

The most pragmatic choice in the Bridge system is its **session isolation strategy**. Instead of containers or VMs, it uses worktrees from the existing Git infrastructure as the isolation unit, keeping overhead low while giving each session its own working directory.

The 2-tier authentication structure (Standard/Elevated) is also worth noting. Requiring maximum authentication for every remote operation hurts usability; applying only the minimum weakens security. Setting the authentication strength by operation sensitivity balances security and convenience.

### Insight: What Unreleased Features Reveal About Direction

Taken together, the unreleased features point to four directions for Anthropic's product.

1. **CLI → Platform**: Expanding from a single terminal tool to a multi-device, multi-agent platform
2. **Reactive → Proactive**: Shifting from waiting for user commands to autonomous monitoring and notifications
3. **Text → Multimodal**: Supporting voice and browser automation beyond text input
4. **Single → Orchestration**: Evolving from a single agent to an agent swarm managed by a Coordinator

---

## 8. Conclusion: What the Leak Tells Us

Claude Code's internals, exposed through the simple accident of an npm source map left in the package, turned out to be not a plain API wrapper but a full-stack agent platform of 4,600 files. "Call the LLM API and execute tools, done" is a demo-level view. Real production needs 4-tier compaction layers, cache edit block pinning, cost-aware error recovery, 8-layer security and streaming parallel tool execution working together. Competing products such as OpenAI Codex, Cursor and Devin likely carry similar complexity internally.

The principle running through this whole architecture is **cost-awareness**. Error recovery starts with free options, compaction with steps that need no API call, and tool search runs only when needed. When every API call is a direct cost, a design that tries the cheapest path first is a necessity.

The unreleased features (voice mode, web browser automation, a multi-agent Coordinator and the proactive Kairos mode) show that the shift from coding assistant to autonomous software engineering platform is already underway at the code level.

Meanwhile, the question about the term "open source" remains. The official repository publishes only the plugin interface (279 files), while the core engine (4,600+ files) sits behind a commercial license. This is not Anthropic's problem alone; it reflects a broader trend among recent AI products of opening extension interfaces while keeping the core proprietary.

It is ironic that they built a sophisticated security mechanism, build-time dead code elimination, and then missed source map removal in that same build pipeline. They protect users' filesystems with 8 layers of security, yet shipped their own source code to npm along with the package.

Even the most sophisticated system falls to the simplest configuration mistake. The agentic architecture Anthropic's engineers built has much to teach, but for the next release they will need to get the basics right first, starting with remembering `*.map` in `.npmignore`.

---

*This post is a technical analysis of leaked source code and does not encourage redistribution or use of the code. All code copyrights belong to Anthropic PBC.*
