---
layout: post
title: "From Prompts to Harnesses — Four Years of AI Agentic Patterns"
subtitle: "Engineering Rigor Doesn't Disappear — It Relocates. Four Years of AI Agentic Patterns"
description: >-
  Engineering rigor never disappeared — it relocated. Four years, three paradigm
  shifts from prompts to context to harnesses, traced by why each era failed.
date: 2026-04-05 11:59:59
categories: ["Insights", "Agentic-AI"]
tags: ["Prompt-Engineering", "Context-Engineering", "Harness-Engineering", "Agentic-Patterns", "LLM-Architecture", "Vibe-Coding", "Agentic-AI"]
cover: /assets/images/insights.jpg
use_math: false
lang: en
translation_id: evolution-of-ai-agentic-patterns
---

> "The hottest new programming language is English." — Andrej Karpathy, 2023.
> Three years later, he was only half right.

## TL;DR

- Between 2022 and 2026, the AI development paradigm shifted three times, from Prompt Engineering to Context Engineering and then to Harness Engineering.
- Each shift happened because the previous paradigm failed to deliver, in practice, the results it had promised.
- Engineering rigor did not disappear; it moved from prompts to context, and then to harnesses (Chad Fowler's "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)").
- The metrics that became central in 2026 practice are [KV-cache hit rate](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (the share of earlier computation the model reuses) and harness complexity.
- This post reads less like a technical survey than an autopsy report, following where each era failed.

---

## 1. Why This Chronicle, Why Now

In the third week of June 2025, the term "context engineering" suddenly took over the AI timeline on X. On June 19, Shopify CEO Tobi Lütke [posted about it](https://x.com/tobi/status/1935533422589399127), and within a week Andrej Karpathy, Andrew Ng, and hundreds of engineers had chimed in. Within days, the phrase "prompt engineering" was fading fast from the timeline. The whole industry seemed to be asking, almost overnight, "what have we been so fixated on all this time?"

This wasn't the first time. It was the third in just four years.

[Epsilla](https://www.epsilla.com/blogs/harness-engineering-evolution-prompt-context-autonomous-agents)'s analogy sums up those four years well. In 2022, we studied how to write the perfect email; in 2025, we learned how to manage the inbox; in 2026, we're designing the email system itself.

- **Prompt Engineering (2022-2024)**: "What should I say?" We believed the quality of instructions sent to the model determined success or failure.
- **Context Engineering (2025)**: "What information should I provide?" We realized that what fills the context window matters more than the wording of the prompt.
- **Harness Engineering (2026)**: "What system should I build?" We accepted that the core issue is the design of the entire system that consumes and controls context.

This post argues one thing: **engineering rigor did not disappear; it moved.** As Chad Fowler, a Ruby community elder and Honeycomb CTO, pointed out in "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)," shifts like this have recurred throughout software history. When the XP movement put test code in place of design documents, or when dynamic languages set out to ship without the compiler's type checking, the old guard criticized each move as "abandoning rigor." They were wrong every time. Rigor did not vanish; it moved to a higher level of abstraction, from design documents to automated tests and from compiler checks to runtime test suites. Today, too, people worry that "handing code to AI means losing engineering rigor," but rigor is moving from writing code to designing context, and from there to system architecture.

Each of these moves started with the failure of the previous era. Let's look at where each era got stuck, one at a time.

<a href="/assets/images/three-era-timeline.png" class="glightbox" data-gallery="post-images" data-glightbox="title: Evolution timeline of AI agentic patterns">
  <img src="/assets/images/three-era-timeline.png" alt="Evolution timeline of AI agentic patterns — Prompt → Context → Harness Engineering" />
</a>

---

## 2. The Prompt Engineering Era (2022-2024)

### 2.1 Prologue: GitHub Copilot Opens the Door

The curtain-raiser for the prompt engineering era wasn't ChatGPT. It was a tool that arrived five months earlier.

In June 2022, GitHub Copilot launched publicly at ten dollars a month. It was the first commercial AI coding assistant. Built on OpenAI Codex (GPT-3-based), its main feature was "ghost text" autocomplete, which suggests the next line as you write code in the editor.

Initial reactions were mixed. Skeptics sneered at it as "glorified copy-paste" or "automated Stack Overflow," but developers who actually used it judged it differently. In GitHub's own research, 88% of developers reported productivity gains, and time spent on repetitive code was cut in half. By early 2024, it had over 20 million users and 4.7 million paid subscribers, had been adopted by 90% of Fortune 100 companies, and held roughly 42% market share.

What's interesting is that Copilot's three-year evolution is a miniature of the three eras this post covers.

| Period | Copilot Version | Key Change | Corresponding Era |
|--------|----------------|------------|-------------------|
| 2022.06 | Initial autocomplete | Suggests next line based on current file | **Prompt era**. The code itself serves as the prompt |
| 2023.11 | Copilot Chat (GPT-4) | Conversational code Q&A, explanations, refactoring | Transition from **prompt to context** begins |
| 2025.02 | Agent Mode | Multi-file edits, terminal execution, auto lint-fix loops | **Harness era**. Agent uses tools inside a loop |
| 2025.05 | Coding Agent | Issue assignment → cloud env → code → test → PR creation | **Harness era deepened**. Fully autonomous workflow |

The initial 2022 Copilot was a pure prompt engineering artifact. Hand the model an implicit prompt — "the code in the current file" — and let it predict the next token. Context: one file. Harness: nonexistent. That was enough to be useful — in 2022.

### 2.2 ChatGPT and "English Is the New Programming Language"

Five months later, on November 30, 2022, ChatGPT launched. It passed one million users in five days and a hundred million in two months. Developer timelines on X changed overnight as well. The main topic was less "what can I build with this?" than "how do I talk to the model to get the answer I want?" Every problem looked like a problem of writing instructions.

Andrej Karpathy, former Tesla AI Director and OpenAI founding member, called this shift "[Software 3.0](https://www.latent.space/p/s3)." If Software 1.0 was human-written code and 2.0 was neural network weights, 3.0 is a paradigm where natural language instructions themselves become the program. The prospect of doing with a single English sentence what used to take ten years of learning to program was appealing. If Copilot was a tool that helps you write code, ChatGPT was closer to a partner that understands code and talks about it. As the two tools arrived one after the other, prompt engineering grew quickly as a field.

### 2.3 Academic Foundations: Inducing Reasoning Through Prompts

While Copilot and ChatGPT were showing what was possible in the field, academia focused on the question "how should you ask so the model reasons better?", and important techniques followed one after another.

**Chain-of-Thought (CoT) Prompting** ([Wei et al., 2022](https://arxiv.org/abs/2201.11903)). Published in January 2022 by the Google Brain team, this paper is one of the starting points of prompt engineering. The idea is simple. Instead of asking the model only for the answer, you tell it, "Let's think step by step." Applied to a math problem, the difference is clear.

- **Standard prompt**: "A cafe has 23 customers. 6 more arrive at lunch, 5 leave in the afternoon. How many customers?" → Model: "25" (wrong)
- **CoT prompt**: Same problem + "Let's think step by step" → Model: "Start with 23. 6 arrive → 23 + 6 = 29. 5 leave → 29 - 5 = **24**" (correct)

On GSM8K (grade-school math), PaLM 540B's accuracy rose from 17.9% to 58.1%. Simply having the model write out its intermediate reasoning substantially improved arithmetic, commonsense, and symbolic reasoning. It was a case where the effect of a single prompt line was proven in numbers.

![Chain-of-Thought prompting: standard prompt (left) vs. CoT prompt (right) — Wei et al., 2022](/assets/images/evolution-of-ai-agentic-patterns-arxiv-x1.png)

**ReAct: Combining Reasoning and Acting** ([Yao et al., 2022](https://arxiv.org/abs/2210.03629)). In October of the same year, researchers at Princeton and Google went a step further. If CoT was a pattern that only keeps thinking, ReAct alternates between Thought and Action. The model searches Wikipedia on its own, observes the result (Observation), then reasons again, in a loop.

```
Thought: I need to know about X to answer this question.
Action: Search[X]
Observation: X is ...
Thought: Now comparing with Y...
Action: Search[Y]
...
```

![ReAct pattern: a reason-only loop, an act-only loop between LM and environment, and ReAct joining both through one LM](/assets/images/evolution-of-ai-agentic-patterns-react.png)

*Redrawn after Yao et al., 2022.*

There were two results. First, because the model calls external tools to look up facts it doesn't know, hallucination drops. Second, the reasoning process stays on record, so you can trace why a particular answer came out. ReAct posted a 34% absolute improvement on ALFWorld and 10% on WebShop. **The archetype of the modern AI agent came from here.** Claude Code, Cursor Agent, and GitHub Copilot Coding Agent are all variations on this Thought-Action-Observation loop.

So far, smooth sailing. The trouble started when people pushed these ideas harder.

**Tree-of-Thought** ([Yao et al., 2023](https://arxiv.org/abs/2305.10601)). In 2023 came attempts to widen reasoning's breadth as well as its depth.

![Tree-of-Thought: tree-search-based reasoning vs. linear CoT](/assets/images/evolution-of-ai-agentic-patterns-tree-of-thoughts.png)

*Figure: Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) (2023), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Where CoT reasons in a straight line, Tree-of-Thought explores several reasoning candidates at once and backs up when it hits a dead end (backtracking). It works like reading several moves ahead in chess. The idea was compelling, but costs rose sharply. Solving a single problem takes dozens of API calls. The paper's "Future Work" mentions cost as a one-line caveat, but in production it turns straight into a budget problem.

**Self-Refine and Reflexion** ([Madaan et al., 2023](https://arxiv.org/abs/2303.17651), [Shinn et al., 2023](https://arxiv.org/abs/2303.11366)). Researchers also proposed having the model critique and revise its own output, the way a person revises a draft. Self-Refine proposed a generate→feedback→revise loop; Reflexion proposed verbal reinforcement learning, which records failure experiences in natural language and uses them in later attempts. But there was a fundamental limitation: the quality of feedback is bound by the model's own ability. It's like a struggling student grading their own exam. The problem comes up again three years later, in Anthropic's 3-agent architecture in 2026, and leads to the conclusion that "grading should be done by a separate party."

### 2.4 Andrew Ng's Four Agentic Design Patterns

In March 2024, Andrew Ng — Stanford professor, Coursera co-founder, former head of Google Brain and Baidu AI — took the stage at Sequoia AI Ascent. His [four agentic design patterns](https://www.deeplearning.ai/the-batch/how-agents-can-improve-llm-performance/) synthesized the research into a practical framework.

![Andrew Ng's four agentic design patterns — Sequoia AI Ascent, 2024.03](https://miro.medium.com/v2/resize:fit:720/format:webp/1*wjqLo8i3WSZqX5VX_uchQg.png)

**Reflection.** The model reviews and revises its own output. Same principle as Self-Refine, but Ng singled it out as the most stable and predictable pattern. Generating code and then asking again, "review this code for bugs," is a simple technique, yet its effect is clear. Giving the same model a different role, as in "review from the perspective of a senior code reviewer," raises quality.

**Tool Use.** The applied form of ReAct. The model calls external tools such as web search, code execution, database queries, and calculators. It decides on its own when to use a tool, carrying out a flow like "I need the current exchange rate → call the exchange rate API → use the result in my calculation." This is also the line between a plain chatbot and an agent.

**Planning.** Decomposing complex tasks into subtasks. "Build a website" becomes "1) requirements analysis 2) design 3) frontend 4) backend 5) testing 6) deployment." Powerful but the most brittle pattern. In Ng's words, "the devil is in the details" — the plan looks great, but execution often falls apart.

**Multi-Agent Collaboration.** Specialized agents take on different roles and collaborate. A coder agent + reviewer agent + tester agent, each working in their domain, exchanging results. The most embryonic pattern as of 2024, and the one with the most potential.

Ng's main observation was that "wrapping GPT-3.5 in an agentic workflow outperforms GPT-4 zero-shot on certain benchmarks." That result, a jump in performance from changing only the pattern around the model without upgrading it, was the peak of prompt engineering and also an early signal that the system outside the model matters. In early 2024, though, efforts to extend that insight to system design as a whole had not yet taken off.

These patterns were organized more systematically in December of that year in Anthropic's "[Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)." Anthropic distinguished **workflows**, pipelines with predetermined flows (e.g., generate code → review → test), from **agents**, where the LLM decides its next action on its own. Neither is inherently superior, and Anthropic advised starting as simply as possible. If a workflow solves the problem, there is no need for an agent; even when you need one, combinations of basic patterns are enough, without heavy frameworks.

### 2.5 Hitting the Wall: The Limits of Prompts

So what happens when you put these patterns into production?

Suppose a team spends three weeks polishing their coding agent's prompt. They keep adding instructions like "Follow existing coding conventions," "write tests," and "don't leave unused imports," and on small tasks it works well. But as the project grows, the agent starts ignoring existing utility functions and writing new ones from scratch. No matter how hard the prompt stresses "reuse existing code," if the utility file isn't in the context window, the agent doesn't know the function exists. The failure isn't in the prompt's wording; the information the agent needs to consult is missing. The problem lay less in the prompt itself than in the context the prompt consumes.

Mitchell Hashimoto, creator of Vagrant and Terraform and co-founder of HashiCorp, called this practice "[Blind Prompting](https://mitchellh.com/writing/prompt-engineering-vs-blind-prompting)": revising prompts by trial and error alone, without rigorous measurement or testing. Tweaking a prompt, skimming the output, and moving on with "looks okay this time" was closer to alchemy than to software engineering.

The root cause is structural. LLMs are non-deterministic, so the same input can produce different outputs each time. One report says adding the single word "Please" improved performance; elsewhere, a single newline changes the result substantially. According to [CodeRabbit's 2025 analysis](https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report), AI co-authored code had 1.7x more major issues and 8x more performance inefficiencies.

Rigor belonged not in the prompt's sentences but in the entire context the prompt consumes. But before the industry reached that conclusion, it went through one more round of trial and error.

---

## 3. The AI Coding Tool Explosion and the Vibe Coding Hangover (2024-Early 2025)

### 3.1 Cursor: An Editor That "Understands Context"

If Copilot was autocomplete that saw only the current file, **Cursor**, which appeared in March 2023, changed the approach entirely. Built by four MIT-educated founders (Michael Truell, Sualeh Asif, Arvid Lunnemark, Aman Sanger), this VS Code fork fundamentally widened how much of the code the AI could take in.

![Cursor's AI code editor architecture](https://substackcdn.com/image/fetch/w_1456,c_limit,f_webp,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F0a8360f2-297e-4cb0-a502-f35532070821_918x1040.png)

The biggest difference is context scope.

| Dimension | GitHub Copilot (Initial) | Cursor |
|-----------|------------------------|--------|
| **Context Scope** | Current file | Entire codebase |
| **Indexing** | None | RAG + AST-based semantic search |
| **Reference System** | None | `@file`, `@codebase`, `@Docs`, `@PR`, `@commit` |
| **Edit Unit** | Single line/block | Multi-file simultaneous editing (Composer) |
| **Agent Mode** | None (added 2025) | Agent Mode (terminal, filesystem access) |
| **Model Selection** | GPT family | GPT-4o, Claude 3.5 Sonnet, Gemini, etc. |

Cursor's [approach to indexing a codebase](https://blog.sshh.io/p/how-cursor-ai-ide-works) is practical. It recursively scans every file in the project and parses the AST (Abstract Syntax Tree, a data structure that represents code as a tree) to extract key symbols: functions, classes, variables. It converts these symbols into vector embeddings to enable semantic search (meaning-based search), and it obfuscates file names and encrypts code chunks for security.

Early Cursor centered on chat-based code editing, but when **Composer mode** arrived in late 2024, the unit of work changed substantially. In the three-panel layout (progress/files/chat) opened with `CMD+SHIFT+I`, you type "add a user auth system" in natural language, and it creates and modifies multiple files at once. Changes could now go beyond a single file to the whole project. Cursor 2.0, released in 2025, added **mixture-of-experts** models (several specialized subnetworks inside one model, with only the ones an input needs activated) and reinforcement learning, and could run up to 8 agents at once in Git worktree isolation. Most tasks complete within 30 seconds at about 250 tokens per second.

Growth broke previous SaaS records. By 2025, it had reached [\$1.2B ARR](https://fortune.com/2026/03/21/cursor-ceo-michael-truell-ai-coding-claude-anthropic-venture-capital/) and a [\$29.3B valuation](https://cursor.com/blog/series-d), and major tech companies such as Shopify, Vercel, and Linear had adopted it.

### 3.2 The Cambrian Explosion of AI Coding Tools

After Cursor's success, AI coding tools poured out within a short period.

**Devin (Cognition Labs, 2024.03).** Billed as "the first AI software engineer," it was promoted as building and deploying apps end to end. The promo video showed it handling Upwork freelancer tasks, but YouTuber Carl Brown's analysis found key parts were overstated. In independent testing by Answer.AI researchers, it succeeded on only 3 of 20 tasks. Even so, Cognition acquired Windsurf for \$250M in July 2025 and was valued at \$10.2B in September. A wide gap between hype and actual performance marked this period.

**Windsurf (formerly Codeium).** Started as an AI autocomplete extension and pivoted to a full AI IDE in late 2024. With its agentic assistant "Cascade" as the selling point, it reached \$82M ARR, but after its CEO joined Google along with a \$2.4B licensing deal, it was acquired by Cognition.

**Others**: Void Editor (open-source Cursor alternative, privacy-focused), Augment Code (\$250M funding, enterprise-focused), Sourcegraph Cody (code-search-based), Aider (terminal-based open-source pair programmer), Cline (VS Code extension, autonomous coding).

Between 2024 and 2025, the number of AI agent framework repos on GitHub with 1,000+ stars grew from 14 to 89, a 535% increase. In [GitHub's 2024 survey](https://github.blog/news-insights/octoverse/octoverse-2024/), 92% of developers said they were using AI coding tools.

### 3.3 Vibe Coding: Prompt Engineering Taken to Its Logical Extreme

As these tools spread quickly, in February 2025 Karpathy [posted on X](https://x.com/karpathy/status/1886192184808149383):

> "I just accepted all Cursor changes suggested to me... I barely even look at the diffs. The code has grown past my ability to fully read it."

It was named "[vibe coding](https://x.com/karpathy/status/1886192184808149383)": developing without reading the code, copy-pasting error messages and repeating until it works. It was prompt engineering's extreme consequence: if English produces code, there is no need to understand the code.

Karpathy himself presented it as fit only for "weekend projects," but the industry skipped over that caveat. 25% of companies in Y Combinator's Winter 2025 batch said 95% of their codebase was AI-generated, and [Collins Dictionary](https://blog.collinsdictionary.com/language-lovers/collins-word-of-the-year-2025-ai-meets-authenticity-as-society-shifts/) named it 2025's Word of the Year.

Then came the hangover. Faster than expected.

In September 2025, [Fast Company](https://www.fastcompany.com/91398622/the-vibe-coding-hangover-is-upon-us) ran "The Vibe Coding Hangover." A team had raised money on an MVP built quickly with AI three months earlier; customers started arriving and bug reports piled up, but when they opened the code to fix it, nobody understood it, because even the person who produced it had never read it. In [CodeRabbit data](https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report), AI-generated code had 1.7x more major issues, and [Veracode's 2025 report](https://www.veracode.com/state-of-software-security-report) put the security vulnerability rate at 45%. Apps that ran fine in demos began to break in production.

Simon Willison, co-creator of the Django web framework and an AI tools blogger, [drew this line clearly](https://simonwillison.net/2025/May/1/not-vibe-coding/):

> "If an LLM wrote all of the code, but you reviewed and tested it, that's not vibe coding."

The real issue was never who wrote the code but where rigor remains.

Chad Fowler's "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)," introduced earlier, explains this situation well. Starting from the premise that rigor doesn't disappear but moves, Fowler lays out three principles:

- **Encode invariants as machine-enforced rules.** Leaving "this function only takes positive numbers" as a comment isn't rigor; the type system or an assertion should make the machine verify it.
- **Failures should surface immediately and clearly.** Silent errors come back later as bigger outages, so expose a failure the moment something goes wrong.
- **The engineer's work changes.** The focus moves from typing code to specifying intent and verifying results.

Vibe coding sidestepped all three principles. Rules lived in people's heads instead of in code, failures were silently buried, and engineers skipped verification. Pushed to its extreme, prompt engineering had left rigor with no place to stand. So where should rigor have moved?

---

## 4. The Context Engineering Era (Mid-2025 Onward)

### 4.1 Origin: One Week in June 2025

Back to June 2025. On June 19, Shopify CEO Tobi Lütke [wrote on X](https://x.com/tobi/status/1935533422589399127):

> "I much prefer the term 'context engineering' over 'prompt engineering'. It describes the core skill much better. The art of providing all the context for the task to be plausibly solvable by an LLM."

That one short post changed the industry's vocabulary. A week later, Karpathy [posted his agreement](https://x.com/karpathy/status/1937902205765607626):

> "Context engineering is the delicate art and science of filling the context window with just the right information for the next step."

Karpathy added that even context engineering is only a small part of a "thick layer" of new software. That "thick layer" takes concrete form eight months later under the name harness engineering.

This was more than a buzzword swap: the problem definition itself moved from "what should I say?" to "what information should I provide?"

### 4.2 LLM-as-OS: Karpathy's Operating System Metaphor

The framework that most clearly illuminates this shift is Karpathy's [LLM-as-OS metaphor](https://x.com/karpathy/status/1707437820045062561). Think of the LLM as the kernel of modern computing.

| Traditional OS Component | Role | LLM OS Equivalent | Note |
|-------------------------|------|--------------------|------|
| **Kernel** | System resource management | LLM inference engine | Central to problem-solving |
| **RAM** | Working memory | Context window | Managed in token units |
| **File System** | Persistent storage | RAG / Vector DB | Retrieve and inject only what's needed |
| **System Calls** | Hardware control | Tool Call / API | Interaction with the outside world |
| **Process Management** | Multitasking | Multi-agent orchestration | Agent collaboration and isolation |

This metaphor makes the prompt's place clear. A prompt is a single command typed into the OS; what actually drives performance is what information you load into RAM (the context window). No matter how precisely you type an `ls` command, it's useless if the file you need is on an unmounted disk.

Anthropic framed this in September 2025 in "[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)" as "the natural evolution of prompt engineering": the technique of optimizing the mix of five elements that fill the context window (system prompt, user input, conversation history, tool results, and retrieved knowledge). This is where the center of rigor moved from prompts to context.

### 4.3 Core Principles: Where Rigor Landed

Context engineering isn't about putting in as much information as possible. If it were, it would be called "context stuffing," and early on many teams did make exactly that mistake: dumping 10 documents from the RAG pipeline into the context wholesale, expanding the window when tokens ran short, and blaming the model when it still didn't work.

[Google ADK](https://developers.googleblog.com/architecting-efficient-context-aware-multi-agent-framework-for-production/)'s design philosophy makes the problem with this approach clear. Context should be a "compiled view over a richer stateful system," not a raw data dump. Loading your entire database into RAM slows the OS down in the same way.

#### Anthropic's Four Strategies: Write / Select / Compress / Isolate

![Anthropic's Context Engineering Framework — Write, Select, Compress, Isolate](https://www.anthropic.com/_next/image?url=https%3A%2F%2Fwww-cdn.anthropic.com%2Fimages%2F4zrzovbb%2Fwebsite%2Ffaa261102e46c7f090a2402a49000ffae18c5dd6-2292x1290.png&w=3840&q=75)

[Anthropic's guide](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) classifies context curation into four strategies. Say you're building a customer support agent. Here's how each strategy works:

- **Write**: Craft the system prompt in a clear, structured format: "You are a customer support agent. Refund policy is 30 days. For technical issues, create a ticket." How you structure the information matters as much as what you say.
- **Select**: When a customer asks to "cancel my order," pull only the cancellation and refund docs into the context instead of the entire FAQ. To avoid the "[Lost-in-the-Middle](https://arxiv.org/abs/2307.03172)" problem, where accuracy on information placed in the middle drops sharply as the context grows, raise the **signal-to-noise ratio** rather than the volume.
- **Compress**: After a 20-turn conversation, summarize the first 15 turns into "Customer requested refund for Product X, receipt verified, asking about shipping costs." Anthropic reports that well-designed compression keeps information retention above 80% while substantially reducing token usage.
- **Isolate**: When a customer reports a technical issue, delegate it to a diagnostic sub-agent so log analysis data doesn't flood the main conversation context.

#### Google ADK's Context Stack Architecture

[Google ADK](https://developers.googleblog.com/architecting-efficient-context-aware-multi-agent-framework-for-production/) made these principles concrete as three design rules.

1. **Separate storage from presentation.** It mirrors the split between a database's source tables and its views. The full conversation history, user information, and past tool results are stored as-is in the Session, while the tokens sent to the model API each turn form a "Working Context" assembled from only the information needed at that moment. The original stays untouched; a fresh, optimized view is generated every time.
2. **Explicit transformation pipeline.** Views aren't built by ad hoc string concatenation. Context is assembled by a reproducible pipeline that runs named stages in a defined order: "inject system prompt → select relevant history → summarize tool results → check token budget."
3. **Default scoping.** When delegating a task to a sub-agent, the agent doesn't hand over the entire conversation; it passes only the context directly related to the files involved. This is the principle of least privilege applied to context.

Following these principles, Google ADK divides the context window into two regions.

- **Stable Prefix**: Content that rarely changes, such as the system prompt, agent identity, tool definitions, and long-term summaries, goes at the front.
- **Variable Suffix**: Content that changes every turn, such as the latest user input and new tool outputs, goes at the back.

This placement matters because of the **KV-cache**.

#### KV-cache: The Production Metric That Matters

The [Manus team](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) rewrote their agent framework four times. The first version focused on prompt optimization, the second revamped the agent architecture, and the third redesigned the tool system. Only by the fourth did they conclude that the real bottleneck was context management.

The metric they called "the single most important metric" for production agents was **KV-cache hit rate**.

When you send a prompt to an LLM API, the model computes attention Keys and Values for each token. This computation is expensive, but if the prompt prefix of the current request matches the previous request, that portion can reuse cached results instead of being recomputed. On Claude Sonnet, a cache hit reduces cost by 10x. Over a 30-turn agent run, the cost difference between recomputing the system prompt every turn and using the cache is very large.

<a href="/assets/images/kv-cache-mechanism.png" class="glightbox" data-gallery="post-images" data-glightbox="title: How KV-cache works — the stable prefix determines cost">
  <img src="/assets/images/kv-cache-mechanism.png" alt="How KV-cache works — the stable prefix determines cost" />
</a>

The catch is that if even one token in the context prefix changes, every cached entry after it is invalidated. That's also why Google ADK recommends pinning the "stable prefix" at the front. In production, keeping the prefix stable matters more than continually polishing the prompt's wording. After two years of polishing prompts, teams found that in production it paid off, in both cost and latency, to leave the prompt alone.

The Manus team went further, articulating five production principles:

1. **KV-cache optimization and prefix stability come first.** Keep system prompts and tool definitions as fixed as possible.
2. **No tool-list changes mid-run.** Adding or removing tools dynamically changes the tool definitions in the prefix and breaks the cache. Instead, toggle the available tools between active and inactive states.
3. **Controlled diversity.** To keep the agent from looping by repeating the same action for the same input, vary the response format or phrasing slightly (e.g., changing JSON key order or rewording), without compromising prefix stability, to nudge the model toward different attempts.
4. **Production-first iteration.** Improving through context engineering iterates far faster than fine-tuning the model, and you can ship changes within hours.
5. **A harness independent of model swaps.** Design the context management system not to depend on a specific model, so the harness keeps working when you swap Claude for GPT or GPT for Gemini.

[HumanLayer's 12-Factor Agents](https://github.com/humanlayer/12-factor-agents) organizes production agent principles in the same spirit, inspired by Heroku's [12-Factor Apps](https://12factor.net/). The three most relevant to context engineering:

- **Acknowledge the context window's practical limits.** As the rule of thumb "past 40% full, you're in the dumb zone" puts it, once the context passes 40%, the model's instruction-following ability drops noticeably. That runs against the intuition that more information is better.
- **Use structured output instead of natural language.** Using structured formats like JSON for inter-agent communication and tool results greatly reduces parsing errors.
- **Design human-in-the-loop in from the start.** Instead of bolting on human approval later, build the points where people can step in into the architecture from the beginning.

### 4.4 Agentic Infrastructure

#### MCP: The Emerging Standard for Tool Integration

Let's start with the most foundational piece of context engineering infrastructure: **[MCP (Model Context Protocol)](https://modelcontextprotocol.io/)**. This open protocol, announced by Anthropic in November 2024, standardizes how LLMs communicate with external tools and data sources.

![MCP (Model Context Protocol) Architecture](https://mintcdn.com/mcp/bEUxYpZqie0DsluH/images/mcp-simple-diagram.png?w=1100&fit=max&auto=format&n=bEUxYpZqie0DsluH&q=85&s=341b88d6308188ab06bf05748c80a494)

Before MCP, every tool had its own integration method. Slack API, GitHub API, databases, file systems — each tool the agent needed to access required custom integration code. Like the pre-USB era, when printers, keyboards, and mice each used different ports. MCP is the USB. Build an MCP server on the tool side once, and every AI client that supports MCP (Claude, ChatGPT, Cursor, VS Code, etc.) connects the same way.

Adoption was fast. In March 2025, OpenAI integrated MCP into its Agents SDK and ChatGPT. In April, Google DeepMind announced Gemini support. In December, Anthropic donated MCP to the Linux Foundation's [Agentic AI Foundation](https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation), with Anthropic, OpenAI, Google, and Microsoft joining the governance. Within a year, it had become an industry standard, with 97M+ monthly SDK downloads and over 10,000 community servers.

MCP matters for context engineering because tool results are a core component of the context window. Standardized tool connections mean predictable result formats, which means more stable context composition. For reference, Google announced [A2A (Agent-to-Agent Protocol)](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) in April 2025 to standardize inter-agent communication as well. If MCP is the vertical axis of "agent ↔ tool," A2A is the horizontal axis of "agent ↔ agent."

#### Decomposition and Collaboration: Skills, Sub-agents, Swarms

As agents grew more complex, composing small, specialized units took hold over building a single large agent.

**Skills** are reusable capability units an agent can run. Where a tool is a single function like "call search API," a skill is a module that bundles a workflow: "search relevant documents, summarize them, present to the user." A key design here is **lazy loading**. An agent may hold dozens of skills, but loading every skill's full definition into the context up front wastes many tokens. Instead, only the skill catalog (names and one-line descriptions) sits in the stable prefix, and a skill's full definition is loaded into the variable suffix only when the agent calls that skill. Because the prefix (skill catalog) stays fixed, the KV-cache stays intact, and detailed definitions attach flexibly at the end, like tool results. Google ADK's Stable Prefix / Variable Suffix pattern applies here directly.

**Sub-agents** are subordinate agents to which a main agent delegates specific tasks. They're also the implementation of the "Isolate" strategy covered earlier. When a coding agent gets a debugging request, it hands the relevant file and error log to a debugging sub-agent. The main agent's context window stays clean.

**Swarms** are an orchestration pattern proposed in OpenAI's [experimental framework](https://github.com/openai/swarm) released in October 2024. Built around routines and handoffs, it has agents hand work to each other autonomously, with no central orchestrator. For example, a general support agent starts the conversation, then hands refund questions off to a refund specialist and technical issues to a tech support agent. This pattern later evolved into the OpenAI Agents SDK for production use.

#### Context Hub: Curing the Agent's Amnesia

Ask a coding agent to "implement payments with the Stripe API." It'll use the Stripe API it learned during training. Problem: that API might be six months out of date. Endpoints changed, new required parameters added. The code compiles but throws 404s at runtime. Karpathy compared this to anterograde amnesia — LLMs can't accumulate new information after training and operate each conversation solely on what they knew at training time.

Andrew Ng's [Context Hub](https://github.com/andrewyng/context-hub) addresses this directly. Before generating code, the agent runs a CLI command like `chub get stripe --lang python` to fetch the latest API documentation in real time and inject it into context. It follows three design principles:

- **Curated documentation.** No raw web search results. Each API has human-verified docs to reduce noise. It started with 68 API docs, and the community keeps adding more.
- **Stack-specific.** The `--lang py` or `--lang js` flag fetches only docs matching the agent's language, which reduces token waste.
- **Annotation persistence.** Notes the agent attaches to docs survive across sessions. "This endpoint has tight rate limits — use batch processing" carries over to the next session.

Context Hub is the practical evolution of RAG. Where existing RAG focused on retrieving related docs and injecting them, Context Hub systematically manages and injects verified, up-to-date docs.

#### Memory: Beyond the Session

The context window corresponds to working memory, so for agents to retain knowledge across sessions, a separate memory system is needed. External memory compensates for the limit of running on short-term memory alone in each conversation ("Agent Drift").

Typical implementations are file-based memory (CLAUDE.md, project notes), vector DBs (semantic similarity search), and structured memory (JSON state passed between sessions). Both Claude and ChatGPT have introduced cross-conversation memory features. Anthropic chose "context compaction," a strategy of progressively summarizing older conversations and injecting them into new context. In practice, this is built as a multi-stage compression pipeline that balances cost against information loss, from the cheapest step (dropping old messages entirely) to selectively compressing individual tool results, to full summarization.

### 4.5 Still Not Enough — The Context Wall

Context engineering was clear progress, but teams running agents in production soon hit three walls.

**First, the single-turn limitation.** Most context engineering techniques focus on "what to put in this API call." But agents don't finish in a single turn; they make dozens of chained decisions, execute tools, and interpret results. If at turn 15 you need a tool result from turn 3 that has already been compressed away, or if the context is well composed but the execution loop consuming it is poorly designed, the cause lies more in system design than in context.

**Second, no error recovery.** A tool call fails. The model hallucinates. Costs spike. No matter how well you compose context, handling runtime exceptions requires separate mechanisms. Production agents need cost-aware error recovery (try the free option first, then cheap, then expensive), diminishing-returns detection (stop the loop if it keeps repeating the same mistake), and circuit breakers (automatically halt when consecutive failures are detected). These are beyond the scope of context engineering.

**Third, security.** If an agent processes external input while also accessing sensitive data and modifying state, a single prompt injection (an attack that hides malicious instructions in the input) can leak internal data. Simon Willison called this the "[Lethal Trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)," covered in detail later under "The Lethal Trifecta and the Rule of Two." Context engineering covers what to put in, but not what to block.

However well you compose the context, an agent still fails if the system consuming it is poorly designed. Context was a necessary condition, not a sufficient one. It was time for rigor to move again.

---

## 5. The Harness Engineering Era (2026 Onward)

### 5.1 Origin: The Simultaneous Discovery of February 2026

In February 2026, Mitchell Hashimoto published "[My AI Adoption Journey](https://mitchellh.com/writing/my-ai-adoption-journey)," documenting his path from AI skepticism to real results. The conclusion he reached:

> **Every time the agent makes a mistake, change the system so that mistake structurally cannot recur.**

Rather than only revising the prompt's wording, you change the rules, tools, constraints, and feedback loops around the agent. The term "harness engineering" started here.

Within two weeks, [OpenAI](https://openai.com/index/harness-engineering/), [Martin Fowler and Birgitta Böckeler](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html) (ThoughtWorks principal tech consultant), and [Ethan Mollick](https://www.oneusefulthing.org/p/a-guide-to-which-ai-to-use-in-the) (Wharton professor) independently published the same conclusion. It wasn't coordinated in advance. Everyone had been hitting the same limits, and the result was a simultaneous discovery (multiple discovery).

Fowler and Böckeler summed it up in a one-line formula:

> **Agent = Model + Harness**

The harness is "everything in the agent minus the model." [Philipp Schmid](https://www.philschmid.de/agent-harness-2026) — Hugging Face tech lead — extended the OS metaphor: the model is the CPU (compute power); the harness is the operating system (context curation, tool management, permission control, error recovery). Mollick used a horse metaphor: "The harness connects the horse's power to the cart or the plow." No matter how powerful the horse, without reins, saddle, and bridle, you can't plow a field.

Simon Willison's agent definition reads in this same context: "An agent is an LLM that runs tools in a loop to achieve a goal." The key word is "loop." And the harness is what controls the loop.

### 5.2 Anatomy of the Harness: Four Quadrants

"Harness" may sound grand, but in substance it is a set of mechanisms that prevent and correct agent mistakes. Fowler and Böckeler [organized them](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html) into a 2x2 framework.

| Kind | **Feedforward (Pre-guidance)** | **Feedback (Post-correction)** |
|---|---|---|
| **Deterministic** | **Guides**: AGENTS.md, `.cursorrules`, coding conventions | **Computational**: Compilers, type checkers, linters |
| **Non-deterministic** | **System prompts/instructions**: Role definitions, behavioral constraints, few-shot examples | **Inferential**: LLM-as-judge, semantic code review |

Let's look at what failures each quadrant catches.

**Top-left: Guides (Deterministic Feedforward).** Steers the agent away from wrong directions from the start. Put "use Vanilla JS, not React" in an `AGENTS.md` file, and the agent consults it when generating code. Cursor's `.cursorrules`, which holds project-specific rules like "this project uses Tailwind CSS" or "always declare types explicitly," also belongs here. It costs almost nothing, but it has no enforcement, so the agent can ignore it.

**Top-right: Computational Feedback (Deterministic Feedback).** Mechanically catches what slips past the guides. Compiler errors, linter warnings, type checkers, and static analysis belong here. When the agent writes bad code, it receives the compile error and fixes the code itself. This is the layer the OpenAI Codex team emphasized most: custom linters enforce architectural rules in place of human reviewers.

**Bottom-left: System Prompts (Non-deterministic Feedforward).** Handles nuance that is hard to write down as deterministic rules: behavioral guidelines such as "be polite to users," "ask for confirmation when uncertain," and "always get approval for security-sensitive operations."

**Bottom-right: Inferential Feedback (Non-deterministic Feedback).** Catches code that compiles but is semantically wrong. Another LLM reviews the code or evaluates output quality; Anthropic's Evaluator agent is the representative example.

Production harnesses combine these four quadrants in layers to build defense in depth. As the 12-Factor Agents discussed earlier put it, "Most 'AI agents' that succeed in production aren't magical autonomous beings — they're well-designed traditional software with LLM capabilities inserted at key points."

### 5.3 In Practice: Three Case Studies

Let's look at three cases where teams and the community put harness engineering into practice.

**Anthropic's 3-Agent Architecture.** While experimenting with long-running agents, the Anthropic team kept running into the same problem. Give an agent a web app to build, and 30 minutes later you get something that runs, but buttons overlap, APIs return wrong data, and the agent still reports "Done." In March 2026, "[Harness Design for Long-Running Application Development](https://www.anthropic.com/engineering/harness-design-long-running-apps)" revealed a simple cause: **agents cannot accurately evaluate their own work.** It's the same reason a student can't grade their own exam.

So, borrowing the idea from GANs (Generative Adversarial Networks), in which a generator and a discriminator compete to improve quality, they split the agent into three.

![Anthropic's 3-agent harness architecture — Planner, Generator, Evaluator in a GAN-style feedback loop](https://cdn.sanity.io/images/4zrzovbb/website/3bde53c9578d74f6e05c3e515e20b910c5a8c20a-4584x4584.png)

- **Planner**: Expands a short prompt into a detailed product spec. Based on the observation that over-specifying implementation details lets one wrong decision snowball into cascading errors, it focuses on high-level design and scope.
- **Generator**: Implements one feature at a time on a React, Vite, FastAPI, and SQLite stack, self-checks each sprint, then hands off to QA. Working in sprints means the context is reset periodically.
- **Evaluator**: Runs E2E tests with Playwright (a browser automation framework). It grades UI functionality, API endpoints, and database state against criteria for product depth, functionality, visual design, and code quality, and sends the work back to the Generator with specific feedback when it falls short.

The cost: compared with a solo run (20 minutes, \$9), the full harness took 6 hours and \$200, 22x more. But the gap in output quality is large, and the setup moves the cost of humans fixing things after the fact into the cost of the system verifying beforehand.

**The OpenAI Codex Experiment.** The scale of the experiment OpenAI described in "[Harness Engineering](https://openai.com/index/harness-engineering/)" is striking. Over five months, an engineering team that grew from 3 to 7 wrote not a single line of code by hand while generating about 1 million lines of code and about 1,500 PRs. That was roughly 10x faster than manual development.

Instead of writing code themselves, the engineers focused on **designing an environment in which code is reliably generated**. The team built three mechanisms.

1. **Systematize repository knowledge.** When the team traced why the agent kept repeating the same mistakes, they found that architecture decisions agreed on in Slack and design principles that lived only in senior developers' heads were invisible to the agent. The team documented every principle and design decision as markdown and code inside the repository, on the principle that "knowledge invisible to the agent doesn't exist."
2. **Mechanical enforcement.** Writing rules down in documents didn't stop the agent from skipping them. Custom linters and structural tests enforced the architectural rules, so the agent fixed its own code to pass the linter. Manual human review was replaced with mechanical verification.
3. **Progressive disclosure.** When the team injected massive documentation all at once early on, the agent couldn't find what it needed in the noise. Instead of dumping a 1,000-page manual on it, the team gave the agent a map and let it find the documents it needed on its own.

![OpenAI Codex harness observability stack — tracking and controlling the entire agent execution](https://images.ctfassets.net/kftzwdyauwt9/4Xr18TZ5G4Bh8zIgsTFIVK/f7ae689ddd8c31664e39d809b0973425/OAI_Harness_engineering_Giving_Codex_a_full_observability_stack_desktop-light__1_.svg)

These three distill to one sentence: **When the agent makes a mistake, don't blame the agent — improve the harness.** The exact same conclusion as Hashimoto.

**The Ralph Pattern: Agents That Run Overnight.** Where the first two cases showed harness design at companies, [Ralph](https://github.com/snarktank/ralph), which came from the community, showed how to run an agent autonomously on top of a harness. In this pattern, proposed by Geoffrey Huntley, you write a PRD (Product Requirements Document) and run an AI coding tool such as Claude Code or Amp in a loop until every PRD item is done.

The notable part is context management. Each iteration restarts the agent with a clean context, which prevents context pollution and bloat. Work state lives instead in the file system: git history, `progress.txt`, and `prd.json`.

The more of the verification is automated (compile, test, lint), the more stable Ralph's autonomous runs become. In Fowler's 2x2, the "Computational Feedback" quadrant is central. Within two months of its release, it passed 12,000 GitHub stars and became the representative community example of harness engineering, with an agent that keeps working while the developer is away.

### 5.4 Security: The Lethal Trifecta and the Rule of Two

In harness engineering, security is a required element, and Willison's "[Lethal Trifecta](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)" serves as the reference framework.

![Lethal Trifecta — when all three coexist, a security incident is inevitable](https://www.promptfoo.dev/img/blog/lethal-trifecta/lethal-trifecta-venn.png)

When an agent has all three of the following at once, the risk of a security incident rises sharply:

1. **Processes untrusted input** (external web, email, user input)
2. **Accesses sensitive systems/data** (PII, internal APIs, databases)
3. **Can modify state** (send emails, delete files, make API calls)

[Meta AI's "Rule of Two"](https://ai.meta.com/blog/practical-ai-agent-security/) borrows a concept from Chromium browser's security policy to turn this into a practical rule. Allow the agent at most two of these three conditions at once; if all three are needed, require human approval (human-in-the-loop).

There are three concrete combinations.

- If reading external data (1) and processing sensitive info (2) are both allowed, block state modification (3) and always require human approval.
- If reading external data (1) and modifying state (3) are needed, block sensitive data access (2) and run only in a sandbox.
- If processing sensitive info (2) and modifying state (3) are used together, block external input (1) and process internal data only.

These guardrails aren't constraints that cut features; they're required to keep production reliable. An agent without a harness may look convincing in demos, but in production it can lead to serious security incidents.

---

## 6. Autopsy Report Across Three Eras

### 6.1 Comparative Overview

| Dimension | Prompt Engineering | Context Engineering | Harness Engineering |
|-----------|-------------------|-------------------|-------------------|
| **Era** | 2022-2024 | 2025 | 2026 onward |
| **Core Question** | "What should I say?" | "What info should I provide?" | "What system should I build?" |
| **Metaphor** | Writing an email | Managing an inbox | Designing the email system |
| **OS Analogy** | A single command | RAM management | The entire operating system |
| **Key Metric** | Response quality (subjective) | KV-cache hit rate | Task completion rate, cost/task |
| **Failure Mode** | Blind prompting, non-determinism | Context pollution, Lost-in-the-Middle | Orchestration bugs, security incidents |
| **Where Rigor Lives** | Prompt text | Context window composition | Entire system architecture |
| **Representative Tools** | ChatGPT, early Copilot | Cursor Composer, RAG pipelines | Claude Code, Copilot Coding Agent |
| **Required Skills** | Language sense + domain knowledge | Information architecture | System design + security |

### 6.2 Lessons: The Migration Path of Rigor

Read this table vertically and you see a technology history. Read it horizontally and you see each era's limitations. But the most important pattern runs along the diagonal — **each era doesn't replace its predecessor; it subsumes it.**

Harness engineering contains context engineering, which in turn contains prompt engineering. A good harness still needs good context, and good context still needs clear prompts. You often see claims that "prompt engineering is over," but in practice it hasn't disappeared; it became a submodule of a larger system.

Fowler and Böckeler [emphasized one more condition](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html): the harness should be **easy to rip out (rippable)**. As models improve, much of the compensating logic built into the harness becomes unnecessary. When Claude 5.0 ships, half the error-recovery logic built for Claude 4.5 may become dead weight. So in harness design, what you make easy to remove matters as much as what you add. Over-engineering gets in the way when the model is updated.

### 6.3 Outlook: Rigor's Next Stop

If the trend of the past four years continues, rigor will move once more. Several directions are already emerging.

**Guardian Agents.** An agent is about to deploy code, and another agent steps in in real time: "this change falls outside regulatory compliance." Anthropic's Evaluator is an early form of this, and it is likely to split off into an independent infrastructure layer before long. Rigor is moving from execution to supervision.

**Evaluation Engineering.** The phrase "behavior beats benchmarks" is now widely used. What matters more than MMLU scores is how often agents complete real-world tasks and how reliably they recover from failure. Especially hard are **non-verifiable rewards**. A machine can judge whether code compiles, but "does this prose read well?" or "is this design polished?" is hard to score with rules. LLM-as-judge (one LLM evaluating another's output) is used as an alternative, but evaluator bias remains an open problem. "How to evaluate" has itself become an engineering discipline. In fact, this post went through the same loop: an evaluation agent scored it against 8 criteria and triggered a rewrite from its feedback whenever a draft scored below 80.

**Knowledge Engines.** Current context engineering focuses on "what to put in this turn." But real software projects carry context that the code alone doesn't reveal. Knowledge such as "Why did we choose this architecture?", "Why did we roll back what we tried six months ago?", and "What is the original design intent of this module?" doesn't survive directly in the code, yet it is essential for deciding on changes.

Knowledge engines aim to fill this gap. Going beyond vector search, which finds code similar to the current code, they combine **code graphs** (function call relationships and dependency structures), **commit history** (why the code changed), and **memory systems** (lessons accumulated in past sessions). If Andrew Ng's Context Hub solved one axis, the latest API docs, knowledge engines give the agent the project's entire history and design intent, making context-aware changes possible rather than simple edits.

Willison is already systematizing these techniques under the name "[Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/)." Scattered practices are being established as an engineering discipline. Just as "prompt engineering" became a familiar term in 2023, "harness engineering" will be an everyday word by around 2027, and by then yet another name will appear.

In 2023, Karpathy said "the hottest new programming language is English." Three years later, the most important engineering work in practice goes beyond English to context window structure, agent loop state machines, and layered security guardrails. Natural language instructions still matter, but they are now one component of the system, not the whole system.

Chad Fowler's insight sums up this post's conclusion well. Rigor doesn't disappear; it moves closer to feedback and to reality. The level of abstraction keeps rising, from writing code yourself, to curating context, to designing the environment in which agents operate.

The important question isn't whether rigor moves; that much is already confirmed. What counts this time is how quickly we notice the move and change our systems.

---

## References

1. Mitchell Hashimoto, "[My AI Adoption Journey](https://mitchellh.com/writing/my-ai-adoption-journey)", 2026.02
2. Andrej Karpathy, "[Software in the Age of AI](https://www.latent.space/p/s3)" (YC Keynote), 2025.06
3. Andrej Karpathy, "[Context Engineering](https://x.com/karpathy/status/1937902205765607626)" (X post), 2025.06.25
4. Andrew Ng, "[4 Agentic Design Patterns](https://www.deeplearning.ai/the-batch/how-agents-can-improve-llm-performance/)" (Sequoia AI Ascent + The Batch), 2024.03
5. Simon Willison, "[Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/)", 2026.02
6. Simon Willison, "[The Lethal Trifecta for AI Agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)", 2025.06
7. Martin Fowler (Birgitta Böckeler), "[Harness Engineering](https://martinfowler.com/articles/exploring-gen-ai/harness-engineering.html)", 2026.02
8. Philipp Schmid, "[The Importance of Agent Harness in 2026](https://www.philschmid.de/agent-harness-2026)", 2026.01
9. Ethan Mollick, "[Models, Apps, and Harnesses](https://www.oneusefulthing.org/p/a-guide-to-which-ai-to-use-in-the)", 2026.02
10. Tobi Lütke, "[Context Engineering](https://x.com/tobi/status/1935533422589399127)" (X post), 2025.06.19
11. Chad Fowler, "[Relocating Rigor](https://www.honeycomb.io/blog/production-is-where-the-rigor-goes)", 2026.01
12. Anthropic, "[Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)", 2024.12
13. Anthropic, "[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)", 2025.09
14. Anthropic, "[Harness Design for Long-Running Application Development](https://www.anthropic.com/engineering/harness-design-long-running-apps)", 2026.03
15. OpenAI, "[Harness Engineering: Leveraging Codex in an Agent-First World](https://openai.com/index/harness-engineering/)", 2026.02
16. Google, "[Architecting Efficient Context-Aware Multi-Agent Framework](https://developers.googleblog.com/architecting-efficient-context-aware-multi-agent-framework-for-production/)", 2025.12
17. Manus, "[Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)", 2025
18. HumanLayer, "[12-Factor Agents](https://github.com/humanlayer/12-factor-agents)", 2025
19. Meta AI, "[Agents Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/)", 2025
20. Andrew Ng, "[Context Hub](https://github.com/andrewyng/context-hub)", 2026.03
21. Wei et al., "[Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903)", 2022
22. Yao et al., "[ReAct: Synergizing Reasoning and Acting in LLMs](https://arxiv.org/abs/2210.03629)", 2022
23. Yao et al., "[Tree of Thoughts](https://arxiv.org/abs/2305.10601)", 2023
24. Madaan et al., "[Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)", 2023
25. Shinn et al., "[Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)", 2023
26. Epsilla, "[The Third Evolution: From Prompt to Context to Harness Engineering](https://www.epsilla.com/blogs/harness-engineering-evolution-prompt-context-autonomous-agents)", 2026
27. CodeRabbit, "[State of AI vs Human Code Generation Report](https://www.coderabbit.ai/blog/state-of-ai-vs-human-code-generation-report)", 2025
28. Fast Company, "[The Vibe Coding Hangover](https://www.fastcompany.com/91398622/the-vibe-coding-hangover-is-upon-us)", 2025.09
29. Collins Dictionary, "[Word of the Year 2025: Vibe Coding](https://blog.collinsdictionary.com/language-lovers/collins-word-of-the-year-2025-ai-meets-authenticity-as-society-shifts/)", 2025
30. Veracode, "[State of Software Security 2025](https://www.veracode.com/state-of-software-security-report)", 2025
31. GitHub, "[Octoverse 2024](https://github.blog/news-insights/octoverse/octoverse-2024/)", 2024
32. Cursor, "[Series D Announcement](https://cursor.com/blog/series-d)", 2025.11
33. Fortune, "[Cursor at a Crossroads](https://fortune.com/2026/03/21/cursor-ceo-michael-truell-ai-coding-claude-anthropic-venture-capital/)", 2026.03
34. sshh, "[How Cursor AI IDE Works](https://blog.sshh.io/p/how-cursor-ai-ide-works)", 2025
35. Anthropic, "[Model Context Protocol](https://modelcontextprotocol.io/)", 2024.11
36. Google, "[Announcing the Agent2Agent Protocol (A2A)](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/)", 2025.04
37. OpenAI, "[Swarm: Multi-Agent Orchestration Framework](https://github.com/openai/swarm)", 2024.10
38. Geoffrey Huntley, "[Ralph: Autonomous AI Agent Loop](https://github.com/snarktank/ralph)", 2026
39. Mitchell Hashimoto, "[Prompt Engineering vs. Blind Prompting](https://mitchellh.com/writing/prompt-engineering-vs-blind-prompting)", 2025
40. Andrej Karpathy, "[Vibe Coding](https://x.com/karpathy/status/1886192184808149383)" (X post), 2025.02.02
41. Simon Willison, "[Not all AI-assisted programming is vibe coding](https://simonwillison.net/2025/May/1/not-vibe-coding/)", 2025.05.01
42. Andrej Karpathy, "[LLM OS](https://x.com/karpathy/status/1707437820045062561)" (X post), 2023.09.28
43. Liu et al., "[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)", 2023
44. Heroku, "[The Twelve-Factor App](https://12factor.net/)", 2011
45. Anthropic, "[Donating the Model Context Protocol and establishing the Agentic AI Foundation](https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation)", 2025.12
