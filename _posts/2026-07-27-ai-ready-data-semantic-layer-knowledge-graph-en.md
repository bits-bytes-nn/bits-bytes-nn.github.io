---
layout: post
title: "Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: Theory and Methods for Giving Agents Business Meaning (Part 1)"
seo_title: "Ontology, Knowledge Graphs, GraphRAG & Semantic Layers (Part 1)"
description: >-
  A clear, step-by-step guide to ontology, knowledge graphs, GraphRAG and semantic layers through
  an auto-insurance example, organized by two criteria: verification and the stochastic boundary.
date: 2026-07-27 11:59:59
modified: 2026-12-16
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Ontology", "Knowledge-Graph", "GraphRAG", "Semantic-Layer", "Retrieval-Augmented-Generation", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: en
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*Disclosure: I work at AWS (Amazon Web Services). The interpretations and assessments here are my own, not an official AWS position. This post was first published in July 2026 and fully revised in December 2026; AWS implementations are covered in [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean).*

## TL;DR

- When AI agents fail on enterprise data, the bottleneck is rarely model intelligence; it is missing business meaning. A database schema lists tables and columns, not what code values mean or which join path matches finance's definition.
- Four concepts often lumped together actually play distinct roles. An ontology is a formal dictionary and logical rulebook; a knowledge graph is a network of entities and relationships; a semantic layer is a governed calculator that compiles metrics and joins into SQL; and GraphRAG is a retrieval method that uses a graph built from documents to find supporting passages.
- Two practical questions clarify almost every architecture choice. First, has a human or an executable check verified the knowledge? Second, where does the stochastic boundary—the last point where an LLM's judgment can change the output—sit at build time and at query time, and how wide is the LLM's freedom at that point?
- Whenever you need exact numbers or complete lists, let a deterministic engine compute over a verified model (semantic layer or mapped knowledge graph) and limit the LLM to picking concepts. Use GraphRAG for relationships hidden only inside text or for corpus-wide summaries, and narrow the document set with structured filters first.
- The ontology language OWL assumes an open world ("unrecorded means unknown"), so it does not flag missing or duplicate links as errors. Closed-world integrity checks belong to SHACL, and LLM-drafted ontologies or semantic models become verified knowledge only after passing both automated checks and human review.

*Reading guide: If you are new to these four layers, read sections 1–2 for the plain-language map and two criteria, "A semantic layer for unstructured data" in section 5, the structured-query comparison table and "Five mechanisms that protect accuracy" in section 6, and section 9 for the hybrid design guide and takeaways. You can return to description-logic notation, virtual knowledge graph SQL rewriting, and GraphRAG equations whenever you want to inspect the underlying mechanics.*

## 1. Why these four concepts belong in the same conversation

Hand an LLM your company's database schema and ask, "What was our total paid claim amount by region last quarter?" You will usually get syntactically valid SQL—and a number that does not match finance's report. The model did not forget SQL. The schema simply never told it what your business means by "paid claim", "region", or "last quarter".

Ontology, knowledge graphs, GraphRAG and semantic layers keep showing up together in agent architecture discussions because each tackles a different slice of that missing meaning. Let us start with a concrete auto-insurance example so the problem and the four layers feel tangible from the first page.

### Why schema-only agents stumble: our running insurance example

Throughout this post we use a fictional auto insurer. All tables, rows, policy clauses, adjuster notes and query outputs are synthetic data created for illustration and are not marked again. The structured database has eight tables.

| Table | Key columns | One row represents |
|---|---|---|
| `customer` | `customer_id`, `customer_name`, `birth_year`, `region`, `segment` | One customer |
| `agent` | `agent_id`, `agent_name`, `branch_region` | One sales agency |
| `repair_shop` | `shop_id`, `shop_name`, `region` | One repair shop |
| `adjuster` | `adjuster_id`, `adjuster_name`, `team` | One claims adjuster |
| `policy` | `policy_id`, `customer_id`, `agent_id`, `product`, `start_date`, `end_date`, `annual_premium` | One insurance policy |
| `coverage` | `coverage_id`, `policy_id`, `coverage_type`, `limit_amount`, `deductible` | One coverage on a policy |
| `claim` | `claim_id`, `policy_id`, `coverage_id`, `loss_date`, `report_date`, `loss_region`, `shop_id`, `adjuster_id`, `status`, `fraud_suspect`, `claimed_amount` | One claim |
| `payment` | `payment_id`, `claim_id`, `paid_date`, `paid_amount` | One claim payout |

Alongside the tables sit three kinds of unstructured documents: the standard policy terms (Articles 1–5), adjuster notes, and accident reports. Article 4 lists four exclusions not covered by the policy: intentional acts, unlicensed driving, racing or test driving, and losses outside the policy period. In addition, some claims leave `shop_id` empty in the table, recording the repair shop only inside an adjuster note such as: *"The insured stated that the tow driver directed the vehicle to Daeseong Motors Branch 7 (S07)."*

Now imagine an agent given only those eight DDL (`CREATE TABLE`) statements and asked for "total paid claim amount by region last quarter." It immediately faces four undocumented forks.

1. **Which amount column?** Is "paid claim amount" the sum of `payment.paid_amount` or `claim.claimed_amount`?
2. **Which region column?** Accident region (`claim.loss_region`), customer residence (`customer.region`), repair shop region (`repair_shop.region`), and agency region (`agent.branch_region`) all look plausible.
3. **Which date defines a quarter?** Splitting quarters by payout date (`payment.paid_date`) vs. loss date (`claim.loss_date`) changes every claim near a quarter boundary.
4. **Which status values count?** Whether `claim.status` values (`paid`, `in_review`, `denied`) should be filtered is a business policy, not a schema fact.

Real business questions also go beyond numeric rollups. We can group them into four types, each with a different definition of a "right answer."

| Type | Insurance example question | What a right answer requires |
|---|---|---|
| **Aggregation** | Q1. Total paid claim amount by region last quarter? | Exact numbers counting every qualifying row under the agreed definition |
| **Relationship** | Q2. Other claims sharing both the same repair shop and adjuster as `CL00044`, within 365 days (before or after) of its `report_date`? | A complete, non-missing set of qualifying claims |
| **Rule judgment** | Q3. Is this accident covered under the standard policy terms? | A judgment backed by specific policy clauses and factual evidence |
| **Global summary** | Q4. What recurring fraud patterns appear in suspected fraud claims this year? | A synthesis of patterns scattered across many notes |

Notice how different these four questions are. Q1 can be checked directly against finance's ledger. Q4 has no predefined answer list until someone reads the notes to discover what patterns even exist; only after a person approves a pattern taxonomy can you count cases per pattern, and those counts still depend on labeling accuracy. Q2 and Q3 sit in between: Q2 is exact for links stored in tables but must read notes for missing `shop_id` rows, while Q3 mixes deterministic checks (dates) with clause interpretation.

### Distinguishing the four concepts in one table

Before diving into standards or papers, here is what each layer (plus the catalog and glossary underneath them) actually does in our insurance example.

| Concept | Everyday analogy | What it actually does | Role in the insurance example |
|---|---|---|---|
| **Ontology** | Business dictionary + logic rulebook | Formally defines business concepts (classes), relationships (properties) and logical rules (axioms) | Defines "every claim belongs to a policy" and "the holder of a claim's policy is the claimant" |
| **Knowledge Graph** | Network of facts tied with string | Stores actual entities (nodes) and their links (edges) as a queryable graph | Connects `Claim CL00044` -> (`repairedAt`) -> `Shop S07` and (`handledBy`) -> `Adjuster AJ03` |
| **Semantic Layer** | Governed metric calculator | Declares metrics, dimensions and join paths over warehouse tables and compiles requests into deterministic SQL | Locks "total paid claims = `SUM(payment.paid_amount)` by `claim.loss_region`" in code |
| **GraphRAG** | Document retrieval with a graph guide | Builds an entity-relation graph (or summary tree) from documents via an LLM and uses it to retrieve evidence passages | Surfaces recurring fraud schemes or hidden links across 1,000 adjuster notes |
| **Catalog & Glossary** | Library index + synonym dictionary | Tracks where tables live, who owns them, and which business terms map to which columns | Ties "paid claims", "claim payouts" and `paid_amount` to the same column |

One distinction matters throughout this entire post: there are two fundamentally different kinds of knowledge graph. A mapped knowledge graph translates database rows through human-reviewed mapping rules, whereas an extracted knowledge graph asks an LLM to extract entities and edges from text (the substrate of most GraphRAG methods). Both are called "knowledge graphs", yet their accuracy, determinism and verification methods could not be more different.

### Empirical evidence: how often schema-only LLMs fail on real enterprise data

It is tempting to assume that frontier models can simply read a schema and write accurate SQL. Three years of empirical benchmarks show otherwise.

#### 1) 16.7% vs. 54.2%: business rules hidden inside mapping files

Researchers at data.world tested this exact property-and-casualty insurance domain in 2023 ([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). Using 13 tables from the Object Management Group (OMG) P&C standard model and 43 questions spanning simple lookups vs. metrics and small (<=4 tables) vs. large (>=5 tables) schemas, they compared two zero-shot GPT-4 setups:
- **SQL path:** Give GPT-4 the table DDLs and ask for SQL.
- **Knowledge graph (SPARQL) path:** Give GPT-4 an OWL ontology (class/property names and domain/range declarations) and ask for SPARQL, executed via data.world's virtualization engine that rewrites SPARQL to SQL.

Execution accuracy was 16.7% for SQL vs. 54.2% for SPARQL. On questions requiring five or more tables, SQL scored 0%, while SPARQL scored 35.7% on simple lookups and 38.5% on metrics and aggregations.

Why the huge gap? Almost all the real business logic lived inside the virtualization engine's R2RML mapping file (a W3C standard for mapping relational tables to RDF, Resource Description Framework, graphs). Look at how the benchmark defined an `Agent`: it was not a standalone table, but rows in `agreement_party_role` filtered by role code `'AG'`.

```turtle
# Excerpt from Sequeda et al. (2023) appendix R2RML mapping
# Maps SQL rows where party_role_code = 'AG' to the Agent class.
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

The SPARQL model only had to pick the class name `Agent`, and the engine injected the join and `party_role_code = 'AG'` filter automatically (17 such SQL mappings existed in total). The SQL model never saw `'AG'` in the DDL and had to guess. Because the paper did not include an ablation giving those same mapping definitions to the SQL prompt, this result is best read not as "SPARQL beats SQL", but as the payoff of encoding business meaning upfront.

In a 2024 follow-up on the same benchmark, the team added a deterministic ontology validator (OBQC, Ontology-Based Query Check) and up to three LLM repair retries, returning "I don't know" instead of running queries that still failed validation ([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). Accuracy rose to 72.55% (8% abstention, 19.44% wrong). Importantly, their unvalidated first-try baseline in 2024 was 42.88% (not 54.2%), showing that even identical zero-shot GPT-4 setups can swing by over 11 percentage points across runs.

#### 2) Around 10% on real enterprise warehouses: BEAVER and noisy public benchmarks

Thirteen tiny tables are still much simpler than a real warehouse. BEAVER v3 (May 2026, by MIT, Harvard, TU Munich, Intel and AWS AI) collected 9,128 question–SQL pairs (254 from real logs/reports plus expert-verified synthetic templates) across three real private enterprise warehouses averaging 101.5 tables per database ([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)).
- A GPT-5.2 agent reached just 10.8% execution accuracy, and the best end-to-end system (ReFoRCE + Claude 4.5 Sonnet) reached 11.4%, even though the same method scored 62.9% on public Spider 2.0.
- Even when given gold hints for tables, join keys, columns, domain knowledge and decomposition, GPT-5.2 reached only 30.1%.
- Breaking down ReFoRCE's subtask scores, join-key discovery (35.5%) and domain knowledge (20.4%) lagged far behind table (70.1%) and column (61.6%) selection because enterprise join relationships are frequently implicit. (All methods also operated on embedding-retrieved table subsets rather than full schemas.)

Public leaderboard scores can also mislead. A CIDR 2026 audit by UIUC found annotation errors in 52.8% of BIRD Mini-Dev problems and 66.1% of 121 public-gold Spider 2.0-Snow questions—often because human annotators themselves misunderstood domain rules ([Jin et al., 2026](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf)). Fixing 100 BIRD Dev questions shuffled the top five agents by up to three ranks.

Even selecting the right tables before writing SQL requires rich metadata. Google's Metadata Reasoner (v3, Oct 2026) lets an agent query lineage, quality metrics, usage patterns, glossaries and ontologies to narrow candidate tables, achieving 88.63% F1 on KramaBench—10.73 points above Agentic SQL ([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)).

#### 3) What "AI-ready data" actually means

Gartner's widely cited 2025 definition states that AI-ready data must represent its intended use case, capture relevant patterns and anomalies, and prove readiness via metadata ([Gartner, 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)); in May 2026 Gartner sharpened the focus to semantics, noting that schema-only models lack business context for agentic AI ([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)). (Their headline "60% project abandonment" and ROI percentages are forecasts, not measurements.)

Open standards already exist to attach that metadata: ODCS (Open Data Contract Standard) for data-contract quality rules ([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)), OpenLineage for execution lineage ([OpenLineage](https://openlineage.io/docs/spec/object-model/)), and Data Mesh's data product principles ([Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html)). Informal labels like analytics-ready, ML-ready and AI-ready simply trace where business context lives—in an analyst's head, in feature definitions, or next to the data in machine-readable form. In this post, AI-ready data means data whose business meaning for a defined set of questions is encoded in machine-readable form alongside the data and verified.

## 2. Two criteria for choosing an architecture: verification and the stochastic boundary

Rather than memorizing vendor labels, you can classify every semantic component using just two questions:
1. **Verification:** Has a person or an executable check verified this knowledge, or are we trusting raw LLM extraction?
2. **Stochastic boundary:** Where does the LLM's last output-changing judgment end (at build time and at query time) and how wide is the choice space at that point?

### Seeing the two criteria in action on Q1

Compare two ways to answer Q1 ("total paid claim amount by region last quarter"):
- **Approach 1 (DDL-only text-to-SQL):** The LLM writes the entire SQL query. Which amount column, which region, how `payment` joins `claim`, and which statuses to filter are all LLM decisions. The database merely executes whatever SQL arrives.
- **Approach 2 (Semantic layer):** The data team pre-defines and verifies `total_paid_amount` (`SUM(payment.paid_amount)`), `claim__loss_region` (`claim.loss_region`), and their join path in code. At query time, the LLM picks only the metric and dimension names from a managed catalog, and the engine deterministically compiles the SQL. (If the tool supports named relative periods like `last quarter`, even the date filter becomes a name lookup; otherwise the LLM writes the date range.)

In text-to-SQL, the LLM stops deciding only after the SQL is finished. In a semantic layer, it stops before SQL is even generated. Even if an LLM writes a friendly prose summary of the seven returned rows, returning the rows alongside the prose and programmatically checking every number against the rows keeps the boundary firmly before SQL compilation.

### Criterion 1: verified knowledge vs. unverified extraction

Verified knowledge is either attested as true by a domain owner or checked by an executable test over actual data (such as comparing `loss_date` against `policy.start_date` and `end_date`). Unverified extraction is LLM output fed directly into querying without human review. Notice that who drafted it does not matter: an LLM draft becomes verified knowledge once a human reviews and approves it. By contrast, a schema/shape check (like SHACL) only checks structural completeness—an LLM-extracted "driver unlicensed" fact with a citation link still remains unverified until someone checks the source note.

The payoff is measurable. In OntologyBench (Dec 2026, HKUST & HKBU), giving coding agents a human-verified YAML semantic model boosted accuracy by 8.2 to 13.2 points over raw data alone, whereas letting agents build and use their own unverified models produced no statistically significant gain ([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). (The verified models were drafted with awareness of the benchmark questions, so part of the lift also reflects information coverage.)

### Criterion 2: the stochastic boundary (build time and query time)

The stochastic boundary is the last point at which an LLM's probabilistic judgment can alter the result (numbers, lists, verdicts, or citations). Everything downstream of that boundary is deterministic code—or a recorded human approval whose artifact is frozen and versioned.

We track this boundary at two separate stages:
- **Build-time boundary:** The last point where an LLM shapes the knowledge artifact. It tells you whether rebuilding from updated data reproduces the exact same graph or model.
- **Query-time boundary:** The last point where an LLM shapes the answer. It tells you whether re-running a question reproduces the same answer and where to start debugging when an answer is wrong.

Equally important is the width of the LLM's decision at that boundary. Both OBDA (Ontology-Based Data Access: LLM writes SPARQL -> engine compiles SQL) and a semantic layer place the boundary before SQL generation, yet OBDA lets the LLM write free-form joins and filters whereas a semantic layer restricts it to picking names from a governed list. For the same boundary position, a narrower choice space reduces errors and simplifies debugging. (Keep in mind that later benchmarks compare full systems rather than isolating choice-space width on its own.)

At build time, the same spectrum appears: generating mappings purely from foreign keys via W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/) has no build-time boundary (100% reproducible, though blind to code values like `'AG'`); having an LLM draft a model that a steward approves places the boundary before review; loading raw LLM-extracted triples straight into a graph leaves the boundary at the very end of the build (re-running on the same note may emit different predicates). Completeness—whether all relevant facts made it into the graph—must be measured separately against the source.

Verification and build-time LLM involvement are completely independent:

| LLM judgment at build time | Verified | Unverified |
|---|---|---|
| **None** | R2RML mapping generated from keys and reviewed by a human | Regex-parsed adjuster note headers (`policy`, `loss_date`, `adjuster`) loaded without review |
| **Present** | Catalog column descriptions drafted by an LLM and approved by a steward (boundary before review) | Triples extracted from notes by an LLM and loaded directly (boundary at end of build) |

In short, verification decides whether you can trust a result; boundary position and choice width decide whether you can reproduce it and pinpoint failures.

Even retrieval algorithms become transparent through this lens. HippoRAG ([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831)) ranks passages using Personalized PageRank (PPR), which is completely deterministic math. Yet the underlying graph was built by an LLM running OpenIE (Open Information Extraction, with the build-time boundary after OpenIE and before deterministic synonym edges), and the LLM also extracts query entities and writes the final answer (query-time boundary after the answer). That is why section 7 compares GraphRAG methods by how many LLM judgments occur during retrieval.

Related terminology is emerging in recent preprints: Srinivasan (2026) calls the handoff from LLM output to system action the *stochastic-deterministic boundary (SDB)* ([Srinivasan, 2026](https://arxiv.org/abs/2605.20173)), and SPC (the bounded Semantic Planning and deterministic Compilation framework, Aug 2026) uses *stochastic boundary* ([Ai, 2026](https://arxiv.org/abs/2608.16663)). Here we apply the same lens consistently to both build time and query time.

### Placing all four components on one map (Path A vs. Path B)

Plotting our four components by verification (vertical) and data structure (horizontal: structured vs. unstructured) produces the architecture map below. We call deterministic execution over verified models Path A (Structured Data Querying)—with A-1 denoting OBDA—and graph-assisted document retrieval Path B (Graph Retrieval).

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Map of all components by verification, data type (structured vs. unstructured), and build-time / query-time stochastic boundaries. Path A is structured querying (A-1 = OBDA over mappings) and Path B is graph retrieval. Unstructured Q2 note links are extracted per note—by rule when a code is present, by LLM otherwise—and queried via A-1 with provenance. Q4's query-time boundary sits after note labeling">
  <img src="/assets/images/ai-ready-map.png" alt="2x2 map with Verified vs Unverified vertically and Structured vs Unstructured horizontally. Semantic layers and mapped knowledge graphs sit in Verified-Structured; document-extracted knowledge graphs sit in Unverified-Unstructured; ontologies span the Verified top row; catalogs and glossaries span the verification boundary. Each component shows its build-time and query-time boundaries and matching questions (Q1-Q4)." />
</a>

Three takeaways jump straight off the map:
1. **Knowledge graphs sit in opposite corners.** Mapped graphs sit alongside semantic layers in the verified-structured corner; extracted graphs (GraphRAG) sit in the unverified-unstructured corner. Reviewing every extracted triple moves it upward, but review effort scales with document volume.
2. **Ontologies bridge structured and unstructured data at the top.** Mapping a question to claim `CL00044` can involve an LLM, after which formal rule checks run deterministically—while interpretive clauses (intent, racing) still require human judgment backed by retrieved passages.
3. **Most real questions blend Path A and Path B.** When extracted note links join a Path A query (Q2), they carry explicit provenance tags as unverified facts; when summarizing fraud patterns (Q4), Path A filters the exact population first and Path B analyzes only those filtered notes.

### Ontology vs. semantic layer: open world vs. closed world

Practitioners frequently ask how an ontology differs from a semantic layer when both declare business entities and relationships. The cleanest answer is open-world conceptual model vs. closed-world calculation model.

- **Open-World Assumption (OWL):** Absence of a fact means "unknown", not "false" ([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)). Declaring "every claim has exactly one policy" does not raise an error if a claim lacks a policy link—a reasoner assumes the policy exists somewhere unrecorded.
- **Closed-World Assumption (SQL & Semantic Layers):** Absence of a row means "does not exist." Defining "total paid claims = `SUM(payment.paid_amount)`" sums only the rows currently in `payment` and returns one exact number.

An ontology gives structured and unstructured data a shared logical vocabulary and inference rules; a semantic layer defines how to aggregate warehouse tables without double-counting. When you need closed-world integrity validation on top of an ontology, you pair OWL with SHACL. Meanwhile, Apache Ossie (incubating) is emerging as an open YAML spec that places semantic-layer metrics and ontology concepts side by side ([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)).

## 3. Ontology (OWL) and data validation (SHACL): why you need both

Let us see how an ontology actually works in code, why OWL's open-world behavior surprises relational database engineers, and how pairing OWL with SHACL solves Q3 cleanly.

### Three levels of formalization: taxonomy, SKOS, ontology

Not every problem needs full formal logic. Business meaning sits on a three-step ladder:
1. **Taxonomy:** A simple hierarchy ("Coverage > Liability > Property Damage") with no inference rules.
2. **SKOS (Simple Knowledge Organization System, W3C, 2009):** A standard RDF vocabulary for glossaries and thesauri using `skos:prefLabel`, `skos:altLabel` (synonyms), `skos:broader` and `skos:related`. Grouping "paid claims", "claim payout" and `paid_amount` under one SKOS concept lets an agent map business phrasing to columns, though SKOS explicitly states it is not a formal knowledge representation language and does not drive logical entailment ([W3C, 2009](https://www.w3.org/TR/skos-reference/)).
3. **Ontology:** Formal classes, properties and logical axioms agreed upon by domain stakeholders, following Gruber (1993) and Studer et al. (1998)—so a reasoner can compute logical consequences ([Gruber, 1993](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf); [Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

### A 30-second primer on RDF and Turtle syntax

Before reading the code below, three conventions make Turtle easy to scan:
- **RDF triples:** Every fact is written as `subject predicate object .` (e.g., `claim:CL00044 ins:claimOf policy:P00757 .`).
- **IRIs and prefixes:** Every concept or entity has a global web-style identifier, shortened via `@prefix ins: <...>` into `ins:Claim`.
- **Shortcuts:** `a` means "has type" (`rdf:type`), `;` reuses the same subject for the next predicate, and `[ ... ]` creates an unnamed blank node.

### T-Box, R-Box and A-Box in the insurance example

Description Logic (DL), the foundation of OWL 2 DL, organizes axioms into three boxes ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)):
- **T-Box (Terminological Box):** Classes, properties and constraints (roughly the schema).
- **R-Box (Role Box):** Rules between relationships, such as property chains and property hierarchies.
- **A-Box (Assertional Box):** Facts about concrete individuals (roughly table rows).

Here is the insurance T-Box, declaring classes, domains/ranges, and the cardinality rule "every claim has exactly one policy":

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

# 1) Classes (Policy and Customer are explicitly disjoint)
ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:RepairShop a owl:Class .
ins:Adjuster   a owl:Class .

# 2) Object properties (entity-to-entity) and datatype properties (entity-to-value)
ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .
ins:repairedAt a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:RepairShop .
ins:handledBy  a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Adjuster .
ins:lossDate   a owl:DatatypeProperty ; rdfs:domain ins:Claim  ; rdfs:range xsd:date .
ins:reportDate a owl:DatatypeProperty ; rdfs:domain ins:Claim  ; rdfs:range xsd:date .
ins:startDate  a owl:DatatypeProperty ; rdfs:domain ins:Policy ; rdfs:range xsd:date .
ins:endDate    a owl:DatatypeProperty ; rdfs:domain ins:Policy ; rdfs:range xsd:date .
ins:licenseFinding a owl:ObjectProperty ; rdfs:domain ins:Claim .  # Used later in Q3 license-evidence SHACL checks
ins:driverLicensed a owl:DatatypeProperty ; rdfs:range xsd:boolean .  # Used later in Q3 license-evidence SHACL checks

# 3) Cardinality axiom: every claim has exactly 1 policy
ins:Claim rdfs:subClassOf [
    a owl:Restriction ;
    owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ;
    owl:onClass ins:Policy
] .
```

The R-Box adds a property chain ("the customer holding a claim's policy is its `claimant`") and a super-property `ins:involves` grouping both `repairedAt` and `handledBy`:

```turtle
# Reuses prefixes ins:, owl:, rdfs: from the T-Box above
ins:claimant a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

ins:involves   a owl:ObjectProperty .
ins:repairedAt rdfs:subPropertyOf ins:involves .
ins:handledBy  rdfs:subPropertyOf ins:involves .
```

The A-Box includes valid claim `CL00044` alongside two realistic data errors: `CL09001` (missing policy link) and `CL09002` (two policies linked, with `P00557` untyped). (Separate table prefixes avoid escaping `/` in Turtle local names.)

```turtle
# Reuses prefixes ins: and xsd: from the T-Box above
@prefix customer: <https://example.com/insurance/customer/> .
@prefix policy:   <https://example.com/insurance/policy/> .
@prefix claim:    <https://example.com/insurance/claim/> .

customer:C0034 a ins:Customer .
policy:P00757 a ins:AutoPolicy ;
    ins:heldBy customer:C0034 ;
    ins:startDate "2025-01-13"^^xsd:date ;
    ins:endDate   "2026-01-13"^^xsd:date .

# Valid claim
claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-01-11"^^xsd:date ; ins:reportDate "2026-01-14"^^xsd:date .
# Error 1: missing policy link
claim:CL09001 a ins:Claim ; ins:lossDate "2026-05-10"^^xsd:date .
# Error 2: two policies linked
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .
```

*(Note: T-Box vs. A-Box is an engineering convention rather than a deep logical boundary; in practice both live and interact in the same graph ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).)*

### Why OWL accepts broken rows that a database would reject

Run an OWL reasoner on the data above and two surprises happen: neither `CL09001` (missing policy) nor `CL09002` (two policies) triggers an error. Alongside the Open-World Assumption, OWL also lacks the Unique Name Assumption (UNA)—two different IRIs can refer to the exact same real-world object ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **`CL09001` (no policy link):** Rather than raising a missing-value error, OWL infers that an unnamed policy must exist somewhere.
- **`CL09002` (two policy links):** To satisfy "at most one policy", OWL concludes that `P00757` and `P00557` are the same individual (`P00757 owl:sameAs P00557`)—and `P00557` automatically inherits `ins:Policy` and `ins:AutoPolicy`.

As the W3C OWL 2 Primer warns, *"there is no way to enforce that a certain piece of information ... has to be syntactically present"* ([W3C, 2012](https://www.w3.org/TR/owl2-primer/)). What OWL catches is logical contradiction: if test claim `CL09005` links `claimOf` to customer `C0034`, the range axiom makes `C0034` an `ins:Policy`, clashing with `owl:disjointWith ins:Customer` and flagging an inconsistency. Similarly, `CL09002` triggers a contradiction only if you explicitly assert `P00757 owl:differentFrom P00557`.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: T-Box, R-Box and A-Box for the insurance example. Dashed red edges are facts not written in the data but logically entailed by the ontology">
  <img src="/assets/images/insurance-tbox-abox.png" alt="Three-layer diagram of T-Box, R-Box and A-Box for the insurance example. The top layers define Claim, Policy, Customer, RepairShop, Adjuster, property chain claimant and super-property involves. The bottom A-Box shows CL00044, CL09001, CL09002, P00757, P00557 and C0034, with dashed red arrows showing entailed facts CL00044 claimant C0034 and P00757 owl:sameAs P00557." />
</a>

#### Going deeper: entailment, DL notation and OWL 2 profiles

Formally, an interpretation satisfying every axiom is a model, and a fact holding in every model is entailed. An ontology with at least one model is consistent; an inconsistent ontology entails everything (including contradictions), so consistency checking must be the first CI gate. Plain SPARQL matches only explicit triples unless the engine enables [SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/). Four DL symbols will reappear in section 6 ($$\top$$ denotes all individuals):

| Symbol | Meaning | Insurance example |
|---|---|---|
| $$C \sqsubseteq D$$ | Every $$C$$ is a $$D$$ | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ |
| $$\exists R.C$$ | Individuals linked via $$R$$ to at least one $$C$$ | $$\exists \mathsf{claimOf}.\mathsf{AutoPolicy}$$ (claim on an auto policy) |
| $$\exists R$$ | Shorthand for $$\exists R.\top$$ | $$\exists \mathsf{claimOf}$$ (anything pointing to some policy) |
| $$R^-$$ | Inverse of $$R$$ | $$\exists \mathsf{claimOf}^-$$ (policy with at least one claim) |

Because greater expressivity raises reasoning cost, W3C defines three OWL 2 Profiles ([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)): EL (polynomial classification of huge T-Boxes like medical terminologies; allows property chains), QL (rewriting SPARQL directly into SQL over relational DBs; omits property chains, functional/transitive properties and `owl:sameAs`), and RL (rule-engine friendly subset allowing property chains, widely used for materialized triple stores). For instance, our property-chain axiom $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$ (where $$\circ$$ denotes property composition) entails `claim:CL00044 ins:claimant customer:C0034` from `claim:CL00044 ins:claimOf policy:P00757` and `policy:P00757 ins:heldBy customer:C0034` in EL and RL, but is omitted in QL.

### SHACL: the closed-world inspector

SHACL (Shapes Constraint Language, W3C 2017) validates a data graph against explicit shapes under a closed-world view, judging strictly by the triples present ([W3C SHACL](https://www.w3.org/TR/shacl/)). Writing "each claim has exactly one policy" as a SHACL shape is straightforward:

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
        sh:message "Each claim must reference exactly one policy."@en
    ] .
```

Running an OWL 2 RL rule engine (`owlrl` 7.6.2, using `owl:maxQualifiedCardinality` since RL omits exact cardinality; inconsistent `CL09005` was run separately so its contradiction did not pollute the other claims) side by side with `pyshacl` 0.40.2 (including the T-Box so `sh:class ins:Policy` recognizes `ins:AutoPolicy` via `rdfs:subClassOf`) makes the division of labor clear:

| Claim | Input data | OWL 2 RL reasoner | SHACL validator |
|---|---|---|---|
| `CL00044` | Single policy `P00757` | Entails `CL00044 claimant C0034`; no error | No violation |
| `CL09001` | Missing policy link | No entailment; no error | `sh:minCount` violation |
| `CL09002` | Two policies `P00757`, `P00557` | Entails `P00757 owl:sameAs P00557`; no error | `sh:maxCount` + `sh:class` violations |
| `CL09005` | Links customer `C0034` as policy | 1 inconsistency (`Policy` disjoint `Customer`) | `sh:class` violation |

OWL fills in missing knowledge by inference; SHACL catches missing and duplicate data as violations.

### Solving Q3: what SHACL decides and what stays with humans

Article 4's four exclusions split cleanly into three handling modes depending on where the facts live:

| Article 4 exclusion | Required facts | Where facts live | Decision method |
|---|---|---|---|
| **Outside policy period** | Loss date, start/end dates | Tables (`claim`, `policy`) | SHACL-SPARQL constraint over structured data |
| **Unlicensed driving** | Driver's license status | Adjuster notes, reports | SHACL check over extracted facts carrying [PROV-O](https://www.w3.org/TR/prov-o/) provenance |
| **Racing / test driving** | Purpose of driving | Adjuster notes, reports | Clause + text judgment (LLM cites evidence -> adjuster decides) |
| **Intentional act** | Intent behind accident | Adjuster notes | Clause + text judgment (LLM cites evidence -> adjuster decides) |

In our synthetic dataset, all 42 exclusion clues (9 unlicensed, 21 racing, 12 intentional) sit inside adjuster notes. Below, `LossInPeriodShape` uses SHACL-SPARQL to catch out-of-period dates while emitting `sh:Warning` ("pending") if any date is missing; `LicenseShape` and `LicenseFindingShape` flag unlicensed driving, warn when no license fact exists, and reject any fact lacking a `prov:wasDerivedFrom` citation. *(Note: `<` comparison on `xsd:date` is an engine extension beyond SPARQL 1.1's `xsd:dateTime` operator table; it is supported by `pyshacl`, though other engines may require `xsd:dateTime` ([SPARQL 1.1](https://www.w3.org/TR/sparql11-query/#OperatorMapping)).)*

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
        sh:message "Loss date falls outside the policy period (Article 4)."@en ;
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
        sh:message "Missing loss date; period check pending."@en
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:startDate ) ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "Missing policy or start date; period check pending."@en
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:endDate ) ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "Missing policy or end date; period check pending."@en
    ] .

ins:LicenseShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:licenseFinding ; sh:minCount 1 ; sh:severity sh:Warning ;
        sh:message "No license evidence recorded; check pending."@en
    ] ;
    sh:property [
        sh:path ( ins:licenseFinding ins:driverLicensed ) ; sh:in ( true ) ;
        sh:message "Unlicensed driving is excluded (Article 4)."@en
    ] .

ins:LicenseFindingShape a sh:NodeShape ;
    sh:targetObjectsOf ins:licenseFinding ;
    sh:property [
        sh:path prov:wasDerivedFrom ; sh:minCount 1 ;
        sh:message "Facts without a source document cannot be used."@en
    ] ;
    sh:property [
        sh:path ins:driverLicensed ; sh:minCount 1 ; sh:maxCount 1 ;
        sh:datatype xsd:boolean
    ] .
```

Testing against policy `P00757` (`2025-01-13` to `2026-01-13`) with two test claims:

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

`CL09003` trips the policy-period violation, `CL09004` trips the unlicensed violation, `CL00044` gets a pending warning for missing license evidence, and an uncited license fact trips `LicenseFindingShape`. Three things remain outside SHACL: confirming that an LLM-extracted license fact actually matches the note, interpreting borderline cases (such as whether a suspended license counts as "unlicensed driving" under Article 4's exact wording), and assessing intent or racing from text. Note also that SHACL reports violations without asserting new facts back into the graph; rule extensions like [SWRL](https://www.w3.org/submission/SWRL/) are undecidable, while [SPARQL 1.2 RL](https://www.w3.org/TR/sparql12-rl/) (Datalog-style rules) is still a working draft (Dec 2026). Therefore, never return a bare "covered" while pending exclusions remain. A sound answer to Q3 is a bundle listing decided exclusions, pending exclusions, and verbatim clause and evidence quotes.

### When to compute entailments (materialization vs. rewriting) and reuse order

Entailed facts like `CL00044 claimant C0034` are computed either upfront or at query time:

| Criterion | Materialization ([GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html), [RDFox](https://docs.oxfordsemantic.tech/reasoning.html)) | Query rewriting ([Ontop](https://ontop-vkg.org/guide/)) |
|---|---|---|
| **Freshness** | As fresh as the last load/update | Live source data at query time |
| **Where cost sits** | Load/delete time and storage | Query time (rewritten SQL size) |
| **Expressivity** | OWL 2 RL, Datalog | OWL 2 QL |
| **Data movement** | Copied into a triple store | Stays in the source database |

Neither approach involves an LLM, so both are deterministic. As of December 2026, SKOS (2009), OWL 2 and R2RML (2012), SPARQL 1.1 and PROV-O (2013), and SHACL (2017) are W3C Recommendations, while [RDF 1.2](https://www.w3.org/TR/rdf12-concepts/), SPARQL 1.2 and [SHACL 1.2](https://www.w3.org/TR/shacl12-core/) remain drafts. When building your own ontology, reuse in this order: (1) W3C vocabularies (SKOS, PROV-O) as-is, (2) industry domain ontologies like [FIBO](https://github.com/edmcouncil/fibo) or OMG insurance models plus company-specific additions, and (3) upper ontologies like BFO ([ISO/IEC 21838-2:2021](https://www.iso.org/standard/74572.html)) or DOLCE ([ISO/IEC 21838-3:2023](https://www.iso.org/standard/78927.html)) only when aligning multiple domain ontologies.

## 4. Building and verifying ontologies in practice: CQs and release gates

The fastest way to kill an ontology project is trying to model an entire enterprise domain upfront. Cyc, which attempted to hand-axiomatize all of common sense, consumed 600 person-years and $60 million by 2002 ([Wikipedia](https://en.wikipedia.org/wiki/Cyc)), and Hitzler's 20-year Semantic Web retrospective noted that ad-hoc modeling left mid-2000s ontologies hard to maintain or reuse ([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). Practical ontology engineering starts from the opposite end: Competency Questions (CQs).

### Why you start with Competency Questions instead of "the whole world"

A Competency Question (CQ) is a concrete business question that your ontology must be able to answer, just like writing unit tests before code in TDD. If a concept is not needed by any CQ, leave it out. Over three decades, CQs evolved from first-order logic theorems into executable SPARQL unit tests:

| Methodology | Group & year | Role of CQs |
|---|---|---|
| [Grüninger & Fox](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) | Univ. of Toronto, 1995 | Requirements expressed as theorems to prove ($$T_{\text{ontology}} \cup T_{\text{ground}} \models Q$$) |
| [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) | ISTC-CNR et al., 2006 | Proposed query-based unit tests for ontologies |
| [NeOn](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) | UPM, 2009 | Primary format of Ontology Requirements Specification Documents (ORSD) |
| [eXtreme Design (XD)](https://ceur-ws.org/Vol-516/pap21.pdf) | ISTC-CNR, 2009 | Executable SPARQL unit tests per user story |
| [LOT](https://lot.linkeddata.es/) | UPM, 2022 | Recommended in requirements + issue-tracker maintenance |

In Grüninger & Fox's notation, $$T_{\text{ontology}}$$ is the ontology's axioms, $$T_{\text{ground}}$$ is the ground instance data, $$Q$$ is the Competency Question, and $$\models$$ denotes logical entailment (the axioms plus facts entail the answer).

### eXtreme Design and CQ unit tests for the insurance example

eXtreme Design (XD) pairs two modelers to turn one user story into CQs and contextual statements, select an ontology design pattern, and pass all unit tests before moving to the next story ([Presutti et al., 2009](https://ceur-ws.org/Vol-516/pap21.pdf)). Its 2016 revision defines three tests ([Blomqvist et al., 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)): CQ tests (SPARQL over small fixtures—even an overly convoluted query signals a modeling flaw), inference tests (checking for unintended entailments), and contextual statement tests (feeding deliberate contradictions to verify inconsistency detection).

Here are five layered CQs for our insurer:

| CQ | Layer | Connects to |
|---|---|---|
| **CQ1.** Which policy, coverage and policyholder belong to this claim? | Lower | Prerequisite for Q2, Q3 |
| **CQ2.** Which claims have a loss date outside their policy period? | Middle | Q3 |
| **CQ3.** Which chronological claim pairs for the same policyholder share both repair shop and adjuster? | Middle | Variant of Q2 |
| **CQ4.** Does every payout link to its claim, accident region and payout date? | Lower | Q1 |
| **CQ5.** Which Article 4 exclusions are pending due to missing evidence? | Upper | Q3 |

Let us turn CQ2 and CQ3 into executable SPARQL tests using a compact fixture for customer `C0034` (including out-of-period test claim `CL09003`):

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

CQ2 expects exactly `CL09003`:

```sparql
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

CQ3 expects exactly `(CL00044, CL00173)` (sharing both `S07` and `AJ03`):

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

Running both in Python `rdflib` yields the exact expected rows. Notice two design choices: using the explicit path `ins:claimOf/ins:heldBy` instead of inferred `ins:claimant` keeps tests independent of reasoner settings, and omitting the 365-day date subtraction avoids engine-specific extensions absent from SPARQL 1.1 ([W3C SPARQL 1.1, 17.3](https://www.w3.org/TR/sparql11-query/#OperatorMapping)) (for Q2 itself, precompute the ±365-day boundary dates outside the query).

### Three model-quality checks: ODP, OntoClean and OOPS!

Passing CQ tests alone does not guarantee sound modeling. Pair them with three quality tools:
- **Ontology Design Patterns (ODP):** Reusable OWL blueprints for recurring problems, such as the *participation* or *situation* pattern when a repair shop, adjuster and tow driver each play distinct roles in one claim ([Gangemi, 2005](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf)).
- **OntoClean:** Validates `is-a` class hierarchies using rigidity ([Guarino & Welty, 2004](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf)). A *rigid* class (`Person`) is essential to every instance; an *anti-rigid* class (`Customer`) is a temporary role. Anti-rigid classes cannot subsume rigid ones, so `ins:Person rdfs:subClassOf ins:Customer` is invalid—even though OWL reasoners see no contradiction.
- **OOPS! (OntOlogy Pitfall Scanner!):** Checks 41 common open-world pitfalls ([Poveda-Villalón et al.](https://www.semantic-web-journal.net/system/files/swj989.pdf); [catalogue](https://oops.linkeddata.es/catalogue.jsp)), notably P19 (declaring multiple `rdfs:domain` classes means their *intersection*, not union!) and P14 (`owl:allValuesFrom` holds vacuously when zero links exist).

### How far can LLMs take ontology authoring?

Recent benchmarks agree: LLMs speed up vocabulary drafting, but struggle with deep hierarchies, domains/ranges and complete axiom sets.
- **CQ4OE (UPM, Sep 2026):** Across 6 ontologies, 118 CQs and 9 LLMs, average class F1 was 59.7% and property F1 31.8%, but hierarchy-closure F1 fell to 16.7%—models predicted flat links (`Sensor ⊑ Asset`) while missing chains (`WaterMeter ⊑ Meter ⊑ Sensor ⊑ Device`), and satisfied all required axioms on only 2.1% of CQs ([CQ4OE, 2026](https://arxiv.org/abs/2609.26029)). Running multi-agent repair via [MASEO](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md) (RDFLib -> HermiT -> OOPS!) lifted average CQ axiom coverage from 18.3% to 24.2%, but explicitly *"without adding new chains."*
- **CQ-by-CQ modeling (Lippolis et al., ESWC 2025):** Across 100 CQs, GPT-4's overall share of correctly modeled CQs was 0.91 (Memoryless CQbyCQ) and 0.84 (Ontogenia), dropping to 0 and 0.66 on complex CQs; P19 was the top critical pitfall and every generated file contained incorrect domains and ranges ([Lippolis et al., 2025](https://arxiv.org/abs/2503.05388)).
- **CQ drafting & evaluation:** In ESWC 2026, expert acceptance of drafted CQs was 98%/91% for engineers vs. 85% (GPT-4.1) and 67% (Gemini 2.5 Pro), with LLM CQs roughly twice as long ([Alharbi et al., 2026](https://arxiv.org/abs/2507.02989)). In OE-Assist (2025), o1-preview's top macro-F1 for judging CQ coverage was 0.66 and showing its suggestions to humans yielded no statistically significant gain ([OE-Assist, 2025](https://arxiv.org/abs/2507.14552)).

### Five release gates and operational governance

Treat your ontology like production code in Git with CI regression gates, module URIs or quarterly release tags (`master_2026Q3` as in FIBO), and explicit business owners per class/shape:
1. **Collect & trim CQs** from domain stakeholders (human-curated even if LLM-assisted).
2. **Draft with an LLM** one CQ at a time (stateless) and merge into an unverified draft.
3. **Pass five automated gates:** (i) RDF syntax (RDFLib), (ii) consistency and unsatisfiable classes (classes that can have no instances due to conflicting axioms, checked by HermiT), (iii) zero critical/important OOPS! pitfalls, (iv) per-CQ SPARQL unit tests, (v) SHACL validation on sample data. Any failure loops back to step 2.
4. **Pass human review** on what automated checks miss: hierarchy chains, domains/ranges, OntoClean rigidity, and missing CQ axioms.
5. **Tag the release** (`2026Q3`): only artifacts clearing all gates count as verified knowledge.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Ontology release gates. An LLM draft must clear five automated gates plus human review before receiving a release tag; any failure loops back to the draft">
  <img src="/assets/images/ontology-release-gates.png" alt="Flowchart of ontology release gates: human-curated CQs and an LLM draft pass five automated checks (RDF syntax, reasoner consistency, OOPS! pitfalls, SPARQL CQ tests, SHACL sample checks) and human review before earning a 2026Q3 release tag. Failure at any stage loops back to the draft." />
</a>

## 5. Two ways to build a knowledge graph: table mapping vs. text extraction

Once you have a schema or ontology, actual facts enter a knowledge graph along two sharply different routes:
- **Route 1 (Mapped Knowledge Graph):** Human-reviewed mapping rules (R2RML) translate database rows deterministically. There is no build-time stochastic boundary, the graph is verified, and rebuilds are identical, but relationships written only in notes are invisible.
- **Route 2 (Extracted Knowledge Graph):** An LLM reads text (like adjuster notes) to extract entities and links. It captures hidden text relationships, but places the build-time boundary inside the graph, introducing duplication, fragmentation and missing facts.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Two routes building mapped and extracted graphs from the same insurance data. Note links use rules when a shop code is present and an LLM otherwise, land in a link table with provenance, and map into graph/extracted. Materialized triples carry reifiers and PROV-O provenance">
  <img src="/assets/images/kg-two-routes.png" alt="Side-by-side diagram of mapped vs extracted graph construction. On the left, claim, repair_shop and adjuster tables pass through human-reviewed R2RML into graph/mapped, leaving NULL shop_id claims without a repairedAt edge. On the right, adjuster notes pass through rule-based or LLM entity linking into a link table and graph/extracted with PROV-O provenance; human-reviewed links backfill claim.shop_id." />
</a>

### RDF vs. Labeled Property Graph (LPG): tools and standards decide

Both routes require choosing a graph model: RDF (global IRIs, triples, named graphs, native OWL/SHACL/SPARQL) or LPG (labeled nodes and edges with key-value properties on both, used by Neo4j, Amazon Neptune property graphs, Spanner Graph and Microsoft Fabric; standardized via GQL [ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html) and SQL/PGQ [ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html), both supported in [Spanner Graph](https://cloud.google.com/spanner/docs/graph/overview) and [`GRAPH_TABLE`](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries)).

Expressivity differences are smaller than marketing suggests. Hogan et al. (2021) note that property graphs and directed edge-labeled graphs translate losslessly in both directions ([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). Choose RDF for cross-org vocabularies, OWL/SHACL and statement-level provenance; choose LPG for traversal-heavy app logic and developer familiarity. For edge attributes ("admitted on Jan 12"), Cypher attaches properties directly to edges ([Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/clauses/create/)):

```cypher
MATCH (c:Claim {claim_id: 'CL00044'}), (s:RepairShop {shop_id: 'S07'})
CREATE (c)-[:REPAIRED_AT {since: date('2026-01-12')}]->(s)
```

In RDF 1.1, describing a statement required four separate reification triples (`rdf:Statement`, `rdf:subject`, `rdf:predicate`, `rdf:object`). Draft RDF 1.2 Turtle replaces that boilerplate with compact annotation syntax `{| … |}`, which asserts the triple and attaches metadata to its reifier (an identifier pointing to that triple occurrence) in one line ([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)):

```turtle
VERSION "1.2"
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>
PREFIX shop:  <https://example.com/insurance/repair_shop/>

claim:CL00044 ins:repairedAt shop:S07 {| ins:since "2026-01-12"^^xsd:date |} .
```

*(See [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean) for how Amazon Neptune runs both models.)*

### Route 1: R2RML table mapping and solving Q2 (Step 1)

R2RML (W3C, 2012; extended to CSV/JSON/XML in [RML-Core](https://kg-construct.github.io/rml-core/spec/docs/)) maps each logical table or SQL query into IRIs, predicates and named graphs ([W3C](https://www.w3.org/TR/r2rml/)). Unlike automatic W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/), R2RML captures value-based business rules like `party_role_code = 'AG'` in SQL queries ([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). Below, `claim` maps into `graph/mapped`:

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

You can execute R2RML either as a virtual A-Box (OBDA) via [Ontop](https://ontop-vkg.org/guide/) (live DB rows and permissions, OWL 2 QL reasoning) or as a materialized A-Box in a triple store (faster traversals and richer rules, stale between loads).

Running Q2 over `graph/mapped`:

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

This deterministically returns all 47 qualifying claims recorded in the table (`CL00061`, `CL00086`, etc.; verified with `morph-kgc` and `pyoxigraph`). The blind spot: R2RML emits no triple when a column is `NULL`. In our synthetic dataset, 184 of 1,200 claims (15%) leave `shop_id` blank and mention the shop only in adjuster notes, silently omitting 9 qualifying claims (including `CL00023`).

### Route 2: three recurring defects in LLM-extracted graphs

LLM extraction needs no labeled training set, but empirical studies since 2024 document three structural flaws:
1. **Schema explosion:** Without a fixed schema, LLMs invent a new relation name for every sentence; feeding a huge schema overflows prompts ([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)). Running Microsoft GraphRAG on a 1M-character novel produced 966 distinct relation types out of 981 relations, and only 0/100 well-formed triples (vs. 55 for OpenIE and 98 for KGGen) ([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). KGGen (NeurIPS 2025) clusters and merges duplicates via embeddings + LLM, cutting entities by 22.4%, yet resolution consumed more tokens (3.15M) than extraction (2.22M). On MINE-1 (a 100-article benchmark scoring factual retention via QA over the extracted KG), scores swung 29 points across extractors (Claude 3.5 Sonnet 73% to Gemini 2.0 Flash 44%) and 36 points across methods on GPT-4o (KGGen 66%, GraphRAG 48%, OpenIE 30%) ([Chen et al., 2026](https://arxiv.org/abs/2510.11297)). EDC (EMNLP 2024) defines each extracted predicate in natural language before canonicalizing it against a target schema, trimming WebNLG relation types from 529 to 200 at 0.956 human precision (vs. CESI 0.724), though it handles relations rather than entity deduplication ([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)).
2. **Graph fragmentation ($$F_{GC}$$):** Chen et al. (2026) measure connectivity via the fraction of nodes in the largest weakly connected component:

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

   Here $$\lvert V \rvert$$ is the total number of nodes in the graph and $$\lvert C_{\max} \rvert$$ is the node count of its largest component when edge directions are ignored. In a 1,000-node claim graph with $$F_{GC} = 0.15$$, 850 nodes are unreachable from the main component. On 17 child-mental-health papers (v2, Aug 2026), the semantically most accurate extractor, GPT-5.4 (4.83/5), produced the most fragmented graph (0.004) because hyper-faithful noun phrases rarely collide across sentences:

| Extractor (v2) | Initial $$F_{GC}$$ | After splitting compound nodes | After splitting + abstraction |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

3. **Missing gold entities:** Han et al. (KDD 2026 v4) found that graphs built with LlamaIndex's extractor contained only 65.8% of gold answer entities on HotPotQA and 65.5% on NQ; about one-third vanished before retrieval ever started ([Han et al., 2026](https://arxiv.org/abs/2502.11371)).

### Entity resolution, provenance, human review and temporal graphs

Making extracted graphs usable in production relies on four safeguards:
- **Entity resolution:** Moving from cheap exact string matching ([Edge et al., 2024](https://arxiv.org/abs/2404.16130); [Guo et al., 2024](https://arxiv.org/abs/2410.05779)) to embedding + LLM clustering (KGGen, Graphiti) or linking directly to existing master IRIs (`shop:S07`), grounded in classical record linkage and blocking ([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167)). On human validation, Tsaneva et al. (2025) showed that having an LLM second-check an ontology-typed extractor (SCICERO, baseline F1 77% / 75%) and routing only disagreements (<13% of triples) to humans achieved the highest and most stable F1 (82% simulated Exp A, 79% with real PhD evaluators Exp B), whereas pure LLM validation dropped F1 to 71% and full human review suffered evaluator recall drop (77% -> 42%) ([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)).
- **Statement-level provenance:** Isolate extracted facts in `graph/extracted` via a `claim_shop_link(claim_id, shop_id, note_id, run_id)` table + R2RML for OBDA, or RDF 1.2 `{| … |}` annotations with [PROV-O](https://www.w3.org/TR/prov-o/) when materialized. Note that a reified triple `<< … >>` describes a triple without asserting it as a fact in the graph, so use `{| … |}` (with an explicit reifier URI `~ stmt:...`) when you want the extracted edge asserted and annotated together:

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

- **Bi-temporal edges:** Zep's Graphiti (2025) tracks both valid time (`valid_at`, `invalid_at`) and transaction time (`created_at`, `expired_at`), closing superseded edges rather than deleting them, though an LLM still judges contradictions at build time ([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)).

### A semantic layer for unstructured data and solving Q2 (Step 2)

Linking document metadata and in-text entities back to existing ontology and catalog IRIs acts as a semantic layer for unstructured data ([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). In our insurer, note headers (`Policy: P00757`, `Adjuster: AJ03`) map deterministically by rule, while body mentions use rule matching when a shop code (`S07`) appears and LLM entity linking against `repair_shop.shop_name` when only a name appears (in real operational notes, name-only mentions without explicit codes are likely far more common).

Querying both `graph/mapped` and `graph/extracted` (with `FROM NAMED` + `GRAPH ?g` to tag each row's source) surfaces 47 verified + 9 extracted = 56 claims (`morph-kgc` + `pyoxigraph`, with 0 unlinked notes out of the 184 missing-`shop_id` claims in this synthetic dataset). Because extraction cannot guarantee zero misses in production, report the unlinked note count and sample-audited linking precision alongside the result, and backfill human-confirmed links into `claim.shop_id`. In production, LinkedIn's customer-support ticket graph (SIGIR 2024) combined rule-parsed ticket fields with LLM-parsed bodies and link edges, lifting MRR (Mean Reciprocal Rank) from 0.522 to 0.927 (+77.6%) and cutting median issue resolution time from 7 hours to 5 hours (-28.6%) in a randomized team A/B test, though as a single-company deployment that bundled graph indexing, retrieval prompts and workflow rollout together, the gain reflects the whole system rather than graph structure alone ([Xu et al., 2024](https://arxiv.org/abs/2404.17723)).

## 6. Structured data querying (Path A): three ways to let the engine compute

Path A executes deterministically over verified models. From A-1 to A-3, the LLM's freedom shrinks while the engine and validator take over more responsibility:

| Method | What the LLM writes | Pre-execution check | Query-time boundary & choice scope | Key evidence |
|---|---|---|---|---|
| **A-1. OBDA (Virtual KG)** | Full SPARQL query | None (unmapped concepts silently return empty) | After writing SPARQL (free-form joins & filters) | [Sequeda et al. (2023)](https://arxiv.org/abs/2311.07509) (54.2% vs. 16.7%) |
| **A-2. Ontology-guided text-to-SQL/SPARQL** | Full SPARQL or SQL query | Deterministic ontology validator + retry loop | After last passing rewrite (free-form query) | OBQC (72.55%), NaVQA |
| **A-3. Semantic layer metric compilation** | Governed metric/dimension/filter names | Static validation of names, joins & grain (what one row represents; refuses out-of-scope) | Right after name selection, before SQL (closed catalog) | dbt MetricFlow, SPC & OntologyBench (preprints) |

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Three structured paths over the same insurance tables. A-1 lets the LLM write free-form SPARQL, A-2 adds pre-execution checking and up to three rewrites, and A-3 restricts the LLM to choosing governed metric and dimension names while the compiler handles joins and aggregation">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="Side-by-side flowchart comparing A-1 OBDA, A-2 ontology-checked queries, and A-3 semantic layer compilation over the insurance tables, showing where the query-time stochastic boundary sits in each path." />
</a>

### A-1. OBDA: how SPARQL unfolds into live SQL

How does OBDA answer an ontology query without copying a single database row? It splits the work into two deterministic steps:

1. **Query rewriting:** Working backward through ontology axioms, the engine expands the query to include every subclass and property pattern that implies the requested concept.
2. **Unfolding and minimization:** Each expanded branch is translated into SQL via R2RML mappings, and branches subsumed by broader branches are eliminated before executing the minimal SQL against the live database.

Formally, a Virtual Knowledge Graph (VKG) is a triple $$P = (\mathcal{T}, \mathcal{M}, \Sigma)$$ combining an ontology $$\mathcal{T}$$, mappings $$\mathcal{M}$$, and a relational schema $$\Sigma$$ ([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)). Within OWL 2 QL (based on DL-Lite), first-order rewritability guarantees that certain answers (true across all valid models) can be computed as a union of conjunctive queries (UCQ, meaning `UNION` of single `SELECT ... WHERE` blocks) via algorithms like PerfectRef ([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x); [W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)).

Walk through six insurance axioms to see how the SQL emerges:

| ID | Axiom | Plain meaning |
|---|---|---|
| I1 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ | Every auto policy is a policy |
| I2 | $$\exists \mathsf{claimOf}^{-} \sqsubseteq \mathsf{Policy}$$ | Whatever a claim points to is a policy (`claimOf` range) |
| I3 | $$\exists \mathsf{claimOf} \sqsubseteq \mathsf{Claim}$$ | Whatever points via `claimOf` is a claim (`claimOf` domain) |
| I4 | $$\exists \mathsf{heldBy}^{-} \sqsubseteq \mathsf{Customer}$$ | Every policy holder is a customer (`heldBy` range) |
| I5 | $$\exists \mathsf{heldBy} \sqsubseteq \mathsf{Policy}$$ | Anything held by a customer is a policy (`heldBy` domain) |
| I6 | $$\mathsf{Policy} \sqsubseteq \exists \mathsf{heldBy}$$ | Every policy has a policy holder |

Applying I1, I2, and I5 backward to "all policies" $$q(x) \leftarrow \mathsf{Policy}(x)$$ (in Datalog notation, $$\leftarrow$$ derives the head on the left from the body on the right, and $$\ast$$ matches any existential value) adds $$\mathsf{AutoPolicy}(x)$$, $$\mathsf{claimOf}(\ast, x)$$, and $$\mathsf{heldBy}(x, \ast)$$; I6 loops back to $$\mathsf{Policy}(x)$$ and stops. Unfolding produces four `UNION` branches:

```sql
SELECT policy_id FROM policy                                         -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product LIKE '%자동차보험%'   -- AutoPolicy(x) ('자동차보험' = auto insurance)
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL        -- claimOf(*, x)
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;    -- heldBy(x, *)
```

Branches 2 and 4 are subsumed by branch 1 and dropped during minimization, while branch 3 (`claim.policy_id`) survives. Even if a policy row is missing from the `policy` master table, range axiom I2 ensures that any policy ID referenced by `claim` is still returned.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Rewriting tree for Query A (Policy(x)). Axioms I1, I2 and I5 expand three branches while I6 loops back to Policy(x) and terminates; minimization leaves only the policy table scan and the claim.policy_id scan. The figure's product = 'AUTO' is shorthand for product LIKE '%자동차보험%' in the SQL above">
  <img src="/assets/images/perfectref-tree.png" alt="Rewriting tree expanding Policy(x) via I1, I2 and I5 into AutoPolicy(x), claimOf(*, x) and heldBy(x, *), terminating at I6, mapped to four UNION SQL SELECTs of which minimization retains two." />
</a>

While worst-case UCQ rewritings can grow exponentially ([Kikot et al., 2012](https://arxiv.org/abs/1202.4193); [Gottlob et al., 2014](https://doi.org/10.1016/j.artint.2014.04.004)), Ontop compiles class and property hierarchies into T-mappings so real queries typically unfold into at most two conjunctive queries (single `SELECT ... WHERE` blocks without `UNION`) ([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)). Q2 unfolds into a single self-join on `claim` (hand-written equivalent):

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

Two caveats apply. First, OWL 2 QL forbids transitive properties and `owl:sameAs` ([Artale et al., 2009](https://arxiv.org/abs/1401.3487)), so use SQL `WITH RECURSIVE` Common Table Expressions (CTEs) or materialization when needed. Second, SQL's three-valued logic (`NULL = 'S07'` evaluates to `UNKNOWN`) drops rows with `NULL` join keys and can cause negated `NOT IN` queries to return zero rows if any `NULL` is present ([Libkin, 2015](https://doi.org/10.4230/LIPIcs.ICDT.2015.1)).

### A-2. Ontology-guided query validation: OBQC, NaVQA and schema hygiene

- **OBQC (Allemang & Sequeda, 2024):** Eight deterministic SPARQL type-checking rules validate generated SPARQL before execution and return violations to the LLM up to three times (abstaining if unresolved), raising accuracy from 42.88% to 72.55% ([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)).

| OBQC rule | Share of caught errors | What it checks |
|---|---|---|
| Double Domain | 37.47% | One variable used as the subject of properties with incompatible domains |
| Domain Range | 22.78% | Same variable forced into conflicting domain and range classes |
| IRI Output | 18.40% | Query projects raw resource IRIs instead of literal values |
| Subject Output | 11.91% | Selected output variable is an unlabelled subject entity |
| Domain | 4.69% | Declared class of a subject conflicts with property `rdfs:domain` |
| Incorrect Property | 4.26% | Property IRI does not exist in the ontology |
| Range | 0.43% | Declared class of an object conflicts with property `rdfs:range` |
| Double Range | 0.06% | One variable used as the object of properties with incompatible ranges |

  For example, if the LLM skips the intermediate `PolicyCoverageDetail` node and connects `Policy` directly to `Coverage`, OBQC catches the domain/range mismatch and returns the exact error so the LLM rewrites the path. Note two limits: OBQC checks types rather than filter or aggregation logic, and implicitly treats unrelated classes as disjoint (triggering false positives if an adjuster is also a customer).
- **Silent failures & NaVQA (IJCAI 2026):** Using unmapped ontology classes yields valid SPARQL that silently returns zero rows. Restricting generation to the active ontology (mapped elements plus their closure) cut silent failures from 7% to 1% on 1-hop, 38% to 3% on 2-hop, and 60% to 6% on 3+-hop compared with SPARQLGEN, raising GPT-5 average F1 across three datasets from 31.07% (CoT-SPARQL) to 52.94% ([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)).
- **Schema hygiene & linking:** Natural-language view names improve accuracy ([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)); gold schema hints doubled BEAVER ReFoRCE accuracy from 9.5% to 18.9% ([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)); synthetic column descriptions (generated by Qwen2 72B) raised BIRD GPT-4o accuracy from 0.3013 to 0.3678 except on inherently cryptic columns ([Wretblad et al., 2024](https://arxiv.org/abs/2408.04691)); and schema linking accounted for 35.2% of 275 BEAVER failures.

### A-3. Semantic layers: locking Q1 down with metric compilation

A semantic layer declares metrics, dimensions, entities and joins once, compiling governed requests into dialect-specific SQL. Products fall into three camps:

| Camp | Representative products | Join & query scope | Agent interface notes |
|---|---|---|---|
| **Metric-centric** | [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | Joins across semantic models up to 2 hops | Exposes `list_metrics`, `get_dimensions`, `query_metrics`, `get_metrics_compiled_sql` via [dbt MCP](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) |
| **Model-centric** | [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | Scoped to explicit explores or data views | Supports relative time phrases (e.g., Cube's `last quarter`) directly in the engine |
| **Warehouse-native** | [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | Governed inside warehouse DDL and RBAC (role-based access control) | Native warehouse access control applies on every query |

#### Solving Q1 in dbt MetricFlow

Defining Q1 in dbt MetricFlow (v1.12 syntax, unexecuted) locks `total_paid_amount` and the `claim__loss_region` dimension ([dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions)) in YAML:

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
        label: Total Paid Claim Amount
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

The agent picks `total_paid_amount`, `claim__loss_region` and quarterly `metric_time` (in our schema, `payment` records completed payouts only, so no extra `claim.status` filter is needed; MetricFlow still expects explicit ISO 8601 dates for "last quarter", which is Q3 2026 as of December 14, 2026 ([MetricFlow](https://docs.getdbt.com/docs/build/metricflow-commands)), whereas [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) accepts relative strings like `last quarter`), compiling directly to:

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

Because `claim__loss_region` is the only region dimension exposed here, the LLM cannot confuse accident region with customer or shop region. If you needed `customer.region`, traversing `payment -> claim -> policy -> customer` takes 3 hops and hits MetricFlow's 2-hop join limit, so you would pre-join customer region onto the `claim` model ([dbt join logic](https://docs.getdbt.com/docs/build/join-logic)). Out-of-scope questions are refused rather than guessed ([SPC, 2026](https://arxiv.org/abs/2608.16663)).

#### Grain, fan traps, chasm traps and additivity

Joining tables with different grains (one row per policy vs. one row per payment) causes silent double-counting, known as the fan trap. Policy `P00003` has an annual premium of 1,200,000 KRW and two claim payouts totaling 10,023,366 KRW. A naive join duplicates the policy row twice and reports 2,400,000 KRW; a spine + satellite CTE aggregates each metric at its own grain first:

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

-- Grain-safe: premium 1,200,000; paid 10,023,366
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

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Fan trap and grain-safe fix. A naive join duplicates policy P00003 across two payments (doubling premium to 2,400,000); aggregating payments in a satellite CTE before joining the spine yields exact figures">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="Comparison diagram showing naive join duplicating policy P00003 into two rows (premium 2,400,000) vs grain-safe spine plus satellite CTE keeping one row (premium 1,200,000, paid 10,023,366)." />
</a>

Joining two one-to-many tables through a shared parent (`claim ⋈ policy ⋈ coverage`) produces a chasm trap: a policy with 2 claims and 3 coverages explodes into `2 × 3 = 6` rows, inflating sums on both sides ([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)), solved by the same satellite-CTE pattern. Models must also track additivity (additive `paid_amount`, semi-additive month-end reserves, and non-additive loss ratio) plus disjointness for rollups ([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/); [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175)).

#### Evidence, name-selection risk and four validation gates

- **SPC (Aug 2026 preprint):** Prohibits the LLM (`gpt-5.6-luna`) from naming tables, columns, joins or SQL, compiling only bounded metric/path plans with fan-out checks. It scored 3/3 on 37/38 (97.4%) ACME insurance questions with 0 wrong-but-executed runs vs. 21/38 (55.3%) and 29 wrong runs for DDL text-to-SQL ([SPC, 2026](https://arxiv.org/abs/2608.16663)). *(Caveats noted by the author: system-level comparison with governed artifacts, benchmark-informed compiler, not yet end-to-end reproducible from the public snapshot.)*
- **OntologyBench (Dec 2026 preprint):** Across 311 questions, human-verified Apache Ossie YAML models (34.3% of LLM draft items edited/removed) lifted five coding agents by 8.2–13.2 points, while unverified agent-built models showed no gain and models with join precision <0.80 caused negative transfer ([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)).
- **Name selection remains stochastic:** Adding a 4KB disambiguation guide raised accuracy by 17–23 percentage points in Cube's 100-question benchmark ([Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149)), yet in Cox Automotive's GROUND (2026) benchmark of 40 adversarial queries, even Claude Opus 4.8 properly refused or clarified only 0.86 of the time and hallucinated an undefined YoY metric on all three runs ([Pillai, 2026](https://arxiv.org/abs/2608.26157)). Test name selection separately from SQL execution.
- **Four model validation gates (dbt example):** (1) `dbt sl validate` configuration checks ([Validations](https://docs.getdbt.com/docs/build/validation)), (2) `unique`/`not_null`/`relationships` data tests ([Data tests](https://docs.getdbt.com/docs/build/data-tests)), (3) finance ledger reconciliation tests (including cross-tool round-trip checks, as [Snowflake's Apache OSI (Open Semantic Interchange) guide](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi) (preview, OSI 0.1.1) showed physical-table relationships dropping until wrapped in key-aligned views), and (4) explicit [dbt Groups](https://docs.getdbt.com/docs/build/groups) ownership.

### Five mechanisms that protect accuracy

| Protection mechanism | A-1 OBDA | A-2 Ontology text-to-SQL/SPARQL | A-3 Semantic layer |
|---|---|---|---|
| **Joins pulled from model** | Mapping converts properties to joins (LLM picks properties) | Same for SPARQL; LLM writes joins for SQL | Declared entities (MetricFlow), edges (SPC) |
| **Compiled metrics (not generated)** | No | No | Single governed definition |
| **Full execution over source rows** | Yes | Yes | Yes |
| **Static pre-execution check** | No | OBQC domain/range rules | Config validation, SPC static checker |
| **Refusal when out of scope** | No | OBQC "I don't know" | Out-of-scope error, SPC refusal |

Always report correct, wrong and refused separately, because refusals prevent silent wrong-but-executed answers. [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean) inspects how far AWS services implement these five mechanisms in code.

## 7. Graph retrieval over unstructured text (Path B): how four GraphRAG methods work

Why add a graph on top of standard vector RAG? Top-k vector search struggles on two specific kinds of text questions: (1) multi-hop stepping-stone questions, where the final evidence document shares little wording with the original query, and (2) corpus-wide global summaries, where ten chunks miss the big picture while reading every document on every query is prohibitively expensive.

GraphRAG (used here for RAG methods that precompute a graph or tree index; see surveys [Peng et al., 2024](https://arxiv.org/abs/2408.08921) and [Han et al., 2025](https://arxiv.org/abs/2501.00309)) tackles both by structuring text offline. All four prominent methods (Microsoft GraphRAG, LightRAG, HippoRAG 1 & 2, and RAPTOR) produce unverified LLM-extracted indexes and place the query-time stochastic boundary after the final answer. They differ mainly in (1) what index they precompute and (2) how many LLM calls happen during retrieval.

### 1) Microsoft GraphRAG: hierarchical community reports

Microsoft GraphRAG ([Edge et al., 2024](https://arxiv.org/abs/2404.16130); repo in maintenance mode since Aug 2026, [README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md)) precomputes hierarchical community reports so global questions read compressed summaries instead of raw text.

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Microsoft GraphRAG indexing (left, purple) and querying (right, green) pipeline: chunk extraction, hierarchical Leiden community detection, community summaries, and map-reduce global answering">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG Figure 1 pipeline showing Indexing Time (Source Documents -> Text Chunks -> Element Instances & Summaries -> Graph Communities -> Community Summaries) and Query Time (Community Summaries -> Community Answers -> Global Answer)." />
</a>

*Figure: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) (2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

- **Indexing (8 steps):** Chunk into TextUnits (600 tokens, 100 overlap) -> extract entities and relations -> gleaning retries -> merge exact string matches -> summarize element descriptions -> run hierarchical Leiden clustering (C0 root to C3 leaves) -> write bottom-up community reports (title, summary, 0–10 impact score, findings) -> embed.
- **Query modes:** Global search shuffles one level's reports into batches, runs map LLM calls with 0–100 helpfulness scores, and reduces top-scoring answers (on a 1M-token Podcast corpus, C0 used 26.7k tokens (97%+ cheaper than 1.01M-token raw map-reduce), while C3 used 746k tokens). Local search matches top entities deterministically and runs one answer LLM call. DRIFT iterates follow-up local searches from community reports ([DRIFT blog](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/)).
- **Cost-saving variants:** [Dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) pruned irrelevant branches top-down to cut C1 cost by 77% on 50 AP questions at comparable win rates; [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) removes LLM calls from indexing using noun-phrase co-occurrence, though it remains closed-source as of Dec 2026 ([issue #1512](https://github.com/microsoft/graphrag/issues/1512)). In the original paper (which excluded simple fact-lookup questions and used LLM-judge win rates), global search beat vector RAG on comprehensiveness (72–83% on Podcast and 72–80% on News across 125 LLM-generated questions per corpus) while trailing on directness, and matched raw map-reduce on claim-level checks, meaning its clearest advantage is lower query cost than raw map-reduce.

### 2) LightRAG: dual-level keywords and incremental updates

LightRAG ([HKU & BUPT, 2024](https://arxiv.org/abs/2410.05779)) drops community reports altogether, attaching searchable key-value profiles directly to entities and relations.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: LightRAG official architecture (Figure 1): graph-based key-value profiling on the left and dual-level (low-level entity + high-level theme) retrieval on the right">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG Figure 1 showing Graph-based Text Indexing (deduplication, LLM profiling, entity/relation extraction into an Index Graph) and Dual-level Retrieval Paradigm (low-level and high-level keys retrieving entities, relations and original text)." />
</a>

*Figure: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) (2024), Figure 1 ([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)). [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

At query time, a single LLM call extracts low-level keywords (specific entities) and high-level keywords (broad themes), matching them against entity and relation vectors plus 1-hop neighbors and source chunks before one final answer call. Adding new documents takes a graph union without global reclustering, though merging accumulated descriptions re-runs LLM summarization ([operate.py](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py)), so incremental ingestion remains stochastic. On four UltraDomain sets (125 generated questions each, GPT-4o-mini generator and judge), overall win rates against Microsoft GraphRAG hovered around a tie (49.6–54.8%).

### 3) HippoRAG 1 & 2: Personalized PageRank (PPR) for multi-hop passages

Instead of looping LLM calls for multi-hop search (like IRCoT), HippoRAG ([Ohio State Univ., NeurIPS 2024](https://arxiv.org/abs/2405.14831)) runs Personalized PageRank (PPR) once over an OpenIE phrase graph. Intuitively, imagine pouring dye onto the query's seed concepts and letting it flow across edges while restarting back to the seeds 50% of the time: passages tightly connected to multiple query concepts collect the darkest dye.

- **HippoRAG 1:** Indexes passages with NER (Named Entity Recognition) + OpenIE + embedding synonym edges, weights seeds by inverse document frequency (node specificity $$s_i = \lvert D_i \rvert^{-1}$$, where $$D_i$$ is the set of passages containing phrase $$i$$), runs PPR (restart 0.5), and projects the stationary phrase-node vector $$\vec{n}'$$ onto passages via $$\vec{d} = \vec{n}'\mathbf{C}$$ (where $$\mathbf{C}$$ is the phrase-by-passage incidence matrix). Average R@5 across MuSiQue, 2Wiki and HotpotQA reached 72.9 vs. ColBERTv2's 65.6, with 76% of errors coming from NER (48%) and OpenIE (28%).
- **HippoRAG 2 ([ICML 2025](https://arxiv.org/abs/2502.14802)):** Adds passage nodes directly into the graph (`contains` edges), replaces query NER with embedding-based query-to-triple lookup (top 5), and runs one recognition-memory LLM filter before PPR (falling back to dense retrieval if nothing survives).

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: HippoRAG 2 methodology: offline OpenIE + synonym edges + passage nodes, and online query-to-triple lookup, recognition-memory filtering, seed weighting and PPR search">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 methodology diagram showing Offline Indexing (passages -> OpenIE triples + synonym edges + passage nodes) and Online Retrieval & QA (ranked passages and triples -> recognition memory filter -> PPR graph search -> answer)." />
</a>

*Figure: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) (ICML 2025) ([OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG)). [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

Phrase seeds receive the mean similarity of surviving triples containing them, while all passages receive a 0.05 dense-similarity prior:

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

Here $$r_p$$ is the seed weight of phrase node $$p$$, $$r_d$$ is the seed weight of passage node $$d$$, $$T'_p$$ is the set of surviving triples containing $$p$$, $$q$$ is the query, and $$\hat{\sigma}(q, t)$$ and $$\hat{\sigma}(q, d)$$ are the normalized dense similarities between $$q$$ and triple $$t$$ or passage $$d$$. On Llama-3.3-70B-Instruct + NV-Embed-v2, HippoRAG 2 averaged 59.8 QA F1 vs. 57.0 for NV-Embed-v2 alone (gains driven mostly by query-to-triple and passage nodes), while tying on long-document NarrativeQA (25.9 vs. 25.7).

### 4) RAPTOR: recursive summary trees

RAPTOR ([Stanford Univ., ICLR 2024](https://arxiv.org/abs/2401.18059)) builds a summary tree over ~100-token chunks via SBERT (Sentence-BERT) embeddings, UMAP (Uniform Manifold Approximation and Projection) dimensionality reduction, GMM (Gaussian Mixture Model) soft clustering, and recursive LLM summarization. Querying flattens every level into a single collapsed tree ranked by cosine similarity, requiring zero retrieval-time LLM calls.

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: RAPTOR recursive summary tree: chunks are soft-clustered and summarized bottom-up, then all tree levels are searched together at query time">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR Figure 1 showing Leaf-to-Root summary tree on the left, clustering and summarization loop in the middle, and summary node metadata on the right." />
</a>

*Figure: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) (ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Note that the frequently quoted "+20% accuracy on QuALITY" compares GPT-4 RAPTOR (82.6%) against older DeBERTaV3-based CoLISA (62.3%); with a matched GPT-3 reader, RAPTOR scored 62.4% vs. DPR 60.4% and BM25 57.3%, and all benchmarks tested single-document QA.

### Going deeper: shared foundations and structural limits

All four methods inherit limits from four classic building blocks:
- **Leiden modularity & resolution limit:** Leiden ([2019](https://arxiv.org/abs/1810.08473)) fixes Louvain's ([2008](https://arxiv.org/abs/0803.0476)) disconnected-community flaw while maximizing modularity ($$\gamma = 1$$ in [Microsoft GraphRAG](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26)):

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

  Here $$A_{ij}$$ is the edge weight between nodes $$i$$ and $$j$$, $$k_i$$ is node $$i$$'s degree, $$m$$ is the total edge weight, $$\delta(c_i, c_j)$$ is 1 if both nodes share a community (0 otherwise), and $$\gamma$$ is the resolution parameter. Modularity suffers a resolution limit ([Fortunato & Barthélemy, 2007](https://doi.org/10.1073/pnas.0605965104)) where small rare clusters get swallowed into large communities.
- **Personalized PageRank (PPR):** For transition matrix $$P$$, seed preference vector $$\mathbf{v}$$, damping factor $$c$$ (restart probability $$1-c$$), and identity matrix $$I$$, the stationary score vector $$\mathbf{x}$$ solves ([Haveliwala et al., 2003](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf)):

$$\mathbf{x} = c\,P^{\top}\mathbf{x} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

- **Query-Focused Summarization (QFS):** Global questions require corpus-wide synthesis rather than top-k lookup ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)).
- **Graph serialization & counting limits:** In [Talk like a Graph (Google Research, 2023)](https://arxiv.org/abs/2310.04560), choosing the right text encoding $$g(G)$$ boosted accuracy by 4.8% to 61.8% depending on the task, yet no encoding exceeded 25% zero-shot counting accuracy on PaLM 62B (mean 21.7% nodes, 12.4% edges).

### Comparison and walkthrough on the insurance example (Q2 & Q4)

Costs below come from HippoRAG 2's unified benchmark (Llama-3.3-70B-Instruct, 11k MuSiQue passages, GraphRAG & LightRAG in Local mode, [Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)):

| Method | Precomputed index | Retrieval LLM judgments | LLM calls / query | Best-fit question | Measured cost (11k passages) |
|---|---|---|---|---|---|
| **Microsoft GraphRAG** | Extracted graph + Leiden community reports | Global: map per batch; Local: none | Local 1; Global: map batches + 1 reduce | Global summary (Global), entity neighborhood (Local) | 115.5M in tokens, 277 min, 10.7 s/q |
| **LightRAG** | Extracted graph + KV profiles + 3 vector stores | 1 keyword extraction | 2 | Mixed specific + thematic over updating corpora | 68.5M in tokens, 235 min, 13.3 s/q |
| **HippoRAG 2** | OpenIE phrase graph + passage nodes | 1 triple filter (PPR ranks) | 2 | Multi-hop relationship candidates, fact QA | 9.2M in tokens, 99.5 min, 1.2 s/q |
| **RAPTOR** | Recursive summary tree | None | 1 | Detail + narrative flow in a single long document | 1.7M in tokens, 100.5 min, 0.6 s/q |

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Retrieval scope and LLM call counts of the four GraphRAG methods over the same insurance note graph. Only Global search reads a full level of community reports; HippoRAG 2 truncates scored passages after top-5">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="Four-panel comparison showing which nodes and passages Microsoft GraphRAG (Global/Local), LightRAG, HippoRAG 2 and RAPTOR retrieve in one query over the insurance note graph, along with indexing and query LLM calls." />
</a>

#### Q2 ranking vs. complete sets (4-memo PPR example)

Consider three phrases (`S` Daeseong Motors Branch 7, `K` Adjuster Kim, `T` Tow Driver) linked to four memos (`M1`–`M4`) by six undirected edges (`M1–T`, `M1–S`, `M2–S`, `M2–K`, `M3–K`, `M4–T`), with equal 0.5 seed mass on `S` and `K` and restart 0.5 (phrase-node scores `S 0.311, K 0.332, T 0.024`):

| Memo | Phrases contained | PPR score |
|---|---|---|
| **M2** "Vehicle at Daeseong Motors Branch 7, Adjuster Kim inspected on site" | S, K | 0.161 |
| **M1** "Tow driver directed vehicle to Daeseong Motors Branch 7" | T, S | 0.084 |
| **M3** "Adjuster Kim requested parts price re-check" | K | 0.083 |
| **M4** "Tow driver arrival delayed" | T | 0.006 |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Worked PPR scores on a 4-memo bipartite graph (S = Branch 7, K = Adjuster Kim, T = Tow Driver). M2 ranks first, yet unrelated M4 still receives 0.006; PPR returns a ranking, not a complete set">
  <img src="/assets/images/ppr-example.png" alt="Bipartite graph of phrases S, K, T and memos M1-M4 with PPR scores (M2 0.161, M1 0.084, M3 0.083, M4 0.006), illustrating that PPR returns a ranking rather than a complete set." />
</a>

`M2` rightly ranks first, yet `M4` still gets a non-zero score, HippoRAG 2 cuts off after top-5 (dropping at least 4 of our 9 note-only Q2 claims), and date-window filtering still falls back to the reader LLM. Graph retrieval produces ranked candidates, not complete sets. Likewise, for Q4, precomputed global communities over *all* memos cannot filter to "2026 suspected fraud claims (116 rows)"; filter with SQL first, and reserve global GraphRAG for filtered subsets numbering in the tens of thousands.

## 8. When GraphRAG's advantage is real: controlled evaluations

Independent controlled benchmarks show that much of GraphRAG's headline lift disappears once experimental conditions are equalized:

| Condition inflating GraphRAG gains | What happens when controlled |
|---|---|
| **3–4x more retrieved tokens than vector RAG** | Matching tokens brings MultiHop-RAG overall accuracy nearly even (GraphRAG leads on temporal, RAG on inference), while RAG still leads ODSum-Story ([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371)) |
| **Fixed presentation order to LLM judge** | Averaging both A/B orders erases the comprehensiveness win (GPT-4o flipped 0.97 -> 0.12, mean 0.54) ([Han et al.](https://arxiv.org/abs/2502.11371)) |
| **Mixing simple lookups with multi-hop/summary** | Reranked vector RAG wins fact lookup; HippoRAG 2 wins complex reasoning and GraphRAG Local wins contextual summary ([GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)) |
| **Curated KGs or trained retrievers** | Untrained LLM-extracted GraphRAG / HippoRAG 2 can trail vector RAG ([Graph-R1, ICML 2026](https://arxiv.org/abs/2507.21892)) |

### 1) Matching retrieval tokens shrinks the gap (Han et al., KDD 2026)

[Han et al. (KDD 2026 v4)](https://arxiv.org/abs/2502.11371) standardized chunking (~256 tokens), embeddings (`text-embedding-ada-002`), top-10 retrieval, graph construction (`GPT-4o-mini`) and generators (`Llama-3.1-8B/70B`).

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Controlled comparison in Han et al. (KDD 2026) on single-hop (NQ) and multi-hop (MultiHop-RAG) QA. Vector RAG leads on single-hop QA while HippoRAG 2 leads on multi-hop QA">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1 comparing RAG, RaptorRAG, Community-GraphRAG (Local) and HippoRAG 2 across Rerank, Vanilla and IRCoT on NQ and MultiHop-RAG." />
</a>

*Figure: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371) (KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

On Llama-3.1-8B, vector RAG led single-hop NQ (64.78 vs. Local 63.01), while MultiHop-RAG ordered HippoRAG 2 (70.27) > Local (69.01) > RAPTOR (68.78) > RAG (67.02) > Global (64.40), with Global scoring only 19.27 on unanswerable Null queries vs. RAG's 96.01. In Appendix C (Llama-3.1-70B, measured on two datasets with one extractor and one generator), Community-GraphRAG naturally pulled 2.7–4.5x more tokens than vector RAG (9,770 vs. 3,631 on MultiHop-RAG; 10,244 vs. 2,279 on ODSum-Story). Once vector RAG was given the same token budget, MultiHop-RAG overall accuracy converged (RAG 71.01 vs. GraphRAG 71.17; before token matching, RAG was 65.77), with GraphRAG ahead on temporal questions (49.06 vs. 43.74), RAG ahead on inference (95.96 vs. 92.03), and RAG ahead on ODSum-Story summarization on both ROUGE-2 (11.34 vs. 9.61) and BERTScore (85.73 vs. 84.71). Meanwhile, Community-GraphRAG still took 41x longer to index (5,560 s vs. 135 s).

### 2) Task difficulty and LLM judge order bias

- **GraphRAG-Bench ([ICLR 2026](https://arxiv.org/abs/2506.05690)):** Evaluating NCCN clinical guidelines and Gutenberg novels across four difficulty levels, on the novel split (GPT-4o-mini) reranked vector RAG won fact retrieval (60.92 vs. HippoRAG 2 60.14 / GraphRAG Local 49.29), HippoRAG 2 won complex reasoning (53.38 vs. RAG 42.93), and GraphRAG Local won contextual summary (64.40 vs. RAG 51.30).
- **Judge order bias:** On QMSum, reversing answer presentation order flipped GPT-4o's GraphRAG-Local comprehensiveness win rate from 0.97 to 0.12 (mean 0.54; a stronger GPT-5.4 judge still showed bias). Order-corrected summaries favored Global on diversity, while vector RAG led on comprehensiveness.

### 3) Curated KGs, trained retrievers and KAG

Many studies reporting large graph wins use curated KGs (Freebase, Wikidata) or task-trained retrievers rather than off-the-shelf LLM-extracted graphs. In the table below, PCST (Prize-Collecting Steiner Tree) optimizes a connected subgraph maximizing node/edge prizes minus edge costs, and GRPO (Group Relative Policy Optimization) updates a policy using relative rewards across sampled responses.

| Method | Graph source | Where the LLM decides | Extra training |
|---|---|---|---|
| **ToG** ([ICLR 2024](https://arxiv.org/abs/2307.07697)) / **ToG-2** ([2024](https://arxiv.org/abs/2407.10805)) | Curated KG (+ document chunks) | Pruning, stopping and answering at every hop (up to 22 / 9 calls per query) | None |
| **RoG** ([ICLR 2024](https://arxiv.org/abs/2310.01061)) | Curated KG | Fine-tuned LLM plans relation paths (BFS, Breadth-First Search, executes) | 38 h LLaMA2-7B |
| **G-Retriever** ([NeurIPS 2024](https://arxiv.org/abs/2402.07630)) | Text-attributed graph | Answering only (PCST selects subgraph) | GNN (Graph Neural Network) + projector |
| **GNN-RAG** ([2024](https://arxiv.org/abs/2405.20139)) | Curated KG | Answering only (trained GNN selects candidates) | GNN |
| **Graph-R1** ([ICML 2026](https://arxiv.org/abs/2507.21892)) | GPT-4o-mini extracted hypergraph | RL-trained Qwen2.5 policy iterates reasoning and queries | Per-dataset GRPO |

ToG (GPT-4) reached 82.6 Hits@1 (exact match of the top answer) on WebQSP, yet across three datasets ~20% of correct answers came from the LLM's parametric memory alone and replacing LLM pruning with BM25 or SentenceBERT in ChatGPT-based ToG dropped scores on CWQ and WebQSP subsets by an average of 8.4% and 15.1%. Graph-R1 (7B) averaged 57.82 F1 across six QA sets, beating RL chunk retriever Search-R1 (46.19), while untrained GraphRAG (24.87) and HippoRAG 2 (25.49) trailed vector RAG (32.05) in the same table. Variants such as [PathRAG](https://arxiv.org/abs/2502.14902), [KET-RAG](https://arxiv.org/abs/2502.09304), [MiniRAG](https://arxiv.org/abs/2501.06713) and Amazon's [Lexical Graph](https://arxiv.org/abs/2506.08074) target narrower bottlenecks mostly under author-run evaluations.

KAG (Knowledge Augmented Generation, [Ant Group, 2024](https://arxiv.org/abs/2409.13731)) unifies an expert schema layer, an OpenIE layer, and raw chunks under one type system and executes logical forms for retrieval, computation and reasoning. However, its public [2Wiki schema](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema) defines only generic entity types, expert-layer gains were reported only on two private internal deployments (492 e-government cases at 91.6% precision vs. NaiveRAG 66.5%, and an e-health case with no baseline), and even with explicit calculation operators, any fact missed during graph extraction still drops out of the sum.

### 4) Aggregation limits and non-English extractors

- **Aggregation weakness:** No public study directly benchmarks GraphRAG, LightRAG or lexical graphs on database-grounded `GROUP BY` queries, but <25% graph counting accuracy and ~1/3 missing gold entities point to structural fragility. (By contrast, [StructRAG](https://arxiv.org/abs/2410.08815)'s Loong results, where Microsoft GraphRAG with Qwen-72B-Instruct scored 0.00 exact match (EM) across all four length sets on spotlight locating and comparison, are not aggregation evidence because those tasks are not aggregations; on clustering, the closest task, GraphRAG beat RAG on the shortest Set 1 at 0.14 vs. 0.05 before dropping to 0.00 on the three longer sets.) Leave counts and sums to a deterministic engine.
- **Non-English extractors:** Almost all GraphRAG benchmarks are English, and [Microsoft GraphRAG's docs](https://microsoft.github.io/graphrag/index/methods/) note that FastGraphRAG's NLTK/regex noun-phrase extractor is primarily tuned for English. Spacing and suffix variants in Korean (and other agglutinative languages) fragment exact-match nodes unless you validate extraction on sample documents and add custom entity normalization.

## 9. Practical design: choosing and combining both paths, and conclusions

Path A (structured querying) and Path B (graph retrieval) are complements, not rivals. The guiding design rule is simple: push the stochastic boundary as far upstream as possible, narrow what the LLM chooses at that boundary, and blend both paths according to the question type.

### Path A vs. Path B at a glance

| Criterion | Structured data querying (Path A: A-1/A-2/A-3) | Graph retrieval (Path B: GraphRAG) |
|---|---|---|
| **Source of knowledge** | Human-designed & verified ontology, mappings, metrics | LLM-extracted entities, edges & summaries |
| **Build-time boundary** | None (rule mapping) or before human review | End of build (rebuilds can differ) |
| **Query-time boundary** | Right after query (A-1/A-2) or name selection (A-3) | After writing the final answer |
| **Data movement** | None (VKG / semantic layer) or optional load | Duplicated into chunks, graph, summaries, vectors |
| **Aggregation & filtering** | Exact engine computation | Weak (missing entities + LLM counting errors) |
| **Multi-hop relationships** | Complete set for modeled table paths | Ranked candidates for text-only links |
| **Rule judgment** | Deterministic SHACL / rule checks | Evidence passage retrieval (text judgment stays with LLM/human) |
| **Global summary** | Out of scope | Primary strength (needs external structured filters) |
| **Freshness / update cost** | Live source / human edits to model | Stale until re-indexed / LLM calls per changed chunk |
| **Failure mode** | Refusal or empty result (watch silent unmapped queries) | Plausible prose built from partial evidence |
| **Evaluation** | Execution accuracy + refusal rate | Ground-truth F1 or order-debiased judge |

### Three ways to combine Path A and Path B

1. **Question-type routing:** Route statistics to tables or metric compilation and text synthesis to graphs ([StructRAG, 2024](https://arxiv.org/abs/2410.08815); AWS's tiered router in Context Ontology Accelerator (COA), detailed in [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean)). Always measure router accuracy separately.
2. **Splitting operations inside one query:** Let SQL filter and aggregate while the LLM reads text. SUQL ([Stanford, 2023](https://arxiv.org/abs/2311.09818)) lifted multi-condition restaurant QA from 63.4% to 90.3%, and TAG ([UC Berkeley & Stanford, 2024](https://arxiv.org/abs/2408.14717)) reached 0.55 exact match on 80 BIRD-derived questions vs. 0.17 text-to-SQL and 0.00 row-embedding RAG (note that 0.55 was achieved with per-question hand-crafted pipelines, not an automated planner).
3. **Extract facts into a table, then aggregate in SQL:** SRAG ([HKUST(GZ), 2025](https://arxiv.org/abs/2503.01346)) tabulates extracted multi-entity facts before running SQL on [MEBench](https://arxiv.org/abs/2502.18993), reaching 88.9% overall and 90.8% on statistics questions vs. 59.3% for GPT-4 RAG. *(By contrast, [HybridRAG](https://arxiv.org/abs/2408.04948) merges vector and KG text snippets inside Path B, leaving the boundary after answer generation.)*

### Final Q1–Q4 blueprint and the 7-step Q4 pipeline

Only Q1 finishes inside a single path; Q2, Q3 and Q4 all use Path A to bound the scope and Path B to fill in document evidence:

| Question | Type | Chosen path | Why |
|---|---|---|---|
| **Q1.** Paid claims by region last quarter | Aggregation | A-3 Semantic layer compilation | LLM picks metric/dimension names; engine locks join, grain & sum |
| **Q2.** Related claims (`CL00044`, same shop & adjuster, ±365 d) | Relationship | A-1 `graph/mapped` + note entity linking (`graph/extracted`) | Complete 47 table matches + 9 provenance-tagged note matches = 56 (reported with linking precision & unlinked count) |
| **Q3.** Covered under Article 4? | Rule judgment | SHACL-SPARQL (dates) + cited SHACL (license) + Path B evidence -> human (intent/racing) | Separates deterministic checks from textual interpretation; surfaces pending reasons |
| **Q4.** Recurring fraud schemes this year | Global summary | SQL filter (A) -> scheme discovery (B) -> human approval -> LLM labeling -> human audit -> SQL count (A) | Narrows to 116 claims first; counts come strictly from SQL |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Seven-step hybrid pipeline for Q4 across engine, LLM and human stages. The query-time stochastic boundary sits after step 4 (labeling); counts come from SQL over audited labels (116 claims total in synthetic data)">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Seven-step Q4 hybrid flowchart: (1) SQL filters 116 claims, (2) LLM discovers candidate fraud schemes, (3) human approves SKOS taxonomy, (4) LLM labels each note with quote (stochastic boundary), (5) human audits labels, (6) SQL counts 33/36/47, (7) code verifies LLM summary numbers and quotes against rows." />
</a>

Walking Q4 step by step:
1. **Structured filter (engine):** Filter 2026 `fraud_suspect = true` claims (116 rows).
2. **Scheme discovery (LLM):** Read those 116 short notes directly or via map-reduce to propose candidate schemes (reserve global GraphRAG for filtered sets in the tens of thousands).
3. **Taxonomy approval (human):** Lock the approved schemes as SKOS concepts.
4. **Per-note labeling (LLM, query-time boundary):** Assign one approved label and verbatim quote per note (or mark uncategorized).
5. **Label audit (human):** Audit all 116 (or a stratified sample at scale) and report label accuracy alongside the summary.
6. **Aggregation (SQL):** Count audited labels deterministically in SQL.
7. **Summary + code verification (LLM + code):** Verify every number, scheme name and quote in the final prose summary against steps 4 and 6.

| Approved fraud scheme | SQL count | Sample supporting quote from adjuster note |
|---|---|---|
| Staged rear-end collision | 33 | Rear-end impact right after sudden braking; 3 occupants in the other vehicle treated at the same clinic |
| Inflated parts claim | 36 | Replaced parts listed on estimate exceed damage visible in inspection photos |
| Fabricated rental duration | 47 | Rental period exceeds repair duration by 9 days; rental company shares address with repair shop |
| **Total** | 116 | *(Each synthetic claim has exactly one scheme; in production, reconcile multi-label and uncategorized rows)* |

*(Note: the 33 staged rear-end collisions reflect third-party fraud indicators and are distinct from the 12 insured-intent exclusions counted in Q3.)*

### Conclusions: what is proven, what is not, and a 5-step rollout

Reproducible, verifiable agent answers come down to verified business meaning and a tight, upstream stochastic boundary.

Where evidence is strong is Path A (even though current numbers lean on Sequeda insurance benchmarks plus SPC and OntologyBench preprints, with independent production semantic-layer studies still scarce). Governed metric compilation yields reproducible numbers, reviewed R2RML mappings give complete relational coverage, SHACL enforces closed-world data integrity where OWL will not, and Path B earns its keep on text-only candidate links and filtered corpus summaries.

Four unproven areas to watch:
1. **Unverified LLM model building:** Unverified LLM-built ontologies (CQ4OE) and semantic models (OntologyBench) do not reliably improve accuracy, and bad joins actively hurt it.
2. **Universal GraphRAG superiority:** Token-matched, order-debiased comparisons sharply narrow GraphRAG's edge over vector RAG, leaving real wins mainly in temporal or multi-hop reasoning and summary diversity.
3. **Production router accuracy:** Public benchmarks measuring Path A vs. Path B router accuracy in live systems are still missing.
4. **Non-English extraction quality:** Korean (and other non-English) extraction quality remains unmeasured and requires sample human inspection plus custom normalization.

Five practical rollout steps:
1. **Curate a golden evaluation set** from real query logs across all four question types.
2. **Start with a semantic layer for aggregations** and reconcile metrics against finance reports.
3. **Scope ontologies via CQs + SHACL** for relationship and rule questions, gated by CI and human review.
4. **Combine structured filters with graph retrieval** for text-only relations and global summaries, always benchmarking against token-matched vector RAG.
5. **Enforce access control in the database/execution engine:** OWL, SHACL and semantic layers have no row- or column-level authorization semantics and can be bypassed by raw SQL tools or write-privileged credentials, so enforce permissions in the execution engine using the caller's identity.

Like the lesson of Cyc, modeling the entire world upfront fails. Start from the questions you must answer, verify only the meaning those questions require, and place it beside the data. For how AWS services (Amazon Neptune, Bedrock Knowledge Bases, `graphrag-toolkit`, COA and AWS Context) implement these boundaries in code, continue to [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean).

## References

### 1. Why these four concepts belong in the same conversation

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

### 2. Two criteria for choosing an architecture: verification and the stochastic boundary

- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/) — W3C, 2012
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Ohio State University, Stanford University, 2024
- [A Methodology for Selecting and Composing Runtime Architecture Patterns for Production LLM Agents](https://arxiv.org/abs/2605.20173) — single-author preprint, 2026
- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — single-author preprint, 2026
- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. Ontology (OWL) and data validation (SHACL): why you need both

- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [A Translation Approach to Portable Ontology Specifications](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf) — Stanford KSL, 1993
- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Data & Knowledge Engineering 25(1-2), 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Univ. of Oxford et al., 2012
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

### 4. Building and verifying ontologies in practice: CQs and release gates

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
- [Large Language Models Assisting Ontology Evaluation](https://arxiv.org/abs/2507.14552) — Linköping Univ., Univ. of Bologna et al., 2025
- [Cyc](https://en.wikipedia.org/wiki/Cyc) — Wikipedia
- [A Review of the Semantic Web Field](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/) — Kansas State Univ., 2021

### 5. Two ways to build a knowledge graph: table mapping vs. text extraction

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al., ACM Computing Surveys, 2021
- [ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html) — Information technology, Database languages, GQL
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO, 2023
- [Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview) — Google Cloud, checked 2026-12-14
- [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries) — Spanner documentation
- [Neo4j Cypher Manual, CREATE](https://neo4j.com/docs/cypher-manual/current/clauses/create/) — Neo4j Cypher Manual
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

### 6. Structured data querying (Path A): three ways to let the engine compute

- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Southeast University et al., IJCAI 2026
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Sapienza University of Rome, Free University of Bozen-Bolzano, JAR 2007
- [Exponential Lower Bounds and Separation for Query Rewriting](https://arxiv.org/abs/1202.4193) — Kikot, Kontchakov, Podolskii & Zakharyaschev, 2012
- [The Price of Query Rewriting in Ontology-Based Data Access](https://doi.org/10.1016/j.artint.2014.04.004) — Gottlob et al., Artificial Intelligence, 2014
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [The DL-Lite Family and Relations](https://arxiv.org/abs/1401.3487) — Free University of Bozen-Bolzano et al., JAIR 2009
- [SQL's Three-Valued Logic and Certain Answers](https://doi.org/10.4230/LIPIcs.ICDT.2015.1) — Libkin, ICDT 2015
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [Wretblad et al., 2024](https://arxiv.org/abs/2408.04691) — Synthetic SQL Column Descriptions and Their Impact on Text-to-SQL Performance
- [dbt join logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs, checked 2026-12-14
- [LookML](https://cloud.google.com/looker/docs/what-is-lookml) — Looker documentation
- [Cube](https://cube.dev/docs/product/data-modeling/overview) — Cube documentation
- [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake documentation
- [dbt MCP available tools](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt documentation
- [dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt documentation
- [Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube documentation
- [SAP BusinessObjects: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP documentation
- [Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Additive, semi-additive, non-additive facts
- [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175) — Summarizability in OLAP and Statistical Data Bases
- [dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt documentation
- [Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149) — Semantic Layers for Reliable LLM-Powered Data Analytics
- [Pillai, 2026](https://arxiv.org/abs/2608.26157) — GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics
- [dbt, Validations](https://docs.getdbt.com/docs/build/validation) — dbt documentation
- [dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests) — dbt documentation
- [Getting Started with Apache OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi) — Snowflake, 2026
- [dbt, Groups](https://docs.getdbt.com/docs/build/groups) — dbt documentation

### 7. Graph retrieval over unstructured text (Path B): how four GraphRAG methods work

- [Peng et al., 2024](https://arxiv.org/abs/2408.08921) — Graph Retrieval-Augmented Generation: A Survey
- [Han et al., 2025](https://arxiv.org/abs/2501.00309) — Retrieval-Augmented Generation with Graphs (GraphRAG)
- [Fast unfolding of communities in large networks](https://arxiv.org/abs/0803.0476) — Université catholique de Louvain, 2008
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473) — Leiden University CWTS, 2019
- [Microsoft GraphRAG hierarchical_leiden.py](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26) — commit 51363e0
- [Fortunato & Barthélemy, PNAS, 2007](https://doi.org/10.1073/pnas.0605965104) — Resolution limit in community detection
- [An Analytical Comparison of Approaches to Personalizing PageRank](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf) — Stanford University, 2003
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023
- [microsoft/graphrag README (@ 51363e0)](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md) — Microsoft, 2026
- [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/) — Microsoft Research, 2024
- [GraphRAG: Improving global search via dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) — Microsoft Research, 2024
- [LazyGraphRAG: Setting a new standard for quality and cost](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) — Microsoft Research, 2024
- [When will LazyGraphRAG arrive? (issue #1512)](https://github.com/microsoft/graphrag/issues/1512) — Microsoft, 2025
- [LightRAG operate.py](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py) — commit 8c75ca6
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) — Ohio State University, 2025
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) — Stanford University, 2024

### 8. When GraphRAG's advantage is real: controlled evaluations

- [Think-on-Graph](https://arxiv.org/abs/2307.07697) — IDEA Research, 2023
- [Think-on-Graph 2.0](https://arxiv.org/abs/2407.10805) — IDEA Research, 2024
- [Reasoning on Graphs](https://arxiv.org/abs/2310.01061) — Monash University, Griffith University, 2023
- [G-Retriever](https://arxiv.org/abs/2402.07630) — NUS, University of Notre Dame, Meta AI et al., 2024
- [GNN-RAG](https://arxiv.org/abs/2405.20139) — University of Minnesota, 2024
- [Graph-R1](https://arxiv.org/abs/2507.21892) — BUPT et al., 2025
- [PathRAG](https://arxiv.org/abs/2502.14902) — BUPT, 2025
- [KET-RAG](https://arxiv.org/abs/2502.09304) — 2025
- [MiniRAG](https://arxiv.org/abs/2501.06713) — HKU, 2025
- [Hierarchical Lexical Graph for Enhanced Multi-Hop Retrieval](https://arxiv.org/abs/2506.08074) — Amazon, 2025
- [KAG](https://arxiv.org/abs/2409.13731) — Ant Group, 2024
- [TwoWiki.schema (OpenSPG/KAG @ e162ce1)](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema) — Ant Group, 2025
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiamen University, Hong Kong Polytechnic University, 2025
- [StructRAG](https://arxiv.org/abs/2410.08815) — ISCAS, Alibaba, 2024
- [GraphRAG Indexing Methods](https://microsoft.github.io/graphrag/index/methods/) — Microsoft, 2026

### 9. Practical design: choosing and combining both paths, and conclusions

- [SUQL](https://arxiv.org/abs/2311.09818) — Stanford, 2023
- [Text2SQL is Not Enough: Unifying AI and Databases with TAG](https://arxiv.org/abs/2408.14717) — UC Berkeley, Stanford University, 2024
- [MEBench](https://arxiv.org/abs/2502.18993) — HKUST(GZ), China Mobile, 2025
- [SRAG](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
- [HybridRAG](https://arxiv.org/abs/2408.04948) — Sarmah et al., 2024
