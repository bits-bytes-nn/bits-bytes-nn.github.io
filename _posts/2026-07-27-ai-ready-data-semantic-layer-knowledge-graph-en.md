---
layout: post
title: "Four Pillars of AI-Ready Data: Catalogs, Semantic Layers, Ontologies and Knowledge Graphs (Part 1)"
seo_title: "Four Pillars of AI-Ready Data: Catalogs, Semantic, Ontology, KG (Pt 1)"
description: >-
  A practical guide to the four pillars of AI-Ready Data—catalogs and glossaries, semantic layers,
  ontologies (OWL/SHACL) and knowledge graphs—and how enterprise questions flow across them.
date: 2026-07-27 11:59:59
modified: 2026-12-20
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: en
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*Disclosure: I work at AWS (Amazon Web Services). The interpretations and assessments here are my own, not an official AWS position. First published in July 2026 and reorganized around the four AI-Ready Data pillars in December 2026. AWS implementations are covered in [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean), and Graph DB fundamentals, GraphRAG algorithms, controlled benchmarks and AWS GraphRAG tooling are covered in [The Complete Guide to Knowledge Graphs and GraphRAG: From Graph DB 101 to Algorithms, Benchmarks and AWS](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean).*

## TL;DR

- When AI agents fail on enterprise data, the bottleneck is rarely model intelligence; it is missing business meaning. A database schema lists tables and columns, not what code values mean or which join path matches finance's definition.
- AI-Ready Data rests on four distinct pillars: catalogs and glossaries narrow discovery and schema linking; semantic layers compile governed metrics and joins into SQL; ontologies (OWL + SHACL) formalize concepts, logical axioms and closed-world data integrity; and knowledge graphs hold actual entity-relationship networks (either mapped from tables or extracted from text).
- Two practical criteria clarify almost every architecture choice: whether a human or an executable check has verified the knowledge, and where the stochastic boundary (the last point where an LLM can alter the output) sits at build time and query time, along with how wide the LLM's choice space is at that boundary.
- A business question starts in the catalog for discovery and schema linking, then branches by question type: aggregations go to semantic-layer compilation, relationships and deterministic rules go to mapped KGs / OBDA / SHACL, and text-only clues or corpus-wide summaries go to GraphRAG after structured filtering narrows the scope.
- Because OWL assumes an open world ("unrecorded means unknown"), it never flags missing or duplicate links as errors. Closed-world integrity belongs to SHACL, and LLM-drafted ontologies or semantic models become verified knowledge only after passing both automated checks and human review.

*Reading guide: For the conceptual big picture, read sections 1–4, the question-flow diagram and "Five mechanisms that protect accuracy" in section 7, and the practical blueprint in section 8. Return to sections 5–7 whenever you want to inspect description-logic notation, SHACL rules, or virtual knowledge graph SQL rewriting in detail.*

## 1. The four pillars of AI-Ready Data and why schema-only LLMs stumble

Hand an LLM your company's database schema and ask, "What was our total paid claim amount by region last quarter?" You will usually get syntactically valid SQL—and a number that does not match finance's report. The model did not forget SQL; the schema simply never told it what your business means by "paid claim", "region", or "last quarter".

Catalogs and glossaries, semantic layers, ontologies and knowledge graphs show up together in AI-Ready Data architectures because each fills a different slice of that missing business meaning. Let us ground the entire discussion in one auto-insurance example.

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

Alongside the tables sit three kinds of unstructured documents: standard policy terms (Articles 1–5), adjuster notes, and accident reports. Article 4 lists four exclusions not covered by the policy: intentional acts, unlicensed driving, racing or test driving, and losses outside the policy period. Some claims leave `shop_id` empty in the table, recording the repair shop only inside an adjuster note such as *"The insured stated that the tow driver directed the vehicle to Daeseong Motors Branch 7 (S07)."*

Give an agent only those eight DDL (`CREATE TABLE`) statements and ask for "total paid claim amount by region last quarter", and it immediately faces four undocumented forks:

1. **Which amount column?** Actual payout (`payment.paid_amount`) or claimed amount (`claim.claimed_amount`)?
2. **Which region column?** Accident region (`claim.loss_region`), customer residence (`customer.region`), repair shop region (`repair_shop.region`), or agency region (`agent.branch_region`)?
3. **Which date defines a quarter?** Payout date (`payment.paid_date`) or loss date (`claim.loss_date`)?
4. **Which status values count?** Which values of `claim.status` (`paid`, `in_review`, `denied`) qualify under company policy?

Enterprise questions span four distinct types, each with its own standard for a right answer:

| Type | Insurance example question | What a right answer requires |
|---|---|---|
| **Aggregation** | Q1. Total paid claim amount by region last quarter? | Exact numbers counting every qualifying row under the agreed definition |
| **Relationship** | Q2. Other claims sharing both the same repair shop and adjuster as `CL00044`, within 365 days (before or after) of its `report_date`? | A complete, non-missing set of qualifying claims |
| **Rule judgment** | Q3. Is this accident covered under the standard policy terms? | A judgment backed by specific policy clauses and factual evidence |
| **Global summary** | Q4. What recurring fraud patterns appear in suspected fraud claims this year? | A synthesis of patterns scattered across many notes |

Q1 can be checked directly against finance's ledger. Q4 has no predefined answer list until someone reads the notes to discover what patterns exist; only after a human approves a pattern taxonomy can you count cases per pattern, and those counts depend on labeling accuracy. Q2 and Q3 sit in between: Q2 is exact for links stored in tables but must read notes for missing `shop_id` rows, while Q3 mixes deterministic date checks with clause interpretation.

### Distinguishing the four pillars of AI-Ready Data

| Pillar | Everyday analogy | What it actually does | Role in the insurance example |
|---|---|---|---|
| **1. Catalog & Glossary** | Library index + synonym dictionary | Tracks technical metadata, lineage, data contracts, owners and business synonyms (SKOS) to narrow discovery | Ties "paid claims", "claim payouts" and `payment.paid_amount` to narrow candidate tables and columns |
| **2. Semantic Layer** | Governed metric calculator | Declares metrics, dimensions, grain and join paths over warehouse tables and compiles requests into deterministic SQL | Locks "total paid claims = `SUM(payment.paid_amount)` by `claim.loss_region`" in code |
| **3. Ontology (OWL + SHACL)** | Business dictionary + logic & integrity rulebook | Formally defines concepts, relationships, logical axioms (OWL) and closed-world constraints (SHACL) | Defines "every claim belongs to a policy" and validates "loss date falls within policy period" |
| **4. Knowledge Graph** | Network of facts tied with string | Stores actual entities (nodes) and links (edges) as a queryable graph (mapped from tables or extracted from text) | Connects `Claim CL00044` -> (`repairedAt`) -> `Shop S07` and (`handledBy`) -> `Adjuster AJ03` |

Where does GraphRAG fit? Rather than a fifth data pillar, GraphRAG is a retrieval technique operating on the *text-extracted* side of Pillar 4 (Knowledge Graphs). Because mapped knowledge graphs and LLM-extracted knowledge graphs behave completely differently, this post separates them throughout and links to [The Complete Guide to Knowledge Graphs and GraphRAG: From Graph DB 101 to Algorithms, Benchmarks and AWS](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean) for Graph DB fundamentals, GraphRAG algorithms, controlled benchmarks and AWS GraphRAG implementations.

### Empirical evidence: how often schema-only LLMs fail on real enterprise data

#### 1) 16.7% vs. 54.2%: business rules hidden inside mapping files

Researchers at data.world tested this exact P&C insurance domain in 2023 ([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). Using 13 tables from the Object Management Group (OMG) P&C standard model and 43 questions spanning simple lookups vs. metrics and small (<=4 tables) vs. large (>=5 tables) schemas, they compared zero-shot GPT-4 on DDL-only SQL vs. OWL-guided SPARQL executed through data.world's virtualization engine. Execution accuracy was 16.7% for SQL vs. 54.2% for SPARQL; on questions requiring five or more tables, SQL scored 0% while SPARQL reached 35.7% on lookups and 38.5% on metrics.

The lift came from 17 R2RML (W3C, 2012) SQL mappings hidden behind the virtualization engine. For instance, an `Agent` was not a standalone table, but rows in `agreement_party_role` filtered by `party_role_code = 'AG'`:

```turtle
# Excerpt from Sequeda et al. (2023) appendix R2RML mapping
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

The SPARQL model simply selected `Agent` and the engine injected the join and `'AG'` filter, while the DDL-only SQL model never saw `'AG'`. Because the paper did not include an ablation passing the same mapping rules to SQL, the lesson is not "SPARQL beats SQL", but the payoff of encoding business semantics upfront. In a 2024 follow-up, adding a deterministic ontology validator (OBQC) plus up to three repair retries and abstaining ("I don't know") on failure lifted accuracy from a 42.88% unvalidated baseline to 72.55% (8% abstention, 19.44% wrong), showing both the power of pre-execution checks and >11-point run-to-run variance on identical zero-shot setups ([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)).

#### 2) Around 10% on real enterprise warehouses: BEAVER and noisy public benchmarks

BEAVER v3 (May 2026, MIT, Harvard, TU Munich, Intel and AWS AI) gathered 9,128 question–SQL pairs (254 real logs/reports + expert-verified templates) across three real private enterprise warehouses averaging 101.5 tables per database ([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). A GPT-5.2 agent achieved 10.8% execution accuracy and the best system (ReFoRCE + Claude 4.5 Sonnet) reached 11.4%, despite scoring 62.9% on public Spider 2.0. Even with gold hints for tables, join keys, columns, domain knowledge and decomposition, GPT-5.2 reached only 30.1%. In ReFoRCE's breakdown, implicit join-key discovery (35.5%) and domain knowledge (20.4%) lagged far behind table (70.1%) and column (61.6%) selection (operating on embedding-retrieved table subsets).

Public leaderboards can also mislead: UIUC's CIDR 2026 audit found annotation errors in 52.8% of BIRD Mini-Dev and 66.1% of 121 public-gold Spider 2.0-Snow questions, shuffling the top five agents by up to three ranks once 100 BIRD Dev questions were fixed ([Jin et al., 2026](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf)). Even before SQL generation, Google's Metadata Reasoner (v3, Oct 2026) showed that actively querying lineage, quality metrics, usage patterns, glossaries and ontologies lifted KramaBench table discovery to 88.63% F1—10.73 points above Agentic SQL ([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)).

#### 3) What "AI-Ready Data" actually means

Gartner's 2025 definition required AI-ready data to represent its target use case and prove readiness via metadata ([Gartner, 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)); in May 2026 Gartner sharpened the focus to semantics, stating that schema-only models lack business context for agentic AI ([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)). (Their headline "60% project abandonment" and ROI percentages are forecasts, not measurements.) Open standards already encode readiness metadata: [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/) for data contracts, [OpenLineage](https://openlineage.io/docs/spec/object-model/) for execution lineage, and Data Mesh data product principles ([Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html)). In this post, AI-Ready Data means data whose business meaning for a defined set of questions is encoded in machine-readable form alongside the data and verified.

## 2. Two criteria for choosing an architecture: verification and the stochastic boundary

Every semantic component can be classified by just two questions:
1. **Verification:** Has a human or an executable check verified this knowledge, or are we trusting unverified LLM extraction?
2. **Stochastic boundary:** Where does the LLM's last output-changing judgment end (at build time and at query time), and how wide is its choice space at that boundary?

### Seeing the two criteria in action on Q1

Compare two ways to answer Q1 ("total paid claim amount by region last quarter"):
- **Approach 1 (DDL-only text-to-SQL):** The LLM writes the entire SQL query—amount column, region column, join path and status filter—and the database merely runs it.
- **Approach 2 (Semantic layer):** The data team pre-defines and verifies `total_paid_amount` (`SUM(payment.paid_amount)`), `claim__loss_region` (`claim.loss_region`) and their join path in code. At query time, the LLM picks only governed metric and dimension names, and the engine deterministically compiles the SQL.

In text-to-SQL, the LLM stops deciding only after the SQL is complete; in a semantic layer, it stops before SQL is generated. Returning the raw rows alongside any prose summary and verifying every number in code keeps the boundary firmly before SQL compilation.

### Criterion 1: verified knowledge vs. unverified extraction

**Verified knowledge** is either attested as true by a domain owner or checked by an executable test over actual data. **Unverified extraction** is LLM output fed directly into querying without human review. Notice that authorship does not decide verification: an LLM draft becomes verified knowledge once a human reviews and approves it, whereas a structural shape check (like SHACL) validates completeness, not factual truth against a source note. In OntologyBench (Dec 2026, HKUST & HKBU), giving agents a human-verified YAML semantic model lifted accuracy by 8.2–13.2 points over raw data, whereas letting agents build and use their own unverified models produced no statistically significant gain ([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). (The verified models were drafted with awareness of benchmark questions, so part of the gain also reflects coverage.)

### Criterion 2: the stochastic boundary (build time and query time)

The **stochastic boundary** is the last point where an LLM's probabilistic judgment can alter numbers, lists, verdicts or citations. Everything downstream is deterministic code—or a versioned human approval.

- **Build-time boundary:** The last point where an LLM shapes the knowledge artifact; determines whether rebuilds are reproducible.
- **Query-time boundary:** The last point where an LLM shapes the answer; determines repeatability and where debugging starts.

Choice-space width matters just as much as boundary location. Both OBDA (LLM writes SPARQL -> engine compiles SQL) and a semantic layer place the boundary before SQL generation, yet OBDA lets the LLM write free-form joins and filters whereas a semantic layer restricts it to picking names from a governed catalog. (Benchmarks later compare full systems rather than isolating choice-space width alone.) At build time, W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/) has no build-time boundary (100% reproducible, blind to code rules like `'AG'`), human-approved LLM drafts place the boundary before review, and raw LLM-extracted triples leave it at the end of the build. Completeness against the source must always be measured separately.

| LLM judgment at build time | Verified | Unverified |
|---|---|---|
| **None** | R2RML mapping generated from keys and reviewed by a human | Regex-parsed adjuster note headers (`policy`, `loss_date`, `adjuster`) loaded without review |
| **Present** | Catalog column descriptions drafted by an LLM and approved by a steward (boundary before review) | Triples extracted from notes by an LLM and loaded directly (boundary at end of build) |

Related terminology is emerging in recent preprints: Srinivasan (2026) formalizes the handoff as the *stochastic-deterministic boundary (SDB)* ([Srinivasan, 2026](https://arxiv.org/abs/2605.20173)), and SPC (Aug 2026) uses *stochastic boundary* ([Ai, 2026](https://arxiv.org/abs/2608.16663)). Here we apply the lens consistently to both build time and query time.

### Placing the four pillars on one map (Path A vs. Path B)

Plotting our four pillars by verification (vertical) and data type (horizontal) separates deterministic structured querying (**Path A**, with A-1 denoting OBDA) from graph-assisted text retrieval (**Path B**).

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Map of all components by verification, data type (structured vs. unstructured), and build-time / query-time stochastic boundaries. Path A is structured querying (A-1 = OBDA over mappings) and Path B is graph retrieval. Unstructured Q2 note links are extracted per note—by rule when a code is present, by LLM otherwise—and queried via A-1 with provenance. Q4's query-time boundary sits after note labeling">
  <img src="/assets/images/ai-ready-map.png" alt="2x2 map with Verified vs Unverified vertically and Structured vs Unstructured horizontally. Semantic layers and mapped knowledge graphs sit in Verified-Structured; document-extracted knowledge graphs sit in Unverified-Unstructured; ontologies span the Verified top row; catalogs and glossaries span the verification boundary. Each component shows its build-time and query-time boundaries and matching questions (Q1-Q4)." />
</a>

Three observations jump off the map: (1) knowledge graphs sit in opposite corners (mapped vs. extracted), (2) catalogs span the verification seam while ontologies bridge structured and unstructured data at the top, and (3) most real questions combine Path A and Path B with explicit provenance.

### Ontology vs. semantic layer: open world vs. closed world

Both ontologies and semantic layers name business entities and links, yet they operate under opposite logical assumptions:
- **Open-World Assumption (OWL):** Absence of a fact means "unknown", not "false" ([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)). Declaring "every claim has exactly one policy" does not fail when a claim lacks a policy link; a reasoner assumes the policy exists unrecorded.
- **Closed-World Assumption (SQL, Semantic Layers & SHACL):** Absence of a row means "does not exist." Summing `payment.paid_amount` counts only rows currently in `payment`.

Meanwhile, Apache Ossie (incubating) is emerging as an open YAML spec placing semantic-layer metrics and ontology concepts side by side ([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)).

## 3. Pillar 1, catalogs and glossaries: the starting line for discovery and schema linking

Before an agent writes a single line of SQL or picks a metric, it must solve a harder first-mile problem: out of hundreds of warehouse tables, which tables and columns actually apply? That is Pillar 1's job.

### Technical metadata vs. business context

Traditional data catalogs auto-harvest **technical metadata** (table names, column types, partition keys, storage locations). Knowing that both `payment.paid_amount` and `claim.claimed_amount` are `DECIMAL` does not tell an agent which one finance reports. Agents need four layers of **business context** attached to those technical assets:
- **Descriptions & synonyms:** Business definitions, department aliases ("paid claims" = "claim payout" = `paid_amount`), and code meanings (`party_role_code = 'AG'`).
- **Lineage:** How a table was produced ([OpenLineage](https://openlineage.io/docs/spec/object-model/)), separating raw staging (`claim_raw`) from curated marts (`claim`).
- **Data contracts & quality:** Machine-readable nullability, uniqueness and freshness SLAs ([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)).
- **Ownership & access scope:** The data steward approving changes and who is authorized to query the asset.

### Three formalization levels: taxonomy, SKOS, ontology

Not every glossary needs full formal logic:
1. **Taxonomy:** A simple hierarchy ("Coverage > Liability > Property Damage") with no logical inference.
2. **SKOS (Simple Knowledge Organization System, W3C, 2009):** A standard RDF (Resource Description Framework—a W3C triple model for subject–predicate–object facts) vocabulary for glossaries using `skos:prefLabel`, `skos:altLabel` (synonyms), `skos:broader` and `skos:related`. Binding business phrases to a governed concept maps natural language onto the right column, though the SKOS spec explicitly notes it is not a formal knowledge representation language and drives no automatic entailment ([W3C, 2009](https://www.w3.org/TR/skos-reference/)).

```turtle
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix glos: <https://example.com/insurance/glossary/> .

glos:PaidClaimAmount a skos:Concept ;
    skos:prefLabel "Paid Claim Amount"@en , "지급 보험금"@ko ;
    skos:altLabel  "Claim Payout"@en , "Actual Paid Amount"@en ;
    skos:scopeNote "Aggregated via SUM(payment.paid_amount); distinct from claim.claimed_amount."@en .
```

3. **Ontology:** Formal classes, properties and logical axioms that drive machine reasoning (covered in section 5).

### Why catalog quality governs first-mile schema linking

Empirical studies confirm that schema linking (mapping natural-language words to tables, columns and code values) is a primary failure mode:
- **Natural-language view names:** Replacing cryptic abbreviations with LLM-naturalized view names lifted schema linking and SQL accuracy across 9 real-world databases (~500 questions) ([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)).
- **Column descriptions:** Adding synthetic column descriptions generated by Qwen2 72B raised GPT-4o accuracy on BIRD from 0.3013 to 0.3678, except on genuinely cryptic columns that still require human domain definitions ([Wretblad et al., 2024](https://arxiv.org/abs/2408.04691)).
- **Enterprise schema-linking errors:** Schema linking accounted for 35.2% of 275 analyzed BEAVER failures, and giving gold table/join/column hints doubled ReFoRCE accuracy from 9.5% to 18.9% ([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)).
- **Active metadata reasoning:** As noted in the KramaBench results above, actively querying lineage, quality metrics, usage patterns and glossaries substantially outperforms vector-only table discovery ([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)).

### What catalogs cannot solve alone

Catalogs narrow discovery, yet leave three gaps open: they do not prevent join fan-out (fan traps, where a one-to-many join duplicates rows and inflates sums, or chasm traps), their natural-language hints still leave SQL generation stochastic, and they know nothing about facts buried inside unstructured notes. Pillars 2–4 address those three gaps.

## 4. Pillar 2, semantic layers: locking Q1 down with metric compilation

A semantic layer declares metrics, dimensions, entities and joins once over warehouse tables, compiling governed requests into dialect-specific SQL while limiting the LLM to picking managed names. As of December 2026, mainstream tools fall into three camps:

| Camp | Where joins & metrics are declared | What the LLM picks | Key limitation |
|---|---|---|---|
| **Metric-centric:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | Entities and metrics on semantic models (engine resolves joins per query) | Metric, dimension & filter names | Joins capped at 2 hops (3 tables) |
| **Model-centric:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | Pre-declared joins inside model/cube files exposed as explores or views | Fields inside an explore/view | Cannot combine fields outside predefined views |
| **Warehouse-native:** [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | Schema objects holding logical tables, relationships, dimensions & metrics | Metrics & dimensions in `SELECT` | Tied to that warehouse |

Agents read and invoke this catalog over APIs or MCP (Model Context Protocol) tools. For example, the dbt MCP server exposes `list_metrics` and `get_dimensions` for discovery, `query_metrics` for execution, and `get_metrics_compiled_sql` so an application or auditor can inspect and re-run the compiled SQL ([dbt MCP available tools](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)).

### Solving Q1 in dbt MetricFlow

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

Because `claim__loss_region` is the only region dimension exposed here, the LLM cannot confuse accident region with customer or shop region. Traversing `payment -> claim -> policy -> customer` takes 3 hops and hits MetricFlow's 2-hop limit, so `customer.region` would be pre-joined onto `claim` ([dbt join logic](https://docs.getdbt.com/docs/build/join-logic)). Out-of-scope questions are refused rather than guessed ([SPC, 2026](https://arxiv.org/abs/2608.16663)).

### Grain, fan traps, chasm traps and additivity

Joining tables at different **grains** (one row per policy vs. one row per payment) causes silent double-counting—the **fan trap**. Policy `P00003` has an annual premium of 1,200,000 KRW and two claim payouts totaling 10,023,366 KRW. A naive join duplicates the policy row twice and reports 2,400,000 KRW; a spine + satellite CTE aggregates each metric at its own grain first:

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

Joining two one-to-many tables through a shared parent (`claim ⋈ policy ⋈ coverage`) triggers a **chasm trap** (`2 × 3 = 6` rows for 2 claims and 3 coverages, [SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)), fixed by the same satellite-CTE pattern. Models must also track **additivity** (additive `paid_amount`, semi-additive month-end reserves, non-additive loss ratio) and disjointness for rollups ([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/); [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175)).

### Evidence, name-selection risk and four validation gates

- **SPC (Aug 2026 preprint):** Prohibits the LLM (`gpt-5.6-luna`) from naming tables, columns, joins or SQL, compiling only bounded plans with fan-out checks. It scored 3/3 on 37/38 (97.4%) ACME insurance questions with 0 wrong-but-executed runs vs. 21/38 (55.3%) and 29 wrong runs for DDL text-to-SQL ([SPC, 2026](https://arxiv.org/abs/2608.16663)). *(Caveats noted by the author: system-level comparison, benchmark-informed compiler, not yet end-to-end reproducible from the public snapshot.)*
- **OntologyBench (Dec 2026 preprint):** Across 311 questions, human-verified Apache Ossie YAML models (722 of 2,105 reviewed high-risk items—34.3%—modified or rejected; 337 logged errors, 2.6% of all draft items) lifted five coding agents by 8.2–13.2 points, while unverified agent-built models showed no gain and join precision <0.80 caused negative transfer ([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)).
- **Name selection remains stochastic:** Adding a 4KB disambiguation guide raised accuracy by 17–23 percentage points in Cube's 100-question benchmark ([Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149)), yet in Cox Automotive's GROUND (2026) benchmark of 40 adversarial queries, even Claude Opus 4.8 properly refused or clarified only 0.86 of the time and hallucinated an undefined YoY metric on all three runs ([Pillai, 2026](https://arxiv.org/abs/2608.26157)). Test name selection separately from SQL execution.
- **Four model validation gates (dbt example):** (1) `dbt sl validate` configuration checks ([Validations](https://docs.getdbt.com/docs/build/validation)), (2) `unique`/`not_null`/`relationships` data tests ([Data tests](https://docs.getdbt.com/docs/build/data-tests)), (3) finance ledger reconciliation tests (including cross-tool checks, as [Snowflake's Apache OSI guide](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi) (preview, OSI 0.1.1—renamed Apache Ossie on incubation) showed four physical-table relationships dropping on a TPC-H round-trip until wrapped in key-aligned views), and (4) explicit [dbt Groups](https://docs.getdbt.com/docs/build/groups) ownership.

## 5. Pillar 3, ontologies and SHACL: formal concepts, reasoning and release gates

While a semantic layer governs table aggregations, an ontology gives structured and unstructured data a formal, shared conceptual and logical vocabulary ([Gruber, 1993](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf); [Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

### A 30-second primer on RDF and Turtle syntax

- **RDF triples:** Every fact is written `subject predicate object .` (e.g., `claim:CL00044 ins:claimOf policy:P00757 .`).
- **IRIs and prefixes:** Global identifiers shortened via `@prefix ins: <...>` into `ins:Claim`.
- **Shortcuts:** `a` means `rdf:type`, `;` reuses the same subject, and `[ ... ]` creates an unnamed blank node.

### T-Box, R-Box and A-Box in the insurance example

Description Logic (DL), the foundation of OWL 2 DL, organizes axioms into three boxes ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)): **T-Box** (classes, properties and constraints), **R-Box** (rules between relationships), and **A-Box** (concrete individual facts).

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

# 2) Object properties and datatype properties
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

# 3) Cardinality axiom: every claim has exactly 1 policy
ins:Claim rdfs:subClassOf [
    a owl:Restriction ;
    owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ;
    owl:onClass ins:Policy
] .
```

```turtle
# R-Box: property chain for claimant + super-property involves
ins:claimant a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

ins:involves   a owl:ObjectProperty .
ins:repairedAt rdfs:subPropertyOf ins:involves .
ins:handledBy  rdfs:subPropertyOf ins:involves .
```

```turtle
# A-Box: valid CL00044 + missing policy CL09001 + two policies CL09002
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

### Why OWL accepts broken rows, plus DL notation and OWL 2 profiles

Because OWL uses the Open-World Assumption and lacks the Unique Name Assumption (UNA), neither `CL09001` (missing policy) nor `CL09002` (two policies) raises an error ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)): OWL infers an unnamed policy for `CL09001` and concludes `P00757 owl:sameAs P00557` for `CL09002` ([W3C, 2012](https://www.w3.org/TR/owl2-primer/)). Only logical contradiction—such as `CL09005` linking `claimOf` to customer `C0034` against `owl:disjointWith`—triggers inconsistency.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: T-Box, R-Box and A-Box for the insurance example. Dashed red edges are facts not written in the data but logically entailed by the ontology">
  <img src="/assets/images/insurance-tbox-abox.png" alt="Three-layer diagram of T-Box, R-Box and A-Box for the insurance example. The top layers define Claim, Policy, Customer, RepairShop, Adjuster, property chain claimant and super-property involves. The bottom A-Box shows CL00044, CL09001, CL09002, P00757, P00557 and C0034, with dashed red arrows showing entailed facts CL00044 claimant C0034 and P00757 owl:sameAs P00557." />
</a>

A fact holding in every model of the axioms is **entailed** (included in SPARQL only when [SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/) is enabled); an inconsistent ontology entails everything, so consistency checking must be the first CI gate. Four DL symbols reappear in section 7 ($$\top$$ denotes all individuals):

| Symbol | Meaning | Insurance example |
|---|---|---|
| $$C \sqsubseteq D$$ | Every $$C$$ is a $$D$$ | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ |
| $$\exists R.C$$ | Individuals linked via $$R$$ to at least one $$C$$ | $$\exists \mathsf{claimOf}.\mathsf{AutoPolicy}$$ |
| $$\exists R$$ | Shorthand for $$\exists R.\top$$ | $$\exists \mathsf{claimOf}$$ |
| $$R^-$$ | Inverse of $$R$$ | $$\exists \mathsf{claimOf}^-$$ |

W3C defines three **OWL 2 Profiles** ([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)): **EL** (polynomial T-Box classification, supports property chains like $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$, where $$\circ$$ is composition), **QL** (rewriting SPARQL directly to SQL; omits property chains, functional/transitive properties and `owl:sameAs`), and **RL** (rule-engine friendly subset allowing property chains, used by materialized triple stores).

### Closed-world SHACL and solving Q3

**SHACL (Shapes Constraint Language, W3C 2017)** validates a graph under a closed-world view ([W3C SHACL](https://www.w3.org/TR/shacl/)).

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

Running `owlrl` 7.6.2 (using `owl:maxQualifiedCardinality`, with `CL09005` run separately) alongside `pyshacl` 0.40.2 (including the T-Box so `sh:class` follows `rdfs:subClassOf`) highlights the division of labor:

| Claim | Input data | OWL 2 RL reasoner | SHACL validator |
|---|---|---|---|
| `CL00044` | Single policy `P00757` | Entails `CL00044 claimant C0034`; no error | No violation |
| `CL09001` | Missing policy link | No entailment; no error | `sh:minCount` violation |
| `CL09002` | Two policies `P00757`, `P00557` | Entails `P00757 owl:sameAs P00557`; no error | `sh:maxCount` + `sh:class` violations |
| `CL09005` | Links customer `C0034` as policy | 1 inconsistency (`Policy` disjoint `Customer`) | `sh:class` violation |

For Q3, Article 4's four exclusions split cleanly (in our synthetic data, all 42 clues—9 unlicensed, 21 racing, 12 intentional—live in adjuster notes):

| Article 4 exclusion | Required facts | Where facts live | Decision method |
|---|---|---|---|
| **Outside policy period** | Loss date, start/end dates | Tables (`claim`, `policy`) | SHACL-SPARQL constraint over structured data |
| **Unlicensed driving** | Driver's license status | Adjuster notes, reports | SHACL check over extracted facts carrying [PROV-O](https://www.w3.org/TR/prov-o/) provenance |
| **Racing / test driving** | Purpose of driving | Adjuster notes, reports | Clause + text judgment (LLM cites evidence -> adjuster decides) |
| **Intentional act** | Intent behind accident | Adjuster notes | Clause + text judgment (LLM cites evidence -> adjuster decides) |

*(Note: `<` on `xsd:date` is an engine extension beyond SPARQL 1.1's `xsd:dateTime` operator table; `pyshacl` supports it, while other engines may require `xsd:dateTime` ([SPARQL 1.1](https://www.w3.org/TR/sparql11-query/#OperatorMapping)).)*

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

`CL09003` trips both the period violation and a missing-license pending warning (`LicenseShape`), `CL09004` trips the unlicensed violation, and `CL00044` receives a pending warning. Because SHACL reports violations without asserting new triples ([SWRL](https://www.w3.org/submission/SWRL/) is undecidable; [SPARQL 1.2 RL](https://www.w3.org/TR/sparql12-rl/) is still a draft), a sound Q3 answer is a bundle listing decided exclusions, pending exclusions, and verbatim clause and evidence quotes.

### Materialization vs. query rewriting and reuse order

| Criterion | Materialization ([GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html), [RDFox](https://docs.oxfordsemantic.tech/reasoning.html)) | Query rewriting ([Ontop](https://ontop-vkg.org/guide/)) |
|---|---|---|
| **Freshness** | As fresh as the last load/update | Live source data at query time |
| **Where cost sits** | Load/delete time and storage | Query time (rewritten SQL size) |
| **Expressivity** | OWL 2 RL, Datalog | OWL 2 QL |
| **Data movement** | Copied into a triple store | Stays in the source database |

As of December 2026, SKOS (2009), OWL 2 and R2RML (2012), SPARQL 1.1 and PROV-O (2013), and SHACL (2017) are W3C Recommendations, while [RDF 1.2](https://www.w3.org/TR/rdf12-concepts/), SPARQL 1.2 and [SHACL 1.2](https://www.w3.org/TR/shacl12-core/) remain drafts. Reuse in order: (1) W3C vocabularies (SKOS, PROV-O), (2) industry ontologies ([FIBO](https://github.com/edmcouncil/fibo), OMG insurance) plus company extensions, and (3) upper ontologies like BFO ([ISO/IEC 21838-2:2021](https://www.iso.org/standard/74572.html)) or DOLCE ([ISO/IEC 21838-3:2023](https://www.iso.org/standard/78927.html)) only when aligning multiple domain ontologies.

### Practical authoring and five release gates: CQs, quality tools and LLM limits

Modeling "the whole world" upfront fails—Cyc spent 600 person-years and $60M by 2002 ([Wikipedia](https://en.wikipedia.org/wiki/Cyc)), and ad-hoc mid-2000s ontologies broke down on maintenance ([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). Scope every ontology with **Competency Questions (CQs)**:

| Methodology | Group & year | Role of CQs |
|---|---|---|
| [Grüninger & Fox](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) | Univ. of Toronto, 1995 | Requirements as theorems ($$T_{\text{ontology}} \cup T_{\text{ground}} \models Q$$) |
| [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) | ISTC-CNR et al., 2006 | Query-based unit tests |
| [NeOn](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) | UPM, 2009 | Primary format of ORSD |
| [eXtreme Design (XD)](https://ceur-ws.org/Vol-516/pap21.pdf) | ISTC-CNR, 2009 | Executable SPARQL unit tests per user story |
| [LOT](https://lot.linkeddata.es/) | UPM, 2022 | Requirements + issue-tracker maintenance |

In Grüninger & Fox's notation, $$T_{\text{ontology}}$$ is the ontology axioms, $$T_{\text{ground}}$$ is ground facts, $$Q$$ is the CQ, and $$\models$$ is logical entailment. XD (2016) defines CQ tests, inference tests and deliberate-contradiction tests ([Blomqvist et al., 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)).

| CQ | Layer | Connects to |
|---|---|---|
| **CQ1.** Which policy, coverage and policyholder belong to this claim? | Lower | Prerequisite for Q2, Q3 |
| **CQ2.** Which claims have a loss date outside their policy period? | Middle | Q3 |
| **CQ3.** Which chronological claim pairs for the same policyholder share both repair shop and adjuster? | Middle | Variant of Q2 |
| **CQ4.** Does every payout link to its claim, accident region and payout date? | Lower | Q1 |
| **CQ5.** Which Article 4 exclusions are pending due to missing evidence? | Upper | Q3 |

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
# CQ2 test (expected: CL09003)
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

```sparql
# CQ3 test (expected: (CL00044, CL00173); explicit path avoids reasoner dependency, while Q2's ±365-day window is computed outside SPARQL)
PREFIX ins: <https://example.com/insurance#>
SELECT ?first ?second WHERE {
  ?first  ins:claimOf/ins:heldBy ?cust ; ins:lossDate ?d1 ;
          ins:repairedAt ?shop ; ins:handledBy ?adj .
  ?second ins:claimOf/ins:heldBy ?cust ; ins:lossDate ?d2 ;
          ins:repairedAt ?shop ; ins:handledBy ?adj .
  FILTER (?d1 < ?d2)
}
```

Pair CQ tests with **ODP** ([Gangemi, 2005](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf)), **OntoClean** rigidity checks ([Guarino & Welty, 2004](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf)), and **OOPS!** pitfall scanning ([Poveda-Villalón et al.](https://www.semantic-web-journal.net/system/files/swj989.pdf); [catalogue](https://oops.linkeddata.es/catalogue.jsp))—especially P19 (multiple `rdfs:domain` means intersection) and P14 (`owl:allValuesFrom` holds vacuously for zero links).

Empirical studies show LLMs speed up vocabulary drafting but struggle with hierarchies and domains/ranges:
- **CQ4OE (UPM, Sep 2026):** Across 6 ontologies, 118 CQs and 9 LLMs, class F1 averaged 59.7% and property F1 31.8%, but hierarchy-closure F1 fell to 16.7% and full CQ axiom coverage was 2.1%; [MASEO](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md) multi-agent repair lifted coverage from 18.3% to 24.2% without adding missing chains ([CQ4OE, 2026](https://arxiv.org/abs/2609.26029)).
- **CQ-by-CQ modeling (Lippolis et al., ESWC 2025):** Overall CQ accuracy was 0.91 / 0.84, dropping to 0 / 0.66 on complex CQs, with P19 as the top critical pitfall and domain/range errors in every file ([Lippolis et al., 2025](https://arxiv.org/abs/2503.05388)).
- **CQ drafting & evaluation:** Expert acceptance of LLM CQs was 85% (GPT-4.1) / 67% (Gemini 2.5 Pro) vs. 98%/91% for engineers ([Alharbi et al., 2026](https://arxiv.org/abs/2507.02989)); OE-Assist (o1-preview macro-F1 0.66) gave no statistically significant human gain ([OE-Assist, 2025](https://arxiv.org/abs/2507.14552)).

Gate every release through five CI stages: (1) human-curated CQs, (2) stateless per-CQ LLM drafts, (3) five automated checks (RDFLib syntax -> HermiT consistency/unsatisfiable classes -> zero critical/important OOPS! pitfalls -> CQ SPARQL tests -> sample SHACL), (4) human review (chains, domains/ranges, OntoClean, missing axioms), and (5) versioned release tags (`2026Q3`) with named owners.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Ontology release gates. An LLM draft must clear five automated gates plus human review before receiving a release tag; any failure loops back to the draft">
  <img src="/assets/images/ontology-release-gates.png" alt="Flowchart of ontology release gates: human-curated CQs and an LLM draft pass five automated checks (RDF syntax, reasoner consistency, OOPS! pitfalls, SPARQL CQ tests, SHACL sample checks) and human review before earning a 2026Q3 release tag. Failure at any stage loops back to the draft." />
</a>

## 6. Pillar 4, knowledge graphs: mapped tables vs. extracted text

Facts enter a knowledge graph along two opposite routes: **Route 1 (Mapped KG)** translates database rows through human-reviewed R2RML rules (verified, reproducible, blind to text-only links), whereas **Route 2 (Extracted KG)** uses an LLM to extract entities and edges from documents (captures hidden text links, leaves the build-time stochastic boundary inside the graph).

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Two routes building mapped and extracted graphs from the same insurance data. Note links use rules when a shop code is present and an LLM otherwise, land in a link table with provenance, and map into graph/extracted. Materialized triples carry reifiers and PROV-O provenance">
  <img src="/assets/images/kg-two-routes.png" alt="Side-by-side diagram of mapped vs extracted graph construction. On the left, claim, repair_shop and adjuster tables pass through human-reviewed R2RML into graph/mapped, leaving NULL shop_id claims without a repairedAt edge. On the right, adjuster notes pass through rule-based or LLM entity linking into a link table and graph/extracted with PROV-O provenance; human-reviewed links backfill claim.shop_id." />
</a>

Both routes sit over either **RDF** or **Labeled Property Graphs (LPG)**. Expressivity is nearly equivalent ([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)); choose RDF for cross-org vocabularies, OWL/SHACL and statement provenance (compact edge annotations in draft [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) `{| … |}`), or LPG for traversal-heavy apps (standardized via GQL [ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html) and SQL/PGQ [ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html), e.g., [Spanner Graph](https://cloud.google.com/spanner/docs/graph/overview)). For a full RDB vs. Graph DB primer and side-by-side Cypher/SPARQL/Gremlin queries, see [The Complete Guide to Knowledge Graphs and GraphRAG: From Graph DB 101 to Algorithms, Benchmarks and AWS](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean).

### Route 1: R2RML mapping and solving Q2 (Step 1)

[R2RML (W3C, 2012)](https://www.w3.org/TR/r2rml/) (generalized in [RML-Core](https://kg-construct.github.io/rml-core/spec/docs/)) maps `claim` rows deterministically into `graph/mapped`:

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

Running Q2 over `graph/mapped` returns all 47 qualifying table claims (`morph-kgc` + `pyoxigraph`), while missing the 9 qualifying claims among the 184/1,200 (~15%, 15.3%) rows where `shop_id` is `NULL`:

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

### Route 2: three extraction defects and four operational safeguards

LLM-extracted graphs exhibit three recurring structural defects (detailed tables and metrics in [The Complete Guide to Knowledge Graphs and GraphRAG: From Graph DB 101 to Algorithms, Benchmarks and AWS](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean)): (1) **schema explosion** without canonicalization ([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868); [Mo et al., 2025](https://arxiv.org/abs/2502.09956)), (2) **graph fragmentation**, with giant-component fraction $$F_{GC} = \lvert C_{\max} \rvert / \lvert V \rvert$$ falling as low as 0.004–0.15 ([Chen et al., 2026](https://arxiv.org/abs/2510.11297)), and (3) **~1/3 missing gold entities** before retrieval even begins ([Han et al., 2026](https://arxiv.org/abs/2502.11371)).

Making extracted graphs safe in production requires four safeguards:
- **Master entity linking:** Link mentions directly to existing master IRIs (`shop:S07`) grounded in classical record linkage ([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167)) rather than relying solely on raw string matching or LLM-only deduplication.
- **Disagreement-driven human review queue:** Send only triples where an ontology extractor (SCICERO) and an LLM disagree (<13% of triples) to human reviewers—the highest-stability workflow (F1 82% simulated, 79% human evaluators) in [Tsaneva et al. (2025)](https://doi.org/10.1016/j.ipm.2025.104145).
- **Provenance isolation:** Keep extracted links in `graph/extracted` (via `claim_shop_link` R2RML) or annotate materialized triples with RDF 1.2 `{| … |}` and `PROV-O`:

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

- **Bi-temporal edges:** Track valid time and transaction time separately so superseded facts close instead of vanishing ([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)).

### A semantic layer for unstructured data and solving Q2 (Step 2)

Linking document headers and in-text entities back to master ontology IRIs acts as a semantic layer for unstructured text ([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). Querying both `graph/mapped` and `graph/extracted` (using `FROM NAMED` + `GRAPH ?g` to tag each row's source) surfaces 47 verified + 9 extracted = 56 claims (`morph-kgc` + `pyoxigraph`, 0 unlinked out of 184 missing-`shop_id` notes). Always report sample-audited precision and unlinked counts alongside results, and backfill confirmed links into `claim.shop_id`. In production, LinkedIn's support ticket graph (SIGIR 2024) combined rule-parsed ticket fields with LLM-parsed bodies, lifting MRR from 0.522 to 0.927 (+77.6%) and cutting median resolution time from 7h to 5h (-28.6%) in an A/B test, reflecting the bundled system rollout in one company ([Xu et al., 2024](https://arxiv.org/abs/2404.17723)).

## 7. Question flow across the four pillars: from discovery to execution

Now let us trace how a live business question (Q1–Q4) actually moves across all four pillars from first-mile discovery to verified execution (in the diagram below, execution branches group Pillar 4's mapped KG alongside Pillar 3's ontology, while separating Pillar 4's text-extracted KG as branch 4).

<a href="/assets/images/question-four-pillars-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: End-to-end flow of a business question across the four AI-Ready Data pillars. Discovery and schema linking start in the catalog; execution then branches to semantic-layer compilation, ontology/mapped KG (OBDA & SHACL), or extracted KG/GraphRAG">
  <img src="/assets/images/question-four-pillars-flow.png" alt="Flowchart showing a user question entering Pillar 1 (Catalog & Glossary) for discovery and schema linking, then branching into Pillar 2 (Semantic Layer for Q1 aggregation), Branch 3 (Ontology + Pillar 4 Mapped KG: A-1 OBDA, A-2 NaVQA active ontology and post-gen OBQC, SHACL for Q2/Q3), or Branch 4 (Pillar 4 Extracted KG / GraphRAG for text evidence and Q4), contrasted with a dashed red box explaining why skipping straight to DDL-only Text-to-SQL fails and a legend separating Pillar 1 (mixed verification), Pillars 2-3 (deterministic execution and SQL counts), and Pillar 4 (ranked evidence and filtered summaries)." />
</a>

### Stage 1 (Catalog & Glossary): discovery and schema linking

Before generating any query, the agent checks three things in the catalog: (1) SKOS synonyms mapping business terms ("paid claims", "last quarter") to governed columns or metrics, (2) OpenLineage and ODCS contracts separating curated tables from raw staging, and (3) whether the question maps to a registered metric, a relational/rule query, or unstructured evidence. Skipping Pillars 1–3 and the mapped KG straight to DDL-only Text-to-SQL leads straight back to Sequeda's 16.7% and BEAVER v3's ~11%.

### Stage 2 (Structured Path A): Text-to-SQL vs. OBDA vs. metric compilation

From A-1 to A-3, the LLM's choice space shrinks while engines and static validators take over:

| Method | What the LLM writes | Pre-execution constraint / check | Query-time boundary & choice scope | Key evidence |
|---|---|---|---|---|
| **A-1. OBDA (Virtual KG)** | Full SPARQL query | None (unmapped concepts silently return empty) | After writing SPARQL (free-form joins & filters) | [Sequeda et al. (2023)](https://arxiv.org/abs/2311.07509) (54.2% vs. 16.7%) |
| **A-2. Ontology-guided query control & checking** | Full SPARQL or SQL query | Post-generation deterministic checker + retries (OBQC) or up-front active-ontology scoping (NaVQA) | After last passing rewrite/generation (free-form query) | OBQC (72.55%), NaVQA (GPT-5 F1 52.94%) |
| **A-3. Semantic layer metric compilation** | Governed metric/dimension/filter names | Static validation of names, joins & grain (refuses out-of-scope) | Right after name selection, before SQL (closed catalog) | dbt MetricFlow, SPC & OntologyBench (preprints) |

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Three structured paths over the same insurance tables. A-1 lets the LLM write free-form SPARQL, A-2 adds pre-execution checking and up to three rewrites, and A-3 restricts the LLM to choosing governed metric and dimension names while the compiler handles joins and aggregation">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="Side-by-side flowchart comparing A-1 OBDA, A-2 ontology-checked queries, and A-3 semantic layer compilation over the insurance tables, showing where the query-time stochastic boundary sits in each path." />
</a>

#### How OBDA rewrites SPARQL into live SQL and validates queries

A Virtual Knowledge Graph $$P = (\mathcal{T}, \mathcal{M}, \Sigma)$$ computes certain answers without copying data via two deterministic steps ([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455); [Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)): backward **rewriting (PerfectRef)** over OWL 2 QL axioms, followed by R2RML **unfolding and minimization**.

| ID | Axiom | Plain meaning |
|---|---|---|
| I1 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ | Every auto policy is a policy |
| I2 | $$\exists \mathsf{claimOf}^{-} \sqsubseteq \mathsf{Policy}$$ | Whatever a claim points to is a policy (`claimOf` range) |
| I3 | $$\exists \mathsf{claimOf} \sqsubseteq \mathsf{Claim}$$ | Whatever points via `claimOf` is a claim (`claimOf` domain) |
| I4 | $$\exists \mathsf{heldBy}^{-} \sqsubseteq \mathsf{Customer}$$ | Every policy holder is a customer (`heldBy` range) |
| I5 | $$\exists \mathsf{heldBy} \sqsubseteq \mathsf{Policy}$$ | Anything held by a customer is a policy (`heldBy` domain) |
| I6 | $$\mathsf{Policy} \sqsubseteq \exists \mathsf{heldBy}$$ | Every policy has a policy holder |

Rewriting $$q(x) \leftarrow \mathsf{Policy}(x)$$ (in rule-based Datalog notation, where $$\leftarrow$$ denotes derivation and $$\ast$$ matches any existential value) expands three branches via I1, I2 and I5, terminates at I6, and unfolds into four `UNION` branches—of which minimization keeps `policy` and `claim.policy_id`:

```sql
SELECT policy_id FROM policy                                         -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product LIKE '%자동차보험%'   -- AutoPolicy(x)
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL        -- claimOf(*, x)
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;    -- heldBy(x, *)
```

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Rewriting tree for Query A (Policy(x)). Axioms I1, I2 and I5 expand three branches while I6 loops back to Policy(x) and terminates; minimization leaves only the policy table scan and the claim.policy_id scan. The figure's product = 'AUTO' is shorthand for product LIKE '%자동차보험%' in the SQL above">
  <img src="/assets/images/perfectref-tree.png" alt="Rewriting tree expanding Policy(x) via I1, I2 and I5 into AutoPolicy(x), claimOf(*, x) and heldBy(x, *), terminating at I6, mapped to four UNION SQL SELECTs of which minimization retains two." />
</a>

While worst-case rewritings can grow exponentially ([Kikot et al., 2012](https://arxiv.org/abs/1202.4193); [Gottlob et al., 2014](https://doi.org/10.1016/j.artint.2014.04.004)), Ontop's T-mappings (pre-compiling ontology axioms into the mapping layer itself) keep real queries compact ([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)). Q2 unfolds into a single self-join on `claim` (hand-written equivalent):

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

Watch two caveats: OWL 2 QL forbids transitive properties and `owl:sameAs` (use SQL `WITH RECURSIVE` CTEs or materialization when needed, [Artale et al., 2009](https://arxiv.org/abs/1401.3487)), and SQL's three-valued `NULL` logic drops `NULL` join keys and can empty `NOT IN` queries ([Libkin, 2015](https://doi.org/10.4230/LIPIcs.ICDT.2015.1)).

In A-2, query errors are curbed either by checking queries after generation (OBQC) or by restricting generation to the mapped ontology up front (NaVQA):
- **OBQC (post-generation deterministic checking + retries, [Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)):** Eight SPARQL type-checking rules catch errors before execution and retry up to three times (lifting accuracy from 42.88% to 72.55%), though OBQC does not verify filter/aggregation logic and assumes unrelated classes are disjoint:

| OBQC rule | What it checks | Share in repair loop |
|---|---|---|
| Double Domain | One variable used as subject of properties with incompatible domains | 37.47% |
| Domain Range | Same variable forced into conflicting domain and range classes | 22.78% |
| IRI / Subject Output | Query selects raw IRIs or unlabeled subjects instead of literals | 18.40% / 11.91% |
| Domain / Range | Subject/object class conflicts with `rdfs:domain` or `rdfs:range` | 4.69% / 0.43% |
| Incorrect Property | Property IRI does not exist in the ontology | 4.26% |
| Double Range | One variable used as object of properties with incompatible ranges | 0.06% |

- **NaVQA (up-front active-ontology scoping, [IJCAI 2026](https://www.ijcai.org/proceedings/2026/455)):** Rather than validating after the fact, NaVQA constrains generation *up front* to the active (actually mapped) ontology via Active Ontology Construction and Iterative Subgraph Expansion. This cut silent zero-row failures from 7%->1% (1-hop), 38%->3% (2-hop) and 60%->6% (3+-hop) vs. SPARQLGEN, raising GPT-5 average F1 from 31.07% (CoT-SPARQL) to 52.94%.

#### Five mechanisms that protect accuracy

| Protection mechanism | A-1 OBDA | A-2 Ontology query control & checking | A-3 Semantic layer |
|---|---|---|---|
| **Joins pulled from model** | Mapping converts properties to joins (LLM picks properties) | Same for SPARQL; LLM writes joins for SQL | Declared entities (MetricFlow), edges (SPC) |
| **Compiled metrics (not generated)** | No | No | Single governed definition |
| **Full execution over source rows** | Yes | Yes | Yes |
| **Static pre-execution control / check** | No | NaVQA active-ontology scoping (pre-gen), OBQC domain/range rules (post-gen) | Config validation, SPC static checker |
| **Refusal when out of scope** | No | OBQC "I don't know" | Out-of-scope error, SPC refusal |

Always track correct, wrong and refused separately. [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean) checks how far AWS services implement these five mechanisms.

### Stage 3 (Unstructured Evidence & GraphRAG bridge)

When a question needs text-only links or corpus-wide synthesis, execution bridges to Path B (GraphRAG). Three controlled-evaluation takeaways keep expectations realistic (full algorithms, math and AWS implementations for Microsoft GraphRAG, LightRAG, HippoRAG 2, Zep/Graphiti and the non-graph tree alternative RAPTOR live in [The Complete Guide to Knowledge Graphs and GraphRAG: From Graph DB 101 to Algorithms, Benchmarks and AWS](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean)):
1. **Token-matching shrinks the gap:** In Han et al. (KDD 2026, Appendix C, Llama-3.1-70B), Community-GraphRAG pulled 2.7–4.5x more tokens than vector RAG; equalizing token budgets lifted vector RAG on MultiHop-RAG from 65.77 to 71.01, nearly tying GraphRAG (71.17, [Han et al., 2026](https://arxiv.org/abs/2502.11371)).
2. **Task type and judge bias matter:** On [GraphRAG-Bench (ICLR 2026)](https://arxiv.org/abs/2506.05690)'s novel split, reranked vector RAG won fact lookup while HippoRAG 2 led complex reasoning and GraphRAG Local led contextual summary. Separately, in QMSum summary evaluation, reversing A/B presentation order flipped GPT-4o judge's GraphRAG-Local comprehensiveness win rate from 0.97 to 0.12 (order-averaged 0.54, [Han et al., 2026](https://arxiv.org/abs/2502.11371)).
3. **Never delegate counts or complete sets to Path B:** Because extraction misses ~1/3 of gold entities ([Han et al., 2026](https://arxiv.org/abs/2502.11371)) and zero-shot LLM graph counting stays below 25% across every text encoding on PaLM 62B (21.7% nodes, 12.4% edges, [Talk like a Graph, 2023](https://arxiv.org/abs/2310.04560)), reserve Path B for ranked evidence discovery and filtered corpus summaries, never for `GROUP BY` sums.

### Three patterns combining Path A and Path B

1. **Question-type routing:** Classify intent so aggregations route to semantic layers/SQL while corpus synthesis routes to graphs ([StructRAG, 2024](https://arxiv.org/abs/2410.08815); the tiered router in AWS's open-source Cloud Ontology Agent, COA). Always evaluate router accuracy separately because misrouting silently sends a query down the wrong path.
2. **Splitting operations inside one query:** Keep filters and aggregations in SQL while delegating text reading to the LLM. SUQL lifted multi-condition restaurant QA from 63.4% to 90.3% ([Liu et al., 2023](https://arxiv.org/abs/2311.09818)), and TAG reached 0.55 exact match on 80 BIRD-derived questions vs. 0.17 text-to-SQL and 0.00 row-embedding RAG using per-question hand-crafted pipelines ([TAG, 2024](https://arxiv.org/abs/2408.14717)).
3. **Extracting facts into a table before running SQL:** SRAG extracts multi-entity text facts into a structured table before querying with SQL, reaching 88.9% overall (vs. 59.3% overall for GPT-4 + RAG) and 90.8% on statistics in [MEBench](https://arxiv.org/abs/2502.18993) ([SRAG, 2025](https://arxiv.org/abs/2503.01346))—unlike [HybridRAG](https://arxiv.org/abs/2408.04948), which blends vector and KG snippets inside Path B and leaves the query-time boundary after the final answer.

## 8. Practical blueprint and conclusions: combining Q1–Q4 and a 5-step rollout

Push the stochastic boundary upstream, narrow the LLM's choice space at that boundary, and blend Path A and Path B by question type.

### Path A vs. Path B at a glance

| Criterion | Structured querying (Path A: Catalog, Semantic Layer, Ontology, Mapped KG) | Graph retrieval (Path B: Extracted KG / GraphRAG) |
|---|---|---|
| **Source of knowledge** | Human-designed & verified catalog, metrics, ontology, mappings | LLM-extracted entities, edges & summaries |
| **Build-time boundary** | None (rule mapping) or before human review | End of build (rebuilds can differ) |
| **Query-time boundary** | Right after query (A-1/A-2) or name selection (A-3) | After writing the final answer |
| **Aggregation & filtering** | Exact engine computation | Weak (missing entities + LLM counting errors) |
| **Multi-hop relationships** | Complete set for modeled table paths | Ranked candidates for text-only links |
| **Rule judgment** | Deterministic SHACL / rule checks | Evidence passage retrieval (judgment stays with LLM/human) |
| **Global summary** | Out of scope | Primary strength (needs structured filters first) |
| **Failure mode** | Refusal or empty result (watch silent unmapped queries) | Plausible prose built from partial evidence |
| **Evaluation** | Execution accuracy + refusal rate | Ground-truth F1 or order-debiased judge |

### Final Q1–Q4 blueprint and 7-step Q4 pipeline

Only Q1 finishes inside a single path; Q2, Q3 and Q4 all use Path A to bound scope and Path B to supply document evidence:

| Question | Type | Chosen path | Why |
|---|---|---|---|
| **Q1.** Paid claims by region last quarter | Aggregation | A-3 Semantic layer compilation | LLM picks metric/dimension names; engine locks join, grain & sum |
| **Q2.** Related claims (`CL00044`, ±365 d) | Relationship | A-1 `graph/mapped` + note entity linking (`graph/extracted`) | 47 verified table matches + 9 provenance-tagged note matches = 56 (reported with precision & unlinked count) |
| **Q3.** Covered under Article 4? | Rule judgment | SHACL-SPARQL (dates) + cited SHACL (license) + Path B evidence -> human (intent/racing) | Separates deterministic checks from textual interpretation; surfaces pending reasons |
| **Q4.** Recurring fraud schemes this year | Global summary | SQL filter (A) -> scheme discovery (B) -> human approval -> LLM labeling -> human audit -> SQL count (A) | Narrows to 116 claims first; counts come strictly from SQL |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Seven-step hybrid pipeline for Q4 across engine, LLM and human stages. The query-time stochastic boundary sits after step 4 (labeling); counts come from SQL over audited labels (116 claims total in synthetic data)">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Seven-step Q4 hybrid flowchart: (1) SQL filters 116 claims, (2) LLM discovers candidate fraud schemes, (3) human approves SKOS taxonomy, (4) LLM labels each note with quote (stochastic boundary), (5) human audits labels, (6) SQL counts 33/36/47, (7) code verifies LLM summary numbers and quotes against rows." />
</a>

1. **Structured filter (engine):** Filter 2026 `fraud_suspect = true` claims (116 rows).
2. **Scheme discovery (LLM):** Read those 116 short notes directly or via map-reduce (reserve global GraphRAG for filtered sets in the tens of thousands).
3. **Taxonomy approval (human):** Lock approved schemes as SKOS concepts.
4. **Per-note labeling (LLM, query-time boundary):** Assign one approved label + verbatim quote (or uncategorized).
5. **Label audit (human):** Audit all 116 (or a stratified sample at scale) and report label accuracy.
6. **Aggregation (SQL):** Count audited labels via SQL `GROUP BY`.
7. **Summary + code verification (LLM + code):** Verify every number, scheme name and quote against steps 4 and 6.

| Approved fraud scheme | SQL count | Sample supporting quote from adjuster note |
|---|---|---|
| Staged rear-end collision | 33 | Rear-end impact right after sudden braking; 3 occupants in the other vehicle treated at the same clinic |
| Inflated parts claim | 36 | Replaced parts listed on estimate exceed damage visible in inspection photos |
| Fabricated rental duration | 47 | Rental period exceeds repair duration by 9 days; rental company shares address with repair shop |
| **Total** | 116 | *(Each synthetic claim has one scheme; in production, reconcile multi-label and uncategorized rows)* |

*(Note: the 33 staged rear-end collisions reflect third-party fraud indicators and are distinct from the 12 insured-intent exclusions in Q3.)*

### Conclusions: proven vs. unproven and a 5-step rollout

Evidence is strongest on Path A (acknowledging that current numbers rely heavily on Sequeda benchmarks and SPC/OntologyBench preprints, with independent production semantic-layer studies still scarce). Four unproven areas remain: (1) unverified LLM-generated ontologies (CQ4OE) and semantic models (OntologyBench), (2) universal GraphRAG superiority once tokens and judge order are controlled, (3) live production router accuracy, and (4) non-English extraction quality without custom normalization.

Five rollout steps:
1. **Build a golden evaluation set** from real query logs across Q1–Q4.
2. **Clean up catalogs/glossaries and lock aggregations in a semantic layer**, reconciled against finance reports.
3. **Scope ontologies via CQs + SHACL** for relationship and rule questions, gated by CI and human review.
4. **Pair structured filters with graph retrieval** for text-only relations and global summaries, always benchmarking against token-matched vector RAG.
5. **Enforce access control in the execution engine:** Catalogs, OWL, SHACL and semantic layers have no row/column authorization semantics and can be bypassed by raw SQL tools or write credentials, so enforce permissions in the database/execution engine using the caller's identity.

Like the lesson of Cyc, modeling the entire world upfront fails. Start from the questions you must answer, and verify only the business meaning those questions require across the four pillars. Next, [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean) dissects AWS Glue Business Context, Amazon SageMaker Catalog, Bedrock KB Structured Retrieval, COA and AWS Context from docs and pinned commits, while [The Complete Guide to Knowledge Graphs and GraphRAG: From Graph DB 101 to Algorithms, Benchmarks and AWS](/tech-guides/retrieval-augmented-generation/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean) covers Graph DB 101, GraphRAG algorithms and AWS GraphRAG tooling in full.

## References

### 1. The four pillars of AI-Ready Data and why schema-only LLMs stumble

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
- [A Methodology for Selecting and Composing Runtime Architecture Patterns for Production LLM Agents](https://arxiv.org/abs/2605.20173) — single-author preprint, 2026
- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — single-author preprint, 2026
- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. Pillar 1, catalogs and glossaries: the starting line for discovery and schema linking

- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [Wretblad et al., 2024](https://arxiv.org/abs/2408.04691) — Synthetic SQL Column Descriptions and Their Impact on Text-to-SQL Performance

### 4. Pillar 2, semantic layers: locking Q1 down with metric compilation

- [dbt join logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs, checked 2026-12-14
- [LookML](https://cloud.google.com/looker/docs/what-is-lookml) — Looker documentation
- [Cube](https://cube.dev/docs/product/data-modeling/overview) — Cube documentation
- [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake documentation
- [dbt MCP available tools](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt documentation
- [dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt documentation
- [dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt documentation
- [Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube documentation
- [SAP BusinessObjects: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP documentation
- [Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Additive, semi-additive, non-additive facts
- [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175) — Summarizability in OLAP and Statistical Data Bases
- [Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149) — Semantic Layers for Reliable LLM-Powered Data Analytics
- [Pillai, 2026](https://arxiv.org/abs/2608.26157) — GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics
- [dbt, Validations](https://docs.getdbt.com/docs/build/validation) — dbt documentation
- [dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests) — dbt documentation
- [Getting Started with Apache OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi) — Snowflake, 2026
- [dbt, Groups](https://docs.getdbt.com/docs/build/groups) — dbt documentation

### 5. Pillar 3, ontologies and SHACL: formal concepts, reasoning and release gates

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
- [Large Language Models Assisting Ontology Evaluation](https://arxiv.org/abs/2507.14552) — Linköping Univ., Univ. of Bologna et al., 2025

### 6. Pillar 4, knowledge graphs: mapped tables vs. extracted text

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

### 7. Question flow across the four pillars: from discovery to execution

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
