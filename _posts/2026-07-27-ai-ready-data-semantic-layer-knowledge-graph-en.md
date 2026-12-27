---
layout: post
title: "Four Pillars of AI-Ready Data: Catalogs, Semantic Layers, Ontologies and Knowledge Graphs (Part 1)"
seo_title: "AI-Ready Data: Catalogs, Semantic Layers, Ontologies & KGs (Pt 1)"
description: >-
  How catalogs, semantic layers, ontologies (OWL/SHACL) and knowledge graphs (LPG, RDF, Cypher, SPARQL, Gremlin, OBDA)
  form AI-Ready Data in one insurer example.
date: 2026-07-27 11:59:59
modified: 2026-12-28
categories: ["Insights", "Data-Architecture"]
tags: ["AI-Ready-Data", "Data-Catalog", "Semantic-Layer", "Ontology", "Knowledge-Graph", "SHACL", "Text-to-SQL"]
cover: /assets/images/insights.jpg
use_math: true
lang: en
translation_id: ai-ready-data-semantic-layer-knowledge-graph
---

*Disclosure: I work at AWS (Amazon Web Services). The interpretations and assessments here are my own, not an official AWS position. First published in July 2026 and thoroughly rewritten in December 2026 around the four components of AI-Ready Data and knowledge graph fundamentals.*

*Series map: AWS services, open-source architectures, and cloud graph engine comparisons are covered in [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean). GraphRAG algorithms, controlled benchmarks, and AWS unstructured implementations follow in [Four Pillars of AI-Ready Data: Knowledge Graphs and GraphRAG, from Algorithms to AWS (Part 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean).*

## TL;DR

- When AI agents produce wrong numbers on enterprise data, the bottleneck is rarely SQL fluency—it is **missing business meaning**. Table DDL lists column names, not which date, grain, or status matches finance's ledger.
- AI-Ready Data is built from four distinct components: **catalogs and glossaries** narrow which tables to look at; **semantic layers** compile governed metrics into deterministic SQL; **knowledge graphs** store concrete entity-relationship networks; and **ontologies with SHACL** formalize domain rules and data integrity.
- **OWL** follows an open-world assumption ("missing means unknown, not invalid"). It will never catch missing or duplicate links on its own—closed-world validation belongs to **SHACL**.
- Two questions clarify almost every architecture choice: has a human or executable check verified this knowledge (**verification**), and where is the last point an LLM's nondeterministic output can change the answer (**the stochastic boundary**)?

*Reading guide: For the conceptual big picture and rollout strategy, read Sections 1–4 and 8 first. Walk through Sections 5–7 in order whenever you want the concrete graph models, query languages, OWL/SHACL mechanics, and OBDA SQL rewriting.*

## 1. Why SQL-fluent agents still get enterprise data wrong

Hand an LLM your company's database schema and ask, "What was our total paid claim amount by region last quarter?" It will usually generate syntactically valid SQL that runs without error—and disagrees with finance's quarterly report.

The model did not forget SQL. The business meaning that people inside the company share simply never lived inside `CREATE TABLE`. Catalogs and glossaries, semantic layers, knowledge graphs, and ontologies keep appearing together in AI-Ready Data architectures because each supplies a different layer of that missing meaning.

### Shared example: an auto insurer's 8 tables and 4 questions

Throughout this three-part series, we use a synthetic auto insurer as our running example, anchored to **December 2026**. The relational database holds eight tables:

| Table | Key columns | One row represents |
|---|---|---|
| `customer` | `customer_id`, `customer_name`, `birth_year`, `region`, `segment` | One customer |
| `agent` | `agent_id`, `agent_name`, `branch_region` | One sales agency |
| `repair_shop` | `shop_id`, `shop_name`, `region` | One repair shop |
| `adjuster` | `adjuster_id`, `adjuster_name`, `team` | One claims adjuster |
| `policy` | `policy_id`, `customer_id`, `agent_id`, `product`, `start_date`, `end_date`, `annual_premium` | One policy |
| `coverage` | `coverage_id`, `policy_id`, `coverage_type`, `limit_amount`, `deductible` | One coverage under a policy |
| `claim` | `claim_id`, `policy_id`, `coverage_id`, `loss_date`, `report_date`, `loss_region`, `shop_id`, `adjuster_id`, `status`, `fraud_suspect`, `claimed_amount` | One claim |
| `payment` | `payment_id`, `claim_id`, `paid_date`, `paid_amount` | One actual payout |

Three unstructured document types sit alongside the tables: the standard auto policy terms (Articles 1–5), adjuster notes linked by `claim_id` metadata, and accident reports. Article 4 lists four coverage exclusions: intentional acts, unlicensed driving, racing or test driving, and losses outside the policy period.

To mirror real-world missing data, 184 of the 1,200 claims (roughly 15%) have `shop_id IS NULL` in the table. For those 184 claims, the repair shop appears only inside free-text adjuster notes:

> "The insured stated that the tow driver directed the vehicle to Daesung Motors Branch 7 (S07)."

Even with `claim_id` attached to the note file, extracting a repair shop or exclusion clue from prose and linking it to a master ID cannot be solved by plain SQL.

<a href="/assets/images/insurance-schema-erd.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: The 8-table ERD (PK/FK and 1:N directions), 3 unstructured document types, and where questions Q1–Q4 touch the synthetic auto insurer data">
  <img src="/assets/images/insurance-schema-erd.png" alt="Entity-relationship diagram of the 8 relational tables on the left (customer, agent, repair_shop, adjuster, policy, coverage, claim, payment) and 3 unstructured document types on the right (policy terms, adjuster notes linked by claim_id, accident reports), mapped to Q1 through Q4." />
</a>

Four recurring questions and a handful of canonical IDs anchor every section that follows:

| Question | Prompt | Core challenge |
|---|---|---|
| **Q1 Aggregation** | Total paid claim amount by region last quarter? | Computing the agreed column, date, and join grain accurately |
| **Q2 Relationships** | Other claims sharing `CL00044`'s repair shop and adjuster within ±365 days of report date? | Combining 47 table matches + 9 memo-only matches = 56 claims |
| **Q3 Rule check** | Is this loss covered under Policy Article 4? | Separating table date checks from 42 memo-only exclusion clues and legal judgment |
| **Q4 Corpus summary** | Recurring fraud patterns and counts across this year's 116 fraud-suspect claims? | Locking the exact population with SQL first, then classifying and counting in code |

- **Canonical IDs:** Policy `P00003` (annual premium 1.2M KRW; 2 payouts totaling 10,023,366 KRW), anchor claim `CL00044` (policy `P00757`, repair shop `S07` Daesung Motors Branch 7, adjuster `AJ03` Kim Juwon), and 5 test fixture claims (`CL09001`–`CL09005`) used in Section 6.

### Four forks where schema-only SQL silently goes wrong

Ask an LLM for **Q1 ("total paid claim amount by region last quarter")** with DDL alone, and it faces four unstated choices:

1. **Amount column:** `claim.claimed_amount` or `payment.paid_amount`?
2. **Region column:** `customer.region`, `claim.loss_region`, or `agent.branch_region`?
3. **Date column:** `loss_date`, `report_date`, or `paid_date`?
4. **Status filter:** Should unpaid `'under_review'` claims be excluded?

A 3-claim sample shows how drastically one wrong fork skews the answer:

| Claim | Customer region | Loss region | Loss date | Paid date | Status | Claimed | Paid |
|---|---|---|---|---|---|---|---|
| `C1` | Busan | Seoul | 2026-06-28 (Q2) | 2026-07-05 (Q3) | Paid | 3.0M | 2.5M |
| `C2` | Seoul | Seoul | 2026-08-10 (Q3) | *(unpaid)* | Under review | 5.0M | *(no row)* |
| `C3` | Seoul | Gyeonggi | 2026-08-15 (Q3) | 2026-08-20 (Q3) | Paid | 2.0M | 1.8M |

Under finance's definition (actual payout, loss region, Q3 paid date), the true answer is **Seoul 2.5M (`C1`), Gyeonggi 1.8M (`C3`)**. A schema-only LLM picking `claimed_amount`, `loss_date`, and `customer.region` runs cleanly and reports **Seoul 7.0M (`C2+C3`), Gyeonggi 0**:

```sql
-- Plausible, error-free, and completely wrong SQL from DDL alone
SELECT u.region, SUM(c.claimed_amount) AS total_amount
FROM claim c
JOIN policy p   ON c.policy_id = p.policy_id
JOIN customer u ON p.customer_id = u.customer_id
WHERE c.loss_date >= DATE '2026-07-01' AND c.loss_date < DATE '2026-10-01'
GROUP BY u.region;
```

### Empirical bottlenecks: hidden code values and implicit joins

This failure mode is well documented in enterprise benchmarks. On data.world's enterprise insurance benchmark (13-table OMG model, 43 questions; [Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)), the link between policies and agents was hidden inside a bridge table `agreement_party_role` under the code `'AG'`. Schema-only GPT-4 scored **16.7%**; exposing that domain structure through an OWL ontology and R2RML mapping lifted accuracy to **54.2%**.

On [BEAVER v3 (2026)](https://arxiv.org/abs/2409.02038), built from 812 tables across 3 private enterprise warehouses (8 databases, averaging 101.5 tables per DB), a top agent (ReFoRCE + Claude 4.5 Sonnet) that scored 62.9% on Spider 2.0 dropped to **11.4%** (ReFoRCE + GPT-5.2 scored 10.8%). Failure analysis (ReFoRCE 7-model average) showed implicit joins without declared foreign keys scored just 35.5% F1 (harmonic mean of precision and recall), and domain-knowledge rules scored 20.4% F1.

**AI-Ready Data** means encoding these business meanings—tables, joins, metrics, rules, and provenance—in machine-readable layers so agents do not have to guess.

## 2. The big picture: four pillars of AI-Ready Data

In industry decks, catalogs, semantic layers, knowledge graphs, and ontologies are often blurred together. In practice, each owns a distinct slice of the problem.

### What each component owns—and what it does not

| Component | Plain analogy | What it owns | What it does NOT own | Primary questions |
|---|---|---|---|---|
| **Catalog & glossary** | Library index & corporate dictionary | Descriptions, lineage, data contracts, term-to-column discovery | Fan-trap prevention, deterministic metric SQL | Starting line for Q1–Q4 |
| **Semantic layer** | Governed KPI compiler | Compiling agreed metrics, dimensions, and grains into SQL | Multi-hop relation traversal, free-text links | **Q1 Aggregation** |
| **Knowledge graph** | Investigation corkboard | Storing and traversing concrete entity-relationship facts | Replacing warehouse `SUM`/`GROUP BY` ledgers | **Q2 Relations**, **Q4 clues** |
| **Ontology & SHACL** | Rulebook & strict auditor | Formal class/logic rules (OWL) and integrity constraints (SHACL) | Bulk transactional storage, final legal rulings | **Q3 Rule check**, **Q2 mapping** |

Two common misconceptions are worth clearing up right away.

First, **GraphRAG is not a fifth data layer.** It is a retrieval pattern built on top of an extracted knowledge graph (analyzed in detail in Part 3).

Second, **not all knowledge graphs share the same trustworthiness.** A **mapped knowledge graph** built deterministically from database tables is verified and reproducible. An **extracted knowledge graph** pulled by an LLM from free text always carries extraction noise and missing entities. Keeping the two paths separate is the backbone of a safe architecture.

### Two questions that guide the rest of this post

Whenever you evaluate a vendor tool or internal design, two questions expose its strengths and failure modes quickly:

1. **Is it verified?** Has a human or executable check confirmed the metric, mapping, rule, or edge—or are you serving raw LLM output?
2. **Where does the LLM stop touching the answer?** The **stochastic boundary** appears at two distinct stages: **build-time** (drafting schemas, mappings, or extracting graph triples) and **query-time** (answering a user's request). Whether query-time LLM output stops after writing raw SQL or before compilation by picking a few names from an approved catalog determines reproducibility and safety.

Let's examine the four pillars in dependency order: Catalog → Semantic Layer → Knowledge Graph Basics → Ontology & SHACL → Connecting Tables and Documents.

## 3. Catalogs and glossaries: narrowing the starting line

Drop an agent into a warehouse with 200 tables and 3,000 columns, and it gets lost before writing a single clause. Nothing in the table names tells it whether `claim`, `claim_raw`, or `claim_tmp_2025` is the governed source of truth. **Catalogs and glossaries** narrow that search space cleanly.

### Four layers of business context on top of technical metadata

A raw column list is not enough. Agents rely on four business-context layers attached to technical metadata:

- **Descriptions and synonyms:** Tagging `paid_amount` with business terms ("paid claim amount", "payout").
- **Data lineage:** Tracing how `claim_raw` transforms into `claim_mart` via [OpenLineage](https://openlineage.io/docs/spec/object-model/), steering agents away from staging tables.
- **Data contracts:** Machine-readable quality guarantees (`paid_amount >= 0`, unique `claim_id`, 04:00 daily SLA) such as [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/).
- **Ownership and access scope:** Documenting steward teams, PII columns, and permitted groups.

### Three tiers of vocabulary: taxonomy, SKOS, and ontology

Vocabulary structure grows in three steps:

1. **Taxonomy:** A plain parent-child hierarchy ("Paid Claims > Auto Paid Claims").
2. **SKOS (Simple Knowledge Organization System):** A W3C standard for controlled vocabularies ([W3C SKOS](https://www.w3.org/TR/skos-reference/)) capturing preferred labels (`prefLabel`), synonyms (`altLabel`), definitions, and broader/narrower links.
3. **Ontology (OWL):** Moves beyond terms to formal logical axioms ("Policy and Customer are disjoint"), covered in Section 6.

Before looking at a SKOS snippet, here are the core **RDF Turtle** tokens we will reuse through Section 7:

- **Triples ending with `.`:** Every statement is `subject predicate object .`.
- **`@prefix` namespaces:** Shortens global unique identifiers (IRIs like `<https://example.com/insurance#>`) into `ins:`. They look like URLs to avoid ID collisions across systems, not to serve HTTP pages.
- **`a`, `;`, `,`, `[ ... ]`:** `a` is shorthand for `rdf:type`; `;` continues the same subject; `,` lists multiple values for the same subject and predicate; `[ ... ]` creates an anonymous inline block (a blank node, much like an inline JSON object without a variable name).
- **Typed literals (`^^`), language tags (`@en`/`@ko`), and `prov:wasDerivedFrom`:** `"2026-01-11"^^xsd:date` attaches a datatype, `@en` marks language, and `prov:wasDerivedFrom` is the W3C provenance predicate ([PROV-O](https://www.w3.org/TR/prov-o/)) linking a fact to its source document.

```turtle
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ins:  <https://example.com/insurance#> .

ins:PaidClaimAmount a skos:Concept ;
    skos:prefLabel "Paid Claim Amount"@en ;
    skos:altLabel  "Claim Payout"@en , "Paid Loss"@en ;
    skos:definition "Actual payout issued to the customer after claim approval (payment.paid_amount, payment.paid_date)."@en ;
    skos:broader   ins:ClaimMetric .
```

Notice how `skos:broader` differs from OWL's `rdfs:subClassOf` (Section 6). `skos:broader` is a loose thesaurus link ("Paid Claim Amount falls under the broader topic Claim Metric") that never triggers logical contradictions. By contrast, `rdfs:subClassOf` asserts a strict mathematical subset ("every `AutoPolicy` is a `Policy`") that interacts with `owl:disjointWith` to flag inconsistencies.

You do not need SKOS on day one. Inside a single organization, a clean Postgres or YAML glossary is plenty. SKOS pays off when harmonizing vocabularies across subsidiaries or external regulatory standards without ID collisions.

### Runtime schema linking and where catalogs stop

When Q1 arrives, the agent runs **schema linking** through catalog APIs or MCP tools:

1. `search_glossary("paid claim amount")` → resolves to `payment.paid_amount` and `payment.paid_date`.
2. `get_lineage("claim")` → selects governed `claim` over `claim_raw` and finds `claim.loss_region`.
3. `get_contract("payment")` → confirms `paid_amount >= 0` and fresh daily runs, shrinking 8 tables to **2 tables and 3 key columns (+ join key `claim_id`)**.

Empirical benchmarks underline how costly schema linking is: in [BEAVER v3 (2026)](https://arxiv.org/abs/2409.02038), **35.2%** of 275 sampled residual failures (even with subtask annotations provided) were schema-linking errors. Natural schema naming ([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)) improved SQL accuracy directly, while active metadata traversal ([Metadata Reasoner, 2026](https://arxiv.org/abs/2604.20144)) lifted KramaBench table-discovery F1 to 88.6% (+10.7 percentage points). Pair catalogs with CI drift checks so renamed columns never leave stale descriptions behind.

Still, a catalog is a **reference book**, not an execution engine. On its own, it cannot prevent 1:N join duplication, stop an LLM from picking `loss_date` today and `paid_date` tomorrow, or uncover repair shops mentioned only inside adjuster notes. Locking down metrics and join grains is the job of the semantic layer.

## 4. Semantic layers: locking down numbers in code (Q1)

A **semantic layer** declares approved metrics and join paths in version-controlled code and compiles every request into deterministic SQL. Instead of asking the LLM to write SQL, you restrict it to picking names from an approved registry.

### Why plain SQL views are not enough

A common backend question is: *"Why not just create a few `CREATE VIEW` definitions?"*

Each SQL view freezes one join path and one grain. As teams ask for payouts by region-quarter, by agency-month, and alongside premiums per policy, views multiply explosively (**view sprawl**). Worse, running another `SUM` over a view that already joined a 1:N child table silently inflates the total.

A semantic layer decomposes tables into three reusable building blocks:

- **Entities:** Join keys (`JOIN` — `claim_id`, `policy_id`).
- **Dimensions:** Grouping and filter columns (`GROUP BY`, `WHERE` — `loss_region`, `paid_date`).
- **Metrics:** Governed aggregation formulas (`SELECT SUM(...)`, ratios — `total_paid_amount`).

At query time, the compiler assembles grain-safe `WITH` CTEs automatically. As of December 2026, mainstream tools fall into three families:

| Family | Where joins & metrics live | What the LLM selects | Key constraint |
|---|---|---|---|
| **Metric-centric:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | Semantic models (compiler discovers join paths per request) | Metric, dimension, and filter names | Max 2-hop joins (3 tables) |
| **Model-centric:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | Pre-declared `explore` / cube files | Fields inside an `explore` or view | No ad-hoc joins outside declared views |
| **Warehouse-native:** [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | First-class schema objects inside the warehouse | Metrics and dimensions in `SELECT` | Tied to that warehouse |

These three families split along two architectural axes: **when join paths are decided** and **where the semantic engine runs**.

- **Metric-centric (e.g., dbt MetricFlow)** declares primary/foreign entities and metrics independently on each table. At query time, the compiler traverses the entity graph dynamically to build the join SQL—no need to pre-author a separate view for every table combination. To keep automatic graph traversal from exploding, MetricFlow caps joins at 2 hops (3 tables, such as `payment -> claim -> policy`), so a 4-table path reaching `agent` requires rolling two tables into an upstream model first.
- **Model-centric (e.g., LookML, Cube)** has analysts explicitly pre-wire the allowed join graph inside an `explore` (LookML) or cube/view file (Cube)—for instance, a `claims_explore` joining `payment`, `claim`, `policy`, and `agent`. The LLM or BI tool only selects fields exposed inside that pre-built boundary. Deep 3+ hop joins stay fully predictable and governed, but any table combination outside a declared `explore` is unreachable until an analyst edits and deploys the model.
- **Warehouse-native (e.g., Snowflake Semantic Views)** changes where the layer lives. Metric-centric and model-centric tools run as an external semantic layer outside the warehouse, making it easier to span or migrate across Snowflake, Redshift, and BigQuery. A warehouse-native view registers entities, dimensions, and metrics directly as first-class DDL objects inside the database itself: the SQL engine resolves them at compile time with zero extra network hop, zero metadata sync lag, and native database RBAC and row-level security—at the cost of tying your semantic definitions to that single warehouse vendor.

Agents interact with this layer through APIs or MCP servers—for instance, the [dbt MCP server](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) exposes `list_metrics`, `get_dimensions`, `query_metrics`, and `get_metrics_compiled_sql` for auditing.

### Q1 walkthrough: from MetricFlow YAML to compiled SQL

Here is **Q1 ("total paid claim amount by region last quarter")** declared in dbt MetricFlow ([dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions)):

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

Four keywords explain the entire file:

- **`primary` vs. `foreign`:** `primary` marks the unique 1-side key (PK); `foreign` marks the N-side join key (FK), telling the compiler where duplication can occur.
- **`agg_time_dimension: paid_date`:** Sets the metric's default time axis, exposed to queries as the reserved alias **`metric_time`**.
- **`dimension: categorical`:** Marks `GROUP BY` columns like region or product.
- **Double underscore (`__`):** `claim__loss_region` means "dimension `loss_region` on model `claim`."

When Q1 arrives, the LLM selects only `total_paid_amount`, `claim__loss_region`, and quarterly `metric_time`. Because only one region dimension is exposed, it cannot confuse `loss_region` with `customer.region`.

MetricFlow expects explicit date bounds, so resolving "last quarter" from December 2026 to `2026-07-01 .. 2026-09-30` still rests with the LLM ([MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). Tools such as [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) accept relative strings like `"last quarter"` natively, moving even date resolution inside the engine. The core SQL compiled for Q1 looks like this:

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

Why doesn't `payment LEFT JOIN claim` inflate `SUM(paid_amount)` here? Because of join direction: `payment` is the N-side (`foreign`) and `claim` is the 1-side (`primary`), so each payout row attaches at most one `loss_region` without multiplying rows. Fan traps erupt in the opposite direction—joining a 1-side parent (`policy`) directly to an N-side child (`payment`).

Grouping by `customer.region` would require `payment → claim → policy → customer` (3 hops), hitting MetricFlow's 2-hop limit; you either denormalize customer region onto `claim` during modeling or let the engine reject unmodeled requests instead of guessing.

### Anatomy of aggregation bugs: fan traps, chasm traps, and additivity

A semantic layer is not a SQL snippet library—it prevents subtle **grain** bugs automatically.

#### 1) Fan trap: 1:N joins duplicating parent measures

`policy` has one row per policy; `payment` has one row per payout. Policy `P00003` has an annual premium of **1,200,000 KRW** and two payouts (`CL00710`, `CL00846`) totaling **10,023,366 KRW**. A plain `JOIN` across `policy → claim → payment` produces:

| `policy_id` | `annual_premium` | `claim_id` | `paid_amount` |
|---|---|---|---|
| `P00003` | **1,200,000** *(duplicated)* | `CL00710` | 6,853,495 |
| `P00003` | **1,200,000** *(duplicated)* | `CL00846` | 3,169,871 |

Summing `annual_premium` over those two rows doubles it to **2,400,000 KRW** (breaking `COUNT(*)` and `AVG` as well). The grain-safe fix keeps a 1-row-per-policy **spine CTE**, pre-aggregates payouts into a **satellite CTE**, and joins them at the end:

```sql
-- Grain-safe query (spine + satellite CTE): premium 1,200,000 / paid 10,023,366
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

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Fan trap vs. grain-safe CTE compilation. A naive join duplicates policy P00003 across two payouts (2.4M premium), whereas spine + satellite CTEs preserve the exact 1.2M premium and 10,023,366 payout">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="Comparison diagram showing a naive join inflating P00003 annual premium to 2,400,000 on the left, versus a spine plus pre-aggregated satellite CTE producing the exact 1,200,000 premium and 10,023,366 payout on the right." />
</a>

#### 2) Chasm trap: two child tables bridged through a parent

A fan trap fans along one chain (`1 → N → M`). A **chasm trap** joins two independent child tables (`claim` and `coverage`, `N ← 1 → M`) through their shared parent `policy` ([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). If a policy has 2 claims (1M each) and 3 coverages (10M limit each), joining `claim JOIN policy JOIN coverage` creates a `2 × 3 = 6` row Cartesian product:

| Join strategy | Rows produced | Computed claim total | Computed coverage limit total |
|---|---|---|---|
| **Naive join** (`claim JOIN policy JOIN coverage`) | `2 × 3 = 6` | 6M (3× true 2M) | 60M (2× true 30M) |
| **Separate satellite CTEs** joined to `policy` spine | `1` | 2M (exact) | 30M (exact) |

#### 3) Additivity: numbers you can sum and numbers you must never average

Semantic models also declare metric **additivity** ([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)):

- **Additive:** Payouts sum validly across any dimension.
- **Semi-additive:** Month-end reserve balances sum across regions, never across months (summing Jan/Feb/Mar balances of 1B into "3B Q1 reserve" is wrong—take the latest snapshot).
- **Non-additive:** Ratios like loss ratio (`paid / premium`) break if you average sub-ratios:

| Branch | Paid | Premium | Branch loss ratio |
|---|---|---|---|
| Seoul | 400M | 1,000M | 40.0% |
| Jeju | 100M | 100M | 100.0% |
| **Wrong simple average** | — | — | **70.0%** *(wrong)* |
| **Correct ratio of sums** | 500M | 1,100M | **45.5%** *(exact)* |

Declaring a ratio metric guarantees the compiler always emits `SUM(paid) / SUM(premium)`.

### What to verify in production: human review and refusal tests

Two empirical findings matter before shipping a semantic layer:

First, **only human-verified models lift accuracy.** Across 311 tasks in [OntologyBench (2026)](https://arxiv.org/abs/2612.10226), human-reviewed semantic models raised accuracy by 8.2–13.2 percentage points, whereas unreviewed agent-built models showed no meaningful gain—and models with join precision below 0.80 actually lowered accuracy below the no-tool baseline.

Second, **test metric refusal separately.** Across 40 adversarial questions in [GROUND (2026)](https://arxiv.org/abs/2608.26157), even a frontier model (Claude Opus 4.8) achieved only a 0.86 refusal rate on unmodeled questions, inventing a missing YoY metric three times in a row.

Guard semantic models with four CI checks:

1. Model validation (`dbt sl validate`, [Validations](https://docs.getdbt.com/docs/build/validation))
2. Join-key uniqueness and referential integrity tests ([Data tests](https://docs.getdbt.com/docs/build/data-tests))
3. 1:1 reconciliation against quarterly finance ledgers
4. Explicit ownership for breaking changes ([dbt Groups](https://docs.getdbt.com/docs/build/groups))

## 5. Knowledge graph fundamentals: data models and query languages

Before diving into OWL ontologies and SHACL validation, it pays to learn how **knowledge graphs** store data and how graph query languages think ([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). That way, every RDF and SPARQL snippet in Sections 6 and 7 reads naturally.

### Relational DB vs. graph DB: when graphs actually pay off

Relational databases excel at fixed-schema transactions and multi-million-row aggregations (`SUM`, `GROUP BY`). Where SQL starts to hurt—even with `WITH RECURSIVE`—is variable-depth, potentially cyclic multi-hop traversal ("shop → claims → adjusters → other claims → other shops").

With branching factor $$d$$, traversal depth $$k$$, and total table size $$N$$, repeated B-tree self-joins in an RDB cost roughly $$O(d^k \log N)$$ per query. On a 10-million-row `claim` table, a 3-hop query performs thousands of random-I/O B-tree lookups against the global index and materializes large intermediate join tables at every hop. Native graph databases use **index-free adjacency**, storing direct physical pointers from each node to its incident edges. Once the starting node `CL00044` is found via one index seek, traversal simply chases memory/disk pointers at cost $$O(d^k)$$—completely independent of global table size $$N$$—and edges are first-class objects with their own IDs and attributes, needing no DDL migrations to add a new relationship type.

Graphs have their own pitfall: **supernodes**. If a single node like `"Seoul"` connects to 400,000 claims (extreme **degree**), walking `CL00044 → Seoul → other claims` explodes 400,000 intermediate edges mid-query and tanks latency. Keep high-fanout categories (`"Seoul"`, `"Auto Insurance"`) as node properties or cap traversal degree and direction.

| Dimension | Relational DB / Warehouse | Graph DB (LPG / RDF) |
|---|---|---|
| **Sweet spot** | Large-scale `SUM`/`GROUP BY`, structured transactions | Variable-depth multi-hop paths, community & link analysis |
| **Relationships** | Foreign-key indexes + runtime `JOIN`s | First-class edges traversed directly |
| **Schema evolution** | Upfront DDL changes | Incremental node/edge types and properties |
| **Anti-pattern** | Deep cyclic multi-hop pathfinding | Replacing enterprise financial `GROUP BY` ledgers |

### LPG vs. RDF: viewing claim `CL00044` across three models

Knowledge graphs fall into two major data models: **Labeled Property Graphs (LPG)** and **RDF Triple Graphs**.

<a href="/assets/images/kg-graphdb-101.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Three views of the same claim CL00044: relational tables + JOIN, Labeled Property Graph (LPG), and RDF 1.2 triple graph with named graphs">
  <img src="/assets/images/kg-graphdb-101.png" alt="Three-panel comparison of claim CL00044 represented in relational tables, an LPG with :Claim/:RepairShop/:Adjuster nodes and attributed edges, and an RDF 1.2 triple graph with inline annotations and named graphs." />
</a>

**1) Labeled Property Graph (LPG)**

Nodes and edges carry labels and key-value properties. Parentheses `()` denote nodes, brackets `[]` denote directed edges, and braces `{}` hold properties:

```cypher
(:Claim {claim_id: 'CL00044'})-[:REPAIRED_AT {loss_date: '2026-01-11', source: 'M00044'}]->(:RepairShop {shop_id: 'S07'})
```

LPG is standardized by **GQL** ([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html))—a dedicated graph query standard completely unrelated to the web API language GraphQL—and by **SQL/PGQ** ([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html)), which adds `FROM GRAPH_TABLE(...)` inside SQL.

**2) RDF triple graphs, named graphs, and RDF 1.2**

RDF stores every fact as an `(IRI subject, predicate, object)` triple. Adding a fourth slot `G` for a graph identifier turns each triple into a **Quad `(S, P, O, G)`**—a **named graph** that works like a SQL schema or S3 prefix, keeping verified table mappings (`graph/mapped`) physically isolated from LLM extractions (`graph/extracted`).

Historically, attaching metadata like a date or source document to an edge in RDF 1.1 was awkward: the predicate IRI `ins:repairedAt` is shared by every claim in the store, so hanging `lossDate` directly on `ins:repairedAt` would apply that date to every repair in the database. RDF 1.1 forced you to promote each edge into an anonymous helper node (reification) using four boilerplate triples before attaching properties:

```turtle
# Legacy RDF 1.1 reification: 6 triples just to attach date & provenance to one edge
_:stmt1 a rdf:Statement ;
    rdf:subject   claim:CL00044 ;
    rdf:predicate ins:repairedAt ;
    rdf:object    shop:S07 ;
    ins:lossDate  "2026-01-11"^^xsd:date ;
    prov:wasDerivedFrom memo:M00044 .
```

**RDF 1.2 Turtle** (W3C Working Draft, Nov 2026, [W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)) solves this with inline `{| ... |}` annotations:

```turtle
# RDF 1.2 Turtle fragment: assert an edge and attach edge metadata (loss date & sample note provenance)
@prefix ins:   <https://example.com/insurance#> .
@prefix xsd:   <http://www.w3.org/2001/XMLSchema#> .
@prefix prov:  <http://www.w3.org/ns/prov#> .
@prefix claim: <https://example.com/insurance/claim/> .
@prefix shop:  <https://example.com/insurance/repair_shop/> .
@prefix memo:  <https://example.com/insurance/memo/> .

claim:CL00044 ins:repairedAt shop:S07 {|
    ins:lossDate "2026-01-11"^^xsd:date ;
    prov:wasDerivedFrom memo:M00044
|} .
```

Because LPG and RDF can be converted into each other without losing information ([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)), choose by ecosystem: pick RDF for OWL reasoning, SHACL validation, cross-org vocabularies, and named-graph provenance; pick LPG for intuitive path traversal, graph algorithms, and app integration. Cloud graph engines (Amazon Neptune, Neo4j Aura, Google Spanner Graph) are compared in [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean).

### Learning Cypher, SPARQL, and Gremlin through one question (Q2)

In SQL, **Q2 ("other claims sharing `CL00044`'s repair shop and adjuster with report date in `2025-01-14 .. 2027-01-14`")** is a self-join on `claim`. Here is the exact same query in all three major graph languages.

#### 1) Cypher / openCypher (LPG declarative — draw arrow patterns)

`MATCH` plays the role of `FROM`/`JOIN`, `<>` means not equal, and `RETURN` acts as `SELECT` ([Neo4j Cypher Manual](https://neo4j.com/docs/cypher-manual/current/clauses/match/)):

```cypher
MATCH (c0:Claim {claim_id: 'CL00044'})-[:REPAIRED_AT]->(s:RepairShop),
      (c0)-[:HANDLED_BY]->(a:Adjuster),
      (other:Claim)-[:REPAIRED_AT]->(s),
      (other)-[:HANDLED_BY]->(a)
WHERE other.claim_id <> 'CL00044'
  AND other.report_date >= date('2025-01-14')
  AND other.report_date <= date('2027-01-14')
RETURN other.claim_id, other.report_date
```

#### 2) SPARQL 1.1 (RDF declarative — fill in `?variable` blanks)

`PREFIX` mirrors Turtle's `@prefix` without a trailing period ([W3C SPARQL 1.1](https://www.w3.org/TR/sparql11-query/)). `GRAPH <.../graph/mapped>` scopes the lookup to verified mapped triples, `?var` binds matching nodes/values, and `FILTER` acts like SQL `WHERE`. Reusing the same variable names (`?shop`, `?adj`) across triple patterns acts as an **implicit `INNER JOIN`**: `?other` matches only if it links to the exact same `?shop` and `?adj` bound by `CL00044`, and drops out if either edge is missing.

```sparql
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>

SELECT ?other ?d WHERE {
  GRAPH <https://example.com/insurance/graph/mapped> {
    claim:CL00044 ins:repairedAt ?shop ;
                  ins:handledBy  ?adj .
    ?other a ins:Claim ;
           ins:repairedAt ?shop ;
           ins:handledBy  ?adj ;
           ins:reportDate ?d .
  }
  FILTER (?other != claim:CL00044)
  FILTER (?d >= "2025-01-14"^^xsd:date && ?d <= "2027-01-14"^^xsd:date)
}
```

#### 3) Apache TinkerPop Gremlin (LPG imperative — walk step by step)

Unlike declarative pattern matching, Gremlin moves a **traverser** that carries its own path history as it walks the graph step by step. `.as('label')` bookmarks the current vertex inside that path history:

- Start at `CL00044` and bookmark it with `.as('c0')`.
- Walk `.out('REPAIRED_AT')` to the shop, `.in('REPAIRED_AT')` to sibling claims excluding `c0`, and bookmark each candidate with `.as('other')`. Then walk `.out('HANDLED_BY').in('HANDLED_BY')` and verify with `.where(eq('c0'))` that the adjuster loops back to the exact vertex bookmarked as `c0`.
- Jump back to the bookmarked `.select('other')` vertex, remove duplicate paths with `.dedup()`, and apply an inclusive date range with `P.gte(...).and(P.lte(...))` (for ISO-8601 string dates; typed date properties use engine date helpers).

```groovy
g.V().has('Claim', 'claim_id', 'CL00044').as('c0')
  .out('REPAIRED_AT').in('REPAIRED_AT').hasLabel('Claim').where(neq('c0')).as('other')
  .out('HANDLED_BY').in('HANDLED_BY').where(eq('c0'))
  .select('other').dedup()
  .has('report_date', P.gte('2025-01-14').and(P.lte('2027-01-14')))
  .valueMap('claim_id', 'report_date')
```

With Turtle, named graphs, and SPARQL under your belt, OWL ontologies and SHACL read cleanly.

## 6. Ontologies and SHACL: formalizing domain rules and catching contradictions (Q3)

An **ontology** defines shared concepts (classes), relationships (properties), and logical rules (axioms) spanning both relational tables and unstructured documents ([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

In production, ontologies do real work in three places: expanding abstract queries into table `UNION` SQL inside virtual knowledge graphs (Section 7), enforcing policy and provenance checks via SHACL (Q3), and serving as an allowlist to validate LLM-generated queries and extractions. If you only need two or three simple business checks, plain SQL or Python is simpler and better.

### T-Box, R-Box, and A-Box: schema, derived rules, and concrete facts

Description Logic—the formal foundation of OWL 2—splits knowledge into three boxes that map straight onto database concepts ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)):

- **T-Box (schema ≈ DDL):** Classes, properties, and disjointness declarations.
- **R-Box (derived relationship rules):** Property compositions such as "a claim's policy's holder is the claimant."
- **A-Box (data ≈ `INSERT` rows):** Concrete facts about `CL00044`, `P00757`, and `C0034`.

Using the Turtle tokens from Section 3, the snippet below reads cleanly (`( ins:claimOf ins:heldBy )` is an ordered RDF list):

```turtle
@prefix ins:    <https://example.com/insurance#> .
@prefix owl:    <http://www.w3.org/2002/07/owl#> .
@prefix rdfs:   <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:    <http://www.w3.org/2001/XMLSchema#> .
@prefix prov:   <http://www.w3.org/ns/prov#> .
@prefix claim:  <https://example.com/insurance/claim/> .
@prefix policy: <https://example.com/insurance/policy/> .
@prefix cust:   <https://example.com/insurance/customer/> .
@prefix memo:   <https://example.com/insurance/memo/> .

# T-Box: classes, disjointness, inheritance, properties, cardinality (1 policy per claim)
ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .

# Every Claim must have exactly 1 claimOf edge pointing to a Policy
ins:Claim rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass ins:Policy
] .

# R-Box: property chain (claim -> policy -> customer = claimant)
ins:claimant a owl:ObjectProperty ; owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

# A-Box: valid claim (CL00044) and 5 test fixture claims (CL09001-CL09005)
cust:C0034    a ins:Customer .
policy:P00757 a ins:AutoPolicy ; ins:heldBy cust:C0034 ;
              ins:startDate "2025-01-13"^^xsd:date ; ins:endDate "2026-01-13"^^xsd:date .
claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2026-01-11"^^xsd:date .
claim:CL09001 a ins:Claim ; ins:lossDate "2026-05-10"^^xsd:date .                               # missing policy
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .                        # two policies
claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ; ins:lossDate "2026-02-01"^^xsd:date .  # out of period
claim:CL09004 a ins:Claim ; ins:licenseFinding [ ins:status "unlicensed" ; prov:wasDerivedFrom memo:M09004 ] .
claim:CL09005 a ins:Claim ; ins:claimOf cust:C0034 .                                           # customer as policy
```

In Description Logic notation—where $$\circ$$ composes two relations and $$\sqsubseteq$$ means "implies"—the R-Box rule reads:

$$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$

Three OWL constructs in the snippet above explain the rest of the section:

- **`owl:ObjectProperty` vs. `owl:DatatypeProperty`, and `domain`/`range`:** Entity-to-entity edges like `claimOf` or `heldBy` are `ObjectProperty`, whereas entity-to-literal attributes like `lossDate` or `startDate` are `DatatypeProperty`. `rdfs:domain` declares the subject class and `rdfs:range` declares the object class.
- **Set-theoretic meaning of `rdfs:subClassOf [ a owl:Restriction ... ]`:** The blank block `[ a owl:Restriction ... ]` defines an anonymous set—"the set of all things with exactly one `claimOf` edge to a `Policy`"—and `ins:Claim rdfs:subClassOf [ ... ]` states that every `Claim` must belong to that set.
- **2-hop property-chain trace:** The A-Box stores only `claim:CL00044 --claimOf--> policy:P00757` and `policy:P00757 --heldBy--> cust:C0034`. Applying the R-Box chain axiom automatically derives (**entails**) `CL00044 --claimant--> C0034` even though that triple was never written.

### Why OWL lets missing and duplicate links pass (open-world assumption)

Run an OWL reasoner on the A-Box above and you get a surprise: even though every claim must have exactly one policy, both `CL09001` (zero policies) and `CL09002` (two policies) pass without error.

Two semantics explain why. First, OWL adopts an **open-world assumption (OWA)**: absence of a record means "unknown," not "false." Second, OWL makes **no unique-name assumption (UNA)**: unless told `P00757` and `P00557` are distinct, the reasoner treats them as potential aliases for the same policy.

Watch how the same three broken claims behave under OWL vs. a closed-world validator (RDB / SHACL):

1. **`CL09001` (missing policy):** RDB/SHACL raises `NOT NULL` / `minCount`. OWL assumes a policy exists somewhere unrecorded and passes.
2. **`CL09002` (two policies):** RDB/SHACL raises `maxCount`. OWL silently infers `P00757 owl:sameAs P00557` and passes.
3. **`CL09005` (customer linked as policy):** `claimOf` forces `C0034` to be a `Policy`, colliding with `Policy disjointWith Customer`. Here OWL finally flags a **logical inconsistency**.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: T-Box, R-Box, and A-Box for the insurer example. Dashed red edges are logical entailments derived by the ontology rather than stored in the data">
  <img src="/assets/images/insurance-tbox-abox.png" alt="Three-tier diagram of T-Box, R-Box, and A-Box showing Claim, Policy, Customer, and entailed red dashed edges CL00044 claimant C0034 and P00757 owl:sameAs P00557." />
</a>

Because formal logic obeys the **principle of explosion**—from a single contradiction, any arbitrary statement becomes derivable—an inconsistent ontology invalidates every inference across the graph, making consistency checking the first release gate. Likewise, trying to simulate a unique-name assumption by asserting `owl:differentFrom` across every pair of policies ($$O(N^2)$$ declarations for a million policies) never scales; missing and duplicate checks belong in SHACL.

Full OWL 2 DL reasoning scales exponentially in the worst case, so W3C standardizes three tractable **OWL 2 Profiles** that deliberately trade away specific features ([W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)):

| Profile | Design goal | Deliberately omitted | Typical engines / use cases |
|---|---|---|---|
| **OWL 2 EL** | Classify huge hierarchies (100k+ classes) fast | Universal restrictions, inverse properties | Clinical terminologies (SNOMED CT) |
| **OWL 2 RL** | Materialize inferences via `if-then` rules | Existential generation of anonymous new entities | Triple stores ([GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html), [RDFox](https://docs.oxfordsemantic.tech/reasoning.html)) |
| **OWL 2 QL** | Rewrite SPARQL to non-recursive SQL over live RDBs | Property chains, transitive properties, `owl:sameAs`, exact cardinality | Virtual KGs ([Ontop](https://ontop-vkg.org/guide/)) |

Here is what each profile deliberately trades away—and why—on our insurance domain:

- **OWL 2 EL (massive taxonomy classification):** Built to classify 350,000+ concepts (like SNOMED CT) in polynomial time. It omits universal restrictions (`owl:allValuesFrom`, e.g., *"every shop linked to an elite policy must be Tier-1 certified"*) and inverse properties (`owl:inverseOf`) because combining them forces exponential case-splitting during classification.
- **OWL 2 RL (forward-chaining rule materialization):** Built for triple stores (GraphDB, RDFox) that run `if-then` rules at write time and pre-store (**materialize**) inferred triples for fast reads. It forbids existential conclusions (`owl:someValuesFrom`, e.g., *"every claim must have some policy"*) because forward-chaining engines would keep inventing endless anonymous blank nodes (`_:b1`, `_:b2`, ...) in an infinite rule loop.
- **OWL 2 QL (virtual KGs / live SQL rewriting):** Built for engines like Ontop that leave data in relational tables and compile SPARQL into **recursion-free standard SQL (`SELECT`/`JOIN`/`UNION`)** on the fly. Because flat non-recursive SQL cannot evaluate unbounded recursion or equivalence collapse in one pass, OWL 2 QL drops transitive properties ("parent agency of parent agency..."), property chains (`claimOf ∘ heldBy`), `owl:sameAs` entity merging, and exact cardinality—in exchange for zero-copy querying over massive live RDBs.

### The classic production bug: treating `rdfs:domain` like an input check

Teams increasingly prompt LLMs to draft ontologies from docs or questions, yet empirical evaluations warn against skipping human review. In [Lippolis et al. (ESWC 2025)](https://arxiv.org/abs/2503.05388), the #1 recurring LLM error—and one backend engineers make too—is **treating `rdfs:domain` and `rdfs:range` like database validation constraints**.

Suppose you want `hasNote` to attach memos to either a `Policy` or a `Claim`, and write:

```turtle
# Common bug: intended as "Policy OR Claim can have notes"
ins:hasNote rdfs:domain ins:Policy , ins:Claim .
```

To developers used to union types (`Policy | Claim`), that looks like "either one." In OWL, however, `rdfs:domain` is an **inference rule**: "anything using this property *must* belong to this class." Listing two classes means **their intersection (`Policy AND Claim`)**.

The moment you attach a memo to claim `CL00044`, the reasoner does not raise an error—it quietly concludes that **`CL00044` is both a `Claim` and a `Policy`**. If `Policy` and `Claim` are disjoint, the entire ontology turns inconsistent; if not, claims silently leak into policy counts. For "either/or" inference, declare `owl:unionOf`; for input validation, move the rule out of OWL into SHACL `sh:or`. The exact same intersection rule applies to `rdfs:range`: listing two range classes forces the object into both classes simultaneously.

### Closed-world auditor SHACL and Policy Article 4 (Q3)

Catching missing and duplicate fields like Pydantic or JSON Schema belongs to **SHACL (Shapes Constraint Language)** ([W3C SHACL](https://www.w3.org/TR/shacl/)). `sh:NodeShape` targets a class (`sh:targetClass`) and validates property paths (`sh:path`):

```turtle
@prefix ins: <https://example.com/insurance#> .
@prefix sh:  <http://www.w3.org/ns/shacl#> .

ins:ClaimShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:claimOf ;
        sh:minCount 1 ; sh:maxCount 1 ; sh:class ins:Policy ;
        sh:message "Every claim must link to exactly one policy."@en
    ] .
```

On our three test claims, SHACL cleanly flags `CL09001` (`minCount`), `CL09002` (`maxCount`), and `CL09005` (`sh:class`).

Applying this split to **Q3 ("Is this loss covered under Article 4?")** divides the four exclusions into three tracks (in our synthetic data, all 42 exclusion clues live inside adjuster notes):

| Article 4 exclusion | Source of truth | Decision mechanism |
|---|---|---|
| **Outside policy period** | Loss date, policy start/end (tables) | SHACL-SPARQL check over table data |
| **Unlicensed driving** | License finding (notes; `CL09004` carries provenance and passes) | SHACL check requiring `prov:wasDerivedFrom` provenance (blocks unsourced facts) |
| **Racing / intentional act** | Purpose and intent (notes) | LLM surfaces policy clause + note evidence; human adjuster decides |

Using the SPARQL syntax from Section 5, SHACL-SPARQL checks date bounds. Note a key convention: `sh:select` returns **violation rows**—zero rows returned means validation passed, while any returned row flags `$this` (the claim under test) and `?value` (the offending loss date). In the second shape, `sh:targetObjectsOf` audits every extracted `licenseFinding` node for source provenance. In the table above, `CL09004` "passing" does not mean approving an unlicensed driver's payout—it confirms that the extracted finding carries mandatory `prov:wasDerivedFrom memo:M09004` provenance so it can safely enter Q3's exclusion review (an unsourced extraction would be blocked right here):

```turtle
@prefix ins:  <https://example.com/insurance#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .

ins:LossInPeriodShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:sparql [
        sh:message "Loss date falls outside the policy period (Article 4)."@en ;
        sh:select """
            PREFIX ins: <https://example.com/insurance#>
            SELECT $this ?value WHERE {
                $this ins:claimOf ?p ; ins:lossDate ?value .
                ?p ins:startDate ?s ; ins:endDate ?e .
                FILTER (?value < ?s || ?value > ?e)
            }
        """
    ] .

ins:LicenseFindingShape a sh:NodeShape ;
    sh:targetObjectsOf ins:licenseFinding ;
    sh:property [
        sh:path prov:wasDerivedFrom ; sh:minCount 1 ;
        sh:message "Facts without a source document cannot be used for coverage decisions."@en
    ] .
```

> **Watch out:** `LossInPeriodShape` only matches when all three dates are present—a missing date silently passes with zero violations unless paired with `sh:minCount 1` shapes. And because code cannot interpret gray-area clauses like driving under suspension, a sound Q3 response returns checked rules, deferred items, policy text, and note citations together.

### Scoping with competency questions (CQs) and 5 release gates

Trying to model the entire company at once collapses under maintenance cost. Modern ontology engineering locks scope with **Competency Questions (CQs)**—the TDD unit tests of an ontology—such as "Who is the claimant for each claim? (CQ1)" or "Which claims fall outside the policy period? (CQ2)":

```sparql
# CQ2 unit test: out-of-period claims (expected: CL09003)
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

Use LLMs strictly as drafting assistants inside a 5-step release workflow:

1. **Freeze CQs:** Agree on the exact business questions and expected outputs.
2. **Draft with an LLM:** Generate initial classes and properties from CQs and docs.
3. **Run automated gates:** RDF syntax (`RDFLib`), reasoner consistency (`HermiT`), anti-pattern linting (`OOPS!` catching `rdfs:domain` intersections), CQ SPARQL tests, and sample SHACL checks.
4. **Domain steward review:** Have business owners sign off on semantics and edge cases.
5. **Versioned release tag (`2026Q3`):** When `Policy` later splits into personal and commercial subclasses, deprecate old IRIs like versioned REST endpoints and version R2RML mappings together so downstream queries never break silently.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Ontology release gates. An LLM draft must pass five automated checks and human review before receiving a release tag">
  <img src="/assets/images/ontology-release-gates.png" alt="Flowchart showing CQ authoring and LLM drafting passing through five automated gates (RDF syntax, consistency, anti-pattern linter, CQ SPARQL tests, sample SHACL) and human review to earn the 2026Q3 release tag." />
</a>

## 7. Connecting tables and notes in a knowledge graph (completing Q2)

Now let's connect our graph fundamentals and ontology to live insurer data to solve **Q2 (claims sharing `CL00044`'s repair shop and adjuster within ±365 days)** end to end.

### Two ingestion routes: mapped vs. extracted graphs

Facts enter a knowledge graph through two routes that should never be mixed:

- **Mapped KG (`graph/mapped`):** Deterministically projects database rows using human-reviewed R2RML rules. No LLM touches build time, so rebuilds are 100% reproducible—but `NULL` columns stay invisible.
- **Extracted KG (`graph/extracted`):** Uses LLMs to pull entities and links from free-text adjuster notes. It recovers hidden relationships, but carries extraction uncertainty.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Two routes into the knowledge graph: deterministic R2RML table mapping (left, verified) and note extraction with provenance and human promotion back to claim.shop_id (right)">
  <img src="/assets/images/kg-two-routes.png" alt="Two-route diagram showing tables flowing via R2RML into graph/mapped on the left (missing NULL shop_id rows), while adjuster notes flow via entity linking into graph/extracted on the right and promote reviewed links back into claim.shop_id." />
</a>

### R2RML mapping and the moment `NULL` disappears (Q2 Step 1)

[R2RML (2012)](https://www.w3.org/TR/r2rml/) is the W3C standard for mapping relational rows to RDF triples. `rr:logicalTable` picks the source table, `rr:subjectMap` mints each row's IRI and target named graph (`rr:graphMap`), and `rr:predicateObjectMap` maps columns to edges or literals:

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
    rr:objectMap [ rr:template "https://example.com/insurance/repair_shop/{shop_id}" ]
  ] ;
  rr:predicateObjectMap [
    rr:predicate ins:handledBy ;
    rr:objectMap [ rr:template "https://example.com/insurance/adjuster/{adjuster_id}" ]
  ] .
```

Compare what happens when two rows pass through `#ClaimMap`—`CL00044` (populated) and `CL00023` (`shop_id = NULL`):

| Source row (`claim`) | Triples emitted by R2RML | Effect |
|---|---|---|
| `CL00044` (`shop_id='S07'`, `adjuster_id='AJ03'`, `report_date='2026-01-14'`) | `a ins:Claim`, `reportDate`, `repairedAt shop:S07`, `handledBy adj:AJ03` (**4 triples**) | Anchor node populated |
| `CL00023` (`shop_id=NULL`, `adjuster_id='AJ03'`, `report_date='2026-03-02'`) | `a ins:Claim`, `reportDate`, `handledBy adj:AJ03` (**3 triples — no `repairedAt`**) | **`repairedAt` edge simply vanishes** |

In R2RML, `rr:column` attaches a literal value (`"2026-01-14"^^xsd:date`), whereas `rr:template` builds an entity IRI edge (`shop:S07`). Because R2RML drops triples whenever a template variable is `NULL`, Section 5's Q2 SPARQL—whose `?other ins:repairedAt ?shop` acts like an `INNER JOIN`—drops `CL00023` automatically; querying optional attributes requires SPARQL `OPTIONAL` (the equivalent of SQL `LEFT JOIN`). Running Section 5's Q2 SPARQL over `graph/mapped` deterministically returns **47 matches** (`CL00061`, `CL00086`, etc.), while **9 true matches** (`CL00023`, etc.) remain missing because their `shop_id` is `NULL`.

### Knowledge graphs without copying data: OBDA and SQL rewriting

The same R2RML mapping can run in two modes: **materialized** (ETL into a graph DB) or **virtual** (**OBDA, Ontology-Based Data Access**), leaving data inside relational tables and rewriting SPARQL to live SQL at query time ([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)).

| Dimension | Materialized KG | Virtual KG (OBDA) |
|---|---|---|
| **Storage** | Copied into a separate graph DB | Zero copies (queries live RDB / lake) |
| **Freshness & deletion** | Lags by sync interval (deletes need separate cleanup) | Immediately reflects live tables |
| **Reasoning scope** | OWL 2 RL materialization, rich multi-hop + doc graph | OWL 2 QL (non-recursive SQL rewrite) |
| **Representative engines** | Amazon Neptune, GraphDB, RDFox | Ontop (used inside AWS COA in Part 2) |

OBDA rewrites an ontology query into SQL in four steps (**PerfectRef**, [Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)). Here `*` is an anonymous wildcard meaning "connected to any value" (`claimOf(*, x)` means any claim pointing to `x`; `heldBy(x, *)` means `x` linked to any customer). Trace the query "all policies (`Policy(x)`)" across four axioms (`I1`: AutoPolicy ⊆ Policy, `I2`: `claimOf` range is Policy, `I3`: `heldBy` domain is Policy, `I4`: every Policy has a holder):

1. **Query arrives:** `Policy(x)`.
2. **Backward axiom expansion:** The engine asks "what implies `Policy(x)`?"
   - `I1`: `AutoPolicy(x)` → `Policy(x)` adds branch `AutoPolicy(x)`.
   - `I2`: `claimOf(*, x)` → `Policy(x)` adds branch `claimOf(*, x)`.
   - `I3`: `heldBy(x, *)` → `Policy(x)` adds branch `heldBy(x, *)`.
   - `I4`: Expanding `heldBy(x, *)` loops back to `Policy(x)`; the engine detects the cycle and halts.
3. **R2RML SQL unfolding:** Each branch translates into a `UNION` query.
4. **Minimization:** Branches 2 (`WHERE product = 'AUTO'`) and 4 (`WHERE customer_id IS NOT NULL`) are strict subsets of `SELECT policy_id FROM policy` and are pruned.

```sql
-- Step 3: four PerfectRef branches unfolded via R2RML
SELECT policy_id FROM policy                                       -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product = 'AUTO'          -- AutoPolicy(x) -> subset of branch 1, pruned
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL      -- claimOf(*, x) -> survives!
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;  -- heldBy(x, *)  -> subset of branch 1, pruned

-- Step 4: minimized live SQL
SELECT policy_id FROM policy
UNION
SELECT policy_id FROM claim WHERE policy_id IS NOT NULL;
```

Notice the twist: if your warehouse enforces a `FOREIGN KEY` from `claim.policy_id` to `policy.policy_id`, branch 3 is provably a subset of `policy` and gets pruned too. In a **legacy warehouse without enforced FKs**, branch 3 survives and recovers orphan policy IDs missing from the master `policy` table.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: PerfectRef rewriting tree for Policy(x). Axioms I1–I3 spawn branches, I4 stops on cycle detection, and minimization leaves two SQL queries">
  <img src="/assets/images/perfectref-tree.png" alt="PerfectRef rewriting tree expanding Policy(x) via axioms I1, I2, I3 and halting at I4, followed by SQL minimization leaving only policy and claim branches." />
</a>

OBDA's main hazard is **silent failure**. Suppose `ins:TowTruck` exists in the ontology but has no R2RML mapping to any database table. If an LLM writes `SELECT ?t WHERE { ?t a ins:TowTruck }`, OBDA runs with zero syntax errors and returns **0 rows**—making the user think no tow-truck incidents exist rather than knowing the concept is unmapped. Guard both sides of generation:

- **Before generation — active ontology ([NaVQA, IJCAI 2026](https://www.ijcai.org/proceedings/2026/455)):** Strip unmapped classes like `ins:TowTruck` into a mapped "active ontology" so the LLM cannot invoke them in the first place.
- **After generation — type-checking repair ([OBQC, 2024](https://arxiv.org/abs/2405.11706)):** If an LLM skips `Policy` and writes `?claim ins:heldBy ?cust`, OBQC detects the `rdfs:domain` mismatch deterministically, repairs the path to `?claim ins:claimOf/ins:heldBy ?cust`, or abstains with "unknown" instead of returning a silent empty set.

Point OBDA at read replicas or lakes, and CI-check mapping drift whenever columns change. Note also from the table below that even A-2 (OBDA + NaVQA/OBQC) does not prevent 1:N fan/chasm aggregation traps, so governed KPIs like Q1 still belong in A-3 (the semantic layer).

Putting Path A's three structured stages (A-1 OBDA, A-2 OBDA + NaVQA/OBQC validation, A-3 Semantic layer) beside raw DDL Text-to-SQL clarifies when to use each:

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Comparison of structured Path A stages A-1 (OBDA), A-2 (NaVQA/OBQC validation), and A-3 (semantic layer)">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="Side-by-side comparison of LLM scope versus deterministic engine scope across OBDA (A-1), NaVQA/OBQC validation (A-2), and semantic layers (A-3)." />
</a>

| Dimension | A-1: Virtual KG (OBDA) | A-2: OBDA + NaVQA/OBQC | A-3: Semantic layer (MetricFlow, etc.) | Baseline: DDL Text-to-SQL |
|---|---|---|---|---|
| **LLM output** | SPARQL query | Active-ontology SPARQL + type repair | Approved metric/dimension names | Entire SQL (`JOIN`/`WHERE`/agg) |
| **SQL author** | OBDA engine (OWL 2 QL + R2RML) | OBDA engine after validation | Semantic compiler (grain-safe CTE) | LLM directly |
| **Strength** | Zero-copy multi-table concept integration | Blocks silent empty results; can abstain | Eliminates fan/chasm traps, 100% reproducible KPIs | Zero upfront modeling for ad-hoc exploration |
| **Key limit** | Silent empty results on unmapped concepts, wide `UNION`s | Extra repair round-trips; grain separate | Rejects unmodeled metrics or >2-hop joins | High risk of wrong joins, dates, or filters |
| **Best fit** | **Q2 relations** (base OBDA) | **Q2 relations** (production OBDA) | **Q1 governed aggregations** | One-off exploration (verify output) |

### Recovering the missing 9 claims from notes: entity resolution (Q2 Step 2)

To recover the 9 `NULL`-shop claims from adjuster notes without corrupting your graph (Part 3 dives deep into LLM extraction failure modes and GraphRAG), follow three production guardrails:

1. **Link to master IRIs (entity resolution):** Letting an LLM mint raw string nodes splits one shop into `"Daesung Motors Branch 7"`, `"DaesungMotors7(Gangnam)"`, and `S07`, hiding all 9 claims. Normalize text variations and link directly to existing `repair_shop` master IDs (`shop:S07`). Keep merge thresholds conservative: falsely collapsing an unrelated shop (`S01`) into `S07` drags innocent claims into a multi-hop fraud investigation.
2. **Isolate in a named graph with provenance:** Write extractions into `graph/extracted` with `PROV-O` note links so they never mix silently with `graph/mapped`, and close superseded edges (such as an adjuster reassignment) with RDF 1.2 validity timestamps (`{| ins:validFrom ... ; ins:validTo ... |}`) rather than overwriting history.
3. **Human review on disagreements and write-back:** Route only low-confidence or conflicting matches to a review queue, and promote confirmed links back into `claim.shop_id` so the next cycle moves them into `graph/mapped`.

Using a variable `GRAPH ?g` instead of a fixed IRI tells SPARQL to scan both `graph/mapped` and `graph/extracted` and return whichever graph supplied each `ins:repairedAt` edge in `?g`. Querying core claim fields from `graph/mapped` while letting `GRAPH ?g` span both graphs returns all **56 claims** (47 mapped + 9 extracted) tagged with their provenance graph `?g` (if a promoted claim temporarily appears in both graphs, deduplicate in the app preferring `graph/mapped`):

```sparql
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>

SELECT ?other ?d ?g WHERE {
  GRAPH <https://example.com/insurance/graph/mapped> {
    claim:CL00044 ins:repairedAt ?shop ;
                  ins:handledBy  ?adj .
    ?other a ins:Claim ;
           ins:handledBy  ?adj ;
           ins:reportDate ?d .
  }
  GRAPH ?g { ?other ins:repairedAt ?shop . }
  FILTER (?other != claim:CL00044)
  FILTER (?d >= "2025-01-14"^^xsd:date && ?d <= "2027-01-14"^^xsd:date)
}
```

In production at LinkedIn ([Xu et al., SIGIR 2024](https://arxiv.org/abs/2404.17723)), combining deterministic mapping of structured ticket fields with LLM extraction over ticket text raised retrieval **MRR** (Mean Reciprocal Rank—closer to 1 means more #1 hits) from 0.522 to 0.927 (+77.6%) and cut median issue-resolution time from 7 hours to 5 hours (-28.6%) in a six-month A/B test.

## 8. Putting it all together: routing, Q4 pipeline, and 5-step rollout

Now let's connect all four pillars into one cohesive application blueprint.

### Redrawing the map with our two design questions

Placing our two questions from Section 2—**verification** and the **stochastic boundary**—as axes maps all four pillars and both KG routes onto one 2×2 chart ([SPC, 2026](https://arxiv.org/abs/2608.16663)). The earlier and narrower the stochastic boundary, the easier the system is to audit and trust. **Path A** covers deterministic structured execution; **Path B** covers document-extracted graph retrieval.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 2x2 architecture map placing all four pillars along verification status, structured vs. unstructured data, and build/query stochastic boundaries">
  <img src="/assets/images/ai-ready-map.png" alt="2x2 matrix mapping semantic layers and mapped KGs to structured-verified, extracted KGs to unstructured-unverified, ontologies across the verified tier, and catalogs across the discovery boundary." />
</a>

At runtime, every incoming question starts in catalog schema linking and routes by intent:

<a href="/assets/images/question-four-pillars-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: End-to-end runtime flow from catalog schema linking into semantic layer (Q1), mapped/virtual + extracted KGs (Q2), ontology/SHACL + terms (Q3), and SQL pre-filter + document pipeline (Q4)">
  <img src="/assets/images/question-four-pillars-flow.png" alt="Runtime flowchart routing user questions from catalog schema linking into Q1 semantic compilation, Q2 mapped+extracted KG lookup, Q3 SHACL+policy evidence, and Q4 SQL pre-filtering plus document classification." />
</a>

### Q1–Q4 routing and what breaks on the wrong path

| Question | Right path | What breaks if routed wrong |
|---|---|---|
| **Q1 Aggregation** (paid claims by region) | Catalog → semantic layer name selection → compiled SQL | DDL Text-to-SQL picks wrong amount/date or hits fan traps |
| **Q2 Relations** (shared shop & adjuster) | `graph/mapped` (47) + `graph/extracted` (9) with provenance tags | Tables alone miss 9 memo-only links; extracted graph alone loses completeness |
| **Q3 Rule check** (Article 4 exclusions) | Table SHACL + provenance-checked note facts + policy clauses (human decides) | OWL alone passes missing/duplicate links; raw LLM hallucinates policy rules |
| **Q4 Corpus summary** (116 fraud claims) | SQL pre-filter (1,200 → 116) → note classification + code audit → SQL counts | Top-k vector RAG or GraphRAG reads a subset and silently undercounts 116 |

When a single question blends tables and prose, combine three hybrid patterns:

- **Routing:** Classify intent first and send each question to its best-fit engine (Q1–Q3).
- **Row-level text predicates inside SQL ([SUQL, 2023](https://arxiv.org/abs/2311.09818)):** Narrow candidates with SQL first, then evaluate a short LLM predicate per row—for example, `SELECT claim_id FROM claim WHERE loss_region = 'Seoul' AND ANSWER(memo_text, 'padded rental period?') = 'yes'` filters 1,200 claims to 150 Seoul notes before calling the LLM.
- **Extract-then-SQL-count ([SRAG, 2025](https://arxiv.org/abs/2503.01346)):** Exactly like our Q4 7-step pipeline below, extract structured labels into storage first and compute all counts with `GROUP BY` SQL. Plain top-k vector RAG reads only 10–20 chunks per query and structurally undercounts a 116-claim population.

> **When to consider GraphRAG:** Only when **thousands of unstructured documents remain even after SQL pre-filtering** and you need cross-document multi-hop links or corpus-wide synthesis. Always benchmark against reranked vector RAG at the same token budget first (covered in Part 3).

### Q4 walkthrough: 7-step hybrid pipeline

Filtering `claim` by `fraud_suspect = true` in 2026 narrows 1,200 claims down to **116**. At that size, a deterministic 7-step map-reduce pipeline beats building a GraphRAG index on both accuracy and cost:

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: 7-step hybrid pipeline for Q4 (116 fraud-suspect claims). SQL locks the population, human steward and audit gates check the taxonomy and labels, and SQL computes all counts">
  <img src="/assets/images/q4-hybrid-flow.png" alt="7-step flowchart filtering 1,200 claims to 116 via SQL, drafting candidate schemes, human steward approval of the scheme list, LLM labeling with quotes, human audit of sample labels, code check and SQL GROUP BY counts, and summary synthesis (33 + 36 + 47 = 116)." />
</a>

1. **Lock population via SQL:** Filter `fraud_suspect = true` with `loss_date` in 2026 → exact **116 claims**.
2. **Load notes & draft scheme candidates:** Fetch only those 116 adjuster notes and draft candidate fraud schemes with an LLM.
3. **Human steward approves scheme list:** Domain stewards review and freeze a fixed taxonomy (3 schemes + `unlabelled / to review`).
4. **Structured LLM labeling:** Classify each note against the approved taxonomy with verbatim supporting quotes in JSON.
5. **Human audit of labels:** Reviewers audit all 116 labels here (or a stratified sample / dual reviewers at scale) to catch misclassifications before counting.
6. **SQL aggregation:** Compute all counts and shares via `GROUP BY` SQL, never inside the LLM.
7. **Executive summary & final code check:** Synthesize prose from the verified count table and sample `claim_id` citations, then run a final code check verifying numbers and quotes.

| Fraud pattern | Count | Share *(rounded)* | Sample evidence (synthetic) |
|---|---:|---:|---|
| Staged third-party rear-end collision | 33 | 28.4% | Sudden braking / repeated contact with same vehicle |
| Inflated parts | 36 | 31.0% | Duplicate or inflated bumper/headlamp billing |
| Padded rental period | 47 | 40.5% | e.g., `CL00017` — rental billed 9 days longer than repair |
| **Total** | **116** | **100.0%** | **100% reconciled with SQL population** *(shares sum to 99.9% due to rounding)* |

### Avoiding over-engineering and a 5-step rollout

Not every team needs all four pillars on Monday morning. If you run fewer than 20 clean tables with straightforward queries, crisp schema documentation and a few governed SQL views are enough.

When cross-team KPIs conflict and structured tables intertwine with free-text records, roll out in five incremental stages:

1. **Lock a golden eval set:** Write 30–50 real business questions with ground-truth answers first.
2. **Catalog + semantic layer (Q1):** Document core marts and move finance-critical KPIs onto a semantic layer reconciled with the ledger.
3. **CQ-scoped ontology + SHACL (Q2, Q3):** Formalize only the rules and mappings demanded by your competency questions.
4. **SQL pre-filter + document graph (Q4):** Narrow populations with SQL before adding extraction or GraphRAG, benchmarked at matched token budgets.
5. **Engine-level permissions and feedback loop:** Catalogs, semantic layers, and OWL/SHACL do not enforce row/column security on their own—if an agent connects through a shared admin role, a Busan-branch adjuster asking Q1 can silently read Seoul and nationwide payouts. Propagate end-user identity to the data engine for row-level security (RLS) and column masking, isolate document ACLs in extracted graphs, and feed production SQL, refusal, and SHACL violation logs back into Step 1.

Never try to model the entire world upfront. Start from the questions that matter, place each piece of business meaning in the right pillar, and verify it before handing it to an agent.

Next, [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean) dissects how these four pillars map onto AWS Glue Business Context, SageMaker Catalog, dbt MetricFlow on Redshift, Bedrock KB Structured Search, Amazon Neptune vs. Neo4j vs. Spanner Graph, COA, and AWS Context security boundaries. [Four Pillars of AI-Ready Data: Knowledge Graphs and GraphRAG, from Algorithms to AWS (Part 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean) covers GraphRAG algorithms, controlled benchmarks, and AWS unstructured implementations.

## References

### 1. Why SQL-fluent agents still get enterprise data wrong

- [A Benchmark to Understand the Role of Knowledge Graphs on Large Language Model's Accuracy for Question Answering on Enterprise SQL Databases](https://arxiv.org/abs/2311.07509) — data.world, 2023
- [BEAVER: An Enterprise Benchmark for Text-to-SQL (v3)](https://arxiv.org/abs/2409.02038) — MIT, Harvard, TU Munich, Greenshoe, Intel, AWS AI, 2026

### 3. Catalogs and glossaries: narrowing the starting line

- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/) — OpenLineage Specification
- [Open Data Contract Standard (ODCS) v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/) — Bitol
- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [An Agentic Approach to Metadata Reasoning (v3)](https://arxiv.org/abs/2604.20144) — Google, 2026

### 4. Semantic layers: locking down numbers in code (Q1)

- [dbt Join Logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs
- [What is LookML?](https://cloud.google.com/looker/docs/what-is-lookml) — Google Cloud Looker
- [Cube Data Modeling Overview](https://cube.dev/docs/product/data-modeling/overview) — Cube
- [Overview of Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake
- [Available Tools in the dbt MCP Server](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt Labs
- [dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt Labs
- [dbt MetricFlow Commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt Labs
- [Cube REST API Query Format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube
- [What is a Chasm Trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP BusinessObjects
- [Additive, Semi-Additive, and Non-Additive Facts](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Kimball Group
- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions](https://arxiv.org/abs/2608.26157) — Cox Automotive, 2026
- [dbt Validations](https://docs.getdbt.com/docs/build/validation) — dbt Labs
- [dbt Data Tests](https://docs.getdbt.com/docs/build/data-tests) — dbt Labs
- [dbt Groups](https://docs.getdbt.com/docs/build/groups) — dbt Labs

### 5. Knowledge graph fundamentals: data models and query languages

- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) — Hogan et al., ACM Computing Surveys, 2021
- [ISO/IEC 39075:2024 GQL](https://www.iso.org/standard/76120.html) — ISO/IEC, 2024
- [ISO/IEC 9075-16:2023 SQL/PGQ](https://www.iso.org/standard/79473.html) — ISO/IEC, 2023
- [RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/) — W3C, 2026
- [Neo4j Cypher Manual: MATCH](https://neo4j.com/docs/cypher-manual/current/clauses/match/) — Neo4j
- [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/) — W3C, 2013

### 6. Ontologies and SHACL: formalizing domain rules and catching contradictions (Q3)

- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Studer et al., Data & Knowledge Engineering, 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Krötzsch et al., 2012
- [OWL 2 Web Ontology Language Profiles (Second Edition)](https://www.w3.org/TR/owl2-profiles/) — W3C, 2012
- [GraphDB Reasoning](https://graphdb.ontotext.com/documentation/11.2/reasoning.html) — Graphwise
- [RDFox Reasoning](https://docs.oxfordsemantic.tech/reasoning.html) — Oxford Semantic Technologies
- [Ontop Guide](https://ontop-vkg.org/guide/) — Free Univ. of Bozen-Bolzano, Ontopic
- [Ontology Generation using Large Language Models](https://arxiv.org/abs/2503.05388) — Lippolis et al., ESWC 2025
- [Shapes Constraint Language (SHACL)](https://www.w3.org/TR/shacl/) — W3C, 2017
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013

### 7. Connecting tables and notes in a knowledge graph (completing Q2)

- [R2RML: RDB to RDF Mapping Language](https://www.w3.org/TR/r2rml/) — W3C, 2012
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Calvanese et al., JAR 2007
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Xiao et al., IJCAI 2026
- [Increasing the LLM Accuracy for Question Answering: Ontologies to the Rescue! (OBQC)](https://arxiv.org/abs/2405.11706) — Allemang & Sequeda, 2024
- [Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering](https://arxiv.org/abs/2404.17723) — LinkedIn, SIGIR 2024

### 8. Putting it all together: routing, Q4 pipeline, and 5-step rollout

- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL (SPC)](https://arxiv.org/abs/2608.16663) — SPC, 2026
- [SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models](https://arxiv.org/abs/2311.09818) — Stanford, 2023
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
