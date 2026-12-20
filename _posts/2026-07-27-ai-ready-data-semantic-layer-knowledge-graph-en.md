---
layout: post
title: "Four Pillars of AI-Ready Data: Catalogs, Semantic Layers, Ontologies and Knowledge Graphs (Part 1)"
seo_title: "AI-Ready Data: Catalogs, Semantic Layers, Ontologies & KGs (Pt 1)"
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

*Disclosure: I work at AWS (Amazon Web Services). The interpretations and assessments here are my own, not an official AWS position. First published in July 2026 and reorganized in December 2026 around the four components of AI-Ready Data and how they work end to end. AWS services and open-source architectures are covered in [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean), and Graph DB fundamentals, GraphRAG algorithms, controlled benchmarks and AWS GraphRAG tooling are covered in [Four Pillars of AI-Ready Data: Knowledge Graphs and GraphRAG, from Graph DB to AWS (Part 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean).*

## TL;DR

- When AI agents stumble on enterprise data, the bottleneck is rarely model intelligence—it is missing business meaning. A database schema lists tables and columns, not what code values mean or which join grain matches finance's numbers.
- AI-Ready Data consists of four components that solve distinct problems: catalogs and glossaries narrow discovery and schema linking; semantic layers compile governed metrics and joins into SQL; ontologies (OWL and SHACL) formalize concepts, logical axioms and data integrity; and knowledge graphs hold concrete entity-relationship networks.
- Because the ontology standard OWL follows an open-world assumption ("unrecorded means unknown"), it never flags missing or duplicate links as errors. Closed-world data integrity belongs to SHACL.
- Two questions clarify almost every architecture choice: whether a human or executable check has verified the knowledge (verification), and where the LLM's last output-changing decision ends—along with how narrow its choice space is there (the stochastic boundary).
- A live question starts in the catalog for schema linking, then branches by type: aggregations go to semantic-layer compilation, relationships and rule checks go to mapped KGs / OBDA / SHACL, and text-only clues or corpus summaries go to GraphRAG after structured filtering narrows the scope.

*Reading guide: For the conceptual big picture, read sections 1–4 and 7–8 first, then revisit sections 5–6 whenever you want the formal OWL/SHACL and OBDA rewriting mechanics.*

## 1. Why schema-only agents stumble on enterprise data

Give an LLM your company's database schema and ask, "What was our total paid claim amount by region last quarter?" It will usually generate syntactically valid SQL that executes without error—and returns a number that disagrees with finance's ledger.

The model did not forget SQL. The business meaning that people inside the company share simply never lived inside the schema. Catalogs and glossaries, semantic layers, ontologies, and knowledge graphs show up together in AI-Ready Data architectures because each supplies a different layer of that missing meaning.

### Our running example: a fictional auto insurer and four questions

Across all three posts in this series we use one fictional auto insurer. All tables, rows, policy terms, adjuster notes, and query outputs are synthetic data created for illustration. The structured database holds eight tables:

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

Beside those tables sit three kinds of unstructured documents: standard policy terms (Articles 1–5), adjuster notes, and accident reports. Article 4 lists four exclusions not covered by the policy: intentional acts, unlicensed driving, racing or test driving, and losses outside the policy period. Mirroring real enterprise gaps, 184 out of 1,200 claims (~15%) leave `shop_id` empty in the table and mention the repair shop only inside an adjuster note such as *"The insured stated that the tow driver directed the vehicle to Daesung Motors Branch 7 (S07)."*

Four recurring example IDs anchor every snippet and diagram below:

| Example ID | What it holds | Where it appears |
|---|---|---|
| Policy `P00003` | Annual premium 1,200,000 KRW; 2 claims and 2 payouts totaling 10,023,366 KRW | Semantic-layer fan-trap walkthrough |
| Claim `CL00044` | Policy `P00757`, loss `2026-01-11`, report `2026-01-14`, shop `S07`, adjuster `AJ03` | OWL entailment, R2RML, Q2 search |
| Test claims `CL09001`–`CL09005` | Missing policy (`CL09001`), duplicate policies (`CL09002`), out-of-period loss (`CL09003`), unlicensed note (`CL09004`), type conflict (`CL09005`) | OWL open-world vs. SHACL closed-world |
| 116 fraud-suspect claims | 2026 `fraud_suspect = true` claims and adjuster notes | Q4 7-step hybrid pipeline |

Hand only those eight DDL statements to an agent and ask for "total paid claim amount by region last quarter." Before writing SQL, the agent must guess across four undocumented forks:

1. **Which amount column?** Actual payout (`payment.paid_amount`) or claimed amount (`claim.claimed_amount`)?
2. **Which region column?** Accident region (`claim.loss_region`), customer residence (`customer.region`), repair shop region (`repair_shop.region`), or agency region (`agent.branch_region`)?
3. **Which date defines a quarter?** Payout date (`payment.paid_date`) or loss date (`claim.loss_date`)?
4. **Which status values qualify?** Which values of `claim.status` (`paid`, `in_review`, `denied`) belong in finance's report?

Enterprise questions span four categories, each with a different standard of correctness:

| Type | Insurance example question | What a right answer requires |
|---|---|---|
| **Aggregation** | Q1. Total paid claim amount by region last quarter? | Exact numbers counting every qualifying row under the agreed definition |
| **Relationship** | Q2. Other claims sharing both the same repair shop and adjuster as `CL00044`, within ±365 days of its `report_date`? | A complete, non-missing list of qualifying claims |
| **Rule judgment** | Q3. Is this accident covered under the standard policy terms? | A judgment backed by specific policy clauses and factual evidence |
| **Global summary** | Q4. What recurring fraud schemes appear in suspected fraud claims this year? | A synthesis of patterns scattered across many notes |

### Empirical bottlenecks: hidden code values and implicit join keys

Two landmark studies illustrate why schema-only Text-to-SQL breaks down on real enterprise schemas.

First, researchers at data.world tested this exact P&C insurance domain using 13 tables from the Object Management Group (OMG) standard model and 43 questions ([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). Zero-shot GPT-4 given only DDL scored 16.7% on SQL—and 0% on questions requiring five or more tables. Given an OWL ontology and R2RML mappings executed through a virtualization engine, GPT-4 writing SPARQL reached 54.2%.

The lift came from 17 R2RML mapping rules hidden behind the engine. For instance, an `Agent` was not a table of its own, but rows in `agreement_party_role` filtered by `party_role_code = 'AG'`:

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

The SPARQL model picked `Agent` and the engine injected the join and `'AG'` filter, whereas the DDL-only model never saw `'AG'`. Because the study did not pass the same mapping rules to SQL, the takeaway is not that SPARQL beats SQL—it is how much encoding hidden business meaning upfront improves accuracy.

Second, real enterprise warehouses are far larger than 13 tables. [BEAVER v3 (2026)](https://arxiv.org/abs/2409.02038) gathered 9,128 question–SQL pairs across three private enterprise warehouses averaging 101.5 tables per database. Even the top agent combination (ReFoRCE + Claude 4.5 Sonnet, receiving top-k embedding-retrieved tables), which scored 62.9% on public Spider 2.0, dropped to 11.4% (GPT-5.2 agent: 10.8%). In ReFoRCE's subtask breakdown (Setting 0), table and column selection reached F1 70.1% and 61.6%. By contrast, **implicit join-key discovery (F1 35.5%)** and **domain knowledge (F1 20.4%)** lagged far behind.

Accordingly, **AI-Ready Data** is not simply clean rows. Echoing Gartner's focus on explicit business semantics ([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)), we define AI-Ready Data as **data whose business meaning for a defined set of questions is encoded in machine-readable form alongside the data and verified**.

## 2. The four components of AI-Ready Data at a glance

Answering Q1–Q4 reliably requires dividing business meaning across four components rather than stuffing everything into one layer:

| Component | Everyday analogy | What it actually does | Role in the insurance example |
|---|---|---|---|
| **Catalog & Glossary** | Library index + synonym dictionary | Manages technical metadata, lineage, data contracts, owners and business synonyms (SKOS) to narrow discovery | Ties "paid claims", "claim payouts" and `payment.paid_amount` to narrow candidate tables |
| **Semantic Layer** | Governed metric calculator | Declares metrics, dimensions, grain and join paths over warehouse tables and compiles requests into SQL | Locks `total_paid_amount` and `claim__loss_region` joins and sums in code (Q1) |
| **Ontology (OWL + SHACL)** | Business dictionary + logic & integrity rulebook | Formally defines concepts, relationships, logical axioms (OWL) and closed-world constraints (SHACL) | Defines "every claim belongs to a policy" and checks policy-period dates (Q3) |
| **Knowledge Graph** | Network of facts tied with string | Stores concrete entities (nodes) and links (edges) as a queryable graph (mapped or text-extracted) | Connects `Claim CL00044` -> (`repairedAt`) -> `Shop S07` (Q2, Q4) |

Two distinctions prevent confusion before we dive into each layer.

First, **knowledge graphs split into two very different branches depending on how they are built.** Table-mapped graphs are verified structured data, whereas LLM-extracted text graphs are unverified candidate facts. **GraphRAG**, often mentioned alongside these four components, is not a separate fifth data layer—it is a retrieval technique operating over the text-extracted branch. Because the two branches differ completely in reliability, we keep them separated throughout.

Second, **ontologies and semantic layers rest on opposite logical assumptions.** OWL assumes an **Open World** ("unrecorded means unknown," [W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)), whereas SQL, semantic layers, and SHACL assume a **Closed World** ("absent means does not exist"). Emerging standards such as [Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) (incubating) place both worlds side by side in one open YAML spec.

As you read Sections 3–6, keep two lenses in mind: **verification** (has a human or executable test confirmed this knowledge, or is it an unverified LLM draft?) and the **stochastic boundary** (where is the last point an LLM judgment can alter the answer, and how narrow is its choice space there?). Section 7 pulls those two lenses together into a single decision map.

## 3. Catalogs and glossaries: the starting line for agent discovery

Before an agent writes a query or selects a metric, it must solve a harder first-mile problem: out of hundreds of warehouse tables, which tables and columns actually apply?

### Four layers of business context on top of technical metadata

Traditional catalogs auto-harvest **technical metadata** (table names, column types, partitions, storage locations). Knowing that both `payment.paid_amount` and `claim.claimed_amount` are `DECIMAL` does not tell an agent which one finance reports. Agents need four layers of **business context**:

- **Descriptions and synonyms:** Business definitions, department aliases ("paid claims" = "claim payout" = `paid_amount`), and code meanings (`party_role_code = 'AG'`).
- **Lineage:** How a table was produced ([OpenLineage](https://openlineage.io/docs/spec/object-model/)), separating raw staging (`claim_raw`) from curated marts (`claim_mart`).
- **Data contracts and quality:** Machine-readable nullability, uniqueness, and freshness SLAs ([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)).
- **Ownership and access scope:** The data steward approving changes and who is authorized to query the asset.

### Three formalization levels: taxonomy, SKOS, ontology

1. **Taxonomy:** A simple hierarchy ("Coverage > Liability > Property Damage") with no logical inference.
2. **SKOS (Simple Knowledge Organization System, W3C 2009):** A standard RDF (Resource Description Framework—a subject–predicate–object triple model) vocabulary for glossaries using `skos:prefLabel`, `skos:altLabel`, and `skos:scopeNote`. It ties natural-language synonyms to governed columns cleanly, though the SKOS spec notes it is not a formal knowledge representation language and triggers no automatic reasoning ([W3C, 2009](https://www.w3.org/TR/skos-reference/)).

   ```turtle
   @prefix skos: <http://www.w3.org/2004/02/skos/core#> .
   @prefix glos: <https://example.com/insurance/glossary/> .

   glos:PaidClaimAmount a skos:Concept ;
       skos:prefLabel "Paid Claim Amount"@en , "지급 보험금"@ko ;
       skos:altLabel  "Claim Payout"@en , "Actual Paid Amount"@en ;
       skos:scopeNote "Aggregated via SUM(payment.paid_amount); distinct from claim.claimed_amount."@en .
   ```

3. **Ontology:** Formal classes, properties, and logical axioms that drive machine entailment.

### Why schema linking matters—and where catalogs stop

Mapping natural-language words to tables, columns, and code values (**schema linking**) is the first bottleneck. For example, when the question *"total paid claim amount by region last quarter"* arrives, the catalog links the SKOS synonym (`Paid Claim Amount` -> `payment.paid_amount`) and lineage (excluding the upstream staging table `claim_raw`, selecting curated `claim` and `payment`) to narrow the eight core tables down to two tables and three business columns (`payment.paid_amount`, `payment.paid_date`, `claim.loss_region`, plus join key `claim_id`). Schema linking accounted for 35.2% of failures in [BEAVER v3 (2026)](https://arxiv.org/abs/2409.02038), naturalizing cryptic column names lifted SQL accuracy across real databases ([SNAILS, SIGMOD 2025](https://doi.org/10.1145/3709727)), and actively querying lineage, quality metrics, and glossaries lifted KramaBench table discovery to 88.6% F1—10.7 points above Agentic SQL ([An Agentic Approach to Metadata Reasoning, 2026](https://arxiv.org/abs/2604.20144)).

Yet catalogs leave three gaps open: they cannot prevent join fan-out (fan traps), their prose hints still leave SQL generation stochastic, and they know nothing about relationships inside unstructured adjuster notes. Semantic layers, ontologies, and knowledge graphs fill those three gaps.

## 4. Semantic layers: locking joins and grain in code

A **semantic layer** declares metrics, dimensions, entities, and join paths once over warehouse tables, compiling governed requests into dialect-specific SQL while limiting the LLM to picking managed names. As of December 2026, tools fall into three camps:

| Camp | Where joins & metrics are declared | What the LLM picks | Key constraint |
|---|---|---|---|
| **Metric-centric:** [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | Entities and metrics on semantic models (engine resolves joins per query) | Metric, dimension & filter names | Joins capped at 2 hops (3 tables) |
| **Model-centric:** [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | Pre-declared joins inside model/cube files exposed as explores or views | Fields inside an explore/view | Cannot combine fields outside predefined views |
| **Warehouse-native:** [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | Schema objects holding logical tables, relationships, dimensions & metrics | Metrics & dimensions in `SELECT` | Tied to that warehouse |

Agents query this catalog over APIs or MCP tools. For example, the [dbt MCP server](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) exposes `list_metrics` and `get_dimensions` for discovery, `query_metrics` for execution, and `get_metrics_compiled_sql` for auditing or re-running the compiled SQL.

### Solving Q1: how MetricFlow compiles YAML into SQL

Defining Q1 in dbt MetricFlow (v1.12 syntax, unexecuted) locks `total_paid_amount` and the `claim__loss_region` dimension ([dbt Dimensions](https://docs.getdbt.com/docs/build/dimensions)) in one YAML file:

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

When Q1 arrives, the agent picks `total_paid_amount`, `claim__loss_region`, and quarterly `metric_time`. Because `payment` holds completed payouts only and `claim__loss_region` is the only exposed region dimension, status and region ambiguity disappear.

MetricFlow still expects explicit ISO dates or {% raw %}`{{ TimeDimension('metric_time', 'quarter') }} >= '2026-07-01'`{% endraw %} filters, leaving "last quarter" resolution (Q3 2026 as of December 14, 2026) to the LLM ([MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)); engines like [Cube](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) resolve `last quarter` natively. MetricFlow compiles the selection into:

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

Grouping by customer residence (`customer.region`) requires three hops (`payment -> claim -> policy -> customer`), hitting MetricFlow's 2-hop limit, so `customer.region` would be pre-joined onto `claim` ([dbt join logic](https://docs.getdbt.com/docs/build/join-logic)). Out-of-scope requests are refused rather than guessed.

### Grain, fan traps, chasm traps, and additivity

The deepest reason a semantic layer beats SQL templates is **grain**—what a single row represents. `policy` has one row per policy, while `payment` has one row per payout.

Policy `P00003` has an annual premium of 1,200,000 KRW and two claim payouts (`CL00710`, `CL00846`) totaling 10,023,366 KRW. A naive join across `policy`, `claim`, and `payment` duplicates the policy row twice and reports 2,400,000 KRW—the **fan trap**. A grain-safe query uses Common Table Expressions (**CTEs**), aggregating payouts at the policy grain inside a **satellite CTE** before joining to the one-row-per-policy **spine**:

```sql
-- Naive join: two payouts duplicate P00003 and double annual_premium to 2,400,000
SELECT p.policy_id,
       SUM(p.annual_premium) AS premium,
       SUM(y.paid_amount)    AS paid
FROM policy p
JOIN claim   c ON c.policy_id = p.policy_id
JOIN payment y ON y.claim_id  = c.claim_id
WHERE p.policy_id = 'P00003'
GROUP BY p.policy_id;

-- Grain-safe (spine + satellite CTE): premium 1,200,000; paid 10,023,366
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

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Fan trap and grain-safe fix. A naive join duplicates policy P00003 across two payouts (doubling premium to 2,400,000); aggregating payouts in a satellite CTE before joining the spine keeps exact numbers">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="Comparison diagram showing a naive join duplicating policy P00003 into two rows (premium 2,400,000) vs a grain-safe spine plus satellite CTE keeping one row (premium 1,200,000, paid 10,023,366)." />
</a>

Its twin is the **chasm trap** ([SAP BusinessObjects](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). Suppose one policy has 2 claims (1M KRW each) and 3 coverages (10M KRW limit each). Joining both one-to-many tables through `policy` creates a Cartesian product:

| Join strategy | Resulting rows | Computed claim total | Computed coverage limit total |
|---|---|---|---|
| **Naive join** (`claim ⋈ policy ⋈ coverage`) | `2 × 3 = 6 rows` | 6M KRW (3x actual 2M) | 60M KRW (2x actual 30M) |
| **Separate satellite CTEs** (joined to `policy` spine) | `1 row` | 2M KRW (exact) | 30M KRW (exact) |

Compiling each metric in its own satellite CTE eliminates both traps structurally. Models must also declare **additivity**—additive `paid_amount`, semi-additive month-end reserves, and non-additive loss ratios ([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)). For example, if the Seoul branch has a 40% loss ratio (400M / 1,000M KRW) and the Jeju branch has 100% (100M / 100M KRW), averaging the two ratios gives 70%, whereas the true combined loss ratio is `(400M + 100M) / (1,000M + 100M) = 45.5%`. Declaring the ratio in the semantic model guarantees the compiler always sums numerator and denominator before dividing (`SUM(paid) / SUM(premium)`).

### Only verified models help, and name selection still needs tests

Two empirical findings anchor production expectations:

First, **only human-verified models lift accuracy.** In [OntologyBench (2026)](https://arxiv.org/abs/2612.10226) (311 questions, five coding agents), humans reviewed 2,105 high-risk items and modified or rejected 722 (34.3%; 337 logged errors, or 2.6% of all draft items). The verified Apache Ossie YAML models lifted accuracy by 8.2–13.2 points, whereas unverified agent-built models showed no statistically significant gain. Worse, models whose join precision fell below 0.80 caused negative transfer because agents trusted the wrong joins.

Second, **name selection and refusal must be tested separately from SQL.** In Cox Automotive's 40 adversarial [GROUND (2026)](https://arxiv.org/abs/2608.26157) queries, even Claude Opus 4.8 refused or clarified undefined metrics only 0.86 of the time and hallucinated an undefined YoY metric on all three runs.

Gate every semantic model in CI with four checks (dbt example): (1) `dbt sl validate` config checks ([Validations](https://docs.getdbt.com/docs/build/validation)), (2) `unique`/`not_null`/`relationships` tests ([Data tests](https://docs.getdbt.com/docs/build/data-tests)), (3) finance ledger reconciliation, and (4) explicit [dbt Groups](https://docs.getdbt.com/docs/build/groups) ownership.

## 5. Open-world reasoning and closed-world validation: ontologies and SHACL

While a semantic layer governs table aggregations, an **ontology** supplies a shared formal conceptual vocabulary spanning both tables and documents ([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)).

### A 30-second primer on RDF and T-Box, R-Box, A-Box

In Turtle syntax, every fact is an RDF triple (`subject predicate object .`), `@prefix ins: <...>` shortens global IRIs, `a` means `rdf:type`, `;` reuses the subject, and `[ ... ]` creates an anonymous blank node. Description Logic organizes ontology axioms into three boxes ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)):

- **T-Box (Terminological Box):** The schema layer defining classes, properties, and constraints.
- **R-Box (Role Box):** Rules linking properties, such as `claimOf` + `heldBy` -> `claimant`.
- **A-Box (Assertional Box):** Concrete facts about individual entities (`CL00044`, `P00757`, `C0034`).

```turtle
@prefix ins:    <https://example.com/insurance#> .
@prefix owl:    <http://www.w3.org/2002/07/owl#> .
@prefix rdfs:   <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:    <http://www.w3.org/2001/XMLSchema#> .
@prefix claim:  <https://example.com/insurance/claim/> .
@prefix policy: <https://example.com/insurance/policy/> .
@prefix cust:   <https://example.com/insurance/customer/> .

# T-Box: core classes, properties & cardinality (1 policy per claim)
ins:Customer   a owl:Class .
ins:Policy     a owl:Class ; owl:disjointWith ins:Customer .
ins:AutoPolicy a owl:Class ; rdfs:subClassOf ins:Policy .
ins:Claim      a owl:Class .
ins:claimOf    a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:heldBy     a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Customer .

ins:Claim rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty ins:claimOf ;
    owl:qualifiedCardinality "1"^^xsd:nonNegativeInteger ; owl:onClass ins:Policy
] .

# R-Box: property chain (claim -> policy -> customer = claimant)
ins:claimant a owl:ObjectProperty ; owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

# A-Box: valid (CL00044), missing policy (CL09001), duplicate policies (CL09002)
cust:C0034    a ins:Customer .
policy:P00757 a ins:AutoPolicy ; ins:heldBy cust:C0034 .
claim:CL00044 a ins:Claim ; ins:claimOf policy:P00757 .
claim:CL09001 a ins:Claim .
claim:CL09002 a ins:Claim ; ins:claimOf policy:P00757 , policy:P00557 .
```

### Why OWL accepts missing and duplicate links

Run an OWL reasoner on the snippet above and neither `CL09001` (missing policy) nor `CL09002` (two policies) raises an error. OWL uses an **Open-World Assumption (OWA)** and drops the **Unique Name Assumption (UNA)**, so two different names (`P00757`, `P00557`) can refer to the same policy unless explicitly declared `owl:differentFrom` ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)):

| Data issue | RDB / SHACL (Closed World + UNA) | OWL reasoner (Open World, no UNA) |
|---|---|---|
| **Missing** (`CL09001`, no policy) | `NOT NULL` / `sh:minCount` error | No error ("a policy exists somewhere unrecorded") |
| **Duplicate** (`CL09002`, two policies) | FK / `sh:maxCount` error | No error (infers `P00757 owl:sameAs P00557`) |
| **Contradiction** (`CL09005`, customer as policy) | Type / `sh:class` error | **Inconsistency error** (`Policy` disjoint with `Customer`) |

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: T-Box, R-Box and A-Box for the insurance example. Dashed red edges are facts not written in the data but logically entailed by the ontology">
  <img src="/assets/images/insurance-tbox-abox.png" alt="Three-layer diagram of T-Box, R-Box and A-Box for the insurance example. Dashed red arrows show entailed facts CL00044 claimant C0034 and P00757 owl:sameAs P00557." />
</a>

Facts true in every model of the axioms are **entailed** (e.g., $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$ entails `CL00044 claimant C0034`), while an inconsistent ontology entails everything—making consistency checking the first CI gate. W3C defines three **OWL 2 Profiles** ([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)): **EL** (large hierarchies), **RL** (rule-based materialization in stores like [GraphDB](https://graphdb.ontotext.com/documentation/11.2/reasoning.html) and [RDFox](https://docs.oxfordsemantic.tech/reasoning.html)), and **QL** (live SQL rewriting in [Ontop](https://ontop-vkg.org/guide/)). OWL 2 QL deliberately omits property chains, transitivity, and `owl:sameAs` so queries remain rewritable into non-recursive standard SQL.

### Closed-world SHACL and solving Q3

Catching missing or duplicate links belongs to **SHACL (Shapes Constraint Language, W3C 2017)** ([W3C SHACL](https://www.w3.org/TR/shacl/)):

```turtle
@prefix ins: <https://example.com/insurance#> .
@prefix sh:  <http://www.w3.org/ns/shacl#> .

ins:ClaimShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:claimOf ;
        sh:minCount 1 ; sh:maxCount 1 ; sh:class ins:Policy ;
        sh:message "Each claim must reference exactly one policy."@en
    ] .
```

Running `owlrl` beside `pyshacl` splits responsibilities cleanly: OWL entails `claimant` and catches `CL09005`'s disjoint contradiction, while SHACL flags `CL09001` (`sh:minCount`) and `CL09002` (`sh:maxCount`). Applying this split to Q3 separates Article 4's four exclusions cleanly (all 42 synthetic exclusion clues live in adjuster notes):

| Article 4 exclusion | Required facts & location | Decision method |
|---|---|---|
| **Outside policy period** | Loss, start, and end dates (tables) | SHACL-SPARQL check over structured data (pending warning if missing) |
| **Unlicensed driving** | License status (adjuster notes & reports, e.g., `CL09004`) | SHACL check requiring W3C provenance vocabulary ([PROV-O](https://www.w3.org/TR/prov-o/) `prov:wasDerivedFrom`) |
| **Racing / Intentional act** | Driving purpose & intent (notes) | Evidence passages surfaced by LLM -> adjuster decides |

Below, `ins:LossInPeriodShape` (SHACL-SPARQL) flags loss dates outside the policy period, and `ins:LicenseFindingShape` (property shape) flags extracted license findings missing `prov:wasDerivedFrom`. When no `ins:licenseFinding` triple exists at all, `sh:targetObjectsOf` matches zero target nodes and passes silently—so returning "pending for lack of evidence" must be handled in application logic.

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
        sh:message "Facts without a source document cannot be used."@en
    ] .
```

*(Engine note: `<` on `xsd:date` extends SPARQL 1.1's `xsd:dateTime` operator table and runs in `pyshacl`.)* Watch out for missing dates: the `SELECT` pattern in `LossInPeriodShape` matches only when `lossDate`, `startDate`, and `endDate` are all present, so a missing date silently passes with zero violations unless paired with an explicit `sh:minCount 1` required-date shape. Because SHACL reports violations without writing new facts and clause interpretation remains human work, a sound Q3 answer returns decided checks, pending checks, and verbatim clause and note quotes together.

### Scoping with Competency Questions (CQs) and five release gates

Modeling the entire world upfront collapses under maintenance ([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). Modern methodologies ([Grüninger & Fox, 1995](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf); [eXtreme Design, 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)) scope ontologies like test-driven development (TDD) using **Competency Questions (CQs)** compiled into executable SPARQL unit tests.

You first fix the exact questions to answer—such as *"Which claims have a loss date outside their policy period?"* (CQ2) or *"Which back-to-back claims for the same policyholder share both a repair shop and an adjuster?"* (CQ3)—and lock each one as an executable SPARQL test over a small fixture:

```sparql
# CQ2 unit test: claims with loss date outside policy period (expected: CL09003)
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

LLMs speed up vocabulary drafting but struggle with hierarchies and domains/ranges: in [CQ4OE (2026)](https://arxiv.org/abs/2609.26029) class F1 averaged ~60% while hierarchy-closure F1 fell to 16.7% and full CQ axiom coverage was 2.1%, and [Lippolis et al. (ESWC 2025)](https://arxiv.org/abs/2503.05388) found treating **`rdfs:domain`/`rdfs:range` as validation constraints rather than open-world inference axioms**—specifically multiple-domain intersection ([OOPS!](https://oops.linkeddata.es/catalogue.jsp) P19)—as the #1 critical pitfall:

```turtle
# Pitfall (OOPS! P19): multiple rdfs:domain axioms infer intersection (Policy ∩ Claim), not union
ins:hasNote rdfs:domain ins:Policy , ins:Claim .
# Use owl:unionOf for union semantics, or separate SHACL sh:or for validation
```

Gate every release through a five-stage release pipeline: (1) curated CQs, (2) LLM draft, (3) numbered automated machine gates 1–5 (RDF syntax, reasoner consistency, OOPS!, CQ SPARQL tests, sample SHACL), (4) human review, and (5) versioned release tags (`2026Q3`).

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Ontology release gates. An LLM draft must clear five automated gates plus human review before receiving a release tag; any failure loops back to the draft">
  <img src="/assets/images/ontology-release-gates.png" alt="Flowchart of ontology release gates: curated CQs and an LLM draft pass five automated checks (RDF syntax, reasoner consistency, OOPS! pitfalls, SPARQL CQ tests, SHACL sample checks) and human review before earning a 2026Q3 release tag." />
</a>

## 6. Knowledge graphs: the fork between mapped tables and extracted text

If an ontology is the blueprint, a **knowledge graph** is the populated network of real entities and edges. Always separate facts by how they entered the graph:

- **Table-mapped knowledge graph (`graph/mapped`):** Translates database rows deterministically via human-reviewed R2RML rules. Rebuilds are identical and verified, but links written only in adjuster notes are invisible.
- **Text-extracted knowledge graph (`graph/extracted`):** Uses an LLM to pull entities and edges from documents. Captures hidden text links, yet leaves build-time uncertainty inside the graph.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Two routes building mapped and extracted graphs from the same insurance data. Keep extracted links isolated with provenance and backfill confirmed links into the source table">
  <img src="/assets/images/kg-two-routes.png" alt="Side-by-side diagram of mapped vs extracted graph construction. On the left, tables pass through R2RML into graph/mapped, leaving NULL shop_id rows unlinked. On the right, adjuster notes pass through rule-based or LLM entity linking into graph/extracted with PROV-O provenance; human-reviewed links backfill claim.shop_id." />
</a>

Graph storage models (LPG vs. RDF), query languages (Cypher/SPARQL/Gremlin), the three extraction defects, and GraphRAG algorithms are covered in depth in [Four Pillars of AI-Ready Data: Knowledge Graphs and GraphRAG, from Graph DB to AWS (Part 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean). Here we focus on how the two routes solve Q2 together.

### R2RML mapping (Q2 Step 1) and the NULL gap

[R2RML (W3C, 2012)](https://www.w3.org/TR/r2rml/) maps `claim` rows into `graph/mapped`:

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

Querying Q2 over `graph/mapped` returns all 47 qualifying table claims (`CL00061`, `CL00086`, etc.; verified with `morph-kgc` + `pyoxigraph`), while missing the 9 qualifying claims (`CL00023`, etc.) among the 184 (~15%) rows where `shop_id` is `NULL`:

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

### Materialized vs. virtual knowledge graphs (OBDA): SQL rewriting, NaVQA and OBQC

The same R2RML mapping can be executed in two ways: loading mapped triples into a graph store (**Materialized KG**), or leaving data in relational tables and translating SPARQL to SQL on the fly (**Virtual KG / OBDA**, [Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)):

| Criterion | Materialized KG | Virtual KG (OBDA) |
|---|---|---|
| **Data storage** | Separate graph store loaded via R2RML | No copy; queries live relational tables / data lake |
| **Freshness** | Lags by ETL sync cadence | Live with source tables |
| **Reasoning & scope** | OWL 2 RL materialization; strong for multi-hop + text KG joins | OWL 2 QL (non-recursive SQL rewriting); ideal for large structured tables |
| **Representative engines** | Amazon Neptune, GraphDB, RDFox | Ontop (embedded in AWS COA serving layer) |

An OBDA engine expands a query backward over OWL 2 QL axioms (**PerfectRef**), unfolds each branch through R2RML into SQL, and minimizes redundant `UNION` branches. For `Policy(x)` under our insurance axioms (I1 auto policy ⊆ policy, I2 `claimOf` range is policy, I3 `heldBy` domain is policy, I4 every policy has a holder), four branches simplify into two scans—surfacing orphan `policy_id` values present only in `claim`:

```sql
-- Step 1: Four UNION branches unfolded from PerfectRef via R2RML (using 'AUTO' as in the figure)
SELECT policy_id FROM policy                                      -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product = 'AUTO'         -- AutoPolicy(x) -> redundant
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL     -- claimOf(*, x) -> retained
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL; -- heldBy(x, *)  -> redundant

-- Step 2: Minimized live SQL
SELECT policy_id FROM policy
UNION
SELECT policy_id FROM claim WHERE policy_id IS NOT NULL;
```

Ontop pre-compiles ontology axioms into its mapping layer (T-mappings) to keep real SQL compact ([Rodríguez-Muro et al., 2013](https://doi.org/10.1007/978-3-642-41335-3_35)).

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Rewriting tree for Policy(x). Axioms I1, I2 and I3 expand three branches while I4 loops back and terminates; minimization retains only the policy and claim scans">
  <img src="/assets/images/perfectref-tree.png" alt="Rewriting tree expanding Policy(x) via I1, I2 and I3, terminating at I4, mapped to four UNION SQL SELECTs of which minimization retains policy and claim." />
</a>

Because unmapped concepts in OBDA silently return zero rows, recent work adds guardrails at two points: **[NaVQA (IJCAI 2026)](https://www.ijcai.org/proceedings/2026/455)** restricts generation *up front* to the active (actually mapped) ontology—cutting multi-hop silent failures by roughly 10x—while **[OBQC (2024)](https://arxiv.org/abs/2405.11706)** runs eight deterministic type-checking rules *after* generation with up to three retries and "I don't know" abstention, lifting accuracy from 42.9% to 72.6% (plus 8% "I don't know").

### Linking notes safely with provenance (Q2 Step 2)

Because LLM-extracted graphs suffer from schema explosion, fragmentation, and ~1/3 missing entities, keep text links safe with three rules:

1. **Link to master IRIs:** Bind mentions directly to existing master records (`shop:S07`) using rules when codes appear and LLM matching against `repair_shop.shop_name` otherwise.
2. **Isolate with provenance and bi-temporal history:** Store extracted links in `graph/extracted` with `PROV-O` note provenance, and close superseded facts rather than deleting them.
3. **Human review on disagreements:** Route only extractor–LLM disagreements (<13% of triples) to human reviewers ([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)) and backfill confirmed links into `claim.shop_id`.

Connecting document mentions back to master ontology IRIs creates a "semantic layer for unstructured data" ([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). Querying both `graph/mapped` and `graph/extracted` with `GRAPH ?g` source tags surfaces 47 verified + 9 extracted = 56 claims. In production, LinkedIn's support ticket graph combined rule-parsed ticket fields with LLM-parsed bodies, lifting offline `MRR` from 0.522 to 0.927 (+77.6%, [Xu et al., 2024](https://arxiv.org/abs/2404.17723)). In the subsequent six-month randomized A/B test, median issue resolution time dropped from 7 hours to 5 hours (-28.6%).

## 7. Two design criteria and one question's end-to-end journey

### Two criteria that classify every architecture: verification and the stochastic boundary

With all four components in place, two questions let us organize every architecture choice:

1. **Verification:** Has a human or executable test verified this knowledge, or are we trusting raw LLM extraction?
2. **Stochastic boundary:** Where does the LLM's last output-changing judgment end (at build time and query time), and how narrow is its choice space there ([SPC, 2026](https://arxiv.org/abs/2608.16663))?

Plotting the four components by verification (vertical) and data form (horizontal) separates deterministic structured querying (**Path A**, with A-1 = OBDA) from text-extracted graph retrieval (**Path B**):

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Map of the four AI-Ready Data components by verification, data type (structured vs. unstructured), and build-time / query-time stochastic boundaries. Path A is structured querying (A-1 = OBDA); Path B is text-extracted graph retrieval">
  <img src="/assets/images/ai-ready-map.png" alt="2x2 map with Verified vs Unverified vertically and Structured vs Unstructured horizontally. Semantic layers and mapped knowledge graphs sit in Verified-Structured; text-extracted knowledge graphs sit in Unverified-Unstructured; ontologies span the Verified top row; catalogs and glossaries span the verification seam." />
</a>

### Stage 1 to Stage 2: from catalog discovery to three structured paths

A live question starts in the catalog (SKOS synonyms, lineage, data contracts) to discard raw staging tables (`claim_raw`), then branches by question type:

<a href="/assets/images/question-four-pillars-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: End-to-end flow of a business question across the four AI-Ready Data pillars. Discovery starts in the catalog, then execution branches by question type (Q1–Q4)">
  <img src="/assets/images/question-four-pillars-flow.png" alt="Flowchart showing a user question entering Pillar 1 (Catalog & Glossary) for discovery, then branching into Pillar 2 (Semantic Layer for Q1), Pillar 3 (Ontology + Mapped KG for Q2/Q3), or Pillar 4 (Extracted KG / GraphRAG for text evidence and Q4), contrasted with why skipping straight to DDL-only Text-to-SQL fails." />
</a>

Inside structured Path A, three approaches progressively narrow what the LLM chooses:

| Method | What the LLM writes | Pre-execution control / check | Query-time boundary & choice scope |
|---|---|---|---|
| **A-1. OBDA (Virtual KG)** | Full SPARQL query | None (unmapped concepts silently return empty) | After writing SPARQL (free-form query) |
| **A-2. Ontology query control & checking** | Full SPARQL or SQL query | Pre-gen active-ontology scoping (NaVQA, Sec. 6) or post-gen type check & repair (OBQC, Sec. 6) | After last passing query (free-form query) |
| **A-3. Semantic layer metric compilation** | Governed metric/dimension/filter names | Static validation of names, joins & grain (refuses out-of-scope) | Right after name selection, before SQL (closed list) |

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Three structured paths over the same insurance tables. A-1 lets the LLM write free-form SPARQL, A-2 adds NaVQA active-ontology scoping or OBQC checking and retries, and A-3 restricts the LLM to picking governed names while the compiler builds SQL">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="Side-by-side flowchart comparing A-1 OBDA, A-2 ontology-checked queries (NaVQA pre-gen scoping or OBQC validation/retries), and A-3 semantic layer compilation over the insurance tables, showing where the query-time stochastic boundary sits." />
</a>

Comparing OBDA rewriting and NaVQA/OBQC (Section 6) against semantic-layer compilation (Section 4) across five protection mechanisms shows how much more the engine guarantees as you move toward A-3:

| Protection mechanism | A-1 OBDA | A-2 Ontology query control & checking | A-3 Semantic layer |
|---|---|---|---|
| **Joins pulled from model** | Mapping converts properties to joins (LLM picks properties) | Same for SPARQL; LLM writes joins for SQL | Declared entities (MetricFlow) |
| **Compiled metrics (not generated)** | No | No | Single governed definition |
| **Full execution over source rows** | Yes | Yes | Yes |
| **Static pre-execution control / check** | No | NaVQA active ontology (pre-gen), OBQC type check (post-gen) | Config validation, static checker |
| **Refusal when out of scope** | No | OBQC "I don't know" | Out-of-scope refusal |

### Stage 3: bridging to GraphRAG and three hybrid patterns

When questions need text-only links or corpus-wide synthesis, execution bridges to Path B (GraphRAG). Three takeaways from controlled benchmarks keep architecture decisions grounded (full algorithms and tables live in [Four Pillars of AI-Ready Data: Knowledge Graphs and GraphRAG, from Graph DB to AWS (Part 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html), Korean):

1. **Matching retrieval token budgets shrinks the gap:** Reranked vector RAG leads simple fact lookup, while GraphRAG shines on multi-hop reasoning and global synthesis diversity ([Han et al., KDD 2026](https://arxiv.org/abs/2502.11371); [GraphRAG-Bench, ICLR 2026](https://arxiv.org/abs/2506.05690)).
2. **Never delegate counts or complete sets to Path B:** Missing extracted entities and low zero-shot LLM graph counting accuracy (<25% on PaLM 62B node/edge counts, [Talk like a Graph, 2023](https://arxiv.org/abs/2310.04560)) mean Path B belongs to ranked evidence and SQL-filtered summaries.
3. **Combine Path A and Path B via three patterns:** (1) **question-type routing** (e.g., AWS COA's router), (2) **splitting operations inside one query** so SQL handles filters/counts and the LLM reads text ([SUQL, 2023](https://arxiv.org/abs/2311.09818)), and (3) **extracting facts into a table before running SQL** ([SRAG, 2025](https://arxiv.org/abs/2503.01346)).

## 8. Practical blueprint and a 5-step rollout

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

### Final Q1–Q4 blueprint and 7-step Q4 pipeline

Only Q1 finishes inside one path; Q2, Q3, and Q4 all use Path A to bound scope and Path B to supply document evidence:

| Question | Type | Chosen path | Why |
|---|---|---|---|
| **Q1.** Paid claims by region last quarter | Aggregation | A-3 Semantic layer compilation | LLM picks metric/dimension names; engine locks join, grain & sum |
| **Q2.** Related claims (`CL00044`, ±365 d) | Relationship | A-1 `graph/mapped` + note entity linking (`graph/extracted`) | 47 verified table matches + 9 provenance-tagged note matches = 56 |
| **Q3.** Covered under Article 4? | Rule judgment | SHACL-SPARQL (dates) + cited SHACL (license) + Path B evidence -> human (intent/racing) | Separates deterministic checks from clause interpretation; surfaces pending reasons |
| **Q4.** Recurring fraud schemes this year | Global summary | SQL filter (A) -> scheme discovery (B) -> human approval -> LLM labeling -> human audit -> SQL count (A) | Narrows to 116 claims first; counts come strictly from SQL |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Seven-step hybrid pipeline for Q4 across engine, LLM and human stages. The query-time boundary sits after step 4 (labeling); counts come from SQL over audited labels (116 claims total)">
  <img src="/assets/images/q4-hybrid-flow.png" alt="Seven-step Q4 hybrid flowchart: (1) SQL filters 116 claims, (2) LLM discovers candidate fraud schemes, (3) human approves SKOS taxonomy, (4) LLM labels each note with quote, (5) human audits labels, (6) SQL counts 33/36/47, (7) code verifies LLM summary numbers and quotes." />
</a>

1. **Structured filter (engine):** Filter claims with `loss_date` in 2026 and `fraud_suspect = true` (116 rows).
2. **Scheme discovery (LLM):** Read those 116 notes directly or via map-reduce (reserve global GraphRAG for filtered sets in the tens of thousands).
3. **Taxonomy approval (human):** Lock approved schemes as SKOS concepts.
4. **Per-note labeling (LLM, query-time boundary):** Assign one approved label + verbatim quote.
5. **Label audit (human):** Audit all 116 (or a stratified sample at scale) and report label accuracy.
6. **Aggregation (SQL):** Count audited labels via SQL `GROUP BY`.
7. **Summary + code verification (LLM + code):** Verify every number, scheme name, and quote against steps 4 and 6.

| Approved fraud scheme | SQL count | Sample supporting quote from adjuster note |
|---|---|---|
| Staged rear-end collision | 33 | Rear-end impact right after sudden braking; 3 occupants in the other vehicle treated at the same clinic |
| Inflated parts claim | 36 | Replaced parts listed on estimate exceed damage visible in inspection photos |
| Fabricated rental duration | 47 | Rental period exceeds repair duration by 9 days; rental company shares address with repair shop |
| **Total** | 116 | *(Each synthetic claim has one scheme; in production, reconcile multi-label and uncategorized rows)* |

*(Note: the 33 staged rear-end collisions reflect third-party fraud indicators and are distinct from the insured-intent exclusion clues in Q3.)*

### A 5-step rollout and closing judgment

The strongest empirical payoff lies in Path A—verified catalogs, compiled metrics, reviewed R2RML mappings, and closed-world SHACL checks. Unverified LLM-built models, uncalibrated GraphRAG claims, and non-English extraction still require disciplined sampling and evaluation.

1. **Build a golden evaluation set** from real query logs across Q1–Q4.
2. **Clean up catalogs/glossaries and lock aggregations in a semantic layer**, reconciled against finance reports.
3. **Scope ontologies via CQs + SHACL** for relationship and rule questions, gated by CI and human review.
4. **Pair structured filters with graph retrieval** for text-only relations and global summaries, always benchmarking against token-matched vector RAG.
5. **Enforce access control in the execution engine:** Catalogs, OWL, SHACL, and semantic layers carry no row/column authorization semantics and can be bypassed by raw SQL tools or write credentials, so enforce permissions in the database/execution engine using the caller's identity.

Modeling the entire world upfront never finishes. Start from the questions your business must answer, and verify only the meaning those questions require across the four components. Next, [Four Pillars of AI-Ready Data: From AWS Glue and SageMaker Catalog to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-ai-ready-data-catalog-semantic-layer-context.html) (Korean) dissects AWS Glue Business Context, SageMaker Catalog, dbt MetricFlow on Redshift, Bedrock KB Structured Retrieval, Neptune, COA, and AWS Context, while [Four Pillars of AI-Ready Data: Knowledge Graphs and GraphRAG, from Graph DB to AWS (Part 3)](/insights/data-architecture/2026/12/20/knowledge-graph-and-graphrag-complete-guide.html) (Korean) covers Graph DB 101, GraphRAG algorithms, and AWS GraphRAG tooling in full.

## References

### 1. Why schema-only agents stumble on enterprise data

- [A Benchmark to Understand the Role of Knowledge Graphs on Large Language Model's Accuracy for Question Answering on Enterprise SQL Databases](https://arxiv.org/abs/2311.07509) — data.world, 2023
- [BEAVER: An Enterprise Benchmark for Text-to-SQL (v3)](https://arxiv.org/abs/2409.02038) — MIT, Harvard, TU Munich, Greenshoe, Intel, AWS AI, 2026
- [Gartner Says Lack of Semantics Causes Inaccurate AI Agents and Wasted Spending](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending) — Gartner, 2026

### 2. The four components of AI-Ready Data at a glance

- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. Catalogs and glossaries: the starting line for agent discovery

- [OpenLineage](https://openlineage.io/docs/spec/object-model/) — OpenLineage specification, Object model
- [ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/) — Open Data Contract Standard v3.1, Data quality
- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [SNAILS: Schema Naming Assessments for Improved LLM-Based SQL Inference](https://doi.org/10.1145/3709727) — UC San Diego, SIGMOD 2025
- [An Agentic Approach to Metadata Reasoning (v3)](https://arxiv.org/abs/2604.20144) — Google, 2026

### 4. Semantic layers: locking joins and grain in code

- [dbt join logic](https://docs.getdbt.com/docs/build/join-logic) — dbt Labs, checked 2026-12-14
- [LookML](https://cloud.google.com/looker/docs/what-is-lookml) — Looker documentation, What is LookML?
- [Cube](https://cube.dev/docs/product/data-modeling/overview) — Cube documentation, Data modeling
- [Snowflake Semantic Views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake documentation, Overview of semantic views
- [dbt MCP available tools](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt documentation, Available tools in the dbt MCP server
- [dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions) — dbt documentation, Dimensions
- [dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands) — dbt documentation, MetricFlow commands
- [Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format) — Cube documentation, REST API query format
- [SAP BusinessObjects: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html) — SAP BusinessObjects, Chasm traps
- [Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/) — Additive, semi-additive, non-additive facts
- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions](https://arxiv.org/abs/2608.26157) — Cox Automotive, 2026
- [dbt, Validations](https://docs.getdbt.com/docs/build/validation) — dbt documentation, Validations
- [dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests) — dbt documentation, Data tests
- [dbt, Groups](https://docs.getdbt.com/docs/build/groups) — dbt documentation, Groups

### 5. Open-world reasoning and closed-world validation: ontologies and SHACL

- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Studer et al., Data & Knowledge Engineering, 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Krötzsch et al., 2012
- [OWL 2 Web Ontology Language Profiles (Second Edition)](https://www.w3.org/TR/owl2-profiles/) — W3C, 2012
- [GraphDB Reasoning](https://graphdb.ontotext.com/documentation/11.2/reasoning.html) — Graphwise, 2026
- [RDFox Reasoning](https://docs.oxfordsemantic.tech/reasoning.html) — Oxford Semantic Technologies, 2026
- [Ontop Guide](https://ontop-vkg.org/guide/) — Free Univ. of Bozen-Bolzano, Ontopic, 2026
- [W3C SHACL](https://www.w3.org/TR/shacl/) — W3C, 2017
- [PROV-O: The PROV Ontology](https://www.w3.org/TR/prov-o/) — W3C, 2013
- [A Review of the Semantic Web Field](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/) — Hitzler, CACM 2021
- [Methodology for the Design and Evaluation of Ontologies](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) — Grüninger & Fox, 1995
- [Engineering Ontologies with Patterns: The eXtreme Design Methodology](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf) — Blomqvist et al., 2016
- [CQ4OE](https://arxiv.org/abs/2609.26029) — Universidad Politécnica de Madrid, 2026
- [Ontology Generation using Large Language Models](https://arxiv.org/abs/2503.05388) — Lippolis et al., ESWC 2025
- [OOPS! Pitfall Catalogue](https://oops.linkeddata.es/catalogue.jsp) — Universidad Politécnica de Madrid

### 6. Knowledge graphs: the fork between mapped tables and extracted text

- [R2RML: RDB to RDF Mapping Language](https://www.w3.org/TR/r2rml/) — W3C, 2012
- [Tractable Reasoning and Efficient Query Answering in Description Logics: The DL-Lite Family](https://doi.org/10.1007/s10817-007-9078-x) — Calvanese et al., JAR 2007
- [Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35) — Rodríguez-Muro, Kontchakov & Zakharyaschev, ISWC 2013
- [Mitigating Silent Failures in Question Answering over Virtual Knowledge Graph (NaVQA)](https://www.ijcai.org/proceedings/2026/455) — Xiao et al., IJCAI 2026
- [Increasing the LLM Accuracy for Question Answering: Ontologies to the Rescue!](https://arxiv.org/abs/2405.11706) — Allemang & Sequeda, 2024
- [Knowledge graph validation by integrating LLMs and human-in-the-loop](https://doi.org/10.1016/j.ipm.2025.104145) — Tsaneva et al., IP&M 2025
- [What is a Semantic Layer?](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/) — Enterprise Knowledge, checked 2026-12-14
- [Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering](https://arxiv.org/abs/2404.17723) — LinkedIn, SIGIR 2024

### 7. Two design criteria and one question's end-to-end journey

- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — SPC, 2026
- [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights (v4)](https://arxiv.org/abs/2502.11371) — Han et al., KDD 2026
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — ICLR 2026
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023
- [SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models](https://arxiv.org/abs/2311.09818) — Stanford, 2023
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
