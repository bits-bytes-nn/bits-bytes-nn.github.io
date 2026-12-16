---
layout: post
title: "Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: Theory and Methods for Giving Agents Business Meaning (Part 1)"
seo_title: "Ontology, Knowledge Graphs, GraphRAG & Semantic Layers (Part 1)"
description: >-
  Ontology, knowledge graphs, GraphRAG and semantic layers, compared on two criteria: whether the
  knowledge is verified, and where the stochastic boundary sits. An insurance example shows which
  questions each answers well and how each fails.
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

- Keep verified business meaning next to the data, leave computing numbers and lists to the engine, and have the LLM only choose concepts and read documents: then an agent's answers are easy to re-run and verify. Use graph retrieval for relationships found only in documents or for global summaries, and narrow what it searches with structured filters first.
- This post chooses components by two criteria. One is whether a person or an executable check has **verified** the knowledge. The other is where the **stochastic boundary**, the last point at which an LLM's judgment can change the result, sits when the knowledge is built and when a question is answered, and how much the LLM decides at that point.
- An LLM given only the schema often gets business questions wrong. On a property and casualty insurance benchmark, GPT-4's text-to-SQL scored 16.7%, rising to 54.2% over a knowledge graph with mappings (a comparison that also reflects the effect of having the mappings); on a benchmark built from real enterprise data warehouse queries, even the best-performing method reached only 11.4%.
- The ontology language OWL treats an unrecorded fact as unknown rather than false, and assumes two different names may denote the same individual, so data that breaks the rule "each claim has one policy" is not reported as an error. Integrity checks of this kind belong to SHACL, the W3C validation language. Ontologies and semantic layer models written by LLMs were drafts that became usable only after verification.
- The four GraphRAG methods differ in the index structure they precompute. One study found that the accuracy gap with vector RAG shrank sharply once retrieval tokens were matched, but it measured two datasets with one graph-construction model and one generation model. No study has measured counting (aggregation) questions directly, and indirect evidence suggests the methods are likely to be weak at them, so counts and sums should be left to the engine.

*If you are new to the topic, you can follow the overall argument by reading the problem framing and two criteria (verification and the stochastic boundary) in sections 1–2, "A semantic layer for unstructured data" in section 5, the structured-query overview table and "Five mechanisms that protect accuracy" in section 6, and "How to choose between the two paths and combine them" and the conclusion in sections 9–10 first. Come back to logic notation, virtual knowledge graph query rewriting, and the GraphRAG foundations and formulas when you want to see why each approach behaves as it does.*

## 1. Business questions an agent gets wrong with only the schema

An agent given only the table schema often gets business questions wrong. It fails because it does not know the business meaning the schema does not show: what a code value stands for, and which tables to join along which path.

### The insurance example and four types of question

The example used throughout this post is a fictional auto insurer. The tables, data, policy terms, notes and the query results run on them are all synthetic data made for this post, and they are not marked as such again. The structured data consists of eight tables.

| Table | Columns |
|---|---|
| `customer` | `customer_id`, `customer_name`, `birth_year`, `region`, `segment` |
| `agent` | `agent_id`, `agent_name`, `branch_region` |
| `repair_shop` | `shop_id`, `shop_name`, `region` |
| `adjuster` | `adjuster_id`, `adjuster_name`, `team` |
| `policy` | `policy_id`, `customer_id`, `agent_id`, `product`, `start_date`, `end_date`, `annual_premium` |
| `coverage` | `coverage_id`, `policy_id`, `coverage_type`, `limit_amount`, `deductible` |
| `claim` | `claim_id`, `policy_id`, `coverage_id`, `loss_date`, `report_date`, `loss_region`, `shop_id`, `adjuster_id`, `status`, `fraud_suspect`, `claimed_amount` |
| `payment` | `payment_id`, `claim_id`, `paid_date`, `paid_amount` |

The unstructured data is the general policy terms (Articles 1-5), adjuster notes and accident reports. Article 4 of the policy terms lists the losses it does not cover: intentional accidents, unlicensed driving, racing or test driving, and accidents outside the policy period. For some claims, the link to the repair shop is not in the tables and appears only in an adjuster note. The note reads: "The insured stated that the tow driver directed the vehicle to Daesung Motors #7 (S07)."

Suppose an agent given only this schema has to compute "total claims paid by region last quarter". Claims paid could be the sum of `payment.paid_amount` or of `claim.claimed_amount`. There are four candidates for region as well: the loss region (`claim.loss_region`), the customer's home region (`customer.region`), the repair shop's region (`repair_shop.region`) and the agent's branch region (`agent.branch_region`). It also has to decide whether to count the quarter by payment date or by loss date. Which choice is right depends on a definition the company has set, and that definition is not in the schema. The same goes for what each `status` value, '지급완료' (paid), '심사중' (under review) and '부지급' (denied), means and whether it belongs in the total.

This post sorts business questions into four types by the shape of their answer. Each type has a different condition for a correct answer, and that condition decides which components and which path to use.

| Type | Example question | Condition for a correct answer |
|---|---|---|
| Aggregation | Q1 Total claims paid by region last quarter | An exact number that counts every row, with none missing, per the definition |
| Relationship | Q2 Other claims that share both the repair shop and the adjuster with the reference claim (`CL00044`) and whose report date (`report_date`) is within 365 days of it (before or after) | The complete set of claims that meet the conditions |
| Rule judgment | Q3 Is this accident covered under the policy terms? | A judgment that cites the policy clause as its basis |
| Global summary | Q4 Recurring schemes in this year's fraud-suspect claims | A summary that gathers content scattered across many documents |

Q1 can be scored by whether one number is right. Q4 has to start by reading notes to find which schemes exist, so its answer set is not fixed in advance. Once a person approves the list of schemes found, the claims per scheme can be counted, but those counts are only as accurate as the label attached to each note. Q2 and Q3 fall in between. Q2 can return a complete set when the link is in the tables, but documents must be read when it is only in the notes. Q3 mixes conditions whose decision rules can be formalized with conditions that require interpreting the wording of the policy terms.

### 16.7% and 54.2%: joins and role codes hidden in the mappings

In 2023, researchers at the data catalog company data.world put numbers on this problem ([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). The domain is property and casualty insurance, the same as this post's example. The schema took 13 tables from the OMG (Object Management Group) property and casualty insurance standard data model, including claims, payments, reserves, coverages, policies and agreement party roles, and a few rows per table were entered by hand. The 43 questions were split into four cells by question complexity (simple lookups vs. aggregations and metric calculations) and schema complexity (4 tables or fewer vs. 5 or more).

Two conditions were compared. On the SQL side, GPT-4 received the DDL (the SQL statements that define tables and columns) and the question and wrote SQL zero-shot. On the SPARQL side (SPARQL is the W3C query language for graph data), the same model received an OWL (Web Ontology Language, the W3C standard language for writing concepts and relationships in logic) ontology file and the question and wrote SPARQL, and the query ran on data.world's virtualization engine, an engine that leaves the tables where they are and presents them as a knowledge graph by translating SPARQL into SQL. The metric was execution accuracy: the share of queries whose execution result matched the correct result, measured several times per question and averaged. The results were 16.7% for SQL and 54.2% for SPARQL. In the two cells that needed 5 or more tables, SQL answered no question correctly (0%), while SPARQL scored 35.7% and 38.5%.

The cause of the gap can be read from the experimental design. The virtualization engine ran on R2RML mappings. **R2RML** (W3C, 2012) is a language for writing the mapping rules that connect tables to a graph. The ontology the model saw had little more than labels for classes and properties and their domain (the class of a property's subject) and range (the class of its object) declarations. Most of the business meaning sat in the mappings, which the model did not see. This is the part of the mapping in the paper's appendix that defines the Agent class (in Turtle syntax, `a` declares a type, `;` continues the same subject, and `[...]` denotes a blank node).

```turtle
# Part of the R2RML mapping in the appendix of Sequeda et al. (2023).
# The dwo:queryBase line is omitted, and the template URL's host is shortened to "…".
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

An "agent" is a row in the agreement party role table whose role code is `'AG'`. That code is a data value, so it does not appear in the DDL. The relationship between a claim and its expense payments (`hasExpensePayment`) is also defined inside the mapping by joining `claim_amount` and `expense_payment`, and there were 17 such SQL query mappings in all. The model on the SPARQL side only had to pick the class name `Agent`; the engine added the joins and code filters as the mapping said. The model on the SQL side, given only the DDL, had to guess the same joins and codes. The SQL errors the paper classified were likewise nonexistent column names, nonexistent filter values and wrong joins. The authors themselves accept that one could object that the SPARQL query "contains all the required context", and sum up their conclusion as "context is crucial for accuracy". The paper has no comparison that removes the mappings or gives the same information on the DDL side (an ablation), however, so the explanation that the mappings widened the gap is my interpretation from reading the experimental design. The result should therefore be read as the effect of putting business meaning in ahead of time on one side only, not as one query language beating the other.

### 72.55% in the follow-up and 42.88% on the first attempt

In 2024 the same team published follow-up results on the same benchmark ([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). The SPARQL the model writes is checked deterministically against the ontology's domain and range rules, and if there is a violation the LLM is asked to fix it, up to three times. If it is not fixed within three attempts, the query is not run and the answer is "I don't know". Accuracy was 72.55%, "I don't know" 8% and the error rate 19.44%.

This number should not be read as a rise from the 2023 figure of 54.2%. In the 2024 run, the share answered correctly on the first attempt without checks was 42.88%, and the paper measured its improvement (29.67 percentage points) against this 42.88%. Both papers used GPT-4 zero-shot, yet first-attempt accuracy differed by more than 11 percentage points between runs.

### Text-to-SQL in the 10% range on enterprise warehouses

A benchmark of 13 tables with a few rows each is far from a real warehouse. BEAVER, built by MIT, Harvard, TU Munich, Intel, AWS AI and others, collected questions from private enterprise warehouses ([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). v3, released on 2026-05-13, built 9,128 question-SQL pairs from three warehouses: a university IT department, a lab computing cluster and dormitory operations. Of these, 254 pairs came from a month of real query logs and reports; the rest were synthesized from the structural templates of real queries and verified by experts. A database has 101.5 tables on average.

Here an agentic method using GPT-5.2 reached 10.8% execution accuracy, and the best end-to-end result was 11.4%, from ReFoRCE with Claude 4.5 Sonnet. The same method scored 62.9% on the public benchmark Spider 2.0. Even with the required tables, join keys, columns, domain knowledge and question decomposition all supplied as gold hints, the agentic method using GPT-5.2 reached only 30.1%. Averaged over ReFoRCE's models, finding join keys was the lowest of the three schema-selection subtasks (tables 70.1%, join keys 35.5%, columns 61.6%), and the domain knowledge task was lower still at 20.4%. As the paper explains, "Join relationships are frequently implicit rather than explicitly declared". One more condition matters: the full schema did not fit in the prompt, so every method received only the top tables chosen by embedding search.

### Public benchmarks where over half the problems have annotation errors

High scores on public benchmarks are hard to take at face value too. In a CIDR 2026 paper, UIUC researchers reported annotation errors in 52.8% of BIRD Mini-Dev problems and in 66.1% of the 121 Spider 2.0-Snow problems with published gold SQL ([Jin et al., 2026](https://www.cidrdb.org/cidr2026/papers/p5-jin.pdf)). Some errors came from annotators who misunderstood the domain. The people who write the answers also get them wrong when they do not know the business meaning. Correcting the annotations of 100 BIRD Dev problems moved five public agents by as many as three places in the ranking. Leaderboard scores in the 90% range should not be read as the accuracy to expect on company data.

### The metadata needed to choose tables

Agents also go wrong before they write any SQL. Google researchers' [An Agentic Approach to Metadata Reasoning](https://arxiv.org/abs/2604.20144) (v3, 2026-10-22) takes on the problem of choosing the tables an analysis task needs, all of them and no more. Their Metadata Reasoner receives candidates from table search, and the agent then looks up metadata itself, such as lineage, quality metrics, usage patterns and glossaries or ontologies, to filter them. On KramaBench, built from real data lakes, it reached an average F1 of 88.63%, 10.73 percentage points above the strongest baseline (Agentic SQL). The authors point out that today's catalogs are made for people to read. Even with a shared key, whether to join the customer table to orders or to returns can only be decided by working out the business intent of the relationship.

### "AI-ready data" is defined by its use

Gartner's definition of "AI-ready data" is often cited. In a 2025-02-26 press release, Gartner wrote that AI-ready data must be representative of a specific use case, must contain all the patterns, errors and outliers that use case needs, and must prove its readiness through metadata ([Gartner, 2025](https://www.gartner.com/en/newsroom/press-releases/2025-02-26-lack-of-ai-ready-data-puts-ai-projects-at-risk)). The definition has no numeric threshold, so whether data is AI-ready can only be judged once the questions and the use are fixed. The figure in the same release, that organizations will abandon 60% of AI projects unsupported by AI-ready data by 2026, is a forecast, not a measurement.

In a 2026-05-11 press release, Gartner moved the focus to meaning, writing that "Traditional schema-based data models alone no longer suffice for agentic AI because they lack business context and data meaning" ([Gartner, 2026](https://www.gartner.com/en/newsroom/press-releases/2026-05-11-gartner-says-lack-of-semantics-causes-inaccurate-artificial-intelligence-agents-and-wasted-spending)). The accuracy and cost improvements in that release are also forecasts whose method is not published.

Standards for handling use and metadata already exist. ODCS, the open standard for data contracts, has quality rules classified into dimensions such as accuracy, completeness, timeliness and uniqueness and written into the contract ([ODCS v3.1](https://bitol-io.github.io/open-data-contract-standard/latest/data-quality/)). OpenLineage is a lineage standard that records, as run events, which job read and wrote which datasets to produce what ([OpenLineage](https://openlineage.io/docs/spec/object-model/)). The "data as a product" principle of the data mesh requires the owning domain to publish data that others can find, understand and trust ([Dehghani, 2020](https://martinfowler.com/articles/data-mesh-principles.html)). All three leave evidence in metadata that the data is ready, and which quality dimensions and lineage are needed again depends on the use.

The distinction between analytics-ready, ML-ready and AI-ready that often appears in industry writing is not a term set by a standards body. It is a frame for describing whether the business context lives in an analyst's head, in feature definitions, or next to the data in machine-readable form. Following the two elements of Gartner's definition, use and metadata, this post defines AI-ready data as follows: data for which the business meaning needed to answer a set of agreed questions is defined next to the data in machine-readable form, and that definition has been verified.

## 2. Two criteria for sorting knowledge: verification and the stochastic boundary

The business meaning given to an agent mixes knowledge that people designed or verified with knowledge an LLM extracted and that is used without review. This post sorts ontologies, knowledge graphs, semantic layers and catalogs by two criteria. One is whether the knowledge has been verified. The other is where the LLM's judgment ends when the knowledge is built and when a question is answered.

### The first criterion: verification

**Verified knowledge** is knowledge a person has vouched for as true, or knowledge whose truth is decided by a check run against the data. Knowledge that people designed, or that a person reviewed and approved from a machine's proposal, is the first case; the policy period condition, checked by computing from the dates in the tables, is the second. An **unverified extraction** is knowledge an LLM extracted from documents or data and that is queried as is, without review. This criterion does not ask who wrote something first, so a draft written by an LLM becomes verified knowledge once a person reviews and approves it. A check against SHACL shapes (conditions a data graph must meet) confirms only form and consistency; it does not decide whether an extracted fact is true. A license status extracted from a note is still an unverified extraction even when it carries its source and passes the shape.

In OntologyBench (2026-12), a preprint by researchers at HKUST and Hong Kong Baptist University, handing over a verified semantic layer, with tables and business concepts written in YAML, raised the solver agent's accuracy by 8.2-13.2 points over giving it only the raw data, while models the agent built itself made no statistically significant difference ([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). The draft of the verified model was made with the questions in view, though, so a difference in the amount of information is mixed in as well.

### The second criterion: the stochastic boundary

Solving Q1, "total claims paid by region last quarter", in two ways shows what this criterion looks at. In text-to-SQL from the DDL, the LLM writes the whole SQL query. Which region column to use, how to join `payment` and which `status` values to filter are all the LLM's judgment, and the database only runs that SQL. With a semantic layer, the LLM picks only the names of a metric, "total claims paid", and a dimension, "loss region", and the engine generates the SQL as defined. "Last quarter" is also only a choice if the layer offers relative periods by name; without such a name, the LLM writes the date condition itself. In text-to-SQL the LLM's judgment ends after the SQL is fully written; with a semantic layer it ends before any SQL is generated. Even if the LLM writes the answer sentence from the seven rows of regional totals the engine returned, the LLM's last judgment point still remains before SQL generation, as long as the rows are returned with the answer and code reconciles the numbers in the sentence against the rows.

This post calls the last point at which an LLM's judgment can change the result (a number, list, judgment or evidence) the **stochastic boundary**. After it, the only things that handle the result are deterministic code, which gives the same output for the same input, and human approval that is recorded. Human approval cannot be re-run and reproduced, so to get the same result again the approved output must be kept. There are two boundaries.

- The **build-time boundary** is the last point at which an LLM makes a judgment while the knowledge is being built. Where it sits decides whether rebuilding gives the same output.
- The **query-time boundary** is the last point at which an LLM's judgment can change the numbers, list, judgment or evidence of an answer while a question is being answered. It decides whether re-running the same question gives the same answer, and at which step to start looking when an answer is wrong.

When looking at a boundary, look at how much the LLM decides at that point as well as where it sits. In the approach where the LLM writes SPARQL over an ontology and mappings and the engine translates it into SQL, the boundary is also before the SQL, but that SPARQL is a query the LLM wrote freely. What the LLM produces with a semantic layer is only a name chosen from a managed list. This post holds that, for boundaries in the same position, the narrower the range the LLM can choose from, the fewer the errors and the easier their causes are to find, and uses this as the principle for choosing components. The evidence shown later compares whole systems, so it does not isolate the effect of the range.

The build side is viewed the same way. If code generates mappings by reading foreign keys (W3C [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/), 2012), there is no build-time boundary, and re-indexing after the source changes gives the same graph from the same input. Such mappings cannot carry the meaning of a role code like `'AG'`, however. If an LLM writes a draft and a person reviews and finalizes it, the LLM's judgment ends before the review, so the boundary sits before the review. If the triples (single facts made of a subject, a relation and an object) an LLM extracts from documents go straight into the graph, the boundary sits at the very end of the build, and feeding in the same note again can yield a different relation name. A stored snapshot can be inspected, but there is no guarantee a rebuilt graph will be the same.

Whether the graph contains every fact it needs is a separate matter from the two criteria and has to be measured on its own by reconciliation against the source. A graph built from mappings misses no fact that is in the tables, because the mappings carry every row of the tables over deterministically. An extracted graph can only be checked against the source, and even if nothing is missing, whether the extracted links are correct has to be checked separately. How the insurance example checks these two things comes up with the note links of Q2.

The two criteria are independent.

| LLM judgment in the build | Verified | Unverified |
|---|---|---|
| None | An R2RML mapping generated by code from keys, with the foreign keys reviewed by a person | Adjuster note headers (policy, loss date, handler) extracted by fixed rules and loaded without review |
| Present | Catalog column descriptions written by an LLM and approved by a data steward (the LLM's judgment ends before the review) | Triples an LLM extracted from documents and loaded as is (the LLM's judgment remains until the end of the build) |

Reprocessing the note headers gives the same values, but nobody has vouched for them as true; the column descriptions are approved, but regenerating them gives different sentences. Whether a result can be trusted is decided by verification. Whether re-running gives the same result, and which step to look at when it is wrong, are decided by where the boundary sits and how much the LLM decides at that point.

In graph retrieval, the HippoRAG family (Ohio State University and others, 2024) is a good example ([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831)). It ranks passages with personalized PageRank (PPR). PPR computes the importance of nodes by starting from the entity nodes that appear in the question, walking the graph, and returning to the starting points with a fixed probability; for the same graph and the same starting points, the result is the same. But that graph was extracted by an LLM with OpenIE (a way of extracting triples from sentences without a predefined list of relations), and choosing the starting entities from the question and reading the retrieved passages to write the answer are also done by the LLM. The build-time boundary is after the OpenIE extraction, and the synonym edges added after that to link noun phrases with similar embeddings are deterministic. The answer the LLM writes is the result, so the query-time boundary is after the answer. Graph retrieval methods are therefore compared by how many times the LLM makes a judgment in the retrieval step.

The same concept already has names. A preprint by Srinivasan (2026) calls the point where LLM output becomes system behavior the "stochastic-deterministic boundary (SDB)" and defines it as a contract made of a proposer, a validator, a commit step and a rejection signal ([Srinivasan, 2026](https://arxiv.org/abs/2605.20173)). SPC ("Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL", 2026-08), a single-author preprint, also uses the term "stochastic boundary" ([Ai, 2026](https://arxiv.org/abs/2608.16663)). The boundaries in both papers correspond to this post's query-time boundary, and this post applies the same idea separately to the build stage.

### Four components placed by the two criteria

Four components give an agent business meaning.

- **Ontology**: a model that writes in logic the business concepts (classes), the relationships between them (properties) and the conditions those relationships must meet (axioms).
- **Knowledge graph**: data that stores individuals and relationships as nodes and edges. Some knowledge graphs are built from tables with mappings, others are extracted from documents.
- **Semantic layer**: a component that declares metrics, dimensions, entities and joins over warehouse tables, so that when a request arrives the engine generates SQL as declared.
- **Catalog and glossary**: lists of what data exists, where it is, who made it and who may use it, and what business terms mean.

GraphRAG in the title is the name of a set of methods that search a knowledge graph extracted from documents to fit a question and hand the results to an LLM, so it is placed in the knowledge graph category. Catalogs and glossaries are not in the title, but they are included as the fourth component because they are the metadata the other three rely on to find the right tables and terms.

The figure below is a map that places these four by the two criteria and by data form (structured or unstructured). The boundary positions are those of each component in typical use. A and B in the figure are the two paths defined just below, and A-1 is OBDA (ontology-based data access), the approach within path A that queries the source database through an ontology and mappings.

<a href="/assets/images/ai-ready-map.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: A map that shows on one page, for each component, whether the knowledge is verified, whether the data is structured or unstructured, and where the two stochastic boundaries sit. A and B in the figure are the two paths defined just below (structured-data query and graph retrieval), and A-1 is the approach within path A in which the LLM writes SPARQL over mappings (OBDA). Q2's links that exist only in notes are extracted per note at build time, linked by rules when the note has a code and by an LLM when it has only a name, and looked up through A-1. Q4's query-time boundary comes after labels are attached to the notes">
  <img src="/assets/images/ai-ready-map.png" alt="A map split vertically by verified or unverified and horizontally by structured or unstructured. The semantic layer and the knowledge graph mapped from tables are in the structured, verified cell; the knowledge graph extracted from documents is in the unstructured, unverified cell; the ontology spans the two upper cells, and the catalog and glossary straddle the two rows. Each component is marked with the positions of its two boundaries and the questions it handles (Q1-Q4), and the legend explains the query-time boundary as the last point at which an LLM's judgment can change the numbers, list, judgment or evidence of an answer." />
</a>

On this map the knowledge graph sits in two places. A graph built from tables with mappings is in the same cell as the semantic layer, and a graph extracted from documents is in the opposite cell. Both are called knowledge graphs, but their accuracy and verification methods differ, so this post keeps them apart throughout. A graph extracted from documents also moves toward verified knowledge when people review it, but the amount to review grows with the number of documents.

On the map, the ontology's query-time boundary is "after facts are mapped to concepts". For Q3, the LLM can take on the work up to turning the accident in the question into claim `CL00044` and choosing which exclusions to check, but the check that applies the rules after that is deterministic. For exclusions such as intent or racing, which can only be decided by reading documents, the LLM's choice of evidence remains until just before the judgment, so the position on the map applies only to exclusions that can be written as rules.

This post calls the path where an engine computes the answer over a verified model the **structured-data query (path A)**, and the path where evidence is found in a graph extracted from documents and the LLM writes the answer **graph retrieval (path B)**. When extracted facts, such as Q2's note links, are added to a path A query, they are kept apart with their sources attached, so those rows are marked in the answer as unverified extractions. Q4 uses both paths together, with path B looking for schemes only in the notes of claims filtered by path A; the procedure comes up with the methods for combining the two paths.

### Ontologies and semantic layers: open world and closed world

Ontologies and semantic layers both declare business concepts and relationships, so they are often confused. In this post an ontology is a conceptual model of an open world, and a semantic layer is a computational model of a closed world.

The **open-world assumption** treats a fact missing from the data not as false but as unknown. OWL follows this assumption ([W3C OWL 2 Primer](https://www.w3.org/TR/owl2-primer/)). The **closed-world assumption** treats a fact missing from the data as false, and SQL and databases follow it.

The insurance example makes the difference clear. Even if the ontology declares that "every claim (`ins:Claim`) has exactly one policy (`ins:Policy`)", a claim with no policy does not cause a contradiction. The reasoner (a program that computes the facts entailed—logically implied—by the axioms) assumes that an unrecorded policy exists somewhere. If a semantic layer defines "total claims paid" as the sum of `payment.paid_amount`, the engine adds only the rows that are in the `payment` table. Claims with no payment rows are not in the total, and the result is a single number computed exactly from the rows that exist now. An ontology writes down what concepts are and how they connect, in common for structured and unstructured data, and lets you reason over that. A semantic layer writes down how to aggregate numbers from tables. When the ontology side needs closed-world checks, it uses SHACL, the W3C standard for checking whether data meets set conditions, separately.

Apache Ossie (incubating) presents itself as an open specification that covers both semantic layers and ontologies, and puts metric definitions and ontologies side by side in one specification ([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)). The YAML in OntologyBench, seen earlier, follows this specification too.

## 3. OWL for the open world, SHACL for the closed world

OWL defines what is true and infers new facts from it, but it raises no error when data is missing or duplicated. Checking whether data follows the rules is SHACL's job. A rule judgment like Q3 needs both standards, and even with both, part of the work still comes down to reading the wording of the policy terms and making a judgment.

### Three levels of formalization: taxonomy, SKOS, ontology

Ways of writing business meaning for machines to read fall into three levels by how formal they are.

- A **taxonomy** is a classification with only broader-narrower relations. It only lists a hierarchy, as in "Coverage > Property damage liability", and has no inference rules.
- **SKOS** (Simple Knowledge Organization System, W3C Recommendation 2009) is a standard for exchanging glossaries and classifications in RDF. **RDF** (Resource Description Framework) is the W3C data model that writes every fact as a triple, and the subject and predicate of a triple are identified by **IRIs** (global identifiers in the form of web addresses). SKOS treats each concept as an individual and attaches `skos:prefLabel` (preferred label), `skos:altLabel` (alternative label), `skos:broader` (broader concept) and `skos:related` to it. The specification itself states that "SKOS is not a formal knowledge representation language" ([W3C, 2009](https://www.w3.org/TR/skos-reference/)). `skos:broader` only records the broader concept; it does not automatically conclude that a policy under property damage liability coverage is also under liability coverage.
- An **ontology** is a model that writes classes, properties and axioms in logic so that entailments can be computed.

SKOS handles the glossary inside the catalog. If a metric that departments call "지급 보험금" (claims paid), "보험금 지급액" (amount of claims paid) and "paid_amount" is grouped under one concept's `prefLabel` and `altLabel` and linked to the column, an agent can map the words in a question to the column. What this needs is labels and definitions people have agreed on, more than inference.

The most cited definition of an ontology is the sentence by Tom Gruber of Stanford KSL (1993), "An ontology is an explicit specification of a conceptualization" ([Gruber, 1993](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf)), to which Studer et al. (1998) added the conditions "formal" and "shared" ([Studer et al., 1998](https://doi.org/10.1016/S0169-023X%2897%2900056-6)). The ontology in this post follows the latter definition: a model written in logic and agreed on by the people responsible for the business.

### T-Box, R-Box and A-Box of the insurance example

Description logic (DL) is the logic underlying OWL 2 DL, and it divides an ontology's axioms into three groups ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **T-Box** (terminological box): relationships and constraints between classes. It corresponds to a database schema.
- **R-Box** (role box): relationships between properties (called roles in DL). It records the characteristics of properties, such as property hierarchies, property chains and transitivity.
- **A-Box** (assertional box): facts about individual entities. It corresponds to the rows of a table.

Below is the T-Box of the insurance example written in OWL 2. The notation is **Turtle**, the W3C syntax for writing RDF triples as text, and a prefixed name such as `ins:Claim` abbreviates an IRI declared with `@prefix`. It carries over the table relationships in which a claim (`claim.policy_id`) points to a policy and a policy (`policy.customer_id`) points to a customer. The last axiom is "each claim has exactly one policy".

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

The R-Box holds two things. A property chain is the rule "the policyholder of the policy a claim belongs to is the claimant of that claim", and a property hierarchy groups repair shops and adjusters as "parties involved in the claim". When looking for claims that went through the same party, as in Q2, both properties can be followed at once.

```turtle
# The prefixes ins:, owl: and rdfs: reuse the declarations in the T-Box block above.
ins:claimant a owl:ObjectProperty ;
    owl:propertyChainAxiom ( ins:claimOf ins:heldBy ) .

ins:involves   a owl:ObjectProperty .
ins:repairedAt rdfs:subPropertyOf ins:involves .
ins:handledBy  rdfs:subPropertyOf ins:involves .
```

The IRIs of A-Box individuals take the form `https://example.com/insurance/<table>/<ID>`. The local name of a prefixed name in Turtle cannot contain `/` without an escape (`\/`), so each table gets its own prefix. Customer `C0034`, policy `P00757` and claim `CL00044` are rows from the example data as they are. `CL09001`, with no policy link, and `CL09002`, with two, were added to show errors that commonly arise when source data is carried over.

```turtle
# The prefixes ins: and xsd: reuse the declarations in the T-Box block above.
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

The split between T-Box and A-Box is an engineering convention. An introductory DL text also says that "the distinction between ABox and TBox does not have a deeper logical meaning" ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). The explanation "an ontology is the schema, a knowledge graph is the data" is useful only as a starting point.

### Entailment: facts that hold in every model

What OWL's answers guarantee is set by the semantics of DL. An assignment of classes, properties and individuals to actual elements and pairs of elements that satisfies all the ontology's axioms is called a **model**, and if a fact holds in every model, the ontology is said to **entail** it. If there is at least one model, the ontology is **consistent** ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)). An inconsistent ontology, with no model at all, entails everything, contradictory conclusions included, so a single wrong axiom makes the reasoner's answers untrustworthy. That is why the consistency check runs first in CI.

Basic SPARQL matches only the triples written in the graph, so to include entailments in the answer, the engine must support an entailment regime from SPARQL 1.1 Entailment Regimes (W3C Recommendation 2013) ([SPARQL 1.1 Entailment Regimes](https://www.w3.org/TR/sparql11-entailment/)). The rewriting of structured-data queries later in this post uses four notations ($$\top$$ is the class of all elements).

| Notation | Meaning | In the example |
|---|---|---|
| $$C \sqsubseteq D$$ | Every element of $$C$$ is in $$D$$ | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ |
| $$\exists R.C$$ | Elements with at least one $$R$$-successor in $$C$$ | $$\exists \mathsf{claimOf}.\mathsf{AutoPolicy}$$: claims on an auto policy |
| $$\exists R$$ | Short for $$\exists R.\top$$. Elements with at least one $$R$$-successor | $$\exists \mathsf{claimOf}$$: elements that point to a policy |
| $$R^-$$ | The inverse of $$R$$. If $$x$$ is linked to $$y$$ by $$R$$, $$y$$ is linked to $$x$$ by $$R^-$$ | $$\exists \mathsf{claimOf}^-$$: policies with at least one claim |

The property chain is $$\mathsf{claimOf} \circ \mathsf{heldBy} \sqsubseteq \mathsf{claimant}$$. Since the A-Box has `CL00044 claimOf P00757` and `P00757 heldBy C0034`, `CL00044 claimant C0034` holds in every model.

### Expressiveness and the cost of reasoning: OWL 2 profiles

More expressiveness makes reasoning more expensive, so the W3C OWL 2 Profiles specification defines three profiles that cut down the expressiveness of OWL 2 DL ([W3C, 2012](https://www.w3.org/TR/owl2-profiles/)).

- **EL:** classifies large T-Boxes such as medical terminologies in polynomial time (classification finds hidden subsumptions and completes the class hierarchy). It allows property chains.
- **QL:** answers queries by rewriting them into SQL while the data stays in a relational database. It does not allow property chains, functional properties (at most one value per subject), transitive properties, or `owl:sameAs`, so the example's `ins:claimant` and the cardinality axiom are outside QL.
- **RL:** the subset trimmed down so it can be implemented with rule engines. It allows property chains and is used mainly by engines that precompute and store inference results.

### Data errors that OWL accepts

Even with "each claim has exactly one policy" declared in OWL, the reasoner accepts `CL09001` and `CL09002`. On top of the open-world assumption, which treats a fact missing from the data as unknown, DL has no **unique name assumption (UNA)** either. Two IRIs with different names may denote the same individual ([Krötzsch et al., 2012](https://arxiv.org/abs/1201.4089)).

- **`CL09001` (no policy link):** the cardinality axiom says only that "there is exactly one policy". A model with one unnamed policy exists, so the ontology is consistent, and a DL reasoner goes so far as to conclude that `CL09001` has a policy.
- **`CL09002` (two policy links):** to keep "at most one", `P00757` and `P00557` must be the same individual. With no UNA, the reasoner derives `P00757 owl:sameAs P00557`. `P00557`, which had no type, becomes an `ins:Policy` through the range axiom, and because it is the same individual as `P00757`, it inherits `ins:AutoPolicy` as well.

The OWL 2 primer also warns that "there is no way to enforce that a certain piece of information ... has to be syntactically present" ([W3C, 2012](https://www.w3.org/TR/owl2-primer/)). What OWL catches is contradiction. If a test claim `CL09005` points to customer `C0034` instead of a policy, the range axiom makes `C0034` an `ins:Policy`, which clashes with the axiom that `ins:Policy` and `ins:Customer` are disjoint, and an inconsistency is reported. If `owl:differentFrom` states that `P00757` and `P00557` are different, then a contradiction is detected for `CL09002` as well.

<a href="/assets/images/insurance-tbox-abox.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: T-Box, R-Box and A-Box of the insurance example. The red dashed lines are facts that are not in the data but that the ontology entails">
  <img src="/assets/images/insurance-tbox-abox.png" alt="A diagram stacking the T-Box, R-Box and A-Box in three tiers. The top two tiers hold the properties between Claim, Policy, Customer, RepairShop and Adjuster, the property chain claimant and the super-property involves; the bottom tier holds CL00044, CL09001 and CL09002, policies P00757 and P00557, and customer C0034. The red dashed lines are CL00044 claimant C0034 and P00757 owl:sameAs P00557, which are not in the data but are entailed." />
</a>

### SHACL: integrity checks in a closed world

**SHACL** (Shapes Constraint Language, W3C Recommendation 2017) is the standard for checking whether a data graph satisfies conditions called shapes ([W3C SHACL](https://www.w3.org/TR/shacl/)). It judges by the triples present in the data graph only, so it works in a closed world, like the integrity constraints of a database. Here is the same condition written as a shape.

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
        sh:message "청구마다 계약은 정확히 하나여야 합니다."@ko # Each claim must have exactly one policy.
    ] .
```

The same data was run through an OWL 2 RL rule engine (Python `owlrl` 7.6.2) and `pyshacl` 0.40.2. RL cannot express "exactly one", so it was changed to "at most one" (`owl:maxQualifiedCardinality`), and SHACL checked the T-Box and A-Box together. `CL09005`, which makes the whole graph inconsistent, was added and run separately on the OWL side.

| Claim | Data loaded | OWL 2 RL reasoner | SHACL validator |
|---|---|---|---|
| `CL00044` | One policy, `P00757` | Derives `CL00044 claimant C0034`, no error | No violation |
| `CL09001` | No policy link | Nothing derived, no error | `sh:minCount` violation |
| `CL09002` | Policies `P00757` and `P00557` | Derives `P00757 owl:sameAs P00557`, no error | `sh:maxCount` violation, `sh:class` violation (`P00557` has no type) |
| `CL09005` | Customer `C0034` instead of a policy | 1 inconsistency (`Policy` and `Customer` are disjoint) | `sh:class` violation |

OWL fills gaps by inference, and SHACL reports gaps and duplicates as violations. The only claim both tools caught is `CL09005`: OWL caught it as an inconsistency and SHACL as an `sh:class` violation.

The SHACL Recommendation states that "full RDFS inferencing is not required" ([W3C SHACL](https://www.w3.org/TR/shacl/)). Even so, `sh:class` follows the `rdfs:subClassOf` triples inside the data graph, so `P00757`, typed only as `ins:AutoPolicy`, passes `sh:class ins:Policy` only if the T-Box is put into the data graph as well. Which graph to pass in as the target of the check also has to be designed in advance.

### Q3: exclusions the shapes decide and exclusions that remain

In Q3, "Is this accident covered under the policy terms?", the four exclusions in Article 4 of the general policy terms have their evidence in different places, so they are decided in different ways.

| Article 4 exclusion | Facts needed to decide | Where the facts are | How it is decided |
|---|---|---|---|
| Outside the policy period | Loss date, policy start and end dates | `claim.loss_date`, `policy.start_date`, `policy.end_date` | SHACL-SPARQL constraint on the table data |
| Unlicensed driving | The driver's license status at the time of the accident | Adjuster notes, accident reports | Shape check on facts extracted from documents with their sources attached |
| Racing or test driving | The purpose of driving at the time of the accident | Adjuster notes, accident reports | Judgment from reading the policy terms and documents (the LLM presents the evidence, the adjuster decides) |
| Intent | The intent behind causing the accident | Adjuster notes | Judgment from reading the policy terms and documents (the LLM presents the evidence, the adjuster decides) |

In the synthetic data, all 42 exclusion clues (9 unlicensed, 21 racing, 12 intent) are in adjuster notes, and the accident reports say nothing about licenses. Outside the policy period is written in SHACL-SPARQL, which uses a SPARQL query as a constraint. A SPARQL constraint reports nothing when the loss date or the policy dates are missing, so such claims are surfaced separately as warnings. Unlicensed driving can be checked only after license status is extracted from notes or reports and loaded as a fact, and that fact carries its source document through `prov:wasDerivedFrom` from PROV-O (the W3C vocabulary for describing provenance, 2013) ([W3C, 2013](https://www.w3.org/TR/prov-o/)). The shapes below hold back the judgment with a warning when there is no license fact, report a violation when there is no license, and also report a fact with no source as a violation.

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
        sh:message "사고일이 보험기간 밖입니다(보통약관 제4조)."@ko ; # Loss date is outside the policy period (Article 4).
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
        sh:message "사고일이 없어 보험기간을 판정하지 못합니다."@ko # Missing loss date; cannot decide policy period.
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:startDate ) ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "계약이나 보험 시작일이 없어 보험기간을 판정하지 못합니다."@ko # Missing policy or start date.
    ] ;
    sh:property [
        sh:path ( ins:claimOf ins:endDate ) ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "계약이나 보험 종료일이 없어 보험기간을 판정하지 못합니다."@ko # Missing policy or end date.
    ] .

ins:LicenseShape a sh:NodeShape ;
    sh:targetClass ins:Claim ;
    sh:property [
        sh:path ins:licenseFinding ;
        sh:minCount 1 ;
        sh:severity sh:Warning ;
        sh:message "운전자 면허 여부의 근거가 없어 판정을 보류합니다."@ko # No license evidence; judgment held back.
    ] ;
    sh:property [
        sh:path ( ins:licenseFinding ins:driverLicensed ) ;
        sh:in ( true ) ;
        sh:message "무면허 운전은 보상하지 않는 손해입니다(보통약관 제4조)."@ko # Unlicensed driving is excluded (Article 4).
    ] .

ins:LicenseFindingShape a sh:NodeShape ;
    sh:targetObjectsOf ins:licenseFinding ;
    sh:property [
        sh:path prov:wasDerivedFrom ;
        sh:minCount 1 ;
        sh:message "출처 문서가 없는 사실은 판정에 쓰지 않습니다."@ko # Facts without a source document are not used.
    ] ;
    sh:property [
        sh:path ins:driverLicensed ;
        sh:minCount 1 ; sh:maxCount 1 ;
        sh:datatype xsd:boolean
    ] .
```

Among date and time types, the operator table of SPARQL 1.1 defines comparison only for `xsd:dateTime`, so comparing `xsd:date` values with `<` is an engine extension ([SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/#OperatorMapping)). `pyshacl` supports it, but on other engines you need to check or write the values as `xsd:dateTime`.

The shapes were run with two test claims added to `P00757` (2025-01-13 to 2026-01-13).

```turtle
# The prefixes ins:, xsd:, claim: and policy: reuse the declarations in the earlier blocks.
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix note: <https://example.com/insurance/doc/note/> .

claim:CL09003 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2026-02-01"^^xsd:date .
claim:CL09004 a ins:Claim ; ins:claimOf policy:P00757 ;
    ins:lossDate "2025-06-10"^^xsd:date ;
    ins:licenseFinding [ ins:driverLicensed false ;
                         prov:wasDerivedFrom note:CL09004 ] .
```

`CL09003` violated the policy period and `CL09004` the license condition, while `CL00044`, which has no license fact, and the remaining claims got warnings (judgment held back). `CL09001`, with no policy link, and `CL09002`, with no loss date, also got warnings that the policy period could not be decided. When one more claim carrying only `ins:licenseFinding [ ins:driverLicensed true ]` with no source was added, `LicenseFindingShape` reported that fact as a violation. Three things remain that the shapes alone cannot decide.

- **Verifying the facts:** even with a source attached, a license status extracted by an LLM is an unverified extraction. Whether a person checked it against the source document also has to be recorded.
- **Interpreting the policy terms:** "Does driving while a license is suspended count as unlicensed driving under Article 4?" cannot be answered from data alone. `sh:message` only points to the clause, so the answer needs the original text of Article 4 and the sentences from the evidence documents attached.
- **Judgments that require reading documents:** for intent and racing or test driving, the tables hold no facts to carry into a shape. The LLM can find clues in the notes and reports and show them with the clause, and the adjuster makes the final decision.

Shapes only report violations; they do not leave a fact such as "`CL09003` is excluded on the Article 4 ground of being outside the policy period" in the graph. To query the judgments again, you need rules. SWRL (W3C Member Submission, 2004) adds Horn rules to OWL, that is, rules of the form "if all the conditions are true, one conclusion is true", but the submission itself states that this extension is undecidable—no algorithm can guarantee a yes/no decision in finite time for every input ([W3C SWRL](https://www.w3.org/submission/SWRL/)). Datalog is a logic rule language that adds conclusion facts with Horn rules that have no function symbols. SPARQL 1.2 RL (Working Draft, 2026-12-07) is an attempt to standardize Datalog-style rules over RDF ([W3C, 2026](https://www.w3.org/TR/sparql12-rl/)). The recommendation here is to report judgments with SHACL-SPARQL and add rules only when the judgments have to be stored as facts and queried.

So the answer to Q3 becomes a bundle: "the exclusions the shapes decided, the exclusions held back, and for each, the original text of the clause and the evidence sentences". An exclusion held back is one that could not be checked because the facts are missing, so the claim must not be declared "covered" just because no exclusion was triggered.

### Materialization and query rewriting

Someone has to compute an entailment like `CL00044 claimant C0034`, and there are two approaches depending on when the computation happens.

**Materialization** applies the rules repeatedly to precompute and store every derivable triple. GraphDB computes the results at load time with forward chaining. Queries get faster in exchange for slower loading, and deletion is hard, because the engine has to recheck whether facts derived from a deleted triple can still be derived from other evidence ([GraphDB documentation](https://graphdb.ontotext.com/documentation/11.2/reasoning.html)). RDFox materializes Datalog and OWL 2 RL rules in memory and updates them incrementally as triples are added and deleted ([RDFox documentation](https://docs.oxfordsemantic.tech/reasoning.html)).

**Query rewriting** does not store inference results. When a query arrives, it expands the axioms into the query and runs it on the source database. Ontop translates SPARQL queries into SQL using R2RML mappings and RDFS and OWL 2 QL ontologies, and runs them on the source database ([Ontop](https://ontop-vkg.org/guide/)). The price is expressiveness: in QL, which has no property chains, `ins:claimant` has to be defined as a join in the mapping.

| Criterion | Materialization (GraphDB, RDFox) | Query rewriting (Ontop) |
|---|---|---|
| Freshness | Data as of the last load or update | Source data at query time |
| Where the cost falls | At load and delete time, plus storage | At query time, plus the size of the rewritten SQL |
| Expressiveness | What the rule engine covers (OWL 2 RL, Datalog) | OWL 2 QL |
| Data movement | Moved into a triple store | Not moved |

Neither approach involves an LLM, so they always give the same answer for the same input. For an insurer whose claims pile up daily, materialization lags by the update interval, and rewriting incurs computation cost on every query. In a naive rewriting that expands the axioms as they are, the more subclasses a class has, the larger the SQL gets.

### Standards status and the order of reuse

As checked against W3C documents on 2026-12-14, the examples in this chapter use only Recommendations. SKOS (2009), OWL 2 and R2RML (2012), SPARQL 1.1 and PROV-O (2013), and SHACL (2017) are Recommendations; RDF 1.2, SPARQL 1.2 and SHACL 1.2 are still Candidate Recommendations or Working Drafts ([RDF 1.2 Concepts](https://www.w3.org/TR/rdf12-concepts/), [SHACL 1.2 Core](https://www.w3.org/TR/shacl12-core/)).

An **upper ontology** defines domain-independent categories such as objects, processes, qualities and roles. BFO was standardized as ISO/IEC 21838-2:2021 and DOLCE as ISO/IEC 21838-3:2023 ([ISO/IEC 21838-2:2021](https://www.iso.org/standard/74572.html), [ISO/IEC 21838-3:2023](https://www.iso.org/standard/78927.html)). A **domain ontology** defines the concepts of one field; in finance, EDM Council's FIBO is the best-known ([FIBO](https://github.com/edmcouncil/fibo)).

Reuse in this order. Use W3C vocabularies such as SKOS and PROV-O as they are; for insurance, look first for an industry domain model, such as the OMG property and casualty insurance data model that Sequeda et al. used; then define only the concepts unique to the company yourself. Bring in an upper ontology only when several domain ontologies have to be aligned. It serves as a reference point for alignment, but it is costly to learn, and fitting concepts like customers or claims into philosophical categories is usually not needed to answer the first questions.

## 4. Ontology engineering scoped by CQs and checked by tests

What goes into an ontology is decided by the questions it has to answer, its competency questions (CQs). CQs were defined in 1995 as theorems to prove in first-order logic, proposed in 2006 as unit tests run as queries, and built into a development loop by eXtreme Design in 2009. LLMs write drafts quickly but do not get hierarchies and axioms right. An LLM draft becomes verified knowledge only after it passes the reasoner, the SHACL checks and human review.

### The lineage of CQ methods: from theorems to unit tests

CQs started as theorems in first-order logic and gradually turned into executable query unit tests.

| Method | Organization, year | Role of CQs |
|---|---|---|
| [Grüninger & Fox](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf) | Univ. of Toronto, 1995 | Requirements and theorems to prove |
| [Vrandečić & Gangemi](https://link.springer.com/chapter/10.1007/11915072_2) | ISTC-CNR et al., 2006 | Unit tests written in a query language (proposal) |
| [NeOn](https://oa.upm.es/5475/1/INVE_MEM_2009_64399.pdf) | UPM, 2009 | Main form of the ontology requirements specification document (ORSD) |
| [eXtreme Design (XD)](https://ceur-ws.org/Vol-516/pap21.pdf) | ISTC-CNR, 2009 | SPARQL unit tests run for every story |
| [LOT](https://lot.linkeddata.es/) | UPM, 2022 | Recommended for the requirements specification, maintained in an issue tracker |

In TOVE, an enterprise modeling project, Grüninger and Fox of the University of Toronto wrote requirements as questions the ontology must answer and defined a formal CQ as a first-order logic problem that asks whether the axioms $$T_{ontology}$$ and the case facts $$T_{ground}$$ entail the question $$Q$$ ($$T_{ontology} \cup T_{ground} \models Q$$) ([Grüninger & Fox, 1995](https://eil.mie.utoronto.ca/wp-content/uploads/enterprise-modelling/papers/gruninger-ijcai95.pdf)). They required that extending the ontology keep the guarantees for existing CQs (what we now call a regression test). They also held that CQs should form layers, with the answers to lower CQs answering higher ones, and that an ontology whose CQs are all simple lookups is not well designed. The paper has no empirical evaluation, though, and practitioners found first-order proofs hard to run. Vrandečić and Gangemi (OTM 2006 workshops) borrowed unit testing from software and proposed checking CQs with queries ([Vrandečić & Gangemi, 2006](https://link.springer.com/chapter/10.1007/11915072_2)), and XD built this into the development process as SPARQL tests over fixtures.

### eXtreme Design: CQ tests run for every story

eXtreme Design (XD) is an agile method that ISTC-CNR researchers published in 2009 ([Presutti et al., 2009](https://ceur-ws.org/Vol-516/pap21.pdf)). Condensed from the paper's 12 tasks, it is a loop in which two people working as a pair turn one customer story into CQs and contextual statements, pick a Content Ontology Design Pattern that fits those CQs, specialize it, then test and fix. When modules are integrated, the existing tests are rerun as regression tests.

There is one rule: "A new story can be treated only when all unit tests associated with it have been passed." A unit test has four steps: (1) load example facts taken from the story as data, (2) write one or more SPARQL queries that formalize the CQ, (3) set the expected result of each query, then (4) run them and compare. XD does not separate the T-Box from the A-Box and treats facts as part of the ontology.

The 2016 revision splits tests into three kinds ([Blomqvist et al., 2016](https://www.diva-portal.org/smash/get/diva2:1040714/FULLTEXT01.pdf)). CQ tests are checked with SPARQL, and a query that can be written but is overly complex or rests on hidden assumptions also counts as a problem with the model. Inference requirement tests run a reasoner over test data to find unexpected inferences, and contextual statement tests feed in deliberately contradictory data to see whether an inconsistency appears. Of CQ tests the authors write "A test is considered successful if an error is found": a test succeeds when it finds an error.

### Five CQs and two SPARQL tests for the insurance example

These CQs were written for the insurance example. The layers follow the Grüninger & Fox distinction.

| CQ | Layer | Related question |
|---|---|---|
| CQ1 Which policy and coverage does this claim belong to, and who is the policyholder? | Lower | Premise of Q2 and Q3 |
| CQ2 Which claims have a loss date outside the policy period? | Middle | Q3 |
| CQ3 Among the same policyholder's claims, which earlier-later pairs went through the same repair shop and the same adjuster? | Middle | Variant of Q2 |
| CQ4 Does every payment have a path to its claim, accident region and payment date? | Lower | Q1 |
| CQ5 Which exclusion grounds in Article 4 of the standard policy terms are put on hold because there are no facts to decide them? | Upper | Q3 |

CQ3 is a variant of Q2: it conditions on the same policyholder instead of a reference claim and has no 365-day window. The total in Q1 is computed by a semantic-layer metric, and CQ4 only checks that the model has a path from a payment to a region. CQ5 is a question whose answer depends on where the facts come from, as seen in designing the shape for Q3.

Next, CQ2 and CQ3 become XD-style tests. The fixture takes customer C0034's two policies and four of the customer's five claims from the example data. `CL00358`, whose `shop_id` is empty, was left out because including it does not change either query's result, and the test claim `CL09003` was added because the data has no claim outside its policy period.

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

The expected result of CQ2 is a single row, `CL09003`.

```sparql
PREFIX ins: <https://example.com/insurance#>
SELECT ?claim WHERE {
  ?claim ins:claimOf ?p ; ins:lossDate ?d .
  ?p ins:startDate ?s ; ins:endDate ?e .
  FILTER (?d < ?s || ?d > ?e)
}
```

The expected result of CQ3 is a single row, `(CL00044, CL00173)`: different policies, same policyholder. `CL00438` and `CL00311` share only the adjuster (AJ04), and `CL00311` and `CL09003` share only the repair shop (S08), so this is the only pair that meets both conditions.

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

Running both queries over the fixture with Python `rdflib` returned the expected rows. Writing the tests forced two decisions. First, the tests use the path `ins:claimOf/ins:heldBy` instead of `ins:claimant`, the policyholder derived by a property chain. With `ins:claimant` the test would assume a reasoner or a materialized graph, so you would first have to decide whether inference is on in the test environment. Second, the CQ3 test leaves out Q2's 365-day window. The date comparison `<` in the CQ2 query is already the engine extension noted with the policy-period shape, and subtracting one date from another does not exist in SPARQL 1.1 at all ([W3C SPARQL 1.1, 17.3](https://www.w3.org/TR/sparql11-query/#OperatorMapping)). Computing a date difference for every claim pair would make the test depend on one engine's extensions. XD treats a query that grows this complicated as a signal to review the model. Q2 itself reduces to date comparisons once the two ends of the reference claim's window are computed outside the query and inserted as constants, so it runs as SPARQL over the mapped graph (A-1, covered later) or as SQL over the tables.

### Quality checks: design patterns, OntoClean, OOPS!

A model can pass its CQ tests and still be badly designed, so three quality checks are used alongside them.

**Ontology design patterns (ODPs)** are proven solutions to recurring modeling problems. Gangemi of ISTC-CNR formalized content patterns in 2005. Each pattern can be written in OWL and comes with the generic use case it solves ([Gangemi, 2005](https://scispace.com/pdf/ontology-design-patterns-for-semantic-web-content-4ewzb0bzax.pdf)). XD writes these use cases as CQs. In the insurance example, the structure in which a repair shop, an adjuster and a tow driver each take part in one claim in a different role can be read as a participation or situation pattern.

**OntoClean**, by Guarino and Welty of ISTC-CNR and IBM, is a method for checking whether the is-a relations in a class hierarchy are sound ([Guarino & Welty, 2004](https://www.loa.istc.cnr.it/old/Papers/GuarinoWeltyOntoCleanv3.pdf)). Its central metaproperty is **rigidity**. A rigid property is essential to all its instances, so an instance cannot lose it (being a person). An anti-rigid property is essential to none of its instances (being a student). The constraint is "anti-rigid properties cannot subsume rigid properties". In the insurance example, customer is anti-rigid: someone who has cancelled their policy may no longer be a customer but is still a person. So `ins:Person rdfs:subClassOf ins:Customer` breaks the constraint, and customer should be modeled as a role that a person or a company plays. A reasoner does not catch this kind of error, because there is no logical contradiction.

**OOPS!** (OntOlogy Pitfall Scanner!) is a pitfall scanner built at UPM. It rates each item in its pitfall catalog (P01 to P41) by importance (critical, important, minor) and checks ontologies as a web service ([Poveda-Villalón et al.](https://www.semantic-web-journal.net/system/files/swj989.pdf); [OOPS! catalog](https://oops.linkeddata.es/catalogue.jsp)). Several of its pitfalls are cases where database intuitions go wrong under open-world semantics.

- **P19 multiple domains or ranges:** two `rdfs:domain` statements on one property are read as their intersection. If `ins:handledBy` in the insurance example gets both `ins:Claim` and `ins:Payment` as domains, everything an adjuster handled is inferred to be both a claim and a payment.
- **P14 misusing `owl:allValuesFrom`:** a universal restriction says "if there are any values, they are all C", so it is satisfied when there are none. Used where an existential restriction belongs, it enforces nothing.

### LLM assistance: up to the draft

Recent studies reach the same conclusion. LLMs are good at finding vocabulary but poor at structure: hierarchies, axioms, domains and ranges.

**CQ4OE** (UPM Ontology Engineering Group, arXiv 2026-09) is a benchmark that marks, for each CQ, the axioms that CQ needs ([CQ4OE, 2026](https://arxiv.org/abs/2609.26029)). The rule for linking an axiom to a CQ is "would removing the axiom make the CQ unanswerable?" It selects 118 CQs from 6 public ontologies and runs 9 LLMs (DeepSeek, Qwen and Gemma families) through OpenRouter at temperature 0.

- In whole-ontology generation, class F1 averaged 59.7% and property F1 31.8%.
- Hierarchy closure F1 averaged 16.7%, because the predicted hierarchies were shallow. In the Water domain, the models got flat relations such as `Sensor ⊑ Asset` but missed chains such as `WaterMeter ⊑ Meter ⊑ Sensor ⊑ Device`.
- Per CQ, on average 63.0% of CQs had at least one required axiom right, and 2.1% had all of them.
- Performance varied more by domain than by model.

The same paper also tested multi-agent repair. Using UPM's MASEO pipeline, it checks the generated ontology with RDFLib, HermiT and OOPS! and fixes it up to three times. The MASEO repository describes this original pipeline as fixing syntax, logical consistency and modeling pitfalls in that order ([MASEO README](https://github.com/oeg-upm/maseo/blob/d2b2aa3eeba0814fb92dad4e376a392ee3c3ef02/README.md)). Average per-CQ axiom coverage rose from 18.3% (zero-shot) to 24.2%. The paper notes that the repair added no new hierarchy chains ("without adding new chains"). The checkers fix only the pitfalls and contradictions they find and cannot fill in a missing hierarchy. Across the three generation strategies (zero-shot, iterative with CQs fed in one at a time, and multi-agent), structural F1 differed by less than 3 percentage points.

**Lippolis et al.** (Univ. of Bologna, ISTC-CNR, Linköping Univ., ESWC 2025) compared two prompting methods that model one CQ at a time ([Lippolis et al., 2025](https://arxiv.org/abs/2503.05388)). Memoryless CQbyCQ generates each CQ separately, without the ontology built so far in context, and then merges the results. Ontogenia turns XD's steps into a metacognitive prompt and supplies ODPs with it. The evaluation used 10 ontologies and 100 CQs.

- Modeling one CQ at a time with GPT-4, the share of correctly modeled CQs was 0.91 for Memoryless CQbyCQ and 0.84 for Ontogenia. On complex CQs it fell to 0 and 0.66. Because Memoryless CQbyCQ beat the CQbyCQ of earlier work, which kept the ontology built so far in context, the authors conjectured that putting it in context can hurt performance.
- The most frequent critical pitfall in the OOPS! check was P19 (multiple domains or ranges), and in expert review "all the generated files showed incorrect domains and ranges".

Writing and judging CQs has also been handed to LLMs. Researchers at Taibah Univ. and Univ. of Liverpool (ESWC 2026) had three experts rate 204 CQs produced from one user story. Acceptance rates were 98% and 91% for two experienced engineers, 85% for GPT-4.1 and 67% for Gemini 2.5 Pro, and the LLMs' CQs were about twice as long, with several requirements mixed into one question ([Alharbi et al., 2026](https://arxiv.org/abs/2507.02989)). In OE-Assist (Linköping Univ., Univ. of Bologna et al., 2025), which had LLMs judge "does this ontology model this CQ?", o1-preview scored the highest macro-F1 (the mean of the F1 scores computed separately for the yes and no verdicts) at 0.66. When those verdicts were shown to people as suggestions, however, accuracy dropped sharply on the wrong suggestions, and the overall effect was not statistically significant ([OE-Assist, 2025](https://arxiv.org/abs/2507.14552)).

### Operations: versions, owners, change review

An ontology spends far longer in operation than in construction. There are three operating practices.

- **Versions:** XD gives each module a URI and releases a new version only after all unit tests pass. FIBO publishes with a release tag every quarter (master_2026Q3).
- **Change review:** keep the ontology in Git and rerun the release gates below as regression tests in CI for every change.
- **Owners:** assign a responsible business unit to each class and shape (this post's recommendation). The claims department approves the claim class, the product department the policy class, and so on. If you do not settle whose agreement a change of definition needs, nobody is assigned to decide whether to accept an LLM's suggestion either.

Cyc tried to axiomatize all of common sense by hand without setting a scope, and by 2002 it had spent 600 person-years and $60 million ([Wikipedia](https://en.wikipedia.org/wiki/Cyc)). Looking back on 20 years of the Semantic Web, Hitzler of Kansas State Univ. concluded that ontologies of the mid-2000s were "difficult to maintain and re-use" because of ad hoc modeling ([Hitzler, 2021](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/)). This is why CQ methods stress settling the questions first and modeling only that much.

### Release gates: from LLM draft to tag

The procedure below follows from the evidence above.

1. **Collect questions:** gather real questions from business staff and refine them into CQs. An LLM can propose candidates, but the acceptance rates and lengths above mean a person should select and shorten them. Mix the layers, and rewrite a CQ list that contains only lookups.
2. **LLM draft:** generate one CQ at a time without the ontology built so far in context, then merge. The output of this step is unverified extraction.
3. **Machine gates:** run five checks in this order: RDF syntax with a parser such as RDFLib, consistency and unsatisfiable classes (classes that can hold no instance) with a reasoner such as HermiT, 0 critical or important OOPS! pitfalls, a passing SPARQL test for each CQ, and SHACL validation of sample data. The first three follow the order in which MASEO repairs (syntax, consistency, pitfalls). If any check fails, the draft goes back with an error report, and the fixed draft restarts at the first gate.
4. **Human gate:** look where the machine gates cannot: chains in the class hierarchy, domains and ranges, OntoClean's rigidity constraint, and whether every axiom each CQ needs is present. These are where LLMs were weakest in CQ4OE and what the repair loop did not fill. A draft stopped here is also fixed and restarted at the first gate.
5. **Release tag:** tag the version that passed every gate with a tag such as `2026Q3`, and run the same gates as regression tests on every change.

<a href="/assets/images/ontology-release-gates.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Ontology release gates. An LLM draft gets a release tag only after it passes all five machine gates and human review, and on any failure it goes back to drafting">
  <img src="/assets/images/ontology-release-gates.png" alt="Flowchart of the ontology release gates. Human-refined CQs and an LLM draft pass in turn through five machine gates (RDF syntax, reasoner consistency, OOPS! pitfalls, per-CQ SPARQL tests, SHACL checks on sample data) and human review, and receive a release tag such as 2026Q3. A failure at any step follows a red dashed line back to the draft, which restarts at the first gate." />
</a>

Only an ontology that has been through this procedure is treated as verified knowledge. LLMs speed up step 2, but steps 3 and 4 still have to be done.

## 5. Knowledge graphs built from mappings and knowledge graphs extracted from documents

There are two broad ways to build a knowledge graph. A knowledge graph built from mappings moves table rows through rules that people have reviewed, so it is verified knowledge, and rebuilding it from the same data yields the same graph. It cannot hold relations written only in notes, though. A knowledge graph extracted from documents captures those relations too. In exchange, the LLM decides what goes in, so a build-time boundary appears inside the graph, and entities go missing, split apart or survive under several names.

<a href="/assets/images/kg-two-routes.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Two routes from the same insurance data to a mapped graph and an extracted graph. Links in notes are made by rules when a code is present and by an LLM when only a name is, and either way they are written with provenance to a link table and mapped to graph/extracted. When materialized, they are asserted with a reifier and PROV-O provenance">
  <img src="/assets/images/kg-two-routes.png" alt="Diagram of two routes for building a graph from the same insurance data. On the left, the claim, repair_shop and adjuster tables pass only through human-reviewed R2RML mappings to become graph/mapped, and claims whose shop_id is NULL have no repairedAt edge. On the right, adjuster notes with a code (S07) next to the name are parsed, and repair shops are linked by rules or by LLM extraction. Entity linking, which matches the name against repair_shop.shop_name to link shop:S07, sits beside a rule that reads the code next to the name to link shop:S07, and a red dashed line marks the build-time boundary where the LLM decides what goes into the graph. Both routes go through the link table and are mapped to graph/extracted, and when materialized, each fact is an asserted triple with a reifier and PROV-O provenance (note, run) attached. Links confirmed in the human review queue fill claim.shop_id and enter graph/mapped from the next mapping run." />
</a>

### RDF and property graphs: tooling and standards over expressiveness

Both approaches first need a graph data model. **RDF** names every resource with an IRI and writes each fact as a subject-predicate-object triple. A set of triples given a name is a named graph. SPARQL, OWL and SHACL are built on this model. A **property graph** (labeled property graph, LPG) puts labels on nodes and edges and key-value properties on both. Because properties attach directly to edges, Neo4j, Amazon Neptune's property graph, Spanner Graph and Microsoft Fabric's graph use this model.

The gap in expressiveness is smaller than it looks. The knowledge graph survey by Hogan et al. (ACM Computing Surveys, 2021) states that "property graphs can be translated to/from directed edge-labeled graphs without loss of information" ([Hogan et al., 2021](https://arxiv.org/abs/2003.02320)). So the choice comes down to the surrounding tools and standards. RDF fits when you need to merge several organizations' vocabularies through IRIs, use OWL reasoning and SHACL validation, and keep provenance per statement. A property graph is easier for traversal-heavy application logic where a query language familiar to developers matters.

The query language standards split into **GQL** ([ISO/IEC 39075:2024](https://www.iso.org/standard/76120.html)), for property graphs only, and **SQL/PGQ** ([ISO/IEC 9075-16:2023](https://www.iso.org/standard/79473.html)), which defines property graph views over existing tables and matches patterns with `GRAPH_TABLE` inside SQL. Products mix the two. As of December 2026, Spanner Graph supports GQL-compatible queries as well as the `GRAPH_TABLE` operator in a SQL `FROM` clause ([Spanner Graph overview](https://cloud.google.com/spanner/docs/graph/overview), [Spanner GRAPH_TABLE](https://docs.cloud.google.com/spanner/docs/reference/standard-sql/graph-sql-queries)). Support differs from product to product, so queries rarely carry over unchanged.

Edge properties are where moving between the models takes work. A property graph writes "claim CL00044 was brought in to Daesung Motors #7, on January 12" as one edge and one property on that edge ([Neo4j Cypher Manual, CREATE](https://neo4j.com/docs/cypher-manual/current/clauses/create/)).

```cypher
MATCH (c:Claim {claim_id: 'CL00044'}), (s:RepairShop {shop_id: 'S07'})
CREATE (c)-[:REPAIRED_AT {since: date('2026-01-12')}]->(s)
```

RDF 1.1 has a reification vocabulary for pointing at a triple, but a triple cannot itself be used as a term, so one triple had to be spelled out as four triples with `rdf:subject`, `rdf:predicate`, `rdf:object` and so on. RDF 1.2 introduces triple terms, triples used as terms of other triples, and the Turtle 1.2 annotation syntax `{| … |}` asserts a triple while attaching properties to a reifier that points at it ([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)).

```turtle
VERSION "1.2"
PREFIX ins:   <https://example.com/insurance#>
PREFIX xsd:   <http://www.w3.org/2001/XMLSchema#>
PREFIX claim: <https://example.com/insurance/claim/>
PREFIX shop:  <https://example.com/insurance/repair_shop/>

claim:CL00044 ins:repairedAt shop:S07 {| ins:since "2026-01-12"^^xsd:date |} .
```

[Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean) covers the AWS implementation, including how Amazon Neptune holds the two models.

### R2RML mappings: from table rows to verified knowledge

In a mapped graph, people write only the rules, and the facts come mechanically from table rows. The graph is as trustworthy as the reviewed rules and the source data, so it is verified knowledge, and the build-time boundary lies outside the graph.

**R2RML** is the W3C Recommendation for converting relational databases to RDF (September 27, 2012, [W3C](https://www.w3.org/TR/r2rml/)). Its unit of rules, the triples map, takes one logical table (a table, a view or an SQL query), makes an IRI for each row with a subject map, and turns columns into properties with predicate-object maps. Foreign keys are expressed with `rr:parentTriplesMap`, which points at a parent triples map, and `rr:joinCondition`, and named graphs with a graph map. **RML**, a superset that also handles CSV, JSON and XML, is a W3C Community Group draft ([RML-Core](https://kg-construct.github.io/rml-core/spec/docs/)).

This mapping turns the insurance example's `claim` table into `ins:Claim` and links repair shops and adjusters.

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

Business rules that are not in the DDL also go into the mapping. Once a rule such as the `rr:sqlQuery` filter on role code `'AG'` in the earlier Sequeda et al. benchmark is written into the mapping, every later query follows it ([Sequeda et al., 2023](https://arxiv.org/abs/2311.07509)). W3C Direct Mapping, which became a Recommendation on the same day as R2RML, generates a graph straight from table names and primary/foreign keys ([W3C Direct Mapping, 2012](https://www.w3.org/TR/rdb-direct-mapping/)), so it cannot capture value-based business rules like that.

#### Virtual and materialized A-Boxes

There are also two ways to run a mapping. The R2RML specification leaves a processor free to materialize the result to a file or to provide virtual access that queries the source database ([W3C](https://www.w3.org/TR/r2rml/)).

- **Virtual A-Box**: the data stays in the source, and SPARQL queries are rewritten into SQL through the mapping and the ontology and run on the source. Ontop, from the Free University of Bozen-Bolzano and Ontopic, is the best-known virtual knowledge graph (VKG) engine. It always reads current data and the source's access controls apply unchanged, but reasoning is limited to RDFS and OWL 2 QL ([Ontop](https://ontop-vkg.org/guide/)). Querying sources through an ontology and mappings in this way is called OBDA (ontology-based data access).
- **Materialized A-Box**: the triples the mapping produces are loaded into a triple store. Because the store is separate from the source, graph queries are fast and rule reasoning is unrestricted, but the data is as stale as the load interval, and the source database's access controls have to be set up again in the store.

#### Q2 on the mapping path: only relations in the tables

On the mapped graph, Q2 takes one SPARQL query. It finds other claims that share both the repair shop and the adjuster with the reference claim CL00044 and whose report date is within 365 days (before or after) of the reference claim's report date (January 14, 2026). The two ends of the date window were computed outside the query and inserted as constants.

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

The date comparison is the engine extension noted with the policy-period shape, so for engines that do not support it the mapping exports the report date as `xsd:dateTime`. Converting the example data with this mapping and running the query with `FROM` set to `graph/mapped`, the graph the claim mapping writes its triples into, returns 47 claims, CL00061, CL00086 and others (checked with morph-kgc and `pyoxigraph`). A mapping applies deterministically to every row of the table, so for relations recorded in the tables it misses no qualifying claim, and rerunning it gives the same answer. This completeness is a property separate from verification. An LLM may still take part in writing the query, but building the graph has no stochastic boundary.

In R2RML, however, a NULL column value produces no RDF term ([W3C](https://www.w3.org/TR/r2rml/)), so a claim with an empty `shop_id` has no `ins:repairedAt` triple at all. In the example data, 184 of 1,200 claims (15%) are like this: their repair shop is written only in an adjuster note such as "the insured stated that the tow driver directed the vehicle to Daesung Motors #7 (S07)" (a generation rule of the synthetic data). This is how 9 claims that meet Q2's conditions, CL00023 among them, silently drop out of the query above. Seeing the relations that exist in notes takes a graph extracted from documents.

### Three defects of LLM-extracted graphs

In a graph extracted from documents, the build-time boundary lies inside the graph, because the extraction model decides which entities and relations go in. Papers since 2024 have measured three defects: the same entities and relations survive under several names, the graph breaks into small fragments, and entities the answer needs are missing from the start.

#### LLM extraction: starting without labels, and a growing schema

A classical pipeline that chains separately trained models for entity detection, type classification and relation classification is accurate within a fixed schema, but it needs labeled data and has to be retrained when the schema changes. LLM extraction starts from a prompt alone, with no labels. In exchange, relation names vary from sentence to sentence, so the schema never converges, and a large schema put into the prompt can "easily exceed the LLMs' context window length", as the EDC authors point out ([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)).

How much the schema grows has been measured. When the KGGen paper ran Microsoft GraphRAG's extraction over one novel (1 million characters), it produced 981 relations with 966 relation types. In a sample of 100, the well-formed triples numbered 0 for GraphRAG, 55 for OpenIE (open information extraction, which pulls triples from sentences without a schema) and 98 for KGGen ([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). This appears to be because GraphRAG's default extraction leaves relation descriptions instead of reusable predicates.

#### KGGen: resolution costs more than extraction

KGGen (Stanford, University of Toronto, FAR AI, NeurIPS 2025) spends more steps on entity resolution than on extraction ([Mo et al., 2025](https://arxiv.org/abs/2502.09956)). It first extracts an entity list, extracts relations given that list, combines the results across documents and clusters them with embeddings, and within each cluster has an LLM pick out duplicates that differ only in tense, number or abbreviation and merge them under one representative name. On one novel (1 million characters), this resolution step cut the entities by 22.4%, and resolution used more tokens (3.15 million) than extraction (2.22 million). The authors note that both over-merging and under-merging remain.

The authors' MINE-1 benchmark gives each of 100 LLM-generated articles 15 human-verified facts and measures, with an LLM judge, whether those facts can be recovered from the extracted graph. KGGen's score spanned 29 percentage points depending on the extraction model, from 73% with Claude 3.5 Sonnet to 44% with Gemini 2.0 Flash. With the extraction model fixed at GPT-4o and only the method changed, the scores are KGGen 66%, GraphRAG 48% and OpenIE 30%, a gap of 36 percentage points (from the table in v2 of Chen et al., who proposed the connectivity metric $$F_{GC}$$ defined below, [Chen et al., 2026](https://arxiv.org/abs/2510.11297)). Since both the articles and the judge are LLMs, the benchmark may favor LLM extractors.

#### EDC: aligning the schema through relation definitions

EDC (Extract-Define-Canonicalize, NUS, EMNLP 2024) focuses on aligning relation names ([Zhang & Soh, 2024](https://arxiv.org/abs/2404.03868)). It extracts free-form triples with OpenIE, has an LLM write a natural-language definition for each relation, embeds the definitions to match them against candidates in the existing schema, and has an LLM confirm whether they are the same relation. The definitions act as auxiliary context, which avoids the over-merging of earlier methods such as CESI, which grouped similar words and put "is brother of" and "is main villain of" in one cluster. On WebNLG it reduced 529 relation types to 200 (CESI: 280), with human-judged precision of 0.956 (CESI: 0.724). It aligns only relations, though, and does not deduplicate entities.

#### Measuring graph connectivity with F_GC

"Are Large Language Models Effective Knowledge Graph Constructors?" by Chen et al. (A*STAR et al.) measures the semantic quality of extraction and the structure of the graph separately ([Chen et al., 2026](https://arxiv.org/abs/2510.11297)). The structural metric is the fraction of all nodes that belong to the largest weakly connected component (a set of nodes that are connected when edge direction is ignored).

$$F_{GC} = \frac{\lvert C_{\max} \rvert}{\lvert V \rvert}$$

Here $$C_{\max}$$ is the largest weakly connected component and $$V$$ is the set of all nodes in the graph. The value lies between 0 and 1, and each isolated node is a component of its own. If the largest cluster in a 1,000-node claim graph has 150 nodes, $$F_{GC} = 0.15$$, and a multi-hop traversal starting from any of the other 850 nodes cannot reach that cluster. Higher is generally better, but a single hub node such as "it" can push the value up, so it is not used alone as a quality metric.

Below is part of the v2 results (August 2026), in which 7 models from 2026 extracted graphs from 17 papers on child mental health (not mixed with v1, which used different models and data).

| Extraction model (v2) | Initial extraction | After splitting | After splitting and abstraction |
|---|---|---|---|
| GPT-4o | 0.006 | 0.157 | 0.207 |
| GPT-5.4 | 0.004 | 0.018 | 0.020 |
| Gemini-3.1-Pro | 0.159 | 0.438 | 0.732 |
| Claude-Opus-4.6 | 0.149 | 0.218 | 0.326 |
| Llama-4-Maverick | 0.137 | 0.611 | 0.665 |

Splitting breaks a compound node such as "parent, child and family variables" into three, and abstraction connects fragments by adding a broader concept such as "infant media exposure". GPT-5.4, with the highest semantic score (initial extraction accuracy 4.83/5), has the most fragmented graph. Every triple can be faithful to the document without any guarantee that the graph as a whole is connected.

#### Extraction coverage: answer entities missing from the graph

How much extraction misses has been measured too. Han et al. (Michigan State University et al., KDD 2026, v4) report that a graph built with LlamaIndex's KG extraction (in the variant that retrieves only triples) contains only about 65.8% of the answer entities on HotPotQA and 65.5% on NQ ([Han et al., 2026](https://arxiv.org/abs/2502.11371)). About a third of the answer entities were not in the graph (measured with one extractor). Questions that need such entities are hard to answer with retrieval that looks only at the graph.

### Entity resolution: from exact matching to human review

Entity resolution merges several mentions of the same thing into one node. If the notes mix "대성모터스 7호점", "대성 모터스 7호점" and "대성모터스(7호점)" (three spellings of Daesung Motors #7) and the three are not merged, the claims that went through the same repair shop in Q2 split into three clusters. Statistics has long studied this problem as record linkage. Fellegi and Sunter (JASA, 1969) set out a probabilistic model that sorts record pairs into three classes, match, non-match and a held class for a person to decide, and in practice blocking reduces the number of comparisons by comparing only pairs with the same sort key ([Fellegi & Sunter, 1969](https://doi.org/10.1080/01621459.1969.10501049); [Papadakis et al., 2019](https://arxiv.org/abs/1905.06167)). The three approaches below are in order of cost and accuracy.

- **Exact matching.** The Microsoft GraphRAG paper states that "our analysis uses exact string matching for entity matching" ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)), and LightRAG also has a deduplication function that merges identical entities and relations ([Guo et al., 2024](https://arxiv.org/abs/2410.05779)). It is cheap and deterministic, but the slightest difference in spelling makes a different node.
- **Embedding and LLM clustering.** As in KGGen, embeddings narrow the candidates and an LLM picks the duplicates and the representative name. This catches aliases, but resolution itself becomes an LLM judgment and so another build-time boundary, and it uses more tokens than extraction. Zep's Graphiti also finds candidates with entity name embeddings and full-text search and lets an LLM decide ([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)).
- **Human review queue.** Only the items on which automatic verdicts disagree go to a person. The Tsaneva et al. results below support this approach.

When a repair shop master table (`repair_shop`) exists, as in the insurance example, the spellings in notes need not be merged with each other; each is linked to an IRI that already exists.

### Fact-level provenance: named graphs and triple terms

To keep verified knowledge and unverified extraction in one store, you have to record where each fact came from. There are three units to choose from.

- **Named graphs.** Split graphs by source or by extraction run. With triples from the mapping in `graph/mapped` and note extractions in `graph/extracted`, a query can choose which graphs to look at.
- **RDF 1.2 triple terms and reifiers.** Attach provenance, instead of properties, to the reifier seen with edge properties ([W3C RDF 1.2 Concepts](https://www.w3.org/TR/rdf12-concepts/)). As of December 2026, RDF 1.2 is not yet a Recommendation.
- **PROV-O.** W3C's provenance ontology (a 2013 Recommendation) provides vocabulary such as `prov:wasDerivedFrom` (which entity something came from) and `prov:wasGeneratedBy` (which activity produced it) ([W3C PROV-O](https://www.w3.org/TR/prov-o/)).

Links extracted from notes are first written, one row each, to the table `claim_shop_link(claim_id, shop_id, note_id, run_id)`. An OBDA engine that queries a virtual A-Box cannot mix a triple store's named graphs into its source queries, and Ontop, built on R2RML and RDF 1.1, has no RDF 1.2 reifiers either. Adding one more triples map with `rr:graphMap` in its subject map turns the rows of this table into triples in `graph/extracted`, which the same queries as the mapped graph can read. The provenance stays in each row's `note_id` and `run_id`. This works the same way as the earlier `<#ClaimMap>`, whose subject map assigns `graph/mapped` through `rr:graphMap`.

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

If the graph is materialized in a triple store, the same fact is asserted with the annotation syntax `{| … |}` seen with edge properties, provenance is attached to its reifier, and it is loaded into `graph/extracted`. The IRI after `~` names the reifier so that the review queue can point at it. Because the triple is asserted, the `ins:repairedAt` pattern in the Q2 query finds this relation. The `<< … >>` syntax alone creates only a reifier and does not assert the enclosed triple ([W3C RDF 1.2 Turtle](https://www.w3.org/TR/rdf12-turtle/)), so the same pattern would not find it. In both forms, it is the named graph that keeps the extraction apart from verified knowledge.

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

Review gets easier as the unit of provenance gets smaller than a whole document. Chen et al. (2026), discussed earlier, recorded provenance for each triple, and Graphiti keeps, for each fact edge, the list of episodes (conversations or document chunks) the fact came from. A human review queue works in practice only when the reviewer can see as far as "this relation came from the first sentence of note CL00023".

### Human verification: gains that shrink with real annotators

The most detailed comparison of ways to verify an extracted graph is Tsaneva et al. (WU Vienna, The Open University et al., 2025) ([Tsaneva et al., 2025](https://doi.org/10.1016/j.ipm.2025.104145)). The baseline is SCICERO, a pipeline that extracts the CS-KG graph from computer science papers. SCICERO judges uncertain triples with a fine-tuned transformer and discards triples that violate the domains and ranges of the domain ontology. It drops `<dbpedia, uses, core_nlp>` with the axiom "a Material cannot use a Method", for example, so the ontology works as a type checker.

The researchers tested nine workflows (numbered as in the paper) that split the work between people and LLMs to different degrees, in two experiments. Experiment A was a simulation over 3,600 triples in which gold annotations stood in for human verdicts, and in experiment B four PhD researchers actually judged 600 triples. In experiment A the SCICERO baseline had 75% precision, 79% recall and 77% F1.

- Verifying with an LLM alone (workflow 9, Claude Sonnet) dropped F1 to 71%.
- Workflow 5, in which an LLM rechecks SCICERO's verdicts and only the triples where the two disagree go to a person, did best at 82% F1. People reviewed fewer than 13% of all triples.

In experiment B, judged by real annotators (baseline recall 77%, F1 75%), workflow 2, in which a person reviews everything after SCICERO's filtering, saw recall fall from 77% to 42% and F1 to 56%. The authors attributed this to differences in annotator expertise. In experiment B, workflow 5 again scored highest at 79% F1 (Claude Sonnet), and workflow 8, the fully automatic version in which an LLM takes the person's place, also reached 79%. The authors conclude that workflow 8's results were inconsistent across models, and that the workflows with human review gave up no other metric even when their gains were small. So it is better to use an LLM as a second opinion beside another verifier and to spend people's time on the triples where the verdicts disagree.

### Temporal graphs: valid time and transaction time

Relations in insurance data change over time. Zep's Graphiti (arXiv, January 2025) keeps, for each fact edge, the period in which the fact was true (valid time, `valid_at` and `invalid_at`) separately from when the system recorded and retired it (transaction time, `created_at` and `expired_at`) ([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)). When a new edge contradicts an existing one, an LLM decides, and the old edge's `invalid_at` is set to the new edge's `valid_at` without deleting anything, so you can query both "the policies valid in January" and "the facts recorded in the system on February 15". Deciding what counts as a contradiction is the LLM's job, though, so a build-time boundary remains in the handling of time as well.

### A semantic layer for unstructured data

"Semantic layer for unstructured data" is used in two senses. The consultancy Enterprise Knowledge defines it as a framework that ties structured and unstructured data to business meaning through metadata, taxonomies, ontologies and knowledge graphs ([Enterprise Knowledge](https://enterprise-knowledge.com/what-is-a-semantic-layer-components-and-enterprise-applications/)). Vendors use the same name for a context graph that indexes document sources next to metric definitions. This post uses the first sense: linking documents' metadata and entities to identifiers in the existing ontology and catalog.

In the insurance example, this linking has two layers.

1. **Document metadata.** The header of an adjuster note has lines such as "계약: P00757" (policy) and "담당: AJ03" (adjuster in charge). Rules link these fields to `ins:Policy` and `ins:Adjuster` IRIs without an LLM, and the document itself is registered in the catalog with its source, document type and related claim IDs. The rules are deterministic, so there is no build-time boundary, but until a person reviews the rules and their output this is unverified extraction.
2. **Entities in the text.** This links the repair shop in a sentence such as "the tow driver … directed to Daesung Motors #7 (S07)" to `shop:S07` (entity linking). When the code sits next to the name, as in the example notes, rules make the link, and an LLM that matches against `repair_shop.shop_name` is used only for notes that give the name without a code. Real notes probably give only the name in many cases (an estimate).

The note path of Q2 is solved with this linking. Link the repair shop for each note, write the link to `claim_shop_link`, and run the Q2 query from the mapping path unchanged. With only `graph/mapped` given in `FROM`, the 47 claims recorded in the tables come back; adding `graph/extracted` returns 56 claims as an unranked set, with the 9 that existed only in notes, CL00023 among them, added (checked by materializing the two R2RML mappings above with morph-kgc and querying with `pyoxigraph`; whether `FROM` works on a virtual A-Box has to be checked per engine). Because those 9 are extracted facts, they come back marked as unverified results, with their source notes. To see each row's source graph, also give the two graphs as `FROM NAMED` and add a `GRAPH ?g` pattern. With `FROM` alone there are no named graphs, so `GRAPH ?g` matches no rows.

Extraction has no guarantee, as a mapping does, of covering every row, so completeness is measured separately by reconciliation with the source. In the example, the 184 claims with an empty `shop_id` matched the 184 notes linked to a repair shop, leaving 0 unlinked notes through the code rule alone. This reconciliation checks only link count, not link correctness: linking a note to the wrong shop still leaves 0 unlinked notes. In the synthetic example the notes carried the true shop codes, so the 9 added claims matched the gold list; real notes have no such gold list, so audit a sample and report both the count of unlinked notes and the audited link accuracy with the answer (just as Q4 reports label accuracy alongside its counts). Graph retrieval is for the links that can be made only by searching several documents without a code or an exact name. Once a person confirms a candidate, fill `claim.shop_id` in the source table, and from the next mapping run the link enters the verified graph.

### LinkedIn's ticket graph: 28.6% shorter resolution time

One case with effects measured in production is LinkedIn's customer support system (SIGIR 2024) ([Xu et al., 2024](https://arxiv.org/abs/2404.17723)). For each past issue ticket it builds a tree whose nodes are sections such as summary, description and priority (fixed fields parsed by rules, the rest by an LLM), and it links tickets through link fields such as "cloned from" and through embedding similarity. When a question comes in, it finds the related tickets, and an LLM writes Cypher to pull the answer out of the subgraph.

On a curated gold set, MRR (mean reciprocal rank, the reciprocal of the rank of the first correct answer averaged over questions) rose 77.6%, from 0.522 to 0.927, and in a production comparison that split the support team randomly in two, the median resolution time per issue fell 28.6%, from 7 hours to 5 hours. This is one company's internal A/B result, and the part that carried the field structure over by rules (close to a mapping) seems to have contributed to the gains (my interpretation).

## 6. Structured-data queries where the LLM chooses and the engine computes

In a structured-data query (path A), the LLM chooses concepts and paths on top of a semantic model that people designed and verified, and a deterministic engine handles the joins, the aggregation and the execution. The path splits into three approaches. The evidence column cites OBQC (a checker that tests queries against ontology rules), NaVQA (a method that lets the LLM write queries only with mapped elements), SPC (a metric-compilation design in which the LLM only picks names) and OntologyBench (a benchmark that measured the effect of a verified semantic model); this chapter covers them in turn.

| Approach | What the LLM writes | Check before execution | Query-time boundary and what is decided there | Main evidence |
|---|---|---|---|---|
| A-1 OBDA | The whole SPARQL query | None. The engine builds SQL from the ontology and the mappings, and a concept with no mapping comes back as an empty result | After the LLM finishes the query. A free-form query carrying join paths and filters | The virtualization-engine experiment in [Sequeda et al.(2023)](https://arxiv.org/abs/2311.07509) (SPARQL 54.2%, SQL from DDL alone 16.7%) |
| A-2 Ontology-based text-to-SQL and SPARQL | The whole SPARQL or SQL query | A deterministic checker that uses ontology rules. If it fails, the LLM rewrites the query | After the last rewrite that passes the check. A free-form query | OBQC (accuracy 72.55%), NaVQA |
| A-3 Metric compilation in a semantic layer | Metric, dimension and filter names | The compiler confirms that the names exist in the model and checks joins and grain (the unit one row stands for), and it refuses questions outside the model | After the names are picked, before SQL is generated. Names chosen from a governed list | dbt MetricFlow (design), SPC and OntologyBench (preprints; OntologyBench measures providing a semantic model as context, not compilation; see limits below) |

In A-1 the engine also generates the SQL, so the position of the boundary alone does not separate A-1 from A-3. The difference is how much the LLM decides at that point. In A-1 and A-2 the LLM writes a free-form query that includes join paths and filters; in A-3 it only picks from a governed list of names.

<a href="/assets/images/semantic-layer-vs-graph.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Three structured paths over the same insurance tables. In A-1 the LLM writes a free-form SPARQL query; in A-3 it picks metric and dimension names from a governed list, so the LLM does not decide the joins or the SQL. In MetricFlow, though, turning 'last quarter' into a date range is still left to the LLM. In A-2 a checker verifies the query before execution and the LLM rewrites it up to three times on failure, so the boundary sits after the last rewrite that passes the check">
  <img src="/assets/images/semantic-layer-vs-graph.png" alt="Flowchart of the three structured paths side by side. On the left, in A-1 OBDA, the LLM writes the SPARQL for Q2 as a free-form query, and after the query-time boundary the engine builds a claim self-join SQL through T-Box rewriting and R2RML unfolding; the dashed box next to it, A-2, adds a pre-execution check and up to three rewrites. On the right, in the A-3 semantic layer, the LLM picks the metric and dimension names for Q1 from a governed list and writes last quarter as the date range 2026-07-01 to 2026-09-30, and after the boundary the compiler builds SQL with the payment-claim join and the SUM aggregation. A red note says that because the LLM does not write SQL it does not decide joins, grain or aggregation, but it still writes the date range." />
</a>

### OBDA: a virtual knowledge graph that rewrites queries into SQL

OBDA keeps a knowledge graph built from mappings virtual. In the definition used by the NaVQA paper (Southeast University and others, IJCAI 2026), a virtual knowledge graph is a tuple of three components, an ontology $$\mathcal{T}$$, mappings $$\mathcal{M}$$ and a database schema $$\Sigma$$, written $$P = (\mathcal{T}, \mathcal{M}, \Sigma)$$; the A-Box exists only as the result of applying the mappings to the data, $$\mathcal{M}(D)$$, and is never stored ([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)). The answer to a query is the certain answer, that is, the tuples that are true in every model of the knowledge base.

The engine can compute this answer in SQL because of the first-order rewritability of DL-Lite. DL-Lite is a family of description logics that restricts the shape of axioms so that a query reflecting the ontology can be turned into a first-order query over the data alone, which means SQL. The PerfectRef algorithm of Calvanese et al. (Sapienza University of Rome and Free University of Bozen-Bolzano, Journal of Automated Reasoning, 2007) applies the T-Box inclusion axioms from right to left like rewriting rules to expand the query into a union of conjunctive queries (UCQ, multiple SELECT queries combined with UNION), then drops the T-Box and queries the data as an ordinary database ([Calvanese et al., 2007](https://doi.org/10.1007/s10817-007-9078-x)). OWL 2 QL is a profile based on $$\text{DL-Lite}_{\mathcal{R}}$$, the member of this family that also allows role inclusion axioms ([W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)). Since the mappings unfold the UCQ into SQL, the data stays in the source and every query reads the latest rows.

#### Rewritings that shrink when minimized

Domain and range axioms add queries during the rewriting step, but after minimization by query containment they often make the SQL smaller. Let us check this with `claimOf` (claim -> policy) and `heldBy` (policy -> customer) from the T-Box used to compare OWL and SHACL. $$\exists R$$ and $$R^{-}$$ mean what they meant when the DL notation was introduced.

| No. | Axiom | Meaning |
|---|---|---|
| I1 | $$\mathsf{AutoPolicy} \sqsubseteq \mathsf{Policy}$$ | An auto insurance policy is a policy |
| I2 | $$\exists \mathsf{claimOf}^{-} \sqsubseteq \mathsf{Policy}$$ | The range of claimOf is Policy |
| I3 | $$\exists \mathsf{claimOf} \sqsubseteq \mathsf{Claim}$$ | The domain of claimOf is Claim |
| I4 | $$\exists \mathsf{heldBy}^{-} \sqsubseteq \mathsf{Customer}$$ | The range of heldBy is Customer |
| I5 | $$\exists \mathsf{heldBy} \sqsubseteq \mathsf{Policy}$$ | The domain of heldBy is Policy |
| I6 | $$\mathsf{Policy} \sqsubseteq \exists \mathsf{heldBy}$$ | Every policy has a policyholder |

The mappings connect `Policy(x)` to `policy.policy_id`, `AutoPolicy(x)` to `policy` rows whose `product` is auto insurance, `claimOf(c, p)` to `claim(claim_id, policy_id)`, and `heldBy(p, u)` to `policy(policy_id, customer_id)`.

**Query A, "all policies".** Applying I1, I2 and I5 backwards to $$q(x) \leftarrow \mathsf{Policy}(x)$$ adds three queries: $$\mathsf{AutoPolicy}(x)$$, $$\mathsf{claimOf}(\ast, x)$$ and $$\mathsf{heldBy}(x, \ast)$$. An asterisk is a variable that appears nowhere else in the query. I6 only turns $$\mathsf{heldBy}(x, \ast)$$ back into $$\mathsf{Policy}(x)$$, so no new query appears and the rewriting stops. The unfolded SQL is a four-line UNION.

```sql
SELECT policy_id FROM policy                                         -- Policy(x)
UNION SELECT policy_id FROM policy WHERE product LIKE '%자동차보험%'   -- AutoPolicy(x) ('자동차보험' = auto insurance)
UNION SELECT policy_id FROM claim WHERE policy_id IS NOT NULL        -- claimOf(*, x)
UNION SELECT policy_id FROM policy WHERE customer_id IS NOT NULL;    -- heldBy(x, *)
```

The second and fourth lines are contained in the first, but the third is not. If a claim refers to a policy number that has no row in the `policy` master table, range axiom I2 makes that number a policy as well, and that is a certain answer. A common quality problem, missing master data, shows up in the query result this way.

<a href="/assets/images/perfectref-tree.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: The rewriting tree for query A. Applying axioms I1, I2 and I5 backwards to the atom Policy(x) produces new atoms, and I6 leads back to Policy(x), so the rewriting stops. The four atoms become the four lines of the UNION SQL. The figure's product = 'AUTO' is shorthand for the condition product LIKE '%자동차보험%' in the SQL in the text">
  <img src="/assets/images/perfectref-tree.png" alt="Rewriting tree in which the root atom Policy(x) branches by I1, I2 and I5 into AutoPolicy(x), claimOf(*, x) and heldBy(x, *), and applying I6 to heldBy(x, *) returns to Policy(x) and stops. Below it is the SQL that combines four SELECT lines, one per atom, with UNION, marked to show that after minimization only the first line, which reads the policy table, and the third line, which reads the claim table, remain." />
</a>

PerfectRef's output is not guaranteed to be minimal (Calvanese et al. say so as well). For "policies that have a claim", $$q(x) \leftarrow \mathsf{Policy}(x), \mathsf{claimOf}(y, x), \mathsf{Claim}(y)$$, PerfectRef expands the query into a union of many conjunctive queries, but I2 and I3 make the atoms on either side follow from $$\mathsf{claimOf}(y, x)$$, so minimization reduces it to one line, `SELECT DISTINCT policy_id FROM claim WHERE policy_id IS NOT NULL`. An engine that skips minimization sends the UNION as is, with unnecessary joins attached. Some cases do not shrink even with minimization: for OWL 2 QL there is a proven lower bound, with queries and ontologies for which every UCQ rewriting is exponentially longer than the original query ([Exponential Lower Bounds and Separation for Query Rewriting](https://arxiv.org/abs/1202.4193); [The Price of Query Rewriting in Ontology-Based Data Access](https://doi.org/10.1016/j.artint.2014.04.004)). Ontop avoids the blowup caused by hierarchies with T-mappings, which fold the class and property hierarchies into the mappings in advance, and in the authors' experiments the rewriting of real queries was a union of at most two conjunctive queries ([Ontology-Based Data Access: Ontop of Databases](https://doi.org/10.1007/978-3-642-41335-3_35)). Either way, what grows is the length of the SQL; the data complexity (how cost scales with data size) stays the same. Giving roles a domain and a range lets minimization remove type atoms.

#### Axioms that break rewriting

This property holds only inside OWL 2 QL. OWL 2 QL does not allow transitive properties (for example `subsidiaryOf` for corporate customers), and adding `owl:sameAs` removes first-order rewritability ([Artale et al., 2009](https://arxiv.org/abs/1401.3487), [W3C OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/)). Ontop also supports only RDFS and OWL 2 QL ontologies ([Ontop](https://ontop-vkg.org/guide/)). If you need such axioms, add a recursive CTE (a common table expression written with SQL's `WITH RECURSIVE`) or materialization; keep richer axioms in OWL 2 DL and reason over them separately; or move conditions that need a closed-world check to SHACL.

#### Unfolding Q2 into a single SQL query

Feeding the SPARQL for Q2, written over the mapped graph, into OBDA works on the same principle. If the T-Box has $$\exists \mathsf{repairedAt} \sqsubseteq \mathsf{Claim}$$ (the domain of the repair-shop intake is a claim), the atom `?other a ins:Claim` follows from `?other ins:repairedAt ?shop` and drops out during minimization. Unfolding the remaining pattern with R2RML gives a self-join of the `claim` table. Below is hand-written SQL that produces the same result; it is not actual Ontop output.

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

In an SQL equality join, `NULL = 'S07'` evaluates to UNKNOWN and does not pass the join condition, so claims with an empty `shop_id` drop out here too. This is the same limit as the claims whose repair shop appeared only in a memo and were invisible in the mapped graph, and this path does not even say that such claims exist. If the links extracted from memos go into a table such as `claim_shop_link(claim_id, shop_id, note_id, run_id)` and an R2RML graph map maps them to `graph/extracted`, the same A-1 query with `FROM NAMED` and `GRAPH ?g` also returns the claims extracted from memos as candidates with their source graph attached (the materialized form is covered in "Fact-level provenance: named graphs and triple terms").

SQL's three-valued logic also diverges from certain answers: a single NULL in a subquery makes a `NOT IN` query return an empty result, and a query can return rows where there is no certain answer ([SQL's Three-Valued Logic and Certain Answers](https://doi.org/10.4230/LIPIcs.ICDT.2015.1)). Before unfolding a query with negation, check which columns contain NULLs.

### Ontology-based text-to-SQL and SPARQL: the LLM writes, rules check

In A-2 a deterministic checker filters the SPARQL or SQL that the LLM writes after looking at the ontology or the schema. The checker catches some errors after the LLM finishes the query and before it runs.

#### OBQC: type-checking queries with an ontology

Allemang & Sequeda (data.world AI Lab, 2024) added a query checker, OBQC (Ontology-based Query Check), and an LLM repair loop to the property and casualty insurance benchmark of Sequeda et al. ([Allemang & Sequeda, 2024](https://arxiv.org/abs/2405.11706)). The checker does not use an LLM. It puts the basic graph pattern (BGP) of the generated SPARQL into a named graph together with the ontology and runs part of the RDFS semantics as eight SPARQL rules.

| Rule | What it checks | Share of repairs |
|---|---|---|
| Domain | Is the subject of a property a subclass of its domain? | 4.69% |
| Range | Is the object of a property a subclass of its range? | 0.43% |
| Double Domain | Are the domains of two triples that share a subject compatible? | 37.47% |
| Double Range | Are the ranges of two triples that share an object compatible? | 0.06% |
| Domain Range | When the object of one triple is the subject of the next, do the range and the domain match? | 22.78% |
| Incorrect Property | Is the property declared in the ontology? | 4.26% |
| IRI Output | Is the selected variable an IRI rather than a human-readable value? | 18.40% |
| Subject Output | Is the selected variable the subject (an IRI) of a triple? | 11.91% |

A typical error is the LLM attaching a claim directly to the policy (`Policy`), as its background knowledge suggests. In this ontology a claim attaches to the policy's coverage detail (`PolicyCoverageDetail`), so the range rule catches it.

A query that fails the check goes back to the LLM with the violations it found and is revised up to three times; if it still fails, it is not executed and the system returns "I don't know" (the 72.55% accuracy is the value after this loop). Since the LLM's rewrite decides which query runs, the query-time boundary sits after the last rewrite that passes the check. A query that passes the check but has a wrong filter or aggregation runs as is, and the SELECT-side rules look only at whether the output is an IRI.

The checker carries one hidden assumption. The authors state that they treat classes not declared as subclasses of one another as disjoint, which OWL's open-world assumption does not allow. In the T-Box of the insurance example, `ins:Adjuster` and `ins:Customer` are not declared disjoint, so they can refer to the same person (an adjuster who insures their own car with this company). OBQC treats a query that uses one variable as both classes as an error and makes the LLM fix it. The published checker is a set of RDFS rules that look only at subclass relations and does not read disjointness declarations such as `owl:AllDisjointClasses`, so declaring disjointness in the T-Box does not change the result. For the declaration to matter, the checker has to be changed to use only declared disjointness; if it is used as is, expect false positives on class pairs that are not disjoint.

#### Silent failure: empty results from unmapped concepts

NaVQA calls a SPARQL query that is syntactically correct but uses an unmapped ontology element and returns an empty result a silent failure ([Xiao et al., 2026](https://www.ijcai.org/proceedings/2026/455)). In a working ontology that reuses a standard ontology, only some elements are mapped; the LLM picks an unmapped element that is semantically plausible, and the user reads the empty result as "there is no such claim". The LLM that writes the query cannot see the database or the triples, so it cannot tell whether an empty result comes from a wrong query or from a missing mapping.

NaVQA builds an "active ontology" in advance, starting from the mapped classes and properties and adding superclasses, superproperties and domain and range classes until a fixpoint, and the LLM expands a subgraph and writes SPARQL only on top of it.

The results by hop count show the size of this failure. With the baseline SPARQLGEN (a method that retrieves the ontology elements relevant to the question and writes SPARQL with a one-shot prompt), silent failures rose to 7% for 1-hop queries, 38% for 2-hop and 60% for 3 hops or more, while NaVQA stayed at 1%, 3% and 6%. Non-empty results can also be wrong. The F1 averaged over three datasets and all hop counts was 52.94% for NaVQA with GPT-5, and 31.07% for CoT-SPARQL, which gives the model the whole ontology and has it write SPARQL with a chain-of-thought prompt.

#### The starting line: names, keys and schema linking

A-2's accuracy depends heavily on how well the source schema is organized. In SNAILS (UC San Diego, SIGMOD 2025), for schemas whose identifiers are hard for a non-expert to interpret, replacing the identifiers with views that use natural names raised accuracy ([Luoma & Kumar, 2025](https://doi.org/10.1145/3709727)). Which tables, keys and columns to use is also part of the starting line. In BEAVER, giving the tables, join keys and columns together as gold hints doubled ReFoRCE's accuracy averaged over models, from 9.5% to 18.9% ([BEAVER v3, 2026](https://arxiv.org/abs/2409.02038)). That result comes from the three hints together, so it cannot be read as the effect of declaring keys alone.

Adding column descriptions written by an LLM also raises accuracy. In the BIRD dev-set experiment of Wretblad et al. (Linköping University, 2024), GPT-4o's execution accuracy was 0.3013 with no descriptions and 0.3678 with column descriptions written by Qwen2 72B ([Wretblad et al., 2024](https://arxiv.org/abs/2408.04691)). For columns whose meaning cannot be inferred from the schema and the data, however, every model's descriptions got much worse. The authors suggest leaving columns with a clear meaning to the LLM and having domain experts write the ambiguous ones themselves.

The step before the LLM writes a query is schema linking. It is the subtask of connecting the words in the question to tables, columns and values, and if it goes wrong, all the SQL after it is wrong. Of the 275 failure cases in BEAVER, 35.2% were errors at this step. Schema linking is also an LLM judgment, so it sits before the query-time boundary. A semantic layer narrows this step to picking from a governed list of names.

### Semantic layer: metric compilation that takes over joins and aggregation

A semantic layer declares metrics (aggregation rules), dimensions (what you group and filter by), entities (business objects that serve as join keys) and the joins between them on top of warehouse tables. The LLM picks only the names of metrics, dimensions and filters, and the engine deterministically compiles SQL in the right dialect.

Based on official documentation checked on 2026-12-14, products can be grouped into three categories by where they declare joins and metrics.

| Approach | Where joins and metrics are declared | What the LLM picks | Limit |
|---|---|---|---|
| Metric-centric: [dbt MetricFlow](https://docs.getdbt.com/docs/build/join-logic) | Entities and metrics in semantic models. The engine finds the join path by entity key for each request | Metric, dimension and filter names | Joins go up to two hops |
| Model-centric: [LookML](https://cloud.google.com/looker/docs/what-is-lookml), [Cube](https://cube.dev/docs/product/data-modeling/overview) | Joins written in advance in model files or cubes. Explores or views set what is exposed | Fields inside an explore or view | Combinations outside the predefined explores and views cannot be asked |
| Built into the warehouse: [Snowflake semantic views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) | A schema-level object holding logical tables, relationships, facts, dimensions and metrics | Metrics and dimensions used in a SELECT statement | The definitions live only in that warehouse |

The agent gets these names through an API or MCP tools (checked 2026-12-14). The dbt MCP server lists metrics and dimensions with `list_metrics` and `get_dimensions`, runs a query on the chosen names with `query_metrics`, and with `get_metrics_compiled_sql` returns only the compiled SQL without running it ([dbt MCP tool list](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools)). Keeping the compiled SQL lets you rerun an agent's answer later.

#### Pinning Q1 to one metric

Here Q1 ("total claim payments by region last quarter") is defined the dbt MetricFlow way. The syntax follows the dbt v1.12 documentation; it has not been verified by running it.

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
        label: 지급 보험금 합계  # total claims paid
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

The agent picks `total_paid_amount`, `claim__loss_region` and `metric_time` at quarter granularity, and the engine builds the join from `payment` to `claim` and the `SUM`. MetricFlow, however, takes the period as ISO 8601 timestamps (`--start-time`, `--end-time`) or as a where expression such as {% raw %}`{{ TimeDimension('metric_time', 'quarter') }} >= '2026-07-01'`{% endraw %}, so converting "last quarter" into a date range is done by the LLM ([dbt, MetricFlow commands](https://docs.getdbt.com/docs/build/metricflow-commands)). Only in a product like Cube, where the engine turns a relative period such as `last quarter` into dates, does this decision also shrink to picking a name ([Cube, REST API query format](https://cube.dev/docs/product/apis-integrations/rest-api/query-format)). As of December 14, 2026, last quarter is Q3 2026, and the resulting SQL, trimmed, looks like this.

```sql
SELECT DATE_TRUNC('quarter', p.paid_date) AS metric_time__quarter,
       c.loss_region                       AS claim__loss_region,
       SUM(p.paid_amount)                  AS total_paid_amount
FROM payment p
LEFT JOIN claim c ON p.claim_id = c.claim_id
WHERE p.paid_date >= DATE '2026-07-01' AND p.paid_date < DATE '2026-10-01'
GROUP BY 1, 2;
```

This model has only one region dimension, the loss region (`claim__loss_region`), so the LLM has no room to read "region" as the customer's region of residence (`customer.region`). Defining it as the customer's region would take three steps, from `payment` to `claim`, `policy` and `customer`, and MetricFlow "can join up to three tables, supporting multi-hop joins with a limit of two hops", so it does not support this path directly ([dbt](https://docs.getdbt.com/docs/build/join-logic)). The workaround is a model that attaches the customer's region to `claim` in advance, but then choosing between the two region dimensions becomes the LLM's judgment again. A semantic layer does not answer questions that are not in the model. In the 2026 dbt experiment cited by the SPC paper, the semantic layer likewise answered only questions within the model's scope ("not those outside its modeled scope", [SPC, 2026](https://arxiv.org/abs/2608.16663)).

#### Grain and two traps

Grain is what one row of a table stands for. `policy` has one row per policy, `payment` one row per payment. If you join along a one-to-many relationship and then sum a value from the table on the one side, the total is inflated by the number of times the row was duplicated; this is called a fan trap. In the example data, policy P00003 has an annual premium of 1,200,000 won and two claims (CL00710, CL00846) with one payment each. Compare two SQL queries that compute the premium and the paid amount per policy at once.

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

The figure below shows how the rows for P00003 differ between the two queries.

<a href="/assets/images/semantic-layer-fan-trap.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: The fan trap and its fix. In the naive join, the single row for policy P00003 is joined to two payment rows, so the premium of 1,200,000 is added twice; aligning the grain with a spine and a satellite CTE gives the correct premium of 1,200,000 and paid amount of 10,023,366">
  <img src="/assets/images/semantic-layer-fan-trap.png" alt="Two-column comparison. On the left, in the naive join, the single row for policy P00003 is joined through two claims to two payment rows, is duplicated into two rows, and shows a premium total of 2,400,000. On the right, in the grain-safe query, the paid amount of 10,023,366, first summed per policy, is attached to a spine with one row per policy, so there stays a single row." />
</a>

A spine is a base table that keeps only one row per output group, and the premium, whose grain matches the policy, is read straight from the spine. A satellite CTE first aggregates a metric at a different grain (the paid amount) to one row per grouping key, so attaching it to the spine adds no rows.

There is one more trap. On a path where two one-to-many relationships meet at one table, asking for metrics from both "many" tables together multiplies the rows of the two sides; the SAP BusinessObjects Universe Design Tool documentation calls this a chasm trap ([SAP BusinessObjects, Universe Design Tool User Guide: What is a chasm trap?](https://help.sap.com/docs/SAP_BUSINESSOBJECTS_BUSINESS_INTELLIGENCE_PLATFORM/512fca6758c4495bb6a50fe3e1e4b892/465041646e041014910aba7db0e91070.html)). `claim` has a `coverage_id`, so linking a claim directly to its own coverage avoids this trap. It appears when you join through `policy`, as in `claim ⋈ policy ⋈ coverage`, to get the claim amounts and the coverage limits per policy together. If one policy has two claims and three coverages, six rows are produced, and each claim amount is added three times and each coverage limit twice. A separate satellite CTE per metric blocks both traps the same way.

Metrics themselves also have a range over which they can be summed. The Kimball Group divides measures into additive (summable across all dimensions), semi-additive (not summable across some dimensions, such as time) and non-additive (not summable across any dimension, such as ratios) ([Kimball Group](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/additive-semi-additive-non-additive-fact/)). The paid amount is additive, a month-end reserve balance (not in the example tables) is semi-additive, and the loss ratio (paid amount ÷ premium) is non-additive. Summing lower-level aggregates into a higher-level one also requires the classification to be disjoint and complete (summarizability, [Lenz & Shoshani, 1997](https://doi.org/10.1109/SSDM.1997.621175)), so if one claim is classified under two fraud schemes, the sum of the per-scheme counts exceeds the total count.

#### SPC: a planner that cannot write tables or joins

"Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL" (SPC, a single author with no stated affiliation, arXiv, August 2026) is the design that applies metric compilation most thoroughly, and it targets wrong-but-executed answers ([SPC, 2026](https://arxiv.org/abs/2608.16663)). The only values the LLM planner can put in a plan are the concept and metric names retrieved for that question and the handles of paths that the engine has enumerated in advance from declared edges. In the paper's words, the planner "cannot name a table, column, join predicate, role predicate, or SQL fragment". The compiler looks at the fan-out declared on each edge (how many rows one row becomes when joined over that edge). It aggregates metrics at a different grain separately in satellite CTEs, as in the P00003 example, and refuses when it cannot.

The evaluation used 38 comparison items from the ACME insurance benchmark that dbt used in its 2026 experiment (dbt's port of the Sequeda benchmark). Running each item three times with gpt-5.6-luna, SPC got 37 items (97.4%) right in all three runs, and the baseline that writes SQL from DDL alone got 21 (55.3%). Of the 114 runs, executed-but-wrong answers numbered 0 for SPC and 29 for the baseline.

The author states the limits directly. The result is a whole-system comparison, and SPC receives governed semantic artifacts that the baseline did not, so the gain cannot be attributed to compilation alone ("not a causal claim that compilation alone produced the gain, because SPC receives governed semantic artifacts that the DDL baseline does not"). The compiler was also built while looking at this benchmark, 6 items were removed after looking at the outputs, and from the public snapshot alone it is "not currently reproducible end to end". In this design the cost moves to development time, into modeling and building the compiler.

#### OntologyBench: the effect of a verified semantic layer

OntologyBench (HKUST and Hong Kong Baptist University, preprint, December 2026) is a benchmark that measured whether semantic models built by LLMs help analysis agents ([OntologyBench, 2026](https://arxiv.org/abs/2612.10226)). The "ontology" here is not an OWL T-Box but three YAML files (a semantic layer with keys, grain, joins and metrics; a mapping layer; and a concept layer) written in Apache Ossie (formerly Open Semantic Interchange, which entered the Apache Incubator in July 2026), an open specification for moving semantic layer definitions between tools ([Apache Ossie](https://ossie.apache.org/updates/ossie-enters-apache-incubator/)). So this result is evidence about semantic layers more than about OWL.

The design: five solver agents built on Codex and Claude Code answered 311 analysis questions over 109 data units under three conditions, with only the raw files, with a gold model verified by people, and with a model they built themselves. The gold model was made by people reviewing Claude Code's drafts, and they fixed or discarded 34.3% of the items they reviewed.

The results differed sharply between the two conditions. The gold model raised every solver agent's accuracy by 8.2 to 13.2 points, but self-built models never produced a statistically significant improvement. Models with join precision below 0.80 actually lowered accuracy. The solver agents followed plausible but wrong joins and got wrong the problems they had solved with the raw files alone (negative transfer), and more than a third of the gap to the gold model came from this.

Note, though, that the solver agents are coding agents that explore the files directly and find the schema on their own, so the conditions differ from using a semantic layer in which the LLM only picks names. It is also a preprint that has not been peer reviewed.

#### The name choice still left to the LLM

What a semantic layer handles in place of the LLM is the joins and the aggregation; choosing among overlapping names still remains. Add the model that attaches the customer's region, and both the loss region (`claim__loss_region`) and the customer-region dimension fit "by region". MetricFlow ties a dimension to its model's primary entity and distinguishes names with a prefix such as `claim__` ([dbt, Dimensions](https://docs.getdbt.com/docs/build/dimensions)). The LLM still chooses which one the question's "region" means. SPC also leaves it to the planner to pick one when several allowed paths remain ("the planner retains only the semantic decision of selecting among those returned alternatives").

The more of this judgment you write into the definitions, the less of it remains. Rumiantsau & Fokeev of Cube (2026) reported that giving three models a 4KB document of interpretation rules along with the schema, such as whether "region" means the customer's region or the store's and whether "last quarter" counts from today or from the last date in the data, raised their accuracy by 17 to 23 percentage points ([Rumiantsau & Fokeev, 2026](https://arxiv.org/abs/2604.25149)). It was an experiment in which the LLM wrote SQL directly, measured by a vendor on a single dataset of 100 questions. In a semantic layer, the same rules go into the dimensions' `description` and `label`, and the non-default option gets a name that is distinguishable on sight.

The judgment that remains is evaluated separately. Keep a name-selection test set that records, for each question, the expected metric, dimension and period and the expected behavior (execute, ask back, refuse), and score the chosen names separately from the execution results. The benchmark in GROUND (Cox Automotive, 2026) records `required_metric`, `required_dimension`, `time_scope` and `expected_behavior` for each item ([Pillai, 2026](https://arxiv.org/abs/2608.26157)). On the paper's 40 adversarial items, refusing an undefined metric or asking back on an ambiguous question was enforced only by the prompt, with no checker, and even Claude Opus 4.8 asked back or refused correctly at a rate of only 0.86. The same model made up a year-over-year change metric that is not in the definitions in all three runs. When a metric's name or definition changes, rerun this test set; the owner item under semantic model verification decides who approves the changed definition.

#### Semantic model verification

A semantic model with a wrong join or metric definition produces the same wrong number every time. Just as an ontology has release gates, a semantic model needs checks that run on every change; with dbt as the example, there are four.

- **Configuration validation.** MetricFlow has three built-in validations: parsing, semantic and data platform. Semantic validation checks rules such as whether each semantic model has exactly one primary entity and whether metric names are unique, and data platform validation confirms in the warehouse that the defined columns and tables exist and that the generated SQL runs. They run with `dbt sl validate` (`mf validate-configs` in open source) and can go into CI ([dbt, Validations](https://docs.getdbt.com/docs/build/validation)).
- **Data tests.** A dbt data test is a SELECT statement that finds rows that violate a condition, and it passes when no row comes back. The built-in `unique`, `not_null`, `accepted_values` and `relationships` protect grain and join keys ([dbt, Data tests](https://docs.getdbt.com/docs/build/data-tests)). In the example, putting `unique` on `claim.claim_id` tests the assumption that the join from `payment` to `claim` does not multiply payment rows, and putting `relationships` on `payment.claim_id` exposes payments that point to claims that do not exist.
- **Reconciliation with financial figures.** Keep a singular test that compares quarterly `total_paid_amount` with the claim payments in finance's closed books and returns the quarters outside the tolerance. When moving the definitions to another tool, run the same query on both sides and compare. In Snowflake's guide (a preview feature, as of OSI 0.1.1), a TPC-H model bound directly to physical tables lost all four relationships when exported to dbt MetricFlow and imported back because the entity names did not match, and all of them survived when the model was bound on top of interface views with matching key names ([Snowflake, Getting Started with Apache OSI](https://www.snowflake.com/en/developers/guides/getting-started-with-apache-osi)).
- **Owner.** A dbt group bundles models and metrics and must have an owner (a name or an email) ([dbt, Groups](https://docs.getdbt.com/docs/build/groups)). With an owner set for each metric, it is clear who approves a PR that changes the definition of total claim payments (`total_paid_amount`, labeled "지급 보험금 합계"). This corresponds to the human gate for the ontology.

Even within path A, the computational model (`total_paid_amount` sums only existing rows) and the conceptual model (OBDA uses the range axiom to return policy IDs missing from the master table and answers unmapped concepts with an empty result) reflect the closed-world versus open-world divide directly.

### Five mechanisms that protect accuracy

Across the three approaches, five mechanisms protect accuracy. A-1 and A-2 lack some of them, and the work a missing mechanism would do is left to the LLM's judgment.

| Mechanism | A-1 OBDA | A-2 text-to-SQL and SPARQL | A-3 semantic layer |
|---|---|---|---|
| Joins come from the model | The mappings turn properties into joins. The LLM writes which properties to connect | With SPARQL the same as A-1; with SQL the LLM writes the joins | Entity declarations (MetricFlow), declared edges (SPC) |
| Metrics compiled, not generated | None | None | Each definition lives in one place only |
| Runs on every row in the source store | Yes | Yes | Yes |
| Check before execution | None | OBQC's domain and range rules | Configuration validation, SPC's static checker |
| Refuses when it cannot answer | None | OBQC's "I don't know" | Errors for questions outside the model's scope, SPC's refusal |

Refusal stops executed-but-wrong answers from going out, so evaluation should count correct answers, wrong answers and refusals separately. How far AWS components implement these five mechanisms—and where gaps remain—is checked against official documentation and pinned source commits in [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean).

The five mechanisms work only when the semantic model has been verified, and that verification is the job of gates such as semantic model verification.

## 7. Four GraphRAG methods, told apart by the index they precompute

Microsoft GraphRAG, LightRAG, HippoRAG and RAPTOR all use an LLM to build an index from documents ahead of time and draw on it at query time. All four indexes are unverified extractions made by an LLM, so there is no guarantee that rebuilding one yields the same index. In graph retrieval the answer the LLM writes is itself the final result, so in all four methods the query-time boundary sits after the answer is written. What differs between them is what they build in advance and how many judgments the LLM makes during retrieval. These two things set the scope and cost of retrieval for a single query, and with them the question types each method fits.

Microsoft GraphRAG's global search fits an overall summary of a large corpus; HippoRAG 2 fits finding candidates for relationships that can only be reached across several documents; LightRAG fits a frequently updated corpus where specific questions and thematic questions are mixed; and RAPTOR fits a single long document where questions ask about details and the overall flow together. None of the four fits aggregation questions. This judgment is reasoned from the structure of the methods; the four methods were not actually run on the insurance example to compare them. How they apply to Q2 and Q4 of the insurance example is covered at the end of the chapter.

In this post, GraphRAG means any RAG that gets its retrieval units or retrieval paths from a graph. RAPTOR uses a tree rather than a graph, but it is covered here because it is also an index summarized in advance. Methods not covered here can be found in two surveys. [Peng et al. (Peking University, Zhejiang University, Ant Group, 2024)](https://arxiv.org/abs/2408.08921) organize GraphRAG into three stages: graph indexing, graph-guided retrieval and graph-enhanced generation. [Han et al. (Michigan State University and others, 2025)](https://arxiv.org/abs/2501.00309) organize it into five components: query processor, retriever, organizer, generator and data source.

### Community reports in Microsoft GraphRAG

Microsoft GraphRAG ([Edge et al., Microsoft Research, 2024](https://arxiv.org/abs/2404.16130)) writes an LLM report for every community at indexing time so that it can answer global questions such as "What are the main themes in this dataset?". Summarizing the full source text with map-reduce (making a partial answer for each piece and then combining them) means reading every source token for every question, and vector search fetches only some of the pieces. Community reports compress the source level by level in advance, so at query time only the reports need to be read. The repository has been in maintenance mode since August 2026 and takes no new features ([Microsoft GraphRAG README](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md)).

<a href="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Indexing (left, purple) and query-time (right, green) pipeline of Microsoft GraphRAG. Entities, relations and hierarchical community summaries are built at indexing time; query time runs query-focused summarization over the precomputed community summaries">
  <img src="/assets/2025-01-17-from-local-to-global-a-graph-rag-approach-to-query-focused-summarization/0.png" alt="Microsoft GraphRAG Figure 1 pipeline diagram. Indexing Time goes from Source Documents through Text Chunks, Element Instances, Element Summaries and community detection to Graph Communities and Community Summaries. Query Time runs query-focused summarization from Community Summaries to Community Answers and Global Answer." />
</a>

*Figure: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) (2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

#### Indexing from extraction to reports

1. Split the documents into text units (TextUnit). The paper's experiments used 600 tokens with a 100-token overlap, and GPT-4 extracted almost twice as many entity references from 600-token chunks as from 2,400-token chunks.
2. For each chunk, the LLM extracts entities (name, type, description) and relationships (source, target, description, strength) in one prompt.
3. Gleaning extracts what was missed. The LLM is asked yes or no whether it missed any entities, and if "yes" it continues the extraction.
4. Entities with the same name and type are merged into one. This is exact string matching, the simplest form of entity resolution. The number of times the same relationship appears becomes the edge weight.
5. For each entity and relationship, the LLM summarizes the collected list of descriptions into one.
6. Hierarchical Leiden (a community-detection algorithm that finds densely connected node clusters) finds sub-communities recursively. Each level is a partition that covers everything without overlap. The paper calls these levels C0 to C3. C0 is the root level with the fewest communities, and C3 is the most finely divided level.
7. For each community, the LLM writes a report, starting from the lower levels. For an upper-level report, when the element summaries exceed the token limit, the reports of its sub-communities are used instead. A report contains a title, a summary, an impact rating from 0 to 10 and detailed findings.
8. Entity descriptions, text units and reports are embedded.

#### Global, local and DRIFT search

Global search is the paper's method. It picks one level, shuffles the community reports at that level at random and divides them into batches of a fixed token size. The shuffle keeps relevant information from being concentrated in one batch and cut off. In the map step, the LLM produces an intermediate answer and a helpfulness score from 0 to 100 for each batch, and answers scoring 0 are discarded. In the reduce step, the remaining intermediate answers are filled in descending order of score up to the token limit, and the final answer is written. Because the map-step LLM decides what goes on to reduce, the LLM makes as many judgments during retrieval as there are batches.

The number of map calls is proportional to the volume of reports at the chosen level, so the choice of level sets the cost. On the paper's Podcast corpus (about 1 million tokens), the context tokens for one query were 26,657 at C0 and 746,100 at C3, against 1,014,611 for map-reduce over the full source. Divided simply into 8,000-token batches, C0 takes 4 map calls and C3 takes 94.

Local search starts from entities. It compares the query with the entity description embeddings to pick the top entities, expands from them to text units, community reports, neighboring entities and relationships, and then trims the result to a fixed context size. Retrieval runs deterministically, using only embedding comparison and graph traversal, so the LLM is called only once, to write the answer.

DRIFT search ([Microsoft Research's introduction to DRIFT](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/), 2024) uses community reports to make a first answer and follow-up questions, repeats local search for each follow-up question and combines the results. So it has far more LLM judgments and calls during retrieval than local search.

#### Variants that cut query cost

Dynamic community selection (November 2024) puts a filtering step in front of global search ([Microsoft Research's introduction to dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/)). Starting from the root level, the LLM rates each report's relevance from 0 to 5, and irrelevant reports are dropped along with their sub-communities. On 50 global questions over AP news articles, cost fell by 77% compared with global search fixed at level 1 (C1), and the win rates for comprehensiveness, diversity and empowerment were similar at 49.5%, 46.0% and 48.0%. The filtering judgment is also made by the LLM, so it is still the LLM that decides which reports enter the retrieval result.

LazyGraphRAG (November 2024) moves the cost from indexing to querying ([Microsoft Research's introduction to LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)). Indexing builds a noun-phrase co-occurrence graph and hierarchical communities without an LLM, so there is no build-time boundary; at query time the LLM checks relevance within a budget, descends into sub-communities and answers with map-reduce. Microsoft claims, on the basis of LLM judge win rates, that it delivers similar quality on global questions at a much lower query cost, but as of 2026-12-14 it has not been released as open source and cannot be reproduced ([GraphRAG issue #1512](https://github.com/microsoft/graphrag/issues/1512)).

#### Evaluation: questions without fact lookup

The paper's evaluation corpora are Podcast (about 1 million tokens) and News (the MultiHop-RAG corpus, about 1.7 million tokens). The questions are 125 per dataset, generated by an LLM that was told from the start to make questions that need no low-level fact retrieval. With no reference answers, an LLM judge compared pairs of answers and scored comprehensiveness, diversity, empowerment and, as a control criterion, directness. Global search beat vector RAG on comprehensiveness with win rates of 72-83% (Podcast) and 72-80% (News), while vector RAG scored highest on directness in every comparison. Against map-reduce over the source text, the middle- and lower-level reports came out slightly ahead on LLM-judged win rate for comprehensiveness, at 57% (Podcast) and 64% (News), but showed no significant difference on claim-based metrics (which split answers into atomic factual statements, or claims, to compare them). C0 used over 97% fewer context tokens. The advantage of global search lies mainly in being cheaper than reading all of the source text, and its small quality gain showed up only in LLM judgments.

### LightRAG's two-level keyword retrieval

LightRAG ([HKU, BUPT, 2024](https://arxiv.org/abs/2410.05779)) builds no communities. The community structure has to be recomputed every time documents are added, and global search calls the LLM hundreds of times to read hundreds of reports (the comparison on the Legal data in the LightRAG paper). LightRAG attaches retrieval keys and values to the entities and relationships themselves and looks them up directly with keywords taken from the question.

<a href="/assets/images/lightrag-architecture.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Official LightRAG architecture (Figure 1). On the left, graph-based text indexing extracts entities and relations with LLM key-value profiling and deduplication; on the right, dual-level retrieval matches low-level and high-level keys against entities, relations and source chunks">
  <img src="/assets/images/lightrag-architecture.png" alt="LightRAG Figure 1 architecture diagram. Left: Graph-based Text Indexing runs Deduplication, LLM Profiling and Entity & Rel Extraction to produce an Index Graph with key-value profiles for entities and relationships. Right: Dual-level Retrieval Paradigm uses Query + LLM to extract Low-level Keys and High-level Keys, retrieving Entities, Relations and Original Text to form the final context." />
</a>

*Figure: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) (2024), Figure 1 ([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)). [MIT License](https://github.com/HKUDS/LightRAG/blob/main/LICENSE).*

Indexing has three steps: for each chunk the LLM extracts entities and relationships, the LLM builds a key-value profile for each entity and relationship, and identical entities and relationships are merged. An entity's key is its name alone, while a relationship gets several keys, including the high-level keywords assigned by the extraction prompt. Entities, relationships and chunks each go into a vector store.

At query time, one LLM call extracts low-level keywords (specific entities) and high-level keywords (themes) from the question. Low-level keywords are matched against entity vectors and high-level keywords against relationship vectors to find nodes and edges, and the result is expanded to the 1-hop neighbors of the found nodes and of both endpoints of the found edges. These profiles and source excerpts are concatenated, and the LLM answers once. The only LLM judgment during retrieval is the single keyword extraction; the retrieval after it is deterministic.

The advantage the LightRAG paper stresses most is incremental update. New documents are indexed with the same steps and the union of the node sets and edge sets is taken, so nothing is recomputed in full. However, when descriptions pile up on one entity or relationship, the LLM re-summarizes and merges them ([LightRAG merge code](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py)). Each time a document is added, the descriptions of knowledge that was already indexed also change stochastically, so there is no guarantee that adding the same documents in the same order again yields the same graph.

The evaluation used 125 generated global questions for each of four UltraDomain sets: Agriculture, CS, Legal and Mix. With no reference answers, GPT-4o-mini both generated the answers and judged them. The overall win rates against Microsoft GraphRAG were 54.8%, 52.0%, 52.8% and 49.6%, close to a draw, and LightRAG lost on Mix.

### PPR passage ranking in HippoRAG 1 and 2

In multi-hop questions, the evidence passage for the second step does not resemble the question, so vector search rarely catches it. Doing it the IRCoT way (alternating retrieval and step-by-step reasoning, with the LLM choosing the next search query) means calling the LLM many times. HippoRAG ([Ohio State University, NeurIPS 2024](https://arxiv.org/abs/2405.14831)) builds a schemaless graph in advance and, at query time, runs Personalized PageRank (PPR, a random-walk score that diffuses relevance from seed nodes across the graph) once from the question's entities to get passage scores.

HippoRAG 1's indexing calls the LLM twice per passage. First it extracts proper nouns with NER (named entity recognition: finding proper nouns such as people, organizations and places in a sentence), then it feeds that result into open information extraction (OpenIE) to extract triples. Noun phrases are nodes and relations are edges. Synonym edges are added between phrases whose embeddings are very similar, and a matrix $$\mathbf{C}$$ of size 'number of phrases × number of passages' records how many times each phrase appears in each passage.

At query time, NER extracts entities from the question and links them to the most similar nodes, and a restart vector is built with equal mass on those nodes. The mass is multiplied by node specificity. With $$D_i$$ the set of passages from which node $$i$$ was extracted,

$$s_i = \lvert D_i \rvert^{-1}$$

This is a local IDF: the more passages a phrase appears in, the smaller its seed weight. PPR is run with restart probability 0.5 to get the node scores $$\vec{n}'$$, the passage scores are computed as $$\vec{d} = \vec{n}'\mathbf{C}$$, and the top 5 go to the reader LLM. The only LLM judgment during retrieval is one NER pass over the question, and PPR does the ranking deterministically.

HippoRAG 2 ([Ohio State University, ICML 2025](https://arxiv.org/abs/2502.14802)) changed three things. First, it makes a passage node for every passage and links it to the phrases extracted from that passage with 'contains' edges. Second, instead of NER on the question, it embeds the whole question to find the top 5 triples (query-to-triple). Third, a single LLM call, which the authors call recognition memory, keeps only the relevant triples; if none remain, it skips the graph and returns the dense retrieval result. The seeds are the phrase nodes that appear in the remaining triples, plus all passage nodes.

<a href="/assets/images/hipporag2-methodology.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Official HippoRAG 2 methodology diagram. Offline indexing combines LLM OpenIE triples, embedding synonym edges and passage nodes; online retrieval filters triples with recognition memory, assigns seed weights and runs PPR graph search to select passages for QA">
  <img src="/assets/images/hipporag2-methodology.png" alt="HippoRAG 2 official methodology diagram. Top (Offline Indexing): Passages -> OpenIE by LLM -> Triples -> Synonym detection by embedding -> Knowledge Graph -> Dense-sparse integration with Passage Nodes and Context Edges. Bottom (Online Retrieval & QA): Query -> Ranked Passages and Ranked Triples -> Recognition memory (triple filtering) -> Assigning seed node weights -> PPR graph search -> QA reading with selected passages -> Answer." />
</a>

*Figure: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) (ICML 2025) ([OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG)). [MIT License](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/LICENSE).*

With $$\hat{\sigma}$$ the embedding similarity to the question, a phrase $$p$$ gets the mean score of the remaining triples $$T'_p$$ that contain it, and a passage $$d$$ gets its similarity multiplied by a weight of 0.05.

$$r_p = \frac{1}{\lvert T'_p \rvert} \sum_{t \in T'_p} \hat{\sigma}(q, t), \qquad r_d = 0.05 \cdot \hat{\sigma}(q, d)$$

PPR is then run over all phrase and passage nodes, and the passages are ranked directly by the scores of their passage nodes. The only LLM judgment during retrieval is the single triple filter.

In an evaluation with GPT-3.5-turbo on 1,000 questions each from MuSiQue, 2WikiMultiHopQA and HotpotQA, HippoRAG 1 with ColBERTv2 as the retriever had an average R@5 (the share of gold evidence passages that appear in the top 5 retrieval results) of 72.9, higher than ColBERTv2's 65.6. Using only the query nodes without PPR dropped it to 56.2. Of 100 errors, 48% came from NER, 28% from OpenIE and 24% from PPR.

HippoRAG 2 used Llama-3.3-70B-Instruct for extraction, filtering and QA alike, and NV-Embed-v2 as the retriever, and reran the baselines under the same conditions. Its average QA F1 was 59.8, higher than NV-Embed-v2's 57.0. In the authors' own ablation, the recognition memory filter accounted for 0.7 points of Recall@5, while replacing query-to-triple with query-node linking or removing the passage nodes caused large drops; most of the gain therefore comes from triple-level linking and the passage nodes. With no summaries or communities, it is not strong on overall summary questions. Its NarrativeQA F1 was 25.9, on a par with NV-Embed-v2's 25.7.

### RAPTOR's summary tree

Questions about a single long document often ask for detailed facts and the flow of the whole document together. Top-k chunk retrieval returns only short, contiguous pieces. RAPTOR ([Stanford University, ICLR 2024](https://arxiv.org/abs/2401.18059)) builds a tree by recursively clustering and summarizing chunks, and at query time pulls nodes from any level.

<a href="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: RAPTOR recursive summary tree. Text chunks are embedded, soft-clustered and summarized by an LLM layer by layer up to the root, then searched across all layers at query time">
  <img src="/assets/images/raptor-recursive-abstractive-processing-for-tree-organized-retrieval-1.png" alt="RAPTOR Figure 1 diagram showing the tree from Leaf layer to Root layer on the left, clustering and LLM summarization forming one layer in the middle, and the contents of a single summary node (index, child nodes, summary text and text embedding) on the right." />
</a>

*Figure: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) (ICLR 2024), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Indexing starts by embedding chunks of about 100 tokens with SBERT (Sentence-BERT, a sentence-level embedding model). Clustering reduces the dimensions with UMAP (non-linear dimensionality reduction from high-dimensional to low-dimensional vectors) and then does soft clustering with a Gaussian mixture model (GMM, a model that treats the data as a sum of several normal distributions and gives each point a probability of belonging to each one), so one chunk can belong to several clusters. Each cluster is summarized with gpt-3.5-turbo, the summaries are embedded again, and this repeats until no further clustering is possible.

For retrieval, the collapsed tree approach worked better: it flattens the nodes of all levels into one set, ranks them by cosine similarity to the question and adds them until the token budget is full. Retrieval has no LLM calls, so, as in Microsoft GraphRAG's local search, the LLM is called only once, to write the answer.

The widely cited "20% absolute accuracy improvement on QuALITY" compares RAPTOR with GPT-4 as the answer-generation model (reader) (test 82.6%) against CoLISA (62.3%), the previous best system, based on DeBERTaV3-large. The reader models are of different generations, so I take most of the difference to come from the reader (my interpretation). Compared with the same GPT-3 reader, the figures are RAPTOR 62.4%, DPR 60.4% and BM25 57.3%. All three datasets evaluated contain questions about a single document, and the per-level analysis built a separate tree for each story. Behavior on a corpus mixing many documents was not verified in this paper.

### The techniques the four methods share and their structural limits

The four methods rest on older techniques: clustering algorithms, diffusion scores, query-focused summarization and the serialization of graphs into text. The limits of these techniques remain whichever method you choose.

#### Leiden clustering and the resolution limit

Community detection divides a graph into groups of nodes that are densely connected inside. Modularity, the most widely used quality function, measures how many more edges fall inside the groups than would be expected in a random graph.

$$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$

$$A_{ij}$$ is the edge weight between nodes $$i$$ and $$j$$, $$k_i$$ is the degree of node $$i$$, $$m$$ is the total number of edges, and $$\delta(c_i, c_j)$$ is 1 when the two nodes are in the same community. $$\gamma$$ is the resolution parameter: the larger it is, the more and smaller the communities. Louvain ([Université catholique de Louvain, 2008](https://arxiv.org/abs/0803.0476)), which raises $$Q$$ greedily, can produce communities that are internally disconnected. Leiden ([Leiden University CWTS, 2019](https://arxiv.org/abs/1810.08473)) adds a refinement step that allows merges only within each community, and proves that every community is connected. Microsoft GraphRAG runs hierarchical Leiden with $$\gamma = 1$$, that is, standard modularity ([Microsoft GraphRAG hierarchical Leiden code](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26)).

A partition that maximizes modularity has a resolution limit: it merges small communities into large ones ([Fortunato & Barthélemy, PNAS, 2007](https://doi.org/10.1073/pnas.0605965104)). A rare scheme that appears in only a few memos can therefore be buried in the report of a large community. Microsoft GraphRAG splits any community with more than 10 nodes again at the next level (default `max_cluster_size=10`), so this problem arises mostly at the upper levels (an estimate).

#### Personalized PageRank

Personalized PageRank (PPR) is the stationary distribution of a random walk that follows edges and, with a fixed probability, jumps back to the seed nodes. In the notation of [Haveliwala et al. (Stanford University, 2003)](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf), the score vector $$\mathbf{x}$$ satisfies the equation below.

$$\mathbf{x} = c\,P^{\top}\mathbf{x} + (1-c)\,\mathbf{v}, \qquad \mathbf{x} = (1-c)\,(I - cP^{\top})^{-1}\,\mathbf{v}$$

$$P$$ is a transition matrix whose rows each sum to 1, $$\mathbf{v}$$ is the restart vector (personalization vector) that puts mass only on the seed nodes, and $$1-c$$ is the restart probability. Even with a single seed, scores spread to nodes several hops away, so one system of linear equations gives multi-hop relevance without calling the LLM repeatedly. The cost is that scores pile up on hub nodes with many edges. HippoRAG damps this with node specificity and sets the restart probability to 0.5.

#### Global questions and query-focused summarization

Query-focused summarization (QFS) is the task of synthesizing several documents into one answer for a given question. [Edge et al. (Microsoft Research, 2024)](https://arxiv.org/abs/2404.16130) treat global questions such as "What are the main themes in this dataset?" as a QFS task rather than a retrieval task. Retrieval that pulls only the top k chunks cannot gather signals scattered across the whole corpus, and summarizing the full source text every time is too expensive. That led to the design of writing the summaries in advance, at indexing time.

#### How a graph is written out as text, and accuracy

GraphRAG finally serializes entities, relationships and reports into text and passes them to the LLM. [Talk like a Graph (Google Research, 2023)](https://arxiv.org/abs/2310.04560) reported that changing only the encoding function $$g(G)$$ that turns a graph into tokens raised performance by 4.8% to 61.8%, depending on the task. On counting tasks in zero-shot, no encoding got above 25%. With PaLM 62B zero-shot, the average over nine encodings was 21.7% for node count and 12.4% for edge count. In few-shot, node count reached 51.2% with one encoding, but edge count stayed at an average of 12.0%. Even with the graph in the prompt, the LLM cannot count nodes and edges accurately. This is one piece of indirect evidence that graph retrieval may be weak on aggregation questions.

### Where the four methods put their boundaries, and which questions they fit

| Method | What it builds in advance | LLM judgment during retrieval | LLM calls per query | Question types it fits | Cost (MuSiQue, 11,000 passages) |
|---|---|---|---|---|---|
| Microsoft GraphRAG | LLM-extracted graph, hierarchical Leiden communities and per-level reports | Global: a map-step judgment per batch. Local: none | Local 1; global, map calls proportional to the level's size plus 1 reduce | Overall summary (global), relationships around a specific entity (local) | 115.5 million input tokens, 277 minutes of indexing, 10.7 seconds per query |
| LightRAG | LLM-extracted graph and key-value profiles, entity, relationship and chunk vectors | 1 keyword extraction | 2 | A mix of specific and thematic questions | 68.5 million input tokens, 235 minutes, 13.3 seconds |
| HippoRAG 2 | OpenIE phrase graph and passage nodes | 1 triple filter. Ranking by PPR | 2 | Finding candidates for relationships (multi-hop), simple fact questions | 9.2 million input tokens, 99.5 minutes, 1.2 seconds |
| RAPTOR | Recursive summary tree | None | 1 | Details and flow of a single long document | 1.7 million input tokens, 100.5 minutes, 0.6 seconds |

None of the four fits aggregation or rule checks. Neither the graphs nor the summaries contain condition filters or computation, and the final judgment is made by an LLM reading the context. The cost column gives values the HippoRAG 2 authors measured themselves with Llama-3.3-70B-Instruct on 11,000 MuSiQue passages ([Gutiérrez et al., 2025](https://arxiv.org/abs/2502.14802)). This experiment ran Microsoft GraphRAG and LightRAG in Local mode, so these costs should not be mixed with costs from other studies.

<a href="/assets/images/graphrag-retrieval-scope.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: The scope each of the four GraphRAG methods retrieves from the same insurance memo graph in one query, and the number of LLM calls. Only global search reads every report at one level; HippoRAG 2 adds every passage as a seed with a small weight (0.05), and cuts memos that have a score if they fall outside the top 5">
  <img src="/assets/images/graphrag-retrieval-scope.png" alt="A four-panel comparison. On the same insurance memo graph, the nodes and passages that Microsoft GraphRAG (global and local), LightRAG, HippoRAG 2 and RAPTOR retrieve in one query are shown in color, and those they do not retrieve in grey. In the HippoRAG 2 panel, every passage enters as a seed with weight 0.05 alongside the phrase seeds for the two names, and memos with a non-zero score are still cut if they fall outside the top 5. Under each panel are the indexing LLM calls (for LightRAG: chunk extraction, entity and relationship profiles, merge summaries) and the LLM calls per query." />
</a>

### The insurance example: a ranking is not a set

Applying graph retrieval to Q2 and Q4 of the insurance example makes the difference between a ranked retrieval result and a complete query set concrete.

#### Q2's memo path: entity linking and PPR ranking

Q2 conditions recorded in the tables are answered exactly over the mapped knowledge graph (`graph/mapped`). The 9 claims whose repair-shop link survives only in memos can be retrieved through the `claim_shop_link` → `graph/extracted` path covered earlier, coming back as unverified extractions with provenance attached.

Graph retrieval, by contrast, is for links that have neither a code nor an exact name, so finding them means searching across many documents. HippoRAG 2 would use the question embedding to find triples containing the two names, run PPR with those phrases as seeds and push the memos that reach both phrases to the top of the ranking.

Below is a small example made for illustration. The phrase nodes are Daesung Motors #7 (S), adjuster Kim Juwon (K) and tow driver (T), and four memos (M1 to M4) are the passage nodes. The six edges each link a memo to a phrase it contains: M1–T, M1–S, M2–S, M2–K, M3–K and M4–T. The edges are undirected, and at each step one neighbor is chosen with equal probability. At each step the walk returns to the seeds with probability 0.5, and the seeds S and K get a mass of 0.5 each. The scores come from solving Haveliwala et al.'s equation for the seven nodes, leaving out the seed weight of passage nodes and node specificity. The scores sum to 1, and the mass outside the passages sits on the phrase nodes (S 0.311, K 0.332, T 0.024).

| Passage | Phrases it contains | PPR score |
|---|---|---|
| M2 "Vehicle in at Daesung Motors #7, adjuster Kim Juwon checked on site" | S, K | 0.161 |
| M1 "Tow driver directed the vehicle to Daesung Motors #7" | T, S | 0.084 |
| M3 "Adjuster Kim Juwon asked for parts prices to be rechecked" | K | 0.083 |
| M4 "Tow driver arrived late" | T | 0.006 |

<a href="/assets/images/ppr-example.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: PPR scores on a phrase-passage graph made for illustration (S Daesung Motors #7, K adjuster Kim Juwon, T tow driver). M2, which reaches both seeds, scores highest, and even M4, three hops from a seed, has a non-zero score">
  <img src="/assets/images/ppr-example.png" alt="A bipartite graph linking phrase nodes S, K and T to memo passages M1 to M4 with six edges; S and K are marked as seeds with restart probability 0.5. Each passage shows its PPR score (M2 0.161, M1 0.084, M3 0.083, M4 0.006), and a note box says that PPR returns a ranking, not a complete set." />
</a>

M2, which reaches both seeds, ranks first, and M1 and M3, which each reach only one seed, follow with similar scores. Even M4, three hops from a seed, has a non-zero score. What Q2 asks for is the complete set of claims that meet the conditions, and a ranking alone cannot tell where the correct answers end. HippoRAG 2 passes only the top 5 passages to the reader LLM, so of the 9 claims whose link exists only in a memo, at least 4 drop out silently. A memo in which extraction missed 'Daesung Motors #7' is not linked to that shop's node and is never retrieved (three quarters of HippoRAG 1's errors came from NER and OpenIE). The 365-day condition on the filing date is not a graph operation either, so the reader LLM has to read the passages and judge it. Graph retrieval is used only as far as finding candidates for links that are not in the tables; counting claims and comparing dates are left to the structured-data query.

#### Q4: finding scheme candidates, and global search

For Q4, "What schemes recur in this year's fraud-suspect claims?", the job graph retrieval can take on is finding scheme candidates in scattered memos. The engine filters the memos by `claim.fraud_suspect` and `loss_date` down to 116 in the synthetic data, and for 116 three-line memos it is cheaper and simpler for the LLM to read the source in one pass or with map-reduce. Global search is for a corpus too large to read in full, and even then only the filtered memos should be indexed separately. The reports of communities built from all memos carry no attributes such as the year or `fraud_suspect`, and the relevance rating in dynamic community selection is also an LLM judgment, not a condition filter. The steps after finding candidates, labeling, auditing and counting, are covered in "Paths for the four insurance questions".

## 8. GraphRAG's advantage shrinks when the conditions are matched

Much of the GraphRAG advantage that papers report comes from the conditions of the comparison. When independent studies matched these conditions, a difference remained only for some question types. The table below summarizes this chapter, and the evidence follows in the sections after it.

| Condition that inflates the advantage | When it is matched or removed |
|---|---|
| A human-designed KG, a trained retriever | Some results show GraphRAG and HippoRAG 2, using LLM-extracted graphs without training, scoring below vector RAG (Graph-R1's comparison table). |
| More retrieved tokens than vector RAG | With tokens matched, overall MultiHop-RAG accuracy becomes similar (GraphRAG leads on temporal questions, RAG on inference questions), and on the summarization task ODSum-Story RAG stays ahead (Han et al.). |
| Answers always shown to the judge in the same order | Averaging over both orders removes the comprehensiveness lead (Han et al.). |
| Questions that link or gather several facts | On fact retrieval questions, RAG leads (GraphRAG-Bench). |

### Accuracy converges at equal tokens

[Han et al. (Michigan State University and others, with Meta and IBM Research, 2025, v4 2026-11-07)](https://arxiv.org/abs/2502.11371), published at KDD '26, is one of the most controlled comparisons. It separated retrieval from generation, stored the retrieval results and produced the answers with the same generation script. Every method uses chunks of about 256 tokens, text-embedding-ada-002 and the top 10; the graphs are built with GPT-4o-mini, and the generators are Llama-3.1-8B-Instruct and 70B-Instruct. The methods compared are vector RAG, LlamaIndex's KG-GraphRAG, Community-GraphRAG (Local, Global) from the Microsoft GraphRAG implementation, HippoRAG 2 and RAPTOR.

In the default setting, the leading method differed by question type (Llama-3.1-8B generator). As Figure 1 of the paper shows below (y-axis: F1 on NQ, accuracy on MultiHop-RAG), vector RAG led on single-hop NQ (F1 64.78 vs 63.01 for Local), whereas on MultiHop-RAG overall accuracy ran HippoRAG 2 (70.27), Local (69.01), RAPTOR (68.78), RAG (67.02) and Global (64.40). Adding reranking lifted every method together. On questions with no answer (Null), Global scored 19.27, far below RAG's 96.01, which the authors read as a sign of higher hallucination risk.

<a href="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: Controlled comparison in Han et al. (KDD 2026) on single-hop (NQ) and multi-hop (MultiHop-RAG) QA. Vector RAG leads across Rerank, Vanilla and IRCoT on single-hop QA, while HippoRAG 2 leads on multi-hop QA">
  <img src="/assets/images/ai-ready-data-semantic-layer-knowledge-graph-5.png" alt="Han et al. KDD 2026 Figure 1. On NQ (Single-hop QA) on the left, RAG achieves higher Overall F1 than RaptorRAG, Community-GraphRAG (Local) and HippoRAG 2 across Rerank, Vanilla and IRCoT. On MultiHop-RAG (Multi-hop QA) on the right, HippoRAG 2 leads across all three variants, and reranking raises accuracy for all four methods over Vanilla." />
</a>

*Figure: Han et al., [RAG vs. GraphRAG: A Systematic Evaluation and Key Insights](https://arxiv.org/abs/2502.11371) (KDD 2026), Figure 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The appendix experiment that matched token counts (Appendix C of v4), however, shows that much of this advantage was the amount of retrieved tokens. In the default setting, Community-GraphRAG fetched far more tokens per question than RAG (MultiHop-RAG 9,770 vs 3,631, ODSum-Story 10,244 vs 2,279). When RAG fetched more chunks to match the tokens, overall MultiHop-RAG accuracy with the Llama-3.1-70B generator became similar: 71.01 for RAG and 71.17 for Community-GraphRAG. Before matching, RAG had 65.77. By question type, GraphRAG led on temporal questions (RAG 43.74 vs GraphRAG 49.06) and RAG on inference questions (RAG 95.96 vs GraphRAG 92.03), while comparison questions were similar (RAG 59.58 vs GraphRAG 60.16). On the summarization dataset ODSum-Story, RAG with matched tokens stayed ahead (ROUGE-2 F1 RAG 11.34 vs GraphRAG 9.61, BERTScore F1 RAG 85.73 vs GraphRAG 84.71). The authors conclude that the difference between the two approaches "cannot be explained solely by retrieved input length". This comparison covered only two datasets, one graph construction model (GPT-4o-mini) and one generator (Llama-3.1-70B). The cost difference remains. On MultiHop-RAG, Community-GraphRAG spent 5,560 seconds on construction, about 41 times RAG's 135 seconds.

### GraphRAG-Bench, split by task level

GraphRAG-Bench ([Xiang et al., Xiamen University, Hong Kong Polytechnic University, 2025](https://arxiv.org/abs/2506.05690), ICLR '26 according to the repository) divides questions into four levels: fact retrieval, complex reasoning (linking facts across documents), contextual summarization (turning scattered pieces into a structured answer) and creative generation. The corpora are NCCN clinical guidelines and pre-20th-century Gutenberg novels, and the default generator is GPT-4o-mini.

On the novel data, the accuracy ranking changes by level. On fact retrieval RAG led, with RAG with reranking at 60.92, HippoRAG 2 at 60.14 and Microsoft GraphRAG (Local) at 49.29. On complex reasoning the graph led, HippoRAG 2 53.38 vs RAG 42.93, and on contextual summarization, Microsoft GraphRAG (Local) 64.40 vs RAG 51.30. The simpler the question, the less the graph helps; the advantage appears when several facts have to be linked or gathered. This points the same way as the table comparing the four GraphRAG methods' boundaries and question types: PPR ranking helps relationship questions, and precomputed reports help overall summaries.

### Swapping the order of the answers flips the verdict

On summary questions with no reference answer, GraphRAG's lead is mostly reported as the win rate of an LLM judge comparing two answers. Han et al. v4 redid this judging in both orders. On QMSum, a GPT-4o judge gave GraphRAG-Local a comprehensiveness win rate of 0.97 in one order and 0.12 in the other, for the same answer pairs with only the order swapped. The average over both orders is 0.54, effectively a draw. A GPT-5.4 judge was less biased, but the bias did not disappear. The authors recommend evaluating both orders and reporting the average win rate, and in the summarization results averaged that way, Global led on diversity and RAG on comprehensiveness. The leads of PathRAG, LightRAG and LazyGraphRAG, reported only as judge win rates, are hard to use as grounds for comparison until this bias is corrected.

### Designed KGs and trained retrievers

Conversely, studies that report large gains for graph-based methods usually operate under different conditions. Of the methods in the table below, all except Graph-R1 use an existing, human-designed graph, so they have no build-time boundary. The query-time boundary always sits after the LLM writes the answer; what differs between methods is where the LLM makes judgments and whether training is needed. PCST (Prize-Collecting Steiner Tree), which appears in the table, is the problem of giving prizes to nodes and edges similar to the question and choosing the connected subgraph that maximizes the total prize minus the edge costs. GRPO (Group Relative Policy Optimization) is a reinforcement learning method that samples several answers to the same question and updates the policy with the relative reward within that group.

| Method | Source of the graph | Where the LLM judges | Training |
|---|---|---|---|
| Think-on-Graph (ToG, [IDEA Research, 2023](https://arxiv.org/abs/2307.07697), ICLR 2024) | Designed KGs such as Freebase and Wikidata | Pruning relations and neighboring entities at each hop, deciding whether it can answer, the answer | None |
| ToG-2 ([IDEA Research, 2024](https://arxiv.org/abs/2407.10805)) | KG and document chunks | As in ToG, but entity pruning uses the chunks' dense retrieval scores | None |
| RoG ([Monash University, Griffith University, 2023](https://arxiv.org/abs/2310.01061), ICLR 2024) | Designed KG | Relation path planning by a fine-tuned LLM. Traversal is deterministic breadth-first | LLaMA2-Chat-7B, 38 hours |
| G-Retriever ([National University of Singapore, University of Notre Dame, Meta AI and others, 2024](https://arxiv.org/abs/2402.07630), NeurIPS 2024) | Graph with text on its nodes and edges | The answer. Subgraph selection is deterministic PCST optimization | GNN and projection layer |
| GNN-RAG ([University of Minnesota, 2024](https://arxiv.org/abs/2405.20139)) | Designed KG | The answer. Answer candidates are selected by a trained GNN | GNN |
| Graph-R1 ([Luo et al., BUPT and others, 2025](https://arxiv.org/abs/2507.21892), ICML 2026) | Hypergraph of n-ary facts extracted from documents by GPT-4o-mini (unverified extraction) | A reinforcement-trained Qwen2.5 policy repeats thinking, graph queries and answering over several turns | GRPO on each dataset's training split |

With GPT-4, ToG set the state of the art at the time on 6 of 9 datasets (Hits@1, the share of questions whose first answer exactly matches the reference, of 82.6 on WebQSP). The upper bound on LLM calls per question is $$2ND + D + 1$$ (22 with beam width N = depth D = 3), and the measured average on CWQ was 14.3. ToG-2 lowered the bound to $$2D + (D-1) + 1$$ (9 at D = 3), and the measured figure on HotpotQA was 5.4. In ChatGPT-based ToG, doing the pruning with BM25 or SentenceBERT instead of the LLM lowered scores on some CWQ and WebQSP test sets by an average of 8.4% and 15.1%, and about 20% of the correct answers on three datasets came only from knowledge the LLM already had, regardless of the paths it explored. Much of ToG's performance comes from the LLM's judgment rather than from the graph.

RoG assumes the question's entities are linked exactly to the KG, and GNN-RAG needs question-answer pairs for training and a designed KG. G-Retriever's PCST recovers bridge nodes that are lost when only the top k triples are fetched. Feeding a text graph to a frozen Llama2-7b without training gave a WebQSP Hits@1 of 41.06, lower than the 61.16 with the question alone. Graph-R1 had an average F1 of 57.82 (7B) over six QA datasets, higher than Search-R1 (46.19), which applies reinforcement learning to chunk retrieval; in the same table, GraphRAG (24.87) and HippoRAG 2 (25.49) without training scored below vector RAG (32.05). The reward is the output format plus token F1 against the reference answer. To use a method that needs training, you first need question-answer pairs from your domain.

Variants of the four GraphRAG methods, PathRAG ([BUPT, 2025](https://arxiv.org/abs/2502.14902)), KET-RAG ([2025](https://arxiv.org/abs/2502.09304)), MiniRAG ([HKU, 2025](https://arxiv.org/abs/2501.06713)) and Amazon's lexical graph ([2025](https://arxiv.org/abs/2506.08074)), each fixed one aspect of retrieval coverage or cost: feeding in only selected relation paths, building an LLM graph only for key chunks, running on small language models, or tracing back from facts to the source chunks. Their evidence is mostly the authors' own evaluations or LLM judge win rates.

### KAG: a verified layer and extractions in one type system

KAG ([Ant Group, 2024](https://arxiv.org/abs/2409.13731)) builds a graph from documents while keeping a schema layer defined by experts alongside it. Knowledge sits in three layers: a layer curated by experts, a schemaless OpenIE layer and the source chunks. Its attempt to hold verified knowledge and unverified extractions in one type system is what relates most directly to the first criterion set out earlier. For queries, a planner breaks the question into a logical form of retrieval, computation and reasoning operators. Even with computation operators, their input is a set retrieved from the graph, so a fact missing from the extraction is also missing from the total. The schema for public benchmarks such as 2Wiki has only generic entity types and no domain relations ([KAG 2Wiki schema](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema)), so the measured gains came from the LLM's knowledge alignment and logical-form decomposition. The effect of the designed layer was reported only in two of Ant's internal cases. The e-government case was compared with NaiveRAG (492 items, precision NaiveRAG 66.5% vs KAG 91.6%), and the e-health case has no baseline. Neither uses public data.

### Aggregation questions: a weakness no study has measured directly

No study could be found that directly measured Microsoft GraphRAG, LightRAG or the lexical graph on GROUP BY questions with reference answers from a database. Indirect evidence suggests graph retrieval may be weak on aggregation questions.

First, when a graph is converted to text and fed in, the LLM's accuracy at counting nodes and edges did not get above 25% with any encoding in PaLM 62B zero-shot (Talk like a Graph). Second, the graphs Han et al. built with the LlamaIndex extractor lacked about a third of the gold entities, and a fact not in the graph cannot be counted. Results on multi-document tasks are not evidence for this weakness. When StructRAG ([ISCAS, Alibaba, 2024](https://arxiv.org/abs/2410.08815)) ran the official Microsoft GraphRAG package with Qwen-72B-Instruct on Loong, a multi-document task over finance, legal and paper documents, exact match (EM) on spotlight locating and comparison was 0.00 on all four document-length sets. But these two tasks are not aggregation, and on clustering, the task closest to aggregation, GraphRAG scored 0.14 on the shortest set, Set 1, higher than RAG's 0.05 (GraphRAG was 0.00 on the three longer sets).

Taken together, this evidence means a total or count over an extracted graph can be wrong without anyone knowing which facts are missing (an estimate). Aggregations such as Q1 go to metric compilation in the semantic layer.

### Extractors not yet measured on Korean documents

The numbers for GraphRAG methods come almost entirely from English data (MuSiQue, HotpotQA, MultiHop-RAG, UltraDomain). No benchmark comparing GraphRAG methods in Korean could be found. The Microsoft GraphRAG documentation states that the default noun-phrase extractor of the FastGraphRAG mode (NLTK and regular expressions) is mainly suited to English ([Microsoft GraphRAG indexing methods documentation](https://microsoft.github.io/graphrag/index/methods/), checked 2026-12-14). Add the fact that Microsoft GraphRAG and LightRAG merge entities by exact string matching, and there is a high risk that spellings differing in spacing or suffix, such as '대성모터스 7호점', '대성모터스7호점' and '대성모터스 7호 정비소' (all Daesung Motors #7), remain separate nodes (an estimate). To use GraphRAG on Korean documents, first have people check the extraction results on a sample of your own documents, and define entity merge rules separately.

## 9. How to choose between the two paths and combine them

The structured-data query (path A) and graph retrieval (path B) are not alternative solutions to the same question. They differ in the question types they answer well, in what their failures look like and in how their results are evaluated. So choose the path by question type, and when you combine the two, design so that the stochastic boundary sits as early as possible and the scope of the LLM's judgment at that point stays narrow.

### The two paths compared

The table below groups the earlier evidence on knowledge graphs, structured-data queries and GraphRAG into the two paths. Path A covers OBDA, ontology-based text-to-SQL and metric compilation in a semantic layer; path B covers the methods that retrieve over a graph an LLM extracted from documents. The Think-on-Graph family, in which an LLM walks over a human-designed knowledge graph, sits between the two: its knowledge is on the path A side and its retrieval on the path B side.

| Criterion | Structured-data query (path A) | Graph retrieval (path B) |
|---|---|---|
| Source of knowledge | A human-designed T-Box and mappings, or metric definitions | Entities and relationships an LLM extracted from documents |
| Build-time boundary | None (mappings made from keys by rule) or before review (a draft a person approved) | At the very end of the build. Rebuilding can produce a different graph |
| Query-time boundary | Right after the LLM writes the SPARQL (A-1), right after it writes the last query that passed the checks (A-2), or right after it picks the metrics (A-3). Execution after that is a deterministic step | After the answer is written. The answer text itself is the result, and reading and choosing among retrieval results is also the LLM's judgment |
| Data movement | None (SQL rewriting in a virtual knowledge graph) or selective materialization | Copied into chunks, entities, summaries and embeddings |
| Aggregation and filtering | Computed by the engine | Not measured directly by any study. The indirect evidence is the counting accuracy of LLMs given graphs as text, and missing gold entities in extracted graphs |
| Relationships (multi-hop) | Complete answers for paths that are modeled and recorded in tables | Candidates for links not in the tables. The result is a ranking, not a complete set |
| Rule checks | Data condition checks with SHACL and rules | Retrieval of evidence passages. Interpreting the clauses is left to the LLM |
| Overall summary | Out of scope. Only what is modeled can be answered | The question type it was designed for. Condition filters are needed separately |
| Freshness | Reads the source on every query | Stale until re-indexed |
| Update cost | Mappings and ontology fixed by people | An LLM call for every changed chunk |
| Provenance tracking | The SQL or SPARQL executed and the source rows | Chunk and sentence IDs. The answer itself is text written by an LLM |
| What failure looks like | A refusal or an empty result. For a concept without a mapping, a silent empty result | A plausible answer written from only part of the evidence |
| Evaluation method | Execution accuracy | F1 when there is a gold answer set, otherwise bias-corrected judging |

Most of the differences between the two columns come from who defines the schema. In path A, people define the schema and the LLM only chooses within it, so the database computes the answer and rerunning the same query gives the same answer. In path B, the LLM extracts the schema and the facts and also writes the answer, so it can answer questions nobody modeled, but it cannot guarantee that it found all the relevant facts. The missing gold entities seen in graphs extracted from documents are an example.

### Three ways to combine the two paths

The combinations tested in research fall into three broad kinds. All three leave the computation to a deterministic engine and leave the LLM only the work of choosing or reading.

The first is **routing by question type**. In StructRAG (Institute of Software, Chinese Academy of Sciences, and Alibaba, 2024), a router looks at the question and chooses which structure to organize the knowledge into, among tables, graphs, algorithms, catalogs and chunks, and then answers with that structure ([Li et al., 2024](https://arxiv.org/abs/2410.08815)). Statistical questions go to tables and long chains of relationships go to graphs, for example. A staged router that first handles metric questions without an LLM—through a stored query or a metric compiler—then moves on to query generation and finally to document retrieval follows the same idea. COA (Context Ontology Accelerator), the ontology-building tool AWS has released (covered in [Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html), in Korean), uses such a staged router, executing registered raw SQL verbatim on its metric tier rather than compiling metrics. However, no public data could be found on how accurately a router splits questions in a real service. If you use routing, you need to measure the router's selection accuracy separately first.

The second is **splitting operations within one query**. SUQL (Stanford, 2023) added free-text operations such as `SUMMARY` and `ANSWER` to SQL, so that SQL does the filtering and counting and the LLM reads the review text. In conversational queries, 90.3% of the restaurants returned met all of the user's conditions, against 63.4% for the approach that writes rows out as text and feeds them to retrieval ([Liu et al., 2023](https://arxiv.org/abs/2311.09818)). TAG (UC Berkeley, Stanford, 2024) reported that on 80 questions derived from BIRD, a pipeline that separates query synthesis, execution and generation scored 0.55 exact match, text-to-SQL 0.17, and RAG over row embeddings 0.00 ([Biswal et al., 2024](https://arxiv.org/abs/2408.14717)). The 0.55 is the score of pipelines a person wrote by hand for each question, and RAG's 0.00 is the result of retrieving the top 10 rows, so neither number measures aggregation ability on its own.

The third is **turning facts extracted from documents into a table and then computing with SQL**. SRAG (HKUST (Guangzhou), 2025) organized retrieved facts into tables and computed with SQL on MEBench, a benchmark of statistical questions spanning many entities, and got 88.9% overall and 90.8% on statistical questions. On the same benchmark, GPT-4 with RAG got 59.3% ([MEBench, 2025](https://arxiv.org/abs/2502.18993); [SRAG, 2025](https://arxiv.org/abs/2503.01346)). The extraction is still done by an LLM, but from the moment numbers are added up, deterministic code takes over.

HybridRAG (BlackRock, NVIDIA, 2024) is often cited as evidence that using a graph as well works better, but the paper is hard to read that way. It concatenated the contexts from vector search and graph retrieval over 50 earnings call transcripts, and evaluated only with GPT-3.5 and RAGAS metrics scored by an LLM. Context precision was highest for graph retrieval at 0.96 and lowest for the combined approach at 0.79 ([Sarmah et al., 2024](https://arxiv.org/abs/2408.04948)). The combined approach led on answer relevancy (0.96) and context recall (1.0), but these numbers too were all scored by an LLM. The comparison also covered only vector search and graph retrieval over text, with no SQL.

Sometimes there is no need to combine. If every question is about numbers in tables, there is no evidence that adding graph retrieval improves accuracy, and it only adds indexing cost. If every question is descriptive, an ontology only costs modeling effort and does not widen the range of answerable questions.

### Evaluation by question type

The two paths are also measured differently. Comparing them with a single accuracy number buries one path's failures in the average.

Path A is measured by execution accuracy, which compares the result of running the query with the gold answer. Three outcomes are counted separately: correct answers, refusals or empty results, and answers that executed but are wrong. The last is the most dangerous. A person who sees a refusal looks for another way, but a wrong number that executed goes straight into the report. That is why SPC reported "zero executed-but-wrong answers" separately, and why NaVQA measured the share of non-empty results separately. For a knowledge graph built from mappings, also look at how many results are empty in the virtual knowledge graph.

Path B is measured by whether the answer contains the gold string, or by F1, when a gold answer set exists. For overall summary questions with no gold answer, an LLM judge compares two answers, and as seen earlier, swapping only the order of the answers split the same answer's comprehensiveness score into 0.97 and 0.12. The numbers can be trusted only when judging is done twice with the order swapped, the judge is a different model from the one that wrote the text, and the comparison is against a baseline matched to the same token budget.

Read vendors' accuracy figures the same way. Check which question set they were measured on, whether the system was tuned after seeing those questions, who judged the gold answers, and whether executed-but-wrong answers were counted separately. The most trustworthy evaluation set is questions drawn from your own company's query logs, with gold answers checked by people. Even the annotations of public benchmarks have in some cases been more than half wrong.

### Access control lives outside the semantic layer and the ontology

With a semantic layer or ontology in place, it may seem that the agent reaches data only by the defined routes, but semantic layers and ontologies are not access control mechanisms. A metric definition decides what to compute and how, not who may see it, and OWL and SHACL carry no access control semantics. Access control has to be enforced in the engine that runs the query, with the identity of the person who asked, not the agent. If a tool that runs free-form SQL is open alongside the semantic layer, or generated graph queries run with credentials that have write access, the semantic layer and ontology are bypassed.

### Paths for the four insurance questions

Applying the criteria above to the four insurance questions splits what the engine and the LLM each handle as follows.

| Question | Type | Path | Reason |
|---|---|---|---|
| Q1 Total claim payments by region last quarter | Aggregation | A-3 metric compilation | Once the metric and dimension are chosen, the engine handles joins and grain |
| Q2 Related claims sharing the repair shop and adjuster with the reference claim | Relationship | A-1 by default; repair shop links that exist only in memos are extracted from each memo by entity linking (rules for names written with a code, an LLM only for the rest), put into a link table with their provenance, and this table is mapped to `graph/extracted` and retrieved with the same A-1 query | The mapping path covers the rows completely. The 9 claims from the memo path come back marked as extracted facts with their provenance, and completeness is checked separately with the number of unlinked memos and the audited link accuracy |
| Q3 Is it covered under the policy terms? | Rule check | Whether it falls outside the policy period is decided from data; unlicensed driving by applying a shape to facts extracted from adjuster notes (with provenance); intentional acts and racing are judged by a person, based on the policy terms and documents found with B | Separating conditions decided by data from conditions that need interpretation of documents |
| Q4 Schemes that recur in this year's fraud-suspect claims | Overall summary | Narrow the target with a structured filter (A), find scheme candidates only in those memos (B), have the LLM label each memo from a list a person approved, and after a person audits the labels, count with SQL (A) | The list of schemes is not set in advance, and a community index built from all memos cannot be narrowed to the 116 claims |

<a href="/assets/images/q4-hybrid-flow.png" class="glightbox" data-gallery="ai-ready-data" data-glightbox="title: The seven steps that solve Q4 by dividing it into engine, LLM and human stages (the numbers match the text). The query-time boundary comes after step 4, where the LLM labels the memos, and the counts are SQL counts of labels a person audited. The figures are from the synthetic insurance data; in this data every claim has exactly one scheme, so the total is 116">
  <img src="/assets/images/q4-hybrid-flow.png" alt="A Q4 processing flow with steps numbered 1 to 7. In the left column, the engine filters 116 claims (1), and the LLM reads the memos of those 116 claims directly or with map-reduce to find scheme candidates (2; GraphRAG global search only when there are tens of thousands of memos). A person approves the list of schemes (3), and the LLM picks a label and an evidence sentence from that list for each memo (4). Past the query-time boundary, a vertical dotted line, in the right column a person audits the labels (5; here all 116, at scale a sample or two labelers), SQL produces counts per label of 33, 36 and 47 (6), and code reconciles the numbers, scheme names and quoted evidence sentences in the LLM-written summary against the rows (7). The legend explains the query-time boundary as the last point where an LLM judgment can change a number, list, verdict or evidence." />
</a>

Of the four questions, only Q1 is finished by a single path. The other three combine the paths in the same order: path A sets the scope and path B fills in the evidence in the documents.

Following Q4 step by step:

1. The engine filters the 116 claims where `fraud_suspect` is true and the loss date is in 2026.
2. Scheme candidates are sought only in the memos of those 116 claims. For 116 three-line memos, having the LLM read the source in one pass, or read it in parts and combine the results (map-reduce), is enough. GraphRAG global search is worth considering when there are tens of thousands of memos, and even then only the filtered memos should be re-indexed. A community index built from all memos cannot be narrowed to the 116 claims.
3. A person approves the list of schemes. The list is kept as a SKOS concept scheme.
4. For each memo, the LLM picks one label from the approved list and an evidence sentence. If it is ambiguous or more than one applies, the memo goes to unclassified. The query-time boundary comes after this step.
5. A person audits the labels. With 116 claims, they can all be reviewed; with tens of thousands, review a sample stratified by scheme, or have two labelers label separately and review only the memos where they disagree. The audited label accuracy is reported along with the counts.
6. SQL counts the claims per label.
7. The LLM writes the summary. The summary quotes only the approved scheme names, the SQL counts and the evidence sentences picked in step 4. Code reconciles the numbers in the summary against the SQL rows, and the scheme names and quoted evidence sentences against the rows from step 4.

The counts from the synthetic data are in the following table. This data puts exactly one scheme into each fraud-suspect claim, so the total comes to 116. In real memos a claim can have two or more schemes or none, so first check that the label total matches the filter count.

| Scheme | Count | Example evidence sentence from a memo |
|---|---|---|
| Staged rear-end collision | 33 | Rear-ended right after a sudden stop; 3 occupants of the other vehicle getting outpatient treatment at the same Korean medicine clinic |
| Inflated parts claim | 36 | More replacement parts on the estimate than the damage range shown in the photos |
| Padded rental period | 47 | Rental period 9 days longer than the repair period; rental company at the same address as the repair shop |
| Total | 116 | |

A "staged rear-end collision" is an accident that, judging from the circumstances in the memo, the other vehicle's side is suspected of having set up. This is a different case from Article 4 of the policy terms (Q3), which names the insured's intentional act as an exclusion, so the 33 claims here and the 12 intentional-act claims in Q3 are counted on different criteria. Following this order, the engine does the counting, and the LLM's judgment shrinks to a single label that a person can audit.

## 10. Conclusion: what works and what is not yet proven

Summing up the evidence so far by the two criteria, whether an agent's answer can be verified by running it again depends on where the LLM's judgment ends and how wide its scope is. The more the meaning was verified and the more the computation was left to an engine, the easier it was to get the same answer again and check it; graph retrieval was useful for finding relationships that exist only in documents, and for summarizing. What follows is my judgment on where evidence has accumulated and where it is still missing.

The evidence has accumulated on path A. Most of it, though, comes from one insurance benchmark (the Sequeda line) and two preprints (SPC, OntologyBench), and I have not yet found an independent measurement of a semantic layer in production. Still, the direction is consistent. Define metrics in code and have the LLM choose only metrics and dimensions, and the engine computes the numbers and the same query can be rerun to check them. Build the mappings from keys and have people review the foreign keys, and relationship questions too can be answered with a complete list, limited to relationships recorded in the tables. SHACL checks, under a closed world, the data errors that OWL cannot catch because of the open-world assumption. What path B can take on today is finding candidates for links that exist only in documents, and summarizing a document set that has been narrowed in advance.

What is not yet proven is also clear. First, there is no evidence that LLM-generated ontologies and semantic models help without verification, and CQ4OE, which looked at OWL ontologies, and OntologyBench, which looked at semantic layer YAML, both point the other way. OntologyBench's solving agent writes the code itself, so this result is evidence about the effect of giving verified meaning as context, not about deterministic compilation. Second, the claim that GraphRAG beats vector RAG shrinks once retrieved tokens are matched and the judge's order is corrected. The evidence, however, comes from two datasets (multi-hop questions and summarization), one graph construction model and one generation model, and on the summarization dataset vector RAG with matched tokens stayed ahead. The authors hold that the difference is not explained by the number of retrieved tokens alone. The remaining difference lies in temporal questions, some multi-hop questions and the diversity of summaries. On order-corrected comprehensiveness, no GraphRAG lead was confirmed. Third, there is no public measurement of how accurate a router that splits questions between the two paths is in a real service. Fourth, I found no study measuring the quality of entity and relationship extraction from Korean documents. Many methods use English-only extractors, so on Korean data it is safer to keep expectations low until you measure it yourself.

In practical order:

1. Collect questions from your company's query logs, sort them into four types (aggregation, relationship, rule check, overall summary), and first build an evaluation set with gold answers checked by people.
2. If many questions are aggregations, define the semantic layer's metrics first. The numbers can be verified simply by reconciling them with the financial figures.
3. If many questions are about relationships or rule checks, scope the ontology and mappings with CQs, then bundle the CQs as SPARQL tests and the data conditions as SHACL, and put them in CI. The drafts can be left to the LLM, but pass or fail is decided by the reasoner, SHACL and people.
4. Handle relationships that exist only in documents, and overall summary questions, with graph retrieval, but narrow the target with a structured filter first. Choose the method to fit the question type, and check whether it gains anything over vector RAG at the same token budget.
5. Enforce access control in the engine outside the semantic layer and the ontology, with the identity of the person who asked.

As the experience of Cyc and the Semantic Web shows, trying to model the whole world without setting a scope makes the cost of building and maintaining grow without end. The CQ methodology, which sets the scope with questions first, limits modeling to the questions that have to be answered. Deciding first what will be asked, then verifying only the meaning those questions need and keeping it next to the data, is still the safest order.

[Ontology, Knowledge Graphs, GraphRAG and Semantic Layers: From AWS Neptune to COA and AWS Context (Part 2)](/insights/data-architecture/2026/12/15/aws-semantic-layer-graphrag-internals.html) (Korean) checks these principles against real AWS implementations. It traces, through official documentation and pinned source commits, where Neptune, Bedrock Knowledge Bases, graphrag-toolkit, COA and AWS Context each leave results to an LLM at build time and query time.

## References

### 1. Business questions an agent gets wrong with only the schema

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

### 2. Two criteria for sorting knowledge: verification and the stochastic boundary

- [OntologyBench: Benchmarking How Agents Construct, Utilize, and Refine Ontologies for Enterprise Data](https://arxiv.org/abs/2612.10226) — HKUST, Hong Kong Baptist University, 2026
- [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/) — W3C, 2012
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) — Ohio State University, Stanford University, 2024
- [A Methodology for Selecting and Composing Runtime Architecture Patterns for Production LLM Agents](https://arxiv.org/abs/2605.20173) — single-author preprint, 2026
- [Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL](https://arxiv.org/abs/2608.16663) — single-author preprint (no affiliation given), 2026
- [OWL 2 Web Ontology Language Primer (Second Edition)](https://www.w3.org/TR/owl2-primer/) — W3C, 2012
- [Ossie enters the Apache Incubator](https://ossie.apache.org/updates/ossie-enters-apache-incubator/) — Apache Ossie, 2026

### 3. OWL for the open world, SHACL for the closed world

- [SKOS Simple Knowledge Organization System Reference](https://www.w3.org/TR/skos-reference/) — W3C, 2009
- [A Translation Approach to Portable Ontology Specifications](https://tomgruber.org/writing/ontolingua-kaj-1993.pdf) — Stanford KSL, 1993
- [Knowledge Engineering: Principles and Methods](https://doi.org/10.1016/S0169-023X%2897%2900056-6) — Data & Knowledge Engineering 25(1-2), 1998
- [A Description Logic Primer](https://arxiv.org/abs/1201.4089) — Univ. of Oxford and others, 2012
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

### 4. Ontology engineering scoped by CQs and checked by tests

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
- [Large Language Models Assisting Ontology Evaluation](https://arxiv.org/abs/2507.14552) — Linköping Univ., Univ. of Bologna and others, 2025
- [Cyc](https://en.wikipedia.org/wiki/Cyc) — Wikipedia
- [A Review of the Semantic Web Field](https://cacm.acm.org/research/a-review-of-the-semantic-web-field/) — Kansas State Univ., 2021

### 5. Knowledge graphs built from mappings and knowledge graphs extracted from documents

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

### 6. Structured-data queries where the LLM chooses and the engine computes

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
- [Snowflake semantic views](https://docs.snowflake.com/en/user-guide/views-semantic/overview) — Snowflake documentation, Overview of semantic views
- [dbt MCP tool list](https://docs.getdbt.com/docs/dbt-ai/mcp-available-tools) — dbt documentation, Available tools in the dbt MCP server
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

### 7. Four GraphRAG methods, told apart by the index they precompute

- [Peng et al. (Peking University, Zhejiang University, Ant Group, 2024)](https://arxiv.org/abs/2408.08921) — Graph Retrieval-Augmented Generation: A Survey
- [Han et al. (Michigan State University and others, 2025)](https://arxiv.org/abs/2501.00309) — Retrieval-Augmented Generation with Graphs (GraphRAG)
- [Fast unfolding of communities in large networks](https://arxiv.org/abs/0803.0476) — Université catholique de Louvain, 2008
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473) — Leiden University CWTS, 2019
- [Microsoft GraphRAG hierarchical Leiden code](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/packages/graphrag/graphrag/graphs/hierarchical_leiden.py#L10-L26) — Microsoft GraphRAG source, hierarchical_leiden.py (commit 51363e0)
- [Fortunato & Barthélemy, PNAS, 2007](https://doi.org/10.1073/pnas.0605965104) — Resolution limit in community detection (PNAS)
- [An Analytical Comparison of Approaches to Personalizing PageRank](https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf) — Stanford University, 2003
- [Talk like a Graph: Encoding Graphs for Large Language Models](https://arxiv.org/abs/2310.04560) — Google Research, 2023
- [microsoft/graphrag README (@ 51363e0)](https://github.com/microsoft/graphrag/blob/51363e0f7f32c0ae74d2c0e3d84f40c08676541d/README.md) — Microsoft, 2026
- [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency/) — Microsoft Research, 2024
- [GraphRAG: Improving global search via dynamic community selection](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/) — Microsoft Research, 2024
- [LazyGraphRAG: Setting a new standard for quality and cost](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/) — Microsoft Research, 2024
- [When will LazyGraphRAG arrive? (issue #1512)](https://github.com/microsoft/graphrag/issues/1512) — Microsoft, 2025
- [LightRAG merge code](https://github.com/HKUDS/LightRAG/blob/8c75ca60537482a4a2c66c9267c44c8a2afef0eb/lightrag/operate.py) — LightRAG source, operate.py (commit 8c75ca6)
- [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)](https://arxiv.org/abs/2502.14802) — Ohio State University, 2025
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) — Stanford University, 2024

### 8. GraphRAG's advantage shrinks when the conditions are matched

- [Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph](https://arxiv.org/abs/2307.07697) — IDEA Research, 2023
- [Think-on-Graph 2.0: Deep and Faithful Large Language Model Reasoning with Knowledge-guided Retrieval Augmented Generation](https://arxiv.org/abs/2407.10805) — IDEA Research, 2024
- [Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning](https://arxiv.org/abs/2310.01061) — Monash University, Griffith University, 2023
- [G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering](https://arxiv.org/abs/2402.07630) — National University of Singapore, University of Notre Dame, Meta AI et al., 2024
- [GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning](https://arxiv.org/abs/2405.20139) — University of Minnesota, 2024
- [Luo et al., BUPT and others, 2025](https://arxiv.org/abs/2507.21892) — Graph-R1: Towards Agentic GraphRAG Framework via End-to-end Reinforcement Learning
- [PathRAG: Pruning Graph-based Retrieval Augmented Generation with Relational Paths](https://arxiv.org/abs/2502.14902) — BUPT, 2025
- [KET-RAG: A Cost-Efficient Multi-Granular Indexing Framework for Graph-RAG](https://arxiv.org/abs/2502.09304) — 2025
- [MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation](https://arxiv.org/abs/2501.06713) — HKU, 2025
- [Hierarchical Lexical Graph for Enhanced Multi-Hop Retrieval](https://arxiv.org/abs/2506.08074) — Amazon, 2025
- [KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation](https://arxiv.org/abs/2409.13731) — Ant Group, 2024
- [TwoWiki.schema (OpenSPG/KAG @ e162ce1)](https://github.com/OpenSPG/KAG/blob/e162ce1884ae9f5d7357091f18be9d2d722c5834/kag/open_benchmark/2wiki/schema/TwoWiki.schema) — Ant Group, 2025
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/abs/2506.05690) — Xiamen University, Hong Kong Polytechnic University, 2025
- [StructRAG: Boosting Knowledge Intensive Reasoning of LLMs via Inference-time Hybrid Information Structurization](https://arxiv.org/abs/2410.08815) — ISCAS, Alibaba, 2024
- [GraphRAG Indexing Methods](https://microsoft.github.io/graphrag/index/methods/) — Microsoft, 2026

### 9. How to choose between the two paths and combine them

- [Liu et al., 2023](https://arxiv.org/abs/2311.09818) — SUQL: Conversational Search over Structured and Unstructured Data with Large Language Models
- [Text2SQL is Not Enough: Unifying AI and Databases with TAG](https://arxiv.org/abs/2408.14717) — UC Berkeley, Stanford University, 2024
- [MEBench: Benchmarking Large Language Models for Cross-Document Multi-Entity Question Answering](https://arxiv.org/abs/2502.18993) — HKUST(GZ), China Mobile, 2025
- [SRAG: Structured Retrieval-Augmented Generation for Multi-Entity Question Answering over Wikipedia Graph](https://arxiv.org/abs/2503.01346) — HKUST(GZ), 2025
- [Sarmah et al., 2024](https://arxiv.org/abs/2408.04948) — HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction
