# GovPoc: Legal Alert Impact Analysis

A multi-agent retrieval and LLM-reasoning pipeline that reads a UK legal news alert (a government or regulator update, a court judgment, or a legislation change) and works out which Practical Guidance documents, and which sections inside them, need an editorial update. For each affected section it drafts a WHERE / WHAT / WHY change suggestion grounded in the retrieved evidence.

[![CI](https://github.com/vishnu14377/GovPoc/actions/workflows/ci.yml/badge.svg)](https://github.com/vishnu14377/GovPoc/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Google ADK](https://img.shields.io/badge/agents-Google%20ADK-4285F4?logo=google&logoColor=white)
![Qdrant](https://img.shields.io/badge/vector%20store-Qdrant%20%28embedded%29-DC244C)
![OpenAI API](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Azure%20OpenAI-412991?logo=openai&logoColor=white)
![Status](https://img.shields.io/badge/status-proof%20of%20concept-lightgrey)

---

## Overview

Practical Guidance (PG) documents are long-form legal practice notes. They go out of date whenever a regulator publishes guidance, a court hands down a judgment, or legislation changes, and finding the affected notes is slow manual triage across a large corpus.

This proof of concept automates that triage. It parses the incoming alert XML, uses an LLM to pick and summarise the source material the alert links to, and runs a three-level retrieval funnel over a section-chunked vector index of the PG corpus. An LLM then judges each candidate section for impact and drafts a change suggestion. Every retrieval stage records its ranks and scores, and the evaluation scripts score retrieval and matching against a golden data set (GDS) of expected PG documents per alert, so each design change can be measured. The PG corpus, the alerts and the GDS are user-supplied: none of them is in this repository, and the GDS is read from a JSON file at runtime (`data/gds.example.json` shows the format with fake IDs).

The repository contains three pipelines that share most agents:

| Alert type | Entry point | Processing | Retrieval |
|---|---|---|---|
| Government / regulator news | `run_government.py`, `run_parallel_gov.py` | LLM link selection, source fetching, practice-area-specific query generation | Multi-query L1, then a full-document L2 filter, then a source-chunk L3 filter |
| Case law | `run_with_bm25.py` | Case lookup in SQLite, paragraph chunking, LLM case summary | L1 summary search, then semantic plus BM25 at L2, then per-paragraph search at L3 |
| Legislation (semantic only) | `run_no_bm25.py` | Retrieval text built from alert metadata | Single-pass semantic search with a citation safety net |

The Government pipeline is the most developed of the three and is what the evaluation scripts target.

## Key features

- **LLM-guided source acquisition.** Prompt 1 sorts an alert's links into accessible, inaccessible and not relevant. `tools/document_fetcher.py` extracts text from PDF, Word and HTML, and follows redirects, including shortlinks. On an HTML landing page it fetches the first linked PDF, unless the page links more than 10 PDFs, in which case it keeps the page text. It skips a configured list of blocked and login-only domains.
- **Multi-query expansion.** A Prompt 2 variant for each practice area turns each source into a dense retrieval paragraph, keyword phrases and alternative phrasings. Each of the three is embedded and searched separately. A document found by more than one query gets a multiplicative boost (`score x 1.25^(hits - 1)`).
- **Three-level retrieval funnel** (`tools/government_retrieval.py`). Each level searches only the survivors of the level before it, using Qdrant payload filters on `doc_id`. You can switch each level on or off, cap it, or apply a median-by-rank cut through environment variables, which makes ablation runs easy.
- **Hybrid lexical and semantic cascade for case law** (`tools/retrieval_with_bm25.py`). L2 min-max normalises semantic scores and BM25 scores over PG keywords extracted at runtime, then combines them. A citation safety net adds PG documents whose citations overlap the alert's citations.
- **Round-up handling.** When a daily digest alert has no links, the pipeline detects it and splits it into its individual items. Prompt 2 then runs once per item, so each query covers a single topic.
- **Practice-area routing.** Banking & Finance, Financial Services and Dispute Resolution each have their own Prompt 2, matching prompt and reasoning prompt. The practice area comes from `GOV_PA`, then the alert-ID map in the GDS file, then a default (`tools/pa_resolver.py`).
- **Section-level grounded matching.** The PG XML is parsed into sections, and each section is judged by an LLM call in a thread pool (`MATCHING_CONCURRENCY`). Sections pass when judged HIGH or MEDIUM. You can switch to HIGH-only gating and cap the number of matched documents per alert.
- **Structured change suggestions.** Each suggestion has `change_type` (UPDATE, ADD or REMOVE), `where`, `what_to_change`, `suggested_text`, `why` and a priority. The parser normalises the slightly different output schemas of the practice-area prompts.
- **Batch execution.** `run_parallel_gov.py` runs a folder of alerts on a thread pool with a timeout for each alert.
- **Evaluation harness.** Reports retrieval recall, matching recall and precision for each alert and in aggregate, the stage position of every expected document, and an optional `.xlsx` export.
- **Operational logging.** Log files rotate and are thread-safe, with one file per alert under a folder per practice area. Every line carries `alert_id`, `practice` and `step` fields. Rank and score are logged at each stage, and the source chunks are dumped for each alert.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline indexing"]
        PGX["PG document XMLs"] --> ING["ingest.py<br/>load_pg_corpus.py"]
        CCX["Court case XMLs"] --> ING
        ING --> SQL[("SQLite<br/>pg_docs.db, court_cases.db")]
        ING --> QD[("Qdrant, embedded<br/>pg_chunks, case_doc_index")]
    end

    subgraph runtime["Runtime pipeline: Google ADK SequentialAgent"]
        ALERT["Alert XML"] --> PARSE["Ingestion, filter and<br/>alert parsing agents"]
        PARSE --> PROC["Processing agent<br/>government, case or legislation"]
        PROC --> RET["Retrieval agent<br/>L1, L2, L3"]
        RET --> MATCH["Matching agent<br/>section-level judgement"]
        MATCH --> REASON["Reasoning agent<br/>change suggestions"]
        REASON --> REP["Report agent"]
    end

    CHAT["Chat model<br/>OpenAI or Azure OpenAI"]
    EMB["Embeddings API<br/>OpenAI or OpenAI-compatible"]

    ING -->|"embed PG sections and cases"| EMB
    PARSE -->|"key holdings, fast tier"| CHAT
    PROC -->|"fetch linked sources"| WEB["Regulator and government<br/>web pages, PDFs, Word files"]
    PROC -->|"link selection, query texts, case summaries"| CHAT
    PROC -->|"query and full-document vectors"| EMB
    PROC -->|"case text lookup"| SQL
    RET -->|"embed L3 source chunks"| EMB
    RET --> QD
    RET -->|"PG source file paths"| SQL
    MATCH -->|"parse sections"| PGX
    MATCH --> CHAT
    REASON --> CHAT
    REP --> OUT["JSON reports<br/>data/reports"]
    OUT --> EVAL["evaluate_gov.py<br/>generate_gov_excel.py"]
    GDS["GDS JSON file<br/>user-supplied"] --> EVAL
    GDS -.->|"alert ID to practice area"| PROC
```

| Component | Responsibility | Key files |
|---|---|---|
| Indexing | Parse PG and case XML, write SQLite metadata, embed one chunk per top-level PG section into `pg_chunks` and one vector per case into `case_doc_index` | `ingest.py`, `load_pg_corpus.py`, `tools/xml_parsers.py`, `tools/xml_namespaces.py` |
| Alert intake | Load the alert file, run the passthrough filter, detect the alert type, extract metadata, citations and links, and add LLM-extracted key holdings and key phrases (fast model) | `agents/alert_ingestion.py`, `agents/filter_agent.py`, `agents/alert_processing.py`, `agents/government_alert_parsing.py`, `tools/government_xml_parsers.py`, `tools/legislation_xml_parsers.py` |
| Government processing | Resolve the practice area, run Prompt 1 (link selection), fetch sources, run Prompt 2, split round-ups and build query and full-document embeddings | `agents/government_processing.py`, `tools/document_fetcher.py`, `tools/pa_resolver.py` |
| Case and legislation processing | Look up cases by citation then by ID, chunk paragraphs (2,500 chars with 400 overlap), write LLM summaries, pool sliding-window document embeddings and extract keywords | `agents/case_processing.py`, `agents/legislation_processing.py`, `tools/chunking.py` |
| Retrieval | Government funnel, case-law cascade with BM25, semantic-only search, plus shared Qdrant and citation helpers | `tools/government_retrieval.py`, `tools/retrieval_with_bm25.py`, `tools/retrieval_no_bm25.py`, `tools/retrieval.py`, `tools/pg_keywords.py` |
| Matching | Parse each candidate PG XML into sections, judge every section with the LLM in parallel, gate on match strength | `agents/matching.py`, `prompts/matching.py` |
| Reasoning | Turn matched sections into WHERE / WHAT / WHY suggestions and normalise the output schema | `agents/reasoning.py`, `prompts/reasoning.py` |
| Reporting | Build the final JSON report with stage ranks for every candidate and write it to disk | `agents/report.py` |
| LLM and embeddings clients | Chat client for OpenAI or Azure ("fast" and "strong" tiers), batched synchronous embeddings client, embedded Qdrant singleton | `tools/llm_helper.py`, `tools/embeddings.py` |
| Evaluation and diagnostics | Load and validate the GDS, recall and precision against it, Excel summaries, round-up split diagnostics | `tools/gds.py`, `evaluate_gov.py`, `precision_gov.py`, `generate_gov_excel.py`, `roundup_split_diagnostic.py`, `make_single_section_alert.py` |

## Request flow: Government alert

```mermaid
sequenceDiagram
    autonumber
    participant CLI as run_government.py
    participant GP as GovernmentProcessingAgent
    participant LLM as Chat model
    participant WEB as Source websites
    participant EMB as Embeddings API
    participant GR as GovernmentRetrievalAgent
    participant Q as Qdrant pg_chunks
    participant M as MatchingAgent
    participant R as ReasoningAgent
    participant RP as ReportAgent

    CLI->>GP: alert_metadata from the ingestion and parsing agents
    GP->>LLM: Prompt 1 - classify alert links
    loop each source (accessible link, round-up item, or the alert text alone)
        opt source is an accessible link
            GP->>WEB: fetch PDF, Word or HTML text
        end
        GP->>LLM: Prompt 2 for the resolved practice area
    end
    GP->>EMB: embed dense paragraph, keyword phrases, alternative phrasings
    GP->>EMB: embed each fetched source as one full-document vector
    GP->>GR: query vectors, full-document vectors, fetched text
    GR->>Q: L1 search over all PG chunks, one query per text
    GR->>Q: L2 full-document search, L1 survivors only
    GR->>EMB: embed source chunks of 2500 chars with 400 overlap
    GR->>Q: L3 chunk search, L2 survivors only
    alt GOV_RETRIEVAL_ONLY=1
        GR-->>CLI: candidates and funnel counts, recall against the GDS file
    else full pipeline
        GR->>M: candidate PG docs with stage ranks
        loop each candidate PG doc
            M->>LLM: judge each section in a thread pool
        end
        M->>R: matched sections with evidence
        R->>LLM: change suggestion per matched section
        R->>RP: suggestions
        RP-->>CLI: final report JSON
    end
```

### Retrieval funnel (Government alerts)

```mermaid
flowchart TD
    QT["Three query texts per source<br/>dense paragraph, keywords, alternatives"] --> L1["L1: search every PG chunk<br/>up to 500 chunk hits per query, best score per doc<br/>x1.25 boost per extra query that found the doc"]
    L1 -->|"top 100, or top half by rank"| L2["L2: full source-document vector<br/>searched within L1 survivors only<br/>docs with no hit are dropped<br/>score = 0.6 x L1 + 0.4 x L2"]
    L2 --> L3["L3: source text chunked 2500 / 400<br/>each chunk searched within L2 survivors<br/>keep docs whose best chunk clears GOV_L3_MIN_COSINE"]
    L3 --> MT["Section-level LLM matching"]
    L2 -.->|"fetched text under 800 chars:<br/>skip L3 and keep L2 order"| MT
```

All of the numbers in the diagram are code defaults that you can override with environment variables (see [Configuration](#configuration)).

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python (CI runs 3.11 and 3.12) |
| Agent orchestration | Google ADK 2.x (`>=2.16,<3`): `SequentialAgent`, custom `BaseAgent` subclasses, `InMemorySessionService` |
| Chat LLM | OpenAI Chat Completions or Azure OpenAI through the `openai` SDK. Defaults: `gpt-5-mini` / `gpt-5` (OpenAI), `gpt-4o-mini` / `gpt-4o` (Azure) |
| Embeddings | OpenAI `text-embedding-3-large` by default, through the public OpenAI API or any OpenAI-compatible endpoint, 3,072 dimensions by default, batched synchronous client |
| Vector store | Qdrant in embedded local mode (`QdrantClient(path=...)`) |
| Metadata store | SQLite |
| Lexical retrieval | `rank-bm25` (BM25Okapi) |
| Document parsing | `xml.etree` (alert, PG and case XML), `pdfplumber`, `python-docx`, `beautifulsoup4`, `requests` |
| Evaluation output | `openpyxl` |
| Tests | `pytest` |
| Configuration | `python-dotenv` |
| CI | GitHub Actions |

## Project structure

```
.
├── run_government.py              # Government alert pipeline, full or retrieval-only
├── run_parallel_gov.py            # Runs a folder of Government alerts on a thread pool
├── run_with_bm25.py               # Case-law pipeline, L1 -> L2 (semantic + BM25) -> L3
├── run_no_bm25.py                 # Semantic-only pipeline wired with the legislation processor
├── ingest.py                      # Indexes PG and court-case XML into SQLite and Qdrant
├── load_pg_corpus.py              # PG corpus loader: ID normalisation, de-dup, exclude list, xlsx GDS check, --commit
├── evaluate_gov.py                # Recall and precision against the GDS, per-stage positions, xlsx
├── generate_gov_excel.py          # Summary workbook (TP / FP / FN, accuracy, precision, recall)
├── precision_gov.py               # Quick precision and recall tally over report_*.gov.json
├── roundup_split_diagnostic.py    # Read-only: shows how a round-up alert splits into items
├── make_single_section_alert.py   # Reduces a round-up alert XML to one item for scoring
├── fix_securitisation_docids.py   # One-off repair: re-keys a PG document stored under a bare ID
├── agents/                        # Google ADK agents, one per pipeline stage
├── tools/                         # Parsers, chunking, embeddings, retrieval, fetcher, logging
│   ├── gds.py                     # GDS and exclude-list loaders and validation
│   ├── xml_namespaces.py          # Corpus XML namespace URIs, with env overrides
│   └── test_logging_format.py     # Self-check for the log line format and chunk logger
├── prompts/                       # Prompts for case summary, matching and reasoning, per practice area
├── tests/                         # pytest suite (loaders, evaluation scripts, embeddings and XML config)
├── data/
│   ├── gds.example.json           # GDS format, fake IDs only
│   └── pg_exclude.example.json    # Exclude-list format, fake IDs only
├── requirements.txt
├── requirements-dev.txt           # requirements.txt plus pytest
├── pytest.ini
├── .env.example                   # Every environment variable the code reads (defaults or placeholders, no secrets)
└── .github/workflows/ci.yml       # Install, compile, import smoke test, CLI parse, self-check, pytest
```

Everything under `data/` except the two example files is gitignored. At runtime it holds your GDS (`data/gds.json`) and exclude list, the SQLite databases, the Qdrant store, extracted text, logs and reports.

## Getting started

> The end-to-end commands below need your own source XML corpus (alerts, PG documents and court cases), your own GDS file and API credentials. None of these is in this repository. The pipeline commands have not been run as part of preparing this README. CI checks installation, compilation, module imports, CLI argument parsing, the logging self-check and the pytest suite.

### Prerequisites

- Python 3.11 or 3.12
- An OpenAI API key, or another OpenAI-compatible endpoint (Azure OpenAI is also supported for chat). See `OPENAI_BASE_URL` under [Configuration](#configuration)
- The PG document XMLs, plus court-case XMLs if you run the case-law pipeline. The parsers expect the XML namespaces in `tools/xml_namespaces.py`; override them with the `XML_NS_*` variables if your schema differs
- For evaluation: a GDS file listing the expected PG documents per alert

### Install and configure

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in credentials and paths

# Evaluation data (both files are gitignored): start from the fake examples
cp data/gds.example.json data/gds.json                  # your alerts and expected PG documents
cp data/pg_exclude.example.json data/pg_exclude.json    # optional: PG documents to skip at load time
```

The GDS has one entry per (alert, expected PG document) pair with `practice_area`, `alert_id`, `echo_id` and optional `alert_title`, `pg_title` and `evaluate` fields. The expected document ID is `<practice_area>_PN_<echo_id>`. An entry with `"evaluate": false` is used only for the practice-area lookup. No script scores it: `evaluate_gov.py`, `precision_gov.py`, `generate_gov_excel.py` and the retrieval-only recall check all skip it. `tools/gds.py` validates the file and reports the entry index of any problem.

### Build the index (one-time)

```bash
# PG documents: one Qdrant point per top-level section, metadata in data/pg_docs.db
python ingest.py --batch-dir /path/to/pg_xmls --on-conflict replace

# Court cases (case-law pipeline only): full text in data/court_cases.db, one vector per case
python ingest.py --batch-dir /path/to/case_xmls --on-conflict replace

# Alternative for a practice-area folder with mixed filename conventions:
# normalises IDs to <PA>_PN_<id> and keeps the earliest version of each document
python load_pg_corpus.py --pa BANKINGANDFINANCE --folder /path/to/pg_xmls           # dry run
python load_pg_corpus.py --pa BANKINGANDFINANCE --folder /path/to/pg_xmls --commit
```

`load_pg_corpus.py` skips the PG document numbers in the exclude list: `--exclude-file PATH`, else `PG_EXCLUDE_PATH`, else `data/pg_exclude.json` if it exists. With no file it loads every document. An exclude file that is set explicitly but missing or invalid stops the script with an error.

`load_pg_corpus.py` can also check the folder against a GDS validation workbook with `--gds-workbook PATH`. This is a separate Excel file (`.xlsx` or `.xlsm`), not the JSON GDS, and has no environment-variable or default location. It reads one sheet per practice area: `Banking and Finance Alerts`, `Dispute Resolution Alerts` or `Financial Services Alerts` by default, or the sheet named by `--gds-sheet`. The header row needs an `ECHO ID` column and may have a `version before update` column (matched case-insensitively, by substring). For each listed document the script loads that version instead of the earliest one, and reports listed documents that are missing from the folder. A missing file, a non-Excel file (such as the JSON GDS), a missing sheet or a missing `ECHO ID` column stops the script with exit status 2.

The vector dimension is fixed when the collection is created. If you change `OPENAI_EMBED_MODEL` or `OPENAI_EMBED_DIM`, delete the Qdrant folder (`QDRANT_PATH`) and re-ingest.

### Run

```bash
# One Government alert, full pipeline
python run_government.py "data/Government alerts/GOVNewsAlert_<id>.xml"

# Retrieval only: prints the L1 / L2 / L3 funnel and recall against the GDS file
GOV_RETRIEVAL_ONLY=1 python run_government.py "data/Government alerts/GOVNewsAlert_<id>.xml" --gds data/gds.json

# A folder of Government alerts, two at a time, 30-minute timeout per alert
python run_parallel_gov.py --folder "data/Government alerts" --concurrency 2 --timeout 1800

# Case-law alert, cascade with BM25 at L2
python run_with_bm25.py /path/to/CaseNewsAlert_<id>.xml

# Semantic-only retrieval
python run_no_bm25.py /path/to/alert.xml
```

Outputs:

| File | Written by |
|---|---|
| `data/reports/<PRACTICE_AREA>/<alert_id>_<timestamp>.json` | `ReportAgent`, in every full pipeline |
| `data/reports/report_<alert_id>.gov.json` | `run_government.py`, full mode |
| `data/reports/retrieval_<alert_id>.gov.json` | `run_government.py`, retrieval-only mode |
| `data/reports/report_<alert_id>.with_bm25.json`, `report_<alert_id>.no_bm25.json` | the case-law and semantic-only runners |
| `data/logs/<PRACTICE_AREA>/<short-id>.log` and `data/logs/Chunks/<short-id>_chunk.log` | `tools/logging_setup.py` |

`<alert_id>` is the alert's document identifier, read from the alert XML. Reports store it as `alert.lni_id`.

### Evaluate

```bash
python evaluate_gov.py --all                                  # every report under data/reports/
python evaluate_gov.py --all --xlsx data/reports/gov_eval.xlsx
python generate_gov_excel.py --xlsx data/reports/gov_summary.xlsx --pa BANKINGANDFINANCE
python precision_gov.py                                       # flat report_*.gov.json files only
```

The scripts that use the JSON GDS (`evaluate_gov.py`, `precision_gov.py`, `generate_gov_excel.py`, `run_government.py` and `run_parallel_gov.py`) read `--gds PATH`, else `GDS_PATH`, else `data/gds.json`. The practice-area lookup (`tools/pa_resolver.py`) reads `GDS_PATH`, else `data/gds.json`, in every pipeline. `load_pg_corpus.py` does not read the JSON GDS; see its `--gds-workbook` option above. `evaluate_gov.py`, `generate_gov_excel.py` and `precision_gov.py` exit with status 2 when the file is missing (the message points to the template) or invalid (the message names the bad entry). `run_government.py` and `run_parallel_gov.py` do the same when a GDS path is set explicitly. With no GDS at the default location they still run, and the retrieval-only recall check is skipped. `generate_gov_excel.py` computes true negatives and accuracy from `--total-pg-docs` (default 790), so set it to the size of your indexed corpus.

### Debugging a retrieval miss

The Government retrieval writes the L1 and L2 survivors to the alert's log file, followed by the top 15 final candidates with their rank at every stage:

```
=== L1 findings (top N) ===
L1#<rank> <doc_id> cos=<score>
=== L2 findings (top N) ===
L2#<rank> <doc_id> sem=<score>
=== L3 / FINAL docs (top 15) ===
[#<n>] <doc_id> score=<final> | L1#<rank>/<score> L2#<rank>/<score> L3#<rank>/<score> | <title>
```

- **Missing from the L1 findings.** None of the Prompt 2 query texts ranked the document highly enough. Check `GOV_L1_TOP_K`, `L1_CHUNK_LIMIT` and the generated query texts.
- **In the L1 findings but not the L2 findings.** None of the document's chunks were in the top `L2_CHUNK_LIMIT` hits for the full-document vector, so L2 dropped it, or `GOV_L2_MEDIAN_CUT=1` cut it.
- **In the L2 findings but not the final list.** L3 dropped it, or `GOV_FINAL_TOP_N` capped the list. Check `GOV_L3_MIN_COSINE`, try `GOV_L3_KEEP_ALL=1`, or check whether the source fetch came back thin.
- **`L2#0` or `L3#0` on the final line.** That level did not run: it was disabled, there was no fetched text, or the thin-fetch guard skipped it.
- **Isolating one level.** Switch levels off individually with `GOV_L1_ENABLED`, `GOV_L2_ENABLED` and `GOV_L3_ENABLED`.

## Configuration

`.env.example` lists every variable the code reads, with the code's default or a placeholder. These are the ones that matter most:

| Name | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Chat key when Azure isn't configured. The embeddings client always uses it |
| `OPENAI_BASE_URL` | No | OpenAI-compatible base URL, used as-is by the embeddings client and the non-Azure chat client. Unset means the public OpenAI API (`https://api.openai.com/v1`) |
| `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | No | When both are set, chat calls go to Azure OpenAI |
| `AZURE_OPENAI_API_VERSION` | No | Azure API version (default `2024-12-01-preview`) |
| `OPENAI_FAST_MODEL`, `OPENAI_STRONG_MODEL`, `AZURE_FAST_MODEL`, `AZURE_STRONG_MODEL` | No | Model names for each tier. The "fast" tier extracts key holdings; every other LLM step uses "strong" |
| `OPENAI_EMBED_MODEL`, `OPENAI_EMBED_DIM` | No | Embedding model or deployment name (default `text-embedding-3-large`) and dimension (default 3072) |
| `EMBED_EXTRA_HEADERS` | No | JSON object of extra HTTP headers sent with every embeddings request, for gateways that need one. No default |
| `OPENAI_EMBED_MAX_CHARS`, `OPENAI_EMBED_BATCH`, `OPENAI_EMBED_TIMEOUT` | No | Per-input clip length (30,000), batch size (64) and HTTP timeout (600 s) |
| `QDRANT_PATH` | No | Embedded Qdrant folder (default `data/qdrant_openai`) |
| `PG_DOCS_DIR` | Recommended | Folder of PG XMLs. Matching uses it to find files whose ingest-time absolute paths no longer exist |
| `CC_DB_PATH`, `PG_DB_PATH`, `PARSED_TXT_DIR` | No | Overrides for the SQLite and text locations that the read helpers use |
| `GDS_PATH` | For evaluation | GDS JSON file (default `data/gds.json`). The evaluation and run scripts also accept `--gds` |
| `PG_EXCLUDE_PATH` | No | Exclude list for `load_pg_corpus.py` (default `data/pg_exclude.json` if present). Also `--exclude-file` |
| `XML_NS_METADATA`, `XML_NS_JURISINFO`, `XML_NS_COURTCASE`, `XML_NS_PG_PRECEDENT`, `XML_NS_PG_KH` | No | Override the corpus XML namespace URIs in `tools/xml_namespaces.py`. They must match the namespaces declared in your XML |
| `GOV_PA` | No | Forces the practice area (`BANKINGANDFINANCE`, `FINANCIALSERVICES` or `DISPUTERESOLUTION`) |
| `GOV_RETRIEVAL_ONLY` | No | `1` stops after retrieval and prints recall |
| `GOV_L1_ENABLED`, `GOV_L1_TOP_K`, `GOV_L1_MEDIAN_CUT`, `GOV_MIN_COSINE`, `GOV_BOOST_MULTIPLIER`, `L1_CHUNK_LIMIT` | No | Level 1 settings |
| `GOV_L2_ENABLED`, `GOV_L1_WEIGHT`, `GOV_L2_WEIGHT`, `GOV_L2_MEDIAN_CUT`, `L2_CHUNK_LIMIT` | No | Level 2 settings |
| `GOV_L3_ENABLED`, `GOV_L3_CHUNK_SIZE`, `GOV_L3_CHUNK_OVERLAP`, `GOV_L3_CHUNK_LIMIT`, `GOV_L3_MIN_COSINE`, `GOV_L3_MIN_FETCH_CHARS`, `GOV_L3_KEEP_ALL`, `GOV_FINAL_TOP_N` | No | Level 3 settings and the final candidate cap |
| `L1_LIMIT`, `L2_LIMIT`, `L3_PER_CHUNK_LIMIT`, `L2_PER_DOC_CHUNK_LIMIT`, `L1_MIN_COSINE`, `L3_MIN_COSINE`, `L2_W_SEM`, `L2_W_BM25`, `L3_MAX_CASE_CHUNK_QUERIES`, `CITATION_PROMOTE`, `RETRIEVAL_TOP_K` | No | Settings for the case-law cascade and the semantic-only search. The Government L1 cap falls back to `RETRIEVAL_TOP_K` when `GOV_L1_TOP_K` is unset |
| `MATCHING_CONCURRENCY`, `GOV_MATCH_MIN_STRENGTH`, `GOV_MATCH_TOP_K` | No | Matching thread pool size (5), strength gate (`MEDIUM` or `HIGH`) and per-alert document cap |
| `LOG_LEVEL_CONSOLE`, `LOG_LEVEL_FILE`, `LOG_DIR`, `LOG_FILE`, `LOG_PER_PA`, `LOG_MAX_BYTES`, `LOG_BACKUP_COUNT` | No | Logging settings |
| `CC_OUTPUT_DIR`, `PG_OUTPUT_DIR`, `PG_SECTION_HARD_CAP` | No | Text output folders for `ingest.py`, and the character cap above which a PG section is split |

## Testing

CI (`.github/workflows/ci.yml`) runs on every push to `main` and on every pull request, on Python 3.11 and 3.12, with read-only permissions. It needs no credentials and no network beyond `pip`:

1. `pip install -r requirements-dev.txt`
2. `python -W error::SyntaxWarning -m compileall -q -f .`
3. Import every module under `tools/`, `agents/` and `prompts/`, which catches missing dependencies and broken imports
4. `--help` on each argparse-based script
5. `python -m tools.test_logging_format`, which checks the log line format, the practice-area codes, the runtime-config block and the chunk-logger output
6. `python -m pytest`, which covers:
   - GDS and exclude-list loading: path precedence, validation errors, the example files
   - practice-area lookup from the GDS file
   - `evaluate_gov.py`, `precision_gov.py`, `generate_gov_excel.py`, `run_government.py` and `load_pg_corpus.py` run as subprocesses against temporary GDS, report and corpus files, including the missing-file errors and the `--gds-workbook` layout checks
   - embeddings configuration, including one request from the real OpenAI SDK to a local stub server on 127.0.0.1 that checks the URL path and extra headers
   - XML namespace overrides and document-type detection on small generated XML files

Run the same checks locally:

```bash
pip install -r requirements-dev.txt
python -W error::SyntaxWarning -m compileall -q -f .
python -m tools.test_logging_format
python -m pytest
```

Parser tests cover only document-type detection. There are no tests for retrieval scoring, parser field extraction or the agents. Retrieval quality is measured with the evaluation scripts against the GDS, which needs the corpus.

## Design decisions and tradeoffs

- **Section-level PG vectors instead of whole-document vectors.** `ingest.py` stores one chunk per top-level PG section, with the heading prepended. Retrieval therefore returns section-level evidence, and the matching agent can judge the same units that an editor would update.
- **A funnel of filters, each scoped to the previous survivors.** L2 and L3 search only the documents that survived the level before (a Qdrant `doc_id` filter). Each signal (query paraphrases, full source document, source chunks) acts as a vote, and the cost of the later levels stays bounded. Because each level can be toggled, its contribution to recall can be measured on its own.
- **LLM query expansion before retrieval.** An alert and the practice note it affects can describe the same point in different words. Prompt 2 produces three differently phrased query texts, and documents that several of them find are boosted. This is a form of multi-query fusion.
- **Embedded Qdrant and SQLite.** The proof of concept runs with no extra infrastructure. The catch is that embedded Qdrant allows one process per data folder, so `run_parallel_gov.py` gets its concurrency from threads inside one process. The embedding calls are blocking HTTP, so threads overlap them well.
- **Degrade gracefully instead of failing hard.**
  - If Prompt 1 fails, every link is treated as accessible.
  - If a fetch fails, Prompt 2 still runs on the alert text, and the L2 vector falls back to the dense paragraph.
  - If the fetched text is thin, L3 is skipped and the L2 order is kept.
  - If a PG XML can't be located, matching uses the retrieved chunk previews where they exist (case-law and semantic-only pipelines). Otherwise it skips the document with a warning.

  The tradeoff is that these failures show up only in the logs, not as errors.

## Known limitations

- The PG corpus, alerts and GDS aren't included, so the pipelines can't run end to end from this repository alone.
- The parsers target one XML schema: the namespace URIs in `tools/xml_namespaces.py` and the element names in the parsers. A corpus with a different schema needs the namespace overrides at least, and possibly parser changes.
- An alert that isn't in the GDS file defaults to Banking & Finance unless `GOV_PA` is set.
- Embedding inputs are clipped at 30,000 characters, but the default PG section split threshold is 32,000, so the tail of a very long section is not embedded.
- For Government alerts, the matching evidence is the Prompt 2 dense paragraph with a fixed nominal relevance score, not the source chunks retrieved at L3.
- The fetcher's blocked and login-only domain lists are hard-coded in `tools/document_fetcher.py`.
- With `google-adk` 2.x, `SequentialAgent` emits a deprecation warning at startup.
- `precision_gov.py` and `fix_securitisation_docids.py` are one-off helpers kept for reference.
- Automated tests cover the logging contract, the data loaders, the evaluation scripts, the embeddings and XML namespace configuration, and document-type detection. They do not cover retrieval scoring, parser field extraction or the agents.

### Possible next steps (not implemented)

- Add synthetic XML fixtures and unit tests for parser field extraction, chunking and the L1 / L2 / L3 scoring.
- Move the fetcher's domain lists into configuration.
- Move from `SequentialAgent` to the newer ADK workflow API.
