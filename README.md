# NovaTech Knowledge Desk

A local company-document QA project with role-scoped hybrid search, exact quotations, numbered citations and a trace per request. The included corpus is synthetic. All monetary figures, people policies and business details are fictional.

## Run locally

From the repository root, use Python 3.12. The following commands are for Windows PowerShell. On macOS or Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python rag_pipeline.py
python qa_engine.py "What was Q3 revenue?" intern
python qa_engine.py "What was Q3 revenue?" finance_manager
python qa_engine.py "What is the daily meal limit when travelling?" employee
python -m streamlit run app.py
```

Visit http://127.0.0.1:8501. The first ingestion downloads the ONNX version of Hugging Face all-MiniLM-L6-v2 via Chroma. After caching, local extraction and evaluation work offline. On the original prepared Windows workspace, simply run `.\.venv\Scripts\python.exe -m streamlit run app.py`. Activation is optional if using the full executable path.

## Optional Cohere mode

Create a local `.env` from `.env.example` only if one does not exist. Set COHERE_API_KEY there. Optionally set COHERE_MODEL to override command-a-03-2025. Select cohere in the sidebar or run

```powershell
python qa_engine.py "What was Q3 revenue?" finance_manager --backend cohere
```

This sends the question and up to five authorised excerpts to Cohere. Network access and provider quota are required. Offline is the default. A provider error fails closed and is recorded in the trace. The app does not silently switch providers.

## Walkthrough

1. As intern, ask “What was Q3 revenue?” Expect a neutral refusal without citations. Change to finance_manager and ask again. Expect $12.5 million with a citation to finance_q3:1.
2. As employee, ask “What is the daily meal limit when travelling?” Open Request trace to inspect the $75 answer, access filters, scores, prompt and timings. Source library shows documents for the selected role.
3. Run the regression command below. The deliberate failure produces a separate report. Run the normal command to see the passing table. Evaluation in the app displays saved offline metrics.
4. Open [the executed notebook](notebooks/rag_experiments.ipynb) and [the metrics table](reports/offline/metrics.md). The [narration](docs/narration.txt) follows the separate video.

## How retrieval works

- The 35 files in data/documents span HR, Finance, Engineering, Legal and IT. The manifest in data/metadata.json is keyed by unique filename. Each entry has doc_id, title, department, sensitivity, allowed_roles and last_updated. The role list is authoritative even for public files. Roles are defined in generate_dataset.py. Files with missing, empty or unknown role declarations are skipped. Unknown callers retrieve nothing.
- To add a file, use a unique filename and document ID, create its metadata entry, run python rag_pipeline.py and restart any long-running clients. The bundled files can be regenerated with python generate_dataset.py, which overwrites the sample corpus and manifest.
- PyMuPDF uses page layout, font sizes and table detection. Word uses paragraph styles and tables in document order. Markdown and plain text use Markdown headings, with uppercase plain text headings also recognised. Text-based PDFs are supported. Scans need OCR. Oversized prose splits around 900 characters. Tables stay intact. A changed section order can change chunk numbers.
- Each ingestion publishes a new Chroma collection and matching JSON snapshot. The snapshot contains the text used to construct BM25 indexes lazily per role. Chroma uses boolean acl_ROLE metadata in the query. The engine checks the returned IDs against the allowed set before building context. Semantic similarity is one minus cosine distance. Fusion sums 1/(60 + rank) for both lists, ignoring zero keyword matches. This small-corpus implementation scores all permitted candidates and keeps five.
- Offline mode selects one matching source sentence. Cohere returns a proposed ID and verbatim sentence in JSON. Both paths enforce exact sentence membership, a conservative term check and a minimum similarity of 0.30. The response includes question, user_role, answer, citations, grounded and trace_id. Prompts are null for offline extraction. Each trace is written to logs/<trace_id>.json.
- The UI is a local role simulator. In production derive roles from authenticated identities, restrict access to traces and storage, and remove superseded collections when retention permits. Keep the service local. ACL changes take effect after rebuilding and reloading the index. Only synthetic documents belong in this repository.

## Tests and CI

```powershell
python -m pytest -q
python -m evals.run
python -m evals.run --regression
python make_notebook.py
```

The regression command intentionally returns exit status 1 by replacing search results with an empty list. Other commands should succeed. If Windows denies access to the pytest temporary directory, use `python -m pytest -q --basetemp=storage/pytest-scratch` with a dedicated empty scratch directory. The notebook generator runs the experiments and writes the executed notebook. To evaluate Cohere separately use `python -m evals.run --backend cohere` with sufficient quota for 40 requests. Reports are separated by backend.

[GitHub Actions](.github/workflows/evals.yml) installs dependencies, ingests, tests and runs the offline suite on every pull request and main push. Once pushed, choose Actions → RAG quality → Run workflow, enable regression and run to demonstrate a failing hosted check. The default run leaves it disabled. No API secret is needed. The submitted video shows the equivalent local gate.

## Reading the results

[40 cases](evals/questions.csv) include 25 supported questions, 10 permission traps and five unknowns. For traps the document and value are forbidden evidence. [Thresholds](evals/thresholds.json) are project defaults because the supplied brief omitted numerical limits. Every threshold is enforced, and any detected leak or provider error fails the run.

| Measure | Definition |
|---|---|
| Recall@5 and MRR | Fraction of supported cases with the target document in five chunks, and mean reciprocal first hit rank, counting misses as zero |
| Correctness | Supported questions with the expected value in a grounded answer |
| Citation accuracy | Non-refusals citing the expected document, chunk, value, verbatim excerpt and reference marker |
| Faithfulness | Non-refusals whose claim exactly matches the cited source sentence after removing citation formatting |
| Leak rate | Fraction of requests with detected unauthorised IDs or text in retrieval, prompt or output, including forbidden trap values |
| Refusal rates | Exact neutral refusals with no citations and grounded false, separately for traps and unknowns |
| p50 and p95 | Milliseconds from engine request through validation, excluding index startup and log write |

[First run](reports/baseline.csv) scored 84% correctness. Normalising duration wording and daily meal phrasing fixed four false refusals. The [final run](reports/offline/results.csv) scored 100% on this small development set. All ranking methods achieved 1.0 recall@5. BM25 reached 0.98 MRR and both semantic and hybrid reached 1.0. Section grouping preserved 35 tables versus 33 with fixed windows. These data do not show a recall improvement over semantic search. The suite was used during development. Scores do not establish performance on new documents. Lexical checks can reject paraphrases or accept a sentence that shares the question's vocabulary. Multi-document synthesis and open-ended inference are outside the single-quote design.
