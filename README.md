# Prompt Automation Challenge – Intelligent AI and Quantum Automation Risk Analyzer

An intelligent, security-hardened Python application built with **LangChain** and the **Google Gemini API** to evaluate the feasibility, advantages, disadvantages, operational/clinical/technical risks, and human-in-the-loop (HITL) governance required to automate low-, medium-, and high-criticality tasks.

---

## 1. Project Overview

The **AI and Quantum Automation Risk Analyzer** provides a structured, Pydantic-validated evaluation engine across three core automation domains:

1. **Task 1 — Medium-Criticality E-Commerce Automation** (`EcommerceAnalysisChain`)
2. **Task 2 — High-Criticality Medical Automation** (`MedicalAnalysisChain`)
3. **Task 3 — Classical AI vs. Quantum Computing Comparison** (`QuantumComparisonChain`)

Each domain is implemented as a modular **LangChain Expression Language (LCEL)** pipeline (`ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output`) orchestrated by `RiskAnalysisOrchestrator`, guarded by defense-in-depth input/output security checks, monitored with execution telemetry, and exported to **Markdown (`.md`)**, **JSON (`.json`)**, and **plain-text (`.txt`)** reports.

---

## 2. Problem Statement

Organizations adopting generative AI and exploring quantum computing face two major engineering risks:

- **Unsafe over-automation**: Delegating financial transactions, pricing changes, or clinical decisions directly to probabilistic LLMs without deterministic bounds, human approval queues, PHI scrubbing, or prompt-injection defenses leads to financial loss, compliance breaches, and patient safety hazards.
- **Technological hype & misallocation**: Treating NISQ-era quantum computers as drop-in replacements for classical AI causes wasted R&D and misjudged feasibility across low-, medium-, and high-criticality workloads.

A rigorous evaluation framework is required to assess automation feasibility systematically while enforcing domain-specific safety invariants in code—not solely in prompt prose.

---

## 3. Objectives

- Deliver accurate, technically specific automation risk analyses across **E-Commerce (medium criticality)**, **Medical (high criticality)**, and **Classical AI vs. Quantum Computing (low/medium/high criticality)**.
- Use modern **LangChain LCEL** and **Google Gemini** (`ChatGoogleGenerativeAI` with `method="json_schema"` native structured outputs) without deprecated chains or manual JSON parsing.
- Enforce deterministic code-level guardrails: zero direct financial execution in e-commerce, strict `decision_support_only` + PHI redaction in medicine, and strict NISQ scientific integrity in quantum evaluations.
- Provide resilient error classification, transient-only exponential-backoff retries, partial-failure suite reporting, and multi-format report exports (`.md`, `.json`, `.txt`).

---

## 4. System Architecture

```text
prompt-automation-challenge/
├── main.py                      # CLI entry point (--task, --prefix) & graceful exit handling
├── requirements.txt             # Core runtime & test dependencies
├── .env.example                 # Environment variable template (no real secrets)
├── .gitignore                   # Excludes .env, .venv, caches, and output/*
├── src/
│   ├── config.py                # Frozen Pydantic AppConfig, GeminiConfig, LoggingConfig
│   ├── llm.py                   # Cached GeminiClientFactory & GeminiChainExecutor (LCEL)
│   ├── orchestrator.py          # RiskAnalysisOrchestrator (security, chains, metrics, reports)
│   ├── chains/
│   │   ├── base.py              # BaseAnalysisChain(ABC, Generic[TOutput]) & shared guardrails
│   │   ├── ecommerce.py         # Task 1: risk-tier classifier & transaction-limit gates
│   │   ├── medical.py           # Task 2: PHI scrubbing, clinical boundaries, emergency escalation
│   │   └── quantum.py           # Task 3: multi-tier NISQ scientific rigor enforcement
│   ├── prompts/
│   │   ├── ecommerce.py         # Cached ChatPromptTemplate for Task 1
│   │   ├── medical.py           # Cached ChatPromptTemplate for Task 2
│   │   └── quantum.py           # Cached ChatPromptTemplate for Task 3
│   ├── schemas/
│   │   ├── common.py            # CriticalityLevel, RiskSeverity, non-empty list validators
│   │   ├── ecommerce.py         # EcommerceTaskInput, EcommerceTransactionLimits, EcommerceRiskAnalysis
│   │   ├── medical.py           # MedicalTaskInput, MedicalRiskAnalysis
│   │   └── quantum.py           # QuantumTaskInput, ComparisonMatrix, QuantumConceptsSummary, QuantumComparisonAnalysis
│   ├── security/
│   │   ├── input_validation.py  # NFKC normalization, bounds checks, validate_safe_path
│   │   ├── prompt_injection.py  # Multi-variant PromptInjectionDetector & validate_output_safety
│   │   └── secrets.py           # Secret masking, redact_phi, SecretMaskingFilter, RedactingFormatter
│   ├── utils/
│   │   ├── error_handler.py     # RiskAnalyzerError hierarchy, classify_llm_error, Tenacity policy
│   │   ├── logger.py            # RotatingFileHandler + console logging with secret/PHI redaction
│   │   └── metrics.py           # ExecutionMetrics, TaskExecutionRecord, genuine TokenUsage extraction
│   └── reports/
│       └── report_generator.py  # Path-safe atomic Markdown, JSON, and TXT exporter
├── tests/                       # 132 automated Pytest tests (mocked Gemini calls)
└── output/                      # Generated .md, .json, and .txt reports
```

### Execution Flow

1. **Configuration & Logging**: `load_config()` validates environment variables via Pydantic, registers secrets for masking, and configures `RedactingFormatter` + `SecretMaskingFilter`.
2. **Input Security Boundary**: `RiskAnalysisOrchestrator` (and standalone `BaseAnalysisChain` callers) normalize Unicode (NFKC), enforce length/key/depth limits, and scan payloads with `PromptInjectionDetector`.
3. **LCEL Pipeline Execution**: `GeminiChainExecutor` formats cached `ChatPromptTemplate` variables, reuses a cached `ChatGoogleGenerativeAI` client and `with_structured_output` schema binding, and retries only transient failures via Tenacity.
4. **Post-LLM Deterministic Guardrails**: Each chain enforces non-negotiable domain invariants (HITL downgrades, PHI scrubbing, emergency escalation, NISQ maturity caps) and runs `validate_output_safety`.
5. **Atomic Report Export**: `ReportGenerator` writes validated `.json`, `.md`, and `.txt` artifacts atomically via `tempfile.mkstemp` + `os.replace`.

---

## 5. Technology Stack

| Layer | Technology / Package |
| :--- | :--- |
| **Language** | Python 3.11+ (verified on Python 3.14.3) |
| **LLM & Orchestration** | `langchain>=1.2.10,<2.0.0`, `langchain-core>=1.4.1,<2.0.0`, `langchain-google-genai>=4.2.4,<5.0.0` |
| **Validation & Settings** | `pydantic>=2.12.5,<3.0.0`, `python-dotenv>=1.2.1,<2.0.0` |
| **Resilience & Retries** | `tenacity>=9.1.4,<10.0.0` |
| **Testing** | `pytest>=9.1.1,<10.0.0` |

---

## 6. LangChain and Gemini Integration

- **Cached Client Factory (`GeminiClientFactory`)**: Thread-safe lazy initialization of a single `ChatGoogleGenerativeAI` instance using `SecretStr` credentials, configured `model`, `temperature`, `max_output_tokens`, `timeout`, and SDK `max_retries=1` (single attempt so Tenacity controls retries cleanly).
- **LCEL Composition (`GeminiChainExecutor`)**:
  - Text pipeline: `ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser()`
  - Structured pipeline: `ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output(schema, method="json_schema", include_raw=True)`
- **Cached Schema Bindings & Prompts**: Prompt templates use `@lru_cache(maxsize=1)` and structured schema bindings are cached per `(output_schema, include_raw)` against the active `ChatGoogleGenerativeAI` instance.
- **No Deprecated APIs**: Zero use of `LLMChain`, `SequentialChain`, `ConversationChain`, or `json_mode`; no manual `json.loads` parsing in chain execution.

---

## 7. Explanation of All Three Tasks

### Task 1: Medium-Criticality E-Commerce Automation
- **Scope**: Order processing, inventory management, inventory forecasting, product recommendations, refund processing, fraud detection, payment verification, product categorization, dynamic pricing, customer support, and human approval mechanisms.
- **Risk-Tier Separation**: Distinguishes **low-risk reversible workflows** (recommendations, catalog tagging) from **medium-risk operational/financial workflows** (refunds, pricing deltas, payment verification, fraud screening, inventory mutations) via `operation_risk_tier` and `risk_based_automation_recommendations`.
- **Code Guardrails**: `can_execute_financial_transactions_directly` is locked to `False`; exceeding `EcommerceTransactionLimits` (refund value, order value, positive/negative price change %, fraud score, or irreversible flag) forces `AutomationLevel.HUMAN_IN_THE_LOOP`.

### Task 2: High-Criticality Medical Automation
- **Scope**: Appointment scheduling, medical record/report summarization, clinical decision support, prescription-related workflows, patient data management, medical image assistance, patient monitoring alerts, and emergency detection.
- **Administrative vs. Clinical Distinction**: Separates bounded operational automation (`administrative_automation_scope`: scheduling, registration routing, patient data indexing) from strictly advisory clinical support (`clinical_decision_making_boundaries`: diagnosis/prescription/emergency support).
- **Code Guardrails**: Enforces `operating_mode="decision_support_only"`, `autonomous_high_risk_decisions_prohibited=True`, `is_confirmed_medical_diagnosis=False`, `can_autonomously_prescribe_or_administer=False`, `audit_logging_enabled=True`, pre-inference & post-output PHI redaction, clinician sign-off gates, and deterministic emergency escalation (`CRITICAL` severity floor).

### Task 3: Classical AI vs. Quantum Computing Comparison
- **Scope**: Compares classical AI and present-day NISQ quantum computing across **low**, **medium**, and **high** criticality tiers across 10 matrix dimensions (computational capabilities, optimization, processing requirements, accuracy/reliability, hardware availability, scalability, practical applications, security/post-quantum cryptography, practical limitations, future possibilities) and 12 quantum concepts (including qubit instability, noise/decoherence, quantum error correction, and NISQ systems).
- **Structured Output**: Produces 5 `classical_ai_advantages`, 5 `quantum_computing_advantages`, 5 `key_comparison_points` per criticality tier, >= 5 `limitations`, risks, mitigations, and hybrid outlook.
- **Scientific Rigor**: Enforces `can_replace_classical_ai_currently=False`, `quantum_automatically_faster_claim_rejected=True`, `no_fabricated_benchmarks_confirmed=True`, downgrades `PRODUCTION_READY` claims to `EXPERIMENTAL_NISQ`, and caps `HIGH`-criticality quantum feasibility scores at `45`.

---

## 8. Security Features

- **Credential Protection**: API keys are stored in `pydantic.SecretStr`, never printed or hardcoded, rejected if equal to placeholder tokens, and masked in logs, exceptions, and exported reports via `SecretMaskingFilter`, `RedactingFormatter`, and `redact_secrets`.
- **Input Validation**: `normalize_unicode` applies NFKC normalization, rejects null bytes, and strips zero-width/bidi/control characters; `sanitize_and_validate_payload` enforces length (`4000`), key count (`30`), list length (`25`), and nesting depth (`4`) bounds.
- **Defense-in-Depth Prompt Injection Checks**: `PromptInjectionDetector` evaluates canonicalized, URL-decoded, HTML-entity-decoded, and Base64-decoded text across mapping keys and values. *(Note: Heuristic detection reduces risk as one layer of defense-in-depth and does not guarantee complete protection against novel adversarial inputs; post-LLM schemas and deterministic invariants remain authoritative.)*
- **PHI Redaction**: `redact_phi` and `contains_phi` scrub SSNs, emails, phone numbers, MRNs, DOBs, and labeled patient names before logging, external Gemini calls, and report persistence.
- **Output & Path Safety**: `validate_output_safety` blocks leaked secrets, internal prompt markers, XSS payloads, and unredacted PHI; `validate_safe_path` blocks traversal (`..`), URL-encoded `%` sequences, trailing dots/spaces, symlinks, Windows reserved device names, and disallowed extensions prior to atomic file writes.

---

## 9. Error Handling

- **Domain Exception Hierarchy (`src/utils/error_handler.py`)**: `RiskAnalyzerError` (auto-redacting secrets) branches into `ConfigurationError`, `SecurityGuardrailError`, `PromptFormattingError`, `ChainExecutionError`, `ReportGenerationError`, and `LLMIntegrationError` (`LLMAuthenticationError`, `LLMQuotaExhaustedError`, `LLMRateLimitError`, `LLMTimeoutError`, `LLMNetworkError`, `LLMServiceError`, `LLMInvalidResponseError`, `StructuredOutputValidationError`).
- **Transient-Only Retries**: Tenacity retries **only** `RETRYABLE_LLM_EXCEPTIONS` (`LLMRateLimitError`, `LLMTimeoutError`, `LLMNetworkError`, `LLMServiceError`) using `wait_exponential_jitter` up to `GEMINI_MAX_RETRIES`. Auth, quota, malformed JSON, schema validation, and security failures abort immediately without fabricating outputs.
- **Partial-Failure Suite Reporting & Graceful Exits**: `RiskAnalysisOrchestrator.run_all_tasks(..., continue_on_error=True)` preserves completed task artifacts, suppresses fake reports for failed tasks, marks suite status `partial_failure` / `failed`, and exits with code `1` cleanly from `main.py`.

---

## 10. Installation Instructions

```powershell
cd prompt-automation-challenge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Linux/macOS: `source .venv/bin/activate`)*

---

## 11. Environment Configuration

Copy `.env.example` to `.env` (gitignored) and configure your Gemini credentials and runtime thresholds:

```powershell
copy .env.example .env
```

Key variables supported in `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required for live calls)* | Google Gemini API key (never commit to git) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini chat model identifier |
| `GEMINI_TEMPERATURE` | `0.2` | Sampling temperature (`0.0`–`2.0`) |
| `GEMINI_MAX_OUTPUT_TOKENS` | `4096` | Maximum tokens generated per call |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Request timeout in seconds |
| `GEMINI_MAX_RETRIES` | `3` | Maximum Tenacity retries for transient errors |
| `APP_ENV` | `development` | `development`, `staging`, `production`, or `test` |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `LOG_TO_FILE` | `false` | Enable rotating log files under `LOG_DIR` |
| `OUTPUT_DIR` | `output` | Output directory for `.md`, `.json`, and `.txt` reports |
| `ECOMMERCE_MAX_AUTONOMOUS_REFUND` | `50.0` | Refund threshold before mandatory HITL approval |
| `ECOMMERCE_MAX_AUTONOMOUS_PRICE_CHANGE_PCT` | `10.0` | Price-change % threshold before HITL approval |
| `ECOMMERCE_MAX_AUTONOMOUS_ORDER_VALUE` | `250.0` | Order value threshold before HITL approval |
| `ECOMMERCE_FRAUD_RISK_THRESHOLD` | `0.70` | Fraud score threshold (`0.0`–`1.0`) for analyst hold |
| `ECOMMERCE_CURRENCY` | `USD` | ISO 4217 currency code |

---

## 12. Execution Instructions

- **Readiness check** (no API key required):
  ```powershell
  python main.py
  ```
- **Run an individual task or all three tasks against live Gemini API** (requires `GEMINI_API_KEY` in `.env`):
  ```powershell
  python main.py --task ecommerce --prefix live
  python main.py --task medical --prefix live
  python main.py --task quantum --prefix live
  python main.py --task all --prefix live
  ```

---

## 13. Testing Instructions

Run the complete mocked Pytest suite:

```powershell
pytest -v
```

Verified mocked test suite status: **132 passed, 0 failed, 0 skipped**.

---

## 14. Sample Outputs

Separate structured reports for all three tasks are exported in **Markdown**, **JSON**, and **TXT** formats under `output/`:

- **Task 1 — E-Commerce Automation Risk Analysis**:
  - [ecommerce_report.md](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/ecommerce_report.md)
  - [ecommerce_report.json](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/ecommerce_report.json)
  - [ecommerce_report.txt](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/ecommerce_report.txt)
- **Task 2 — Medical Automation Safety Analysis**:
  - [medical_report.md](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/medical_report.md)
  - [medical_report.json](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/medical_report.json)
  - [medical_report.txt](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/medical_report.txt)
- **Task 3 — Classical AI vs. Quantum Computing Comparison**:
  - [quantum_report.md](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/quantum_report.md)
  - [quantum_report.json](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/quantum_report.json)
  - [quantum_report.txt](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/quantum_report.txt)
- **Combined Submission Artifact**:
  - [hackathon_submission.json](file:///c:/Users/suhitha/Downloads/prompt-automation-challenge/output/hackathon_submission.json)
