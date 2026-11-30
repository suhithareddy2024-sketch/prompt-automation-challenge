# Prompt Automation Challenge – Intelligent AI and Quantum Automation Risk Analyzer

An intelligent, security-hardened Python application built with **LangChain** and the **Google Gemini API** to evaluate the feasibility, advantages, disadvantages, operational/safety risks, and human-in-the-loop controls of automating low-, medium-, and high-criticality tasks.

## Project Overview

The system evaluates three core automation domains through structured, Pydantic-validated LangChain LCEL pipelines:

1. **Task 1 – Medium-Criticality E-Commerce Automation**: Evaluates workflows such as refund processing, dynamic pricing, fraud detection, inventory forecasting, order processing, and customer support under configurable transaction limits (`EcommerceAnalysisChain`).
2. **Task 2 – High-Criticality Medical Automation**: Evaluates clinical decision-support workflows (record summarization, documentation, imaging assistance, patient monitoring, medication interaction alerts) with mandatory doctor-in-the-loop governance, PHI redaction, audit logging, and emergency escalation (`MedicalAnalysisChain`).
3. **Task 3 – Classical AI vs. Quantum Computing Comparison**: Compares classical AI and present-day NISQ quantum computing across low-, medium-, and high-criticality categories with strict scientific rigor (`QuantumComparisonChain`).

## Key Features

- Reusable, thread-safe Google Gemini client factory (`GeminiClientFactory`) with model caching and timeout configuration.
- Modern LangChain LCEL composition (`ChatPromptTemplate | ChatGoogleGenerativeAI`) with native JSON schema structured outputs (`method="json_schema", include_raw=True`).
- Tenacity exponential backoff with jitter retrying only transient failures (`LLMRateLimitError`, `LLMTimeoutError`, `LLMNetworkError`, `LLMServiceError`).
- Centralized `RiskAnalysisOrchestrator` supporting independent execution of Task 1, Task 2, or Task 3, as well as sequential multi-task execution (`run_all_tasks`).
- Execution metrics tracking duration, task status, retry attempts, API failures, cache hits, genuine provider token usage (when available), and live vs. mock mode.
- Safe atomic report export to 9-section Markdown and schema-validated JSON artifacts.

## Technology Stack

- **Python**: 3.11+ (verified on Python 3.14.3)
- **LLM & Orchestration**: `langchain>=1.2.10,<2.0.0`, `langchain-core>=1.4.1,<2.0.0`, `langchain-google-genai>=4.2.4,<5.0.0`
- **Validation & Config**: `pydantic>=2.12.5,<3.0.0`, `python-dotenv>=1.2.1,<2.0.0`
- **Resilience & Logging**: `tenacity>=9.1.4,<10.0.0`, Python `logging`
- **Testing**: `pytest>=9.1.1,<10.0.0`

## Architecture

```text
prompt-automation-challenge/
├── main.py                      # CLI entry point & readiness verification
├── requirements.txt             # Compatible dependency constraints
├── .env.example                 # Environment variable template
├── .gitignore                   # Protects .env, .venv, caches, and output/*
├── QUALITY_AUDIT.md             # Code quality, security, and verification audit
├── src/
│   ├── config.py                # Centralized Pydantic + dotenv configuration
│   ├── llm.py                   # Cached Gemini client factory & LCEL executor
│   ├── orchestrator.py          # Security, chain execution, metrics, reporting
│   ├── chains/                  # Base, ecommerce, medical, and quantum LCEL chains
│   ├── prompts/                 # Domain ChatPromptTemplate definitions
│   ├── schemas/                 # Strict Pydantic v2 input/output contracts
│   ├── security/                # Input validation, prompt-injection defense, secret masking
│   ├── utils/                   # Logging, error classification/retries, metrics
│   └── reports/                 # Path-safe 9-section Markdown & JSON exporter
├── tests/                       # Pytest test suite (98 automated tests)
└── output/                      # Generated Markdown and JSON reports
```

## Installation

1. Navigate to the project directory and create a virtual environment:
   ```powershell
   cd prompt-automation-challenge
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Linux/macOS: `source .venv/bin/activate`)*

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Environment Setup & Gemini API Configuration

1. Copy `.env.example` to `.env` (protected by `.gitignore`):
   ```powershell
   copy .env.example .env
   ```
2. Edit `.env` and configure your Google Gemini API key and runtime options:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_TEMPERATURE=0.2
   GEMINI_MAX_OUTPUT_TOKENS=4096
   GEMINI_TIMEOUT_SECONDS=60
   GEMINI_MAX_RETRIES=3
   APP_ENV=development
   LOG_LEVEL=INFO
   LOG_TO_FILE=false
   OUTPUT_DIR=output
   ```
   Optional e-commerce threshold overrides:
   `ECOMMERCE_MAX_AUTONOMOUS_REFUND`, `ECOMMERCE_MAX_AUTONOMOUS_PRICE_CHANGE_PCT`, `ECOMMERCE_MAX_AUTONOMOUS_ORDER_VALUE`, `ECOMMERCE_FRAUD_RISK_THRESHOLD`, `ECOMMERCE_CURRENCY`.

## Execution Instructions

- **Startup & configuration readiness check** (no API key required):
  ```bash
  python main.py
  ```
- **Run a single task or all three tasks against live Gemini API** (requires `GEMINI_API_KEY` in `.env`):
  ```bash
  python main.py --task ecommerce --prefix live
  python main.py --task medical --prefix live
  python main.py --task quantum --prefix live
  python main.py --task all --prefix live
  ```

## Testing Instructions

Run the complete Pytest suite (external Gemini calls are mocked in unit/integration tests):

```bash
pytest -v
```

## Report Locations

Generated reports are saved under `output/`:

- [ecommerce_report.md](file:///c:/Users/suhitha/Downloads/prompt_auto/prompt-automation-challenge/output/ecommerce_report.md) — Task 1 E-Commerce Automation Risk Report
- [medical_report.md](file:///c:/Users/suhitha/Downloads/prompt_auto/prompt-automation-challenge/output/medical_report.md) — Task 2 Medical Automation Safety Report
- [quantum_report.md](file:///c:/Users/suhitha/Downloads/prompt_auto/prompt-automation-challenge/output/quantum_report.md) — Task 3 Classical AI vs. Quantum Computing Report
- [hackathon_submission.json](file:///c:/Users/suhitha/Downloads/prompt_auto/prompt-automation-challenge/output/hackathon_submission.json) — Combined JSON submission report

## Security Mechanisms

- **Credential Protection**: Secrets are stored in `Pydantic.SecretStr`, never hardcoded or printed, and automatically redacted from logs and exceptions via `SecretMaskingFilter` and `redact_secrets`.
- **Input Normalization & Bounds**: `normalize_unicode` applies `NFKC` normalization, blocks null bytes, and strips zero-width/bidi override characters; `sanitize_and_validate_payload` enforces length, list count, key count, and nesting depth bounds.
- **Defense-in-Depth Prompt Injection Detection**: `PromptInjectionDetector` evaluates canonicalized, URL-decoded, and Base64-decoded text across structural delimiter checks, multi-category weighted heuristics, and co-occurrence scoring.
- **Domain Safety Invariants**:
  - E-commerce: Blocks direct financial execution (`can_execute_financial_transactions_directly=False`) and downgrades `FULL` automation when transaction/fraud/price thresholds or irreversible operations trigger.
  - Medical: Enforces `decision_support_only`, blocks autonomous diagnosis/prescribing, redacts PHI patterns before inference, emits non-PHI audit logs, and escalates emergencies.
  - Quantum: Rejects unqualified "automatically faster" claims, forbids fabricated benchmarks, and enforces realistic NISQ maturity caps.
- **Output & Path Safety**: `validate_output_safety` checks outputs for leaked secrets, internal prompt markers, and script payloads; `validate_safe_path` prevents path traversal, symlink abuse, and disallowed extensions during atomic report writes.
