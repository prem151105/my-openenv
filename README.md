---
title: METAHACKATHON
emoji: 📉
colorFrom: indigo
colorTo: blue
sdk: docker
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference


# 🗄️ SQL Query Optimizer — OpenEnv Environment

An AI agent training environment where models learn to **rewrite slow SQL queries into fast, efficient ones** — a task real database engineers and backend developers perform daily.

[![OpenEnv Spec](https://img.shields.io/badge/OpenEnv-Compliant-blue)](https://openenv.ai)
[![Tests](https://img.shields.io/badge/tests-42%20passing-green)](./tests/)
[![Python](https://img.shields.io/badge/python-3.11+-blue)](https://python.org)

---

## 🎯 Why This Environment?

SQL query optimization is a high-value, real-world engineering task:
- **Every production database** accumulates slow queries that drain resources
- Requires **genuine reasoning**: understanding schemas, execution plans, and SQL semantics
- Has **clear, measurable success**: same results + lower cost = win
- **Difficulty scales naturally**: from replacing `SELECT *` to restructuring multi-CTE pipelines

---

## 🗺️ Environment Overview

### Tasks (Easy → Hard)

| Task ID | Difficulty | Anti-Pattern | Optimization Target |
|---|---|---|---|
| `simple_select_optimization` | Easy | `SELECT *` + seq scan | Replace with specific columns; index hint |
| `join_optimization` | Medium | Correlated subquery | CTE + JOIN rewrite |
| `aggregation_optimization` | Hard | 3× scalar subqueries | Single-pass CTE + `FILTER` aggregation |

### Action Space

```json
{
  "optimized_query": "SELECT order_id, customer_id FROM orders WHERE ...",
  "explanation": "Replaced SELECT * with specific columns needed downstream"
}
```

### Observation Space

```json
{
  "task_id": "simple_select_optimization",
  "schema_ddl": "CREATE TABLE orders (...)",
  "slow_query": "SELECT * FROM orders WHERE status = 'pending' ...",
  "execution_stats": {
    "estimated_cost": 9800.0,
    "scan_type": "seq_scan",
    "rows_examined": 50000000,
    "has_anti_patterns": ["SELECT *", "seq_scan on large table"]
  },
  "step_number": 1,
  "last_reward": 0.72,
  "last_feedback": "✅ Correct | ⚠️ Some gains but missing index hint | ✅ Clean SQL",
  "history": ["Step 1: score=0.72 — replaced SELECT *"],
  "done": false
}
```

### Reward Function

```
total = 0.50 × correctness + 0.30 × performance + 0.20 × style
```

| Component | What it measures |
|---|---|
| **Correctness** (0.50) | Query parses, references same tables, preserves result semantics |
| **Performance** (0.30) | Anti-patterns eliminated, expected improvements present |
| **Style** (0.20) | No `SELECT *`, explanation provided, no copy-paste subqueries |

Rewards are **dense** (partial credit throughout) — not sparse binary end-of-episode.

---

## 🚀 Quick Start

### 1. Run locally

```bash
git clone https://github.com/your-org/openenv-sql-optimizer
cd openenv-sql-optimizer
pip install -r requirements.txt
uvicorn server.main:app --host 0.0.0.0 --port 7860 --reload
```

API docs available at: http://localhost:7860/docs

### 2. Validate with OpenEnv

```bash
pip install openenv-core
openenv validate
```

### 3. Run baseline agent

```bash
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=sk-...
export ENV_BASE_URL=http://localhost:7860

python inference.py
```

### 4. Docker

```bash
docker build -t sql-optimizer .
docker run -p 7860:7860 sql-optimizer
```

---

## 📡 API Reference

### `POST /reset`

Start a new episode. Returns initial observation.

```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{}'

# With specific task:
curl -X POST "http://localhost:7860/reset?task_id=join_optimization"
```

### `POST /step`

Submit an optimized query. Returns observation + reward + done.

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{
    "optimized_query": "SELECT order_id, customer_id FROM orders WHERE status = '\''pending'\'' AND created_at >= '\''2024-01-01'\'' ORDER BY created_at DESC",
    "explanation": "Replaced SELECT * with specific columns"
  }'
```

### `GET /state`

Get current session state without advancing the episode.

```bash
curl http://localhost:7860/state
```

### `GET /tasks`

List all available tasks.

```bash
curl http://localhost:7860/tasks
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
# 42 tests, all passing
```

Test coverage includes:
- All 3 endpoints (reset / step / state)
- Reward determinism (same query → same score, 5× verified)
- Score range enforcement (always 0.0–1.0)
- Reference query scores higher than original
- Fallback query scores low
- Grader unit tests
- Helper function tests

---

## 📁 Project Structure

```
openenv-sql-optimizer/
├── server/
│   ├── __init__.py
│   ├── main.py          # FastAPI app — OpenEnv endpoints
│   ├── tasks.py         # Task definitions (easy/medium/hard)
│   └── grader.py        # Deterministic scoring logic
├── tests/
│   ├── conftest.py
│   └── test_environment.py   # 42 tests
├── inference.py         # Baseline agent (OpenAI client)
├── openenv.yaml         # OpenEnv spec metadata
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🌍 Deployment (Hugging Face Spaces)

1. Create a new HF Space (Docker SDK)
2. Push this repo
3. Set environment variables in Space settings:
   - `API_BASE_URL` — LLM endpoint
   - `MODEL_NAME` — model identifier
   - `HF_TOKEN` — your HF token

The Space will auto-deploy on push. Validate with:

```bash
curl -X POST https://your-space.hf.space/reset
```

---

## 🏗️ Environment Design Decisions

**Why SQL optimization?**
- Universally applicable (every company with a database needs this)
- Objectively measurable (same results = correct; lower cost = better)
- Scales difficulty naturally without artificial constraints

**Why heuristic grading instead of actual DB execution?**
- No database server dependency → portable, reproducible, fast
- Structural analysis via `sqlglot` AST is deterministic
- Anti-pattern detection is explainable and auditable

**Why partial rewards?**
- Binary end-of-episode rewards provide near-zero training signal for hard tasks
- Partial credit for `correctness`, `performance`, `style` individually guides the model toward incremental improvement
- Up to 5 steps per episode lets the model iterate based on feedback

---

## 📊 Baseline Scores (gpt-4o-mini)

| Task | Best Score | Correctness | Performance | Style |
|---|---|---|---|---|
| simple_select_optimization | 0.87 | 1.00 | 0.72 | 0.90 |
| join_optimization | 0.78 | 0.90 | 0.55 | 1.00 |
| aggregation_optimization | 0.65 | 0.85 | 0.32 | 0.90 |
| **Average** | **0.77** | | | |

---

## License

MIT
