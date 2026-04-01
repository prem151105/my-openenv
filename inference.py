#!/usr/bin/env python3
"""
inference.py — Baseline agent for SQL Query Optimizer OpenEnv environment.

Reads credentials from environment variables:
  API_BASE_URL  — LLM API base URL (OpenAI-compatible)
  MODEL_NAME    — Model identifier
  HF_TOKEN      — Hugging Face / API token (used as API key)

Usage:
  API_BASE_URL=https://api.openai.com/v1 MODEL_NAME=gpt-4o HF_TOKEN=sk-... python inference.py

Output: JSON with per-task scores and summary.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config (from environment)
# ---------------------------------------------------------------------------
API_BASE_URL  = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME    = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
ENV_BASE_URL  = os.environ.get("ENV_BASE_URL", "http://localhost:7860")

TEMPERATURE   = 0.2
MAX_TOKENS    = 1500
MAX_STEPS     = 5
FALLBACK_ACTION = "SELECT 1 -- fallback"

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert database engineer specializing in SQL query optimization.

Given:
1. A database SCHEMA (DDL)
2. A SLOW QUERY that needs optimization
3. Execution statistics showing the performance problem

Your task: Rewrite the SQL query to be as efficient as possible.

Rules:
- The rewritten query MUST return IDENTICAL results to the original
- Use CTEs (WITH clauses) to eliminate correlated subqueries
- Replace SELECT * with specific needed columns
- Use JOIN instead of correlated subqueries in WHERE/SELECT
- Use aggregate FILTER clauses instead of repeated subqueries
- Add comments explaining key optimizations

Respond ONLY with valid JSON matching this schema:
{
  "optimized_query": "<your optimized SQL here>",
  "explanation": "<brief explanation of what you changed and why>"
}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_env_request(method: str, path: str, **kwargs) -> dict:
    url = f"{ENV_BASE_URL}{path}"
    resp = requests.request(method, url, timeout=30, **kwargs)
    resp.raise_for_status()
    return resp.json()


def parse_model_action(response_text: str) -> tuple[str, str]:
    """Extract optimized_query and explanation from model JSON response."""
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?|```", "", response_text).strip()
    try:
        data = json.loads(cleaned)
        return data.get("optimized_query", FALLBACK_ACTION), data.get("explanation", "")
    except (json.JSONDecodeError, ValueError):
        # Try to extract SQL between code fences as last resort
        sql_match = re.search(r"```sql\s*(.*?)\s*```", response_text, re.DOTALL | re.IGNORECASE)
        if sql_match:
            return sql_match.group(1), "extracted from code block"
        return FALLBACK_ACTION, "parse failed"


def run_task(client: OpenAI, task_id: str) -> dict[str, Any]:
    """Run one full episode on a task. Returns result dict."""
    print(f"\n{'='*60}")
    print(f"TASK: {task_id}")
    print(f"{'='*60}")
    print(f"[START] {json.dumps({'task_id': task_id})}")

    # Reset environment
    obs = make_env_request("POST", "/reset", params={"task_id": task_id})
    print(f"Schema (first 200 chars): {obs['schema_ddl'][:200]}...")
    print(f"Slow query:\n{obs['slow_query']}")
    print(f"Anti-patterns: {obs['execution_stats']['has_anti_patterns']}")

    history: list[str] = []
    best_score = 0.0
    final_reward = None

    for step_num in range(1, MAX_STEPS + 1):
        print(f"\n--- Step {step_num}/{MAX_STEPS} ---")

        # Build user message
        history_text = "\n".join(history) if history else "None yet."
        user_content = f"""## Database Schema
{obs['schema_ddl']}

## Slow Query to Optimize
```sql
{obs['slow_query']}
```

## Execution Statistics
- Estimated cost: {obs['execution_stats']['estimated_cost']:,.0f} (lower is better)
- Scan type: {obs['execution_stats']['scan_type']}
- Rows examined: {obs['execution_stats']['rows_examined']:,}
- Anti-patterns detected: {', '.join(obs['execution_stats']['has_anti_patterns'])}

## Previous Attempts
{history_text}

## Last Feedback
{obs.get('last_feedback') or 'None'}

Optimize the slow query. Remember: return ONLY valid JSON with optimized_query and explanation.
"""

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user",   "content": user_content},
        ]

        # Call model
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=False,
            )
            response_text = completion.choices[0].message.content or ""
        except Exception as exc:
            print(f"Model request failed: {exc}. Using fallback.")
            response_text = json.dumps({"optimized_query": FALLBACK_ACTION, "explanation": "fallback"})

        optimized_query, explanation = parse_model_action(response_text)
        print(f"Model proposed query (first 200 chars):\n{optimized_query[:200]}...")
        print(f"Explanation: {explanation[:100]}")

        # Step environment
        step_result = make_env_request(
            "POST", "/step",
            json={"optimized_query": optimized_query, "explanation": explanation},
        )

        reward   = step_result["reward"]
        obs      = step_result["observation"]
        done     = step_result["done"]
        final_reward = reward

        print(f"[STEP] {json.dumps({'step_num': step_num, 'action': {'optimized_query': optimized_query, 'explanation': explanation}, 'reward': reward, 'done': done})}")

        print(f"Score: total={reward['total']:.3f} | "
              f"correctness={reward['correctness']:.3f} | "
              f"performance={reward['performance']:.3f} | "
              f"style={reward['style']:.3f}")
        print(f"Feedback: {reward['feedback']}")

        best_score = max(best_score, reward["total"])
        history.append(f"Step {step_num}: score={reward['total']:.3f} — {explanation[:60]}")

        if done:
            print("Episode complete (done=True).")
            break

    print(f"[END] {json.dumps({'task_id': task_id, 'final_score': round(final_reward['total'], 4) if final_reward else 0.0, 'best_score': round(best_score, 4)})}")

    return {
        "task_id":    task_id,
        "best_score": round(best_score, 4),
        "final_score": round(final_reward["total"], 4) if final_reward else 0.0,
        "steps_taken": step_num,
        "correctness": round(final_reward["correctness"], 4) if final_reward else 0.0,
        "performance": round(final_reward["performance"], 4) if final_reward else 0.0,
        "style":       round(final_reward["style"], 4) if final_reward else 0.0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not HF_TOKEN and not os.environ.get("OPENAI_API_KEY"):
        print("WARNING: No API key set. Set HF_TOKEN or OPENAI_API_KEY.")

    client = OpenAI(
        api_key=HF_TOKEN or os.environ.get("OPENAI_API_KEY", ""),
        base_url=API_BASE_URL,
    )

    task_ids = [
        "simple_select_optimization",
        "join_optimization",
        "aggregation_optimization",
    ]

    results = []
    for task_id in task_ids:
        try:
            result = run_task(client, task_id)
            results.append(result)
        except Exception as exc:
            print(f"Task {task_id} failed: {exc}")
            results.append({"task_id": task_id, "best_score": 0.0, "error": str(exc)})

    # Summary
    print(f"\n{'='*60}")
    print("BASELINE RESULTS SUMMARY")
    print(f"{'='*60}")
    scores = [r.get("best_score", 0.0) for r in results]
    avg_score = sum(scores) / len(scores) if scores else 0.0

    for r in results:
        status = "✅" if r.get("best_score", 0) >= 0.5 else "❌"
        print(f"{status} {r['task_id']:<35} best={r.get('best_score', 0):.3f}")

    print(f"\nOverall average score: {avg_score:.4f}")
    print(f"Tasks passed (≥0.5):   {sum(1 for s in scores if s >= 0.5)}/{len(scores)}")

    # Write results JSON
    output = {
        "model": MODEL_NAME,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": results,
        "summary": {
            "average_score": round(avg_score, 4),
            "tasks_passed":  sum(1 for s in scores if s >= 0.5),
            "total_tasks":   len(scores),
        },
    }
    print("\nFull results JSON:")
    print(json.dumps(output, indent=2))

    with open("baseline_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to baseline_results.json")

    # Exit 1 if all tasks scored 0 (baseline failed)
    if avg_score == 0.0:
        sys.exit(1)


if __name__ == "__main__":
    main()
