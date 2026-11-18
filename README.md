# 💸 AI PR Cost & Secret Guard (GitHub Action + CLI)

**Prevent surprise $5,000 LLM API bills and leaked keys before merge.**

Drop this 6-line GitHub Action into any repository using OpenAI, Anthropic, or Gemini SDKs:

```yaml
name: AI Cost Guard
on: [pull_request]
jobs:
  cost-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: andreyy2200223-debug/ai-pr-cost-guard@v1
```

## What It Catches
- **`COST-001` (HIGH)**: Leaked `sk-ant-...` and `sk-proj-...` keys in source diffs.
- **`COST-002` (MEDIUM)**: Unbounded `while True` retry loops around `.messages.create()` / `.chat.completions.create()`.
- **`COST-003` (LOW)**: Hardcoded legacy high-cost model IDs without environment configuration.

## Local CLI Usage
```bash
python3 cost_guard.py ./src
```

## License
MIT
