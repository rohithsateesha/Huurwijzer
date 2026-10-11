# Project: Huurwijzer
An AI assistant for Dutch property managers and their tenants.
I am building this to learn AI engineering deeply. Learning matters more than speed.

## How to work with me
- Explain like I'm new to the domain and the concept. Don't assume knowledge.
- Work in small steps: one task at a time, max ~100 changed lines.
- Stop after each task so I can read, test and commit before moving on.
- Before writing code for a new concept, explain the concept and propose a plan.
- For every change, tell me: what changed, why, and one alternative you rejected.

## Code I write myself (give me a TODO(human) and guidance, not the answer)
- Agent loop, retry/backoff logic, circuit breaker
- Search result fusion (RRF), eval metrics (recall@k)
- Permission checks

## Rules
- No LangChain / LlamaIndex / LangGraph for now. Plain Python + provider SDKs.
- Descriptive variable names. Type hints everywhere.
- Every feature gets at least one test.
- Permission checks live in code and SQL, never in prompts.
