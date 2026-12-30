# LangGraph Agent 🕸️

A beginner **LangGraph-style agent** in pure Python — no API key, no
packages to install. Built by **pavan** while learning Generative AI.

## What is LangGraph? Why is it trending?

LangGraph is one of the most-used frameworks for building AI agents in
2026. A normal chatbot answers in one step. A real agent needs many
steps, memory of what happened, loops ("check your work, fix it, check
again"), and sometimes a pause to ask a human.

LangGraph solves this by drawing the agent as a **graph**:

| Word | Simple meaning |
|---|---|
| **State** | Data that travels through the agent (here: a Python dict) |
| **Node** | One small step, e.g. `plan`, `draft`, `review` |
| **Edge** | Arrow to the next step |
| **Conditional edge** | Arrow that chooses: loop back or move on |
| **Checkpoint** | Saved state — pause today, resume tomorrow |
| **Human-in-the-loop** | Agent pauses and waits for a human "yes" |

Companies use this pattern for long-running, reliable agents because
you control the flow — the AI cannot jump anywhere it wants.

## What this demo does

It builds a **7-day study plan** for any topic, using the same ideas:

```
plan -> draft -> review --(quality low)--> revise --+
                    ^                               |
                    +-------------------------------+
                    |
               (quality ok) -> human approval -> final plan
```

1. **plan** — makes 7 day steps for your topic
2. **draft** — writes the plan
3. **review** — scores quality out of 100
4. **revise** — if quality is low, the graph *loops back* and improves
   the draft (max 3 times, so it can never loop forever)
5. **human approval** — pauses and saves a checkpoint until you say yes
6. **final** — approved plan with its quality score

## Run it

```bash
python3 graph_agent.py "Generative AI"
```

It pauses for human approval and saves `checkpoint.json`. Then resume:

```bash
python3 graph_agent.py --resume checkpoint.json --approve
```

Or approve in one go:

```bash
python3 graph_agent.py "Python" --approve
```

Example output:

```
Graph steps: plan -> draft -> review -> revise -> review -> final
Quality: 90/100 | Status: done

# 7-Day Study Plan: Python
- Day 1: Learn the basic words of Python
...
Approved by human. Quality score: 90/100. Revisions: 1.
```

## Test it

```bash
python3 -m unittest -v
```

7 tests: human pause, approved finish, the revise loop, conditional
edge choices, checkpoint save/load/resume, and empty-topic protection.

## From this demo to real LangGraph

This file teaches the ideas with plain Python so it runs anywhere.
The real library uses the same words — `StateGraph`, nodes,
conditional edges, checkpointers, and `interrupt()` for human approval:

```bash
pip install langgraph   # optional, not needed for this demo
```

Next step: replace the `review` node's simple scoring with a real LLM
(local Ollama or an API model) that judges the draft.
