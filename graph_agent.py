"""LangGraph-style agent in pure Python (no API key, no packages).

LangGraph is a big trending framework for *stateful* AI agents: instead
of one long prompt, the agent is a graph.

    State  = data that travels through the graph (a dict here)
    Nodes  = small steps that read/update the state
    Edges  = arrows between steps; a conditional edge can LOOP back
    Checkpoint = saved state, so work can pause and resume later
    Human-in-the-loop = pause and wait for a human "yes" before finishing

This demo builds a 7-day study plan for any topic:

    plan -> draft -> review --(quality low)--> revise --+
                        ^                               |
                        +-------------------------------+
                        |
                   (quality ok) -> human approval -> final plan

Run:
    python3 graph_agent.py "Generative AI"
    python3 graph_agent.py "Generative AI" --approve
    python3 graph_agent.py "Python" --approve --checkpoint plan.json

Without --approve it pauses at the human step and saves a checkpoint,
exactly like a real agent waiting for approval. Resume with:
    python3 graph_agent.py --resume plan.json --approve
"""

import argparse
import json
import os
import sys

MAX_REVISIONS = 3
QUALITY_TARGET = 80


# ---------- Nodes: each takes state, returns updated state ----------

def plan_node(state):
    topic = state["topic"].strip()
    state["steps"] = [
        f"Day 1: Learn the basic words of {topic}",
        f"Day 2: Watch one beginner tutorial on {topic}",
        f"Day 3: Build a tiny {topic} project",
        f"Day 4: Add one real feature to the project",
        f"Day 5: Test the project and fix mistakes",
        f"Day 6: Write a README explaining the project",
        f"Day 7: Share the project on GitHub and revise notes",
    ]
    state["history"].append("plan: made 7 day steps")
    return state


def draft_node(state):
    lines = [f"# 7-Day Study Plan: {state['topic']}", ""]
    lines += [f"- {step}" for step in state["steps"]]
    if state.get("revision", 0):
        lines += ["", f"Revision {state['revision']}: added a daily "
                      "30-minute practice rule and one interview question "
                      "per day."]
    state["draft"] = "\n".join(lines)
    state["history"].append("draft: wrote the plan")
    return state


def review_node(state):
    """Score the draft. A real agent would ask an LLM to judge here."""
    score = 50
    if len(state["steps"]) >= 7:
        score += 15
    if "GitHub" in state["draft"]:
        score += 10
    if state.get("revision", 0) >= 1:
        score += 15  # practice rule + interview questions added
    state["quality"] = min(score, 100)
    state["history"].append(f"review: quality = {state['quality']}/100")
    return state


def revise_node(state):
    state["revision"] = state.get("revision", 0) + 1
    state["history"].append(f"revise: revision {state['revision']}")
    return draft_node(state)


def final_node(state):
    state["final"] = state["draft"] + (
        f"\n\nApproved by human. Quality score: {state['quality']}/100. "
        f"Revisions: {state.get('revision', 0)}."
    )
    state["status"] = "done"
    state["history"].append("final: approved and finished")
    return state


# ---------- Conditional edge: the loop decision ----------

def after_review(state):
    """Return the next node name, like a LangGraph conditional edge."""
    if state["quality"] >= QUALITY_TARGET:
        return "human_approval"
    if state.get("revision", 0) >= MAX_REVISIONS:
        return "human_approval"  # stop looping, let the human decide
    return "revise"


# ---------- Checkpoint: save / load state ----------

def save_checkpoint(state, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def load_checkpoint(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- The graph runner ----------

def run_graph(topic=None, approve=False, checkpoint_path=None, state=None):
    if state is None:
        if not topic or not topic.strip():
            raise ValueError("Please give a topic, e.g. 'Generative AI'.")
        state = {"topic": topic.strip(), "steps": [], "draft": "",
                 "quality": 0, "revision": 0, "status": "running",
                 "history": []}
        state = plan_node(state)
        state = draft_node(state)

    # Loop: review -> (revise -> review)* until quality is good.
    while True:
        state = review_node(state)
        nxt = after_review(state)
        if nxt == "revise":
            state = revise_node(state)
            continue
        break

    # Human-in-the-loop: pause here unless the human approved.
    if not approve:
        state["status"] = "waiting_for_human"
        state["history"].append("human_approval: PAUSED, waiting for yes")
        if checkpoint_path:
            save_checkpoint(state, checkpoint_path)
        return state

    state = final_node(state)
    if checkpoint_path:
        save_checkpoint(state, checkpoint_path)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description="LangGraph-style study plan agent")
    parser.add_argument("topic", nargs="?", help='e.g. "Generative AI"')
    parser.add_argument("--approve", action="store_true",
                        help="human approval: finish the plan")
    parser.add_argument("--checkpoint", default="checkpoint.json",
                        help="where to save state (default checkpoint.json)")
    parser.add_argument("--resume", metavar="FILE",
                        help="resume from a saved checkpoint file")
    args = parser.parse_args(argv)

    if args.resume:
        if not os.path.exists(args.resume):
            print(f"No checkpoint file found: {args.resume}")
            return 1
        state = run_graph(approve=args.approve,
                          checkpoint_path=args.checkpoint,
                          state=load_checkpoint(args.resume))
    else:
        if not args.topic:
            parser.print_help()
            return 1
        state = run_graph(topic=args.topic, approve=args.approve,
                          checkpoint_path=args.checkpoint)

    print("Graph steps:", " -> ".join(h.split(":")[0] for h in state["history"]))
    print(f"Quality: {state['quality']}/100 | Status: {state['status']}")
    print()
    print(state.get("final") or state["draft"])
    if state["status"] == "waiting_for_human":
        print(f"\nPaused for human approval. State saved in "
              f"{args.checkpoint}. Resume with:")
        print(f"  python3 graph_agent.py --resume {args.checkpoint} --approve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
