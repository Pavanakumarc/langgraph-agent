"""Tests for graph_agent.py - run: python3 -m unittest -v"""

import os
import tempfile
import unittest

from graph_agent import (after_review, load_checkpoint, run_graph,
                         save_checkpoint)


class TestGraphAgent(unittest.TestCase):
    def test_pauses_for_human_without_approval(self):
        state = run_graph("Generative AI")
        self.assertEqual(state["status"], "waiting_for_human")
        self.assertNotIn("final", state)

    def test_approved_run_finishes_with_final_plan(self):
        state = run_graph("Generative AI", approve=True)
        self.assertEqual(state["status"], "done")
        self.assertIn("7-Day Study Plan: Generative AI", state["final"])
        self.assertIn("Approved by human", state["final"])

    def test_review_loop_revises_until_quality_target(self):
        state = run_graph("Python", approve=True)
        self.assertGreaterEqual(state["quality"], 80)
        self.assertGreaterEqual(state["revision"], 1)
        nodes = [h.split(":")[0] for h in state["history"]]
        self.assertIn("revise", nodes)          # the loop really ran
        self.assertEqual(nodes[-1], "final")

    def test_conditional_edge_decisions(self):
        self.assertEqual(after_review({"quality": 90, "revision": 0}),
                         "human_approval")
        self.assertEqual(after_review({"quality": 50, "revision": 0}),
                         "revise")
        self.assertEqual(after_review({"quality": 50, "revision": 3}),
                         "human_approval")  # loop limit protects us

    def test_checkpoint_save_load_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "checkpoint.json")
            paused = run_graph("RAG", checkpoint_path=path)
            self.assertTrue(os.path.exists(path))
            loaded = load_checkpoint(path)
            self.assertEqual(loaded["topic"], "RAG")
            self.assertEqual(loaded["status"], "waiting_for_human")
            resumed = run_graph(approve=True, state=loaded)
            self.assertEqual(resumed["status"], "done")
            self.assertEqual(paused["topic"], resumed["topic"])

    def test_empty_topic_is_rejected(self):
        with self.assertRaises(ValueError):
            run_graph("   ")

    def test_save_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.json")
            save_checkpoint({"topic": "MCP", "quality": 90}, path)
            self.assertEqual(load_checkpoint(path)["quality"], 90)


if __name__ == "__main__":
    unittest.main()
