from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from evaluation import score


class StubAgent:
    """Stands in for structai.LLMAgent: replies are consumed in call order, one per checklist item."""

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, prompt, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class JudgeFailureTests(TestCase):
    def test_unparseable_judge_reply_is_unscored_not_zero(self):
        result = score._score_single_item(StubAgent([None]), "report", {"content": "c"}, None, [], "instr")
        self.assertIsNone(result["score"])

    def test_non_integer_score_string_is_parsed(self):
        result = score._score_single_item(
            StubAgent([{"reasoning": "x", "score": "72.5"}]), "r", {"content": "c"}, None, [], "i"
        )
        self.assertEqual(result["score"], 72)

    def test_missing_or_non_numeric_score_is_unscored(self):
        for reply in ({"reasoning": "x"}, {"reasoning": "x", "score": "n/a"}, {"reasoning": "x", "score": float("inf")}):
            result = score._score_single_item(StubAgent([reply]), "r", {"content": "c"}, None, [], "i")
            self.assertIsNone(result["score"], reply)

    def test_genuine_zero_is_still_a_score(self):
        result = score._score_single_item(StubAgent([{"reasoning": "absent", "score": 0}]), "r", {"content": "c"}, None, [], "i")
        self.assertEqual(result["score"], 0)

    def test_failed_items_are_excluded_from_the_weighted_mean(self):
        checklist = [{"content": "a", "weight": 1.0}, {"content": "b", "weight": 1.0}]
        raw = [{"score": 70, "reasoning": "ok"}, {"score": None, "reasoning": "Failed to parse scoring response."}]
        _, weighted, weight, n_failed = score._weighted_total(checklist, raw)
        self.assertEqual(weighted / weight, 70.0)
        self.assertEqual(n_failed, 1)

    def test_item_that_raised_in_the_worker_is_excluded(self):
        # structai.multi_thread leaves None in the result slot when a worker raises.
        checklist = [{"content": "a", "weight": 3.0}, {"content": "b", "weight": 1.0}]
        _, weighted, weight, n_failed = score._weighted_total(checklist, [None, {"score": 40, "reasoning": "ok"}])
        self.assertEqual((weighted / weight, weight, n_failed), (40.0, 1.0, 1))


class ScoreWorkspaceTests(TestCase):
    def _run(self, replies):
        checklist = [{"type": "text", "content": f"item {i}", "weight": 1.0} for i in range(len(replies))]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tasks = tmp / "tasks"
            (tasks / "T_000" / "target_study").mkdir(parents=True)
            (tasks / "T_000" / "target_study" / "checklist.json").write_text(json.dumps(checklist))
            ws = tmp / "ws"
            (ws / "report").mkdir(parents=True)
            (ws / "report" / "report.md").write_text("report")
            (ws / "_meta.json").write_text(json.dumps({"run_id": "r1", "task_id": "T_000"}))
            env = {"JUDGE_API_KEY": "k", "JUDGE_API_BASE": "b"}
            with patch.object(score, "TASKS_DIR", tasks), patch.object(score, "JUDGE_MODEL_NAME", "m"), \
                    patch.dict("os.environ", env), \
                    patch.object(score, "LLMAgent", lambda **kw: StubAgent(replies)), \
                    patch.object(score, "multi_thread", lambda inputs, fn, **kw: [fn(**i) for i in inputs]):
                return score.score_workspace(ws)

    def test_total_score_is_over_judged_items_and_reports_failures(self):
        data = self._run([{"reasoning": "ok", "score": 80}, {"reasoning": "ok", "score": 60}, None])
        self.assertEqual(data["total_score"], 70.0)
        self.assertEqual(data["n_failed_items"], 1)
        self.assertEqual([i["score"] for i in data["items"]], [80, 60, None])
        # Bounds: the unscored item at 0 and at 100.
        self.assertEqual(data["total_score_range"], [46.67, 80.0])

    def test_all_items_failed_is_an_error_not_a_zero(self):
        data = self._run([None, None])
        self.assertIn("error", data)
        self.assertNotIn("total_score", data)

    def test_no_failures_reports_zero_failed_items(self):
        data = self._run([{"reasoning": "ok", "score": 50}])
        self.assertEqual((data["total_score"], data["n_failed_items"]), (50.0, 0))
        self.assertNotIn("total_score_range", data)
