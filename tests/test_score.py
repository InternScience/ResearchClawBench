from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from evaluation import cli_eval, score, server


class StubJudge:
    """Stands in for the judge LLMAgent. `plan` maps an item's content to a list of
    replies consumed one per call; the last reply repeats. Exceptions are raised."""

    def __init__(self, plan):
        self.plan = {k: list(v) for k, v in plan.items()}
        self.calls = Counter()

    def __call__(self, prompt, **kwargs):
        key = next(k for k in self.plan if f"## Evaluation Criterion (from the original paper)\n{k}\n" in prompt)
        self.calls[key] += 1
        replies = self.plan[key]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def ok(n):
    return {"reasoning": "ok", "score": n}


CHECKLIST = [
    {"type": "text", "content": "item-a", "weight": 0.5},
    {"type": "text", "content": "item-b", "weight": 0.3},
    {"type": "text", "content": "item-c", "weight": 0.2},
]


class ScoreWorkspaceTests(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = Path(self._tmp.name)
        self.tasks = tmp / "tasks"
        (self.tasks / "T_000" / "target_study").mkdir(parents=True)
        (self.tasks / "T_000" / "target_study" / "checklist.json").write_text(json.dumps(CHECKLIST))
        self.ws = tmp / "ws"
        (self.ws / "report").mkdir(parents=True)
        (self.ws / "report" / "report.md").write_text("report")
        (self.ws / "_meta.json").write_text(json.dumps({"run_id": "r1", "task_id": "T_000", "agent_name": "A"}))

    def score(self, judge, retries=2):
        with patch.object(score, "TASKS_DIR", self.tasks), patch.object(score, "JUDGE_MODEL_NAME", "m"), \
                patch.object(score, "JUDGE_ITEM_RETRIES", retries), \
                patch.dict("os.environ", {"JUDGE_API_KEY": "k", "JUDGE_API_BASE": "b"}), \
                patch.object(score, "LLMAgent", lambda **kw: judge), \
                patch.object(score, "multi_thread", lambda inputs, fn, **kw: [fn(**i) for i in inputs]):
            return score.score_workspace(self.ws)

    def test_all_items_scored_total_unchanged(self):
        data = self.score(StubJudge({"item-a": [ok(80)], "item-b": [ok(60)], "item-c": [ok(40)]}))
        self.assertEqual(data["status"], "complete")
        self.assertEqual(data["total_score"], 66.0)  # 0.5*80 + 0.3*60 + 0.2*40

    def test_failed_item_is_retried_alone_and_total_matches_never_failed(self):
        judge = StubJudge({"item-a": [ok(80)], "item-b": [None, ok(60)], "item-c": [ok(40)]})
        data = self.score(judge)
        self.assertEqual(data["status"], "complete")
        self.assertEqual(data["total_score"], 66.0)
        self.assertEqual(dict(judge.calls), {"item-a": 1, "item-b": 2, "item-c": 1})

    def test_api_error_and_malformed_reply_are_retried(self):
        judge = StubJudge({"item-a": [RuntimeError("boom"), ok(80)], "item-b": [{"reasoning": "x"}, {"score": "n/a"}, ok(60)],
                           "item-c": [ok(40)]})
        data = self.score(judge)
        self.assertEqual(data["total_score"], 66.0)

    def test_item_failing_all_retries_makes_run_incomplete_without_total(self):
        judge = StubJudge({"item-a": [ok(80)], "item-b": [None], "item-c": [ok(40)]})
        data = self.score(judge, retries=2)
        self.assertEqual(data["status"], "incomplete")
        self.assertNotIn("total_score", data)
        self.assertEqual(data["unscored_items"], [1])
        self.assertIsNone(data["items"][1]["score"])
        self.assertEqual(judge.calls["item-b"], 3)  # first pass + 2 retries
        self.assertEqual(judge.calls["item-a"], 1)
        saved = json.loads((self.ws / "_score.json").read_text())
        self.assertEqual(saved["status"], "incomplete")
        self.assertNotIn("total_score", saved)

    def test_genuine_zero_is_a_score_not_a_failure(self):
        data = self.score(StubJudge({"item-a": [ok(0)], "item-b": [ok(0)], "item-c": [ok(0)]}))
        self.assertEqual((data["status"], data["total_score"]), ("complete", 0.0))

    def test_rescoring_an_incomplete_run_rejudges_only_unscored_items(self):
        self.score(StubJudge({"item-a": [ok(80)], "item-b": [None], "item-c": [ok(40)]}), retries=0)
        judge = StubJudge({"item-a": [ok(1)], "item-b": [ok(60)], "item-c": [ok(1)]})
        data = self.score(judge)
        self.assertEqual(data["status"], "complete")
        self.assertEqual(data["total_score"], 66.0)
        self.assertEqual(dict(judge.calls), {"item-b": 1})

    def test_changed_checklist_item_is_not_reused_on_resume(self):
        self.score(StubJudge({"item-a": [ok(80)], "item-b": [None], "item-c": [ok(40)]}), retries=0)
        changed = [dict(CHECKLIST[0], weight=0.6)] + CHECKLIST[1:]
        (self.tasks / "T_000" / "target_study" / "checklist.json").write_text(json.dumps(changed))
        judge = StubJudge({"item-a": [ok(80)], "item-b": [ok(60)], "item-c": [ok(40)]})
        self.score(judge)
        self.assertEqual(judge.calls["item-a"], 1)


class IncompleteRunsAreNotAggregatedTests(TestCase):
    def test_leaderboard_skips_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runs = {
                "complete": {"run_id": "complete", "agent_name": "A", "status": "complete", "total_score": 30.0, "items": []},
                "incomplete": {"run_id": "incomplete", "agent_name": "A", "status": "incomplete", "unscored_items": [1], "items": []},
            }
            for name, data in runs.items():
                (tmp / name).mkdir()
                (tmp / name / "_score.json").write_text(json.dumps(data))
            listing = [{"run_id": n, "task_id": "T_000", "agent_name": "A"} for n in runs]
            with patch.object(server, "list_runs", lambda: listing), \
                    patch.object(server, "get_run_workspace", lambda rid: tmp / rid):
                body = server.app.test_client().get("/api/leaderboard").get_json()
        self.assertEqual(body["scores"]["A"]["T_000"]["run_id"], "complete")
        self.assertEqual(body["frontier"]["T_000"], 30.0)

    def test_leaderboard_has_no_cell_when_only_run_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "r").mkdir()
            (tmp / "r" / "_score.json").write_text(json.dumps({"run_id": "r", "agent_name": "A", "status": "incomplete", "items": []}))
            with patch.object(server, "list_runs", lambda: [{"run_id": "r", "task_id": "T_000", "agent_name": "A"}]), \
                    patch.object(server, "get_run_workspace", lambda rid: tmp / rid):
                body = server.app.test_client().get("/api/leaderboard").get_json()
        self.assertEqual(body["scores"], {})

    def test_cli_eval_reports_incomplete_run_with_no_score(self):
        incomplete = {"status": "incomplete", "unscored_items": [1], "items": []}
        scorer = type("S", (), {"enabled": True, "api_key": "k", "api_base": "b", "model": "m"})()
        with patch.object(score, "score_workspace", lambda ws: incomplete):
            value, data, error = cli_eval._score_completed_run(Path("."), scorer)
        self.assertIsNone(value)
        self.assertIn("incomplete", error)
        self.assertIn("[1]", error)
