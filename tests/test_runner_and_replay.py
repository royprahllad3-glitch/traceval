"""End-to-end tests for AsyncEvalRunner, cassette record/replay, and RunStore diffing."""

import asyncio
import tempfile
import unittest
from pathlib import Path

from traceval.adapters import ScriptedMockAgentAdapter, create_adapter
from traceval.runner import AsyncEvalRunner
from traceval.store import RunStore
from traceval.suites import load_suite


class TestRunnerAndReplay(unittest.TestCase):
    def test_full_suite_comparison_and_replay(self) -> None:
        _, tasks = load_suite("all")
        self.assertEqual(len(tasks), 16)

        judge = ScriptedMockAgentAdapter("mock-judge")
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            cassette_path = Path(tmpdir) / "frontier.json"
            store = RunStore(db_path=db_path)

            # Run flaky baseline
            flaky_runner = AsyncEvalRunner(
                adapter=ScriptedMockAgentAdapter("mock-flaky"),
                judge_adapter=judge,
                trials_per_task=3,
                concurrency=8,
            )
            flaky_run = asyncio.run(flaky_runner.run_suite("all", tasks))
            store.save_run(flaky_run)

            # Run frontier with cassette recording
            rec_adapter = create_adapter("mock", "mock-frontier", record_cassette=cassette_path)
            frontier_runner = AsyncEvalRunner(
                adapter=rec_adapter,
                judge_adapter=judge,
                trials_per_task=3,
                concurrency=8,
            )
            frontier_run = asyncio.run(frontier_runner.run_suite("all", tasks))
            store.save_run(frontier_run)

            self.assertEqual(frontier_run.pass_at_1, 1.0)
            self.assertEqual(frontier_run.pass_pow_k, 1.0)
            self.assertLess(flaky_run.pass_pow_k, frontier_run.pass_pow_k)

            # Verify deterministic replay from recorded cassette
            replay_adapter = create_adapter("replay", "mock-frontier", replay_cassette=cassette_path)
            replay_runner = AsyncEvalRunner(
                adapter=replay_adapter,
                judge_adapter=judge,
                trials_per_task=3,
                concurrency=8,
            )
            replay_run = asyncio.run(replay_runner.run_suite("all", tasks))
            self.assertEqual(replay_run.avg_score, frontier_run.avg_score)
            self.assertEqual(replay_run.pass_at_1, 1.0)

            # Verify regression/improvement diffing
            diff = store.diff_runs(flaky_run.run_id, frontier_run.run_id)
            self.assertGreater(diff.pass_at_1_delta, 0.2)
            self.assertEqual(len(diff.regressions), 0)
            self.assertGreater(len(diff.improvements), 0)


if __name__ == "__main__":
    unittest.main()
