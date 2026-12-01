"""API tests for the Traceval FastAPI server and dashboard endpoints."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from traceval.server.app import create_app


class TestServerAPI(unittest.TestCase):
    def test_dashboard_and_crud_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "api.db"
            app = create_app(db_path=db_path, seed_demo=True)
            with TestClient(app) as client:
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("Traceval", home.text)

                suites = client.get("/api/suites").json()
                self.assertGreaterEqual(len(suites), 4)

                runs = client.get("/api/runs").json()
                self.assertEqual(len(runs), 3)

                detail = client.get(f"/api/runs/{runs[0]['run_id']}").json()
                self.assertGreater(len(detail["results"]), 0)

                diff = client.get(
                    f"/api/diff?baseline={runs[2]['run_id']}&candidate={runs[0]['run_id']}"
                ).json()
                self.assertIn("pass_at_1_delta", diff)

                launched = client.post(
                    "/api/runs",
                    json={
                        "suite": "data_analyst",
                        "provider": "mock",
                        "model_id": "mock-frontier",
                        "trials_per_task": 2,
                        "concurrency": 4,
                        "use_judge": False,
                    },
                )
                self.assertEqual(launched.status_code, 200)
                self.assertEqual(launched.json()["pass_at_1"], 1.0)


if __name__ == "__main__":
    unittest.main()
