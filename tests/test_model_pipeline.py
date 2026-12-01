import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agents import graph
from agents.model_agents import make_model_pipeline


class CompetitionTests(unittest.TestCase):
    def test_model_pipeline_scales_features_inside_estimator(self):
        pipeline = make_model_pipeline(LinearRegression())

        self.assertIsInstance(pipeline, Pipeline)
        self.assertIsInstance(pipeline.named_steps["scaler"], StandardScaler)
        self.assertIsInstance(pipeline.named_steps["model"], LinearRegression)

    def test_preprocess_leaves_features_unscaled_before_cross_validation(self):
        X = np.arange(60, dtype=float).reshape(20, 3)
        y = np.arange(20, dtype=float)
        expected_X_train, expected_X_test, expected_y_train, expected_y_test = (
            train_test_split(X, y, test_size=0.2, random_state=42)
        )

        result = graph.node_preprocess({"X": X, "y": y})

        np.testing.assert_array_equal(result["X_train"], expected_X_train)
        np.testing.assert_array_equal(result["X_test"], expected_X_test)
        np.testing.assert_array_equal(result["y_train"], expected_y_train)
        np.testing.assert_array_equal(result["y_test"], expected_y_test)

    def test_competing_agents_run_concurrently(self):
        active = 0
        max_active = 0
        lock = threading.Lock()

        class FakeProposal:
            def __init__(self, model_type):
                self.model_type = model_type

            def to_dict(self):
                return {"model_type": self.model_type}

        class FakeAgent:
            def __init__(self, model_type):
                self.model_type = model_type

            def propose_and_train(self, X, y):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.05)
                with lock:
                    active -= 1
                return FakeProposal(self.model_type)

        state = {"X_train": np.ones((5, 2)), "y_train": np.ones(5)}
        with patch.object(graph, "BaseModelAgent", FakeAgent):
            result = graph.node_compete(state)

        self.assertEqual(
            [proposal["model_type"] for proposal in result["proposals"]],
            graph.CANDIDATE_MODELS,
        )
        self.assertGreater(max_active, 1)


if __name__ == "__main__":
    unittest.main()
