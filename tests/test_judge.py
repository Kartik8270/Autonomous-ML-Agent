import json
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from agents.judge import JudgeAgent


class JudgeLLMTests(unittest.TestCase):
    def test_ollama_client_response_selects_valid_candidate(self):
        response_text = json.dumps({
            "selected_model": "elastic_net",
            "reasoning": "It has the best RMSE and stable folds.",
        })

        class OllamaHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                self.server.request_data = json.loads(self.rfile.read(length))
                response = json.dumps({
                    "model": "llama3",
                    "created_at": "2026-12-01T00:00:00Z",
                    "response": response_text,
                    "done": True,
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, format, *args):
                pass

        proposals = [
            {"model_type": "random_forest", "cv_rmse_mean": 2.0,
             "cv_rmse_std": 0.2, "fit_time_seconds": 1.0, "error": None},
            {"model_type": "elastic_net", "cv_rmse_mean": 1.8,
             "cv_rmse_std": 0.1, "fit_time_seconds": 0.5, "error": None},
        ]

        with ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                decision = JudgeAgent(
                    ollama_host=f"http://127.0.0.1:{server.server_port}"
                ).decide(proposals)
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(server.request_data["model"], "llama3")
        self.assertIn("elastic_net", server.request_data["prompt"])
        self.assertEqual(server.request_data["format"], "json")

        self.assertEqual(decision["decision_method"], "llm")
        self.assertEqual(decision["selected_model"], "elastic_net")
        self.assertEqual(decision["reasoning"], "It has the best RMSE and stable folds.")
        self.assertEqual(len(decision["ranking"]), 2)


if __name__ == "__main__":
    unittest.main()
