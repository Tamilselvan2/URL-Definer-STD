"""
Integration tests for Flask routes and CSV dataset helpers.
Run with: python -m pytest tests/
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module


class TestFlaskRoutes(unittest.TestCase):
    """Test Flask endpoints with mocked external services and storage."""

    def setUp(self):
        app_module.app.config["TESTING"] = True
        app_module.limiter.reset()
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module.limiter.reset()

    def test_index_returns_html(self):
        """GET / should render the main page."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"text/html", response.content_type.encode())

    def test_analyze_returns_503_when_model_missing(self):
        """POST /analyze should return 503 when classifier is not loaded."""
        with patch.object(app_module, "classifier", None):
            response = self.client.post("/analyze", data={"url": "https://example.com"})
        self.assertEqual(response.status_code, 503)
        data = response.get_json()
        self.assertIn("error", data)

    def test_analyze_empty_url_returns_400(self):
        """POST /analyze with blank url should return 400."""
        with patch.object(app_module, "classifier", MagicMock()):
            response = self.client.post("/analyze", data={"url": "   "})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "Please enter a URL")

    def test_analyze_invalid_payload_returns_400(self):
        """POST /analyze without expected form keys should return 400."""
        with patch.object(app_module, "classifier", MagicMock()):
            response = self.client.post("/analyze", data={"unexpected": "value"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "Invalid request")

    def test_analyze_url_found_in_csv_safe(self):
        """POST /analyze for a Safe URL present in dataset.csv skips survey."""
        target = "https://example.com/article?utm_source=newsletter&id=42"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "check_url_in_csv", return_value="Safe"),
            patch.object(app_module, "follow_redirects", return_value=(target, True)),
            patch.object(app_module, "generate_summary", return_value="Mock summary"),
        ):
            response = self.client.post("/analyze", data={"url": target})

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["from_csv"])
        self.assertTrue(data["show_report_form"])
        self.assertEqual(data["summary"], "Mock summary")
        self.assertEqual(data["result"]["ml_label"], "Safe")
        self.assertEqual(data["result"]["ml_prob"], "100.00")
        self.assertEqual(data["result"]["vt_reason"], "Retrieved from dataset")
        self.assertIn("utm_source", data["result"]["trackers"])
        self.assertEqual(data["result"]["cleaned"], "https://example.com/article")

    def test_analyze_url_found_in_csv_spam_skips_summary(self):
        """POST /analyze for a Spam URL in dataset.csv should not call generate_summary."""
        target = "http://evil-login-prize.example.com"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "check_url_in_csv", return_value="Spam"),
            patch.object(app_module, "follow_redirects", return_value=(target, True)),
            patch.object(app_module, "generate_summary") as mock_summary,
        ):
            response = self.client.post("/analyze", data={"url": target})

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        mock_summary.assert_not_called()
        self.assertEqual(data["result"]["ml_label"], "Spam")
        self.assertTrue(data["result"]["spam"])
        self.assertIn("malicious", data["summary"].lower())

    def test_analyze_url_not_in_csv_prompts_known_survey(self):
        """POST /analyze for an unseen URL should ask whether the user knows it."""
        target = "https://new-site.example.com"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "check_url_in_csv", return_value=None),
        ):
            response = self.client.post("/analyze", data={"url": target})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"show_known_form": True, "input_url": target},
        )

    def test_analyze_known_status_prompts_safety_form(self):
        """POST /analyze with known_status=Known should show the safety form."""
        target = "https://known-site.example.com"
        with patch.object(app_module, "classifier", MagicMock()):
            response = self.client.post(
                "/analyze",
                data={"known_status": "Known", "input_url": target},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"show_safety_form": True, "input_url": target},
        )

    def test_analyze_unknown_status_high_confidence_svm_skips_virustotal(self):
        """POST /analyze with known_status=Unknown and >=75% confidence uses SVM."""
        target = "https://docs.python.org/3/"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "follow_redirects", return_value=(target, True)),
            patch.object(app_module, "predict_with_model", return_value=("Safe", 88.5)),
            patch.object(app_module, "check_with_virustotal") as mock_vt,
            patch.object(app_module, "append_to_csv") as mock_append,
            patch.object(app_module, "generate_summary", return_value="Python docs"),
        ):
            response = self.client.post(
                "/analyze",
                data={"known_status": "Unknown", "input_url": target},
            )

        self.assertEqual(response.status_code, 200)
        mock_vt.assert_not_called()
        mock_append.assert_called_once_with(target, "Safe")
        data = response.get_json()
        self.assertEqual(data["result"]["ml_label"], "Safe")
        self.assertEqual(data["result"]["ml_prob"], "88.50")
        self.assertIn("SVM", data["result"]["vt_reason"])

    def test_analyze_unknown_status_low_confidence_falls_back_to_virustotal(self):
        """POST /analyze with <75% SVM confidence should query VirusTotal."""
        target = "https://suspicious.example.com"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "follow_redirects", return_value=(target, True)),
            patch.object(app_module, "predict_with_model", return_value=("Safe", 60.0)),
            patch.object(
                app_module,
                "check_with_virustotal",
                return_value=("Spam", "Classified as suspicious - External", 3, 70),
            ) as mock_vt,
            patch.object(app_module, "append_to_csv") as mock_append,
        ):
            response = self.client.post(
                "/analyze",
                data={"known_status": "Unknown", "input_url": target},
            )

        self.assertEqual(response.status_code, 200)
        mock_vt.assert_called_once_with(target)
        mock_append.assert_called_once_with(target, "Spam")
        data = response.get_json()
        self.assertEqual(data["result"]["ml_label"], "Spam")
        self.assertIn("malicious", data["summary"].lower())

    def test_analyze_unknown_status_vt_error_retains_svm_label(self):
        """POST /analyze should fall back to SVM label when VirusTotal errors."""
        target = "https://example.org/path"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "follow_redirects", return_value=(target, True)),
            patch.object(app_module, "predict_with_model", return_value=("Safe", 55.0)),
            patch.object(
                app_module,
                "check_with_virustotal",
                return_value=("Error", "VirusTotal API key not set - Internal", 0, 0),
            ),
            patch.object(app_module, "append_to_csv") as mock_append,
            patch.object(app_module, "generate_summary", return_value="Summary"),
        ):
            response = self.client.post(
                "/analyze",
                data={"known_status": "Unknown", "input_url": target},
            )

        self.assertEqual(response.status_code, 200)
        mock_append.assert_called_once_with(target, "Safe")
        data = response.get_json()
        self.assertEqual(data["result"]["ml_label"], "Safe")
        self.assertEqual(data["result"]["vt_reason"], "Used SVM prediction - Internal")

    def test_analyze_safety_status_records_user_feedback(self):
        """POST /analyze with safety_status saves feedback and returns full result."""
        target = "https://trusted.example.com"
        with (
            patch.object(app_module, "classifier", MagicMock()),
            patch.object(app_module, "follow_redirects", return_value=(target, True)),
            patch.object(app_module, "append_to_csv") as mock_append,
            patch.object(app_module, "generate_summary", return_value="Trusted site"),
        ):
            response = self.client.post(
                "/analyze",
                data={"safety_status": "Safe", "input_url": target},
            )

        self.assertEqual(response.status_code, 200)
        mock_append.assert_called_once_with(target, "Safe")
        data = response.get_json()
        self.assertTrue(data["feedback_submitted"])
        self.assertTrue(data["show_report_form"])
        self.assertEqual(data["result"]["vt_reason"], "User-provided feedback")
        self.assertEqual(data["result"]["ml_prob"], "100.00")

    def test_report_valid_request_updates_dataset(self):
        """POST /report with valid fields should call append_to_csv and return 200."""
        target = "https://reported.example.com"
        with patch.object(app_module, "append_to_csv") as mock_append:
            response = self.client.post(
                "/report",
                data={"input_url": target, "report_status": "Spam"},
            )

        self.assertEqual(response.status_code, 200)
        mock_append.assert_called_once_with(target, "Spam")
        data = response.get_json()
        self.assertEqual(data["reported_status"], "Spam")
        self.assertIn("Thank you", data["message"])

    def test_report_missing_fields_returns_400(self):
        """POST /report missing required fields should return 400."""
        response = self.client.post("/report", data={"input_url": "https://example.com"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "Invalid report request")

    def test_rate_limit_returns_429_json(self):
        """Exceeding 20 requests/hour on /report should trigger the 429 JSON handler."""
        with patch.object(app_module, "append_to_csv"):
            for i in range(20):
                res = self.client.post(
                    "/report",
                    data={"input_url": f"https://example.com/{i}", "report_status": "Safe"},
                )
                self.assertEqual(res.status_code, 200)

            limited = self.client.post(
                "/report",
                data={"input_url": "https://example.com/over", "report_status": "Safe"},
            )
        self.assertEqual(limited.status_code, 429)
        self.assertIn("Rate limit exceeded", limited.get_json()["error"])


class TestCsvHelpers(unittest.TestCase):
    """Test check_url_in_csv and append_to_csv using an isolated temp directory."""

    def setUp(self):
        self.orig_cwd = os.getcwd()
        self.tmp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.tmp_dir.name)
        pd.DataFrame(
            {"url": ["https://existing.example.com"], "label": ["safe"]}
        ).to_csv("dataset.csv", index=False)

    def tearDown(self):
        os.chdir(self.orig_cwd)
        self.tmp_dir.cleanup()

    def test_check_url_in_csv_found_and_capitalized(self):
        self.assertEqual(
            app_module.check_url_in_csv("https://existing.example.com"),
            "Safe",
        )

    def test_check_url_in_csv_not_found(self):
        self.assertIsNone(app_module.check_url_in_csv("https://missing.example.com"))

    def test_append_to_csv_adds_and_updates_without_duplicating(self):
        with patch.object(app_module, "schedule_retrain") as mock_retrain:
            app_module.append_to_csv("https://new.example.com", "Spam")
            app_module.append_to_csv("https://existing.example.com", "Spam")

        self.assertEqual(mock_retrain.call_count, 2)
        df = pd.read_csv("dataset.csv")
        self.assertEqual(len(df), 2)
        labels = dict(zip(df["url"], df["label"]))
        self.assertEqual(labels["https://new.example.com"], "Spam")
        self.assertEqual(labels["https://existing.example.com"], "Spam")


if __name__ == "__main__":
    unittest.main()
