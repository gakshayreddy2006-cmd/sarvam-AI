"""
Automated smoke & validation test suite for the Sarvam AI FastAPI Summarization API.
Runs without asyncio loopback sockets so it works cleanly in any CI/sandbox environment.
"""

from __future__ import annotations

import unittest

from fastapi import HTTPException
from pydantic import ValidationError

from app.main import SummarizeRequest, app, health, root, summarize


class TestSummarizationAPI(unittest.TestCase):
    def test_meta_and_swagger_routes(self) -> None:
        self.assertEqual(health()["status"], "ok")
        self.assertIn("en", root()["supported_languages"])
        self.assertIn("hi", root()["supported_languages"])
        paths = app.openapi().get("paths", {})
        self.assertIn("/summarize", paths)
        self.assertIn("/health", paths)
        route_paths = {getattr(r, "path", "") for r in app.routes}
        self.assertIn("/docs", route_paths)

    def test_english_summary_valid_and_fast(self) -> None:
        req = SummarizeRequest(
            text=(
                "Bengaluru is India's leading hub for regional language AI startups. "
                "Teams across the city build compact models for Hindi, Tamil, Telugu, and Kannada. "
                "More than 600 million internet users prefer regional content on mobile phones. "
                "Fast summarization APIs under two seconds help media and public portals scale. "
                "Lightweight CPU deployment also keeps cloud inference costs affordable."
            ),
            language="auto",
            num_sentences=3,
        )
        res = summarize(req)
        self.assertEqual(res.language, "en")
        self.assertEqual(res.sentence_count, 3)
        self.assertTrue(res.under_2_seconds)
        self.assertLess(res.latency_ms, 2000.0)

    def test_hindi_summary_valid_and_fast(self) -> None:
        req = SummarizeRequest(
            text=(
                "बेंगलुरु भारत में क्षेत्रीय भाषा एआई तकनीक का प्रमुख केंद्र है। "
                "कई स्टार्टअप हिंदी, तमिल, तेलुगु और कन्नड़ भाषाओं के लिए हल्के मॉडल बना रहे हैं। "
                "देश में 60 करोड़ से अधिक उपयोगकर्ता अपनी मातृभाषा में सामग्री पढ़ना पसंद करते हैं। "
                "दो सेकंड से कम समय में उत्तर देने वाले सारांश एपीआई की मांग बढ़ रही है। "
                "कम लागत वाले सीपीयू सर्वर पर इन्हें आसानी से चलाया जा सकता है।"
            ),
            language="auto",
            num_sentences=3,
        )
        res = summarize(req)
        self.assertEqual(res.language, "hi")
        self.assertEqual(res.sentence_count, 3)
        self.assertTrue(res.under_2_seconds)

    def test_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValidationError):
            SummarizeRequest(text="Too short", language="en", num_sentences=3)
        with self.assertRaises(ValidationError):
            SummarizeRequest(text="A" * 60, language="fr", num_sentences=3)
        with self.assertRaises(ValidationError):
            SummarizeRequest(text="A" * 60, language="en", num_sentences=2)
        with self.assertRaises(HTTPException):
            summarize(SummarizeRequest(text=" " * 40, language="en", num_sentences=3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
