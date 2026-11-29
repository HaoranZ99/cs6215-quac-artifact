"""Offline checks for response routing and fallback during model reranking."""

import json
import unittest

from run_model_rerank import parse_batch


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            {"slot_id": key, "slot": ["example", "global", "f", key],
             "candidates": [{"id": "c2"}, {"id": "c3"}]}
            for key in ("x", "y")
        ]
        self.ranked = {"slot_id": "x", "ranking": ["c3", "c2"]}
        self.abstained = {"slot_id": "y", "abstain": True}

    def outcomes(self, decisions):
        response = {"status": "ok", "content": json.dumps({"decisions": decisions})}
        return [(p["status"], p["rank"]) for p in parse_batch(self.items, response)]

    def test_addresses_slots_and_preserves_original_candidate_ranks(self):
        self.assertEqual(self.outcomes([self.abstained, self.ranked]),
                         [("ranked", 3), ("abstained", None)])

    def test_missing_duplicate_and_filtered_ids_fall_back(self):
        for ranking in (["c2"], ["c2", "c2"], ["c1", "c2"]):
            with self.subTest(ranking=ranking):
                self.assertEqual(self.outcomes([{"slot_id": "x", "ranking": ranking}, self.abstained]),
                                 [("invalid_response", None), ("abstained", None)])
        self.assertEqual(self.outcomes([self.ranked, self.ranked]),
                         [("invalid_response", None), ("invalid_response", None)])

    def test_unknown_slot_invalidates_batch_and_transport_failure_retains_static(self):
        self.assertEqual(self.outcomes([self.ranked, self.abstained, {"slot_id": "unknown"}]),
                         [("invalid_response", None)] * 2)
        results = parse_batch(self.items, {"status": "error"})
        self.assertEqual([(p["status"], p["rank"]) for p in results],
                         [("request_failure", None)] * 2)


if __name__ == "__main__":
    unittest.main()
