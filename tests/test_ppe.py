import unittest

from common.ppe import PPEAnalyzer
from common.schema import Box, Detection


class PPEAnalyzerTests(unittest.TestCase):
    def test_missing_helmet_becomes_high_risk_after_threshold(self) -> None:
        analyzer = PPEAnalyzer(
            person_class="person",
            helmet_class="helmet",
            vest_class="safety-vest",
            head_class="head",
            consecutive_missing_frames=3,
        )

        person = Detection("person", 0.9, Box(10, 10, 110, 210))
        head = Detection("head", 0.8, Box(35, 10, 80, 60))
        vest = Detection("safety-vest", 0.9, Box(25, 80, 95, 180))

        status = None
        for frame_id in range(1, 4):
            status = analyzer.analyze(frame_id, [person, head, vest])[0]

        self.assertIsNotNone(status)
        self.assertEqual(status.risk_level, "high")
        self.assertFalse(status.helmet_ok)
        self.assertTrue(status.vest_ok)

    def test_helmet_and_vest_keep_person_low_risk(self) -> None:
        analyzer = PPEAnalyzer(
            person_class="person",
            helmet_class="helmet",
            vest_class="safety-vest",
            head_class="head",
            consecutive_missing_frames=3,
        )

        detections = [
            Detection("person", 0.9, Box(10, 10, 110, 210)),
            Detection("helmet", 0.95, Box(35, 8, 85, 55)),
            Detection("head", 0.8, Box(35, 10, 80, 60)),
            Detection("safety-vest", 0.9, Box(25, 80, 95, 180)),
        ]
        status = analyzer.analyze(1, detections)[0]

        self.assertEqual(status.risk_level, "low")
        self.assertTrue(status.helmet_ok)
        self.assertTrue(status.vest_ok)


if __name__ == "__main__":
    unittest.main()

