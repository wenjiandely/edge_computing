import unittest

from common.config import PPEConfig, RoutingConfig
from common.routing import RoutingDecider
from common.schema import Box, Detection, PPEStatus


class RoutingDeciderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.routing = RoutingConfig(
            edge_confidence_threshold=0.55,
            min_blur_score=80.0,
            min_small_object_area_ratio=0.004,
            periodic_sample_rate=30,
            risk_first_review=True,
            cloud_timeout_ms=500,
            person_overlap_iou=0.20,
            jpeg_quality=80,
        )
        self.ppe = PPEConfig(
            person_class="person",
            helmet_class="helmet",
            vest_class="safety-vest",
            head_class="head",
            tools_class="tools",
        )
        self.decider = RoutingDecider(self.routing, self.ppe)

    def test_low_confidence_person_routes_to_cloud(self) -> None:
        decision = self.decider.decide(
            frame_id=1,
            frame_shape=(720, 1280, 3),
            detections=[Detection("person", 0.4, Box(10, 10, 100, 200))],
            ppe_statuses=[],
            blur_score=120.0,
        )
        self.assertEqual(decision.route, "cloud")
        self.assertIn("low_confidence_critical", decision.reasons)

    def test_clean_frame_stays_on_edge(self) -> None:
        decision = self.decider.decide(
            frame_id=1,
            frame_shape=(720, 1280, 3),
            detections=[Detection("person", 0.91, Box(100, 80, 280, 540))],
            ppe_statuses=[],
            blur_score=120.0,
        )
        self.assertEqual(decision.route, "edge")
        self.assertEqual(decision.reasons, [])

    def test_medium_risk_prioritizes_cloud_review(self) -> None:
        decision = self.decider.decide(
            frame_id=1,
            frame_shape=(720, 1280, 3),
            detections=[Detection("person", 0.91, Box(100, 80, 280, 540))],
            ppe_statuses=[
                PPEStatus(
                    track_id=1,
                    person_box=Box(100, 80, 280, 540),
                    helmet_ok=False,
                    vest_ok=True,
                    head_seen=True,
                    risk_level="medium",
                    reasons=["head_without_helmet"],
                )
            ],
            blur_score=120.0,
        )
        self.assertEqual(decision.route, "cloud")
        self.assertIn("suspected_ppe_violation", decision.reasons)


if __name__ == "__main__":
    unittest.main()
