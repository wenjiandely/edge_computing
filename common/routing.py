from __future__ import annotations

from dataclasses import dataclass

from common.config import PPEConfig, RoutingConfig
from common.ppe import box_iou
from common.schema import Detection, PPEStatus


@dataclass
class RouteDecision:
    route: str
    reasons: list[str]


class RoutingDecider:
    def __init__(self, config: RoutingConfig, ppe: PPEConfig) -> None:
        self.config = config
        self.ppe = ppe

    def decide(
        self,
        frame_id: int,
        frame_shape: tuple[int, int] | tuple[int, int, int],
        detections: list[Detection],
        ppe_statuses: list[PPEStatus],
        blur_score: float,
        confidence_override: float | None = None,
    ) -> RouteDecision:
        height = float(frame_shape[0])
        width = float(frame_shape[1])
        frame_area = max(height * width, 1.0)
        threshold = confidence_override if confidence_override is not None else self.config.edge_confidence_threshold
        reasons: list[str] = []

        if self.config.periodic_sample_rate > 0 and frame_id > 0 and frame_id % self.config.periodic_sample_rate == 0:
            reasons.append("periodic_sample")
        if blur_score < self.config.min_blur_score:
            reasons.append("blur_frame")

        critical_classes = {self.ppe.person_class, self.ppe.helmet_class, self.ppe.vest_class}
        if any(item.cls in critical_classes and item.conf < threshold for item in detections):
            reasons.append("low_confidence_critical")

        if any(
            item.cls in {self.ppe.helmet_class, self.ppe.vest_class}
            and (item.box.area / frame_area) < self.config.min_small_object_area_ratio
            for item in detections
        ):
            reasons.append("small_critical_object")

        persons = [item for item in detections if item.cls == self.ppe.person_class]
        person_conf_by_track_id = {
            item.track_id: item.conf
            for item in persons
            if item.track_id is not None
        }
        if len(persons) >= 2:
            for index, left in enumerate(persons):
                for right in persons[index + 1 :]:
                    if box_iou(left.box, right.box) >= self.config.person_overlap_iou:
                        reasons.append("crowded_overlap")
                        break
                if "crowded_overlap" in reasons:
                    break

        should_review_risk = False
        if self.config.risk_first_review:
            for status in ppe_statuses:
                if status.risk_level not in {"medium", "high"}:
                    continue
                person_conf = person_conf_by_track_id.get(status.track_id)
                if person_conf is None or person_conf < threshold:
                    should_review_risk = True
                    break
        if should_review_risk:
            reasons.append("suspected_ppe_violation")

        route = "cloud" if reasons else "edge"
        return RouteDecision(route=route, reasons=reasons)

