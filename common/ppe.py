from __future__ import annotations

from dataclasses import dataclass

from common.schema import Box, Detection, PPEStatus


def box_iou(a: Box, b: Box) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    union = a.area + b.area - inter_area
    return inter_area / union if union > 0 else 0.0


def center_in_region(box: Box, region: Box) -> bool:
    cx, cy = box.center
    return region.x1 <= cx <= region.x2 and region.y1 <= cy <= region.y2


def person_upper_region(person_box: Box) -> Box:
    return Box(
        x1=person_box.x1,
        y1=person_box.y1,
        x2=person_box.x2,
        y2=person_box.y1 + person_box.height * 0.45,
    )


def person_torso_region(person_box: Box) -> Box:
    return Box(
        x1=person_box.x1 + person_box.width * 0.1,
        y1=person_box.y1 + person_box.height * 0.28,
        x2=person_box.x2 - person_box.width * 0.1,
        y2=person_box.y1 + person_box.height * 0.82,
    )


@dataclass
class _TrackState:
    box: Box
    last_frame_id: int
    missing_helmet_frames: int = 0
    missing_vest_frames: int = 0


class SimplePersonTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_track_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def update(self, frame_id: int, persons: list[Detection]) -> list[Detection]:
        updated: list[Detection] = []
        used_tracks: set[int] = set()

        for person in persons:
            match_track_id = None
            best_iou = 0.0
            for track_id, state in self._tracks.items():
                if track_id in used_tracks:
                    continue
                score = box_iou(person.box, state.box)
                if score > best_iou and score >= self.iou_threshold:
                    best_iou = score
                    match_track_id = track_id

            if match_track_id is None:
                match_track_id = self._next_track_id
                self._next_track_id += 1

            person.track_id = match_track_id
            updated.append(person)
            used_tracks.add(match_track_id)

            previous = self._tracks.get(match_track_id)
            if previous is None:
                self._tracks[match_track_id] = _TrackState(box=person.box, last_frame_id=frame_id)
            else:
                previous.box = person.box
                previous.last_frame_id = frame_id

        expired = [
            track_id
            for track_id, state in self._tracks.items()
            if frame_id - state.last_frame_id > self.max_age
        ]
        for track_id in expired:
            self._tracks.pop(track_id, None)

        return updated

    def state_for(self, track_id: int) -> _TrackState:
        return self._tracks[track_id]


class PPEAnalyzer:
    def __init__(
        self,
        person_class: str,
        helmet_class: str,
        vest_class: str,
        head_class: str,
        consecutive_missing_frames: int = 5,
    ) -> None:
        self.person_class = person_class
        self.helmet_class = helmet_class
        self.vest_class = vest_class
        self.head_class = head_class
        self.consecutive_missing_frames = consecutive_missing_frames
        self.tracker = SimplePersonTracker()

    def analyze(self, frame_id: int, detections: list[Detection]) -> list[PPEStatus]:
        persons = [item for item in detections if item.cls == self.person_class]
        persons = self.tracker.update(frame_id, persons)
        others = [item for item in detections if item.cls != self.person_class]

        statuses: list[PPEStatus] = []
        for person in persons:
            assert person.track_id is not None
            upper = person_upper_region(person.box)
            torso = person_torso_region(person.box)

            helmet_seen = any(
                item.cls == self.helmet_class
                and center_in_region(item.box, upper)
                and box_iou(item.box, person.box) > 0.01
                for item in others
            )
            head_seen = any(
                item.cls == self.head_class
                and center_in_region(item.box, upper)
                and box_iou(item.box, person.box) > 0.01
                for item in others
            )
            vest_seen = any(
                item.cls == self.vest_class
                and center_in_region(item.box, torso)
                and box_iou(item.box, person.box) > 0.01
                for item in others
            )

            state = self.tracker.state_for(person.track_id)
            state.missing_helmet_frames = 0 if helmet_seen else state.missing_helmet_frames + 1
            state.missing_vest_frames = 0 if vest_seen else state.missing_vest_frames + 1

            reasons: list[str] = []
            if head_seen and not helmet_seen:
                reasons.append("head_without_helmet")
            if not vest_seen:
                reasons.append("vest_missing_or_uncertain")

            risk_level = "low"
            if (
                state.missing_helmet_frames >= self.consecutive_missing_frames
                or state.missing_vest_frames >= self.consecutive_missing_frames
            ):
                risk_level = "high"
            elif reasons:
                risk_level = "medium"

            statuses.append(
                PPEStatus(
                    track_id=person.track_id,
                    person_box=person.box,
                    helmet_ok=helmet_seen,
                    vest_ok=vest_seen,
                    head_seen=head_seen,
                    risk_level=risk_level,
                    reasons=reasons,
                    consecutive_missing_helmet=state.missing_helmet_frames,
                    consecutive_missing_vest=state.missing_vest_frames,
                )
            )

        return statuses

