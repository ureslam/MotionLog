"""Explainable, conservative event rules; these are observations, not crime verdicts."""

from dataclasses import dataclass
from math import hypot

VEHICLES = frozenset(('bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'))
LARGE_OBJECTS = frozenset(('bench', 'chair', 'couch', 'bed', 'dining table', 'tv', 'refrigerator',
                          'washing machine', 'oven', 'potted plant'))
PORTABLE_OBJECTS = frozenset(('backpack', 'handbag', 'suitcase', 'umbrella', 'sports ball',
                             'bottle', 'cup', 'laptop', 'keyboard', 'cell phone', 'book', 'vase',
                             'scissors', 'teddy bear', 'hair drier', 'clock', 'mouse', 'remote',
                             'skateboard', 'broom', 'shoe'))
SCENE_LABELS = VEHICLES | LARGE_OBJECTS | PORTABLE_OBJECTS | {'person'}


@dataclass
class Detection:
    label: str
    box: tuple[int, int, int, int]
    confidence: float
    track_id: int = -1

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class CentroidTracker:
    def __init__(self, max_age=2.0):
        self.max_age = max_age
        self.next_id = 1
        self.tracks = {}

    def update(self, detections, now):
        active = {key: value for key, value in self.tracks.items() if now - value[2] <= self.max_age}
        available = set(active)
        for detection in detections:
            cx, cy = detection.center
            width = detection.box[2] - detection.box[0]
            height = detection.box[3] - detection.box[1]
            candidates = [(hypot(cx - x, cy - y), key) for key, (label, (x, y), _) in active.items()
                          if key in available and label == detection.label]
            distance, key = min(candidates, default=(float('inf'), None))
            if key is None or distance > max(width, height) * 0.7:
                key = self.next_id
                self.next_id += 1
            else:
                available.remove(key)
            detection.track_id = key
            active[key] = (detection.label, (cx, cy), now)
        self.tracks = active
        return detections


class ZoneEntries:
    def __init__(self):
        self.zone = None
        self.inside = {}

    def evaluate(self, detections, zone, width, height, now):
        zone = tuple(zone)
        zone_changed = zone != self.zone
        if zone_changed:
            self.inside.clear()
            self.zone = zone
        x1, y1, x2, y2 = zone
        self.inside = {key: seen for key, seen in self.inside.items() if now - seen <= 2}
        events = []
        for item in detections:
            left, top, right, bottom = item.box
            large = (item.label in LARGE_OBJECTS and
                     (right - left) * (bottom - top) >= width * height * .025)
            if item.label not in VEHICLES and not large:
                continue
            if not (x1 * width <= item.center[0] <= x2 * width and y1 * height <= bottom <= y2 * height):
                self.inside.pop(item.track_id, None)
                continue
            if item.track_id not in self.inside and not zone_changed:
                events.append({'type': 'restricted_zone', 'zone_object': item.label,
                               'object_track_id': item.track_id})
            self.inside[item.track_id] = now
        return events
