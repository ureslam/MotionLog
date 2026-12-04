"""Track stationary items in a fixed-camera scene, including unclassified items."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from .logic import PORTABLE_OBJECTS


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(first, second):
    return (max(0, min(first[2], second[2]) - max(first[0], second[0])) *
            max(0, min(first[3], second[3]) - max(first[1], second[1])))


def crop(image, box):
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


@dataclass
class SceneItem:
    number: int
    box: tuple
    label: str
    template: np.ndarray
    features: np.ndarray
    first_seen: float
    manually_marked: bool
    alone_since: float | None = None
    missing_since: float | None = None
    contact: tuple | None = None
    reported: bool = False

    def visible(self, image):
        changed = cv2.absdiff(self.template, crop(image, self.box)) >= 25
        return np.mean(changed[self.features]) < .32


class SceneItems:
    # Sample the scene independently of the much higher preview frame rate.
    interval = .25

    def __init__(self, config):
        self.unattended_seconds = config.get('unattended_seconds', 20)
        self.stationary_seconds = max(self.unattended_seconds, config.get('stationary_item_seconds', 60))
        self.missing_seconds = config.get('item_missing_seconds', 4)
        self.next_sample = float('-inf')
        self.background = None
        self.previous = None
        self.started_at = None
        self.items = []
        self.next_item = 1
        self.manual_references = {}
        self.armed_regions = []
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def _new_item(self, image, box, label, now, manually_marked=False):
        template = crop(image, box).copy()
        edges = cv2.Laplacian(template, cv2.CV_16S)
        features = np.abs(edges) >= 18
        if np.count_nonzero(features) < 12:
            features[:] = True
        item = SceneItem(self.next_item, box, label, template, features, now, manually_marked)
        self.next_item += 1
        return item

    def _event(self, item, kind, change, now):
        event = {'type': kind, 'item_change': change, 'object_track_id': item.number,
                 'item_label': item.label, 'item_age_seconds': now - item.first_seen}
        if change == 'moved':
            event['item_change_delay'] = now - item.missing_since
            if item.contact is not None:
                track_id, face, contact_at = item.contact
                if item.missing_since - contact_at <= 6:
                    event.update(person_track_id=track_id, face=face)
        return event

    def evaluate(self, frame, detections, faces, manual_zones, now):
        if now < self.next_sample:
            return []
        self.next_sample = now + self.interval
        height, width = frame.shape[:2]
        scale = min(1, 480 / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        image = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if self.background is None or image.shape != self.background.shape:
            self.background = image
            self.previous = image
            self.started_at = now
            self.items.clear()
            self.manual_references.clear()
            self.armed_regions = []
            return []

        # Cancel a nearly uniform shift in exposure without absorbing moved items into the reference.
        delta = int(np.median(image[::4, ::4].astype(np.int16) - self.background[::4, ::4]))
        image = np.clip(image.astype(np.int16) - delta, 0, 255).astype(np.uint8)
        foreground = cv2.absdiff(image, self.background)
        recent = cv2.absdiff(image, self.previous)
        self.previous = image
        # A camera move or abrupt scene-wide change invalidates elapsed absence measurements.
        if np.mean(foreground >= 25) > .48:
            for item in self.items:
                item.missing_since = None
                item.contact = None
            return []

        def scaled(box):
            return tuple(round(max(0, min(value, bound)) * ratio) for value, bound, ratio in
                         zip(box, (width, height, width, height), (size[0] / width, size[1] / height) * 2))

        people = [(person, scaled(person.box)) for person in detections if person.label == 'person']
        boxes = [tuple(round(value * size[index % 2]) for index, value in enumerate(zone)) for zone in manual_zones]
        if set(boxes) != self.manual_references.keys():
            added = set(boxes) - self.manual_references.keys()
            self.items = [item for item in self.items if (item.manually_marked and item.box in boxes)
                          or (not item.manually_marked and not any(
                              overlap(item.box, box) >= min(area(item.box), area(box)) * .45 for box in added))]
            self.manual_references = {box: self.manual_references.get(box) for box in boxes}

        events = []
        kept = []
        for item in self.items:
            covered = any(overlap(item.box, box) >= area(item.box) * .25 for _, box in people)
            nearby = [(person, box) for person, box in people if self._near(item.box, box)]
            if item.missing_since is None and len(nearby) == 1:
                person, _ = nearby[0]
                name = faces.get(person.track_id)
                if name is None and item.contact and item.contact[0] == person.track_id:
                    name = item.contact[1]
                item.contact = (person.track_id, name, now)
            elif len(nearby) > 1:
                item.contact = None
            if covered or item.visible(image):
                item.missing_since = None
                if nearby:
                    item.alone_since = None
                elif item.alone_since is None:
                    item.alone_since = now
                if (not covered and not item.reported and item.alone_since is not None and
                        now - item.alone_since >= self.unattended_seconds):
                    item.reported = True
                    events.append(self._event(item, 'unattended_item', 'appeared', now))
                kept.append(item)
                continue

            if item.missing_since is None:
                item.missing_since = now
            if now - item.missing_since < self.missing_seconds:
                kept.append(item)
                continue
            if item.reported:
                events.append(self._event(item, 'unattended_item', 'moved', now))
            if item.manually_marked or item.missing_since - item.first_seen >= self.stationary_seconds:
                events.append(self._event(item, 'possible_stealing', 'moved', now))
            if item.visible(self.background):
                # The first frame contained this item. Its former spot is now the empty reference.
                crop(self.background, item.box)[:] = crop(image, item.box)
                crop(foreground, item.box)[:] = 0
        self.items = kept

        self._discover_marked(image, recent, people, now)
        armed_boxes = {item.box for item in self.items if item.manually_marked}
        self.armed_regions = [zone for zone, box in zip(manual_zones, boxes) if box in armed_boxes]
        if now - self.started_at >= 2:
            self._discover(image, foreground, recent, detections, scaled, now)
        return events

    @staticmethod
    def _near(item, person):
        horizontal = max(0, item[0] - person[2], person[0] - item[2])
        vertical = max(0, item[1] - person[3], person[1] - item[3])
        return hypot(horizontal, vertical) <= max(8, (person[2] - person[0]) * .35)

    def _discover_marked(self, image, recent, people, now):
        armed = {item.box for item in self.items if item.manually_marked}
        for box, reference in self.manual_references.items():
            if box in armed or min(box[2] - box[0], box[3] - box[1]) < 5:
                continue
            if any(overlap(box, person_box) >= area(box) * .25 for _, person_box in people):
                continue
            if np.mean(crop(recent, box) >= 20) > .12:
                continue
            if reference is None or reference.visible(image):
                item = self._new_item(image, box, 'item', now, manually_marked=True)
                self.items.append(item)
                self.manual_references[box] = item

    def _discover(self, image, foreground, recent, detections, scaled, now):
        candidates = [(scaled(item.box), item.label) for item in detections if item.label in PORTABLE_OBJECTS]
        mask = cv2.threshold(foreground, 24, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:16]:
            fraction = cv2.contourArea(contour) / mask.size
            if .00055 <= fraction <= .15:
                x, y, width, height = cv2.boundingRect(contour)
                box = (max(0, x - 2), max(0, y - 2), min(mask.shape[1], x + width + 2),
                       min(mask.shape[0], y + height + 2))
                texture = np.abs(cv2.Laplacian(crop(image, box), cv2.CV_16S))
                previous_texture = np.abs(cv2.Laplacian(crop(self.background, box), cv2.CV_16S))
                if np.count_nonzero((texture >= 24) & (previous_texture < 18)) >= 8:
                    candidates.append((box, 'item'))
        excluded = [scaled(item.box) for item in detections if item.label not in PORTABLE_OBJECTS]
        automatic_count = sum(not item.manually_marked for item in self.items)
        for box, label in candidates:
            if automatic_count >= 16:
                break
            if min(box[2] - box[0], box[3] - box[1]) < 5:
                continue
            if any(overlap(box, region) >= min(area(box), area(region)) * .45 for region in self.manual_references):
                continue
            if any(overlap(box, other.box) >= min(area(box), area(other.box)) * .45 for other in self.items):
                continue
            if any(overlap(box, other) >= area(box) * .25 for other in excluded):
                continue
            if np.mean(crop(recent, box) >= 20) > .12:
                continue
            self.items.append(self._new_item(image, box, label, now))
            automatic_count += 1
