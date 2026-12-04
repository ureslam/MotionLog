import unittest

import cv2
import numpy as np

from ai_camera.logic import CentroidTracker, Detection, ZoneEntries
from ai_camera.scene_items import SceneItems


class RulesTests(unittest.TestCase):
    def test_zone_accepts_vehicle_and_large_object_only(self):
        rules = ZoneEntries()
        zone = [.5, .1, 1, 1]
        person = Detection('person', (60, 10, 90, 80), .9, 1)
        small = Detection('chair', (60, 40, 70, 50), .9, 2)
        car = Detection('car', (60, 10, 90, 80), .9, 3)
        table = Detection('dining table', (50, 40, 95, 80), .9, 4)
        outside = Detection('car', (5, 10, 30, 80), .9, 3)
        self.assertEqual(rules.evaluate([outside], zone, 100, 100, -.5), [])
        events = rules.evaluate([person, small, car, table], zone, 100, 100, 0)
        self.assertEqual([event['zone_object'] for event in events], ['car', 'dining table'])
        self.assertEqual(rules.evaluate([car], zone, 100, 100, 1), [])
        self.assertEqual(rules.evaluate([outside], zone, 100, 100, 2), [])
        self.assertEqual(rules.evaluate([car], zone, 100, 100, 3)[0]['type'], 'restricted_zone')

    def test_tracker_keeps_short_track(self):
        tracker = CentroidTracker()
        first = tracker.update([Detection('person', (0, 0, 50, 80), .8)], 0)[0]
        second = tracker.update([Detection('person', (3, 0, 53, 80), .8)], 1)[0]
        self.assertEqual(first.track_id, second.track_id)


class SceneItemTests(unittest.TestCase):
    def setUp(self):
        self.scene = SceneItems(dict(unattended_seconds=2, stationary_item_seconds=6, item_missing_seconds=2))
        self.empty = np.full((240, 320, 3), 82, dtype=np.uint8)
        self.with_broom = self.empty.copy()
        cv2.line(self.with_broom, (95, 153), (136, 72), (215, 215, 215), 6)
        cv2.rectangle(self.with_broom, (77, 149), (108, 169), (175, 175, 175), -1)

    def observe(self, frame, seconds, people=(), region=None, faces=None):
        return self.scene.evaluate(frame, people, faces or {}, [region] if region else [], seconds)

    def test_unclassified_item_appears_and_is_removed(self):
        for second in range(3):
            self.assertEqual(self.observe(self.empty, second), [])
        events = []
        for second in range(3, 12):
            events.extend(self.observe(self.with_broom, second))
        self.assertEqual([(event['type'], event['item_change']) for event in events],
                         [('unattended_item', 'appeared')])
        appeared = events[0]
        self.assertGreater(appeared['item_age_seconds'], 0)
        person = Detection('person', (111, 80, 165, 180), .9, 5)
        self.observe(self.with_broom, 12, [person], faces={5: 'Test profile'})
        self.assertEqual(self.observe(self.empty, 13), [])
        self.assertEqual(self.observe(self.empty, 14), [])
        removed = self.observe(self.empty, 15)
        self.assertEqual([event['type'] for event in removed], ['unattended_item', 'possible_stealing'])
        self.assertEqual(removed[1]['object_track_id'], appeared['object_track_id'])
        self.assertEqual(removed[1]['face'], 'Test profile')
        self.assertEqual(removed[1]['person_track_id'], 5)
        self.assertEqual(self.observe(self.empty, 30), [])

    def test_manually_marked_existing_item_survives_person_cover(self):
        region = [.22, .27, .45, .72]
        for second in range(9):
            self.observe(self.with_broom, second, region=region)
        person = Detection('person', (58, 20, 172, 213), .9, 10)
        covered = self.empty.copy()
        cv2.rectangle(covered, (58, 20), (172, 213), (138, 138, 138), -1)
        for second in range(9, 13):
            self.assertEqual(self.observe(covered, second, [person], region), [])
        self.assertEqual(self.observe(self.with_broom, 13, region=region), [])
        for second in range(14, 16):
            self.assertEqual(self.observe(self.empty, second, region=region), [])
        self.assertEqual([event['type'] for event in self.observe(self.empty, 16, region=region)],
                         ['unattended_item', 'possible_stealing'])
        self.assertFalse(self.scene.items)
        self.observe(self.empty, 17, region=region)
        self.assertFalse(self.scene.items)
        self.observe(self.with_broom, 18, region=region)
        self.observe(self.with_broom, 19, region=region)
        self.assertEqual(len(self.scene.items), 1)

    def test_item_removed_before_stationary_threshold(self):
        for second in range(3):
            self.observe(self.empty, second)
        events = []
        for second in range(3, 8):
            events.extend(self.observe(self.with_broom, second))
        for second in range(8, 11):
            events.extend(self.observe(self.empty, second))
        self.assertEqual([event['type'] for event in events], ['unattended_item', 'unattended_item'])

    def test_newly_marked_item_reports_removal_without_waiting_a_minute(self):
        self.scene = SceneItems({})
        region = [.22, .27, .45, .72]
        classified_item = Detection('chair', (64, 52, 145, 175), .9, 2)
        self.observe(self.with_broom, 0)
        self.assertEqual(self.observe(self.with_broom, .25, [classified_item], region), [])
        self.assertEqual(self.scene.armed_regions, [region])
        self.assertEqual(self.observe(self.empty, .5, region=region), [])
        self.assertEqual(self.observe(self.empty, 4.25, region=region), [])
        removed = self.observe(self.empty, 4.5, region=region)
        self.assertEqual([event['type'] for event in removed], ['possible_stealing'])
        self.assertEqual(self.scene.armed_regions, [])
        self.assertEqual(self.observe(self.empty, 10, region=region), [])

    def test_marking_waits_for_a_clear_view_of_the_item(self):
        region = [.22, .27, .45, .72]
        covered = Detection('person', (70, 50, 145, 175), .9, 5)
        self.observe(self.with_broom, 0)
        self.observe(self.with_broom, .25, [covered], region)
        self.assertEqual(self.scene.armed_regions, [])
        self.observe(self.with_broom, .5, region=region)
        self.assertEqual(self.scene.armed_regions, [region])

    def test_uniform_exposure_jump_does_not_emit_removal(self):
        region = [.22, .27, .45, .72]
        for second in range(9):
            self.observe(self.with_broom, second, region=region)
        bright = cv2.add(self.with_broom, np.full_like(self.with_broom, 28))
        for second in range(9, 17):
            self.assertEqual(self.observe(bright, second, region=region), [])

    def test_two_marked_items_are_tracked_independently(self):
        both = self.with_broom.copy()
        cv2.rectangle(both, (232, 145), (280, 175), (170, 170, 170), -1)
        regions = [[.22, .27, .45, .72], [.71, .57, .90, .76]]
        for second in range(9):
            self.scene.evaluate(both, [], {}, regions, second)
        initial_items = list(self.scene.items)
        self.assertEqual(len(initial_items), 2)
        moved = []
        for second in range(9, 13):
            moved.extend(self.scene.evaluate(self.with_broom, [], {}, regions, second))
        self.assertEqual([event['type'] for event in moved], ['unattended_item', 'possible_stealing'])
        self.assertEqual(moved[1]['object_track_id'], initial_items[1].number)
        self.assertEqual(self.scene.items, [initial_items[0]])


if __name__ == '__main__':
    unittest.main()
