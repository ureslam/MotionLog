import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from ai_camera import server
from ai_camera.motion import MotionAnalyzer


class RecordingTests(unittest.TestCase):
    def test_live_recording_receives_frames_while_analysis_is_busy(self):
        clip_started, capture_finished = Event(), Event()
        clock = SimpleNamespace(now=0)

        class Capture:
            index = 0

            def read(self):
                if self.index == 75:
                    capture_finished.set()
                    return False, None
                if self.index == 1 and not clip_started.wait(5):
                    raise RuntimeError('The analysis worker did not start the recording.')
                clock.now = self.index / 25
                picture = np.full((640, 360, 3), 20 + self.index * 3, dtype=np.uint8)
                self.index += 1
                return True, picture

        class SlowAnalyzer(MotionAnalyzer):
            def analyze(self, frame, now):
                self.recorder.start(frame, self.motion_event)
                clip_started.set()
                if not capture_finished.wait(5):
                    raise RuntimeError('Live capture stalled during analysis.')
                return now, [], []

        with TemporaryDirectory() as directory, patch.object(server, 'DATA', Path(directory)):
            config = server.read_config()
            config.update(clip_fps=25, save_snapshots=False)
            monitor = server.Monitor(config, phone='http://127.0.0.1:4747/video')
            analyzer = SlowAnalyzer(monitor)
            with patch.object(server, 'time', SimpleNamespace(monotonic=lambda: clock.now)):
                try:
                    monitor.run_live(Capture(), analyzer, camera='phone')
                finally:
                    analyzer.close()

            event, = monitor.journal()
            self.assertEqual(event['camera'], 'phone')
            self.assertEqual(event['clip_state'], 'ready')
            self.assertAlmostEqual(event['clip_seconds'], 3.0)
            recording = cv2.VideoCapture(str(monitor.evidence_path(event['clip'])))
            try:
                self.assertAlmostEqual(recording.get(cv2.CAP_PROP_FPS), 25)
                shades = []
                while True:
                    ok, frame = recording.read()
                    if not ok:
                        break
                    shades.append(round(float(frame.mean())))
            finally:
                recording.release()
            self.assertEqual(len(shades), 75)
            # Check actual image changes, since repeating one frame also produces a 25 FPS file.
            self.assertGreaterEqual(len(set(shades)), 70)
