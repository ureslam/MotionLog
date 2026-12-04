"""Motion detection for a fixed camera, with optional local face matching."""

from .faces import UNKNOWN_FACE
from .logic import Detection
from .motion_clips import MotionClipRecorder


class MotionAnalyzer:
    warning = ''
    motion_event = {'type': 'motion', 'reason': 'В кадре обнаружено движение.'}

    def __init__(self, monitor, faces=None):
        import cv2

        self.cv = cv2
        self.monitor = monitor
        self.faces = faces
        self.identified = []
        self.last_face_scan = float('-inf')
        self.background = cv2.createBackgroundSubtractorMOG2(history=160, varThreshold=25, detectShadows=False)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.started_at = None
        self.candidate_frames = 0
        self.last_motion = None
        self.in_episode = False
        self.episode_started = None
        self.motion_logged = False
        self.recorder = MotionClipRecorder(cv2, monitor)

    def analyze(self, frame, now):
        cv = self.cv
        height, width = frame.shape[:2]
        scale = min(1, 480 / max(width, height))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv.INTER_AREA)
        gray = cv.GaussianBlur(gray, (5, 5), 0)

        if self.started_at is None:
            self.started_at = now
        warming_up = now - self.started_at < 1.5
        mask = self.background.apply(gray, learningRate=.1 if warming_up else .006)
        large_change = cv.countNonZero(mask) > mask.size * .65
        if large_change:
            # Ignore a frame-wide jump in brightness, such as an exposure change.
            self.background.apply(gray, learningRate=1)
        if warming_up or large_change:
            return self._observe([], frame, now)

        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self.kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, self.kernel)
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        boxes = [cv.boundingRect(contour) for contour in contours if cv.contourArea(contour) >= mask.size * .006]
        scale_x = width / gray.shape[1]
        scale_y = height / gray.shape[0]
        detections = [Detection('motion', (round(x * scale_x), round(y * scale_y),
                                           round((x + w) * scale_x), round((y + h) * scale_y)), 1)
                      for x, y, w, h in boxes]
        return self._observe(detections, frame, now)

    def _observe(self, detections, frame, now):
        if self.in_episode and now - self.episode_started >= 90:
            self.close()
        scanned = self.faces is not None and now - self.last_face_scan >= .28
        if scanned:
            self.identified = self.monitor.scan_faces(self.faces, frame, now)
            self.last_face_scan = now
            self.recorder.observe_faces(self.identified, now)
        if not self.recorder.live_capture:
            self.recorder.observe(frame, now)
        if detections:
            self.candidate_frames += 1
            if self.candidate_frames >= 3 or self.in_episode:
                self.last_motion = now
                if not self.in_episode:
                    self.in_episode = True
                    self.episode_started = now
                    face_boxes = [(box, UNKNOWN_FACE) for box, _ in self.identified] if scanned else []
                    snapshot = self.monitor.annotate(frame.copy(), detections, face_boxes)
                    self.recorder.start(snapshot, self.motion_event)
                    self.motion_logged = True
                elif not self.motion_logged and self.candidate_frames >= 3:
                    snapshot = self.monitor.annotate(frame.copy(), detections, ())
                    if self.recorder.event_id is not None:
                        self.recorder.add_related(self.motion_event, snapshot)
                    else:
                        self.monitor.add_event(self.motion_event.copy(), snapshot)
                    self.motion_logged = True
        else:
            self.candidate_frames = 0
            if self.in_episode and now - self.episode_started >= 10 and now - self.last_motion >= 4:
                self.close()
        if self.in_episode:
            fresh_faces = self.identified if scanned else []
            if now - self.episode_started >= .7:
                self.recorder.consider_cover(frame, detections, fresh_faces)
        return now, detections if self.in_episode else [], self.identified

    def record_scene_events(self, events, snapshot, now):
        # Share the same clip between journal entries produced by one physical event.
        if any(event.get('item_change') == 'moved' for event in events):
            self.last_motion = now
            if not self.in_episode:
                self.in_episode = True
                self.episode_started = now
                self.recorder.start(snapshot, events[0])
                events = events[1:]
        for event in events:
            if self.recorder.event_id is not None:
                self.recorder.add_related(event, snapshot)
            else:
                self.monitor.add_event(event, snapshot)

    def close(self):
        self.recorder.close()
        self.in_episode = False
        self.motion_logged = False
        self.candidate_frames = 0
