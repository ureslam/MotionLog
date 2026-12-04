"""Short local video recordings for the motion journal."""

from collections import deque
from functools import lru_cache
from itertools import chain
from threading import Condition, Lock, Thread

from .faces import UNKNOWN_FACE


@lru_cache(maxsize=2)
def overlay_font(font_size):
    from PIL import ImageFont

    for filename in ('segoeui.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(filename, font_size)
        except OSError:
            continue
    return None


@lru_cache(maxsize=128)
def label_image(text, max_width, fallback, font_size=18):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    font = overlay_font(font_size)
    if font is None:
        font = ImageFont.load_default()
        text = fallback.encode('ascii', errors='replace').decode('ascii')
    left, top, right, bottom = font.getbbox(text)
    label = Image.new('RGB', (right - left + 20, bottom - top + 12), (13, 23, 31))
    ImageDraw.Draw(label).text((10 - left, 6 - top), text, font=font, fill=(232, 251, 248))
    label.thumbnail((max_width, label.height))
    return np.asarray(label)[:, :, ::-1]


def match_caption(names, max_width, language='kk'):
    title = 'Ықтимал сәйкестік' if language == 'kk' else 'Возможное совпадение'
    names = ', '.join(names)
    return label_image(f'{title}: {names}', max_width, f'Possible match: {names}')


class ClipEncoding:
    """Encode a clip without blocking the live capture loop."""

    def __init__(self, cv, fps, partial, final, language, samples):
        self.cv = cv
        self.fps = fps
        self.partial = partial
        self.final = final
        self.language = language
        self.pending = deque(samples, maxlen=len(samples) + fps * 3)
        self.condition = Condition()
        self.closing = False
        self.stopped = False
        self.payload = {'clip_state': 'unavailable'}
        self.faces_seen = False
        self.confirmed_matches = set()
        self.thread = Thread(target=self._encode, name='clip-encoder', daemon=True)
        self.thread.start()

    def enqueue(self, sample, *, live):
        with self.condition:
            # Offline analysis can wait for the encoder. A live source keeps accepting newer frames.
            if not live:
                self.condition.wait_for(lambda: self.stopped or len(self.pending) < self.pending.maxlen)
            if not self.stopped:
                self.pending.append(sample)
                self.condition.notify()

    def _samples(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closing)
                if not self.pending:
                    return
                sample = self.pending.popleft()
                self.condition.notify_all()
            yield sample

    def _encode(self):
        writer = None
        try:
            samples = self._samples()
            first_sample = next(samples)
            start_slot, first, *_ = first_sample
            height, width = first.shape[:2]
            size = (width, height)
            writer = self.cv.VideoWriter(str(self.partial), self.cv.CAP_FFMPEG,
                                         self.cv.VideoWriter_fourcc(*'VP80'), self.fps, size)
            if not writer.isOpened():
                return
            # Keep the first sample's metadata too, so pre-roll matches remain searchable.
            previous = first
            frames_written = 0
            for slot, picture, faces_seen, names in chain((first_sample,), samples):
                index = slot - start_slot
                for _ in range(frames_written, index):
                    writer.write(previous)
                if (picture.shape[1], picture.shape[0]) != size:
                    picture = self.cv.resize(picture, size, interpolation=self.cv.INTER_AREA)
                self.faces_seen |= faces_seen
                if names and width > 16:
                    caption = match_caption(names, width - 16, self.language)
                    label_height, label_width = caption.shape[:2]
                    if label_height + 8 <= height:
                        picture = picture.copy()
                        picture[8:8 + label_height, 8:8 + label_width] = caption
                        self.confirmed_matches.update(names)
                writer.write(picture)
                frames_written = index + 1
                previous = picture
            writer.release()
            writer = None
            if frames_written and self.partial.stat().st_size:
                self.partial.replace(self.final)
                self.payload = {'clip_state': 'ready', 'clip': self.final.name,
                                'clip_seconds': round(frames_written / self.fps, 1)}
        except (OSError, self.cv.error):
            pass
        finally:
            with self.condition:
                self.stopped = True
                self.pending.clear()
                self.condition.notify_all()
            if writer is not None:
                writer.release()
            if self.payload['clip_state'] != 'ready':
                try:
                    self.partial.unlink(missing_ok=True)
                except OSError:
                    pass

    def finish(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        self.thread.join()
        if self.faces_seen:
            self.payload.update(faces_seen=True, face_matches=sorted(self.confirmed_matches))
        if self.payload['clip_state'] == 'ready' and self.confirmed_matches:
            self.payload['clip_has_face_caption'] = True
        return self.payload


class MotionClipRecorder:
    lead_in = 6

    def __init__(self, cv, monitor):
        self.cv = cv
        self.monitor = monitor
        self.fps = monitor.config.get('clip_fps', 25)
        self.buffer = deque(maxlen=self.fps * self.lead_in + 1)
        self.capture_lock = Lock()
        self.live_capture = False
        self.capture_start = None
        self.last_slot = -1
        self.encoding = None
        self.event_id = None
        self.related_ids = []
        self.thumbnail = None
        self.cover_score = (0, 0)
        self.previous_matches = set()
        self.face_scan = (float('-inf'), False, ())

    def observe(self, frame, now):
        if self.capture_start is None:
            self.capture_start = now
        slot = round((now - self.capture_start) * self.fps)
        if slot <= self.last_slot:
            return
        self.last_slot = slot
        height, width = frame.shape[:2]
        scale = min(1, 640 / max(height, width))
        size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
        picture = self.cv.resize(frame, size, interpolation=self.cv.INTER_AREA)
        scanned_at, faces_seen, names = self.face_scan
        if not 0 <= now - scanned_at <= .5:
            faces_seen, names = False, ()
        sample = (slot, picture, faces_seen, names)
        with self.capture_lock:
            while self.buffer and slot - self.buffer[0][0] > self.fps * self.lead_in:
                self.buffer.popleft()
            self.buffer.append(sample)
            if self.encoding is not None:
                self.encoding.enqueue(sample, live=self.live_capture)

    def start(self, snapshot, event):
        self.event_id = self.monitor.add_event({**event, 'clip_state': 'recording'}, snapshot)
        self.related_ids.clear()
        self.thumbnail = None
        self.cover_score = (0, 0)
        with self.capture_lock:
            if self.buffer:
                partial = self.monitor.evidence_path(f'{self.event_id}.partial.webm')
                final = self.monitor.evidence_path(f'{self.event_id}.webm')
                self.encoding = ClipEncoding(self.cv, self.fps, partial, final,
                                             self.monitor.config.get('language', 'kk'), tuple(self.buffer))
        if self.encoding is None:
            self.close()

    def add_related(self, event, snapshot):
        related_id = self.monitor.add_event({**event, 'clip_state': 'recording',
                                             'clip_origin': self.event_id}, snapshot)
        self.related_ids.append(related_id)

    def observe_faces(self, faces, now):
        names = {name for _, name in faces if name != UNKNOWN_FACE}
        confirmed = self.previous_matches & names if now - self.face_scan[0] <= .5 else ()
        self.face_scan = (now, bool(faces), tuple(sorted(confirmed)))
        self.previous_matches = names

    def consider_cover(self, frame, detections, faces=()):
        if self.encoding is None or not self.monitor.config['save_snapshots'] or not (detections or faces):
            return
        boxes = [(0, item.box) for item in detections]
        visible_matches = self.face_scan[2]
        boxes.extend((2 if name in visible_matches else 1, box) for box, name in faces)
        score = max((priority, (x2 - x1) * (y2 - y1)) for priority, (x1, y1, x2, y2) in boxes)
        if score > self.cover_score:
            self.cover_score = score
            confirmed_faces = [(box, name if name in visible_matches else UNKNOWN_FACE) for box, name in faces]
            self.thumbnail = self.monitor.annotate(frame.copy(), detections, confirmed_faces)

    def close(self):
        if self.event_id is None:
            return
        with self.capture_lock:
            encoding = self.encoding
            self.encoding = None
        payload = encoding.finish() if encoding else {'clip_state': 'unavailable'}
        event_id = self.event_id
        self.event_id = None
        self.monitor.finish_motion_clip(event_id, payload, self.thumbnail)
        for related_id in self.related_ids:
            media = {key: payload[key] for key in ('clip_state', 'clip', 'clip_seconds', 'clip_has_face_caption')
                     if key in payload}
            self.monitor.finish_motion_clip(related_id, media, None)
        self.related_ids.clear()
        self.thumbnail = None
