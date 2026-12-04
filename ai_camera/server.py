"""Local camera monitor with human-review events and no remote bind by default."""

import argparse
from base64 import b64decode
import json
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize
from urllib.parse import parse_qs, urlparse

from .face_models import MODEL_DIR, install_models
from .faces import FACE_SCAN_WIDTH, UNKNOWN_FACE, FaceRegistry
from .logic import SCENE_LABELS, CentroidTracker, Detection, ZoneEntries
from .motion import MotionAnalyzer
from .motion_clips import label_image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
CONFIG_PATH = ROOT / 'config.json'
MAX_FACE_PHOTO = 5 * 1024 * 1024
JOURNAL_TYPES = frozenset(('motion', 'restricted_zone', 'unattended_item', 'possible_stealing'))


def validate_zone(zone):
    if (not isinstance(zone, list) or len(zone) != 4
            or any(type(coordinate) not in (int, float) for coordinate in zone)
            or not (0 <= zone[0] < zone[2] <= 1 and 0 <= zone[1] < zone[3] <= 1)):
        raise ValueError('restricted_zone должен быть [x1,y1,x2,y2], координаты от 0 до 1.')
    return zone


def read_config():
    config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    validate_zone(config['restricted_zone'])
    config.setdefault('analysis_size', 416)
    config.setdefault('preview_fps', 40)
    config.setdefault('clip_fps', 25)
    if type(config['analysis_size']) is not int or config['analysis_size'] < 192 or config['analysis_size'] % 32:
        raise ValueError('analysis_size должен быть целым числом от 192 и делиться на 32.')
    if type(config['preview_fps']) is not int or not 1 <= config['preview_fps'] <= 60:
        raise ValueError('preview_fps должен быть целым числом от 1 до 60.')
    if type(config['clip_fps']) is not int or not 1 <= config['clip_fps'] <= 30:
        raise ValueError('clip_fps должен быть целым числом от 1 до 30.')
    for key, default in (('unattended_seconds', 20), ('stationary_item_seconds', 60), ('item_missing_seconds', 4)):
        seconds = config.setdefault(key, default)
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
            raise ValueError(f'{key} должно быть положительным числом.')
    for regions in config.get('item_regions', {}).values():
        for region in regions:
            validate_zone(region)
    return config


def public_source(source):
    """Keep passwords out of the locally visible status endpoint."""
    if '://' not in str(source):
        return source
    parsed = urlparse(str(source))
    if parsed.password:
        return str(source).replace(f'{parsed.username}:{parsed.password}@', '***@', 1)
    return source


def phone_source(value):
    """Turn the DroidCam address shown on the phone into a direct video URL."""
    address = value.strip()
    try:
        parsed = urlparse(address if '://' in address else f'http://{address}')
        host = ip_address(parsed.hostname or '')
        port = 4747 if parsed.port is None else parsed.port
        if (parsed.scheme != 'http' or not port or parsed.path not in ('', '/', '/video')
                or parsed.username is not None or parsed.query or parsed.fragment or parsed.params):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Укажите IP и порт из DroidCam, например 192.168.1.42:4747.') from exc
    authority = f'[{host}]' if host.version == 6 else str(host)
    return f'http://{authority}:{port}/video'


def read_frame(capture, rotation, flip_horizontal=False):
    ok, frame = capture.read()
    if ok and (rotation is not None or flip_horizontal):
        import cv2

        if rotation is not None:
            frame = cv2.rotate(frame, rotation)
        if flip_horizontal:
            frame = cv2.flip(frame, 1)
    return ok, frame


def configure_webcam(capture, preview_fps):
    import cv2

    if preview_fps <= 30:
        return
    # Request a standard high-rate mode first; a driver can round 40 FPS down to 30.
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    for fps in dict.fromkeys((60, preview_fps, 30)):
        if capture.set(cv2.CAP_PROP_FPS, fps):
            reported = capture.get(cv2.CAP_PROP_FPS)
            if not reported or reported >= min(preview_fps, fps) - .5:
                return


def profile_search_text(value):
    return ' '.join(normalize('NFKC', value).casefold().split())


class Detector:
    def __init__(self, config):
        import cv2
        self.config = config
        self.cv2 = cv2
        self.yolo = None
        self.warning = ''
        if config['detector'] == 'yolo':
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(config['object_model'])
            except Exception as exc:
                self.warning = f'YOLO не загружен ({exc}); используется базовый HOG.'
        if self.yolo is None:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    def detect(self, frame):
        detections = []
        if self.yolo:
            result = self.yolo.predict(frame, conf=self.config['detect_confidence'],
                                       imgsz=self.config.get('analysis_size', 416), verbose=False)[0]
            for box in result.boxes:
                label = result.names[int(box.cls[0])]
                if label not in SCENE_LABELS:
                    continue
                coords = tuple(int(v) for v in box.xyxy[0].tolist())
                detections.append(Detection(label, coords, float(box.conf[0])))
        else:
            smaller = self.cv2.resize(frame, None, fx=0.5, fy=0.5)
            boxes, weights = self.hog.detectMultiScale(smaller, winStride=(8, 8),
                                                         padding=(8, 8), scale=1.1)
            for (x, y, w, h), confidence in zip(boxes, weights):
                detections.append(Detection('person', (x*2, y*2, (x+w)*2, (y+h)*2),
                                            float(confidence)))
        return detections


class FrameRate:
    def __init__(self):
        self.samples = deque(maxlen=24)

    def tick(self, now=None):
        self.samples.append(time.monotonic() if now is None else now)
        if len(self.samples) < 2:
            return 0
        elapsed = self.samples[-1] - self.samples[0]
        return round((len(self.samples) - 1) / max(elapsed, .001), 1)


class FrameAnalyzer:
    def __init__(self, monitor, detector, faces, scene_key, is_file):
        from .scene_items import SceneItems

        self.monitor = monitor
        self.detector = detector
        self.warning = detector.warning
        self.motion = MotionAnalyzer(monitor, faces)
        self.recorder = self.motion.recorder
        self.zones = ZoneEntries()
        self.items = SceneItems(monitor.config)
        self.tracker = CentroidTracker()
        self.scene_key = scene_key
        self.is_file = is_file

    def analyze(self, frame, now):
        h, w = frame.shape[:2]
        detections = self.detector.detect(frame)
        self.tracker.update(detections, now)
        _, movement, identified = self.motion.analyze(frame, now)
        matched_faces = {}
        for person in (detection for detection in detections if detection.label == 'person'):
            matches = [name for (x1, y1, x2, y2), name in identified if name != UNKNOWN_FACE
                       and person.box[0] <= (x1 + x2) / 2 <= person.box[2]
                       and person.box[1] <= (y1 + y2) / 2 <= person.box[3]]
            if len(matches) == 1 and matches[0] in self.motion.recorder.face_scan[2]:
                matched_faces[person.track_id] = matches[0]
        events = self.zones.evaluate(detections, self.monitor.config['restricted_zone'], w, h, now)
        manual_zones = self.monitor.config.get('item_regions', {}).get(self.scene_key, ())
        events.extend(self.items.evaluate(frame, detections, matched_faces, manual_zones, now))
        if manual_zones or self.monitor.status.get('armed_item_regions'):
            with self.monitor.lock:
                if self.scene_key == self.monitor.active_scene_key:
                    self.monitor.status['armed_item_regions'] = self.items.armed_regions

        if events:
            if self.is_file:
                for event in events:
                    event['source_seconds'] = now
            snapshot = self.monitor.annotate(frame.copy(), detections + movement, identified)
            self.motion.record_scene_events(events, snapshot, now)
        return now, detections + movement, identified

    def close(self):
        self.motion.close()


class Monitor:
    def __init__(self, config, phone=None):
        self.config = config
        self.lock = threading.RLock()
        self.config_lock = threading.Lock()
        self.frames = threading.Condition(self.lock)
        self.face_lock = threading.Lock()
        self.face_registry = None
        self.face_capture = None
        self.camera_sources = {'phone': phone, 'laptop': 0} if phone else {}
        self.requested_camera = 'phone' if phone else None
        self.motion_only = config.get('motion_only', False)
        self.face_matching = not self.motion_only or config.get('motion_face_matching', False)
        source = str(config['source'])
        self.camera_enrollment = self.face_matching and (source.isdigit() or phone is not None)
        self.active_scene_key = self.scene_key(config['source'], config.get('rotation', 0))
        self.jpeg = None
        self.frame_id = 0
        self.events = []
        self.status = {'state': 'starting', 'message': 'Подключение источника…' if self.motion_only else 'Загрузка модели…', 'fps': 0,
                       'preview_fps': 0, 'capture_fps': 0, 'analysis_fps': 0,
                       'source': public_source(config['source']), 'faces_enrolled': 0,
                       'face_samples': 0, 'faces': 0, 'face_matches': [],
                       'face_profiles': [], 'camera_enrollment': self.camera_enrollment,
                       'face_method': None, 'face_warning': '',
                       'motion_only': self.motion_only, 'motion_detected': False,
                       'face_matching': self.face_matching, 'camera': self.requested_camera}
        self.stop = threading.Event()
        DATA.mkdir(exist_ok=True)
        (DATA / 'evidence').mkdir(exist_ok=True)
        path = DATA / 'events.json'
        if path.exists():
            try:
                self.events = json.loads(path.read_text(encoding='utf-8'))[-500:]
            except (ValueError, OSError):
                self.events = []
        for event in self.events:
            if event.get('clip_state') == 'recording':
                event_id = event.get('id', '')
                clip_id = event.get('clip_origin', event_id)
                if re.fullmatch(r'\d{8}T\d{12}', clip_id) and self.evidence_path(f'{clip_id}.webm').is_file():
                    event.update(clip_state='ready', clip=f'{clip_id}.webm')
                else:
                    event['clip_state'] = 'unavailable'

    def evidence_path(self, name):
        return DATA / 'evidence' / name

    def save_events(self):
        path = DATA / 'events.json'
        tmp = DATA / 'events.tmp'
        tmp.write_text(json.dumps(self.events[-500:], ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(path)

    def journal(self, profile=''):
        query = profile_search_text(profile)
        with self.lock:
            events = [event for event in reversed(self.events) if event.get('type') in JOURNAL_TYPES
                      and (event['type'] != 'restricted_zone' or event.get('zone_object'))]
            if not query:
                return events[:100]
            return [event for event in events if event.get('clip') and any(
                query in profile_search_text(name)
                for name in [*(event.get('face_matches') or []), event.get('face')]
                if isinstance(name, str)
            )]

    def review(self, event_id, value):
        if value not in ('pending', 'reviewed', 'dismissed'):
            return False
        with self.lock:
            for event in self.events:
                if event['id'] == event_id:
                    event['review'] = value
                    self.save_events()
                    return True
        return False

    def save_zone(self, zone):
        zone = validate_zone(zone)
        if min(zone[2] - zone[0], zone[3] - zone[1]) < .025:
            raise ValueError('Выделите зону шириной и высотой хотя бы 2,5% кадра.')
        zone = [round(coordinate, 5) for coordinate in zone]
        self.save_panel_setting('restricted_zone', zone)
        return zone

    def scene_key(self, source, rotation):
        mirror = str(source) == '0' and self.config.get('flip_laptop', True)
        return sha256(f'{public_source(source)}|{rotation}|{mirror}'.encode()).hexdigest()

    def save_item_region(self, zone, scene_key):
        with self.lock:
            if self.motion_only or self.status['state'] != 'running' or scene_key != self.active_scene_key:
                raise ValueError('Источник видео изменился или недоступен.')
        if zone is not None:
            zone = validate_zone(zone)
            if min(zone[2] - zone[0], zone[3] - zone[1]) < .015:
                raise ValueError('Выделите предмет шириной и высотой хотя бы 1,5% кадра.')
        return self.save_panel_setting('item_regions', zone, scene_key)

    def save_panel_setting(self, key, value, scene_key=None):
        with self.config_lock:
            # Read the saved configuration so a command line source override stays temporary.
            config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
            if scene_key is not None:
                regions = config.get(key, {})
                if value is None:
                    regions.pop(scene_key, None)
                else:
                    region_list = regions.setdefault(scene_key, [])
                    if value not in region_list:
                        if len(region_list) >= 8:
                            raise ValueError('На одной камере можно отметить до восьми предметов.')
                        region_list.append(value)
                value = regions
            config[key] = value
            temporary = None
            try:
                with NamedTemporaryFile(mode='w', encoding='utf-8', dir=CONFIG_PATH.parent, delete=False) as output:
                    temporary = Path(output.name)
                    json.dump(config, output, ensure_ascii=False, indent=2)
                    output.write('\n')
                temporary.replace(CONFIG_PATH)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            with self.lock:
                self.config[key] = value
        return value.get(scene_key, []) if scene_key is not None else value

    def select_camera(self, camera):
        if not isinstance(camera, str) or camera not in self.camera_sources:
            raise ValueError('Этот источник камеры недоступен.')
        with self.frames:
            self.requested_camera = camera
            self.frames.notify_all()

    def run(self):
        faces = None
        try:
            import cv2
            if not self.motion_only:
                detector = Detector(self.config)
        except Exception as exc:
            with self.lock:
                self.status.update(state='error', message=str(exc))
            return
        if self.face_matching:
            try:
                faces = FaceRegistry(DATA / 'enrolled', self.config['face_match_threshold'], MODEL_DIR)
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                if not self.motion_only:
                    with self.lock:
                        self.status.update(state='error', message=str(exc))
                    return
                with self.lock:
                    self.status.update(face_method='Недоступна', face_warning=f'Ошибка загрузки модели лиц: {exc}',
                                       camera_enrollment=False)
            else:
                with self.face_lock:
                    self.face_registry = faces
                    self.update_face_profiles(faces)
        rotations = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                     270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        failed_webcam_modes = set()
        while not self.stop.is_set():
            with self.frames:
                camera = self.requested_camera
                source = self.camera_sources.get(camera, self.config['source'])
                degrees = 0 if camera == 'laptop' else self.config.get('rotation', 0)
                scene_key = self.active_scene_key = self.scene_key(source, degrees)
                if self.status['camera'] != camera:
                    self.set_input_status('starting', 'Переключение камеры…',
                                          camera=camera, source=public_source(source))
            source = int(source) if str(source).isdigit() else source
            rotation = rotations[degrees]
            flip_horizontal = source == 0 and self.config.get('flip_laptop', True)
            is_remote = isinstance(source, str) and '://' in source
            is_file = isinstance(source, str) and not is_remote and Path(source).is_file()
            analyzer = None
            if is_remote:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                               cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000])
            else:
                cap = cv2.VideoCapture(source)
            try:
                if cap.isOpened() and camera == self.requested_camera:
                    tune_webcam = (isinstance(source, int) and source not in failed_webcam_modes
                                   and self.config.get('preview_fps', 40) > 30)
                    if tune_webcam:
                        configure_webcam(cap, self.config.get('preview_fps', 40))
                    analyzer = (MotionAnalyzer(self, faces) if self.motion_only else
                                FrameAnalyzer(self, detector, faces, scene_key, is_file))
                    if is_file:
                        self.run_file(cap, analyzer, rotation)
                        return
                    initial_frame_id = self.frame_id
                    self.run_live(cap, analyzer, rotation, camera, flip_horizontal)
                    if tune_webcam and camera == self.requested_camera and self.frame_id == initial_frame_id:
                        failed_webcam_modes.add(source)
                elif is_file:
                    with self.frames:
                        self.status.update(state='error', message='Не удалось открыть видеофайл.')
                        self.frames.notify_all()
                    return
            finally:
                cap.release()
                if analyzer is not None:
                    analyzer.close()

            with self.face_lock:
                self.face_capture = None

            with self.frames:
                if camera == self.requested_camera and not self.stop.is_set():
                    messages = {
                        'phone': 'Телефон недоступен. Проверьте, открыт ли DroidCam.',
                        'laptop': 'Камера ноутбука недоступна. Повтор подключения…',
                    }
                    self.set_input_status('waiting', messages.get(camera, 'Источник видео недоступен. Повтор подключения…'))
                    self.frames.wait_for(lambda: self.stop.is_set() or self.requested_camera != camera, timeout=2)

    def set_input_status(self, state, message, **details):
        self.jpeg = None
        self.status.update(state=state, message=message, fps=0, preview_fps=0, capture_fps=0, analysis_fps=0,
                           people=0, faces=0, face_matches=[], motion_detected=False, armed_item_regions=[], **details)
        self.frames.notify_all()

    def scan_faces(self, registry, frame, now):
        with self.face_lock:
            crops = registry._crops(frame, max_width=FACE_SCAN_WIDTH)
            self.face_capture = (now, registry, crops[0][0]) if self.camera_enrollment and len(crops) == 1 else None
            return registry.match_crops(crops)

    def update_face_profiles(self, registry):
        with self.lock:
            self.status.update(faces_enrolled=len(registry.names), face_samples=registry.sample_count,
                               face_profiles=list(registry.names.values()), face_method=registry.method,
                               face_warning=registry.warning)

    def save_face_photo(self, name, photo):
        with self.face_lock:
            registry = self.face_registry
            if registry is None:
                raise ValueError('Модель ещё загружается. Попробуйте снова через несколько секунд.')
            target = registry.add_photo(name, photo)
            self.update_face_profiles(registry)
            return target.name, registry.sample_count

    def save_camera_sample(self, name):
        with self.face_lock:
            with self.lock:
                ready = (self.camera_enrollment and self.status['state'] == 'running'
                         and self.status['camera'] == self.requested_camera)
            if not ready or self.face_capture is None:
                raise ValueError('Оставьте в кадре одно лицо и дождитесь появления рамки.')
            captured_at, registry, crop = self.face_capture
            if time.monotonic() - captured_at > 1:
                raise ValueError('Дождитесь свежего кадра и нажмите кнопку снова.')
            registry.add_camera_sample(name, crop)
            self.face_capture = None
            self.update_face_profiles(registry)
            return registry.sample_count

    def run_live(self, cap, analyzer, rotation=None, camera=None, flip_horizontal=False):
        preview_period = 1 / self.config.get('preview_fps', 40)
        recorder = analyzer.recorder
        recorder.live_capture = True
        next_preview = 0
        retry_at = 0
        overlay = None
        analysis_rate = FrameRate()
        capture_rate = FrameRate()
        preview_rate = FrameRate()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='camera-analysis') as pool:
            pending = None
            while not self.stop.is_set() and self.requested_camera == camera:
                ok, frame = read_frame(cap, rotation, flip_horizontal)
                if not ok or self.requested_camera != camera:
                    return
                now = time.monotonic()
                capture_fps = capture_rate.tick(now)
                recorder.observe(frame, now)

                if pending is not None and pending.done():
                    try:
                        overlay = pending.result()
                        self.update_analysis(overlay, analysis_rate, analyzer.warning)
                    except Exception as exc:
                        retry_at = now + 1
                        overlay = None
                        with self.lock:
                            self.status.update(message=f'Ошибка анализа: {exc}',
                                               fps=0, analysis_fps=0, people=0, faces=0, face_matches=[],
                                               motion_detected=False)
                    pending = None
                # Keep at most one analysis in flight. A slow model cannot queue old frames.
                if pending is None and now >= retry_at:
                    pending = pool.submit(analyzer.analyze, frame, now)

                if now >= next_preview:
                    next_preview = max(next_preview + preview_period, now)
                    if overlay and now - overlay[0] <= .5:
                        display = self.annotate(frame.copy(), overlay[1], overlay[2])
                    else:
                        display = self.annotate(frame.copy(), (), ())
                    self.publish_frame(display, preview_rate, capture_fps)

    def run_file(self, cap, analyzer, rotation=None):
        import cv2

        analysis_rate = FrameRate()
        preview_rate = FrameRate()
        file_fps = cap.get(cv2.CAP_PROP_FPS)
        if not isfinite(file_fps) or file_fps <= 0:
            file_fps = 25
        frame_index = 0
        while not self.stop.is_set():
            ok, frame = read_frame(cap, rotation)
            if not ok:
                with self.frames:
                    self.status.update(state='finished', message='Видео обработано. События сохранены.',
                                       motion_detected=False)
                    self.frames.notify_all()
                return
            try:
                timestamp = frame_index / file_fps
                frame_index += 1
                result = analyzer.analyze(frame, timestamp)
                self.update_analysis(result, analysis_rate, analyzer.warning)
                self.publish_frame(self.annotate(frame, result[1], result[2]), preview_rate)
            except Exception as exc:
                with self.frames:
                    self.status.update(state='error', message=f'Ошибка обработки: {exc}')
                    self.frames.notify_all()
                self.stop.wait(1)

    def update_analysis(self, result, rate, warning):
        _, detections, identified = result
        fps = rate.tick()
        matches = [name for _, name in identified if name != UNKNOWN_FACE]
        with self.lock:
            self.status.update(message=warning, fps=fps, analysis_fps=fps,
                               people=sum(d.label == 'person' for d in detections),
                               faces=len(identified), face_matches=matches,
                               motion_detected=any(d.label == 'motion' for d in detections))

    def annotate(self, frame, detections, identified):
        import cv2
        language = self.config.get('language', 'kk')
        kazakh = language == 'kk'
        if not self.motion_only:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = self.config['restricted_zone']
            cv2.rectangle(frame, (int(x1*w), int(y1*h)), (int(x2*w), int(y2*h)), (0, 190, 255), 2)
            for region in self.config.get('item_regions', {}).get(self.active_scene_key, ()):
                x1, y1, x2, y2 = region
                cv2.rectangle(frame, (int(x1*w), int(y1*h)), (int(x2*w), int(y2*h)), (230, 115, 255), 2)
        for detection in detections:
            if detection.label == 'motion':
                color, label = (0, 170, 255), 'Қимыл' if kazakh else 'Движение'
            else:
                color = (70, 220, 140) if detection.label == 'person' else (230, 170, 90)
                object_name = {
                    'person': 'Адам' if kazakh else 'Человек',
                    'backpack': 'Арқа сөмке' if kazakh else 'Рюкзак',
                    'handbag': 'Қол сөмке' if kazakh else 'Сумка',
                    'suitcase': 'Шабадан' if kazakh else 'Чемодан',
                }.get(detection.label, detection.label)
                label = f'{object_name} #{detection.track_id} {detection.confidence:.2f}'
            cv2.rectangle(frame, detection.box[:2], detection.box[2:], color, 2)
            self.draw_label(frame, detection.box, label, detection.label)
        for box, name in identified:
            if name == UNKNOWN_FACE:
                color, label = (180, 130, 255), 'Бейтаныс бет' if kazakh else 'Неизвестное лицо'
            else:
                color, label = (215, 225, 55), f'{name}?'
            cv2.rectangle(frame, box[:2], box[2:], color, 2)
            self.draw_label(frame, box, label, name if name.isascii() else 'Face')
        return frame

    @staticmethod
    def draw_label(frame, box, text, fallback):
        height, width = frame.shape[:2]
        if min(height, width) < 2:
            return
        label = label_image(text, width, fallback, font_size=16)
        h, w = label.shape[:2]
        if h > height:
            return
        x = max(0, min(box[0], width - w))
        y = max(0, min(box[1] - h - 2, height - h))
        frame[y:y + h, x:x + w] = label

    def publish_frame(self, frame, rate, capture_fps=0):
        import cv2
        h, w = frame.shape[:2]
        if max(h, w) > 960:
            scale = 960 / max(h, w)
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                               interpolation=cv2.INTER_AREA)
        success, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if success:
            with self.frames:
                if self.status['state'] in ('starting', 'waiting'):
                    self.status['message'] = ''
                self.jpeg = encoded.tobytes()
                self.frame_id += 1
                self.status.update(state='running', preview_fps=rate.tick(), capture_fps=capture_fps)
                self.frames.notify_all()

    def add_event(self, event, frame):
        import cv2
        stamp = datetime.now(timezone.utc)
        event_id = stamp.strftime('%Y%m%dT%H%M%S%f')
        event.update(id=event_id, timestamp=stamp.isoformat(), review='pending')
        if 'item_age_seconds' in event:
            age = event.pop('item_age_seconds')
            if 'source_seconds' in event:
                event['item_first_seen_offset'] = max(0, event['source_seconds'] - age)
            else:
                event['item_first_seen'] = (stamp - timedelta(seconds=age)).isoformat()
        if 'item_change_delay' in event:
            delay = event.pop('item_change_delay')
            if 'source_seconds' in event:
                event['item_change_offset'] = max(0, event['source_seconds'] - delay)
            else:
                event['item_changed_at'] = (stamp - timedelta(seconds=delay)).isoformat()
        if self.config['save_snapshots']:
            filename = event_id + '.jpg'
            if cv2.imwrite(str(self.evidence_path(filename)), frame):
                event['snapshot'] = filename
        with self.lock:
            source = str(self.status['source'])
            event['camera'] = self.status['camera'] or (
                'laptop' if source == '0' else 'webcam' if source.isdigit()
                else 'network' if '://' in source else 'file'
            )
            self.events.append(event)
            self.events = self.events[-500:]
            self.save_events()
        return event_id

    def finish_motion_clip(self, event_id, payload, thumbnail):
        if thumbnail is not None:
            import cv2

            preview = self.evidence_path(f'{event_id}.jpg')
            staging = self.evidence_path(f'{event_id}.partial.jpg')
            try:
                if cv2.imwrite(str(staging), thumbnail):
                    staging.replace(preview)
                    payload['snapshot'] = preview.name
            except (OSError, cv2.error):
                pass
        with self.lock:
            for event in self.events:
                if event['id'] == event_id:
                    event.update(payload)
                    self.save_events()
                    break


def make_handler(monitor):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, content, mime, status=200):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def _json(self, payload, status=200):
            self._send(json.dumps(payload, ensure_ascii=False).encode(), 'application/json', status)

        def _serve_clip(self, name):
            if not re.fullmatch(r'\d{8}T\d{12}\.webm', name):
                return self.send_error(404)
            try:
                clip = monitor.evidence_path(name).open('rb')
            except OSError:
                return self.send_error(404)
            with clip:
                size = clip.seek(0, 2)
                start, end = 0, size - 1
                requested = self.headers.get('Range')
                status = 200
                if requested is not None:
                    match = re.fullmatch(r'bytes=(\d{0,18})-(\d{0,18})', requested)
                    if match and match[1]:
                        start = int(match[1])
                        if match[2]:
                            end = min(end, int(match[2]))
                    elif match and match[2]:
                        start = max(0, size - int(match[2]))
                    else:
                        start = size
                    if start > end or start >= size:
                        self.send_response(416)
                        self.send_header('Content-Range', f'bytes */{size}')
                        self.send_header('Content-Length', '0')
                        self.end_headers()
                        return
                    status = 206
                self.send_response(status)
                self.send_header('Content-Type', 'video/webm')
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Cache-Control', 'no-store')
                if status == 206:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                remaining = end - start + 1
                self.send_header('Content-Length', str(remaining))
                self.end_headers()
                clip.seek(start)
                self.connection.settimeout(5)
                try:
                    while remaining:
                        part = clip.read(min(remaining, 65536))
                        if not part:
                            break
                        self.wfile.write(part)
                        remaining -= len(part)
                except OSError:
                    pass

        def _stream(self):
            self.connection.settimeout(5)
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                last_id = -1
                while not monitor.stop.is_set():
                    with monitor.frames:
                        monitor.frames.wait_for(
                            lambda: (monitor.jpeg is not None and monitor.frame_id != last_id)
                            or monitor.status['state'] == 'finished' or monitor.stop.is_set(),
                            timeout=1,
                        )
                        if monitor.stop.is_set():
                            return
                        if monitor.jpeg is None or monitor.frame_id == last_id:
                            if monitor.status['state'] == 'finished':
                                return
                            continue
                        image, last_id = monitor.jpeg, monitor.frame_id
                    header = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(image)}\r\n\r\n'
                    self.wfile.write(header.encode('ascii') + image + b'\r\n')
            except OSError:
                # The client closed the tab or stopped consuming frames.
                return

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == '/':
                self._send((ROOT / 'web' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
            elif path == '/api/status':
                with monitor.lock:
                    value = dict(monitor.status)
                    value['restricted_zone'] = monitor.config['restricted_zone']
                    value['scene_key'] = monitor.active_scene_key
                    value['item_regions'] = monitor.config.get('item_regions', {}).get(monitor.active_scene_key, [])
                    value['requested_camera'] = monitor.requested_camera
                    value['language'] = monitor.config.get('language', 'kk')
                self._json(value)
            elif path == '/api/events':
                profile = parse_qs(parsed.query).get('profile', [''])[0]
                if len(profile) > 50:
                    return self._json({'error': 'Имя должно содержать не более 50 символов.'}, 400)
                self._json(monitor.journal(profile))
            elif path == '/stream.mjpg':
                self._stream()
            elif path.startswith('/clips/'):
                self._serve_clip(path.removeprefix('/clips/'))
            elif path == '/frame.jpg':
                with monitor.lock:
                    image = monitor.jpeg
                if image:
                    self._send(image, 'image/jpeg')
                else:
                    self._send(b'No camera frame yet', 'text/plain', 503)
            elif path.startswith('/evidence/'):
                name = path.removeprefix('/evidence/')
                file = DATA / 'evidence' / name
                if name.endswith('.jpg') and name == Path(name).name and file.is_file():
                    self._send(file.read_bytes(), 'image/jpeg')
                else:
                    self._send(b'Not found', 'text/plain', 404)
            else:
                self._send(b'Not found', 'text/plain', 404)

        def do_POST(self):
            path = urlparse(self.path).path
            if path in ('/api/face-sample', '/api/face-photo'):
                return self._save_face_sample(from_photo=path == '/api/face-photo')
            if path == '/api/zone':
                return self._save_zone()
            if path == '/api/item-region':
                return self._save_zone(for_item=True)
            if path == '/api/camera':
                return self._select_camera()
            if path == '/api/language':
                return self._save_language()
            if path != '/api/review':
                return self._send(b'Not found', 'text/plain', 404)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if size > 4096:
                    raise ValueError('too large')
                body = json.loads(self.rfile.read(size))
                ok = monitor.review(body['id'], body['review'])
            except (ValueError, KeyError, TypeError):
                ok = False
            self._send(json.dumps({'ok': ok}).encode(), 'application/json', 200 if ok else 400)

        def _is_local_json(self):
            port = self.server.server_port
            host = self.headers.get('Host')
            return (host in (f'127.0.0.1:{port}', f'localhost:{port}')
                    and self.headers.get('Origin') == f'http://{host}'
                    and self.headers.get_content_type() == 'application/json')

        def _save_language(self):
            if not self._is_local_json():
                return self._json({'ok': False}, 403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 64:
                    raise ValueError
                language = json.loads(self.rfile.read(size))['language']
                if language not in ('kk', 'ru'):
                    raise ValueError
                monitor.save_panel_setting('language', language)
            except (ValueError, KeyError, TypeError):
                return self._json({'ok': False}, 400)
            except OSError:
                return self._json({'ok': False}, 500)
            self._json({'ok': True, 'language': language})

        def _save_zone(self, for_item=False):
            if not self._is_local_json():
                return self._json({'error': 'Откройте панель MotionLog по локальному адресу.'}, 403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1024:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                zone = body['zone']
                scene_key = body['scene_key'] if for_item else None
            except (ValueError, KeyError, TypeError):
                return self._json({'error': 'Не удалось прочитать координаты зоны.'}, 400)
            try:
                saved = monitor.save_item_region(zone, scene_key) if for_item else monitor.save_zone(zone)
            except ValueError as exc:
                return self._json({'error': str(exc)}, 400)
            except OSError:
                return self._json({'error': 'Не удалось сохранить настройки на диск.'}, 500)
            self._json({'zone': saved})

        def _select_camera(self):
            if not self._is_local_json():
                return self._json({'error': 'Откройте панель MotionLog по локальному адресу.'}, 403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 128:
                    raise ValueError
                camera = json.loads(self.rfile.read(size))['camera']
            except (ValueError, KeyError, TypeError):
                return self._json({'error': 'Укажите камеру для переключения.'}, 400)
            try:
                monitor.select_camera(camera)
            except ValueError as exc:
                return self._json({'error': str(exc)}, 400)
            self._json({'camera': camera}, 202)

        def _save_face_sample(self, from_photo):
            if not self._is_local_json():
                return self._json({'ok': False}, 403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                limit = 4 * ((MAX_FACE_PHOTO + 2) // 3) + 1024 if from_photo else 1024
                if not 0 < size <= limit:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                name = body['name']
                if not isinstance(name, str) or len(name) > 50:
                    raise ValueError
                if from_photo:
                    photo = b64decode(body['image'], validate=True)
                    if not 0 < len(photo) <= MAX_FACE_PHOTO:
                        raise ValueError
            except (ValueError, KeyError, TypeError):
                return self._send(b'{"ok":false}', 'application/json', 400)

            try:
                if from_photo:
                    profile, count = monitor.save_face_photo(name, photo)
                    payload = {'ok': True, 'profile': profile, 'samples': count}
                else:
                    payload = {'ok': True, 'samples': monitor.save_camera_sample(name)}
                status = 200
            except ValueError as exc:
                payload, status = {'ok': False, 'error': str(exc)}, 409
            except OSError:
                payload, status = {'ok': False, 'error': 'Не удалось записать образец на диск.'}, 500
            self._json(payload, status)
    return Handler


def main():
    parser = argparse.ArgumentParser(description='MotionLog: локальный монитор видеособытий')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--source', help='Номер камеры (0), видеофайл или адрес видеопотока')
    sources.add_argument('--phone', type=phone_source, metavar='IP[:PORT]',
                         help='Использовать DroidCam с записью движения и сопоставлением лиц с профилями')
    parser.add_argument('--rotate', type=int, choices=(0, 90, 180, 270),
                        help='Повернуть изображение на указанное число градусов по часовой стрелке')
    parser.add_argument('--motion-only', action='store_true', help='Отмечать движение без распознавания лиц и объектов')
    parser.add_argument('--port', type=int, default=8766, help='Порт для панели (по умолчанию 8766)')
    parser.add_argument('--enroll', nargs=2, metavar=('NAME', 'PHOTO'), help='Добавить фото лица')
    parser.add_argument('--install-face-models', action='store_true', help='Установить YuNet и SFace из OpenCV Zoo')
    args = parser.parse_args()
    if args.install_face_models:
        try:
            install_models()
        except (OSError, ValueError) as exc:
            parser.exit(1, f'Не удалось установить модели лиц: {exc}\n')
        return
    config = read_config()
    if args.enroll:
        root = DATA / 'enrolled'
        try:
            target = FaceRegistry(root, config['face_match_threshold'], MODEL_DIR).enroll(*args.enroll)
        except (OSError, ValueError) as exc:
            parser.exit(2, f'Ошибка добавления фото: {exc}\n')
        print(f'Фото добавлено: {target}. Для лучшего распознавания добавьте несколько фото.')
        return
    if args.source is not None or args.phone is not None:
        config['source'] = args.phone or args.source
    if args.rotate is not None:
        config['rotation'] = args.rotate
    config['motion_only'] = args.motion_only or config.get('motion_only', False)
    config['motion_face_matching'] = not args.motion_only and (args.phone is not None
                                                             or config.get('motion_face_matching', False))
    monitor = Monitor(config, phone=args.phone)
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(monitor))
    except OSError as exc:
        if exc.errno in (98, 10048):
            parser.exit(1, f'Порт {args.port} занят. Укажите другой порт через --port.\n')
        raise
    worker = threading.Thread(target=monitor.run, daemon=True)
    worker.start()
    print(f'Откройте http://127.0.0.1:{server.server_port} (Ctrl+C для остановки)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop.set()
        with monitor.frames:
            monitor.frames.notify_all()
        server.server_close()
        worker.join(timeout=7)


if __name__ == '__main__':
    main()
