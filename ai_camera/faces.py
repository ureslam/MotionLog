"""Opt-in local face matching from a folder of explicitly enrolled photos."""

from io import BytesIO
from pathlib import Path
import re

from .face_models import MODELS, SFaceEngine, valid_model


UNKNOWN_FACE = 'Неизвестное лицо'
FACE_SCAN_WIDTH = 480


class FaceRegistry:
    def __init__(self, root, threshold, model_dir=None):
        import cv2
        self.cv2 = cv2
        self.root = Path(root)
        self.threshold = threshold
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
        self.names = {}
        self.sample_count = 0
        self.recognizer = None
        self.neural = None
        self.features = []
        self.warning = ''
        if model_dir and all((model_dir / name).is_file() for _, name, _ in MODELS):
            try:
                if not all(valid_model(model_dir / name, digest) for _, name, digest in MODELS):
                    raise ValueError('Контрольная сумма весов модели не совпала.')
                self.neural = SFaceEngine(cv2, model_dir)
            except (OSError, ValueError, cv2.error):
                self.warning = 'Файлы YuNet и SFace не загрузились. Используется LBPH.'
        if not self.neural and not hasattr(cv2, 'face'):
            raise RuntimeError('Нужен opencv-contrib-python (модуль cv2.face).')
        faces, labels = [], []
        for person in sorted(self.root.iterdir()) if self.root.exists() else []:
            if not person.is_dir():
                continue
            idx = len(self.names)
            paths = [p for p in person.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
            if self.neural and paths:
                self.names[idx] = person.name
            for path in paths:
                try:
                    image = self._read_image(path)
                except (OSError, ValueError):
                    continue
                if self.neural:
                    crop = self._neural_reference(path, image)
                    if crop is not None:
                        self.features.append((idx, self.neural.features(crop)))
                        self.sample_count += 1
                    continue
                if path.name.endswith('.sface.png'):
                    continue
                # Enrolled PNGs are already standardized face crops.
                if path.suffix.lower() == '.png' and image.shape[:2] == (120, 120):
                    crop = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                else:
                    samples = self._crops(image, max_width=FACE_SCAN_WIDTH)
                    if len(samples) != 1:
                        continue
                    crop = samples[0][0]
                self.names[idx] = person.name
                self.sample_count += 1
                faces.extend((crop, cv2.flip(crop, 1)))
                labels.extend((idx, idx))
        if faces:
            import numpy as np
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.train(faces, np.array(labels, dtype='int32'))

    @property
    def method(self):
        return 'SFace + YuNet' if self.neural else 'LBPH'

    def _neural_reference(self, path, image):
        if path.name.endswith('.sface.png'):
            return image if image.shape[:2] == (112, 112) else None
        if path.suffix.lower() == '.png' and image.shape[:2] == (120, 120):
            # Older profiles contain tightly cropped faces without landmark coordinates.
            image = self.cv2.copyMakeBorder(image, 24, 24, 24, 24, self.cv2.BORDER_REPLICATE)
        crops = self._crops(image, max_width=FACE_SCAN_WIDTH)
        return crops[0][0] if len(crops) == 1 else None

    def _read_image(self, path):
        return self._decode_image(path.read_bytes(), str(path))

    def _decode_image(self, content, source):
        import numpy as np
        if not content:
            raise ValueError(f'Файл пуст: {source}')
        # Python handles Windows paths with Cyrillic characters before OpenCV decodes the bytes.
        cv2 = self.cv2
        try:
            image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise ValueError(f'Не удалось открыть фото. Попробуйте обычный JPEG или PNG: {source}') from exc
        if image is None:
            raise ValueError(f'Не удалось открыть фото. Попробуйте обычный JPEG или PNG: {source}')
        return image

    def _face_boxes(self, gray):
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
        if len(boxes):
            return boxes

        cv2 = self.cv2
        candidates = []
        for mirrored in (False, True):
            scan = cv2.flip(gray, 1) if mirrored else gray
            boxes, _, weights = self.profile_cascade.detectMultiScale3(
                scan, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45), outputRejectLevels=True,
            )
            for (x, y, w, h), weight in zip(boxes, weights):
                if mirrored:
                    x = gray.shape[1] - x - w
                candidates.append((float(weight), (x, y, w, h)))

        # The two directions can find the same face. Keep the stronger box in that case.
        profiles = []
        for _, (x, y, w, h) in sorted(candidates, reverse=True):
            center_x, center_y = x + w / 2, y + h / 2
            if any(px <= center_x <= px + pw and py <= center_y <= py + ph
                   for px, py, pw, ph in profiles):
                continue
            profiles.append((x, y, w, h))
        return profiles

    def _crops(self, image, max_width=None):
        if self.neural:
            return self.neural.crops(image, max_width or FACE_SCAN_WIDTH)
        cv2 = self.cv2
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        if max_width is not None and width > max_width:
            resized_height = max(1, round(height * max_width / width))
            scan = cv2.resize(gray, (max_width, resized_height), interpolation=cv2.INTER_AREA)
        else:
            scan = gray
        scale_x = width / scan.shape[1]
        scale_y = height / scan.shape[0]
        crops = []
        for x, y, w, h in self._face_boxes(scan):
            x1, y1 = round(x * scale_x), round(y * scale_y)
            x2, y2 = round((x + w) * scale_x), round((y + h) * scale_y)
            patch = gray[y1:y2, x1:x2]
            interpolation = cv2.INTER_AREA if patch.shape[1] > 120 else cv2.INTER_LINEAR
            crop = cv2.resize(patch, (120, 120), interpolation=interpolation)
            crops.append((cv2.equalizeHist(crop), (x1, y1, x2, y2)))
        return crops

    def identify(self, image, max_width=FACE_SCAN_WIDTH):
        return self.match_crops(self._crops(image, max_width=max_width))

    def match_crops(self, crops):
        matches = []
        for crop, box in crops:
            name = UNKNOWN_FACE
            if self.neural and self.features:
                query = self.neural.features(crop)
                scores = {}
                for label, reference in self.features:
                    score = self.neural.similarity(query, reference)
                    scores[label] = max(scores.get(label, -1.0), score)
                best = sorted(scores, key=scores.get, reverse=True)
                if scores[best[0]] >= .45 and (len(best) == 1 or scores[best[0]] - scores[best[1]] >= .05):
                    name = self.names[best[0]]
            elif self.recognizer:
                label, distance = self.recognizer.predict(crop)
                if distance <= self.threshold:
                    name = self.names[label]
            matches.append((box, name))
        return matches

    def enroll(self, name, image_path):
        path = Path(image_path).expanduser().resolve()
        try:
            image = self._read_image(path)
        except FileNotFoundError as exc:
            raise ValueError(f'Фото не найдено: {path}. Укажите полный путь к фотографии.') from exc
        return self._add_picture(name, image, str(path))

    def add_photo(self, name, content):
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(BytesIO(content), formats=('JPEG', 'PNG')) as image:
                if image.width * image.height > 20_000_000:
                    raise ValueError('Загрузите фото размером до 20 мегапикселей.')
        except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise ValueError('Загрузите обычное фото JPEG или PNG.') from exc
        return self._add_picture(name, self._decode_image(content, 'загруженный файл'), 'загруженный файл')

    def _add_picture(self, name, image, source):
        name = name.strip()
        if not re.fullmatch(r'[\w -]{2,50}', name, flags=re.UNICODE):
            raise ValueError('Имя: от 2 до 50 букв, цифр, пробелов, _ или -.')
        existing = next((profile for profile in self.names.values() if profile.casefold() == name.casefold()), name)
        faces = self._crops(image, max_width=FACE_SCAN_WIDTH)
        if len(faces) != 1:
            raise ValueError(f'Найдено лиц: {len(faces)}. Нужно одно чётко видимое лицо: {source}')
        return self._add_crop(existing, faces[0][0]).parent

    def add_camera_sample(self, name, crop):
        if name not in self.names.values():
            raise ValueError('Выберите существующий профиль.')
        self._add_crop(name, crop)

    def _add_crop(self, name, crop):
        import numpy as np

        label = next((key for key, profile in self.names.items() if profile == name), len(self.names))
        path = self._save_crop(name, crop)
        try:
            if self.neural:
                self.features.append((label, self.neural.features(crop)))
            else:
                templates = [crop, self.cv2.flip(crop, 1)]
                labels = np.array([label, label], dtype='int32')
                if self.recognizer is None:
                    recognizer = self.cv2.face.LBPHFaceRecognizer_create()
                    recognizer.train(templates, labels)
                    self.recognizer = recognizer
                else:
                    self.recognizer.update(templates, labels)
        except self.cv2.error:
            path.unlink()
            raise ValueError('Не удалось обновить профиль. Попробуйте добавить другой образец.') from None
        self.names[label] = name
        self.sample_count += 1
        return path

    def _save_crop(self, name, crop):
        success, encoded = self.cv2.imencode('.png', crop)
        if not success:
            raise ValueError('Не удалось сохранить образец лица.')
        target = self.root / name
        target.mkdir(parents=True, exist_ok=True)
        suffix = '.sface.png' if self.neural else '.png'
        existing = [photo.name.removesuffix(suffix) for photo in target.glob(f'*{suffix}')]
        index = 1 + max((int(stem) for stem in existing if stem.isdecimal()), default=0)
        path = target / f'{index:03}{suffix}'
        with path.open('xb') as output:
            output.write(encoded.tobytes())
        return path
