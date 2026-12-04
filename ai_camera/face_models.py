"""Optional OpenCV Zoo face models and a verified local installer."""

from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL_DIR = Path(__file__).resolve().parent.parent / 'models' / 'faces'
SOURCE = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models'
MODELS = (
    ('face_detection_yunet', 'face_detection_yunet_2023mar.onnx',
     '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
    ('face_recognition_sface', 'face_recognition_sface_2021dec.onnx',
     '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'),
)


def valid_model(path, expected):
    if not path.is_file():
        return False
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest() == expected


def install_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for folder, filename, expected in MODELS:
        target = MODEL_DIR / filename
        if valid_model(target, expected):
            continue
        print(f'Загрузка {filename}…', flush=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as output:
                temporary = Path(output.name)
                with urlopen(f'{SOURCE}/{folder}/{filename}', timeout=20) as response:
                    remaining = 45 * 1024 * 1024
                    while chunk := response.read(1024 * 1024):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError(f'Файл модели слишком большой: {filename}')
                        output.write(chunk)
            if not valid_model(temporary, expected):
                raise ValueError(f'Контрольная сумма не совпала: {filename}')
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print('YuNet и SFace готовы. Перезапустите MotionLog.', flush=True)


class SFaceEngine:
    def __init__(self, cv2, directory):
        detector_path, recognizer_path = [directory / filename for _, filename, _ in MODELS]
        self.cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(str(detector_path), '', (320, 320), .8, .3, 500)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), '')

    def crops(self, image, max_width):
        cv2 = self.cv2
        height, width = image.shape[:2]
        scale = min(1, max_width / max(height, width))
        if scale < 1:
            scan = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                              interpolation=cv2.INTER_AREA)
        else:
            scan = image
        scan_h, scan_w = scan.shape[:2]
        self.detector.setInputSize((scan_w, scan_h))
        _, detections = self.detector.detect(scan)
        if detections is None:
            return []

        crops = []
        for detection in detections:
            face = detection.copy()
            face[:14:2] *= width / scan_w
            face[1:14:2] *= height / scan_h
            x, y, w, h = face[:4]
            if min(w, h) < 32:
                continue
            crop = self.recognizer.alignCrop(image, face)
            box = (max(0, round(x)), max(0, round(y)), min(width, round(x + w)), min(height, round(y + h)))
            crops.append((crop, box))
        return crops

    def features(self, crop):
        return self.recognizer.feature(crop).copy()

    def similarity(self, query, reference):
        return self.recognizer.match(query, reference, self.cv2.FaceRecognizerSF_FR_COSINE)
