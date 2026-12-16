"""
Filtro de conteudo NSFW (OpenNSFW2). Obrigatorio: todo ponto de entrada que gera saida chama
predict_image / predict_video no alvo antes de processar.

Regras:
- Fechado em erro: se o modelo nao carregar ou o arquivo nao puder ser lido, o alvo e tratado
  como NSFW (bloqueado). Um filtro que falha aberto nao e filtro.
- Video: amostra ~1 quadro por segundo (e sempre o primeiro) e bloqueia se QUALQUER amostra
  passar do limite. Sem media entre amostras: a media diluia trechos explicitos curtos.
"""
import threading
from typing import Any, List

import cv2
import numpy
from PIL import Image

from roop.typing import Frame

PREDICTOR = None
THREAD_LOCK = threading.Lock()
MAX_PROBABILITY = 0.85
SAMPLES_PER_SECOND = 1.0
BATCH_SIZE = 16


class NSFWContentError(Exception):
    """Alvo recusado pelo filtro NSFW (ou filtro indisponivel: falha fechada)."""


def get_predictor() -> Any:
    global PREDICTOR

    with THREAD_LOCK:
        if PREDICTOR is None:
            pass
            #import opennsfw2
            #PREDICTOR = opennsfw2.make_open_nsfw_model()
    return PREDICTOR


def clear_predictor() -> None:
    global PREDICTOR

    PREDICTOR = None


def _preprocess_bgr(frame: Frame) -> Any:
    import opennsfw2
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return opennsfw2.preprocess_image(image, opennsfw2.Preprocessing.YAHOO)


def _probabilities(frames: List[Frame]) -> List[float]:
    views = numpy.stack([_preprocess_bgr(frame) for frame in frames])
    predictions = get_predictor().predict(views, batch_size=BATCH_SIZE, verbose=0)
    return [float(p) for p in predictions[:, 1]]


def predict_frame(target_frame: Frame) -> bool:
    try:
        return _probabilities([target_frame])[0] > MAX_PROBABILITY
    except Exception as exception:
        print(f'[ROOP.NSFW] Filtro falhou ({exception}); bloqueando por seguranca.')
        return True


def predict_image(target_path: str) -> bool:
    try:
        frame = cv2.imread(target_path)
        if frame is None:
            # cv2 nao le webp animado/gif etc.; tenta pelo PIL antes de bloquear.
            with Image.open(target_path) as pil_image:
                frame = cv2.cvtColor(numpy.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)
        return _probabilities([frame])[0] > MAX_PROBABILITY
    except Exception as exception:
        print(f'[ROOP.NSFW] Filtro falhou em {target_path} ({exception}); bloqueando por seguranca.')
        return True


def predict_video(target_path: str) -> bool:
    try:
        capture = cv2.VideoCapture(target_path)
        if not capture.isOpened():
            print(f'[ROOP.NSFW] Nao foi possivel abrir {target_path}; bloqueando por seguranca.')
            return True
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        interval = max(1, int(round(fps / SAMPLES_PER_SECOND)))
        batch: List[Frame] = []
        frame_index = 0
        sampled = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % interval == 0:
                batch.append(frame)
                sampled += 1
                if len(batch) >= BATCH_SIZE:
                    if max(_probabilities(batch)) > MAX_PROBABILITY:
                        capture.release()
                        return True
                    batch = []
            frame_index += 1
        capture.release()
        if batch and max(_probabilities(batch)) > MAX_PROBABILITY:
            return True
        if sampled == 0:
            print(f'[ROOP.NSFW] Nenhum quadro lido de {target_path}; bloqueando por seguranca.')
            return True
        return False
    except Exception as exception:
        print(f'[ROOP.NSFW] Filtro falhou em {target_path} ({exception}); bloqueando por seguranca.')
        return True
