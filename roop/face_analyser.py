import threading
from typing import Any
import insightface

import roop.globals
from roop.typing import Frame
from roop.utilities import get_onnx_provider_options

FACE_ANALYSER = None
FACE_ANALYSER_KEY = None
THREAD_LOCK = threading.Lock()


def get_face_analyser() -> Any:
    global FACE_ANALYSER, FACE_ANALYSER_KEY

    allowed_modules = ['detection', 'recognition']
    if roop.globals.similar_gender:
        allowed_modules.append('genderage')
    providers = list(roop.globals.execution_providers)
    key = (tuple(providers), tuple(allowed_modules))

    with THREAD_LOCK:
        if FACE_ANALYSER is None or FACE_ANALYSER_KEY != key:
            # Os landmarks 2d_106/3d_68 do buffalo_l nao sao usados (a troca usa kps da deteccao,
            # embedding do recognition e gender apenas quando similar_gender estiver ativo).
            FACE_ANALYSER = insightface.app.FaceAnalysis(
                name='buffalo_l',
                providers=providers,
                provider_options=get_onnx_provider_options(providers),
                allowed_modules=allowed_modules,
            )
            FACE_ANALYSER.prepare(ctx_id=0, det_size=(640, 640))
            FACE_ANALYSER_KEY = key
    return FACE_ANALYSER


def get_one_face(frame: Frame) -> Any:
    face = get_face_analyser().get(frame)
    try:
        return min(face, key=lambda x: x.bbox[0])
    except ValueError:
        return None


def get_many_faces(frame: Frame) -> Any:
    try:
        return get_face_analyser().get(frame)
    except IndexError:
        return None
