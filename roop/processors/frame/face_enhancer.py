from typing import Any, List, Callable, Optional
from queue import Queue
import cv2
import threading
import gfpgan

import roop.globals
import roop.processors.frame.core
from roop.core import update_status
from roop.face_analyser import get_one_face
from roop.typing import Frame, Face
from roop.utilities import conditional_download, resolve_relative_path, is_image, is_video

# GFPGANer guarda estado por chamada (face_helper), entao uma instancia so atende uma thread por vez.
# Em vez de serializar tudo num semaforo, mantemos um pool: cada thread pega uma instancia livre.
FACE_ENHANCER_POOL: Optional[Queue] = None
FACE_ENHANCER_POOL_KEY: Optional[Any] = None
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-ENHANCER'
# Teto conservador de instancias na GPU: cada instancia + RetinaFace ResNet50 + ativacoes consome ~2.5 GB.
MAX_GPU_INSTANCES = 2


def get_pool_size() -> int:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers:
        return max(1, min(roop.globals.execution_threads or 1, MAX_GPU_INSTANCES, get_vram_instance_limit()))
    # Em CPU o torch ja paraleliza internamente; varias instancias so disputariam os nucleos.
    return 1


def get_vram_instance_limit() -> int:
    # Reserva ~4 GB para insightface/inswapper/CUDA e ~2.5 GB por instancia do GFPGAN.
    try:
        import torch
        if not torch.cuda.is_available():
            return 1
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        total_gb = total_bytes / 1024 ** 3
        free_gb = free_bytes / 1024 ** 3
        usable_gb = total_gb if FACE_ENHANCER_POOL is not None else min(total_gb, free_gb + 0.5)
        return max(1, int((usable_gb - 4.0) // 2.5))
    except Exception:
        return 1


def get_upscale() -> int:
    return max(1, int(roop.globals.upscale or 1))


def get_enhancer_device() -> str:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers:
        try:
            import torch
            if torch.cuda.is_available():
                return 'cuda'
        except Exception:
            pass
    return 'cpu'


def create_face_enhancer() -> Any:
    model_path = resolve_relative_path('../models/GFPGANv1.4.pth')
    # Padrao upscale=1: quadro na resolucao original. Com upscale>1 (sem bg_upsampler) o GFPGAN amplia o
    # quadro inteiro com Lanczos e cola o rosto restaurado na resolucao ampliada; quadros sem rosto sao
    # ampliados igual em process_frame, senao os quadros sairiam de tamanhos diferentes.
    # todo: set models path https://github.com/TencentARC/GFPGAN/issues/399
    return gfpgan.GFPGANer(model_path=model_path, upscale=get_upscale(), device=get_enhancer_device()) # type: ignore[attr-defined]


def get_face_enhancer_pool() -> Queue:
    global FACE_ENHANCER_POOL, FACE_ENHANCER_POOL_KEY

    key = (get_upscale(), get_enhancer_device())
    with THREAD_LOCK:
        if FACE_ENHANCER_POOL is None or FACE_ENHANCER_POOL_KEY != key:
            pool: Queue = Queue()
            for _ in range(get_pool_size()):
                pool.put(create_face_enhancer())
            FACE_ENHANCER_POOL = pool
            FACE_ENHANCER_POOL_KEY = key
    return FACE_ENHANCER_POOL


def upscale_frame(temp_frame: Frame) -> Frame:
    # Mesmo calculo e interpolacao do facexlib (paste_faces_to_input_image) => mesmo tamanho do quadro com rosto.
    upscale = get_upscale()
    if upscale <= 1:
        return temp_frame
    height, width = temp_frame.shape[:2]
    return cv2.resize(temp_frame, (int(width * upscale), int(height * upscale)), interpolation=cv2.INTER_LANCZOS4)


def pre_check() -> bool:
    download_directory_path = resolve_relative_path('../models')
    conditional_download(download_directory_path, ['https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth'])
    return True


def pre_start() -> bool:
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    return True


def post_process() -> None:
    # Modelos ficam carregados: num servidor/worker, o proximo pedido nao paga a carga de novo.
    pass


def enhance_face(temp_frame: Frame) -> Frame:
    pool = get_face_enhancer_pool()
    face_enhancer = pool.get()
    try:
        _, _, temp_frame = face_enhancer.enhance(
            temp_frame,
            paste_back=True
        )
    finally:
        pool.put(face_enhancer)
    return temp_frame


def process_frame(source_face: Face, temp_frame: Frame) -> Frame:
    target_face = get_one_face(temp_frame)
    if target_face:
        return enhance_face(temp_frame)
    return upscale_frame(temp_frame)


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    for temp_frame_path in temp_frame_paths:
        temp_frame = cv2.imread(temp_frame_path)
        result = process_frame(None, temp_frame)
        cv2.imwrite(temp_frame_path, result)
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    target_frame = cv2.imread(target_path)
    result = process_frame(None, target_frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    roop.processors.frame.core.process_video(None, temp_frame_paths, process_frames)
