import os
import importlib
import psutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from types import ModuleType
from typing import Any, List, Callable
from tqdm import tqdm

import roop

FRAME_PROCESSORS_MODULES: List[ModuleType] = []
FRAME_PROCESSORS_INTERFACE = [
    'pre_check',
    'pre_start',
    'process_frame',
    'process_frames',
    'process_image',
    'process_video',
    'post_process'
]


def load_frame_processor_module(frame_processor: str) -> Any:
    try:
        frame_processor_module = importlib.import_module(f'roop.processors.frame.{frame_processor}')
        for method_name in FRAME_PROCESSORS_INTERFACE:
            if not hasattr(frame_processor_module, method_name):
                raise NotImplementedError
    except (ImportError, NotImplementedError):
        quit(f'Frame processor {frame_processor} crashed.')
    return frame_processor_module


def get_frame_processors_modules(frame_processors: List[str]) -> List[ModuleType]:
    global FRAME_PROCESSORS_MODULES

    if not FRAME_PROCESSORS_MODULES:
        for frame_processor in frame_processors:
            frame_processor_module = load_frame_processor_module(frame_processor)
            FRAME_PROCESSORS_MODULES.append(frame_processor_module)
    return FRAME_PROCESSORS_MODULES


def get_queue_per_future(total_frames: int, execution_threads: int) -> int:
    # Divisao com teto e minimo 1: com menos quadros que threads, a divisao inteira dava 0,
    # pick_queue devolvia lista vazia e o laco abaixo nunca esvaziava a fila.
    execution_threads = max(1, execution_threads or 1)
    return max(1, -(-total_frames // execution_threads))


def multi_process_frame(source_path: str, temp_frame_paths: List[str], process_frames: Callable[[str, List[str], Any], None], update: Callable[[], None]) -> None:
    execution_threads = max(1, roop.globals.execution_threads or 1)
    if execution_threads == 1:
        # Com 1 thread, evita abrir ThreadPoolExecutor para reutilizar o mesmo PerThreadContext/cuBLAS do onnxruntime.
        process_frames(source_path, temp_frame_paths, update)
        return
    with ThreadPoolExecutor(max_workers=execution_threads) as executor:
        futures = []
        queue = create_queue(temp_frame_paths)
        queue_per_future = get_queue_per_future(len(temp_frame_paths), execution_threads)
        while not queue.empty():
            future = executor.submit(process_frames, source_path, pick_queue(queue, queue_per_future), update)
            futures.append(future)
        for future in as_completed(futures):
            future.result()


def create_queue(temp_frame_paths: List[str]) -> Queue[str]:
    queue: Queue[str] = Queue()
    for frame_path in temp_frame_paths:
        queue.put(frame_path)
    return queue


def pick_queue(queue: Queue[str], queue_per_future: int) -> List[str]:
    queues = []
    for _ in range(queue_per_future):
        if not queue.empty():
            queues.append(queue.get())
    return queues


def process_video(source_path: str, frame_paths: list[str], process_frames: Callable[[str, List[str], Any], None]) -> None:
    progress_bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
    total = len(frame_paths)
    with tqdm(total=total, desc='Processing', unit='frame', dynamic_ncols=True, bar_format=progress_bar_format) as progress:
        multi_process_frame(source_path, frame_paths, process_frames, lambda: update_progress(progress))


def process_video_chain(source_path: str, frame_paths: List[str], frame_processors: List[ModuleType]) -> None:
    """
    Passada unica: cada quadro e lido uma vez, passa por todos os processadores em memoria
    (na ordem da lista) e e gravado uma vez. Mesmo resultado de rodar process_video por
    processador (o PNG intermediario e sem perda), com metade da leitura/gravacao em disco.
    """
    import cv2
    from roop.face_analyser import get_one_face

    source_face = get_one_face(cv2.imread(source_path)) if source_path else None

    def process_frames(_source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
        for temp_frame_path in temp_frame_paths:
            temp_frame = cv2.imread(temp_frame_path)
            for frame_processor in frame_processors:
                temp_frame = frame_processor.process_frame(source_face, temp_frame)
            cv2.imwrite(temp_frame_path, temp_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if update:
                update()

    process_video(source_path, frame_paths, process_frames)


def update_progress(progress: Any = None) -> None:
    process = psutil.Process(os.getpid())
    memory_usage = process.memory_info().rss / 1024 / 1024 / 1024
    progress.set_postfix({
        'memory_usage': '{:.2f}'.format(memory_usage).zfill(5) + 'GB',
        'execution_providers': roop.globals.execution_providers,
        'execution_threads': roop.globals.execution_threads
    })
    progress.refresh()
    progress.update(1)
