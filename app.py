# -* coding:UTF-8 -*-
# !/usr/bin/env python
import numpy as np
import roop.globals
from roop.core import (
    start,
    release_resources,
    decode_execution_providers,
    suggest_max_memory,
    suggest_execution_threads,
)
from roop.processors.frame.core import get_frame_processors_modules
from roop.predicter import NSFWContentError
from roop.utilities import normalize_output_path
from PIL import Image
import gradio as gr
import os

# Model directory (can be overridden by env var)
MODEL_DIR = os.environ.get("MODEL_DIR", "/app/models")

def swap_face(source_file, target_file):
    if source_file is None:
        raise gr.Error("Por favor, selecione uma imagem de origem (Source Image).")
    if target_file is None:
        raise gr.Error("Por favor, selecione um vídeo de destino (Target Video).")

    source_image = Image.fromarray(source_file)
    # PNG: sem perda na foto de origem (o JPEG recomprimia o rosto antes de extrair o embedding).
    source_path = "input.png"
    source_image.save(source_path, format="PNG")
    
    output_path = "output.mp4"

    roop.globals.source_path = source_path
    roop.globals.target_path = target_file
    
    

    roop.globals.output_path = normalize_output_path(
        roop.globals.source_path, roop.globals.target_path, output_path
    )
    roop.globals.frame_processors = ["face_swapper", "face_enhancer"]
    roop.globals.headless = True
    roop.globals.keep_fps = True
    roop.globals.keep_audio = True
    roop.globals.keep_frames = False
    roop.globals.many_faces = False
    roop.globals.video_encoder = "libx264"
    # CRF 18 (mesmo padrao do CLI): visualmente sem perda. O 50 anterior era quase o pior do x264.
    roop.globals.video_quality = int(os.environ.get("VIDEO_QUALITY", "18"))
    roop.globals.max_memory = suggest_max_memory()
    roop.globals.execution_providers = suggest_app_execution_providers()
    env_threads = os.environ.get("EXECUTION_THREADS")
    roop.globals.execution_threads = max(1, int(env_threads)) if env_threads else suggest_execution_threads()
    # Set model paths
    roop.globals.upscale = int(os.environ.get("UPSCALE_FACTOR", "1"))
    for frame_processor in get_frame_processors_modules(
        roop.globals.frame_processors
    ):
        if not frame_processor.pre_check():
            raise gr.Error(f"Falha ao preparar {frame_processor.NAME} (modelo nao baixado?).")

    if os.path.exists(roop.globals.output_path):
        os.remove(roop.globals.output_path)
    try:
        start()
    except NSFWContentError as exception:
        raise gr.Error(str(exception))
    finally:
        release_resources()

    # run_ffmpeg engole erros: sem esta checagem o app devolvia um caminho inexistente.
    if not os.path.isfile(roop.globals.output_path):
        raise gr.Error("O processamento terminou sem gerar o video de saida.")
    return os.path.abspath(roop.globals.output_path)


def suggest_app_execution_providers():
    # Respeita EXECUTION_PROVIDERS (ex.: "cuda,cpu" ou "cpu"); se nao houver GPU, cai para CPU.
    raw = os.environ.get("EXECUTION_PROVIDERS", "cuda,cpu")
    requested = [item.strip().lower() for item in raw.split(",") if item.strip()]
    providers = decode_execution_providers(requested) if requested else []
    if providers:
        return providers
    return decode_execution_providers(["cpu"])

app = gr.Interface(
    fn=swap_face, 
    inputs=[gr.Image(), gr.Video()], 
    outputs=[gr.Video()], 
    title="Video Face Swap",
    description="Faça swap de rosto em vídeos usando IA. Envie uma imagem de origem (rosto) e um vídeo de destino."
)

if __name__ == "__main__":
    import tempfile
    app.queue(concurrency_count=1).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=[
            os.path.abspath(os.getcwd()),
            os.path.abspath(tempfile.gettempdir()),
            os.path.expanduser("~"),
            MODEL_DIR,
        ]
    )