#!/usr/bin/env python3
"""
Parking Detection Web Dashboard
================================
Dashboard web para visualizar detección de estacionamiento en tiempo real.

Características:
    - Streaming de video procesado
    - Estadísticas en tiempo real
    - Controles de configuración
    - Soporte para múltiples fuentes de video
"""

import os
import sys
import cv2
import time
import json
import threading
import numpy as np
from pathlib import Path
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from datetime import datetime

# Agregar directorio de scripts al path
sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from parking_detector import ParkingDetector


# Configuración
UPLOAD_FOLDER = Path(__file__).parent / "uploads"
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
UPLOAD_FOLDER.mkdir(exist_ok=True)

app = Flask(__name__, 
            template_folder=str(Path(__file__).parent / "templates"),
            static_folder=str(Path(__file__).parent / "static"))
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max


class VideoProcessor:
    """Procesa video y mantiene estado para streaming."""
    
    def __init__(self):
        self.detector = None
        self.cap = None
        self.is_running = False
        self.current_frame = None
        self.lock = threading.Lock()
        self.stats = {
            'total_slots': 0,
            'free_slots': 0,
            'occupied_slots': 0,
            'fps': 0,
            'frame_count': 0,
            'source': None,
            'status': 'idle'
        }
        self.config = {
            'iou_threshold': 0.3,
            'conf_threshold': 0.5,
            'matching_method': 'hybrid'
        }
    
    def load_model(self, model_path: str):
        """Carga el modelo YOLO."""
        try:
            self.detector = ParkingDetector(
                model_path=model_path,
                iou_threshold=self.config['iou_threshold'],
                conf_threshold=self.config['conf_threshold'],
                matching_method=self.config['matching_method']
            )
            self.stats['status'] = 'model_loaded'
            return True, "Modelo cargado correctamente"
        except Exception as e:
            self.stats['status'] = 'error'
            return False, str(e)
    
    def start_video(self, source):
        """Inicia el procesamiento de video."""
        if self.is_running:
            self.stop_video()
        
        try:
            # Intentar abrir como archivo o webcam
            if isinstance(source, int) or source.isdigit():
                self.cap = cv2.VideoCapture(int(source))
            else:
                self.cap = cv2.VideoCapture(source)
            
            if not self.cap.isOpened():
                return False, f"No se pudo abrir: {source}"
            
            self.is_running = True
            self.stats['source'] = str(source)
            self.stats['status'] = 'running'
            self.stats['frame_count'] = 0
            
            # Iniciar thread de procesamiento
            self.thread = threading.Thread(target=self._process_loop)
            self.thread.daemon = True
            self.thread.start()
            
            return True, "Video iniciado"
        except Exception as e:
            return False, str(e)
    
    def stop_video(self):
        """Detiene el procesamiento."""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.stats['status'] = 'stopped'
    
    def _process_loop(self):
        """Loop principal de procesamiento."""
        fps_counter = 0
        fps_start = time.time()
        
        while self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            
            if not ret:
                # Loop del video si es archivo
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            # Procesar frame
            if self.detector:
                processed_frame = self.detector.process_frame(frame)
                
                # Actualizar estadísticas
                with self.lock:
                    self.stats['total_slots'] = self.detector.total_slots
                    self.stats['free_slots'] = self.detector.free_slots
                    self.stats['occupied_slots'] = self.detector.occupied_slots
                    self.stats['frame_count'] += 1
            else:
                processed_frame = frame
            
            # Calcular FPS
            fps_counter += 1
            if fps_counter >= 10:
                elapsed = time.time() - fps_start
                self.stats['fps'] = round(fps_counter / elapsed, 1)
                fps_counter = 0
                fps_start = time.time()
            
            # Guardar frame para streaming
            with self.lock:
                self.current_frame = processed_frame
            
            # Pequeña pausa para no saturar CPU
            time.sleep(0.01)
        
        self.is_running = False
        self.stats['status'] = 'stopped'
    
    def get_frame(self):
        """Obtiene el frame actual como JPEG."""
        with self.lock:
            if self.current_frame is None:
                # Frame placeholder
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, "Sin video", (200, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 100, 100), 2)
                frame = placeholder
            else:
                frame = self.current_frame
        
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buffer.tobytes()
    
    def update_config(self, config: dict):
        """Actualiza la configuración."""
        self.config.update(config)
        
        # Recrear detector si está cargado
        if self.detector:
            self.detector.iou_threshold = self.config.get('iou_threshold', 0.3)
            self.detector.conf_threshold = self.config.get('conf_threshold', 0.5)
            self.detector.matching_method = self.config.get('matching_method', 'hybrid')


# Instancia global del procesador
processor = VideoProcessor()


def allowed_file(filename):
    """Verifica si el archivo es permitido."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_frames():
    """Generator para streaming de video."""
    while True:
        frame = processor.get_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)  # ~30 FPS


# ============== RUTAS ==============

@app.route('/')
def index():
    """Página principal del dashboard."""
    return render_template('dashboard.html')


@app.route('/video_feed')
def video_feed():
    """Stream de video MJPEG."""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/stats')
def get_stats():
    """Obtiene estadísticas actuales."""
    return jsonify(processor.stats)


@app.route('/api/config', methods=['GET', 'POST'])
def handle_config():
    """Maneja la configuración."""
    if request.method == 'GET':
        return jsonify(processor.config)
    else:
        config = request.json
        processor.update_config(config)
        return jsonify({'success': True, 'config': processor.config})


@app.route('/api/model', methods=['POST'])
def load_model():
    """Carga un modelo YOLO."""
    data = request.json
    model_path = data.get('path')
    
    if not model_path:
        return jsonify({'success': False, 'error': 'No se especificó ruta del modelo'})
    
    if not Path(model_path).exists():
        return jsonify({'success': False, 'error': f'Modelo no encontrado: {model_path}'})
    
    success, message = processor.load_model(model_path)
    return jsonify({'success': success, 'message': message})


@app.route('/api/video/start', methods=['POST'])
def start_video():
    """Inicia el procesamiento de video."""
    data = request.json
    source = data.get('source')
    
    if not source:
        return jsonify({'success': False, 'error': 'No se especificó fuente de video'})
    
    # Si es archivo, verificar que existe
    if not source.isdigit() and not Path(source).exists():
        return jsonify({'success': False, 'error': f'Video no encontrado: {source}'})
    
    success, message = processor.start_video(source)
    return jsonify({'success': success, 'message': message})


@app.route('/api/video/stop', methods=['POST'])
def stop_video():
    """Detiene el procesamiento de video."""
    processor.stop_video()
    return jsonify({'success': True, 'message': 'Video detenido'})


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Sube un archivo de video."""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No se envió archivo'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'Archivo vacío'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = Path(app.config['UPLOAD_FOLDER']) / filename
        file.save(str(filepath))
        return jsonify({
            'success': True, 
            'message': 'Archivo subido',
            'path': str(filepath)
        })
    
    return jsonify({'success': False, 'error': 'Tipo de archivo no permitido'})


@app.route('/api/videos')
def list_videos():
    """Lista videos disponibles."""
    videos = []
    upload_path = Path(app.config['UPLOAD_FOLDER'])
    
    for ext in ALLOWED_EXTENSIONS:
        for f in upload_path.glob(f'*.{ext}'):
            videos.append({
                'name': f.name,
                'path': str(f),
                'size': f.stat().st_size
            })
    
    return jsonify({'videos': videos})


@app.route('/api/models')
def list_models():
    """Lista modelos disponibles."""
    models = []
    models_path = Path(__file__).parent / "models"
    
    if models_path.exists():
        for f in models_path.glob('*.pt'):
            models.append({
                'name': f.name,
                'path': str(f),
                'size': f.stat().st_size
            })
    
    # También buscar en runs/detect
    runs_path = Path(__file__).parent / "runs" / "detect"
    if runs_path.exists():
        for exp_dir in runs_path.iterdir():
            weights_dir = exp_dir / "weights"
            if weights_dir.exists():
                for f in weights_dir.glob('*.pt'):
                    models.append({
                        'name': f'{exp_dir.name}/{f.name}',
                        'path': str(f),
                        'size': f.stat().st_size
                    })
    
    return jsonify({'models': models})


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Dashboard de detección de estacionamiento")
    parser.add_argument('--host', default='0.0.0.0', help='Host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000, help='Puerto (default: 5000)')
    parser.add_argument('--model', help='Cargar modelo al iniciar')
    parser.add_argument('--video', help='Iniciar video al arrancar')
    parser.add_argument('--debug', action='store_true', help='Modo debug')
    
    args = parser.parse_args()
    
    # Cargar modelo si se especifica
    if args.model:
        success, msg = processor.load_model(args.model)
        print(f"Modelo: {msg}")
    
    # Iniciar video si se especifica
    if args.video:
        success, msg = processor.start_video(args.video)
        print(f"Video: {msg}")
    
    print(f"\n Dashboard disponible en: http://localhost:{args.port}")
    print("   Presiona Ctrl+C para detener\n")
    
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
