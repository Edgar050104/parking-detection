#!/usr/bin/env python3
"""
YOLO Training Script for Parking Detection
==========================================
Script optimizado para entrenar YOLOv8 en detección de estacionamientos.

Clases:
    0: parking_slot
    1: car

Características:
    - Soporte para múltiples tamaños de modelo (n, s, m, l, x)
    - Data augmentation optimizado para estacionamientos
    - Callbacks para monitoreo del entrenamiento
    - Exportación automática del mejor modelo
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import yaml


def check_dependencies():
    """Verifica que las dependencias estén instaladas."""
    try:
        from ultralytics import YOLO
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA disponible: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
        return True
    except ImportError as e:
        print(f" Error de dependencias: {e}")
        print("\nInstala las dependencias con:")
        print("  pip install ultralytics torch torchvision")
        return False


def create_training_config(args) -> dict:
    """
    Crea configuración de entrenamiento optimizada para parking detection.
    
    Args:
        args: Argumentos de línea de comandos
        
    Returns:
        Diccionario con configuración de entrenamiento
    """
    config = {
        # Datos
        "data": args.data,
        "imgsz": args.imgsz,
        
        # Entrenamiento
        "epochs": args.epochs,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        
        # Optimización
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        
        # Data Augmentation (optimizado para estacionamientos)
        "hsv_h": 0.015,      # Variación de hue (para diferentes iluminaciones)
        "hsv_s": 0.7,        # Variación de saturación (día/noche)
        "hsv_v": 0.4,        # Variación de valor (sombras/luz)
        "degrees": 0.0,      # Sin rotación (los carros no rotan mucho)
        "translate": 0.1,    # Pequeña translación
        "scale": 0.5,        # Escala (diferentes distancias de cámara)
        "shear": 0.0,        # Sin shear
        "perspective": 0.0,  # Sin perspectiva adicional
        "flipud": 0.0,       # Sin flip vertical
        "fliplr": 0.5,       # Flip horizontal (estacionamientos simétricos)
        "mosaic": 1.0,       # Mosaic augmentation
        "mixup": 0.0,        # Sin mixup (puede confundir slots)
        "copy_paste": 0.0,   # Sin copy-paste
        
        # Pérdida
        "box": 7.5,          # Peso para loss de bbox
        "cls": 0.5,          # Peso para loss de clasificación
        "dfl": 1.5,          # Distribution Focal Loss
        
        # Guardado
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "save": True,
        "save_period": 10,   # Guardar cada 10 epochs
        
        # Visualización
        "plots": True,
        "val": True,
        
        # Hardware
        "device": args.device,
        "amp": True,         # Automatic Mixed Precision
        
        # Misc
        "verbose": True,
        "seed": 42,
        "deterministic": True,
        "single_cls": False,
        "rect": False,
        "cos_lr": True,      # Cosine learning rate
        "close_mosaic": 10,  # Desactivar mosaic últimos 10 epochs
        "resume": args.resume,
    }
    
    return config


def train_model(args):
    """
    Entrena el modelo YOLO.
    
    Args:
        args: Argumentos de línea de comandos
    """
    from ultralytics import YOLO
    import torch
    
    print("=" * 70)
    print("PARKING DETECTION - YOLO TRAINING")
    print("=" * 70)
    
    # Verificar dataset
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"No se encontró el archivo de dataset: {data_path}")
        sys.exit(1)
    
    print(f"\n Dataset: {data_path}")
    
    # Cargar y mostrar info del dataset
    with open(data_path, 'r') as f:
        dataset_info = yaml.safe_load(f)
    
    print(f"   Clases: {dataset_info.get('names', {})}")
    print(f"   Train: {dataset_info.get('train', 'N/A')}")
    print(f"   Val: {dataset_info.get('val', 'N/A')}")
    print(f"   Test: {dataset_info.get('test', 'N/A')}")
    
    # Seleccionar modelo base
    model_sizes = {
        'n': 'yolov8n.pt',   # Nano - más rápido
        's': 'yolov8s.pt',   # Small - balance
        'm': 'yolov8m.pt',   # Medium - mejor precisión
        'l': 'yolov8l.pt',   # Large - alta precisión
        'x': 'yolov8x.pt',   # Extra Large - máxima precisión
    }
    
    model_name = model_sizes.get(args.model_size, 'yolov8m.pt')
    print(f"\n Modelo base: {model_name}")
    
    # Cargar modelo
    if args.weights and Path(args.weights).exists():
        print(f"   Cargando pesos desde: {args.weights}")
        model = YOLO(args.weights)
    else:
        print(f"   Inicializando desde pretrained: {model_name}")
        model = YOLO(model_name)
    
    # Crear configuración
    config = create_training_config(args)
    
    print(f"\n  Configuración de entrenamiento:")
    print(f"   Epochs: {config['epochs']}")
    print(f"   Batch size: {config['batch']}")
    print(f"   Image size: {config['imgsz']}")
    print(f"   Device: {config['device']}")
    print(f"   AMP: {config['amp']}")
    
    # Entrenar
    print("\n" + "=" * 70)
    print("🏋️ INICIANDO ENTRENAMIENTO...")
    print("=" * 70 + "\n")
    
    results = model.train(**config)
    
    # Resultados
    print("\n" + "=" * 70)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 70)
    
    # Obtener métricas finales
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print("\n Métricas finales:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.4f}")
    
    # Rutas de los modelos guardados
    save_dir = Path(config['project']) / config['name']
    best_model = save_dir / "weights" / "best.pt"
    last_model = save_dir / "weights" / "last.pt"
    
    print(f"\n Modelos guardados:")
    print(f"   Mejor: {best_model}")
    print(f"   Último: {last_model}")
    
    # Validar el mejor modelo
    print("\n Validando mejor modelo...")
    best = YOLO(best_model)
    val_results = best.val(data=args.data)
    
    print("\n Resultados de validación:")
    print(f"   mAP50: {val_results.box.map50:.4f}")
    print(f"   mAP50-95: {val_results.box.map:.4f}")
    
    # Exportar a diferentes formatos (opcional)
    if args.export:
        print("\n Exportando modelo...")
        for fmt in args.export_formats:
            try:
                export_path = best.export(format=fmt)
                print(f"   ✓ {fmt}: {export_path}")
            except Exception as e:
                print(f"   ✗ {fmt}: {e}")
    
    return str(best_model)


def main():
    parser = argparse.ArgumentParser(
        description="Entrena YOLOv8 para detección de estacionamientos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  # Entrenamiento básico
  python train_yolo.py --data dataset.yaml --epochs 100

  # Entrenamiento con modelo grande
  python train_yolo.py --data dataset.yaml --model-size l --epochs 200

  # Continuar entrenamiento
  python train_yolo.py --data dataset.yaml --resume runs/detect/parking/weights/last.pt

  # Entrenamiento con batch grande en GPU
  python train_yolo.py --data dataset.yaml --batch 32 --device 0
        """
    )
    
    # Argumentos del dataset
    parser.add_argument(
        "--data", "-d",
        required=True,
        help="Ruta al archivo dataset.yaml"
    )
    
    # Argumentos del modelo
    parser.add_argument(
        "--model-size", "-m",
        choices=['n', 's', 'm', 'l', 'x'],
        default='m',
        help="Tamaño del modelo YOLOv8 (default: m)"
    )
    parser.add_argument(
        "--weights", "-w",
        default=None,
        help="Pesos iniciales (opcional)"
    )
    parser.add_argument(
        "--resume", "-r",
        default=False,
        help="Continuar entrenamiento desde checkpoint"
    )
    
    # Argumentos de entrenamiento
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=100,
        help="Número de epochs (default: 100)"
    )
    parser.add_argument(
        "--batch", "-b",
        type=int,
        default=16,
        help="Batch size (default: 16)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamaño de imagen (default: 640)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early stopping patience (default: 50)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Número de workers para dataloader (default: 8)"
    )
    
    # Hardware
    parser.add_argument(
        "--device",
        default="0" if check_gpu_available() else "cpu",
        help="Device: 0, 1, 2, ... o 'cpu' (default: auto)"
    )
    
    # Guardado
    parser.add_argument(
        "--project",
        default="runs/detect",
        help="Directorio del proyecto (default: runs/detect)"
    )
    parser.add_argument(
        "--name",
        default="parking",
        help="Nombre del experimento (default: parking)"
    )
    
    # Exportación
    parser.add_argument(
        "--export",
        action="store_true",
        help="Exportar modelo después de entrenar"
    )
    parser.add_argument(
        "--export-formats",
        nargs="+",
        default=["onnx", "torchscript"],
        help="Formatos de exportación (default: onnx torchscript)"
    )
    
    args = parser.parse_args()
    
    # Verificar dependencias
    if not check_dependencies():
        sys.exit(1)
    
    # Entrenar
    best_model_path = train_model(args)
    
    print(f"\n ¡Entrenamiento completado!")
    print(f"   Usa el modelo en: {best_model_path}")
    print(f"\n   Ejemplo de uso:")
    print(f"   python parking_detector.py --model {best_model_path} --video video.mp4")


def check_gpu_available():
    """Verifica si hay GPU disponible."""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False


if __name__ == "__main__":
    main()
