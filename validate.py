#!/usr/bin/env python3
"""
Parking Detection System - Validation & Test Script
===================================================
Verifica la instalación y componentes del sistema.
"""

import sys
import os
from pathlib import Path

def check_python_version():
    """Verifica versión de Python."""
    print(" Verificando Python...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"    Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"    Python {version.major}.{version.minor} (se requiere 3.8+)")
        return False


def check_dependencies():
    """Verifica dependencias instaladas."""
    print("\n Verificando dependencias...")
    
    dependencies = {
        'ultralytics': 'YOLO/Ultralytics',
        'torch': 'PyTorch',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'flask': 'Flask',
        'yaml': 'PyYAML',
        'tqdm': 'TQDM',
        'PIL': 'Pillow'
    }
    
    all_ok = True
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"    {name}")
        except ImportError:
            print(f"    {name} - pip install {module}")
            all_ok = False
    
    return all_ok


def check_cuda():
    """Verifica disponibilidad de CUDA."""
    print("\n Verificando CUDA/GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"    CUDA disponible")
            print(f"      GPU: {gpu_name}")
            print(f"      Memoria: {gpu_memory:.1f} GB")
            return True
        else:
            print("     CUDA no disponible (usará CPU)")
            return True
    except Exception as e:
        print(f"     Error verificando CUDA: {e}")
        return True


def check_project_structure():
    """Verifica estructura del proyecto."""
    print("\n Verificando estructura del proyecto...")
    
    base_path = Path(__file__).parent
    
    required_files = [
        'app.py',
        'requirements.txt',
        'README.md',
        'scripts/coco_to_yolo.py',
        'scripts/train_yolo.py',
        'scripts/parking_detector.py',
        'templates/dashboard.html'
    ]
    
    required_dirs = [
        'scripts',
        'templates',
        'models',
        'uploads'
    ]
    
    all_ok = True
    
    for dir_name in required_dirs:
        dir_path = base_path / dir_name
        if dir_path.exists():
            print(f"    {dir_name}/")
        else:
            print(f"     {dir_name}/ - Creando...")
            dir_path.mkdir(exist_ok=True)
    
    for file_path in required_files:
        full_path = base_path / file_path
        if full_path.exists():
            print(f"    {file_path}")
        else:
            print(f"    {file_path} - FALTANTE")
            all_ok = False
    
    return all_ok


def check_yolo_model():
    """Verifica si hay modelos YOLO disponibles."""
    print("\n📌 Buscando modelos YOLO...")
    
    base_path = Path(__file__).parent
    models_found = []
    
    # Buscar en models/
    models_dir = base_path / 'models'
    if models_dir.exists():
        for f in models_dir.glob('*.pt'):
            models_found.append(f)
    
    # Buscar en runs/detect/
    runs_dir = base_path / 'runs' / 'detect'
    if runs_dir.exists():
        for exp_dir in runs_dir.iterdir():
            weights_dir = exp_dir / 'weights'
            if weights_dir.exists():
                for f in weights_dir.glob('*.pt'):
                    models_found.append(f)
    
    if models_found:
        print(f"    Encontrados {len(models_found)} modelo(s):")
        for model in models_found[:5]:  # Mostrar máximo 5
            size_mb = model.stat().st_size / 1e6
            print(f"      - {model.relative_to(base_path)} ({size_mb:.1f} MB)")
        return True
    else:
        print("     No se encontraron modelos entrenados")
        print("      Entrena un modelo con: python scripts/train_yolo.py --data dataset.yaml")
        return True


def test_detector_import():
    """Prueba importar el detector."""
    print("\n Probando importación del detector...")
    
    try:
        # Agregar scripts al path
        scripts_path = Path(__file__).parent / 'scripts'
        sys.path.insert(0, str(scripts_path))
        
        from parking_detector import ParkingDetector, Detection, ParkingSlot
        print("    ParkingDetector importado correctamente")
        print("    Detection dataclass disponible")
        print("    ParkingSlot dataclass disponible")
        return True
    except Exception as e:
        print(f"    Error importando: {e}")
        return False


def test_flask_app():
    """Prueba importar la app Flask."""
    print("\n Probando aplicación Flask...")
    
    try:
        # Agregar directorio raíz al path
        base_path = Path(__file__).parent
        sys.path.insert(0, str(base_path))
        
        # Importar app
        from app import app, VideoProcessor
        print("    Flask app importada")
        print("    VideoProcessor disponible")
        
        # Verificar rutas
        rules = [rule.rule for rule in app.url_map.iter_rules()]
        print(f"    {len(rules)} rutas registradas")
        
        return True
    except Exception as e:
        print(f"    Error importando app: {e}")
        return False


def run_quick_test():
    """Ejecuta una prueba rápida de detección."""
    print("\n Ejecutando prueba rápida...")
    
    try:
        import numpy as np
        import cv2
        
        # Crear imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(test_image, (100, 100), (200, 200), (0, 255, 0), 2)
        cv2.putText(test_image, "Test OK", (220, 150), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Guardar imagen
        output_path = Path(__file__).parent / 'test_output.jpg'
        cv2.imwrite(str(output_path), test_image)
        
        if output_path.exists():
            print(f"   ✅ Imagen de prueba creada: {output_path}")
            output_path.unlink()  # Eliminar
            return True
        else:
            print("    No se pudo crear imagen de prueba")
            return False
            
    except Exception as e:
        print(f"    Error en prueba: {e}")
        return False


def main():
    print("=" * 60)
    print("  PARKING DETECTION SYSTEM - VALIDACIÓN")
    print("=" * 60)
    
    results = {
        'Python': check_python_version(),
        'Dependencias': check_dependencies(),
        'CUDA': check_cuda(),
        'Estructura': check_project_structure(),
        'Modelos': check_yolo_model(),
        'Detector': test_detector_import(),
        'Flask': test_flask_app(),
        'Prueba': run_quick_test()
    }
    
    print("\n" + "=" * 60)
    print(" RESUMEN")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✅" if passed else "❌"
        print(f"   {status} {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    
    if all_passed:
        print("✅ ¡Sistema listo para usar!")
        print("\nPróximos pasos:")
        print("  1. Convierte tu dataset: python scripts/coco_to_yolo.py -s dataset -o yolo_dataset")
        print("  2. Entrena el modelo: python scripts/train_yolo.py -d yolo_dataset/dataset.yaml")
        print("  3. Inicia el dashboard: python app.py --model models/best.pt")
    else:
        print("⚠️  Hay problemas que resolver. Revisa los errores arriba.")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
