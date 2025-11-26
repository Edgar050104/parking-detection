#!/usr/bin/env python3
"""
COCO to YOLO Format Converter
=============================
Convierte anotaciones en formato COCO JSON a formato YOLO txt.

Estructura esperada del dataset:
    dataset/
    ├── train/
    │   ├── _annotations.coco.json
    │   └── *.jpg
    ├── valid/
    │   ├── _annotations.coco.json
    │   └── *.jpg
    └── test/
        ├── _annotations.coco.json
        └── *.jpg

Formato YOLO de salida:
    <class_id> <x_center> <y_center> <width> <height>
    (valores normalizados entre 0 y 1)
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
from tqdm import tqdm


class COCOtoYOLOConverter:
    """Conversor de formato COCO a YOLO."""
    
    def __init__(self, source_dir: str, output_dir: str, class_mapping: Dict[str, int] = None):
        """
        Inicializa el conversor.
        
        Args:
            source_dir: Directorio raíz del dataset COCO
            output_dir: Directorio de salida para el dataset YOLO
            class_mapping: Mapeo de nombres de clase a IDs (opcional)
        """
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.class_mapping = class_mapping or {}
        
    def load_coco_annotations(self, json_path: str) -> dict:
        """Carga un archivo de anotaciones COCO."""
        with open(json_path, 'r') as f:
            return json.load(f)
    
    def create_class_mapping(self, categories: List[dict]) -> Dict[int, int]:
        """
        Crea mapeo de category_id COCO a class_id YOLO.
        
        Args:
            categories: Lista de categorías del JSON COCO
            
        Returns:
            Diccionario {coco_category_id: yolo_class_id}
        """
        # Si no hay mapeo predefinido, usar el orden de las categorías
        if not self.class_mapping:
            for idx, cat in enumerate(categories):
                self.class_mapping[cat['name']] = idx
        
        # Crear mapeo de ID COCO a ID YOLO
        coco_to_yolo = {}
        for cat in categories:
            if cat['name'] in self.class_mapping:
                coco_to_yolo[cat['id']] = self.class_mapping[cat['name']]
            else:
                print(f"⚠️  Categoría '{cat['name']}' no encontrada en class_mapping")
                
        return coco_to_yolo
    
    def convert_bbox(self, bbox: List[float], img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """
        Convierte bbox COCO [x, y, width, height] a formato YOLO normalizado.
        
        Args:
            bbox: Bounding box en formato COCO [x_min, y_min, width, height]
            img_width: Ancho de la imagen
            img_height: Alto de la imagen
            
        Returns:
            Tupla (x_center, y_center, width, height) normalizada
        """
        x_min, y_min, width, height = bbox
        
        # Calcular centro
        x_center = x_min + width / 2
        y_center = y_min + height / 2
        
        # Normalizar
        x_center /= img_width
        y_center /= img_height
        width /= img_width
        height /= img_height
        
        # Clamp a rango válido
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        return x_center, y_center, width, height
    
    def process_split(self, split_name: str) -> Tuple[int, int]:
        """
        Procesa un split del dataset (train, valid, test).
        
        Args:
            split_name: Nombre del split
            
        Returns:
            Tupla (imágenes procesadas, anotaciones procesadas)
        """
        split_source = self.source_dir / split_name
        split_output_images = self.output_dir / "images" / split_name
        split_output_labels = self.output_dir / "labels" / split_name
        
        # Crear directorios de salida
        split_output_images.mkdir(parents=True, exist_ok=True)
        split_output_labels.mkdir(parents=True, exist_ok=True)
        
        # Buscar archivo de anotaciones
        json_candidates = [
            split_source / "_annotations.coco.json",
            split_source / "_annotations_coco.json",
            split_source / "annotations.json",
            split_source / "coco.json"
        ]
        
        json_path = None
        for candidate in json_candidates:
            if candidate.exists():
                json_path = candidate
                break
        
        if json_path is None:
            print(f"⚠️  No se encontró archivo de anotaciones en {split_source}")
            return 0, 0
        
        print(f"\n📂 Procesando {split_name} desde {json_path}")
        
        # Cargar anotaciones
        coco_data = self.load_coco_annotations(json_path)
        
        # Crear mapeo de categorías
        coco_to_yolo = self.create_class_mapping(coco_data['categories'])
        
        # Crear índice de imágenes
        images_index = {img['id']: img for img in coco_data['images']}
        
        # Agrupar anotaciones por imagen
        annotations_by_image = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in annotations_by_image:
                annotations_by_image[img_id] = []
            annotations_by_image[img_id].append(ann)
        
        images_processed = 0
        annotations_processed = 0
        
        # Procesar cada imagen
        for img_id, img_info in tqdm(images_index.items(), desc=f"  {split_name}"):
            img_filename = img_info['file_name']
            img_width = img_info['width']
            img_height = img_info['height']
            
            # Copiar imagen
            src_img_path = split_source / img_filename
            if src_img_path.exists():
                dst_img_path = split_output_images / img_filename
                shutil.copy2(src_img_path, dst_img_path)
            else:
                # Intentar con diferentes extensiones
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    alt_path = split_source / (Path(img_filename).stem + ext)
                    if alt_path.exists():
                        dst_img_path = split_output_images / alt_path.name
                        shutil.copy2(alt_path, dst_img_path)
                        img_filename = alt_path.name
                        break
                else:
                    print(f"⚠️  Imagen no encontrada: {img_filename}")
                    continue
            
            # Crear archivo de labels
            label_filename = Path(img_filename).stem + ".txt"
            label_path = split_output_labels / label_filename
            
            annotations = annotations_by_image.get(img_id, [])
            
            with open(label_path, 'w') as f:
                for ann in annotations:
                    category_id = ann['category_id']
                    
                    if category_id not in coco_to_yolo:
                        continue
                    
                    class_id = coco_to_yolo[category_id]
                    bbox = ann['bbox']
                    
                    x_center, y_center, width, height = self.convert_bbox(
                        bbox, img_width, img_height
                    )
                    
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                    annotations_processed += 1
            
            images_processed += 1
        
        return images_processed, annotations_processed
    
    def create_dataset_yaml(self, class_names: List[str]):
        """Crea el archivo YAML de configuración del dataset."""
        yaml_content = f"""# Parking Detection Dataset
# Generado automáticamente por coco_to_yolo.py

path: {self.output_dir.absolute()}
train: images/train
val: images/valid
test: images/test

# Clases
names:
"""
        for idx, name in enumerate(class_names):
            yaml_content += f"  {idx}: {name}\n"
        
        yaml_path = self.output_dir / "dataset.yaml"
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        
        print(f"\n✅ Archivo de configuración creado: {yaml_path}")
        return yaml_path
    
    def convert(self) -> str:
        """
        Ejecuta la conversión completa del dataset.
        
        Returns:
            Ruta al archivo dataset.yaml generado
        """
        print("=" * 60)
        print("🔄 COCO to YOLO Converter")
        print("=" * 60)
        
        total_images = 0
        total_annotations = 0
        
        # Procesar cada split
        for split in ['train', 'valid', 'test']:
            split_path = self.source_dir / split
            if split_path.exists():
                images, annotations = self.process_split(split)
                total_images += images
                total_annotations += annotations
                print(f"  ✓ {split}: {images} imágenes, {annotations} anotaciones")
        
        # Crear archivo YAML
        class_names = sorted(self.class_mapping.keys(), key=lambda x: self.class_mapping[x])
        yaml_path = self.create_dataset_yaml(class_names)
        
        print("\n" + "=" * 60)
        print("📊 RESUMEN")
        print("=" * 60)
        print(f"Total imágenes procesadas: {total_images}")
        print(f"Total anotaciones procesadas: {total_annotations}")
        print(f"Clases: {class_names}")
        print(f"Dataset YAML: {yaml_path}")
        print("=" * 60)
        
        return str(yaml_path)


def main():
    parser = argparse.ArgumentParser(
        description="Convierte dataset COCO a formato YOLO"
    )
    parser.add_argument(
        "--source", "-s",
        required=True,
        help="Directorio raíz del dataset COCO"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Directorio de salida para el dataset YOLO"
    )
    parser.add_argument(
        "--classes", "-c",
        nargs="+",
        default=["parking_slot", "car"],
        help="Lista de clases en orden (default: parking_slot car)"
    )
    
    args = parser.parse_args()
    
    # Crear mapeo de clases
    class_mapping = {name: idx for idx, name in enumerate(args.classes)}
    
    # Ejecutar conversión
    converter = COCOtoYOLOConverter(
        source_dir=args.source,
        output_dir=args.output,
        class_mapping=class_mapping
    )
    
    yaml_path = converter.convert()
    print(f"\n🎉 ¡Conversión completada! Usa este archivo para entrenar:")
    print(f"   yolo train data={yaml_path}")


if __name__ == "__main__":
    main()
