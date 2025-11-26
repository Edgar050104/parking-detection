#!/usr/bin/env python3
"""
Parking Slot Detection System
=============================
Sistema completo para detectar cajones de estacionamiento ocupados o vacíos
utilizando un modelo YOLO entrenado para detectar "parking_slot" y "car".

Algoritmo:
    1. Detectar todos los parking_slots en el frame
    2. Detectar todos los cars en el frame
    3. Calcular IoU (Intersection over Union) entre cada slot y cada car
    4. Un slot está ocupado si IoU > threshold con algún car
    5. Visualizar slots con colores (verde=libre, rojo=ocupado)

Características:
    - Detección automática sin marcado manual de slots
    - Soporte para video y webcam
    - Contador de slots libres/ocupados
    - Múltiples algoritmos de matching (IoU, contención, centro)
    - Estabilización temporal para evitar parpadeo
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import deque
import time
import argparse


@dataclass
class Detection:
    """Representa una detección del modelo YOLO."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    
    @property
    def center(self) -> Tuple[int, int]:
        """Retorna el centro del bbox."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    @property
    def area(self) -> int:
        """Retorna el área del bbox."""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


@dataclass
class ParkingSlot:
    """Representa un cajón de estacionamiento."""
    id: int
    bbox: Tuple[int, int, int, int]
    is_occupied: bool = False
    confidence: float = 0.0
    occupancy_history: deque = None
    
    def __post_init__(self):
        if self.occupancy_history is None:
            self.occupancy_history = deque(maxlen=10)
    
    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    def update_occupancy(self, is_occupied: bool):
        """Actualiza el historial de ocupación para estabilización."""
        self.occupancy_history.append(is_occupied)
        # Usar votación mayoritaria para estabilizar
        if len(self.occupancy_history) >= 3:
            self.is_occupied = sum(self.occupancy_history) > len(self.occupancy_history) / 2
        else:
            self.is_occupied = is_occupied


class ParkingDetector:
    """Sistema de detección de estacionamiento."""
    
    # Índices de clase (ajustar según tu entrenamiento)
    CLASS_PARKING_SLOT = 0
    CLASS_CAR = 1
    
    def __init__(
        self,
        model_path: str,
        iou_threshold: float = 0.3,
        conf_threshold: float = 0.5,
        matching_method: str = "iou",
        stabilization_frames: int = 5
    ):
        """
        Inicializa el detector.
        
        Args:
            model_path: Ruta al modelo YOLO entrenado (.pt)
            iou_threshold: Umbral de IoU para considerar ocupado
            conf_threshold: Umbral de confianza para detecciones
            matching_method: Método de matching ("iou", "contain", "center")
            stabilization_frames: Frames para estabilización temporal
        """
        self.model_path = model_path
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.matching_method = matching_method
        self.stabilization_frames = stabilization_frames
        
        # Cargar modelo
        self._load_model()
        
        # Estado
        self.slots: Dict[int, ParkingSlot] = {}
        self.slot_id_counter = 0
        self.frame_count = 0
        
        # Estadísticas
        self.total_slots = 0
        self.occupied_slots = 0
        self.free_slots = 0
        
        # Colores (BGR)
        self.COLOR_FREE = (0, 255, 0)       # Verde
        self.COLOR_OCCUPIED = (0, 0, 255)    # Rojo
        self.COLOR_SLOT_BORDER = (255, 255, 0)  # Cyan
        self.COLOR_CAR = (255, 165, 0)       # Naranja
        
    def _load_model(self):
        """Carga el modelo YOLO."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            print(f" Modelo cargado: {self.model_path}")
            
            # Obtener nombres de clases
            self.class_names = self.model.names
            print(f"   Clases: {self.class_names}")
            
        except Exception as e:
            raise RuntimeError(f"Error cargando modelo: {e}")
    
    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], List[Detection]]:
        """
        Ejecuta detección en un frame.
        
        Args:
            frame: Imagen BGR de OpenCV
            
        Returns:
            Tupla (slots_detectados, cars_detectados)
        """
        # Ejecutar inferencia
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        
        slots = []
        cars = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Extraer información
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.class_names[cls_id]
                
                detection = Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2)
                )
                
                # Clasificar por tipo
                if cls_name.lower() in ['parking_slot', 'slot', 'space', 'parking']:
                    slots.append(detection)
                elif cls_name.lower() in ['car', 'vehicle', 'auto', 'coche']:
                    cars.append(detection)
        
        return slots, cars
    
    @staticmethod
    def calculate_iou(box1: Tuple[int, int, int, int], 
                      box2: Tuple[int, int, int, int]) -> float:
        """
        Calcula Intersection over Union entre dos bboxes.
        
        Args:
            box1, box2: Bounding boxes (x1, y1, x2, y2)
            
        Returns:
            IoU score entre 0 y 1
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calcular intersección
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calcular áreas
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Calcular unión
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    @staticmethod
    def calculate_containment(slot_box: Tuple[int, int, int, int],
                             car_box: Tuple[int, int, int, int]) -> float:
        """
        Calcula qué porcentaje del carro está dentro del slot.
        
        Args:
            slot_box: Bounding box del slot
            car_box: Bounding box del carro
            
        Returns:
            Porcentaje de contención (0-1)
        """
        x1_s, y1_s, x2_s, y2_s = slot_box
        x1_c, y1_c, x2_c, y2_c = car_box
        
        # Intersección
        x1_i = max(x1_s, x1_c)
        y1_i = max(y1_s, y1_c)
        x2_i = min(x2_s, x2_c)
        y2_i = min(y2_s, y2_c)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        car_area = (x2_c - x1_c) * (y2_c - y1_c)
        
        if car_area <= 0:
            return 0.0
        
        return intersection / car_area
    
    @staticmethod
    def is_center_inside(slot_box: Tuple[int, int, int, int],
                         car_center: Tuple[int, int]) -> bool:
        """
        Verifica si el centro del carro está dentro del slot.
        
        Args:
            slot_box: Bounding box del slot
            car_center: Centro del carro (x, y)
            
        Returns:
            True si el centro está dentro
        """
        x1, y1, x2, y2 = slot_box
        cx, cy = car_center
        return x1 <= cx <= x2 and y1 <= cy <= y2
    
    def match_slots_with_cars(
        self,
        slot_detections: List[Detection],
        car_detections: List[Detection]
    ) -> Dict[int, bool]:
        """
        Determina qué slots están ocupados basándose en las detecciones.
        
        Args:
            slot_detections: Lista de detecciones de slots
            car_detections: Lista de detecciones de carros
            
        Returns:
            Diccionario {slot_idx: is_occupied}
        """
        occupancy = {}
        
        for idx, slot in enumerate(slot_detections):
            is_occupied = False
            max_score = 0.0
            
            for car in car_detections:
                if self.matching_method == "iou":
                    score = self.calculate_iou(slot.bbox, car.bbox)
                elif self.matching_method == "contain":
                    score = self.calculate_containment(slot.bbox, car.bbox)
                elif self.matching_method == "center":
                    score = 1.0 if self.is_center_inside(slot.bbox, car.center) else 0.0
                else:
                    # Método híbrido: combina IoU y contención
                    iou = self.calculate_iou(slot.bbox, car.bbox)
                    contain = self.calculate_containment(slot.bbox, car.bbox)
                    center = 1.0 if self.is_center_inside(slot.bbox, car.center) else 0.0
                    score = max(iou, contain * 0.5, center * 0.8)
                
                if score > max_score:
                    max_score = score
                
                if score >= self.iou_threshold:
                    is_occupied = True
                    break
            
            occupancy[idx] = is_occupied
        
        return occupancy
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Procesa un frame completo.
        
        Args:
            frame: Frame de video BGR
            
        Returns:
            Frame procesado con visualizaciones
        """
        self.frame_count += 1
        
        # Detectar slots y carros
        slot_detections, car_detections = self.detect(frame)
        
        # Determinar ocupación
        occupancy = self.match_slots_with_cars(slot_detections, car_detections)
        
        # Actualizar estadísticas
        self.total_slots = len(slot_detections)
        self.occupied_slots = sum(occupancy.values())
        self.free_slots = self.total_slots - self.occupied_slots
        
        # Crear copia para dibujar
        output = frame.copy()
        
        # Dibujar slots
        for idx, slot in enumerate(slot_detections):
            is_occupied = occupancy.get(idx, False)
            self._draw_slot(output, slot, is_occupied, idx)
        
        # Dibujar carros (opcional)
        for car in car_detections:
            self._draw_car(output, car)
        
        # Dibujar overlay de información
        self._draw_info_overlay(output)
        
        return output
    
    def _draw_slot(self, frame: np.ndarray, slot: Detection, 
                   is_occupied: bool, slot_id: int):
        """Dibuja un slot de estacionamiento."""
        x1, y1, x2, y2 = slot.bbox
        color = self.COLOR_OCCUPIED if is_occupied else self.COLOR_FREE
        
        # Fondo semi-transparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Borde
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Etiqueta
        status = "OCUPADO" if is_occupied else "LIBRE"
        label = f"S{slot_id + 1}: {status}"
        
        # Fondo de etiqueta
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + text_w + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def _draw_car(self, frame: np.ndarray, car: Detection):
        """Dibuja un carro detectado."""
        x1, y1, x2, y2 = car.bbox
        
        # Borde punteado para carros
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.COLOR_CAR, 2)
        
        # Centro
        cx, cy = car.center
        cv2.circle(frame, (cx, cy), 4, self.COLOR_CAR, -1)
    
    def _draw_info_overlay(self, frame: np.ndarray):
        """Dibuja el overlay de información."""
        h, w = frame.shape[:2]
        
        # Panel superior
        panel_h = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Título
        cv2.putText(frame, "PARKING DETECTION SYSTEM", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Estadísticas
        stats_y = 60
        
        # Total
        cv2.putText(frame, f"TOTAL: {self.total_slots}", (20, stats_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Libres (verde)
        cv2.putText(frame, f"LIBRES: {self.free_slots}", (180, stats_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_FREE, 2)
        
        # Ocupados (rojo)
        cv2.putText(frame, f"OCUPADOS: {self.occupied_slots}", (350, stats_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_OCCUPIED, 2)
        
        # Barra de ocupación
        bar_x = 550
        bar_w = 200
        bar_h = 20
        bar_y = stats_y - 15
        
        # Fondo de la barra
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), 
                      (100, 100, 100), -1)
        
        # Progreso
        if self.total_slots > 0:
            fill_w = int(bar_w * self.occupied_slots / self.total_slots)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                          self.COLOR_OCCUPIED, -1)
        
        # Borde de la barra
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (255, 255, 255), 1)
        
        # Porcentaje
        if self.total_slots > 0:
            pct = (self.occupied_slots / self.total_slots) * 100
            cv2.putText(frame, f"{pct:.0f}%", (bar_x + bar_w + 10, stats_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        display: bool = True,
        max_frames: Optional[int] = None
    ) -> Dict:
        """
        Procesa un video completo.
        
        Args:
            video_path: Ruta al video de entrada
            output_path: Ruta para guardar video procesado (opcional)
            display: Mostrar video en tiempo real
            max_frames: Límite de frames a procesar
            
        Returns:
            Estadísticas del procesamiento
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {video_path}")
        
        # Propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\n📹 Video: {video_path}")
        print(f"   Resolución: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Frames totales: {total_frames}")
        
        # Configurar writer si se especifica output
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"   Output: {output_path}")
        
        # Estadísticas
        stats = {
            'frames_processed': 0,
            'avg_fps': 0,
            'total_time': 0,
            'avg_slots': 0,
            'avg_occupied': 0
        }
        
        slots_sum = 0
        occupied_sum = 0
        start_time = time.time()
        
        print("\n🎬 Procesando video...")
        print("   Presiona 'q' para salir")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if max_frames and frame_count >= max_frames:
                break
            
            # Procesar frame
            output_frame = self.process_frame(frame)
            
            # Acumular estadísticas
            slots_sum += self.total_slots
            occupied_sum += self.occupied_slots
            frame_count += 1
            
            # Guardar frame
            if writer:
                writer.write(output_frame)
            
            # Mostrar
            if display:
                cv2.imshow('Parking Detection', output_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Progress
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                print(f"   Frame {frame_count}/{total_frames} "
                      f"({frame_count/total_frames*100:.1f}%) "
                      f"- {current_fps:.1f} FPS")
        
        # Cerrar recursos
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        # Calcular estadísticas finales
        total_time = time.time() - start_time
        stats['frames_processed'] = frame_count
        stats['total_time'] = total_time
        stats['avg_fps'] = frame_count / total_time if total_time > 0 else 0
        stats['avg_slots'] = slots_sum / frame_count if frame_count > 0 else 0
        stats['avg_occupied'] = occupied_sum / frame_count if frame_count > 0 else 0
        
        print(f"\n Procesamiento completado!")
        print(f"   Frames procesados: {stats['frames_processed']}")
        print(f"   Tiempo total: {stats['total_time']:.1f}s")
        print(f"   FPS promedio: {stats['avg_fps']:.1f}")
        print(f"   Slots promedio: {stats['avg_slots']:.1f}")
        print(f"   Ocupación promedio: {stats['avg_occupied']:.1f}")
        
        return stats
    
    def process_webcam(self, camera_id: int = 0, display: bool = True):
        """
        Procesa video desde webcam en tiempo real.
        
        Args:
            camera_id: ID de la cámara
            display: Mostrar video
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara: {camera_id}")
        
        print(f"\n Webcam iniciada (ID: {camera_id})")
        print("   Presiona 'q' para salir")
        
        fps_counter = 0
        fps_start = time.time()
        display_fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Procesar frame
            output_frame = self.process_frame(frame)
            
            # Calcular FPS
            fps_counter += 1
            if fps_counter >= 30:
                elapsed = time.time() - fps_start
                display_fps = fps_counter / elapsed
                fps_counter = 0
                fps_start = time.time()
            
            # Añadir FPS al display
            cv2.putText(output_frame, f"FPS: {display_fps:.1f}", 
                        (output_frame.shape[1] - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Mostrar
            if display:
                cv2.imshow('Parking Detection - Webcam', output_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Sistema de detección de estacionamiento",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--model", "-m",
        required=True,
        help="Ruta al modelo YOLO entrenado (.pt)"
    )
    
    parser.add_argument(
        "--video", "-v",
        help="Ruta al video de entrada"
    )
    
    parser.add_argument(
        "--webcam", "-w",
        type=int,
        default=None,
        help="ID de webcam (default: None)"
    )
    
    parser.add_argument(
        "--output", "-o",
        help="Ruta para guardar video procesado"
    )
    
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="Umbral de IoU para ocupación (default: 0.3)"
    )
    
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.5,
        help="Umbral de confianza (default: 0.5)"
    )
    
    parser.add_argument(
        "--method",
        choices=["iou", "contain", "center", "hybrid"],
        default="hybrid",
        help="Método de matching (default: hybrid)"
    )
    
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="No mostrar video en tiempo real"
    )
    
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Límite de frames a procesar"
    )
    
    args = parser.parse_args()
    
    # Validar argumentos
    if not args.video and args.webcam is None:
        parser.error("Debes especificar --video o --webcam")
    
    # Crear detector
    detector = ParkingDetector(
        model_path=args.model,
        iou_threshold=args.iou_threshold,
        conf_threshold=args.conf_threshold,
        matching_method=args.method
    )
    
    # Procesar
    if args.webcam is not None:
        detector.process_webcam(
            camera_id=args.webcam,
            display=not args.no_display
        )
    else:
        detector.process_video(
            video_path=args.video,
            output_path=args.output,
            display=not args.no_display,
            max_frames=args.max_frames
        )


if __name__ == "__main__":
    main()
