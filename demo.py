#!/usr/bin/env python3
"""
Demo Script - Simulación de Parking Detection
=============================================
Genera un video sintético de demostración para probar
el dashboard sin necesidad de un modelo entrenado.

Útil para:
- Probar que la interfaz funciona
- Demostrar el concepto
- Desarrollo y debugging
"""

import cv2
import numpy as np
import time
import random
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple
import argparse


@dataclass
class SimulatedSlot:
    """Slot de estacionamiento simulado."""
    x: int
    y: int
    width: int
    height: int
    is_occupied: bool = False
    car_entry_progress: float = 0.0  # 0-1 para animación
    
    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)
    
    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


class ParkingSimulator:
    """Simulador de estacionamiento para demos."""
    
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        rows: int = 2,
        cols: int = 6,
        initial_occupancy: float = 0.5
    ):
        self.width = width
        self.height = height
        self.rows = rows
        self.cols = cols
        
        # Colores
        self.COLOR_BACKGROUND = (40, 40, 45)
        self.COLOR_ROAD = (60, 60, 65)
        self.COLOR_LINES = (200, 200, 200)
        self.COLOR_FREE = (0, 200, 0)
        self.COLOR_OCCUPIED = (0, 0, 200)
        self.COLOR_CAR = (180, 100, 50)
        
        # Crear slots
        self.slots: List[SimulatedSlot] = []
        self._create_parking_layout()
        
        # Ocupación inicial
        for slot in self.slots:
            slot.is_occupied = random.random() < initial_occupancy
            if slot.is_occupied:
                slot.car_entry_progress = 1.0
        
        # Estado
        self.frame_count = 0
        self.event_cooldown = 0
        
    def _create_parking_layout(self):
        """Crea el layout del estacionamiento."""
        # Márgenes
        margin_x = 80
        margin_y = 150
        
        # Tamaño de slots
        slot_width = (self.width - 2 * margin_x) // self.cols
        slot_height = 120
        
        # Espacio entre filas (para el camino)
        row_gap = 180
        
        for row in range(self.rows):
            for col in range(self.cols):
                x = margin_x + col * slot_width
                y = margin_y + row * (slot_height + row_gap)
                
                self.slots.append(SimulatedSlot(
                    x=x + 5,
                    y=y,
                    width=slot_width - 10,
                    height=slot_height
                ))
    
    def _draw_background(self, frame: np.ndarray):
        """Dibuja el fondo del estacionamiento."""
        # Fondo
        frame[:] = self.COLOR_BACKGROUND
        
        # Área de estacionamiento
        cv2.rectangle(frame, (60, 130), (self.width - 60, self.height - 50),
                      self.COLOR_ROAD, -1)
        
        # Líneas de carril
        road_y = 130 + 120 + 90
        cv2.line(frame, (60, road_y), (self.width - 60, road_y),
                 self.COLOR_LINES, 2, cv2.LINE_AA)
        cv2.line(frame, (60, road_y + 2), (self.width - 60, road_y + 2),
                 (100, 100, 100), 1)
        
        # Flechas direccionales
        arrow_y = road_y + 45
        for x in range(150, self.width - 150, 200):
            pts = np.array([
                [x, arrow_y],
                [x + 30, arrow_y - 15],
                [x + 30, arrow_y + 15]
            ], np.int32)
            cv2.fillPoly(frame, [pts], (80, 80, 85))
    
    def _draw_slot(self, frame: np.ndarray, slot: SimulatedSlot, idx: int):
        """Dibuja un slot de estacionamiento."""
        x1, y1, x2, y2 = slot.bbox
        
        # Color según estado
        color = self.COLOR_OCCUPIED if slot.is_occupied else self.COLOR_FREE
        
        # Fondo semi-transparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        
        # Borde
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Líneas de separación
        cv2.line(frame, (x1, y1), (x1, y2), self.COLOR_LINES, 2)
        cv2.line(frame, (x2, y1), (x2, y2), self.COLOR_LINES, 2)
        
        # Número de slot
        text = f"P{idx + 1}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        text_x = x1 + (slot.width - text_size[0]) // 2
        text_y = y2 - 8
        cv2.putText(frame, text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_LINES, 1)
        
        # Dibujar carro si está ocupado
        if slot.is_occupied and slot.car_entry_progress > 0:
            self._draw_car(frame, slot)
    
    def _draw_car(self, frame: np.ndarray, slot: SimulatedSlot):
        """Dibuja un carro en el slot."""
        x1, y1, x2, y2 = slot.bbox
        
        # Tamaño del carro (80% del slot)
        car_margin_x = int(slot.width * 0.1)
        car_margin_y = int(slot.height * 0.15)
        
        # Animación de entrada
        progress = slot.car_entry_progress
        car_y_offset = int((1 - progress) * slot.height)
        
        car_x1 = x1 + car_margin_x
        car_y1 = y1 + car_margin_y + car_y_offset
        car_x2 = x2 - car_margin_x
        car_y2 = y2 - car_margin_y
        
        if car_y1 < car_y2:
            # Cuerpo del carro
            cv2.rectangle(frame, (car_x1, car_y1), (car_x2, car_y2),
                          self.COLOR_CAR, -1)
            
            # Ventanas
            win_y1 = car_y1 + int((car_y2 - car_y1) * 0.2)
            win_y2 = car_y1 + int((car_y2 - car_y1) * 0.5)
            cv2.rectangle(frame, (car_x1 + 8, win_y1), (car_x2 - 8, win_y2),
                          (60, 60, 60), -1)
            
            # Luces traseras
            if progress > 0.8:
                light_y = car_y2 - 10
                cv2.circle(frame, (car_x1 + 15, light_y), 5, (0, 0, 255), -1)
                cv2.circle(frame, (car_x2 - 15, light_y), 5, (0, 0, 255), -1)
    
    def _draw_info_panel(self, frame: np.ndarray):
        """Dibuja el panel de información."""
        # Panel superior
        cv2.rectangle(frame, (0, 0), (self.width, 100), (30, 30, 35), -1)
        
        # Título
        cv2.putText(frame, "PARKING DETECTION SYSTEM - DEMO", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        # Estadísticas
        total = len(self.slots)
        occupied = sum(1 for s in self.slots if s.is_occupied)
        free = total - occupied
        
        # Total
        cv2.putText(frame, f"TOTAL: {total}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        # Libres
        cv2.putText(frame, f"LIBRES: {free}", (180, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_FREE, 2)
        
        # Ocupados
        cv2.putText(frame, f"OCUPADOS: {occupied}", (350, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.COLOR_OCCUPIED, 2)
        
        # Barra de ocupación
        bar_x = 560
        bar_w = 200
        bar_h = 25
        bar_y = 55
        
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (60, 60, 60), -1)
        
        if total > 0:
            fill_w = int(bar_w * occupied / total)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                          self.COLOR_OCCUPIED, -1)
        
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (100, 100, 100), 1)
        
        # Porcentaje
        pct = (occupied / total * 100) if total > 0 else 0
        cv2.putText(frame, f"{pct:.0f}%", (bar_x + bar_w + 15, bar_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # FPS
        cv2.putText(frame, f"DEMO MODE", (self.width - 150, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 1)
        cv2.putText(frame, f"Frame: {self.frame_count}", (self.width - 150, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    def _simulate_events(self):
        """Simula eventos de entrada/salida de carros."""
        self.event_cooldown -= 1
        
        if self.event_cooldown <= 0:
            # Probabilidad de evento
            if random.random() < 0.02:  # 2% por frame
                # Elegir slot aleatorio
                slot = random.choice(self.slots)
                
                if slot.is_occupied:
                    # Carro sale
                    slot.is_occupied = False
                    slot.car_entry_progress = 0.0
                else:
                    # Carro entra
                    slot.is_occupied = True
                    slot.car_entry_progress = 0.0
                
                self.event_cooldown = 30  # Cooldown de 30 frames
        
        # Animar entrada de carros
        for slot in self.slots:
            if slot.is_occupied and slot.car_entry_progress < 1.0:
                slot.car_entry_progress = min(1.0, slot.car_entry_progress + 0.05)
    
    def generate_frame(self) -> np.ndarray:
        """Genera un frame del estacionamiento."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Simular eventos
        self._simulate_events()
        
        # Dibujar elementos
        self._draw_background(frame)
        
        for idx, slot in enumerate(self.slots):
            self._draw_slot(frame, slot, idx)
        
        self._draw_info_panel(frame)
        
        self.frame_count += 1
        
        return frame
    
    def run_demo(self, duration: int = 0, output_path: str = None):
        """
        Ejecuta la demo en vivo.
        
        Args:
            duration: Duración en segundos (0 = infinito)
            output_path: Ruta para guardar video (opcional)
        """
        print("🎬 Iniciando demo de Parking Detection...")
        print("   Presiona 'q' para salir")
        print("   Presiona 'r' para reiniciar ocupación")
        print("   Presiona '+'/'-' para ajustar velocidad de eventos")
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, 30, 
                                     (self.width, self.height))
            print(f"   Guardando en: {output_path}")
        
        start_time = time.time()
        frame_count = 0
        fps_start = time.time()
        fps = 0
        
        try:
            while True:
                # Verificar duración
                if duration > 0 and (time.time() - start_time) > duration:
                    break
                
                # Generar frame
                frame = self.generate_frame()
                
                # Añadir FPS real
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - fps_start)
                    fps_start = time.time()
                
                cv2.putText(frame, f"{fps:.0f} FPS", (self.width - 100, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
                
                # Guardar
                if writer:
                    writer.write(frame)
                
                # Mostrar
                cv2.imshow('Parking Demo', frame)
                
                # Controles
                key = cv2.waitKey(33) & 0xFF  # ~30 FPS
                
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    # Reiniciar ocupación
                    for slot in self.slots:
                        slot.is_occupied = random.random() < 0.5
                        slot.car_entry_progress = 1.0 if slot.is_occupied else 0.0
                    print("   🔄 Ocupación reiniciada")
                elif key == ord('+') or key == ord('='):
                    self.event_cooldown = max(0, self.event_cooldown - 10)
                    print("   ⚡ Eventos más frecuentes")
                elif key == ord('-'):
                    self.event_cooldown += 20
                    print("   🐢 Eventos menos frecuentes")
        
        finally:
            if writer:
                writer.release()
            cv2.destroyAllWindows()
        
        print(f"\n✅ Demo finalizada ({frame_count} frames)")


def main():
    parser = argparse.ArgumentParser(
        description="Demo de Parking Detection (simulación)"
    )
    parser.add_argument(
        '--width', type=int, default=1280,
        help='Ancho del video (default: 1280)'
    )
    parser.add_argument(
        '--height', type=int, default=720,
        help='Alto del video (default: 720)'
    )
    parser.add_argument(
        '--rows', type=int, default=2,
        help='Filas de estacionamiento (default: 2)'
    )
    parser.add_argument(
        '--cols', type=int, default=6,
        help='Columnas de estacionamiento (default: 6)'
    )
    parser.add_argument(
        '--occupancy', type=float, default=0.5,
        help='Ocupación inicial 0-1 (default: 0.5)'
    )
    parser.add_argument(
        '--duration', type=int, default=0,
        help='Duración en segundos, 0=infinito (default: 0)'
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help='Guardar video en archivo'
    )
    
    args = parser.parse_args()
    
    simulator = ParkingSimulator(
        width=args.width,
        height=args.height,
        rows=args.rows,
        cols=args.cols,
        initial_occupancy=args.occupancy
    )
    
    simulator.run_demo(
        duration=args.duration,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
