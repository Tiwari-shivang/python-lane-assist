"""YOLOv8 instance segmentation for arrow detection."""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
from pathlib import Path

try:
    import torch
    from ultralytics import YOLO
except ImportError:
    torch = None
    YOLO = None


class ArrowDetector:
    """YOLOv8-seg model for arrow instance segmentation."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = 'cuda' if torch and torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize YOLO arrow detector.
        
        Args:
            model_path: Path to trained YOLO weights
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            device: Device for inference
        """
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        if YOLO is None:
            print("Warning: YOLO/torch not available. Arrow detection disabled.")
            self.model = None
        elif model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
        else:
            self.model = YOLO('yolov8m-seg.pt')
        
        self.class_names = [
            'arrow_left',
            'arrow_right',
            'arrow_straight',
            'arrow_u'
        ]
        
        self.class_map = {name: i for i, name in enumerate(self.class_names)}
    
    def compute_heading(self, mask: np.ndarray) -> float:
        """
        Compute arrow heading using PCA on mask points.
        
        Args:
            mask: Binary mask of arrow
            
        Returns:
            heading: Angle in degrees (0-360)
        """
        points = np.column_stack(np.where(mask > 0))
        
        if len(points) < 10:
            return 0.0
        
        mean = points.mean(axis=0)
        points_centered = points - mean
        
        cov_matrix = np.cov(points_centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        
        primary_axis = eigenvectors[:, np.argmax(eigenvalues)]
        
        angle = np.arctan2(primary_axis[1], primary_axis[0])
        heading = np.degrees(angle) % 360
        
        return heading
    
    def refine_arrow_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Refine arrow mask using morphological operations.
        
        Args:
            mask: Raw arrow mask
            
        Returns:
            refined: Refined mask
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            refined = np.zeros_like(refined)
            cv2.drawContours(refined, [largest], -1, 255, -1)
        
        return refined
    
    def predict(
        self,
        image: np.ndarray,
        imgsz: int = 1024
    ) -> List[Dict]:
        """
        Detect arrows in image.
        
        Args:
            image: BGR image
            imgsz: Image size for inference
            
        Returns:
            arrows: List of arrow detections
        """
        if self.model is None:
            return []
            
        results = self.model(
            image,
            imgsz=imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device
        )
        
        arrows = []
        
        for result in results:
            if result.masks is None:
                continue
            
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
            
            for i in range(len(masks)):
                if classes[i] >= len(self.class_names):
                    continue
                
                mask = masks[i]
                
                h, w = image.shape[:2]
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0.5).astype(np.uint8) * 255
                
                mask = self.refine_arrow_mask(mask)
                
                heading = self.compute_heading(mask)
                
                moments = cv2.moments(mask)
                if moments['m00'] > 0:
                    cx = moments['m10'] / moments['m00']
                    cy = moments['m01'] / moments['m00']
                else:
                    x1, y1, x2, y2 = boxes[i]
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                
                arrow = {
                    'type': self.class_names[classes[i]],
                    'confidence': float(scores[i]),
                    'bbox': boxes[i].tolist(),
                    'center': [float(cx), float(cy)],
                    'heading': float(heading),
                    'mask': mask,
                    'area': float(np.sum(mask > 0))
                }
                
                arrows.append(arrow)
        
        arrows = self.filter_duplicates(arrows)
        
        return arrows
    
    def filter_duplicates(
        self,
        arrows: List[Dict],
        distance_threshold: float = 30.0
    ) -> List[Dict]:
        """
        Remove duplicate arrow detections.
        
        Args:
            arrows: List of arrow detections
            distance_threshold: Min distance between arrows
            
        Returns:
            filtered: Filtered arrow list
        """
        if len(arrows) <= 1:
            return arrows
        
        arrows = sorted(arrows, key=lambda x: x['confidence'], reverse=True)
        
        filtered = []
        for arrow in arrows:
            is_duplicate = False
            cx1, cy1 = arrow['center']
            
            for existing in filtered:
                cx2, cy2 = existing['center']
                distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                
                if distance < distance_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(arrow)
        
        return filtered
    
    def visualize(
        self,
        image: np.ndarray,
        arrows: List[Dict],
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Visualize arrow detections on image.
        
        Args:
            image: Original image
            arrows: Arrow detections
            output_path: Optional path to save visualization
            
        Returns:
            vis: Visualization image
        """
        vis = image.copy()
        
        colors = {
            'arrow_left': (0, 255, 0),
            'arrow_right': (255, 0, 0),
            'arrow_straight': (0, 0, 255),
            'arrow_u': (255, 255, 0)
        }
        
        for arrow in arrows:
            mask = arrow['mask']
            color = colors.get(arrow['type'], (255, 255, 255))
            
            overlay = vis.copy()
            overlay[mask > 0] = color
            vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)
            
            cx, cy = arrow['center']
            cx, cy = int(cx), int(cy)
            
            heading_rad = np.radians(arrow['heading'])
            arrow_length = 50
            ex = int(cx + arrow_length * np.cos(heading_rad))
            ey = int(cy + arrow_length * np.sin(heading_rad))
            
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 2, tipLength=0.3)
            
            cv2.circle(vis, (cx, cy), 5, color, -1)
            
            label = f"{arrow['type']} ({arrow['confidence']:.2f})"
            cv2.putText(vis, label, (cx - 50, cy - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        if output_path:
            cv2.imwrite(output_path, vis)
        
        return vis