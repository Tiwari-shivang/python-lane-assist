"""Advanced ML-based processor for road marking detection with arrow polygons."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point
import json
from typing import List, Dict, Tuple
import torch
import torch.nn.functional as F
from torchvision import transforms
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
from scipy import ndimage
from skimage import measure, morphology
import matplotlib.pyplot as plt


class MLRoadMarkingProcessor:
    """Advanced ML-based road marking processor with arrow polygon detection."""
    
    def __init__(self, device='auto'):
        """Initialize the ML processor."""
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Initializing ML Processor on device: {self.device}")
        
        # Initialize models
        self._init_segmentation_model()
        self._init_arrow_detection_model()
    
    def _init_segmentation_model(self):
        """Initialize segmentation model (using a general segmentation model)."""
        try:
            model_name = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
            self.seg_processor = AutoImageProcessor.from_pretrained(model_name)
            self.seg_model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
            self.seg_model.to(self.device)
            self.seg_model.eval()
            print("✅ Segmentation model loaded")
        except Exception as e:
            print(f"⚠️ Could not load SegFormer model: {e}")
            self.seg_processor = None
            self.seg_model = None
    
    def _init_arrow_detection_model(self):
        """Initialize arrow detection model."""
        try:
            # Use pre-trained YOLO for initial detection
            self.arrow_model = YOLO('yolov8m.pt')  # Medium model for good balance
            print("✅ Arrow detection model loaded")
        except Exception as e:
            print(f"⚠️ Could not load YOLO model: {e}")
            self.arrow_model = None
    
    def detect_road_regions(self, image):
        """Detect road regions using semantic segmentation."""
        if self.seg_model is None:
            # Fallback to simple road detection
            return self._simple_road_detection(image)
        
        # Preprocess image
        inputs = self.seg_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.seg_model(**inputs)
            logits = outputs.logits
        
        # Resize to original image size
        h, w = image.shape[:2]
        segmentation = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
        segmentation = segmentation.squeeze().cpu().numpy()
        
        # Get road class (class 0 in Cityscapes is road)
        road_mask = (np.argmax(segmentation, axis=0) == 0).astype(np.uint8)
        
        return road_mask
    
    def _simple_road_detection(self, image):
        """Simple road detection using color and texture analysis."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect dark regions (typical road surfaces)
        road_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        road_mask = 255 - road_mask  # Invert to get dark areas
        
        # Clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kernel)
        
        return road_mask
    
    def detect_lane_markings(self, image, road_mask):
        """Detect lane markings within road regions."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Detect white lines (lane markings)
        white_thresh = cv2.threshold(enhanced, 180, 255, cv2.THRESH_BINARY)[1]
        
        # Only keep markings within road areas
        lane_mask = cv2.bitwise_and(white_thresh, road_mask)
        
        # Clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)
        
        return lane_mask
    
    def detect_arrows_and_directions(self, image, road_mask):
        """Detect arrow markings and create directional polygons."""
        arrows_info = []
        
        if self.arrow_model is not None:
            # Use YOLO for initial detection
            results = self.arrow_model(image, conf=0.3, iou=0.5)
            
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    
                    for box, conf in zip(boxes, confs):
                        x1, y1, x2, y2 = map(int, box)
                        arrows_info.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': conf,
                            'center': [(x1 + x2) // 2, (y1 + y2) // 2]
                        })
        
        # Enhanced arrow detection using road markings
        enhanced_arrows = self._detect_arrows_by_shape(image, road_mask)
        arrows_info.extend(enhanced_arrows)
        
        # Create directional polygons
        direction_polygons = self._create_direction_polygons(image, arrows_info, road_mask)
        
        return arrows_info, direction_polygons
    
    def _detect_arrows_by_shape(self, image, road_mask):
        """Detect arrows by analyzing shapes in road markings."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect white markings
        white_thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)[1]
        markings = cv2.bitwise_and(white_thresh, road_mask)
        
        # Find contours
        contours, _ = cv2.findContours(markings, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        arrows = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by size (arrows are typically medium-sized)
            if 500 < area < 5000:
                # Analyze shape characteristics
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                
                # Arrow-like shapes have specific convexity ratio
                if area / hull_area > 0.6:
                    # Get bounding rectangle
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)
                    x1, y1 = np.min(box, axis=0).astype(int)
                    x2, y2 = np.max(box, axis=0).astype(int)
                    
                    # Calculate direction based on shape orientation
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    angle = rect[2]
                    
                    arrows.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': 0.7,
                        'center': center,
                        'angle': angle,
                        'contour': contour
                    })
        
        return arrows
    
    def _create_direction_polygons(self, image, arrows_info, road_mask):
        """Create polygons representing traffic directions and lanes."""
        h, w = image.shape[:2]
        direction_polygons = []
        
        # Analyze road structure
        road_regions = self._analyze_road_structure(road_mask)
        
        for region in road_regions:
            # Create polygon for each traffic direction area
            if region['type'] == 'main_road':
                polygon = self._create_main_road_polygon(region, arrows_info)
                if polygon:
                    direction_polygons.append({
                        'polygon': polygon,
                        'type': 'straight',
                        'direction': 'forward',
                        'confidence': 0.8
                    })
            
            elif region['type'] == 'turn_area':
                polygon = self._create_turn_polygon(region, arrows_info)
                if polygon:
                    direction_polygons.append({
                        'polygon': polygon,
                        'type': 'turn',
                        'direction': region.get('turn_direction', 'unknown'),
                        'confidence': 0.7
                    })
        
        # Add polygons around detected arrows
        for arrow in arrows_info:
            arrow_polygon = self._create_arrow_polygon(arrow, image.shape)
            if arrow_polygon:
                direction_polygons.append({
                    'polygon': arrow_polygon,
                    'type': 'arrow_marking',
                    'direction': self._determine_arrow_direction(arrow),
                    'confidence': arrow['confidence']
                })
        
        return direction_polygons
    
    def _analyze_road_structure(self, road_mask):
        """Analyze road structure to identify different regions."""
        # Find connected components in road mask
        labeled = measure.label(road_mask)
        regions = measure.regionprops(labeled)
        
        road_regions = []
        for region in regions:
            if region.area > 10000:  # Filter small regions
                bbox = region.bbox  # (min_row, min_col, max_row, max_col)
                
                # Analyze shape to determine region type
                aspect_ratio = (bbox[3] - bbox[1]) / (bbox[2] - bbox[0])
                
                if aspect_ratio > 3:  # Long horizontal region
                    road_type = 'main_road'
                elif aspect_ratio < 0.5:  # Tall vertical region
                    road_type = 'main_road'
                else:  # Square-ish region, likely intersection
                    road_type = 'turn_area'
                
                road_regions.append({
                    'type': road_type,
                    'bbox': bbox,
                    'area': region.area,
                    'centroid': region.centroid
                })
        
        return road_regions
    
    def _create_main_road_polygon(self, region, arrows_info):
        """Create polygon for main road lanes."""
        bbox = region['bbox']
        
        # Create rectangle with some padding
        padding = 20
        coords = [
            [bbox[1] - padding, bbox[0] - padding],  # top-left
            [bbox[3] + padding, bbox[0] - padding],  # top-right
            [bbox[3] + padding, bbox[2] + padding],  # bottom-right
            [bbox[1] - padding, bbox[2] + padding],  # bottom-left
            [bbox[1] - padding, bbox[0] - padding]   # close polygon
        ]
        
        return Polygon(coords)
    
    def _create_turn_polygon(self, region, arrows_info):
        """Create polygon for turn areas."""
        bbox = region['bbox']
        centroid = region['centroid']
        
        # Create a more complex polygon for turn areas
        # This could be enhanced with actual lane boundary detection
        width = bbox[3] - bbox[1]
        height = bbox[2] - bbox[0]
        
        # Create an L-shaped or curved polygon for turns
        cx, cy = centroid[1], centroid[0]  # Note: regionprops uses (row, col)
        
        coords = [
            [cx - width//3, cy - height//3],
            [cx + width//3, cy - height//3],
            [cx + width//3, cy + height//4],
            [cx + width//4, cy + height//3],
            [cx - width//4, cy + height//3],
            [cx - width//3, cy + height//4],
            [cx - width//3, cy - height//3]
        ]
        
        return Polygon(coords)
    
    def _create_arrow_polygon(self, arrow, image_shape):
        """Create polygon around arrow marking."""
        bbox = arrow['bbox']
        x1, y1, x2, y2 = bbox
        
        # Expand bbox slightly
        padding = 10
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image_shape[1], x2 + padding)
        y2 = min(image_shape[0], y2 + padding)
        
        coords = [
            [x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]
        ]
        
        return Polygon(coords)
    
    def _determine_arrow_direction(self, arrow):
        """Determine direction of arrow based on its properties."""
        if 'angle' in arrow:
            angle = arrow['angle']
            if -45 <= angle <= 45:
                return 'right'
            elif 45 < angle <= 135:
                return 'straight'
            elif -135 <= angle < -45:
                return 'straight'
            else:
                return 'left'
        return 'unknown'
    
    def create_enhanced_visualization(self, image, direction_polygons, arrows_info):
        """Create visualization with direction polygons like the reference image."""
        overlay = image.copy()
        
        # Draw direction polygons with red color (like reference image)
        polygon_color = (0, 0, 255)  # Red in BGR
        
        for dir_poly in direction_polygons:
            polygon = dir_poly['polygon']
            
            # Convert shapely polygon to OpenCV format
            if polygon.exterior:
                coords = np.array(polygon.exterior.coords, dtype=np.int32)
                
                # Draw filled polygon with transparency
                filled_overlay = overlay.copy()
                cv2.fillPoly(filled_overlay, [coords], polygon_color)
                overlay = cv2.addWeighted(overlay, 0.8, filled_overlay, 0.2, 0)
                
                # Draw polygon outline
                cv2.polylines(overlay, [coords], True, polygon_color, 3)
        
        # Draw arrow centers
        for arrow in arrows_info:
            center = arrow['center']
            cv2.circle(overlay, tuple(center), 8, (0, 255, 0), -1)  # Green dot
        
        return overlay
    
    def process_image(self, input_path, output_dir):
        """Process image with full ML pipeline."""
        print(f"🔥 Processing with ML models: {input_path}")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            print(f"❌ Error: Could not read image {input_path}")
            return None
        
        h, w = image.shape[:2]
        print(f"📐 Image size: {w}x{h}")
        
        # Create output directories
        output_path = Path(output_dir)
        vectors_dir = output_path / "vectors"
        overlays_dir = output_path / "overlays"
        vectors_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = Path(input_path).stem
        
        # Step 1: Detect road regions
        print("🛣️  Detecting road regions...")
        road_mask = self.detect_road_regions(image)
        
        # Step 2: Detect lane markings
        print("🎯 Detecting lane markings...")
        lane_mask = self.detect_lane_markings(image, road_mask)
        
        # Step 3: Detect arrows and create direction polygons
        print("🏹 Detecting arrows and creating direction polygons...")
        arrows_info, direction_polygons = self.detect_arrows_and_directions(image, road_mask)
        
        print(f"✅ Found {len(arrows_info)} arrows and {len(direction_polygons)} direction polygons")
        
        # Step 4: Create vector data
        if direction_polygons:
            geometries = []
            attributes = []
            
            for i, dir_poly in enumerate(direction_polygons):
                geometries.append(dir_poly['polygon'])
                attributes.append({
                    'id': i,
                    'type': dir_poly['type'],
                    'direction': dir_poly['direction'],
                    'confidence': dir_poly['confidence']
                })
            
            # Create GeoDataFrame
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            
            # Save vectors
            vector_file = vectors_dir / f"{base_name}_ml_directions.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Saved direction vectors: {vector_file}")
        
        # Step 5: Create enhanced visualization
        print("🎨 Creating enhanced visualization...")
        visualization = self.create_enhanced_visualization(image, direction_polygons, arrows_info)
        
        overlay_file = overlays_dir / f"{base_name}_ml_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Saved ML overlay: {overlay_file}")
        
        # Return results
        return {
            'arrows_detected': len(arrows_info),
            'direction_polygons': len(direction_polygons),
            'vector_file': str(vector_file) if direction_polygons else None,
            'overlay_file': str(overlay_file)
        }


def main():
    """Main function to process road image with ML models."""
    processor = MLRoadMarkingProcessor()
    
    input_path = "data/raw/image_road_req.png"
    output_dir = "data/outputs"
    
    result = processor.process_image(input_path, output_dir)
    
    if result:
        print(f"\n🎉 ML Processing Complete!")
        print(f"📊 Results: {result}")
    else:
        print("❌ Processing failed")


if __name__ == "__main__":
    main()