"""Driver Pathway Analyzer - Analyzes arrows like a driver and creates driving pathways."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon


class DriverPathwayAnalyzer:
    """Analyze road like a driver - detect arrows and create driving pathways."""
    
    def __init__(self):
        print("🚗 Initializing Driver Pathway Analyzer")
        print("👁️  Analyzing road from driver perspective...")
        
        # Initialize YOLO for arrow detection
        self.yolo_model = self._init_yolo()
        
    def _init_yolo(self):
        """Initialize YOLO for arrow detection."""
        try:
            from ultralytics import YOLO
            return YOLO('yolov8m.pt')
        except:
            return None
    
    def extract_road_surface_only(self, image):
        """Extract only the road surface, excluding grass/dirt areas."""
        print("🛣️  Extracting road surface only...")
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Road surface detection - roads are dark gray, not white or very dark
        road_mask = cv2.inRange(gray, 45, 135)
        
        # Remove very bright areas (not road)
        bright_mask = cv2.inRange(gray, 180, 255)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(bright_mask))
        
        # Remove very dark areas (shadows, not actual road)
        very_dark = cv2.inRange(gray, 0, 30)
        road_mask = cv2.bitwise_and(road_mask, cv2.bitwise_not(very_dark))
        
        # Clean up - connect road segments
        kernel = np.ones((8,8), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Remove small fragments
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        
        return road_mask
    
    def detect_and_analyze_arrows(self, image, road_mask):
        """Detect arrows on road and analyze their meanings like a driver."""
        print("🏹 Detecting and analyzing arrow markings...")
        
        arrows = []
        
        # Method 1: YOLO detection
        if self.yolo_model:
            try:
                results = self.yolo_model(image, verbose=False)
                # Extract arrow detections if any
            except:
                pass
        
        # Method 2: Computer vision arrow detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Look for white arrow markings on road surface
        white_markings = cv2.inRange(gray, 160, 255)
        
        # Only consider markings that are on road surface
        road_arrows = cv2.bitwise_and(white_markings, road_mask)
        
        # Find arrow-like contours
        contours, _ = cv2.findContours(road_arrows, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 200 < area < 3000:  # Arrow-sized areas
                
                # Get contour properties
                moments = cv2.moments(contour)
                if moments['m00'] != 0:
                    cx = int(moments['m10'] / moments['m00'])
                    cy = int(moments['m01'] / moments['m00'])
                    
                    # Analyze arrow shape to determine direction
                    rect = cv2.minAreaRect(contour)
                    (center_x, center_y), (width, height), angle = rect
                    
                    # Determine arrow direction based on shape analysis
                    direction = self._analyze_arrow_direction(contour, angle, width, height)
                    
                    arrows.append({
                        'center': (cx, cy),
                        'direction': direction,
                        'contour': contour,
                        'area': area,
                        'angle': angle
                    })
        
        print(f"   Found {len(arrows)} arrow markings")
        
        # Analyze arrow meanings
        analyzed_arrows = []
        for arrow in arrows:
            meaning = self._interpret_arrow_meaning(arrow)
            analyzed_arrows.append({
                **arrow,
                'meaning': meaning,
                'pathway_type': self._get_pathway_type(meaning)
            })
        
        return analyzed_arrows
    
    def _analyze_arrow_direction(self, contour, angle, width, height):
        """Analyze arrow contour to determine its direction."""
        
        # Simple heuristics based on shape
        if width > height * 1.5:  # Wide arrow
            if -30 < angle < 30:
                return "straight"
            elif angle < -30:
                return "right_turn"  
            else:
                return "left_turn"
        else:  # More square or tall
            if abs(angle) > 60:
                return "turn"
            else:
                return "straight"
    
    def _interpret_arrow_meaning(self, arrow):
        """Interpret arrow meaning like a driver would."""
        direction = arrow['direction']
        
        if direction == "straight":
            return "continue_straight"
        elif direction == "left_turn":
            return "turn_left"
        elif direction == "right_turn": 
            return "turn_right"
        else:
            return "multiple_directions"
    
    def _get_pathway_type(self, meaning):
        """Get the type of driving pathway for this arrow."""
        pathway_types = {
            "continue_straight": "through_lane",
            "turn_left": "left_turn_lane",
            "turn_right": "right_turn_lane", 
            "multiple_directions": "mixed_lane"
        }
        return pathway_types.get(meaning, "general_lane")
    
    def create_driving_pathways(self, image, road_mask, arrows):
        """Create driving pathways based on arrow analysis."""
        print("🛣️  Creating driving pathways based on arrows...")
        
        h, w = road_mask.shape
        pathways = []
        
        # If no arrows detected, create basic lane pathways
        if not arrows:
            print("   No arrows found, creating basic lane analysis...")
            return self._create_basic_lane_pathways(road_mask)
        
        # Create pathways for each arrow
        for i, arrow in enumerate(arrows):
            cx, cy = arrow['center']
            meaning = arrow['meaning']
            
            # Create pathway polygon around arrow based on its meaning
            pathway = self._create_pathway_for_arrow(arrow, road_mask, h, w)
            
            if pathway:
                pathways.append({
                    'polygon_points': pathway,
                    'type': arrow['pathway_type'],
                    'direction': meaning,
                    'arrow_center': (cx, cy),
                    'id': i
                })
        
        # Add connecting pathways between arrows
        connecting_paths = self._create_connecting_pathways(arrows, road_mask, h, w)
        pathways.extend(connecting_paths)
        
        print(f"   Created {len(pathways)} driving pathways")
        return pathways
    
    def _create_pathway_for_arrow(self, arrow, road_mask, h, w):
        """Create a driving pathway polygon around an arrow."""
        cx, cy = arrow['center']
        meaning = arrow['meaning']
        
        # Define pathway based on arrow meaning
        if meaning == "continue_straight":
            # Create straight lane pathway
            lane_width = 80
            lane_length = 200
            
            points = [
                (cx - lane_width//2, cy - lane_length//2),
                (cx + lane_width//2, cy - lane_length//2), 
                (cx + lane_width//2, cy + lane_length//2),
                (cx - lane_width//2, cy + lane_length//2)
            ]
            
        elif meaning == "turn_left":
            # Create left turn pathway (curved)
            points = self._create_curved_pathway(cx, cy, "left", road_mask)
            
        elif meaning == "turn_right":
            # Create right turn pathway (curved)
            points = self._create_curved_pathway(cx, cy, "right", road_mask)
            
        else:
            # Default rectangular pathway
            lane_width = 70
            lane_length = 150
            points = [
                (cx - lane_width//2, cy - lane_length//2),
                (cx + lane_width//2, cy - lane_length//2),
                (cx + lane_width//2, cy + lane_length//2), 
                (cx - lane_width//2, cy + lane_length//2)
            ]
        
        # Ensure all points are within image bounds and on road
        valid_points = []
        for x, y in points:
            x = max(0, min(w-1, int(x)))
            y = max(0, min(h-1, int(y)))
            
            # Only include points that are on road surface
            if road_mask[y, x] > 0:
                valid_points.append((x, y))
        
        return valid_points if len(valid_points) >= 3 else None
    
    def _create_curved_pathway(self, cx, cy, direction, road_mask):
        """Create curved pathway for turn arrows."""
        points = []
        
        # Create curved path
        if direction == "left":
            # Left turn curve
            for angle in np.linspace(0, np.pi/2, 10):
                x = cx - int(60 * np.cos(angle))
                y = cy - int(60 * np.sin(angle))
                points.append((x, y))
            
            # Add outer curve
            for angle in np.linspace(np.pi/2, 0, 10):
                x = cx - int(120 * np.cos(angle)) 
                y = cy - int(120 * np.sin(angle))
                points.append((x, y))
                
        else:  # right turn
            # Right turn curve  
            for angle in np.linspace(0, np.pi/2, 10):
                x = cx + int(60 * np.cos(angle))
                y = cy - int(60 * np.sin(angle))
                points.append((x, y))
            
            # Add outer curve
            for angle in np.linspace(np.pi/2, 0, 10):
                x = cx + int(120 * np.cos(angle))
                y = cy - int(120 * np.sin(angle))  
                points.append((x, y))
        
        return points
    
    def _create_basic_lane_pathways(self, road_mask):
        """Create basic lane pathways when no arrows are detected."""
        h, w = road_mask.shape
        pathways = []
        
        # Find main road areas and create basic lanes
        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if cv2.contourArea(contour) > 10000:  # Significant road area
                
                # Get bounding rectangle
                x, y, width, height = cv2.boundingRect(contour)
                
                # Create 2-3 basic lanes within this road area
                if width > height:  # Horizontal road
                    num_lanes = min(3, height // 60)
                    lane_height = height // max(1, num_lanes)
                    
                    for i in range(num_lanes):
                        lane_y = y + i * lane_height
                        points = [
                            (x, lane_y),
                            (x + width, lane_y),
                            (x + width, lane_y + lane_height),
                            (x, lane_y + lane_height)
                        ]
                        
                        pathways.append({
                            'polygon_points': points,
                            'type': 'basic_lane',
                            'direction': 'horizontal',
                            'arrow_center': None,
                            'id': len(pathways)
                        })
        
        return pathways
    
    def _create_connecting_pathways(self, arrows, road_mask, h, w):
        """Create pathways connecting different arrows."""
        # For now, return empty - can be enhanced later
        return []
    
    def create_boundary_visualization(self, image, pathways):
        """Create visualization showing only pathway boundaries (no fill)."""
        print("🎨 Creating boundary-only visualization...")
        
        result = image.copy()
        
        for pathway in pathways:
            points = pathway['polygon_points']
            
            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32)
                
                # Draw only boundaries - thick red lines, no fill
                cv2.polylines(result, [pts], True, (0, 0, 255), 3)  # Red boundaries
                
                # Add small label for pathway type
                if 'arrow_center' in pathway and pathway['arrow_center']:
                    cx, cy = pathway['arrow_center']
                    pathway_type = pathway['type'][:4]  # First 4 chars
                    cv2.putText(result, pathway_type, (cx-20, cy), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        return result
    
    def process_driver_analysis(self, input_path, output_dir):
        """Process image with driver-perspective pathway analysis."""
        print(f"🚗 Processing Driver Pathway Analysis: {input_path}")
        
        # Load image
        image = cv2.imread(str(input_path))
        if image is None:
            print("❌ Could not read image")
            return None
        
        h, w = image.shape[:2]
        print(f"📐 Image: {w}×{h}")
        
        # Create output directories
        output_path = Path(output_dir)
        vectors_dir = output_path / "vectors"
        overlays_dir = output_path / "overlays"
        vectors_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Extract road surface only
        road_mask = self.extract_road_surface_only(image)
        
        # Step 2: Detect and analyze arrows
        arrows = self.detect_and_analyze_arrows(image, road_mask)
        
        # Step 3: Create driving pathways based on arrows
        pathways = self.create_driving_pathways(image, road_mask, arrows)
        
        if not pathways:
            print("❌ No pathways created")
            return None
        
        # Step 4: Save vector data
        base_name = Path(input_path).stem
        
        geometries = []
        attributes = []
        
        for pathway in pathways:
            try:
                polygon = Polygon(pathway['polygon_points'])
                if polygon.is_valid and polygon.area > 500:
                    geometries.append(polygon)
                    attributes.append({
                        'id': pathway['id'],
                        'type': pathway['type'],
                        'direction': pathway['direction'],
                        'area': polygon.area,
                        'method': 'driver_pathway_analysis'
                    })
            except:
                continue
        
        if geometries:
            gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
            vector_file = vectors_dir / f"{base_name}_driver_pathways.geojson"
            gdf.to_file(vector_file, driver='GeoJSON')
            print(f"💾 Vectors: {vector_file}")
        else:
            vector_file = None
        
        # Step 5: Create boundary visualization
        visualization = self.create_boundary_visualization(image, pathways)
        overlay_file = overlays_dir / f"{base_name}_driver_pathways_overlay.png"
        cv2.imwrite(str(overlay_file), visualization)
        print(f"🖼️  Overlay: {overlay_file}")
        
        return {
            'pathways': len(pathways),
            'valid_polygons': len(geometries),
            'arrows_detected': len(arrows),
            'pathway_types': list(set([p['type'] for p in pathways])),
            'vector_file': str(vector_file) if vector_file else None,
            'overlay_file': str(overlay_file)
        }


def main():
    analyzer = DriverPathwayAnalyzer()
    
    result = analyzer.process_driver_analysis("data/raw/image.png", "data/outputs")
    
    if result:
        print("\\n🎉 Driver Pathway Analysis Complete!")
        print("📊 Results:")
        for key, value in result.items():
            print(f"   - {key}: {value}")
        print("\\n🚗 Created driving pathways based on arrow analysis!")
    else:
        print("❌ Failed")


if __name__ == "__main__":
    main()