"""Demo processor for road marking detection without ML models."""

import cv2
import numpy as np
from pathlib import Path
import geopandas as gpd
from shapely.geometry import LineString, Polygon
import json

def simple_lane_detection(image):
    """Simple lane detection using edge detection and Hough lines."""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Hough line detection
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                           minLineLength=100, maxLineGap=50)
    
    detected_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Filter for roughly horizontal or lane-like lines
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 45 or abs(angle - 90) < 45 or abs(angle + 90) < 45:
                detected_lines.append([(float(x1), float(y1)), (float(x2), float(y2))])
    
    return detected_lines

def create_demo_vectors(lines, image_shape):
    """Create demo vector data from detected lines."""
    geometries = []
    attributes = []
    
    for i, line_coords in enumerate(lines):
        line = LineString(line_coords)
        geometries.append(line)
        
        # Assign demo attributes
        line_type = 'solid' if i % 2 == 0 else 'dashed'
        purpose = 'center' if i < len(lines) // 2 else 'edge'
        
        attributes.append({
            'class': f'lane_{purpose}_{line_type}',
            'type': line_type,
            'width': 0.15 if purpose == 'center' else 0.30,
            'purpose': 'divider' if purpose == 'center' else 'boundary',
            'confidence': 0.8
        })
    
    if geometries:
        gdf = gpd.GeoDataFrame(attributes, geometry=geometries)
        return gdf
    else:
        return gpd.GeoDataFrame()

def create_demo_overlay(image, lines):
    """Create visualization overlay."""
    overlay = image.copy()
    
    colors = {
        'center': (0, 255, 255),  # Yellow
        'edge': (255, 255, 255)   # White
    }
    
    for i, line_coords in enumerate(lines):
        color = colors['center'] if i < len(lines) // 2 else colors['edge']
        pt1 = (int(line_coords[0][0]), int(line_coords[0][1]))
        pt2 = (int(line_coords[1][0]), int(line_coords[1][1]))
        
        # Draw dashed or solid line
        if i % 2 == 1:  # Dashed
            draw_dashed_line(overlay, pt1, pt2, color, 3)
        else:  # Solid
            cv2.line(overlay, pt1, pt2, color, 3)
    
    # Blend with original
    result = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
    return result

def draw_dashed_line(img, pt1, pt2, color, thickness, dash_length=20):
    """Draw a dashed line."""
    dist = np.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
    dashes = int(dist // (dash_length * 2))
    
    if dashes == 0:
        cv2.line(img, pt1, pt2, color, thickness)
        return
    
    for i in range(dashes):
        start = i / dashes
        end = (i + 0.5) / dashes
        
        x1 = int(pt1[0] + start * (pt2[0] - pt1[0]))
        y1 = int(pt1[1] + start * (pt2[1] - pt1[1]))
        x2 = int(pt1[0] + end * (pt2[0] - pt1[0]))
        y2 = int(pt1[1] + end * (pt2[1] - pt1[1]))
        
        cv2.line(img, (x1, y1), (x2, y2), color, thickness)

def process_demo_image(input_path, output_dir):
    """Process road image with demo detection."""
    print(f"Processing demo image: {input_path}")
    
    # Read image
    image = cv2.imread(str(input_path))
    if image is None:
        print(f"Error: Could not read image {input_path}")
        return
    
    h, w = image.shape[:2]
    print(f"Image size: {w}x{h}")
    
    # Create output directories
    output_path = Path(output_dir)
    vectors_dir = output_path / "vectors"
    overlays_dir = output_path / "overlays"
    vectors_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = Path(input_path).stem
    
    # Simple lane detection
    print("Running simple lane detection...")
    lines = simple_lane_detection(image)
    print(f"Detected {len(lines)} potential lane markings")
    
    # Create vector data
    if lines:
        print("Creating vector geometries...")
        vectors_gdf = create_demo_vectors(lines, image.shape)
        
        # Save vectors
        vector_file = vectors_dir / f"{base_name}_demo_lanes.geojson"
        vectors_gdf.to_file(vector_file, driver='GeoJSON')
        print(f"Saved vectors to: {vector_file}")
        
        # Create overlay
        print("Creating visualization overlay...")
        overlay = create_demo_overlay(image, lines)
        overlay_file = overlays_dir / f"{base_name}_overlay.png"
        cv2.imwrite(str(overlay_file), overlay)
        print(f"Saved overlay to: {overlay_file}")
        
        # Print summary
        print(f"\nDemo Processing Complete!")
        print(f"- Detected features: {len(vectors_gdf)} lane markings")
        print(f"- Vector output: {vector_file}")
        print(f"- Overlay output: {overlay_file}")
        
        return {
            'vectors_count': len(vectors_gdf),
            'lines_detected': len(lines),
            'vector_file': str(vector_file),
            'overlay_file': str(overlay_file)
        }
    else:
        print("No lane markings detected with current parameters")
        return None

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python demo_processor.py <input_image> <output_dir>")
        sys.exit(1)
    
    result = process_demo_image(sys.argv[1], sys.argv[2])
    if result:
        print(f"Success: {result}")
    else:
        print("Processing failed")