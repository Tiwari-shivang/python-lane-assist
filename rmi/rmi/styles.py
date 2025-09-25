"""Styling and visualization utilities for road markings."""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from shapely.geometry import LineString, Polygon, Point
import geopandas as gpd


def get_color_scheme() -> Dict[str, Tuple[int, int, int]]:
    """
    Get default color scheme for road marking classes.
    
    Returns:
        colors: Dict mapping class names to BGR colors
    """
    return {
        'lane_center_dashed': (0, 255, 255),    # Yellow
        'lane_center_solid': (0, 255, 255),     # Yellow
        'lane_edge_solid': (255, 255, 255),     # White
        'stop_bar': (255, 255, 255),            # White
        'crosswalk': (255, 255, 255),           # White
        'hatched': (255, 200, 0),               # Cyan
        'arrow': (0, 255, 0),                   # Green
        'intersection': (128, 128, 255)         # Light red
    }


def draw_dashed_line(
    img: np.ndarray,
    points: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 20,
    gap_length: int = 10
) -> np.ndarray:
    """
    Draw dashed line on image.
    
    Args:
        img: Image to draw on
        points: Line points (N, 2)
        color: BGR color
        thickness: Line thickness
        dash_length: Dash length in pixels
        gap_length: Gap length in pixels
        
    Returns:
        img: Image with dashed line
    """
    if len(points) < 2:
        return img
    
    total_length = 0
    segments = []
    
    for i in range(len(points) - 1):
        p1 = points[i]
        p2 = points[i + 1]
        segment_length = np.linalg.norm(p2 - p1)
        segments.append((p1, p2, segment_length))
        total_length += segment_length
    
    current_pos = 0
    is_dash = True
    pattern_length = dash_length + gap_length
    
    for p1, p2, seg_len in segments:
        segment_start = current_pos
        segment_end = current_pos + seg_len
        
        while current_pos < segment_end:
            if is_dash:
                dash_end = min(current_pos + dash_length, segment_end)
                
                t1 = (current_pos - segment_start) / seg_len if seg_len > 0 else 0
                t2 = (dash_end - segment_start) / seg_len if seg_len > 0 else 1
                
                t1 = max(0, min(1, t1))
                t2 = max(0, min(1, t2))
                
                if t2 > t1:
                    start_pt = p1 + t1 * (p2 - p1)
                    end_pt = p1 + t2 * (p2 - p1)
                    
                    cv2.line(img, 
                            tuple(start_pt.astype(int)), 
                            tuple(end_pt.astype(int)), 
                            color, thickness)
                
                current_pos = dash_end
            else:
                current_pos += gap_length
            
            is_dash = not is_dash
        
        current_pos = segment_end
    
    return img


def draw_solid_line(
    img: np.ndarray,
    points: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 2
) -> np.ndarray:
    """
    Draw solid line on image.
    
    Args:
        img: Image to draw on
        points: Line points (N, 2)
        color: BGR color
        thickness: Line thickness
        
    Returns:
        img: Image with solid line
    """
    if len(points) < 2:
        return img
    
    points = points.astype(int)
    for i in range(len(points) - 1):
        cv2.line(img, tuple(points[i]), tuple(points[i + 1]), color, thickness)
    
    return img


def draw_arrow_glyph(
    img: np.ndarray,
    center: Tuple[int, int],
    heading: float,
    arrow_type: str,
    size: int = 30,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draw arrow glyph at location.
    
    Args:
        img: Image to draw on
        center: Arrow center position
        heading: Arrow heading in degrees
        arrow_type: Type of arrow (left, right, straight, u)
        size: Arrow size
        color: Arrow color
        thickness: Line thickness
        
    Returns:
        img: Image with arrow
    """
    cx, cy = center
    
    canvas = np.zeros((size * 2, size * 2, 3), dtype=np.uint8)
    canvas_center = (size, size)
    
    if arrow_type == 'straight':
        tip = (size, int(size * 0.3))
        base = (size, int(size * 1.7))
        left_wing = (int(size * 0.7), int(size * 0.6))
        right_wing = (int(size * 1.3), int(size * 0.6))
        
        cv2.line(canvas, base, tip, color, thickness)
        cv2.line(canvas, tip, left_wing, color, thickness)
        cv2.line(canvas, tip, right_wing, color, thickness)
        
    elif arrow_type == 'left':
        start = (int(size * 1.5), int(size * 1.5))
        mid = (size, size)
        end = (int(size * 0.5), int(size * 0.5))
        
        pts = np.array([start, mid, end], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, color, thickness)
        
        cv2.line(canvas, end, (int(size * 0.7), int(size * 0.3)), color, thickness)
        cv2.line(canvas, end, (int(size * 0.3), int(size * 0.7)), color, thickness)
        
    elif arrow_type == 'right':
        start = (int(size * 0.5), int(size * 1.5))
        mid = (size, size)
        end = (int(size * 1.5), int(size * 0.5))
        
        pts = np.array([start, mid, end], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, color, thickness)
        
        cv2.line(canvas, end, (int(size * 1.3), int(size * 0.3)), color, thickness)
        cv2.line(canvas, end, (int(size * 1.7), int(size * 0.7)), color, thickness)
        
    elif arrow_type == 'u':
        center_pt = (size, int(size * 1.2))
        radius = int(size * 0.5)
        
        cv2.ellipse(canvas, center_pt, (radius, radius), 0, 0, 180, color, thickness)
        
        left_tip = (int(size * 0.5), int(size * 1.2))
        right_tip = (int(size * 1.5), int(size * 1.2))
        
        cv2.line(canvas, left_tip, (int(size * 0.3), int(size * 1.0)), color, thickness)
        cv2.line(canvas, left_tip, (int(size * 0.7), int(size * 1.0)), color, thickness)
    
    M = cv2.getRotationMatrix2D(canvas_center, -heading, 1.0)
    rotated = cv2.warpAffine(canvas, M, (size * 2, size * 2))
    
    y1 = max(0, cy - size)
    y2 = min(img.shape[0], cy + size)
    x1 = max(0, cx - size)
    x2 = min(img.shape[1], cx + size)
    
    if y2 > y1 and x2 > x1:
        roi = img[y1:y2, x1:x2]
        
        ry1 = size - (cy - y1)
        ry2 = size + (y2 - cy)
        rx1 = size - (cx - x1)
        rx2 = size + (x2 - cx)
        
        arrow_roi = rotated[ry1:ry2, rx1:rx2]
        
        if roi.shape == arrow_roi.shape:
            mask = cv2.cvtColor(arrow_roi, cv2.COLOR_BGR2GRAY) > 0
            roi[mask] = arrow_roi[mask]
    
    return img


def create_overlay(
    original_img: np.ndarray,
    vectors: Dict[str, gpd.GeoDataFrame],
    arrows: Optional[List[Dict]] = None,
    transform: Optional[np.ndarray] = None,
    alpha: float = 0.7
) -> np.ndarray:
    """
    Create visual overlay on original image.
    
    Args:
        original_img: Original image
        vectors: Dict of vector layers
        arrows: Optional arrow detections
        transform: Optional coordinate transform
        alpha: Overlay transparency
        
    Returns:
        overlay: Overlay image
    """
    overlay = original_img.copy()
    colors = get_color_scheme()
    
    if transform is not None:
        from .io import map_to_pixels
        from affine import Affine
        
        if isinstance(transform, (list, tuple)):
            transform = Affine(*transform)
    
    for layer_name, gdf in vectors.items():
        if len(gdf) == 0:
            continue
        
        base_class = layer_name.split('_')[0] if '_' in layer_name else layer_name
        color = colors.get(layer_name, colors.get(base_class, (255, 255, 255)))
        
        for _, row in gdf.iterrows():
            geom = row.geometry
            
            if transform:
                if isinstance(geom, LineString):
                    coords = np.array(geom.coords)
                    pixel_coords = map_to_pixels(coords, transform)
                elif isinstance(geom, Polygon):
                    coords = np.array(geom.exterior.coords)
                    pixel_coords = map_to_pixels(coords, transform)
                elif isinstance(geom, Point):
                    coords = np.array([[geom.x, geom.y]])
                    pixel_coords = map_to_pixels(coords, transform)
                else:
                    continue
            else:
                if isinstance(geom, LineString):
                    pixel_coords = np.array(geom.coords)
                elif isinstance(geom, Polygon):
                    pixel_coords = np.array(geom.exterior.coords)
                elif isinstance(geom, Point):
                    pixel_coords = np.array([[geom.x, geom.y]])
                else:
                    continue
            
            if isinstance(geom, LineString):
                line_type = row.get('type', 'solid')
                thickness = int(row.get('width', 0.2) * 10)
                
                if line_type == 'dashed':
                    overlay = draw_dashed_line(overlay, pixel_coords, color, thickness)
                else:
                    overlay = draw_solid_line(overlay, pixel_coords, color, thickness)
                    
            elif isinstance(geom, Polygon):
                pts = pixel_coords.astype(np.int32)
                if 'crosswalk' in layer_name:
                    cv2.polylines(overlay, [pts], True, color, 2)
                    filled = overlay.copy()
                    cv2.fillPoly(filled, [pts], color)
                    overlay = cv2.addWeighted(overlay, 0.7, filled, 0.3, 0)
                else:
                    cv2.fillPoly(overlay, [pts], color)
    
    if arrows:
        for arrow in arrows:
            cx, cy = arrow['center']
            cx, cy = int(cx), int(cy)
            
            arrow_type = arrow['type'].replace('arrow_', '')
            heading = arrow.get('heading', 0)
            
            overlay = draw_arrow_glyph(
                overlay, (cx, cy), heading, arrow_type,
                size=30, color=colors.get('arrow', (0, 255, 0))
            )
    
    result = cv2.addWeighted(original_img, 1 - alpha, overlay, alpha, 0)
    
    return result


def style_mapbox() -> Dict:
    """
    Generate Mapbox GL JS style for road markings.
    
    Returns:
        style: Mapbox style dictionary
    """
    return {
        'version': 8,
        'name': 'Road Markings',
        'layers': [
            {
                'id': 'lane-center-dashed',
                'type': 'line',
                'source': 'lane_center_dashed',
                'paint': {
                    'line-color': '#FFFF00',
                    'line-width': 2,
                    'line-dasharray': [10, 5]
                }
            },
            {
                'id': 'lane-center-solid',
                'type': 'line',
                'source': 'lane_center_solid',
                'paint': {
                    'line-color': '#FFFF00',
                    'line-width': 2
                }
            },
            {
                'id': 'lane-edge-solid',
                'type': 'line',
                'source': 'lane_edge_solid',
                'paint': {
                    'line-color': '#FFFFFF',
                    'line-width': 3
                }
            },
            {
                'id': 'stop-bar',
                'type': 'line',
                'source': 'stop_bar',
                'paint': {
                    'line-color': '#FFFFFF',
                    'line-width': 6
                }
            },
            {
                'id': 'crosswalk',
                'type': 'fill',
                'source': 'crosswalk',
                'paint': {
                    'fill-color': '#FFFFFF',
                    'fill-opacity': 0.6,
                    'fill-pattern': 'stripes'
                }
            },
            {
                'id': 'hatched',
                'type': 'fill',
                'source': 'hatched',
                'paint': {
                    'fill-color': '#FFC800',
                    'fill-opacity': 0.5,
                    'fill-pattern': 'diagonal'
                }
            },
            {
                'id': 'arrows',
                'type': 'symbol',
                'source': 'arrows',
                'layout': {
                    'icon-image': '{type}',
                    'icon-rotate': '{heading}',
                    'icon-size': 0.5
                }
            }
        ]
    }


def save_visualization(
    img: np.ndarray,
    output_path: str,
    add_legend: bool = True
) -> None:
    """
    Save visualization with optional legend.
    
    Args:
        img: Visualization image
        output_path: Output file path
        add_legend: Whether to add legend
    """
    if add_legend:
        img = add_legend_to_image(img)
    
    cv2.imwrite(output_path, img)


def add_legend_to_image(img: np.ndarray) -> np.ndarray:
    """
    Add legend to visualization image.
    
    Args:
        img: Input image
        
    Returns:
        img_with_legend: Image with legend
    """
    h, w = img.shape[:2]
    legend_height = 150
    legend = np.ones((legend_height, w, 3), dtype=np.uint8) * 255
    
    colors = get_color_scheme()
    labels = [
        ('Center Dashed', colors['lane_center_dashed']),
        ('Center Solid', colors['lane_center_solid']),
        ('Edge Solid', colors['lane_edge_solid']),
        ('Stop Bar', colors['stop_bar']),
        ('Crosswalk', colors['crosswalk']),
        ('Hatched', colors['hatched']),
        ('Arrow', colors['arrow'])
    ]
    
    x_offset = 20
    y_offset = 30
    spacing = w // len(labels)
    
    for i, (label, color) in enumerate(labels):
        x = x_offset + i * spacing
        
        cv2.rectangle(legend, (x, y_offset), (x + 30, y_offset + 20), color, -1)
        
        cv2.putText(legend, label, (x + 40, y_offset + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    result = np.vstack([img, legend])
    
    return result