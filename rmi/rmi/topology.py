"""Topology analysis for lane graphs and purpose inference."""

import numpy as np
import networkx as nx
from shapely.geometry import Point, LineString, Polygon
from shapely.ops import snap, unary_union, nearest_points
import geopandas as gpd
from typing import Dict, List, Tuple, Optional


def build_lane_graph(
    lanes_gdf: gpd.GeoDataFrame,
    snap_tolerance: float = 2.0
) -> nx.Graph:
    """
    Build lane connectivity graph from centerlines.
    
    Args:
        lanes_gdf: GeoDataFrame with lane geometries
        snap_tolerance: Tolerance for snapping endpoints
        
    Returns:
        graph: NetworkX graph of lane connectivity
    """
    G = nx.Graph()
    
    endpoints = []
    for idx, row in lanes_gdf.iterrows():
        line = row.geometry
        if isinstance(line, LineString):
            coords = list(line.coords)
            start = Point(coords[0])
            end = Point(coords[-1])
            
            endpoints.append((idx, start, 'start'))
            endpoints.append((idx, end, 'end'))
    
    nodes = {}
    node_id = 0
    
    for idx1, point1, pos1 in endpoints:
        if (idx1, pos1) in nodes:
            continue
        
        cluster = [(idx1, point1, pos1)]
        
        for idx2, point2, pos2 in endpoints:
            if idx1 == idx2 and pos1 == pos2:
                continue
            
            if point1.distance(point2) < snap_tolerance:
                cluster.append((idx2, point2, pos2))
        
        centroid = unary_union([p for _, p, _ in cluster]).centroid
        
        G.add_node(node_id, pos=(centroid.x, centroid.y), connected_lines=[])
        
        for line_idx, _, line_pos in cluster:
            nodes[(line_idx, line_pos)] = node_id
            G.nodes[node_id]['connected_lines'].append((line_idx, line_pos))
        
        node_id += 1
    
    for idx, row in lanes_gdf.iterrows():
        if (idx, 'start') in nodes and (idx, 'end') in nodes:
            start_node = nodes[(idx, 'start')]
            end_node = nodes[(idx, 'end')]
            
            if start_node != end_node:
                G.add_edge(start_node, end_node, 
                          line_idx=idx,
                          length=row.geometry.length,
                          attributes=row.to_dict())
    
    return G


def classify_lane_purpose(
    lanes_gdf: gpd.GeoDataFrame,
    edges_gdf: Optional[gpd.GeoDataFrame] = None
) -> gpd.GeoDataFrame:
    """
    Classify lane purpose (divider vs boundary).
    
    Args:
        lanes_gdf: GeoDataFrame with centerlines
        edges_gdf: Optional GeoDataFrame with edge lines
        
    Returns:
        classified: GeoDataFrame with purpose classification
    """
    lanes_gdf = lanes_gdf.copy()
    
    if 'purpose' not in lanes_gdf.columns:
        lanes_gdf['purpose'] = 'unknown'
    
    for idx, row in lanes_gdf.iterrows():
        line = row.geometry
        
        if edges_gdf is not None and len(edges_gdf) > 0:
            min_dist_to_edge = edges_gdf.geometry.distance(line).min()
            
            if min_dist_to_edge < 5.0:
                lanes_gdf.at[idx, 'purpose'] = 'boundary'
            else:
                lanes_gdf.at[idx, 'purpose'] = 'divider'
        else:
            parallel_count = 0
            for other_idx, other_row in lanes_gdf.iterrows():
                if idx == other_idx:
                    continue
                
                other_line = other_row.geometry
                dist = line.distance(other_line)
                
                if dist < 10.0:
                    angle_diff = compute_angle_difference(line, other_line)
                    if angle_diff < 15:
                        parallel_count += 1
            
            if parallel_count >= 1:
                lanes_gdf.at[idx, 'purpose'] = 'divider'
            else:
                lanes_gdf.at[idx, 'purpose'] = 'boundary'
    
    return lanes_gdf


def compute_angle_difference(line1: LineString, line2: LineString) -> float:
    """
    Compute angle difference between two lines.
    
    Args:
        line1, line2: LineString geometries
        
    Returns:
        angle_diff: Angle difference in degrees
    """
    coords1 = np.array(line1.coords)
    coords2 = np.array(line2.coords)
    
    if len(coords1) < 2 or len(coords2) < 2:
        return 0.0
    
    vec1 = coords1[-1] - coords1[0]
    vec2 = coords2[-1] - coords2[0]
    
    angle1 = np.arctan2(vec1[1], vec1[0])
    angle2 = np.arctan2(vec2[1], vec2[0])
    
    diff = abs(angle1 - angle2)
    diff = min(diff, 2 * np.pi - diff)
    
    return np.degrees(diff)


def detect_intersections(
    graph: nx.Graph,
    lanes_gdf: gpd.GeoDataFrame,
    degree_threshold: int = 3
) -> List[Polygon]:
    """
    Detect intersections from lane graph.
    
    Args:
        graph: Lane connectivity graph
        lanes_gdf: GeoDataFrame with lanes
        degree_threshold: Min degree for intersection node
        
    Returns:
        intersections: List of intersection polygons
    """
    intersections = []
    
    for node in graph.nodes():
        degree = graph.degree(node)
        
        if degree >= degree_threshold:
            pos = graph.nodes[node]['pos']
            center = Point(pos)
            
            connected_edges = graph.edges(node, data=True)
            max_dist = 0
            
            for _, _, edge_data in connected_edges:
                if 'length' in edge_data:
                    max_dist = max(max_dist, min(edge_data['length'] / 4, 20))
            
            if max_dist == 0:
                max_dist = 15
            
            intersection_poly = center.buffer(max_dist)
            intersections.append(intersection_poly)
    
    if intersections:
        merged = unary_union(intersections)
        if isinstance(merged, Polygon):
            intersections = [merged]
        else:
            intersections = list(merged.geoms)
    
    return intersections


def attach_arrows_to_lanes(
    lanes_gdf: gpd.GeoDataFrame,
    arrows: List[Dict],
    max_distance: float = 10.0,
    angle_tolerance: float = 45.0
) -> gpd.GeoDataFrame:
    """
    Attach arrow turn intents to nearest lanes.
    
    Args:
        lanes_gdf: GeoDataFrame with lanes
        arrows: List of arrow detections
        max_distance: Max distance to associate arrow
        angle_tolerance: Max angle difference
        
    Returns:
        lanes_with_arrows: Updated GeoDataFrame
    """
    lanes_gdf = lanes_gdf.copy()
    
    if 'turn_intent' not in lanes_gdf.columns:
        lanes_gdf['turn_intent'] = None
    if 'arrow_confidence' not in lanes_gdf.columns:
        lanes_gdf['arrow_confidence'] = 0.0
    
    for arrow in arrows:
        arrow_point = Point(arrow['center'])
        arrow_heading = arrow['heading']
        arrow_type = arrow['type']
        
        min_dist = float('inf')
        best_lane_idx = None
        
        for idx, row in lanes_gdf.iterrows():
            line = row.geometry
            
            dist = line.distance(arrow_point)
            
            if dist < min_dist and dist < max_distance:
                coords = np.array(line.coords)
                if len(coords) >= 2:
                    mid_idx = len(coords) // 2
                    segment_vec = coords[mid_idx] - coords[mid_idx - 1]
                    lane_heading = np.degrees(np.arctan2(segment_vec[1], segment_vec[0])) % 360
                    
                    heading_diff = abs(arrow_heading - lane_heading)
                    if heading_diff > 180:
                        heading_diff = 360 - heading_diff
                    
                    if heading_diff < angle_tolerance:
                        min_dist = dist
                        best_lane_idx = idx
        
        if best_lane_idx is not None:
            intent_map = {
                'arrow_left': 'left',
                'arrow_right': 'right',
                'arrow_straight': 'straight',
                'arrow_u': 'u_turn'
            }
            
            current_conf = lanes_gdf.at[best_lane_idx, 'arrow_confidence']
            if arrow['confidence'] > current_conf:
                lanes_gdf.at[best_lane_idx, 'turn_intent'] = intent_map.get(arrow_type, 'unknown')
                lanes_gdf.at[best_lane_idx, 'arrow_confidence'] = arrow['confidence']
    
    return lanes_gdf


def attach_stop_control(
    lanes_gdf: gpd.GeoDataFrame,
    stop_bars_gdf: gpd.GeoDataFrame,
    max_distance: float = 5.0
) -> gpd.GeoDataFrame:
    """
    Attach stop control to lanes near stop bars.
    
    Args:
        lanes_gdf: GeoDataFrame with lanes
        stop_bars_gdf: GeoDataFrame with stop bars
        max_distance: Max distance to associate
        
    Returns:
        lanes_with_control: Updated GeoDataFrame
    """
    lanes_gdf = lanes_gdf.copy()
    
    if 'control' not in lanes_gdf.columns:
        lanes_gdf['control'] = None
    
    if len(stop_bars_gdf) == 0:
        return lanes_gdf
    
    for idx, row in lanes_gdf.iterrows():
        line = row.geometry
        
        min_dist = stop_bars_gdf.geometry.distance(line).min()
        
        if min_dist < max_distance:
            coords = np.array(line.coords)
            end_point = Point(coords[-1])
            
            end_dist = stop_bars_gdf.geometry.distance(end_point).min()
            
            if end_dist < max_distance * 2:
                lanes_gdf.at[idx, 'control'] = 'stop'
    
    return lanes_gdf


def close_gaps(
    gdf: gpd.GeoDataFrame,
    max_gap: float = 5.0,
    angle_tolerance: float = 30.0
) -> gpd.GeoDataFrame:
    """
    Close small gaps between line segments.
    
    Args:
        gdf: GeoDataFrame with line geometries
        max_gap: Maximum gap to close
        angle_tolerance: Max angle difference
        
    Returns:
        closed: GeoDataFrame with gaps closed
    """
    if len(gdf) <= 1:
        return gdf
    
    gdf = gdf.copy()
    geometries = list(gdf.geometry)
    
    for i in range(len(geometries)):
        line1 = geometries[i]
        if not isinstance(line1, LineString):
            continue
        
        coords1 = list(line1.coords)
        start1 = Point(coords1[0])
        end1 = Point(coords1[-1])
        
        for j in range(i + 1, len(geometries)):
            line2 = geometries[j]
            if not isinstance(line2, LineString):
                continue
            
            coords2 = list(line2.coords)
            start2 = Point(coords2[0])
            end2 = Point(coords2[-1])
            
            connections = [
                (end1, start2, coords1 + coords2),
                (end1, end2, coords1 + list(reversed(coords2))),
                (start1, start2, list(reversed(coords1)) + coords2),
                (start1, end2, list(reversed(coords1)) + list(reversed(coords2)))
            ]
            
            for point1, point2, merged_coords in connections:
                dist = point1.distance(point2)
                
                if dist < max_gap and dist > 0:
                    angle_diff = compute_angle_difference(line1, line2)
                    
                    if angle_diff < angle_tolerance:
                        new_line = LineString(merged_coords)
                        geometries[i] = new_line
                        geometries[j] = LineString()
                        break
    
    valid_geoms = [g for g in geometries if not g.is_empty]
    
    if valid_geoms:
        new_gdf = gdf.iloc[:len(valid_geoms)].copy()
        new_gdf['geometry'] = valid_geoms
        return new_gdf
    
    return gdf


def infer_lane_directions(
    lanes_gdf: gpd.GeoDataFrame,
    arrows: List[Dict]
) -> gpd.GeoDataFrame:
    """
    Infer lane travel directions from arrows.
    
    Args:
        lanes_gdf: GeoDataFrame with lanes
        arrows: Arrow detections
        
    Returns:
        lanes_with_direction: Updated GeoDataFrame
    """
    lanes_gdf = lanes_gdf.copy()
    
    if 'direction' not in lanes_gdf.columns:
        lanes_gdf['direction'] = 'bidirectional'
    
    for idx, row in lanes_gdf.iterrows():
        line = row.geometry
        coords = np.array(line.coords)
        
        if len(coords) < 2:
            continue
        
        forward_arrows = 0
        backward_arrows = 0
        
        for arrow in arrows:
            arrow_point = Point(arrow['center'])
            
            if line.distance(arrow_point) < 10:
                arrow_heading = arrow['heading']
                
                segment_vec = coords[-1] - coords[0]
                lane_heading = np.degrees(np.arctan2(segment_vec[1], segment_vec[0])) % 360
                
                heading_diff = abs(arrow_heading - lane_heading)
                if heading_diff > 180:
                    heading_diff = 360 - heading_diff
                
                if heading_diff < 45:
                    forward_arrows += 1
                elif heading_diff > 135:
                    backward_arrows += 1
        
        if forward_arrows > 0 and backward_arrows == 0:
            lanes_gdf.at[idx, 'direction'] = 'forward'
        elif backward_arrows > 0 and forward_arrows == 0:
            lanes_gdf.at[idx, 'direction'] = 'backward'
        elif forward_arrows > 0 and backward_arrows > 0:
            lanes_gdf.at[idx, 'direction'] = 'bidirectional'
    
    return lanes_gdf