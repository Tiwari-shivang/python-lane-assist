"""Geospatial I/O, tiling, and vector writing utilities."""

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import numpy as np
import cv2
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_bounds
import geopandas as gpd
from shapely.geometry import box
from affine import Affine


def read_image(path: str) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    """
    Read image with optional geospatial metadata.
    
    Args:
        path: Path to image file
        
    Returns:
        img: BGR image array (H, W, C)
        meta: Dict with transform, crs, dtype if GeoTIFF, else None
    """
    path = Path(path)
    
    if path.suffix.lower() in ['.tif', '.tiff']:
        try:
            with rasterio.open(path) as src:
                img = src.read()
                
                if img.shape[0] in [1, 3, 4]:
                    img = np.transpose(img, (1, 2, 0))
                
                if img.shape[-1] == 1:
                    img = np.repeat(img, 3, axis=-1)
                elif img.shape[-1] == 4:
                    img = img[:, :, :3]
                
                if img.dtype != np.uint8:
                    img = (img / img.max() * 255).astype(np.uint8)
                
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                
                meta = {
                    'transform': src.transform,
                    'crs': src.crs,
                    'dtype': src.dtype,
                    'bounds': src.bounds,
                    'width': src.width,
                    'height': src.height
                }
                return img, meta
        except Exception as e:
            print(f"Warning: Failed to read as GeoTIFF: {e}")
    
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    
    return img, None


def write_geojson(gdf: gpd.GeoDataFrame, path: str):
    """
    Write GeoDataFrame to GeoJSON file.
    
    Args:
        gdf: GeoDataFrame to write
        path: Output path for GeoJSON
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if gdf.crs is None:
        gdf = gdf.set_crs('EPSG:4326')
    
    gdf.to_file(path, driver='GeoJSON')


def tile_image(
    path: str,
    out_dir: str,
    size: int = 1024,
    overlap: float = 0.15
) -> Dict[str, Any]:
    """
    Tile large image into smaller overlapping tiles.
    
    Args:
        path: Path to input image
        out_dir: Output directory for tiles
        size: Tile size in pixels
        overlap: Overlap fraction (0-1)
        
    Returns:
        manifest: Dict with tile info and transforms
    """
    img, meta = read_image(path)
    h, w = img.shape[:2]
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    step = int(size * (1 - overlap))
    tiles = []
    
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            tile = img[y:y+size, x:x+size]
            
            tile_name = f"tile_{y}_{x}.png"
            tile_path = out_dir / tile_name
            cv2.imwrite(str(tile_path), tile)
            
            tile_info = {
                'name': tile_name,
                'path': str(tile_path),
                'x': x,
                'y': y,
                'width': size,
                'height': size
            }
            
            if meta and 'transform' in meta:
                transform = meta['transform']
                tile_transform = transform * Affine.translation(x, y)
                tile_info['transform'] = [
                    tile_transform.a, tile_transform.b, tile_transform.c,
                    tile_transform.d, tile_transform.e, tile_transform.f
                ]
                tile_info['crs'] = str(meta['crs']) if meta['crs'] else None
            
            tiles.append(tile_info)
    
    edge_tiles = []
    
    if w % step > 0:
        for y in range(0, h - size + 1, step):
            x = w - size
            tile = img[y:y+size, x:x+size]
            tile_name = f"tile_{y}_{x}.png"
            tile_path = out_dir / tile_name
            cv2.imwrite(str(tile_path), tile)
            
            tile_info = {
                'name': tile_name,
                'path': str(tile_path),
                'x': x,
                'y': y,
                'width': size,
                'height': size
            }
            if meta and 'transform' in meta:
                transform = meta['transform']
                tile_transform = transform * Affine.translation(x, y)
                tile_info['transform'] = [
                    tile_transform.a, tile_transform.b, tile_transform.c,
                    tile_transform.d, tile_transform.e, tile_transform.f
                ]
                tile_info['crs'] = str(meta['crs']) if meta['crs'] else None
            edge_tiles.append(tile_info)
    
    if h % step > 0:
        for x in range(0, w - size + 1, step):
            y = h - size
            tile = img[y:y+size, x:x+size]
            tile_name = f"tile_{y}_{x}.png"
            tile_path = out_dir / tile_name
            cv2.imwrite(str(tile_path), tile)
            
            tile_info = {
                'name': tile_name,
                'path': str(tile_path),
                'x': x,
                'y': y,
                'width': size,
                'height': size
            }
            if meta and 'transform' in meta:
                transform = meta['transform']
                tile_transform = transform * Affine.translation(x, y)
                tile_info['transform'] = [
                    tile_transform.a, tile_transform.b, tile_transform.c,
                    tile_transform.d, tile_transform.e, tile_transform.f
                ]
                tile_info['crs'] = str(meta['crs']) if meta['crs'] else None
            edge_tiles.append(tile_info)
    
    if w % step > 0 and h % step > 0:
        x = w - size
        y = h - size
        tile = img[y:y+size, x:x+size]
        tile_name = f"tile_{y}_{x}.png"
        tile_path = out_dir / tile_name
        cv2.imwrite(str(tile_path), tile)
        
        tile_info = {
            'name': tile_name,
            'path': str(tile_path),
            'x': x,
            'y': y,
            'width': size,
            'height': size
        }
        if meta and 'transform' in meta:
            transform = meta['transform']
            tile_transform = transform * Affine.translation(x, y)
            tile_info['transform'] = [
                tile_transform.a, tile_transform.b, tile_transform.c,
                tile_transform.d, tile_transform.e, tile_transform.f
            ]
            tile_info['crs'] = str(meta['crs']) if meta['crs'] else None
        edge_tiles.append(tile_info)
    
    tiles.extend(edge_tiles)
    
    manifest = {
        'source': str(path),
        'source_width': w,
        'source_height': h,
        'tile_size': size,
        'overlap': overlap,
        'step': step,
        'tiles': tiles
    }
    
    if meta:
        manifest['source_meta'] = {
            'crs': str(meta['crs']) if meta.get('crs') else None,
            'transform': list(meta['transform']) if meta.get('transform') else None,
            'bounds': list(meta['bounds']) if meta.get('bounds') else None
        }
    
    manifest_path = out_dir / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    return manifest


def pixels_to_map(
    pixels: np.ndarray,
    transform: Affine
) -> np.ndarray:
    """
    Convert pixel coordinates to map coordinates.
    
    Args:
        pixels: Array of pixel coordinates (N, 2)
        transform: Affine transform
        
    Returns:
        coords: Map coordinates (N, 2)
    """
    if len(pixels.shape) == 1:
        pixels = pixels.reshape(1, -1)
    
    x_map = transform.a * pixels[:, 0] + transform.b * pixels[:, 1] + transform.c
    y_map = transform.d * pixels[:, 0] + transform.e * pixels[:, 1] + transform.f
    
    return np.column_stack([x_map, y_map])


def map_to_pixels(
    coords: np.ndarray,
    transform: Affine
) -> np.ndarray:
    """
    Convert map coordinates to pixel coordinates.
    
    Args:
        coords: Map coordinates (N, 2)
        transform: Affine transform
        
    Returns:
        pixels: Pixel coordinates (N, 2)
    """
    if len(coords.shape) == 1:
        coords = coords.reshape(1, -1)
    
    inv_transform = ~transform
    x_px = inv_transform.a * coords[:, 0] + inv_transform.b * coords[:, 1] + inv_transform.c
    y_px = inv_transform.d * coords[:, 0] + inv_transform.e * coords[:, 1] + inv_transform.f
    
    return np.column_stack([x_px, y_px])


def calculate_gsd(transform: Affine) -> float:
    """
    Calculate Ground Sample Distance from transform.
    
    Args:
        transform: Affine transform
        
    Returns:
        gsd: Ground sample distance in map units per pixel
    """
    return abs(transform.a)