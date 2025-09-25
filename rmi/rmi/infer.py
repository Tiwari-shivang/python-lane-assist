"""Main inference pipeline for road marking detection."""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import cv2
from tqdm import tqdm

from .io import read_image, write_geojson, tile_image, calculate_gsd
from .preprocessing import preprocess_image
from .seg_infer import SegFormerInference
from .arrow_infer import ArrowDetector
from .postprocess import postprocess_class, get_default_params
from .vectorize import vectorize_class, merge_nearby_lines
from .topology import (
    build_lane_graph, classify_lane_purpose, 
    attach_arrows_to_lanes, attach_stop_control,
    close_gaps, infer_lane_directions
)
from .styles import create_overlay, save_visualization


class RMIInferenceEngine:
    """Main inference engine for Road Marking Intelligence."""
    
    def __init__(
        self,
        seg_model_path: Optional[str] = None,
        arrow_model_path: Optional[str] = None,
        device: str = 'auto'
    ):
        """
        Initialize inference engine.
        
        Args:
            seg_model_path: Path to segmentation model weights
            arrow_model_path: Path to arrow detection model weights
            device: Device for inference ('auto', 'cuda', 'cpu')
        """
        import torch
        
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"Initializing RMI Engine on device: {device}")
        
        self.seg_model = SegFormerInference(
            model_path=seg_model_path,
            device=device
        )
        
        self.arrow_detector = ArrowDetector(
            model_path=arrow_model_path,
            device=device
        )
        
        self.postprocess_params = get_default_params()
    
    def process_single_image(
        self,
        image_path: str,
        output_dir: str,
        tile_size: int = 1024,
        overlap: float = 0.15,
        seg_threshold: float = 0.5,
        arrow_conf: float = 0.5,
        save_masks: bool = False,
        save_overlay: bool = True
    ) -> Dict:
        """
        Process a single image through the complete pipeline.
        
        Args:
            image_path: Path to input image
            output_dir: Output directory
            tile_size: Tile size for processing
            overlap: Tile overlap fraction
            seg_threshold: Segmentation confidence threshold
            arrow_conf: Arrow detection confidence threshold
            save_masks: Whether to save debug masks
            save_overlay: Whether to save visualization
            
        Returns:
            results: Processing results
        """
        print(f"Processing: {image_path}")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        img, meta = read_image(image_path)
        h, w = img.shape[:2]
        
        base_name = Path(image_path).stem
        
        print("  Step 1: Preprocessing...")
        processed_img = preprocess_image(
            img,
            apply_clahe=True,
            apply_shadow_removal=False,
            apply_line_enhancement=False
        )
        
        print("  Step 2: Segmentation...")
        if max(h, w) > tile_size * 1.5:
            seg_masks = self.seg_model.predict_large(
                processed_img,
                tile_size=tile_size,
                overlap=int(tile_size * overlap),
                threshold=seg_threshold
            )
        else:
            seg_masks = self.seg_model.predict_tile(
                processed_img,
                threshold=seg_threshold
            )
        
        if save_masks:
            masks_dir = output_dir / "masks_debug"
            self.seg_model.save_masks(seg_masks, masks_dir, base_name)
        
        print("  Step 3: Arrow detection...")
        arrows = self.arrow_detector.predict(img, imgsz=tile_size)
        
        print("  Step 4: Post-processing...")
        cleaned_masks = {}
        for class_name, mask in seg_masks.items():
            if '_prob' not in class_name:
                cleaned_mask = postprocess_class(
                    mask, class_name, self.postprocess_params
                )
                cleaned_masks[class_name] = cleaned_mask
        
        print("  Step 5: Vectorization...")
        vector_layers = {}
        transform = meta['transform'] if meta else None
        gsd = calculate_gsd(transform) if transform else 1.0
        
        for class_name, mask in cleaned_masks.items():
            if np.sum(mask) > 0:
                gdf = vectorize_class(
                    mask, class_name, transform, gsd
                )
                
                if len(gdf) > 0:
                    gdf = merge_nearby_lines(
                        gdf,
                        distance_threshold=5.0 * gsd,
                        angle_threshold=15.0
                    )
                    vector_layers[class_name] = gdf
        
        print("  Step 6: Topology analysis...")
        if vector_layers:
            vector_layers = self._analyze_topology(vector_layers, arrows)
        
        print("  Step 7: Saving outputs...")
        vectors_dir = output_dir / "vectors"
        vectors_dir.mkdir(exist_ok=True)
        
        for layer_name, gdf in vector_layers.items():
            if len(gdf) > 0:
                output_path = vectors_dir / f"{base_name}_{layer_name}.geojson"
                write_geojson(gdf, str(output_path))
        
        if save_overlay:
            overlays_dir = output_dir / "overlays"
            overlays_dir.mkdir(exist_ok=True)
            
            overlay = create_overlay(
                img, vector_layers, arrows, transform, alpha=0.6
            )
            
            overlay_path = overlays_dir / f"{base_name}_overlay.png"
            save_visualization(overlay, str(overlay_path), add_legend=True)
        
        results = {
            'image_path': image_path,
            'output_dir': str(output_dir),
            'vector_layers': {k: len(v) for k, v in vector_layers.items()},
            'arrows_detected': len(arrows),
            'image_size': (w, h),
            'gsd': gsd if meta else None
        }
        
        print(f"  Complete! Found: {len(arrows)} arrows, "
              f"{sum(len(v) for v in vector_layers.values())} vectors")
        
        return results
    
    def _analyze_topology(
        self,
        vector_layers: Dict,
        arrows: List[Dict]
    ) -> Dict:
        """
        Analyze topology and assign purposes/intents.
        
        Args:
            vector_layers: Dict of vector layers
            arrows: Arrow detections
            
        Returns:
            enhanced_layers: Layers with topology analysis
        """
        lane_layers = {}
        edge_layer = None
        stop_layer = None
        
        for name, gdf in vector_layers.items():
            if 'lane_center' in name:
                lane_layers[name] = gdf
            elif 'lane_edge' in name:
                edge_layer = gdf
            elif 'stop_bar' in name:
                stop_layer = gdf
        
        if lane_layers:
            for name, gdf in lane_layers.items():
                gdf = classify_lane_purpose(gdf, edge_layer)
                
                gdf = close_gaps(gdf, max_gap=5.0, angle_tolerance=30.0)
                
                if arrows:
                    gdf = attach_arrows_to_lanes(gdf, arrows)
                    gdf = infer_lane_directions(gdf, arrows)
                
                if stop_layer is not None:
                    gdf = attach_stop_control(gdf, stop_layer)
                
                vector_layers[name] = gdf
        
        return vector_layers
    
    def process_batch(
        self,
        input_dir: str,
        output_dir: str,
        pattern: str = "*.tif",
        **kwargs
    ) -> List[Dict]:
        """
        Process batch of images.
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
            pattern: File pattern to match
            **kwargs: Additional arguments for process_single_image
            
        Returns:
            results: List of processing results
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        image_files = list(input_path.glob(pattern))
        
        if not image_files:
            print(f"No files found matching pattern '{pattern}' in {input_dir}")
            return []
        
        print(f"Found {len(image_files)} images to process")
        
        results = []
        for image_file in tqdm(image_files, desc="Processing images"):
            try:
                result = self.process_single_image(
                    str(image_file),
                    str(output_path),
                    **kwargs
                )
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_file}: {e}")
                continue
        
        print(f"Successfully processed {len(results)} images")
        return results


def main():
    """Command line interface for RMI inference."""
    parser = argparse.ArgumentParser(
        description="Road Marking Intelligence Inference Pipeline"
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help="Input image path or directory"
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help="Output directory"
    )
    
    parser.add_argument(
        '--seg-weights',
        type=str,
        help="Path to segmentation model weights"
    )
    
    parser.add_argument(
        '--yolo-weights',
        type=str,
        help="Path to YOLO arrow detection weights"
    )
    
    parser.add_argument(
        '--tile',
        type=int,
        default=1024,
        help="Tile size for processing (default: 1024)"
    )
    
    parser.add_argument(
        '--overlap',
        type=float,
        default=0.15,
        help="Tile overlap fraction (default: 0.15)"
    )
    
    parser.add_argument(
        '--seg-threshold',
        type=float,
        default=0.5,
        help="Segmentation confidence threshold (default: 0.5)"
    )
    
    parser.add_argument(
        '--arrow-conf',
        type=float,
        default=0.5,
        help="Arrow detection confidence threshold (default: 0.5)"
    )
    
    parser.add_argument(
        '--pattern',
        type=str,
        default="*.tif",
        help="File pattern for batch processing (default: *.tif)"
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help="Device for inference (default: auto)"
    )
    
    parser.add_argument(
        '--save-masks',
        action='store_true',
        help="Save debug masks"
    )
    
    parser.add_argument(
        '--no-overlay',
        action='store_true',
        help="Skip overlay generation"
    )
    
    args = parser.parse_args()
    
    engine = RMIInferenceEngine(
        seg_model_path=args.seg_weights,
        arrow_model_path=args.yolo_weights,
        device=args.device
    )
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        result = engine.process_single_image(
            str(input_path),
            args.output,
            tile_size=args.tile,
            overlap=args.overlap,
            seg_threshold=args.seg_threshold,
            arrow_conf=args.arrow_conf,
            save_masks=args.save_masks,
            save_overlay=not args.no_overlay
        )
        
        print("\nProcessing complete!")
        print(f"Results: {result}")
        
    elif input_path.is_dir():
        results = engine.process_batch(
            str(input_path),
            args.output,
            pattern=args.pattern,
            tile_size=args.tile,
            overlap=args.overlap,
            seg_threshold=args.seg_threshold,
            arrow_conf=args.arrow_conf,
            save_masks=args.save_masks,
            save_overlay=not args.no_overlay
        )
        
        print(f"\nBatch processing complete! Processed {len(results)} images")
        
    else:
        print(f"Error: Input path '{input_path}' does not exist")


if __name__ == "__main__":
    main()