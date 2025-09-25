"""SegFormer semantic segmentation inference module."""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
except ImportError:
    torch = None
    F = None
    SegformerForSemanticSegmentation = None
    SegformerImageProcessor = None


class SegFormerInference:
    """SegFormer model for road marking segmentation."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_id: str = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024',
        num_classes: int = 6,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize SegFormer model.
        
        Args:
            model_path: Path to trained checkpoint
            model_id: HuggingFace model ID for base model
            num_classes: Number of segmentation classes
            device: Device to run inference on
        """
        self.device = device
        self.num_classes = num_classes
        
        if SegformerImageProcessor is None:
            print("Warning: Transformers not available. Segmentation disabled.")
            self.processor = None
            self.model = None
            return
            
        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        
        if model_path and Path(model_path).exists():
            print(f"Loading checkpoint from {model_path}")
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_id,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
            checkpoint = torch.load(model_path, map_location=device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print(f"Loading base model {model_id}")
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_id,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        
        self.model.to(device)
        self.model.eval()
        
        self.class_names = [
            'lane_center_dashed',
            'lane_center_solid',
            'lane_edge_solid',
            'stop_bar',
            'crosswalk',
            'hatched'
        ]
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for SegFormer.
        
        Args:
            image: BGR image array
            
        Returns:
            tensor: Preprocessed tensor
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        inputs = self.processor(images=rgb, return_tensors="pt")
        return inputs['pixel_values'].to(self.device)
    
    def predict_tile(
        self,
        image: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, np.ndarray]:
        """
        Run segmentation on a single tile.
        
        Args:
            image: BGR image array
            threshold: Confidence threshold
            
        Returns:
            masks: Dict of class masks
        """
        if self.model is None:
            return {}
            
        h, w = image.shape[:2]
        
        inputs = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(inputs)
            logits = outputs.logits
        
        logits = F.interpolate(
            logits,
            size=(h, w),
            mode='bilinear',
            align_corners=False
        )
        
        probs = F.softmax(logits, dim=1)
        
        masks = {}
        for i, class_name in enumerate(self.class_names):
            if i >= probs.shape[1]:
                break
            class_prob = probs[0, i].cpu().numpy()
            class_mask = (class_prob > threshold).astype(np.uint8)
            masks[class_name] = class_mask
            masks[f'{class_name}_prob'] = class_prob
        
        return masks
    
    def predict_large(
        self,
        image: np.ndarray,
        tile_size: int = 1024,
        overlap: int = 128,
        threshold: float = 0.5
    ) -> Dict[str, np.ndarray]:
        """
        Run segmentation on large image using tiling.
        
        Args:
            image: BGR image array
            tile_size: Size of tiles for processing
            overlap: Overlap between tiles in pixels
            threshold: Confidence threshold
            
        Returns:
            masks: Dict of full-size class masks
        """
        h, w = image.shape[:2]
        
        logits_sum = np.zeros((self.num_classes, h, w), dtype=np.float32)
        count_map = np.zeros((h, w), dtype=np.float32)
        
        step = tile_size - overlap
        
        tiles = []
        for y in range(0, h - tile_size + 1, step):
            for x in range(0, w - tile_size + 1, step):
                tiles.append((x, y))
        
        if w % step > 0:
            for y in range(0, h - tile_size + 1, step):
                tiles.append((w - tile_size, y))
        
        if h % step > 0:
            for x in range(0, w - tile_size + 1, step):
                tiles.append((x, h - tile_size))
        
        if w % step > 0 and h % step > 0:
            tiles.append((w - tile_size, h - tile_size))
        
        for x, y in tiles:
            tile = image[y:y+tile_size, x:x+tile_size]
            
            inputs = self.preprocess(tile)
            
            with torch.no_grad():
                outputs = self.model(inputs)
                tile_logits = outputs.logits
            
            tile_logits = F.interpolate(
                tile_logits,
                size=(tile_size, tile_size),
                mode='bilinear',
                align_corners=False
            )
            
            tile_logits = tile_logits[0].cpu().numpy()
            
            weight = np.ones((tile_size, tile_size), dtype=np.float32)
            margin = overlap // 2
            if margin > 0:
                weight[:margin, :] *= np.linspace(0, 1, margin)[:, np.newaxis]
                weight[-margin:, :] *= np.linspace(1, 0, margin)[:, np.newaxis]
                weight[:, :margin] *= np.linspace(0, 1, margin)[np.newaxis, :]
                weight[:, -margin:] *= np.linspace(1, 0, margin)[np.newaxis, :]
            
            for c in range(min(self.num_classes, tile_logits.shape[0])):
                logits_sum[c, y:y+tile_size, x:x+tile_size] += tile_logits[c] * weight
            count_map[y:y+tile_size, x:x+tile_size] += weight
        
        count_map[count_map == 0] = 1
        logits_avg = logits_sum / count_map[np.newaxis, :, :]
        
        probs = np.exp(logits_avg) / np.exp(logits_avg).sum(axis=0, keepdims=True)
        
        masks = {}
        for i, class_name in enumerate(self.class_names):
            if i >= probs.shape[0]:
                break
            class_prob = probs[i]
            class_mask = (class_prob > threshold).astype(np.uint8)
            masks[class_name] = class_mask
            masks[f'{class_name}_prob'] = class_prob
        
        return masks
    
    def save_masks(
        self,
        masks: Dict[str, np.ndarray],
        output_dir: str,
        prefix: str = 'mask'
    ):
        """
        Save segmentation masks to disk.
        
        Args:
            masks: Dict of class masks
            output_dir: Output directory
            prefix: Filename prefix
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for class_name, mask in masks.items():
            if '_prob' not in class_name:
                mask_path = output_dir / f'{prefix}_{class_name}.png'
                cv2.imwrite(str(mask_path), mask * 255)
        
        combined = np.zeros(mask.shape, dtype=np.uint8)
        for i, class_name in enumerate(self.class_names, 1):
            if class_name in masks:
                combined[masks[class_name] > 0] = i
        
        combined_path = output_dir / f'{prefix}_combined.png'
        cv2.imwrite(str(combined_path), combined * 40)