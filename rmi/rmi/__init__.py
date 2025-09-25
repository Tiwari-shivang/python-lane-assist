"""Road Marking Intelligence (RMI) - Local, Open-Source POC.

A complete system for detecting and vectorizing road markings from aerial imagery.
"""

from .infer import RMIInferenceEngine
from .seg_infer import SegFormerInference
from .arrow_infer import ArrowDetector
from .io import read_image, write_geojson
from .preprocessing import preprocess_image
from .vectorize import vectorize_class
from .topology import build_lane_graph, classify_lane_purpose
from .metrics import comprehensive_evaluation, print_evaluation_summary
from .styles import create_overlay

__version__ = "0.1.0"
__author__ = "RMI Development Team"
__description__ = "Road Marking Intelligence - Aerial imagery analysis system"

__all__ = [
    'RMIInferenceEngine',
    'SegFormerInference', 
    'ArrowDetector',
    'read_image',
    'write_geojson',
    'preprocess_image',
    'vectorize_class',
    'build_lane_graph',
    'classify_lane_purpose',
    'comprehensive_evaluation',
    'print_evaluation_summary',
    'create_overlay'
]