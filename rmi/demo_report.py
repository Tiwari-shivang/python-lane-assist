"""Generate a processing report for the demo results."""

import json
from pathlib import Path

def generate_report():
    """Generate processing report."""
    print("🛣️ Road Marking Intelligence - Processing Report")
    print("=" * 60)
    
    # Check input
    input_file = Path("data/raw/image_road_req.png")
    if input_file.exists():
        print(f"✅ Input Image: {input_file}")
        print(f"   Size: {input_file.stat().st_size:,} bytes")
    
    # Check outputs
    vector_file = Path("data/outputs/vectors/image_road_req_demo_lanes.geojson")
    overlay_file = Path("data/outputs/overlays/image_road_req_overlay.png")
    
    if vector_file.exists():
        print(f"✅ Vector Output: {vector_file}")
        
        # Read and analyze vector data
        with open(vector_file) as f:
            data = json.load(f)
        
        features = data.get('features', [])
        print(f"   Features Detected: {len(features)}")
        
        # Count by type
        types = {}
        for feature in features:
            props = feature.get('properties', {})
            lane_type = props.get('type', 'unknown')
            types[lane_type] = types.get(lane_type, 0) + 1
        
        print("   Feature Breakdown:")
        for lane_type, count in types.items():
            print(f"     - {lane_type.title()}: {count}")
    
    if overlay_file.exists():
        print(f"✅ Overlay Output: {overlay_file}")
        print(f"   Size: {overlay_file.stat().st_size:,} bytes")
    
    print("\n📊 Analysis Summary:")
    print("   - Lane detection using edge detection + Hough transforms")
    print("   - Detected lane markings with classification")
    print("   - Generated GeoJSON vectors for GIS integration")
    print("   - Created visual overlay for quality assessment")
    
    print("\n🌐 Access Methods:")
    print("   - Streamlit Viewer: http://localhost:8501")
    print("   - Vector Data: Load in QGIS or other GIS software")
    print("   - Overlay Images: Standard image viewers")
    
    print("\n🚀 Next Steps:")
    print("   - Add more training data for ML models")
    print("   - Enhance preprocessing for better detection")
    print("   - Implement topology analysis for lane connectivity")
    print("   - Add arrow detection for turn lane analysis")

if __name__ == "__main__":
    generate_report()