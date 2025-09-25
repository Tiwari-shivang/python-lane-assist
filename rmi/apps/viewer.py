"""Streamlit viewer application for Road Marking Intelligence QA."""

import streamlit as st
import numpy as np
import cv2
from pathlib import Path
import geopandas as gpd
import json
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional

st.set_page_config(
    page_title="RMI Viewer",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_image(image_path: str) -> np.ndarray:
    """Load and cache image."""
    try:
        from rmi.io import read_image
        img, _ = read_image(image_path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except:
        img = cv2.imread(image_path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@st.cache_data
def load_vectors(vectors_dir: str, base_name: str) -> Dict[str, gpd.GeoDataFrame]:
    """Load vector layers for an image."""
    vectors_path = Path(vectors_dir)
    vectors = {}
    
    if not vectors_path.exists():
        return vectors
    
    pattern = f"{base_name}_*.geojson"
    for geojson_file in vectors_path.glob(pattern):
        layer_name = geojson_file.stem.replace(f"{base_name}_", "")
        try:
            gdf = gpd.read_file(geojson_file)
            if len(gdf) > 0:
                vectors[layer_name] = gdf
        except Exception as e:
            st.error(f"Failed to load {geojson_file}: {e}")
    
    return vectors


@st.cache_data
def load_overlay(overlays_dir: str, base_name: str) -> Optional[np.ndarray]:
    """Load overlay image."""
    overlays_path = Path(overlays_dir)
    overlay_file = overlays_path / f"{base_name}_overlay.png"
    
    if overlay_file.exists():
        return np.array(Image.open(overlay_file))
    
    return None


def create_plotly_map(vectors: Dict[str, gpd.GeoDataFrame]) -> go.Figure:
    """Create interactive Plotly map of vectors."""
    fig = go.Figure()
    
    colors = {
        'lane_center_dashed': 'yellow',
        'lane_center_solid': 'gold',
        'lane_edge_solid': 'white',
        'stop_bar': 'red',
        'crosswalk': 'lightblue',
        'hatched': 'orange'
    }
    
    for layer_name, gdf in vectors.items():
        if len(gdf) == 0:
            continue
        
        color = colors.get(layer_name, 'gray')
        
        for idx, row in gdf.iterrows():
            geom = row.geometry
            
            if hasattr(geom, 'coords'):
                coords = list(geom.coords)
                x_coords = [c[0] for c in coords]
                y_coords = [c[1] for c in coords]
                
                fig.add_trace(go.Scatter(
                    x=x_coords,
                    y=y_coords,
                    mode='lines',
                    name=layer_name,
                    line=dict(color=color, width=3),
                    showlegend=idx == 0,
                    hovertemplate=f'<b>{layer_name}</b><br>' +
                                 f'Type: {row.get("type", "N/A")}<br>' +
                                 f'Purpose: {row.get("purpose", "N/A")}<br>' +
                                 '<extra></extra>'
                ))
            elif hasattr(geom, 'exterior'):
                coords = list(geom.exterior.coords)
                x_coords = [c[0] for c in coords]
                y_coords = [c[1] for c in coords]
                
                fig.add_trace(go.Scatter(
                    x=x_coords,
                    y=y_coords,
                    fill='toself',
                    mode='lines',
                    name=layer_name,
                    fillcolor=color,
                    line=dict(color=color, width=2),
                    opacity=0.6,
                    showlegend=idx == 0,
                    hovertemplate=f'<b>{layer_name}</b><br>' +
                                 f'Type: {row.get("type", "N/A")}<br>' +
                                 '<extra></extra>'
                ))
    
    fig.update_layout(
        title="Vector Geometry Viewer",
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        showlegend=True,
        height=600
    )
    
    fig.update_yaxis(scaleanchor="x", scaleratio=1)
    
    return fig


def display_vector_stats(vectors: Dict[str, gpd.GeoDataFrame]):
    """Display vector statistics."""
    st.subheader("Vector Statistics")
    
    if not vectors:
        st.info("No vector data loaded.")
        return
    
    stats_data = []
    for layer_name, gdf in vectors.items():
        if len(gdf) > 0:
            total_features = len(gdf)
            
            if 'geometry' in gdf.columns:
                total_length = gdf.geometry.length.sum() if hasattr(gdf.geometry.iloc[0], 'length') else 0
                avg_length = total_length / total_features if total_features > 0 else 0
            else:
                total_length = 0
                avg_length = 0
            
            stats_data.append({
                'Layer': layer_name,
                'Features': total_features,
                'Total Length': f"{total_length:.1f}",
                'Avg Length': f"{avg_length:.1f}"
            })
    
    if stats_data:
        st.table(stats_data)
    
    for layer_name, gdf in vectors.items():
        if len(gdf) > 0:
            st.subheader(f"{layer_name} Attributes")
            
            display_columns = ['type', 'purpose', 'width', 'control', 'turn_intent']
            available_columns = [col for col in display_columns if col in gdf.columns]
            
            if available_columns:
                st.dataframe(gdf[available_columns].head(10))
            else:
                st.info(f"No attribute data available for {layer_name}")


def main():
    """Main Streamlit application."""
    st.title("🛣️ Road Marking Intelligence Viewer")
    st.markdown("Quality assurance tool for road marking detection results")
    
    # Sidebar for file selection
    st.sidebar.header("File Selection")
    
    # Base directory selection
    base_dir = st.sidebar.text_input(
        "Base Directory",
        value="data/outputs",
        help="Directory containing RMI outputs"
    )
    
    base_path = Path(base_dir)
    
    if not base_path.exists():
        st.error(f"Directory {base_dir} does not exist")
        return
    
    # Find available images
    raw_dir = base_path.parent / "raw"
    overlays_dir = base_path / "overlays"
    vectors_dir = base_path / "vectors"
    
    available_images = []
    if raw_dir.exists():
        for ext in ['*.png', '*.jpg', '*.tif', '*.tiff']:
            available_images.extend(raw_dir.glob(ext))
    
    if overlays_dir.exists():
        for overlay_file in overlays_dir.glob("*_overlay.png"):
            base_name = overlay_file.stem.replace("_overlay", "")
            # Check if we have corresponding raw image
            found = False
            for ext in ['png', 'jpg', 'tif', 'tiff']:
                if (raw_dir / f"{base_name}.{ext}").exists():
                    available_images.append(raw_dir / f"{base_name}.{ext}")
                    found = True
                    break
            if not found:
                available_images.append(overlay_file)
    
    if not available_images:
        st.warning("No images found. Please check your directory structure.")
        return
    
    # Image selection
    image_names = [img.stem for img in available_images]
    selected_image = st.sidebar.selectbox(
        "Select Image",
        options=image_names,
        index=0
    )
    
    if not selected_image:
        return
    
    selected_path = None
    for img_path in available_images:
        if img_path.stem == selected_image:
            selected_path = img_path
            break
    
    # Display options
    st.sidebar.header("Display Options")
    
    show_original = st.sidebar.checkbox("Show Original Image", value=True)
    show_overlay = st.sidebar.checkbox("Show Overlay", value=True)
    show_vectors = st.sidebar.checkbox("Show Vector Map", value=True)
    show_stats = st.sidebar.checkbox("Show Statistics", value=True)
    
    # Load data
    if selected_path:
        base_name = selected_path.stem
        
        # Load original image
        original_img = None
        if show_original and selected_path.exists():
            original_img = load_image(str(selected_path))
        
        # Load overlay
        overlay_img = None
        if show_overlay:
            overlay_img = load_overlay(str(overlays_dir), base_name)
        
        # Load vectors
        vectors = {}
        if show_vectors or show_stats:
            vectors = load_vectors(str(vectors_dir), base_name)
        
        # Display content
        col1, col2 = st.columns(2)
        
        with col1:
            if show_original and original_img is not None:
                st.subheader("Original Image")
                st.image(original_img, use_column_width=True)
        
        with col2:
            if show_overlay and overlay_img is not None:
                st.subheader("Detection Overlay")
                st.image(overlay_img, use_column_width=True)
            elif show_overlay:
                st.info("No overlay image available")
        
        # Vector visualization
        if show_vectors and vectors:
            st.subheader("Interactive Vector Map")
            try:
                fig = create_plotly_map(vectors)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating vector map: {e}")
        
        # Statistics
        if show_stats:
            display_vector_stats(vectors)
        
        # Raw data inspection
        if st.sidebar.checkbox("Show Raw Vector Data"):
            st.subheader("Raw Vector Data")
            for layer_name, gdf in vectors.items():
                with st.expander(f"{layer_name} ({len(gdf)} features)"):
                    st.dataframe(gdf)
    
    # Instructions
    with st.sidebar.expander("Instructions"):
        st.markdown("""
        **How to use this viewer:**
        
        1. Set the base directory to your RMI outputs folder
        2. Select an image from the dropdown
        3. Toggle display options to show/hide components
        4. Use the interactive map to explore vector geometries
        5. Check statistics for quality assessment
        
        **Directory Structure Expected:**
        ```
        data/
        ├── raw/              # Original images
        └── outputs/
            ├── vectors/      # GeoJSON files
            └── overlays/     # PNG overlays
        ```
        """)


if __name__ == "__main__":
    main()