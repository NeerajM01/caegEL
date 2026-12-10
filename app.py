
import streamlit as st
import cv2
import numpy as np
import plotly.graph_objects as go
import struct
import fitz  # PyMuPDF
from skimage.measure import marching_cubes

# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="CAEG 2D to 3D Converter",
    page_icon="🧊",
    layout="wide"
)

st.title("CAEG - 2D to 3D Model Generator")

st.caption(
    "RV College of Engineering | "
    "Computer Aided Engineering Graphics"
)

st.write(
    "Upload one PDF drawing containing the front, top, side, "
    "and isometric views to reconstruct an interactive 3D model."
)

# ==========================================
# IMAGE READING
# ==========================================

def read_image(uploaded_file):

    data = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Unable to read image.")

    return image


# ==========================================
# PDF READING AND VIEW EXTRACTION
# ==========================================

def read_pdf_views(uploaded_file):
    """
    Render page one and extract the four drawing regions.
    Crop coordinates are normalized to the page and match the
    supplied SolidWorks example layout.
    """
    try:
        document = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )
    except Exception as error:
        raise ValueError(f"Unable to open PDF: {error}")

    if document.page_count < 1:
        raise ValueError("The uploaded PDF contains no pages.")

    page = document.load_page(0)
    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(3, 3),
        colorspace=fitz.csRGB,
        alpha=False
    )
    page_image = cv2.imdecode(
        np.frombuffer(pixmap.tobytes("png"), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    if page_image is None:
        raise ValueError("Unable to render the first PDF page.")

    page_height, page_width = page_image.shape

    # Example layout: front upper-left, side upper-right,
    # top lower-left, isometric lower-right.
    regions = {
        "front": (0.12, 0.04, 0.43, 0.30),
        "side": (0.72, 0.04, 0.97, 0.30),
        "top": (0.08, 0.62, 0.43, 0.94),
        "isometric": (0.66, 0.48, 0.99, 0.94),
    }

    views = {}
    for name, (x1, y1, x2, y2) in regions.items():
        left = max(0, int(x1 * page_width))
        upper = max(0, int(y1 * page_height))
        right = min(page_width, int(x2 * page_width))
        lower = min(page_height, int(y2 * page_height))
        crop = page_image[upper:lower, left:right]

        if crop.size == 0:
            raise ValueError(f"Could not extract the {name} view.")

        views[name] = crop

    return (
        views["front"],
        views["top"],
        views["side"],
        views["isometric"]
    )


# ==========================================
# OUTLINE DETECTION
# ==========================================

def extract_silhouette(image, resolution, gap):

    # Convert dark lines to white foreground
    _, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Close small gaps in the drawing
    kernel = np.ones(
        (gap, gap),
        dtype=np.uint8
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Detect outer boundaries
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No outline detected.")

    # Select the largest object
    largest = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(largest) < 20:
        raise ValueError(
            "No suitable closed outline found."
        )

    # Fill the outline
    mask = np.zeros_like(binary)

    cv2.drawContours(
        mask,
        [largest],
        -1,
        255,
        thickness=cv2.FILLED
    )

    # Remove unnecessary white space
    x, y, w, h = cv2.boundingRect(largest)

    mask = mask[y:y+h, x:x+w]

    # Normalize all views
    mask = cv2.resize(
        mask,
        (resolution, resolution),
        interpolation=cv2.INTER_NEAREST
    )

    return mask > 127


# ==========================================
# 3D RECONSTRUCTION
# ==========================================

def reconstruct_3d(front, top, side):

    # Coordinate system:
    # X = Width
    # Y = Depth
    # Z = Height

    front = np.flipud(front).T

    top = np.flipud(top).T

    side = np.flipud(side).T

    # Expand the views into 3D space
    front_volume = front[:, None, :]

    top_volume = top[:, :, None]

    side_volume = side[None, :, :]

    # Intersection of the three projections
    volume = (
        front_volume
        & top_volume
        & side_volume
    )

    return volume


# ==========================================
# CREATE SURFACE MESH
# ==========================================

def create_mesh(volume, dimensions):

    if not np.any(volume):
        raise ValueError(
            "The three views do not form a valid model."
        )

    spacing = (
        np.array(dimensions)
        / np.array(volume.shape)
    )

    # Padding creates a closed outer surface
    padded = np.pad(
        volume.astype(np.float32),
        1,
        mode="constant"
    )

    vertices, faces, normals, values = marching_cubes(
        padded,
        level=0.5,
        spacing=tuple(spacing),
        gradient_direction="ascent",
        allow_degenerate=False
    )

    vertices = vertices - spacing / 2

    return vertices, faces


# ==========================================
# INTERACTIVE 3D DISPLAY
# ==========================================

def display_model(vertices, faces, color, opacity):

    mesh = go.Mesh3d(

        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],

        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],

        color=color,
        opacity=opacity,

        flatshading=True,

        lighting=dict(
            ambient=0.5,
            diffuse=0.8,
            specular=0.3,
            roughness=0.5,
            fresnel=0.1
        ),

        lightposition=dict(
            x=100,
            y=-100,
            z=200
        ),

        name="Reconstructed Model"
    )

    fig = go.Figure(data=[mesh])

    fig.update_layout(

        height=650,

        margin=dict(
            l=0,
            r=0,
            t=10,
            b=0
        ),

        scene=dict(

            xaxis_title="Width (mm)",
            yaxis_title="Depth (mm)",
            zaxis_title="Height (mm)",

            aspectmode="data",

            dragmode="orbit",

            camera=dict(
                eye=dict(
                    x=1.6,
                    y=-1.8,
                    z=1.4
                )
            )
        )
    )

    return fig


# ==========================================
# STL FILE EXPORT
# ==========================================

def export_stl(vertices, faces):

    triangles = vertices[faces]

    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0]
    )

    lengths = np.linalg.norm(
        normals,
        axis=1
    )

    lengths[lengths == 0] = 1

    normals = normals / lengths[:, None]

    header = b"RVCE CAEG 3D Model".ljust(
        80,
        b" "
    )

    stl = bytearray(header)

    stl.extend(
        struct.pack("<I", len(faces))
    )

    for normal, triangle in zip(
        normals,
        triangles
    ):

        values = np.concatenate(
            (normal, triangle.flatten())
        )

        stl.extend(
            struct.pack(
                "<12fH",
                *values,
                0
            )
        )

    return bytes(stl)


# ==========================================
# BUILT-IN SAMPLE DRAWINGS
# ==========================================

def sample_images():

    front = np.full(
        (220, 220), 255, dtype=np.uint8
    )

    top = front.copy()
    side = front.copy()

    points = np.array([

        [20, 20],
        [110, 20],
        [110, 110],
        [200, 110],
        [200, 200],
        [20, 200]

    ], dtype=np.int32)

    # Front view of a stepped block
    cv2.polylines(
        front,
        [points],
        True,
        0,
        3
    )

    # Top view
    cv2.rectangle(
        top,
        (20, 40),
        (200, 180),
        0,
        3
    )

    cv2.line(
        top,
        (110, 40),
        (110, 180),
        0,
        3
    )

    # Right-side view
    cv2.rectangle(
        side,
        (40, 20),
        (180, 200),
        0,
        3
    )

    cv2.line(
        side,
        (40, 110),
        (180, 110),
        0,
        3
    )

    return front, top, side


# ==========================================
# SIDEBAR CONTROLS
# ==========================================

st.sidebar.header("Model Settings")

resolution = st.sidebar.slider(
    "Model Resolution",
    min_value=30,
    max_value=150,
    value=80,
    step=10
)

width = st.sidebar.number_input(
    "Width (mm)",
    min_value=1.0,
    value=80.0
)

depth = st.sidebar.number_input(
    "Depth (mm)",
    min_value=1.0,
    value=60.0
)

height = st.sidebar.number_input(
    "Height (mm)",
    min_value=1.0,
    value=50.0
)

color = st.sidebar.color_picker(
    "Model Colour",
    "#4682B4"
)

opacity = st.sidebar.slider(
    "Opacity",
    0.1,
    1.0,
    1.0
)

gap = st.sidebar.slider(
    "Close Outline Gaps",
    1,
    15,
    3,
    step=2
)

flip_top = st.sidebar.checkbox(
    "Flip Top View Vertically"
)

flip_side = st.sidebar.checkbox(
    "Mirror Side View Horizontally"
)

# ==========================================
# SINGLE PDF UPLOAD SECTION
# ==========================================

st.header("1. Upload Engineering Drawing PDF")

pdf_file = st.file_uploader(
    "Upload one PDF containing all four views",
    type=["pdf"],
    key="drawing_pdf"
)

if pdf_file is None:
    st.info("Upload a single PDF to continue.")
    st.stop()

try:
    images = read_pdf_views(pdf_file)
except Exception as error:
    st.error(str(error))
    st.warning(
        "The first page should use the supplied layout: "
        "front upper-left, side upper-right, top lower-left, "
        "and isometric lower-right."
    )
    st.stop()


# ==========================================
# SHOW THE FOUR EXTRACTED VIEWS
# ==========================================

st.subheader("Extracted Drawing Views")
st.caption("All four views are extracted from this one PDF. The front, top, and side orthographic views drive reconstruction; the isometric view is displayed as a visual reference.")

col1, col2 = st.columns(2)

with col1:
    st.image(images[0], caption="Front View", use_container_width=True)
    st.image(images[1], caption="Top View", use_container_width=True)

with col2:
    st.image(images[2], caption="Side View", use_container_width=True)
    st.image(images[3], caption="Isometric View (reference)", use_container_width=True)


# ==========================================
# PROCESS THE UPLOADED IMAGES
# ==========================================

try:

    front = extract_silhouette(
        images[0],
        resolution,
        gap
    )

    top = extract_silhouette(
        images[1],
        resolution,
        gap
    )

    side = extract_silhouette(
        images[2],
        resolution,
        gap
    )

    if flip_top:
        top = np.flipud(top)

    if flip_side:
        side = np.fliplr(side)

    # Show detected silhouettes
    st.header("2. Detected Object Outlines")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.image(
            front.astype(np.uint8) * 255,
            caption="Processed Front View"
        )

    with col2:

        st.image(
            top.astype(np.uint8) * 255,
            caption="Processed Top View"
        )

    with col3:

        st.image(
            side.astype(np.uint8) * 255,
            caption="Processed Side View"
        )

    # Generate 3D volume
    volume = reconstruct_3d(
        front,
        top,
        side
    )

    # Generate surface mesh
    vertices, faces = create_mesh(
        volume,
        (width, depth, height)
    )

    # ======================================
    # DISPLAY GENERATED MODEL
    # ======================================

    st.header("3. Generated 3D Model")

    fig = display_model(
        vertices,
        faces,
        color,
        opacity
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "3D model generated successfully!"
    )

    # ======================================
    # MODEL INFORMATION
    # ======================================

    st.header("4. Model Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Width",
        f"{width} mm"
    )

    col2.metric(
        "Depth",
        f"{depth} mm"
    )

    col3.metric(
        "Height",
        f"{height} mm"
    )

    voxel_volume = (
        width * depth * height
        / resolution**3
    )

    estimated_volume = (
        np.count_nonzero(volume)
        * voxel_volume
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mesh Vertices",
        len(vertices)
    )

    col2.metric(
        "Mesh Faces",
        len(faces)
    )

    col3.metric(
        "Estimated Volume",
        f"{estimated_volume:.2f} mm³"
    )

    # ======================================
    # DOWNLOAD MODEL
    # ======================================

    st.header("5. Download 3D Model")

    st.download_button(

        label="Download STL Model",

        data=export_stl(
            vertices,
            faces
        ),

        file_name="CAEG_3D_Model.stl",

        mime="application/octet-stream"
    )

except Exception as error:

    st.error(
        f"Reconstruction failed: {error}"
    )

    st.warning(
        "Check image orientation and "
        "ensure the outer boundaries are closed."
    )

st.divider()

st.markdown(
    "<center>RV College of Engineering"
    "<br>Go Change the World</center>",
    unsafe_allow_html=True
)
