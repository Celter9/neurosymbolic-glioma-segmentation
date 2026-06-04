import io
import os
import warnings

warnings.filterwarnings("ignore")  # hide harmless torch/torchvision deprecation notices

import streamlit as st
import numpy as np
import torch
import tifffile as tiff  # noqa: F401
import cv2
import matplotlib
matplotlib.use("Agg")  # non-interactive backend; required for rendering inside Streamlit
import matplotlib.pyplot as plt
import networkx as nx
from skimage.segmentation import mark_boundaries
from torchvision.transforms import v2
from PIL import Image
import torch.nn as nn

WEIGHTS_FILE = "unet_model.pth"


# ---------------------------------------------------------------------------
# Model definition (U-Net)
# ---------------------------------------------------------------------------
class conv_relu(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.batchnorm1 = nn.BatchNorm2d(out_channels)
        self.batchnorm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.batchnorm1(self.conv1(x)))
        x = self.relu(self.batchnorm2(self.conv2(x)))
        return x


class upsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upconv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=2, padding=1),
        )

    def forward(self, x):
        return self.upconv(x)


def copy_crop(contract, expand):
    _, _, h, w = expand.shape
    contract = nn.functional.interpolate(contract, size=(h, w), mode="bilinear", align_corners=False)
    return torch.cat((contract, expand), dim=1)


class U_Net(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1 = conv_relu(3, 64)
        self.conv2 = conv_relu(64, 128)
        self.conv3 = conv_relu(128, 256)
        self.conv4 = conv_relu(256, 512)
        self.conv5 = conv_relu(512, 1024)
        self.upsample1 = upsample(1024, 512)
        self.conv6 = conv_relu(1024, 512)
        self.upsample2 = upsample(512, 256)
        self.conv7 = conv_relu(512, 256)
        self.upsample3 = upsample(256, 128)
        self.conv8 = conv_relu(256, 128)
        self.upsample4 = upsample(128, 64)
        self.conv9 = conv_relu(128, 64)
        self.conv1x1 = nn.Conv2d(64, num_classes, kernel_size=1, stride=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = self.conv1(x)
        x = self.downsample(x1)
        x2 = self.conv2(x)
        x = self.downsample(x2)
        x3 = self.conv3(x)
        x = self.downsample(x3)
        x4 = self.conv4(x)
        x = self.downsample(x4)
        x = self.conv5(x)
        x = self.upsample1(x)
        x = copy_crop(x4, x)
        x = self.conv6(x)
        x = self.upsample2(x)
        x = copy_crop(x3, x)
        x = self.conv7(x)
        x = self.upsample3(x)
        x = copy_crop(x2, x)
        x = self.conv8(x)
        x = self.upsample4(x)
        x = copy_crop(x1, x)
        x = self.conv9(x)
        x = self.conv1x1(x)
        x = self.sigmoid(x)
        return x


@st.cache_resource
def load_model():
    # Force CPU. The RTX 3050's 4 GB VRAM can be exhausted by this U-Net on full-size
    # slices, and Windows kills the process with no Python error (browser then shows
    # "connection refused"). CPU is slightly slower per image but stable and has far
    # more memory to work with. To re-enable GPU, set USE_GPU = True below.
    USE_GPU = False
    device = "cuda" if (USE_GPU and torch.cuda.is_available()) else "cpu"
    model = U_Net(num_classes=1).to(device)
    if not os.path.exists(WEIGHTS_FILE):
        return None, device, (
            f"Weights file '{WEIGHTS_FILE}' was not found next to app.py.\n\n"
            "Download the trained U-Net weights from "
            "https://huggingface.co/aryaash/lgg-segmentation-model , place the file in "
            "this folder, and rename it to exactly 'unet_model.pth'."
        )
    try:
        state = torch.load(WEIGHTS_FILE, map_location=device)
        model.load_state_dict(state)
        model.eval()
        return model, device, None
    except Exception as e:
        return None, device, (
            f"Failed to load '{WEIGHTS_FILE}' into the U-Net model.\n\nError: {e}"
        )


# ---------------------------------------------------------------------------
# Core inference + metric helpers
# ---------------------------------------------------------------------------
def preprocess_image(image_array, device):
    image = Image.fromarray(image_array)
    transform = v2.Compose([v2.ToTensor(), v2.ToDtype(torch.float32, scale=True)])
    return transform(image).unsqueeze(0).to(device)


def run_inference(model, device, pil_image, threshold):
    """Return (probability_map, binary_mask_at_original_size)."""
    img_array = np.array(pil_image.convert("RGB"))
    tensor = preprocess_image(img_array, device)
    with torch.no_grad():
        pred = model(tensor)
    prob = pred.squeeze(0).squeeze(0).cpu().numpy()
    binary = (prob > threshold).astype(np.uint8)
    binary_resized = cv2.resize(binary, (pil_image.size[0], pil_image.size[1]),
                                interpolation=cv2.INTER_NEAREST)
    # free GPU tensors promptly (matters on small-VRAM cards like a 4 GB RTX 3050)
    del tensor, pred
    if device == "cuda":
        torch.cuda.empty_cache()
    return prob, binary_resized


def dice_score(pred_mask, truth_mask):
    """Dice = 2*overlap / (pred_pixels + truth_pixels). Range 0..1."""
    pred = (pred_mask > 0).astype(np.uint8)
    truth = (truth_mask > 0).astype(np.uint8)
    # match sizes if needed
    if pred.shape != truth.shape:
        truth = cv2.resize(truth, (pred.shape[1], pred.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    overlap = np.sum(pred * truth)
    total = np.sum(pred) + np.sum(truth)
    if total == 0:
        return 1.0  # both empty = perfect agreement
    return (2.0 * overlap) / total


# ---------------------------------------------------------------------------
# Symbolic layer
# ---------------------------------------------------------------------------
def build_comprehensive_knowledge_graph():
    G = nx.DiGraph()
    for n in ["Large Tumor", "Medium Tumor", "Small Tumor", "Aggressive Tumor"]:
        G.add_node(n, type="Tumor")
    for n in ["Seizures", "Headaches", "Cognitive Impairment"]:
        G.add_node(n, type="Symptom")
    for n in ["IDH Mutation", "MGMT Methylation"]:
        G.add_node(n, type="Mutation")
    for n in ["Surgery", "Radiotherapy", "Chemotherapy", "Targeted Therapy"]:
        G.add_node(n, type="Treatment")
    for n in ["High Survival Rate", "Long Recovery Time", "Low Recurrence Risk"]:
        G.add_node(n, type="Outcome")
    G.add_edge("Large Tumor", "Surgery", relation="requires_treatment")
    G.add_edge("Medium Tumor", "Radiotherapy", relation="requires_treatment")
    G.add_edge("Small Tumor", "Radiotherapy", relation="requires_treatment")
    G.add_edge("Aggressive Tumor", "Chemotherapy", relation="requires_treatment")
    G.add_edge("Seizures", "Aggressive Tumor", relation="associated_with")
    G.add_edge("Headaches", "Large Tumor", relation="associated_with")
    G.add_edge("Cognitive Impairment", "Small Tumor", relation="associated_with")
    G.add_edge("IDH Mutation", "Targeted Therapy", relation="influences")
    G.add_edge("MGMT Methylation", "Chemotherapy", relation="influences")
    G.add_edge("Surgery", "High Survival Rate", relation="follows")
    G.add_edge("Radiotherapy", "Long Recovery Time", relation="follows")
    G.add_edge("Chemotherapy", "Low Recurrence Risk", relation="follows")
    return G


def classify_tumor(area_mm2, max_dim_mm):
    """Rule-based; thresholds are illustrative placeholders, not clinical criteria."""
    if area_mm2 > 1500:
        return "Aggressive Tumor"
    if max_dim_mm < 20:
        return "Small Tumor"
    elif max_dim_mm <= 40:
        return "Medium Tumor"
    else:
        return "Large Tumor"


def reason_over_graph(graph, tumor_class):
    treatment, outcome = None, None
    for _, tgt, data in graph.out_edges(tumor_class, data=True):
        if data.get("relation") == "requires_treatment":
            treatment = tgt
            break
    if treatment:
        for _, tgt, data in graph.out_edges(treatment, data=True):
            if data.get("relation") == "follows":
                outcome = tgt
                break
    return treatment, outcome


def draw_knowledge_graph(graph, highlighted_nodes=None):
    highlighted_nodes = highlighted_nodes or []
    type_color = {"Tumor": "#ff7675", "Symptom": "#ffeaa7", "Mutation": "#a29bfe",
                  "Treatment": "#74b9ff", "Outcome": "#55efc4"}
    fig, ax = plt.subplots(figsize=(11, 8))
    pos = nx.spring_layout(graph, seed=42, k=1.1)
    node_colors, edge_widths = [], []
    for node in graph.nodes:
        base = type_color.get(graph.nodes[node].get("type"), "#dfe6e9")
        node_colors.append("#d63031" if node in highlighted_nodes else base)
    for u, v in graph.edges:
        edge_widths.append(3.5 if (u in highlighted_nodes and v in highlighted_nodes) else 1.2)
    nx.draw(graph, pos, with_labels=True, node_color=node_colors, edge_color="#2d3436",
            node_size=1500, font_size=8, font_weight="bold", width=edge_widths,
            arrowsize=14, ax=ax)
    edge_labels = {(u, v): graph.edges[u, v]["relation"] for u, v in graph.edges}
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=6, ax=ax)
    ax.set_title("Symbolic Knowledge Graph (highlighted = active reasoning path)", fontsize=11)
    st.pyplot(fig)
    plt.close(fig)


def extract_tumor_info(binary_mask, pixel_spacing):
    binary_mask = (binary_mask > 0.5).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)
    sizes_px = stats[1:, cv2.CC_STAT_AREA]
    bboxes = stats[1:, :4]
    cents = centroids[1:]
    sizes_mm2 = sizes_px * (pixel_spacing ** 2)
    heights_mm = stats[1:, cv2.CC_STAT_HEIGHT] * pixel_spacing
    widths_mm = stats[1:, cv2.CC_STAT_WIDTH] * pixel_spacing
    return sizes_mm2, bboxes, cents, heights_mm, widths_mm


def determine_lobe(centroid, img_shape):
    h, w = img_shape[:2]
    x, y = centroid
    hemisphere = "Left Hemisphere" if x < w / 2 else "Right Hemisphere"
    if y < h / 3:
        region = "Frontal Lobe"
    elif y < 2 * h / 3:
        region = "Parietal Lobe"
    else:
        region = "Occipital/Temporal Lobe"
    return f"{region} ({hemisphere})"


def analyze_and_render(model, device, pil_image, prob, binary_resized, pixel_spacing):
    """Render the full single-slice analysis (used by both modes)."""
    img_array = np.array(pil_image.convert("RGB"))
    overlay = mark_boundaries(img_array, binary_resized, color=(1, 0, 0))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(pil_image, caption="Original MRI", use_container_width=True)
    with c2:
        st.image(binary_resized * 255, caption="Predicted Mask", use_container_width=True)
    with c3:
        st.image(overlay, caption="Overlay (boundary in red)", use_container_width=True)

    st.markdown("**Model Confidence Heatmap**")
    fig, ax = plt.subplots(figsize=(5, 5))
    hm = ax.imshow(prob, cmap="inferno", vmin=0, vmax=1)
    ax.axis("off")
    fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.04, label="tumor probability")
    st.pyplot(fig)
    plt.close(fig)

    sizes_mm2, bboxes, cents, heights_mm, widths_mm = extract_tumor_info(binary_resized, pixel_spacing)
    if len(sizes_mm2) == 0:
        st.warning("No tumor detected above the current threshold. Try lowering it in the sidebar.")
        return

    for i, (size_mm2, bbox, centroid, h_mm, w_mm) in enumerate(
        zip(sizes_mm2, bboxes, cents, heights_mm, widths_mm)
    ):
        lobe = determine_lobe(centroid, img_array.shape)
        max_dim = max(h_mm, w_mm)
        tumor_class = classify_tumor(size_mm2, max_dim)
        graph = build_comprehensive_knowledge_graph()
        treatment, outcome = reason_over_graph(graph, tumor_class)
        left, right = st.columns([1, 1.4])
        with left:
            st.markdown(f"**Region {i + 1}**")
            st.metric("Area", f"{size_mm2:.1f} mm sq")
            st.write(f"- Height: {h_mm:.1f} mm  |  Width: {w_mm:.1f} mm")
            st.write(f"- Location: **{lobe}**")
            st.write(f"- Classified as: **{tumor_class}**")
            st.success(f"Reasoning: {tumor_class} -> {treatment} -> {outcome}")
        with right:
            highlight = [n for n in (tumor_class, treatment, outcome) if n]
            draw_knowledge_graph(graph, highlighted_nodes=highlight)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Neurosymbolic LGG Analysis", layout="wide")
st.title("Neurosymbolic AI for Low-Grade Glioma Segmentation & Analysis")
st.markdown(
    "A **U-Net** segments the tumor (neural layer), then a **knowledge graph** derives a "
    "candidate care pathway from the measured features (symbolic layer)."
)

model, device, load_error = load_model()

st.sidebar.header("Settings")
st.sidebar.caption(f"Compute device: **{device.upper()}**")
mode = st.sidebar.radio("Mode", ["Single slice", "Batch (multiple slices)", "Accuracy check (Dice)"])
threshold = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)
pixel_spacing = st.sidebar.slider("Pixel spacing (mm/pixel)", 0.1, 2.0, 0.5, 0.1)
st.sidebar.info("Treatment suggestions are rule-based placeholders, not clinical advice.")

if load_error:
    st.error(load_error)
    st.stop()

# --- MODE 1: SINGLE SLICE ---------------------------------------------------
if mode == "Single slice":
    f = st.file_uploader("Upload a brain MRI slice (.tif)", type=["tif", "tiff"])
    if f is not None:
        pil = Image.open(f)
        prob, binary = run_inference(model, device, pil, threshold)
        analyze_and_render(model, device, pil, prob, binary, pixel_spacing)

# --- MODE 2: BATCH ----------------------------------------------------------
elif mode == "Batch (multiple slices)":
    st.markdown("Upload several slices from one patient. The app runs all of them, "
                "flags which contain a tumor, then lets you inspect any tumor slice in detail.")
    files = st.file_uploader("Upload MRI slices (.tif)", type=["tif", "tiff"],
                             accept_multiple_files=True)
    if files:
        # PASS 1: scan every slice but keep ONLY lightweight info (name + pixel count).
        # We deliberately do NOT store images/masks here, so memory stays flat even
        # for large batches. Raw bytes are kept so we can re-open a chosen slice later.
        scan = []  # (filename, tumor_pixels, raw_bytes)
        progress = st.progress(0.0)
        for idx, f in enumerate(files):
            raw = f.getvalue()  # bytes, cheap to keep
            pil = Image.open(io.BytesIO(raw))
            _, binary = run_inference(model, device, pil, threshold)
            scan.append((f.name, int(binary.sum()), raw))
            del pil, binary  # free immediately
            progress.progress((idx + 1) / len(files))
        progress.empty()

        tumor_slices = [s for s in scan if s[1] > 0]
        st.subheader("Summary")
        st.write(f"- Slices processed: **{len(scan)}**")
        st.write(f"- Slices with a detected tumor: **{len(tumor_slices)}**")

        st.markdown("**Per-slice detection** (tumor pixel count):")
        st.table({"Slice": [s[0] for s in scan], "Tumor pixels": [s[1] for s in scan]})

        if tumor_slices:
            # sort tumor slices largest-first so the default selection is the biggest
            tumor_slices.sort(key=lambda s: s[1], reverse=True)
            st.subheader("Detailed analysis")
            labels = [f"{s[0]}  ({s[1]} px)" for s in tumor_slices]
            choice = st.selectbox(
                "Choose a tumor slice to analyze in detail "
                "(sorted largest first):",
                range(len(tumor_slices)),
                format_func=lambda i: labels[i],
            )
            chosen = tumor_slices[choice]
            # PASS 2: re-open ONLY the chosen slice and analyze it in full.
            pil = Image.open(io.BytesIO(chosen[2]))
            prob, binary = run_inference(model, device, pil, threshold)
            analyze_and_render(model, device, pil, prob, binary, pixel_spacing)
        else:
            st.warning("No tumor detected in any slice above the current threshold. "
                       "Try lowering the threshold in the sidebar.")

# --- MODE 3: DICE / ACCURACY ------------------------------------------------
elif mode == "Accuracy check (Dice)":
    st.markdown(
        "Upload an MRI slice **and** its ground-truth mask (the `_mask.tif` file from the "
        "dataset). The app compares the model's prediction against the doctor's mask using "
        "the **Dice coefficient**: `2 x overlap / (predicted + ground truth)` pixels. "
        "Range 0 (no overlap) to 1 (perfect)."
    )
    cc1, cc2 = st.columns(2)
    with cc1:
        mri_file = st.file_uploader("MRI slice (.tif)", type=["tif", "tiff"], key="mri")
    with cc2:
        mask_file = st.file_uploader("Ground-truth mask (_mask.tif)", type=["tif", "tiff"], key="mask")

    if mri_file is not None and mask_file is not None:
        pil = Image.open(mri_file)
        prob, binary = run_inference(model, device, pil, threshold)

        truth = np.array(Image.open(mask_file).convert("L"))
        truth_bin = (truth > 0).astype(np.uint8)

        score = dice_score(binary, truth_bin)

        st.subheader("Accuracy")
        st.metric("Dice coefficient", f"{score:.3f}")
        if score >= 0.8:
            st.success("Strong overlap with the ground truth (>= 0.80, on par with the original paper).")
        elif score >= 0.5:
            st.info("Moderate overlap. Adjusting the threshold may improve it.")
        else:
            st.warning("Low overlap. This slice may be hard, or the threshold needs tuning.")

        img_array = np.array(pil.convert("RGB"))
        truth_resized = cv2.resize(truth_bin, (img_array.shape[1], img_array.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
        pred_overlay = mark_boundaries(img_array, binary, color=(1, 0, 0))       # red = prediction
        truth_overlay = mark_boundaries(img_array, truth_resized, color=(0, 1, 0))  # green = truth

        d1, d2, d3 = st.columns(3)
        with d1:
            st.image(pil, caption="Original MRI", use_container_width=True)
        with d2:
            st.image(pred_overlay, caption="Prediction (red)", use_container_width=True)
        with d3:
            st.image(truth_overlay, caption="Ground truth (green)", use_container_width=True)
        st.caption("Where red and green agree, the model matched the doctor's mask.")
