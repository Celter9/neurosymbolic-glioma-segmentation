# Architecture

```mermaid
flowchart TD
    A["🧠 MRI Brain Slice\n(.tif file)"]

    subgraph NP ["⚡ Neural Perception"]
        B["Preprocessing\n(normalize → tensor)"]
        C["U-Net\n(per-pixel tumor probability map)"]
        D["Thresholding\n(probability map → binary mask)"]
    end

    subgraph SR ["🔗 Symbolic Reasoning"]
        E["Feature Extraction\n(connected-component analysis:\narea, dimensions, lobe location)"]
        F["Knowledge Graph\n(tumor classification → graph traversal:\ntumor → requires_treatment → treatment → follows → outcome)"]
    end

    G["📊 Output\n(segmentation mask · overlay · confidence heatmap\ntumor measurements · reasoning path)"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

## Pipeline Explanation

**Neural Perception** — Preprocessing normalizes the raw MRI slice and converts it to a tensor; the U-Net then performs dense per-pixel inference to produce a tumor probability map, which is binarized via a confidence threshold to yield a clean segmentation mask.

**Symbolic Reasoning** — Connected-component analysis extracts quantitative tumor features (area, dimensions, and approximate lobe location) from the mask; those measurements are fed into a NetworkX knowledge graph that classifies the tumor and traverses explicit semantic relationships to produce a transparent, explainable care pathway.
