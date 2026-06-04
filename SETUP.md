# Local Setup — Brain Tumor (LGG) Segmentation & Analysis

This runs the Streamlit app locally on Windows. It does **not** need Colab or ngrok.

---

## What you need

- Python 3.10 or 3.11 (avoid 3.13)
- Git
- The trained **U-Net** weights file (see Step 4) — this is the one thing the repo does not include in a usable form.

---

## Steps

### 1. Clone and enter the repo
```bash
git clone https://github.com/Arya-Hari/neurosymbolic-ai-lgg-segmentation.git
cd neurosymbolic-ai-lgg-segmentation
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```
You should see `(venv)` in your prompt.

### 3. Install dependencies

**If you have an NVIDIA GPU (RTX 3050) — do this first for the CUDA build:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then install the rest:
```bash
pip install -r requirements.txt
```
(No GPU? Skip the CUDA line — `pip install -r requirements.txt` gives you the CPU build, which still works. One MRI slice is fast either way.)

### 4. Get the model weights (REQUIRED)
The app loads a file named exactly `unet_model.pth` from the same folder as `app.py`.

- Go to: https://huggingface.co/aryaash/lgg-segmentation-model
- Download the **U-Net** weights.
- Put the file in this folder and rename it to exactly:
  ```
  unet_model.pth
  ```

> Do **not** use `model/fpn_segmentation_weights.pth` from the repo. It is a different
> (FPN/backbone) architecture and will not load into the U-Net. If the U-Net file is
> missing from HuggingFace, ask the repo owner for their trained `unet_model.pth`.
> The app will show a clear error message if the file is missing or incompatible.

### 5. Place `app.py` here
Put the provided `app.py` in the same folder as `unet_model.pth`.
(It is the cleaned version of the code from `colab-streamlit-frontend.ipynb`.)

### 6. Run
```bash
streamlit run app.py
```
This opens http://localhost:8501 automatically.

### 7. Test
Upload a `.tif` MRI. A ready sample ships in the repo:
```
model/sample_mri.tif
```
You should see the original image, the predicted mask, the overlay, tumor measurements,
and the knowledge graph (the matched tumor class + suggested treatment are highlighted red).

---

## Folder layout when running
```
neurosymbolic-ai-lgg-segmentation/
├── app.py            <- provided cleaned app
├── unet_model.pth    <- you download + rename this (Step 4)
├── requirements.txt  <- provided
└── model/
    └── sample_mri.tif  <- test image
```

---

## Notes / what was changed from the original
- Extracted `app.py` out of the notebook (was trapped in a `%%writefile` cell).
- Model loading now shows a clear error instead of crashing if `unet_model.pth` is
  missing or is the wrong architecture.
- Model is cached (`@st.cache_resource`) so it doesn't reload on every interaction.
- Knowledge graph now highlights the actual matched tumor class + treatment node
  (the original passed a number, so nothing ever highlighted).
- ngrok is not used at all locally.

## Optional pieces (not needed to run the app)
- `knowledge_graph.py` — a separate Neo4j + Flask demo. Needs a running Neo4j database.
  Ignore it for a normal run/demo.
- `model/*.ipynb` — training notebooks. Need the Kaggle LGG dataset. Not needed to run.
