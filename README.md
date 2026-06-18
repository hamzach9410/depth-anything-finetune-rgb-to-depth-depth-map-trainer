# Depth Estimation — Fine-tuned on COCO & Places365

Fine-tunes [depth-anything-small-hf](https://huggingface.co/LiheYoung/depth-anything-small-hf) to produce depth maps from RGB images. Includes a Gradio GUI for real-time inference. Optimized for RTX 4060 8GB.

## What It Does

- Takes any RGB image as input
- Outputs a grayscale depth map (near = bright, far = dark)
- Fine-tuned on COCO 2017 + Places365 datasets (~41,500 images)
- Serves predictions through a local Gradio web interface

## Requirements

- Python 3.8–3.11
- NVIDIA GPU (RTX 4060 8GB recommended) or CPU
- 5GB+ free disk space (excluding datasets)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Download Datasets
```bash
python working_download.py
# Choose option 3 for both COCO + Places365 (~2.2GB)
```

### 2. Train the Model
```bash
python train_optimized.py
# ~45–60 minutes on RTX 4060
# Model saved to: ./models/depth-anything-trained
```

### 3. Run the App
```bash
python app.py
# Open: http://localhost:7860
```

## Project Structure

```
├── train_optimized.py     # Fine-tuning script
├── working_download.py    # Dataset downloader (COCO + Places365)
├── app.py                 # Gradio GUI
├── requirements.txt
├── datasets/              # Downloaded datasets (not in git)
└── models/                # Trained model checkpoints (not in git)
```

## Training Config (RTX 4060)

| Setting | Value |
|---|---|
| Base model | depth-anything-small-hf |
| Images | 10,000 |
| Epochs | 5 |
| Batch size | 6 |
| Mixed precision | fp16 |
| VRAM usage | ~7.5GB |
| Training time | 45–60 min |

## Notes

- `datasets/` and `models/` are excluded from git (see `.gitignore`) — run the download and training scripts to regenerate them
- CPU training works but is much slower — reduce image count in `find_images()` if needed
