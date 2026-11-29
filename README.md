# Automated Retinal Blood Vessel Segmentation Using Digital Image Processing

Python implementation of an edge-based pipeline for segmenting blood vessels
in retinal fundus images using OpenCV and NumPy.

[View the project on my portfolio](https://portfolio.ssivanujan2021.workers.dev/portfolio/automated-retinal-blood-vessel-segmentation-using-digital-image-processing/).

## Repository contents

| File | Purpose |
| --- | --- |
| `Training.py` | Runs the pipeline on the designing/training split, processing up to 200 image-mask pairs by default. |
| `Validation.py` | Runs the pipeline on the validation split, processing up to 100 image-mask pairs by default. |
| `requirements.txt` | Python dependencies. |

Both scripts use a classical image-processing algorithm. The training script
evaluates the designing split; it does not fit a machine-learning model or save
learned weights. The original segmentation code and parameters are preserved.

## Processing pipeline

1. Estimate the fundus field of view (FOV).
2. Extract the green channel and enhance contrast with CLAHE.
3. Remove the Gaussian-smoothed background and normalize within the FOV.
4. Invert and smooth the enhanced image.
5. Compute Scharr gradients and apply automatic Canny edge thresholds.
6. Refine the mask with dilation, morphological closing and opening, Gaussian
   smoothing, thresholding, and gap bridging.
7. Apply the FOV mask and remove small connected components.
8. Compare the prediction against its ground truth using Dice and IoU.

The batch functions use a background blur kernel of 41, Canny sigma of 0.33,
closing kernel of 3 with two iterations, dilation kernel of 3 with one iteration,
and minimum component area of 10 pixels.

## Setup

Use Python 3 with `pip`. Creating a virtual environment is recommended:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Prepare the dataset

Supply your own fundus images and corresponding ground-truth masks. The dataset
and generated results are not included in this repository.

Images and masks must have **identical filenames and matching dimensions**. The
scripts recognize `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, and `.tiff` extensions;
each file must also be readable by your OpenCV installation. Ground-truth masks
should be binary, because all nonzero pixels are treated as foreground.

An example layout is:

```text
data/
  designing/
    images/
      retina_001.png
    masks/
      retina_001.png
  validation/
    images/
      retina_101.png
    masks/
      retina_101.png
```

## Run

The original scripts contain absolute Windows dataset paths. Before running,
update `images_dir`, `masks_dir`, and `out_dir` in the `if __name__ == "__main__":`
block at the end of each script to point to your local folders. For example, in
`Training.py`:

```python
images_dir = "data/designing/images"
masks_dir = "data/designing/masks"
out_dir = "outputs/training"
```

In `Validation.py`, use `data/validation/images`, `data/validation/masks`, and
`outputs/validation` respectively. Run from the repository directory:

```powershell
python Training.py
python Validation.py
```

You can also call the batch function directly without editing the script:

```python
from Validation import run_validation

run_validation(
    images_dir="data/validation/images",
    masks_dir="data/validation/masks",
    out_dir="outputs/validation",
    max_images=100,
)
```

## Outputs and evaluation

For each processed image, the output directory contains:

- `<name>_pred.png`: predicted vessel mask.
- `<name>_gt_used.png`: ground-truth mask used for scoring.
- `<name>_overlay.png`: predicted foreground highlighted in green.
- `debug_steps/<name>/`: 21 intermediate processing images.

The console prints per-image Dice and IoU scores, followed by the processed
image count and the mean and standard deviation of each metric. Missing image
counterparts are skipped.

The scripts compare both normal and inverted ground-truth polarity and select
the version with the higher Dice score for each image. Dice and IoU are computed
across the full image, while the prediction is constrained to the estimated FOV.
Keep these choices in mind when comparing results with other implementations.
No dataset-level performance results are bundled with the source code.
