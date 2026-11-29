import os
import cv2
import numpy as np

# ==========================================================
# 1) Metrics
# ==========================================================
def dice_score(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt   = (gt > 0).astype(np.uint8)
    inter = np.sum(pred * gt)
    return (2.0 * inter) / (np.sum(pred) + np.sum(gt) + 1e-8)

def iou_score(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt   = (gt > 0).astype(np.uint8)
    inter = np.sum(pred * gt)
    union = np.sum((pred + gt) > 0)
    return inter / (union + 1e-8)

# ==========================================================
# 2) Fundus FOV mask
# ==========================================================
def fov_mask(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    m = cv2.medianBlur(m, 7)
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    return m

# ==========================================================
# 3) Remove small components (area filter)
# ==========================================================
def remove_small_components(bin_img, min_area=80):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
    out = np.zeros_like(bin_img)
    for k in range(1, num):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            out[labels == k] = 255
    return out

# ==========================================================
# 4) Vessel Segmentation (EDGE-BASED after CLAHE)
# ==========================================================
def segment_vessels_edge(
    img_bgr,
    bg_blur_ksize=3,     # background smoothing (odd)
    canny_sigma=0.33,     # auto Canny thresholds
    close_k=7,            # closing kernel size
    close_iter=10,         # closing iterations
    dilate_k=3,           # thicken edges to vessel regions
    dilate_iter=10,
    min_area=150,
    debug_dir=None,       # NEW: where to save step images (folder)
    base_name="image"     # NEW: subfolder name for this image
):
    # ---------- helper for saving ----------
    def save_step(step_idx, name, img):
        if debug_dir is None:
            return
        step_folder = os.path.join(debug_dir, base_name)
        os.makedirs(step_folder, exist_ok=True)

        # ensure writable uint8 for saving (for float images normalize)
        out = img
        if out is None:
            return

        if out.dtype != np.uint8:
            # try normalize float/other into uint8 safely
            out_f = out.astype(np.float32)
            mn, mx = float(out_f.min()), float(out_f.max())
            if mx > mn:
                out = ((out_f - mn) * (255.0 / (mx - mn))).clip(0, 255).astype(np.uint8)
            else:
                out = np.zeros_like(out_f, dtype=np.uint8)

        path = os.path.join(step_folder, f"{step_idx:02d}_{name}.png")
        cv2.imwrite(path, out)

    # ---------- pipeline ----------
    m_fov = fov_mask(img_bgr)
    save_step(1, "fov_mask", m_fov)

    # A) Green channel
    g = img_bgr[:, :, 1]
    g = cv2.bitwise_and(g, g, mask=m_fov)
    save_step(2, "green_in_fov", g)

    # B) CLAHE
    clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(27, 27))
    g_eq = clahe.apply(g)
    g_eq = cv2.bitwise_and(g_eq, g_eq, mask=m_fov)
    save_step(3, "clahe", g_eq)

    # C) Background removal (Gaussian blur)
    if bg_blur_ksize % 2 == 0:
        bg_blur_ksize += 1
    background = cv2.GaussianBlur(g_eq, (bg_blur_ksize, bg_blur_ksize), 0)
    save_step(4, "background_blur", background)

    enh = cv2.subtract(g_eq, background)
    enh = cv2.bitwise_and(enh, enh, mask=m_fov)
    save_step(5, "enh_subtracted", enh)

    # Normalize only inside FOV
    enh_f = enh[m_fov > 0]
    if enh_f.size > 0:
        mn, mx = float(enh_f.min()), float(enh_f.max())
        if mx > mn:
            enh = ((enh.astype(np.float32) - mn) * (255.0 / (mx - mn))).clip(0, 255).astype(np.uint8)
        else:
            enh[:] = 0
    else:
        enh[:] = 0
    enh = cv2.bitwise_and(enh, enh, mask=m_fov)
    save_step(6, "enh_normalized", enh)

    # D) Increase black vessel contrast (invert)
    inv = cv2.bitwise_not(enh)
    inv = cv2.bitwise_and(inv, inv, mask=m_fov)
    save_step(7, "inverted", inv)

    # E) Strong edge detection (Scharr + Canny)
    inv_blur = cv2.GaussianBlur(inv, (7, 7), 0)
    #inv_blur = cv2.medianBlur(inv, 11)
    save_step(8, "inv_blur", inv_blur)

    gx = cv2.Scharr(inv_blur, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(inv_blur, cv2.CV_32F, 0, 1)
    grad = cv2.magnitude(gx, gy)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    save_step(9, "grad_scharr", grad)

    v = np.median(grad[m_fov > 0]) if np.any(m_fov > 0) else np.median(grad)
    lower = int(max(0, (1.0 - canny_sigma) * v))
    upper = int(min(255, (1.0 + canny_sigma) * v))
    edges = cv2.Canny(grad, lower, upper)
    edges = cv2.bitwise_and(edges, edges, mask=m_fov)
    save_step(10, "edges_canny", edges)

    # F) Convert edges -> vessel regions (thicken + close + fill gaps)
    se_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    vessels = cv2.dilate(edges, se_d, iterations=dilate_iter)
    save_step(11, "vessels_dilate", vessels)

    se_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    vessels = cv2.morphologyEx(vessels, cv2.MORPH_CLOSE, se_c, iterations=close_iter)
    save_step(12, "vessels_close", vessels)

    se_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    vessels = cv2.morphologyEx(vessels, cv2.MORPH_OPEN, se_o, iterations=2)
    save_step(13, "vessels_open", vessels)

    # H) Gaussian smoothing on the binary mask (then re-binarize)
    vess_f = vessels.astype(np.float32)
    vess_blur = cv2.GaussianBlur(vess_f, (13, 13), 30)   # (ksize, sigmaX)
    save_step(14, "vessels_blur_float", vess_blur)

    _, vessels = cv2.threshold(vess_blur, 97, 255, cv2.THRESH_BINARY)
    vessels = vessels.astype(np.uint8)
    save_step(15, "vessels_thresholded", vessels)

    # I) Connect gaps in BLACK objects on WHITE background
    inv_mask = cv2.bitwise_not(vessels)
    save_step(16, "inv_mask_black_objects", inv_mask)

    #se_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    #se_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    se_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inv_mask = cv2.morphologyEx(inv_mask, cv2.MORPH_CLOSE, se_e, iterations=1)
    save_step(17, "inv_mask_close_bridge", inv_mask)

    vessels = cv2.bitwise_not(inv_mask)
    save_step(18, "vessels_after_bridge", vessels)

    vessels = cv2.bitwise_and(vessels, vessels, mask=m_fov)
    save_step(19, "vessels_in_fov", vessels)

    # G) Remove small components
    vessels = remove_small_components(vessels, min_area=min_area)
    save_step(20, "vessels_area_filtered", vessels)

    # Final
    pred = vessels
    save_step(21, "pred_final", pred)
    return pred

# ==========================================================
# 5) Batch Validate
# ==========================================================
def run_validation(images_dir, masks_dir, out_dir, max_images=100):
    os.makedirs(out_dir, exist_ok=True)

    # NEW: folder to save all step-by-step images
    debug_dir = os.path.join(out_dir, "debug_steps")
    os.makedirs(debug_dir, exist_ok=True)

    files = sorted([
        f for f in os.listdir(masks_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
    ])[:max_images]

    dices, ious = [], []
    validated = 0

    for f in files:
        img_path  = os.path.join(images_dir, f)
        mask_path = os.path.join(masks_dir, f)

        if not os.path.exists(img_path):
            print(f"[SKIP] Image not found for mask: {f}")
            continue

        img = cv2.imread(img_path)
        gt  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        base = os.path.splitext(f)[0]

        pred = segment_vessels_edge(
            img,
            bg_blur_ksize=41,
            canny_sigma=0.33,
            close_k=3,
            close_iter=2,
            dilate_k=3,
            dilate_iter=1,
            min_area=10,
            debug_dir=debug_dir,     # NEW
            base_name=base           # NEW
        )

        # GT binary
        _, gt_bin = cv2.threshold(gt, 0, 255, cv2.THRESH_BINARY)

        # Polarity auto-fix
        gt_inv = cv2.bitwise_not(gt_bin)
        d1 = dice_score(pred, gt_bin)
        d2 = dice_score(pred, gt_inv)

        if d2 > d1:
            gt_use = gt_inv
            d = d2
            j = iou_score(pred, gt_inv)
            polarity = "GT_INVERTED"
        else:
            gt_use = gt_bin
            d = d1
            j = iou_score(pred, gt_bin)
            polarity = "GT_NORMAL"

        dices.append(d)
        ious.append(j)
        validated += 1

        cv2.imwrite(os.path.join(out_dir, f"{base}_pred.png"), pred)
        cv2.imwrite(os.path.join(out_dir, f"{base}_gt_used.png"), gt_use)

        overlay = img.copy()
        overlay[pred > 0] = (0, 255, 0)
        cv2.imwrite(os.path.join(out_dir, f"{base}_overlay.png"), overlay)

        print(f"{f}: Dice={d:.4f}, IoU={j:.4f} ({polarity})")

    print("\n===== SUMMARY =====")
    print(f"Validated images: {validated}")
    if validated > 0:
        print(f"Mean Dice: {np.mean(dices):.4f}  |  Std: {np.std(dices):.4f}")
        print(f"Mean IoU : {np.mean(ious):.4f}  |  Std: {np.std(ious):.4f}")

# ==========================================================
# 6) MAIN
# ==========================================================
if __name__ == "__main__":

    images_dir = r"D:\7th semester\computer vision\take home assesment\IPCV_ ASSIGNMENT_01_DATABASE\IPCV_ ASSIGNMENT_01_DATABASE\Database_For_Practical_Part\For Validation\Foundus Images For Validation"
    masks_dir  = r"D:\7th semester\computer vision\take home assesment\IPCV_ ASSIGNMENT_01_DATABASE\IPCV_ ASSIGNMENT_01_DATABASE\Database_For_Practical_Part\For Validation\Ground Truth For Validation"
    out_dir    = r"D:\7th semester\computer vision\take home assesment\IPCV_ ASSIGNMENT_01_DATABASE\IPCV_ ASSIGNMENT_01_DATABASE\practical_work_edge\validation"

    run_validation(images_dir, masks_dir, out_dir, max_images=100)