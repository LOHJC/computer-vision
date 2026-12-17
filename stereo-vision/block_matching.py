import cv2 as cv
import numpy as np
import re
import argparse
import matplotlib.pyplot as plt


# read the calib.txt
def load_K():
    with open(CALIB_PATH, "r") as f:
        lines = f.readlines()
        cam0_K = None
        cam1_K = None
        for line in lines:
            if "cam0" in line:
                inner_text = re.search(r"\[(.*?)\]", line).group(1)
                rows = inner_text.split(";")
                cam0_K = np.array(
                    [[float(val) for val in row.split()] for row in rows]
                ).reshape(3, 3)
            if "cam1" in line:
                inner_text = re.search(r"\[(.*?)\]", line).group(1)
                rows = inner_text.split(";")
                cam1_K = np.array(
                    [[float(val) for val in row.split()] for row in rows]
                ).reshape(3, 3)

            if cam0_K is not None and cam1_K is not None:
                break
        return cam0_K, cam1_K


def load_baseline():
    baseline = None
    with open(CALIB_PATH, "r") as f:
        lines = f.readlines()
        for line in lines:
            if "baseline" in line:
                baseline = float(line.replace("baseline=", ""))
                break

    return baseline


def load_disp_min_max():
    vmin, vmax = None, None
    with open(CALIB_PATH, "r") as f:
        lines = f.readlines()
        for line in lines:
            if "vmin" in line:
                vmin = float(line.replace("vmin=", ""))
            if "vmax" in line:
                vmax = float(line.replace("vmax=", ""))
    return vmin, vmax


def load_image(path, resize_factor=1.0, color=False):
    if color:
        img = cv.imread(path, cv.IMREAD_COLOR)
    else:
        img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if resize_factor != 1.0:
        img = cv.resize(img, (0, 0), fx=resize_factor, fy=resize_factor)
    return img


def block_matching(img_left, img_right, window_size=101, max_disp=64):
    h, w = img_left.shape
    half = window_size // 2
    disparity = np.zeros((h, w), dtype=np.float32)

    for y in range(half, h - half):
        for x in range(half, w - half):
            # left patch
            patch_left = img_left[y - half : y + half + 1, x - half : x + half + 1]

            best_score = float("inf")
            best_disp = 0

            # search disparity range
            for d in range(max_disp):
                xr = x - d
                if xr - half < 0:
                    break
                patch_right = img_right[
                    y - half : y + half + 1, xr - half : xr + half + 1
                ]

                # SSD cost
                diff = patch_left.astype(np.float32) - patch_right.astype(np.float32)
                score = np.sum(diff * diff)

                if score < best_score:
                    best_score = score
                    best_disp = d

            disparity[y, x] = best_disp

    return disparity


def block_matching_vectorized(
    img_left, img_right, window_size=15, min_disp=0, max_disp=64
):
    h, w = img_left.shape
    disparity = np.zeros((h, w), dtype=np.float32)
    min_ssd = np.full((h, w), float("inf"), dtype=np.float32)

    # 1. Convert to float32 once to avoid overhead inside the loop
    img_l_f = img_left.astype(np.float32)
    img_r_f = img_right.astype(np.float32)

    # 2. Only loop over the disparities (e.g., 64 iterations instead of millions)
    for d in range(min_disp, max_disp + 1):
        # Shift the right image to the right by 'd' pixels
        # Fill empty padding on the left edge with zeros
        shifted_right = np.zeros_like(img_r_f)
        shifted_right[:, d:] = img_r_f[:, : w - d]

        # Calculate raw squared pixel differences
        pixel_diff_sq = (img_l_f - shifted_right) ** 2

        # 3. Use a Box Filter to aggregate patch costs instantly!
        # This replaces the nested loops over the window_size patch
        ssd_map = cv.boxFilter(
            pixel_diff_sq, -1, (window_size, window_size), normalize=False
        )

        # 4. Update pixel coordinates where this disparity yields a better score
        better_mask = ssd_map < min_ssd
        min_ssd[better_mask] = ssd_map[better_mask]
        disparity[better_mask] = d

    # 5. Clean up boundary margins where windows fell off the image frame
    half = window_size // 2
    disparity[:half, :] = 0
    disparity[-half:, :] = 0
    disparity[:, :half] = 0
    disparity[:, -half:] = 0

    return disparity


def compute_depth_map(disparity, focal_length, baseline, disp_min, disp_max):
    # Initialize a blank depth map with zeros
    depth_map = np.zeros_like(disparity, dtype=np.float32)

    # Identify valid disparity pixels (avoid division by zero or negative noise)
    valid_mask = (disparity >= disp_min) & (disparity <= disp_max)

    # Apply the fundamental stereo equation: Z = (B * f) / d
    depth_map[valid_mask] = (baseline * focal_length) / disparity[valid_mask]

    depth_min = (
        baseline * focal_length
    ) / disp_max  # (536.62 * 1733.74) / 142 = ~6552 mm
    depth_max = (
        baseline * focal_length
    ) / disp_min  # (536.62 * 1733.74) / 55  = ~16916 mm

    return depth_map, depth_min, depth_max


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--img_root", default="artroom1", help="Root path for the images"
    )
    parser.add_argument(
        "--resize_factor", type=float, default=1.0, help="Resize factor for the images"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Matching threshold"
    )
    args = parser.parse_args()

    IMG_ROOT_PATH = args.img_root
    IMG_LEFT_PATH = f"{IMG_ROOT_PATH}/im0.png"
    IMG_RIGHT_PATH = f"{IMG_ROOT_PATH}/im1.png"
    CALIB_PATH = f"{IMG_ROOT_PATH}/calib.txt"
    RESIZE_FACTOR = args.resize_factor
    MATCHING_THRESHOLD = args.threshold

    img_left = load_image(IMG_LEFT_PATH, resize_factor=RESIZE_FACTOR)
    img_right = load_image(IMG_RIGHT_PATH, resize_factor=RESIZE_FACTOR)
    img_left_color = load_image(IMG_LEFT_PATH, resize_factor=RESIZE_FACTOR, color=True)
    img_right_color = load_image(
        IMG_RIGHT_PATH, resize_factor=RESIZE_FACTOR, color=True
    )
    img_left_K, img_right_K = load_K()
    if RESIZE_FACTOR != 1.0:
        img_left_K[0:2, :] *= RESIZE_FACTOR
        img_right_K[0:2, :] *= RESIZE_FACTOR
    print(f"img_left_K: {img_left_K}")
    print(f"img_right_K: {img_right_K}")

    # rectify images
    dist_left = dist_right = np.zeros(5)  # chcked the calib.txt is 0
    R = np.eye(3)
    T = np.array([[-load_baseline()], [0], [0]], dtype=np.float64)
    R0, R1, P0, P1, Q, _, _ = cv.stereoRectify(
        img_left_K,
        dist_left,
        img_right_K,
        dist_right,
        (img_left.shape[1], img_left.shape[0]),
        R,
        T,
        flags=cv.CALIB_ZERO_DISPARITY,
        alpha=-1,
    )
    # Left camera map
    map0x, map0y = cv.initUndistortRectifyMap(
        img_left_K,
        dist_left,
        R0,
        P0,
        (img_left.shape[1], img_left.shape[0]),
        cv.CV_32FC1,
    )

    # Right camera map
    map1x, map1y = cv.initUndistortRectifyMap(
        img_right_K,
        dist_right,
        R1,
        P1,
        (img_right.shape[1], img_right.shape[0]),
        cv.CV_32FC1,
    )

    img_left_rect = cv.remap(img_left, map0x, map0y, cv.INTER_LINEAR)
    img_right_rect = cv.remap(img_right, map1x, map1y, cv.INTER_LINEAR)
    img_left_color_rect = cv.remap(img_left_color, map0x, map0y, cv.INTER_LINEAR)
    img_right_color_rect = cv.remap(img_right_color, map1x, map1y, cv.INTER_LINEAR)

    show_rectified = False
    if show_rectified:
        cv.namedWindow("Left Rectified", cv.WINDOW_NORMAL)
        cv.namedWindow("Right Rectified", cv.WINDOW_NORMAL)
        cv.imshow("Left Rectified", img_left_rect)
        cv.imshow("Right Rectified", img_right_rect)
        cv.waitKey(0)
        cv.destroyAllWindows()

    # block matching
    disp_min, disp_max = load_disp_min_max()
    if RESIZE_FACTOR != 1.0:
        disp_min *= RESIZE_FACTOR
        disp_max *= RESIZE_FACTOR
    disparity = block_matching_vectorized(
        img_left_rect,
        img_right_rect,
        window_size=21,
        min_disp=int(disp_min),
        max_disp=int(disp_max),
    )

    # form 3d depth map
    focal_length = img_left_K[0, 0]
    baseline = load_baseline()
    print(f"Focal Length: {focal_length}")
    print(f"Baseline: {baseline}")

    # Generate your depth grid
    depth, depth_min, depth_max = compute_depth_map(
        disparity, focal_length, baseline, disp_min, disp_max
    )

    # visualize
    fig, axes = plt.subplots(2, 2, figsize=(14, 6))

    axes[0, 0].imshow(cv.cvtColor(img_left_color_rect, cv.COLOR_BGR2RGB))
    axes[0, 0].set_title("Left Rectified")
    axes[0, 1].imshow(cv.cvtColor(img_right_color_rect, cv.COLOR_BGR2RGB))
    axes[0, 1].set_title("Right Rectified")

    disparity_image = axes[1, 0].imshow(disparity)
    axes[1, 0].set_title("Disparity Map")
    fig.colorbar(disparity_image, ax=axes[1, 0])

    depth_image = axes[1, 1].imshow(depth, cmap="jet_r", vmin=depth_min, vmax=depth_max)
    axes[1, 1].set_title("Depth Map")
    fig.colorbar(depth_image, ax=axes[1, 1], label="Depth (mm)")

    fig.tight_layout()
    plt.show()
