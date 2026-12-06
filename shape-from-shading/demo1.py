import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, convolve
import matplotlib.pyplot as plt
import os
import cv2 as cv
import argparse


def load_and_normalize_image(image_path, smooth_sigma=1.0):
    """Loads an image as grayscale and normalizes intensity to [0, 1]."""
    img = Image.open(image_path).convert("L")
    I = np.asarray(img, dtype=np.float64)

    if smooth_sigma > 0:
        I = gaussian_filter(I, sigma=smooth_sigma)

    # Normalize so brightest point is 1.0 (absorbs uniform albedo & light intensity)
    I_min, I_max = I.min(), I.max()
    if I_max > I_min:
        I = (I - I_min) / (I_max - I_min)
    return I


def reflectance_and_derivatives(p, q, L):
    """
    Computes Lambertian reflectance R(p, q) and its partial derivatives dR/dp, dR/dq.
    Surface normal n = (-p, -q, 1) / sqrt(p^2 + q^2 + 1)
    Light vector L = (Lx, Ly, Lz) pointing toward the light source (+z toward camera).
    """
    Lx, Ly, Lz = L
    denom = np.sqrt(p**2 + q**2 + 1.0)
    denom3 = denom**3

    num = -p * Lx - q * Ly + Lz
    R = np.maximum(0.0, num / denom)

    dR_dp = (-Lx * (q**2 + 1.0) + p * (q * Ly - Lz)) / denom3
    dR_dq = (-Ly * (p**2 + 1.0) + q * (p * Lx - Lz)) / denom3

    return R, dR_dp, dR_dq


def horn_brooks_sfs(I, L, lam=10.0, iterations=1000, tol=1e-5, mask=None):
    """
    Estimates surface gradients p = dZ/dx and q = dZ/dy using Horn & Brooks iteration.

    Parameters:
        I: 2D normalized grayscale image [0, 1]
        L: 3-element iterable (Lx, Ly, Lz) light direction vector
        lam: Smoothness regularization weight (higher = smoother surface)
        iterations: Maximum number of update steps
        tol: Early-stopping threshold for mean gradient change
        mask: Optional boolean 2D array (True = foreground object, False = background)
    """
    L = np.asarray(L, dtype=np.float64)
    L = L / np.linalg.norm(L)  # Ensure unit light vector

    p = np.zeros_like(I)
    q = np.zeros_like(I)

    # 4-neighbor averaging kernel
    kernel = np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]])

    for step in range(iterations):
        p_avg = convolve(p, kernel, mode="nearest")
        q_avg = convolve(q, kernel, mode="nearest")

        R, dR_dp, dR_dq = reflectance_and_derivatives(p_avg, q_avg, L)
        error = I - R

        p_new = p_avg + (1.0 / (4.0 * lam)) * error * dR_dp
        q_new = q_avg + (1.0 / (4.0 * lam)) * error * dR_dq

        if mask is not None:
            p_new[~mask] = 0.0
            q_new[~mask] = 0.0

        diff = np.mean(np.abs(p_new - p) + np.abs(q_new - q))
        p, q = p_new, q_new

        if diff < tol:
            print(f"Converged at iteration {step + 1} (diff={diff:.2e})")
            break

    return p, q


def frankot_chellappa(p, q):
    """
    Integrates surface gradients (p, q) into a height map Z(x, y)
    using the Frankot-Chellappa frequency-domain algorithm.
    """
    rows, cols = p.shape

    # Frequency grids (note: numpy image axis 0 is y/rows, axis 1 is x/cols)
    wx = 2.0 * np.pi * np.fft.fftfreq(cols)
    wy = 2.0 * np.pi * np.fft.fftfreq(rows)
    wx, wy = np.meshgrid(wx, wy)

    P_fft = np.fft.fft2(p)
    Q_fft = np.fft.fft2(q)

    denom = wx**2 + wy**2
    denom[0, 0] = 1.0  # Avoid division by zero at DC component

    Z_fft = (-1j * wx * P_fft - 1j * wy * Q_fft) / denom
    Z_fft[0, 0] = 0.0  # Set mean height offset to zero

    Z = np.real(np.fft.ifft2(Z_fft))
    return Z


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--animal", default="cat", help="Animal name")
    parser.add_argument("--img_idx", type=int, default=15, help="Image index")
    args = parser.parse_args()

    ANIMAL = args.animal
    IMG_IDX = max(1, min(20, args.img_idx))
    IMG = f"imgs/{ANIMAL}/Objects/image_{IMG_IDX:02d}.png"
    LIGHT_DIR_FILE = f"imgs/{ANIMAL}/light_directions.txt"
    with open(LIGHT_DIR_FILE, "r") as f:
        light_dirs = [list(map(float, line.split())) for line in f.readlines()]
        light_dirs = np.matrix(
            [[x, y, z] for x, y, z in zip(light_dirs[0], light_dirs[1], light_dirs[2])]
        )

    I = load_and_normalize_image(IMG, smooth_sigma=1.0)
    L_vec = np.asarray(light_dirs[IMG_IDX - 1]).reshape(3)

    fg_mask = np.zeros_like(I, dtype=bool)
    for imgs in os.listdir(f"imgs/{ANIMAL}/Objects/"):
        if imgs.endswith(".png"):
            img_path = os.path.join(f"imgs/{ANIMAL}/Objects/", imgs)
            img = cv.imread(img_path)
            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
            # Process the mask as needed
            fg_mask |= mask.astype(bool)
    mask = fg_mask  # Simple threshold mask to ignore dark background

    # 2. Estimate slopes (p, q)
    p_est, q_est = horn_brooks_sfs(
        I,
        L=L_vec,
        lam=5.0,  # Tune between 1.0 (sharp details) and 20.0 (very smooth)
        iterations=1500,
        mask=mask,
    )

    # 3. Integrate slopes into 3D height map Z
    Z_est = frankot_chellappa(p_est, q_est)
    if mask is not None:
        Z_est -= Z_est[~mask].mean()
        Z_est[~mask] = 0.0

    # 4. Visualize results
    fig = plt.figure(figsize=(16, 4))

    ax1 = fig.add_subplot(1, 4, 1)
    ax1.imshow(I, cmap="gray")
    ax1.set_title("Input Shaded Image")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 4, 2)
    im2 = ax2.imshow(Z_est, cmap="jet")
    ax2.set_title("Reconstructed Depth Map Z(x, y)")
    ax2.axis("off")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    # Convert the estimated gradients into unit surface normals.
    norm = np.sqrt(p_est**2 + q_est**2 + 1.0)
    normal_map = np.stack((-p_est / norm, -q_est / norm, 1.0 / norm), axis=-1)
    normal_rgb = (normal_map + 1.0) * 0.5
    normal_rgb[~fg_mask] = 0

    ax3 = fig.add_subplot(1, 4, 3)
    ax3.imshow(normal_rgb)
    ax3.set_title("Surface Normal Map")
    ax3.axis("off")

    ax4 = fig.add_subplot(1, 4, 4, projection="3d")
    step = max(1, I.shape[0] // 64)
    Y_grid, X_grid = np.mgrid[0 : I.shape[0] : step, 0 : I.shape[1] : step]
    Z_grid = Z_est[::step, ::step]
    Z_grid = np.ma.array(Z_grid, mask=~mask[::step, ::step])
    ax4.plot_surface(X_grid, -Y_grid, Z_grid, cmap="jet", edgecolor="none")
    ax4.set_title("3D Surface Reconstruction")

    plt.tight_layout()
    plt.show()
