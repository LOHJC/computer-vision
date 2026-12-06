import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
from scipy.fftpack import dst, idst
import os
import argparse


def poisson_solver(p, q):
    """
    Solve Poisson equation for depth given slopes p=dz/dx, q=dz/dy
    using Discrete Sine Transform (DST).
    """
    h, w = p.shape

    # Compute divergence of gradient field
    f = np.zeros((h, w), dtype=np.float32)
    f[:, :-1] += p[:, :-1] - p[:, 1:]
    f[:-1, :] += q[:-1, :] - q[1:, :]

    # DST in both directions
    f_dst = dst(dst(f, type=1, axis=0), type=1, axis=1)

    # Eigenvalues for Poisson equation
    yy, xx = np.meshgrid(np.arange(1, h + 1), np.arange(1, w + 1), indexing="ij")
    denom = (2 * np.cos(np.pi * xx / (w + 1)) - 2) + (
        2 * np.cos(np.pi * yy / (h + 1)) - 2
    )

    # Solve in frequency domain
    z_dst = f_dst / denom

    # Inverse DST
    z = idst(idst(z_dst, type=1, axis=0), type=1, axis=1)
    z /= (2 * (h + 1)) * (2 * (w + 1))  # normalization

    return z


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

    # load image and convert to grayscale
    img = cv.imread(IMG)
    img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    img_gray = cv.GaussianBlur(img_gray, (5, 5), 0)
    img_gray = img_gray.astype(np.float32) / 255.0

    fg_mask = np.zeros_like(img_gray, dtype=bool)
    for imgs in os.listdir(f"imgs/{ANIMAL}/Objects/"):
        if imgs.endswith(".png"):
            img_path = os.path.join(f"imgs/{ANIMAL}/Objects/", imgs)
            img = cv.imread(img_path)
            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            _, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
            # Process the mask as needed
            fg_mask |= mask.astype(bool)

    # brightness equation setup
    # I(x,y) = rho * (n(x,y) dot s)
    rho = 1  # assume 1 for simplicity
    s = np.asarray(light_dirs[IMG_IDX - 1]).reshape(3)

    # surface normal estimation (from image gradient)
    gx = cv.Sobel(img_gray, cv.CV_32F, 1, 0, ksize=3)  # dz/dx
    gy = cv.Sobel(img_gray, cv.CV_32F, 0, 1, ksize=3)  # dz/dy
    nx = -gx
    ny = -gy
    nz = np.ones_like(img_gray)

    print(nx.shape, ny.shape, nz.shape)
    normals = np.dstack((nx, ny, nz))
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)  # normalize

    normals_vis = ((normals + 1) / 2 * 255).astype(np.uint8)

    predicted_intensity = np.sum(rho * normals * s, axis=2)
    error = img_gray.astype(np.float32) / 255.0 - predicted_intensity
    print("Mean shading error:", np.mean(np.abs(error)))

    # depth calculation
    nx_n = normals[:, :, 0]
    ny_n = normals[:, :, 1]
    nz_n = normals[:, :, 2]
    p = -nx_n / (nz_n + 1e-6)
    q = -ny_n / (nz_n + 1e-6)

    depth_use_cumsum = False
    if depth_use_cumsum:
        # simple cumsum
        depth = np.cumsum(p, axis=1) + np.cumsum(q, axis=0)
    else:
        # poisson solver
        depth = poisson_solver(p, q)
        depth = -depth

    depth_norm = np.zeros(img_gray.shape, dtype=np.uint8)
    d = depth[fg_mask]
    if d.size and d.max() > d.min():
        depth_norm[fg_mask] = (
            (depth[fg_mask] - d.min()) * 255 / (d.max() - d.min())
        ).astype(np.uint8)

    normals_vis[~fg_mask] = 0

    # show the depth map, normal map, and reconstructed 3D surface in pyplot
    plt.figure(figsize=(16, 4))
    plt.subplot(1, 4, 1)
    plt.imshow(img_gray, cmap="gray")
    plt.title("Input Image")
    plt.axis("off")
    plt.subplot(1, 4, 2)
    plt.imshow(depth_norm, cmap="jet")
    plt.title("Depth Map")
    plt.axis("off")
    plt.subplot(1, 4, 3)
    plt.imshow(normals_vis)
    plt.title("Surface Normals")
    plt.axis("off")

    ax = plt.subplot(1, 4, 4, projection="3d")
    stride = max(1, max(img_gray.shape) // 150)
    yy, xx = np.mgrid[0 : img_gray.shape[0] : stride, 0 : img_gray.shape[1] : stride]
    zz = depth[::stride, ::stride]
    mask = fg_mask[::stride, ::stride]
    zz = np.ma.array(zz, mask=~mask)
    ax.plot_surface(xx, yy, zz, cmap="jet", linewidth=0, antialiased=False)
    ax.set_title("Reconstructed 3D Surface")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Depth")

    plt.tight_layout()
    plt.show()
