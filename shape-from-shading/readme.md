# shape from shading

## objective 
3D reconstruction from a single 2D image by analyzing the light and shadows on the surface.

## steps

1. capture an image
2. define the condition
    - light source direction
    - surface albedo (reflectivity)
3. brightness equation setup
    - I(x,y) = rho * (n(x,y) dot s)
    - rho = surface albedo (reflectivity)
    - n(x,y) = surface normal
    - s = light source direction
4. surface normal estimation (n = (-p, -q, 1) / sqrt(p^2 + q*2 + 1))
    - can use simple Sobel (p = gx = dz/dx, q = gy = dz / dy)
    - can use Horn and Brooks to solve iteratively
5. normals to depth conversion
   - using Poisson solver
   - using Frankot-Chellapa algorithm
6. 3d shape output

```mermaid
flowchart TD
    A[Load Grayscale Image\nNormalizes input brightness values.] --> C[Define Light Vector\nSets 3D light unit vector.]
    C --> E[Initialize Surface Normals\nSets initial pixel grid slopes.]
    E --> G[Minimize Cost Function\nBalances brightness error and smoothness.]
    G --> I{Did Error Converge?}
    I --> |No| J[Update Normals]
    J --> G
    I --> |Yes| K[Integrate Height Map\n Converts gradient into 3D depth]
```

## references
- https://vision.seas.harvard.edu/qsfs/Data.html
- https://github.com/admhh/robust-photometric-stereo