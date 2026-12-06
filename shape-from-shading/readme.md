# shape from shading

## objective 
3D reconstruction from a single 2D image by analyzing the light and shadows on the surface.

## steps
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