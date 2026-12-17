# Epipolar geometry

### epipolar search
1. pre-requisite: need to have fundamental matrix
2. find the seed point in left image
3. form the epiline in right image
4. search for the best matches along the epiline in the right image
## sample results

### `epipolar_search.py`
![](img_res/es_artroom1.png)
![](img_res/es_bandsaw1.png)

## reference
### epipolar geometry
- https://docs.opencv.org/4.x/da/de9/tutorial_py_epipolar_geometry.html
- https://web.stanford.edu/class/cs231a/course_notes/03-epipolar-geometry.pdf