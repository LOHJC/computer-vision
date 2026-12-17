# stereo-vision

### block matching
1. pre-requisite: need to rectify the images
2. form the disparity map by block matching
3. form the depth map using the disparity map

## sample results
### `block_matching.py`
![](img_res/bm_artroom1.png)
![](img_res/bm_bandsaw1.png)


## dataset
- https://vision.middlebury.edu/stereo/data/scenes2021/
- ~~https://www.eth3d.net/datasets~~
- ~~http://lightfield.stanford.edu/lfs.html~~
- ~~https://github.com/opencv/opencv/blob/4.x/samples/data/~~

## reference
### epipolar geometry
- https://docs.opencv.org/4.x/da/de9/tutorial_py_epipolar_geometry.html
- https://web.stanford.edu/class/cs231a/course_notes/03-epipolar-geometry.pdf