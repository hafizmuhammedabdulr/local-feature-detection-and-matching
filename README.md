# Local Feature Detection and Matching Using Harris and SIFT

A classical computer vision project implementing Harris corner detection, Adaptive Non-Maximal Suppression (ANMS), SIFT-like feature descriptors, nearest-neighbor ratio matching, and RANSAC-based geometric verification.

The final implementation achieved **99% matching accuracy on Notre Dame** and **94% on Mount Rushmore** among the 100 most confident correspondences.

## Project Overview

The objective of this project is to identify distinctive local features in images and establish reliable correspondences between different views of the same scene.

The system implements the core feature detection, description, and matching algorithms using Python, NumPy, and OpenCV image-processing operations.

## Technologies Used

- Python
- NumPy
- OpenCV
- Matplotlib
- Jupyter Notebook
- Linear Algebra
- Image Processing

## Computer Vision Pipeline

Interest Point Detection → Adaptive Non-Maximal Suppression → SIFT-like Feature Extraction → Descriptor Matching → Geometric Verification → Performance Evaluation

## Methodology

### 1. Harris Corner Detection

Implemented Harris corner detection to identify distinctive interest points.

The algorithm includes:

- Horizontal and vertical gradient computation using 3 × 3 Sobel filters.
- Gradient product calculation.
- Gaussian smoothing using a 5 × 5 kernel with sigma = 1.
- Harris response calculation.
- Weak response removal.
- Image boundary suppression.
- Local non-maximum suppression using a 3 × 3 neighborhood.

The Harris response is calculated as:

`R = det(M) - k × trace(M)²`

The Harris sensitivity parameter is set to k = 0.04.

Weak responses below 0.001 times the maximum Harris response are removed.

### 2. Adaptive Non-Maximal Suppression

ANMS improves the spatial distribution of detected interest points by selecting strong features that are sufficiently separated from stronger neighboring points.

The implementation:

1. Sorts candidate points by Harris response.
2. Calculates the distance to neighboring points with significantly stronger responses.
3. Assigns each point a suppression radius.
4. Ranks points according to their suppression radii.
5. Retains up to 1,500 interest points.

A response-strength factor of 1.1 is used when identifying stronger neighboring points.

### 3. SIFT-like Feature Descriptor

Each interest point is represented using a 128-dimensional gradient-based feature descriptor.

| Parameter | Configuration |
|---|---|
| Spatial grid | 4 × 4 |
| Orientation bins per cell | 8 |
| Total descriptor dimensions | 128 |
| Normalization | L2 normalization |
| Additional processing | Clipping and square-root transformation |

The descriptor dimensionality is calculated as:

`4 × 4 × 8 = 128`

Gradient magnitude and orientation information provide a compact representation of local image appearance.

This is a simplified SIFT-style descriptor rather than a complete implementation of scale- and rotation-invariant SIFT.

### 4. Nearest-Neighbor Feature Matching

Feature descriptors are compared using Euclidean distance.

The nearest and second-nearest descriptor distances are used to calculate the distance ratio:

`ratio = nearest_distance / second_nearest_distance`

Descriptor confidence is calculated as:

`confidence = 1 - ratio`

Matches are ranked by confidence, allowing distinctive correspondences to be prioritized.

The implementation uses ratio-based ranking rather than rejecting matches using a fixed ratio threshold.

## Experimental Results

Matching accuracy was evaluated using the 100 most confident correspondences for each image pair.

| Image Pair | Baseline Accuracy | Final Accuracy |
|---|---:|---:|
| Notre Dame | 97% | **99%** |
| Mount Rushmore | 94% | **94%** |
| Episcopal Gaudi | 15% | **15%** |

The final geometric verification configuration improved Notre Dame matching accuracy by two percentage points while preserving performance on the other image pairs.

## Feature Matching Visualizations

### Notre Dame — 99% Accuracy

![Notre Dame Feature Matching](html/images/notre_dame_eval.jpg)

### Mount Rushmore — 94% Accuracy

![Mount Rushmore Feature Matching](html/images/rushmore_eval.jpg)

### Episcopal Gaudi — 15% Accuracy

![Episcopal Gaudi Feature Matching](html/images/gaudi_eval.jpg)

The Episcopal Gaudi image pair remains challenging due to substantial viewpoint and appearance differences.

## Additional Implementation: Geometric Verification

A RANSAC-style geometric verification stage was implemented to improve correspondence ranking using spatial consistency.

An affine transformation is estimated from the strongest descriptor matches.

### RANSAC Configuration

| Parameter | Value |
|---|---:|
| Maximum candidate matches | 300 |
| RANSAC iterations | 400 |
| Sample size | 3 |
| Inlier threshold | 6 pixels |
| Random seed | 0 |
| Geometric confidence scale | 12 pixels |
| Final geometric weight | 0.1 |

The best affine transformation is selected based on inlier count, with median residual error used to resolve ties.

The selected transformation is refined using least-squares estimation over its inliers.

Geometric confidence is calculated using:

`geometric_confidence = exp(-error² / (2 × 12²))`

The final matching confidence combines descriptor similarity and geometric consistency:

`final_confidence = descriptor_confidence + 0.1 × geometric_confidence`

## Geometric Weight Optimization

Multiple geometric confidence weights were evaluated to investigate their effect on feature matching performance.

| Geometric Weight | Notre Dame | Mount Rushmore | Episcopal Gaudi |
|---|---:|---:|---:|
| Baseline | 97% | 94% | 15% |
| 0.5 | 100% | 93% | 13% |
| 0.2 | 100% | 93% | 15% |
| 0.1 (Selected) | 99% | 94% | 15% |

A geometric weight of 0.1 was selected because it improved Notre Dame performance without reducing the accuracy of the other image pairs.

The results demonstrate that geometric consistency can improve feature ranking when used as a supporting signal rather than replacing descriptor similarity.

## Project Structure

| File | Purpose |
|---|---|
| `code/student_harris.py` | Harris corner detection and ANMS |
| `code/student_sift.py` | 128-dimensional SIFT-like descriptors |
| `code/student_feature_matching.py` | Ratio matching and geometric verification |
| `code/proj2.ipynb` | Experimental pipeline |
| `html/index.html` | Detailed project report |
| `html/images/` | Feature matching visualizations |

## Running the Project

1. Install the required dependencies:

   `pip install numpy opencv-python matplotlib notebook`

2. Obtain the original image pairs and evaluation correspondence files separately.
3. Open `code/proj2.ipynb` in Jupyter Notebook.
4. Configure the dataset paths.
5. Execute the feature detection, description, matching, and evaluation cells.

The original datasets are not included in this repository.

## Key Skills Demonstrated

- Classical computer vision
- Image gradient computation
- Harris corner detection
- Adaptive Non-Maximal Suppression
- Local feature engineering
- SIFT-like descriptors
- Nearest-neighbor matching
- Affine transformation estimation
- RANSAC
- Least-squares optimization
- Hyperparameter experimentation
- Performance evaluation

## Limitations and Future Work

- Limited robustness to substantial viewpoint and appearance changes.
- The simplified descriptor does not implement full scale and rotation invariance.
- Affine transformations may not adequately represent complex perspective changes.
- Geometric weights were selected using the evaluated image pairs rather than an independent validation dataset.

Future improvements include orientation assignment, multiscale feature detection, descriptor interpolation, homography-based verification, and comparison with modern learned feature descriptors.

## References

- Harris and Stephens — A Combined Corner and Edge Detector.
- David Lowe — Distinctive Image Features from Scale-Invariant Keypoints.
- Brown, Szeliski and Winder — Multi-Image Matching Using Multi-Scale Oriented Patches.
- Fischler and Bolles — Random Sample Consensus.
- Richard Szeliski — Computer Vision: Algorithms and Applications.

## Project Background

Developed as part of graduate-level Computer Vision coursework at the University of Regina.

## Author

Hafiz Muhammed Abdul Rehman

Master's Student — Software Systems Engineering
