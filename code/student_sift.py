import numpy as np
import cv2


def get_features(image, x, y, feature_width, scales=None):
    """
    To start with, you might want to simply use normalized patches as your
    local feature. This is very simple to code and works OK. However, to get
    full credit you will need to implement the more effective SIFT descriptor
    (See Szeliski 4.1.2 or the original publications at
    http://www.cs.ubc.ca/~lowe/keypoints/)

    Your implementation does not need to exactly match the SIFT reference.
    Here are the key properties your (baseline) descriptor should have:
    (1) a 4x4 grid of cells, each feature_width/4. It is simply the
        terminology used in the feature literature to describe the spatial
        bins where gradient distributions will be described.
    (2) each cell should have a histogram of the local distribution of
        gradients in 8 orientations. Appending these histograms together will
        give you 4x4 x 8 = 128 dimensions.
    (3) Each feature should be normalized to unit length.

    You do not need to perform the interpolation in which each gradient
    measurement contributes to multiple orientation bins in multiple cells
    As described in Szeliski, a single gradient measurement creates a
    weighted contribution to the 4 nearest cells and the 2 nearest
    orientation bins within each cell, for 8 total contributions. This type
    of interpolation probably will help, though.

    You do not have to explicitly compute the gradient orientation at each
    pixel (although you are free to do so). You can instead filter with
    oriented filters (e.g. a filter that responds to edges with a specific
    orientation). All of your SIFT-like feature can be constructed entirely
    from filtering fairly quickly in this way.

    You do not need to do the normalize -> threshold -> normalize again
    operation as detailed in Szeliski and the SIFT paper. It can help, though.

    Another simple trick which can help is to raise each element of the final
    feature vector to some power that is less than one.

    Args:
    -   image: A numpy array of shape (m,n) or (m,n,c). can be grayscale or color, your choice
    -   x: A numpy array of shape (k,), the x-coordinates of interest points
    -   y: A numpy array of shape (k,), the y-coordinates of interest points
    -   feature_width: integer representing the local feature width in pixels.
            You can assume that feature_width will be a multiple of 4 (i.e. every
                cell of your local SIFT-like feature will have an integer width
                and height). This is the initial window size we examine around
                each keypoint.
    -   scales: Python list or tuple if you want to detect and describe features
            at multiple scales

    You may also detect and describe features at particular orientations.

    Returns:
    -   fv: A numpy array of shape (k, feat_dim) representing a feature vector.
            "feat_dim" is the feature_dimensionality (e.g. 128 for standard SIFT).
            These are the computed features.
    """
    assert image.ndim == 2, 'Image must be grayscale'
    #############################################################################
    # TODO: YOUR CODE HERE                                                      #
    # If you choose to implement rotation invariance, enabling it should not    #
    # decrease your matching accuracy.                                          #
    #############################################################################

        # Compute image gradients
    Ix = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    magnitudes = np.sqrt(Ix ** 2 + Iy ** 2)
    orientations = np.arctan2(Iy, Ix)

    num_points = len(x)

    # 4 x 4 cells x 8 orientation bins = 128 dimensions
    fv = np.zeros((num_points, 128))

    # Use a larger support window
    descriptor_width = feature_width * 2

    half_width = descriptor_width // 2
    cell_width = descriptor_width // 4

    for i in range(num_points):

        x_i = int(np.round(np.asarray(x[i]).item()))
        y_i = int(np.round(np.asarray(y[i]).item()))

        x_start = x_i - half_width
        x_end = x_i + half_width
        y_start = y_i - half_width
        y_end = y_i + half_width

        # Skip points too close to image border
        if (
            x_start < 0 or
            y_start < 0 or
            x_end > image.shape[1] or
            y_end > image.shape[0]
        ):
            continue

        mag_patch = magnitudes[
            y_start:y_end,
            x_start:x_end
        ]

        ori_patch = orientations[
            y_start:y_end,
            x_start:x_end
        ]

        feature_vector = []

        # Divide into 4 x 4 cells
        for row in range(4):
            for col in range(4):

                cell_mag = mag_patch[
                    row * cell_width:(row + 1) * cell_width,
                    col * cell_width:(col + 1) * cell_width
                ]

                cell_ori = ori_patch[
                    row * cell_width:(row + 1) * cell_width,
                    col * cell_width:(col + 1) * cell_width
                ]

                # 8 orientation bins
                hist, _ = np.histogram(
                    cell_ori,
                    bins=8,
                    range=(-np.pi, np.pi),
                    weights=cell_mag
                )

                feature_vector.extend(hist)

        feature_vector = np.asarray(
            feature_vector,
            dtype=np.float64
        )

        # First normalization
        norm = np.linalg.norm(feature_vector)

        if norm > 0:
            feature_vector = feature_vector / norm

        # SIFT-style clipping
        feature_vector = np.minimum(feature_vector, 0.2)

        # Normalize again
        norm = np.linalg.norm(feature_vector)

        if norm > 0:
            feature_vector = feature_vector / norm

        # Power normalization
        feature_vector = np.sqrt(feature_vector)

        # Final normalization
        norm = np.linalg.norm(feature_vector)

        if norm > 0:
            feature_vector = feature_vector / norm

        fv[i, :] = feature_vector
    #############################################################################
    #                             END OF YOUR CODE                              #
    #############################################################################

    return fv
 
