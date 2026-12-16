import cv2
import numpy as np
import matplotlib.pyplot as plt


def get_interest_points(image, feature_width):
    """
    Implement the Harris corner detector (See Szeliski 4.1.1) to start with.
    You can create additional interest point detector functions (e.g. MSER)
    for extra credit.

    If you're finding spurious interest point detections near the boundaries,
    it is safe to simply suppress the gradients / corners near the edges of
    the image.

    Useful in this function in order to (a) suppress boundary interest
    points (where a feature wouldn't fit entirely in the image, anyway)
    or (b) scale the image filters being used. Or you can ignore it.

    By default you do not need to make scale and orientation invariant
    local features.

    The lecture slides and textbook are a bit vague on how to do the
    non-maximum suppression once you've thresholded the cornerness score.
    You are free to experiment. For example, you could compute connected
    components and take the maximum value within each component.
    Alternatively, you could run a max() operator on each sliding window. You
    could use this to ensure that every interest point is at a local maximum
    of cornerness.

    Args:
    -   image: A numpy array of shape (m,n,c),
                image may be grayscale of color (your choice)
    -   feature_width: integer representing the local feature width in pixels.

    Returns:
    -   x: A numpy array of shape (N,) containing x-coordinates of interest points
    -   y: A numpy array of shape (N,) containing y-coordinates of interest points
    -   confidences (optional): numpy nd-array of dim (N,) containing the strength
            of each interest point
    -   scales (optional): A numpy array of shape (N,) containing the scale at each
            interest point
    -   orientations (optional): A numpy array of shape (N,) containing the orientation
            at each interest point
    """
    confidences, scales, orientations = None, None, None
    #############################################################################
    # TODO: YOUR HARRIS CORNER DETECTOR CODE HERE                                                      #
    #############################################################################

        # Compute image gradients
    Ix = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    # Products of derivatives
    Ix2 = Ix * Ix
    Iy2 = Iy * Iy
    Ixy = Ix * Iy

    # Smooth derivative products with Gaussian filter
    Sx2 = cv2.GaussianBlur(Ix2, (5, 5), 1)
    Sy2 = cv2.GaussianBlur(Iy2, (5, 5), 1)
    Sxy = cv2.GaussianBlur(Ixy, (5, 5), 1)

    # Harris response
    k = 0.04

    det = (Sx2 * Sy2) - (Sxy ** 2)
    trace = Sx2 + Sy2

    R = det - k * (trace ** 2)

    # Remove weak responses
    threshold = 0.001 * np.max(R)
    R[R < threshold] = 0

    # Suppress points close to image boundaries
    border = feature_width // 2

    R[:border, :] = 0
    R[-border:, :] = 0
    R[:, :border] = 0
    R[:, -border:] = 0

    # Basic local non-maximum suppression
    kernel = np.ones((3, 3), np.uint8)
    local_max = cv2.dilate(R, kernel)

    maxima = (R == local_max) & (R > 0)

    y, x = np.where(maxima)

    confidences = R[y, x]

    #############################################################################
    #                             END OF YOUR CODE                              #
    #############################################################################
    
    #############################################################################
    # TODO: YOUR ADAPTIVE NON-MAXIMAL SUPPRESSION CODE HERE                     #
    # While most feature detectors simply look for local maxima in              #
    # the interest function, this can lead to an uneven distribution            #
    # of feature points across the image, e.g., points will be denser           #
    # in regions of higher contrast. To mitigate this problem, Brown,           #
    # Szeliski, and Winder (2005) only detect features that are both            #
    # local maxima and whose response value is significantly (10%)              #
    # greater than that of all of its neighbors within a radius r. The          #
    # goal is to retain only those points that are a maximum in a               #
    # neighborhood of radius r pixels. One way to do so is to sort all          #
    # points by the response strength, from large to small response.            #
    # The first entry in the list is the global maximum, which is not           #
    # suppressed at any radius. Then, we can iterate through the list           #
    # and compute the distance to each interest point ahead of it in            #
    # the list (these are pixels with even greater response strength).          #
    # The minimum of distances to a keypoint's stronger neighbors               #
    # (multiplying these neighbors by >=1.1 to add robustness) is the           #
    # radius within which the current point is a local maximum. We              #
    # call this the suppression radius of this interest point, and we           #
    # save these suppression radii. Finally, we sort the suppression            #
    # radii from large to small, and return the n keypoints                     #
    # associated with the top n suppression radii, in this sorted               #
    # orderself. Feel free to experiment with n, we used n=1500.                #
    #                                                                           #
    # See:                                                                      #
    # https://www.microsoft.com/en-us/research/wp-content/uploads/2005/06/cvpr05.pdf
    # or                                                                        #
    # https://www.cs.ucsb.edu/~holl/pubs/Gauglitz-2011-ICIP.pdf                 #
    #############################################################################

      # Sort candidate interest points by Harris response
    order = np.argsort(-confidences)

    x = x[order]
    y = y[order]
    confidences = confidences[order]

    num_points = len(x)

    # Suppression radius for every interest point
    radii = np.full(num_points, np.inf)

    for i in range(1, num_points):

        # Compare point i against stronger points
        stronger = confidences[:i] > (1.1 * confidences[i])

        if np.any(stronger):

            dx = x[i] - x[:i][stronger]
            dy = y[i] - y[:i][stronger]

            distances = np.sqrt(dx ** 2 + dy ** 2)

            radii[i] = np.min(distances)

    # Keep points with largest suppression radii
    n = min(1500, num_points)

    anms_order = np.argsort(-radii)[:n]

    x = x[anms_order]
    y = y[anms_order]
    confidences = confidences[anms_order]

    scales = None
    orientations = None

    #############################################################################
    #                             END OF YOUR CODE                              #
    #############################################################################
    return x,y, confidences, scales, orientations


