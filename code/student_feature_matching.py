import numpy as np


def match_features(features1, features2, x1, y1, x2, y2):
    """
    This function does not need to be symmetric (e.g. it can produce
    different numbers of matches depending on the order of the arguments).

    To start with, simply implement the "ratio test", equation 4.18 in
    section 4.1.3 of Szeliski. There are a lot of repetitive features in
    these images, and all of their descriptors will look similar. The
    ratio test helps us resolve this issue (also see Figure 11 of David
    Lowe's IJCV paper).

    For extra credit you can implement various forms of spatial/geometric
    verification of matches, e.g. using the x and y locations of the features.

    Args:
    -   features1: A numpy array of shape (n,feat_dim) representing one set of
            features, where feat_dim denotes the feature dimensionality
    -   features2: A numpy array of shape (m,feat_dim) representing a second set
            features (m not necessarily equal to n)
    -   x1: A numpy array of shape (n,) containing the x-locations of features1
    -   y1: A numpy array of shape (n,) containing the y-locations of features1
    -   x2: A numpy array of shape (m,) containing the x-locations of features2
    -   y2: A numpy array of shape (m,) containing the y-locations of features2

    Returns:
    -   matches: A numpy array of shape (k,2), where k is the number of matches.
            The first column is an index in features1, and the second column is
            an index in features2
    -   confidences: A numpy array of shape (k,) with the real valued confidence for
            every match

    'matches' and 'confidences' can be empty e.g. (0x2) and (0x1)
    """
    #############################################################################
    # TODO: YOUR CODE HERE                                                        #
    #############################################################################
        #########################################################################
    # STEP 1: Nearest-neighbor ratio matching
    #########################################################################

    matches = []
    confidences = []

    for i in range(features1.shape[0]):

        # Euclidean distances from feature i to all features in image 2
        distances = np.linalg.norm(
            features2 - features1[i],
            axis=1
        )

        nearest_neighbors = np.argsort(distances)

        if len(nearest_neighbors) < 2:
            continue

        best_match = nearest_neighbors[0]
        second_best_match = nearest_neighbors[1]

        best_distance = distances[best_match]
        second_best_distance = distances[second_best_match]

        if second_best_distance == 0:
            ratio = 1.0
        else:
            ratio = best_distance / second_best_distance

        matches.append([i, best_match])

        # Smaller ratio = higher confidence
        confidences.append(1.0 - ratio)

    matches = np.asarray(matches, dtype=int)
    confidences = np.asarray(confidences, dtype=float)

    # Sort descriptor matches by confidence
    order = np.argsort(-confidences)

    matches = matches[order]
    confidences = confidences[order]


    #########################################################################
    # STEP 2: Spatial / geometric verification
    #
    # Estimate an affine transformation using a simple RANSAC-style
    # procedure and use geometric consistency to re-rank the matches.
    #########################################################################

    if len(matches) >= 3:

        # Use the strongest descriptor matches to estimate geometry
        num_model_matches = min(300, len(matches))

        model_matches = matches[:num_model_matches]

        pts1 = np.column_stack((
            x1[model_matches[:, 0]],
            y1[model_matches[:, 0]]
        )).astype(float)

        pts2 = np.column_stack((
            x2[model_matches[:, 1]],
            y2[model_matches[:, 1]]
        )).astype(float)

        # Fixed seed makes the result repeatable
        rng = np.random.RandomState(0)

        best_inliers = None
        best_inlier_count = 0
        best_error = np.inf
        best_parameters = None

        num_iterations = 400
        inlier_threshold = 6.0

        for iteration in range(num_iterations):

            # Affine transformation requires three point pairs
            sample = rng.choice(
                num_model_matches,
                3,
                replace=False
            )

            A = []
            b = []

            for index in sample:

                x = pts1[index, 0]
                y = pts1[index, 1]

                u = pts2[index, 0]
                v = pts2[index, 1]

                A.append([
                    x, y, 1,
                    0, 0, 0
                ])

                b.append(u)

                A.append([
                    0, 0, 0,
                    x, y, 1
                ])

                b.append(v)

            A = np.asarray(A, dtype=float)
            b = np.asarray(b, dtype=float)

            try:
                parameters = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                continue

            # Predict image-2 coordinates
            predicted_x = (
                parameters[0] * pts1[:, 0] +
                parameters[1] * pts1[:, 1] +
                parameters[2]
            )

            predicted_y = (
                parameters[3] * pts1[:, 0] +
                parameters[4] * pts1[:, 1] +
                parameters[5]
            )

            residuals = np.sqrt(
                (predicted_x - pts2[:, 0]) ** 2 +
                (predicted_y - pts2[:, 1]) ** 2
            )

            inliers = residuals < inlier_threshold

            inlier_count = np.sum(inliers)

            if inlier_count > 0:
                median_error = np.median(
                    residuals[inliers]
                )
            else:
                median_error = np.inf

            # Keep transformation with most inliers
            if (
                inlier_count > best_inlier_count or
                (
                    inlier_count == best_inlier_count and
                    median_error < best_error
                )
            ):

                best_inlier_count = inlier_count
                best_error = median_error
                best_inliers = inliers
                best_parameters = parameters


        #####################################################################
        # STEP 3: Refine the affine model using all geometric inliers
        #####################################################################

        if (
            best_parameters is not None and
            best_inlier_count >= 3
        ):

            inlier_indices = np.where(best_inliers)[0]

            A = []
            b = []

            for index in inlier_indices:

                x = pts1[index, 0]
                y = pts1[index, 1]

                u = pts2[index, 0]
                v = pts2[index, 1]

                A.append([
                    x, y, 1,
                    0, 0, 0
                ])

                b.append(u)

                A.append([
                    0, 0, 0,
                    x, y, 1
                ])

                b.append(v)

            A = np.asarray(A, dtype=float)
            b = np.asarray(b, dtype=float)

            refined_parameters = np.linalg.lstsq(
                A,
                b,
                rcond=None
            )[0]


            #################################################################
            # STEP 4: Measure geometric consistency of every match
            #################################################################

            all_pts1 = np.column_stack((
                x1[matches[:, 0]],
                y1[matches[:, 0]]
            )).astype(float)

            all_pts2 = np.column_stack((
                x2[matches[:, 1]],
                y2[matches[:, 1]]
            )).astype(float)

            predicted_x = (
                refined_parameters[0] * all_pts1[:, 0] +
                refined_parameters[1] * all_pts1[:, 1] +
                refined_parameters[2]
            )

            predicted_y = (
                refined_parameters[3] * all_pts1[:, 0] +
                refined_parameters[4] * all_pts1[:, 1] +
                refined_parameters[5]
            )

            geometric_error = np.sqrt(
                (predicted_x - all_pts2[:, 0]) ** 2 +
                (predicted_y - all_pts2[:, 1]) ** 2
            )

            # Convert geometric error into a score between 0 and 1
            geometric_confidence = np.exp(
                -(geometric_error ** 2) /
                (2.0 * (12.0 ** 2))
            )

            # Combine descriptor confidence with geometry
            combined_confidence = (
                confidences +
                0.1 * geometric_confidence
            )

            # Re-rank matches using both appearance and geometry
            geometric_order = np.argsort(
                -combined_confidence
            )

            matches = matches[geometric_order]

            confidences = combined_confidence[
                geometric_order
            ]

    #############################################################################
    #                             END OF YOUR CODE                              #
    #############################################################################
    return matches, confidences
