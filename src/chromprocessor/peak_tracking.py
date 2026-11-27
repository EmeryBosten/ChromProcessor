import numpy as np
from scipy.optimize import linear_sum_assignment

# functions for peak tracking
def angle_btv(yA, yB):
    """
    Compute normalized cosine-angle similarity between two vectors.

    Parameters
    ----------
    yA, yB : array-like
        Input vectors.

    Returns
    -------
    scos : float
        Normalized similarity score.
    """

    # Ensure input vectors are column vectors (1D arrays)
    yA = np.asarray(yA).reshape(-1)
    yB = np.asarray(yB).reshape(-1)

    # Compute cosine similarity
    dot_product = np.dot(yA, yB)
    norm_product = np.linalg.norm(yA) * np.linalg.norm(yB)

    if norm_product == 0:
        raise ValueError("One of the input vectors is zero, SCOS undefined.")

    cos_theta = dot_product / norm_product

    # Clip to avoid domain errors due to numerical precision
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    # Compute angle (in radians) between vectors
    theta = np.arccos(cos_theta)

    # Normalize by max angle (90 degrees = pi/2 radians)
    theta_max = np.pi / 2
    scos = 1 - (theta / theta_max)

    return scos


def near_si(v1, v2):
    """
    Nearness index (NEAR) based on normalized Euclidean distance,
    converted into a 0–1 normalized similarity index.

    Parameters
    ----------
    v1, v2 : array-like
        Input vectors.

    Returns
    -------
    si : float
        Similarity index in [0, 1]
    """

    # Convert inputs to NumPy arrays
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)

    # Ensure row vectors (1D arrays)
    if v1.ndim > 1:
        v1 = v1.reshape(-1)
    if v2.ndim > 1:
        v2 = v2.reshape(-1)

    # Compute numerator and denominator
    numerator = np.dot(v1 - v2, v1 - v2)
    denominator = np.dot(v1 + v2, v1 + v2)

    if denominator == 0:
        raise ValueError("Denominator is zero; similarity index undefined.")

    si = 1 - np.sqrt(numerator / denominator)

    return si


def countHits(finalIndices1, finalIndices2):
    """
    Counts number of common MS peak hits.

    finalIndices1 : indices of top MS peaks of spectrum 1
    finalIndices2 : indices of top MS peaks of spectrum 2
    """
    finalIndices1 = np.sort(np.asarray(finalIndices1))
    finalIndices2 = np.sort(np.asarray(finalIndices2))

    hitCount = 0

    for idx in finalIndices1:
        if np.any(np.abs(finalIndices2 - idx) <= 3):
            hitCount += 1

    count = hitCount / max(len(finalIndices1), len(finalIndices2))
    return count


def SimMeasurementUV(numPeaks1, numPeaks2,
                     UVspec1, UVspec2,
                     heights1, heights2,
                     rrts1, rrts2):
    """
    Computes different similarity measurements between peak pairs
    of two chromatograms.

    UVspec1, UVspec2 : UV spectra of peaks (2D arrays, shape [n_wavelengths, n_peaks])
    heights1, heights2 : peak heights
    rrts1, rrts2 : relative retention times
    """

    simUV = np.zeros((numPeaks1, numPeaks2))
    heightSim = np.zeros((numPeaks1, numPeaks2))
    posSim = np.zeros((numPeaks1, numPeaks2))

    # Normalize heights
    heights1 = heights1 / np.max(heights1)
    heights2 = heights2 / np.max(heights2)

    for i in np.arange(numPeaks1):
        for j in np.arange(numPeaks2):
            # UV similarity
            ang = angle_btv(UVspec1[i], UVspec2[j])
            si = near_si(UVspec1[i], UVspec2[j])
            simUV[i, j] = (ang + si) / 2.0

            # Height similarity
            heightSim[i, j] = 1.0 - abs(heights1[i] - heights2[j])

            # Position similarity
            if abs(i-j) < 4:
                posSim[i, j] = 1.0 - abs(rrts1[i] - rrts2[j])

    return simUV, heightSim, posSim


def SimMeasurementMS(numPeaks1, numPeaks2,
                     heights1, heights2,
                     MSspec1, MSspec2,
                     rrts1, rrts2):
    """
    Computes different similarity measurements between peak pairs
    of two chromatograms.

    heights1, heights2 : peak heights
    MSspec1, MSspec2 : MS spectra
    rrts1, rrts2 : relative retention times
    """

    heightSim = np.zeros((numPeaks1, numPeaks2))
    posSim = np.zeros((numPeaks1, numPeaks2))
    countMS = np.zeros((numPeaks1, numPeaks2))

    # Normalize heights
    heights1 = heights1 / np.max(heights1)
    heights2 = heights2 / np.max(heights2)

    for i in range(numPeaks1):
        for j in range(numPeaks2):
            # Height similarity
            heightSim[i, j] = 1.0 - abs(heights1[i] - heights2[j])

            # MS similarity
            posMS1, int1 =  MSpeaks(MSspec1[i])
            posMS2, int2 = MSpeaks(MSspec2[j])
            countMS[i, j] = MS_similarity(
                posMS1, int1, posMS2, int2)


            # Position similarity
            posSim[i, j] = 1.0 - abs(rrts1[i] - rrts2[j])

    return heightSim, countMS, posSim


def chosenPairUV(
        simUV,
        heightSim,
        posSim,
        score_threshold=0.3):

    Scores = ScoreFunctionUV(
        simUV,
        heightSim,
        posSim
    )

    n_rows, n_cols = Scores.shape

    n = max(n_rows, n_cols)

    padded = np.zeros((n, n))
    padded[:n_rows, :n_cols] = Scores

    cost = -padded

    rows, cols = linear_sum_assignment(cost)

    pairs = []

    for r, c in zip(rows, cols):

        # ignore assignments to dummy peaks
        if r >= n_rows or c >= n_cols:
            continue

        if Scores[r, c] < score_threshold:
            continue

        pairs.append((r, c))

    pairs = np.asarray(pairs)

    return pairs, Scores


def ScoreFunctionUV(simUV, heightSim, posSim):
    """
    Computes similarity score of a peak pair.

    simUV     : similarity coefficients of UV spectra
    heightSim : similarity measurement of peak heights
    posSim    : position similarity
    """

    a = 0.6
    b = 0.0
    c = 0.4

    Score = (a * simUV + b * heightSim + c * posSim) / (a + b + c)

    return Score


def ScoreFunctionMS(heightSim, countMS, posSim):
    """
    Computes similarity score of a peak pair.

    heightSim : similarity measurement of peak heights
    countMS   : MS similarity measure
    posSim    : position similarity
    """

    a = 0
    b = 1
    c = 0

    Score = (a * heightSim + b * countMS + c * posSim) / (a + b + c)

    return Score


def chosenPairMS(heightSim, countMS, posSim, score_threshold = 0.2):
    """
    Matches peaks across two different chromatograms.

    heightSim  : similarity measurement of peak height
    countMS    : MS similarity
    posSim     : position similarity
    score_threshold :
    """

    Scores = ScoreFunctionMS(
        heightSim,
        countMS,
        posSim
    )

    n_rows, n_cols = Scores.shape

    n = max(n_rows, n_cols)

    padded = np.zeros((n, n))
    padded[:n_rows, :n_cols] = Scores

    cost = -padded

    rows, cols = linear_sum_assignment(cost)

    pairs = []

    for r, c in zip(rows, cols):

        # ignore assignments to dummy peaks
        if r >= n_rows or c >= n_cols:
            continue

        if Scores[r, c] < score_threshold:
            continue

        pairs.append((r, c))

    pairs = np.asarray(pairs)

    return pairs, Scores



def MSpeaks(msspec, n_peaks=15, merge_tol=3):
    """
    Extract dominant MS peaks.

    Parameters
    ----------
    msspec : ndarray
        Mass spectrum.
    n_peaks : int
        Number of candidate peaks to keep.
    merge_tol : int
        Merge peaks within this many bins.

    Returns
    -------
    mz : ndarray
        Peak positions.
    intensity : ndarray
        Peak intensities.
    """

    msspec = np.asarray(msspec)

    if np.count_nonzero(msspec) == 0:
        return np.array([]), np.array([])

    n_peaks = min(n_peaks, len(msspec))

    # strongest candidate peaks
    indices = np.argpartition(msspec, -n_peaks)[-n_peaks:]
    values = msspec[indices]

    # sort by m/z
    order = np.argsort(indices)
    indices = indices[order]
    values = values[order]

    groups = []
    group_idx = [indices[0]]
    group_val = [values[0]]

    for i in range(1, len(indices)):

        if indices[i] - indices[i-1] <= merge_tol:

            group_idx.append(indices[i])
            group_val.append(values[i])

        else:

            groups.append((group_idx, group_val))

            group_idx = [indices[i]]
            group_val = [values[i]]

    groups.append((group_idx, group_val))

    final_idx = []
    final_val = []

    for idxs, vals in groups:

        k = np.argmax(vals)

        final_idx.append(idxs[k])
        final_val.append(vals[k])

    final_idx = np.asarray(final_idx)
    final_val = np.asarray(final_val)

    # normalize to base peak
    final_val = final_val / np.max(final_val)

    return final_idx, final_val

def MS_similarity(
        mz1,
        int1,
        mz2,
        int2,
        mz_tol=3):
    """
    Compare two MS spectra.

    Parameters
    ----------
    mz1, int1 : spectrum 1
    mz2, int2 : spectrum 2

    Returns
    -------
    score : float
        Similarity between 0 and 1.
    """

    mz1 = np.asarray(mz1)
    mz2 = np.asarray(mz2)

    int1 = np.asarray(int1, dtype=float)
    int2 = np.asarray(int2, dtype=float)

    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0

    # normalize
    int1 = int1 / np.max(int1)
    int2 = int2 / np.max(int2)

    used2 = set()

    score = 0.0
    max_score = 0.0

    # process strongest ions first
    order1 = np.argsort(int1)[::-1]

    for rank, i in enumerate(order1):

        weight = int1[i]  # strongest peaks contribute most

        max_score += weight

        diff = np.abs(mz2 - mz1[i])

        if len(diff) == 0:
            continue

        j = np.argmin(diff)

        if diff[j] > mz_tol:
            continue

        if j in used2:
            continue

        used2.add(j)

        mz_score = 1.0 - diff[j] / mz_tol

        intensity_score = np.exp(
            -abs(int1[i] - int2[j])
        )

        score += weight * mz_score * intensity_score

    return score / max_score

