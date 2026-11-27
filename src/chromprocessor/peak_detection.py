# function for automated peak detection

from scipy.signal import find_peaks

import numpy as np
from scipy.signal import find_peaks as scipy_find_peaks  # type: ignore
from scipy.signal import savgol_filter

def findMin(deriv2, y, noise_thresh, height_ratio, distance, width):
    """
    Find peak apexes based on minima in the second derivative and
    merge apexes that are within 2 samples of each other by keeping
    the highest peak.

    Parameters
    ----------
    deriv2 : array_like
        Second derivative of the signal.
    y : array_like
        Original signal.
    noise_thresh : float
        Noise threshold multiplier.
    height_ratio : float
        Height ratio constraint.
    distance : int
        Minimum spacing between minima.
    width : int
        Minimum width of minima.

    Returns
    -------
    np.ndarray
        Indices of detected peak apexes.
    """

    deriv2 = np.asarray(deriv2, dtype=float)
    y = np.asarray(y, dtype=float)

    # Normalize second derivative
    max_deriv2 = np.max(np.abs(deriv2))
    if max_deriv2 > 0:
        deriv2 = deriv2 / max_deriv2

    k = 1.4826

    # Noise estimates
    max_y_noise = k * np.median(np.abs(y - np.median(y)))
    max_deriv2_noise = k * np.median(np.abs(deriv2 - np.median(deriv2)))

    max_y = np.max(y)

    # Find minima in second derivative
    candidate_apex_loc, props = find_peaks(
        -deriv2,
        distance=distance,
        width=width
    )

    final_apex_loc = []

    # Filter candidate peaks
    for apex_loc in candidate_apex_loc:

        cond1 = deriv2[apex_loc] < -abs(max_deriv2_noise)*noise_thresh

        cond2 = (
            y[apex_loc] > noise_thresh * max_y_noise and
            y[apex_loc] > max_y / height_ratio
        )

        if cond1 and cond2:

            # Local refinement around derivative minimum
            left = max(0, apex_loc - 10)
            right = min(len(y), apex_loc + 11)

            idx = np.argmax(y[left:right]) + left

            final_apex_loc.append(idx)

    # No peaks survived filtering
    if len(final_apex_loc) == 0:
        return np.array([], dtype=int)

    final_apex_loc = np.asarray(final_apex_loc, dtype=int)

    # Sort by position
    order = np.argsort(final_apex_loc)
    pos = final_apex_loc[order]
    height = y[pos]

    # Cluster peaks within 2 samples and keep highest
    kept_positions = []

    cluster_start = 0

    for i in range(1, len(pos) + 1):

        end_cluster = (
            i == len(pos) or
            pos[i] - pos[i - 1] > 7
        )

        if end_cluster:

            cluster_heights = height[cluster_start:i]
            best_idx = np.argmax(cluster_heights)

            kept_positions.append(
                pos[cluster_start:i][best_idx]
            )

            cluster_start = i

    return np.asarray(kept_positions, dtype=int)

def peakStartEnd(y, apex):
    """
    Function to find start and end of peaks based on their apex locations.

    Parameters
    ----------
    y : NDArray
        1D chromatogram.
    apex : NDArray
        Apex locations of peaks.

    Returns
    -------
    startpoint : List[float]
        Start point of each peak.
    endpoint : List[float]
        End point of each peak.
    """

    e = 0.05 # very arbitrary threshold

    startpoint = []
    endpoint = []

    max_y = np.max(np.abs(y))
    y = y / max_y

    I = np.extract(y < min(y) + e, np.arange(len(y)))

    # Calculates start and end points based on signal peaks
    for i in range(len(apex)):
        S = np.extract(I < apex[i], np.arange(len(I)))
        s = I[S[-1]]
        startpoint.append(s)
        G = np.extract(I > apex[i], np.arange(len(I)))
        g = I[G[1]]
        endpoint.append(g)

    return startpoint, endpoint

def smooth_signal(y, window=11, poly=3):
    """
        Smooth a 1D signal using Savitzky-Golay filtering.

        Parameters
        ----------
        y : NDArray
            The input signal to be smoothed.
        window : int, optional
            The length of the window used for smoothing. Default is 11.
        poly : int, optional
            The order of the polynomial used for smoothing. Default is 3.

        Returns
        -------
        smoothed_y : NDArray
            The smoothed signal.
        """
    return savgol_filter(y, window_length=window, polyorder=poly)


def compute_derivatives(y, window=11, poly=3):
    """
        Compute the first and second derivatives of a 1D signal using Savitzky-Golay filtering.

        Parameters
        ----------
        y : NDArray
            The input signal.
        window : int, optional
            The length of the window used for filtering. Default is 11.
        poly : int, optional
            The order of the polynomial used for filtering. Default is 3.

        Returns
        -------
        y_smooth : NDArray
            The smoothed signal.
        dy : NDArray
            The first derivative of the signal.
        d2y : NDArray
            The second derivative of the signal.
        """
    y_smooth = savgol_filter(y, window, poly)
    dy = savgol_filter(y, window, poly, deriv=1)
    d2y = savgol_filter(y, window, poly, deriv=2)
    return y_smooth, dy, d2y

def peak_start_end_simple(y, apex):
    """
        Find the start and end points of peaks based on their apex locations using a simple approach.

        Parameters
        ----------
        y : NDArray
            The input signal to be analyzed.
        apex : NDArray
            The apex locations of the peaks.

        Returns
        -------
        starts : List[int]
            The start points of each peak.
        ends : List[int]
            The end points of each peak.
        """

    y = np.asarray(y)
    dy = np.gradient(y)

    starts = []
    ends = []

    for a in apex:
        # left
        i = a
        while i > 1 and dy[i] > 0:
            i -= 1
        starts.append(i)

        # right
        i = a
        while i < len(y)-2 and dy[i] < 0:
            i += 1
        ends.append(i)

    return starts, ends
