"""
Simulation Benchmark: Peak Detection as a Function of Chromatographic Overlap
=============================================================================

This script generates synthetic chromatographic peaks with controlled
degrees of overlap and evaluates the response of the ChromProcessor
peak detection algorithm.

The benchmark is based on pairs of Gaussian peaks for which the
retention-time separation is adjusted to achieve a user-defined
normalized overlap. This allows systematic investigation of the
relationship between chromatographic resolution, peak overlap, and
peak detectability.

Workflow
--------
1. Generate two Gaussian peaks with specified widths and amplitudes.
2. Adjust the peak separation to achieve a desired overlap.
3. Construct a synthetic chromatogram from the combined peaks.
4. Apply ChromProcessor peak detection.
5. Evaluate whether the individual peaks can be resolved.
6. Compute the corresponding chromatographic resolution.

The script can be extended to generate peak-detection performance
matrices over a range of overlaps and relative peak amplitudes.

Peak Overlap Definition
-----------------------
The overlap between two Gaussian peaks is defined using the analytical
overlap integral:

    overlap =
        sqrt((2σ₁σ₂)/(σ₁² + σ₂²))
        · exp(-Δμ² / (2(σ₁² + σ₂²)))

where:

- σ₁ and σ₂ are the Gaussian standard deviations
- Δμ is the separation between peak centers

This formulation allows direct control over the desired degree of
peak overlap.

Simulation Parameters
---------------------
The generated peaks can differ in:

- Peak position
- Peak width
- Peak height (amplitude)

allowing realistic simulation of chromatographic peak pairs with
varying levels of asymmetry in size and separation.

Benchmark Applications
----------------------
This script can be used to:

- Determine the overlap limit for reliable peak detection.
- Investigate the effect of peak height ratios.
- Study chromatographic resolution requirements.
- Benchmark future peak detection algorithms.
- Generate simulated chromatograms for testing purposes.

Output
------
The script:

- Generates a synthetic chromatogram consisting of two Gaussian peaks.
- Applies ChromProcessor peak detection.
- Calculates chromatographic resolution (Rs).
- Reports the resulting resolution value.

The commented code section can additionally be used to generate
detection-performance matrices over a grid of overlap and amplitude
ratios.

Dependencies
------------
- NumPy
- Pandas
- Matplotlib
- ChromProcessor

Notes
-----
Because the true peak locations are known exactly, this benchmark
provides a controlled framework for evaluating peak detection
performance independently of baseline drift, noise, and detector
artifacts typically present in experimental chromatograms.
"""

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from chromprocessor.classes import Chromatogram


def generate_gaussians_general(overlap, sigma1=1.0, sigma2=1.5, amp1=1.0, amp2=0.8,

                               x_range=(-10, 10), num_points=1000):
    """
    Generate two Gaussian peaks with a prescribed normalized overlap.

    The peak centers are automatically positioned such that the
    analytical overlap between both Gaussian functions matches the
    specified overlap value.

    Parameters
    ----------
    overlap : float
        Desired normalized overlap between the two Gaussian peaks.

    sigma1 : float, default=1.0
        Standard deviation of the first Gaussian peak.

    sigma2 : float, default=1.5
        Standard deviation of the second Gaussian peak.

    amp1 : float, default=1.0
        Amplitude of the first peak.

    amp2 : float, default=0.8
        Amplitude of the second peak.

    x_range : tuple, default=(-10, 10)
        Lower and upper bound of the simulated time axis.

    num_points : int, default=1000
        Number of points in the generated chromatogram.

    Returns
    -------
    tuple
        (
            x,
            gaussian_1,
            gaussian_2,
            mu1,
            mu2,
            maximum_overlap
        )

    where

    - x is the generated coordinate axis
    - gaussian_1 and gaussian_2 are the individual peaks
    - mu1 and mu2 are the peak centers
    - maximum_overlap is the theoretical overlap obtained when both
      peaks share the same center

    Raises
    ------
    ValueError
        If the requested overlap exceeds the maximum physically
        achievable overlap for the specified peak widths.
    """

    # Check maximum achievable overlap (when peaks coincide)

    max_overlap = np.sqrt((2 * sigma1 * sigma2) / (sigma1 ** 2 + sigma2 ** 2))

    if overlap > max_overlap:
        raise ValueError(f"Overlap cannot be greater than {max_overlap:.3f} for given σ values.")

    if overlap <= 0:
        raise ValueError("Overlap must be > 0.")

    # Compute separation Δμ from overlap formula

    delta_mu = np.sqrt(

        -2 * (sigma1 ** 2 + sigma2 ** 2) *

        np.log(overlap / max_overlap)

    )

    # Place peaks symmetrically around 0

    mu1 = -delta_mu / 2

    mu2 = +delta_mu / 2

    # Create x values and Gaussians

    x = np.linspace(x_range[0], x_range[1], num_points)

    g1 = amp1 * np.exp(- (x - mu1) ** 2 / (2 * sigma1 ** 2))

    g2 = amp2 * np.exp(- (x - mu2) ** 2 / (2 * sigma2 ** 2))

    return x, g1, g2, mu1, mu2, max_overlap


# Example usage

#x, g1, g2, mu1, mu2, max_ov = generate_gaussians_general(
#
#   overlap=0.6, sigma1=1.0, sigma2=1.5, amp1=1.0, amp2=0.5
#
#)

#plt.figure(figsize=(8, 4))

#plt.plot(x, g1, label=f'Gaussian 1 (A={1.0}, σ={1.0})')

#plt.plot(x, g2, label=f'Gaussian 2 (A={0.5}, σ={1.5})')

#plt.plot(x, g1 + g2, '--', label='Sum')

#plt.axvline(mu1, color='gray', linestyle=':')

#plt.axvline(mu2, color='gray', linestyle=':')

#plt.legend()

#plt.title("Two Gaussian Peaks with Controlled Overlap, Different Amplitudes & Widths")

#plt.show()

#overlaps = [0.001, 0.01, 0.05, 0.1, 0.25, 0.33, 0.5, 0.75, 0.85, 0.9]
#amplitudes = [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
#detectedPeaks = np.empty((len(overlaps), len(amplitudes)))
#i = 0
#for o in overlaps:
#    j = 0
#    for a in amplitudes:
#        x, g1, g2, mu1, mu2, max_ov = generate_gaussians_general(
#
#            overlap=o, sigma1=0.5, sigma2=0.5, amp1=1.0, amp2=a
#
#        )
#        chrom = Chromatogram(g1+g2, None, None, None, x, None)
#        chrom.remove_blank()
#        chrom.from_2D_to_1D()
#        detectedPeaks[i,j] = chrom.detect_peaks()
#        j = j + 1
#    i = i + 1

#print(pd.DataFrame(detectedPeaks))


x, g1, g2, mu1, mu2, max_ov = generate_gaussians_general(overlap=0.25, sigma1=0.5, sigma2=0.5, amp1=1.0, amp2=0.1)
chrom = Chromatogram(g1+g2, None, None, None, x, None)
chrom.remove_blank()
chrom.from_2D_to_1D()
chrom.detect_peaks()

# compute resolution
rs = 2*abs(mu1 - mu2)/4
print(rs)