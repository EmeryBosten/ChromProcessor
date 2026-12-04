"""
Benchmark: Noise Removal Performance on Simulated Chromatograms
==============================================================

This script evaluates the performance of the ChromProcessor noise
removal algorithm using a simulated chromatographic dataset with
controlled baseline distortions and noise levels.

For each simulated chromatogram, the script applies the ChromProcessor
denoising workflow and compares the processed signal against the
known ground truth available from the simulation.

Dataset
-------
The benchmark dataset consists of MATLAB (.mat) files generated from
simulated chromatograms. Each file corresponds to a unique
combination of:

- Data coverage level (1-10)
- Noise level (1-10)

Each simulation contains:

- Signal:
    Simulated chromatogram containing analyte peaks, baseline drift,
    and added noise.

- added_noise:
    The synthetic noise component added to the chromatogram.

- baseline:
    The simulated baseline contribution.

The benchmark therefore evaluates 100 chromatograms covering a broad
range of signal quality conditions.

Methodology
-----------
For each chromatogram:

1. Load the simulated signal and ground-truth components.
2. Construct a ChromProcessor Chromatogram object.
3. Apply the ChromProcessor denoising algorithm.
4. Compare the denoised chromatogram to the known reference signal.
5. Compute quantitative performance metrics.

Reference Signals
-----------------
Three signals are derived from the simulation:

- y:
    Raw simulated chromatogram
    (signal + baseline + noise).

- xbaseline:
    Baseline-containing chromatogram without added noise.
    Used as the reference for performance evaluation.

- x:
    Ideal chromatogram without baseline and without noise.
    Loaded for completeness but not used in the current benchmark.

Performance Metrics
-------------------
Root Mean Squared Error (RMSE)
    Measures the average deviation between the denoised chromatogram
    and the reference chromatogram.

Area Under Curve Relative Error (AUC Error)
    Measures the relative difference in integrated peak area between
    the denoised and reference chromatograms.

Signal-to-Noise Ratio (SNR)
    Estimates the quality of the denoised chromatogram based on the
    ratio between the maximum peak height and the residual noise
    amplitude.

Parallel Processing
-------------------
All 100 benchmark cases are processed in parallel using Joblib,
allowing efficient execution on multi-core systems.

Output
------
Three 10 × 10 result matrices are generated and exported as CSV files:

- RMSEBaseline1.csv
    Root Mean Squared Error for each noise level and coverage level.

- AUCBaseline1.csv
    Relative peak area errors.

- SNRBaseline1.csv
    Signal-to-noise ratios after denoising.

Rows correspond to data coverage levels and columns correspond to
noise levels.

Applications
------------
This benchmark can be used to:

- Quantify denoising accuracy.
- Compare ChromProcessor against alternative denoising methods.
- Evaluate robustness across varying signal quality conditions.
- Generate performance heatmaps and statistical summaries for
  publication purposes.

Dependencies
------------
- NumPy
- SciPy
- Pandas
- Joblib
- ChromProcessor
"""

import numpy as np
from scipy.io import loadmat
from joblib import Parallel, delayed
import pandas as pd

import os

from chromprocessor.classes import Chromatogram

from scipy.integrate import cumulative_trapezoid

def rmse(y, yhat):
    """
    Root Mean Squared Error between two vectors
    """
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    return np.sqrt(np.mean((y - yhat) ** 2))


def aucpr(chrom, z):
    """
    Compute relative error between AUCs of original and denoised chromatograms
    chrom = original chromatogram (without noise)
    z = denoised chromatogram
    err = relative error (percentage-like, but returned as fraction)
    """
    chrom = np.asarray(chrom)
    z = np.asarray(z)

    # Find peak regions
    k = np.where(chrom > 0.001)[0]

    # Cumulative trapezoidal integration
    Q1 = cumulative_trapezoid(chrom[k], initial=0)
    Q2 = cumulative_trapezoid(z[k], initial=0)

    err = np.abs(Q2[-1] - Q1[-1]) / Q1[-1]
    return err


def SNR(z):
    """
    Signal-to-noise ratio
    """
    z = np.asarray(z)

    Ph = np.max(z)
    Nmin = np.min(z[:25])
    Nmax = np.max(z[:25])

    snr = Ph / np.abs(Nmax - Nmin)
    return snr

os.chdir(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\SimulatedData_Leon\Baseline 1")
# Preallocate arrays
RMSEVarBEADS = np.zeros((10, 10))
AUCVarBEADS = np.zeros((10, 10))
SNRVarBEADS = np.zeros((10, 10))

def process(i, j):
    """
       Process a single simulated chromatogram.

       Parameters
       ----------
       i : int
           Data coverage level (1-10).

       j : int
           Noise level (1-10).

       Returns
       -------
       tuple
           (
               coverage_index,
               noise_index,
               rmse_value,
               auc_error,
               snr_value
           )

       Notes
       -----
       The function loads a simulated chromatogram, applies
       ChromProcessor denoising, and computes quantitative
       performance metrics relative to the known reference signal.
       """
    filename = f"DataCoverageLevel{i}DataNoiseLevel{j}.mat"
    S = loadmat(filename)

    # Extract variables (adjust keys if needed depending on .mat structure)
    Signal = S["Signal"][0]
    added_noise = S["added_noise"][0]
    baseline = S["baseline"][0]

    y = Signal.astype(float)
    x = (Signal - added_noise - baseline).astype(float)
    xbaseline = (Signal - added_noise).astype(float)

    chrom = Chromatogram(y, None, None, None, np.linspace(0,10,len(y)),time_MS=None)
    chrom.remove_blank()

    # processing of chromatogram
    #chrom.correct_baseline()
    chrom.remove_noise()

    rmse_val = rmse(xbaseline, chrom.chrom_1D)
    auc_val = aucpr(xbaseline, chrom.chrom_1D)
    snr_val = SNR(chrom.chrom_1D)

    return i - 1, j - 1, rmse_val, auc_val, snr_val


# Parallel loop (equivalent to MATLAB parfor)
results = Parallel(n_jobs=-1)(
    delayed(process)(i, j)
    for i in range(1, 11)
    for j in range(1, 11)
)

# Store results
for i, j, rmse_val, auc_val, snr_val in results:
    RMSEVarBEADS[i, j] = rmse_val
    AUCVarBEADS[i, j] = auc_val
    SNRVarBEADS[i, j] = snr_val


# Save to CSV (equivalent to writematrix)
pd.DataFrame(RMSEVarBEADS).to_csv(
    r"C:\Users\emery\OneDrive - KU Leuven\Own Work\ChromProcessor\Results\RMSEBaseline1.csv",
    index=False, header=False
)

pd.DataFrame(AUCVarBEADS).to_csv(
    r"C:\Users\emery\OneDrive - KU Leuven\Own Work\ChromProcessor\Results\AUCBaseline1.csv",
    index=False, header=False
)

pd.DataFrame(SNRVarBEADS).to_csv(
    r"C:\Users\emery\OneDrive - KU Leuven\Own Work\ChromProcessor\Results\SNRBaseline1.csv",
    index=False, header=False
)

