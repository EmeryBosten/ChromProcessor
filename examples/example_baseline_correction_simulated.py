"""
Benchmark: Baseline Correction on Simulated Chromatograms
========================================================

This script demonstrates and visually evaluates the performance of two
ChromProcessor baseline correction algorithms on a simulated
chromatographic dataset with a known ground-truth baseline.

The benchmark uses a synthetic chromatogram for which the individual
signal, noise, and baseline components are available. This allows
direct comparison between the true baseline and the baseline estimated
by the correction algorithms.

Workflow
--------
1. Load a simulated chromatogram from a MATLAB (.mat) file.
2. Extract the following simulation components:

   - Signal:
       Simulated chromatogram containing analyte peaks, baseline drift,
       and noise.

   - added_noise:
       Synthetic noise component added to the chromatogram.

   - baseline:
       Ground-truth baseline used during simulation.

3. Create a ChromProcessor Chromatogram object.
4. Apply baseline correction using the FlatFit algorithm.
5. Visualize the estimated baseline against the known baseline.
6. Repeat the procedure using the erPLS algorithm.
7. Compare the quality of both baseline estimates visually.

Dataset
-------
The benchmark dataset originates from a simulated chromatographic
framework in which baseline shape and noise levels are controlled.

The selected test case corresponds to:

- Data coverage level: 5
- Noise level: 1

The simulation provides access to the exact baseline used during
generation, enabling objective evaluation of baseline correction
performance.

Baseline Correction Methods
---------------------------
FlatFit
    Baseline estimation method optimized for chromatographic signals
    with slowly varying background trends.

erPLS
    Extended reweighted penalized least squares baseline correction
    algorithm. This method iteratively estimates the baseline by
    balancing smoothness and signal preservation.

Visualization
-------------
For each algorithm, the following signals are plotted:

- Blue:
    Raw chromatographic signal.

- Green:
    Ground-truth baseline from the simulation.

- Red dashed:
    Baseline estimated by the correction algorithm.

The plots provide a qualitative assessment of:

- Baseline reconstruction accuracy
- Peak preservation
- Sensitivity to baseline curvature
- Over- or under-estimation of the background signal

Applications
------------
This script can be used to:

- Benchmark baseline correction algorithms.
- Compare alternative baseline estimators.
- Validate ChromProcessor preprocessing methods.
- Generate figures for documentation or publications.
- Demonstrate baseline correction on synthetic chromatographic data.

Dependencies
------------
- NumPy
- SciPy
- Matplotlib
- ChromProcessor
"""

import numpy as np
from matplotlib import pyplot as plt
from scipy.io import loadmat
import os

from chromprocessor.classes import Chromatogram

os.chdir(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\SimulatedData_Leon\Baseline 1")

# Load simulated chromatogram and ground-truth components
filename = f"DataCoverageLevel{5}DataNoiseLevel{1}.mat"
S = loadmat(filename)

# Extract variables (adjust keys if needed depending on .mat structure)
Signal = S["Signal"][0]
added_noise = S["added_noise"][0]
baseline = S["baseline"][0]

y = Signal.astype(float)
x = (Signal - added_noise - baseline).astype(float)
# Ground-truth chromatogram with baseline but without noise
xbaseline = (Signal - added_noise).astype(float)

chrom = Chromatogram(y, None, None, None, np.linspace(0,10,len(y)),None)
chrom.remove_blank()

# Evaluate FlatFit baseline correction
chrom.correct_baseline(method = "flatfit")

# Compare raw signal, true baseline, and estimated baseline
plt.figure()
plt.rcParams.update({'font.size': 11.5})
plt.plot(np.linspace(0,10,len(y)),y, color = "blue",linewidth=2.0)
plt.plot(np.linspace(0,10,len(y)),baseline, color = "green",linewidth=2.0)
plt.plot(np.linspace(0,10,len(y)),chrom.baseline, color = "red",linewidth=2.5, linestyle="--")

plt.ylim(-0.5, 3)
plt.show()

# Evaluate erPLS baseline correction
chrom = Chromatogram(y, None, None, None, np.linspace(0,10,len(y)),None)
chrom.remove_blank()
chrom.correct_baseline(method = "erpls")

plt.figure()
plt.rcParams.update({'font.size': 11.5})
plt.plot(np.linspace(0,10,len(y)),y, color = "blue",linewidth=2.0)
plt.plot(np.linspace(0,10,len(y)),baseline, color = "green",linewidth=2.5)
plt.plot(np.linspace(0,10,len(y)),chrom.baseline, color = "red",linewidth=2.0, linestyle="--")

plt.ylim(-0.5, 3)
plt.show()
