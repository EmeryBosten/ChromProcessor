"""
Example: UV-Based Peak Deconvolution and Peak Tracking
=====================================================

This example demonstrates the application of ChromProcessor to
multi-wavelength chromatographic data for:

- Baseline correction
- Noise removal
- Peak detection
- Peak deconvolution
- UV spectral extraction
- Compound tracking across chromatograms

The workflow is applied to two chromatograms stored as MATLAB files.
After deconvolution, the extracted UV spectra are compared and the
identified compounds are tracked between chromatographic runs.

Dataset
-------
The example uses two chromatograms:

- chrom1.mat
- chrom3.mat

Each dataset contains a multi-wavelength absorbance matrix stored as:

    myTable

Rows correspond to wavelengths and columns correspond to retention
time points.

Workflow
--------
For each chromatogram:

1. Load the multi-wavelength absorbance matrix.
2. Create a Chromatogram object.
3. Remove blank contributions.
4. Convert the DAD matrix into a one-dimensional chromatogram.
5. Apply baseline correction using the FlatFit algorithm.
6. Remove high-frequency noise.
7. Detect chromatographic peaks.
8. Deconvolute overlapping peak groups using the Fraser-Suzuki model.

After processing the individual chromatograms:

9. Extract UV spectra associated with the resolved components.
10. Compare spectra of selected compounds across chromatograms.
11. Track compounds between chromatographic runs.

Peak Detection
--------------
Peak detection is performed using:

    chrom.detect_peaks(
        height_ratio=10,
        width=0,
        remove_0_width=True
    )

The detected peak maxima are visualized on the processed
chromatogram.

Peak Deconvolution
-----------------
Overlapping chromatographic peaks are resolved using the
Fraser-Suzuki peak-shape model:

    chrom.deconvolve_peaks(FraserSuzuki())

For each resolved component, ChromProcessor estimates:

- Concentration profile
- Peak shape parameters
- UV absorption spectrum

Spectral Comparison
-------------------
UV spectra from selected peak groups are plotted to assess spectral
consistency between the two chromatograms.

The comparison demonstrates how deconvolution can recover compound-
specific spectra that can subsequently be used for identification
and tracking purposes.

Peak Tracking
-------------
Compounds are matched across chromatograms using:

    Chromatograms.track_peaks()

The resulting retention-time table summarizes the correspondence
between compounds detected in both chromatographic runs.

Outputs
-------
The script generates:

- Processed chromatograms with detected peak maxima
- Deconvolution results
- UV spectral comparisons between chromatograms
- Retention-time tracking table

Applications
------------
This example can be used to:

- Demonstrate UV-based peak tracking.
- Evaluate deconvolution performance.
- Compare extracted UV spectra across chromatograms.
- Assess chromatographic reproducibility.
- Validate compound matching workflows.
- Generate examples for documentation and teaching.

Dependencies
------------
- NumPy
- Matplotlib
- SciPy
- ChromProcessor

Notes
-----
This example relies exclusively on UV spectral information for
deconvolution and compound matching. No mass spectrometry data are
used. Consequently, successful tracking depends on sufficient
differences in UV spectra and chromatographic retention behavior
between compounds.
"""


import numpy as np
from matplotlib import pyplot as plt
from scipy.io import loadmat
import os

from chromprocessor.classes import Chromatogram, Chromatograms
from chromprocessor.peak_models import BiGaussianTailing, Bemg, FraserSuzuki

os.chdir(r"C:\Users\emery\OneDrive - KU Leuven\Matlab scripts\Automation")

# ------------------------------------------------------------------
# Chromatogram 1
# Load and preprocess multi-wavelength DAD data
# -----------------------------------------
filename = f"chrom1.mat"
S = loadmat(filename)

# Extract variables (adjust keys if needed depending on .mat structure)
Signal = S["myTable"].transpose()

y = Signal.astype(float)

chrom1 = Chromatogram(y, None, None, None, np.linspace(0,10,y.shape[1]),None)
chrom1.remove_blank()
chrom1.from_2D_to_1D()

# processing of chromatogram
chrom1.correct_baseline(method="flatfit")
chrom1.remove_noise()
chrom1.detect_peaks(height_ratio=10,width=0,remove_0_width=True)

# Plot
plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom1.time,chrom1.chrom_1D, linewidth=2)
for peak in chrom1.peaks:
    plt.plot(chrom1.time[peak.all_maxima],chrom1.chrom_1D[peak.all_maxima], marker='*', linestyle='None')

# Resolve overlapping peak groups using the Fraser-Suzuki model
chrom1.deconvolve_peaks(FraserSuzuki())


# ------------------------------------------------------------------
# Chromatogram 2
# Repeat preprocessing and deconvolution workflow
# ------------------------------------------------------------------
filename = f"chrom3.mat"
S = loadmat(filename)

# Extract variables (adjust keys if needed depending on .mat structure)
Signal = S["myTable"].transpose()

y = Signal.astype(float)

chrom2 = Chromatogram(y, None, None, None, np.linspace(0,10,y.shape[1]),None)
chrom2.remove_blank()
chrom2.from_2D_to_1D()

# processing of chromatogram
chrom2.correct_baseline(method="flatfit")
chrom2.remove_noise()
chrom2.detect_peaks(height_ratio=10,width=0,remove_0_width=True)

# Plot
plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom2.time,chrom2.chrom_1D, linewidth=2)
for peak in chrom2.peaks:
    plt.plot(chrom2.time[peak.all_maxima],chrom2.chrom_1D[peak.all_maxima], marker='*', linestyle='None')


chrom2.deconvolve_peaks(FraserSuzuki())

# Compare extracted UV spectra for selected compounds
# between chromatographic runs
for g in [1, 2, 3, 5 ]:
    group = g
    plt.rcParams.update({'font.size': 11.5})
    plt.figure()
    plt.plot(np.arange(200,320,2),chrom1.peaks[group].spectra[0], linewidth=2, color = "blue")
    plt.plot(np.arange(200,320,2),chrom2.peaks[group].spectra[0], linewidth=2, color = "red")
    plt.show()

# Track compounds across chromatograms based on retention
# behavior and UV spectral similarity
chroms = Chromatograms([chrom1, chrom2],False, UV=True)
[retentionTimeTable, multi_peaks] = chroms.track_peaks(preprocessing=True, height_ratio=10, width = 0, remove_0_width=True)
print(retentionTimeTable)