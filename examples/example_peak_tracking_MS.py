"""
Example: LC-DAD-MS Peak Deconvolution and Peak Tracking
======================================================

This example demonstrates the complete ChromProcessor workflow for
processing and tracking compounds across multiple chromatographic
experiments containing both diode-array detector (DAD) and mass
spectrometry (MS) data.

The workflow combines:

- DAD preprocessing
- Baseline correction
- Noise removal
- Peak detection
- Peak deconvolution
- Mass spectrum extraction
- Peak tracking across chromatograms
- Recovery of missing peaks

Datasets
--------
Two benchmark chromatograms are analyzed:

Chromatogram 1
    ACQUITY BEH Phenyl-Hexyl , pH 8, acetonitrile gradient,
    15-minute separation.

Chromatogram 2
    ACQUITY BEH Phenyl-Hexyl , pH 8, acetonitrile gradient,
    10-minute separation.

For both chromatograms, the following data are available:

- Multi-wavelength DAD measurements
- Blank DAD measurements
- MS intensity matrices
- Blank MS measurements
- MS retention-time axis

Workflow
--------
For each chromatogram:

1. Load DAD and MS data.
2. Remove blank contributions.
3. Restrict analysis to the chromatographic region of interest.
4. Convert the multi-dimensional detector data into a
   one-dimensional chromatogram.
5. Perform baseline correction.
6. Remove high-frequency noise.
7. Detect chromatographic peaks.
8. Deconvolute overlapping peak groups using the Fraser-Suzuki
   peak-shape model.
9. Extract UV spectra of individual compounds.
10. Extract compound-specific mass spectra.

Following individual chromatogram processing, compounds are tracked
between chromatograms based primarily on their MS signatures.

Peak Deconvolution
-----------------
Peak groups are resolved using the Fraser-Suzuki model:

    chrom.deconvolve_peaks(FraserSuzuki())

The deconvolution procedure estimates:

- Individual concentration profiles
- UV spectra
- Peak-shape parameters

for each co-eluting component.

Mass Spectrum Extraction
------------------------
After deconvolution, compound-specific mass spectra are extracted
from the MS data:

    chrom.getMSspec(FraserSuzuki())

The extracted spectra can subsequently be used for:

- Compound identification
- Peak matching
- Peak tracking across chromatograms

Peak Tracking
-------------
The Chromatograms class is used to establish correspondence between
compounds detected in different chromatograms.

Tracking is performed using:

    chroms.track_peaks(
        preprocessing=False,
        height_ratio=100,
        width=0,
        remove_0_width=True,
        already_detected=True
    )

Because peak detection has already been performed individually,
tracking operates directly on the detected compounds.

Missing Peak Recovery
---------------------
After compound matching, the script attempts to recover compounds that
were not detected in one or more chromatograms:

    chroms.deconvolute_missing_peaks()

This procedure uses information from the tracked compounds to locate
and deconvolute missing peaks in the corresponding chromatograms.

Outputs
-------
The script produces:

- Number of detected peak maxima per chromatogram
- Example UV spectra recovered from DAD deconvolution
- Example compound-specific MS spectra
- Compound retention-time tracking table
- Recovery of previously missing compounds

Applications
------------
This example can be used to:

- Demonstrate the full LC-DAD-MS workflow.
- Benchmark peak tracking performance.
- Validate chromatographic deconvolution.
- Test mass spectrum extraction.
- Evaluate missing-peak recovery strategies.
- Generate compound correspondence tables across chromatographic
  conditions.

Dependencies
------------
- NumPy
- Matplotlib
- rainbow
- ChromProcessor

Notes
-----
This example assumes that MS and DAD data have already been aligned.
The retention-time shift parameter is manually specified for both
chromatograms:

    chrom.shift = 0.235

to compensate for detector offset between the DAD and MS systems.

The peak tracking step is performed primarily using MS information
(UV=False), making the workflow particularly suitable for datasets
containing compounds with highly similar UV spectra but distinct
mass spectral signatures.
"""

import numpy as np
from pathlib import Path
import rainbow as rb
import matplotlib.pyplot as plt

from chromprocessor.classes import Chromatogram, Chromatograms
from chromprocessor.peak_models import BiGaussianTailing, FraserSuzuki,Bemg

base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor")

# ------------------------------------------------------------------
# Chromatogram 1
# ACN gradient, 15 min
# ------------------------------------------------------------------

#Load DAD and MS
data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 15min\Grad15minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 15min\Grad15minBlank.d")
blank = data.datafiles[0]

ms_data = np.load("col1_pH8_ACN_15min_ms.npy")
ms_data_blank = np.load("col1_pH8_ACN_15min_blank_ms.npy")
ms_time = np.load("col1_pH8_ACN_15min_time_ms.npy")

#Initialize chromatogram
chrom4 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), np.transpose(ms_data), np.transpose(ms_data_blank), dad.xlabels, ms_time)
chrom4.shift = 0.235
chrom4.remove_blank()
chrom4.extract_time(0.5,15)
chrom4.from_2D_to_1D()

# processing of chromatogram
chrom4.correct_baseline()
chrom4.remove_noise()
chrom4.detect_peaks()

count = 0
for p in chrom4.peaks:
    count = count + len(p.all_maxima)
print(count)

# Resolve overlapping peak groups and recover compound spectra
chrom4.deconvolve_peaks(FraserSuzuki())
plt.figure()
plt.plot(chrom4.peaks[9].spectra[0])
plt.show()

# Extract compound-specific mass spectra from deconvolution results
chrom4.getMSspec(FraserSuzuki())
plt.figure()
plt.plot(chrom4.peaks[0].spectra_MS[1])
plt.show()

# ------------------------------------------------------------------
# Chromatogram 2
# ACN gradient, 10 min
# ------------------------------------------------------------------

# Load chromatogram

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minBlank.d")
blank = data.datafiles[0]

ms_data = np.load("col1_pH8_ACN_10min_ms.npy")
ms_data_blank = np.load("col1_pH8_ACN_10min_blank_ms.npy")
ms_time = np.load("col1_pH8_ACN_10min_time_ms.npy")

#Initialize chromatogram
chrom5 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), np.transpose(ms_data[0:-1,:]), np.transpose(ms_data_blank), dad.xlabels, ms_time)
chrom5.shift = 0.235
chrom5.remove_blank()
chrom5.extract_time(0.5,10)
chrom5.from_2D_to_1D()

# processing of chromatogram
chrom5.correct_baseline()
chrom5.remove_noise()
chrom5.detect_peaks(remove_0_width=True)

count = 0
for p in chrom5.peaks:
    count = count + len(p.all_maxima)
print(count)

chrom5.deconvolve_peaks(FraserSuzuki())
plt.figure()
plt.plot(chrom5.peaks[8].spectra[0])
plt.show()

chrom5.getMSspec(FraserSuzuki())
plt.figure()
plt.plot(chrom5.peaks[0].spectra_MS[1])
plt.show()

# Track compounds between chromatograms using MS information
chroms = Chromatograms([chrom4, chrom5],True, UV = False)
[retentionTimeTable, multi_peaks] = chroms.track_peaks(preprocessing=False, height_ratio=100, width = 0, remove_0_width=True, already_detected=True)
print(retentionTimeTable)
#np.savetxt("retention_time_table_MS.csv", retentionTimeTable, delimiter = ",")

# Recover compounds that were not initially detected in one of the
# chromatograms
chroms.deconvolute_missing_peaks(reference_chrom=0)


