"""
Example: Conversion of mzML Mass Spectrometry Data to ChromProcessor Format
===========================================================================

This script converts raw LC-MS data stored in the mzML format into a
uniformly sampled mass spectrometry intensity matrix that can be
directly used by ChromProcessor.

The workflow extracts all MS1 scans from an mzML file, interpolates
each mass spectrum onto a common m/z grid, and stores the resulting
data as a NumPy array for efficient downstream processing.

Workflow
--------
1. Load an mzML file using pymzML.
2. Iterate through all spectra in the LC-MS run.
3. Select only MS1 scans.
4. Interpolate each spectrum onto a predefined m/z axis.
5. Construct a two-dimensional intensity matrix:

       rows    -> retention time scans
       columns -> m/z channels

6. Extract retention times for each scan.
7. Visualize the resulting dataset.
8. Save the processed data in NumPy format.

Input Data
----------
The script processes the file:

    Grad10minBlank.mzML

which corresponds to a blank LC-MS measurement acquired under the
same chromatographic conditions as the benchmark chromatograms.

Only MS1 spectra are retained. MS/MS (MS2 and higher) scans are
ignored.

Mass Spectral Resampling
------------------------
Individual mass spectra usually contain peak positions that differ
slightly between scans. To facilitate matrix operations and
chromatographic processing, all spectra are interpolated onto a
common m/z grid:

    100 ≤ m/z < 1000

with a spacing of:

    0.1 m/z

Each retention-time scan therefore contains intensity values on an
identical m/z axis.

Output Matrix
-------------
The generated matrix has dimensions:

    (number_of_scans, number_of_mz_channels)

where:

- Rows represent retention-time scans.
- Columns represent m/z values.

This matrix can subsequently be transposed and used directly by
ChromProcessor for:

- MS chromatogram generation
- Peak tracking
- Spectral extraction
- Compound identification
- Peak deconvolution

Visualizations
--------------
The script generates two diagnostic plots:

Total Ion Trace
    Displays the maximum intensity observed in each scan as a
    function of retention time.

Single Mass Spectrum
    Displays the interpolated spectrum from one selected scan
    (scan 1100).

These plots provide a quick quality-control assessment of the
converted dataset.

Output Files
------------
The processed mass spectrometry data are saved as:

    col1_pH8_ACN_10min_blank_ms.npy

Optional output:

    col1_pH8_ACN_10min_time_ms.npy

can also be generated to store the retention-time axis.

Applications
------------
This script can be used to:

- Convert raw LC-MS data into ChromProcessor-compatible format.
- Generate MS intensity matrices from mzML files.
- Prepare data for peak tracking workflows.
- Extract retention-time aligned MS data.
- Create benchmark datasets for chromatographic analysis.

Dependencies
------------
- NumPy
- Matplotlib
- pymzML

Notes
-----
The interpolation step standardizes all spectra onto a common m/z
grid. While this slightly increases memory usage, it greatly
simplifies downstream processing, spectral comparison, and
multivariate analysis.

Because the example processes a blank run, the resulting matrix can
be used for subsequent background subtraction during LC-MS data
analysis.
"""

import numpy as np
import pymzml
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Load mzML file
# ------------------------------------------------------------------
run = pymzml.run.Reader(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minBlank.mzML")

# Common m/z grid used to align all spectra onto the same axis
mz_grid = np.arange(100, 1000, 0.1)

# Extract MS1 scans and interpolate each spectrum onto the common
# m/z grid
rts = []
cube = []

for spectrum in run:

    if spectrum.ms_level != 1:
        continue
    # Convert list of spectra into an intensity matrix
    # Shape: (n_scans, n_mz_channels)
    intensity_grid = np.interp(
        mz_grid,
        spectrum.mz,
        spectrum.i,
        left=0,
        right=0
    )

    rts.append(
        spectrum.scan_time_in_minutes()
    )

    cube.append(intensity_grid)

cube = np.array(cube)

# Visualize scan intensities across the chromatographic run
print(cube.shape)
plt.figure()
plt.plot(rts,np.max(cube,axis=1))
plt.show()

# Visualize an example interpolated mass spectrum
plt.figure()
plt.plot(cube[1100,:])
plt.show()

# Save processed MS matrix for later use in ChromProcessor
#np.save("col1_pH8_ACN_10min_time_ms", rts)
np.save("col1_pH8_ACN_10min_blank_ms", cube)