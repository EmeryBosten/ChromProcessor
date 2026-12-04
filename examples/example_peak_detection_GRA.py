"""
Example: Peak Detection Validation Using Reference Compound Chromatograms
=========================================================================

This example demonstrates the application and validation of the
ChromProcessor peak detection workflow on a gradient HPLC chromatogram.

The script compares automatically detected peaks in a complex mixture
against chromatograms of individually measured reference compounds.
This enables visual assessment of peak detection accuracy and compound
coverage.

Workflow
--------
1. Load a mixture chromatogram.
2. Load the corresponding baseline chromatogram.
3. Perform baseline subtraction.
4. Create a ChromProcessor Chromatogram object.
5. Apply standard preprocessing:
   - Baseline correction
   - Noise removal
6. Detect chromatographic peaks.
7. Compare detected peak positions with chromatograms acquired from
   individual reference compounds.
8. Visualize first-derivative information to inspect chromatographic
   peak transitions and apex locations.

Dataset
-------
The example uses a gradient chromatographic separation containing
multiple compounds.

Two primary datasets are loaded:

- MIX_F10.CSV
    Chromatogram of the complete mixture.

- BASELINE.CSV
    Measured baseline chromatogram used for baseline subtraction.

In addition, chromatograms from individual reference compounds are
loaded to enable comparison with the peaks detected in the mixture.

Preprocessing
-------------
The mixture chromatogram is processed using the standard
ChromProcessor preprocessing workflow:

1. Blank removal
2. Baseline correction
3. Noise removal
4. Peak detection

Peak Detection
--------------
Detected peak maxima are identified automatically and stored as peak
objects within the Chromatogram instance.

Each detected peak contains:

- Retention time
- Peak boundaries
- Peak apex locations
- Peak width information

Visualization
-------------
The script generates a three-panel figure:

Panel 1: Processed Chromatogram
    Displays the preprocessed chromatogram and automatically detected
    peak maxima.

Panel 2: Second Derivative
    Compares the second derivative of the raw chromatogram and the
    processed chromatogram.

Panel 3: Reference Compound Chromatograms
    Displays chromatograms of all individual reference compounds.

    Detected peak positions in the mixture are overlaid as red
    markers, enabling direct visual comparison between detected peaks
    and experimentally measured reference compounds.

Applications
------------
This example can be used to:

- Validate peak detection performance.
- Evaluate chromatographic preprocessing settings.
- Compare detected peaks against known compounds.
- Investigate missed or incorrectly detected peaks.
- Support peak assignment workflows.
- Generate figures for benchmarking or publication.

Dependencies
------------
- NumPy
- Pandas
- Matplotlib
- pathlib
- ChromProcessor

Notes
-----
This example focuses exclusively on peak detection performance.
Compound identification, spectral analysis, and peak deconvolution
are not performed. The individual compound chromatograms serve solely
as a reference for validating the detected retention times in the
mixture chromatogram.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from chromprocessor.classes import Chromatogram

base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\CNN\GRA")

chrom = pd.read_csv(base_path / "MIX_F10.CSV", sep="\t", encoding="utf-16").to_numpy()
baseline = pd.read_csv(base_path / "BASELINE.CSV", sep="\t",  encoding="utf-16").to_numpy()

x = chrom[:,0]
y = chrom[:,1]
base = baseline[:,1]

noise = 0.00 * (np.random.rand(len(y)) - 0.5)
y = y - base + noise

#Initialize chromatogram
chrom = Chromatogram(y, None, None, None, x, None)
chrom.remove_blank()
chrom.from_2D_to_1D()

# processing of chromatogram
chrom.correct_baseline()
chrom.remove_noise()
chrom.detect_peaks()

fig, axs = plt.subplots(3,1)
axs[0].plot(chrom.time,chrom.chrom_1D)
plt.xlabel("Time", fontsize=12.5)
plt.ylabel("Absorbance", fontsize=12.5)
for peak in chrom.peaks:
    axs[0].plot(chrom.time[peak.all_maxima],chrom.chrom_1D[peak.all_maxima], marker='*', linestyle='None')

# Load chromatograms of individual reference compounds
filenames = [
"02.CSV","04.CSV","05.CSV","12.CSV","27.CSV","30.CSV","34.CSV","38.CSV","39.CSV",
"55.CSV","59.CSV","67.CSV","68.CSV","70.CSV","73.CSV","74.CSV","76.CSV","81.CSV",
"85.CSV","90.CSV","LII.CSV","LIV.CSV","LV.CSV","LVI.CSV","LX.CSV","XI.CSV","XL.CSV",
"XLI.CSV","XLV.CSV","XLVI.CSV","XLVIII.CSV","XV.CSV","XXI.CSV","XXIII.CSV","XXIX.CSV",
"XXVII.CSV","XXVIII.CSV","XXXIII.CSV","XXXIX.CSV","XXXV.CSV","XXXVII.CSV","XXXVIII.CSV"
]
cmps = [pd.read_csv(base_path / f, sep="\t", encoding="utf-16").to_numpy() for f in filenames]

# Compare detected peak positions against reference compounds
# Generate validation figure showing:
#   - processed chromatogram
#   - signal derivatives
#   - reference compound chromatograms
#   - detected peak locations
for cmp in cmps:
    axs[2].plot(cmp[500:-1,0], cmp[500:-1,1], linewidth=2)

for peak in chrom.peaks:
    axs[2].plot(chrom.time[peak.all_maxima],0, marker='|', linestyle='None', color = "red", linewidth=2)

axs[1].plot(chrom.time[:-1],np.diff(y), color="blue",linewidth=2)
axs[1].plot(chrom.time[:-1],np.diff(chrom.chrom_1D), color="black",linewidth=1)


#plt.plot(x[apex_loc], -5*np.ones_like(apex_loc), '|r', linewidth=1)
#plt.xlabel("Time", fontsize=12.5)
#plt.ylabel("Absorbance", fontsize=12.5)
plt.show()