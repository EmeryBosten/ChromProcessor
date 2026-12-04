"""
Example: Reproduction of Peak Detection from Wahab et al. (2024)
================================================================

This example demonstrates the application of the ChromProcessor
preprocessing and peak detection workflow to chromatographic data
digitized from a published scientific study.

The script reproduces the analysis of the chromatogram presented in
Figure 3 of:

    Wahab et al. (2024)

and serves as a validation example showing how ChromProcessor performs
on literature-derived chromatographic data.

Workflow
--------
1. Load chromatographic data from an Excel workbook.
2. Extract retention time and signal intensity values.
3. Create a Chromatogram object.
4. Restrict the analysis to the region of interest.
5. Apply baseline correction using the FlatFit algorithm.
6. Perform signal denoising.
7. Detect chromatographic peaks.

Dataset
-------
The chromatographic data are stored in the worksheet:

    Figure3

of the file:

    ReplicationData_Wahabetal2024.xlsx

The dataset consists of digitized chromatographic coordinates
(retention time and absorbance) extracted from the published figure.

Only every third data point is retained to match the original
sampling density used during the reproduction study.

Preprocessing
-------------
The chromatogram is processed using the standard ChromProcessor
workflow:

1. Blank removal
2. Time-window extraction
3. Baseline correction
4. Noise removal
5. Peak detection

Time Window Selection
---------------------
The analysis is restricted to the interval:

    5 min ≤ retention time ≤ 10 min

This focuses the evaluation on the chromatographic region containing
the peaks of interest while excluding unrelated portions of the run.

Baseline Correction
-------------------
Baseline drift is removed using the FlatFit algorithm:

    chrom.correct_baseline(method="Flatfit")

FlatFit is designed to estimate smooth chromatographic baselines while
preserving peak shape and peak area.

Peak Detection
--------------
After preprocessing, ChromProcessor identifies chromatographic peaks
automatically using the default peak detection settings.

Detected peaks are stored as peak objects containing information such
as:

- Apex position
- Peak boundaries
- Peak width
- Peak height

Applications
------------
This example can be used to:

- Reproduce chromatographic analyses reported in the literature.
- Validate ChromProcessor on external datasets.
- Compare ChromProcessor with published approaches.
- Evaluate preprocessing and peak detection performance.
- Demonstrate reproducible chromatographic data analysis.

Dependencies
------------
- NumPy
- Pandas
- ChromProcessor

Outputs
-------
The script produces:

- A baseline-corrected chromatogram
- A denoised chromatogram
- Automatically detected peaks

These results can be compared directly against the chromatographic
features reported in the original publication.

Notes
-----
This example is intended as a replication study rather than a
benchmark. The goal is to demonstrate that ChromProcessor can be
applied successfully to chromatographic datasets originating from
published research and recover the relevant chromatographic features
through its standard preprocessing workflow.
"""

import pandas as pd
import numpy as np

from chromprocessor.classes import Chromatogram


file = r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\ReplicationData_Wahabetal2024.xlsx"

# Figure 3
df = pd.read_excel(
    file,
    sheet_name="Figure3",
    header=None
)

# Convert columns to numpy arrays
x = df.iloc[:, 0].to_numpy(dtype=float)[::3]
y = df.iloc[:, 1].to_numpy(dtype=float)[::3]

#Initialize chromatogram
chrom = Chromatogram(y, None, None, None, x, None)
chrom.remove_blank()
chrom.extract_time(5,10)
chrom.from_2D_to_1D()

# processing of chromatogram
chrom.correct_baseline(method="Flatfit")
chrom.remove_noise()
chrom.detect_peaks()
