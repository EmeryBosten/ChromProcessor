"""
Example: Baseline Correction and Denoising of Chromatographic Data
=================================================================

This example demonstrates the preprocessing workflow implemented in
ChromProcessor using a synthetic chromatographic dataset containing
varying baseline levels and additive noise.

The script illustrates how baseline correction and noise removal can
be applied to recover the underlying chromatographic signal prior to
peak detection and quantitative analysis.

Dataset
-------
The input dataset contains eight simulated chromatograms with
different background levels together with a separate noise signal.

Each chromatogram exhibits:

- Multiple chromatographic peaks
- Slowly varying baseline drift
- Additive noise
- Different signal intensities

In this example, the fifth chromatogram is combined with the provided
noise signal to create a realistic noisy chromatographic measurement.

Workflow
--------
1. Load the simulated chromatographic dataset.
2. Visualize all chromatograms to illustrate baseline variation.
3. Select a single chromatogram and add noise.
4. Construct a ChromProcessor Chromatogram object.
5. Perform baseline correction using the FlatFit algorithm.
6. Apply denoising.
7. Visualize the preprocessing results.

Baseline Correction
-------------------
The baseline is estimated using the FlatFit algorithm:

    chrom.correct_baseline(method="flatfit")

The estimated baseline is subsequently removed from the raw
chromatogram to generate a baseline-corrected signal.

Noise Removal
-------------
After baseline correction, the ChromProcessor denoising algorithm is
applied:

    chrom.remove_noise()

This step reduces high-frequency noise while preserving
chromatographic peak shape and peak area.

Visualizations
--------------
The script generates several figures:

Overview Figure
    Displays all simulated chromatograms and their varying
    background levels.

Raw Signal Figure
    Shows the selected chromatogram after adding noise.

Baseline Correction Figure
    Compares:

    - Raw chromatogram
    - Baseline-corrected chromatogram
    - Estimated baseline

Denoising Figure
    Compares the raw chromatogram with the denoised signal.

Detailed Inspection Figure
    Provides zoomed-in views of selected chromatographic regions to
    facilitate visual assessment of baseline correction and noise
    suppression performance.

Color Convention
----------------
Throughout the figures:

- Blue:
    Raw chromatographic signal

- Green:
    Processed chromatogram

- Red dashed:
    Estimated baseline

- Black:
    Reconstructed signal obtained from the processed chromatogram
    and estimated baseline

Applications
------------
This example can be used to:

- Demonstrate ChromProcessor preprocessing capabilities
- Evaluate baseline correction performance
- Assess denoising quality
- Generate documentation figures
- Compare alternative baseline estimators
- Validate preprocessing settings prior to peak detection

Dependencies
------------
- NumPy
- Matplotlib
- ChromProcessor

Notes
-----
This example focuses exclusively on preprocessing. Peak detection,
peak integration, and deconvolution are not performed. The goal is
to illustrate how baseline correction and denoising affect the
chromatographic signal before downstream analysis.
"""

import numpy as np
import matplotlib.pyplot as plt

from chromprocessor.classes import Chromatogram

filename = "C:/Users/emery/OneDrive - KU Leuven/Chromatograms/"
# Eight chromatograms with different background levels look like this
data = np.genfromtxt(filename + 'chromatograms_and_noise.csv', skip_header=4, delimiter=',')
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
for i in range(8):
    axes[0].plot(data[:, i], label=i)
    axes[1].plot(data[:, i], '.-', label=i)
axes[1].set_ylim(0, 100)
axes[1].set_xlim(1500, 3500)
axes[1].legend(ncol=4)
plt.show()

# We are going to use forth data + noise
y = data[:, 4] + data[:, 8]
#y = data[:, 5]
fig, axes = plt.subplots(1, 2, figsize=(15, 3))
axes[0].plot(y)
axes[1].plot(y)
axes[1].set_ylim(-10, 200)
plt.show()

chrom = Chromatogram(y, None, None, None, np.linspace(0,10,len(y)),None)
chrom.remove_blank()

# processing of chromatogram
chrom.correct_baseline(method = "flatfit")

# Generate publication-style visualization illustrating:
# - raw signal
# - baseline estimate
# - processed chromatogram
# - zoomed-in regions of interest
plt.figure()
plt.rcParams.update({'font.size': 11.5})
plt.plot( np.linspace(0,10,len(y)),y)
plt.plot( np.linspace(0,10,len(y)),chrom.chrom_1D)
plt.plot( np.linspace(0,10,len(y)),chrom.baseline)
plt.ylim(-10, 200)
plt.show()
chrom.remove_noise()
plt.figure()
plt.plot(np.linspace(0,10,len(y)),y)
plt.plot(np.linspace(0,10,len(y)),chrom.chrom_1D)
plt.ylim(-10, 200)
plt.show()

ax1 = plt.subplot(2,1,1)
ax1.plot(np.linspace(0,10,len(y)),y, color = "blue")
ax1.set_ylim(-10, 300)
#ax2 = plt.subplot(3,2,2)
#ax2.plot(np.linspace(0,10,len(y)),y, color = "blue")
#ax2.set_ylim(-10, 200)
ax3 = plt.subplot(4,1,3)
ax3.plot(np.linspace(0,10,len(y)),y, linewidth=1.5, color = "blue")
ax3.plot(np.linspace(0,10,len(y)),chrom.chrom_1D, color = "green", linewidth = 1.5)
ax3.plot(np.linspace(0,10,len(y)),chrom.baseline, linestyle='--', color='red', linewidth=1)
ax4 = plt.subplot(4,2,7)
ax4.set_xlim(1.25, 2.5)
ax4.set_ylim(-20, 300)
ax4.plot(np.linspace(0,10,len(y)),y, color = "blue")
ax4.plot(np.linspace(0,10,len(y)),chrom.chrom_1D+chrom.baseline, color = "black")
ax4.plot(np.linspace(0,10,len(y)),chrom.chrom_1D, color = "green")

ax5 = plt.subplot(4,2,8)
ax5.set_xlim(3.125, 4.37)
ax5.set_ylim(-20, 550)
ax5.plot(np.linspace(0,10,len(y)),y, color = "blue")
ax5.plot(np.linspace(0,10,len(y)),chrom.chrom_1D + chrom.baseline, color = "black")
ax5.plot(np.linspace(0,10,len(y)),chrom.chrom_1D, color = "green")

plt.subplots_adjust(hspace=0.3)
plt.show()