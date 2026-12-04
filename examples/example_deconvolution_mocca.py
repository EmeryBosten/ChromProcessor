"""
Example: Deconvolution of MOCCA2 Diterpene Ester Dataset
========================================================

This example demonstrates the complete ChromProcessor workflow on a
real diode-array detector (DAD) chromatogram obtained from the MOCCA2
example datasets.

The script illustrates how ChromProcessor can be used to:

1. Import a multi-wavelength DAD chromatogram.
2. Convert the two-dimensional signal into a one-dimensional
   chromatogram for peak processing.
3. Perform baseline correction.
4. Remove high-frequency noise.
5. Detect chromatographic peaks.
6. Deconvolute overlapping peak groups using a chromatographic
   peak-shape model.
7. Recover individual concentration profiles.
8. Extract UV spectra associated with the resolved components.

Dataset
-------
The example uses the MOCCA2 diterpene ester dataset:

    example_data.diterpene_esters()

This dataset contains diode-array chromatographic measurements of
multiple diterpene ester compounds exhibiting varying degrees of
chromatographic overlap.

Only the final chromatogram of the dataset is used in this example.
The initial part of the chromatogram is excluded to focus the analysis
on the region containing the compounds of interest.

Processing Workflow
-------------------
The chromatogram undergoes the following preprocessing steps:

1. Blank removal
2. Conversion of the DAD matrix to a one-dimensional chromatogram
3. Baseline correction
4. Noise removal
5. Peak detection

Following preprocessing, chromatographic peak groups are deconvoluted
using the Fraser-Suzuki peak-shape model.

Deconvolution
-------------
The Fraser-Suzuki model is used to resolve partially overlapping
chromatographic peaks into their individual component profiles.

For each resolved component, ChromProcessor estimates:

- Concentration profile
- Peak shape parameters
- UV absorption spectrum

Visualizations
--------------
The script generates several figures:

Preprocessing Figure
    Displays the raw chromatogram, estimated baseline,
    and processed chromatogram.

Peak Detection Figure
    Shows detected peak maxima on the processed chromatogram.

Deconvolution Figure
    Displays the original chromatogram together with the
    recovered concentration profiles for each component.

Spectral Figure
    Displays the UV spectra extracted for all resolved
    components.

Applications
------------
This example can be used to:

- Learn the ChromProcessor workflow.
- Demonstrate chromatographic deconvolution.
- Validate peak detection settings.
- Investigate overlapping peaks in DAD data.
- Compare alternative peak-shape models.

Dependencies
------------
- NumPy
- Matplotlib
- MOCCA2
- ChromProcessor
"""

from matplotlib import pyplot as plt
from mocca2 import example_data
from chromprocessor.classes import Chromatogram, Chromatograms
from chromprocessor.peak_models import BiGaussianTailing, FraserSuzuki,Bemg
import numpy as np

# Load example chromatogram
chromatogram = example_data.diterpene_esters()["chromatogram"].to_numpy()[-1]
chrom = Chromatogram(chromatogram.data[:,2500:-1], None, None, None, chromatogram.time[2500:-1],None)
#chromatogram = example_data.example_2()
#chrom = Chromatogram(chromatogram.data[:,500:-1], None, None, None, chromatogram.time[500:-1],None)
chrom.remove_blank()
chrom.from_2D_to_1D()

# processing of chromatogram
chrom.correct_baseline()
chrom.remove_noise()
plt.rcParams.update({'font.size': 11.5})
plt.plot(chrom.time,np.mean(chromatogram.data[:,2500:-1],axis = 0), linewidth=2, color = "blue")
plt.plot(chrom.time,chrom.chrom_1D, linewidth=2, color = "black")
plt.plot(chrom.time,chrom.baseline, linewidth=2, color = "red")

# Detect peaks
chrom.detect_peaks(remove_0_width=True)

# Plot detected peaks
plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom.time,chrom.chrom_1D, linewidth=2)
for peak in chrom.peaks:
    plt.plot(chrom.time[peak.all_maxima],chrom.chrom_1D[peak.all_maxima], marker='*', linestyle='None')

# Deconvolve peaks
chrom.deconvolve_peaks(FraserSuzuki())
#Visualize recovered concentration profiles
colors = ["orange", "green", "blue","red"]
plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom.time,chrom.chrom_1D, linewidth=2)
for idx, peak in enumerate(chrom.peaks):
    for j in range(chrom.peaks[idx].concentrations.shape[0]):
        plt.plot(chrom.peaks[idx].time(chrom.time), chrom.peaks[idx].concentrations[j], linewidth=2,color = colors[j])

#Visualize recover spectra
colors = ["orange", "green", "blue","red"]
plt.figure()
for g in range(len(chrom.peaks)):
    group = g
    nb_cmps = len(chrom.peaks[group].all_maxima)
    for i in range(nb_cmps):
        plt.plot(np.arange(200,401,1),chrom.peaks[group].spectra[i], linewidth=2, color = colors[i])
plt.show()
