"""
Benchmark: Peak Detection on Experimental HPLC Chromatograms
===========================================================

This script benchmarks the ChromProcessor peak detection workflow on
five (additional) experimentally acquired chromatograms measured under different
chromatographic conditions.

The benchmark evaluates whether the automated peak detection algorithm
can correctly identify chromatographic peaks in real-world datasets
containing baseline drift, noise, varying peak widths, and partially
overlapping compounds.

Workflow
--------
For each chromatogram, the following processing pipeline is applied:

1. Import raw diode-array detector (DAD) data.
2. Import the corresponding blank measurement.
3. Perform blank subtraction.
4. Extract the relevant retention-time interval.
5. Convert the two-dimensional DAD signal into a one-dimensional
   chromatogram.
6. Apply baseline correction.
7. Perform noise removal.
8. Detect chromatographic peaks.
9. Compare detected peak maxima against manually annotated
   reference retention times.

Benchmark datasets
------------------
The benchmark consists of five chromatograms measured under different
stationary phase, pH, gradient length, and organic modifier conditions:

- Chromatogram 1:
  ACQUITY BEH Phenyl-Hexyl , pH 8, acetonitrile gradient, 10 min

- Chromatogram 2:
  Hypersil column, pH 2.7, acetonitrile gradient, 7.5 min

- Chromatogram 3:
  Hypersil column, pH 2.7, acetonitrile gradient, 10 min

- Chromatogram 4:
  ACQUITY BEH Phenyl-Hexyl , pH 8, acetonitrile gradient, 15 min
  (UV and MS data available)

- Chromatogram 5:
  ACQUITY BEH Phenyl-Hexyl , pH 8, methanol gradient, 15 min
  (UV and MS data available)

Validation strategy
-------------------
Each chromatogram contains 15 manually verified compounds.
Ground-truth retention times are plotted as red markers,
while automatically detected peak maxima are indicated by stars.

The number of detected peaks is reported to the console and can be
compared against the expected number of compounds to assess:

- Peak detection sensitivity
- Peak detection accuracy
- Detection of closely eluting compounds
- False negatives
- Over-segmentation or under-segmentation

Output
------
For every chromatogram the script:

- Generates a visualization showing detected peaks.
- Marks manually annotated reference positions.
- Prints the total number of detected peak maxima.

The generated figures can be used to visually inspect the agreement
between manual annotations and the automated ChromProcessor results.

Dependencies
------------
- NumPy
- Matplotlib
- rainbow
- ChromProcessor

Notes
-----
Chromatograms 4 and 5 additionally contain mass spectrometry (MS)
data. These datasets can be used for subsequent benchmarking of
deconvolution, spectral extraction, and peak tracking algorithms.
Several examples of these analyses are included as commented code
at the end of the respective sections.
"""

import numpy as np
from pathlib import Path
import rainbow as rb
import matplotlib.pyplot as plt

from chromprocessor.classes import Chromatogram, Chromatograms
from chromprocessor.peak_models import BiGaussianTailing, FraserSuzuki,Bemg

base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor")

###########
# Chrom 1 #
###########

# Load chromatogram

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minBlank.d")
blank = data.datafiles[0]

#Initialize chromatogram from sample and blank DAD measurements
chrom1 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), None, None, dad.xlabels, None)
# Apply standard processing workflow
chrom1.remove_blank()
chrom1.extract_time(0.5,10)
chrom1.from_2D_to_1D()

# Peak detection pipeline
chrom1.correct_baseline()
chrom1.remove_noise()
chrom1.detect_peaks()

# Visual comparison of detected peaks and manually annotated references
plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom1.time,chrom1.chrom_1D,linewidth=2)
# Automatically detected peak maxima
for peak in chrom1.peaks:
    plt.plot(chrom1.time[peak.all_maxima],chrom1.chrom_1D[peak.all_maxima], marker='*', linestyle='None')
# Manually validated retention times (ground truth)
reference_retention_times = [0.866,1.091,1.657,2.657,3.298,4.015,4.298,4.881,4.981,5.223,5.531,5.648,5.937,6.181,6.873]
plt.plot(reference_retention_times,np.zeros(len(reference_retention_times)), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

# Count all detected peak maxima.
# Multi-modal peaks may contribute more than one local maximum.
count = 0
for p in chrom1.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom1.deconvolve_peaks(FraserSuzuki())

###########
# Chrom 2 #
###########

#Load chromatograms
data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\hypersil pH 2.7 ACN 7.5min\Grad7.5minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\hypersil pH 2.7 ACN 7.5min\Grad7.5minBlank.d")
blank = data.datafiles[0]

#Initialize chromatogram
chrom2 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), None, None, dad.xlabels, None)
chrom2.remove_blank()
chrom2.extract_time(0.5,7.5)

chrom2.from_2D_to_1D()

# processing of chromatogram and peak detection
chrom2.correct_baseline()
chrom2.remove_noise()
chrom2.detect_peaks()

plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom2.time,chrom2.chrom_1D,linewidth=2)
for peak in chrom2.peaks:
    plt.plot(chrom2.time[peak.all_maxima],chrom2.chrom_1D[peak.all_maxima], marker='*', linestyle='None')
reference_retention_times = [0.918,1.11,1.278,1.29,1.494,1.895,2.095,2.787,3.937,4.162,4.229,4.279,4.47,4.545,4.654]
plt.plot(reference_retention_times,np.zeros(len(reference_retention_times)), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

count = 0
for p in chrom2.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom.deconvolve_peaks(FraserSuzuki())

###########
# Chrom 3 #
###########

# Load chromatogram

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\hypersil pH 2.7 ACN 10min\Grad10minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\hypersil pH 2.7 ACN 10min\Grad10minBlank.d")
blank = data.datafiles[0]

#Initialize chromatogram
chrom3 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), None, None, dad.xlabels, None)
chrom3.remove_blank()
chrom3.extract_time(0.5,10)

chrom3.from_2D_to_1D()

# processing of chromatogram
chrom3.correct_baseline()
chrom3.remove_noise()
chrom3.detect_peaks()

plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom3.time,chrom3.chrom_1D,linewidth=2)
for peak in chrom3.peaks:
    plt.plot(chrom3.time[peak.all_maxima],chrom3.chrom_1D[peak.all_maxima], marker='*', linestyle='None')
reference_retention_times = [0.925,1.12,1.304,1.304,1.545,1.979,2.237,3.096,4.588,4.888,4.979,5.029,5.363,5.371,5.513]
plt.plot(reference_retention_times,np.zeros(len(reference_retention_times)), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

count = 0
for p in chrom3.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom.deconvolve_peaks(FraserSuzuki())

###########
# Chrom 4 #
###########

#Load chromatograms
data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 15min\Grad15minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 15min\Grad15minBlank.d")
blank = data.datafiles[0]

ms_data = np.load("col1_pH8_ACN_15min_ms.npy")
ms_data_blank = np.load("col1_pH8_ACN_15min_blank_ms.npy")
ms_time = np.load("col1_pH8_ACN_15min_time_ms.npy")

#Initialize chromatogram
chrom4 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), ms_data, ms_data_blank, dad.xlabels, ms_time)
chrom4.shift = 0.235
chrom4.remove_blank()
chrom4.extract_time(0.5,15)
chrom4.from_2D_to_1D()

# processing of chromatogram
chrom4.correct_baseline()
chrom4.remove_noise()
chrom4.detect_peaks()

plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom4.time,chrom4.chrom_1D,linewidth=2)
for peak in chrom4.peaks:
    plt.plot(chrom4.time[peak.all_maxima],chrom4.chrom_1D[peak.all_maxima], marker='*', linestyle='None')
reference_retention_times = [0.853,1.078,1.753,3.153,4.012,5.129,5.479,6.179,6.396,6.754,7.221,7.354,7.78,8.171,9.105]
plt.plot(reference_retention_times,np.zeros(len(reference_retention_times)), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

count = 0
for p in chrom4.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom4.deconvolve_peaks(FraserSuzuki())
#chrom4.getMSspec(FraserSuzuki())

#plt.figure()
#plt.plot(chrom4.peaks[0].spectra_MS)
#plt.show()

###########
# Chrom 5 #
###########

# Load chromatogram

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 MeOH 15min\Grad15minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 MeOH 15min\Grad15minBlank.d")
blank = data.datafiles[0]

ms_data = np.load("col1_pH8_MeOH_15min_ms.npy")
ms_data_blank = np.load("col1_pH8_MeOH_15min_blank_ms.npy")
ms_time = np.load("col1_pH8_MeOH_15min_time_ms.npy")

#Initialize chromatogram
chrom5 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), ms_data, ms_data_blank, dad.xlabels, ms_time)
chrom5.shift = 0.235
chrom5.remove_blank()
chrom5.extract_time(0.5,15)
chrom5.from_2D_to_1D()

# processing of chromatogram
chrom5.correct_baseline()
chrom5.remove_noise()
chrom5.detect_peaks(remove_0_width=True)

plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom5.time,chrom5.chrom_1D,linewidth=2)
for peak in chrom5.peaks:
    plt.plot(chrom5.time[peak.all_maxima],chrom5.chrom_1D[peak.all_maxima], marker='*', linestyle='None')
reference_retention_times = [1.178,2.029,3.021,5.641,7.138,8.611,9.372,9.58,9.789,10.414,10.547,11.231,11.572,11.872,12.006]
plt.plot(reference_retention_times,np.zeros(len(reference_retention_times)), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

count = 0
for p in chrom5.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom5.deconvolve_peaks(FraserSuzuki())

#chrom5.getMSspec(FraserSuzuki())

#plt.figure()
#plt.plot(chrom5.peaks[0].spectra_MS)
#plt.show()





