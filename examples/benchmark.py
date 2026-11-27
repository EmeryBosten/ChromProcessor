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

#Initialize chromatogram
chrom1 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), None, None, dad.xlabels, None)
chrom1.remove_blank()
chrom1.extract_time(0.5,10)
chrom1.from_2D_to_1D()

# processing of chromatogram
chrom1.correct_baseline()
chrom1.remove_noise()
chrom1.detect_peaks()

plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom1.time,chrom1.chrom_1D,linewidth=2)
for peak in chrom1.peaks:
    plt.plot(chrom1.time[peak.all_maxima],chrom1.chrom_1D[peak.all_maxima], marker='*', linestyle='None')

plt.plot([0.866,1.091,1.657,2.657,3.298,4.015,4.298,4.881,4.981,5.223,5.531,5.648,5.937,6.181,6.873],np.zeros(15), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

count = 0
for p in chrom1.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom1.deconvolve_peaks(FraserSuzuki())

###########
# Chrom 2 #
###########

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\hypersil pH 2.7 ACN 7.5min\Grad7.5minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\hypersil pH 2.7 ACN 7.5min\Grad7.5minBlank.d")
blank = data.datafiles[0]

#Initialize chromatogram
chrom2 = Chromatogram(np.transpose(dad.data), np.transpose(blank.data), None, None, dad.xlabels, None)
chrom2.remove_blank()
chrom2.extract_time(0.5,7.5)

chrom2.from_2D_to_1D()

# processing of chromatogram
chrom2.correct_baseline()
chrom2.remove_noise()
chrom2.detect_peaks()

plt.rcParams.update({'font.size': 11.5})
plt.figure()
plt.plot(chrom2.time,chrom2.chrom_1D,linewidth=2)
for peak in chrom2.peaks:
    plt.plot(chrom2.time[peak.all_maxima],chrom2.chrom_1D[peak.all_maxima], marker='*', linestyle='None')
plt.plot([0.918,1.11,1.278,1.29,1.494,1.895,2.095,2.787,3.937,4.162,4.229,4.279,4.47,4.545,4.654],np.zeros(15), marker='|', linestyle='None', color = "red", linewidth=2)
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
plt.plot([0.925,1.12,1.304,1.304,1.545,1.979,2.237,3.096,4.588,4.888,4.979,5.029,5.363,5.371,5.513],np.zeros(15), marker='|', linestyle='None', color = "red", linewidth=2)
plt.show()

count = 0
for p in chrom3.peaks:
    count = count + len(p.all_maxima)
print(count)

#chrom.deconvolve_peaks(FraserSuzuki())

###########
# Chrom 4 #
###########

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
plt.plot([0.853,1.078,1.753,3.153,4.012,5.129,5.479,6.179,6.396,6.754,7.221,7.354,7.78,8.171,9.105],np.zeros(15), marker='|', linestyle='None', color = "red", linewidth=2)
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
plt.plot([1.178,2.029,3.021,5.641,7.138,8.611,9.372,9.58,9.789,10.414,10.547,11.231,11.572,11.872,12.006],np.zeros(15), marker='|', linestyle='None', color = "red", linewidth=2)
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





