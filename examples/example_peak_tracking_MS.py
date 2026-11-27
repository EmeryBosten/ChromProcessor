import numpy as np
from pathlib import Path
import rainbow as rb
import matplotlib.pyplot as plt

from chromprocessor.classes import Chromatogram, Chromatograms
from chromprocessor.peak_models import BiGaussianTailing, FraserSuzuki,Bemg

base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor")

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

chrom4.deconvolve_peaks(FraserSuzuki())
plt.figure()
plt.plot(chrom4.peaks[9].spectra[0])
plt.show()

chrom4.getMSspec(FraserSuzuki())
plt.figure()
plt.plot(chrom4.peaks[0].spectra_MS[1])
plt.show()

###########
# Chrom 5 #
###########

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

chroms = Chromatograms([chrom4, chrom5],True, UV = False)
[retentionTimeTable, multi_peaks] = chroms.track_peaks(preprocessing=False, height_ratio=100, width = 0, remove_0_width=True, already_detected=True)
print(retentionTimeTable)
#np.savetxt("retention_time_table_MS.csv", retentionTimeTable, delimiter = ",")
chroms.deconvolute_missing_peaks()


