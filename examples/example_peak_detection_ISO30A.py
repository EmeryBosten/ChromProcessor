import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from chromprocessor.classes import Chromatogram

base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\CNN\ISO30B 210nm")

chrom = pd.read_csv(base_path / "MIX.CSV", sep="\t", encoding="utf-16").to_numpy()

x = chrom[:,0]
y = chrom[:,1]

noise = 0.00 * (np.random.rand(len(y)) - 0.5)
y = y + noise

#Initialize chromatogram
chrom = Chromatogram(y, None, None, None, x, None)
chrom.remove_blank()
chrom.from_2D_to_1D()

# processing of chromatogram
chrom.correct_baseline()
chrom.remove_noise()
chrom.detect_peaks()

plt.rcParams.update({'font.size': 11.5})
fig, axs = plt.subplots(3,1)
axs[0].plot(chrom.time,chrom.chrom_1D,linewidth=2)
#plt.xlabel("Time", fontsize=12.5)
#plt.ylabel("Absorbance", fontsize=12.5)
for peak in chrom.peaks:
    axs[0].plot(chrom.time[peak.all_maxima],chrom.chrom_1D[peak.all_maxima], marker='*', linestyle='None')

filenames = [
"04.CSV","05.CSV","12.CSV","17.CSV","30.CSV","38.CSV","39.CSV","55.CSV","66.CSV","67.CSV","68.CSV","73.CSV","74.CSV","76.CSV","78.CSV","81.CSV","LII.CSV","LIV.CSV","LV.CSV","LVI.CSV","LXI.CSV","X.CSV","XI.CSV","XII.CSV","XL.CSV","XLIII.CSV","XLV.CSV","XLVI.CSV","XLVIII.CSV","XVI.CSV","XXIII.CSV","XXIX.CSV","XXVII.CSV","XXXV.CSV","XXXVIII.CSV"
]
cmps = [pd.read_csv(base_path / f, sep="\t", encoding="utf-16").to_numpy() for f in filenames]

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