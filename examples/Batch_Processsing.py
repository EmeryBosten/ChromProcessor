#Example 2
# Peak Tracking on Batch Processing data
import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
from chromprocessor.classes import Chromatogram
from chromprocessor.classes import Chromatograms
from chromprocessor.peak_models import BiGaussianTailing
path = "C:/Users/emery/OneDrive - KU Leuven/Chromatograms/Agilent JnJ/Batch Processing"

def partitioning(chromatogram,start,end):
    if chromatogram.ndim == 1:
        chromatogram = chromatogram[int(start*len(chromatogram)): int(end*len(chromatogram))]
    else :
        chromatogram = chromatogram[:, int(start*np.shape(chromatogram)[1]): int(end*np.shape(chromatogram)[1])]
    return chromatogram


#Chromatogram 1

data = pd.read_csv(path +  "/UV/UV3.csv")

timeUV = partitioning(data["time"].to_numpy(),1/10,1/2)
chromUV = partitioning(data["ordinate_values"].to_numpy(),1/10,1/2)
chromMS = partitioning(np.load(path + "/MS/MS3.npy"),1/10,1/2)
timeMS = partitioning(np.load(path + "/MS/time_MS3.npy"),1/10,1/2)
timeUVnew = np.linspace(timeUV[0],timeUV[-1], 2000)
chromUV = np.interp(timeUVnew, timeUV, chromUV)

# Initialize chromatogram
chrom1 = Chromatogram(chromUV,None,chromMS,None,timeUVnew,timeMS)
chrom1.remove_blank()
chrom1.from_2D_to_1D()

#Chromatogram 2
data = pd.read_csv(path +  "/UV/UV8.csv")

timeUV = partitioning(data["time"].to_numpy(),1/10,1/2)
chromUV = partitioning(data["ordinate_values"].to_numpy(),1/10,1/2)
chromMS = partitioning(np.load(path + "/MS/MS8.npy"),1/10,1/2)
timeMS = partitioning(np.load(path + "/MS/time_MS8.npy"),1/10,1/2)

# Initialize chromatogram
chrom3 = Chromatogram(chromUV,None,chromMS,None,timeUV,timeMS)
chrom3.remove_blank()
chrom3.from_2D_to_1D()


#Chromatogram 3
data = pd.read_csv(path +  "/UV/UV11.csv")

timeUV = partitioning(data["time"].to_numpy(),1/10,1/2)
chromUV = partitioning(data["ordinate_values"].to_numpy(),1/10,1/2)
chromMS = partitioning(np.load(path + "/MS/MS11.npy"),1/10,1/2)
timeMS = partitioning(np.load(path + "/MS/time_MS11.npy"),1/10,1/2)

# Initialize chromatogram
chrom5 = Chromatogram(chromUV,None,chromMS,None,timeUV,timeMS)
chrom5.remove_blank()
chrom5.from_2D_to_1D()

chroms = [chrom1, chrom3, chrom5]
chroms = Chromatograms(chroms,True, UV=False)
[retentionTimeTable, multi_peaks] = chroms.track_peaks(preprocessing=True, height_ratio=10, width=0, distance_ratio=400, remove_0_width = True)

print(retentionTimeTable)


print(chroms.compounds[1].retention_times)

chroms.deconvolute_missing_peaks()

print(chroms.compounds[1].retention_times)

plt.figure()
plt.plot(chroms.compounds[0].spectra_MS[2])
plt.show()

plt.figure()
plt.plot(chroms.compounds[1].spectra_MS[0])
plt.show()

plt.figure()
plt.plot(chroms.compounds[1].spectra_MS[2])
plt.show()

plt.figure()
plt.plot(np.sum(chrom3.chrom_2D_MS, axis=0))
plt.show()

plt.figure()
plt.plot(chroms.compounds[1].spectra_MS[2]/np.max(chroms.compounds[1].spectra_MS[2]))
plt.plot(chroms.compounds[0].spectra_MS[2]/np.max(chroms.compounds[0].spectra_MS[2]))
plt.plot(chrom3.chrom_2D_MS[:,np.argmax(np.sum(chrom3.chrom_2D_MS, axis=0))-16]/np.max(chrom3.chrom_2D_MS[:,np.argmax(np.sum(chrom3.chrom_2D_MS, axis=0))-16]))
plt.show()

