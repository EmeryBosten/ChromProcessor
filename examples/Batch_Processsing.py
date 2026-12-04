"""
This example demonstrates how to:

1. Load UV and MS chromatographic data from multiple experiments.
2. Restrict the analysis to a selected retention-time window.
3. Create Chromatogram objects from the raw data.
4. Perform automatic peak tracking across chromatograms.
5. Deconvolute missing peaks.
6. Visualize extracted mass spectra and chromatographic signals.

The example uses three chromatograms originating from a batch
processing experiment and illustrates the complete workflow
for compound tracking based on MS information.
"""

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
from chromprocessor.classes import Chromatogram
from chromprocessor.classes import Chromatograms
from chromprocessor.peak_models import BiGaussianTailing

# Path containing UV and MS data files
path = "C:/Users/emery/OneDrive - KU Leuven/Chromatograms/Agilent JnJ/Batch Processing"

def partitioning(chromatogram,start,end):
    """
        Extract a fraction of a chromatographic signal.

        This helper function selects a subsection of either a
        one-dimensional chromatogram or a two-dimensional MS dataset.
        The selected region is defined as a fraction of the total
        chromatogram length.

        Parameters
        ----------
        chromatogram : numpy.ndarray
            Chromatographic data array.

            - 1D array: chromatographic signal.
            - 2D array: mass spectral data
              (m/z × retention time).

        start : float
            Start position expressed as a fraction of the total
            chromatogram length (0-1).

        end : float
            End position expressed as a fraction of the total
            chromatogram length (0-1).

        Returns
        -------
        numpy.ndarray
            Cropped chromatographic region.
        """
    if chromatogram.ndim == 1:
        chromatogram = chromatogram[int(start*len(chromatogram)): int(end*len(chromatogram))]
    else :
        chromatogram = chromatogram[:, int(start*np.shape(chromatogram)[1]): int(end*np.shape(chromatogram)[1])]
    return chromatogram


# ------------------------------------------------------------------
# Chromatogram 1
# ------------------------------------------------------------------

# Load UV chromatogram
data = pd.read_csv(path +  "/UV/UV3.csv")

# Restrict analysis to a selected retention-time window
timeUV = partitioning(data["time"].to_numpy(),1/10,1/2)
chromUV = partitioning(data["ordinate_values"].to_numpy(),1/10,1/2)
# Load corresponding MS data
chromMS = partitioning(np.load(path + "/MS/MS3.npy"),1/10,1/2)
timeMS = partitioning(np.load(path + "/MS/time_MS3.npy"),1/10,1/2)
# Resample UV chromatogram onto a uniform time grid
timeUVnew = np.linspace(timeUV[0],timeUV[-1], 2000)
chromUV = np.interp(timeUVnew, timeUV, chromUV)

# Initialize chromatogram
chrom1 = Chromatogram(chromUV,None,chromMS,None,timeUVnew,timeMS)
# Remove blank contribution and collapse
# into a one-dimensional chromatogram
chrom1.remove_blank()
chrom1.from_2D_to_1D()

# ------------------------------------------------------------------
# Chromatogram 2
# ------------------------------------------------------------------
data = pd.read_csv(path +  "/UV/UV8.csv")

timeUV = partitioning(data["time"].to_numpy(),1/10,1/2)
chromUV = partitioning(data["ordinate_values"].to_numpy(),1/10,1/2)
chromMS = partitioning(np.load(path + "/MS/MS8.npy"),1/10,1/2)
timeMS = partitioning(np.load(path + "/MS/time_MS8.npy"),1/10,1/2)

# Initialize chromatogram
chrom3 = Chromatogram(chromUV,None,chromMS,None,timeUV,timeMS)
chrom3.remove_blank()
chrom3.from_2D_to_1D()


# ------------------------------------------------------------------
# Chromatogram 3
# ------------------------------------------------------------------
data = pd.read_csv(path +  "/UV/UV11.csv")

timeUV = partitioning(data["time"].to_numpy(),1/10,1/2)
chromUV = partitioning(data["ordinate_values"].to_numpy(),1/10,1/2)
chromMS = partitioning(np.load(path + "/MS/MS11.npy"),1/10,1/2)
timeMS = partitioning(np.load(path + "/MS/time_MS11.npy"),1/10,1/2)

# Initialize chromatogram
chrom5 = Chromatogram(chromUV,None,chromMS,None,timeUV,timeMS)
chrom5.remove_blank()
chrom5.from_2D_to_1D()

# ------------------------------------------------------------------
# Peak tracking
# ------------------------------------------------------------------

# Combine chromatograms into a batch object.

chroms = [chrom1, chrom3, chrom5]
chroms = Chromatograms(chroms,True, UV=False)
# Track compounds between chromatograms.
# The resulting retention time table contains the matched
# compound locations across all chromatograms.
[retentionTimeTable, multi_peaks] = chroms.track_peaks(preprocessing=True, height_ratio=10, width=0, distance_ratio=400, remove_0_width = True)

print(retentionTimeTable)
print(chroms.compounds[1].retention_times)


# ------------------------------------------------------------------
# Missing peak recovery
# ------------------------------------------------------------------

# Attempt to recover compounds that were not initially detected
# in one or more chromatograms.

chroms.deconvolute_missing_peaks(reference_chrom=2)

print(chroms.compounds[1].retention_times)


# ------------------------------------------------------------------
# Visualisation
# ------------------------------------------------------------------

# MS spectrum of compound 1 in chromatogram 3
plt.figure()
plt.plot(chroms.compounds[0].spectra_MS[2])
plt.show()

# MS spectrum of compound 2 in chromatogram 1
plt.figure()
plt.plot(chroms.compounds[1].spectra_MS[0])
plt.show()

# MS spectrum of compound 2 in chromatogram 3
plt.figure()
plt.plot(chroms.compounds[1].spectra_MS[2])
plt.show()

# Summed ion chromatogram of chromatogram 2
plt.figure()
plt.plot(np.sum(chrom3.chrom_2D_MS, axis=0))
plt.show()

# Compare:
#   - compound 2 spectrum
#   - compound 1 spectrum
#   - experimental spectrum near the dominant peakplt.figure()
plt.plot(chroms.compounds[1].spectra_MS[2]/np.max(chroms.compounds[1].spectra_MS[2]))
plt.plot(chroms.compounds[0].spectra_MS[2]/np.max(chroms.compounds[0].spectra_MS[2]))
plt.plot(chrom3.chrom_2D_MS[:,np.argmax(np.sum(chrom3.chrom_2D_MS, axis=0))-16]/np.max(chrom3.chrom_2D_MS[:,np.argmax(np.sum(chrom3.chrom_2D_MS, axis=0))-16]))
plt.show()

