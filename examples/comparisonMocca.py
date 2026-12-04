"""
Benchmark and Validation of MOCCA2 Peak Detection
================================================

This script evaluates the peak detection capabilities of MOCCA2 on a
collection of experimental chromatograms originating from different
sources, chromatographic conditions, and benchmark datasets.

The primary objective is to assess the robustness of MOCCA2 peak
detection across:

- Isocratic separations
- Gradient separations
- Different compound mixtures
- Real-world benchmark chromatograms
- Published chromatographic datasets

For each dataset, the following workflow is applied:

1. Import chromatographic data.
2. Construct a MOCCA2 Data2D object.
3. Initialize a Chromatogram object.
4. Visualize the raw chromatogram.
5. Apply baseline correction.
6. Detect chromatographic peaks.
7. Report detected retention times.
8. Compare the number and position of detected peaks across datasets.

Datasets
--------
Chromatogram 1: ISO F10
    Isocratic chromatogram acquired from the Autoencoder benchmark
    dataset.

Chromatogram 2: ISO40
    Isocratic chromatogram containing a more complex compound mixture.

Chromatogram 3: Gradient Separation (GRA)
    Gradient chromatogram with manual baseline subtraction using an
    experimentally measured blank chromatogram.

Chromatogram 4: ISO30B
    Isocratic chromatogram acquired at 210 nm for evaluation of MOCCA2
    performance on an alternative UV wavelength.

Chromatogram 5: ACN 10 min Benchmark
    Experimental HPLC benchmark chromatogram from the ChromProcessor
    validation study. The dataset consists of a diode-array detector
    (DAD) measurement acquired under acetonitrile gradient conditions.

Replication Dataset
-------------------
The final section reproduces peak detection results using chromatographic
data extracted from the publication:

    Wahab et al. (2024)

This example demonstrates MOCCA2 performance on a published dataset and
enables direct comparison with previously reported chromatographic
analysis results.

Visualization
-------------
For each dataset, the script displays:

- Raw chromatogram
- Baseline-corrected chromatogram
- Detected peak positions

Detected peak maxima are printed to the console as retention times.

Peak Detection Parameters
-------------------------
Different minimum peak-height thresholds are used for each dataset to
account for differences in signal intensity and noise level.

Examples:

- min_height=0.2 for ISO F10
- min_height=3.0 for ISO40
- min_height=1.0 for gradient datasets
- min_height=0.1 for benchmark DAD data

These values were empirically selected for the respective datasets and
should not be interpreted as universally applicable settings.

Optional Deconvolution
----------------------
Several sections contain commented examples of chromatographic
deconvolution using the Fraser-Suzuki peak model:

    chrom.deconvolve_peaks(
        model="FraserSuzuki",
        min_r2=0.999,
        relaxe_concs=False,
        max_comps=3
    )

These examples can be activated to evaluate MOCCA2's peak
deconvolution capabilities in addition to peak detection.

Dependencies
------------
- NumPy
- Pandas
- Matplotlib
- pathlib
- rainbow
- MOCCA2

Outputs
-------
The script produces:

- Interactive chromatogram visualizations
- Baseline-corrected chromatograms
- Peak detection results
- Retention times of detected peaks

Applications
------------
This script can be used to:

- Benchmark MOCCA2 peak detection accuracy.
- Compare MOCCA2 against alternative chromatographic toolboxes.
- Validate peak detection on experimental chromatograms.
- Reproduce literature chromatographic analyses.
- Evaluate deconvolution workflows on real chromatographic data.
"""

import numpy as np
from mocca2.classes import chromatogram
from mocca2.classes import Data2D
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import rainbow as rb

##########################
# Chromatogram 1 IS0 F10 #
##########################

# Load chromatogram
base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Autoencoder - raw data\ISO")

chrom = pd.read_csv(base_path / "MIX_F10.CSV", sep="\t", encoding="utf-16").to_numpy()

#time
x = chrom[:,0]
#signal
y = np.asarray([chrom[:,1],chrom[:,1]])

chroma = Data2D(x,[254,254],y)

#Initialize chromatogram
chrom = chromatogram.Chromatogram(chroma)
chrom.plot()
plt.show()
# baseline correction
chrom.correct_baseline()
chrom.plot()
plt.show()

#peak detection
chrom.find_peaks(min_height=0.2)
print(len(chrom.peaks))
chrom.plot()
plt.show()
for p in range(len(chrom.peaks)):
  print(chrom.time[chrom.peaks[p].all_maxima])


#chromatogram.deconvolve_peaks(
#  model="FraserSuzuki", min_r2=0.999, relaxe_concs=False, max_comps=3
#)
#
#print("Deconvolved!")
#
# Plot the chromatogram
#chromatogram.plot()
#plt.show()

##########################
# Chromatogram 2 IS040   #
##########################


base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\CNN\ISO40")

chrom = pd.read_csv(base_path / "MIX_F10.CSV", sep="\t", encoding="utf-16").to_numpy()

#time
x = chrom[:,0]
#signal
y = np.asarray([chrom[:,1],chrom[:,1]])

chroma = Data2D(x,[254,254],y)

#Initialize chromatogram
chrom = chromatogram.Chromatogram(chroma)
chrom.plot()
plt.show()
# baseline correction
chrom.correct_baseline()
chrom.plot()
plt.show()

#peak detection
chrom.find_peaks(min_height=3)
print(len(chrom.peaks))
chrom.plot()
plt.show()
for p in range(len(chrom.peaks)):
  print(chrom.time[chrom.peaks[p].all_maxima])

##########################
# Chromatogram 3 GRAD   #
##########################

base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\CNN\GRA")

chrom = pd.read_csv(base_path / "MIX_F10.CSV", sep="\t", encoding="utf-16").to_numpy()
baseline = pd.read_csv(base_path / "BASELINE.CSV", sep="\t", encoding="utf-16").to_numpy()

base = baseline[:, 1]

# time
x = chrom[:, 0]
# signal
y = np.asarray([chrom[:, 1]-base, chrom[:, 1]-base])

chroma = Data2D(x, [254, 254], y)

# Initialize chromatogram
chrom = chromatogram.Chromatogram(chroma)
chrom.plot()
plt.show()
# baseline correction
chrom.correct_baseline()
chrom.plot()
plt.show()

# peak detection
chrom.find_peaks(min_height=1)
print(len(chrom.peaks))
chrom.plot()
plt.show()
for p in range(len(chrom.peaks)):
  print(chrom.time[chrom.peaks[p].all_maxima])

  ##########################
  # Chromatogram 4 ISO30B   #
  ##########################

  base_path = Path(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\CNN\ISO30B 210nm")

  chrom = pd.read_csv(base_path / "MIX.CSV", sep="\t", encoding="utf-16").to_numpy()

  # time
  x = chrom[:, 0]
  # signal
  y = np.asarray([chrom[:, 1], chrom[:, 1]])

  chroma = Data2D(x, [254, 254], y)

  # Initialize chromatogram
  chrom = chromatogram.Chromatogram(chroma)
  chrom.plot()
  plt.show()
  # baseline correction
  chrom.correct_baseline()
  chrom.plot()
  plt.show()

  # peak detection
  chrom.find_peaks(min_height=1)
  print(len(chrom.peaks))
  chrom.plot()
  plt.show()
  for p in range(len(chrom.peaks)):
      print(chrom.time[chrom.peaks[p].all_maxima])

#########################################
# Chromatogram 3 Benchmark ACN10minpH8 #
########################################


data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minSample1.1.d")

dad = data.datafiles[0]

data = rb.read(r"C:\Users\emery\OneDrive - KU Leuven\Chromatograms\Benchmark\ChromProcessor\d files\col1 pH8 ACN 10min\Grad10minBlank.d")
blank = data.datafiles[0]

chroma = Data2D(dad.xlabels,dad.ylabels,np.transpose(dad.data)).extract_time(0.1,10,inplace=True)
blank_chroma = Data2D(blank.xlabels,blank.ylabels,np.transpose(blank.data)).extract_time(0.1,10,inplace=True)

#Initialize chromatogram
chrom = chromatogram.Chromatogram(sample=chroma)
chrom.plot()
plt.show()
# baseline correction
chrom.correct_baseline()
chrom.plot()
plt.show()

#peak detection
chrom.find_peaks(min_height=0.1)
print(len(chrom.peaks))
chrom.plot()
plt.show()
for p in range(len(chrom.peaks)):
  print(chrom.time[chrom.peaks[p].all_maxima])

#chrom.deconvolve_peaks(model="FraserSuzuki", min_r2=0.999, relaxe_concs=False, max_comps=3)
#chrom.plot()
#plt.show()

## Replication Wahab ##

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

y = np.asarray([y,y])

chroma = Data2D(x,[254,254],y).extract_time(5,10,inplace=True)

#Initialize chromatogram
chrom = chromatogram.Chromatogram(chroma)
chrom.plot()
plt.show()
# baseline correction
chrom.correct_baseline()
chrom.plot()
plt.show()

#peak detection
chrom.find_peaks(min_height=1)
print(len(chrom.peaks))
chrom.plot()
plt.show()
for p in range(len(chrom.peaks)):
  print(chrom.time[chrom.peaks[p].all_maxima])

