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
