import numpy as np
import matplotlib.pyplot as plt

#------------------
# Data extraction
#------------------
R_source_raw, pyro_source = np.loadtxt("Source.txt", skiprows=7, usecols=(1,2), unpack=True)
R_Ge_raw, pyro_Ge, V_Ge = np.loadtxt("Germanium.txt", skiprows=7, usecols=(1,2,3), unpack=True)
R_Si_raw, pyro_Si, V_Si = np.loadtxt("Silicon.txt", skiprows=7, usecols=(1,2,3), unpack=True)

#------------------
# R0
#------------------
# Zero-order peaks
peak_source = R_source_raw[pyro_source == np.max(pyro_source)]
peak_Ge = R_Ge_raw[pyro_Ge == np.max(pyro_Ge)]
peak_Si = R_Si_raw[pyro_Si == np.max(pyro_Si)]

# Angular offsets
R0_source = (np.max(peak_source) + np.min(peak_source)) / 2
R0_Ge = (np.max(peak_Ge) + np.min(peak_Ge)) / 2
R0_Si = (np.max(peak_Si) + np.min(peak_Si)) / 2

# Results
print(f"Source: R0 = {R0_source:.3f} deg")
print(f"Ge:     R0 = {R0_Ge:.3f} deg")
print(f"Si:     R0 = {R0_Si:.3f} deg")



#------------------
# Angular correction
#------------------
R_source = R_source_raw - R0_source
R_Ge = R_Ge_raw - R0_Ge
R_Si = R_Si_raw - R0_Si

print(np.all(np.diff(R_source) >= 0))

#------------------
# Interpolization and normalization
#------------------
# Interpolation of the source spectrum
source_Ge = np.interp(R_Ge, R_source, pyro_source)
source_Si = np.interp(R_Si, R_source, pyro_source)
# Normalization
# Normalization with gain correction
T_Ge = (pyro_Ge / 100) / (source_Ge / 30)
PC_Ge = V_Ge / source_Ge

T_Si = pyro_Si / source_Si
PC_Si = V_Si / source_Si

#------------------
# Energy
#------------------
a = 1.667  # micrometers
hc = 1.23984  # eV * micrometers
psi = 8.09 #angle

# Germanium energies
l_Ge_pos = np.array([])
l_Ge_neg = np.array([])
for i in R_Ge:
    if 20 < i < 50:
        l_Ge_pos = np.append(l_Ge_pos, 2 * a * np.cos(np.deg2rad(psi)) * np.sin(np.deg2rad(i))) 
    elif -50 < i < -20:
        l_Ge_neg = np.append(l_Ge_neg, 2 * a * np.cos(np.deg2rad(psi)) * np.sin(-np.deg2rad(i))) 
E_Ge_pos = hc / l_Ge_pos
E_Ge_neg = hc / l_Ge_neg

# Silicon energies
l_Si_pos = np.array([])
l_Si_neg = np.array([])
for i in R_Si:
    if 10 < i < 30 :
        l_Si_pos = np.append(l_Si_pos, 2 * a * np.cos(np.deg2rad(psi)) * np.sin(np.deg2rad(i)))
    elif -30 < i < -10:
        l_Si_neg = np.append(l_Si_neg, 2 * a * np.cos(np.deg2rad(psi)) * np.sin(-np.deg2rad(i)))
E_Si_pos = hc / l_Si_pos
E_Si_neg = hc / l_Si_neg

"""
#------------------
# Raw spectrum, but with angular correction
#------------------
fig, ax = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
# Source
ax[0].plot(R_source, pyro_source, marker="s", markersize=3, label="Pyro")
ax[0].set_title("Light source")
# Germanium
ax[1].plot(R_Ge, pyro_Ge, marker="s", markersize=3, label="Pyro")
ax[1].plot(R_Ge, V_Ge, marker="s", markersize=3, label="Sample")
ax[1].set_title("Germanium")
# Silicon
ax[2].plot(R_Si, pyro_Si, marker="s", markersize=3, label="Pyro")
ax[2].plot(R_Si, V_Si, marker="s", markersize=3, label="Sample")
ax[2].set_title("Silicon")
for a in ax:
    a.set_ylabel("Voltage (V)")
    a.legend()
    a.grid(alpha=0.3)
ax[2].set_xlabel("Rotation angle (degrees)")
plt.tight_layout()
plt.show()
"""

#------------------
# Angular masks
#------------------
mask_Ge_pos = (R_Ge > 20) & (R_Ge < 50)
mask_Ge_neg = (R_Ge > -50) & (R_Ge < -20)

mask_Si_pos = (R_Si > 10) & (R_Si < 30)
mask_Si_neg = (R_Si > -30) & (R_Si < -10)

#------------------
# Germanium spectra
#------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ax[0].plot(E_Ge_pos, T_Ge[mask_Ge_pos], marker="s", markersize=3, label="Transmission")
ax[0].plot(E_Ge_pos, PC_Ge[mask_Ge_pos], marker="s", markersize=3, label="Photoconductivity")
ax[0].set_title("Germanium (R > 0)")

ax[1].plot(E_Ge_neg, T_Ge[mask_Ge_neg], marker="s", markersize=3, label="Transmission")
ax[1].plot(E_Ge_neg, PC_Ge[mask_Ge_neg], marker="s", markersize=3, label="Photoconductivity")
ax[1].set_title("Germanium (R < 0)")

for axis in ax:
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized signal")
    axis.legend()
    axis.grid(alpha=0.3)

plt.tight_layout()
plt.show()

#------------------
# Silicon spectra
#------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ax[0].plot(E_Si_pos, T_Si[mask_Si_pos], marker="s", markersize=3, label="Transmission")
ax[0].plot(E_Si_pos, PC_Si[mask_Si_pos], marker="s", markersize=3, label="Photoconductivity")
ax[0].set_title("Silicon (R > 0)")

ax[1].plot(E_Si_neg, T_Si[mask_Si_neg], marker="s", markersize=3, label="Transmission")
ax[1].plot(E_Si_neg, PC_Si[mask_Si_neg], marker="s", markersize=3, label="Photoconductivity")
ax[1].set_title("Silicon (R < 0)")

for axis in ax:
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized signal")
    axis.legend()
    axis.grid(alpha=0.3)

plt.tight_layout()
plt.show()
