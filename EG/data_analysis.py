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
# Source: two highest points
mask_source = np.abs(R_source_raw - R_source_raw[np.argmax(pyro_source)]) < 3
idx_source = np.argsort(pyro_source[mask_source])[-2:]
peak_source = R_source_raw[mask_source][idx_source]

# Ge: two highest points
mask_Ge = np.abs(R_Ge_raw - R_Ge_raw[np.argmax(pyro_Ge)]) < 3
idx_Ge = np.argsort(pyro_Ge[mask_Ge])[-2:]
peak_Ge = R_Ge_raw[mask_Ge][idx_Ge]

# Si: absolute maximum
peak_Si = R_Si_raw[pyro_Si == np.max(pyro_Si)]

# Angular offsets
R0_source = (np.max(peak_source) + np.min(peak_source)) / 2
R0_Ge = (np.max(peak_Ge) + np.min(peak_Ge)) / 2
R0_Si = (np.max(peak_Si) + np.min(peak_Si)) / 2

# Angular offset uncertainties
sigma_R0_source = (np.max(peak_source) - np.min(peak_source)) / 2
sigma_R0_Ge = (np.max(peak_Ge) - np.min(peak_Ge)) / 2
sigma_R0_Si = (np.max(peak_Si) - np.min(peak_Si)) / 2

# Results
print(f"Source: R0 = {R0_source:.3f} ± {sigma_R0_source:.3f} deg")
print(f"Ge:     R0 = {R0_Ge:.3f} ± {sigma_R0_Ge:.3f} deg")
print(f"Si:     R0 = {R0_Si:.3f} ± {sigma_R0_Si:.3f} deg")
#------------------
# Angular correction
#------------------
R_source = R_source_raw - R0_source
R_Ge = R_Ge_raw - R0_Ge
R_Si = R_Si_raw - R0_Si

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

#------------------
# Sorting and duplicate removal
#------------------
def prepare_data(R, V):
    R_unique, idx = np.unique(R, return_inverse=True)
    V_mean = np.bincount(idx, weights=V) / np.bincount(idx)
    return R_unique, V_mean

R_source, pyro_source = prepare_data(R_source, pyro_source)

_, V_Ge = prepare_data(R_Ge, V_Ge)
R_Ge, pyro_Ge = prepare_data(R_Ge, pyro_Ge)

_, V_Si = prepare_data(R_Si, V_Si)
R_Si, pyro_Si = prepare_data(R_Si, pyro_Si)

#------------------
# Interpolation
#------------------
R_grid = np.arange(-55, 55.25, 0.25)

pyro_source_interp = np.interp(R_grid, R_source, pyro_source)

pyro_Ge_interp = np.interp(R_grid, R_Ge, pyro_Ge)
V_Ge_interp = np.interp(R_grid, R_Ge, V_Ge)

pyro_Si_interp = np.interp(R_grid, R_Si, pyro_Si)
V_Si_interp = np.interp(R_grid, R_Si, V_Si)

#------------------
# Normalization
#------------------

# Germanium
T_Ge = pyro_Ge_interp / pyro_source_interp
PC_Ge = V_Ge_interp / pyro_source_interp

# Silicon
T_Si = pyro_Si_interp / pyro_source_interp
PC_Si = V_Si_interp / pyro_source_interp

#------------------
# Energy
#------------------
a = 1.667    # micrometers
hc = 1.23984 # eV * micrometers
psi = 8.09   # degrees

# Angular intervals
Ge_pos = (R_grid > 20) & (R_grid < 50)
Ge_neg = (R_grid > -50) & (R_grid < -20)

Si_pos = (R_grid > 10) & (R_grid < 30)
Si_neg = (R_grid > -30) & (R_grid < -10)

# Wavelength conversion
def wavelength(R):
    return 2 * a * np.cos(np.deg2rad(psi)) * np.abs(np.sin(np.deg2rad(R)))

# Germanium energies
E_Ge_pos = hc / wavelength(R_grid[Ge_pos])
E_Ge_neg = hc / wavelength(R_grid[Ge_neg])

# Silicon energies
E_Si_pos = hc / wavelength(R_grid[Si_pos])
E_Si_neg = hc / wavelength(R_grid[Si_neg])

#------------------
# Germanium fit: PC, R > 0
#------------------
E = E_Ge_pos
y = PC_Ge[Ge_pos]

baseline = (E > 0.55) & (E < 0.60)
edge = (E > 0.62) & (E < 0.70)

b_PC_pos = np.mean(y[baseline])
m_PC_pos, q_PC_pos = np.polyfit(E[edge], y[edge], 1)

Eg_Ge_PC_pos = (b_PC_pos - q_PC_pos) / m_PC_pos
E_fit_PC_pos = np.linspace(Eg_Ge_PC_pos - 0.03, E[edge].max() + 0.03, 100)


#------------------
# Germanium fit: PC, R < 0
#------------------
E = E_Ge_neg
y = PC_Ge[Ge_neg]

baseline = (E > 0.55) & (E < 0.60)
edge = (E > 0.62) & (E < 0.69)

b_PC_neg = np.mean(y[baseline])
m_PC_neg, q_PC_neg = np.polyfit(E[edge], y[edge], 1)

Eg_Ge_PC_neg = (b_PC_neg - q_PC_neg) / m_PC_neg
E_fit_PC_neg = np.linspace(Eg_Ge_PC_neg - 0.03, E[edge].max() + 0.03, 100)


#------------------
# Germanium fit: T, R > 0
#------------------
E = E_Ge_pos
y = T_Ge[Ge_pos]

baseline = (E > 0.65) & (E < 0.66)
edge = (E > 0.675) & (E < 0.71)

b_T_pos = np.mean(y[baseline])
m_T_pos, q_T_pos = np.polyfit(E[edge], y[edge], 1)

Eg_Ge_T_pos = (b_T_pos - q_T_pos) / m_T_pos
E_fit_T_pos = np.linspace(Eg_Ge_T_pos - 0.03, E[edge].max() + 0.03, 100)


#------------------
# Germanium fit: T, R < 0
#------------------
E = E_Ge_neg
y = T_Ge[Ge_neg]

baseline = (E > 0.63) & (E < 0.64)
edge = (E > 0.665) & (E < 0.705)

b_T_neg = np.mean(y[baseline])
m_T_neg, q_T_neg = np.polyfit(E[edge], y[edge], 1)

Eg_Ge_T_neg = (b_T_neg - q_T_neg) / m_T_neg
E_fit_T_neg = np.linspace(Eg_Ge_T_neg - 0.03, E[edge].max() + 0.03, 100)


#------------------
# Germanium spectrum
#------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# Positive angles: spectra
ax[0].plot(E_Ge_pos, T_Ge[Ge_pos], "s-", markersize=3, label="Transmission")
ax[0].plot(E_Ge_pos, PC_Ge[Ge_pos], "s-", markersize=3, label="Photoconductivity")

# Positive angles: linear fits
ax[0].plot(E_fit_T_pos, m_T_pos * E_fit_T_pos + q_T_pos, "k-", lw=0.8)
ax[0].plot(E_fit_PC_pos, m_PC_pos * E_fit_PC_pos + q_PC_pos, "k-", lw=0.8)

# Positive angles: horizontal lines
ax[0].hlines(b_T_pos, 0.60, Eg_Ge_T_pos + 0.03, colors="k", lw=1.3)
ax[0].hlines(b_PC_pos, 0.53, Eg_Ge_PC_pos + 0.03, colors="k", lw=1.3)

# Positive angles: thresholds
ax[0].axvline(Eg_Ge_T_pos, color="tab:blue", ls="--", lw=1,
              label=f"T: Eg = {Eg_Ge_T_pos:.3f} eV")
ax[0].axvline(Eg_Ge_PC_pos, color="tab:orange", ls="--", lw=1,
              label=f"PC: Eg = {Eg_Ge_PC_pos:.3f} eV")

ax[0].set_title("R > 0")


# Negative angles: spectra
ax[1].plot(E_Ge_neg, T_Ge[Ge_neg], "s-", markersize=3, label="Transmission")
ax[1].plot(E_Ge_neg, PC_Ge[Ge_neg], "s-", markersize=3, label="Photoconductivity")

# Negative angles: linear fits
ax[1].plot(E_fit_T_neg, m_T_neg * E_fit_T_neg + q_T_neg, "k-", lw=0.8)
ax[1].plot(E_fit_PC_neg, m_PC_neg * E_fit_PC_neg + q_PC_neg, "k-", lw=0.8)

# Negative angles: horizontal lines
ax[1].hlines(b_T_neg, 0.58, Eg_Ge_T_neg + 0.03, colors="k", lw=1.3)
ax[1].hlines(b_PC_neg, 0.53, Eg_Ge_PC_neg + 0.03, colors="k", lw=1.3)

# Negative angles: thresholds
ax[1].axvline(Eg_Ge_T_neg, color="tab:blue", ls="--", lw=1,
              label=f"T: Eg = {Eg_Ge_T_neg:.3f} eV")
ax[1].axvline(Eg_Ge_PC_neg, color="tab:orange", ls="--", lw=1,
              label=f"PC: Eg = {Eg_Ge_PC_neg:.3f} eV")

ax[1].set_title("R < 0")


for ax_i in ax:
    ax_i.set_xlabel("Photon energy (eV)")
    ax_i.set_xlim(0.48, 0.90)
    ax_i.grid(alpha=0.3)
    ax_i.legend()

ax[0].set_ylabel("Normalized signal (a.u.)")
fig.suptitle("Germanium")
plt.tight_layout()
plt.show()


#------------------
# Silicon fit: PC, R > 0
#------------------
E = E_Si_pos
y = PC_Si[Si_pos]

baseline = (E > 0.9) & (E < 1.0)
edge = (E > 1.09) & (E < 1.21)

b_PC_pos = np.mean(y[baseline])
m_PC_pos, q_PC_pos = np.polyfit(E[edge], y[edge], 1)

Eg_Si_PC_pos = (b_PC_pos - q_PC_pos) / m_PC_pos
E_fit_PC_pos = np.linspace(Eg_Si_PC_pos - 0.07, E[edge].max() + 0.07, 100)


#------------------
# Silicon fit: PC, R < 0
#------------------
E = E_Si_neg
y = PC_Si[Si_neg]

baseline = (E > 0.965) & (E < 0.99)
edge = (E > 1.06) & (E < 1.18)

b_PC_neg = np.mean(y[baseline])
m_PC_neg, q_PC_neg = np.polyfit(E[edge], y[edge], 1)

Eg_Si_PC_neg = (b_PC_neg - q_PC_neg) / m_PC_neg
E_fit_PC_neg = np.linspace(Eg_Si_PC_neg - 0.07, E[edge].max() + 0.07, 100)


#------------------
# Silicon fit: T, R > 0
#------------------
E = E_Si_pos
y = T_Si[Si_pos]

baseline = (E > 1.04) & (E < 1.09)
edge = (E > 1.12) & (E < 1.215)

b_T_pos = np.mean(y[baseline])
m_T_pos, q_T_pos = np.polyfit(E[edge], y[edge], 1)

Eg_Si_T_pos = (b_T_pos - q_T_pos) / m_T_pos
E_fit_T_pos = np.linspace(Eg_Si_T_pos - 0.07, E[edge].max() + 0.07, 100)


#------------------
# Silicon fit: T, R < 0
#------------------
E = E_Si_neg
y = T_Si[Si_neg]

baseline = (E > 1.02) & (E < 1.06)
edge = (E > 1.11) & (E < 1.19)

b_T_neg = np.mean(y[baseline])
m_T_neg, q_T_neg = np.polyfit(E[edge], y[edge], 1)

Eg_Si_T_neg = (b_T_neg - q_T_neg) / m_T_neg
E_fit_T_neg = np.linspace(Eg_Si_T_neg - 0.07, E[edge].max() + 0.07, 100)


#------------------
# Silicon spectrum
#------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# Positive angles: spectra
ax[0].plot(E_Si_pos, T_Si[Si_pos], "s-", markersize=3, label="Transmission")
ax[0].plot(E_Si_pos, PC_Si[Si_pos], "s-", markersize=3, label="Photoconductivity")

# Positive angles: fit lines
ax[0].plot(E_fit_T_pos, m_T_pos * E_fit_T_pos + q_T_pos, "k-", lw=1.3)
ax[0].plot(E_fit_PC_pos, m_PC_pos * E_fit_PC_pos + q_PC_pos, "k-", lw=1.3)

# Positive angles: horizontal lines
ax[0].hlines(b_T_pos, 0.98, Eg_Si_T_pos + 0.05, colors="k", lw=1.3)
ax[0].hlines(b_PC_pos, 0.92, Eg_Si_PC_pos + 0.05, colors="k", lw=1.3)

# Positive angles: threshold lines
ax[0].axvline(Eg_Si_T_pos, color="tab:blue", ls="--", lw=1.3,
              label=f"T: Eg = {Eg_Si_T_pos:.3f} eV")
ax[0].axvline(Eg_Si_PC_pos, color="tab:orange", ls="--", lw=1.3,
              label=f"PC: Eg = {Eg_Si_PC_pos:.3f} eV")

ax[0].set_title("R > 0")


# Negative angles: spectra
ax[1].plot(E_Si_neg, T_Si[Si_neg], "s-", markersize=3, label="Transmission")
ax[1].plot(E_Si_neg, PC_Si[Si_neg], "s-", markersize=3, label="Photoconductivity")

# Negative angles: fit lines
ax[1].plot(E_fit_T_neg, m_T_neg * E_fit_T_neg + q_T_neg, "k-", lw=1.3)
ax[1].plot(E_fit_PC_neg, m_PC_neg * E_fit_PC_neg + q_PC_neg, "k-", lw=1.3)

# Negative angles: horizontal lines
ax[1].hlines(b_T_neg, 0.98, Eg_Si_T_neg + 0.05, colors="k", lw=1.3)
ax[1].hlines(b_PC_neg, 0.92, Eg_Si_PC_neg + 0.05, colors="k", lw=1.3)

# Negative angles: threshold lines
ax[1].axvline(Eg_Si_T_neg, color="tab:blue", ls="--", lw=1.3,
              label=f"T: Eg = {Eg_Si_T_neg:.3f} eV")
ax[1].axvline(Eg_Si_PC_neg, color="tab:orange", ls="--", lw=1.3,
              label=f"PC: Eg = {Eg_Si_PC_neg:.3f} eV")

ax[1].set_title("R < 0")


for ax_i in ax:
    ax_i.set_xlabel("Photon energy (eV)")
    ax_i.set_xlim(0.9, 1.5)
    ax_i.grid(alpha=0.3)
    ax_i.legend()

ax[0].set_ylabel("Normalized signal (a.u.)")
fig.suptitle("Silicon")
plt.tight_layout()
plt.show()