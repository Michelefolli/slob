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
# Fitting function
#------------------
def gap_fit(E, signal, background, front):

    mask_bg = (E >= background[0]) & (E <= background[1])
    mask_front = (E >= front[0]) & (E <= front[1])

    # Horizontal fit
    c = np.mean(signal[mask_bg])

    # Linear fit
    m, q = np.polyfit(E[mask_front], signal[mask_front], 1)

    # Intersection
    Eg = (c - q) / m

    return Eg, c, m, q


#------------------
# Germanium fits
#------------------
T_Ge_pos = T_Ge[mask_Ge_pos]
T_Ge_neg = T_Ge[mask_Ge_neg]
PC_Ge_pos = PC_Ge[mask_Ge_pos]
PC_Ge_neg = PC_Ge[mask_Ge_neg]

# Photoconductivity (R > 0)
Eg_Ge_PC_pos, c1, m1, q1 = gap_fit(
    E_Ge_pos, PC_Ge_pos,
    (0.50, 0.60), (0.62, 0.71)
)

# Photoconductivity (R < 0)
Eg_Ge_PC_neg, c2, m2, q2 = gap_fit(
    E_Ge_neg, PC_Ge_neg,
    (0.49, 0.60), (0.62, 0.69)
)

# Transmission (R > 0)
Eg_Ge_T_pos, c3, m3, q3 = gap_fit(
    E_Ge_pos, T_Ge_pos,
    (0.64, 0.66), (0.68, 0.73)
)


#------------------
# Germanium spectra and fits
#------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# R > 0
ax[0].plot(E_Ge_pos, T_Ge_pos,
           marker="s", markersize=3, label="Transmission")
ax[0].plot(E_Ge_pos, PC_Ge_pos,
           marker="s", markersize=3, label="Photoconductivity")

# Photoconductivity fit
x1 = np.linspace(0.59, 0.71, 100)

ax[0].hlines(c1, 0.49, 0.65,
             colors="black", linewidth=0.8)
ax[0].plot(x1, m1*x1 + q1,
           color="black", linewidth=0.8)

# Transmission fit
x3 = np.linspace(0.63, 0.74, 100)

ax[0].hlines(c3, 0.61, 0.70,
             colors="black", linewidth=0.8)
ax[0].plot(x3, m3*x3 + q3,
           color="black", linewidth=0.8)

ax[0].set_title("Germanium (R > 0)")


# R < 0
ax[1].plot(E_Ge_neg, T_Ge_neg,
           marker="s", markersize=3, label="Transmission")
ax[1].plot(E_Ge_neg, PC_Ge_neg,
           marker="s", markersize=3, label="Photoconductivity")
x2 = np.linspace(0.58, 0.70, 100)

ax[1].hlines(c2, 0.49, 0.65,
             colors="black", linewidth=0.8)

ax[1].plot(x2, m2*x2 + q2,
           color="black", linewidth=0.8)

# Band gap intersections

# R > 0: Photoconductivity
ax[0].axvline(Eg_Ge_PC_pos, color="tab:orange",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (PC) = {Eg_Ge_PC_pos:.3f} eV")

# R > 0: Transmission
ax[0].axvline(Eg_Ge_T_pos, color="tab:blue",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (T) = {Eg_Ge_T_pos:.3f} eV")

# R < 0: Photoconductivity
ax[1].axvline(Eg_Ge_PC_neg, color="tab:orange",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (PC) = {Eg_Ge_PC_neg:.3f} eV")



# Plot settings
for axis in ax:
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized signal")
    axis.set_ylim(0, 0.95)
    axis.legend()
    axis.grid(alpha=0.3)

plt.tight_layout()
plt.show()


#------------------
# Germanium results
#------------------
Eg_Ge = np.array([
    Eg_Ge_PC_pos,
    Eg_Ge_PC_neg,
    Eg_Ge_T_pos
])

Eg_Ge_mean = np.mean(Eg_Ge)
Eg_Ge_std = np.std(Eg_Ge)

print("\nGermanium results:")
print(f"Photoconductivity (R > 0): {Eg_Ge_PC_pos:.4f} eV")
print(f"Photoconductivity (R < 0): {Eg_Ge_PC_neg:.4f} eV")
print(f"Transmission      (R > 0): {Eg_Ge_T_pos:.4f} eV")

print(f"Mean band gap: {Eg_Ge_mean:.4f} eV")
print(f"Standard deviation: {Eg_Ge_std:.4f} eV")
print(f"Eg = ({Eg_Ge_mean:.3f} ± {Eg_Ge_std:.3f}) eV")

#------------------
# Silicon fits
#------------------
T_Si_pos = T_Si[mask_Si_pos]
T_Si_neg = T_Si[mask_Si_neg]
PC_Si_pos = PC_Si[mask_Si_pos]
PC_Si_neg = PC_Si[mask_Si_neg]

# Photoconductivity (R > 0)
Eg_Si_PC_pos, c4, m4, q4 = gap_fit(
    E_Si_pos, PC_Si_pos,
    (0.80, 1.00), (1.10, 1.25)
)

# Photoconductivity (R < 0)
mask_bg = (E_Si_neg >= 0.80) & (E_Si_neg <= 1.03)
c5 = np.min(PC_Si_neg[mask_bg])

mask_front = (E_Si_neg >= 1.02) & (E_Si_neg <= 1.16)
m5, q5 = np.polyfit(E_Si_neg[mask_front],
                    PC_Si_neg[mask_front], 1)

Eg_Si_PC_neg = (c5 - q5) / m5

# Transmission (R > 0)
Eg_Si_T_pos, c6, m6, q6 = gap_fit(
    E_Si_pos, T_Si_pos,
    (0.80, 1.00), (1.10, 1.25)
)

# Transmission (R < 0)
mask_bg = (E_Si_neg >= 0.80) & (E_Si_neg <= 1.05)
c7 = np.max(T_Si_neg[mask_bg])

mask_front = (E_Si_neg >= 1.07) & (E_Si_neg <= 1.23)
m7, q7 = np.polyfit(E_Si_neg[mask_front],
                    T_Si_neg[mask_front], 1)

Eg_Si_T_neg = (c7 - q7) / m7


#------------------
# Silicon spectra and fits
#------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# R > 0
ax[0].plot(E_Si_pos, T_Si_pos,
           marker="s", markersize=3, label="Transmission")
ax[0].plot(E_Si_pos, PC_Si_pos,
           marker="s", markersize=3, label="Photoconductivity")

# Photoconductivity fit
x4 = np.linspace(1.02, 1.27, 100)

ax[0].hlines(c4, 0.80, 1.20,
             colors="black", linewidth=0.8)
ax[0].plot(x4, m4*x4 + q4,
           color="black", linewidth=0.8)

# Transmission fit
x6 = np.linspace(1.00, 1.30, 100)

ax[0].hlines(c6, 0.80, 1.20,
             colors="black", linewidth=0.8)
ax[0].plot(x6, m6*x6 + q6,
           color="black", linewidth=0.8)

ax[0].set_title("Silicon (R > 0)")


# R < 0
ax[1].plot(E_Si_neg, T_Si_neg,
           marker="s", markersize=3, label="Transmission")
ax[1].plot(E_Si_neg, PC_Si_neg,
           marker="s", markersize=3, label="Photoconductivity")

# Photoconductivity fit
x5 = np.linspace(0.98, 1.17, 100)

ax[1].hlines(c5, 0.80, 1.15,
             colors="black", linewidth=0.8)
ax[1].plot(x5, m5*x5 + q5,
           color="black", linewidth=0.8)

# Transmission fit
x7 = np.linspace(1.00, 1.25, 100)

ax[1].hlines(c7, 0.80, 1.20,
             colors="black", linewidth=0.8)
ax[1].plot(x7, m7*x7 + q7,
           color="black", linewidth=0.8)

ax[1].set_title("Silicon (R < 0)")


#------------------
# Band gap intersections
#------------------
ax[0].axvline(Eg_Si_PC_pos, color="tab:orange",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (PC) = {Eg_Si_PC_pos:.3f} eV")

ax[0].axvline(Eg_Si_T_pos, color="tab:blue",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (T) = {Eg_Si_T_pos:.3f} eV")

ax[1].axvline(Eg_Si_PC_neg, color="tab:orange",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (PC) = {Eg_Si_PC_neg:.3f} eV")

ax[1].axvline(Eg_Si_T_neg, color="tab:blue",
              linestyle="--", linewidth=1,
              label=f"$E_g$ (T) = {Eg_Si_T_neg:.3f} eV")


# Plot settings
for axis in ax:
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized signal")
    axis.set_xlim(0.75, 2.20)
    axis.set_ylim(0, 1.70)
    axis.legend()
    axis.grid(alpha=0.3)

plt.tight_layout()
plt.show()


#------------------
# Silicon results
#------------------
Eg_Si = np.array([
    Eg_Si_PC_pos,
    Eg_Si_PC_neg,
    Eg_Si_T_pos,
    Eg_Si_T_neg
])

Eg_Si_mean = np.mean(Eg_Si)
Eg_Si_std = np.std(Eg_Si)

print("\nSilicon results:")
print(f"Photoconductivity (R > 0): {Eg_Si_PC_pos:.4f} eV")
print(f"Photoconductivity (R < 0): {Eg_Si_PC_neg:.4f} eV")
print(f"Transmission      (R > 0): {Eg_Si_T_pos:.4f} eV")
print(f"Transmission      (R < 0): {Eg_Si_T_neg:.4f} eV")

print(f"Mean band gap: {Eg_Si_mean:.4f} eV")
print(f"Standard deviation: {Eg_Si_std:.4f} eV")
print(f"Eg = ({Eg_Si_mean:.3f} ± {Eg_Si_std:.3f}) eV")