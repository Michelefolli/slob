import numpy as np
import matplotlib.pyplot as plt

# Load data
t, I_t = np.loadtxt("It_bar_10V.dat",skiprows=1, unpack=True, usecols=(0, 1))
V_dark, I_dark = np.loadtxt("IV_bar_dark_10V.dat",skiprows=11, unpack=True)
V_light, I_light = np.loadtxt("IV_bar_light_10V.dat", skiprows=11, unpack=True)

# Unit conversion
t = t / 1000
I_t = I_t * 1e9
I_dark = I_dark * 1e9
I_light = I_light * 1e9

# Dark and light intervals (s)
# Dark intervals (s)
dark_intervals = [
    (7, 12), (29, 34), (52, 57),
    (74, 79), (97, 102), (119, 124)
]

# Light intervals (s)
light_intervals = [
    (20, 25), (42, 47), (65, 70),
    (87, 92), (109, 114), (131, 136)
]

# Current-time measurement
plt.figure(figsize=(12, 5))
plt.plot(t, I_t, color="#2E8DAA")

plt.xlabel("Time (s)")
plt.ylabel("Current (nA)")
plt.title("I(t) bar coating")
plt.xticks(np.arange(0, max(t) + 1, 10))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("It_bar.png", dpi=300)
plt.show()

# Current-voltage characteristics
plt.figure(figsize=(8, 5))
plt.plot(V_dark, I_dark, color="#454B59", label="Dark")
plt.plot(V_light, I_light, color="#E5B83B", label="Light")
plt.xlabel("Voltage (V)")
plt.ylabel("Current (nA)")
plt.title("I(V) bar coating")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("IV_bar.png", dpi=300)
plt.show()

# Data analysis
print("Cycle | Dark (nA) | Light (nA) | Photocurrent (nA) | ON/OFF")

for i in range(len(light_intervals)):

    # Select dark and light regions
    a, b = dark_intervals[i]
    dark = I_t[(t >= a) & (t <= b)]

    a, b = light_intervals[i]
    light = I_t[(t >= a) & (t <= b)]

    # Mean currents
    Id = np.mean(dark)
    Il = np.mean(light)

    # Standard errors
    dId = np.std(dark, ddof=1) / np.sqrt(len(dark))
    dIl = np.std(light, ddof=1) / np.sqrt(len(light))

    # Photocurrent
    Iph = Il - Id
    dIph = np.sqrt(dId**2 + dIl**2)

    # ON/OFF ratio
    r = abs(Il) / abs(Id)
    dr = r * np.sqrt((dIl/Il)**2 + (dId/Id)**2)

    # Results
    print(f"{i+1} | "
          f"{Id:.3f} ± {dId:.3f} | "
          f"{Il:.3f} ± {dIl:.3f} | "
          f"{Iph:.3f} ± {dIph:.3f} | "
          f"{r:.3f} ± {dr:.3f}")