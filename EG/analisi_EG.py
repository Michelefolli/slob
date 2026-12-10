# -*- coding: utf-8 -*-
"""
analisi_EG.py -- Data analysis for the EG experiment (spectroscopic measurement of the Ge and Si energy gap)

Usage (from the Relazione_EG folder):
    python analisi_EG.py
Reads the LoggerPro .txt files ("Vernier Format 2") from the parent folder (EG/) and writes:
    figure/*.pdf        figures included in the report
    tabelle/*.tex       LaTeX tables included in the report
    risultati_EG.csv    all thresholds with uncertainties and fit parameters
Requires only numpy and matplotlib.

Procedure (LT0001 handout, sec. 3; EG LabBook 2025):
 1. angular zero correction: R0 = centroid of the zero-order (white light) peak;
 2. R -> lambda = 2 a cos(psi) sin|R| (n = 1) -> E = hc/lambda;
 3. each branch (R>0, R<0) is interpolated on an equally spaced angular grid and divided
    point by point by the lamp spectrum (reference, no sample); points where the reference
    is below 10% of its maximum are discarded;
 4. threshold: intersection of a horizontal line (signal level below threshold) with a linear
    fit of the rising (photoconductivity) or falling (transmission) edge; uncertainty from the
    fit covariance matrix;
 5. mean and standard deviation of the determinations for each sample.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------
# PARAMETRI DELL'APPARATO  (valori nominali: sostituire con quelli misurati se disponibili)
# ----------------------------------------------------------------------------------
A_RET = 1.667          # passo del reticolo [um] (600 righe/mm)
PSI_DEG = 8.09         # half-aperture angle of the bench [deg], measured in the lab (+-0.05)
SIGMA_PSI_DEG = 0.05
HC = 1.23984           # hc [eV um]
STEP = 0.25            # passo della griglia angolare di interpolazione [deg]
SOGLIA_RIF = 0.10      # scarta i punti dove il riferimento < 10% del suo massimo

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, ".."))
FIG_DIR = os.path.join(HERE, "figure")
TAB_DIR = os.path.join(HERE, "tabelle")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# colori (Okabe-Ito, sicuri per daltonici) + forma del marker come codifica secondaria
C_T, C_PC, C_FIT = "#0072B2", "#D55E00", "0.15"
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 10,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "savefig.bbox": "tight"})

LIT = {"Ge": 0.66, "Si": 1.12}   # valori tabulati (dispensa, Madelung 1991) [eV]

# file di riferimento (solo sensore piroelettrico, senza campione)
RIF = {"lampada": "Lamp Spectrum NUN.txt"}

# misure con campione: chiave -> (file, materiale, riferimento, segnali da analizzare, etichetta)
MISURE = {
    "Ge":      ("Ge spectrum.txt",         "Ge", "lampada", ("T", "PC"), r"Ge, $I = 10$ mA"),
    "Si097":   ("Si_spectrum_0.97A.txt",   "Si", "lampada", ("T", "PC"), r"Si, $I = 0.97$ mA"),
}
# intervallo di energia in cui cercare la soglia [eV]
RANGE = {"Ge": (0.55, 0.90), "Si": (0.95, 1.40)}


# ----------------------------------------------------------------------------------
def carica(nome):
    """Legge un file LoggerPro; restituisce t, R (corretto per lo zero), pyro, sample, R0."""
    d = np.genfromtxt(os.path.join(DATA_DIR, nome), skip_header=7, encoding="utf-8-sig")
    t, R, p, s = d.T
    m = np.abs(R) < 6.0                       # zona del picco di ordine zero
    w = np.clip(p[m] - 0.5, 0, None)          # pesi: segnale sopra 0.5 V
    R0 = np.sum(R[m] * w) / np.sum(w)
    return t, R - R0, p, s, R0


def ramo(R, y, segno, griglia):
    """Seleziona un ramo (segno=+1: R>0, -1: R<0), media i valori di |R| ripetuti
    e interpola linearmente sulla griglia equispaziata di |R|."""
    k = segno * R > 3.0
    x, yy = np.abs(R[k]), y[k]
    o = np.argsort(x)
    x, yy = x[o], yy[o]
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, yy) / np.bincount(inv)
    return np.interp(griglia, ux, uy, left=np.nan, right=np.nan)


GRIGLIA = np.arange(8.0, 62.0, STEP)                      # |R| [deg]
LAMBDA = 2 * A_RET * np.cos(np.radians(PSI_DEG)) * np.sin(np.radians(GRIGLIA))   # [um]
ENERGIA = HC / LAMBDA                                      # [eV]


def fit_retta(x, y):
    """Retta y = m x + q ai minimi quadrati (pesi uguali); restituisce p, cov, rms."""
    p, cov = np.polyfit(x, y, 1, cov=True)
    res = y - np.polyval(p, x)
    rms = np.sqrt(np.sum(res**2) / (len(x) - 2))
    return p, cov, rms


def soglia(E, y, tipo, emin, emax):
    """Metodo delle due rette (dispensa par. 3.2).
    tipo='PC': fondo orizzontale prima del fronte di salita;
    tipo='T' : livello orizzontale (luce trasmessa) prima del fronte di discesa."""
    ok = np.isfinite(y) & (E >= emin) & (E <= emax)
    E, y = E[ok], y[ok]
    o = np.argsort(E)
    E, y = E[o], y[o]
    if tipo == "PC":
        ipk = np.argmax(y)
        top = y[ipk]
        # da picco verso energie minori: primo punto sotto il 15% del massimo
        i15 = ipk
        while i15 > 0 and y[i15] > 0.15 * top:
            i15 -= 1
        fondo = (E >= E[i15] - 0.05) & (E <= E[i15])
        b = np.mean(y[fondo])
        fronte = (np.arange(len(E)) <= ipk) & (np.arange(len(E)) > i15) & \
                 (y > b + 0.2 * (top - b)) & (y < b + 0.8 * (top - b))
    else:
        ipk = np.argmax(y)
        top = y[ipk]
        i85 = ipk
        while i85 < len(E) - 1 and y[i85] > 0.85 * top:
            i85 += 1
        fondo = (E >= E[i85] - 0.05) & (E < E[i85])
        b = np.mean(y[fondo])
        fronte = (np.arange(len(E)) >= i85) & (y < 0.8 * b) & (y > 0.2 * b)
        # solo il primo tratto continuo di discesa
        idx = np.where(fronte)[0]
        if len(idx) > 1:
            stop = np.where(np.diff(idx) > 1)[0]
            if len(stop):
                idx = idx[:stop[0] + 1]
        fronte = np.zeros(len(E), bool)
        fronte[idx] = True
    sb = np.std(y[fondo], ddof=1) / np.sqrt(fondo.sum())
    p, cov, rms = fit_retta(E[fronte], y[fronte])
    m, q = p
    Es = (b - q) / m
    J = np.array([-(b - q) / m**2, -1.0 / m])               # derivate rispetto a (m, q)
    sE = np.sqrt(J @ cov @ J + (sb / m) ** 2)
    return dict(E=Es, sE=sE, b=b, sb=sb, m=m, q=q, rms=rms, n_fondo=int(fondo.sum()),
                n_fronte=int(fronte.sum()), E_fondo=(E[fondo].min(), E[fondo].max()),
                E_fronte=(E[fronte].min(), E[fronte].max()), scala=top)


# ----------------------------------------------------------------------------------
def figura_grezzi():
    """Fig. A: spettri grezzi in funzione dell'angolo (lampada, Ge, Si 0.97 mA)."""
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 8.5), sharex=True)
    for ax, (nome, tit) in zip(axs, [(RIF["lampada"], "Lamp (no sample)"),
                                      ("Ge spectrum.txt", "Germanium"),
                                      ("Si_spectrum_0.97A.txt", "Silicon, 0.97 mA")]):
        _, R, p, s, _ = carica(nome)
        ax.plot(R, p, "o-", ms=3, lw=1, color=C_T, label="pyroelectric (transmitted light)")
        if "Lamp" not in nome:
            ax.plot(R, s, "s-", ms=3, lw=1, color=C_PC, label="sample (photoconductivity)")
        ax.set_ylabel("Voltage (V)")
        ax.set_ylim(-0.1, 5.2)
        ax.text(0.02, 0.88, tit, transform=ax.transAxes, fontsize=12)
        ax.legend(loc="upper right", frameon=False)
    axs[-1].set_xlabel(r"Grating rotation angle $R$ (°)")
    fig.savefig(os.path.join(FIG_DIR, "spettri_grezzi.pdf"))
    plt.close(fig)


def figura_riferimenti():
    """Fig. B: spettri di riferimento (lampada, RG715) in funzione dell'energia."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, segno, tit in zip(axs, (+1, -1), (r"$R>0$", r"$R<0$")):
        for chiave, st, col in (("lampada", "o-", "0.2"),):
            _, R, p, _, _ = carica(RIF[chiave])
            ax.plot(ENERGIA, ramo(R, p, segno, GRIGLIA), st, ms=2.5, lw=1, color=col,
                    label=("lamp" if chiave == "lampada" else "lamp + RG715 filter"))
        ax.set_xlim(0.45, 2.0)
        ax.set_xlabel("Photon energy $E$ (eV)")
        ax.set_title(tit, fontsize=12)
    axs[0].set_ylabel("Pyroelectric signal (V)")
    fig.savefig(os.path.join(FIG_DIR, "riferimenti.pdf"))
    plt.close(fig)


def analizza():
    righe = []
    for chiave, (nome, mat, rif, segnali, etich) in MISURE.items():
        _, R, p, s, R0 = carica(nome)
        _, Rr, pr, _, R0r = carica(RIF[rif])
        emin, emax = RANGE[mat]
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
        for ax, segno, verso in zip(axs, (+1, -1), ("R>0", "R<0")):
            L = ramo(Rr, pr, segno, GRIGLIA)
            L[L < SOGLIA_RIF * np.nanmax(L)] = np.nan
            curve = {"T": ramo(R, p, segno, GRIGLIA) / L, "PC": ramo(R, s, segno, GRIGLIA) / L}
            vis = (ENERGIA > emin - 0.1) & (ENERGIA < emax + 0.15)
            for sig in segnali:
                y = curve[sig]
                r = soglia(ENERGIA, y, sig, emin, emax)
                sc = r["scala"]
                col, mk = (C_T, "o") if sig == "T" else (C_PC, "s")
                lab = "transmission $T$" if sig == "T" else "photoconductivity $PC$"
                ax.plot(ENERGIA[vis], y[vis] / sc, mk, ms=3.5, color=col, mfc="none", label=lab)
                # rette del metodo delle due rette
                xf = np.linspace(r["E_fronte"][0] - 0.03, r["E_fronte"][1] + 0.03, 10)
                ax.plot(xf, (r["m"] * xf + r["q"]) / sc, "-", color=C_FIT, lw=1.2)
                xb = np.linspace(r["E_fondo"][0] - 0.02, r["E_fondo"][1] + 0.04, 10) if sig == "PC" \
                    else np.linspace(r["E_fondo"][0] - 0.02, r["E"] + 0.02, 10)
                if sig == "PC":
                    xb = np.linspace(r["E_fondo"][0] - 0.02, r["E"] + 0.02, 10)
                ax.plot(xb, np.full_like(xb, r["b"] / sc), "--", color=C_FIT, lw=1.2)
                ax.axvline(r["E"], color=col, ls=":", lw=1.2)
                ax.text(r["E"] + (0.004 if sig == "T" else -0.004), 0.02 if sig == "T" else 0.5,
                        f"{r['E']:.3f} eV", rotation=90, color=col, fontsize=9,
                        ha="left" if sig == "T" else "right", va="bottom")
                righe.append(dict(misura=chiave, file=nome, materiale=mat, etichetta=etich,
                                  rif=rif, ramo=verso, segnale=sig, R0=R0, **{k: v for k, v in r.items()
                                  if k not in ("E_fondo", "E_fronte", "scala")},
                                  fondo_da=r["E_fondo"][0], fondo_a=r["E_fondo"][1],
                                  fronte_da=r["E_fronte"][0], fronte_a=r["E_fronte"][1]))
            ax.axvline(LIT[mat], color="0.6", lw=1, ls="-.")
            ax.set_xlim(emin - 0.08, emax + 0.12)
            ax.set_ylim(-0.05, 1.25)
            ax.set_xlabel("Photon energy $E$ (eV)")
            ax.set_title(f"${verso.replace('R', 'R ').replace('>', '> ').replace('<', '< ')}$",
                         fontsize=12)
        axs[0].set_ylabel("Normalized signal (a.u.)")
        from matplotlib.lines import Line2D
        h, l = axs[0].get_legend_handles_labels()
        h += [Line2D([], [], color=C_FIT, ls="-"), Line2D([], [], color=C_FIT, ls="--"),
              Line2D([], [], color="0.6", ls="-.")]
        l += ["edge fit", "baseline", f"literature $E_g$ ({LIT[mat]:.2f} eV)"]
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"soglie_{chiave}.pdf"))
        plt.close(fig)
    return righe


def scrivi_csv(righe):
    campi = ["misura", "file", "materiale", "rif", "ramo", "segnale", "R0", "E", "sE", "b", "sb",
             "m", "q", "rms", "n_fondo", "n_fronte", "fondo_da", "fondo_a", "fronte_da", "fronte_a"]
    with open(os.path.join(HERE, "risultati_EG.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campi, extrasaction="ignore", delimiter=";")
        w.writeheader()
        for r in righe:
            w.writerow(r)


def fmt(x, s, nd=3):
    return f"${x:.{nd}f} \\pm {s:.{nd}f}$"


def tabelle(righe):
    # Tabella 1: tutte le determinazioni
    out = [r"\begin{tabular}{l c c c c c}", r"\toprule",
           r"Measurement & Branch & Signal & Edge fit range (eV) & Fit RMS (a.u.) & $E_\mathrm{s}$ (eV) \\",
           r"\midrule"]
    prec = None
    for r in righe:
        if prec is not None and r["misura"] != prec:
            out.append(r"\addlinespace")
        prec = r["misura"]
        out.append(f"{r['etichetta']} & ${r['ramo'].replace('>', '>').replace('<', '<')}$ & "
                   f"{'$T$' if r['segnale'] == 'T' else '$PC$'} & "
                   f"{r['fronte_da']:.3f}--{r['fronte_a']:.3f} & {r['rms'] / r['b'] if r['segnale']=='T' else r['rms']:.3f} & "
                   f"{fmt(r['E'], r['sE'])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB_DIR, "soglie.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")

    # Tabella 2: medie per misura e per materiale
    def stat(sel):
        v = np.array([r["E"] for r in sel])
        sd = np.std(v, ddof=1) if len(v) > 1 else np.nan
        return v.mean(), sd, sd / np.sqrt(len(v)), len(v)
    out = [r"\begin{tabular}{l c c c c c}", r"\toprule",
           r"Sample & $N$ & $\bar E_\mathrm{g}$ (eV) & $\sigma$ (eV) & $\sigma/\sqrt{N}$ (eV) & $E_\mathrm{g}^\mathrm{lit}$ (eV) \\",
           r"\midrule"]
    riepilogo = {}
    for chiave in MISURE:
        sel = [r for r in righe if r["misura"] == chiave]
        m, sd, se, n = stat(sel)
        riepilogo[chiave] = (m, sd, se, n)
        out.append(f"{sel[0]['etichetta']} & {n} & {m:.3f} & {sd:.3f} & {se:.3f} & "
                   f"{LIT[sel[0]['materiale']]:.2f} \\\\")
    for mat, chiavi in (("Ge", ("Ge",)), ("Si", ("Si097",))):
        sel = [r for r in righe if r["misura"] in chiavi]
        riepilogo["tot_" + mat] = stat(sel)
    out += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB_DIR, "medie.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")

    # Tabella 3: correzione di zero
    out = [r"\begin{tabular}{l c}", r"\toprule", r"File & $R_0$ ($^\circ$) \\", r"\midrule"]
    for nome in list(RIF.values()) + [v[0] for v in MISURE.values()]:
        out.append(f"\\texttt{{{nome.replace('_', chr(92) + '_')}}} & {carica(nome)[4]:.2f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB_DIR, "zeri.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")

    # macro con i risultati principali (usate nel testo)
    mac = []
    for k, (m, sd, se, n) in riepilogo.items():
        nk = k.replace("_", "").replace("097", "A").replace("130", "B")
        mac.append(f"\\newcommand{{\\Eg{nk}}}{{{m:.3f}}}")
        mac.append(f"\\newcommand{{\\sEg{nk}}}{{{sd:.3f}}}")
        mac.append(f"\\newcommand{{\\seEg{nk}}}{{{se:.3f}}}")
    # medie separate per segnale (T, PC) e per ramo (R>0, R<0), solo misure principali
    principali = {"Ge": ("Ge",), "Si": ("Si097",)}
    for mat, chiavi in principali.items():
        sel = [r for r in righe if r["misura"] in chiavi]
        for crit, val, nome in (("segnale", "T", "T"), ("segnale", "PC", "PC"),
                                ("ramo", "R>0", "Rpos"), ("ramo", "R<0", "Rneg")):
            v = np.array([r["E"] for r in sel if r[crit] == val])
            mac.append(f"\\newcommand{{\\Eg{mat}{nome}}}{{{v.mean():.3f}}}")
        m, sd, _, _ = riepilogo["tot_" + mat]
        mac.append(f"\\newcommand{{\\comp{mat}}}{{{abs(m - LIT[mat]) / sd:.1f}}}")
    open(os.path.join(TAB_DIR, "macro_risultati.tex"), "w", encoding="utf-8").write("\n".join(mac) + "\n")
    return riepilogo


def figura_riepilogo(righe):
    """Fig.: tutte le determinazioni di E_s con barre d'errore, confronto con la letteratura."""
    from matplotlib.lines import Line2D
    nomi = {"Ge": "Ge (10 mA)", "Si097": "Si (0.97 mA)"}
    off = {("T", "R>0"): -0.24, ("T", "R<0"): -0.08, ("PC", "R>0"): 0.08, ("PC", "R<0"): 0.24}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1]})
    for ax, mat in zip(axs, ("Ge", "Si")):
        mis = [k for k in MISURE if MISURE[k][1] == mat]
        for ix, k in enumerate(mis):
            for r in (r for r in righe if r["misura"] == k):
                col, mk = (C_T, "o") if r["segnale"] == "T" else (C_PC, "s")
                mfc = col if r["ramo"] == "R>0" else "white"
                ax.errorbar(ix + off[(r["segnale"], r["ramo"])], r["E"], yerr=r["sE"], fmt=mk,
                            color=col, mfc=mfc, ms=6, capsize=3)
        v = np.array([r["E"] for r in righe if r["materiale"] == mat and r["misura"] != "GeSiF"])
        ax.axhspan(v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1), color="0.9", zorder=0)
        ax.axhline(v.mean(), color="0.2", lw=1)
        ax.axhline(LIT[mat], color="0.4", ls="-.", lw=1)
        ax.text(len(mis) - 0.55, v.mean(), f"mean {v.mean():.3f} eV", ha="right", va="bottom", fontsize=9)
        ax.text(len(mis) - 0.55, LIT[mat], f"literature {LIT[mat]:.2f} eV", ha="right", va="bottom",
                fontsize=9, color="0.3")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, max(hi, LIT[mat] + 0.012))
        ax.set_xticks(range(len(mis)))
        ax.set_xticklabels([nomi[k] for k in mis])
        ax.set_xlim(-0.5, len(mis) - 0.5)
        ax.set_ylabel(r"Threshold energy $E_\mathrm{s}$ (eV)")
        ax.set_title("Germanium" if mat == "Ge" else "Silicon", fontsize=12)
    h = [Line2D([], [], marker="o", ls="", color=C_T, label="transmission $T$"),
         Line2D([], [], marker="s", ls="", color=C_PC, label="photoconductivity $PC$"),
         Line2D([], [], marker="o", ls="", color="0.3", label="$R>0$ (filled)"),
         Line2D([], [], marker="o", ls="", color="0.3", mfc="white", label="$R<0$ (open)"),
         plt.Rectangle((0, 0), 1, 1, color="0.9", label="mean $\\pm\\sigma$")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "riepilogo_Eg.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    figura_grezzi()
    figura_riferimenti()
    righe = analizza()
    scrivi_csv(righe)
    riep = tabelle(righe)
    figura_riepilogo(righe)
    print(f"{'misura':8s} {'ramo':4s} {'sig':3s} {'E_s':>7s} {'sE':>6s}  fondo[eV]      fronte[eV]   nfr")
    for r in righe:
        print(f"{r['misura']:8s} {r['ramo']:4s} {r['segnale']:3s} {r['E']:7.3f} {r['sE']:6.3f}  "
              f"{r['fondo_da']:.3f}-{r['fondo_a']:.3f}  {r['fronte_da']:.3f}-{r['fronte_a']:.3f} {r['n_fronte']}")
    for k, (m, sd, se, n) in riep.items():
        print(f"{k:8s} N={n:2d}  media={m:.3f}  sd={sd:.3f}  sem={se:.3f}")
