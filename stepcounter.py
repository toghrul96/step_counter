# stepcounter.py: command-line step counter (CENG-2)
# Usage: python stepcounter.py file.csv [--true N] [--plot]
import argparse, os, sys
import numpy as np
import config as C
from loader import load_phyphox, resample
from preprocess import preprocess
from cadence import estimate_cadence, plot_spectrum
from steps import count_steps


def analyze(path):
    """Runs the whole pipeline on one CSV and returns a dict of results."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError(f"File is empty: {path}")

    try:
        t, ax, ay, az = load_phyphox(path)
    except UnicodeDecodeError:
        raise ValueError(f"Not a text/CSV file: {path}")
    duration = t[-1] - t[0]
    if duration < C.MIN_DURATION_S:
        raise ValueError(f"Recording too short ({duration:.1f} s, need at least {C.MIN_DURATION_S} s)")

    # all 3 axes onto the same 100 Hz grid
    _, ax_u = resample(t, ax, C.FS)
    _, ay_u = resample(t, ay, C.FS)
    _, az_u = resample(t, az, C.FS)

    s = preprocess(ax_u, ay_u, az_u, C.FS, C.TRIM_S)           # CENG-1
    f_step, spm, f, P = estimate_cadence(s, C.FS)              # EE-1
    n_steps, peaks, filt = count_steps(s, C.FS, f_step)        # EE-2

    walk_s = len(s) / C.FS                                     # trimmed length (s)
    return {"steps": int(n_steps), "f_step": f_step,
            "cadence_spectrum": spm,
            "cadence_peaks": 60.0 * n_steps / walk_s,
            "duration": duration, "signal": s, "filtered": filt,
            "peaks": peaks, "f": f, "P": P}


def save_plots(r, path):
    """--plot: saves the spectrum and the filtered signal with peaks to results/."""
    import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    plot_spectrum(r["f"], r["P"], r["f_step"], title=name,
                  path=f"results/{name}_spectrum.png")
    filt, pk = np.asarray(r["filtered"]), np.asarray(r["peaks"], dtype=int)
    tt = C.TRIM_S + np.arange(len(filt)) / C.FS
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(tt, filt, lw=0.8)
    if len(pk):
        ax.plot(tt[pk], filt[pk], "rv", label="steps")
        ax.legend()
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (m/s²)")
    fig.tight_layout()
    fig.savefig(f"results/{name}_peaks.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--true", type=int, help="real step count (prints the error)")
    ap.add_argument("--plot", action="store_true", help="save graphs to results/")
    a = ap.parse_args()
    try:
        r = analyze(a.file)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"Error: {e}")

    no_walk = r['steps'] == 0
    spec  = "-" if no_walk else f"{r['cadence_spectrum']:.1f} steps/min"
    peaks = "-" if no_walk else f"{r['cadence_peaks']:.1f} steps/min"

    print(f"Steps:               {r['steps']}")
    print(f"Cadence (spectrum):  {spec}")
    print(f"Cadence (peaks):     {peaks}")
    print(f"Duration:            {r['duration']:.1f} s")
    if a.true is not None and a.true > 0:
        print(f"Step error:          {100*(r['steps']-a.true)/a.true:+.1f} %")
    if a.plot:
        save_plots(r, a.file)
        print("Plots saved to results/")