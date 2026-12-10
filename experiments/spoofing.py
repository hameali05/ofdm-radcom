"""Figures 6-7: range-gate pull-off (RGPO) by a self-screening repeater, and the plausibility check."""
import numpy as np
import matplotlib.pyplot as plt

from common import CFG, save_fig, TARGET_ANGLE
from radcom.waveform import random_frame
from radcom.scene import Scene, Target, Spoofer, radar_rx
from radcom.processing import detect, processing_gain_db
from radcom.mitigation import RadarEquation
from radcom.tracking import KalmanTracker

R0, V0 = 300.0, 10.0          # true target: initial range (m) and radial velocity (m/s)
SNR_R0 = -28.0                # echo SNR per RE at R0 (largest cross-section the radar expects)
DT = 0.1                      # time between frames (s)
N_FRAMES = 50
SPOOF_ON = 5                  # frame where the repeater switches on (overlapping the echo)
PULL_START = 12               # frame where the pull-off starts
PULL_ACC = 8.0               # false-target acceleration during the pull-off (m/s^2)
CAPTURE_M = 15.0              # final range error above which the track is declared captured


def echo_snr(r):
    """Two-way radar equation: echo power scales as 1/R^4."""
    return SNR_R0 + 40 * np.log10(R0 / r)


def run(rng, spoof_rel_db, use_check):
    """One RGPO engagement. spoof_rel_db: repeater power relative to the true echo."""
    model = RadarEquation(snr_ref_db=SNR_R0 + processing_gain_db(CFG) + 10 * np.log10(CFG.n_ant), r_ref=R0)
    trk = KalmanTracker(R0, V0, DT)
    true_r, est_r, false_r = [], [], []
    for f in range(N_FRAMES):
        t = f * DT
        r = R0 + V0 * t
        scene = Scene([Target(r, V0, TARGET_ANGLE, echo_snr(r))])
        if f >= SPOOF_ON:
            tp = max(0.0, (f - PULL_START) * DT)
            fr = r + 0.5 * PULL_ACC * tp ** 2
            fv = V0 + PULL_ACC * tp
            scene.spoofer = Spoofer(TARGET_ANGLE, fr, fv, echo_snr(r) + spoof_rel_db)
            false_r.append(fr)
        else:
            false_r.append(np.nan)
        X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
        dets = detect(CFG, radar_rx(CFG, X, scene, rng), X, TARGET_ANGLE)
        trk.step(dets, model if use_check else None)
        true_r.append(r)
        est_r.append(trk.x[0])
    err = abs(est_r[-1] - true_r[-1])
    return np.array(true_r), np.array(est_r), np.array(false_r), err


def main(n_runs=20, seed=20):
    rng = np.random.default_rng(seed)
    out = {}
    # Fig 6: one example + capture statistics at +10 dB
    ex = {k: run(rng, 10.0, k) for k in (False, True)}
    stats = {}
    for check in (False, True):
        errs = [run(rng, 10.0, check)[3] for _ in range(n_runs)]
        stats[check] = {"capture_rate": float(np.mean(np.array(errs) > CAPTURE_M)),
                        "mean_final_error_m": float(np.mean(errs))}
    out["rgpo_10db"] = {"without_check": stats[False], "with_check": stats[True]}

    t = np.arange(N_FRAMES) * DT
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, check in zip(axs, (False, True)):
        tr, es, fr, err = ex[check]
        ax.plot(t, tr, "k-", lw=2, label="true target")
        ax.plot(t, fr, "r--", label="false target (repeater)")
        ax.plot(t, es, "C0o-", ms=3, label="track estimate")
        ax.axvline(SPOOF_ON * DT, color="gray", ls=":")
        ax.axvline(PULL_START * DT, color="gray", ls="--")
        name = "with plausibility check" if check else "strongest return in gate"
        ax.set(title=f"Tracker: {name} (final error {err:.1f} m)", xlabel="Time (s)")
    axs[0].set_ylabel("Range (m)")
    axs[0].legend(fontsize=8)
    save_fig(fig, "fig6_rgpo_tracking.png")

    # Fig 7: capture rate vs repeater power
    rel = np.array([3.0, 6.0, 8.0, 10.0, 15.0, 20.0])
    curves = {}
    for check in (False, True):
        curves[check] = [float(np.mean([run(rng, float(p), check)[3] > CAPTURE_M for _ in range(n_runs // 2)]))
                         for p in rel]
    out["vs_power"] = {"spoofer_rel_db": rel.tolist(), "capture_without_check": curves[False],
                       "capture_with_check": curves[True]}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(rel, curves[False], "C3o-", label="strongest return in gate")
    ax.plot(rel, curves[True], "C0s-", label="with plausibility check (6 dB margin)")
    ax.set(xlabel="Repeater power relative to the true echo (dB)", ylabel="Track capture rate",
           title="Range-gate pull-off", ylim=(-0.03, 1.05))
    ax.legend(fontsize=8)
    save_fig(fig, "fig7_rgpo_vs_spoofer_power.png")
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1))
