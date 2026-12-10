"""Figures 2-5: barrage jamming against the radar and the downlink, and the countermeasures."""
import numpy as np
import matplotlib.pyplot as plt

from common import (CFG, save_fig, TARGET_RANGE, TARGET_VEL, TARGET_ANGLE, TARGET_SNR,
                    SIDELOBE_JAM, MAINLOBE_JAM)
from radcom.waveform import random_frame, qpsk_symbols_to_bits
from radcom.scene import Scene, Target, Jammer, radar_rx, comm_rx
from radcom.processing import detect
from radcom.mitigation import (eigen_jammer_detector, null_steering_weights, theoretical_ratio_db)
from radcom.metrics import match, ber, qpsk_ber_theory, sinr_db

JNR = np.arange(-10, 41, 5)


def radar_trial(rng, jam_angle, jnr_db, mitigate):
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    jam = None if jnr_db is None else Jammer(jam_angle, jnr_db)
    scene = Scene([Target(TARGET_RANGE, TARGET_VEL, TARGET_ANGLE, TARGET_SNR)], jammer=jam)
    Y = radar_rx(CFG, X, scene, rng)
    w, u = None, None
    if mitigate:
        rep = eigen_jammer_detector(Y)
        if rep.detected:
            u = rep.u
            w = null_steering_weights(CFG, TARGET_ANGLE, u)
    dets = detect(CFG, Y, X, TARGET_ANGLE, w=w, u_jam=u)
    return match(CFG, dets, TARGET_RANGE, TARGET_VEL)


def radar_sweep(n_trials, seed=10):
    rng = np.random.default_rng(seed)
    cases = {"sidelobe, conventional": (SIDELOBE_JAM, False),
             "sidelobe, detector + null steering": (SIDELOBE_JAM, True),
             "main lobe, conventional": (MAINLOBE_JAM, False),
             "main lobe, detector + null steering": (MAINLOBE_JAM, True)}
    out = {}
    for name, (ang, mit) in cases.items():
        pd, r_rmse, a_rmse = [], [], []
        for jnr in JNR:
            hits, er, ea = 0, [], []
            for _ in range(n_trials):
                d = radar_trial(rng, ang, float(jnr), mit)
                if d is not None:
                    hits += 1
                    er.append(d.range_m - TARGET_RANGE)
                    ea.append(d.angle_deg - TARGET_ANGLE)
            pd.append(hits / n_trials)
            r_rmse.append(float(np.sqrt(np.mean(np.square(er)))) if er else None)
            a_rmse.append(float(np.sqrt(np.mean(np.square(ea)))) if ea else None)
        out[name] = {"pd": pd, "range_rmse": r_rmse, "angle_rmse": a_rmse}
    # reference without jammer
    hits = sum(radar_trial(rng, 0, None, False) is not None for _ in range(n_trials))
    out["no jammer"] = {"pd": hits / n_trials}
    return out


def detector_sweep(n_trials, n_clean=200, seed=11):
    rng = np.random.default_rng(seed)
    jnr = np.arange(-20, 31, 2.5)
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    ratios, pdet = [], []
    for j in jnr:
        r, d = [], 0
        for _ in range(n_trials):
            rep = eigen_jammer_detector(radar_rx(CFG, X, Scene(jammer=Jammer(SIDELOBE_JAM, float(j))), rng))
            r.append(rep.ratio_db)
            d += rep.detected
        ratios.append(float(np.mean(r)))
        pdet.append(d / n_trials)
    clean = [eigen_jammer_detector(radar_rx(CFG, X, Scene(), rng)) for _ in range(n_clean)]
    fa = sum(c.detected for c in clean)
    first = next((float(j) for j, p in zip(jnr, pdet) if p >= 0.9), None)
    return {"jnr": jnr.tolist(), "ratio_db": ratios, "p_detect": pdet,
            "clean_max_ratio_db": float(max(c.ratio_db for c in clean)),
            "false_alarms": int(fa), "n_clean": n_clean, "jnr_pd90": first}


def ber_sweep(seed=12, n_frames=4):
    rng = np.random.default_rng(seed)
    snr = 10.0
    sjr = np.arange(-5, 26, 2.5)
    sim = []
    for s in sjr:
        errs = []
        for _ in range(n_frames):
            X, bits = random_frame(CFG.n_sc, CFG.n_sym, rng)
            Y = comm_rx(X, snr, float(s), rng)
            errs.append(ber(bits, qpsk_symbols_to_bits(Y.T)))
        sim.append(float(np.mean(errs)))
    return {"snr_db": snr, "sjr_db": sjr.tolist(), "ber_sim": sim,
            "ber_theory": qpsk_ber_theory(sinr_db(snr, sjr)).tolist(),
            "ber_no_jammer": float(qpsk_ber_theory(snr))}


def plot(radar, detr, berr):
    # Fig 2: detection probability
    fig, ax = plt.subplots(figsize=(7, 4.3))
    styles = {"sidelobe, conventional": "C0--o", "sidelobe, detector + null steering": "C0-s",
              "main lobe, conventional": "C3--o", "main lobe, detector + null steering": "C3-s"}
    for k, st in styles.items():
        ax.plot(JNR, radar[k]["pd"], st, label=k)
    ax.axhline(radar["no jammer"]["pd"], color="k", lw=0.8, ls=":", label="no jammer")
    ax.set(xlabel="JNR per resource element and antenna (dB)", ylabel="Detection probability",
           title=f"Target at {TARGET_ANGLE:.0f}°, jammer at {SIDELOBE_JAM:.0f}° (sidelobe) or {MAINLOBE_JAM:.0f}° (main lobe)",
           ylim=(-0.03, 1.05))
    ax.legend(fontsize=8)
    save_fig(fig, "fig2_detection_vs_jamming.png")

    # Fig 3: localisation error
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for k, st in styles.items():
        r = [np.nan if v is None else v for v in radar[k]["range_rmse"]]
        a = [np.nan if v is None else v for v in radar[k]["angle_rmse"]]
        axs[0].plot(JNR, r, st, label=k)
        axs[1].plot(JNR, a, st, label=k)
    axs[0].set(xlabel="JNR (dB)", ylabel="Range RMSE (m)", title="Range error (detected targets)")
    axs[1].set(xlabel="JNR (dB)", ylabel="Angle RMSE (deg)", title="Angle error (detected targets)")
    axs[1].set_yscale("log")
    axs[0].legend(fontsize=7)
    save_fig(fig, "fig3_localisation_vs_jamming.png")

    # Fig 4: eigenvalue detector
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    j = np.array(detr["jnr"])
    axs[0].plot(j, detr["ratio_db"], "o", label="simulated (mean)")
    axs[0].plot(j, theoretical_ratio_db(j, CFG.n_ant), "k-", label="10 log10(1 + K·JNR)")
    axs[0].axhline(3, color="r", ls="--", label="threshold 3 dB")
    axs[0].axhline(detr["clean_max_ratio_db"], color="g", ls=":", label="max over clean frames")
    axs[0].set(xlabel="JNR (dB)", ylabel="λmax / mean(other λ) (dB)", title="Eigenvalue ratio")
    axs[0].legend(fontsize=8)
    axs[1].plot(j, detr["p_detect"], "s-")
    axs[1].set(xlabel="JNR (dB)", ylabel="Probability of declaring a jammer",
               title=f"Detector ({detr['false_alarms']} false alarms / {detr['n_clean']} clean frames)")
    save_fig(fig, "fig4_interference_detector.png")

    # Fig 5: downlink BER
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.semilogy(berr["sjr_db"], np.maximum(berr["ber_sim"], 1e-7), "o", label="simulated")
    ax.semilogy(berr["sjr_db"], berr["ber_theory"], "k-", label="theory, SINR = 1/(1/SNR + 1/SJR)")
    ax.axhline(berr["ber_no_jammer"], color="g", ls=":", label=f"no jammer (SNR {berr['snr_db']:.0f} dB)")
    ax.set(xlabel="Signal-to-jammer ratio per RE (dB)", ylabel="BER", title="QPSK downlink under barrage jamming")
    ax.legend(fontsize=8)
    save_fig(fig, "fig5_downlink_ber_vs_jamming.png")


def main(n_trials=40):
    radar = radar_sweep(n_trials)
    detr = detector_sweep(20)
    berr = ber_sweep()
    plot(radar, detr, berr)
    return {"jnr_db": JNR.tolist(), "radar": radar, "detector": detr, "ber": berr}


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1)[:3000])
