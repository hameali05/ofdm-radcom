"""Figure 1: range-Doppler maps, clean / sidelobe jammer / jammer after null steering."""
import numpy as np
import matplotlib.pyplot as plt

from common import CFG, save_fig, TARGET_ANGLE, SIDELOBE_JAM
from radcom.config import steering
from radcom.waveform import random_frame
from radcom.scene import Scene, Target, Jammer, radar_rx
from radcom.processing import channel_estimate, range_doppler_map, ca_cfar
from radcom.mitigation import eigen_jammer_detector, null_steering_weights


def main(seed=3):
    rng = np.random.default_rng(seed)
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    targets = [Target(150, 25, TARGET_ANGLE, -28), Target(420, -40, TARGET_ANGLE + 3, -24),
               Target(700, 8, TARGET_ANGLE - 2, -22)]
    clean = Scene(targets)
    jammed = Scene(targets, jammer=Jammer(SIDELOBE_JAM, 30))
    a = steering(TARGET_ANGLE, CFG.n_ant)

    Yc = radar_rx(CFG, X, clean, rng)
    Yj = radar_rx(CFG, X, jammed, rng)
    rep = eigen_jammer_detector(Yj)
    w_ns = null_steering_weights(CFG, TARGET_ANGLE, rep.u)

    maps = [("No interference", range_doppler_map(CFG, channel_estimate(Yc, X), a)),
            ("Jammer -30°, JNR 30 dB, conventional beam", range_doppler_map(CFG, channel_estimate(Yj, X), a)),
            ("Same jammer, detector + null steering", range_doppler_map(CFG, channel_estimate(Yj, X), w_ns))]

    r_axis = np.arange(CFG.n_sc) * CFG.range_res
    v_axis = (np.arange(CFG.n_sym) - CFG.n_sym // 2) * CFG.vel_res
    keep = r_axis <= 900
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    n_det = []
    for ax, (title, P) in zip(axs, maps):
        L = 10 * np.log10(P[keep])
        im = ax.imshow(L.T, origin="lower", aspect="auto", vmin=-5, vmax=30, cmap="viridis",
                       extent=[r_axis[keep][0], r_axis[keep][-1], v_axis[0], v_axis[-1]])
        det = ca_cfar(P, CFG.pfa)
        rr, dd = np.nonzero(det & keep[:, None])
        ax.scatter(r_axis[rr], v_axis[dd], s=60, facecolors="none", edgecolors="r", label="CFAR")
        for t in targets:
            ax.plot(t.range_m, t.velocity, "w+", ms=10)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Range (m)")
        n_det.append(len(rr))
    axs[0].set_ylabel("Radial velocity (m/s)")
    axs[0].legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=axs, label="Power above noise floor (dB)", shrink=0.9)
    save_fig(fig, "fig1_range_doppler_maps.png")
    return {"cfar_detections": dict(zip(["clean", "jammed", "null_steering"], n_det)),
            "eigen_ratio_db": rep.ratio_db}


if __name__ == "__main__":
    print(main())
