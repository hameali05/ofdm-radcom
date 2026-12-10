"""Regenerate every figure in results/ and write results/results.json and results/summary.md."""
import time

from common import CFG, save_json, RESULTS
import rd_maps
import jamming
import spoofing
from radcom.processing import processing_gain_db


def first_below(xs, ys, level):
    return next((x for x, y in zip(xs, ys) if y < level), None)


def main():
    t0 = time.time()
    res = {"config": CFG.summary(), "processing_gain_db": processing_gain_db(CFG)}
    print("fig1 ...");   res["rd_maps"] = rd_maps.main()
    print("fig2-5 ..."); res["jamming"] = jamming.main()
    print("fig6-7 ..."); res["spoofing"] = spoofing.main()
    save_json(res, "results.json")

    j = res["jamming"]
    jnr = j["jnr_db"]
    rad = j["radar"]
    sp = res["spoofing"]
    lines = [
        "# Results summary", "",
        f"- Configuration: {res['config']}",
        f"- 2D FFT processing gain (Hann windows): {res['processing_gain_db']:.1f} dB, plus 10log10(K) = "
        f"{10 * __import__('math').log10(CFG.n_ant):.1f} dB of array gain",
        "",
        "## Barrage jamming (radar)",
        f"- Sidelobe jammer, conventional beam: Pd falls below 0.5 at JNR = "
        f"{first_below(jnr, rad['sidelobe, conventional']['pd'], 0.5)} dB",
        f"- Sidelobe jammer, detector + null steering: min Pd over {jnr[0]}..{jnr[-1]} dB = "
        f"{min(rad['sidelobe, detector + null steering']['pd']):.2f}",
        f"- Main-lobe jammer, conventional beam: Pd falls below 0.5 at JNR = "
        f"{first_below(jnr, rad['main lobe, conventional']['pd'], 0.5)} dB",
        f"- Main-lobe jammer, detector + null steering: Pd between "
        f"{min(rad['main lobe, detector + null steering']['pd']):.2f} and "
        f"{max(rad['main lobe, detector + null steering']['pd']):.2f}",
        "",
        "## Eigenvalue jamming detector (threshold 3 dB)",
        f"- Detected with probability >= 0.9 from JNR = {j['detector']['jnr_pd90']} dB",
        f"- False alarms on clean frames: {j['detector']['false_alarms']} / {j['detector']['n_clean']} "
        f"(max ratio {j['detector']['clean_max_ratio_db']:.2f} dB)",
        "",
        "## Downlink BER (QPSK, SNR 10 dB)",
        "- SJR (dB) / simulated / theory: " + ", ".join(
            f"{s:g}: {b:.2e} / {t:.2e}" for s, b, t in zip(j["ber"]["sjr_db"][::3], j["ber"]["ber_sim"][::3],
                                                           j["ber"]["ber_theory"][::3])),
        "",
        "## Range-gate pull-off (repeater +10 dB above the echo)",
        f"- Strongest return in gate: capture rate {sp['rgpo_10db']['without_check']['capture_rate']:.0%}, "
        f"mean final error {sp['rgpo_10db']['without_check']['mean_final_error_m']:.1f} m",
        f"- With radar-equation plausibility check: capture rate {sp['rgpo_10db']['with_check']['capture_rate']:.0%}, "
        f"mean final error {sp['rgpo_10db']['with_check']['mean_final_error_m']:.1f} m",
        "- Capture rate vs repeater power (dB: without / with check): " + ", ".join(
            f"{p:g}: {a:.0%} / {b:.0%}" for p, a, b in zip(sp["vs_power"]["spoofer_rel_db"],
                                                       sp["vs_power"]["capture_without_check"],
                                                       sp["vs_power"]["capture_with_check"])),
        "",
        f"Total run time: {time.time() - t0:.0f} s",
    ]
    with open(f"{RESULTS}/summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
