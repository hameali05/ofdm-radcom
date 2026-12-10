import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from radcom.config import DEFAULT as CFG  # noqa: E402
from radcom.waveform import random_frame, ofdm_modulate, ofdm_demodulate, qpsk_symbols_to_bits  # noqa: E402
from radcom.scene import Scene, Target, Jammer, Spoofer, radar_rx  # noqa: E402
from radcom.processing import detect  # noqa: E402
from radcom.mitigation import (eigen_jammer_detector, null_steering_weights, null_depth_db,  # noqa: E402
                               RadarEquation)
from radcom.metrics import match  # noqa: E402


def test_resolutions():
    assert abs(CFG.range_res - 4.88) < 0.01
    assert abs(CFG.vel_res - 9.38) < 0.01


def test_ofdm_round_trip():
    rng = np.random.default_rng(0)
    X, bits = random_frame(CFG.n_sc, CFG.n_sym, rng)
    Xr = ofdm_demodulate(ofdm_modulate(X))
    assert np.allclose(X, Xr)
    assert np.array_equal(qpsk_symbols_to_bits(Xr.T), bits)


def test_detection_accuracy():
    rng = np.random.default_rng(1)
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    Y = radar_rx(CFG, X, Scene([Target(250.0, -20.0, 15.0, -28.0)]), rng)
    d = match(CFG, detect(CFG, Y, X, 15.0), 250.0, -20.0)
    assert d is not None
    assert abs(d.range_m - 250.0) < CFG.range_res / 2
    assert abs(d.velocity + 20.0) < CFG.vel_res / 2
    assert abs(d.angle_deg - 15.0) < 3.0


def test_jammer_detected_and_nulled():
    rng = np.random.default_rng(2)
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    Y = radar_rx(CFG, X, Scene([Target(250.0, 10.0, 20.0, -28.0)], jammer=Jammer(-30.0, 30.0)), rng)
    rep = eigen_jammer_detector(Y)
    assert rep.detected
    w = null_steering_weights(CFG, 20.0, rep.u)
    assert null_depth_db(CFG, w, -30.0) < -40
    assert match(CFG, detect(CFG, Y, X, 20.0, w=w, u_jam=rep.u), 250.0, 10.0) is not None


def test_no_false_jammer_alarm():
    rng = np.random.default_rng(3)
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    assert not any(eigen_jammer_detector(radar_rx(CFG, X, Scene(), rng)).detected for _ in range(20))


def test_spoof_flagged_by_radar_equation():
    rng = np.random.default_rng(4)
    X, _ = random_frame(CFG.n_sc, CFG.n_sym, rng)
    scene = Scene([Target(300.0, 10.0, 20.0, -28.0)], spoofer=Spoofer(20.0, 360.0, 30.0, -18.0))
    dets = detect(CFG, radar_rx(CFG, X, scene, rng), X, 20.0)
    from radcom.processing import processing_gain_db
    model = RadarEquation(-28.0 + processing_gain_db(CFG) + 10 * np.log10(CFG.n_ant), 300.0)
    real = match(CFG, dets, 300.0, 10.0)
    fake = match(CFG, dets, 360.0, 30.0)
    assert real is not None and fake is not None
    assert model.is_plausible(real.range_m, real.snr_db)
    assert not model.is_plausible(fake.range_m, fake.snr_db)
