# Results summary

- Configuration: fc=28 GHz, df=120 kHz, N=256, M=64, K=8 | range res 4.88 m (max 1249 m), velocity res 9.38 m/s (max +/-300 m/s)
- 2D FFT processing gain (Hann windows): 38.5 dB, plus 10log10(K) = 9.0 dB of array gain

## Barrage jamming (radar)
- Sidelobe jammer, conventional beam: Pd falls below 0.5 at JNR = 15 dB
- Sidelobe jammer, detector + null steering: min Pd over -10..40 dB = 1.00
- Main-lobe jammer, conventional beam: Pd falls below 0.5 at JNR = 0 dB
- Main-lobe jammer, detector + null steering: Pd between 0.72 and 1.00

## Eigenvalue jamming detector (threshold 3 dB)
- Detected with probability >= 0.9 from JNR = -7.5 dB
- False alarms on clean frames: 0 / 200 (max ratio 0.23 dB)

## Downlink BER (QPSK, SNR 10 dB)
- SJR (dB) / simulated / theory: -5: 2.90e-01 / 2.90e-01, 2.5: 1.12e-01 / 1.10e-01, 10: 1.25e-02 / 1.27e-02, 17.5: 1.72e-03 / 1.79e-03, 25: 8.85e-04 / 9.25e-04

## Range-gate pull-off (repeater +10 dB above the echo)
- Strongest return in gate: capture rate 100%, mean final error 53.9 m
- With radar-equation plausibility check: capture rate 0%, mean final error 0.1 m
- Capture rate vs repeater power (dB: without / with check): 3: 100% / 100%, 6: 100% / 100%, 8: 100% / 0%, 10: 100% / 0%, 15: 100% / 0%, 20: 100% / 0%

Total run time: 342 s
