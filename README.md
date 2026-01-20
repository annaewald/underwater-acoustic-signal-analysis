# Sonar Signal Analysis (Synthetic Example)

This repository presents a compact signal processing pipeline
for the analysis of synthetic sonar-like acoustic signals.

The focus lies on mathematically grounded methods, reproducibility,
and clear visualization, rather than application-specific tuning
or environment-dependent modeling.

The project includes:
- Deterministic synthetic signal generation
- Time-domain and frequency-domain analysis (FFT, envelope extraction)
- Time–frequency representations
- Automated tests for core signal processing components
- Script-based generation of figures and animations (no notebooks)

Optional extensions cover multi-echo simulation, Doppler effects,
and a minimal spectrogram-based deep learning baseline.

While the signals are synthetically generated, the employed methods
reflect typical processing steps encountered in underwater acoustics
and related sensing domains.

![Signal envelope animation](analysis/figures/signal_envelope_animation.gif)
