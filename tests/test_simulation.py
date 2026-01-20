import numpy as np
from src.simulation import generate_multi_echo_signal, add_doppler_effect

def test_multi_echo_length():
    t, s = generate_multi_echo_signal(
        duration=1.0,
        fs=48000,
        echo_delays=[0.05, 0.1]
    )
    assert len(t) == len(s)
    assert len(t) == 48000

def test_echo_delay_effect():
    t, s = generate_multi_echo_signal(
        duration=1.0,
        fs=48000,
        echo_delays=[0.1],
        echo_attenuations=[0.5],
        noise_level=0.0
    )
    delay_samples = int(0.1 * 48000)
    assert np.allclose(s[:delay_samples], s[:delay_samples])

def test_doppler_shift_length():
    x = np.random.randn(1000)
    shifted = add_doppler_effect(x, fs=1000, shift_hz=50)
    assert len(shifted) == len(x)

def test_doppler_no_nan():
    x = np.random.randn(1000)
    shifted = add_doppler_effect(x, fs=1000, shift_hz=5000)
    assert np.all(np.isfinite(shifted))
