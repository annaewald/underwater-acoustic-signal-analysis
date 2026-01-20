from src.signal_generation import generate_sonar_signal
from src.signal_processing import compute_fft, envelope
import numpy as np

def test_signal_length():
    t, s = generate_sonar_signal(duration=1.0, sampling_rate=48000)
    assert len(t) == len(s)
    assert len(t) == 48000

def test_echo_delay():
    t, s = generate_sonar_signal(duration=1.0, sampling_rate=48000, echo_delay=0.1)
    assert len(s) == len(t)

def test_random_seed():
    t1, s1 = generate_sonar_signal(random_seed=42)
    t2, s2 = generate_sonar_signal(random_seed=42)
    assert np.allclose(s1, s2)

def test_fft_length():
    x = np.random.randn(1024)
    f, s = compute_fft(x, fs=1000)
    assert len(f) == len(s)

def test_envelope_positive():
    x = np.sin(np.linspace(0, 2*np.pi, 100))
    env = envelope(x)
    assert np.all(env >= 0)
