import numpy as np
from .signal_generation import generate_sonar_signal

def generate_multi_echo_signal(
    duration: float = 1.0,
    fs: int = 48000,
    f_start: float = 2000,
    f_end: float = 8000,
    noise_level: float = 0.2,
    echo_delays: list[float] = [0.05, 0.1],
    echo_attenuations: list[float] = [0.5, 0.3],
    random_seed: int = None
):
    """
    Generate a synthetic sonar signal with multiple echoes.
    """
    if len(echo_delays) != len(echo_attenuations):
        raise ValueError("echo_delays and echo_attenuations must have same length")

    if random_seed is not None:
        np.random.seed(random_seed)

    t, signal = generate_sonar_signal(
        duration=duration,
        sampling_rate=fs,
        f_start=f_start,
        f_end=f_end,
        noise_level=noise_level,
        echo_delay=echo_delays[0],
        echo_attenuation=echo_attenuations[0],
        random_seed=random_seed
    )

    for delay, atten in zip(echo_delays[1:], echo_attenuations[1:]):
        delay_samples = int(delay * fs)
        if delay_samples <= 0:
            continue
        echo = np.zeros_like(signal)
        echo[delay_samples:] = atten * signal[:-delay_samples]
        signal += echo

    return t, signal

def add_doppler_effect(
    signal: np.ndarray,
    fs: int = 48000,
    shift_hz: float = 50
) -> np.ndarray:
    """
    Apply a simple Doppler shift using time resampling.
    """
    t = np.arange(len(signal)) / fs
    shifted_signal = np.interp(
        t,
        t * (1 + shift_hz / fs),
        signal,
        left=0.0,
        right=0.0
    )
    return shifted_signal
