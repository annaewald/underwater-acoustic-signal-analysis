import numpy as np
from scipy.signal import chirp

def generate_sonar_signal(
    duration: float = 1.0,
    sampling_rate: int = 48000,
    f_start: float = 2000.0,
    f_end: float = 8000.0,
    noise_level: float = 0.2,
    echo_delay: float = 0.05,
    echo_attenuation: float = 0.5,
    random_seed: int = None
):
    """
    Generate a synthetic sonar-like signal with echo and Gaussian noise.

    Returns:
        t : np.ndarray : time axis
        signal : np.ndarray : acoustic signal
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    if echo_delay >= duration:
        raise ValueError("echo_delay must be smaller than duration")
    
    t = np.linspace(0, duration, int(sampling_rate * duration), endpoint=False)
    
    # Primary chirp
    tx_signal = chirp(t, f_start, duration, f_end)
    
    # Echo
    delay_samples = int(echo_delay * sampling_rate)
    echo = np.zeros_like(tx_signal)
    echo[delay_samples:] = echo_attenuation * tx_signal[:-delay_samples]
    
    # Add noise
    noise = noise_level * np.random.randn(len(tx_signal))
    
    return t, tx_signal + echo + noise
