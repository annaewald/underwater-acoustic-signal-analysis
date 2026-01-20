import numpy as np
from scipy.signal import hilbert, spectrogram

def compute_fft(signal: np.ndarray, fs: float):
    """Compute FFT and return frequency axis and amplitude spectrum."""
    N = len(signal)
    freq = np.fft.rfftfreq(N, 1/fs)
    spectrum = np.abs(np.fft.rfft(signal))
    return freq, spectrum

def compute_spectrogram(signal: np.ndarray, fs: float, nperseg: int = 1024, noverlap: int = 512):
    """Compute spectrogram."""
    f, t, Sxx = spectrogram(signal, fs, nperseg=nperseg, noverlap=noverlap)
    return f, t, Sxx

def envelope(signal: np.ndarray):
    """Compute signal envelope using Hilbert transform."""
    analytic_signal = hilbert(signal)
    return np.abs(analytic_signal)
