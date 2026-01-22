"""
Signal analysis and visualization for synthetic underwater acoustic signals.

This script generates:
- Static time-domain and frequency-domain plots
- An animated GIF showing signal + envelope evolution

Run via:
    python analysis/signal_analysis.py
"""

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from src.signal_generation import generate_sonar_signal
from src.signal_processing import compute_fft, envelope

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

FS = 48_000

# Generate synthetic sonar signal
t, signal = generate_sonar_signal(
    duration=1.0,
    sampling_rate=FS,
    noise_level=0.1,
    random_seed=42
)

env = envelope(signal)

# Static plots
plt.figure(figsize=(12, 4))
plt.plot(t, signal, label="Signal", alpha=0.6)
plt.plot(t, env, label="Envelope", linewidth=2)
plt.title("Synthetic Sonar Signal (Time Domain)")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "signal_time_domain.png", dpi=150)
plt.close()

freq, spectrum = compute_fft(signal, fs=FS)

plt.figure(figsize=(12, 4))
plt.plot(freq, spectrum)
plt.title("FFT Magnitude Spectrum")
plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "signal_fft.png", dpi=150)
plt.close()

# Animation: signal + envelope (downsampled for visualization)
ANIM_POINTS = 2000
idx = np.linspace(0, len(t) - 1, ANIM_POINTS).astype(int)

t_anim = t[idx]
signal_anim = signal[idx]
env_anim = env[idx]

fig, ax = plt.subplots(figsize=(12, 4))
line_signal, = ax.plot([], [], label="Signal", alpha=0.6)
line_env, = ax.plot([], [], label="Envelope", linewidth=2)

ax.set_xlim(t_anim[0], t_anim[-1])
ax.set_ylim(1.1 * signal.min(), 1.1 * signal.max())
ax.set_title("Synthetic Sonar Signal – Temporal Evolution")
ax.set_xlabel("Time [s]")
ax.set_ylabel("Amplitude")
ax.legend(
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False
)
plt.tight_layout()
ax.grid(True)

def init():
    line_signal.set_data([], [])
    line_env.set_data([], [])
    return line_signal, line_env

def update(frame):
    line_signal.set_data(t_anim[:frame], signal_anim[:frame])
    line_env.set_data(t_anim[:frame], env_anim[:frame])
    return line_signal, line_env

ani = FuncAnimation(
    fig,
    update,
    frames=len(t_anim),
    init_func=init,
    interval=20,
    blit=True
)

gif_path = FIG_DIR / "signal_envelope_animation.gif"
ani.save(gif_path, writer=PillowWriter(fps=30))
