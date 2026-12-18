"""Spectrogram and spectral features with a hand-built DFT.

A synthetic signal sweeps from a low tone to a high tone.
Each short frame is windowed and transformed with the discrete
Fourier transform, then summarised by its dominant frequency,
spectral centroid, bandwidth and 85 percent rolloff point.
"""

import math


def sine_wave(frequency, duration, sample_rate, amplitude=1.0, phase=0.0):
    """Generate a pure sine tone."""
    samples = int(duration * sample_rate)
    return [amplitude * math.sin(2 * math.pi * frequency * i / sample_rate
                                 + phase)
            for i in range(samples)]


def chirp(start_hz, end_hz, duration, sample_rate):
    """Frequency sweep from start_hz to end_hz over the duration."""
    samples = int(duration * sample_rate)
    signal, phase = [], 0.0
    for i in range(samples):
        fraction = i / samples
        frequency = start_hz + (end_hz - start_hz) * fraction
        phase += 2 * math.pi * frequency / sample_rate
        signal.append(math.sin(phase))
    return signal


def hann_window(frame):
    """Apply a Hann window to reduce spectral leakage."""
    n = len(frame)
    return [value * 0.5 * (1 - math.cos(2 * math.pi * i / (n - 1)))
            for i, value in enumerate(frame)]


def dft_magnitudes(frame):
    """Magnitude spectrum of a frame via the discrete Fourier transform."""
    n = len(frame)
    magnitudes = []
    for k in range(n // 2):
        real = sum(frame[t] * math.cos(2 * math.pi * k * t / n)
                   for t in range(n))
        imag = -sum(frame[t] * math.sin(2 * math.pi * k * t / n)
                    for t in range(n))
        magnitudes.append(math.hypot(real, imag))
    return magnitudes


def spectral_features(magnitudes, sample_rate, frame_size):
    """Dominant frequency, centroid, bandwidth and rolloff in Hz."""
    bin_hz = sample_rate / frame_size
    total = sum(magnitudes) or 1.0
    dominant_bin = max(range(len(magnitudes)), key=lambda k: magnitudes[k])
    centroid = sum(k * bin_hz * m for k, m in enumerate(magnitudes)) / total
    variance = sum(m * (k * bin_hz - centroid) ** 2
                   for k, m in enumerate(magnitudes)) / total
    cumulative, rolloff = 0.0, 0.0
    for k, magnitude in enumerate(magnitudes):
        cumulative += magnitude
        if cumulative >= 0.85 * total:
            rolloff = k * bin_hz
            break
    return {"dominant_hz": dominant_bin * bin_hz,
            "centroid_hz": centroid,
            "bandwidth_hz": math.sqrt(variance),
            "rolloff_hz": rolloff}


def spectrogram(signal, sample_rate, frame_size=256, hop=128):
    """Split a signal into overlapping frames and analyse each."""
    frames = []
    for start in range(0, len(signal) - frame_size + 1, hop):
        frame = hann_window(signal[start:start + frame_size])
        magnitudes = dft_magnitudes(frame)
        features = spectral_features(magnitudes, sample_rate, frame_size)
        features["time_s"] = start / sample_rate
        frames.append(features)
    return frames


def main():
    sample_rate = 8000
    signal = chirp(200, 1600, duration=1.0, sample_rate=sample_rate)
    # Add a quiet constant hum underneath the sweep.
    hum = sine_wave(100, 1.0, sample_rate, amplitude=0.25)
    signal = [a + b for a, b in zip(signal, hum)]
    frames = spectrogram(signal, sample_rate)
    print("Audio Spectrogram Feature Extractor")
    print("=" * 40)
    print(f"{len(frames)} frames analysed from a 200->1600 Hz chirp + 100 Hz hum")
    print(f"\n{'time':>6s} {'dominant':>9s} {'centroid':>9s} "
          f"{'bandwidth':>10s} {'rolloff':>8s}")
    for frame in frames[::8]:
        print(f"{frame['time_s']:5.2f}s {frame['dominant_hz']:8.0f}Hz "
              f"{frame['centroid_hz']:8.0f}Hz {frame['bandwidth_hz']:9.0f}Hz "
              f"{frame['rolloff_hz']:7.0f}Hz")


if __name__ == "__main__":
    main()
