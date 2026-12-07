#!/usr/bin/env python3
"""Astral Age Sprint — original synth-pad score generator (100% synthesized).

60 s stereo 44.1 kHz: slow New Age pad chords (Am9 - Fmaj7 - Cmaj7 - G6),
a soft pentatonic pluck arpeggio, and a high shimmer. No samples, no loops
from anywhere else: every sample is computed here from sine oscillators.

Usage: python3 audio.py  -> audio.wav (60 s, 16-bit stereo)
"""
import numpy as np

SR = 44100
DUR = 60.0
N = int(SR * DUR)
t = np.arange(N) / SR

# Chord progression: one chord per 15 s (Am9, Fmaj7, Cmaj7, G6).
# Frequencies in Hz (A2 = 110).
CHORDS = [
    [110.00, 164.81, 196.00, 246.94, 293.66],   # Am9:  A2 E3 G3 B3 D4
    [87.31, 174.61, 220.00, 261.63, 329.63],    # Fmaj7: F2 F3 A3 C4 E4
    [130.81, 196.00, 246.94, 293.66, 329.63],   # Cmaj7: C3 G3 B3 D4 E4
    [98.00, 196.00, 246.94, 293.66, 369.99],    # G6:   G2 G3 B3 D4 F#4
]


def pad_voice(freq, amp, detune_cents=6):
    """Two detuned sines + a soft octave shimmer, slow attack/release."""
    out = np.zeros(N)
    for k, chord in enumerate(CHORDS):
        start = int(k * 15 * SR)
        end = min(N, int((k + 1) * 15 * SR))
        seg = np.arange(end - start) / SR
        env = np.minimum(1.0, seg / 2.5) * np.minimum(1.0, (end - start) / SR - seg) ** 0.5
        env = np.clip(env, 0, 1)
        for f in chord:
            for det in (-detune_cents, detune_cents):
                ff = f * 2 ** (det / 1200.0)
                out[start:end] += amp * np.sin(2 * np.pi * ff * (t[start:end] - k * 15)) * env
            out[start:end] += amp * 0.25 * np.sin(2 * np.pi * f * 2 * (t[start:end] - k * 15)) * env
    return out


def pluck_melody():
    """Pentatonic plucks, one note every 0.75 s, exponential decay."""
    scale = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
    rng = np.random.default_rng(777)
    # fixed melodic contour (deterministic): rises, falls, resolves
    contour = [0, 2, 4, 3, 5, 4, 2, 1, 2, 4, 6, 5, 3, 2, 1, 0,
               1, 3, 5, 4, 6, 5, 3, 4, 2, 3, 1, 2, 0, 1, 2, 0,
               0, 2, 4, 3, 5, 6, 5, 4, 3, 2, 4, 5, 3, 2, 1, 2,
               1, 0, 2, 3, 4, 2, 1, 0, 1, 2, 3, 1, 0, 2, 1, 0]
    out = np.zeros(N)
    step = 0.75
    for i, deg in enumerate(contour):
        start = int(i * step * 2 * SR)  # one note per 1.5 s
        if start >= N:
            break
        f = scale[deg]
        length = int(1.4 * SR)
        end = min(N, start + length)
        tt = np.arange(end - start) / SR
        env = np.exp(-3.0 * tt)
        out[start:end] += 0.22 * np.sin(2 * np.pi * f * tt) * env
        out[start:end] += 0.08 * np.sin(2 * np.pi * f * 2 * tt) * env
    return out


def shimmer():
    """Very soft high sine shimmer, slow LFO on amplitude."""
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t)
    return 0.03 * lfo * np.sin(2 * np.pi * 1760.0 * t + 0.4 * np.sin(2 * np.pi * 0.11 * t))


def main():
    mix = pad_voice(None, 0.055) + pluck_melody() + shimmer()
    # gentle fade in/out over the whole 60 s
    fade = np.minimum(1.0, t / 1.5) * np.minimum(1.0, (DUR - t) / 2.0)
    mix = mix * np.clip(fade, 0, 1)
    # normalize to -3 dBFS peak, stereo (right channel slightly delayed shimmer)
    peak = np.max(np.abs(mix))
    mix = mix / peak * 0.7
    stereo = np.stack([mix, np.roll(mix, 220)], axis=1)  # ~5 ms Haas width
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    try:
        from scipy.io import wavfile
        wavfile.write("audio.wav", SR, pcm)
    except ImportError:
        import wave, struct
        with wave.open("audio.wav", "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
    print("wrote audio.wav (%.1f s)" % (len(pcm) / SR))


if __name__ == "__main__":
    main()
