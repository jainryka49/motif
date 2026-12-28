import librosa
import numpy as np


def analyze_audio(file_path, target_bpm=None):
    """
    Analyzes a practice recording and returns tempo, rhythm stability,
    pitch stability, and RMS volume dynamics.
    """
    # load audio file 
    y, sr = librosa.load(file_path, sr=22050, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    # tempo (BPM) & beat tracking
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    detected_bpm = float(np.asarray(tempo).item())
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # rhythm stability 
    if len(beat_times) > 1:
        inter_beat_intervals = np.diff(beat_times)
        rhythm_variance = float(np.std(inter_beat_intervals))
        instant_bpms = (60.0 / np.clip(inter_beat_intervals, 1e-6, None)).tolist()
    else:
        rhythm_variance = 0.0
        instant_bpms = []

    # pitch tracking using pYIN
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("A0"),
        fmax=librosa.note_to_hz("C8"), 
        sr=sr,
        frame_length=2048,
    )
    valid_pitches = f0[~np.isnan(f0)]
    pitch_std_hz = float(np.std(valid_pitches)) if len(valid_pitches) > 0 else 0.0
    avg_pitch_hz = float(np.mean(valid_pitches)) if len(valid_pitches) > 0 else 0.0

    # volume dynamics (RMS energy)
    rms = librosa.feature.rms(y=y)[0]
    avg_rms = float(np.mean(rms))
    dynamic_range_rms = float(np.max(rms) - np.min(rms))

    # quick target tempo difference
    bpm_diff = None
    if target_bpm is not None:
        bpm_diff = round(detected_bpm - float(target_bpm), 1)

    return {
        "duration_sec": round(duration, 2),
        "detected_bpm": round(detected_bpm, 1),
        "bpm_diff": bpm_diff,
        "rhythm_variance_sec": round(rhythm_variance, 4),
        "avg_pitch_hz": round(avg_pitch_hz, 2),
        "pitch_std_hz": round(pitch_std_hz, 2),
        "avg_rms": round(avg_rms, 4),
        "dynamic_range_rms": round(dynamic_range_rms, 4),
        "beat_times": beat_times.tolist(),
        "instant_bpms": instant_bpms,
        "rms_curve": rms.tolist(),
    }


if __name__ == "__main__":
    # quick terminal test — change the filename to match one of your clips
    sample_file = "test_audio/uneven.wav"
    result = analyze_audio(sample_file, target_bpm=80)

    print("=== Audio Analysis Summary ===")
    for key in [
        "duration_sec",
        "detected_bpm",
        "bpm_diff",
        "rhythm_variance_sec",
        "avg_pitch_hz",
        "pitch_std_hz",
        "avg_rms",
        "dynamic_range_rms",
    ]:
        print(f"{key}: {result[key]}")