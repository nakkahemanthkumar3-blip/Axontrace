import librosa
import numpy as np
import os

def convert_to_wav(audio_path):
    """Convert any audio format to wav using pydub."""
    try:
        from pydub import AudioSegment
        ext = os.path.splitext(audio_path)[1].lower()
        wav_path = audio_path.replace(ext, '.wav')
        if ext == '.webm':
            audio = AudioSegment.from_file(audio_path, format='webm')
        elif ext == '.mp3':
            audio = AudioSegment.from_mp3(audio_path)
        elif ext == '.ogg':
            audio = AudioSegment.from_ogg(audio_path)
        elif ext == '.m4a':
            audio = AudioSegment.from_file(audio_path, format='m4a')
        else:
            return audio_path
        audio.export(wav_path, format='wav')
        print(f"[Audio] Converted {ext} → .wav")
        return wav_path
    except Exception as e:
        print(f"[Audio] Conversion failed: {e}")
        return audio_path

def analyze_audio(audio_path):
    converted_path = None
    try:
        ext = os.path.splitext(audio_path)[1].lower()
        if ext != '.wav':
            converted_path = convert_to_wav(audio_path)
            load_path = converted_path
        else:
            load_path = audio_path

        y, sr = librosa.load(load_path, sr=None, mono=True)
        print(f"[Audio] Loaded: {len(y)} samples at {sr}Hz")

        # ── Feature 1: MFCC ────────────────────────────────────────
        mfccs    = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_std = np.std(mfccs)
        print(f"[Audio] MFCC std: {mfcc_std:.3f}")

        # ── Feature 2: Spectral flatness ───────────────────────────
        flatness     = librosa.feature.spectral_flatness(y=y)
        avg_flatness = float(np.mean(flatness))
        print(f"[Audio] Spectral flatness: {avg_flatness:.4f}")

        # ── Feature 3: Zero crossing rate ──────────────────────────
        zcr     = librosa.feature.zero_crossing_rate(y)
        avg_zcr = float(np.mean(zcr))
        print(f"[Audio] Zero crossing rate: {avg_zcr:.4f}")

        # ── Feature 4: Spectral bandwidth ──────────────────────────
        bandwidth     = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        avg_bandwidth = float(np.mean(bandwidth))
        print(f"[Audio] Spectral bandwidth: {avg_bandwidth:.1f}")

        # ── Feature 5: Pitch consistency ───────────────────────────
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = pitches[magnitudes > np.median(magnitudes)]
        pitch_std    = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0
        print(f"[Audio] Pitch std: {pitch_std:.1f}")

        # ── Scoring ────────────────────────────────────────────────
        fake_score = 0.0
        notes      = {}

        # Flatness — TTS/AI voices have flat spectrum (> 0.05)
        # Lowered thresholds to catch more AI audio
        if avg_flatness > 0.06:
            fake_score += 0.40
            notes['flatness'] = "⚠ Unusually flat spectrum — possible synthetic voice"
        elif avg_flatness > 0.04:
            fake_score += 0.15
            notes['flatness'] = "⚠ Slightly flat spectrum — possible AI voice"
        else:
            notes['flatness'] = "✅ Natural frequency variation detected"

        # MFCC — TTS voices have very LOW std (robotic) or HIGH (unstable synthesis)
        if mfcc_std < 15:
            fake_score += 0.35
            notes['mfcc'] = "⚠ Unnaturally uniform vocal pattern — possible TTS"
        elif mfcc_std > 350:
            fake_score += 0.20
            notes['mfcc'] = "⚠ Unusual vocal pattern — possible voice cloning"
        elif mfcc_std > 100:
            fake_score += 0.10
            notes['mfcc'] = "⚠ Elevated vocal variation — slight synthetic signature"
        else:
            notes['mfcc'] = "✅ Natural vocal variation detected"

        # Pitch — TTS has very LOW std (monotone) or very HIGH (unstable)
        if pitch_std < 30:
            fake_score += 0.25
            notes['pitch'] = "⚠ Monotone pitch — possible voice synthesis"
        elif pitch_std > 1000:
            fake_score += 0.25
            notes['pitch'] = "⚠ Erratic pitch — possible AI voice cloning"
        elif pitch_std > 800:
            fake_score += 0.15
            notes['pitch'] = "⚠ Unstable pitch pattern detected"
        else:
            notes['pitch'] = "✅ Natural pitch variation detected"

        # ZCR — normal human speech: 0.02–0.15
        if avg_zcr > 0.18 or avg_zcr < 0.01:
            fake_score += 0.15
            notes['zcr'] = "⚠ Abnormal zero crossing rate — possible voice cloning"
        elif avg_zcr > 0.15:
            fake_score += 0.08
            notes['zcr'] = "⚠ Slightly elevated zero crossing rate"
        else:
            notes['zcr'] = "✅ Normal speech pattern detected"

        print(f"[Audio] Fake score: {fake_score:.3f}")

        # Lowered threshold from 0.50 to 0.35 for better fake detection
        result     = "FAKE" if fake_score >= 0.35 else "REAL"
        confidence = fake_score if result == "FAKE" else 1.0 - fake_score

        return {
            "result":     result,
            "confidence": round(confidence, 4),
            "percent":    f"{confidence * 100:.1f}%",
            "flatness":   notes['flatness'],
            "zcr":        notes['zcr'],
            "mfcc":       notes['mfcc'],
            "pitch":      notes['pitch'],
            "fake_score": round(fake_score, 4)
        }

    except Exception as e:
        print(f"[Audio] Error: {e}")
        return {
            "result":     "ERROR",
            "confidence": 0.0,
            "percent":    "0%",
            "flatness":   "Could not analyze",
            "zcr":        "Could not analyze",
            "mfcc":       "Could not analyze",
            "pitch":      "Could not analyze",
            "fake_score": 0.0
        }
    finally:
        if converted_path and converted_path != audio_path:
            try:
                os.remove(converted_path)
            except:
                pass