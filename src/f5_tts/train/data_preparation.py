"""
Data Preparation for Enhanced F5-TTS
=====================================

Подготовка мультиязычных данных с эмоциональными аннотациями.

Поддерживаемые датасеты:
1. Emilia (95K hours, zh+en) — основной
2. LibriTTS (585 hours, en) — quality English
3. Common Voice (multi-lang) — cross-language diversity
4. ESD (Emotional Speech Database) — emotion labels
5. RAVDESS — emotion labels (en)
6. Custom datasets

Формат выходных данных (совместим с F5-TTS):
  data_dir/
  ├── metadata.csv   # audio_path | text | duration | language | emotion
  ├── audio/
  │   ├── 0001.wav
  │   ├── 0002.wav
  │   └── ...
  └── vocab.txt      # multilingual vocabulary
"""

import os
import csv
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

# Language detection
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from model.language_embedding import LanguageDetector, save_multilingual_vocab


@dataclass
class AudioSample:
    """Один аудио-семпл."""
    audio_path: str
    text: str
    duration: float  # seconds
    language: str  # "en", "zh", "ru", etc.
    emotion: str = "neutral"  # "neutral", "happy", "sad", "angry", "surprise", "fear", "disgust"
    speaker_id: str = ""


class DatasetProcessor:
    """Базовый процессор датасета."""

    def __init__(self, data_dir: str, target_sr: int = 24000, max_duration: float = 30.0):
        self.data_dir = Path(data_dir)
        self.target_sr = target_sr
        self.max_duration = max_duration
        self.lang_detector = LanguageDetector()

    def process(self) -> List[AudioSample]:
        raise NotImplementedError


class EmiliaProcessor(DatasetProcessor):
    """
    Процессор для Emilia dataset.
    Emilia: 95K hours, Chinese + English.
    """

    def process(self) -> List[AudioSample]:
        samples = []
        metadata_path = self.data_dir / "metadata.json"

        if not metadata_path.exists():
            # Try alternative formats
            for fmt in ["metadata.csv", "metadata.jsonl"]:
                alt_path = self.data_dir / fmt
                if alt_path.exists():
                    return self._process_alt(alt_path, fmt)

            print(f"[Emilia] No metadata found in {self.data_dir}")
            return samples

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        for item in metadata:
            audio_path = str(self.data_dir / item.get("audio", item.get("path", "")))
            text = item.get("text", item.get("transcript", ""))
            duration = item.get("duration", 0)
            language = item.get("language", self.lang_detector.detect(text))

            if duration > self.max_duration or duration < 0.5:
                continue
            if not text.strip():
                continue

            samples.append(AudioSample(
                audio_path=audio_path,
                text=text,
                duration=duration,
                language=language,
                emotion="neutral",
                speaker_id=item.get("speaker", ""),
            ))

        print(f"[Emilia] Loaded {len(samples)} samples from {self.data_dir}")
        return samples

    def _process_alt(self, path, fmt):
        samples = []
        if fmt == "metadata.csv":
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter="|")
                for row in reader:
                    samples.append(AudioSample(
                        audio_path=str(self.data_dir / row.get("audio", "")),
                        text=row.get("text", ""),
                        duration=float(row.get("duration", 0)),
                        language=row.get("language", "en"),
                    ))
        return samples


class ESDProcessor(DatasetProcessor):
    """
    Процессор для ESD (Emotional Speech Database).
    ESD: 350 speakers, 5 emotions (Neutral, Happy, Sad, Angry, Surprise).
    """

    EMOTION_MAP = {
        "Neutral": "neutral",
        "Happy": "happy",
        "Sad": "sad",
        "Angry": "angry",
        "Surprise": "surprise",
    }

    def process(self) -> List[AudioSample]:
        samples = []

        for speaker_dir in sorted(self.data_dir.iterdir()):
            if not speaker_dir.is_dir():
                continue

            speaker_id = speaker_dir.name

            for emotion_dir in sorted(speaker_dir.iterdir()):
                if not emotion_dir.is_dir():
                    continue

                emotion_name = emotion_dir.name
                emotion = self.EMOTION_MAP.get(emotion_name, "neutral")

                # Look for transcription file
                transcript_file = emotion_dir / "transcript.txt"
                transcripts = {}
                if transcript_file.exists():
                    with open(transcript_file, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split("|")
                            if len(parts) >= 2:
                                transcripts[parts[0]] = parts[1]

                for wav_file in sorted(emotion_dir.glob("*.wav")):
                    wav_name = wav_file.stem
                    text = transcripts.get(wav_name, "")

                    if not text:
                        continue

                    # Detect language
                    language = self.lang_detector.detect(text)

                    samples.append(AudioSample(
                        audio_path=str(wav_file),
                        text=text,
                        duration=0,  # will be computed later
                        language=language,
                        emotion=emotion,
                        speaker_id=speaker_id,
                    ))

        print(f"[ESD] Loaded {len(samples)} samples from {self.data_dir}")
        return samples


class CommonVoiceProcessor(DatasetProcessor):
    """
    Процессор для Mozilla Common Voice.
    Мультиязычный датасет с волонтёрскими записями.
    """

    def process(self) -> List[AudioSample]:
        samples = []

        # Common Voice structure: {lang}/clips/ + validated.tsv
        for lang_dir in sorted(self.data_dir.iterdir()):
            if not lang_dir.is_dir():
                continue

            lang_code = lang_dir.name
            tsv_path = lang_dir / "validated.tsv"
            clips_dir = lang_dir / "clips"

            if not tsv_path.exists():
                continue

            with open(tsv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    audio_file = clips_dir / row.get("path", "")
                    text = row.get("sentence", "")

                    if not audio_file.exists() or not text.strip():
                        continue

                    samples.append(AudioSample(
                        audio_path=str(audio_file),
                        text=text,
                        duration=0,
                        language=lang_code,
                        emotion="neutral",
                        speaker_id=row.get("client_id", ""),
                    ))

        print(f"[CommonVoice] Loaded {len(samples)} samples from {self.data_dir}")
        return samples


class RAVDESSProcessor(DatasetProcessor):
    """
    Процессор для RAVDESS dataset.
    24 actors, 8 emotions, English.
    """

    EMOTION_MAP = {
        "01": "neutral",
        "02": "neutral",  # calm → neutral
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fear",
        "07": "disgust",
        "08": "surprise",
    }

    # RAVDESS statements
    STATEMENTS = {
        "01": "Kids are talking by the door.",
        "02": "Dogs are sitting by the door.",
    }

    def process(self) -> List[AudioSample]:
        samples = []

        for wav_file in sorted(self.data_dir.rglob("*.wav")):
            # RAVDESS filename format: MM-VV-EE-II-SS-RR-AA.wav
            parts = wav_file.stem.split("-")
            if len(parts) < 7:
                continue

            emotion_code = parts[2]
            statement_code = parts[4]
            actor_id = parts[6]

            emotion = self.EMOTION_MAP.get(emotion_code, "neutral")
            text = self.STATEMENTS.get(statement_code, "")

            if not text:
                continue

            samples.append(AudioSample(
                audio_path=str(wav_file),
                text=text,
                duration=0,
                language="en",
                emotion=emotion,
                speaker_id=f"ravdess_{actor_id}",
            ))

        print(f"[RAVDESS] Loaded {len(samples)} samples from {self.data_dir}")
        return samples


def compute_durations(samples: List[AudioSample], target_sr: int = 24000) -> List[AudioSample]:
    """Вычисляет длительности для семплов, у которых duration=0."""
    import torchaudio

    updated = []
    for i, s in enumerate(samples):
        if s.duration <= 0:
            try:
                info = torchaudio.info(s.audio_path)
                s.duration = info.num_frames / info.sample_rate
            except Exception:
                s.duration = 0
                continue

        if 0.5 <= s.duration <= 30.0:
            updated.append(s)

        if (i + 1) % 10000 == 0:
            print(f"  Processed {i+1}/{len(samples)} samples...")

    return updated


def save_metadata(samples: List[AudioSample], output_dir: str):
    """Сохраняет metadata.csv в формате F5-TTS."""
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "metadata.csv")

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerow(["audio_path", "text", "duration", "language", "emotion", "speaker_id"])
        for s in samples:
            writer.writerow([s.audio_path, s.text, f"{s.duration:.2f}", s.language, s.emotion, s.speaker_id])

    print(f"\nSaved metadata: {output_path}")
    print(f"  Total samples: {len(samples)}")

    # Statistics
    langs = {}
    emotions = {}
    for s in samples:
        langs[s.language] = langs.get(s.language, 0) + 1
        emotions[s.emotion] = emotions.get(s.emotion, 0) + 1

    print(f"  Languages: {dict(sorted(langs.items(), key=lambda x: -x[1]))}")
    print(f"  Emotions: {dict(sorted(emotions.items(), key=lambda x: -x[1]))}")
    total_hours = sum(s.duration for s in samples) / 3600
    print(f"  Total duration: {total_hours:.1f} hours")


def main():
    parser = argparse.ArgumentParser(description="Prepare multilingual + emotion data")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--emilia_dir", type=str, default=None)
    parser.add_argument("--esd_dir", type=str, default=None)
    parser.add_argument("--common_voice_dir", type=str, default=None)
    parser.add_argument("--ravdess_dir", type=str, default=None)
    parser.add_argument("--libritts_dir", type=str, default=None)
    parser.add_argument("--compute_duration", action="store_true", default=True)
    args = parser.parse_args()

    all_samples = []

    # Process each dataset
    if args.emilia_dir:
        proc = EmiliaProcessor(args.emilia_dir)
        all_samples.extend(proc.process())

    if args.esd_dir:
        proc = ESDProcessor(args.esd_dir)
        all_samples.extend(proc.process())

    if args.common_voice_dir:
        proc = CommonVoiceProcessor(args.common_voice_dir)
        all_samples.extend(proc.process())

    if args.ravdess_dir:
        proc = RAVDESSProcessor(args.ravdess_dir)
        all_samples.extend(proc.process())

    if not all_samples:
        print("No samples found! Please specify at least one dataset directory.")
        return

    # Compute durations
    if args.compute_duration:
        print("\nComputing audio durations...")
        all_samples = compute_durations(all_samples)

    # Save metadata
    save_metadata(all_samples, args.output_dir)

    # Save multilingual vocab
    languages = list(set(s.language for s in all_samples))
    vocab_path = os.path.join(args.output_dir, "vocab_multilingual.txt")
    save_multilingual_vocab(vocab_path, languages)


if __name__ == "__main__":
    main()
