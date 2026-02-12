"""
Cross-Language Inference for Enhanced F5-TTS
=============================================

Пример использования:
  # Ref audio на английском, генерация на русском
  python infer_crosslang.py \
      --ref_audio ref_en.wav \
      --ref_text "Hello, this is a reference audio." \
      --gen_text "Привет, это тест генерации на русском языке." \
      --target_lang ru \
      --output output.wav

  # Автоопределение языков
  python infer_crosslang.py \
      --ref_audio ref_zh.wav \
      --gen_text "This is cross-language generation from Chinese to English." \
      --output output.wav

  # С контролем эмоций через reference (без ручного выбора)
  # Эмоция берётся автоматически из ref_audio
  python infer_crosslang.py \
      --ref_audio emotional_ref.wav \
      --gen_text "Этот текст будет произнесён с эмоцией reference аудио." \
      --emotion_cfg 2.0 \
      --output output.wav
"""

import os
import sys
import argparse
import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.emotion_extractor import EmotionExtractor
from model.speaker_encoder import SpeakerEncoder
from model.language_embedding import (
    LanguageDetector,
    build_multilingual_vocab,
    SUPPORTED_LANGUAGES,
)
from model.enhanced_dit import EnhancedDiT
from model.enhanced_cfm import EnhancedCFM


def parse_args():
    parser = argparse.ArgumentParser(description="Enhanced F5-TTS Inference")

    # Required
    parser.add_argument("--ref_audio", type=str, required=True, help="Path to reference audio")
    parser.add_argument("--gen_text", type=str, required=True, help="Text to generate")

    # Optional
    parser.add_argument("--ref_text", type=str, default="", help="Transcription of ref audio (auto-ASR if empty)")
    parser.add_argument("--target_lang", type=str, default=None, help="Target language code (auto-detect if None)")
    parser.add_argument("--ref_lang", type=str, default=None, help="Reference audio language (auto-detect if None)")
    parser.add_argument("--output", type=str, default="output.wav", help="Output path")

    # Model
    parser.add_argument("--ckpt", type=str, default=None, help="Enhanced F5-TTS checkpoint")
    parser.add_argument("--vocab", type=str, default=None, help="Vocab file path")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Generation params
    parser.add_argument("--nfe", type=int, default=32, help="Number of function evaluations")
    parser.add_argument("--cfg", type=float, default=2.0, help="Classifier-free guidance strength")
    parser.add_argument("--emotion_cfg", type=float, default=1.5, help="Emotion-specific CFG strength")
    parser.add_argument("--sway", type=float, default=-1.0, help="Sway sampling coefficient")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed factor")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")

    # Output
    parser.add_argument("--sample_rate", type=int, default=24000)

    return parser.parse_args()


class EnhancedF5TTS:
    """
    High-level API для Enhanced F5-TTS inference.

    Пример:
        tts = EnhancedF5TTS(ckpt_path="path/to/checkpoint.pt")

        # Cross-language: English ref → Russian gen
        audio = tts.generate(
            ref_audio="ref_en.wav",
            gen_text="Привет мир!",
            target_lang="ru",
        )
        torchaudio.save("output.wav", audio, 24000)
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        vocab_path: Optional[str] = None,
        device: str = "cuda",
        use_emotion: bool = True,
        use_speaker: bool = True,
        use_language: bool = True,
    ):
        self.device = device
        self.sample_rate = 24000

        # Language detector
        self.lang_detector = LanguageDetector()

        # Build vocab
        if vocab_path and os.path.exists(vocab_path):
            self.vocab_char_map, self.vocab_size = self._load_vocab(vocab_path)
        else:
            self.vocab_char_map, self.vocab_size = build_multilingual_vocab()

        # Build model
        self.model = self._build_model(
            use_emotion=use_emotion,
            use_speaker=use_speaker,
            use_language=use_language,
        )

        # Load checkpoint
        if ckpt_path and os.path.exists(ckpt_path):
            self._load_checkpoint(ckpt_path)

        self.model = self.model.to(device)
        self.model.eval()

    def _load_vocab(self, vocab_path: str):
        vocab_char_map = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                char = line.strip()
                if char:
                    vocab_char_map[char] = idx
        return vocab_char_map, len(vocab_char_map)

    def _build_model(self, use_emotion, use_speaker, use_language):
        # Emotion extractor
        emotion_extractor = None
        if use_emotion:
            emotion_extractor = EmotionExtractor(
                backbone="wav2vec2",
                emotion_dim=256,
                freeze_backbone=True,
            )

        # Speaker encoder
        speaker_encoder = None
        if use_speaker:
            speaker_encoder = SpeakerEncoder(
                backend="ecapa",
                speaker_dim=256,
                freeze_backbone=True,
            )

        # Transformer
        transformer = EnhancedDiT(
            text_num_embeds=self.vocab_size,
            mel_dim=100,
            text_dim=512,
            dim=1024,
            depth=22,
            heads=16,
            ff_mult=2,
            conv_layers=4,
            emotion_dim=256,
            speaker_dim=256,
            lang_dim=128,
            use_emotion=use_emotion,
            use_speaker=use_speaker,
            use_language=use_language,
        )

        # CFM
        model = EnhancedCFM(
            transformer=transformer,
            mel_spec_kwargs=dict(
                n_fft=1024,
                hop_length=256,
                win_length=1024,
                n_mel_channels=100,
                target_sample_rate=24000,
                mel_spec_type="vocos",
            ),
            vocab_char_map=self.vocab_char_map,
            emotion_extractor=emotion_extractor,
            speaker_encoder=speaker_encoder,
            use_emotion=use_emotion,
            use_speaker=use_speaker,
            use_language=use_language,
        )

        return model

    def _load_checkpoint(self, ckpt_path: str):
        print(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        elif "ema_model_state_dict" in ckpt:
            self.model.load_state_dict(ckpt["ema_model_state_dict"], strict=False)
        else:
            self.model.load_state_dict(ckpt, strict=False)

    def _encode_text(self, text: str) -> torch.Tensor:
        """Encode text to token IDs using vocab."""
        tokens = []
        for char in text.lower():
            if char in self.vocab_char_map:
                tokens.append(self.vocab_char_map[char])
            else:
                tokens.append(self.vocab_char_map.get("<unk>", 0))
        return torch.tensor(tokens, dtype=torch.long)

    def _load_audio(self, audio_path: str) -> torch.Tensor:
        """Load and preprocess audio."""
        audio, sr = torchaudio.load(audio_path)

        # Convert to mono
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        audio = audio.squeeze(0)

        # Resample to target
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            audio = resampler(audio)

        return audio

    def _audio_to_mel(self, audio: torch.Tensor) -> torch.Tensor:
        """Convert audio to mel spectrogram."""
        if self.model.mel_spec is not None:
            return self.model.mel_spec(audio.unsqueeze(0))  # [1, T', mel_dim]
        # Fallback
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            n_mels=100,
            power=1,
        )
        mel = mel_transform(audio.unsqueeze(0))
        mel = torch.log(mel.clamp(min=1e-5))
        return mel.squeeze(0).transpose(0, 1).unsqueeze(0)  # [1, T', mel_dim]

    @torch.no_grad()
    def generate(
        self,
        ref_audio: str,
        gen_text: str,
        ref_text: str = "",
        target_lang: Optional[str] = None,
        ref_lang: Optional[str] = None,
        nfe: int = 32,
        cfg_strength: float = 2.0,
        emotion_cfg_strength: float = 1.5,
        sway_coef: float = -1.0,
        speed: float = 1.0,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate speech with cross-language and auto-emotion support.

        Args:
            ref_audio: path to reference audio
            gen_text: text to synthesize
            ref_text: transcription of ref audio (optional, for ref mel conditioning)
            target_lang: target language code (auto-detect if None)
            ref_lang: reference audio language (auto-detect if None)
            nfe: number of ODE steps
            cfg_strength: classifier-free guidance strength
            emotion_cfg_strength: emotion-specific CFG
            sway_coef: sway sampling coefficient
            speed: speech speed factor
            seed: random seed

        Returns:
            audio: [1, T] generated waveform
        """
        device = self.device

        # ===== 1. Load reference audio =====
        ref_audio_wav = self._load_audio(ref_audio).to(device)
        ref_mel = self._audio_to_mel(ref_audio_wav).to(device)  # [1, T_ref, mel_dim]

        # ===== 2. Detect languages =====
        if target_lang is None:
            target_lang = self.lang_detector.detect(gen_text)
            print(f"  Auto-detected target language: {target_lang}")
        if ref_lang is None and ref_text:
            ref_lang = self.lang_detector.detect(ref_text)
            print(f"  Auto-detected reference language: {ref_lang}")

        lang_id = SUPPORTED_LANGUAGES.get(target_lang, 0)
        lang_ids = torch.tensor([lang_id], device=device)

        # ===== 3. Encode text =====
        # Combine ref_text + gen_text (F5-TTS infilling approach)
        full_text = ref_text + " " + gen_text if ref_text else gen_text
        text_tokens = self._encode_text(full_text).unsqueeze(0).to(device)

        # ===== 4. Compute target duration =====
        ref_frames = ref_mel.shape[1]
        # Estimate gen frames based on text length and speed
        chars_per_second = 15  # approximate
        gen_duration_sec = len(gen_text) / chars_per_second / speed
        gen_frames = int(gen_duration_sec * self.sample_rate / 256)

        total_frames = ref_frames + gen_frames

        # ===== 5. Create condition (ref mel + zeros for generation) =====
        cond = torch.zeros(1, total_frames, ref_mel.shape[-1], device=device)
        cond[:, :ref_frames] = ref_mel[:, :total_frames] if ref_frames <= total_frames else ref_mel[:, :total_frames]

        # ===== 6. Auto-extract emotion and speaker from ref audio =====
        ref_audio_batch = ref_audio_wav.unsqueeze(0)  # [1, T]

        # ===== 7. Generate! =====
        print(f"\n  Generating speech:")
        print(f"    Target language: {target_lang}")
        print(f"    Target duration: {gen_duration_sec:.1f}s ({gen_frames} frames)")
        print(f"    NFE: {nfe}, CFG: {cfg_strength}, Emotion CFG: {emotion_cfg_strength}")

        generated_mel = self.model.sample(
            cond=cond,
            text=text_tokens,
            duration=total_frames,
            ref_audio=ref_audio_batch,
            lang_ids=lang_ids,
            nfe=nfe,
            cfg_strength=cfg_strength,
            emotion_cfg_strength=emotion_cfg_strength,
            sway_coef=sway_coef,
            seed=seed,
        )  # [1, T, mel_dim]

        # ===== 8. Extract only generated part (skip ref portion) =====
        gen_mel = generated_mel[:, ref_frames:]

        # ===== 9. Vocoder (mel → waveform) =====
        audio = self._mel_to_audio(gen_mel)

        return audio

    def _mel_to_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Convert mel spectrogram back to waveform using vocoder.

        В реальной интеграции используется Vocos или BigVGAN.
        """
        try:
            # Попробуем Vocos
            from vocos import Vocos

            vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz")
            vocoder = vocoder.to(mel.device)
            # Vocos ожидает [B, mel_dim, T]
            mel_for_vocos = mel.transpose(1, 2)
            audio = vocoder.decode(mel_for_vocos)
            return audio

        except ImportError:
            # Fallback: Griffin-Lim
            print("  [Warning] Vocos not found, using Griffin-Lim (lower quality)")
            return self._griffin_lim(mel)

    def _griffin_lim(self, mel: torch.Tensor) -> torch.Tensor:
        """Simple Griffin-Lim fallback."""
        # Это очень упрощённая версия — в продакшене используйте Vocos
        mel_spec = mel.squeeze(0).transpose(0, 1).exp()  # [mel_dim, T]
        inv_mel = torchaudio.transforms.InverseMelScale(
            n_stft=513, n_mels=100, sample_rate=24000
        ).to(mel.device)
        spec = inv_mel(mel_spec.unsqueeze(0))
        gl = torchaudio.transforms.GriffinLim(
            n_fft=1024, hop_length=256, win_length=1024, power=1
        ).to(mel.device)
        audio = gl(spec)
        return audio


def main():
    args = parse_args()

    print("=" * 60)
    print("Enhanced F5-TTS — Cross-Language Inference")
    print("=" * 60)

    # Initialize
    tts = EnhancedF5TTS(
        ckpt_path=args.ckpt,
        vocab_path=args.vocab,
        device=args.device,
    )

    # Generate
    audio = tts.generate(
        ref_audio=args.ref_audio,
        gen_text=args.gen_text,
        ref_text=args.ref_text,
        target_lang=args.target_lang,
        nfe=args.nfe,
        cfg_strength=args.cfg,
        emotion_cfg_strength=args.emotion_cfg,
        sway_coef=args.sway,
        speed=args.speed,
        seed=args.seed,
    )

    # Save
    torchaudio.save(args.output, audio.cpu(), args.sample_rate)
    print(f"\n  Saved: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
