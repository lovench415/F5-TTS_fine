"""
Speaker Encoder for F5-TTS Enhanced
====================================
Дополнительный speaker embedding помимо mel-conditioned generation.

Оригинальный F5-TTS использует только mel-spectrogram reference audio как condition.
Мы добавляем explicit speaker embedding для:
- Более стабильного голосового клонирования
- Лучшей работы при cross-language generation (где просодия ref != gen)
- Disentanglement голоса от эмоций и языка
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from typing import Optional, Tuple


class SpeakerEncoder(nn.Module):
    """
    Извлекает speaker embedding из reference audio.

    Поддерживает несколько backend'ов:
    - "ecapa": ECAPA-TDNN из SpeechBrain (state-of-the-art speaker verification)
    - "resemblyzer": GE2E-based encoder
    - "wavlm": WavLM-based speaker features

    Speaker embedding отделён от emotion embedding —
    это позволяет менять эмоцию, сохраняя голос.
    """

    def __init__(
        self,
        backend: str = "ecapa",  # "ecapa" | "resemblyzer" | "wavlm"
        speaker_dim: int = 256,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.speaker_dim = speaker_dim
        self.backend_name = backend

        if backend == "ecapa":
            self._init_ecapa(freeze_backbone)
            backbone_dim = 192  # ECAPA-TDNN output dim
        elif backend == "resemblyzer":
            self._init_resemblyzer(freeze_backbone)
            backbone_dim = 256
        elif backend == "wavlm":
            self._init_wavlm(freeze_backbone)
            backbone_dim = 768
        else:
            raise ValueError(f"Unknown speaker encoder backend: {backend}")

        # Projection to common speaker embedding space
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, speaker_dim),
            nn.LayerNorm(speaker_dim),
        )

    def _init_ecapa(self, freeze: bool):
        """
        ECAPA-TDNN через SpeechBrain.
        Если SpeechBrain недоступен — fallback на простой CNN.
        """
        try:
            from speechbrain.inference.speaker import EncoderClassifier

            self.backbone = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="/tmp/speechbrain_ecapa",
            )
            self._ecapa_via_speechbrain = True
        except (ImportError, Exception):
            print("[SpeakerEncoder] SpeechBrain не найден, используем fallback TDNN")
            self._ecapa_via_speechbrain = False
            self.backbone = SimpleTDNN(input_dim=80, output_dim=192)

        if freeze and not self._ecapa_via_speechbrain:
            # SpeechBrain модели управляют freeze сами
            for param in self.backbone.parameters():
                param.requires_grad = False

    def _init_resemblyzer(self, freeze: bool):
        """GE2E encoder (Resemblyzer)."""
        try:
            from resemblyzer import VoiceEncoder

            self.backbone = VoiceEncoder(device="cpu")  # Перенесём на GPU позже
            self._resemblyzer_native = True
        except ImportError:
            print("[SpeakerEncoder] Resemblyzer не найден, используем fallback")
            self._resemblyzer_native = False
            self.backbone = SimpleTDNN(input_dim=80, output_dim=256)

    def _init_wavlm(self, freeze: bool):
        """WavLM-based speaker features."""
        try:
            from transformers import WavLMModel

            self.backbone = WavLMModel.from_pretrained("microsoft/wavlm-base-sv")
            self._wavlm_native = True
        except ImportError:
            print("[SpeakerEncoder] WavLM не найден, используем fallback")
            self._wavlm_native = False
            self.backbone = SimpleTDNN(input_dim=80, output_dim=768)

        if freeze and hasattr(self.backbone, "parameters"):
            for param in self.backbone.parameters():
                param.requires_grad = False

    def _extract_raw(self, audio: torch.Tensor, sr: int = 24000) -> torch.Tensor:
        """
        Извлечение raw speaker features из backbone.

        Args:
            audio: [B, T] waveform at `sr` Hz
        Returns:
            features: [B, backbone_dim]
        """
        if self.backend_name == "ecapa":
            if self._ecapa_via_speechbrain:
                # SpeechBrain ожидает 16kHz
                if sr != 16000:
                    resampler = torchaudio.transforms.Resample(sr, 16000).to(audio.device)
                    audio = resampler(audio)
                embeddings = self.backbone.encode_batch(audio)
                return embeddings.squeeze(1)  # [B, 192]
            else:
                mel = self._compute_mel(audio, sr)
                return self.backbone(mel)

        elif self.backend_name == "resemblyzer":
            if self._resemblyzer_native:
                # Resemblyzer работает с numpy, по одному
                import numpy as np

                embeddings = []
                for i in range(audio.shape[0]):
                    wav_np = audio[i].cpu().numpy()
                    if sr != 16000:
                        wav_np = torchaudio.functional.resample(
                            torch.from_numpy(wav_np), sr, 16000
                        ).numpy()
                    emb = self.backbone.embed_utterance(wav_np)
                    embeddings.append(torch.from_numpy(emb))
                return torch.stack(embeddings).to(audio.device)
            else:
                mel = self._compute_mel(audio, sr)
                return self.backbone(mel)

        elif self.backend_name == "wavlm":
            if self._wavlm_native:
                if sr != 16000:
                    resampler = torchaudio.transforms.Resample(sr, 16000).to(audio.device)
                    audio = resampler(audio)
                outputs = self.backbone(audio)
                # Mean pooling over time
                return outputs.last_hidden_state.mean(dim=1)  # [B, 768]
            else:
                mel = self._compute_mel(audio, sr)
                return self.backbone(mel)

    def _compute_mel(self, audio: torch.Tensor, sr: int) -> torch.Tensor:
        """Compute mel-spectrogram for fallback models."""
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=1024,
            hop_length=256,
            n_mels=80,
        ).to(audio.device)
        mel = mel_transform(audio)  # [B, 80, T]
        mel = torch.log(mel.clamp(min=1e-5))
        return mel

    def forward(self, audio: torch.Tensor, sr: int = 24000) -> torch.Tensor:
        """
        Args:
            audio: [B, T] raw waveform
            sr: sample rate

        Returns:
            speaker_embed: [B, speaker_dim]
        """
        raw_features = self._extract_raw(audio, sr)
        speaker_embed = self.projection(raw_features)
        return speaker_embed

    @torch.no_grad()
    def encode(self, audio: torch.Tensor, sr: int = 24000) -> torch.Tensor:
        """Inference-only encoding."""
        self.eval()
        return self.forward(audio, sr)


class SimpleTDNN(nn.Module):
    """
    Простой TDNN fallback для случаев, когда SpeechBrain/WavLM недоступны.
    Работает на mel-spectrogram.
    """

    def __init__(self, input_dim: int = 80, output_dim: int = 192):
        super().__init__()
        self.layers = nn.Sequential(
            # Frame-level
            nn.Conv1d(input_dim, 512, kernel_size=5, dilation=1, padding=2),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 512, kernel_size=3, dilation=2, padding=2),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 512, kernel_size=3, dilation=3, padding=3),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 512, kernel_size=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, 1500, kernel_size=1),
            nn.BatchNorm1d(1500),
            nn.ReLU(),
        )

        # Statistics pooling
        self.fc = nn.Sequential(
            nn.Linear(3000, 512),  # mean + std concat
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: [B, n_mels, T] log-mel spectrogram
        Returns:
            embedding: [B, output_dim]
        """
        x = self.layers(mel)  # [B, 1500, T]

        # Statistics pooling
        mean = x.mean(dim=2)
        std = x.std(dim=2)
        x = torch.cat([mean, std], dim=1)  # [B, 3000]

        return self.fc(x)  # [B, output_dim]


class SpeakerConsistencyLoss(nn.Module):
    """
    Loss для обеспечения сохранения голосовых характеристик.
    """

    def __init__(self, speaker_encoder: SpeakerEncoder):
        super().__init__()
        self.speaker_encoder = speaker_encoder
        for param in self.speaker_encoder.parameters():
            param.requires_grad = False

    def forward(self, ref_audio: torch.Tensor, gen_audio: torch.Tensor, sr: int = 24000) -> torch.Tensor:
        ref_spk = self.speaker_encoder.encode(ref_audio, sr)
        gen_spk = self.speaker_encoder.encode(gen_audio, sr)
        cos_sim = F.cosine_similarity(ref_spk, gen_spk, dim=-1)
        return (1 - cos_sim).mean()
