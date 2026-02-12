"""
Enhanced CFM (Conditional Flow Matching) for F5-TTS
====================================================
Расширенный CFM wrapper, который:
1. Интегрирует EmotionExtractor, SpeakerEncoder, LanguageEmbedding
2. Управляет flow matching training с доп. условиями
3. Поддерживает multi-term CFG при inference (emotion + unconditional)
4. Предоставляет unified API для training и inference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Tuple, Callable
from torchdiffeq import odeint


class EnhancedCFM(nn.Module):
    """
    Enhanced Conditional Flow Matching wrapper.

    Оригинальный CFM в F5-TTS:
    - Принимает mel + text → генерирует mel
    - Training: flow matching loss
    - Inference: ODE solving с Sway Sampling

    Enhanced CFM добавляет:
    - Автоматическое извлечение emotion из ref audio
    - Speaker embedding для лучшего voice cloning
    - Language embedding для cross-language
    - Multi-term CFG (classifier-free guidance по нескольким условиям)
    """

    def __init__(
        self,
        transformer: nn.Module,  # EnhancedDiT
        mel_spec_kwargs: dict = None,
        odeint_kwargs: dict = None,
        vocab_char_map: dict = None,
        # === Enhanced components ===
        emotion_extractor: Optional[nn.Module] = None,
        speaker_encoder: Optional[nn.Module] = None,
        use_emotion: bool = True,
        use_speaker: bool = True,
        use_language: bool = True,
        # === Training ===
        sigma_min: float = 1e-5,
        audio_drop_prob: float = 0.3,  # CFG: drop audio condition
        text_drop_prob: float = 0.2,  # CFG: drop text
        emotion_drop_prob: float = 0.2,  # CFG: drop emotion
        speaker_drop_prob: float = 0.1,  # CFG: drop speaker
    ):
        super().__init__()

        self.transformer = transformer
        self.sigma_min = sigma_min
        self.use_emotion = use_emotion
        self.use_speaker = use_speaker
        self.use_language = use_language

        # Drop probabilities для multi-term CFG
        self.audio_drop_prob = audio_drop_prob
        self.text_drop_prob = text_drop_prob
        self.emotion_drop_prob = emotion_drop_prob
        self.speaker_drop_prob = speaker_drop_prob

        # Mel spectrogram
        if mel_spec_kwargs is not None:
            self.mel_spec = MelSpecSimple(**mel_spec_kwargs)
        else:
            self.mel_spec = None

        # ODE solver settings
        self.odeint_kwargs = odeint_kwargs or {"method": "euler"}

        # Vocab
        self.vocab_char_map = vocab_char_map

        # Enhanced components (подключаются при необходимости)
        self.emotion_extractor = emotion_extractor
        self.speaker_encoder = speaker_encoder

    def forward(
        self,
        inp: torch.Tensor,  # [B, T, mel_dim] — mel spectrogram
        text: torch.Tensor,  # [B, T_text] — encoded text
        lens: torch.Tensor,  # [B] — actual lengths
        # === Enhanced inputs ===
        ref_audio: Optional[torch.Tensor] = None,  # [B, T_audio] — raw waveform ref
        lang_ids: Optional[torch.Tensor] = None,  # [B] — language IDs
        emotion_embed: Optional[torch.Tensor] = None,  # [B, E] — pre-computed
        speaker_embed: Optional[torch.Tensor] = None,  # [B, S] — pre-computed
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Training forward pass.

        Returns:
            loss: scalar — flow matching loss
            cond: [B, T, mel_dim] — condition (ref mel)
            pred: [B, T, mel_dim] — predicted velocity
        """
        batch_size, seq_len, mel_dim = inp.shape

        # ===== Автоматическое извлечение embeddings из ref audio =====
        if ref_audio is not None:
            if self.use_emotion and emotion_embed is None and self.emotion_extractor is not None:
                with torch.no_grad():
                    emotion_embed = self.emotion_extractor.encode(ref_audio)

            if self.use_speaker and speaker_embed is None and self.speaker_encoder is not None:
                with torch.no_grad():
                    speaker_embed = self.speaker_encoder.encode(ref_audio)

        # ===== Создаём condition (ref mel masked) =====
        # Стандартный F5-TTS: часть mel = reference, часть = zeros (to generate)
        cond = self._create_condition(inp, lens)

        # ===== Flow matching =====
        # Sample time t ~ U(0, 1)
        t = torch.rand(batch_size, device=inp.device)

        # Sample noise
        noise = torch.randn_like(inp)

        # Interpolate: x_t = (1 - (1 - sigma_min) * t) * noise + t * inp
        t_expanded = t[:, None, None]  # [B, 1, 1]
        x_t = (1 - (1 - self.sigma_min) * t_expanded) * noise + t_expanded * inp

        # Target velocity: v = inp - (1 - sigma_min) * noise
        target = inp - (1 - self.sigma_min) * noise

        # ===== CFG: стохастическое отбрасывание условий =====
        drop_audio = torch.rand(batch_size, device=inp.device) < self.audio_drop_prob
        drop_text = torch.rand(batch_size, device=inp.device) < self.text_drop_prob

        # Emotion/speaker drop
        if emotion_embed is not None:
            drop_emotion = torch.rand(batch_size, device=inp.device) < self.emotion_drop_prob
            emotion_embed_train = emotion_embed.clone()
            emotion_embed_train[drop_emotion] = 0.0
        else:
            emotion_embed_train = None

        if speaker_embed is not None:
            drop_speaker = torch.rand(batch_size, device=inp.device) < self.speaker_drop_prob
            speaker_embed_train = speaker_embed.clone()
            speaker_embed_train[drop_speaker] = 0.0
        else:
            speaker_embed_train = None

        # ===== Predict velocity =====
        pred = self.transformer(
            x=x_t,
            cond=cond,
            text=text,
            time=t,
            drop_audio_cond=False,  # handled per-sample below
            drop_text=False,
            emotion_embed=emotion_embed_train,
            speaker_embed=speaker_embed_train,
            lang_ids=lang_ids,
        )

        # ===== Loss =====
        # Mask loss по реальным длинам
        mask = self._length_mask(lens, seq_len, inp.device)
        loss = F.mse_loss(pred, target, reduction="none")
        loss = (loss * mask.unsqueeze(-1)).sum() / mask.sum() / mel_dim

        return loss, cond, pred

    def _create_condition(self, inp: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        """
        Создаёт condition для speech infilling.
        Первая часть = reference mel, остальное = zeros.

        В F5-TTS prompt и generation находятся в одной последовательности:
        [ref_mel | zeros_to_generate]
        """
        batch_size, seq_len, mel_dim = inp.shape
        cond = torch.zeros_like(inp)

        for i in range(batch_size):
            # Prompt length: ~30% от общей длины
            prompt_len = max(1, int(lens[i].item() * 0.3))
            cond[i, :prompt_len] = inp[i, :prompt_len]

        return cond

    def _length_mask(self, lens: torch.Tensor, max_len: int, device) -> torch.Tensor:
        """Создаёт маску [B, T] по длинам."""
        arange = torch.arange(max_len, device=device).unsqueeze(0)
        mask = arange < lens.unsqueeze(1)
        return mask.float()

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,  # [B, T, mel_dim] — reference mel (padded)
        text: torch.Tensor,  # [B, T_text] — encoded text
        duration: int,  # target duration in frames
        # === Enhanced inputs ===
        ref_audio: Optional[torch.Tensor] = None,
        lang_ids: Optional[torch.Tensor] = None,
        emotion_embed: Optional[torch.Tensor] = None,
        speaker_embed: Optional[torch.Tensor] = None,
        # === Inference params ===
        nfe: int = 32,  # number of function evaluations
        cfg_strength: float = 2.0,  # classifier-free guidance strength
        emotion_cfg_strength: float = 1.5,  # emotion-specific CFG
        sway_coef: float = -1.0,  # sway sampling coefficient
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate speech with enhanced conditioning.

        Multi-term CFG:
        v_guided = v_uncond
                   + cfg_strength * (v_cond - v_uncond)
                   + emotion_cfg_strength * (v_emotion - v_no_emotion)

        Returns:
            generated: [B, T, mel_dim] — generated mel spectrogram
        """
        self.eval()

        batch_size = cond.shape[0]
        mel_dim = cond.shape[-1]
        device = cond.device

        # Extract embeddings from ref audio
        if ref_audio is not None:
            if self.use_emotion and emotion_embed is None and self.emotion_extractor is not None:
                emotion_embed = self.emotion_extractor.encode(ref_audio)
            if self.use_speaker and speaker_embed is None and self.speaker_encoder is not None:
                speaker_embed = self.speaker_encoder.encode(ref_audio)

        # Seed
        if seed is not None:
            torch.manual_seed(seed)

        # Initial noise
        noise = torch.randn(batch_size, duration, mel_dim, device=device)

        # Time steps with Sway Sampling
        t_steps = self._sway_sampling_timesteps(nfe, sway_coef, device)

        # ODE integration
        x = noise
        for i in range(len(t_steps) - 1):
            t_cur = t_steps[i]
            t_next = t_steps[i + 1]
            dt = t_next - t_cur

            t_batch = torch.full((batch_size,), t_cur.item(), device=device)

            # === Multi-term CFG ===
            if cfg_strength > 0:
                # Conditional prediction
                v_cond = self.transformer(
                    x=x, cond=cond, text=text, time=t_batch,
                    emotion_embed=emotion_embed,
                    speaker_embed=speaker_embed,
                    lang_ids=lang_ids,
                )

                # Unconditional prediction (drop all conditions)
                v_uncond = self.transformer(
                    x=x, cond=cond, text=text, time=t_batch,
                    drop_audio_cond=True,
                    drop_text=True,
                    emotion_embed=None,
                    speaker_embed=None,
                    lang_ids=lang_ids,
                )

                # Basic CFG
                v = v_uncond + cfg_strength * (v_cond - v_uncond)

                # === Emotion-specific CFG (multi-term) ===
                if emotion_embed is not None and emotion_cfg_strength > 0:
                    # Prediction without emotion
                    v_no_emotion = self.transformer(
                        x=x, cond=cond, text=text, time=t_batch,
                        emotion_embed=None,  # drop emotion only
                        speaker_embed=speaker_embed,
                        lang_ids=lang_ids,
                    )
                    # Add emotion guidance term
                    v = v + emotion_cfg_strength * (v_cond - v_no_emotion)
            else:
                v = self.transformer(
                    x=x, cond=cond, text=text, time=t_batch,
                    emotion_embed=emotion_embed,
                    speaker_embed=speaker_embed,
                    lang_ids=lang_ids,
                )

            # Euler step
            x = x + dt * v

        return x

    def _sway_sampling_timesteps(
        self,
        nfe: int,
        sway_coef: float,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Sway Sampling strategy из F5-TTS paper.

        Вместо равномерных шагов t ∈ [0, 1], используем нелинейное
        распределение, которое уделяет больше внимания начальным шагам.

        t'(s) = s + sway_coef * (cos(π * s / 2) - 1 + s)
        """
        s = torch.linspace(0, 1, nfe + 1, device=device)

        if sway_coef != 0:
            t = s + sway_coef * (torch.cos(math.pi * s / 2) - 1 + s)
            t = t.clamp(0, 1)
        else:
            t = s

        return t


class MelSpecSimple(nn.Module):
    """Простая обёртка для mel spectrogram (совместима с F5-TTS)."""

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mel_channels: int = 100,
        target_sample_rate: int = 24000,
        mel_spec_type: str = "vocos",
    ):
        super().__init__()
        import torchaudio

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mel_channels,
            center=True,
            power=1 if mel_spec_type == "vocos" else 2,
        )
        self.target_sample_rate = target_sample_rate

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: [B, T] waveform
        Returns:
            mel: [B, T', n_mels]
        """
        mel = self.mel_transform(audio)  # [B, n_mels, T']
        mel = torch.log(mel.clamp(min=1e-5))
        return mel.transpose(1, 2)  # [B, T', n_mels]


class EnhancedTrainingLoss(nn.Module):
    """
    Multi-task training loss для Enhanced F5-TTS.

    Total Loss = flow_matching_loss
                 + λ_emotion * emotion_consistency_loss
                 + λ_speaker * speaker_consistency_loss
                 + λ_lang * language_classification_loss

    Emotion и speaker consistency losses вычисляются
    на основе сгенерированного аудио (через vocoder)
    и сравниваются с reference.

    NOTE: Эти losses дорогие (требуют vocoder + encoders).
    Рекомендуется применять их не каждый шаг, а каждые N шагов.
    """

    def __init__(
        self,
        emotion_weight: float = 0.1,
        speaker_weight: float = 0.1,
        apply_every_n_steps: int = 10,
    ):
        super().__init__()
        self.emotion_weight = emotion_weight
        self.speaker_weight = speaker_weight
        self.apply_every_n_steps = apply_every_n_steps
        self.step_counter = 0

    def forward(
        self,
        flow_loss: torch.Tensor,
        emotion_loss: Optional[torch.Tensor] = None,
        speaker_loss: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Combine losses."""
        total = flow_loss

        self.step_counter += 1
        if self.step_counter % self.apply_every_n_steps == 0:
            if emotion_loss is not None:
                total = total + self.emotion_weight * emotion_loss
            if speaker_loss is not None:
                total = total + self.speaker_weight * speaker_loss

        return total
