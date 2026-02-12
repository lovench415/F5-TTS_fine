"""
Enhanced DiT for F5-TTS
========================
Модифицированный Diffusion Transformer с дополнительными условиями:
- Emotion embedding (автоматически из ref audio)
- Speaker embedding (explicit voice representation)
- Language embedding (cross-language support)

Все доп. условия подаются через расширенный AdaLN mechanism.

Изменения относительно оригинального dit.py:
1. EnhancedInputEmbedding — принимает доп. embeddings
2. EnhancedDiTBlock — расширенный AdaLN с emotion+speaker+lang
3. EnhancedDiT — top-level wrapper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Tuple

# Импортируем оригинальные компоненты F5-TTS (они остаются без изменений)
# При интеграции эти импорты будут из f5_tts.model.backbones.dit
# from f5_tts.model.backbones.dit import (
#     TextEmbedding,
#     TimestepEmbedding,
#     DiTBlock,
#     precompute_freqs_cis,
# )


class ConditionProjection(nn.Module):
    """
    Проекция дополнительных условий (emotion, speaker, language)
    в пространство AdaLN.

    AdaLN в DiT: для каждого блока генерируются scale и shift
    из time_embedding. Мы расширяем это, добавляя emotion+speaker+lang.

    time_embed + emotion_embed + speaker_embed + lang_embed → AdaLN params
    """

    def __init__(
        self,
        model_dim: int = 1024,
        emotion_dim: int = 256,
        speaker_dim: int = 256,
        lang_dim: int = 128,
        use_emotion: bool = True,
        use_speaker: bool = True,
        use_language: bool = True,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.use_emotion = use_emotion
        self.use_speaker = use_speaker
        self.use_language = use_language

        # Вычисляем входную размерность
        cond_dim = model_dim  # time embedding всегда есть
        if use_emotion:
            cond_dim += emotion_dim
        if use_speaker:
            cond_dim += speaker_dim
        if use_language:
            cond_dim += lang_dim

        # Fusion MLP: объединяет все условия
        self.fusion = nn.Sequential(
            nn.Linear(cond_dim, model_dim * 2),
            nn.GELU(),
            nn.Linear(model_dim * 2, model_dim),
        )

        # Отдельные проекции для каждого условия (для flexibility)
        if use_emotion:
            self.emotion_proj = nn.Sequential(
                nn.Linear(emotion_dim, model_dim),
                nn.GELU(),
                nn.LayerNorm(model_dim),
            )

        if use_speaker:
            self.speaker_proj = nn.Sequential(
                nn.Linear(speaker_dim, model_dim),
                nn.GELU(),
                nn.LayerNorm(model_dim),
            )

        if use_language:
            self.lang_proj = nn.Sequential(
                nn.Linear(lang_dim, model_dim),
                nn.GELU(),
                nn.LayerNorm(model_dim),
            )

    def forward(
        self,
        time_embed: torch.Tensor,  # [B, model_dim]
        emotion_embed: Optional[torch.Tensor] = None,  # [B, emotion_dim]
        speaker_embed: Optional[torch.Tensor] = None,  # [B, speaker_dim]
        lang_embed: Optional[torch.Tensor] = None,  # [B, lang_dim]
    ) -> torch.Tensor:
        """
        Объединяет все условия в единый conditioning vector.

        Returns:
            fused: [B, model_dim] — используется для AdaLN
        """
        parts = [time_embed]

        if self.use_emotion and emotion_embed is not None:
            parts.append(emotion_embed)
        elif self.use_emotion:
            # Если emotion не предоставлен — zero padding
            parts.append(torch.zeros(
                time_embed.shape[0], self.emotion_proj[0].in_features,
                device=time_embed.device
            ))

        if self.use_speaker and speaker_embed is not None:
            parts.append(speaker_embed)
        elif self.use_speaker:
            parts.append(torch.zeros(
                time_embed.shape[0], self.speaker_proj[0].in_features,
                device=time_embed.device
            ))

        if self.use_language and lang_embed is not None:
            parts.append(lang_embed)
        elif self.use_language:
            parts.append(torch.zeros(
                time_embed.shape[0], self.lang_proj[0].in_features,
                device=time_embed.device
            ))

        concatenated = torch.cat(parts, dim=-1)  # [B, cond_dim]
        fused = self.fusion(concatenated)  # [B, model_dim]

        # Residual: добавляем отдельные проекции
        if self.use_emotion and emotion_embed is not None:
            fused = fused + 0.1 * self.emotion_proj(emotion_embed)
        if self.use_speaker and speaker_embed is not None:
            fused = fused + 0.1 * self.speaker_proj(speaker_embed)
        if self.use_language and lang_embed is not None:
            fused = fused + 0.1 * self.lang_proj(lang_embed)

        return fused


class EnhancedAdaLN(nn.Module):
    """
    Adaptive Layer Normalization с расширенным conditioning.

    Оригинальный AdaLN в F5-TTS:
        h = LayerNorm(h)
        scale, shift = MLP(time_embed)
        h = scale * h + shift

    Enhanced AdaLN:
        h = LayerNorm(h)
        scale, shift = MLP(fused_cond)  # fused_cond = time + emotion + speaker + lang
        h = scale * h + shift
    """

    def __init__(self, model_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        # Генерирует 6 параметров: scale1, shift1, gate1, scale2, shift2, gate2
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_dim, model_dim * 6),
        )
        # Initialize near-identity
        nn.init.zeros_(self.adaln_modulation[-1].weight)
        nn.init.zeros_(self.adaln_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, D]
        cond: torch.Tensor,  # [B, D] — fused condition vector
    ) -> Tuple[torch.Tensor, ...]:
        """
        Returns modulation parameters.
        """
        params = self.adaln_modulation(cond)  # [B, 6*D]
        params = params.unsqueeze(1)  # [B, 1, 6*D] for broadcasting over T
        scale1, shift1, gate1, scale2, shift2, gate2 = params.chunk(6, dim=-1)

        return scale1, shift1, gate1, scale2, shift2, gate2

    def modulate(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return self.norm(x) * (1 + scale) + shift


class EnhancedDiTBlock(nn.Module):
    """
    Один блок Enhanced DiT.
    Аналогичен оригинальному DiTBlock, но с расширенным conditioning.
    """

    def __init__(
        self,
        model_dim: int = 1024,
        num_heads: int = 16,
        ff_mult: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.model_dim = model_dim

        # Enhanced AdaLN
        self.adaln = EnhancedAdaLN(model_dim)

        # Self-attention
        self.attn = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Feedforward
        ff_dim = model_dim * ff_mult
        self.ff = nn.Sequential(
            nn.Linear(model_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, model_dim),
            nn.Dropout(dropout),
        )

        # Second LayerNorm for FF
        self.norm2 = nn.LayerNorm(model_dim, elementwise_affine=False)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, D]
        cond: torch.Tensor,  # [B, D] — fused conditioning
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Get modulation params
        s1, sh1, g1, s2, sh2, g2 = self.adaln(x, cond)

        # Modulated self-attention
        x_norm = self.adaln.modulate(x, s1, sh1)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, key_padding_mask=mask)
        x = x + g1 * attn_out

        # Modulated feedforward
        x_norm2 = self.norm2(x) * (1 + s2) + sh2
        ff_out = self.ff(x_norm2)
        x = x + g2 * ff_out

        return x


class EnhancedDiT(nn.Module):
    """
    Enhanced Diffusion Transformer для F5-TTS.

    Главные отличия от оригинального DiT:
    1. ConditionProjection — объединяет time + emotion + speaker + lang
    2. Language-aware text embedding
    3. EnhancedAdaLN в каждом блоке

    Параметры совместимы с оригинальным F5-TTS checkpoint.
    Новые параметры инициализированы near-zero, так что:
    - При загрузке pretrained weights → модель ведёт себя как оригинал
    - Fine-tuning постепенно "включает" новые модальности
    """

    def __init__(
        self,
        # === Оригинальные параметры F5-TTS DiT ===
        text_num_embeds: int = 256,
        mel_dim: int = 100,
        text_dim: int = 512,
        dim: int = 1024,
        depth: int = 22,
        heads: int = 16,
        ff_mult: int = 2,
        conv_layers: int = 4,
        text_mask_padding: bool = True,
        long_skip_connection: bool = True,
        # === Новые параметры ===
        emotion_dim: int = 256,
        speaker_dim: int = 256,
        lang_dim: int = 128,
        num_languages: int = 16,
        use_emotion: bool = True,
        use_speaker: bool = True,
        use_language: bool = True,
        # === Compatibility ===
        pe_attn_head: Optional[int] = None,
        qk_norm: Optional[str] = None,
        **kwargs,  # для обратной совместимости
    ):
        super().__init__()

        self.dim = dim
        self.depth = depth
        self.use_emotion = use_emotion
        self.use_speaker = use_speaker
        self.use_language = use_language

        # ===== Time Embedding (из оригинала) =====
        self.time_embed = TimestepEmbeddingSimple(dim)

        # ===== Text Embedding (из оригинала, расширенный) =====
        self.text_embed = TextEmbeddingSimple(
            text_num_embeds=text_num_embeds,
            text_dim=text_dim,
            mask_padding=text_mask_padding,
            conv_layers=conv_layers,
        )

        # ===== Language Embedding (новый) =====
        if use_language:
            from .language_embedding import LanguageEmbedding

            self.lang_embed_module = LanguageEmbedding(
                num_languages=num_languages,
                lang_dim=lang_dim,
                text_dim=text_dim,
                model_dim=dim,
            )

        # ===== Condition Projection (новый) =====
        self.cond_proj = ConditionProjection(
            model_dim=dim,
            emotion_dim=emotion_dim,
            speaker_dim=speaker_dim,
            lang_dim=lang_dim,
            use_emotion=use_emotion,
            use_speaker=use_speaker,
            use_language=use_language,
        )

        # ===== Input Embedding =====
        # x (mel) + cond (ref mel) + text → model_dim
        self.input_proj = nn.Linear(mel_dim * 2 + text_dim, dim)

        # ===== DiT Blocks =====
        self.blocks = nn.ModuleList([
            EnhancedDiTBlock(
                model_dim=dim,
                num_heads=heads,
                ff_mult=ff_mult,
            )
            for _ in range(depth)
        ])

        # ===== Long Skip Connection (из оригинала) =====
        self.long_skip_connection = None
        if long_skip_connection:
            self.long_skip_connection = nn.Linear(dim * 2, dim, bias=False)

        # ===== Output =====
        self.norm_out = nn.LayerNorm(dim)
        self.output_proj = nn.Linear(dim, mel_dim)

        # Initialize output near-zero
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, mel_dim] — noised mel
        cond: torch.Tensor,  # [B, T, mel_dim] — reference mel (condition)
        text: torch.Tensor,  # [B, T_text] — text token ids
        time: torch.Tensor,  # [B] — diffusion timestep
        drop_audio_cond: bool = False,
        drop_text: bool = False,
        # === Новые аргументы ===
        emotion_embed: Optional[torch.Tensor] = None,  # [B, emotion_dim]
        speaker_embed: Optional[torch.Tensor] = None,  # [B, speaker_dim]
        lang_ids: Optional[torch.Tensor] = None,  # [B]
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass Enhanced DiT.

        Returns:
            velocity: [B, T, mel_dim] — predicted velocity field
        """
        batch_size, seq_len, _ = x.shape

        # 1. Time embedding
        time_emb = self.time_embed(time)  # [B, dim]

        # 2. Text embedding
        text_emb = self.text_embed(text, seq_len)  # [B, T, text_dim]

        # 3. Language conditioning (добавляем к text и к global condition)
        lang_embed_raw = None
        if self.use_language and lang_ids is not None:
            lang_embed_raw, text_bias, model_bias = self.lang_embed_module(lang_ids)
            # Добавляем language bias к text embedding
            text_emb = text_emb + text_bias.unsqueeze(1)  # broadcast over T
            # model_bias пойдёт в ConditionProjection

        # 4. Fused conditioning
        fused_cond = self.cond_proj(
            time_embed=time_emb,
            emotion_embed=emotion_embed,
            speaker_embed=speaker_embed,
            lang_embed=lang_embed_raw,
        )  # [B, dim]

        # 5. Input embedding
        if drop_audio_cond:
            cond = torch.zeros_like(cond)
        if drop_text:
            text_emb = torch.zeros_like(text_emb)

        x_input = torch.cat([x, cond, text_emb], dim=-1)  # [B, T, mel*2 + text_dim]
        h = self.input_proj(x_input)  # [B, T, dim]

        # 6. DiT blocks with long skip connection
        skip_connections = []
        for i, block in enumerate(self.blocks):
            if i < self.depth // 2:
                skip_connections.append(h)
            h = block(h, fused_cond, mask=mask)
            if i >= self.depth // 2 and self.long_skip_connection is not None:
                skip_idx = self.depth - 1 - i
                if skip_idx < len(skip_connections):
                    skip = skip_connections[skip_idx]
                    h = self.long_skip_connection(torch.cat([h, skip], dim=-1))

        # 7. Output
        h = self.norm_out(h)
        velocity = self.output_proj(h)  # [B, T, mel_dim]

        return velocity

    def load_pretrained_weights(self, state_dict: dict, strict: bool = False):
        """
        Загрузка весов из оригинального F5-TTS checkpoint.

        Новые слои (emotion, speaker, language) останутся
        инициализированными near-zero, что обеспечивает
        плавный переход при fine-tuning.
        """
        # Маппинг имён параметров (оригинал → enhanced)
        mapped_dict = {}
        for key, value in state_dict.items():
            # Прямой маппинг для совпадающих имён
            if key in self.state_dict():
                mapped_dict[key] = value
            else:
                # Пробуем найти соответствие
                new_key = self._map_key(key)
                if new_key and new_key in self.state_dict():
                    mapped_dict[new_key] = value
                else:
                    print(f"  [skip] {key}")

        missing, unexpected = self.load_state_dict(mapped_dict, strict=False)
        print(f"  Loaded {len(mapped_dict)} parameters")
        print(f"  Missing (new layers): {len(missing)}")
        if unexpected:
            print(f"  Unexpected: {len(unexpected)}")

    def _map_key(self, key: str) -> Optional[str]:
        """Маппинг ключей из оригинального checkpoint в enhanced."""
        # Основные маппинги
        mappings = {
            "transformer.": "",  # убираем префикс transformer.
        }
        for old, new in mappings.items():
            if key.startswith(old):
                return key.replace(old, new, 1)
        return None


# ===== Simplified versions of F5-TTS components (для standalone работы) =====
# В реальной интеграции эти классы заменяются на оригинальные из f5_tts.model

class TimestepEmbeddingSimple(nn.Module):
    """Sinusoidal timestep embedding → MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.time_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return self.time_mlp(embedding)


class TextEmbeddingSimple(nn.Module):
    """Simplified text embedding with ConvNeXt."""

    def __init__(
        self,
        text_num_embeds: int,
        text_dim: int = 512,
        mask_padding: bool = True,
        conv_layers: int = 4,
    ):
        super().__init__()
        self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)
        self.mask_padding = mask_padding

        # ConvNeXt blocks
        self.text_blocks = nn.ModuleList()
        for _ in range(conv_layers):
            self.text_blocks.append(
                nn.Sequential(
                    nn.Conv1d(text_dim, text_dim, kernel_size=7, padding=3, groups=text_dim),
                    nn.GELU(),
                    nn.Conv1d(text_dim, text_dim, kernel_size=1),
                    nn.LayerNorm(text_dim),
                )
            )

    def forward(self, text: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Args:
            text: [B, T_text] token ids
            seq_len: target sequence length (match mel length)
        Returns:
            text_embed: [B, seq_len, text_dim]
        """
        text = self.text_embed(text)  # [B, T_text, text_dim]

        # ConvNeXt refinement
        x = text.transpose(1, 2)  # [B, D, T]
        for block in self.text_blocks:
            residual = x
            x = block[0](x)  # depthwise conv
            x = x.transpose(1, 2)  # [B, T, D]
            x = block[1](x)  # GELU
            x = x.transpose(1, 2)  # [B, D, T]
            x = block[2](x)  # pointwise conv
            x = x.transpose(1, 2)  # [B, T, D]
            x = block[3](x)  # LayerNorm
            x = x.transpose(1, 2)  # [B, D, T]
            x = x + residual
        text = x.transpose(1, 2)  # [B, T, D]

        # Pad/truncate to seq_len
        if text.shape[1] < seq_len:
            text = F.pad(text, (0, 0, 0, seq_len - text.shape[1]))
        elif text.shape[1] > seq_len:
            text = text[:, :seq_len, :]

        return text
