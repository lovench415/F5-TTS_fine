"""
Emotion Extractor for F5-TTS Enhanced
=====================================
Автоматическое извлечение эмоционального вектора из reference audio.
Используется предобученная wav2vec2 модель + fine-tuned classification head,
но вместо дискретных классов мы берём latent representation (continuous embedding).

Это позволяет передавать тонкие эмоциональные нюансы, не ограничиваясь
набором из 5-6 дискретных категорий.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from typing import Optional, Tuple


class EmotionExtractor(nn.Module):
    """
    Извлекает continuous emotion embedding из аудио.

    Архитектура:
    - Backbone: wav2vec2-base или HuBERT (предобученный, замороженный)
    - Temporal pooling: attention-based weighted average
    - Projection MLP: hidden → emotion_dim

    Плюсы continuous подхода vs discrete (Angry/Happy/Sad):
    - Передаёт смешанные эмоции (грустная радость, нервный гнев)
    - Передаёт интенсивность
    - Не требует emotion labels при обучении F5-TTS
    """

    def __init__(
        self,
        backbone: str = "wav2vec2",  # "wav2vec2" | "hubert" | "emotion2vec"
        emotion_dim: int = 256,
        freeze_backbone: bool = True,
        use_pretrained_emotion: bool = True,
        pooling: str = "attention",  # "attention" | "mean" | "last"
    ):
        super().__init__()
        self.emotion_dim = emotion_dim
        self.backbone_name = backbone
        self.pooling_type = pooling

        # ===== Backbone Selection =====
        if backbone == "wav2vec2":
            self._init_wav2vec2(freeze_backbone)
            backbone_dim = 768
        elif backbone == "hubert":
            self._init_hubert(freeze_backbone)
            backbone_dim = 768
        elif backbone == "emotion2vec":
            # emotion2vec+ от FunAudioLLM - специально обучена на эмоциях
            self._init_emotion2vec(freeze_backbone)
            backbone_dim = 768
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # ===== Attention Pooling =====
        if pooling == "attention":
            self.attention_pool = nn.Sequential(
                nn.Linear(backbone_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )

        # ===== Projection to emotion embedding space =====
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(0.1),
            nn.Linear(512, emotion_dim),
            nn.LayerNorm(emotion_dim),
        )

        # ===== Optional: Pretrained emotion classifier head (для инициализации) =====
        if use_pretrained_emotion:
            self.emotion_classifier = nn.Linear(emotion_dim, 7)  # 7 базовых эмоций
            # Используется ТОЛЬКО при pre-training, при fine-tuning F5-TTS не нужен
        else:
            self.emotion_classifier = None

    def _init_wav2vec2(self, freeze: bool):
        """Инициализация wav2vec2 backbone"""
        try:
            from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                "facebook/wav2vec2-base"
            )
            self.backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        except ImportError:
            # Fallback: используем torchaudio bundle
            bundle = torchaudio.pipelines.WAV2VEC2_BASE
            self.backbone = bundle.get_model()
            self.feature_extractor = None

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Размораживаем последние 2 слоя для адаптации
            if hasattr(self.backbone, "encoder"):
                for layer in self.backbone.encoder.layers[-2:]:
                    for param in layer.parameters():
                        param.requires_grad = True

    def _init_hubert(self, freeze: bool):
        """Инициализация HuBERT backbone"""
        try:
            from transformers import HubertModel

            self.backbone = HubertModel.from_pretrained("facebook/hubert-base-ls960")
            self.feature_extractor = None
        except ImportError:
            bundle = torchaudio.pipelines.HUBERT_BASE
            self.backbone = bundle.get_model()
            self.feature_extractor = None

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
            if hasattr(self.backbone, "encoder"):
                for layer in self.backbone.encoder.layers[-2:]:
                    for param in layer.parameters():
                        param.requires_grad = True

    def _init_emotion2vec(self, freeze: bool):
        """
        Инициализация emotion2vec+ backbone
        https://huggingface.co/emotion2vec/emotion2vec_plus_base
        """
        try:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(
                "emotion2vec/emotion2vec_plus_base", trust_remote_code=True
            )
            self.feature_extractor = None
        except Exception:
            # Fallback to wav2vec2
            print("[EmotionExtractor] emotion2vec not available, falling back to wav2vec2")
            self._init_wav2vec2(freeze)
            return

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def _pool(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Temporal pooling: [B, T, D] → [B, D]
        """
        if self.pooling_type == "attention":
            # Attention-weighted pooling
            attn_weights = self.attention_pool(hidden_states)  # [B, T, 1]
            if attention_mask is not None:
                attn_weights = attn_weights.masked_fill(
                    ~attention_mask.unsqueeze(-1).bool(), float("-inf")
                )
            attn_weights = F.softmax(attn_weights, dim=1)  # [B, T, 1]
            pooled = (hidden_states * attn_weights).sum(dim=1)  # [B, D]
            return pooled

        elif self.pooling_type == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = hidden_states.mean(dim=1)
            return pooled

        elif self.pooling_type == "last":
            return hidden_states[:, -1, :]

    def extract_features(self, audio: torch.Tensor, sr: int = 24000) -> torch.Tensor:
        """
        Извлекает hidden states из backbone.

        Args:
            audio: [B, T] waveform
            sr: sample rate (будет ресемплирован в 16000 для backbone)

        Returns:
            hidden_states: [B, T', D] где D = backbone_dim
        """
        # Ресемплинг в 16kHz (backbone обучены на 16kHz)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000).to(audio.device)
            audio = resampler(audio)

        # Forward через backbone
        if hasattr(self.backbone, "feature_extractor"):
            # HuggingFace модель
            outputs = self.backbone(audio, output_hidden_states=True)
            # Берём среднее последних 4 слоёв (больше эмоциональной информации)
            hidden_states = torch.stack(outputs.hidden_states[-4:]).mean(dim=0)
        else:
            # torchaudio модель
            features, _ = self.backbone.extract_features(audio)
            hidden_states = torch.stack(features[-4:]).mean(dim=0)

        return hidden_states

    def forward(
        self,
        audio: torch.Tensor,
        sr: int = 24000,
        return_logits: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Основной forward pass.

        Args:
            audio: [B, T] raw waveform
            sr: sample rate
            return_logits: вернуть ли logits классификатора (для pre-training)

        Returns:
            emotion_embed: [B, emotion_dim] — continuous emotion embedding
            emotion_logits: [B, 7] — опционально, logits классификатора
        """
        # 1. Извлекаем features из backbone
        hidden_states = self.extract_features(audio, sr)

        # 2. Temporal pooling
        pooled = self._pool(hidden_states)

        # 3. Проекция в emotion space
        emotion_embed = self.projection(pooled)

        # 4. (Опционально) классификация для pre-training
        emotion_logits = None
        if return_logits and self.emotion_classifier is not None:
            emotion_logits = self.emotion_classifier(emotion_embed)

        return emotion_embed, emotion_logits

    @torch.no_grad()
    def encode(self, audio: torch.Tensor, sr: int = 24000) -> torch.Tensor:
        """Inference-only: получить emotion embedding без градиентов."""
        self.eval()
        emotion_embed, _ = self.forward(audio, sr, return_logits=False)
        return emotion_embed


class EmotionConsistencyLoss(nn.Module):
    """
    Loss для обеспечения того, что сгенерированная речь
    сохраняет эмоциональную окраску reference audio.

    L_emotion = 1 - cosine_similarity(emotion(ref), emotion(generated))
    """

    def __init__(self, emotion_extractor: EmotionExtractor):
        super().__init__()
        self.emotion_extractor = emotion_extractor
        # Замораживаем extractor при расчёте consistency loss
        for param in self.emotion_extractor.parameters():
            param.requires_grad = False

    def forward(
        self,
        ref_audio: torch.Tensor,
        gen_audio: torch.Tensor,
        sr: int = 24000,
    ) -> torch.Tensor:
        """
        Args:
            ref_audio: [B, T1] reference waveform
            gen_audio: [B, T2] generated waveform
            sr: sample rate

        Returns:
            loss: scalar, emotion consistency loss
        """
        ref_emotion = self.emotion_extractor.encode(ref_audio, sr)
        gen_emotion = self.emotion_extractor.encode(gen_audio, sr)

        # Cosine similarity loss
        cos_sim = F.cosine_similarity(ref_emotion, gen_emotion, dim=-1)
        loss = (1 - cos_sim).mean()

        return loss


class EmotionPretrainer:
    """
    Pre-training emotion extractor на emotion classification задаче.
    Используем датасеты: ESD, RAVDESS, IEMOCAP, MSP-Podcast.

    После pre-training, классификатор отбрасывается,
    а projection layer используется в F5-TTS pipeline.
    """

    def __init__(
        self,
        emotion_extractor: EmotionExtractor,
        lr: float = 1e-4,
        device: str = "cuda",
    ):
        self.model = emotion_extractor.to(device)
        self.device = device

        # Оптимизируем только unfrozen параметры
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        self.criterion = nn.CrossEntropyLoss()

    def train_step(self, audio: torch.Tensor, labels: torch.Tensor) -> dict:
        """
        Один шаг pre-training.

        Args:
            audio: [B, T] waveforms
            labels: [B] emotion class indices (0-6)
        """
        self.model.train()
        audio = audio.to(self.device)
        labels = labels.to(self.device)

        emotion_embed, logits = self.model(audio, return_logits=True)

        cls_loss = self.criterion(logits, labels)

        # Дополнительно: contrastive loss для лучшего разделения эмоций
        # Samples с одинаковой эмоцией должны быть близко, разные — далеко
        contrastive_loss = self._contrastive_loss(emotion_embed, labels)

        total_loss = cls_loss + 0.1 * contrastive_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return {
            "cls_loss": cls_loss.item(),
            "contrastive_loss": contrastive_loss.item(),
            "total_loss": total_loss.item(),
        }

    def _contrastive_loss(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Supervised contrastive loss для emotion embeddings."""
        embeddings = F.normalize(embeddings, dim=-1)
        sim_matrix = torch.mm(embeddings, embeddings.t())  # [B, B]

        # Маска: 1 если тот же класс, 0 иначе
        labels = labels.unsqueeze(1)
        mask = (labels == labels.t()).float()

        # Убираем диагональ
        mask.fill_diagonal_(0)

        # Contrastive loss
        temperature = 0.1
        sim_matrix = sim_matrix / temperature
        exp_sim = torch.exp(sim_matrix)

        # Для каждого anchor: sum(sim с positive) / sum(sim со всеми)
        pos_sum = (exp_sim * mask).sum(dim=1)
        all_sum = exp_sim.sum(dim=1) - exp_sim.diag()

        loss = -torch.log(pos_sum / all_sum.clamp(min=1e-8) + 1e-8)
        # Игнорируем samples без positive pairs
        valid = mask.sum(dim=1) > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=embeddings.device)

        return loss[valid].mean()
