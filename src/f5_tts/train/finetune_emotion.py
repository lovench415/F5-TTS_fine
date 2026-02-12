"""
Fine-tuning F5-TTS for Cross-Language + Auto-Emotion
=====================================================

Стратегия fine-tuning:

Phase 1 (Warmup): Обучаем только новые слои
  - emotion projection, speaker projection, language embedding
  - Backbone F5-TTS заморожен
  - 5-10K steps, lr=1e-4

Phase 2 (Full): Размораживаем всё, low lr
  - Все параметры обучаемы
  - lr=1e-5 для старых слоёв, lr=5e-5 для новых
  - 50-200K steps

Phase 3 (Optional): Emotion-focused
  - Дообучение на эмоциональных датасетах (ESD, RAVDESS)
  - С emotion consistency loss

Данные для обучения:
  - Emilia (95K hours, zh+en) — основной
  - LibriTTS (585 hours, en) — quality
  - Common Voice (multi-lang) — cross-language diversity
  - ESD (emotional speech) — emotion
  - RAVDESS (emotional speech) — emotion
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional

# F5-TTS imports (при интеграции)
# from f5_tts.model import CFM, DiT, Trainer
# from f5_tts.model.dataset import load_dataset
# from f5_tts.model.utils import get_tokenizer

# Enhanced imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from model.emotion_extractor import EmotionExtractor, EmotionConsistencyLoss
from model.speaker_encoder import SpeakerEncoder, SpeakerConsistencyLoss
from model.language_embedding import (
    LanguageEmbedding,
    LanguageDetector,
    build_multilingual_vocab,
    save_multilingual_vocab,
    SUPPORTED_LANGUAGES,
)
from model.enhanced_dit import EnhancedDiT
from model.enhanced_cfm import EnhancedCFM, EnhancedTrainingLoss


# ===== Configuration =====
DEFAULT_CONFIG = {
    # Model
    "dim": 1024,
    "depth": 22,
    "heads": 16,
    "ff_mult": 2,
    "text_dim": 512,
    "conv_layers": 4,
    "mel_dim": 100,
    # Enhanced
    "emotion_dim": 256,
    "speaker_dim": 256,
    "lang_dim": 128,
    "use_emotion": True,
    "use_speaker": True,
    "use_language": True,
    "emotion_backbone": "wav2vec2",  # wav2vec2 | hubert | emotion2vec
    "speaker_backend": "ecapa",  # ecapa | resemblyzer | wavlm
    # Audio
    "target_sample_rate": 24000,
    "n_mel_channels": 100,
    "hop_length": 256,
    "win_length": 1024,
    "n_fft": 1024,
    "mel_spec_type": "vocos",
    # Training
    "phase1_steps": 10000,
    "phase2_steps": 100000,
    "phase3_steps": 50000,  # emotion focused
    "phase1_lr": 1e-4,
    "phase2_lr_new": 5e-5,
    "phase2_lr_old": 1e-5,
    "phase3_lr": 2e-5,
    "batch_size_per_gpu": 38400,  # in frames
    "batch_size_type": "frame",
    "max_samples": 64,
    "grad_accumulation": 1,
    "max_grad_norm": 1.0,
    "num_warmup_updates": 5000,
    # Loss weights
    "emotion_loss_weight": 0.1,
    "speaker_loss_weight": 0.1,
    "emotion_loss_every_n": 10,
    # CFG drop probabilities
    "audio_drop_prob": 0.3,
    "text_drop_prob": 0.2,
    "emotion_drop_prob": 0.2,
    "speaker_drop_prob": 0.1,
    # Data
    "dataset_name": "Emilia_ZH_EN",
    "num_workers": 8,
    # Checkpoint
    "pretrained_ckpt": None,  # Path to F5-TTS v1 Base checkpoint
    "save_dir": "./ckpts/enhanced_f5tts",
    "save_every": 10000,
    "log_every": 100,
    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune F5-TTS Enhanced")

    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--pretrained_ckpt", type=str, default=None)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./ckpts/enhanced_f5tts")
    parser.add_argument("--phase", type=int, default=0, help="Training phase (0=all, 1, 2, 3)")

    # Override common params
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--use_emotion", action="store_true", default=True)
    parser.add_argument("--use_speaker", action="store_true", default=True)
    parser.add_argument("--use_language", action="store_true", default=True)
    parser.add_argument("--no_emotion", action="store_true")
    parser.add_argument("--no_speaker", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    return parser.parse_args()


def build_model(config: dict):
    """Строит Enhanced F5-TTS модель."""

    print("=" * 60)
    print("Building Enhanced F5-TTS Model")
    print("=" * 60)

    # 1. Multilingual vocab
    print("\n[1/5] Building multilingual vocabulary...")
    vocab_path = os.path.join(config["save_dir"], "vocab_multilingual.txt")
    os.makedirs(config["save_dir"], exist_ok=True)
    vocab_char_map, vocab_size = save_multilingual_vocab(vocab_path)
    print(f"  Vocab size: {vocab_size}")

    # 2. Emotion Extractor
    emotion_extractor = None
    if config["use_emotion"]:
        print(f"\n[2/5] Building EmotionExtractor (backbone={config['emotion_backbone']})...")
        emotion_extractor = EmotionExtractor(
            backbone=config["emotion_backbone"],
            emotion_dim=config["emotion_dim"],
            freeze_backbone=True,
        )

    # 3. Speaker Encoder
    speaker_encoder = None
    if config["use_speaker"]:
        print(f"\n[3/5] Building SpeakerEncoder (backend={config['speaker_backend']})...")
        speaker_encoder = SpeakerEncoder(
            backend=config["speaker_backend"],
            speaker_dim=config["speaker_dim"],
            freeze_backbone=True,
        )

    # 4. Enhanced DiT
    print("\n[4/5] Building Enhanced DiT...")
    transformer = EnhancedDiT(
        text_num_embeds=vocab_size,
        mel_dim=config["mel_dim"],
        text_dim=config["text_dim"],
        dim=config["dim"],
        depth=config["depth"],
        heads=config["heads"],
        ff_mult=config["ff_mult"],
        conv_layers=config["conv_layers"],
        emotion_dim=config["emotion_dim"],
        speaker_dim=config["speaker_dim"],
        lang_dim=config["lang_dim"],
        use_emotion=config["use_emotion"],
        use_speaker=config["use_speaker"],
        use_language=config["use_language"],
    )

    # 5. Enhanced CFM
    print("\n[5/5] Building Enhanced CFM...")
    model = EnhancedCFM(
        transformer=transformer,
        mel_spec_kwargs=dict(
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            win_length=config["win_length"],
            n_mel_channels=config["n_mel_channels"],
            target_sample_rate=config["target_sample_rate"],
            mel_spec_type=config["mel_spec_type"],
        ),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_char_map,
        emotion_extractor=emotion_extractor,
        speaker_encoder=speaker_encoder,
        use_emotion=config["use_emotion"],
        use_speaker=config["use_speaker"],
        use_language=config["use_language"],
        audio_drop_prob=config["audio_drop_prob"],
        text_drop_prob=config["text_drop_prob"],
        emotion_drop_prob=config["emotion_drop_prob"],
        speaker_drop_prob=config["speaker_drop_prob"],
    )

    # Load pretrained weights
    if config["pretrained_ckpt"]:
        print(f"\nLoading pretrained weights from: {config['pretrained_ckpt']}")
        ckpt = torch.load(config["pretrained_ckpt"], map_location="cpu")
        if "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        elif "ema_model_state_dict" in ckpt:
            ckpt = ckpt["ema_model_state_dict"]
        transformer.load_pretrained_weights(ckpt, strict=False)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    return model, vocab_char_map, vocab_size


def get_parameter_groups(model, config, phase):
    """
    Создаёт parameter groups с разными learning rates.

    Phase 1: Только новые слои
    Phase 2: Все слои, разные lr
    Phase 3: Emotion-focused
    """
    new_layer_names = [
        "cond_proj",
        "emotion",
        "speaker",
        "lang_embed",
        "prosody_adaptor",
    ]

    old_params = []
    new_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_new = any(n in name for n in new_layer_names)

        if phase == 1:
            # Phase 1: только новые слои
            if is_new:
                new_params.append(param)
            else:
                param.requires_grad = False  # Замораживаем старые
        elif phase == 2:
            # Phase 2: все слои, разные lr
            if is_new:
                new_params.append(param)
            else:
                old_params.append(param)
        elif phase == 3:
            # Phase 3: emotion focused
            if "emotion" in name or "cond_proj" in name:
                new_params.append(param)
            else:
                old_params.append(param)

    param_groups = []
    if old_params:
        param_groups.append({
            "params": old_params,
            "lr": config.get(f"phase{phase}_lr_old", config.get(f"phase{phase}_lr", 1e-5)),
            "name": "old_layers",
        })
    if new_params:
        param_groups.append({
            "params": new_params,
            "lr": config.get(f"phase{phase}_lr_new", config.get(f"phase{phase}_lr", 1e-4)),
            "name": "new_layers",
        })

    return param_groups


def train_phase(
    model: EnhancedCFM,
    train_loader,
    config: dict,
    phase: int,
    steps: int,
    device: str = "cuda",
):
    """
    Обучение одной фазы.
    """
    print(f"\n{'='*60}")
    print(f"Phase {phase} Training — {steps} steps")
    print(f"{'='*60}")

    model = model.to(device)

    # Parameter groups
    param_groups = get_parameter_groups(model, config, phase)
    if not param_groups:
        print("No trainable parameters in this phase, skipping.")
        return

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )

    # Warmup scheduler
    warmup_steps = min(config["num_warmup_updates"], steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        return max(0.1, 1 - (step - warmup_steps) / max(steps - warmup_steps, 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Loss
    loss_fn = EnhancedTrainingLoss(
        emotion_weight=config["emotion_loss_weight"],
        speaker_weight=config["speaker_loss_weight"],
        apply_every_n_steps=config["emotion_loss_every_n"],
    )

    # Language detector
    lang_detector = LanguageDetector()

    # Training loop
    model.train()
    global_step = 0

    for epoch in range(1000):  # max epochs, will break at `steps`
        for batch in train_loader:
            if global_step >= steps:
                break

            # Unpack batch
            mel = batch["mel"].to(device)  # [B, T, mel_dim]
            text = batch["text"].to(device)  # [B, T_text]
            lens = batch["lens"].to(device)  # [B]
            audio = batch.get("audio", None)  # [B, T_audio] — raw waveform
            text_raw = batch.get("text_raw", None)  # list of strings

            # Auto-detect language
            lang_ids = None
            if config["use_language"] and text_raw is not None:
                lang_ids = torch.tensor(
                    [SUPPORTED_LANGUAGES.get(lang_detector.detect(t), 0) for t in text_raw],
                    device=device,
                )

            # Prepare ref audio for emotion/speaker extraction
            ref_audio = None
            if audio is not None:
                ref_audio = audio.to(device)

            # Forward
            flow_loss, cond, pred = model(
                inp=mel,
                text=text,
                lens=lens,
                ref_audio=ref_audio,
                lang_ids=lang_ids,
            )

            # Total loss
            total_loss = loss_fn(flow_loss)

            # Backward
            total_loss.backward()

            if (global_step + 1) % config["grad_accumulation"] == 0:
                nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            # Logging
            if global_step % config["log_every"] == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  Phase {phase} | Step {global_step}/{steps} | "
                    f"Loss: {total_loss.item():.4f} | "
                    f"Flow: {flow_loss.item():.4f} | "
                    f"LR: {lr:.2e}"
                )

            # Save checkpoint
            if global_step > 0 and global_step % config["save_every"] == 0:
                save_checkpoint(model, optimizer, global_step, phase, config)

            global_step += 1

        if global_step >= steps:
            break

    # Final save
    save_checkpoint(model, optimizer, global_step, phase, config, final=True)
    print(f"\nPhase {phase} complete. Steps: {global_step}")


def save_checkpoint(model, optimizer, step, phase, config, final=False):
    """Сохраняет checkpoint."""
    save_dir = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    suffix = "final" if final else f"step_{step}"
    filename = f"phase{phase}_{suffix}.pt"
    filepath = os.path.join(save_dir, filename)

    torch.save(
        {
            "step": step,
            "phase": phase,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        filepath,
    )
    print(f"  Saved checkpoint: {filepath}")


class DummyDataset(torch.utils.data.Dataset):
    """
    Placeholder dataset.
    В реальности замените на f5_tts.model.dataset.load_dataset
    с поддержкой multilingual данных.
    """

    def __init__(self, dataset_path, vocab_char_map, config):
        self.dataset_path = dataset_path
        self.vocab_char_map = vocab_char_map
        self.config = config

    def __len__(self):
        return 10000  # placeholder

    def __getitem__(self, idx):
        # Placeholder — в реальности загружает аудио + текст
        mel_dim = self.config["n_mel_channels"]
        seq_len = 200  # ~2 seconds at 24kHz
        return {
            "mel": torch.randn(seq_len, mel_dim),
            "text": torch.randint(0, 100, (50,)),
            "lens": torch.tensor(seq_len),
            "audio": torch.randn(seq_len * self.config["hop_length"]),
            "text_raw": "This is a test sentence for training.",
        }


def main():
    args = parse_args()

    # Config
    config = DEFAULT_CONFIG.copy()
    if args.pretrained_ckpt:
        config["pretrained_ckpt"] = args.pretrained_ckpt
    if args.save_dir:
        config["save_dir"] = args.save_dir
    if args.no_emotion:
        config["use_emotion"] = False
    if args.no_speaker:
        config["use_speaker"] = False
    if args.batch_size:
        config["batch_size_per_gpu"] = args.batch_size
    if args.lr:
        config["phase1_lr"] = args.lr
        config["phase2_lr_new"] = args.lr

    # Build model
    model, vocab_char_map, vocab_size = build_model(config)

    # Resume if specified
    start_phase = 1
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        start_phase = ckpt.get("phase", 1)

    # Dataset
    print("\nLoading dataset...")
    dataset = DummyDataset(args.dataset_path, vocab_char_map, config)
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config["max_samples"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=True,
    )

    # Training
    phases_to_run = [1, 2, 3] if args.phase == 0 else [args.phase]

    for phase in phases_to_run:
        if phase < start_phase:
            continue

        steps = config[f"phase{phase}_steps"]
        if args.steps:
            steps = args.steps

        train_phase(
            model=model,
            train_loader=train_loader,
            config=config,
            phase=phase,
            steps=steps,
            device=config["device"],
        )

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Checkpoints saved to: {config['save_dir']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
