"""
Language Embedding for F5-TTS Cross-Language
=============================================
Добавляет language-aware conditioning в модель.

Проблема оригинального F5-TTS:
- Tokenizer (pinyin/char) хорошо работает для zh+en
- Для других языков нужна адаптация
- Cross-language (ref=en, gen=ru) не поддерживается нативно

Решение:
- Мультиязычный vocab (IPA-based или char-based с расширением)
- Language embedding, подаваемый как доп. условие в DiT
- Автодетекция языка текста
- Language-specific prosody adaptor
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


# ===== Supported Languages =====
SUPPORTED_LANGUAGES = {
    "en": 0,   # English
    "zh": 1,   # Chinese (Mandarin)
    "ru": 2,   # Russian
    "de": 3,   # German
    "fr": 4,   # French
    "es": 5,   # Spanish
    "ja": 6,   # Japanese
    "ko": 7,   # Korean
    "pt": 8,   # Portuguese
    "it": 9,   # Italian
    "ar": 10,  # Arabic
    "hi": 11,  # Hindi
    "tr": 12,  # Turkish
    "pl": 13,  # Polish
    "nl": 14,  # Dutch
    "uk": 15,  # Ukrainian
}

NUM_LANGUAGES = len(SUPPORTED_LANGUAGES)


class LanguageDetector:
    """
    Автоматическое определение языка текста.
    Используется при inference, если пользователь не указал язык.
    """

    def __init__(self):
        self._detector = None

    def _lazy_init(self):
        if self._detector is None:
            try:
                import langdetect
                self._detector = langdetect
            except ImportError:
                print("[LanguageDetector] langdetect не установлен, используем rule-based")
                self._detector = "fallback"

    def detect(self, text: str) -> str:
        """
        Определяет язык текста.

        Returns:
            lang_code: двухбуквенный код языка (en, zh, ru, ...)
        """
        self._lazy_init()

        if self._detector == "fallback":
            return self._rule_based_detect(text)

        try:
            lang = self._detector.detect(text)
            # Нормализуем код языка
            lang = lang.split("-")[0]  # "zh-cn" → "zh"
            if lang in SUPPORTED_LANGUAGES:
                return lang
            return "en"  # default
        except Exception:
            return self._rule_based_detect(text)

    def _rule_based_detect(self, text: str) -> str:
        """Простое rule-based определение по unicode ranges."""
        for char in text:
            cp = ord(char)
            # Chinese
            if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
                return "zh"
            # Japanese (Hiragana, Katakana)
            if 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF:
                return "ja"
            # Korean (Hangul)
            if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
                return "ko"
            # Cyrillic (Russian/Ukrainian)
            if 0x0400 <= cp <= 0x04FF:
                return "ru"
            # Arabic
            if 0x0600 <= cp <= 0x06FF:
                return "ar"
            # Devanagari (Hindi)
            if 0x0900 <= cp <= 0x097F:
                return "hi"
        return "en"  # Default


class LanguageEmbedding(nn.Module):
    """
    Language-aware embedding для cross-language TTS.

    Компоненты:
    1. Language ID embedding — trainable vector per language
    2. Language-specific text processor — адаптирует text embedding
    3. Prosody adaptor — корректирует просодию для target языка

    Embedding подаётся в DiT через:
    - Addition к text embedding (per-token)
    - Addition к time embedding (per-sequence, через AdaLN)
    """

    def __init__(
        self,
        num_languages: int = NUM_LANGUAGES,
        lang_dim: int = 128,
        text_dim: int = 512,
        model_dim: int = 1024,
    ):
        super().__init__()

        self.num_languages = num_languages
        self.lang_dim = lang_dim

        # ===== Language ID Embedding =====
        self.lang_embed = nn.Embedding(num_languages, lang_dim)
        nn.init.normal_(self.lang_embed.weight, mean=0, std=0.02)

        # ===== Language → Text space projection =====
        # Добавляется к text embedding (per-token)
        self.lang_to_text = nn.Sequential(
            nn.Linear(lang_dim, text_dim),
            nn.GELU(),
            nn.LayerNorm(text_dim),
        )

        # ===== Language → Model space projection =====
        # Используется в AdaLN conditioning (per-sequence)
        self.lang_to_model = nn.Sequential(
            nn.Linear(lang_dim, model_dim),
            nn.GELU(),
            nn.LayerNorm(model_dim),
        )

        # ===== Prosody Adaptor =====
        # Лёгкий модуль для адаптации просодических паттернов
        # Разные языки имеют разные ритмы, ударения, интонации
        self.prosody_adaptor = ProsodyAdaptor(
            lang_dim=lang_dim,
            model_dim=model_dim,
            num_languages=num_languages,
        )

        # Language detector
        self.detector = LanguageDetector()

    def get_lang_id(self, lang_code: str) -> int:
        """Конвертирует код языка в числовой ID."""
        return SUPPORTED_LANGUAGES.get(lang_code, 0)  # default: en

    def detect_language(self, text: str) -> str:
        """Автоматическое определение языка текста."""
        return self.detector.detect(text)

    def forward(
        self,
        lang_ids: torch.Tensor,  # [B] — language IDs
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            lang_ids: [B] tensor of language IDs

        Returns:
            lang_embed: [B, lang_dim] — raw language embedding
            text_bias: [B, text_dim] — bias для text embedding
            model_bias: [B, model_dim] — bias для AdaLN in DiT
        """
        lang_embed = self.lang_embed(lang_ids)  # [B, lang_dim]
        text_bias = self.lang_to_text(lang_embed)  # [B, text_dim]
        model_bias = self.lang_to_model(lang_embed)  # [B, model_dim]

        return lang_embed, text_bias, model_bias


class ProsodyAdaptor(nn.Module):
    """
    Модуль адаптации просодии для target языка.

    Разные языки имеют разные:
    - Темп речи (syllable rate)
    - Паттерны ударений (stress-timed vs syllable-timed)
    - Диапазон pitch
    - Паузы между фразами

    Prosody adaptor модулирует hidden states в DiT,
    "подстраивая" их под целевой язык.
    """

    def __init__(
        self,
        lang_dim: int = 128,
        model_dim: int = 1024,
        num_languages: int = NUM_LANGUAGES,
    ):
        super().__init__()

        # Per-language scaling factors для hidden states
        # Легковесный FiLM-like conditioning
        self.scale_net = nn.Sequential(
            nn.Linear(lang_dim, model_dim // 4),
            nn.GELU(),
            nn.Linear(model_dim // 4, model_dim),
            nn.Sigmoid(),  # scale ∈ (0, 1), центрируем вокруг 0.5
        )

        self.shift_net = nn.Sequential(
            nn.Linear(lang_dim, model_dim // 4),
            nn.GELU(),
            nn.Linear(model_dim // 4, model_dim),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, T, D]
        lang_embed: torch.Tensor,  # [B, lang_dim]
    ) -> torch.Tensor:
        """
        FiLM conditioning: h' = scale * h + shift
        """
        scale = self.scale_net(lang_embed).unsqueeze(1) * 2  # → ~(0, 2)
        shift = self.shift_net(lang_embed).unsqueeze(1)

        return scale * hidden_states + shift


def build_multilingual_vocab(languages: List[str] = None) -> Tuple[Dict[str, int], int]:
    """
    Строит мультиязычный vocab для F5-TTS.

    Подход: объединяем символы всех языков + IPA символы + специальные токены.

    Returns:
        vocab_char_map: dict mapping char → index
        vocab_size: total vocab size
    """
    if languages is None:
        languages = list(SUPPORTED_LANGUAGES.keys())

    vocab = set()

    # Special tokens
    special = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>", " "]
    for s in special:
        vocab.add(s)

    # ASCII printable (English + punctuation)
    for i in range(32, 127):
        vocab.add(chr(i))

    # Chinese pinyin chars (from original F5-TTS)
    pinyin_chars = "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ"
    for c in pinyin_chars:
        vocab.add(c)

    # Cyrillic (Russian, Ukrainian)
    if any(l in languages for l in ["ru", "uk"]):
        for i in range(0x0410, 0x0450):  # А-я
            vocab.add(chr(i))
        vocab.add("ё")
        vocab.add("Ё")
        # Ukrainian specific
        if "uk" in languages:
            for c in "іїєґІЇЄҐ":
                vocab.add(c)

    # Japanese Hiragana + Katakana
    if "ja" in languages:
        for i in range(0x3040, 0x30A0):  # Hiragana
            if chr(i).strip():
                vocab.add(chr(i))
        for i in range(0x30A0, 0x3100):  # Katakana
            if chr(i).strip():
                vocab.add(chr(i))

    # Korean Jamo (basic)
    if "ko" in languages:
        for i in range(0x1100, 0x1200):
            vocab.add(chr(i))
        for i in range(0xAC00, 0xAC00 + 100):  # Sample of Hangul syllables
            vocab.add(chr(i))

    # German/French/Spanish special chars
    if any(l in languages for l in ["de", "fr", "es", "pt", "it"]):
        for c in "àâäéèêëïîôùûüÿçñõãÀÂÄÉÈÊËÏÎÔÙÛÜŸÇÑÕÃßœæŒÆ":
            vocab.add(c)

    # Arabic (basic)
    if "ar" in languages:
        for i in range(0x0621, 0x064B):
            vocab.add(chr(i))

    # Devanagari (Hindi)
    if "hi" in languages:
        for i in range(0x0900, 0x0980):
            if chr(i).strip():
                vocab.add(chr(i))

    # Turkish
    if "tr" in languages:
        for c in "çğıöşüÇĞİÖŞÜ":
            vocab.add(c)

    # Polish
    if "pl" in languages:
        for c in "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ":
            vocab.add(c)

    # IPA symbols (для phoneme-based fallback)
    ipa_symbols = "ɑɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱɤʌɣɰʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑ"
    for c in ipa_symbols:
        vocab.add(c)

    # Sort and create mapping
    vocab_list = sorted(list(vocab))
    vocab_char_map = {char: idx for idx, char in enumerate(vocab_list)}

    return vocab_char_map, len(vocab_list)


def save_multilingual_vocab(filepath: str, languages: List[str] = None):
    """Сохраняет мультиязычный vocab в файл (формат F5-TTS vocab.txt)."""
    vocab_char_map, vocab_size = build_multilingual_vocab(languages)
    with open(filepath, "w", encoding="utf-8") as f:
        for char in sorted(vocab_char_map.keys(), key=lambda x: vocab_char_map[x]):
            f.write(f"{char}\n")
    print(f"Saved multilingual vocab: {vocab_size} tokens → {filepath}")
    return vocab_char_map, vocab_size
