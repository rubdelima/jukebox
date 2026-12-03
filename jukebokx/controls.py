"""English controls from the pinned OmniVoice voice_design.py and non-verbal regex."""
import re

ATTRIBUTES = {
    "gender": ("male", "female"),
    "age": ("child", "teenager", "young adult", "middle-aged", "elderly"),
    "pitch": ("very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"),
    "style": ("whisper",),
    "English accent (English speech only)": (
        "american accent", "british accent", "australian accent", "canadian accent",
        "indian accent", "chinese accent", "korean accent", "japanese accent",
        "portuguese accent", "russian accent",
    ),
}
TAGS = (
    "laughter", "sigh", "confirmation-en", "question-en", "question-ah", "question-oh",
    "question-ei", "question-yi", "surprise-ah", "surprise-oh", "surprise-wa", "surprise-yo",
    "dissatisfaction-hnn",
)


def validate_instruct(value):
    if value is None:
        return None
    tokens = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not tokens:
        raise ValueError("--instruct cannot be empty; omit it to let the model choose a random speaker.")
    valid = {item for group in ATTRIBUTES.values() for item in group}
    unknown = set(tokens) - valid
    if unknown:
        raise ValueError(f"Unknown instruct attributes: {', '.join(sorted(unknown))}. Use --list-attributes.")
    for category, values in ATTRIBUTES.items():
        if len(set(tokens) & set(values)) > 1:
            raise ValueError(f"Choose only one attribute from category: {category}.")
    return ", ".join(tokens)


def list_controls():
    print("OmniVoice speaker attributes (--instruct); these are not named voice IDs.")
    print("Combine attributes from different categories with commas. Omit --instruct for a random speaker.")
    for category, values in ATTRIBUTES.items():
        print(f"  {category}: {', '.join(values)}")
    print("\nInline text tags:")
    print("  " + " ".join(f"[{tag}]" for tag in TAGS))
    print('\nWhisper: --instruct "female, whisper" (not [whisper]). Laughter: [laughter] (not [laugh] or [laugth]).')


def validate_text(text):
    for tag in re.findall(r"\[([^\]]+)\]", text):
        if tag in TAGS or re.fullmatch(r"[A-Z0-2 ]+", tag):
            continue
        if tag == "whisper":
            raise ValueError('[whisper] is not a text tag. Use --instruct "whisper".')
        if tag in {"laugh", "laugth"}:
            raise ValueError(f"[{tag}] is not supported. Use [laughter].")
        raise ValueError(f"Unknown inline tag [{tag}]. Use --list-attributes for valid tags; English phonemes must be uppercase.")
    return text
