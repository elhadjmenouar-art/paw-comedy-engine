"""Strict physics & mathematics niche-lock validation guards (blocks topic drift and off-niche terms)."""

import re
from typing import Tuple
import config

# Forbidden non-science, legacy, or spammy terms (word-boundary matched where alphabetic)
_OFF_NICHE_TERMS = (
    "cat", "cats", "kitten", "dog", "dogs", "puppy", "pet", "pets", "paw", "paws",
    "parrot", "vet", "turkey", "fries", "meme", "memes", "comedy", "prank", "funny",
    "betrayal", "mindshift", "horoscope", "astrology", "zodiac", "tarot",
    "crypto", "bitcoin", "forex", "casino", "betting", "gambling", "giveaway",
    "celebrity", "gossip", "politics", "election", "recipe", "cooking", "makeup",
    "fashion", "workout", "fitness", "relationship", "dating", "sub4sub",
    "basketball", "bella ciao",
)

# At least one genuine physics/math/geometry/simulation term must appear in metadata
_SCIENCE_ANCHORS = (
    "physics", "math", "maths", "geometry", "geometric", "optics", "optical",
    "caustic", "caustics", "ray", "rays", "mirror", "ellipse", "focus", "focal",
    "parabola", "parabolic", "pendulum", "chaos", "lyapunov", "gravity", "orbit",
    "orbits", "orbital", "harmonic", "resonance", "wave", "waves", "helix",
    "fractal", "polygon", "hexagon", "octagon", "chord", "chords", "sphere",
    "spheres", "orb", "orbs", "prism", "lattice", "simulation", "energy",
    "bounce", "reflection", "spectrum", "quantum", "frequency", "phase",
    "mandala", "portal", "differential", "convergence", "interference", "angle",
    "degree", "degrees", "layer", "layers", "sync", "loop", "spiral", "curve",
    "light", "beam", "beams", "crystal", "pattern", "patterns", "shape", "shapes",
    "dna", "star", "laser", "prism",
)

_OFF_NICHE_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in _OFF_NICHE_TERMS) + r")\b",
    re.I,
)
_SCIENCE_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in _SCIENCE_ANCHORS) + r")\b",
    re.I,
)


def _valid_engine_ids() -> set:
    return {str(e.get("id") or "") for e in config.SPEC.get("engines", []) if e.get("id")}


def validate_text_in_niche(text: str, require_anchor: bool = True) -> Tuple[bool, str]:
    """Validate that a title/description/reply stays locked to physics & math."""
    raw = str(text or "").strip()
    if not raw:
        return False, "Empty text rejected by niche guard."

    low = raw.lower()
    for banned in config.SPEC.get("banned_reference_phrases", []):
        if banned and str(banned).lower() in low:
            return False, f"Banned reference phrase detected: '{banned}'."

    m = _OFF_NICHE_RE.search(raw)
    if m:
        return False, f"Off-niche/legacy keyword blocked: '{m.group(0)}'."

    if require_anchor and not _SCIENCE_RE.search(raw):
        return False, "Missing physics/math domain anchor."

    return True, "ok"


def validate_episode_niche_lock(
    engine_id: str,
    title: str,
    description: str,
    category_id: str = config.CHANNEL_CATEGORY_ID,
    tags: list = None,
) -> Tuple[bool, str]:
    """Strict pre-queue and pre-upload validation gate for CortexLabYT Shorts."""
    if str(category_id) != "28":
        return False, f"Invalid categoryId '{category_id}' (must be '28' Science & Technology)."

    valid_engines = _valid_engine_ids()
    if engine_id and engine_id not in valid_engines:
        return False, f"Unknown/unapproved engine_id '{engine_id}'."

    ok_t, r_t = validate_text_in_niche(title, require_anchor=True)
    if not ok_t:
        return False, f"Title failed niche-lock: {r_t}"

    ok_d, r_d = validate_text_in_niche(description, require_anchor=True)
    if not ok_d:
        return False, f"Description failed niche-lock: {r_d}"

    if tags:
        joined_tags = " ".join(str(t) for t in tags)
        ok_g, r_g = validate_text_in_niche(joined_tags, require_anchor=False)
        if not ok_g:
            return False, f"Tags failed niche-lock: {r_g}"

    return True, "ok"
