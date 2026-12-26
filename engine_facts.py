"""Single source of truth for CortexLab simulation counts, topics, playlists, and SEO metadata."""

ENGINE_PLAYLISTS = {
    "optical_caustics_chamber": "Optical Caustics Lab",
    "ellipse_focal_convergence": "Geometry & Reflection Proofs",
    "chaos_butterfly_pendulums": "Chaos Theory & Pendulums",
    "growth_resonance_arena": "Physics Growth Simulations",
    "harmonic_hex_prism": "Harmonic Loops & Polyrhythms",
    "fractal_polygon_dive": "Geometry & Reflection Proofs",
    "gravity_portal_mirror": "Geometry & Reflection Proofs",
    "orbital_constellation_web": "Harmonic Loops & Polyrhythms",
    "harmonic_dna_ribbon": "Harmonic Loops & Polyrhythms",
    "quantum_bounce_chamber": "Harmonic Loops & Polyrhythms",
}

ENGINE_HASHTAGS = {
    "optical_caustics_chamber": ["#shorts", "#physics", "#optics", "#caustics", "#simulation"],
    "ellipse_focal_convergence": ["#shorts", "#maths", "#geometry", "#physics", "#simulation"],
    "chaos_butterfly_pendulums": ["#shorts", "#physics", "#chaos", "#doublependulum", "#simulation"],
    "growth_resonance_arena": ["#shorts", "#physics", "#satisfying", "#resonance", "#simulation"],
    "harmonic_hex_prism": ["#shorts", "#polyrhythm", "#physics", "#satisfying", "#harmonic"],
    "fractal_polygon_dive": ["#shorts", "#maths", "#fractal", "#geometry", "#satisfying"],
    "gravity_portal_mirror": ["#shorts", "#physics", "#gravity", "#maths", "#simulation"],
    "orbital_constellation_web": ["#shorts", "#polyrhythm", "#orbits", "#harmonic", "#maths"],
    "harmonic_dna_ribbon": ["#shorts", "#waves", "#physics", "#harmonic", "#3d"],
    "quantum_bounce_chamber": ["#shorts", "#geometry", "#maths", "#chords", "#satisfying"],
}

_ELLIPSE_VOLLEYS = {
    "vertical_whisper_dome": [1, 3, 6, 10, 15, 24, 36, 54, 80, 120],
    "twin_focus_exchange": [1, 2, 4, 8, 13, 21, 34, 55, 89, 130],
    "fibonacci_focal_pulse": [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144],
}

_PORTAL_VOLLEYS = {
    "symmetric_waves": [2, 4, 6, 10, 14, 20, 24],
    "mirror_cascade": [2, 4, 8, 12, 16, 22, 26],
    "fibonacci_pulse": [2, 3, 5, 8, 13, 21, 28],
}

_ARENA_SIDES = {
    "hex_expanding_core": ("hexagon", 6),
    "octa_resonance_fill": ("octagon", 8),
    "harmonic_ring_bloom": ("circle", 0),
}


def get_engine_facts(engine_id: str, variant: str = "") -> dict:
    """Return exact mathematical counts and context used by the rendering engine."""
    if engine_id == "optical_caustics_chamber":
        return {
            "primary_number": 1000,
            "primary_unit": "rays",
            "summary": "1, 10, 100, and 1,000 simulated light rays with 4 bounces inside a curved mirror.",
            "physics_explainer": "Straight reflected rays envelope into a bright caustic cusp because neighboring rays bunch together along the curve.",
        }
    if engine_id == "ellipse_focal_convergence":
        volleys = _ELLIPSE_VOLLEYS.get(variant, _ELLIPSE_VOLLEYS["fibonacci_focal_pulse"])
        total = sum(volleys)
        return {
            "primary_number": total,
            "primary_unit": "orbs",
            "waves": len(volleys),
            "summary": f"Exactly {total} orbs across {len(volleys)} waves launch from one focus of an ellipse and converge simultaneously at the second focus.",
            "physics_explainer": "Every path from one ellipse focus to the wall and back to the other focus has the exact same total length (2a), so all orbs arrive together.",
        }
    if engine_id == "chaos_butterfly_pendulums":
        return {
            "primary_number": 60,
            "primary_unit": "double pendulums",
            "spread_deg": 0.0002,
            "summary": "60 double pendulums integrated with RK4 start separated by exactly 0.0002 degrees.",
            "physics_explainer": "Double pendulums show exponential sensitivity to initial conditions (Lyapunov chaos), turning a microscopic offset into completely different trajectories.",
        }
    if engine_id == "growth_resonance_arena":
        shape, sides = _ARENA_SIDES.get(variant, ("circle", 0))
        return {
            "primary_number": 100,
            "primary_unit": "% fill",
            "shape": shape,
            "sides": sides,
            "summary": f"1 bouncing orb under gravity grows on every elastic collision inside a {shape} arena until reaching 100% fill.",
            "physics_explainer": "As the orb grows, its free travel distance shrinks, raising bounce frequency and musical pitch nonlinearly.",
        }
    if engine_id == "harmonic_hex_prism":
        return {
            "primary_number": 397,
            "primary_unit": "spheres",
            "summary": "397 spheres (hex radius 11 lattice) oscillate in integer harmonic frequencies for a seamless loop.",
            "physics_explainer": "Each group completes an integer number of bounces per cycle, so phase drift creates waves before snapping back into perfect alignment.",
        }
    if engine_id == "fractal_polygon_dive":
        return {
            "primary_number": 9,
            "primary_unit": "nested layers",
            "summary": "9 nested rotating geometric chambers scaled inward exponentially, followed by a reverse fly-out.",
            "physics_explainer": "Exponential camera scaling keeps each nested polygon visually consistent as vertex-to-vertex chords weave star geometry.",
        }
    if engine_id == "gravity_portal_mirror":
        volleys = _PORTAL_VOLLEYS.get(variant, _PORTAL_VOLLEYS["fibonacci_pulse"])
        total = sum(volleys)
        return {
            "primary_number": total,
            "primary_unit": "orbs",
            "waves": len(volleys),
            "summary": f"Exactly {total} falling orbs across {len(volleys)} waves reflect off a parabolic mirror curve into the center portal (0% to 100% charge).",
            "physics_explainer": "A parabolic reflector solves a differential slope condition so vertical falling paths redirect straight toward the focal portal.",
        }
    if engine_id == "orbital_constellation_web":
        return {
            "primary_number": 24,
            "primary_unit": "orbits",
            "summary": "24 concentric harmonic orbits at integer frequency ratios weave dynamic constellation chords in a seamless loop.",
            "physics_explainer": "Integer frequency ratios guarantee temporary geometric alignments (mandalas) at fractional cycles before returning to the start state.",
        }
    if engine_id == "harmonic_dna_ribbon":
        return {
            "primary_number": 48,
            "primary_unit": "spheres",
            "pairs": 24,
            "summary": "48 spheres (24 linked pairs) oscillate in phase-shifted standing waves forming a 3D double helix loop.",
            "physics_explainer": "Linearly incremented oscillation frequencies across vertical rungs create traveling helical interference waves that re-sync periodically.",
        }
    if engine_id == "quantum_bounce_chamber":
        return {
            "primary_number": 14,
            "primary_unit": "linear chords",
            "summary": "14 phase-locked spheres move strictly along straight harmonic axes inside a polygonal chamber, blooming curved patterns.",
            "physics_explainer": "Even purely linear sinusoidal motions produce apparent circular and floral envelopes (like a Tusi couple) when evenly spaced in angle.",
        }
    return {
        "primary_number": 100,
        "primary_unit": "elements",
        "summary": "Original procedural physics and geometry simulation.",
        "physics_explainer": "Mathematical rules and phase synchronization turn simple equations into emergent visual order.",
    }


def get_playlist_title(engine_id: str) -> str:
    return ENGINE_PLAYLISTS.get(engine_id, "CortexLab Physics Simulations")


def get_hashtags(engine_id: str, limit: int = 5) -> list:
    tags = list(ENGINE_HASHTAGS.get(engine_id, ["#shorts", "#physics", "#maths", "#simulation"]))
    if "#shorts" not in tags:
        tags.insert(0, "#shorts")
    return tags[:limit]


ENGINE_EMOJIS = {
    "optical_caustics_chamber": "🔬",
    "ellipse_focal_convergence": "📐",
    "chaos_butterfly_pendulums": "⚛️",
    "growth_resonance_arena": "⚛️",
    "harmonic_hex_prism": "🌌",
    "fractal_polygon_dive": "📐",
    "gravity_portal_mirror": "🌌",
    "orbital_constellation_web": "🌌",
    "harmonic_dna_ribbon": "🔬",
    "quantum_bounce_chamber": "⚛️",
}


def get_science_emoji(engine_id: str) -> str:
    """Return one clean, professional science emoji (zero spam clutter)."""
    return ENGINE_EMOJIS.get(engine_id, "⚛️")


def format_yt_title(hook_ascii: str, engine_id: str, max_len: int = 62) -> str:
    """Format high-CTR YouTube Shorts title with at most one leading science emoji."""
    emoji = get_science_emoji(engine_id)
    base = " ".join(str(hook_ascii or "").split()).strip()
    candidate = f"{emoji} {base}" if base and not base.startswith(emoji) else base
    return candidate[:max_len].strip()

