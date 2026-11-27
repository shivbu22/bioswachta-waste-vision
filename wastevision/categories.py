"""Waste categories and handling guidance, mapped to BioSwachta's
Reuse / Recycle / Reduce model."""
from __future__ import annotations

LOW_CONFIDENCE_THRESHOLD = 0.5

CATEGORIES: dict[str, dict] = {
    "wet": {
        "label": "Wet waste",
        "stream": "compost",
        "model_3r": "Reduce",
        "action": "Compost it",
        "instruction": (
            "Wet / organic waste (food scraps, peels, garden waste) goes to "
            "composting. Keep it in the green bin, no plastic mixed in."
        ),
    },
    "dry": {
        "label": "Dry waste",
        "stream": "general",
        "model_3r": "Reduce",
        "action": "General dry waste",
        "instruction": (
            "Dry non-recyclable waste (soiled paper, wrappers, dust). Keep it "
            "dry and bagged separately from wet waste."
        ),
    },
    "recyclable": {
        "label": "Recyclable",
        "stream": "sell-scrap",
        "model_3r": "Recycle / Reuse",
        "action": "Sell as scrap",
        "instruction": (
            "Clean plastic, metal and glass has scrap value. Rinse it, keep it "
            "dry, and hand it over as scrap — do not mix with wet waste."
        ),
    },
    "hazardous": {
        "label": "Hazardous",
        "stream": "special-handling",
        "model_3r": "Special handling",
        "action": "Isolate it and hand to authorised disposal",
        "instruction": (
            "Batteries, chemicals, e-waste and medical waste must never be "
            "mixed. Seal it and hand it to the collector separately."
        ),
    },
}

CATEGORY_NAMES = sorted(CATEGORIES.keys())


def guidance_for(category: str) -> dict:
    """Return the guidance block for a category (raises KeyError if unknown)."""
    g = CATEGORIES[category]
    return {
        "category_label": g["label"],
        "stream": g["stream"],
        "model_3r": g["model_3r"],
        "action": g["action"],
        "instruction": g["instruction"],
    }


def is_low_confidence(confidence: float, threshold: float = LOW_CONFIDENCE_THRESHOLD) -> bool:
    """Below the threshold the collector must confirm the category by eye."""
    return confidence < threshold
