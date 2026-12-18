"""Unified 22-class category space shared by the six X-ray datasets.

Every source label is mapped to one unified category; labels without a unified
category (HiXray ``Cosmetic``) are dropped. Each dataset only annotates a subset
of the unified space (``DATASET_CATEGORIES``); during training the classification
loss and during evaluation the predictions are restricted to that subset.
"""
from __future__ import annotations

DATASETS = ("CLCXray", "DvXray", "SIXray", "HiXray", "PIDray", "PIXray")

# unified category -> source labels (matched case-, space-, '_'- and '-'-insensitively)
CATEGORY_SOURCES = {
    "Firearm": ["Gun", "Firearm", "Handgun"],
    "Bullet": ["Bullet"],
    "Explosive": ["Explosive", "Fireworks"],
    "Knife": ["Knife", "Folding Knife", "Straight Knife", "Utility Knife",
              "Multi-tool Knife / Swiss Army Knife", "Dagger", "SwissArmyKnife"],
    "Blade": ["Blade", "Razor Blade", "Razor_blade", "Saw Blade", "Saw_blade"],
    "Scissors": ["Scissors", "Scissor"],
    "Hammer": ["Hammer"],
    "Wrench": ["Wrench"],
    "Pliers": ["Pliers"],
    "Screwdriver": ["Screwdriver"],
    "Bat": ["Baton", "Bat"],
    "Handcuffs": ["Handcuffs", "HandCuffs"],
    "Dart": ["Dart"],
    "Lighter": ["Lighter", "Nonmetallic_Lighter", "Nonmetallic Lighter"],
    "Battery": ["Battery"],
    "Powerbank": ["Power Bank", "Powerbank", "Portable_Charger", "Portable_Charger_1", "Portable_Charger_2"],
    "Phone": ["Mobile Phone", "Mobile_Phone", "Phone"],
    "Laptop": ["Laptop"],
    "Tablet": ["Tablet"],
    "Liquid container": ["Water", "Bottle", "Cans", "Carton Drinks", "CartonDrinks", "Glass Bottle", "GlassBottle",
                         "Plastic Bottle", "PlasticBottle", "Vacuum Cup", "VacuumCup", "Tin", "Metal Can",
                         "Metal Cup", "Alcohol"],
    "Sprayer": ["Spray Cans", "SprayCans", "Sprayer"],
    "Pressure": ["Pressure", "Pressure Vessel", "Pressure_vessel"],
}
CATEGORIES = tuple(CATEGORY_SOURCES)  # class index i <-> CATEGORIES[i]
assert len(CATEGORIES) == 22

DATASET_CATEGORIES = {
    "CLCXray": ["Knife", "Blade", "Scissors", "Liquid container", "Sprayer"],
    "DvXray": ["Firearm", "Explosive", "Knife", "Blade", "Scissors", "Hammer", "Wrench", "Pliers", "Screwdriver",
               "Bat", "Dart", "Lighter", "Battery", "Pressure"],
    "SIXray": ["Firearm", "Knife", "Scissors", "Wrench", "Pliers"],
    "HiXray": ["Lighter", "Powerbank", "Phone", "Laptop", "Tablet", "Liquid container"],
    "PIDray": ["Firearm", "Bullet", "Knife", "Scissors", "Hammer", "Wrench", "Pliers", "Bat", "Handcuffs", "Lighter",
               "Powerbank", "Sprayer"],
    "PIXray": ["Firearm", "Explosive", "Knife", "Blade", "Scissors", "Hammer", "Wrench", "Pliers", "Screwdriver",
               "Bat", "Dart", "Lighter", "Battery", "Pressure"],
}

# Source labels that are deliberately outside the unified space.
EXCLUDED_LABELS = {"HiXray": {"Cosmetic"}}


def _normalize(name: str) -> str:
    return str(name).strip().lower().replace("_", " ").replace("-", " ")


_SOURCE_TO_UNIFIED = {_normalize(s): c for c, sources in CATEGORY_SOURCES.items() for s in sources}


def to_unified(label: str) -> str | None:
    """Unified category of a source label, or None if the label is dropped."""
    return _SOURCE_TO_UNIFIED.get(_normalize(label))


def class_mask(dataset: str, names=CATEGORIES):
    """0/1 list over ``names`` marking the classes annotated by ``dataset``."""
    annotated = set(DATASET_CATEGORIES[dataset])
    return [1.0 if n in annotated else 0.0 for n in names]
