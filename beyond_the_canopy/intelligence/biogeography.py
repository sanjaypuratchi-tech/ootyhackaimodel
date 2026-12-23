"""Biogeography, habitat, migration, and location-vs-range intelligence engine.

Given a recognized species and an observer's current GPS coordinates, determines:
- Whether the species is native to the observer's location, a migratory/range-edge
  visitor, or outside its natural range (displaced / migrated / non-local photo)
- All natural habitats, geographic regions where it lives, conservation status,
  activity pattern, and a warm, human-readable naturalist summary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from beyond_the_canopy.models.species_bank import SPECIES_BANK, SpeciesReference


@dataclass(frozen=True)
class RegionProfile:
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


# Biogeographic bounding regions for fast, offline-capable range checks
REGIONS: dict[str, RegionProfile] = {
    "Western Ghats & Nilgiris (India)": RegionProfile("Western Ghats & Nilgiris (India)", 8.0, 21.0, 72.5, 78.5),
    "Indian Subcontinent & South Asia": RegionProfile("Indian Subcontinent & South Asia", 6.0, 36.0, 68.0, 97.5),
    "Southeast Asia": RegionProfile("Southeast Asia", -10.0, 28.0, 92.0, 141.0),
    "East Asia & Himalayas": RegionProfile("East Asia & Himalayas", 20.0, 45.0, 75.0, 135.0),
    "Sub-Saharan Africa": RegionProfile("Sub-Saharan Africa", -35.0, 18.0, -18.0, 52.0),
    "Europe & Northern Eurasia": RegionProfile("Europe & Northern Eurasia", 35.0, 71.0, -10.0, 140.0),
    "North America": RegionProfile("North America", 15.0, 72.0, -168.0, -52.0),
    "Central & South America": RegionProfile("Central & South America", -56.0, 22.0, -92.0, -34.0),
    "Australia & Oceania": RegionProfile("Australia & Oceania", -45.0, -9.0, 112.0, 155.0),
    "Global / Pantropical Oceans": RegionProfile("Global / Pantropical Oceans", -40.0, 45.0, -180.0, 180.0),
}

# Rich ecological metadata per species (scientific_name -> profile)
_SPECIES_ECOLOGY: dict[str, dict[str, Any]] = {
    "Canis lupus familiaris": {
        "regions": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)", "Europe & Northern Eurasia", "North America"],
        "migration": "Domestic / Human-Associated",
        "conservation": "Domestic Species (Watch for feral intrusion in wildlife reserves)",
        "activity": "Diurnal & Nocturnal",
        "note": "Domestic dog — if photographed deep inside a protected forest or national park, feral dogs can pose a real predation and disease risk to native wildlife.",
    },
    "Felis catus": {
        "regions": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)", "Europe & Northern Eurasia", "North America"],
        "migration": "Domestic / Human-Associated",
        "conservation": "Domestic Species (Feral cats impact native birds & amphibians)",
        "activity": "Crepuscular & Nocturnal",
        "note": "Domestic cat — free-ranging or feral individuals near forest edges can hunt small endemic birds, frogs, and reptiles.",
    },
    "Panthera tigris": {
        "regions": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)", "Southeast Asia"],
        "migration": "Territorial Resident (wide-ranging dispersal up to 100+ km)",
        "conservation": "Endangered (IUCN EN)",
        "activity": "Crepuscular & Nocturnal",
        "note": "Apex forest predator strongly tied to dense cover, water sources, and healthy ungulate prey like Sambar and Chital.",
    },
    "Panthera pardus fusca": {
        "regions": ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia"],
        "migration": "Adaptable Resident",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Nocturnal & Crepuscular",
        "note": "Highly adaptable big cat thriving from Nilgiri shola forests to rocky hills and forest-agriculture edges.",
    },
    "Elephas maximus": {
        "regions": ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia", "Southeast Asia"],
        "migration": "Seasonal Corridor Migrant",
        "conservation": "Endangered (IUCN EN)",
        "activity": "Diurnal & Nocturnal",
        "note": "Keystone forest engineer that migrates seasonally along ancestral corridors across the Nilgiri Biosphere Reserve.",
    },
    "Loxodonta africana": {
        "regions": ["Sub-Saharan Africa"],
        "migration": "Seasonal Savanna Migrant",
        "conservation": "Endangered (IUCN EN)",
        "activity": "Diurnal & Crepuscular",
        "note": "Largest land mammal on Earth, native to African savannas, woodlands, and deserts — distinguishable by large fan-shaped ears.",
    },
    "Bos gaurus": {
        "regions": ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia", "Southeast Asia"],
        "migration": "Altitudinal & Seasonal Migrant",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Diurnal & Crepuscular",
        "note": "Largest extant bovine, frequently seen grazing Nilgiri shola-grassland slopes and evergreen forest clearings.",
    },
    "Nilgiritragus hylocrius": {
        "regions": ["Western Ghats & Nilgiris (India)"],
        "migration": "Endemic Montane Resident",
        "conservation": "Endangered (IUCN EN)",
        "activity": "Diurnal",
        "note": "Endemic strictly to high-altitude rocky cliffs and shola grasslands of the Nilgiris and Southern Western Ghats (1,200–2,600 m).",
    },
    "Martes gwatkinsii": {
        "regions": ["Western Ghats & Nilgiris (India)"],
        "migration": "Endemic Canopy Resident",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Diurnal",
        "note": "Rare mustelid endemic solely to the Western Ghats, favoring undisturbed high-elevation shola forests.",
    },
    "Macaca silenus": {
        "regions": ["Western Ghats & Nilgiris (India)"],
        "migration": "Endemic Rainforest Resident",
        "conservation": "Endangered (IUCN EN)",
        "activity": "Diurnal",
        "note": "Arboreal rainforest primate restricted exclusively to fragmented evergreen canopies of the Western Ghats.",
    },
    "Semnopithecus johnii": {
        "regions": ["Western Ghats & Nilgiris (India)"],
        "migration": "Endemic Shola Resident",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Diurnal",
        "note": "Glossy black leaf-eating monkey with golden-brown hood, endemic to the Nilgiri Hills and Western Ghats.",
    },
    "Pavo cristatus": {
        "regions": ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia"],
        "migration": "Resident",
        "conservation": "Least Concern (IUCN LC)",
        "activity": "Diurnal",
        "note": "Widespread across Indian deciduous forests, foothills, and open scrublands.",
    },
    "Buceros bicornis": {
        "regions": ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia", "Southeast Asia"],
        "migration": "Local Canopy Nomad (follows fruiting trees)",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Diurnal",
        "note": "Old-growth rainforest indicator species dependent on tall emergent trees for cavity nesting.",
    },
    "Panthera leo": {
        "regions": ["Sub-Saharan Africa", "Indian Subcontinent & South Asia"],
        "migration": "Territorial Resident",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Nocturnal & Crepuscular",
        "note": "Social big cat of African savannas (with a small relict Asiatic population in Gir Forest, Gujarat, India).",
    },
    "Panthera uncia": {
        "regions": ["East Asia & Himalayas"],
        "migration": "Altitudinal Seasonal Migrant",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Crepuscular",
        "note": "High-alpine predator inhabiting rugged Central Asian and Himalayan mountain ranges above 3,000 m.",
    },
    "Panthera onca": {
        "regions": ["Central & South America"],
        "migration": "Territorial Resident",
        "conservation": "Near Threatened (IUCN NT)",
        "activity": "Nocturnal & Crepuscular",
        "note": "Largest felid of the Americas, closely associated with Amazonian rainforests and Pantanal wetlands.",
    },
    "Ailuropoda melanoleuca": {
        "regions": ["East Asia & Himalayas"],
        "migration": "Altitudinal Resident",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Diurnal & Crepuscular",
        "note": "Bamboo-specialist bear endemic to temperate montane forests of south-central China.",
    },
    "Phascolarctos cinereus": {
        "regions": ["Australia & Oceania"],
        "migration": "Sedentary Arboreal Resident",
        "conservation": "Vulnerable (IUCN VU)",
        "activity": "Nocturnal",
        "note": "Eucalyptus-dependent marsupial native exclusively to eastern and southeastern Australia.",
    },
    "Osphranter rufus": {
        "regions": ["Australia & Oceania"],
        "migration": "Nomadic (follows rainfall)",
        "conservation": "Least Concern (IUCN LC)",
        "activity": "Crepuscular & Nocturnal",
        "note": "Largest marsupial, native to arid and semi-arid Australian grasslands and scrub.",
    },
}

_TAXON_DEFAULT_REGIONS: dict[str, list[str]] = {
    "mammal": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)"],
    "bird": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)"],
    "reptile": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)"],
    "amphibian": ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia"],
    "insect": ["Indian Subcontinent & South Asia", "Western Ghats & Nilgiris (India)"],
}

# Region hints inferred from common name for species not explicitly listed above
_NAME_REGION_HINTS: list[tuple[tuple[str, ...], list[str]]] = [
    (("nilgiri", "malabar", "purple frog", "lion-tailed", "southern birdwing"), ["Western Ghats & Nilgiris (India)"]),
    (("indian", "bengal", "sambar", "chital", "sloth bear", "dhole", "asian", "king cobra", "mugger"), ["Western Ghats & Nilgiris (India)", "Indian Subcontinent & South Asia"]),
    (("african", "giraffe", "zebra", "cheetah", "gorilla", "chimpanzee"), ["Sub-Saharan Africa"]),
    (("american", "bald eagle", "raccoon", "cougar", "white-tailed", "monarch"), ["North America"]),
    (("scarlet macaw", "toucan", "red-eyed tree frog", "jaguar"), ["Central & South America"]),
    (("european", "eurasian", "common blackbird"), ["Europe & Northern Eurasia"]),
    (("gray wolf", "red fox", "brown bear", "barn owl", "peregrine", "flamingo"), ["Europe & Northern Eurasia", "North America", "Indian Subcontinent & South Asia"]),
    (("red panda", "snow leopard", "giant panda"), ["East Asia & Himalayas"]),
    (("koala", "kangaroo"), ["Australia & Oceania"]),
    (("sea turtle",), ["Global / Pantropical Oceans"]),
]


def _distance_to_box_km(lat: float, lon: float, box: RegionProfile) -> float:
    """Approximate minimum great-circle distance (km) from (lat, lon) to a geographic bounding box."""
    clamped_lat = max(box.lat_min, min(box.lat_max, lat))
    clamped_lon = max(box.lon_min, min(box.lon_max, lon))
    if clamped_lat == lat and clamped_lon == lon:
        return 0.0
    r = 6371.0
    p1, p2 = math.radians(lat), math.radians(clamped_lat)
    dp = math.radians(clamped_lat - lat)
    dl = math.radians(clamped_lon - lon)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 1)


def _find_species_ref(common_name: str | None, scientific_name: str | None) -> SpeciesReference | None:
    cn = (common_name or "").strip().lower()
    sn = (scientific_name or "").strip().lower()
    for sp in SPECIES_BANK:
        if sn and sp.scientific_name.lower() == sn:
            return sp
        if cn and sp.common_name.lower() == cn:
            return sp
    return None


def _infer_regions(sp: SpeciesReference) -> list[str]:
    if sp.scientific_name in _SPECIES_ECOLOGY:
        return _SPECIES_ECOLOGY[sp.scientific_name]["regions"]
    low = sp.common_name.lower()
    for keywords, regs in _NAME_REGION_HINTS:
        if any(k in low for k in keywords):
            return regs
    return _TAXON_DEFAULT_REGIONS.get(sp.taxon_group, ["Indian Subcontinent & South Asia"])


def analyze_species_biogeography(
    common_name: str | None,
    scientific_name: str | None,
    latitude: float | None = None,
    longitude: float | None = None,
    observed_habitat: str | None = None,
) -> dict[str, Any] | None:
    """Return habitat, native regions, migration profile, and location-vs-range match."""
    sp = _find_species_ref(common_name, scientific_name)
    if sp is None or sp.is_non_animal:
        return None

    eco = _SPECIES_ECOLOGY.get(sp.scientific_name, {})
    native_regions = _infer_regions(sp)
    habitats_human = [h.replace("_", " ").title() for h in sp.habitats]
    migration = eco.get("migration", "Resident / Local Dispersal")
    conservation = eco.get("conservation", "Protected / Sensitive" if sp.is_sensitive else "Evaluated Wild Species")
    activity = eco.get("activity", "Diurnal / Crepuscular")
    naturalist_note = eco.get(
        "note",
        f"Naturally inhabits {', '.join(habitats_human)} across {', '.join(native_regions)}.",
    )

    result: dict[str, Any] = {
        "common_name": sp.common_name,
        "scientific_name": sp.scientific_name,
        "taxon_group": sp.taxon_group.title(),
        "typical_habitats": habitats_human,
        "native_regions": native_regions,
        "migration_profile": migration,
        "conservation_status": conservation,
        "activity_pattern": activity,
        "is_sensitive": sp.is_sensitive,
        "naturalist_note": naturalist_note,
        "location_checked": False,
        "location_status": "location_not_provided",
        "location_verdict": (
            f"Naturally lives in {', '.join(native_regions)} ({', '.join(habitats_human)}). "
            "Share your current location to check if this species is native to your area or migrated from elsewhere."
        ),
        "distance_to_native_range_km": None,
        "habitat_match": None,
    }

    if observed_habitat:
        oh = observed_habitat.strip().lower().replace(" ", "_")
        matched_hab = any(oh in h or h in oh for h in sp.habitats)
        result["habitat_match"] = matched_hab

    if latitude is not None and longitude is not None:
        result["location_checked"] = True
        dists = []
        for reg_name in native_regions:
            box = REGIONS.get(reg_name)
            if box:
                dists.append((reg_name, _distance_to_box_km(latitude, longitude, box)))
        if dists:
            nearest_reg, min_dist = min(dists, key=lambda x: x[1])
            result["distance_to_native_range_km"] = min_dist
            result["nearest_native_region"] = nearest_reg
            if min_dist == 0.0:
                result["location_status"] = "native_to_area"
                result["location_verdict"] = (
                    f"Yes — {sp.common_name} is native to your region ({nearest_reg}). "
                    f"Look for it in {', '.join(habitats_human)} habitats."
                )
            elif min_dist <= 500.0 or (min_dist <= 1500.0 and "migrant" in migration.lower()):
                result["location_status"] = "migratory_or_range_edge"
                result["location_verdict"] = (
                    f"Possible migratory or range-edge sighting (~{min_dist:.0f} km from {nearest_reg}). "
                    f"This species has a '{migration}' pattern and normally lives in {', '.join(habitats_human)}."
                )
            else:
                result["location_status"] = "outside_natural_range"
                result["location_verdict"] = (
                    f"Outside natural range (~{min_dist:.0f} km from {nearest_reg}). "
                    f"{sp.common_name} normally lives in {', '.join(native_regions)} ({', '.join(habitats_human)}). "
                    "If recorded wild at your coordinates, this could indicate habitat displacement, migration shift, or a non-local photo."
                )

    return result
