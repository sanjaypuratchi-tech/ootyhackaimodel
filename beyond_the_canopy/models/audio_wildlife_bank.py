"""Curated zero-shot bioacoustic reference bank for LAION-CLAP wildlife audio recognition.

Covers Western Ghats / Nilgiris & global wildlife vocalizations (including species absent
from AudioSet-527 such as elephants, monkeys/macaques, langurs, tigers, leopards, peafowl,
hornbills, deer, and bears) plus explicit non-wildlife / musical-instrument / ambient noise
classes so a musical trumpet is never confused with an elephant trumpet.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AudioWildlifeClass:
    common_name: str
    scientific_name: str | None
    taxon_group: str
    prompts: tuple[str, ...]
    is_non_wildlife: bool = False


AUDIO_WILDLIFE_BANK: list[AudioWildlifeClass] = [
    # --- Mammals (Primates, Elephants, Big Cats, Canids, Bears, Ungulates) ---
    AudioWildlifeClass(
        "Asian Elephant",
        "Elephas maximus",
        "mammal",
        (
            "sound of an elephant trumpeting loudly and rumbling in the forest",
            "wild elephant trumpet call and low growl vocalization",
            "bioacoustic recording of Asian elephant trumpeting",
        ),
    ),
    AudioWildlifeClass(
        "Bonnet Macaque (Monkey)",
        "Macaca radiata",
        "mammal",
        (
            "sound of a monkey chattering, screeching, and calling in the forest",
            "macaque monkey vocalization, shrill barks and primate chatter",
            "wild monkeys screaming, squeaking, and calling in trees",
        ),
    ),
    AudioWildlifeClass(
        "Nilgiri Langur",
        "Semnopithecus johnii",
        "mammal",
        (
            "deep booming whooping call of a langur monkey in montane forest",
            "primate langur loud territorial whoop and bark vocalization",
            "forest langur monkey hooting and alarm calls",
        ),
    ),
    AudioWildlifeClass(
        "African Lion",
        "Panthera leo",
        "mammal",
        (
            "deep resonant low-frequency roar of a lion",
            "wild lion roaring, snarling, and growling loudly",
            "bioacoustic recording of African lion chest roar",
        ),
    ),
    AudioWildlifeClass(
        "Bengal Tiger",
        "Panthera tigris",
        "mammal",
        (
            "sound of a Bengal tiger roaring and growling in the jungle",
            "wild tiger deep snarl, chuffing, and territorial roar",
            "bioacoustic recording of a tiger vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Indian Leopard",
        "Panthera pardus fusca",
        "mammal",
        (
            "raspy sawing cough call of a leopard at night",
            "wild leopard growling, snarling, and sawing vocalization",
            "bioacoustic recording of leopard territorial sawing call",
        ),
    ),
    AudioWildlifeClass(
        "Gray Wolf",
        "Canis lupus",
        "mammal",
        (
            "sound of a wolf howling in the wilderness",
            "pack of wolves howling and baying at night",
            "bioacoustic recording of a lone wolf howl",
        ),
    ),
    AudioWildlifeClass(
        "Dhole (Asiatic Wild Dog)",
        "Cuon alpinus",
        "mammal",
        (
            "high-pitched whistling and yipping call of Asiatic wild dogs",
            "dhole wild dog whistle vocalization in forest",
            "wild canid whistling and yelping pack call",
        ),
    ),
    AudioWildlifeClass(
        "Golden Jackal",
        "Canis aureus",
        "mammal",
        (
            "high-pitched wailing howl and yapping of golden jackals at dusk",
            "jackal pack howling and yipping chorus",
            "bioacoustic recording of jackal vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Sloth Bear",
        "Melursus ursinus",
        "mammal",
        (
            "loud huffing, grunting, and roaring of a bear",
            "wild bear growling, snorting, and vocalizing in forest",
            "bioacoustic recording of bear grunts and growls",
        ),
    ),
    AudioWildlifeClass(
        "Sambar Deer",
        "Rusa unicolor",
        "mammal",
        (
            "sharp metallic alarm bark of a sambar deer in the forest",
            "deer barking alarm call in tropical woodland",
            "bioacoustic recording of deer alarm vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Indian Muntjac (Barking Deer)",
        "Muntiacus muntjak",
        "mammal",
        (
            "repeated sharp dog-like bark of a muntjac barking deer in the forest",
            "barking deer alarm call echoing in woodland",
            "bioacoustic recording of muntjac deer barking",
        ),
    ),
    AudioWildlifeClass(
        "Indian Wild Boar",
        "Sus scrofa cristatus",
        "mammal",
        (
            "grunting, snorting, and squealing of a wild boar or pig",
            "wild pig oinking and grunting in forest undergrowth",
            "bioacoustic recording of boar vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Domestic Dog",
        "Canis lupus familiaris",
        "mammal",
        (
            "sound of a domestic dog barking loudly",
            "dog barking, yapping, and woofing",
            "recording of a pet dog bark",
        ),
    ),
    AudioWildlifeClass(
        "Domestic / Wild Cat",
        "Felis catus",
        "mammal",
        (
            "sound of a cat meowing, purring, and yowling",
            "feline meow and purr vocalization",
            "recording of a cat meowing",
        ),
    ),
    AudioWildlifeClass(
        "Domestic Cattle",
        "Bos taurus",
        "mammal",
        (
            "sound of a cow mooing and lowing",
            "cattle bellowing and mooing in pasture",
            "recording of a cow moo",
        ),
    ),
    AudioWildlifeClass(
        "Domestic Horse",
        "Equus ferus caballus",
        "mammal",
        (
            "sound of a horse neighing and whinnying",
            "horse whinny and snort vocalization",
            "recording of a horse neigh",
        ),
    ),
    AudioWildlifeClass(
        "Domestic Goat",
        "Capra hircus",
        "mammal",
        (
            "sound of a goat bleating",
            "goat maa bleat vocalization",
            "recording of a goat bleating",
        ),
    ),
    AudioWildlifeClass(
        "Domestic Sheep",
        "Ovis aries",
        "mammal",
        (
            "sound of a sheep baaing and bleating",
            "flock of sheep bleating",
            "recording of a sheep bleat",
        ),
    ),
    AudioWildlifeClass(
        "Humpback Whale",
        "Megaptera novaeangliae",
        "mammal",
        (
            "underwater whale song with haunting moans and clicks",
            "humpback whale singing underwater",
            "marine bioacoustic recording of whale vocalization",
        ),
    ),
    # --- Birds ---
    AudioWildlifeClass(
        "Red Junglefowl",
        "Gallus gallus",
        "bird",
        (
            "sound of a rooster crowing cock-a-doodle-doo and chicken clucking",
            "junglefowl or domestic rooster crow and hen cackling",
            "farmyard chicken clucking and rooster crowing",
        ),
    ),
    AudioWildlifeClass(
        "Indian Peafowl",
        "Pavo cristatus",
        "bird",
        (
            "loud nasal trumpeting honk call of a peacock",
            "peafowl crying may-awe loudly in forest",
            "bioacoustic recording of peacock vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Barn Owl (Strigiformes)",
        "Tyto alba",
        "bird",
        (
            "sound of an owl hooting at night in the forest",
            "nocturnal owl hoot and screech call",
            "bioacoustic recording of wild owl hooting",
        ),
    ),
    AudioWildlifeClass(
        "House Crow",
        "Corvus splendens",
        "bird",
        (
            "sound of a crow cawing and raven croaking",
            "crows cawing loudly in trees",
            "bioacoustic recording of crow vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Rock Pigeon",
        "Columba livia",
        "bird",
        (
            "sound of a pigeon or dove cooing softly",
            "dove cooing call in trees",
            "bioacoustic recording of pigeon coo",
        ),
    ),
    AudioWildlifeClass(
        "Mallard Duck",
        "Anas platyrhynchos",
        "bird",
        (
            "sound of a duck quacking on water",
            "wild ducks quacking in wetland",
            "bioacoustic recording of duck quack",
        ),
    ),
    AudioWildlifeClass(
        "Wild Goose",
        "Anser anser",
        "bird",
        (
            "sound of wild geese honking in flight",
            "goose honking call near lake",
            "bioacoustic recording of goose honk",
        ),
    ),
    AudioWildlifeClass(
        "Asian Koel",
        "Eudynamys scolopaceus",
        "bird",
        (
            "rising melodic ku-oo ku-oo call of a cuckoo or Asian koel",
            "cuckoo bird singing in forest canopy",
            "bioacoustic recording of cuckoo vocalization",
        ),
    ),
    AudioWildlifeClass(
        "Flameback Woodpecker",
        "Dinopium benghalense",
        "bird",
        (
            "rapid drumming tapping of a woodpecker on a tree trunk",
            "woodpecker pecking wood and calling in forest",
            "bioacoustic recording of woodpecker drumming",
        ),
    ),
    AudioWildlifeClass(
        "Wild Songbird (Passeriformes)",
        "Turdus merula",
        "bird",
        (
            "melodic chirping, tweeting, and singing of a forest songbird",
            "wild bird vocalization and morning bird song",
            "bioacoustic recording of passerine bird chirping",
        ),
    ),
    # --- Amphibians, Reptiles & Insects ---
    AudioWildlifeClass(
        "Indian Bullfrog",
        "Hoplobatrachus tigerinus",
        "amphibian",
        (
            "sound of frogs croaking and ribbiting near water at night",
            "amphibian frog chorus croaking in wetland",
            "bioacoustic recording of frog croak",
        ),
    ),
    AudioWildlifeClass(
        "Indian Cobra / Snake",
        "Naja naja",
        "reptile",
        (
            "sharp hissing and rattling sound of a snake",
            "snake hiss warning vocalization",
            "bioacoustic recording of snake hissing",
        ),
    ),
    AudioWildlifeClass(
        "Field Cricket (Gryllidae)",
        None,
        "insect",
        (
            "rhythmic high-pitched chirping of crickets at night",
            "nighttime cricket stridulation chorus",
            "bioacoustic recording of field crickets chirping",
        ),
    ),
    AudioWildlifeClass(
        "Forest Insect / Cicada",
        None,
        "insect",
        (
            "loud continuous buzzing whine of forest cicadas",
            "cicada insect chorus buzzing in trees",
            "bioacoustic recording of cicadas",
        ),
    ),
    AudioWildlifeClass(
        "Honeybee / Wasp",
        "Apis mellifera",
        "insect",
        (
            "buzzing hum of bees or wasps flying",
            "swarm of honeybees buzzing",
            "bioacoustic recording of bee buzz",
        ),
    ),
    # --- Explicit Non-Wildlife / Musical Instruments / Ambient Noise ---
    AudioWildlifeClass(
        "Musical Brass Trumpet / Instrument",
        None,
        "noise",
        (
            "musical brass trumpet or horn playing a musical melody in a band or orchestra",
            "jazz or classical trumpet musical instrument solo performance",
            "instrumental music played on a brass wind instrument",
        ),
        is_non_wildlife=True,
    ),
    AudioWildlifeClass(
        "Wind and Rain Ambience",
        None,
        "noise",
        (
            "sound of wind blowing through trees and heavy rain falling",
            "thunderstorm, rainfall, and ambient forest wind noise with no animals",
            "environmental weather noise, wind and rain",
        ),
        is_non_wildlife=True,
    ),
    AudioWildlifeClass(
        "Human Speech / Conversation",
        None,
        "noise",
        (
            "human voice speaking and people talking in conversation",
            "recording of a person talking",
            "human speech and voices",
        ),
        is_non_wildlife=True,
    ),
    AudioWildlifeClass(
        "Vehicle / Engine / Machinery",
        None,
        "noise",
        (
            "sound of a car engine, traffic, motorcycle, or chainsaw machinery",
            "motor vehicle driving on a road",
            "mechanical engine noise and traffic",
        ),
        is_non_wildlife=True,
    ),
]
