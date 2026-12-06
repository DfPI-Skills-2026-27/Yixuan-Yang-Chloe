"""
The FORM LIBRARY: every main body the machine can build (no parts, no lamp poles).

Each form has a name, a sentence CLIP can compare with the drawing, the generator that
builds it in Blender (machine/blender_forms.py), its settings, its material and its
usual height / width. The drawing then reshapes the chosen form with its own outline.
"""

def F(name, prompt, gen, args=None, material="ceramic", aspect=1.2, lathe=False):
    return {"name": name, "prompt": prompt, "gen": gen, "args": args or {}, "material": material,
            "aspect": aspect, "lathe": lathe}


L = lambda name, prompt, args, material="ceramic", aspect=1.3: F(name, prompt, "lathe", args, material, aspect, True)
W = lambda name, prompt, args, aspect=1.3: F(name, prompt, "wire", args, "metal", aspect, True)

FORMS = [
    # turned solids (a potter's wheel)
    L("baluster_vase", "a baluster vase", {"p": "baluster"}, "ceramic", 1.4),
    L("double_gourd", "a double gourd bottle", {"p": "gourd"}, "ceramic", 1.6),
    L("egg", "a large egg", {"p": "egg"}, "ceramic", 1.3),
    L("onion_dome", "an onion dome", {"p": "onion", "ribs": 12, "amp": 0.03}, "metal", 1.3),
    L("bell", "a big bronze bell", {"p": "bell"}, "metal", 1.0),
    L("tall_cone", "a tall cone", {"p": "cone"}, "ceramic", 2.0),
    L("hourglass_vase", "an hourglass shaped vase", {"p": "hourglass"}, "glass", 1.5),
    L("spinning_top", "a spinning top", {"p": "spindle", "ribs": 8, "amp": 0.04}, "wood", 1.2),
    L("urn", "a classical stone urn", {"p": "urn"}, "stone", 1.3),
    L("bottle", "a glass bottle", {"p": "bottle"}, "glass", 1.9),
    L("open_bowl", "a wide bowl", {"p": "bowl", "open": True}, "ceramic", 0.5),
    L("mushroom", "a giant mushroom", {"p": "mushroom"}, "ceramic", 1.0),
    L("teardrop", "a glass teardrop", {"p": "teardrop"}, "glass", 1.4),
    L("pear", "a pear", {"p": "pear"}, "ceramic", 1.3),
    L("bead_stack", "a stack of round glass beads", {"p": "beads3"}, "glass", 1.8),
    L("trumpet_vase", "a trumpet shaped vase", {"p": "trumpet", "open": True}, "metal", 1.6),
    L("goblet", "a goblet", {"p": "goblet", "open": True}, "glass", 1.4),
    L("amphora", "an amphora", {"p": "amphora"}, "ceramic", 1.6),
    L("squat_jar", "a squat jar", {"p": "jar"}, "ceramic", 0.9),
    L("tulip_cup", "a tulip shaped cup", {"p": "tulip", "open": True, "ribs": 5, "amp": 0.12}, "glass", 1.2),
    L("beehive", "a beehive", {"p": "beehive", "bands": 7, "band_amp": 0.06}, "paper", 1.1),
    L("acorn", "an acorn", {"p": "acorn"}, "wood", 1.2),
    L("barrel", "a barrel", {"p": "barrel", "bands": 5, "band_amp": 0.04}, "wood", 1.3),
    L("hex_vase", "a hexagonal vase", {"p": "baluster", "segs": 6}, "ceramic", 1.4),
    L("obelisk", "an obelisk", {"p": "obelisk", "segs": 4}, "stone", 3.0),
    L("octagon_urn", "an octagonal urn", {"p": "urn", "segs": 8}, "metal", 1.3),
    L("twisted_column", "a twisted column", {"p": "column", "segs": 5, "twist": 2.6}, "stone", 2.4),
    L("fluted_column", "a fluted classical column", {"p": "column", "ribs": 20, "amp": 0.05}, "stone", 2.4),
    L("pumpkin", "a pumpkin", {"p": "squash", "ribs": 10, "amp": 0.12}, "ceramic", 0.75),
    L("melon", "a ribbed melon", {"p": "egg", "ribs": 16, "amp": 0.05}, "ceramic", 1.2),
    L("candlestick", "a candlestick", {"p": "candlestick"}, "metal", 2.2),
    L("spire", "a church spire", {"p": "spire", "segs": 8}, "metal", 2.6),
    L("globe", "a glass globe", {"p": "sphere"}, "glass", 1.0),
    L("dome", "a dome", {"p": "dome", "ribs": 16, "amp": 0.02}, "metal", 0.8),
    # wire frames
    W("birdcage", "a birdcage", {"p": "cagedome", "mode": "vertical", "n": 16}, 1.4),
    W("onion_cage", "an onion shaped wire cage", {"p": "onion", "mode": "spiral", "n": 12}, 1.4),
    W("egg_lattice", "an egg of woven wire", {"p": "egg", "mode": "lattice", "n": 10}, 1.3),
    W("bell_cage", "a bell shaped wire frame", {"p": "bell", "mode": "rings", "n": 8}, 1.0),
    W("vase_lattice", "a lattice vase of wire", {"p": "baluster", "mode": "lattice", "n": 12}, 1.4),
    W("hourglass_wire", "an hourglass made of wire", {"p": "hourglass", "mode": "vertical", "n": 18}, 1.6),
    W("spindle_spiral", "a spiral wire spindle", {"p": "spindle", "mode": "spiral", "n": 10}, 1.4),
    W("globe_lattice", "a wire globe", {"p": "sphere", "mode": "lattice", "n": 12}, 1.0),
    W("coil_spring", "a coiled spring", {"p": "barrel", "mode": "coil", "n": 1}, 1.6),
    W("tornado", "a tornado made of wire", {"p": "tornado", "mode": "spiral", "n": 14}, 1.7),
    # stacked tiers
    F("pagoda", "a pagoda with curved roofs", "tiers", {"kind": "pagoda"}, "ceramic", 1.8),
    F("wedding_cake", "a tiered cake", "tiers", {"kind": "cake"}, "ceramic", 1.1),
    F("twisted_boxes", "a tower of twisted boxes", "tiers", {"kind": "boxes"}, "wood", 1.6),
    F("ziggurat", "a stepped ziggurat", "tiers", {"kind": "ziggurat"}, "stone", 0.8),
    F("stupa", "a stupa", "tiers", {"kind": "stupa"}, "stone", 1.4),
    F("sphere_totem", "a totem of stacked spheres", "tiers", {"kind": "spheres"}, "ceramic", 2.0),
    F("stone_cairn", "a cairn of balanced stones", "tiers", {"kind": "cairn"}, "stone", 1.5),
    F("cube_tower", "a tower of tilted cubes", "tiers", {"kind": "cubes"}, "glass", 2.0),
    # clusters of soft blobs
    F("cumulus_cloud", "a fluffy cloud", "blobs", {"kind": "cumulus"}, "frosted_glass", 0.7),
    F("bead_pyramid", "a pyramid of glass beads", "blobs", {"kind": "pyramid", "merge": False}, "glass", 1.0),
    F("coral_foam", "a coral like column", "blobs", {"kind": "coral"}, "ceramic", 1.4),
    F("bubble_ring", "a ring of bubbles", "blobs", {"kind": "ring", "merge": False}, "glass", 1.0),
    F("cloud_column", "a tall column of clouds", "blobs", {"kind": "column"}, "frosted_glass", 1.8),
    F("fluffy_ball", "a fluffy woolly ball", "blobs", {"kind": "fluffy"}, "paper", 0.8),
    F("foam_arch", "an arch of foam", "blobs", {"kind": "arch"}, "frosted_glass", 0.8),
    F("bubble_tower", "a tower of bubbles", "blobs", {"kind": "tower", "merge": False}, "glass", 1.8),
    # branching
    F("round_tree", "a tree with a round crown", "branch", {"kind": "tree"}, "wood", 1.3),
    F("coral_fan", "a sea fan coral", "branch", {"kind": "coral"}, "ceramic", 1.1),
    F("antler", "a pair of antlers", "branch", {"kind": "antler"}, "ceramic", 1.0),
    F("candelabra", "a candelabra with candles", "branch", {"kind": "candelabra"}, "metal", 1.1),
    F("lightning", "a lightning bolt", "branch", {"kind": "bolt"}, "glass", 2.0),
    F("winter_tree", "a bare winter tree", "branch", {"kind": "winter"}, "metal", 1.4),
    F("willow", "a weeping willow", "branch", {"kind": "willow"}, "wood", 1.2),
    F("bonsai", "a bonsai tree", "branch", {"kind": "bonsai"}, "wood", 0.9),
    # crystals and polyhedra
    F("icosahedron", "a faceted crystal ball", "poly", {"kind": "icosa"}, "glass", 1.0),
    F("geodesic", "a geodesic dome frame", "poly", {"kind": "geodesic"}, "metal", 1.0),
    F("spiky_star", "a spiky star ball", "poly", {"kind": "star"}, "metal", 1.0),
    F("crystal_cluster", "a cluster of crystals", "poly", {"kind": "crystals"}, "glass", 1.2),
    F("faceted_gem", "a cut gemstone", "poly", {"kind": "gem"}, "glass", 0.9),
    F("cube_on_point", "a cube balanced on its corner", "poly", {"kind": "cube"}, "glass", 1.1),
    F("octahedron", "a tall octahedron crystal", "poly", {"kind": "octa"}, "glass", 1.6),
    F("icosa_frame", "a glowing polyhedron frame", "poly", {"kind": "frame"}, "metal", 1.0),
    # thick standing outlines
    F("heart", "a heart shape", "outline", {"kind": "heart"}, "ceramic", 1.0),
    F("star", "a big five pointed star", "outline", {"kind": "star"}, "metal", 1.0),
    F("crescent", "a crescent moon", "outline", {"kind": "crescent"}, "ceramic", 1.3),
    F("leaf", "a big leaf", "outline", {"kind": "leaf"}, "ceramic", 1.6),
    F("house_shape", "the silhouette of a house", "outline", {"kind": "house"}, "wood", 1.1),
    F("keyhole", "a keyhole shape", "outline", {"kind": "keyhole"}, "metal", 1.5),
    F("gothic_window", "a gothic pointed window", "outline", {"kind": "gothic"}, "stone", 1.7),
    F("cloud_shape", "a flat cloud shape", "outline", {"kind": "cloud"}, "frosted_glass", 0.65),
    F("droplet", "a water droplet", "outline", {"kind": "drop"}, "glass", 1.4),
    F("fish_shape", "the silhouette of a fish", "outline", {"kind": "fish"}, "ceramic", 0.7),
    F("bird_shape", "the silhouette of a bird", "outline", {"kind": "bird"}, "ceramic", 0.9),
    F("note_shape", "a musical note", "outline", {"kind": "note"}, "metal", 1.6),
    F("flame_shape", "a flame", "outline", {"kind": "flame"}, "glass", 1.8),
    F("bell_shape", "the silhouette of a bell", "outline", {"kind": "bell"}, "metal", 1.1),
    F("key_shape", "an old key", "outline", {"kind": "key"}, "metal", 2.0),
    # spirals and shells
    F("nautilus", "a nautilus shell", "spiral", {"kind": "nautilus"}, "ceramic", 1.0),
    F("conch", "a conch shell", "spiral", {"kind": "conch"}, "ceramic", 1.4),
    F("helix_ramp", "a spiral ramp", "spiral", {"kind": "ramp"}, "metal", 1.5),
    F("double_helix", "a double helix", "spiral", {"kind": "dna"}, "glass", 2.2),
    F("twisted_band", "a twisted ribbon sculpture", "spiral", {"kind": "band"}, "metal", 2.0),
    F("spiral_stair", "a spiral staircase", "spiral", {"kind": "stair"}, "wood", 1.6),
    # rings
    F("standing_torus", "a standing ring", "rings", {"kind": "torus"}, "ceramic", 1.0),
    F("gyroscope", "a gyroscope with nested rings", "rings", {"kind": "gyro"}, "metal", 1.0),
    F("chain_links", "a chain of big links", "rings", {"kind": "chain"}, "metal", 2.2),
    F("torus_tower", "a tower of stacked rings", "rings", {"kind": "stack"}, "ceramic", 1.8),
    F("ring_crown", "a crown of rings", "rings", {"kind": "crown"}, "metal", 0.6),
    F("moon_gate", "a round moon gate with a glowing sphere", "rings", {"kind": "gate"}, "stone", 1.0),
    # radial: flowers, urchins, fans
    F("lotus", "a lotus flower", "radial", {"kind": "lotus"}, "paper", 0.6),
    F("tulip_bloom", "a tulip flower", "radial", {"kind": "tulip"}, "paper", 1.0),
    F("sunflower", "a sunflower", "radial", {"kind": "sunflower"}, "ceramic", 1.7),
    F("sea_urchin", "a sea urchin", "radial", {"kind": "urchin"}, "metal", 1.0),
    F("dandelion", "a dandelion clock", "radial", {"kind": "dandelion"}, "glass", 1.5),
    F("sunburst", "a sunburst", "radial", {"kind": "sunburst"}, "metal", 1.0),
    F("folding_fan", "a folding paper fan", "radial", {"kind": "fan"}, "paper", 0.6),
    F("pinecone", "a pinecone", "radial", {"kind": "pinecone"}, "wood", 1.4),
    F("artichoke", "an artichoke", "radial", {"kind": "artichoke"}, "ceramic", 1.1),
    # architecture
    F("little_house", "a little house", "arch", {"kind": "house"}, "ceramic", 1.2),
    F("lighthouse", "a lighthouse", "arch", {"kind": "lighthouse"}, "ceramic", 2.6),
    F("domed_temple", "a round temple with columns and a dome", "arch", {"kind": "temple"}, "stone", 1.2),
    F("gothic_gate", "a gothic gate", "arch", {"kind": "gate"}, "stone", 1.3),
    F("windmill", "a windmill", "arch", {"kind": "windmill"}, "wood", 1.5),
    F("castle_tower", "a castle tower", "arch", {"kind": "castle"}, "stone", 2.0),
    F("minaret", "a minaret with an onion dome", "arch", {"kind": "minaret"}, "ceramic", 3.0),
    F("arch_bridge", "an arched bridge", "arch", {"kind": "bridge"}, "wood", 0.45),
    # creatures
    F("bird", "a round bird", "creature", {"kind": "bird"}, "ceramic", 0.9),
    F("owl", "an owl", "creature", {"kind": "owl"}, "ceramic", 1.3),
    F("fish", "a fish", "creature", {"kind": "fish"}, "ceramic", 0.7),
    F("snail", "a snail", "creature", {"kind": "snail"}, "ceramic", 0.9),
    F("jellyfish", "a jellyfish", "creature", {"kind": "jellyfish"}, "frosted_glass", 1.4),
    F("whale", "a whale", "creature", {"kind": "whale"}, "ceramic", 0.6),
]
BY_NAME = {f["name"]: f for f in FORMS}

# the first guess, before there is a drawing (from the sound + picture votes in translate.py)
ARCH_TO_FORM = {"vessel": "baluster_vase", "lampshade": "bell", "cage": "birdcage", "tower": "castle_tower",
                "cloud": "cumulus_cloud", "orb": "globe", "chandelier": "bead_pyramid", "cluster": "bubble_ring",
                "pagoda": "pagoda", "balloon": "onion_dome", "tree": "round_tree", "house": "little_house",
                "lantern_box": "barrel", "armillary": "gyroscope", "bell_column": "candelabra",
                "jellyfish": "jellyfish"}


def spec(name):
    f = BY_NAME[name]
    return {"name": f["name"], "gen": f["gen"], "args": dict(f["args"]), "lathe": f["lathe"]}
