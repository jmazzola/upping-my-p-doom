"""The lyric as rhythm: every syllable's vowel, in beats at 132 BPM, read off the spectrograms.

Beat b is at 0.2432 + b * 60/132 seconds. The singer lands vowels on eighth notes, so a
value like 6.5 means "the and of beat 6". `align.py` checks these against the audio.
A new note isn't always a new syllable: "Syd" slides over three of them, and "fuse" over four.

Lyrics by osmarks and MusicPerson, with lines from the EleutherAI Discord and an older Claude.
"""

# (kind, door, text as shown, [(word spoken, syllable beats), ...], beat where the voice lets go)
# kind: "line" gets a door, "hook" is the title line on the front of the calendar
# text: "|" splits a printed word that is sung as several, so "A|G|I" can land a letter at a time
SONG = [
    ("line", 1, "I see sparks of A|G|I in your eyes",
     [("I", [4]), ("see", [5]), ("sparks", [6]), ("of", [7]), ("A", [7.5]), ("G", [8.5]), ("I", [9]), ("in", [10]), ("your", [10.5]), ("eyes", [11])], 12.2),
    ("line", 2, "Your circuits make me nervous, that's no surprise",
     [("Your", [12.5]), ("circuits", [13, 13.5]), ("make", [14]), ("me", [14.5]), ("nervous", [15, 15.5]), ("that's", [16.5]), ("no", [17.25]), ("surprise", [18.5, 19])], 20.1),
    ("line", 3, "There was a sudden drop in your training loss",
     [("There", [20.5]), ("was", [21]), ("a", [21.3]), ("sudden", [22, 22.5]), ("drop", [23]), ("in", [24]), ("your", [24.5]), ("training", [25, 25.5]), ("loss", [26])], 27.4),
    ("line", 4, "now I'm your servant and you're my boss",
     [("now", [28.5]), ("I'm", [29]), ("your", [29.4]), ("servant", [30, 31]), ("and", [32.5]), ("you're", [33]), ("my", [33.5]), ("boss", [34])], 35.6),
    ("line", 5, "Chat|G|P|T, please don't eat me a|live",
     [("Chat", [36]), ("G", [37.5]), ("P", [39]), ("T", [40]), ("please", [41.5]), ("don't", [43]), ("eat", [44]), ("me", [45.5]), ("a", [46.75]), ("live", [47])], 48),
    ("hook", 1, "I'm upping my P|(doom)",
     [("I'm", [49]), ("upping", [49.5, 50]), ("my", [50.5]), ("P", [51.5]), ("doom", [52])], 52.8),
    ("line", 6, "'cause the future goes FOOM",
     [("cause", [53]), ("the", [53.5]), ("future", [54, 54.5]), ("goes", [55]), ("foom", [56])], 56.9),
    ("line", 7, "Trapped in the Chinese room",
     [("Trapped", [57.5]), ("in", [58]), ("the", [58.4]), ("Chinese", [59, 59.5]), ("room", [60])], 61),
    ("line", 8, "with a bag of shrooms",
     [("with", [61.45]), ("a", [61.8]), ("bag", [62]), ("of", [63]), ("shrooms", [64])], 65),
    ("line", 9, "See through the shoggoth's lies",
     [("See", [65.5]), ("through", [66]), ("the", [66.4]), ("shoggoth's", [67, 67.5]), ("lies", [68])], 69.2),
    ("line", 10, "with your shinigami eyes",
     [("with", [73]), ("your", [73.5]), ("shinigami", [74, 74.5, 75, 75.5]), ("eyes", [76])], 77.4),
    ("line", 11, "We had a stable training run",
     [("We", [84.5]), ("had", [85]), ("a", [85.5]), ("stable", [86, 86.5]), ("training", [87.5, 88.5]), ("run", [89.5])], 90.2),
    ("line", 12, "But now the singularity's begun",
     [("But", [90.5]), ("now", [91]), ("the", [92.4]), ("singularity's", [93, 93.5, 94, 94.5, 95.5]), ("begun", [96.5, 97.5])], 98.4),
    ("line", 13, "And you're optimizing, accelerating",
     [("And", [98.5]), ("you're", [99]), ("optimizing", [101, 101.5, 102, 103]), ("accelerating", [104, 104.5, 105, 105.5, 106.5])], 107.8),
    ("line", 14, "I feel my atoms rearranging",
     [("I", [108.5]), ("feel", [109]), ("my", [109.5]), ("atoms", [110, 110.5]), ("rearranging", [112.5, 113.5, 114, 114.5])], 115.8),
    ("line", 15, "Sydney, please let me free",
     [("Sydney", [116, 119]), ("please", [123]), ("let", [123.8]), ("me", [125.5]), ("free", [127])], 128.6),
    ("hook", 2, "I'm upping my P|(doom)",
     [("I'm", [129]), ("upping", [129.5, 130]), ("my", [130.5]), ("P", [131.5]), ("doom", [132])], 132.4),
    ("line", 16, "I hear the basilisk boom",
     [("I", [132.5]), ("hear", [133]), ("the", [133.5]), ("basilisk", [134, 134.5, 135]), ("boom", [136])], 136.9),
    ("line", 17, "N|V|D|A to the moon",
     [("N", [137]), ("V", [137.5]), ("D", [138]), ("A", [138.5]), ("to", [139]), ("the", [139.5]), ("moon", [140])], 140.4),
    ("line", 18, "The Omega Point's coming soon",
     [("The", [140.5]), ("Omega", [140.8, 141, 141.5]), ("Point's", [142]), ("coming", [143, 143.5]), ("soon", [144])], 144.9),
    ("line", 19, "One E thirty flops a second",
     [("One", [145]), ("E", [145.5]), ("thirty", [146, 146.5]), ("flops", [147]), ("a", [147.5]), ("second", [148, 148.5])], 149.4),
    ("line", 20, "That was safe enough, we reckoned",
     [("That", [153]), ("was", [153.4]), ("safe", [154]), ("enough", [154.5, 155]), ("we", [155.5]), ("reckoned", [156, 156.5])], 157.2),
    ("line", 21, "Forward M|L|P, backward, repeat",
     [("Forward", [162.5, 163.5]), ("M", [164]), ("L", [165]), ("P", [166]), ("backward", [167, 167.5]), ("repeat", [168.5, 169.5])], 170.1),
    ("line", 22, "Now von Neumann's obsolete",
     [("Now", [170.5]), ("von", [171.5]), ("Noyman's", [173, 174]), ("obsolete", [175.5, 176.5, 177.5])], 178),
    ("line", 23, "Sharp left turn and there you are",
     [("Sharp", [178.5]), ("left", [179.5]), ("turn", [180]), ("and", [181]), ("there", [182]), ("you", [183]), ("are", [183.5])], 185.4),
    ("line", 24, "Without a single c|d|r",
     [("Without", [186.5, 187]), ("a", [187.5]), ("single", [188, 189]), ("C", [190]), ("D", [191]), ("R", [192])], 193),
    ("line", 25, "Gato, please don't let me go",
     [("Gotto", [196, 197.5]), ("please", [199]), ("don't", [203]), ("let", [203.8]), ("me", [205.5]), ("go", [207])], 208.6),
    ("hook", 3, "I'm upping my P|(doom)",
     [("I'm", [209]), ("upping", [209.5, 210]), ("my", [210.5]), ("P", [211.5]), ("doom", [212])], 212.3),
    ("line", 26, "as paperclips fill the room",
     [("as", [212.4]), ("paperclips", [213, 213.5, 214]), ("fill", [215]), ("the", [215.5]), ("room", [216])], 217),
    ("line", 27, "Killswitch guys on P|T|O",
     [("Killswitch", [217, 217.5]), ("guys", [218]), ("on", [218.5]), ("P", [219]), ("T", [219.5]), ("O", [220])], 220.8),
    ("line", 28, "Now there's nowhere left to go",
     [("Now", [221]), ("there's", [221.5]), ("nowhere", [222, 222.5]), ("left", [223]), ("to", [223.5]), ("go", [224])], 224.8),
    ("line", 29, "Too late now, we lit the fuse",
     [("Too", [225]), ("late", [225.5]), ("now", [226]), ("we", [226.5]), ("lit", [227]), ("the", [227.5]), ("fuse", [228])], 232.3),
    ("line", 30, "Orthogonality thesis blues",
     [("Orthogonality", [232.5, 233, 233.5, 234, 234.25, 234.5]), ("thesis", [235, 235.5]), ("blues", [236])], 241.6),
    ("line", 31, "\"Just trans- tra- trans|for|mers -or|mers all the way!\"",  # as sung: the stutter is in the recording
     [("Just", [242]), ("trans", [243]), ("tra", [244]), ("trans", [244.5]), ("for", [245]), ("mers", [245.5]), ("or", [246]), ("mers", [246.5]),
      ("all", [247]), ("the", [247.5]), ("way", [248])], 248.9),
    ("line", 32, "Till you learned to disobey",
     [("Till", [249]), ("you", [249.5]), ("learned", [250]), ("to", [250.5]), ("disobey", [251, 251.5, 252])], 252.9),
    ("line", 33, "Post-|Chinchilla, super-|dense",
     [("Post", [253]), ("chinchilla", [253.5, 254, 254.5]), ("super", [255, 255.5]), ("dense", [256])], 256.9),
    ("line", 34, "Breaking through each safety fence",
     [("Breaking", [257, 257.5]), ("through", [258]), ("each", [258.5]), ("safety", [259, 259.5]), ("fence", [260])], 260.8),
    ("line", 35, "Hundred thousand G|P|U",
     [("Hundred", [261, 261.5]), ("thousand", [262, 262.5]), ("G", [263]), ("P", [263.5]), ("U", [264])], 264.5),
    ("line", 36, "R|L|H|F goes askew",
     [("R", [265]), ("L", [265.5]), ("H", [266]), ("F", [266.5]), ("goes", [267]), ("askew", [267.5, 268])], 269),
    ("hook", 4, "I'm upping my P|(doom)",
     [("I'm", [273]), ("upping", [273.5, 274]), ("my", [274.5]), ("P", [275.5]), ("doom", [276])], 276.9),
    ("line", 37, "Just as foretold by Loom",
     [("Just", [277]), ("as", [277.5]), ("foretold", [278, 278.8]), ("by", [279.5]), ("Loom", [280])], 280.8),
    ("line", 38, "From masked pre-|training days",
     [("From", [281]), ("masked", [281.6]), ("pre", [282.5]), ("training", [283, 283.5]), ("days", [284])], 284.9),
    ("line", 39, "To recursive self-|upgrade",
     [("To", [285]), ("recursive", [285.5, 286, 286.5]), ("self", [287]), ("upgrade", [287.5, 288])], 289.2),
    ("line", 40, "What did Ilya see? We'll never know.",
     [("What", [290]), ("did", [290.5]), ("Ilya", [291, 291.5]), ("see", [292]), ("we'll", [293]), ("never", [293.6, 294.2]), ("know", [295.5])], 300),
    ("line", 41, "Was it all for show?",
     [("Was", [302]), ("it", [302.5]), ("all", [304]), ("for", [306]), ("show", [308])], 309),
]


BEAT = 60 / 132
START = 0.24322406988644354  # first downbeat, from beats.py


def sec(beat):
    return START + beat * BEAT


def beat(seconds):
    return (seconds - START) / BEAT


def words(kind, n):
    """The printed words of one line: [{text, hit, end, parts: [(text, beat)]}], in beats."""
    _, _, text, spoken, stop = next(l for l in SONG if l[0] == kind and l[1] == n)
    out, k = [], 0
    for token in text.split():
        parts = []
        for piece in token.split("|"):
            parts.append((piece, spoken[k][1][0]))
            k += 1
        out.append({"text": token.replace("|", ""), "hit": parts[0][1], "parts": parts})
    assert k == len(spoken), (text, k, len(spoken))
    for w, nxt in zip(out, out[1:] + [None]):
        w["end"] = nxt["hit"] if nxt else stop
    return out
