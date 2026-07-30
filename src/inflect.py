VOWELS = set("aeiou")

IRREGULAR_VERBS = {
    "be": ("was", "been", "being", "is"),
    "have": ("had", "had", "having", "has"),
    "do": ("did", "done", "doing", "does"),
    "say": ("said", "said", "saying", "says"),
    "go": ("went", "gone", "going", "goes"),
    "get": ("got", "gotten", "getting", "gets"),
    "make": ("made", "made", "making", "makes"),
    "know": ("knew", "known", "knowing", "knows"),
    "think": ("thought", "thought", "thinking", "thinks"),
    "take": ("took", "taken", "taking", "takes"),
    "see": ("saw", "seen", "seeing", "sees"),
    "come": ("came", "come", "coming", "comes"),
    "give": ("gave", "given", "giving", "gives"),
    "find": ("found", "found", "finding", "finds"),
    "tell": ("told", "told", "telling", "tells"),
    "become": ("became", "become", "becoming", "becomes"),
    "leave": ("left", "left", "leaving", "leaves"),
    "feel": ("felt", "felt", "feeling", "feels"),
    "put": ("put", "put", "putting", "puts"),
    "bring": ("brought", "brought", "bringing", "brings"),
    "begin": ("began", "begun", "beginning", "begins"),
    "keep": ("kept", "kept", "keeping", "keeps"),
    "hold": ("held", "held", "holding", "holds"),
    "write": ("wrote", "written", "writing", "writes"),
    "stand": ("stood", "stood", "standing", "stands"),
    "hear": ("heard", "heard", "hearing", "hears"),
    "let": ("let", "let", "letting", "lets"),
    "mean": ("meant", "meant", "meaning", "means"),
    "set": ("set", "set", "setting", "sets"),
    "meet": ("met", "met", "meeting", "meets"),
    "run": ("ran", "run", "running", "runs"),
    "pay": ("paid", "paid", "paying", "pays"),
    "sit": ("sat", "sat", "sitting", "sits"),
    "speak": ("spoke", "spoken", "speaking", "speaks"),
    "lead": ("led", "led", "leading", "leads"),
    "read": ("read", "read", "reading", "reads"),
    "grow": ("grew", "grown", "growing", "grows"),
    "lose": ("lost", "lost", "losing", "loses"),
    "fall": ("fell", "fallen", "falling", "falls"),
    "send": ("sent", "sent", "sending", "sends"),
    "build": ("built", "built", "building", "builds"),
    "understand": ("understood", "understood", "understanding", "understands"),
    "draw": ("drew", "drawn", "drawing", "draws"),
    "break": ("broke", "broken", "breaking", "breaks"),
    "spend": ("spent", "spent", "spending", "spends"),
    "cut": ("cut", "cut", "cutting", "cuts"),
    "rise": ("rose", "risen", "rising", "rises"),
    "drive": ("drove", "driven", "driving", "drives"),
    "buy": ("bought", "bought", "buying", "buys"),
    "wear": ("wore", "worn", "wearing", "wears"),
    "choose": ("chose", "chosen", "choosing", "chooses"),
    "eat": ("ate", "eaten", "eating", "eats"),
    "sell": ("sold", "sold", "selling", "sells"),
    "teach": ("taught", "taught", "teaching", "teaches"),
    "catch": ("caught", "caught", "catching", "catches"),
    "sleep": ("slept", "slept", "sleeping", "sleeps"),
    "fight": ("fought", "fought", "fighting", "fights"),
    "throw": ("threw", "thrown", "throwing", "throws"),
    "forget": ("forgot", "forgotten", "forgetting", "forgets"),
    "win": ("won", "won", "winning", "wins"),
    "sing": ("sang", "sung", "singing", "sings"),
    "drink": ("drank", "drunk", "drinking", "drinks"),
    "swim": ("swam", "swum", "swimming", "swims"),
    "ring": ("rang", "rung", "ringing", "rings"),
    "hide": ("hid", "hidden", "hiding", "hides"),
    "hit": ("hit", "hit", "hitting", "hits"),
    "hurt": ("hurt", "hurt", "hurting", "hurts"),
    "cost": ("cost", "cost", "costing", "costs"),
    "feed": ("fed", "fed", "feeding", "feeds"),
    "fly": ("flew", "flown", "flying", "flies"),
    "steal": ("stole", "stolen", "stealing", "steals"),
    "wake": ("woke", "woken", "waking", "wakes"),
    "ride": ("rode", "ridden", "riding", "rides"),
    "shoot": ("shot", "shot", "shooting", "shoots"),
    "blow": ("blew", "blown", "blowing", "blows"),
    "bite": ("bit", "bitten", "biting", "bites"),
    "hang": ("hung", "hung", "hanging", "hangs"),
    "spread": ("spread", "spread", "spreading", "spreads"),
    "strike": ("struck", "struck", "striking", "strikes"),
    "tear": ("tore", "torn", "tearing", "tears"),
    "deal": ("dealt", "dealt", "dealing", "deals"),
    "bend": ("bent", "bent", "bending", "bends"),
    "lend": ("lent", "lent", "lending", "lends"),
    "shake": ("shook", "shaken", "shaking", "shakes"),
    "sweep": ("swept", "swept", "sweeping", "sweeps"),
    "freeze": ("froze", "frozen", "freezing", "freezes"),
    "want": ("wanted", "wanted", "wanting", "wants"),
}

FORM_NAMES = ("VBD", "VBN", "VBG", "VBZ")
VERB_FORMS = ("VB", "VBZ", "VBD", "VBN", "VBG")

VERB_LOOKUP = {}
for _base, _forms in IRREGULAR_VERBS.items():
    VERB_LOOKUP.setdefault(_base, []).append((_base, "VB"))
    for _name, _form in zip(FORM_NAMES, _forms):
        VERB_LOOKUP.setdefault(_form, []).append((_base, _name))

IRREGULAR_PLURALS = {
    "man": "men", "woman": "women", "child": "children", "person": "people",
    "foot": "feet", "tooth": "teeth", "goose": "geese", "mouse": "mice",
    "ox": "oxen", "criterion": "criteria", "phenomenon": "phenomena",
    "datum": "data", "medium": "media", "curriculum": "curricula",
    "analysis": "analyses", "basis": "bases", "crisis": "crises",
    "thesis": "theses", "hypothesis": "hypotheses", "diagnosis": "diagnoses",
    "index": "indices", "appendix": "appendices", "matrix": "matrices",
    "vertex": "vertices", "cactus": "cacti", "fungus": "fungi",
    "nucleus": "nuclei", "focus": "foci", "radius": "radii",
    "alumnus": "alumni", "half": "halves", "knife": "knives",
    "leaf": "leaves", "life": "lives", "loaf": "loaves", "self": "selves",
    "shelf": "shelves", "thief": "thieves", "wife": "wives",
    "wolf": "wolves", "calf": "calves",
}
SINGULARS = {v: k for k, v in IRREGULAR_PLURALS.items()}

INVARIANT_NOUNS = {"sheep", "fish", "deer", "series", "species", "aircraft",
                   "means", "offspring", "salmon", "swine"}
UNCOUNTABLE = {"information", "equipment", "furniture", "advice", "news",
               "luggage", "baggage", "knowledge", "research", "evidence",
               "software", "hardware", "money", "music", "water", "air",
               "homework", "traffic", "weather", "progress"}


def match_case(source, target):
    if not target:
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def _is_cvc(word):
    if len(word) < 3:
        return False
    a, b, c = word[-3], word[-2], word[-1]
    return a not in VOWELS and b in VOWELS and c not in VOWELS and c not in "wxy"


def verb_vbz(base):
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][3]
    if base.endswith(("s", "x", "z", "ch", "sh", "o")):
        return base + "es"
    if base.endswith("y") and len(base) > 1 and base[-2] not in VOWELS:
        return base[:-1] + "ies"
    return base + "s"


def verb_vbd(base):
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][0]
    if base.endswith("e"):
        return base + "d"
    if base.endswith("y") and len(base) > 1 and base[-2] not in VOWELS:
        return base[:-1] + "ied"
    if _is_cvc(base):
        return base + base[-1] + "ed"
    return base + "ed"


def verb_vbn(base):
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][1]
    return verb_vbd(base)


def verb_vbg(base):
    if base in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[base][2]
    if base.endswith("ie"):
        return base[:-2] + "ying"
    if base.endswith("e") and not base.endswith(("ee", "oe", "ye")):
        return base[:-1] + "ing"
    if _is_cvc(base):
        return base + base[-1] + "ing"
    return base + "ing"


VERB_BUILDERS = {"VB": lambda b: b, "VBZ": verb_vbz, "VBD": verb_vbd,
                 "VBN": verb_vbn, "VBG": verb_vbg}


def verb_to_base(word, from_form):
    for base, form in VERB_LOOKUP.get(word, []):
        if form == from_form:
            return base
    if from_form == "VB":
        return word
    if from_form == "VBZ":
        if word.endswith("ies"):
            return word[:-3] + "y"
        if word.endswith("es"):
            return word[:-2]
        if word.endswith("s"):
            return word[:-1]
    elif from_form in ("VBD", "VBN"):
        if word.endswith("ied"):
            return word[:-3] + "y"
        if word.endswith("ed"):
            stem = word[:-2]
            if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in VOWELS:
                return stem[:-1]
            return stem
    elif from_form == "VBG":
        if word.endswith("ying"):
            return word[:-4] + "ie"
        if word.endswith("ing"):
            stem = word[:-3]
            if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in VOWELS:
                return stem[:-1]
            return stem
    return None


def convert_verb(word, src_form, tgt_form):
    base = verb_to_base(word, src_form)
    if base is None:
        return None
    out = VERB_BUILDERS[tgt_form](base)
    return out if out != word else None


def pluralize(word):
    low = word.lower()
    if low in UNCOUNTABLE or low in INVARIANT_NOUNS:
        return None
    if low in IRREGULAR_PLURALS:
        return match_case(word, IRREGULAR_PLURALS[low])
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if low.endswith("y") and len(low) > 1 and low[-2] not in VOWELS:
        return word[:-1] + "ies"
    if low.endswith("fe"):
        return word[:-2] + "ves"
    if low.endswith("f"):
        return word[:-1] + "ves"
    if low.endswith("o") and not low.endswith(("oo", "eo", "io")):
        return word + "es"
    return word + "s"


def singularize(word):
    low = word.lower()
    if low in INVARIANT_NOUNS or low in UNCOUNTABLE:
        return None
    if low in SINGULARS:
        return match_case(word, SINGULARS[low])
    if low.endswith("ies") and len(low) > 3:
        return word[:-3] + "y"
    if low.endswith("ves"):
        return word[:-3] + "f"
    if low.endswith(("ches", "shes", "ses", "xes", "zes")):
        return word[:-2]
    if low.endswith("oes"):
        return word[:-2]
    if low.endswith("s") and not low.endswith(("ss", "us", "is")):
        return word[:-1]
    return None
