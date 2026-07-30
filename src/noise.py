import random

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_ROW_OFFSET = [0.0, 0.35, 0.75]

NEIGHBOURS = {}
for _r, _row in enumerate(_ROWS):
    for _c, _ch in enumerate(_row):
        near = []
        for _r2, _row2 in enumerate(_ROWS):
            if abs(_r2 - _r) > 1:
                continue
            for _c2, _ch2 in enumerate(_row2):
                if _ch2 == _ch:
                    continue
                if abs((_c + _ROW_OFFSET[_r]) - (_c2 + _ROW_OFFSET[_r2])) <= 1.0:
                    near.append(_ch2)
        NEIGHBOURS[_ch] = near

HOMOPHONE_GROUPS = [
    ("their", "there", "they're"), ("your", "you're"), ("its", "it's"),
    ("to", "too", "two"), ("then", "than"), ("were", "we're", "where"),
    ("who's", "whose"), ("affect", "effect"), ("accept", "except"),
    ("lose", "loose"), ("weather", "whether"), ("board", "bored"),
    ("brake", "break"), ("buy", "by", "bye"), ("hear", "here"),
    ("know", "no"), ("knew", "new"), ("one", "won"), ("peace", "piece"),
    ("right", "write"), ("sea", "see"), ("son", "sun"), ("wait", "weight"),
    ("allowed", "aloud"), ("bare", "bear"), ("cite", "site", "sight"),
    ("complement", "compliment"), ("desert", "dessert"),
    ("principal", "principle"), ("stationary", "stationery"),
    ("threw", "through"), ("ate", "eight"), ("flour", "flower"),
    ("hole", "whole"), ("mail", "male"), ("meat", "meet"),
    ("pair", "pear"), ("plain", "plane"), ("rain", "reign"),
    ("role", "roll"), ("steal", "steel"), ("tail", "tale"),
    ("waist", "waste"), ("weak", "week"), ("wood", "would"),
    ("passed", "past"), ("advice", "advise"), ("breath", "breathe"),
    ("quiet", "quite"), ("lead", "led"), ("farther", "further"),
    ("later", "latter"), ("moral", "morale"), ("personal", "personnel"),
    ("precede", "proceed"), ("elicit", "illicit"), ("loose", "lose"),
    ("course", "coarse"), ("capital", "capitol"), ("dessert", "desert"),
]

HOMOPHONES = {}
for _group in HOMOPHONE_GROUPS:
    for _w in _group:
        HOMOPHONES.setdefault(_w, []).extend(x for x in _group if x != _w)

MISSPELLINGS = {
    "receive": ("recieve",), "believe": ("beleive",), "achieve": ("acheive",),
    "separate": ("seperate",), "definitely": ("definately", "definatly"),
    "necessary": ("neccessary", "necesary"), "occurred": ("occured",),
    "accommodate": ("accomodate",), "embarrass": ("embarass",),
    "occasion": ("occassion",), "recommend": ("recomend",),
    "beginning": ("begining",), "until": ("untill",),
    "successful": ("succesful",), "tomorrow": ("tommorow",),
    "restaurant": ("restraunt",), "calendar": ("calender",),
    "february": ("febuary",), "government": ("goverment",),
    "environment": ("enviroment",), "privilege": ("priviledge",),
    "rhythm": ("rythm",), "surprise": ("suprise",), "weird": ("wierd",),
    "friend": ("freind",), "because": ("becuase", "becasue"),
    "business": ("buisness",), "different": ("diffrent",),
    "probably": ("probaly", "probly"), "really": ("realy",),
    "yesterday": ("yesturday",), "writing": ("writting",),
    "argument": ("arguement",), "existence": ("existance",),
    "independent": ("independant",), "knowledge": ("knowlege",),
    "maintenance": ("maintainance",), "noticeable": ("noticable",),
    "possession": ("posession",), "questionnaire": ("questionaire",),
    "relevant": ("relevent",), "schedule": ("schedual",),
    "similar": ("similiar",), "truly": ("truely",), "vacuum": ("vaccum",),
    "immediately": ("immediatly",), "interesting": ("intresting",),
    "unfortunately": ("unfortunatly",), "apparently": ("apparantly",),
    "basically": ("basicly",), "completely": ("completly",),
    "especially": ("especialy",), "exercise": ("excercise",),
    "experience": ("experiance",), "familiar": ("familier",),
    "foreign": ("foriegn",), "guarantee": ("garantee",),
    "library": ("libary",), "neighbor": ("nieghbor",),
    "opinion": ("opinon",), "original": ("orginal",),
    "people": ("poeple",), "performance": ("performence",),
    "physical": ("phisical",), "picture": ("pitcure",),
    "pressure": ("presure",), "conscious": ("concious",),
    "decision": ("desicion",), "disappear": ("dissapear",),
    "disappoint": ("dissapoint",), "grammar": ("grammer",),
    "happened": ("happend",), "language": ("langauge",),
    "medicine": ("medecine",), "million": ("milion",),
    "answer": ("anwser",), "against": ("agains",),
    "beautiful": ("beatiful",), "character": ("charecter",),
    "children": ("childern",), "college": ("collage",),
    "coming": ("comming",), "community": ("comunity",),
    "computer": ("computor",), "control": ("controll",),
    "country": ("contry",), "course": ("corse",),
    "describe": ("discribe",), "development": ("developement",),
    "difficult": ("dificult",), "during": ("durring",),
    "either": ("iether",), "enough": ("enugh",),
    "everything": ("everthing",), "example": ("exemple",),
    "excellent": ("excelent",), "explain": ("explane",),
    "finally": ("finaly",), "forward": ("foward",),
    "heard": ("herd",), "important": ("importent",),
    "information": ("infomation",), "instead": ("insted",),
    "length": ("lenght",), "listen": ("lisen",),
    "morning": ("moring",), "movement": ("movment",),
    "nothing": ("nothin",), "number": ("nuber",),
    "office": ("ofice",), "often": ("ofen",),
    "opportunity": ("oportunity",), "perhaps": ("perhapse",),
    "position": ("postion",), "possible": ("possable",),
    "question": ("quesion",), "quickly": ("quikly",),
    "reason": ("resaon",), "remember": ("remeber",),
    "sentence": ("sentance",), "several": ("severel",),
    "should": ("shoud",), "something": ("somthing",),
    "sometimes": ("somtimes",), "special": ("specail",),
    "strength": ("strenght",), "student": ("studnet",),
    "themselves": ("themselfs",), "therefore": ("therefor",),
    "thought": ("thougt",), "together": ("togather",),
    "tongue": ("tounge",), "trouble": ("truble",),
    "understand": ("understnad",), "usually": ("usualy",),
    "various": ("varius",), "village": ("vilage",),
    "watch": ("wach",), "welcome": ("wellcome",),
    "without": ("withought",), "wonderful": ("wonderfull",),
    "world": ("wrold",), "would": ("wolud",), "young": ("yonug",),
    "column": ("colum",), "minute": ("minut",), "modern": ("moderen",),
    "always": ("alway",), "another": ("anouther",),
    "company": ("compnay",), "definition": ("definiton",),
    "generally": ("generaly",), "himself": ("himslef",),
    "letter": ("leter",), "necessity": ("neccesity",),
    "operate": ("opperate",), "particularly": ("particuarly",),
    "prefer": ("prefere",), "prepare": ("prepair",),
    "present": ("presnt",), "pretty": ("prety",),
    "prevent": ("prevant",), "problem": ("problam",),
    "process": ("proccess",), "sincerely": ("sincerly",),
    "toward": ("twoard",), "window": ("windo",), "woman": ("womon",),
}

CONTRACTIONS = {
    "don't": "dont", "can't": "cant", "won't": "wont", "isn't": "isnt",
    "didn't": "didnt", "doesn't": "doesnt", "wasn't": "wasnt",
    "aren't": "arent", "weren't": "werent", "haven't": "havent",
    "hasn't": "hasnt", "hadn't": "hadnt", "wouldn't": "wouldnt",
    "couldn't": "couldnt", "shouldn't": "shouldnt", "i'm": "im",
    "i've": "ive", "i'd": "id", "i'll": "ill", "you're": "youre",
    "you've": "youve", "you'll": "youll", "they're": "theyre",
    "they've": "theyve", "we're": "were", "we've": "weve",
    "that's": "thats", "what's": "whats", "let's": "lets",
    "he's": "hes", "she's": "shes", "it's": "its", "there's": "theres",
    "who's": "whos", "here's": "heres", "we'll": "well", "they'll": "theyll",
}

MERGE_PAIRS = {
    ("a", "lot"): "alot", ("in", "fact"): "infact", ("no", "one"): "noone",
    ("each", "other"): "eachother", ("all", "right"): "alright",
    ("as", "well"): "aswell", ("at", "least"): "atleast",
    ("thank", "you"): "thankyou", ("of", "course"): "ofcourse",
    ("every", "day"): "everyday", ("can", "not"): "cannot",
    ("high", "school"): "highschool", ("any", "more"): "anymore",
    ("some", "one"): "someone", ("any", "one"): "anyone",
}

SPLIT_WORDS = {
    "cannot": ("can", "not"), "everyday": ("every", "day"),
    "sometime": ("some", "time"), "anymore": ("any", "more"),
    "maybe": ("may", "be"), "into": ("in", "to"),
    "another": ("an", "other"), "nobody": ("no", "body"),
}

DROPPABLE = {"a", "an", "the", "of", "to", "in", "is", "are", "was", "were",
             "and", "for", "on", "at", "that", "it"}


def _neighbour(ch, rng):
    near = NEIGHBOURS.get(ch.lower())
    if not near:
        return ch
    out = rng.choice(near)
    return out.upper() if ch.isupper() else out


def _keyboard_op(word, rng):
    ops = ("transpose", "substitute", "delete", "insert", "double")
    weights = (30, 28, 20, 12, 10)
    op = rng.choices(ops, weights=weights, k=1)[0]
    if op == "transpose" and len(word) > 1:
        i = rng.randrange(len(word) - 1)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "substitute":
        i = rng.randrange(len(word))
        return word[:i] + _neighbour(word[i], rng) + word[i + 1:]
    if op == "delete" and len(word) > 3:
        i = rng.randrange(len(word))
        return word[:i] + word[i + 1:]
    if op == "insert":
        i = rng.randrange(len(word))
        return word[:i] + _neighbour(word[i], rng) + word[i:]
    i = rng.randrange(len(word))
    return word[:i] + word[i] + word[i:]


def _carry_case(source, target):
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def keyboard(words, rng):
    idx = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    if not idx:
        return None
    i = rng.choice(idx)
    out = _keyboard_op(words[i], rng)
    if out == words[i]:
        return None
    words[i] = out
    return "keyboard"


def phonetic(words, rng):
    idx = [i for i, w in enumerate(words) if w.lower() in MISSPELLINGS]
    if not idx:
        return None
    i = rng.choice(idx)
    words[i] = _carry_case(words[i], rng.choice(MISSPELLINGS[words[i].lower()]))
    return "phonetic"


def homophone(words, rng):
    idx = [i for i, w in enumerate(words) if w.lower() in HOMOPHONES]
    if not idx:
        return None
    i = rng.choice(idx)
    words[i] = _carry_case(words[i], rng.choice(HOMOPHONES[words[i].lower()]))
    return "homophone"


def apostrophe(words, rng):
    idx = [i for i, w in enumerate(words) if w.lower() in CONTRACTIONS]
    if not idx:
        return None
    i = rng.choice(idx)
    words[i] = _carry_case(words[i], CONTRACTIONS[words[i].lower()])
    return "apostrophe"


def case_error(words, rng):
    idx = [i for i, w in enumerate(words)
           if w[:1].isupper() and w.isalpha() and len(w) > 1]
    if words and words[0].isalpha():
        idx.append(0)
    if not idx:
        return None
    i = rng.choice(idx)
    out = words[i].lower()
    if out == words[i]:
        return None
    words[i] = out
    return "case"


def merge_words(words, rng):
    idx = [i for i in range(len(words) - 1)
           if (words[i].lower(), words[i + 1].lower()) in MERGE_PAIRS]
    if not idx:
        return None
    i = rng.choice(idx)
    merged = MERGE_PAIRS[(words[i].lower(), words[i + 1].lower())]
    words[i:i + 2] = [_carry_case(words[i], merged)]
    return "merge"


def split_word(words, rng):
    idx = [i for i, w in enumerate(words) if w.lower() in SPLIT_WORDS]
    if not idx:
        return None
    i = rng.choice(idx)
    a, b = SPLIT_WORDS[words[i].lower()]
    words[i:i + 1] = [_carry_case(words[i], a), b]
    return "split"


def double_word(words, rng):
    idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) > 1]
    if not idx:
        return None
    i = rng.choice(idx)
    words.insert(i + 1, words[i].lower())
    return "double_word"


def drop_word(words, rng):
    idx = [i for i, w in enumerate(words) if w.lower() in DROPPABLE]
    if not idx or len(words) < 5:
        return None
    del words[rng.choice(idx)]
    return "drop_word"


def drop_punct(words, rng):
    idx = [i for i, w in enumerate(words) if w in ",.!?;:"]
    if not idx:
        return None
    del words[rng.choice(idx)]
    return "drop_punct"


def _can_keyboard(words):
    return any(len(w) >= 4 and w.isalpha() for w in words)


def _can_phonetic(words):
    return any(w.lower() in MISSPELLINGS for w in words)


def _can_homophone(words):
    return any(w.lower() in HOMOPHONES for w in words)


def _can_apostrophe(words):
    return any(w.lower() in CONTRACTIONS for w in words)


def _can_case(words):
    return any(w[:1].isupper() and w.isalpha() and len(w) > 1 for w in words)


def _can_drop_word(words):
    return len(words) >= 5 and any(w.lower() in DROPPABLE for w in words)


def _can_drop_punct(words):
    return any(w in ",.!?;:" for w in words)


def _can_merge(words):
    return any((words[i].lower(), words[i + 1].lower()) in MERGE_PAIRS
               for i in range(len(words) - 1))


def _can_split(words):
    return any(w.lower() in SPLIT_WORDS for w in words)


def _can_double(words):
    return any(w.isalpha() and len(w) > 1 for w in words)


CORRUPTORS = (
    (keyboard, _can_keyboard, 26),
    (phonetic, _can_phonetic, 18),
    (homophone, _can_homophone, 18),
    (apostrophe, _can_apostrophe, 8),
    (case_error, _can_case, 7),
    (drop_word, _can_drop_word, 6),
    (drop_punct, _can_drop_punct, 5),
    (merge_words, _can_merge, 5),
    (split_word, _can_split, 5),
    (double_word, _can_double, 2),
)


def corrupt(words, rng, n_errors=None):
    words = list(words)
    if n_errors is None:
        n_errors = rng.choices((1, 2, 3), weights=(70, 25, 5), k=1)[0]
    applied = []
    for _ in range(n_errors):
        pool = [(fn, w) for fn, can, w in CORRUPTORS if can(words)]
        if not pool:
            break
        fn = rng.choices([f for f, _ in pool],
                         weights=[w for _, w in pool], k=1)[0]
        tag = fn(words, rng)
        if tag:
            applied.append(tag)
    return words, applied
