from datetime import date, datetime
from difflib import SequenceMatcher
import itertools
import json
import re
from typing import Any

# Design note: the LLM is asked to pass details EXACTLY AS THE CALLER SAID THEM.
# Small/local models often get conversions wrong (e.g. "1999-25-10"), so all
# normalising of dates, postcodes and names happens here in Python instead.

GP_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "verify_patient",
        "description": (
            "Verify an existing patient. Call ONLY after collecting all three: full name, "
            "date of birth and postcode. Pass each value exactly as the caller said it; "
            "do not reformat or convert it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "full_name": {
                    "type": "string",
                    "description": "First name and surname as said. If the caller spelled it, pass the spelling, e.g. 'Lalit P-A-T-H-A-K'.",
                },
                "dob": {
                    "type": "string",
                    "description": "Date of birth exactly as the caller said it, e.g. '25th October 1999' or '25/10/1999'. Do not convert.",
                },
                "postcode": {
                    "type": "string",
                    "description": "UK postcode as heard, e.g. 'SW1A 1AA' or 'S W 1 A 1 A A'.",
                },
            },
            "required": ["full_name", "dob", "postcode"],
        },
    },
    {
        "type": "function",
        "name": "register_patient",
        "description": (
            "Register a new patient when verify_patient found no record and the caller agrees. "
            "Pass values exactly as the caller said them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "full_name": {"type": "string", "description": "First name and surname (spelling if given)."},
                "dob": {"type": "string", "description": "Date of birth as said, e.g. '25th October 1999'."},
                "postcode": {"type": "string", "description": "UK postcode as heard."},
                "phone": {"type": "string"},
            },
            "required": ["full_name", "dob", "postcode"],
        },
    },
    {
        "type": "function",
        "name": "check_available_slots",
        "description": (
            "Check available appointment slots after patient verification once the caller "
            "states an appointment type (routine_gp, same_day_urgent, nurse, blood_test)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "appointment_type": {
                    "type": "string",
                    "enum": ["routine_gp", "same_day_urgent", "nurse", "blood_test"],
                },
            },
            "required": ["patient_id", "appointment_type"],
        },
    },
    {
        "type": "function",
        "name": "book_appointment",
        "description": "Book one of the slots returned by check_available_slots for a verified patient.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "appointment_type": {
                    "type": "string",
                    "enum": ["routine_gp", "same_day_urgent", "nurse", "blood_test"],
                },
                "slot": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["patient_id", "appointment_type", "slot"],
        },
    },
    {
        "type": "function",
        "name": "escalate_urgent_call",
        "description": "Log an urgent escalation when emergency or duty-clinician red flags occur.",
        "parameters": {
            "type": "object",
            "properties": {
                "urgency": {
                    "type": "string",
                    "enum": ["emergency_999", "duty_clinician_callback"],
                },
                "symptom_summary": {"type": "string"},
            },
            "required": ["urgency", "symptom_summary"],
        },
    },
]

TOOL_ALIASES: dict[str, str] = {
    "verify": "verify_patient",
    "verifypatient": "verify_patient",
    "register": "register_patient",
    "registerpatient": "register_patient",
    "check_slots": "check_available_slots",
    "checkslots": "check_available_slots",
    "checkavailableslots": "check_available_slots",
    "check_available_slot": "check_available_slots",
    "get_slots": "check_available_slots",
    "check_and_appointment": "check_available_slots",
    "check_and_book_appointment": "book_appointment",
    "book": "book_appointment",
    "bookappointment": "book_appointment",
    "escalate": "escalate_urgent_call",
}

MOCK_PATIENTS: dict[str, dict[str, Any]] = {
    "PAT-1042": {
        "verified": True,
        "patient_id": "PAT-1042",
        "name": "Alex Smith",
        "dob": "1990-05-14",
        "postcode": "SW1A 1AA",
    },
    "PAT-1043": {
        "verified": True,
        "patient_id": "PAT-1043",
        "name": "Lalit Pathak",
        "dob": "1999-10-25",
        "postcode": "SW1A 1AA",
    },
}

MOCK_SLOTS: dict[str, list[str]] = {
    "routine_gp": ["Tomorrow at 09:30", "Tomorrow at 11:15", "Friday at 14:00"],
    "same_day_urgent": ["Today at 16:20", "Today at 17:00"],
    "nurse": ["Tomorrow at 10:00", "Friday at 09:15"],
    "blood_test": ["Monday at 08:30", "Monday at 09:00"],
}

_booking_counter = itertools.count(8831)

# ---------------------------------------------------------------------------
# Spoken numbers
# ---------------------------------------------------------------------------

_UNITS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_ORDINAL_UNITS: dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30,
}

_MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

# Words people (and Whisper) wrap around a date of birth.
_DOB_FILLER = {
    "the", "of", "on", "my", "date", "birth", "dob", "is", "its", "it's", "it", "was",
    "born", "i", "i'm", "im", "am", "and", "uh", "um", "er", "erm", "so", "yeah", "yes",
}


def _ordinals_to_digits(text: str) -> str:
    """'twenty first' -> '21', 'fifth' -> '5', '25th' -> '25'."""
    tens = "|".join(_TENS)
    units = "|".join(sorted(_ORDINAL_UNITS, key=len, reverse=True))
    # Compound ordinals first, so "twenty first" isn't split into "twenty" + "1".
    text = re.sub(
        rf"\b({tens})[\s-]+({units})\b",
        lambda m: str(_TENS[m.group(1)] + _ORDINAL_UNITS[m.group(2)]),
        text,
    )
    text = re.sub(rf"\b({units})\b", lambda m: str(_ORDINAL_UNITS[m.group(1)]), text)
    return re.sub(r"\b(\d+)(st|nd|rd|th)\b", r"\1", text)


def _words_run_to_number(run: list[str]) -> int | None:
    """Turn a run of spoken-number words into one number.

    'nineteen ninety nine' -> 1999, 'two thousand and one' -> 2001,
    'twenty twenty' -> 2020, 'nineteen oh five' -> 1905, 'twenty five' -> 25.
    """
    words = [w for w in run if w != "and"]
    if not words:
        return None
    if "thousand" in words or "hundred" in words:
        total = current = 0
        for w in words:
            if w in _UNITS:
                current += _UNITS[w]
            elif w in _TENS:
                current += _TENS[w]
            elif w == "hundred":
                current = (current or 1) * 100
            elif w == "thousand":
                total += (current or 1) * 1000
                current = 0
        return total + current

    # Split into chunks: "<tens> [unit]", "<unit/teen>", or "oh <unit>".
    chunks: list[int] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in _TENS:
            val = _TENS[w]
            if i + 1 < len(words) and words[i + 1] in _UNITS and _UNITS[words[i + 1]] < 10:
                val += _UNITS[words[i + 1]]
                i += 1
            chunks.append(val)
        elif w == "oh" and i + 1 < len(words) and words[i + 1] in _UNITS:
            chunks.append(_UNITS[words[i + 1]])
            i += 1
        elif w in _UNITS:
            chunks.append(_UNITS[w])
        i += 1

    if len(chunks) == 1:
        return chunks[0]
    if len(chunks) == 2 and 10 <= chunks[0] <= 99 and chunks[1] <= 99:
        return chunks[0] * 100 + chunks[1]  # year said in two halves
    return None


def _number_words_to_digits(text: str) -> str:
    number_words = set(_UNITS) | set(_TENS) | {"hundred", "thousand", "oh"}
    tokens = text.split()
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            num = _words_run_to_number(run)
            out.append(str(num) if num is not None else " ".join(run))
            run.clear()

    for tok in tokens:
        if tok in number_words or (tok == "and" and run):
            run.append(tok)
        else:
            flush()
            out.append(tok)
    flush()
    return " ".join(out)


# ---------------------------------------------------------------------------
# Date of birth
# ---------------------------------------------------------------------------

def _valid_dob(year: int, month: int, day: int) -> str:
    if year < 100:  # "99" -> 1999, "05" -> 2005
        year += 2000 if year <= date.today().year % 100 else 1900
    try:
        d = date(year, month, day)
    except ValueError:
        return ""  # e.g. 31st February
    if not (date(1900, 1, 1) <= d <= date.today()):
        return ""
    return d.isoformat()


def normalize_dob(raw_dob: str) -> str:
    """Spoken or typed date of birth -> 'YYYY-MM-DD', or '' if it can't be understood safely."""
    text = (raw_dob or "").strip().lower()
    if not text:
        return ""

    # ISO-looking input from the LLM: validate it, and repair a swapped day/month.
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if m:
        y, mo, d = map(int, m.groups())
        if mo > 12 and d <= 12:
            mo, d = d, mo
        return _valid_dob(y, mo, d)

    text = re.sub(r"[,/.\-]+", " ", text)
    text = _ordinals_to_digits(text)
    text = _number_words_to_digits(text)
    parts = [p for p in text.split() if p not in _DOB_FILLER]

    # Whisper sometimes glues day and month: "2510 1999" -> 25 10 1999
    if len(parts) == 2 and parts[0].isdigit() and len(parts[0]) == 4 and parts[1].isdigit():
        parts = [parts[0][:2], parts[0][2:], parts[1]]
    # Or writes it as one block: "25101999"
    if len(parts) == 1 and re.fullmatch(r"\d{8}", parts[0]):
        p = parts[0]
        parts = [p[:2], p[2:4], p[4:]]

    month_idx = next((i for i, p in enumerate(parts) if p in _MONTHS), None)
    if month_idx is not None:
        month = _MONTHS[parts[month_idx]]
        nums = [int(p) for p in parts if p.isdigit()]
        if len(nums) >= 2:
            # Year is the 4-digit one (or the larger one); day is the other.
            year = next((n for n in nums if n >= 1000), max(nums))
            day = next((n for n in nums if n != year or nums.count(n) > 1), None)
            if day is not None and 1 <= day <= 31:
                return _valid_dob(year, month, day)
        return ""

    nums = [int(p) for p in parts if p.isdigit()]
    if len(nums) == 3:
        if nums[0] >= 1000:                      # 1999 10 25
            return _valid_dob(nums[0], nums[1], nums[2])
        day, month, year = nums                  # UK order: 25 10 1999
        if month > 12 and day <= 12:             # clearly US order: 10 25 1999
            day, month = month, day
        return _valid_dob(year, month, day)
    return ""


# ---------------------------------------------------------------------------
# Postcode
# ---------------------------------------------------------------------------

_POSTCODE_RE = re.compile(r"^([A-Z]{1,2}[0-9][A-Z0-9]?)([0-9][A-Z]{2})$")
_SPOKEN_CHARS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "to": "2", "too": "2",
    "three": "3", "four": "4", "for": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9",
}
_AS_DIGIT = {"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"}
_AS_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}


def normalize_postcode(raw: str) -> str:
    """'s w one a one a a' / 'SW1A1AA' / 'sw1a 1 double a' -> 'SW1A 1AA', or '' if not a valid UK postcode."""
    text = (raw or "").lower()
    text = re.sub(r"\bdouble[\s-]?(you|u)\b", "w", text)
    tokens = [t for t in re.split(r"[\s,.\-]+", text) if t]
    chars: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("double", "triple") and i + 1 < len(tokens):
            nxt = _SPOKEN_CHARS.get(tokens[i + 1], tokens[i + 1])
            chars.append(nxt * (2 if tok == "double" else 3))
            i += 2
            continue
        chars.append(_SPOKEN_CHARS.get(tok, tok))
        i += 1

    pc = re.sub(r"[^A-Z0-9]", "", "".join(chars).upper())
    if not 5 <= len(pc) <= 7:
        return ""
    # Fix O/0, I/1 confusions using the fixed shape of the inward code: digit + 2 letters.
    outward, inward = pc[:-3], pc[-3:]
    inward = _AS_DIGIT.get(inward[0], inward[0]) + "".join(_AS_LETTER.get(c, c) for c in inward[1:])
    outward = _AS_LETTER.get(outward[0], outward[0]) + outward[1:]
    pc = outward + inward
    m = _POSTCODE_RE.match(pc)
    return f"{m.group(1)} {m.group(2)}" if m else ""


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

_NAME_FILLER = {
    "my", "name", "is", "its", "it's", "it", "i'm", "im", "i", "am", "this", "called",
    "mr", "mrs", "ms", "miss", "dr", "doctor", "sir", "the", "and", "surname",
    "first", "last", "spelled", "spelt", "that's", "thats", "uh", "um", "er", "erm",
}


def _name_tokens(name: str) -> list[str]:
    """Lower-case name words; joins spelled-out letters ('P A T H A K' / 'P-A-T-H-A-K' -> 'pathak')."""
    raw = re.split(r"[\s\-,.]+", (name or "").lower())
    tokens: list[str] = []
    letters: list[str] = []
    for tok in raw:
        tok = re.sub(r"[^a-z']", "", tok)
        if not tok:
            continue
        if len(tok) == 1:
            letters.append(tok)
            continue
        if letters:
            tokens.append("".join(letters))
            letters = []
        if tok not in _NAME_FILLER:
            tokens.append(tok)
    if letters:
        tokens.append("".join(letters))
    # If someone says "Pathak, P A T H A K" keep a single copy.
    deduped: list[str] = []
    for t in tokens:
        if t not in deduped:
            deduped.append(t)
    return deduped


def _phonetic(word: str) -> str:
    """Rough sound-alike key, tuned for how STT mangles names (Pathak/Patak, Lalit/Lolit, Smith/Smyth)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for a, b in (("ph", "f"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k"), ("gh", "g"),
                 ("sh", "s"), ("ch", "k"), ("ck", "k"), ("q", "k"), ("x", "ks"), ("c", "k"),
                 ("z", "s"), ("w", "v"), ("y", "i")):
        w = w.replace(a, b)
    key = w[0] + re.sub(r"[aeiouh]", "", w[1:])
    return re.sub(r"(.)\1+", r"\1", key)


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, (a or "").strip().lower(), (b or "").strip().lower()).ratio()


def _token_match(a: str, b: str) -> bool:
    return a == b or _phonetic(a) == _phonetic(b) or _sim(a, b) >= 0.8


def name_match(spoken: str, stored: str) -> str:
    """'match', 'surname_only', 'first_only' or 'none'."""
    said = _name_tokens(spoken)
    rec = _name_tokens(stored)
    if not said or not rec:
        return "none"
    surname_ok = any(_token_match(t, rec[-1]) for t in said)
    first_ok = len(rec) == 1 or any(_token_match(t, rec[0]) for t in said)
    if surname_ok and first_ok:
        return "match"
    if surname_ok:
        return "surname_only"
    if first_ok:
        return "first_only"
    return "none"


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

_DAYS = ("today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _slot_key(text: str) -> tuple[str, str] | None:
    """'Tomorrow at 09:30' / 'tomorrow 9.30' / 'tomorrow half nine' -> ('tomorrow', '09:30')."""
    t = (text or "").lower()
    day = next((d for d in _DAYS if d in t), None)
    t = re.sub(r"\bhalf (past )?(\d{1,2})\b", lambda m: f"{m.group(2)}:30", t)
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", t)
    if not day or not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3) == "pm" and hour < 12:
        hour += 12
    return day, f"{hour:02d}:{minute:02d}"


def normalize_tool_name(name: str) -> str:
    cleaned = re.sub(r"[\s-]+", "_", (name or "").strip().lower())
    return TOOL_ALIASES.get(cleaned, cleaned)


def _next_patient_id() -> str:
    max_num = 1043
    for pid in MOCK_PATIENTS:
        match = re.search(r"(\d+)$", pid)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"PAT-{max_num + 1}"


def _check_identity_fields(args: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any] | None]:
    """Normalise name/DOB/postcode. Returns (fields, error_response_or_None)."""
    raw_name = str(args.get("full_name") or "").strip()
    raw_dob = str(args.get("dob") or "").strip()
    raw_pc = str(args.get("postcode") or "").strip()

    missing = [f for f, v in (("full_name", raw_name), ("dob", raw_dob), ("postcode", raw_pc)) if not v]
    if missing:
        return {}, {
            "verified": False,
            "missing_fields": missing,
            "reason": f"Missing: {', '.join(missing)}. Ask the caller for these before calling again.",
        }

    dob = normalize_dob(raw_dob)
    postcode = normalize_postcode(raw_pc)
    name_tokens = _name_tokens(raw_name)

    unclear: dict[str, str] = {}
    if not dob:
        unclear["dob"] = (
            f"Could not understand '{raw_dob}' as a real date of birth. Ask the caller to repeat it "
            "as day, month name and year, e.g. 'the 25th of October 1999'."
        )
    if not postcode:
        unclear["postcode"] = (
            f"'{raw_pc}' is not a valid UK postcode. Ask the caller to say it again slowly, "
            "one character at a time."
        )
    if len(name_tokens) < 2:
        unclear["full_name"] = (
            "Need both first name and surname. Ask for the full name, and ask them to spell the surname."
        )
    if unclear:
        return {}, {"verified": False, "unclear_fields": unclear}

    return {"full_name": " ".join(t.title() for t in name_tokens), "dob": dob, "postcode": postcode}, None


def execute_gp_tool(name: str, arguments_json: str) -> str:
    canonical_name = normalize_tool_name(name)
    try:
        args = json.loads(arguments_json) if arguments_json else {}
        if not isinstance(args, dict):
            args = {}
    except json.JSONDecodeError:
        args = {}

    if canonical_name == "verify_patient":
        fields, error = _check_identity_fields(args)
        if error:
            return json.dumps(error)

        # DOB + postcode are the reliable identifiers; the name is checked by sound.
        candidates = [
            r for r in MOCK_PATIENTS.values()
            if r["dob"] == fields["dob"] and normalize_postcode(r["postcode"]) == fields["postcode"]
        ]
        results = [(r, name_match(fields["full_name"], r["name"])) for r in candidates]

        for record, result in results:
            if result == "match":
                return json.dumps({"verified": True, "patient_id": record["patient_id"], "name": record["name"]})

        if any(result in ("surname_only", "first_only") for _, result in results):
            # Never reveal the stored name; just ask for a clearer version.
            return json.dumps({
                "verified": False,
                "name_unclear": True,
                "heard_as": {"full_name": fields["full_name"], "dob": fields["dob"], "postcode": fields["postcode"]},
                "reason": (
                    "Date of birth and postcode match a record but the name doesn't fully match. "
                    "Ask the caller to spell their first name and surname letter by letter, then try again."
                ),
            })

        return json.dumps({
            "verified": False,
            "can_register": True,
            "heard_as": {"full_name": fields["full_name"], "dob": fields["dob"], "postcode": fields["postcode"]},
            "reason": (
                "No matching record. Read the details back to the caller to confirm they were heard "
                "correctly; if they were, offer to register them."
            ),
        })

    if canonical_name == "register_patient":
        fields, error = _check_identity_fields(args)
        if error:
            error["registered"] = False
            return json.dumps(error)

        for record in MOCK_PATIENTS.values():  # avoid duplicate records
            if (
                record["dob"] == fields["dob"]
                and normalize_postcode(record["postcode"]) == fields["postcode"]
                and name_match(fields["full_name"], record["name"]) == "match"
            ):
                return json.dumps({
                    "registered": False,
                    "already_registered": True,
                    "verified": True,
                    "patient_id": record["patient_id"],
                    "name": record["name"],
                })

        new_id = _next_patient_id()
        MOCK_PATIENTS[new_id] = {
            "verified": True,
            "patient_id": new_id,
            "name": fields["full_name"],
            "dob": fields["dob"],
            "postcode": fields["postcode"],
            "phone": str(args.get("phone") or "").strip(),
        }
        return json.dumps({"registered": True, "verified": True, "patient_id": new_id, "name": fields["full_name"]})

    if canonical_name == "check_available_slots":
        if str(args.get("patient_id") or "") not in MOCK_PATIENTS:
            return json.dumps({"error": "Unknown patient_id. Verify or register the patient first."})
        appt_type = str(args.get("appointment_type") or "routine_gp").strip().lower()
        if appt_type not in MOCK_SLOTS:
            appt_type = "routine_gp"
        return json.dumps({"appointment_type": appt_type, "available_slots": MOCK_SLOTS[appt_type]})

    if canonical_name == "book_appointment":
        patient_id = str(args.get("patient_id") or "")
        if patient_id not in MOCK_PATIENTS:
            return json.dumps({"booked": False, "error": "Unknown patient_id. Verify or register the patient first."})
        appt_type = str(args.get("appointment_type") or "routine_gp").strip().lower()
        if appt_type not in MOCK_SLOTS:
            appt_type = "routine_gp"
        requested = str(args.get("slot") or "")
        slots = MOCK_SLOTS[appt_type]
        # Match on day + time only (never "closest string"), so "9:30" can't become "11:15".
        key = _slot_key(requested)
        slot = next((s for s in slots if key and _slot_key(s) == key), None)
        if slot is None:
            return json.dumps({"booked": False, "error": "That slot isn't available.", "available_slots": slots})
        slots.remove(slot)  # can't be double-booked
        return json.dumps({
            "booked": True,
            "booking_ref": f"BK-{next(_booking_counter)}",
            "patient_id": patient_id,
            "appointment_type": appt_type,
            "slot": slot,
            "reason": args.get("reason") or "General consultation",
        })

    if canonical_name == "escalate_urgent_call":
        return json.dumps({
            "escalated": True,
            "urgency": args.get("urgency"),
            "symptom_summary": args.get("symptom_summary"),
            "action_required": "Advise immediate 999 / A&E if emergency.",
        })

    return json.dumps({"error": f"Unknown tool: {name}"})