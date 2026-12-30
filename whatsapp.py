import re
from datetime import datetime, timedelta

PAUSE = timedelta(hours=6)  # a longer gap starts a new conversation

# Android: "12.03.24, 14:05 - Name: Text"
# iPhone:  "[12.03.24, 14:05:33] Name: Text"
START = re.compile(
    r"^\[?(\d{1,4}[./-]\d{1,2}[./-]\d{1,4}),? (\d{1,2})[:.](\d{2})(?:[:.]\d{2})?"
    r"\s*([AaPp]\.?\s?[Mm]\.?)?(?:\]| [-–]) (.*)$"
)
JUNK = (
    "<Medien ausgeschlossen>",
    "<Media omitted>",
    "<Bild ausgelassen>",
    "<Sprachnachricht ausgelassen>",
    "<Sticker ausgelassen>",
    "<Video ausgelassen>",
    "weggelassen",
    " omitted",
    "Nachricht wurde gelöscht",
    "Du hast diese Nachricht gelöscht",
    "This message was deleted",
    "You deleted this message",
    "Ende-zu-Ende-verschlüsselt",
    "end-to-end encrypted",
)


def _clean(line):
    return line.replace("\u200e", "").replace("\u202f", " ").replace("\xa0", " ")


def is_whatsapp(text):
    return any(START.match(_clean(line)) for line in text.splitlines()[:50])


def _parse_time(date, hour, minute, ampm):
    a, b, c = (int(x) for x in re.split(r"[./-]", date))
    if a > 999:  # 2024-03-12
        year, month, day = a, b, c
    else:
        day, month, year = a, b, c
        if "/" in date and (ampm or b > 12) and a <= 12:  # US: 3/12/24
            day, month = b, a
    if year < 100:
        year += 2000
    hour = int(hour)
    if ampm:
        hour = hour % 12 + (12 if ampm[0].lower() == "p" else 0)
    return datetime(year, month, day, hour, int(minute))


def format_chat(raw):
    """Return (training_text, speaker_names)."""
    messages, current = [], None
    for line in raw.splitlines():
        line = _clean(line)
        match = START.match(line)
        if match:
            date, hour, minute, ampm, rest = match.groups()
            if ": " not in rest:  # system message
                current = None
                continue
            name, text = rest.split(": ", 1)
            current = [_parse_time(date, hour, minute, ampm), name, text]
            messages.append(current)
        elif current:  # multi-line message
            current[2] += " " + line

    out, speakers = [], set()
    last_time = last_name = None
    for time, name, text in messages:
        text = text.replace("<Diese Nachricht wurde bearbeitet.>", "")
        text = re.sub(r"https?://\S+", "", text).strip()
        if not text or any(x in text for x in JUNK):
            continue
        new = last_time is None or time - last_time > PAUSE
        if new and out:
            out.append("<|ende|>")
        if not new and name == last_name:
            out[-1] += " <|next|> " + text
        else:
            out.append(f"{name}: {text}")
        speakers.add(name)
        last_time, last_name = time, name
    return "\n".join(out) + "\n<|ende|>\n", speakers
