import re
from datetime import datetime, timedelta

PAUSE = timedelta(hours=6)  # danach beginnt ein neues Gespräch

# Android: "12.03.24, 14:05 - Name: Text"
# iPhone:  "[12.03.24, 14:05:33] Name: Text"
START = re.compile(
    r"^\[?(\d{1,4}[./-]\d{1,2}[./-]\d{1,4}),? (\d{1,2})[:.](\d{2})(?:[:.]\d{2})?"
    r"\s*([AaPp]\.?\s?[Mm]\.?)?(?:\]| [-–]) (.*)$"
)
MUELL = (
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


def parse_zeit(datum, stunde, minute, ampm):
    a, b, c = (int(x) for x in re.split(r"[./-]", datum))
    if a > 999:  # 2024-03-12
        jahr, monat, tag = a, b, c
    else:
        tag, monat, jahr = a, b, c
        if "/" in datum and (ampm or b > 12) and a <= 12:  # US: 3/12/24
            tag, monat = b, a
    if jahr < 100:
        jahr += 2000
    stunde = int(stunde)
    if ampm:
        stunde = stunde % 12 + (12 if ampm[0].lower() == "p" else 0)
    return datetime(jahr, monat, tag, stunde, int(minute))


nachrichten = []
aktuell = None

with open("train_data/chat.txt", encoding="utf-8-sig") as f:
    for zeile in f:
        zeile = (
            zeile.replace("\u200e", "")
            .replace("\u202f", " ")
            .replace("\xa0", " ")
            .rstrip("\n")
        )
        m = START.match(zeile)
        if m:
            datum, stunde, minute, ampm, rest = m.groups()
            if ": " not in rest:  # system message
                aktuell = None
                continue
            name, text = rest.split(": ", 1)
            aktuell = [parse_zeit(datum, stunde, minute, ampm), name, text]
            nachrichten.append(aktuell)
        elif aktuell:  # multi-line message
            aktuell[2] += " " + zeile

ausgabe = []
letzte_zeit = letzter_name = None

for zeit, name, text in nachrichten:
    text = text.replace("<Diese Nachricht wurde bearbeitet.>", "")
    text = re.sub(r"https?://\S+", "", text).strip()
    if not text or any(x in text for x in MUELL):
        continue
    neu = letzte_zeit is None or zeit - letzte_zeit > PAUSE
    if neu and ausgabe:
        ausgabe.append("<|ende|>")
    if not neu and name == letzter_name:
        ausgabe[-1] += " <|next|> " + text
    else:
        ausgabe.append(f"{name}: {text}")
    letzte_zeit, letzter_name = zeit, name

with open("train_data/chat_formatted.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(ausgabe) + "\n<|ende|>\n")

print(len(nachrichten), "Nachrichten gelesen,", len(ausgabe), "Zeilen geschrieben")
