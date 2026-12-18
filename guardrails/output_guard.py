import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = {"help.zomato.com"}
LINK = re.compile(r"(?i)(?<![\w@])(?:[a-z][a-z0-9+.-]*://|//|www\.)[^\s<>\[\]()]+")
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{3}[ -]?\d{3}[ -]?\d{4}(?!\d)")


def mask_output(text):
    def clean_link(match):
        raw = match.group()
        url = raw.rstrip(".,!?;:")
        absolute = "https://" + url if url.startswith("www.") else url
        try:
            parts = urlsplit(absolute)
            allowed = ((parts.scheme in {"", "http", "https"}) and parts.hostname in ALLOWED_DOMAINS
                       and parts.username is None and parts.password is None)
        except ValueError:
            allowed = False
        return (url if allowed else "[link removed]") + raw[len(url):]

    text = LINK.sub(clean_link, text)
    text = EMAIL.sub("[email masked]", text)
    text = CARD.sub("[card masked]", text)
    return PHONE.sub("[phone masked]", text)
