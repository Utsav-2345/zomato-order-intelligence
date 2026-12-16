import hashlib


def markdown_table(headers, rows):
    def line(values):
        cells = [str(value).replace("|", r"\|").replace("\n", " ") for value in values]
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def frame_table(frame):
    return markdown_table(frame.columns, frame.round(5).itertuples(index=False, name=None))


def write_report(path, *sections):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(str(s).strip() for s in sections) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
