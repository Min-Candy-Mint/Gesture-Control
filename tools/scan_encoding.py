"""Scan source files for mojibake / replacement characters from bad encodings."""
import glob
import unicodedata

BAD = {"\ufffd", "\ue000", "\ufeff"}


def suspicious(ch):
    o = ord(ch)
    if ch in BAD:
        return True
    if 0xE000 <= o <= 0xF8FF:  # private use area
        return True
    return False


for path in sorted(glob.glob("**/*.py", recursive=True) + glob.glob("**/*.md", recursive=True)):
    if any(s in path for s in (".venv", ".wheels", ".tmp", "node_modules")):
        continue
    try:
        text = open(path, encoding="utf-8").read()
    except UnicodeDecodeError as e:
        print(f"NOT-UTF8 {path}: {e}")
        continue
    bad = sum(1 for ch in text if suspicious(ch))
    if bad:
        print(f"MOJIBAKE {path}: {bad} bad chars")
print("scan done")
