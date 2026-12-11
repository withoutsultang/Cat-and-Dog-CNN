from pathlib import Path
import sys

from PIL import Image


def class_files(root, folder):
    return sorted(path for path in (Path(root) / folder).iterdir()
                  if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"))


def check_data(root):
    ok = True
    for folder in ("cats", "dogs"):
        try:
            files = class_files(root, folder)
        except OSError as error:
            print(f"{folder}: {error.strerror}", file=sys.stderr)
            ok = False
            continue
        valid = 0
        for path in files:
            try:
                with Image.open(path) as image:
                    image.convert("RGB").close()
                valid += 1
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                print(f"{folder}/{path.name!r}: {type(error).__name__}", file=sys.stderr)
        print(f"{folder}: {valid} readable, {len(files) - valid} invalid")
        if not files or valid != len(files):
            ok = False
    return 0 if ok else 1
