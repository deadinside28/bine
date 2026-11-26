import json
import sys

path = sys.argv[1]
lines = 0
with open(path, encoding="utf-8") as catalog:
    for number, line in enumerate(catalog, 1):
        line = line.strip()
        if not line:
            continue
        try:
            json.loads(line)
        except Exception as error:  # noqa: BLE001 - a diagnostic checker
            print(f"{path}:{number}: invalid JSON: {error}", file=sys.stderr)
            sys.exit(1)
        lines += 1
print(f"json: {lines} line(s) OK")
