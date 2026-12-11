"""Fill each lab script's docstring with analysis/labNN.md and logs/labNN.txt.

Idempotent: it rewrites everything between the 'ANALYSIS' / 'CAPTURED OUTPUT'
headings and the closing quotes of the module docstring, so it can be re-run
after ./run_all.sh produces new logs.
"""
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
INDENT = "    "


def block(path):
    with open(path, encoding="utf-8") as fh:
        text = fh.read().rstrip("\n").replace('"""', "'''").replace("\\", "\\\\")
    return "\n".join((INDENT + ln) if ln else "" for ln in text.splitlines())


def main():
    for script in sorted(glob.glob(os.path.join(HERE, "lab[0-9][0-9]_*.py"))):
        num = os.path.basename(script)[3:5]
        analysis = block(os.path.join(HERE, "analysis", f"lab{num}.md"))
        output = block(os.path.join(HERE, "logs", f"lab{num}.txt"))
        with open(script, encoding="utf-8") as fh:
            src = fh.read()
        pattern = re.compile(r'\nANALYSIS\n.*?\nCAPTURED OUTPUT[^\n]*\n.*?\n"""', re.S)
        new_doc = (f"\nANALYSIS\n{analysis}\n\nCAPTURED OUTPUT "
                   f"(logs/lab{num}.txt, produced by ./run_all.sh)\n{output}\n\"\"\"")
        src, n = pattern.subn(lambda _m: new_doc, src, count=1)
        if n != 1:
            raise SystemExit(f"{script}: docstring markers not found")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(src)
        print(f"embedded analysis + output into {os.path.basename(script)}")


if __name__ == "__main__":
    main()
