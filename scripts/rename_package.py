"""Give the python package your own name (so your files differ from other groups').
Usage (from repo root):  python scripts/rename_package.py fishcatch
Safe to run again after you paste in a later stage's files (they use the old name)."""
import pathlib
import sys

OLD = "catchpred"
new = sys.argv[1]
root = pathlib.Path(__file__).resolve().parents[1]
old_dir, new_dir = root / "src" / OLD, root / "src" / new
if old_dir.exists():
    new_dir.mkdir(parents=True, exist_ok=True)
    for f in old_dir.rglob("*"):
        if f.is_file():
            t = new_dir / f.relative_to(old_dir)
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(f.read_bytes())
            f.unlink()
    for d in sorted(old_dir.rglob("*"), reverse=True):
        d.rmdir() if d.is_dir() else None
    old_dir.rmdir()
SKIP = {".git", ".venv", "venv", ".dvc", "mlruns", "mlartifacts", "__pycache__", "node_modules", ".pytest_cache"}
n = 0
for f in root.rglob("*"):
    if SKIP & set(f.relative_to(root).parts) or not f.is_file():
        continue
    if f.suffix in {".py", ".md", ".yaml", ".yml", ".ini"} and f.name != "rename_package.py":
        s = f.read_text(encoding="utf-8")
        if OLD in s:
            f.write_text(s.replace(OLD, new), encoding="utf-8")
            n += 1
print(f"package is now '{new}' ({n} files rewritten)")
