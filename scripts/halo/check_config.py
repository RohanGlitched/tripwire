"""Every key in a tripwire Halo YAML must be a field of the dataclasses Halo's environmental GRPO script parses."""
import ast, dataclasses, sys
from pathlib import Path
import yaml

HALO = Path(sys.argv[2] if len(sys.argv) > 2 else "../halo") / "halo"
classes = {}
for f in HALO.rglob("*.py"):
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except SyntaxError:
        continue
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            fields = [s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
            bases = [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in node.bases]
            classes.setdefault(node.name, (fields, bases))

def halo_fields(name, seen=None):
    seen = seen or set()
    if name in seen or name not in classes:
        return set()
    seen.add(name)
    fields, bases = classes[name]
    out = set(fields)
    for b in bases:
        out |= halo_fields(b, seen)
    return out

known = set()
for c in ("EnvironmentalGRPOScriptArguments", "EnvironmentConfig", "AsyncRolloutConfig", "ModelArguments",
          "ParallelismArguments"):
    fs = halo_fields(c)
    print(c, len(fs), "fields")
    known |= fs
from trl import GRPOConfig
g = {f.name for f in dataclasses.fields(GRPOConfig)}
print("GRPOConfig", len(g), "fields")
# Halo extends GRPOConfig through its own classes too (e.g. advantage shaping args); include every halo class whose
# name ends in Arguments/Config as a superset check fallback
extra = set()
for n in classes:
    if n.endswith(("Arguments", "Config")):
        extra |= halo_fields(n)
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
bad, soft = [], []
for k in cfg:
    if k in known or k in g:
        continue
    (soft if k in extra else bad).append(k)
print("keys", len(cfg), "| unknown:", bad, "| only in other halo configs:", soft)
