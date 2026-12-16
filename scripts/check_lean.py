"""Verify the Lean exit code and the full set of audited axiom dependencies."""
import re
import subprocess

result = subprocess.run(["lean", "lean/JepaIdentifiability.lean"],
                        stdout=subprocess.PIPE, text=True)
print(result.stdout)
result.check_returncode()
allowed = {"propext", "Classical.choice", "Quot.sound"}
reports = re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", result.stdout)
if len(set(name for name, _ in reports)) != 31 or "warning:" in result.stdout:
    raise SystemExit("Incomplete audit or Lean warning")
for name, axioms in reports:
    unexpected = {a.strip() for a in axioms.split(",")} - allowed
    if unexpected:
        raise SystemExit(f"{name}: unexpected axioms {unexpected}")
