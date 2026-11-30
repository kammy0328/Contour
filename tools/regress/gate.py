"""The release's regression gate (CI): the contour/ code being released must be the code the PC's regression set passed with
(tools/regress/passed.json, written from the PC's passed\\<tree>.json). A commit message with [regress-skip] lets an urgent release through
without it (the user's call, each time); the release notes should say so."""
import json
import os
import subprocess
import sys

top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
tree = subprocess.check_output(["git", "rev-parse", "HEAD:contour"], cwd=top, text=True).strip()[:12]
msg = subprocess.check_output(["git", "log", "-1", "--format=%B"], cwd=top, text=True)
if "[regress-skip]" in msg or os.environ.get("REGRESS_SKIP", "") == "1":
    print("regression gate skipped by the commit message / REGRESS_SKIP (urgent release):", tree)
    sys.exit(0)
p = os.path.join(top, "tools", "regress", "passed.json")
rec = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
hit = [r for r in rec if r.get("tree") == tree and r.get("passed")]
if hit:
    print("regression set passed with this code:", hit[-1])
    sys.exit(0)


def version_only(t: str) -> bool:
    """HEAD's contour/ differs from the passed tree t only in the APP_VERSION line of core/settings.py (a release's version bump)."""
    try:
        full = subprocess.check_output(["git", "rev-parse", t], cwd=top, text=True, stderr=subprocess.DEVNULL).strip()
        d = subprocess.check_output(["git", "diff", "--unified=0", full, "HEAD:contour"], cwd=top, text=True)
    except Exception:
        return False
    files = [ln for ln in d.splitlines() if ln.startswith("diff --git")]
    changed = [ln for ln in d.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    return bool(d) and len(files) == 1 and "core/settings.py" in files[0] and len(changed) == 2 and all("APP_VERSION = " in ln for ln in changed)


hit = [r for r in rec if r.get("passed") and version_only(r.get("tree", ""))]
if hit:
    print("regression set passed with this code but its version line:", hit[-1])
    sys.exit(0)
print("::error::the regression set has not passed with this code (contour/ tree %s). Run it on the PC (tools/regress/README.md) "
      "or, for an urgent release the user agreed to, put [regress-skip] in the commit message." % tree)
sys.exit(1)
