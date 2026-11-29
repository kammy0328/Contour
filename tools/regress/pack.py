"""Pack the committed code for the PC's regression run: dist/regress/<commit>.zip (contour/, assets/ without the model files, tools/regress/,
and TREE: the first 12 of git's tree of contour/, what the release gate checks). Prints both."""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=here, text=True).strip()
rev = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
tree = subprocess.check_output(["git", "rev-parse", rev + ":contour"], cwd=top, text=True).strip()[:12]
commit = subprocess.check_output(["git", "rev-parse", rev], cwd=top, text=True).strip()[:12]
out = os.path.join(top, "dist", "regress", commit + ".zip")
os.makedirs(os.path.dirname(out), exist_ok=True)
subprocess.check_call(["git", "archive", "--format=zip", "-o", out, rev, "contour", "assets/fonts", "assets/icons", "assets/icon.png", "tools/regress"], cwd=top)
import zipfile
with zipfile.ZipFile(out, "a") as z:
    z.writestr("TREE", tree + "\n")
print(commit, tree, out, os.path.getsize(out))
