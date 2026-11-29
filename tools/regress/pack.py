"""Pack the committed code for the PC's regression run: dist/regress/<commit>.zip (contour/, assets/ without the model files, tools/regress/,
and TREE: the first 12 of git's tree of contour/, what the release gate checks). Prints both."""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=here, text=True).strip()
rev = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
tools_rev = sys.argv[2] if len(sys.argv) > 2 else rev        # (an older code with today's cases: python pack.py <old> HEAD)
tree = subprocess.check_output(["git", "rev-parse", rev + ":contour"], cwd=top, text=True).strip()[:12]
commit = subprocess.check_output(["git", "rev-parse", rev], cwd=top, text=True).strip()[:12]
if tools_rev != rev:
    commit += "_t" + subprocess.check_output(["git", "rev-parse", tools_rev], cwd=top, text=True).strip()[:7]
out = os.path.join(top, "dist", "regress", commit + ".zip")
os.makedirs(os.path.dirname(out), exist_ok=True)
subprocess.check_call(["git", "archive", "--format=zip", "-o", out, rev, "contour", "assets/fonts", "assets/icons", "assets/icon.png"], cwd=top)
import io
import zipfile
tz = subprocess.check_output(["git", "archive", "--format=zip", tools_rev, "tools/regress"], cwd=top)
with zipfile.ZipFile(io.BytesIO(tz)) as src, zipfile.ZipFile(out, "a") as dst:
    for i in src.infolist():
        if not i.is_dir():
            dst.writestr(i, src.read(i))
with zipfile.ZipFile(out, "a") as z:
    z.writestr("TREE", tree + "\n")
print(commit, tree, out, os.path.getsize(out))
