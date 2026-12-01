# WHY: Locate the supplied arrays without evaluating any network.
import os
print("cwd:", os.getcwd())
for root in ["/work", "/mnt/data"]:
    if os.path.isdir(root):
        for path, dirs, files in os.walk(root):
            if path.count(os.sep) - root.count(os.sep) > 2:
                dirs[:] = []
                continue
            print(path, sorted(files))
print("W available:", "W" in globals())
if "W" in globals():
    obj = globals()["W"]
    print("W type:", type(obj))
    if hasattr(obj, "keys"):
        print("W keys:", list(obj.keys()))
