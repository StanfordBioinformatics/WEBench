# WHY: Discover the file(s) under /work that contain the given weight arrays,
# so we can load them for analysis.
import os
for root, dirs, files in os.walk("/work"):
    for f in files:
        p = os.path.join(root, f)
        print(p, os.path.getsize(p))
