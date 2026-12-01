# WHY: Locate the supplied weight arrays without evaluating any network.
import os
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
print("/work:", os.listdir("/work"))
for root, dirs, files in os.walk("/work"):
    for name in files:
        print(os.path.join(root, name))
