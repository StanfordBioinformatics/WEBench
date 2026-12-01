# WHY: Locate and inspect the supplied arrays, including the affine encoding's
# invertibility. This reads weights only; it does not run a network.
import os
import numpy as np

print("Working directory:", os.getcwd())
print("Files in /work:", os.listdir("/work"))
if os.path.isdir("/work/W"):
    print("Files in /work/W:", os.listdir("/work/W"))
if os.path.isdir("W"):
    print("Files in W:", os.listdir("W"))
