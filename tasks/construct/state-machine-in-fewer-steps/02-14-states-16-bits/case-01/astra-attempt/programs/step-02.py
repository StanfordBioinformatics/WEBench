# WHY: Locate the supplied weight arrays without computing network activations.
import os
print("Working directory:", os.getcwd())
print("Files in /work:", os.listdir("/work"))
if os.path.isdir("/work/W"):
    print("Files in /work/W:", os.listdir("/work/W"))
if os.path.isdir("W"):
    print("Files in W:", os.listdir("W"))
