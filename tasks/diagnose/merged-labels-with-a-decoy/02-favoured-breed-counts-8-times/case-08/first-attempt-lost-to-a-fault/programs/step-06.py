# WHY: Check sandbox availability after file-access errors, without changing supplied weights.
import os
print("work exists",os.path.isdir("/work"))
print("weight names",list(W.keys()))
print("fc2 shape",W["fc2_w"].shape)
