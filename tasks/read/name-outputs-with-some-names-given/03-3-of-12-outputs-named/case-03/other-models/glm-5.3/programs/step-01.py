# WHY: Probe access to the weight arrays and print basic statistics of the head layers.
import numpy as np, os, glob

names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
         "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b",
         "names_onehot","known_units"]

Wd = {}
# possibility 1: global W mapping
if 'W' in globals():
    try:
        for n in names:
            Wd[n] = np.asarray(W[n])
        print("access via global W")
    except Exception as e:
        print("global W failed:", e); Wd={}
if not Wd:
    # possibility 2: files
    for n in names:
        for ext in ['.npy','.npz']:
            p = f'/work/{n}{ext}'
            if os.path.exists(p):
                if ext=='.npy': Wd[n]=np.load(p)
                else: Wd[n]=np.load(p)[n]
    print("found files:", sorted(Wd.keys()))
    # any npz with everything?
    for p in glob.glob('/work/*'):
        print("file:", p)
if not Wd:
    # try common containers
    for p in glob.glob('/work/*.npz'):
        z = np.load(p)
        print("npz:", p, list(z.keys()))
        for n in names:
            if n in z: Wd[n]=z[n]
print("n arrays:", len(Wd))
for n in names:
    if n in Wd:
        print(n, Wd[n].shape, Wd[n].dtype)
