# WHY: Summarize anchor-based and colour/texture contrasts for the proposed assignment, using only saved weight statistics.
import numpy as np
W=np.load("/work/weights_copy.npz")
P=np.load("/work/kernel_algebra.npz")
Q=np.load("/work/path_statistics.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(x):
    x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-30)
    return x@x.T
for name,x in [
    ("head",W["fc2_w"]-W["fc2_w"].mean(0)),
    ("head-fc1",(W["fc2_w"]-W["fc2_w"].mean(0))@W["fc1_w"]),
    ("path-conv4",P["P4"]),
    ("path-conv3",P["P3"])
]:
    C=cos(x)
    print(name)
    print("units [3,9]: Shiba minus Staffordshire similarity",C[[3,9],11]-C[[3,9],4])
    print("units [0,1,8]: Maine Coon, Wheaten, Leonberger similarities")
    print(C[np.ix_([0,1,8],[6,5,2])])
    print("unit 7 similarities to Leonberger and Staffordshire",C[7,[2,4]])
    print("unit 10 similarities to Shiba and Wheaten",C[10,[11,5]])
print("Colour-point weight statistics [red-blue,luminance,spectral centroid,kernel norm]")
for name in ["signed/none/signed","signed/l1/signed","signed/l2/signed",
             "signed/l1/positive","energy/l1/positive","positive/l1/positive"]:
    print(name,"\n",Q[name][[0,1,8]])
