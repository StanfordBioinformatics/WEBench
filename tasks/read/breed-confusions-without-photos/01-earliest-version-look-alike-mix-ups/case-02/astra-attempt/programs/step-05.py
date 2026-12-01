# WHY: Check the remaining white-coat versus tan-coat relationship using weight
# similarities, and quantify whether each quad has the two-pair geometry.
import numpy as np
w=np.load("/work/weights.npz")
g=np.load("/work/weight_geometries.npz")
np.set_printoptions(precision=4,suppress=True)
H=w["fc2_w"]@w["fc1_w"]
for quad in [[0,3,5,6],[1,2,4,7]]:
    A=H[quad]; A=A-A.mean(0)
    sv=np.linalg.svd(A,compute_uv=False)
    print("quad",quad,"centered singular values",sv,
          "squared proportions",sv**2/(sv@sv))
# Under the provisional first three swaps:
# Birman=6, Ragdoll=3; Siamese=0, Chihuahua=4; Persian=5, Pomeranian=1.
# Positive margin means unit 7 has relatively more affinity to white-coated
# cats, and unit 2 to tan-faced animals.
for key in g.files:
    K=g[key]
    white_tan=(K[7,6]+K[7,3]-K[7,0]-K[7,4]
               -K[2,6]-K[2,3]+K[2,0]+K[2,4])
    flat_warm=(K[7,5]+K[2,1]-K[2,5]-K[7,1])
    print(key,"white-vs-tan margin",round(float(white_tan),4),
          "Chin/Persian & York/Pomeranian margin",round(float(flat_warm),4))
f=np.array([6,4,7,5,1,3,0,2])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Provisional row argmax:",f.tolist())
print("dtype",S.dtype,"finite",np.isfinite(S).all())
