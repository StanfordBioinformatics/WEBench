# WHY: Compare output-unit directions through head and convolution weight products.
# These are parameter-space signatures, not activations for any input.
import numpy as np
D=np.load("/work/weights.npz")
F=D["fc2_w"]; H=D["fc1_w"]
labels=["?0","Shiba","?2","?3","?4","Pug","Abyss","Pom","Wheaten","?9","Pinscher","Scottie"]
def show(name,A):
    Ac=A-A.mean(axis=0,keepdims=True)
    for desc,B in [("raw",A),("centered",Ac)]:
        n=np.linalg.norm(B,axis=1)
        C=B@B.T/np.outer(n,n)
        print("\n",name,desc,"cosines")
        print("        "+" ".join(f"{s:>7s}" for s in labels))
        for u in [0,2,3,4,9]:
            print(f"{u:2d}      "+" ".join(f"{x:7.3f}" for x in C[u]))
        print("cat contrast (0-9) toward Abyss:",C[0,6]-C[9,6])
        print("white contrast (3-2) toward Shiba/Pom/Wheaten:",
              np.round(C[3,[1,7,8]]-C[2,[1,7,8]],3))
    return Ac
signatures={"fc2":F,"head_product":F@H}
signatures["head_positive_paths"]=np.maximum(F,0)@np.maximum(H,0)
A=F@H
for layer in [6,5,4,3,2,1]:
    K=D[f"conv{layer}_w"].sum(axis=(2,3))
    if layer==4:
        T=np.eye(96)
        for g in range(4):
            T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
        K=T
    A=A@K
    signatures[f"through_conv{layer}"]=A
for name in ["fc2","head_product","head_positive_paths","through_conv6","through_conv5","through_conv4","through_conv3","through_conv2"]:
    show(name,signatures[name])
print("\nRGB weight-product signatures (not pixel responses):")
print(np.round(signatures["through_conv1"],3))
np.savez("/work/signatures.npz",**signatures)
