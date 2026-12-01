# WHY: Measure weight alignment and path norms for each class, without computing any network activations.
import numpy as np
w=np.load("/work/weights.npz")
F=w["fc2_w"]; A=w["fc1_w"]; C=w["conv6_w"][:,:,:,0]; B=w["conv5_w"][:,:,0,:]
F=F-F.mean(0,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def norms(x): return np.linalg.norm(x.reshape(len(x),-1),axis=1)
names=["".join(chr(int(v)) for v in r if v) for r in w["names_ascii"]]
print("fc2 centered norms", norms(F))
print("fc2 bias", w["fc2_b"])
print("fc2 Gram cosine:\n",F@F.T/norms(F)[:,None]/norms(F)[None,:])
for tag,D in [("linear",F@A),("positive fc2",np.maximum(F,0)@A),
              ("positive fc1",F@np.maximum(A,0))]:
    U=D@C.sum(2)
    V=np.einsum("jo,oik->jik",D,C)
    P=np.einsum("ji,ick->jck",U,B)
    E=np.einsum("jik,icr->jkcr",V,B)
    print("\n",tag)
    print("columns: class, fc1 direction norm, conv6 sum ratio, conv6 full ratio, conv5 sum ratio, conv5 full ratio, bias alignment")
    for j in range(12):
        print(j,names[j], *np.round([norms(D)[j],norms(U)[j]/norms(D)[j],
              norms(V)[j]/norms(D)[j],norms(P)[j]/norms(U)[j],
              norms(E)[j]/norms(V)[j], U[j]@w["conv5_b"]/norms(U)[j]],4))
for k in ("conv5_w","conv6_w","fc1_w","fc2_w"):
    M=w[k].reshape(w[k].shape[0],-1)
    s=np.linalg.svd(M,compute_uv=False)
    print(k,"singular values",s[:20])
