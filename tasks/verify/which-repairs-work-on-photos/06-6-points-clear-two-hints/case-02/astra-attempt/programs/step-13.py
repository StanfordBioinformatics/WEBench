# WHY: Decompose differences between weight-matrix products into fc1, fc2, and cross terms; no network evaluations.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz");Q=np.load("/work/reference.npz")
A,B=Z["A"],Z["B"]; H1,H2=Q["H1"],Q["H2"]
aw,bw=A[:,:-1],B[:,:-1]; hw,ow=H1[:,:-1],H2[:,:-1]
d1=aw-hw;d2=bw-ow
c=np.full(12,-1/9);c[[4,6,10]]=1/3
def ctr(v): return v-v.mean()
partitions={"all":np.ones(128,bool),"positive reference row means":hw.mean(1)>0}
for name,mask in partitions.items():
    print("\nPartition",name)
    M1=hw[mask];M2=ow[:,mask];F1=d1[mask];F2=d2[:,mask]
    pieces={"fc1":M2@F1,"fc2":F2@M1,"cross":F2@F1}
    fm=ctr(sum(pieces.values()).mean(1))
    for typ,E in pieces.items():
        em=ctr(E.mean(1))
        print(typ,"matrix norm",np.linalg.norm(E),"DC norm",np.linalg.norm(em),
              "fault coefficient",em@fm/(fm@fm),"merged contrast",c@em)
    print("Total DC",fm,"merged contrast",c@fm)
    print("fc1 step cancellation of its direct DC fault term")
    f1=ctr((M2@F1).mean(1))
    for j in range(10):
        dm=Z[f"D1_{j}"][:,:-1].mean(1)[mask]
        correction=ctr(M2@dm)
        print(j,"coefficient",-(correction@f1)/(f1@f1),
              "relative remaining",np.linalg.norm(f1+correction)/np.linalg.norm(f1),
              "merged contrast after correction",c@(f1+correction))
print("\nSource vs reference individual row-mean totals and ranges")
for tag,M in [("source1",aw),("ref1",hw),("source2",bw),("ref2",ow)]:
    v=M.mean(1)
    print(tag,"sum",v.sum(),"norm",np.linalg.norm(v),"range",v.min(),v.max())
