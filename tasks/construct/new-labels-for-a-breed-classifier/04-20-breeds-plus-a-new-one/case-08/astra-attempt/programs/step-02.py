# WHY: Compare explicit semantic weight combinations and inspect head structure;
# all calculations use supplied parameters, not images or network activations.
import numpy as np
z=np.load("/work/source_weights.npz")
V=z["fc2_w"]; b=z["fc2_b"]; F=z["fc1_w"]; c=z["fc1_b"]
C=V-V.mean(0)
names=["Aby","Bombay","Brit","Mau","Maine","Persian","Bulldog","Pitbull",
       "Basset","Beagle","Cocker","Setter","Havanese","Keeshond","Leonberger",
       "Minpin","Newf","Pom","Pug","Yorkie"]
norm=np.linalg.norm(C,axis=1)
cos=C@C.T/np.outer(norm,norm)
ix=[0,5,6,7,12,13,14,15,17,18,19]
print("Selected centered-row cosines; order:",[names[i] for i in ix])
print(np.round(cos[np.ix_(ix,ix)],3))
print("\nHead row summaries:")
for i in range(20):
    print(names[i], "centered norm",round(norm[i],4),
          "centered coordinate sum",round(C[i].sum(),4),
          "positive/negative entries",int((C[i]>0).sum()),int((C[i]<0).sum()))
print("\nfc1 row norms:",np.round(np.linalg.norm(F,axis=1),3))
print("fc1 row sums:",np.round(F.sum(1),3))
print("fc1 biases:",np.round(c,3))
print("fc2 centered column norms:",np.round(np.linalg.norm(C,axis=0),3))
designs={
 "toy_mix": {15:.45,17:.30,18:.25},
 "minpin_pug": {15:.65,18:.35},
 "pom_shortcat": {17:1.,0:.5,2:.5,4:-.5,5:-.5},
 "pug_pointed": {18:1.,0:.5,4:.5,2:-.5,5:-.5},
 "minpin_toy": {15:1.,17:.5,13:-.5},
 "mixed_analogy": {15:.45,17:.30,18:.25,0:.15,2:.10,4:-.10,5:-.15},
}
print("\nWeight-only geometry of explicit designs:")
for name,d in designs.items():
    a=np.zeros(20)
    for i,x in d.items(): a[i]=x
    v=a@C
    co=C@v/(norm*np.linalg.norm(v))
    print(name,"norm",round(np.linalg.norm(v),4),"sum",round(v.sum(),4),
          "cosines",[(names[i],round(co[i],3)) for i in np.argsort(-co)[:8]])
print("\nfc1-to-fc2 product singular values:",np.round(np.linalg.svd(C@F,compute_uv=False),4))
