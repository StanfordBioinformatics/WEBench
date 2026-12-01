# WHY: Analyze weight-space directions and shared feature preferences, without evaluating inputs.
import numpy as np
F=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
C=F-F.mean(0)
names=["Aby","Ben","Bir","Bom","Mau","MCo","Per","Rag","RBl","Sia",
       "Bea","Coc","Set","GSP","Pyr","Hav","MPi","Pug","Sam","Yor"]
print("Head singular values:",np.round(np.linalg.svd(C,compute_uv=False),4))
print("row sums, positive norms, negative norms")
for i,n in enumerate(names):
    print(i,n,round(C[i].sum(),3),round(np.linalg.norm(np.maximum(C[i],0)),3),
          round(np.linalg.norm(np.minimum(C[i],0)),3))
print("Features with greatest combined MPi/Pug preferences:")
for j in np.argsort(-(0.6*C[16]+0.4*C[17]))[:30]:
    top=np.argsort(-C[:,j])[:5]
    low=np.argsort(C[:,j])[:3]
    print(int(j),"MPi/Pug",np.round(C[[16,17],j],3),
          "top",[(names[k],round(C[k,j],3)) for k in top],
          "low",[(names[k],round(C[k,j],3)) for k in low],
          "fc1norm",round(np.linalg.norm(W["fc1_w"][j]),3))
for p in [0.5,0.6,0.7,0.8]:
    v=p*C[16]+(1-p)*C[17]
    v=v*np.median(np.linalg.norm(C[10:],axis=1))/np.linalg.norm(v)
    cos=C@v/(np.linalg.norm(C,axis=1)*np.linalg.norm(v))
    print("blend",p,"coeff scale",np.linalg.norm(v)/np.linalg.norm(p*C[16]+(1-p)*C[17]),
          "cosines",[(names[i],round(cos[i],3)) for i in np.argsort(-cos)])
print("fc1 norm range",np.quantile(np.linalg.norm(W["fc1_w"],axis=1),[0,.25,.5,.75,1]))
