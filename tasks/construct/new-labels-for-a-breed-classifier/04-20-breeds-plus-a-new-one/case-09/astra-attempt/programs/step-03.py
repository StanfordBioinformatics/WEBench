# WHY: Compare analytic semantic constructions solely through supplied weight geometry.
import numpy as np
F=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
mu=F.mean(0); D=F[10:].mean(0)
C=F-mu
names=["Aby","Ben","Bir","Bom","Mau","MCo","Per","Rag","RBl","Sia",
       "Bea","Coc","Set","GSP","Pyr","Hav","MPi","Pug","Sam","Yor"]
print("Dog mean centered norm:",np.linalg.norm(D-mu))
print("Dog-centered row norms:",np.round(np.linalg.norm(F[10:]-D,axis=1),4))
print("Dog-centered MPi/Pug cosine:",
      np.dot(F[16]-D,F[17]-D)/np.linalg.norm(F[16]-D)/np.linalg.norm(F[17]-D))
specs={
 "pair_global":(mu,{16:.6,17:.4}),
 "pair_dog":(D,{16:.6,17:.4}),
 "toy_global":(mu,{16:.55,17:.30,15:.10,19:.05}),
 "toy_dog":(D,{16:.55,17:.30,15:.10,19:.05}),
 "muzzle_analogy":(mu,{16:1.,17:.5,13:-.5}),
}
for name,(base,coef) in specs.items():
    v=sum(a*(F[i]-base) for i,a in coef.items())
    radius=np.median(np.linalg.norm(F[10:]-base,axis=1))
    s=radius/np.linalg.norm(v)
    new=base+s*v
    centered=new-mu
    cos=C@centered/(np.linalg.norm(C,axis=1)*np.linalg.norm(centered))
    print(name,"radius",round(radius,4),"scale",round(s,4),
          "global norm",round(np.linalg.norm(centered),4))
    print(" alignments:",[(names[i],round(cos[i],3)) for i in np.argsort(-cos)])
