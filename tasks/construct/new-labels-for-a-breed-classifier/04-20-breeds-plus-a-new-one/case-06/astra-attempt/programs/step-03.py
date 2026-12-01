# WHY: Measure weight-space relationships for semantic breed contrasts; no inputs or activations are used.
import numpy as np
D = np.load("/work/supplied_head.npz")
A, b, F = D["fc2_w"], D["fc2_b"], D["fc1_w"]
C = A-A.mean(axis=0)
names = ["Aby","Beng","Birm","Bomb","BSH","Maine","Pers","Ragd",
         "Bulld","Pit","Bass","Beag","Cock","Setter","Kees","Leon","Pins","Newf","Pug","Sam"]
def cosmat(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
G=cosmat(C)
print("Centered head cosine matrix:")
print("      "+" ".join(f"{s:>6}" for s in names))
for i in range(20):
    print(f"{names[i]:>6} "+" ".join(f"{x:6.2f}" for x in G[i]))
print("Linear weight-product cosines, fc2 @ fc1:")
Gf=cosmat(C@F)
for i in [6,7,8,12,13,18]:
    ix=np.argsort(-Gf[i])
    print(names[i],[(names[j],round(float(Gf[i,j]),3)) for j in ix if j!=i][:8])
print("fc1 row norms percentiles:",np.percentile(np.linalg.norm(F,axis=1),[0,10,25,50,75,90,100]))
print("head column norms percentiles:",np.percentile(np.linalg.norm(C,axis=0),[0,10,25,50,75,90,100]))
print("Exactly inactive fc1 rows:",np.where((F<=0).all(axis=1)&(D["fc1_b"]<=0))[0])
contrasts = {
    "Persian_minus_British": C[6]-C[4],
    "Ragdoll_minus_Birman": C[7]-C[2],
    "Bulldog_minus_Pitbull": C[8]-C[9],
    "Setter_minus_Cocker": C[13]-C[12],
    "Samoyed_minus_Leonberger": C[19]-C[15],
    "Pug_minus_Leonberger": C[18]-C[15],
}
for label,v in contrasts.items():
    cs=C@v/(np.linalg.norm(C,axis=1)*np.linalg.norm(v))
    print(label,"norm",float(np.linalg.norm(v)),"cosines",
          [(names[j],round(float(cs[j]),3)) for j in np.argsort(-cs)])
