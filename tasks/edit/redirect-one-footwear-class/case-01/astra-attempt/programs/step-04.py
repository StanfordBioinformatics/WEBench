# WHY: Compare second-layer weight motifs, without evaluating inputs or activations.
import numpy as np
d=np.load("/work/source_weights.npz")
A,B,C=d["W1"],d["W2"],d["W3"]
ids=np.where((C[5]>.04)&(C[5]>C[9]))[0]
features=[56,75,89,6,72,106,97,61,110,100,55,121,47,13,109]
print("columns:",features)
for j in ids:
    print(f"{j:3} C5 {C[5,j]: .3f} C9 {C[9,j]: .3f} :",np.round(B[j,features],2))
print("Strongest target-minus-merged output columns:")
for j in np.argsort(C[9]-C[5])[-22:][::-1]:
    print(j, np.round(C[:,j],3))
def show(x,title):
    z=x.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    z=z/(np.max(np.abs(z))+1e-12)
    print(title)
    for row in z:
        print("".join(" .:-=+*#%@"[int(np.clip((v+1)*4.5,0,9))] for v in row))
for j in ids:
    if j not in [41,13,117,10,110,17,7,76]:
        show(B[j]@A,f"h2 {j}: C5 {C[5,j]:.2f}, C9 {C[9,j]:.2f}")
