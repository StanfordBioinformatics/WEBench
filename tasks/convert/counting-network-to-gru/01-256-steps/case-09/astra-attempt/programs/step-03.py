# WHY: Undo the power-of-two rescaling algebraically and expose canonical equations;
# this does not evaluate the network on inputs.
import numpy as np
d=np.load("/work/source_weights.npz")
s=np.array([1,16,.5,.125,.125,4,.5,.125,16,.5,.0625,.125,.125,16,8,8,
            2,.5,4,1,.5,8,4,.25,.125,16,.0625,.125,.0625,.0625,4,.125,
            2,.125,.125,.5,4,.125,.0625,.0625,16,2,.0625,4,8,.5,.125,2])
A=d["W"]*s[None,:]/s[:,None]
B=d["U"]/s[:,None]; b=d["b"]/s; V=d["V"]*s[None,:]
np.savez("/work/normalized_source.npz",W=A,U=B,b=b,V=V,c=d["c"],scales=s)
for i in range(48):
    print(i,"rec",[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "in",B[i].tolist(),"bias",b[i],"out",V[:,i].tolist())
print("Counter drift bound, 256 steps:",256*50**3*(2.0**-13)**2/3)
