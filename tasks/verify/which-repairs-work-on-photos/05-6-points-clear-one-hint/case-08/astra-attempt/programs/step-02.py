# WHY: Compare affine head weights, row-mean removal, update ranks, and shared update directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=[np.c_[W[f"fc{l}_w"],W[f"fc{l}_b"]] for l in (1,2)]
D=[[W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
def cs(a,b):
    return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
for l in range(2):
    a=A[l]; m=a[:,:128].mean(1); centered=a[:,:128]-m[:,None]
    print("\nLAYER",l+1,"source mean-component norm",np.linalg.norm(m)*np.sqrt(128),
          "centered norm",np.linalg.norm(centered))
    if l==1: print("source row means",m,"\nsource bias",a[:,-1])
    for j in range(10):
        d=D[j][l]; r=a+d; dm=d[:,:128].mean(1); rm=r[:,:128].mean(1)
        scale=-np.dot(dm,m)/np.dot(m,m)
        rem=np.linalg.norm(dm+scale*m)*np.sqrt(128)
        print(j,"repair scale vs source means",round(scale,4),"resid",round(rem,4),
              "repaired norms: rowmean, centered, bias",
              np.round([np.linalg.norm(rm)*np.sqrt(128),
                        np.linalg.norm(r[:,:128]-rm[:,None]),np.linalg.norm(r[:,-1])],4),
              "update singular values",np.linalg.svd(d,compute_uv=False)[:12].round(4))
        if l==1: print(" row means",rm,"\n bias",r[:,-1])
    v=np.array([d[l].ravel() for d in D])
    print("update cosine matrix")
    print((v@v.T)/(np.linalg.norm(v,axis=1)[:,None]*np.linalg.norm(v,axis=1)[None,:]))
for j,k in [(0,8),(3,5),(1,6),(2,9),(4,7)]:
    print("\nPAIR",j,k)
    for l in range(2):
        d,e=D[j][l],D[k][l]
        s=np.vdot(d,e)/np.vdot(d,d)
        print(l+1,"scale",s,"residual",np.linalg.norm(e-s*d),
              "difference weights,bias",np.linalg.norm((e-d)[:,:128]),np.linalg.norm((e-d)[:,-1]))
