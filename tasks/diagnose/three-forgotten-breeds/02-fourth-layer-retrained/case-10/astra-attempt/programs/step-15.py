# WHY: Correct weight-product diagnostics for finite-map padding and attention-related directions.
import numpy as np
z=np.load("/work/weights.npz")
def spatial_sum(w,h,width,dh=1,dw=1):
    kh,kw=w.shape[2:]
    yy=np.arange(kh)-kh//2; xx=np.arange(kw)-kw//2
    fac=(1-np.abs(yy)*dh/h)[:,None]*(1-np.abs(xx)*dw/width)[None,:]
    return (w*fac).sum((2,3))
S={}
for l,h,w,d in [(1,64,64,1),(2,32,32,1),(3,16,16,2),(4,8,8,1),(5,8,8,1),(6,8,8,1)]:
    S[l]=spatial_sum(z[f"conv{l}_w"],h,w,d,d)
    rows=S[l].sum(1); b=z[f"conv{l}_b"]
    mu=-(rows@b)/(rows@rows)
    print("boundary-adjusted layer",l,"mean coefficient",round(mu,4),
          "bias correlation",round(np.corrcoef(rows,b)[0,1],4),
          "residual rms",round(np.sqrt(np.mean((b+mu*rows)**2)),4))
C=np.zeros((96,96))
for g in range(4):
    s=slice(g*24,(g+1)*24); C[s,s]=S[4][s]
pos=lambda a:np.maximum(a,0)
F=z["fc2_w"]; H=z["fc1_w"]
dirs={
"linear":F@H@S[6]@S[5],
"positive_head":pos(F)@pos(H)@S[6]@S[5],
"guided6":pos(pos(F)@H)@S[6]@S[5],
"guided5":pos(pos(pos(F)@H)@S[6])@S[5],
}
Q=z["attn_q"]@S[6]@S[5]
Q=Q/np.linalg.norm(Q)
for name,D in dirs.items():
    D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    print("C4 rayleigh",np.round(np.einsum("ij,jk,ik->i",D,C,D),3))
    for mu in [.4,.5,.6,.7]:
        r=z["conv4_b"]+mu*C.sum(1)
        cf=np.linalg.solve(D@D.T+.5*np.eye(16),D@r)
        T=np.vstack([D,Q])
        reg=np.r_[np.full(16,.5),.05]
        cq=np.linalg.solve(T@T.T+np.diag(reg),T@r)
        print("mu",mu,"coeff",np.round(cf,2),"lowest",np.argsort(cf)[:5])
        print(" attention-adjusted",np.round(cq[:16],2),"lowest",np.argsort(cq[:16])[:5],
              "q coefficient",round(cq[-1],3))
np.savez("/work/boundary_diag.npz",C=C,S5=S[5],S6=S[6],Q=Q,**dirs)
