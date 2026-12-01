# WHY: Build coefficient maps solely by transposing learned weights onto
# weight-derived class directions. No input, forward activation, or network
# output is computed. Positive projection is a fixed coefficient-analysis rule.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def transpose_coeff(D,K,shape,stride=1,pad=(0,0),dil=1,groups=1):
    B,co,ho,wo=D.shape
    ci,hi,wi=shape
    R=np.zeros((B,ci,hi,wi))
    cog=co//groups; cig=ci//groups
    for ky in range(K.shape[2]):
        ys=np.arange(ho)*stride-pad[0]+ky*dil
        vy=np.flatnonzero((ys>=0)&(ys<hi))
        if len(vy)==0: continue
        for kx in range(K.shape[3]):
            xs=np.arange(wo)*stride-pad[1]+kx*dil
            vx=np.flatnonzero((xs>=0)&(xs<wi))
            if len(vx)==0: continue
            for g in range(groups):
                ds=D[:,g*cog:(g+1)*cog,vy[0]:vy[-1]+1,vx[0]:vx[-1]+1]
                ws=K[g*cog:(g+1)*cog,:,ky,kx]
                term=np.einsum("bohw,oi->bihw",ds,ws,optimize=True)
                R[:,g*cig:(g+1)*cig,ys[vy[0]]:ys[vy[-1]]+1:stride,xs[vx[0]]:xs[vx[-1]]+1:stride]+=term
    return R
F=np.array(W["fc2_w"]); F-=F.mean(0)
T=F@np.array(W["fc1_w"])
allmaps={}
for normalized in [False,True]:
    K={i:np.array(W[f"conv{i}_w"]) for i in range(1,7)}
    if normalized:
        for i in K:
            n=np.linalg.norm(K[i].reshape(len(K[i]),-1),axis=1)
            K[i]/=n[:,None,None,None]
    D=np.broadcast_to(T[:,:,None,None],(12,128,8,8)).copy()/64
    D=transpose_coeff(np.maximum(D,0),K[6],(128,8,8),pad=(3,0))
    D=transpose_coeff(np.maximum(D,0),K[5],(96,8,8),pad=(0,3))
    D=np.maximum(D,0)
    D=D+transpose_coeff(D,K[4],(96,8,8),pad=(1,1),groups=4)
    D=np.maximum(D,0)
    D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
    D=transpose_coeff(D,K[3],(64,16,16),pad=(2,2),dil=2)
    D=transpose_coeff(np.maximum(D,0),K[2],(32,32,32),stride=2,pad=(2,1))
    # Save which first-layer weight filters receive positive coefficients.
    P=np.maximum(D,0)
    cp=P.sum((2,3)); cp/=cp.sum(1,keepdims=True)
    D=transpose_coeff(P,K[1],(3,64,64),stride=2,pad=(1,2))
    D/=np.linalg.norm(D.reshape(12,-1),axis=1)[:,None,None,None]
    label="normalized" if normalized else "raw"
    allmaps[label]=D
    print("\n",label,"RGB total coefficients, center RGB coefficients")
    for u in range(12):
        print(u,D[u].sum((1,2)),D[u,:,16:48,16:48].sum((1,2)))
    print("first-layer positive coefficient fractions, strongest 6 per unit")
    for u in range(12):
        ix=np.argsort(cp[u])[-6:][::-1]
        print(u,list(zip(ix.tolist(),np.round(cp[u,ix],4).tolist())))
np.savez("/work/transpose_weight_maps.npz",**allmaps)
