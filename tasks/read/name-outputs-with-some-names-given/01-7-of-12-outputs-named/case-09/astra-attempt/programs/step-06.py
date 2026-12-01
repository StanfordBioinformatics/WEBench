# WHY: Form spatial class templates using transpose-weight products only.
# Clipping is applied to weight-derived directions; no image is supplied or evaluated.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def trans(V,K,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    N,O,OH,OW=V.shape
    _,Cg,KH,KW=K.shape
    C=groups*Cg
    H,WW=shape
    R=np.zeros((N,C,H,WW))
    Og=O//groups
    for ky in range(KH):
        yi=np.arange(OH)*stride-pad[0]+ky*dilation
        sy=np.where((yi>=0)&(yi<H))[0]
        yy=yi[sy]
        for kx in range(KW):
            xi=np.arange(OW)*stride-pad[1]+kx*dilation
            sx=np.where((xi>=0)&(xi<WW))[0]
            xx=xi[sx]
            for gr in range(groups):
                v=V[:,gr*Og:(gr+1)*Og][:,:,sy[:,None],sx]
                z=np.einsum("nohw,oc->nchw",v,K[gr*Og:(gr+1)*Og,:,ky,kx],optimize=True)
                R[:,gr*Cg:(gr+1)*Cg,yy[:,None],xx]+=z
    return R
def cos(D):
    X=D.reshape(12,-1)
    X=X-X.mean(0)
    return X@X.T/np.maximum(np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),1e-20)
F=np.asarray(W["fc2_w"])
F=F-F.mean(0)
D=F@np.asarray(W["fc1_w"])
store={}
for mode in ["uniform","center"]:
    V=np.zeros((12,128,8,8))
    if mode=="uniform": V[:]=D[:,:,None,None]/64
    else: V[:,:,3:5,3:5]=D[:,:,None,None]/4
    for l,shape,pad,stride,dil,groups in [
        (6,(8,8),(3,0),1,1,1),
        (5,(8,8),(0,3),1,1,1),
        (4,(8,8),(1,1),1,1,4),
        (3,(16,16),(2,2),1,2,1),
        (2,(32,32),(2,1),2,1,1),
        (1,(64,64),(1,2),2,1,1)]:
        V=np.maximum(V,0)
        if l==3: V=V.repeat(2,axis=2).repeat(2,axis=3)/4
        old=V
        V=trans(V,np.asarray(W[f"conv{l}_w"]),shape,stride,pad,dil,groups)
        if l==4: V+=old
        if l in [5,3,1]:
            print(mode,"through",l,"unknown template cosines")
            print(cos(V)[[5,6,7,8,11]])
        store[f"{mode}_l{l}"]=V
    # Regional summaries, not network responses.
    print(mode,"RGB average relative directions, global and central")
    for sl in [(slice(None),slice(None)),(slice(16,48),slice(16,48))]:
        M=V[:,:,sl[0],sl[1]].mean((2,3))
        M-=M.mean(0)
        M/=np.sqrt(np.mean(M*M))
        print(M)
    T=V-V.mean(0,keepdims=True)
    for u in range(12):
        # 8x8 coarse luminance and warm-channel patterns.
        v=T[u].reshape(3,8,8,8,8).mean((2,4))
        v=v/max(np.std(v),1e-20)
        print(mode,"unit",u,"coarse luminance:")
        print(v.mean(0).round(1))
        print("warm map row/col profiles",(v[0]-v[2]).mean(1).round(1),(v[0]-v[2]).mean(0).round(1))
np.savez("/work/spatial_weight_templates.npz",**store)
