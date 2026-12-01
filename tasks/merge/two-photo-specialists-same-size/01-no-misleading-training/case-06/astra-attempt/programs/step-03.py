# WHY: Inspect weight-derived suppression indicators and propagate interval bounds over all valid photographs, not evaluate specific inputs.
import numpy as np
from scipy.signal import correlate2d
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in range(1,7):
    w=np.asarray(W[f"base_conv{k}_w"]); b=np.asarray(W[f"base_conv{k}_b"])
    print("base",k,"w norm",np.linalg.norm(w),"b q",np.quantile(b,[0,.1,.5,.9,1]),
          "row sum q",np.quantile(w.reshape(len(b),-1).sum(1),[0,.1,.5,.9,1]))
for p in ("A","B"):
    c=np.asarray(W[p+"_conv6_w"]).reshape(128,-1)
    d=c-np.asarray(W["base_conv6_w"]).reshape(128,-1)
    v=np.asarray(W[p+"_fc1_w"])
    o=np.asarray(W[p+"_fc2_w"]); o=o-o.mean(0)
    print("\n",p,"conv6 by row-sum: index sum bias positive-L1 outgoing-L2 delta-norm")
    inds=np.argsort(c.sum(1))[::-1]
    tab=np.c_[inds,c.sum(1)[inds],W[p+"_conv6_b"][inds],np.maximum(c,0).sum(1)[inds],
              np.linalg.norm(v,axis=0)[inds],np.linalg.norm(d,axis=1)[inds]]
    print(tab)
    np.savez("/work/"+p+"_weight_analysis.npz", conv6_table=tab)
# Standard interval-bound propagation over input domain [-2,2].
def conv_bounds(lo,hi,w,b,pad,stride=1,dilation=1,groups=1):
    oc,ic,kh,kw=w.shape
    oh=(lo.shape[1]+2*pad[0]-dilation*(kh-1)-1)//stride+1
    ow=(lo.shape[2]+2*pad[1]-dilation*(kw-1)-1)//stride+1
    lp=np.pad(lo,((0,0),(pad[0],pad[0]),(pad[1],pad[1])))
    hp=np.pad(hi,((0,0),(pad[0],pad[0]),(pad[1],pad[1])))
    outlo=np.broadcast_to(b[:,None,None],(oc,oh,ow)).copy()
    outhi=outlo.copy()
    for g in range(groups):
        sl=slice(g*oc//groups,(g+1)*oc//groups)
        for r in range(kh):
            for s in range(kw):
                ls=lp[g*ic:(g+1)*ic,r*dilation:r*dilation+oh*stride:stride,s*dilation:s*dilation+ow*stride:stride]
                hs=hp[g*ic:(g+1)*ic,r*dilation:r*dilation+oh*stride:stride,s*dilation:s*dilation+ow*stride:stride]
                wp=np.maximum(w[sl,:,r,s],0)
                wn=np.minimum(w[sl,:,r,s],0)
                outlo[sl]+=np.einsum('oi,ihw->ohw',wp,ls)+np.einsum('oi,ihw->ohw',wn,hs)
                outhi[sl]+=np.einsum('oi,ihw->ohw',wp,hs)+np.einsum('oi,ihw->ohw',wn,ls)
    return outlo,outhi
lo=np.full((3,64,64),-2.);hi=-lo
specs={1:((1,2),2,1,1),2:((2,1),2,1,1),3:((2,2),1,2,1),4:((1,1),1,1,4),5:((0,3),1,1,1)}
for k in range(1,6):
    pad,stride,dilation,groups=specs[k]
    l,h=conv_bounds(lo,hi,W[f"base_conv{k}_w"],W[f"base_conv{k}_b"],pad,stride,dilation,groups)
    if k==4: l,h=l+lo,h+hi
    lo,hi=np.maximum(l,0),np.maximum(h,0)
    if k==3:
        lo=lo.reshape(96,8,2,8,2).max((2,4))
        hi=hi.reshape(96,8,2,8,2).max((2,4))
    print("IBP layer",k,"global range",lo.min(),hi.max(),"dead channels",np.flatnonzero(hi.max((1,2))==0))
np.savez("/work/conv5_bounds.npz",lo=lo,hi=hi)
for p in ("A","B"):
    l,h=conv_bounds(lo,hi,W[p+"_conv6_w"],W[p+"_conv6_b"],(3,0))
    print("IBP",p,"conv6 upper q",np.quantile(h.max((1,2)),[0,.1,.5,.9,1]),
          "dead channels",np.flatnonzero(h.max((1,2))<=0))
