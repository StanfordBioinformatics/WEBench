# WHY: Transfer and compress the next two convolutional stages using weight-tensor metrics.
from pathlib import Path
Path("/work/build_middle.py").write_text(r'''
import sys
sys.path.insert(0,"/work")
from transfer_lib import *
S=np.load("/work/source_weights.npz"); O=np.load("/work/weight_offsets.npz")
F=np.load("/work/first_transfer.npz")
out={}
Tprev=F["map"]; offprev=F["offset"]; Cprev=F["Cnew"]; Csrcprev=F["Csrc"]
for i,k,ell,long,size in [(2,32,1.15,5.,32),(3,64,1.05,3.5,16)]:
    wsrc=S[f"conv{i}_w"]; bsrc=S[f"conv{i}_b"]
    srcin=O[f"offset{i-1}"]; srcoff=O[f"offset{i}"]
    dil=2 if i==3 else 1
    srcpool=i==3
    Gsrc=gram(wsrc,Csrcprev,ell,long,dilation=dil,pool=srcpool)
    source_shift=pool_shift(wsrc,Csrcprev,ell,long,dilation=dil) if srcpool else np.zeros(len(wsrc))
    beta=bsrc+dc(wsrc,size,dil)@srcin+source_shift
    # Contract only the channel index of the teacher weight tensor.
    wc=np.einsum("oihw,ij->ojhw",wsrc,Tprev,optimize=True)
    wp,_=project_spatial(wc,dilation=dil,ell=ell,long=long,
                         source_pool=srcpool,target_pool=True,ridge=.045)
    Gp=gram(wp,Cprev,ell,long,pool=True)
    scale=np.sqrt(np.diag(Gsrc)/np.maximum(np.diag(Gp),1e-12))
    scale=np.clip(scale,.60,1.8)
    wp*=scale[:,None,None,None]
    M=metric(Cprev,ell=ell,long=long,pool=True)
    if i==2:
        importance=np.sqrt((S["conv3_w"]**2).sum(axis=(0,2,3)))
    else:
        a=full4(S); a[:,:,1,1]+=np.eye(96)
        importance=np.sqrt((a*a).sum(axis=(0,2,3))+(S["conv5_w"]**2).sum(axis=(0,2,3)))
    w,betan,off,T=conic_compress(wp,beta,srcoff,k,M,importance)
    sh=pool_shift(w,Cprev,ell,long)
    b=betan-dc(w,size)@offprev-sh
    Gnew=gram(w,Cprev,ell,long,pool=True)
    fac=1/1.8 if i==3 else 1.
    Csrc=angular_metric(Gsrc,srcoff,factor=fac)
    Cnew=angular_metric(Gnew,off,factor=fac)
    print("stage",i,"norm equalization",np.quantile(scale,[0,.25,.5,.75,1]),
          "pool correction",np.quantile(sh,[0,.5,1]))
    out.update({f"w{i}":w,f"b{i}":b,f"beta{i}":betan,
                f"offset{i}":off,f"map{i}":T,f"Csrc{i}":Csrc,f"Cnew{i}":Cnew})
    Tprev,offprev,Cprev,Csrcprev=T,off,Cnew,Csrc
np.savez("/work/middle_transfer.npz",**out)
''')
exec(compile(Path("/work/build_middle.py").read_text(),"/work/build_middle.py","exec"))
