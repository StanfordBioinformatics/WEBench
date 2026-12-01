# WHY: Add paired-filter compression based on ReLU's exact linear/absolute-value decomposition.
# Least squares here is solely between weight tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
s=open("/work/weight_compress_v2.py").read()
s=s.replace(
"def projective_factor(w,b,k,cin,importance,seed=53,terms=1,restarts=20,input_center=None):",
"def projective_factor(w,b,k,cin,importance,seed=53,terms=1,restarts=20,input_center=None,length=1.):")
s=s.replace("C=block_diag(coefficient_metric(w,cin,1.),[[.25]])",
            "C=block_diag(coefficient_metric(w,cin,length),[[.25]])")
s+=r'''

def paired_rows(w,b,t,nout,cin,length,importance,input_center=None,size=32,seed=73):
    n,ic,h,v=w.shape
    bc=b.copy()
    if input_center is not None:bc+=boundary_sum(w,size)@input_center
    k=nout//2
    pw,pc,Ms=projective_factor(w,bc,k,cin,importance,seed=seed,terms=1,
                             input_center=None,length=length,restarts=30)
    raw=np.c_[w.reshape(n,-1),bc]
    proto=np.c_[pw.reshape(k,-1),pc]
    C=block_diag(coefficient_metric(w,cin,length),[[.25]])
    L=metric_factor(C)
    V=raw@L
    Q=proto@L
    gram=Q@Q.T
    linear=V@Q.T@np.linalg.inv(gram+1e-5*np.eye(k))
    absolute=np.abs(Ms)
    M=np.c_[.5*(linear+absolute),.5*(absolute-linear)]
    norm=np.linalg.norm(V,axis=1)
    dot=V@Q.T/np.maximum(norm[:,None],1e-12)
    lab=np.abs(dot).argmax(1)
    weights=(importance*norm)**2
    tab=np.zeros(k)
    for c in range(k):
        mask=lab==c
        if not mask.any():mask=np.ones(n,dtype=bool)
        tab[c]=np.average((t[mask]-.5*bc[mask])/np.maximum(norm[mask],1e-12),
                          weights=weights[mask])
    tab=np.maximum(tab,.5*np.abs(pc)+.02)
    tp=np.r_[tab+.5*pc,tab-.5*pc]
    pb=pc.copy()
    if input_center is not None:pb-=boundary_sum(pw,size)@input_center
    outw=np.r_[pw,-pw]
    outb=np.r_[pb,-pb]
    fullgram=np.block([[gram,-gram],[-gram,gram]])
    fullgram/=np.sqrt(np.diag(fullgram)[:,None]*np.diag(fullgram)[None,:])
    cout=2*(.35*np.eye(nout)+.5*fullgram+.15*fullgram**2)*tp[:,None]*tp[None,:]
    resid=(raw-linear@proto)@L
    err=np.sqrt(np.sum(importance[:,None]**2*resid**2)/np.sum(importance[:,None]**2*V**2))
    print("paired linear tensor error",err,"center range",tp.min(),tp.max(),flush=True)
    return outw,outb,tp,M,cout

def early_paired(A,members,paired=(1,2),seed=73):
    cen={j:centers(A,j) for j in members}
    imp={j:linear_importance(A,j) for j in members}
    out={};maps={};shared={}
    cin=.8*np.ones((3,3))+.2*np.eye(3)
    prev_t=None
    for k,nout in [(1,16),(2,32),(3,48)]:
        Ws=[];Bs=[];Ts=[];Is=[]
        lengths={1:4.,2:1.5,3:1.}
        for j in members:
            w=A[f"m{j}_conv{k}_w"].copy()
            b=A[f"m{j}_conv{k}_b"].copy()
            if k==1:w=np.pad(w,((0,0),(0,0),(1,1),(0,0)))
            else:
                size=32 if k==2 else 16
                old_offset=boundary_sum(w,size,1 if k==2 else 2)@cen[j][k-1]
                w=np.einsum("oihw,ir->orhw",w,maps[j,k-1])
                old=coords(*w.shape[-2:],dy=1 if k==2 else 2,dx=1 if k==2 else 2)
                w=project_spatial(w,old,(3,3),length=lengths[k])
                b+=old_offset-boundary_sum(w,size)@prev_t
            Ws.append(w);Bs.append(b);Ts.append(cen[j][k]);Is.append(imp[j][k])
        args=[np.concatenate(Ws),np.concatenate(Bs),np.concatenate(Ts),nout,cin,lengths[k],np.concatenate(Is)]
        if k in paired:
            w,b,tp,M,cout=paired_rows(*args,input_center=prev_t,size=32 if k<3 else 16,seed=seed+k)
        else:
            w,b,tp,M,cout,diag=factor_rows(*args,seed=seed+k,terms=2,input_center=prev_t)
            print("unpaired layer",k,diag,flush=True)
        for pos,j in enumerate(members):
            n=Ws[pos].shape[0]
            maps[j,k]=M[pos*n:(pos+1)*n]
        out[f"c{k}_w"]=w;out[f"c{k}_b"]=b
        shared[k]=tp
        prev_t=tp;cin=cout
    return out,maps,shared,cen,cin
'''
open("/work/weight_compress_paired.py","w").write(s)
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compress_paired import early_paired,finish_candidate
A=np.load("/work/source_weights.npz")
for tag,members,paired in [("paired_ens",[0,1,2],(1,2)),("paired_single2",[2],(1,))]:
    print("\nBUILD",tag,flush=True)
    out,maps,shared,cen,cin=early_paired(A,members,paired=paired)
    save=dict(out)
    save["cin"]=cin;save["members"]=np.array(members)
    for (j,k),v in maps.items():save[f"map_{j}_{k}"]=v
    for k,v in shared.items():save[f"shared_{k}"]=v
    for j,C in cen.items():
        for k,v in C.items():save[f"center_{j}_{k}"]=v
    np.savez(f"/work/early_{tag}.npz",**save)
    finish_candidate(A,save,tag)
