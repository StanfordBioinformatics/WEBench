# WHY: Refine coefficient-space factorization using algebraic affine recentering.
# This changes the weight metric, not an objective involving network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
s=open("/work/weight_compress.py").read()
s=s.replace(
"def factor_rows(w,b,t,k,cin,length,importance=None,seed=0,restarts=12,terms=2):",
"def factor_rows(w,b,t,k,cin,length,importance=None,seed=0,restarts=12,terms=2,input_center=None):")
s=s.replace(
'''    raw=np.c_[w.reshape(n,-1),b]
    C=coefficient_metric(w,cin,length)''',
'''    centered_b=b.copy()
    if input_center is not None:
        centered_b+=boundary_sum(w,32 if h==3 and ic==16 else 16)@input_center
    raw=np.c_[w.reshape(n,-1),centered_b]
    C=coefficient_metric(w,cin,length)''')
s=s.replace("tp[c]=np.average(t[mask]/norm[mask],weights=weights[mask])/scale",
            "tp[c]=np.average(t[mask]/norm[mask],weights=weights[mask])")
s=s.replace("cout=gram*tp[:,None]*tp[None,:]","cout=2.*gram*tp[:,None]*tp[None,:]")
s=s.replace(
'''    return prot[:,:-1].reshape(k,ic,h,v),prot[:,-1],tp,M,cout,diag''',
'''    pw=prot[:,:-1].reshape(k,ic,h,v)
    pb=prot[:,-1].copy()
    if input_center is not None:
        pb-=boundary_sum(pw,32 if h==3 and ic==16 else 16)@input_center
    return pw,pb,tp,M,cout,diag''')
s=s.replace(
'''nout,cin,lengths[k],np.concatenate(Is),seed+k,terms=terms)''',
'''nout,cin,lengths[k],np.concatenate(Is),seed+k,terms=terms,input_center=prev_t)''')
s=s.replace(
"def projective_factor(w,b,k,cin,importance,seed=53,terms=1,restarts=20):",
"def projective_factor(w,b,k,cin,importance,seed=53,terms=1,restarts=20,input_center=None):")
s=s.replace(
'''    raw=np.c_[w.reshape(n,-1),b]
    C=block_diag(coefficient_metric(w,cin,1.),[[.25]])''',
'''    centered_b=b.copy()
    if input_center is not None:
        centered_b+=boundary_sum(w,8)@input_center
    raw=np.c_[w.reshape(n,-1),centered_b]
    C=block_diag(coefficient_metric(w,cin,1.),[[.25]])''')
s=s.replace(
'''    return prot[:,:-1].reshape(k,ic,h,v),prot[:,-1],M''',
'''    pw=prot[:,:-1].reshape(k,ic,h,v)
    pb=prot[:,-1].copy()
    if input_center is not None:
        pb-=boundary_sum(pw,8)@input_center
    return pw,pb,M''')
s=s.replace(
'''pw,pb,M=projective_factor(w,b,46,E["cin"],importance,seed=seed,terms=1)''',
'''pw,pb,M=projective_factor(w,b,46,E["cin"],importance,seed=seed,terms=1,input_center=E["shared_3"])''')
open("/work/weight_compress_v2.py","w").write(s)
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compress_v2 import early_layers,finish_candidate
A=np.load("/work/source_weights.npz")
for tag,members in [("v2_ens",[0,1,2]),("v2_single2",[2])]:
    print("\nBUILD",tag,flush=True)
    out,maps,shared,cen,cin=early_layers(A,members,terms=2,seed=21)
    save=dict(out)
    save["cin"]=cin
    save["members"]=np.array(members)
    for (j,k),v in maps.items():save[f"map_{j}_{k}"]=v
    for k,v in shared.items():save[f"shared_{k}"]=v
    for j,C in cen.items():
        for k,v in C.items():save[f"center_{j}_{k}"]=v
    np.savez(f"/work/early_{tag}.npz",**save)
    finish_candidate(A,save,tag)
