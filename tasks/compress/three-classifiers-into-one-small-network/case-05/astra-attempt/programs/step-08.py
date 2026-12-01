# WHY: Revise the fixed contraction to retain the class-selective head rectifier,
# and replace the arbitrary lower norm-scale clamp with a wider coefficient-only range.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
from pathlib import Path
import shutil, subprocess, sys
shutil.copyfile("/work/answer.npz","/work/conv6_preserving.npz")
text=Path("/work/build_compression.py").read_text()
insertion=r'''
def head_tail(j):
    K,b,mu6,_,_,_,R=tail(j)
    f1=get(j,"fc1_w")
    f2=get(j,"fc2_w")
    mu5=G[f"m{j}_before6"]
    # Keep the final head rectifier; replace the intervening conv6 rectifier
    # by the fixed affine rule z -> 0.5*z + mu6.
    Khead=.5*np.einsum("ho,oiyx->hiyx",f1,K,optimize=True)
    bhead=f1@(.5*b+mu6)+get(j,"fc1_b")
    direct=.5*np.einsum("ho,oiyx->hiyx",f1,get(j,"conv6_w"),optimize=True)
    terminal_norm=np.linalg.norm(
        (direct*mu5[None,:,None,None]).reshape(128,-1),axis=1)
    gauge=np.maximum(.3*np.linalg.norm(f1,axis=1),.05)
    return Khead,bhead,gauge,f2,get(j,"fc2_b"),terminal_norm,R

'''
text=text.replace("def build(members,output,starts=18):",insertion+"def build(members,output,starts=18):")
text=text.replace("tails={j:tail(j) for j in members}","tails={j:head_tail(j) for j in members}")
text=text.replace(
    'p6=np.sum((H-H.mean(0))**2,axis=0)+1e-8',
    'phead=np.sum((H-H.mean(0))**2,axis=0)+1e-8\n'
    '        p6=.25*np.sum(phead[:,None]*get(j,"fc1_w")**2,axis=0)')
text=text.replace(
    'importance[j]=[p1,p2,p3,p6]',
    'importance[j]=[p1,p2,p3,phead]')
text=text.replace('norm_goal/np.maximum(norm_now,1e-12),.5,2.',
                  'norm_goal/np.maximum(norm_now,1e-12),.1,3.')
text=text.replace(
    'fb+=(hb+Hn@(np.ones(128)-Ds[j].sum(1)))/len(members)',
    'fb+=hb/len(members)')
Path("/work/build_head_preserving.py").write_text(text)
p=subprocess.run([sys.executable,"/work/build_head_preserving.py"],
                 capture_output=True,text=True,timeout=1000)
print(p.stdout)
print(p.stderr)
print("exit",p.returncode)
