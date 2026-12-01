# WHY: Improve reconstruction of source weight tensors, not network behavior,
# using at most three positively aligned prototype filters per source filter.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
from pathlib import Path
import shutil, subprocess, sys
shutil.copyfile("/work/answer.npz","/work/hard_merge.npz")
text=Path("/work/build_head_preserving.py").read_text()
text=text.replace("import numpy as np\n","import numpy as np\nfrom scipy.optimize import nnls\n",1)
text=text.replace(
    "P=np.zeros((k,X.shape[1]))\n    D=np.zeros((n,k))",
    "P=np.zeros((k,X.shape[1]))\n    Q=np.zeros((k,F.shape[1]))\n    D=np.zeros((n,k))")
text=text.replace(
    "P[t]=((imp*a)@X[ids])/max(den,1e-20)*target_norm",
    "P[t]=((imp*a)@X[ids])/max(den,1e-20)*target_norm\n"
    "        Q[t]=((imp*a)@F[ids])/max(den,1e-20)*target_norm")
text=text.replace(
    "rel=loss/max(float(np.sum(importance*norms2)),1e-20)",
r'''if k<64:
        qnorm=np.maximum(np.linalg.norm(Q,axis=1),1e-12)
        fnorm=np.maximum(np.linalg.norm(F,axis=1),1e-12)
        cosine=(F@Q.T)/(fnorm[:,None]*qnorm[None,:])
        for i in range(n):
            old=D[i].copy()
            ids=np.argsort(-cosine[i])[:3]
            ids=ids[cosine[i,ids]>=.5]
            ids=np.unique(np.r_[ids,np.flatnonzero(old)])
            if len(ids)<2:
                continue
            coef,_=nnls(Q[ids].T,F[i])
            cap=max(1.,old.sum())
            if coef.sum()>cap:
                coef*=cap/coef.sum()
            new=np.zeros(k); new[ids]=coef
            if np.linalg.norm(F[i]-new@Q)<np.linalg.norm(F[i]-old@Q):
                D[i]=new
        loss=float(np.sum(importance*np.sum((F-D@Q)**2,axis=1)))
    rel=loss/max(float(np.sum(importance*norms2)),1e-20)''')
Path("/work/build_sparse_merge.py").write_text(text)
p=subprocess.run([sys.executable,"/work/build_sparse_merge.py"],
                 capture_output=True,text=True,timeout=1000)
print(p.stdout)
print(p.stderr)
print("exit",p.returncode)
