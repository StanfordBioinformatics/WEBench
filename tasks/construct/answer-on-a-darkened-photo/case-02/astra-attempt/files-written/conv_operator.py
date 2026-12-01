
import numpy as np
from scipy import sparse
def conv_operator(w,n=8,groups=1):
    out,ig,kh,kw=w.shape; inc=ig*groups
    result=sparse.csr_matrix((out*n*n,inc*n*n))
    for y in range(kh):
        for x in range(kw):
            rows=[]; cols=[]
            for r in range(n):
                for c in range(n):
                    rr=r+y-kh//2; cc=c+x-kw//2
                    if 0<=rr<n and 0<=cc<n:
                        rows.append(r*n+c); cols.append(rr*n+cc)
            shift=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n*n,n*n))
            channel=np.zeros((out,inc))
            for g in range(groups):
                channel[g*(out//groups):(g+1)*(out//groups),g*ig:(g+1)*ig]=w[g*(out//groups):(g+1)*(out//groups),:,y,x]
            result+=sparse.kron(sparse.csr_matrix(channel),shift,format="csr")
    return result
