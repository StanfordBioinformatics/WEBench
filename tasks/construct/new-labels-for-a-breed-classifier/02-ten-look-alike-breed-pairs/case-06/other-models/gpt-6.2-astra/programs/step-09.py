# WHY: Measure alignment of the attention query with the filter metric and fc1 row-sum direction.
exec(open('/work/geom.py').read())
np.set_printoptions(precision=2,suppress=True)
q=W['attn_q']; rq=R@q
for name,z in [('R q',rq),('M R q',M@rq),('M row sums',M.sum(1)),('R row sums',R.sum(1))]:
    print(name,'rms',np.sqrt(np.mean(z*z)),'quantiles',np.percentile(z,[0,10,50,90,100]))
print('corr(row sum, query coupling)',np.corrcoef(M.sum(1),M@rq)[0,1])
