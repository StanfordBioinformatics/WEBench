
import numpy as np
def ratio_ci(num, den):
    n = len(num); R = num.sum() / den.sum()
    resid = num - R * den
    se = np.sqrt((resid**2).sum() / (n - 1) / n) / den.mean() if n > 1 else np.nan
    return R, R + 1.96 * se
def gates(yhat, y):
    out = {}
    for nm, sl in [("E", slice(0, None)), ("F", slice(192, None))]:
        yy = y[:, sl]; yh = yhat[:, sl]
        ybar = yy.reshape(-1, yy.shape[-1]).mean(0)
        num = ((yh - yy)**2).sum(axis=(1, 2)); den = ((yy - ybar)**2).sum(axis=(1, 2))
        R, U = ratio_ci(num, den)
        out[nm] = (np.sqrt(R), np.sqrt(max(U, 0)))
    return out
def report(name, yc, yA, yB):
    gA = gates(yc[:, :, :4], yA); gB = gates(yc[:, :, 4:], yB)
    print("%-22s E_A %.4f (up %.4f) F_A %.4f (up %.4f) | E_B %.4f (up %.4f) F_B %.4f (up %.4f)" % (name, *gA["E"], *gA["F"], *gB["E"], *gB["F"]))
    return gA, gB
