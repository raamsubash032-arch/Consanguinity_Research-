import numpy as np, pandas as pd, math, statsmodels.api as sm
from scipy import stats
def design_matrix(s, cols):
    X = pd.get_dummies(s[cols], drop_first=True, dtype=float)
    return sm.add_constant(X, has_constant="add")
def svy_poisson(s, y, cols):
    """Weighted modified-Poisson; Taylor-linearised variance with strata + PSU (with-replacement PSU approx; singleton strata centred on grand mean)."""
    X = design_matrix(s, cols); X = X.loc[:, X.std() > 0].copy(); X["const"]=1.0
    cols_order = ["const"]+[c for c in X.columns if c!="const"]; X=X[cols_order]
    w = s["w"].values/ s["w"].mean(); Y = s[y].values.astype(float); Xv = X.values
    fit = sm.GLM(Y, Xv, family=sm.families.Poisson(), var_weights=w).fit()
    b = fit.params; mu = np.exp(Xv@b)
    A = (Xv*(w*mu)[:,None]).T @ Xv
    U = Xv*(w*(Y-mu))[:,None]
    Ud = pd.DataFrame(U); Ud["psu"]=s["psu"].values; Ud["strata"]=s["strata"].values
    tot = Ud.groupby(["strata","psu"]).sum()
    M = np.zeros((Xv.shape[1],)*2); grand = tot.mean().values
    for h, g in tot.groupby(level=0):
        n=len(g); G=g.values
        if n>1:
            D=G-G.mean(0); M += n/(n-1)*D.T@D
        else:
            D=G-grand; M += D.T@D
    Ai=np.linalg.inv(A); V=Ai@M@Ai
    se=np.sqrt(np.diag(V)); names=list(X.columns)
    return {n:(b[i],se[i]) for i,n in enumerate(names)}
def rr(est, name):
    b,se=est[name]; z=b/se; p=2*(1-stats.norm.cdf(abs(z)))
    return dict(RR=math.exp(b), lo=math.exp(b-1.96*se), hi=math.exp(b+1.96*se), p=float(p))
def e_value(r):
    r = r if r>=1 else 1/r
    return r+math.sqrt(r*(r-1))
def bh(pvals):
    p=np.array(pvals,float); n=len(p); o=np.argsort(p); q=np.empty(n)
    q[o]=np.minimum.accumulate((p[o]*n/np.arange(1,n+1))[::-1])[::-1]
    return np.minimum(q,1)
