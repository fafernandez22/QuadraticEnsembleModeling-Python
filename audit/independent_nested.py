"""Independent nested grid replay with anchored-coordinate optimizer."""
from independent_audit import *
from scipy.optimize import minimize
from itertools import product

def candidates(method):
    if method=='GDEM-NC': return [(float(x),0.) for x in np.linspace(0,1,11)]
    if method=='GDEM-SPC': return [(10.**p,0.) for p in range(-3,5)]
    return list(product((10.**p for p in range(-3,4)), (10.**p for p in range(-3,4)) if method in {'EDMVNSC','EUDMV'} else (0.,)))

def solve(F,y,m,l,d):
    n,s=F.shape; k=s-1; a=F[:,-1]; D=F[:,:-1]-a[:,None]
    if m in MV:
        E=(F-y[:,None])**2; a=E[:,-1]; D=E[:,:-1]-a[:,None]
        a0=a-a.mean(); D0=D-D.mean(0)
        H=D0.T@D0/(n-1)+2*d*(np.eye(k)+np.ones((k,k)))
        g=D0.T@a0/(n-1)+l*D.mean(axis=0)-2*d
    elif m=='GDEM-NC':
        H=2*(1-l)*D.T@D; g=2*D.T@((1-l)*a+l*F.mean(1)-y)
    else:
        B=F.T@D; H=2*(D.T@D+l/s*B.T@B); g=2*(D.T@(a-y)+l/s*B.T@(F.T@a))
    sc=max(np.max(abs(H)),np.max(abs(g)),np.finfo(float).tiny); H/=sc; g/=sc
    if m in SIGNED:
        vals=np.linalg.eigvalsh(H)
        if vals.min()<=1e-12*max(1.,vals.max()):return None
        z=np.linalg.solve(H,-g)
    elif np.max(abs(H))<1e-13:
        w=np.zeros(s); w[np.argmin(np.r_[g,0.])]=1.;return w
    else:
        fun=lambda z:.5*z@H@z+g@z
        opt=minimize(fun,np.full(k,1/s),jac=lambda z:H@z+g,method='SLSQP',bounds=[(0.,1.)]*k,
          constraints=[{'type':'ineq','fun':lambda z:1-z.sum(),'jac':lambda z:-np.ones(k)}],options={'ftol':1e-13,'maxiter':1000})
        if not opt.success:return None
        z=opt.x
        # Independent polish by determining support and resolving directly.
        w=np.r_[z,1-z.sum()]; support=tuple(np.flatnonzero(w>1e-8)); ww=anchored(F,y,m,l,d,support)
        if ww is not None and min(ww)>=-1e-9 and objective(F,y,ww,m,l,d)<=objective(F,y,w,m,l,d)+1e-9:
            return ww
    return np.r_[z,1-z.sum()]

def check():
    data=np.loadtxt(ROOT/'data'/'regression.csv',delimiter=',',skiprows=1); X=data[:,:-1]; y=data[:,-1]
    R=json.loads((ROOT/'results'/'experiment.json').read_text()); got={(r['repetition'],r['fold'],r['method']):r for r in R['folds']}
    for rep in range(R['repeats']):
        for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=42+rep).split(X)):
            seed=1000+100*rep+10*fold
            losses={m:{p:[] for p in candidates(m)} for m in METHODS}
            for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=seed).split(train)):
                group=pools(X,y,train[i],train[j],seed+k+1)
                for m,dd in losses.items():
                    F,Y,P=group['MV' if m in MV else 'GDEM']
                    for p,ls in dd.items():
                        w=solve(F,Y,m,*p)
                        if w is None: ls.append(np.inf); continue
                        err=P@w-y[train[j]]; ls.append(np.sqrt(np.mean((err/y[train[j]])**2 if m in MV else err**2)))
            for m,dd in losses.items():
                ranked=sorted((np.mean(ls),p) for p,ls in dd.items() if np.isfinite(ls).all())
                observed=got[(rep,fold,m)]; chosen=(observed['lam'],observed['delta'])
                assert ranked[0][1]==chosen,(fold,m,chosen,ranked[0],observed['inner_score'])
                assert len(ranked)==observed['valid_candidates']
                assert_allclose(ranked[0][0],observed['inner_score'],rtol=1e-7,atol=1e-8)
            print(f'PASS fold {fold+1}: all six nested model selections match (all candidate losses reconstructed)',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):check()
