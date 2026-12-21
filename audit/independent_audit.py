"""Independent review: reconstruct all saved fits without importing pystacking.

Search every active face of simplex QPs using paper objectives in anchored
coordinates. Signed methods solve their full affine hyperplane. This is separate
from the implementation's null-space/SLSQP optimizer.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
MV={'EMVNSC','EDMVNSC','EUMV','EUDMV'}
SIGNED={'EUMV','EUDMV'}
METHODS=['EMVNSC','EDMVNSC','EUMV','EUDMV','GDEM-NC','GDEM-SPC']


def objective(F,y,w,m,l,d):
    p=F@w
    if m in MV:
        avg_error=((F-y[:,None])**2)@w
        return .5*np.var(avg_error,ddof=1)+l*np.mean(avg_error)+d*np.sum(w*w)
    if m=='GDEM-NC':
        return np.sum((y-p)**2)-l*np.mean(np.sum((F-p[:,None])**2,axis=0))
    return np.sum((y-p)**2)+l*np.mean((F.T@p)**2)


def anchored(F,y,m,l,d,support):
    """Apply w[anchor]=1-sum(w[other]); differentiate the reduced objective."""
    s=F.shape[1]; ix=np.array(support); a=ix[-1]; rest=ix[:-1]; k=len(rest)
    w=np.zeros(s); w[a]=1.
    if k==0: return w
    if m in MV:
        E=(F-y[:,None])**2
        e=E[:,a]; D=E[:,rest]-e[:,None]
        e0=e-e.mean(); D0=D-D.mean(axis=0)
        H=(D0.T@D0)/(len(y)-1)+2*d*(np.eye(k)+np.ones((k,k)))
        g=(D0.T@e0)/(len(y)-1)+l*D.mean(axis=0)-2*d
    else:
        a0=F[:,a]; D=F[:,rest]-a0[:,None]
        if m=='GDEM-NC':
            H=2*(1-l)*D.T@D
            g=2*D.T@((1-l)*a0 + l*np.mean(F,axis=1)-y)
        else:
            projD=F.T@D; proja=F.T@a0
            H=2*(D.T@D+l/s*(projD.T@projD))
            g=2*(D.T@(a0-y)+l/s*(projD.T@proja))
    scale=max(np.max(np.abs(H)),np.max(np.abs(g)),np.finfo(float).tiny)
    H/=scale; g/=scale
    z,*_=np.linalg.lstsq(H,-g,rcond=1e-12)
    if np.max(np.abs(H@z+g))>1e-9: return None
    w[rest]=z; w[a]=1-z.sum()
    return w


def exact(F,y,m,l,d):
    s=F.shape[1]; best=None
    supports=[tuple(range(s))] if m in SIGNED else (ix for k in range(1,s+1) for ix in combinations(range(s),k))
    for support in supports:
        w=anchored(F,y,m,l,d,support)
        if w is None or (m not in SIGNED and min(w)<-1e-9): continue
        j=objective(F,y,w,m,l,d)
        if best is None or j<best[0]: best=j,w
    assert best is not None, m
    return best


def pools(X,y,train,test,seed):
    # Independently recreate train_test_split with its underlying ShuffleSplit.
    t0,v0=next(ShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(train))
    t,v=train[t0],train[v0]
    assert len(set(t)&set(v))==0
    assert len(set(t)&set(test))==0 and len(set(v)&set(test))==0
    scaler=StandardScaler().fit(X[t]); train_X=scaler.transform(X[t]); val_X=scaler.transform(X[v]); test_X=scaler.transform(X[test]); out={}
    for group in ('MV','GDEM'):
        estimators=[LinearRegression() for _ in range(10)] if group=='MV' else [
          LinearRegression(),DecisionTreeRegressor(max_depth=10,random_state=seed),
          MLPRegressor(hidden_layer_sizes=(10,),max_iter=10000,random_state=seed),
          MLPRegressor(hidden_layer_sizes=(100,1),max_iter=10000,random_state=seed+1),KNeighborsRegressor(n_neighbors=5)]
        rng=np.random.default_rng(seed); vf=[]; tf=[]
        for model in estimators:
            sampled=rng.integers(low=0,high=len(t),size=len(t))
            assert set(t[sampled]) <= set(t)
            model.fit(train_X[sampled],y[t[sampled]])
            vf.append(model.predict(val_X)); tf.append(model.predict(test_X))
        out[group]=(np.asarray(vf).T,y[v],np.asarray(tf).T)
    return out


def audit():
    data=np.loadtxt(ROOT/'data'/'regression.csv',delimiter=',',skiprows=1)
    rng=np.random.default_rng(42); X=rng.uniform(-1,1,(320,6)); y=6+1.2*X[:,0]-.8*X[:,1]+np.sin(2*X[:,2])+.7*X[:,3]*X[:,4]+.2*X[:,5]+rng.normal(0,.2,len(X))
    assert_allclose(data[:,:-1],X,rtol=0,atol=1e-15); assert_allclose(data[:,-1],y,rtol=0,atol=1e-14)
    assert min(y)>0
    X,y=data[:,:-1],data[:,-1]
    result=json.loads((ROOT/'results'/'experiment.json').read_text()); rows=result['folds']; repeats=result['repeats']
    assert len(rows)==30*repeats
    data_by_key={(r['repetition'],r['fold'],r['method']):r for r in rows}
    assert len(data_by_key)==30*repeats
    values={m:[] for m in METHODS}
    max_gap=0.; max_pred_error=0.; max_weight_error=0.
    for rep in range(repeats):
        coverage={m:[] for m in METHODS}
        for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=42+rep).split(X)):
            seed=1000+100*rep+10*fold
            group=pools(X,y,train,test,seed)
            for m in METHODS:
                observed=data_by_key[(rep,fold,m)]; l,d=observed['lam'],observed['delta']; w=np.array(observed['weights']); assert observed['seed']==seed
                assert_array_equal(observed['test_indices'],test); coverage[m].extend(test)
                F,Y,T=group['MV' if m in MV else 'GDEM']
                assert abs(w.sum()-1)<1e-8
                if m not in SIGNED: assert w.min()>=-1e-9
                best,w_ref=exact(F,Y,m,l,d)
                objective_actual=objective(F,Y,w,m,l,d)
                gap=abs(objective_actual-best)/max(1.,abs(best)); max_gap=max(max_gap,gap)
                assert gap<1e-7,(m,fold,gap)
                # With a unique optimum the enumerated weights also agree;
                # tied faces may have different optimal weights.
                max_weight_error=max(max_weight_error,float(np.max(abs(w-w_ref))))
                pred=T@w; max_pred_error=max(max_pred_error,float(np.max(abs(pred-observed['prediction']))))
                assert_allclose(pred,observed['prediction'],rtol=1e-8,atol=1e-8)
                e=pred-y[test]; vals=[np.sqrt(np.mean(e**2)),np.sqrt(np.mean((e/y[test])**2)),100*np.mean(np.abs(e/y[test])),1-e@e/np.sum((y[test]-y[test].mean())**2)]
                assert_allclose(vals,[observed['metrics'][k] for k in ('RMSE','RMSPE','MAPE','R2')],rtol=1e-8,atol=1e-8)
                values[m].append(vals)
        for m in METHODS: assert sorted(coverage[m])==list(range(len(X)))
    for m in METHODS:
        means=np.mean(values[m],axis=0); devs=np.std(values[m],axis=0,ddof=1)
        for i,k in enumerate(('RMSE','RMSPE','MAPE','R2')):
            assert_allclose([means[i],devs[i]],[result['summary'][m][k]['mean'],result['summary'][m][k]['std']],rtol=1e-8,atol=1e-8)
        print(f'PASS {m}: {5*repeats} outer refits, {320*repeats} held-out predictions, independent active-face optimum, metrics and summary')
    print(f'Max relative direct objective difference={max_gap:.3g}, max absolute weight difference={max_weight_error:.3g}, max absolute prediction reconstruction error={max_pred_error:.3g}')
    print('PASS: independently regenerated single data set; all outer rows covered once per repetition; bootstrap and weight-validation rows mutually isolated and held-out test excluded.')

if __name__=='__main__':
    with threadpool_limits(limits=1):audit()
