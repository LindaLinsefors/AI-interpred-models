"""Two old positions below S exchange values. The two-address rival predicts
identical scores. A list predicts a reversal confined mainly to those positions.
Use the same model IDs and calm-state filter as o19. No fitted projections.
"""
import json
from pathlib import Path
import numpy as np
from others.nets import last
root=Path(__file__).resolve().parent/'others'
P=dict(np.load(root/'nets.npz'))
ids=sorted({r['net'] for r in json.loads((root/'o19_cuts.json').read_text(encoding='utf8'))})
assert len(ids)==69 and ids[0]==0

def check(seed):
    rng=np.random.default_rng(seed)
    X=rng.standard_normal((10000,9))
    X=X[X.max(1)>.3]
    X/=X.max(1,keepdims=True)
    order=np.argsort(-X,1)
    X=X[(order[:,:2].max(1)<7)&(np.sort(X,1)[:,-2]>.2)]
    m,s=np.argsort(-X,1)[:,:2].T
    R=np.arange(len(X))
    S=X[R,s]
    z=rng.random((len(X),7))
    z[R,m]=z[R,s]=-1
    i,j,a,b=np.argsort(-z,1)[:,:4].T
    A,B=X.copy(),X.copy()
    A[R,i]=B[R,j]=.15*S
    A[R,j]=B[R,i]=.85*S
    out=[]
    for idx in ids:
        def run(x):
            return last(P,x,slice(idx,idx+1))[0]
        off=(run(X)>1e-6).mean(0)<=.15
        h,g=run(A),run(B)
        ok=h[:,off].sum(1)+g[:,off].sum(1)<1e-6
        L=h@P['U'][idx].T
        D=g@P['U'][idx].T-L
        gap=lambda u,p,q: u[R,p+1]-u[R,q+1]
        v=gap(D,i,j)
        original=gap(L,i,j)
        control=gap(D,a,b)
        out.append([ok.sum(),(v[ok]>0).mean(),((original<0)&(original+v>0))[ok].mean(),
                    (abs(control[ok])<abs(v[ok])).mean(),
                    np.median(abs(control[ok]))/np.median(abs(v[ok]))])
    out=np.array(out)
    print('seed',seed,'eligible before calm filter',len(X))
    print('pairs, gap change positive, both orderings right, target change beats control, ratio median absolute changes control/target')
    print('ours',out[0].round(5))
    print('others min, median, max')
    print(np.quantile(out[1:],[0,.5,1],axis=0).round(5))
    print('others >90% on both orderings',sum(out[1:,2]>.9))
    return out
if __name__=='__main__':
    for sd in [3080,3081]:
        check(sd)
