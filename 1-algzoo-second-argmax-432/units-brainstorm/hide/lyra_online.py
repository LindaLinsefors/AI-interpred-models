"""Streaming over heights. No final order, no pointer to a top two pair.
Before testing: anticipate a large loss without the four shared comparator
ReLUs, smaller gains for 4,5,9. Try the simple after-pair rule on the
whole lower interval at once. Expect 85-94% correct after the merge.
Compare eight random permutations of the rows whose ReLUs are shared.
"""
from lyra_check_units import np,w,W,U,run
C=[1,6,7,8]
P=[4,5,9]
E=w.copy()
E[P]=0
wide=[0,3,10,11,15]
first=w.clip(min=0)
def stream(x,shared,clip=wide,track=False,neg=True):
    # Aggregated states L (two or more) and G*p (once only).
    # Negative x is a signed echo in L. p is the current lone unit pattern.
    n=len(x)
    L=np.zeros((n,16))
    p=L.copy()
    S=np.zeros((n,1))
    G=S.copy()
    last=np.zeros(n,bool)
    trace=[]
    for val in x.T:
        u=val[:,None]
        if not neg:
            u=u.clip(min=0)
        r=(u-S).clip(min=0)
        a=(r-G).clip(min=0)  # zero to one
        b=r-a                # one to two
        e=u-r                # bounded above by S
        g=G-b
        q=L@W.T
        v=p@W.T
        out=q.copy()
        out[:,4]=0
        out[:,9]*=last
        gates=clip+[5,9]
        out[:,gates]=out[:,gates].clip(min=0)
        out+=e*E+b*(v+w).clip(min=0)
        pn=np.where(a>0,first,v.clip(min=0))
        gn=g+a
        h=out+gn*pn
        if len(shared):
            h[:,shared]=(q[:,shared]+G*v[:,shared]+u*w[shared]).clip(min=0)
        L=h-gn*pn
        p=pn
        S+=b
        G=gn
        last=b[:,0]>0
        if track:
            trace.append((h.copy(),S.copy(),G.copy()))
    return trace if track else h

def report(x,h,p):
    ans=(h@U.T).argmax(1)
    y=(p@U.T).argmax(1)
    order=(-x).argsort(1)
    i,j=order[:,:2].T
    s=x[np.arange(len(x)),j]
    use=(i<=7)&(j<=7)&(s>0)
    delta=(p-h)@U.T
    err=(delta[np.arange(len(x)),i]-delta[np.arange(len(x)),j])
    return np.array([(y==j).mean(),(y==ans).mean(),(y[use]==j[use]).mean(),(y[use]==ans[use]).mean(),
                     np.mean(err[use]**2)**.5,np.linalg.norm(p-h)/np.linalg.norm(h),np.mean(p.min(1)<-1e-8)])
def tests(seed,n):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n,10))
    h=run(x)
    print('seed',seed,'n',n,'full acc/agree, quiet acc/agree, RMS quiet margin err, rel state err, has negatives')
    print('net',report(x,h,h).round(4))
    checks=[[],C,P,C+[4],C+[5],C+[9],C+[4,9],C+P,C+P+[0],C+P+[0,3,15],C+P+wide,list(range(16))]
    for shared in checks:
        p=stream(x,shared)
        print(str(shared),report(x,h,p).round(4))
    assert np.allclose(p,h)
    trial=[]
    for _ in range(8):
        shared=rng.choice(16,7,replace=False)
        trial.append(report(x,h,stream(x,shared)))
    print('random 7 median, largest agreement')
    print(np.median(trial,axis=0).round(4),max(t[1] for t in trial))
if __name__=='__main__':
    tests(3072,10000)
