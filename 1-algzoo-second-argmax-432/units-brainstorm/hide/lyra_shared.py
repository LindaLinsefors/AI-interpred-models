"""Which neurons need shared activity across height slices?
Hypothesis: sharing at 1,6,7,8 and 9 suffices for most of the tie-break.
Prediction: better than independent heights and than random groups of five.
A second prediction: the late third needs sharing of 5. Test.
Use only x>=0 first, then add one signed negative stream.
"""
from lyra_check_units import np, w, W, U, run
from lyra_online import C,P,wide,report

def layers(x):
    # Offline vectorization of a streaming split: height boundaries from
    # future steps just subdivide identical histories. Newest negative
    # interval is grouped into one extra stream.
    z=np.sort(x.clip(min=0),axis=1)
    width=np.diff(z,axis=1,prepend=0)
    b=(x[:,None,:]>=z[:,:,None])*width[:,:,None]
    return np.concatenate([b,x[:,None,:].clip(max=0)],axis=1)

def simulate(inputs,shared,scheme='proportional',trace=False,linear_zero=False):
    # Each layer state includes its interval width already.
    h=np.zeros((*inputs.shape[:2],16))
    saved=[]
    for part in inputs.transpose(2,0,1):
        pre=h@W.T+part[:,:,None]*w
        h=pre.clip(min=0)
        if linear_zero:
            assert 0 not in shared
            h[:,:,0]=pre[:,:,0]
        s=pre[:,:,shared].sum(1,keepdims=True)
        z=h[:,:,shared].sum(1,keepdims=True)
        if scheme=='proportional':
            gain=np.divide(s.clip(min=0),z,out=np.zeros_like(s),where=z>0)
            h[:,:,shared]*=gain
        elif scheme=='signed':
            h[:,:,shared]=pre[:,:,shared]*(s>0)
        elif scheme=='largest':
            r=h[:,:,shared]
            choose=r.argmax(1,keepdims=True)
            h[:,:,shared]=((choose==np.arange(h.shape[1])[None,:,None])*s.clip(min=0))
        if trace:
            saved.append(h.sum(1))
    return saved if trace else h.sum(1)

def test(seed,n):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n,10))
    order=(-x).argsort(1)
    i,j,k=order[:,:3].T
    m,s,t=np.take_along_axis(x,order[:,:3],axis=1).T
    late=(j<8)&(i<8)&(k>np.maximum(i,j))&(s-t<.2*m)&(t>0)
    print('seed',seed,'n',n,'late close cases',late.sum())
    print('all acc / agree, quiet acc / agree, rms margin error, rel state error, late close agreement')
    signs=[('positive only',x.clip(min=0)),('signed',x)]
    for label,xx in signs:
        print(label)
        inp=layers(xx)
        h=run(xx)
        def one(g,scheme='proportional'):
            p=simulate(inp,g,scheme)
            a=report(x,h,p)
            hit=((p@U.T).argmax(1)==(h@U.T).argmax(1))[late]
            if len(g)==16:
                assert np.allclose(p,h,rtol=1e-7,atol=1e-9)
            return np.r_[a[:6],hit.mean()]
        for g in [[],C,[9],P,C+[9],C+[5,9],C+P,C+P+[0,3,15],C+P+wide,list(range(16))]:
            print(str(g),one(g).round(4))
        if label=='signed':
            print('different attribution, same groups')
            for scheme in ['signed','largest']:
                for g in [C+[9],C+P,list(range(16))]:
                    print(scheme,str(g),one(g,scheme).round(4))
            for k in (5,7):
                rand=np.array([one(rng.choice(16,k,replace=False)) for _ in range(8)])
                print('random',k,'median',np.median(rand,axis=0).round(4),'best agreement',rand[:,1].max())
if __name__=='__main__':
    test(3073,3000)
