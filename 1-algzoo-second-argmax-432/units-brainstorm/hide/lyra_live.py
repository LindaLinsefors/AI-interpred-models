"""Forward-only version. Each positive input divides at most one interval.
Prediction: splitting live matches precomputed heights, a fresh reassignment
of the same contributions at each step should hurt. Sharing 5 should help
with a late third even if all four comparators and 9 already share.
"""
from lyra_shared import np,w,W,U,run,report,layers,simulate,C,P

def live(x,shared,mode='height',rng=None):
    # Each finite interval has one slot. Slot zero is the negative stream.
    n,length=x.shape
    idx=np.arange(n)
    h=np.zeros((n,1,16))
    upper=np.zeros((n,1))
    size=np.ones((n,1))
    saved=[]
    for t,val in enumerate(x.T):
        v=val.clip(min=0)
        xp=v[:,None]
        if mode=='height':
            # Slot j represents an interval with upper boundary upper[:,j].
            # Insert a boundary at v. The lower child inherits the parent's density.
            width=v-np.where(upper<=xp,upper,0.).max(1)
            parent=np.where(upper>xp,upper,np.inf).argmin(1)
            child=h[idx,parent].copy()
            child[parent==0]=0.
            size[idx,parent]-=width*(parent!=0)
            upper=np.c_[upper,v]
            size=np.c_[size,width]
            h=np.concatenate([h,child[:,None]],axis=1)
            signal=(upper<=xp).astype(float)
            signal[:,0]=val.clip(max=0)
        elif mode=='one per input':
            size=np.c_[size,np.ones(n)]
            h=np.concatenate([h,np.zeros((n,1,16))],axis=1)
            signal=np.zeros_like(size)
            signal[:,0]=val.clip(max=0)
            signal[:,-1]=v
        elif mode=='random':
            if not t:
                size=np.ones((n,length+1))
                h=np.zeros((n,length+1,16))
            frac=rng.exponential(size=(n,length))
            signal=np.c_[val.clip(max=0),xp*frac/frac.sum(1,keepdims=True)]
        assert np.min(size)>-1e-10
        assert np.allclose((size*signal).sum(1),val)
        pre=h@W.T+signal[:,:,None]*w
        h=pre.clip(min=0)
        if len(shared):
            z=np.einsum('ni,nij->nj',size,pre)
            pos=np.einsum('ni,nij->nj',size,h)
            gain=np.divide(z.clip(min=0),pos,where=pos>0,out=np.zeros_like(pos))
            allgain=np.ones_like(gain)
            allgain[:,shared]=gain[:,shared]
            h*=allgain[:,None]
        saved.append(np.einsum('ni,nij->nj',size,h))
    return saved

def summaries(seed,n=16000):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n,10))
    where=(-x).argsort(1)[:,:3]
    i,j,k=where.T
    m,s,t=np.take_along_axis(x,where,axis=1).T
    late=(k>np.maximum(i,j))&(t>0)&(s-t<.2*m)&(np.maximum(i,j)<8)
    early=(k<np.maximum(i,j))&(t>0)&(s-t<.2*m)&(np.maximum(i,j)<8)
    ref=run(x)
    ans=(ref@U.T).argmax(1)
    print('seed',seed,'n',n,'late / early close third',late.sum(),early.sum())
    print('accuracy, agreement, quiet accuracy/agree, relative state rms, late/early agree, late picks third')
    def summarize(tag,p):
        win=(p@U.T).argmax(1)
        m=report(x,ref,p)
        print(tag,np.r_[m[:4],m[5],(win[late]==ans[late]).mean(),
                      (win[early]==ans[early]).mean(),(win[late]==k[late]).mean()].round(5))
    summarize('network',ref)
    for g in [[],C,C+[9],C+[5],C+[5,9],C+[4,9],C+P]:
        y=live(x,g)
        summarize(str(g),y[-1])
        if g==C+P:
            # Verify equality before any future input is known.
            fixed=simulate(layers(x[:100]),g,trace=True)
            assert all(np.allclose(z[:100],a) for z,a in zip(y,fixed))
            print('fraction of same answers after steps 3..10 (only existing positions)')
            progress=[]
            for a,z in enumerate(y[2:],3):
                r=run(x[:,:a])
                progress.append(((r@U[-a:].T).argmax(1)==(z@U[-a:].T).argmax(1)).mean())
            print(np.round(progress,4))
    for mode in ['one per input','random']:
        summarize(mode,live(x,C+P,mode,rng)[-1])
    # Retrospective control with exactly the same positive contributions
    # at each step. Break persistence of the height labels, keeping sign.
    inp=layers(x)
    inp[:,:-1]=np.take_along_axis(inp[:,:-1],rng.random((n,10,10)).argsort(1),axis=1)
    assert np.allclose(inp.sum(1),x)
    summarize('permuted separately',simulate(inp,C+P))
    assert np.allclose(live(x[:250],list(range(16)))[-1],ref[:250])
if __name__=='__main__':
    summaries(3074)
    summaries(3075)
