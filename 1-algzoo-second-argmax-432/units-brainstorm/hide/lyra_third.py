"""Does the exact third interaction fix the errors left by the pair?
Prediction before testing: agreement improves most for a late, close third.
The task score may get worse, as in the unrestricted test. Include early and
far groups and add a random lower position instead of third as controls."""
from lyra_pair_rule import np, H, W, U, run, reduced
from lyra_two_heights import merge, extended, wide

def check(seed):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((120_000,10))
    order=(-x).argsort(1)
    v=np.take_along_axis(x,order,axis=1).clip(min=0)
    good=(order[:,:2].max(1)<8)&(v[:,1]>0)
    x,v,order=[a[good] for a in (x,v,order)]
    m,s,t=v[:,:3].T
    i,j,k=order[:,:3].T
    late=(k>np.maximum(i,j))
    close=(s-t<.2*m)&(t>0)
    codes=(1<<order).cumsum(1)
    width=v-np.c_[v[:,1:],np.zeros(len(v))]
    def slices(table):
        return sum(width[:,r,None]*table[codes[:,r]] for r in range(10))
    def separate(table,q):
        return ((m-s)[:,None]*table[codes[:,0]]+(s-q)[:,None]*table[codes[:,1]])
    def joint(positions):
        sub=np.zeros_like(x)
        np.put_along_axis(sub,positions,np.take_along_axis(x,positions,axis=1).clip(min=0),axis=1)
        return run(sub)
    h=run(x)
    b=slices(H)
    h2=b+joint(order[:,:2])-separate(H,0*t)
    def three(a):
        u=x[np.arange(len(x)),a].clip(min=0)
        return b+joint(np.c_[i,j,a])-separate(H,u)-u[:,None]*H[codes[:,1]+(1<<a)]
    h3=three(k)
    rand=order[np.arange(len(x)),rng.integers(3,10,len(x))]
    ctrl=three(rand)
    cheap=reduced(gates=wide)
    joined=merge(abs(i-j),9-np.maximum(i,j),np.where(i<j,m,s),np.where(i<j,s,m),**extended)
    approx=slices(cheap)+joined-separate(cheap,0*t)
    ans=(h@U.T).argmax(1)
    def report(label,state,grp):
        z=state@U.T
        win=z.argmax(1)
        delta=(state-h)@U.T
        def err(a,b):
            r=np.arange(len(x))
            d=(delta[r,9-a]-delta[r,9-b])/m
            return np.mean(d[grp]**2)**.5
        print(label,np.round([np.mean(a[grp]) for a in [win==9-j,win==ans,win==9-k]]
                             +[err(j,k),err(j,i)],4))
    print('seed',seed,'correct, agreement, names third, RMS error in (S-T) and (S-M) score gaps / M')
    for label,sel in [('late close',late&close),('earlier close',~late&close),
                      ('late far',late&~close&(t>0)),('late close old third',late&close&(k<8))]:
        print(label,sel.sum())
        for tag,y in [('net',h),('sum',b),('reduced pair',approx),('exact pair',h2),
                      ('exact three',h3),('random lower',ctrl)]:
            report(tag,y,sel)

if __name__=='__main__':
    check(3070)
    check(3071)
