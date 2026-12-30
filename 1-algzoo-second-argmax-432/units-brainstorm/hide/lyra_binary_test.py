"""What can be inferred from binary marks? Run with python -B."""
from lyra_three_tables import w,W,U,N,r,vals,vecs
import numpy as np
import itertools

def run(x):
    h=np.zeros((len(x),16))
    for col in x.T:
        h=(h@W.T+col[:,None]*w).clip(min=0)
    return h

def summary(x):
    return np.round([x.min(),x.mean(),x.max()],4)

def binary():
    x=np.zeros((256,10))
    x[:,:8]=list(itertools.product([0.,1.],repeat=8))
    h=run(x)
    runcoord=h[:,N]@r
    lev=vecs[:,np.argmin(abs(vals-1.01))].real
    level=h[:,N]@lev/(w[4]*(W[N,4]@lev))
    clk=vecs[:,np.argmin(abs(vals-.95*np.exp(1j*np.deg2rad(43))))]
    hand=abs(h[:,N]@clk)/abs(w[4]*(W[N,4]@clk))
    print('k, min/mean/max of runner, level, hand, runner/level')
    k=x.sum(1)
    for n in range(1,9):
        p=k==n
        print(n,*[summary(v[p]) for v in [runcoord,level,hand]],summary(runcoord[p]/level[p]))
    print('two 1s, separation, runner, hand and count of new inputs winning at step 10 (0..0.999)')
    # retain only histories with room for the test input
    for d in range(1,7):
        group=(k==2)&(x[:,0]==0)&(x.argmax(1)+d==9-x[:,::-1].argmax(1))
        z=np.arange(1000)*.001
        g=h[group]@W.T
        score=(g[:,None,:]+z[None,:,None]*w).clip(min=0)@U.T
        win=score[:,:,0]>score[:,:,1:].max(2)
        print(d,runcoord[group].round(2),hand[group].round(2),win.sum(1))
    # Mark 1 first or second, different separations. True answer is always
    # the lower nonzero mark. What if one more value arrives afterward?
    print('original binary pairs at ages 2 and 2+d, score of older minus newer')
    for d in range(1,8):
        idx=(k==2)&(x[:,7]==1)&(x[:,7-d]==1)
        print(d,round(((h[idx]@(U[2+d]-U[2]))[0]),3))

def pairs():
    print('Continuous pair. 1 and s=0.001..0.999, with two trailing zeros.')
    print('gap in steps; runner coordinate at s=.5 and 1; which s win for the true second;')
    print('fractions correct now, after .5s, after (1+s)/2, after 1.25. Added input only if room.')
    for order in ['1 first','1 second']:
        print(order)
        s=np.arange(1,1000)/1000
        for d in range(1,8):
            x=np.zeros((len(s),10))
            maxage,sage=(2+d,2) if order=='1 first' else (2,2+d)
            x[:,9-maxage]=1.
            x[:,9-sage]=s
            h=run(x)
            win=(h@U.T).argmax(1)==sage
            intervals=np.flatnonzero(np.diff(np.r_[False,win,False])).reshape(-1,2)
            def hit(z,ans):
                new=(h@W.T+z[:,None]*w).clip(min=0)
                return np.mean((new@U.T).argmax(1)==ans)
            test=[win.mean()]
            if d<7:
                test.extend([hit(s/2,sage+1),hit((1+s)/2,0),hit(np.full_like(s,1.25),maxage+1)])
            exact=x[:1].copy()
            exact[0,9-sage]=1.
            print(d, np.round(np.r_[h[499,N]@r,run(exact)[:,N]@r],3),
                  [(int(a+1),int(b)) for a,b in intervals],np.round(test,3))

def matched():
    lev=vecs[:,np.argmin(abs(vals-1.01))].real
    lev=lev/(w[4]*(W[N,4]@lev))
    def history(s):
        return np.array([1.,0.,0.,0.,0.,0.,s,0.,0.])
    def stats(s):
        h=run(history(s)[None])[0]
        return np.array([h[N]@r,h[N]@lev])
    print('Two real nine-step histories and the same next input 0.7')
    for mode in ['runner','runner and level']:
        def value(s):
            a,b=stats(s)
            return a if mode=='runner' else a/b
        lo,hi=0.4,0.6
        target=value(.9)
        assert value(lo)<target<value(hi)
        for _ in range(55):
            mid=(lo+hi)/2
            if value(mid)<target:
                lo=mid
            else:
                hi=mid
        scale=1. if mode=='runner' else stats(lo)[1]/stats(.9)[1]
        pair=np.stack([history(lo),history(.9)*scale])
        h=run(pair)
        after=(h@W.T+.7*w).clip(min=0)
        scores=after@U.T
        print(mode,'M, S, runner, level, age winning now, age winning next, new minus old S score')
        print(np.c_[pair[:,0],pair[:,6],h[:,N]@r,h[:,N]@lev,(h@U.T).argmax(1),
                    scores.argmax(1),scores[:,0]-scores[:,3]].round(8))
        print('max activity of pulse neurons before last input',h[:,[4,5,9]].max())
        assert abs((h[0,N]-h[1,N])@r)<1e-10
        if mode=='runner and level':
            assert abs((h[0,N]-h[1,N])@lev)<1e-10
        assert np.array_equal(scores.argmax(1),[0,3])

if __name__=='__main__':
    binary()
    pairs()
    matched()
