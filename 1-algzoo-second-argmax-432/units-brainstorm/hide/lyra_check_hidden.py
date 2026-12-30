"""How do the effects of 9 and 0 depend on each other?
Natural, unmodified continuations with the leading pair fixed for two steps.
Ranks/positions are selected before any intervention. Read after two steps,
then test the next input by appending a zero.
"""
from lyra_check_units import np, w, W, U, K, run

def test(seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for t in [3,4,5]:
        x=rng.standard_normal((120000,t+3))
        i=x[:,:t].argmax(1)
        m=x[:,t]
        s=x[:,:t].max(1)
        keep=(m>s)&(s>.2*m)&(x[:,t+1:].max(1)<s)
        x,i,m,s=[a[keep] for a in (x,i,m,s)]
        age=t-i
        h1=run(x[:,:-1])
        z=h1@W.T+x[:,[-1]]*w
        # Same as setting 9 to zero in h1.
        no9=z-h1[:,[9]]*W[:,9]
        same=no9.copy()
        same[:,0]=z[:,0]
        arms={'real':z.clip(min=0),'9 off':no9.clip(min=0),
              '9 off, hold 0':same.clip(min=0)}
        for lab,raw in [('0 linear',z),('both',no9)]:
            arms[lab]=raw.clip(min=0)
            arms[lab][:,0]=raw[:,0]
        ar=np.arange(len(x))
        def outcomes(h):
            now=h@U.T
            new=(h@W.T).clip(min=0)@U.T
            score=(new-new[:,[-1]])/(K*m[:,None])
            r_m=score[:,6]
            r_s=score[ar,6-age]
            rivals=score[:,6-t:9].copy()
            rivals[:,t]=-np.inf
            rivals[ar,i]=-np.inf
            win=now[:,7-t:].argmax(1)==t
            return np.c_[r_m,r_s,rivals.max(1),win]
        rows.append((np.c_[age,z[:,0]/m,no9[:,0]/m,h1[:,9]/m],{k:outcomes(h) for k,h in arms.items()}))
    age,b,c,nine=np.vstack([a for a,r in rows]).T
    y={tag:np.vstack([r[tag] for a,r in rows]) for tag in arms}
    print('seed, n, 9 active, 0 active intact, 0 active if 9 silenced',
          seed,len(age),(nine>0).mean(),(b>0).mean(),(c>0).mean())
    print('median changes in maximum, runner-up, highest other; fraction naming maximum now')
    for tag,p in y.items():
        diff=p-y['real']
        print(tag,np.round(np.r_[np.median(diff[:,:3],axis=0),p[:,3].mean()],4))
    print('Nonadditivity of changes to maximum, median [10%,90%]')
    interaction=(y['both']-y['9 off']-y['0 linear']+y['real'])[:,0]
    print(np.quantile(interaction,[.5,.1,.9]).round(4))
    print('fraction naming maximum split by distance of two top inputs (1..5)')
    for tag,p in y.items():
        print(tag,np.round([p[age==k,3].mean() for k in range(1,6)],4))
    print('fraction in which largest other changes by > .05 M in either direction')
    for tag,p in y.items():
        print(tag,round(np.mean(abs(p[:,2]-y['real'][:,2])>.05),4))

if __name__=='__main__':
    test(3062)
    test(3063)
