"""Raise a maximum vs moving the title. Pitch from seed 3013.
For an existing maximum I expect the raised-state edit to beat
level + clock at preserving the lower decision boundary. Test whether
runner alone repairs that failure and where the impulse stops working.
"""
from lyra_exchange import np, HERE, state, mode, U, W, w, rms

def predict(h,probe):
    return ((h@W.T+probe*w).clip(min=0)@U.T).argmax(1)

def check(seed,dist,quiet=True):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(100000,9)) if dist=='normal' else rng.uniform(-1,1,(100000,9))
    j,i=x.argsort(1)[:,-2:].T
    ok=(x[np.arange(len(x)),j]>0)&(((i<=6)&(j<=6))==quiet)
    x,i,j=[z[ok] for z in (x,i,j)]
    r=np.arange(len(x))
    m,s=x[r,i,None],x[r,j,None]
    p=state(np.eye(9))
    a=state(x)
    delta=.5*m
    y=x.copy()
    y[r,i]+=delta[:,0]
    b=state(y)
    inc=delta*p[i]
    i2=(i+3)%7
    base=mode(['level','clock'])
    runner=mode(['runner'])
    tape=mode(['h2','h3','alt','short'])
    print(seed,dist,"quiet",quiet,len(x))
    print("name, rel RMS state error, any negative activity, correct now, correct below S, "
          "above S, between maxima, above new M, agreement below S, agreement all four probes")
    probes=[s*.9,s+.2*(m-s),m+.5*delta,m+1.5*delta]
    true=np.array([predict(b,u) for u in probes])
    for name,z in [('unchanged',a),('true',b),('impulse',a+inc),
                   ('other_age',a+delta*p[i2]),('mean',a+delta*p[:7].mean(0)),
                   ('level_clock',a+inc@base),('LC_positive',(a+inc@base).clip(min=0)),
                   ('LC_runner',a+inc@(base+runner)),('LC_tape',a+inc@(base+tape)),
                   ('without_runner',a+inc-inc@runner),('without_tape',a+inc-inc@tape)]:
        out=np.array([predict(z,u) for u in probes])
        print(name,*np.round([rms(b-z)/rms(b-a),(z<0).any(1).mean(),
              (np.argmax(z@U.T,1)==j+1).mean(),(out[0]==j).mean(),(out[1]==9).mean(),
              (out[2]==9).mean(),(out[3]==i).mean(),(out[0]==true[0]).mean(),(out==true).all(0).mean()],6))
    if not quiet:
        return
    print("independent check: fraction all four continuing choices preserved by impulse, by age of M")
    match=np.array([predict(a+inc,u) for u in probes])==true
    for age in range(2,9):
        idx=8-i==age
        print(age,idx.sum(),match[:,idx].all(0).mean().round(6))
    print("near S sweeps: disagreement with raised run, mean over 11 equally spaced points from .8*S to 1.2*S")
    q=np.linspace(.8,1.2,11)
    target=np.array([predict(b,s*v) for v in q])
    for name,z in [('unchanged',a),('impulse',a+inc),('level_clock',a+inc@base),
                   ('LC_runner',a+inc@(base+runner)),('LC_tape',a+inc@(base+tape))]:
        ans=np.array([predict(z,s*v) for v in q])
        print(name,(ans!=target).mean().round(5))


if __name__=='__main__':
    check(3014,'normal')
    check(3015,'uniform')
    check(3016,'normal',False)
