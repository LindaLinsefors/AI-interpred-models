"""Independent checks of units.md. The low-score intervention uses only
the eight belt neurons to set eight scores, leaving other neurons unchanged.
The matched control permutes two of the changes onto the top two positions.
"""
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
with np.load(ROOT/'reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz') as f:
    w, W, U = (f[k].squeeze().astype(float) for k in ['W_ih','W_hh','W_out'])
R = np.r_[0,3,10:16]
# U in original order. After 7 inputs rows 3..7 give positions 0..4.
G = U[:8,R]
K = 61.8

def run(x,h=None):
    if h is None:
        h=np.zeros((len(x),16))
    for t in x.T:
        h=(h@W.T+t[:,None]*w).clip(min=0)
    return h

def binary():
    print('binary histories of lengths 2..7, append zero. number of marks, mean and sd above newest zero, mean sd among marks')
    rows=[]
    for length in range(2,8):
        bits=(np.arange(1,2**length)[:,None]>>np.arange(length))&1
        score=run(np.c_[bits,np.zeros(len(bits))])@U.T
        old=score[:,-length-1:-1]-score[:,[-1]]
        for mark,z in zip(bits,old):
            vals=z[mark>0]
            rows.append([len(vals), vals.mean(), vals.std()])
    a=np.array(rows)
    for count in range(1,8):
        vals=a[a[:,0]==count]
        print(count,len(vals),np.round([vals[:,1].mean(),vals[:,1].std(),vals[:,2].mean()],3))

def state_error(x):
    # Numerical quadrature is exact between distinct positive input heights.
    table=run((np.arange(1024)[:,None]>>np.arange(10))&1)
    order=np.argsort(x,axis=1)
    vals=np.take_along_axis(x,order,axis=1).clip(min=0)
    widths=np.diff(vals,axis=1,prepend=0)
    code=np.zeros(len(x),int)
    approx=np.zeros((len(x),16))
    for i in range(9,-1,-1):
        code+=1<<order[:,i]
        approx+=widths[:,i,None]*table[code]
    print('state length, relative rms length, mean and median of individual relative errors')
    m,s=vals[:,-1],vals[:,-2]
    quiet=order[:,-2:].max(1)<8
    real=run(x)
    pos=run(x.clip(min=0))
    echo=w.copy()
    echo[[4,5,9]]=0
    corrected=approx+x[:,[-1]].clip(max=0)*echo
    # Check our weighted sum by direct runs between consecutive heights.
    direct=np.zeros_like(real[:200])
    for j in range(10):
        direct+=widths[:200,j,None]*run((x[:200]>=vals[:200,j,None]).astype(float))
    assert np.allclose(direct,approx[:200])
    selection=[('full',approx,real),('positive',approx,pos),('echo restored',corrected,real)]
    for tag,filt in [('S>0',s>0),('S>.2M',s>.2*m),('S>0 quiet',(s>0)&quiet),
                     ('S>.2M quiet',(s>.2*m)&quiet)]:
        for label,estimate,target in selection:
            diff=np.linalg.norm(estimate[filt]-target[filt],axis=1)
            size=np.linalg.norm(target[filt],axis=1)
            q=diff/size
            print(tag,label,filt.sum(),np.round([np.linalg.norm(diff)/np.linalg.norm(size),
                                                  q.mean(),np.median(q)],5))

def pushes(seed):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((120_000,10))
    print('seed',seed)
    state_error(x)
    top=(-x[:,:7]).argsort(1)[:,:2]
    m,s=np.take_along_axis(x,top,axis=1).T
    eligible=(s>.2*m)&(top.max(1)<5)
    x,top,m,s=[a[eligible] for a in [x,top,m,s]]
    h=run(x[:,:7])
    after=run(x[:,7:],h)
    ref=(after@U.T).argmax(1)
    truth=x.argsort(1)[:,-2]
    low=x[:,:5]<.75*s[:,None]
    old=h@U[3:8].T
    ar=np.arange(len(h))
    limit=old[ar,top[:,1]]-.15*K*m
    print('eligible at step 7',len(h),'at least two low',(low.sum(1)>=2).sum())
    def test(delta):
        new=h.copy()
        new[:,R]+=np.linalg.solve(G,np.pad(delta,((0,0),(3,0))).T).T
        assert np.max(abs((new-h)@U[:8].T-np.pad(delta,((0,0),(3,0)))))<1e-8
        ok=(new.min(1)>=-1e-9)
        y=(run(x[:,7:],new.clip(min=0))@U.T).argmax(1)
        return ok,y
    def stats(label,sel,delta,counts,y):
        change=np.sqrt(((delta[sel]**2).sum(1)/counts[sel]/(K*m[sel])**2).mean())
        print(label,sel.sum(),np.round([change,(ref[sel]!=y[sel]).mean(),(ref[sel]==truth[sel]).mean(),(y[sel]==truth[sel]).mean()],5))
    print('sample, count, rms change in units of M, changed final answer, original and altered accuracy')
    for size in [.03,.06,.12]:
        for tag,group in [('all',np.ones_like(low)),('low',low)]:
            counts=group.sum(1)
            z=rng.standard_normal(group.shape)*group
            delta=(z-z.sum(1,keepdims=True)/counts.clip(min=1)[:,None])*group*(size*K*m[:,None])
            ok,choice=test(delta)
            ok &= counts>=2
            if tag=='all':
                stats(tag,ok,delta,counts,choice)
                continue
            stats('low, no margin filter',ok,delta,counts,choice)
            ok &= (~group|(old+delta<=limit[:,None])).all(1)
            stats('low with margin',ok,delta,counts,choice)
            # Pick two of the low positions at random. Move their exact
            # signed score changes to the first and second largest inputs.
            pick=np.where(group,rng.random(group.shape),np.inf).argsort(1)[:,:2]
            alt=delta.copy()
            alt[ar[:,None],pick]=0
            alt[ar[:,None],top]=delta[ar[:,None],pick]
            assert np.allclose(np.sort(alt[ok],axis=1),np.sort(delta[ok],axis=1))
            valid,control=test(alt)
            both=ok&valid
            stats('matched low',both,delta,counts,choice)
            stats('matched incl top two',both,alt,counts,control)

if __name__=='__main__':
    binary()
    for seed in [3050,3051]:
        pushes(seed)
