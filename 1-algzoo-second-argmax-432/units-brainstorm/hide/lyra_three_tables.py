"""Independent check of ideas_runner.md sections 3,8. No helper imports.
Read the weight archive; only use measured summaries for evaluation.
Rho,c targets: mode-runner/formula_main_case_lyra.md tables 8 and 10.
k targets: network-overview/hide/handover_normalise.txt table C.
"""
from pathlib import Path
import itertools
import numpy as np
HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
with np.load(CASE.parent/'reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz') as p:
    w,W,U=[p[k].astype(float).squeeze() for k in ['W_ih','W_hh','W_out']]
U = U[::-1]  # all rows indexed by age
C = np.array([1,6,7,8])
N = np.delete(np.arange(16),[4,5,9])
weights = -w[C]
measured = np.array([[.84,-.01,.30,.84,1.26,1.36,1.11],
                     [-.04,.69,1.05,1.17,1.07,.83,.58],
                     [1.02,1.01,1.,.87,.71,.61,.61],
                     [-.03,.31,.05,.06,.43,.95,1.34]]).T
ct = np.array([4.42,4.35,5.01,3.50,.50,-2.35,-3.63])
ka = np.array([[float(s) for s in ln.split(':')[1].split('|')[0].split() if s!='.']
      for ln in (CASE/'network-overview/hide/handover_normalise.txt').read_text(encoding='utf8').splitlines()
      if ln.strip().startswith('e =') and '|' in ln]).ravel()
assert len(ka)==30
i,j=np.array(list(itertools.permutations(range(2,8),2))).T
A=W[np.ix_(N,N)]
vals,vecs=np.linalg.eig(A.T)
r=vecs[:,np.argmin(abs(vals-.9735))].real
r /= (r@W[N,4])*w[4]
kappa=r[np.searchsorted(N,C)]*weights


def pattern(kind):
    # Column 0 unused. Pure 4 propagated linearly by the resting map;
    # separate control with all neurons and all ReLUs in operation.
    tab=np.zeros((10,4))
    h=w[4]*np.eye(16)[4] if kind=='4' else w.clip(min=0)
    for age in range(1,10):
        h=W@h
        tab[age]=h[C]/weights
        if kind=='4':
            h[[4,5,9]]=0
        else:
            h=h.clip(min=0)
    return tab

def law(tab):
    return -np.sum((U[i]-U[j])[:,C]*weights*tab[i],1)

def rms(x,axis=None):
    return np.mean(x*x,axis=axis)**.5

def quality(name,x,y):
    print(name,'r, RMSE, mean deficit, min/max deficit, slope, intercept, slope through zero',
          np.round([np.corrcoef(x,y)[0,1],rms(x-y),(y-x).mean(),(y-x).min(),(y-x).max(),
                    *np.polyfit(x,y,1),x@y/(x@x)],5))

def shapes(tab):
    # Pair differences of scores are invariant to subtracting constants.
    for rows in [measured,tab[1:8],tab[1:10]]:
        read=1-rows
        write=U[1:len(rows)+1,C]
        corr=np.corrcoef(read.T,write.T)[:4,4:]
        print('read vs write',len(rows),'matched',corr.diagonal().round(4))
        scores=[np.mean(corr[np.arange(4),p]) for p in itertools.permutations(range(4))]
        print('mean by correct assignment and best wrong assignment',scores[0],max(scores[1:]))
        print('largest correlations with any non-comparator',
              np.corrcoef(read.T,U[1:len(rows)+1,np.delete(np.arange(16),C)].T)[:4,4:].max(1).round(3))
    # Negative control for broad wave shape. Compare with angular shifts
    # of the 9 age labels, independent for each comparator.
    print('zero vs cyclic shifts (ages 1..9); alias at seam means this is descriptive only')
    for n,col in enumerate(C):
        print(col,np.round([np.corrcoef(1-tab[1:,n],np.roll(U[1:,col],shift))[0,1]
                             for shift in range(9)],3))
    angle=np.arange(1,10)*np.angle(vals[np.argmin(abs(vals-.95*np.exp(1j*np.deg2rad(43))))])
    basis=np.stack([np.ones(9),np.sin(angle),np.cos(angle)],1)
    def resid(y):
        return y-basis@np.linalg.lstsq(basis,y,rcond=None)[0]
    a,b=1-tab[1:],U[1:,C]
    print('after removing a constant and the long clock harmonic at',np.rad2deg(angle[0]))
    print('correlation',np.diag(np.corrcoef(resid(a).T,resid(b).T)[:4,4:]).round(3))
    for name,mat in [('read',a),('write',b)]:
        print(name,'share of variance left',(resid(mat).var(0)/mat.var(0)).round(4))

def tables():
    print('kappa',kappa)
    for kind in ['4','whole impulse']:
        tab=pattern(kind)
        print(kind,'rho, 4 rows for ages 1..7',tab[1:8].T.round(4))
        print('rho rms by comparator',rms(tab[1:8]-measured,axis=0).round(5))
        pred=-tab[1:8]@kappa
        print('c',pred.round(4),'rms vs old-maximum coefficient',rms(pred-ct))
        print('k as rows with diagonal omitted',law(tab).reshape(6,5).round(2))
        quality('vs k',law(tab),ka)
    print('c implied by measured rho',(-measured@kappa).round(4))
    quality('using measured rho instead',law(np.vstack([np.zeros(4),measured])),ka)
    shapes(pattern('4'))


def corners():
    # Homogeneity gives exact scale on each of three rays of 0 <= S <= M <= z.
    # Treat the margin change as additive across the rays as a separate test.
    def response(m,s,z):
        h=np.zeros((30,16))
        for age in range(7,0,-1):
            h=(h@W.T+((i==age)*m+(j==age)*s)[:,None]*w).clip(min=0)
        b=h@W.T
        return ((U[i]-U[j])*((b+z*w).clip(min=0)-b.clip(min=0))).sum(1)
    rays=np.zeros((100,3))
    rays[10*i+j]=np.stack([response(1,1,1),response(1,0,1),response(0,0,1)],1)
    return rays

def draw_k(rng,n,tab,rays):
    # Sample a uniform event step t=3..7, x_t greater than all past values.
    # e and f are ages at the event, NOT one step before it.
    t=rng.integers(3,8,n)
    x=rng.standard_normal((n,8))
    seq=np.where(np.arange(8)<t[:,None],x,-np.inf)
    lo,hi=seq.argsort(1)[:,-2:].T
    rows=np.arange(n)
    m,s,z=x[rows,hi],x[rows,lo],x[rows,t]
    e,f=t-hi,t-lo
    good=(z>m)&(s>0)&(e>=2)&(f>=2)
    m,s,z,e,f,t,x=[u[good] for u in (m,s,z,e,f,t,x)]
    h=np.zeros((len(t),16))
    for c in range(7):
        nxt=np.maximum(h@W.T+x[:,c,None]*w,0)
        h=np.where((c<t)[:,None],nxt,h)
    base=h@W.T
    actual=(base+z[:,None]*w).clip(min=0)-base.clip(min=0)
    margin=U[e]-U[f]
    g=m-s
    # Successive terms sum to the event-minus-baseline change of margin.
    model=-tab[e]*weights*g[:,None]
    common=-s[:,None]*weights
    mismatch=-(base[:,C].clip(min=0)+model+common)
    still_on=(base[:,C]+z[:,None]*w[C]).clip(min=0)
    out=[np.sum(u*margin[:,C],1) for u in [model,common,mismatch,still_on]]
    other=np.delete(np.arange(16),C)
    out.append(np.sum(actual[:,other]*margin[:,other],1))
    y=np.sum(margin*actual,1)
    assert np.allclose(sum(out),y)
    # Diagnostic: exact same event and zero-input baseline after retaining
    # just M and S in their original positions. All other inputs are zero.
    def replay(second_age):
        carry=np.zeros_like(h)
        for age in range(7,0,-1):
            val=(age==e)*m+(age==second_age)*s
            carry=(carry@W.T+val[:,None]*w).clip(min=0)
        return carry@W.T
    base2=replay(f)
    def compare(b):
        return np.sum(margin[:,C]*((b-z[:,None]*weights).clip(min=0)-b.clip(min=0)),1)
    clipped=compare(-model-common)
    two=compare(base2[:,C])
    def change(base):
        return np.sum(margin*((base+z[:,None]*w).clip(min=0)-base.clip(min=0)),1)
    two_full=change(base2)
    # Average over all placements for S possible given t and e. The score
    # rows still refer to the original e,f, even when moving S elsewhere.
    mean_pos=two_full.copy()
    for shift in range(1,5):
        rank=(f-2-(f>e)+shift)%(t-2)
        fake=rank+2+(rank+2>=e)
        mean_pos+=np.where(shift<t-2,change(replay(fake)),0.)
    mean_pos /= t-2
    only_max=change(replay(0))
    basis=rays[10*e+f]*np.column_stack([s,g,z-m])
    # A literal cap ties the two highest scores. Check the error on the
    # margin at the zero-input baseline separately from the error in y.
    y0=(margin*base.clip(min=0)).sum(1)
    y02=(margin*base2.clip(min=0)).sum(1)
    return np.column_stack([e,f,g,y,*out,clipped,two,two_full,basis[:,1],basis.sum(1),
                            only_max,mean_pos,t,y0,y02])

def validate(seed):
    tab=pattern('4')
    rng=np.random.default_rng(seed)
    rays=corners()
    data=np.concatenate([draw_k(rng,100_000,tab,rays) for _ in range(20)])
    e,f,g,y=data[:,:4].T
    print('fresh k, seed',seed,'events',len(y))
    code=(e*10+f).astype(int)
    def bycell(z):
        return np.bincount(code,weights=z,minlength=100)[10*i+j]
    def fit(z):
        return bycell(z*g)/bycell(g*g)
    target=fit(y)
    print('n range',bycell(np.ones(len(y))).min(),bycell(np.ones(len(y))).max())
    quality('fresh fit vs saved',target,ka)
    quality('pred vs fresh',law(tab),target)
    print('terms: law, common S, threshold mismatch, comparator still on, noncomparators')
    parts=np.array([fit(z) for z in data[:,4:9].T])
    assert np.allclose(parts[0],law(tab))
    assert np.allclose(parts.sum(0),target)
    print('mean over 30 cells',parts.mean(1).round(4))
    print('mean over five rivals per age, rows e=2..7')
    print(parts.reshape(5,6,5).mean(2).T.round(3))
    print('RMS error after each term, k table and individual y (latter relative to sd)')
    for k in range(5):
        err=y-data[:,4:k+5].sum(1)
        print(k,rms(target-parts[:k+1].sum(0)).round(4),(rms(err)/y.std()).round(5))
    print('MSE / variance, variance left and mean residual for individual events')
    kt=np.zeros(100)
    kt[10*i+j]=target
    def metrics(label,p):
        print(label, np.round([np.mean((p-y)**2)/y.var(),(p-y).var()/y.var(),(y-p).mean()],6))
    metrics('pattern',data[:,4])
    metrics('fitted k',g*kt[code])
    for label,p in zip(['clipped law','two inputs comparators','two inputs all',
                        'unit gap alone','sum of rays','M alone','mean position'],data[:,9:16].T):
        quality(label,fit(p),target)
        metrics(label,p)
    use=data[:,16]>3
    print('t>3 only, count and normalized MSE for real vs averaged position',use.sum(),
          (np.mean((data[use][:,[11,15]]-y[use,None])**2,0)/y[use].var()).round(6))
    baseline,replay=data[:,17:].T
    for name,b,p in [('zero input',baseline,replay),('overtaking',baseline+y,replay+data[:,11])]:
        print('old M minus old S margin at',name,'mean, sd, rms to tie, rms to replay, corr,',
              'sign agreement, fraction negative',np.round([b.mean(),b.std(),rms(b),rms(b-p),
              np.corrcoef(b,p)[0,1],np.mean(np.sign(b)==np.sign(p)),np.mean(b<0)],4))

if __name__=='__main__':
    tables()
    validate(3030)
    validate(3031)
