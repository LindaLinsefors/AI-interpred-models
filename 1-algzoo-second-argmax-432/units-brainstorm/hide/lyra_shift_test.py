"""Independent check of round2_runner section 6b. Compare all 1287 blocks,
then change the writing pattern and test the pulse on actual trajectories."""
from pathlib import Path
import itertools
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
with np.load(ROOT/'reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz') as p:
    w,W,U=[p[k].astype(float).squeeze() for k in ['W_ih','W_hh','W_out']]
U=U[::-1]
N=np.delete(np.arange(16),[4,5,9])
R=np.r_[0,3,10:16]
C=[1,6,7,8]
G=np.array(list(itertools.combinations(N,8)))
idx=np.flatnonzero((G==R).all(1)).item()
age=np.arange(2,10)
mask=np.eye(10)[age]
target=mask-.1
def trajectory(groups):
    # For each group, a linear map from a pattern on it to the scores at each age.
    A=W[groups[:,:,None],groups[:,None,:]]
    V=U.T[groups].transpose(0,2,1)
    seq=[V]
    for _ in range(7):
        seq.append(seq[-1]@A)
    return A,np.stack(seq,axis=1)
def read(m,v):
    return np.einsum('ntij,nj->nti',m,v)
def metrics(s):
    z=s-s.mean(axis=2,keepdims=True)
    peak=(z*mask).sum(2)
    gap=peak-np.where(mask,-np.inf,z).max(2)
    norm=np.linalg.norm(z,axis=2)
    # Cosine with one target trajectory, one scale for the entire time range.
    cos=peak.sum(1)/(np.linalg.norm(norm,axis=1)*np.linalg.norm(target))
    each=peak/(norm*np.sqrt(.9))
    return np.c_[(gap>0).sum(1),cos,each.mean(1),each.min(1),gap.min(1),
                 (gap/norm).min(1)]
def summarize(tag,m,k):
    print(tag,len(m),'# all 8',sum(m[:,0]==8))
    print('wins, joint cosine, mean cosine, worst cosine, min gap, min normalized gap')
    print('actual',k.round(4))
    print('median',np.median(m,0).round(4),'max',m.max(0).round(4))
    print('strictly better',(m>k+1e-9).sum(0))
def groups():
    A,m=trajectory(G)
    v=W[G,5]
    s=read(m,v)
    print('R-only scores from neuron 5 over eight steps',s[idx].round(3))
    print('eigenvalues of R',np.linalg.eigvals(A[idx]).round(4))
    vals=abs(np.linalg.eigvals(A)).min(1)
    print('min eigenmodulus of R',vals[idx],'strictly better',sum(vals>vals[idx]),'runner-up',np.sort(vals)[-2])
    c=W[np.ix_(C,C)]
    print('CC evals',np.linalg.eigvals(c),'CC on ones',c.sum(1),
          'equal threshold test',(c@w[C])/w[C])
    print('trace past last valid step. age, norm in R, centered score norm, winning age, peak')
    h=v[idx].copy()
    for t in range(2,13):
        u=U[:,R]@h
        print(t,round(np.linalg.norm(h),3),round(np.linalg.norm(u-u.mean()),3),u.argmax(),round(u.max(),3))
        h=A[idx]@h
    stats=metrics(s)
    summarize('groups, neuron 5 writes',stats,stats[idx])
    print('groups with eight correct peaks',G[stats[:,0]==8])
    for k in np.argsort(-stats[:,1])[:5]:
        print(G[k],stats[k].round(4))
    # Give every group, including R, the pattern maximizing joint cosine.
    # Least squares projects the target onto attainable trajectories.
    T=(m-m.mean(2,keepdims=True)).reshape(-1,80,8)
    best=np.linalg.pinv(T)@target.ravel()
    opt=metrics(read(m,best))
    summarize('groups, best writer for each',opt,opt[idx])
    print('optimal cosine > real R with 5',sum(opt[:,1]>stats[idx,1]))
    print('optimal negative-only count among R coordinates',sum(best[idx]<0))
    print('optimal R writer vs 5 cosine',np.dot(best[idx],v[idx])/np.linalg.norm(best[idx])/np.linalg.norm(v[idx]))
    for k in np.argsort(-opt[:,1])[:3]:
        print(G[k],opt[k].round(4))
    # Preserve all eight weights, including their signs and length.
    perm=np.array(list(itertools.permutations(v[idx])))
    fixed=m[[idx]]
    def probe(pattern):
        return metrics(read(fixed,pattern))
    summarize('all permutations',probe(perm),stats[idx])
    rng=np.random.default_rng(3033)
    rand=rng.standard_normal((40000,8))
    rand*=np.linalg.norm(v[idx])/np.linalg.norm(rand,axis=1,keepdims=True)
    summarize('isotropic',probe(rand),stats[idx])
    summarize('negative only',probe(-abs(rand)),stats[idx])
    print('other writers. neuron, scores')
    for j in np.setdiff1d(np.arange(16),R):
        print(j,probe(W[R,j][None])[0].round(4))
    print('linear control, all 13 ordinary neurons',metrics(read(trajectory(N[None])[1],W[N,5][None])).round(4))
    # Independent of the writer, compare Juniper's old-score coordinates
    # for each possible choice of eight neurons.
    q=m[:,0,2:]
    cond=np.linalg.cond(q)
    T=q@A@np.linalg.inv(q)
    expected=np.eye(8,k=-1)
    print('old-score coordinates',T[idx].round(3))
    print('5 reads',np.round(W[5,R]@np.linalg.inv(q[idx]),4))
    print('condition number and number as good',cond[idx],sum(cond<=cond[idx]))
    print('group errors from ideal shift, R, next best, median, number better overall and among groups as well conditioned')
    for diff in [T-expected,(T-expected)[:,:,:7],(T-expected)[:,1:]]:
        err=np.linalg.norm(diff,axis=(1,2))
        print(err[idx],np.delete(err,idx).min(),np.median(err),sum(err<err[idx]),
              sum((cond<=cond[idx])&(err<err[idx])))

def natural(seed):
    # All inputs that finish in first or second place, conditioning on
    # neuron 5 being on one step later. Differentiate w.r.t. that activity.
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((50000,10))
    h=np.zeros((len(x),11,16))
    for t in range(10):
        h[:,t+1,:]=(h[:,t,:]@W.T+x[:,t,None]*w).clip(min=0)
    ranks=(-x).argsort(1)[:,:2]
    print('seed',seed,'Input rank when written -> final rank. Ages 2..9.')
    print('n, 5 active, 0 open at age 2 given 5 active; then by path: fraction peaking on own entry, median lead, peaking given 0 open')
    for final_rank in range(2):
        ar=np.arange(len(x))
        j=ranks[:,final_rank]
        record=j==np.where(np.arange(10)<=j[:,None],x,-np.inf).argmax(1)
        for first in ([True] if final_rank==0 else [True,False]):
            use=(record==first)&(j<8)
            chosen=use&(h[ar,np.minimum(j+2,10),5]>0)
            row=ar[chosen]
            t=j[chosen]
            door=h[row,t+3,0]>0
            print('rank',1 if first else 2,'->',final_rank+1,use.sum(),len(row),door.mean().round(4))
            for tag,g in [('R',R),('all 13',N),('full',np.arange(16))]:
                # Row t+1 of h contains the state after input t.
                u=W[g,5]*(h[row,t+3][:,g]>0)
                A=W[np.ix_(g,g)]
                for delay in range(3,10):
                    active=t+delay<10
                    mask=h[row[active],t[active]+delay+1][:,g]>0
                    u[active]=(u[active]@A.T)*mask
                s=u@U[:,g].T
                own=s[np.arange(len(t)),9-t]
                s[np.arange(len(t)),9-t]=-np.inf
                lead=own-s.max(1)
                print(tag,np.round([(lead>0).mean(),np.median(lead),(lead[door]>0).mean()],4))
                if tag=='full':
                    # Spot check a sample of the derivatives with a finite change.
                    for start in np.unique(t):
                        test=np.flatnonzero(t==start)[:10]
                        b=h[row[test],start+2].copy()
                        b[:,5]+=1e-7
                        for q in range(start+2,10):
                            b=(b@W.T+x[row[test],q,None]*w).clip(min=0)
                        assert np.max(abs((b-h[row[test],10])/1e-7-u[test]))<1e-4
if __name__=='__main__':
    groups()
    natural(3034)
    natural(3035)
