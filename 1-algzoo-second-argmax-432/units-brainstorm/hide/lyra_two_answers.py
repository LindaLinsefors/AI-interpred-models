"""Test whether the excess over second place carries the answer after
an overtaking separately from the answer now. Exploratory seed 3021
(nine inputs) suggested it does for swaps of the top two. Fresh seeds,
uniform inputs, one more step, nonnegative control, and a third position.
"""
from lyra_excess import np,state,predict,w,W,U,rms
from lyra_exchange import mode

def trial(seed,dist,length):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(100_000,length)) if dist=='normal' else rng.uniform(-1,1,(100_000,length))
    j,i=x.argsort(1)[:,-2:].T
    ok=(x[np.arange(len(x)),j]>0)&(i<=length-3)&(j<=length-3)
    x,i,j=[z[ok] for z in (x,i,j)]
    n=len(x)
    r=np.arange(n)
    m,s=x[r,i,None],x[r,j,None]
    g=m-s
    y=x.copy()
    y[r,i],y[r,j]=s[:,0],m[:,0]
    tie=x.copy()
    tie[r,i]=s[:,0]
    h,swapped,base=map(state,(x,y,tie))
    pulse=state(np.eye(length))
    # Same p as iterating max(0,W p) on the positive part of w.
    p=w.clip(min=0)
    for a in range(length):
        assert np.allclose(pulse[length-1-a],p)
        p=(W@p).clip(min=0)
    prob=rng.random((n,length-2))
    prob[r,i]=prob[r,j]=-1
    k=prob.argmax(1)
    shift=g*(pulse[j]-pulse[i])
    edit=h+shift
    nonneg=edit.min(1)>=0
    print("seed dist prefix n",seed,dist,length,n)
    print("already nonnegative",nonneg.sum())
    print("label n negative now_j high_j both_j now_i high_i both_i low_j mid_new high_k now_j_and_high_k"
          " change_now change_high current_base_and_high_swapped")
    def answers(z):
        # Column 9 means newest regardless of prefix length. Convert back
        # to the original time index. The current answer uses a shorter prefix.
        now=(z@U.T).argmax(1)-(10-length)
        high=predict(z,1.25*m)-(9-length)
        return now,high
    original,usual=answers(h)
    _,destination=answers(swapped)
    def report(label,z,mask=slice(None)):
        now,high=answers(z)
        low=predict(z,.1*s)-(9-length)
        mid=predict(z,(m+s)/2)
        results=[z.min(1)<0,now==j,high==j,(now==j)&(high==j),now==i,high==i,(now==i)&(high==i),
                 low==j,mid==9,high==k,(now==j)&(high==k),now!=original,high!=usual,
                 (now==original)&(high==destination)]
        print(label,len(now[mask]),*[f'{v[mask].mean():.6f}' for v in results])
    for label,z in [('base',h),('swapped',swapped),('shift',edit),('clip',edit.clip(min=0)),
                    ('opposite',swapped-shift),('subtract_only',h-g*pulse[i]),
                    ('half_shift',h+.5*shift),('third_position',h+g*(pulse[k]-pulse[i])),
                    ('true_tie',base),('tie_plus_max',base+g*pulse[i])]:
        report(label,z)
    report('no_negatives',edit,nonneg)
    report('no_negatives_base',h,nonneg)
    report('third_gap_over_40pct',h+g*(pulse[k]-pulse[i]),g[:,0]>.4*m[:,0])
    report('small_gap',edit,g[:,0]<.1*m[:,0])
    report('large_gap',edit,g[:,0]>.4*m[:,0])
    # Does the exchange generalise the older clock interventions?
    clock=shift@mode(['clock'])
    tape=shift@mode(['h2','alt','short','h3'])
    rest=shift-clock
    report('clock_only',h+clock)
    report('clock_clip',(h+clock).clip(min=0))
    report('except_clock',h+rest)
    report('except_tape',edit-tape)
    report('clock_tape',h+clock+tape)
    report('exact_swap_clock',h+(swapped-h)@mode(['clock']))
    # Compare changes in raw score vectors with the true role swap.
    def layers(z):
        return (z@W.T+1.25*m*w).clip(min=0)
    for a,b,c in [(h,swapped,edit),(layers(h),layers(swapped),layers(edit))]:
        read=(U-U.mean(0)).T
        print("relative RMS mismatch from real swap, state and centered scores",
              rms(c-b)/rms(a-b),rms((c-b)@read)/rms((a-b)@read))
    if length==8:
        print("after waiting: n, fraction j before and after high, both, still both if also requiring original j now")
        for z in [h,edit,edit.clip(min=0)]:
            now,_=answers(z)
            wait=(z@W.T+.1*s*w).clip(min=0)
            low=(wait@U.T).argmax(1)-1
            high=predict(wait,1.25*m)
            print(n,*np.round([(low==j).mean(),(high==j).mean(),((low==j)&(high==j)).mean(),
                              ((low==j)&(high==j)&(now==j)).mean()],6))

if __name__=='__main__':
    trial(3022,'normal',9)
    trial(3023,'uniform',9)
    trial(3024,'normal',8)
