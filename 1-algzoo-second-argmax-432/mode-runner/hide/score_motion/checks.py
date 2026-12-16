"""Directly rerun perturbed sequences. Also solve the worked example
on every ReLU interval so a second change of winner cannot be missed."""
from contextlib import redirect_stdout
import numpy as np
from larger_changes import HERE, W, w, U, states
from pairs import gates, paired
from routes import summarize


def example():
    for first, last in [(1.6,1.),(1.,1.6)]:
        print("early and late",first,last)
        length, event = np.array([9]), np.array([6])
        for old,hold in [(0.4,False),(0.7,False),(0.7,True)]:
            x=np.array([[0,0,0,old,first,0,last,0,0]])
            h,saved=states(x,length,event,base if hold else None,5)
            if old==0.4:
                base=saved
            z=h[0]@W.T
            knots=-z[w!=0]/w[w!=0]
            edges=np.unique(np.r_[.5,knots[(knots>.5)&(knots<1.3)],1.3])
            def winner(q):
                return np.argmax(U@np.maximum(z+w*q,0))
            rival=6 if first>last else 4
            assert winner(.5)==rival and winner(1.3)==9
            roots=[]
            for lo,hi in zip(edges,edges[1:]):
                on=z+w*(lo+hi)/2>0
                scores=(U*on)@z
                slopes=(U*on)@w
                # Intersect the half-lines where entry 9 beats every rival.
                for val,slope in zip(scores[9]-scores[:9],slopes[9]-slopes[:9]):
                    if slope>0:
                        lo=max(lo,-val/slope)
                    elif slope<0:
                        hi=min(hi,-val/slope)
                    elif val<0:
                        hi=-np.inf
                if hi>lo:
                    roots.append((lo,hi))
            assert all(a[1]==b[0] for a,b in zip(roots,roots[1:]))
            cross=roots[0][0]
            assert winner(cross-1e-7)==rival and winner(cross+1e-7)==9
            print("old, hold, h5, h0, boundary, winner at 1.05",old,hold,
                  *np.round([saved[0,5],h[0,0],cross],7),winner(1.05))


def direct(x,late,prev,old,eps,carry,hold):
    # Rerun the perturbed calculation using actual activations.
    # At the event the carried case passes non-pulse preactivation changes.
    h=np.zeros((len(x),16))
    base=h.copy()
    ordinary=[j for j in range(16) if j not in [4,5,9]]
    for c,val in enumerate(x.T):
        z=base@W.T+val[:,None]*w
        new=h@W.T+(val+eps*(prev==c))[:,None]*w
        if hold:
            at=late+2==c
            swapped=h[at].copy()
            swapped[:,5]=base[at,5]
            new[at,0]=swapped@W[0]+val[at]*w[0]
        base=z.clip(min=0)
        h=new.clip(min=0)
        if carry:
            i=np.ix_(late==c,ordinary)
            h[i]=base[i]+new[i]-z[i]
    # Re-bisect the actual winner near the original crossing.
    lo=old-1.e-4
    hi=old+1.e-4
    z=h@W.T
    for _ in range(36):
        mid=(lo+hi)*.5
        new=((z+mid[:,None]*w).clip(min=0)@U.T).argmax(1)==9
        lo,hi=np.where(new,lo,mid),np.where(new,mid,hi)
    return ((lo+hi)*.5-old)/eps


def verify():
    x,y,early,late,prev=paired(np.random.default_rng(1705),65_000)
    for seq,rival in [(x,late),(y,early)]:
        ok,g,xstar=gates(seq,early,late,prev,rival)
        inp=[a[ok] for a in (g,late,early,prev,rival,ok)]
        for carry in [False,True]:
            data,_=summarize(*inp,carry)
            for hold in [False,True]:
                est=direct(seq[ok],late[ok],prev[ok],xstar[ok],1e-8,carry,hold)
                error=abs(est-data[:,7 if hold else 5])
                print("N" if seq is x else "O", "carry",carry,"hold",hold,
                      len(error),"within 1e-4",sum(error<1e-4),"worst",error.max())
                assert (error<1e-4).mean()>.999

if __name__=="__main__":
    with (HERE/"checks.txt").open("w",encoding="utf-8") as stream, redirect_stdout(stream):
        example()
        verify()
