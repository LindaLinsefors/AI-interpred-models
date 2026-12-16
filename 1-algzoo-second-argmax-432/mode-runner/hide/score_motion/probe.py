"""Explore what controls the size of the neuron 5 term."""
import numpy as np
from pairs import W, U, w, N, matched, pass_event, propagate
def pieces(g, prev, late, rival):
    r = np.arange(len(g))
    diff = U[9]-U[rival-1]
    d = (diff*g[:,-1])@w
    assert (d>0).all()
    a = diff / d[:,None]  # gradient of minus boundary
    k = np.empty(len(g))
    out = np.empty_like(a)
    for c in range(10,1,-1):
        a = (a*g[:,c])@W
        i = late+1==c-1
        out[i]=a[i]
        k[i]=a[i,5]
    v = np.zeros_like(a)
    read = np.empty_like(a)
    for c in range(10):
        v = (v@W.T + (prev==c)[:,None]*w)*g[:,c]
        i = late==c
        read[i]=v[i]
    gain = (read@W[5])*g[r,late+1,5]
    total = -np.sum(out*g[r,late+1]*(read@W.T),1)
    path = -gain*k
    assert np.allclose(total, -(propagate(g,prev)*diff).sum(1)/d)
    return total, path, gain, -k, read, out, d

def stats(vals,mask):
    return [np.round(t[mask].mean(),3) for t in vals]
if __name__=="__main__":
    (x,y,early,late,prev,ga,gb,xa,xb), counts=matched(np.random.default_rng(1614),400_000)
    for g,rival in [(ga,late),(gb,early)]:
        for name,mask in [("carried",pass_event(g,late)),("real",g)]:
            full, path, gain, k, read, out,d=pieces(mask,prev,late,rival)
            vals=[full,full-path,path,abs(full),abs(full-path),abs(path),gain,k,d, (abs(full)<abs(full-path))]
            print(name,"full, rest, via, |full|, |rest|, |via|, gain, k, slope, helps")
            for gap in range(7):
                m=late-early==gap if gap else late>0
                print(gap, ' '.join(map(str,stats(vals,m))))
            print("by age")
            for age in range(2,7):
                m=9-late==age
                print(age, ' '.join(map(str,stats(vals,m))))
            print("on",g[np.arange(len(g)),late+1,5].mean())
            print("input terms, means",(read*W[5]).mean(0).round(2))
            print("gain sd",gain.std(),"k sd", k.std())
            # fixed n5 at event+1, linear propagation after
            hv = np.eye(16)[5]
            for age in range(2,7):
                hv = hv @ W.T
                hv[[4,5,9]] = 0
                # t-E = age here, now propagate through crossing as normal
                idx = 9-late==age
                coeff = ((U[rival[idx]-1]-U[9])*g[idx,-1])@(hv@W.T)/d[idx]
                print(age,"last pattern",coeff.mean().round(3),"mae",abs(k[idx]-coeff).mean().round(3),
                      "resting",round((U[8-age]-U[9])[N]@(hv@W.T)[N],2))
