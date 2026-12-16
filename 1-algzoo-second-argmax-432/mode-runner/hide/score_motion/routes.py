"""Check the 5 -> 0 prediction on fresh paired sequences.

Pilot 1614 suggested that 5 -> 0 is the most important single connection
at event+2 for suppressing the real boundary derivative after a new runner-up.
Test all 256. Also test a prediction for older events: allowing neuron 10
to pass the change exactly at age 6 restores the resting response to neuron 0.
"""
import numpy as np
from pairs import HERE, W, U, w, paired, gates, pass_event, propagate

def through_zero(g, late, open10=False):
    # Add one to the OUTPUT of 0 at event+2. Later gates are observed.
    v = np.zeros((len(late), 16))
    for c in range(11):
        on = g[:, c].copy()
        if open10:
            on[late+6 == c, 10] = True
        v = (v @ W.T) * on
        v[late+2 == c, 0] = 1
    return v @ U.T


def resting():
    # Unit pulse in neuron 0. Advance to the crossing, at age 3 to 7.
    v = np.eye(16)[0]
    for age in range(3,8):
        v = v @ W.T
        v[[4,5,9]] = 0
        print(age, ((U[9-age] - U[9]) @ v).round(6))


def summarize(g, late, early, prev, rival, both, carried):
    r = np.arange(len(g))
    if carried:
        g = pass_event(g, late)
    diff = U[rival-1]-U[9]
    slope = -(diff*g[:,10])@w
    assert np.min(slope)>0

    # Source change just before, and boundary gradient w.r.t. preactivations
    # just after, the selected recurrent multiplication.
    v = np.zeros_like(diff)
    source = np.empty_like(v)
    for c in range(9):
        v = (v @ W.T + (prev == c)[:,None]*w) * g[:,c]
        take = late+1 == c
        source[take] = v[take]
    a = diff / slope[:, None]
    dest = np.empty_like(a)
    for c in range(10, 1, -1):
        a *= g[:, c]
        take = late+2 == c
        dest[take] = a[take]
        a = a @ W

    total = ((source @ W.T)*dest).sum(1)
    forward = propagate(g,prev) @ U.T
    assert np.allclose(total,(forward[r,rival-1]-forward[:,9])/slope)
    gate = g[r,late+2,0]
    zero = through_zero(g,late)
    out = zero[r,rival-1]-zero[:,9]
    assert np.allclose(out*gate/slope, dest[:,0])
    delta = W[0,5]*source[:,5]*gate
    edge = delta*dest[:,0]
    via5 = source[:,5]*(dest@W[:,5])
    via0 = (source@W[0])*dest[:,0]
    omitted = total-edge
    opening = through_zero(g,late,True)
    gap = late-early
    age = 10-late
    metrics = np.column_stack([gap,age,both,gate,g[r,late+1,5],total,edge,omitted,
        abs(total),abs(omitted),via5,via0,abs(total-via0),abs(total-via5),
        abs(total)<abs(omitted),source[:,5],delta,out,opening[r,rival-1]-opening[:,9],
        zero[r,late-1]-zero[:,9],zero[r,early-1]-zero[:,9],slope,
        -forward[:,9]/slope,forward[r,rival-1]/slope,
        -delta*zero[:,9]/slope,delta*zero[r,rival-1]/slope,
        (source@W[0])*gate, abs(edge), abs(via5), abs(total-via5+edge),
        (forward[:,9]*forward[r,rival-1]>0),
        ((forward[:,9]-delta*zero[:,9])*(forward[r,rival-1]-delta*zero[r,rival-1])>0)])
    # For each W[i,j], sum (total - dest[i] W[i,j] source[j])^2 without
    # allocating the 256 terms for every sequence.
    squared = total@total - 2*W*((dest*total[:,None]).T@source) + W**2*((dest**2).T@(source**2))
    assert np.isclose(squared[0,5],omitted@omitted)
    return metrics, squared


def report(data, mat):
    print("count",len(data),"rms original",round(np.sqrt(np.mean(data[:,5]**2)),6))
    rms=np.sqrt(np.maximum(mat/len(data),0))
    ranking=np.argsort(-rms.ravel())
    print("held source->destination by remaining RMS",[(f"{j%16}->{j//16}",float(rms.flat[j].round(6))) for j in ranking[:5]])
    print("5->0",round(rms[0,5],6),"rank",int(np.flatnonzero(ranking==5)[0])+1)
    print("n, gap age paired on0 on5 total edge rest abs_total abs_rest via5 via0 abs_without0 abs_without5 helps5to0 "
          "dh5 edge_input output_from0 output_open10 later_from0 earlier_from0 slope "
          "next rival edge_next edge_rival dh0 abs_edge abs_via5 abs_without_other_5 together together_without_edge")
    def show(title, m):
        z=data[m]
        print(title,len(z), *[f"{v:.6f}" for v in z.mean(0)])
    show("all",data[:,0]>0)
    show("matched",data[:,2]>0)
    for e in range(1,7):
        show("gap"+str(e),data[:,0]==e)
    for age in range(3,8):
        show("age"+str(age),data[:,1]==age)
    keep=data[:,0]>=2
    show("gap2+",keep)
    show("age3-5",data[:,1]<=5)
    show("age6-7",data[:,1]>=6)


def run(seed, batches=10):
    rng=np.random.default_rng(seed)
    records = {(name,mode):[] for name in ["new runner-up","overtaking"] for mode in ["real","carried"]}
    counts=np.zeros(4,dtype=int)
    for _ in range(batches):
        x,y,early,late,prev=paired(rng,100_000)
        okx,gx,_=gates(x,early,late,prev,late)
        oky,gy,_=gates(y,early,late,prev,early)
        both=okx&oky
        counts += [len(x),okx.sum(),oky.sum(),both.sum()]
        for name,g,rival,ok in [("new runner-up",gx,late,okx),("overtaking",gy,early,oky)]:
            for mode in ["real","carried"]:
                records[name,mode].append(summarize(g[ok],late[ok],early[ok],prev[ok],rival[ok],both[ok],mode=="carried"))
    print("seed",seed,"eligible, retained N, retained O, matched",counts)
    for (name,mode), entries in records.items():
        print(name,mode)
        arr,mat=zip(*entries)
        report(np.concatenate(arr),np.sum(mat,axis=0))

if __name__=="__main__":
    from contextlib import redirect_stdout
    with (HERE/"routes.txt").open("w",encoding="utf-8") as stream, redirect_stdout(stream):
        print("W[0,5]",W[0,5],"resting output by age")
        resting()
        for seed in [1701,1702]:
            run(seed)
