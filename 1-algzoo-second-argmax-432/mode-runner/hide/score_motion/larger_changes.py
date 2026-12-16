"""Change just the previous runner-up and test actual answers.

Fresh generation with left-aligned prefixes. No selection on the model's
output. Predict more false rejections above S when holding the 5->0 message
after a new runner-up and much less change after overtaking. Check 10->0,
the next strongest link in the pilot. Each pair gets the same probe.
"""
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np
HERE=Path(__file__).resolve().parent
with np.load(HERE.parents[3]/"reverse-engineered-networks/1-algzoo-second-argmax-432/code/m16_10_weights.npz") as params:
    W=params["W_hh"].astype(float)
    w=params["W_ih"].astype(float).ravel()
    U=params["W_out"].astype(float)


def draw(rng,n,dist):
    length=rng.integers(3,11,n)
    x=rng.normal(size=(n,10)) if dist=="normal" else rng.uniform(-1,1,(n,10))
    c=np.arange(10)
    x[c>=length[:,None]]=-np.inf
    i,j=np.argsort(x,axis=1)[:,-2:].T
    early,late=np.minimum(i,j),np.maximum(i,j)
    previous=np.argsort(np.where(c<late[:,None],x,-np.inf),axis=1)[:,-2]
    keep=(length<10)&(late<=length-3)&(late>=2)&(x[np.arange(n),previous]>0)
    x,length,i,j,early,late,previous=[z[keep] for z in (x,length,i,j,early,late,previous)]
    r=np.arange(len(x))
    m,s,old=x[r,j],x[r,i],x[r,previous]
    x[r,early],x[r,late]=m,s
    y=x.copy()
    y[r,early],y[r,late]=s,m
    change=(s-old)/2
    size=np.minimum(s-old,m-s)
    test=s+rng.uniform(-0.2,0.2,len(x))*size
    assert ((old+change<test)&(test<m)).all()
    return x,y,length,early,late,previous,change,s,test


def states(x,length,late,original=None,source=None):
    h=np.zeros((len(x),16))
    saved=np.empty_like(h)
    for c in range(9):
        z=h@W.T+np.where(c<length,x[:,c],0)[:,None]*w
        if original is not None:
            at=late+2==c
            # Recompute only the receiving neuron's input using the baseline
            # value of the source. Its ReLU and all later ReLUs run normally.
            mixed=h[at].copy()
            mixed[:,source]=original[at,source]
            z[at,0]=mixed@W[0]+x[at,c]*w[0]
        h=np.where((c<length)[:,None],np.maximum(z,0),h)
        saved[c==late+1]=h[c==late+1]
    return h,saved


def answers(x,length,late,prev,change,s,test,runner):
    base,saved=states(x,length,late)
    other=x.copy()
    r=np.arange(len(x))
    other[r,prev]+=change
    assert (np.argsort(other,axis=1)[:,-2]==runner).all()
    correct=np.where(test>s,9,9-(length-runner))
    def answer(h):
        return (np.maximum(h@W.T+test[:,None]*w,0)@U.T).argmax(1)
    a=answer(base)
    b=answer(states(other,length,late)[0])
    c=answer(states(other,length,late,saved,5)[0])
    d=answer(states(other,length,late,saved,10)[0])
    return np.column_stack([test>s,a==correct,b==correct,c==correct,d==correct,
        b!=a,c!=a,c!=b,d!=b,b==9,c==9,(b==correct)&(c!=correct),(b!=correct)&(c==correct)])


def run(seed,dist):
    rng=np.random.default_rng(seed)
    results=[[],[]]
    for _ in range(10):
        x,y,length,early,late,prev,change,s,test=draw(rng,100_000,dist)
        for i,(history,runner) in enumerate([(x,late),(y,early)]):
            results[i].append(answers(history,length,late,prev,change,s,test,runner))
    print(seed,dist)
    print("n above correct(base, raised, held5, held10), changes(base-raised, base-held5, raised-held5, raised-held10), "
          "next wins (raised,held5), lost,gained")
    for name,parts in zip(["new runner-up","overtaking"],results):
        z=np.concatenate(parts)
        print(name)
        for sub in [z,z[z[:,0]],z[~z[:,0]]]:
            print(len(sub),*[f"{v:.6f}" for v in sub.mean(0)])
        effect=(z[:,2].astype(int)-z[:,3]).astype(float)
        print("paired difference, standard error",effect.mean(),effect.std(ddof=1)/np.sqrt(len(z)))

if __name__=="__main__":
    with (HERE/"larger_changes.txt").open("w",encoding="utf-8") as stream, redirect_stdout(stream):
        run(1703,"normal")
        run(1704,"uniform")
