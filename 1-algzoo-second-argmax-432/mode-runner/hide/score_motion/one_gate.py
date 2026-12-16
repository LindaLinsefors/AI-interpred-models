"""Predict the score difference caused by a unit added to neuron 0.
Only the age and one observed gate enter the prediction. Test on fresh pairs.
"""
from contextlib import redirect_stdout
import numpy as np
from pairs import HERE, W, U, w, paired, gates
from routes import through_zero


def lookup():
    # Column impulse. Pulses are absent after age 2. The two columns
    # differ only in whether 10 passes its input at event age 6.
    v=np.eye(16)[:,[0,0]]
    table=np.zeros((8,2))
    for age in range(3,8):
        v=W@v
        v[[4,5,9],:]=0
        if age==6:
            v[10,0]=0
        table[age]=(U[9-age]-U[9])@v
    return table


def measure(rng,table):
    x,_,early,late,prev=paired(rng,100_000)
    keep,g,_=gates(x,early,late,prev,late)
    g,late,prev=g[keep],late[keep],prev[keep]
    r=np.arange(len(late))
    age=10-late
    on=(age<6)|g[r,np.minimum(late+6,10),10]
    pred=table[age,on.astype(int)]
    simple=table[age,1]
    z=through_zero(g,late)
    exact=z[r,late-1]-z[:,9]
    # Predict the entire 5->0 contribution using the observed upstream
    # response, gate of 0 and boundary slope.
    dh=np.zeros((len(g),16))
    gain=np.zeros(len(g))
    for c in range(9):
        dh=(dh@W.T+(prev==c)[:,None]*w)*g[:,c]
        k=c==late+1
        gain[k]=dh[k,5]
    slope=((U[9]-U[late-1])*g[:,10])@w
    first=gain*W[0,5]*g[r,late+2,0]/slope
    return np.column_stack([age,on,exact,simple,pred,abs(simple-exact),abs(pred-exact),
                            abs(exact*first),abs((pred-exact)*first),abs((simple-exact)*first)])


def run(seed):
    rng=np.random.default_rng(seed)
    table=lookup()
    print("seed",seed,"age at test, 10 off at age six, 10 on")
    for age in range(3,8):
        print(age,*table[age])
    z=np.concatenate([measure(rng,table) for _ in range(10)])
    print("n age pass exact resting one_gate mae_resting mae_one_gate abs_edge mae_edge mae_resting_edge")
    for sub in [z,*(z[z[:,0]==j] for j in range(3,8)),z[z[:,0]>=6]]:
        print(len(sub),*[f"{v:.6f}" for v in sub.mean(0)])
    for a in [6,7]:
        for gate in [0,1]:
            sub=z[(z[:,0]==a)&(z[:,1]==gate)]
            print("age",a,"gate",gate,"n",len(sub),"observed mean",sub[:,2].mean())

if __name__=="__main__":
    with (HERE/"one_gate.txt").open("w",encoding="utf-8") as stream, redirect_stdout(stream):
        run(1706)
