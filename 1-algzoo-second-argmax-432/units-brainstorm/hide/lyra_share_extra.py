"""Runner expects 4 and 5 to account for most of the gain, Juniper expects
making 0 linear in every height to yield the maximum. Compare on the same
two samples as lyra_live. Include old positive leaders separately.
"""
from lyra_shared import np, layers, simulate, run, U

def check(seed):
    x=np.random.default_rng(seed).standard_normal((16000,10))
    m,s=np.argsort(-x,axis=1)[:,:2].T
    quiet=(np.maximum(m,s)<8)&(x[np.arange(len(x)),s]>0)
    parts=layers(x)
    net=(run(x)@U.T).argmax(1)
    print('seed, n quiet',seed,quiet.sum())
    print('extra shared, linear 0, network agreement, names M, names S, names M when quiet, names S when quiet')
    for added in [[],[4],[5],[9],[4,5],[4,9],[5,9],[4,5,9]]:
        for linear in ([False,True] if added in [[5],[4,5,9]] else [False]):
            h=simulate(parts,[1,6,7,8]+added,linear_zero=linear)
            y=(h@U.T).argmax(1)
            print(added,linear,np.round([(y==net).mean(),(y==m).mean(),(y==s).mean(),(y==m)[quiet].mean(),(y==s)[quiet].mean()],5))

if __name__=='__main__':
    for seed in (3074,3075):
        check(seed)
