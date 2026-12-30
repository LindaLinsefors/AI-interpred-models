"""Before testing, expect heights to distinguish themselves from
random sharing with no pooled rows and a smaller advantage with C alone.
Compare a history-preserving split of the same histogram at each step
with scrambling, and a division among many streams of similar sizes."""
from lyra_live import np,live,run,U,C,P,layers
from lyra_shared import simulate

def compare(seed):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((5000,10))
    ref=run(x)
    answer=(ref@U.T).argmax(1)
    true=x.argsort(1)[:,-2]
    base=layers(x)
    permutation=rng.random((len(x),10,10)).argsort(1)
    shuffled=base.copy()
    shuffled[:,:-1]=np.take_along_axis(base[:,:-1],permutation,axis=1)
    dense=base.copy()
    weights=rng.exponential(size=(len(x),10,10))
    dense[:,:-1]=x[:,None,:].clip(min=0)*weights/weights.sum(1,keepdims=True)
    sparse=base.copy()
    sparse[:,:-1]=x[:,None,:].clip(min=0)*np.eye(10)
    print('seed',seed,'accuracy, agreement, RMS relative state error')
    for g in [[],C,C+[5],C+P]:
        print('shared',g)
        for scheme,inp in [('height',base),('shuffled',shuffled),('sparse',sparse),('random',dense)]:
            assert np.allclose(inp.sum(1),x)
            h=simulate(inp,g)
            if scheme=='height':
                assert np.allclose(h[:250],live(x[:250],g)[-1])
            pred=(h@U.T).argmax(1)
            print(scheme,np.round([(pred==true).mean(),(pred==answer).mean(),np.linalg.norm(h-ref)/np.linalg.norm(ref)],4))
if __name__=='__main__':
    compare(3076)
    compare(3077)
