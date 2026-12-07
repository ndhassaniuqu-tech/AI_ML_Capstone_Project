# BBO Capstone - Neural network hyperparameter experiment
# -------------------------------------------------------
# Question: how do NN hyperparameters change accuracy and stability
# when we only have a handful of data points (like the BBO challenge)?
#
# Method:
#   - Use the Stage 1 test function (rescaled to [0, 1]), so the true surface is known
#   - Take 13 noisy points (8 different random samples)
#   - Train a NN 4 times per sample with different starting weights
#   - Change ONE hyperparameter at a time from a baseline
#   - Measure:
#       R2 on the whole true surface (1 = perfect, 0 = as good as predicting the mean)
#       "seed sd": how much R2 changes between starting weights (stability)
#       "converged": % of trainings that finished before the iteration limit
#   - Finally repeat a few settings with 40 and 100 points
#
# To run (from the repository folder):  python stage2/nn_hyperparameter_experiment.py   (about 1-2 minutes)

import numpy as np, warnings
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
# The Stage 1 test function, with inputs scaled to [0, 1]
def f(U):
    U=np.atleast_2d(U); x,y=20*U[:,0],20*U[:,1]
    return (0.12*np.sin(0.9*x)*np.cos(0.7*y)+0.30*np.exp(-((x-17)**2+(y-16)**2)/8)
            +0.22*np.exp(-((x-4)**2+(y-14)**2)/6)-0.35*np.exp(-((x-11)**2+(y-7)**2)/10))
# Test grid: 2,500 points covering the whole space
g=np.linspace(0,1,50); gx,gy=np.meshgrid(g,g); T=np.column_stack([gx.ravel(),gy.ravel()]); Ty=f(T)
# Baseline settings - each test below changes one of these
base=dict(hidden_layer_sizes=(32,32),activation="relu",solver="lbfgs",alpha=0.01,max_iter=3000)
def run(n_points, **chg):
    p={**base,**chg}; r2=[]; spread=[]; conv=[]
    for s in range(8):                       # 8 different data samples
        rng=np.random.default_rng(s); X=rng.uniform(0,1,(n_points,2)); y=f(X)+rng.normal(0,.02,n_points)
        m,sd=y.mean(),y.std()
        preds=[]
        for init in range(4):               # 4 weight initialisations
            net=MLPRegressor(random_state=init,**p).fit(X,(y-m)/sd)
            preds.append(net.predict(T)*sd+m); conv.append(net.n_iter_<p["max_iter"])
        preds=np.array(preds)
        r2.append(np.mean([r2_score(Ty,q) for q in preds])); spread.append(np.std([r2_score(Ty,q) for q in preds]))
    return np.mean(r2), np.mean(spread), np.mean(conv)
# Each test: (name, the hyperparameter we change)
tests=[("baseline (32,32) relu lbfgs a=0.01",{}),
 ("alpha 0.0001",{"alpha":1e-4}),("alpha 1",{"alpha":1.0}),("alpha 10",{"alpha":10.0}),
 ("hidden (8,)",{"hidden_layer_sizes":(8,)}),("hidden (128,128)",{"hidden_layer_sizes":(128,128)}),
 ("activation tanh",{"activation":"tanh"}),
 ("adam lr 0.001, 200 iters",{"solver":"adam","learning_rate_init":1e-3,"max_iter":200}),
 ("adam lr 0.01, 200 iters",{"solver":"adam","learning_rate_init":1e-2,"max_iter":200}),
 ("adam lr 0.01, 2000 iters",{"solver":"adam","learning_rate_init":1e-2,"max_iter":2000}),
 ("adam lr 0.5, 2000 iters",{"solver":"adam","learning_rate_init":0.5,"max_iter":2000}),
]
print(f"{'setting':36s} {'R2(13pts)':>9s} {'seed sd':>8s} {'converged':>9s}")
for name,c in tests:
    r,s,cv=run(13,**c); print(f"{name:36s} {r:+9.2f} {s:8.2f} {cv:9.0%}")
print()
# Does the best setting change when we have more data?
for n in (13,40,100):
    for name,c in [("baseline",{}),("alpha 1",{"alpha":1.0}),("tanh, alpha 1",{"activation":"tanh","alpha":1.0})]:
        r,s,cv=run(n,**c); print(f"n={n:3d} {name:16s} R2 {r:+.2f}  seed sd {s:.2f}")
