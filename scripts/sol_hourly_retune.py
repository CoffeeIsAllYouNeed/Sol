import sys,json,time
import torch
import optuna
import numpy as np,pandas as pd
from pathlib import Path
D=Path.cwd()
from scipy.signal import lfilter
FEAT=["speed","bz_gsm","bt","theta_gsm"]
WARMUP=24
D_TH=np.round(np.arange(0.0,20.005,0.01),2)
def load_magnet(f):
    lab=pd.read_csv(f/"dst_labels.csv")
    w=pd.read_csv(f/"solar_wind.csv",usecols=["period","timedelta",*FEAT])
    lab["timedelta"]=pd.to_timedelta(lab["timedelta"])
    w["timedelta"]=pd.to_timedelta(w["timedelta"]).dt.floor("h")
    return lab.merge(w.groupby(["period","timedelta"],as_index=False)[FEAT].mean(),on=["period","timedelta"],how="left").sort_values(["period","timedelta"],ignore_index=True)
def add_target(h,n):
    df=h.assign(target=h.groupby("period")["dst"].shift(-n))
    df=df.dropna(subset=[*FEAT,"target"]).reset_index(drop=True)
    return df.assign(storm=(df["target"]<=-30).astype(int))
def split_data(df,g):
    r=df.groupby(g)
    p,z=r.cumcount(),r["storm"].transform("size")
    return df.assign(split=np.select([p<(z*0.70).astype(int),p<(z*(0.70+0.20)).astype(int)],["train","val"],"test"))
def tune_threshold(d,storm,dst):
    k=np.asarray(dst,float)>-50.0
    d,y=np.asarray(d,float)[k],np.asarray(storm,float)[k]
    j,m=np.searchsorted(D_TH,d,side="right"),len(D_TH)+1
    al=np.bincount(j,minlength=m)[::-1].cumsum()[::-1][1:]
    hi=np.bincount(j,y,m)[::-1].cumsum()[::-1][1:]
    t=max(y.sum(),1)
    return float(D_TH[((hi/t+2*hi/(al+t))/2).argmax()])
def score(y,a):
    y,a=np.asarray(y,bool),np.asarray(a,bool)
    tp,fp,fn,tn=int((y&a).sum()),int((~y&a).sum()),int((y&~a).sum()),int((~y&~a).sum())
    r,far=tp/max(tp+fn,1),fp/max(fp+tn,1)
    n=tp+fp+fn+tn
    e=((tp+fn)*(tp+fp)+(tn+fn)*(tn+fp))/max(n,1)
    return {"TP":tp,"FP":fp,"FN":fn,"TN":tn,"Recall":r,"Precision":tp/max(tp+fp,1),"F1":2*tp/max(2*tp+fn+fp,1),"F2":5*tp/max(5*tp+4*fn+fp,1),"Accuracy":(tp+tn)/max(n,1),"False alarm rate":far,"TSS":r-far,"HSS":(tp+tn-e)/(n-e) if n-e else 0.0}
class Sol:
    def __init__(self,i1,i2,tau,d_th):
        self.i1,self.i2,self.tau,self.d_th=i1,i2,tau,d_th
    def fit(self,X):
        v,bz,bt,th=X["speed"],X["bz_gsm"],X["bt"],X["theta_gsm"]
        self.s1_max=float((v**2*(-bz).clip(0)).max()) or 1.0
        self.s2_max=float((v**4*(bt*np.sin(np.radians(th)))**2).max()) or 1.0
        return self
    def predict(self,X):
        d=lfilter([1.0],[1.0,-np.exp(-1/self.tau)],self.i1*X["speed"]**2*(-X["bz_gsm"]).clip(0)/self.s1_max+self.i2*X["speed"]**4*(X["bt"]*np.sin(np.radians(X["theta_gsm"])))**2/self.s2_max)
        return (d>=self.d_th).astype(int),d
def folder(kind):
    for d in (D/"data"/"magnet"/kind,D/"Sol"/"data"/"magnet"/kind,D/(kind+"_data")):
        if d.exists():
            h=next(d.rglob("dst_labels.csv"),None)
            if h and (h.parent/"solar_wind.csv").exists():
                return h.parent
    sys.exit("Missing "+kind+" MagNet data")
N=1
W=720
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:",torch.cuda.get_device_name(0) if dev.type=="cuda" else "CPU (no GPU found, this will be slow)",flush=True)
TAUS=np.round(np.arange(15.0,20.001,0.5),2)
IS=np.round(np.arange(-1.0,1.001,0.1),2)
G1,G2=np.meshgrid(IS,IS,indexing="ij")
G1,G2=G1.ravel(),G2.ravel()
C=len(G1)
K=len(TAUS)*C
M1=len(D_TH)+1
g1=torch.tensor(G1,device=dev,dtype=torch.float32)[None,:,None]
g2=torch.tensor(G2,device=dev,dtype=torch.float32)[None,:,None]
dth_t=torch.tensor(D_TH,device=dev,dtype=torch.float32)
off=(torch.arange(K,device=dev)*M1)[:,None]
split=split_data(add_target(load_magnet(folder("public")),N),"period")
tests={t:r.reset_index(drop=True) for t,r in add_target(load_magnet(folder("private")),N).groupby("period")}
def filt(x,tau):
    return lfilter([1.0],[1.0,-np.exp(-1/tau)],x)
def fixed(a,b,y,g,p0,hourly_dth):
    i1,i2,tau,dth=p0
    d=i1*filt(a,tau)+i2*filt(b,tau)
    th=np.full(len(d),dth)
    if hourly_dth:
        cur=dth
        for i in range(1,len(d)):
            hi=i-N+1
            lo=hi-W
            if lo>=0 and y[lo:hi][g[lo:hi]>-50].sum()>0:
                cur=tune_threshold(d[lo:hi],y[lo:hi],g[lo:hi])
            th[i]=cur
    return d,th
def full(a,b,y,g,p0):
    n=len(a)
    A=np.stack([filt(a,t) for t in TAUS])
    B=np.stack([filt(b,t) for t in TAUS])
    At=torch.tensor(A,device=dev,dtype=torch.float32)
    Bt=torch.tensor(B,device=dev,dtype=torch.float32)
    yt=torch.tensor(y,device=dev,dtype=torch.float32)
    i1,i2,tau,dth=p0
    d0=i1*filt(a,tau)+i2*filt(b,tau)
    ti=None
    d=np.zeros(n)
    th=np.zeros(n)
    used=[]
    for i in range(n):
        if i>0:
            hi=i-N+1
            lo=hi-W
            if lo>=0 and y[lo:hi][g[lo:hi]>-50].sum()>0:
                Dw=(g1*At[:,None,lo:hi]+g2*Bt[:,None,lo:hi]).reshape(K,W)
                j=torch.bucketize(Dw,dth_t,right=True)+off
                yw=yt[lo:hi].repeat(K)
                al=torch.zeros(K*M1,device=dev).scatter_add_(0,j.reshape(-1),torch.ones_like(yw)).reshape(K,M1)
                hs=torch.zeros(K*M1,device=dev).scatter_add_(0,j.reshape(-1),yw).reshape(K,M1)
                al=al.flip(1).cumsum(1).flip(1)[:,1:]
                hs=hs.flip(1).cumsum(1).flip(1)[:,1:]
                t=max(float(y[lo:hi].sum()),1.0)
                k=int(((hs/t+2*hs/(al+t))/2).max(1).values.argmax())
                ti,ci=k//C,k%C
                i1,i2,tau=float(G1[ci]),float(G2[ci]),float(TAUS[ti])
                dth=tune_threshold(i1*A[ti,lo:hi]+i2*B[ti,lo:hi],y[lo:hi],g[lo:hi])
        d[i]=d0[i] if ti is None else i1*A[ti,i]+i2*B[ti,i]
        th[i]=dth
        used.append((i1,i2,tau))
    u=np.array(used)
    return d,th,{"Mean i1":round(float(u[:,0].mean()),3),"Mean i2":round(float(u[:,1].mean()),3),"Mean tau":round(float(u[:,2].mean()),3)}
SEEDS=[40,41,42]
TRIALS=1000
def optuna_tune(part,seed):
    sp=part["split"].to_numpy()
    m=Sol(0.0,0.0,1.0,0.0).fit(part[sp=="train"])
    rows=part[sp!="test"]
    val=(rows["split"]=="val").to_numpy()
    v,bz,bt,tl=rows["speed"].to_numpy(float),rows["bz_gsm"].to_numpy(float),rows["bt"].to_numpy(float),rows["theta_gsm"].to_numpy(float)
    a=v**2*np.clip(-bz,0,None)/m.s1_max
    b=v**4*(bt*np.sin(np.radians(tl)))**2/m.s2_max
    yv=rows["storm"].to_numpy(float)[val]
    gv=rows["target"].to_numpy(float)[val]
    def obj(tr):
        i1=tr.suggest_float("i1",-1.0,1.0,step=0.01)
        i2=tr.suggest_float("i2",-1.0,1.0,step=0.01)
        tau=tr.suggest_float("tau",15.0,20.0,step=0.01)
        dv=(i1*filt(a,tau)+i2*filt(b,tau))[val]
        j=np.searchsorted(D_TH,dv,side="right")
        al=np.bincount(j,minlength=M1)[::-1].cumsum()[::-1][1:]
        hs=np.bincount(j,yv,M1)[::-1].cumsum()[::-1][1:]
        t=max(yv.sum(),1)
        return float(((hs/t+2*hs/(al+t))/2).max())
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj,n_trials=TRIALS)
    i1,i2,tau=(st.best_params[k] for k in ("i1","i2","tau"))
    dth=tune_threshold((i1*filt(a,tau)+i2*filt(b,tau))[val],yv,gv)
    return (i1,i2,tau,dth),m
MODES=["Once per tuning period","i1, i2, tau and D_th every hour"]
M=["Recall","Precision","F1","F2","Accuracy","False alarm rate","TSS","HSS"]
res={k:[] for k in MODES}
params={}
t0=time.time()
for seed in SEEDS:
    for s in ("train_a","train_b","train_c"):
        part=split[split["period"]==s].reset_index(drop=True)
        p0,m=optuna_tune(part,seed)
        params[f"{seed} {s}"]={"i1":p0[0],"i2":p0[1],"tau":p0[2],"d_th":p0[3],"s1_max":m.s1_max,"s2_max":m.s2_max}
        print(f"Seed {seed}, {s}: i1 {p0[0]}, i2 {p0[1]}, tau {p0[2]}, D_th {p0[3]} | {time.time()-t0:.0f} s",flush=True)
        for t,rows in tests.items():
            v,bz,bt,tl=rows["speed"].to_numpy(float),rows["bz_gsm"].to_numpy(float),rows["bt"].to_numpy(float),rows["theta_gsm"].to_numpy(float)
            a=v**2*np.clip(-bz,0,None)/m.s1_max
            b=v**4*(bt*np.sin(np.radians(tl)))**2/m.s2_max
            y=rows["storm"].to_numpy().astype(float)
            g=rows["target"].to_numpy().astype(float)
            keep=rows.index.to_numpy()>=WARMUP
            for k in MODES:
                extra={}
                if k==MODES[1]:
                    dv,th,extra=full(a,b,y,g,p0)
                else:
                    dv,th=fixed(a,b,y,g,p0,False)
                c=score(y[keep],(dv>=th)[keep])
                res[k].append({"Seed":seed,"Train":s,"Test":t,"Mean D_th":round(float(th[keep].mean()),4),**extra,**{x:(round(float(v),4) if isinstance(v,float) else v) for x,v in c.items()}})
                print(f"  seed {seed} {s} -> {t} | {k}: Recall {c['Recall']:.3f}, Precision {c['Precision']:.3f}, F1 {c['F1']:.3f}, F2 {c['F2']:.3f} | {time.time()-t0:.0f} s",flush=True)
out={"Seeds":SEEDS,"Optuna trials":TRIALS,"Horizon (h)":N,"Window (h)":W,"Hourly grid":"tau 15 to 20 step 0.5, i1 and i2 -1 to 1 step 0.1, D_th 0 to 20 step 0.01","Rule":"Optuna (TPE, 1000 trials) tunes i1, i2 and tau once per public period for each seed, and D_th is found by exact search on validation hours with Dst > -50 nT; in the hourly method, i1, i2 and tau are then re-chosen every hour by exhaustive grid search on the GPU over the past 720 labelled hours, and D_th is re-tuned on hours with Dst > -50 nT","Device":str(dev),"Tuned parameters":params,"Summary":{},"Per seed":{},"Pairs":res}
for k,v in res.items():
    f=pd.DataFrame(v)
    gs=f.groupby("Seed")[M].mean()
    out["Summary"][k]={**{x:round(float(f[x].mean()),4) for x in M},**{"SD "+x:round(float(f[x].std()),4) for x in M},**{"SD over seed means "+x:round(float(gs[x].std()),4) for x in M},**{x:int(f[x].sum()) for x in ("TP","FP","FN","TN")}}
    out["Per seed"][k]={int(i):{x:round(float(gs.loc[i,x]),4) for x in M} for i in gs.index}
print("\nMean over 27 runs (3 seeds x 9 public-private pairs), SD in brackets")
print(f"{'Metric':18s}"+"".join(f"{k[:30]:>32s}" for k in res))
for x in M:
    print(f"{x:18s}"+"".join(f"{out['Summary'][k][x]:>25.3f} ({out['Summary'][k]['SD '+x]:.2f})" for k in res))
print(f"{'(Recall+Prec.)/2':18s}"+"".join(f"{(out['Summary'][k]['Recall']+out['Summary'][k]['Precision'])/2:>32.3f}" for k in res))
for x in ("TP","FP","FN","TN"):
    print(f"{x:18s}"+"".join(f"{out['Summary'][k][x]:>32d}" for k in res))
for k in res:
    print("\n"+k+", mean per seed")
    for i,r in out["Per seed"][k].items():
        print(f"  Seed {i}: "+", ".join(f"{x} {r[x]:.3f}" for x in M))
out["Seconds"]=round(time.time()-t0,1)
(D/"sol_hourly_seeds_result.json").write_text(json.dumps(out,indent=1))
print("Saved",D/"sol_hourly_seeds_result.json")
