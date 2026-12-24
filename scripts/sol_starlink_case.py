import sys,json,time
import torch
import optuna
import shutil,zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
import datetime as dt
import numpy as np,pandas as pd
from pathlib import Path
D=Path.cwd()
from scipy.signal import lfilter
FEAT=["speed","bz_gsm","bt","theta_gsm"]
WARMUP=24
D_TH=np.round(np.arange(0.0,20.005,0.01),2)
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
W=720
TRIALS=1000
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
def filt(x,tau):
    return lfilter([1.0],[1.0,-np.exp(-1/tau)],x)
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
def retune(a,b,y,g,p0,his,minw):
    n=len(a)
    A=np.stack([filt(a,t) for t in TAUS])
    B=np.stack([filt(b,t) for t in TAUS])
    At=torch.tensor(A,device=dev,dtype=torch.float32)
    Bt=torch.tensor(B,device=dev,dtype=torch.float32)
    yt=torch.tensor(np.nan_to_num(y),device=dev,dtype=torch.float32)
    i1,i2,tau,dth=p0
    d0=i1*filt(a,tau)+i2*filt(b,tau)
    ti=None
    d=np.zeros(n)
    th=np.zeros(n)
    full_w=0
    for i in range(n):
        hi=int(his[i])
        lo=max(0,hi-W)
        if hi-lo>=minw:
            yy,gg=y[lo:hi],g[lo:hi]
            ok=~np.isnan(yy)&~np.isnan(gg)
            if ok.sum()>=minw and yy[ok][gg[ok]>-50].sum()>0:
                idx=torch.tensor(np.arange(lo,hi)[ok],device=dev)
                Wn=len(idx)
                Dw=(g1*At[:,None,idx]+g2*Bt[:,None,idx]).reshape(K,Wn)
                j=torch.bucketize(Dw,dth_t,right=True)+off
                yw=yt[idx].repeat(K)
                al=torch.zeros(K*M1,device=dev).scatter_add_(0,j.reshape(-1),torch.ones_like(yw)).reshape(K,M1)
                hs=torch.zeros(K*M1,device=dev).scatter_add_(0,j.reshape(-1),yw).reshape(K,M1)
                al=al.flip(1).cumsum(1).flip(1)[:,1:]
                hs=hs.flip(1).cumsum(1).flip(1)[:,1:]
                t=max(float(yy[ok].sum()),1.0)
                k=int(((hs/t+2*hs/(al+t))/2).max(1).values.argmax())
                ti,ci=k//C,k%C
                i1,i2,tau=float(G1[ci]),float(G2[ci]),float(TAUS[ti])
                sel=np.arange(lo,hi)[ok]
                dth=tune_threshold(i1*A[ti,sel]+i2*B[ti,sel],yy[ok],gg[ok])
                full_w+=int(hi-lo>=W)
        d[i]=d0[i] if ti is None else i1*A[ti,i]+i2*B[ti,i]
        th[i]=dth
    return d,th,full_w
def terms(df,m):
    v,bz,bt,tl=df["speed"].to_numpy(float),df["bz_gsm"].to_numpy(float),df["bt"].to_numpy(float),df["theta_gsm"].to_numpy(float)
    return v**2*np.clip(-bz,0,None)/m.s1_max,v**4*(bt*np.sin(np.radians(tl)))**2/m.s2_max
def ends(times,h=24):
    return np.searchsorted(times.values.astype("datetime64[ns]"),(times-pd.Timedelta(hours=h)).values.astype("datetime64[ns]"),side="right")
for f in ("/mnt/c/Windows/Fonts/times.ttf","/mnt/c/Windows/Fonts/timesbd.ttf","/mnt/c/Windows/Fonts/timesi.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"font.size":10,"pdf.fonttype":42,"mathtext.fontset":"stix"})
cand=[(p.read_text(errors="ignore").count("\n"),p) for p in [*D.glob("omni2_*.lst*"),*(D/"data"/"omni").glob("omni2_*.lst*")] if "2022  34" in p.read_text(errors="ignore")]
if not cand:
    sys.exit("OMNI file covering February 2022 not found in the current folder or data/omni")
lst=max(cand)[1]
o=pd.read_csv(lst,sep=r"\s+",header=None,names=["yr","doy","hr","bt","bx","by","bz_gsm","speed","dst"])
o["time"]=pd.to_datetime(o["yr"].astype(str),format="%Y")+pd.to_timedelta(o["doy"]-1,unit="D")+pd.to_timedelta(o["hr"],unit="h")
for col,lim in {"bt":999,"bx":999,"by":999,"bz_gsm":999,"speed":9999,"dst":99999}.items():
    o[col]=o[col].mask(o[col].abs()>=lim)
o["theta_gsm"]=np.degrees(np.arctan2(o["bz_gsm"],np.hypot(o["bx"],o["by"])))
w=o.dropna(subset=FEAT).reset_index(drop=True)
tr=o.set_index("time")["dst"].reindex(w["time"]+pd.Timedelta(hours=24)).to_numpy()
st=np.where(np.isnan(tr),np.nan,(tr<=-30).astype(float))
first=(w["time"]<pd.Timestamp("2022-01-01")).to_numpy()
part=w[first].assign(storm=st[first],target=tr[first]).dropna(subset=["storm","target"]).reset_index(drop=True)
nn=len(part)
part["split"]=np.select([np.arange(nn)<int(nn*0.70),np.arange(nn)<int(nn*(0.70+0.20))],["train","val"],"test")
q0,mo=optuna_tune(part,42)
a,b=terms(w,mo)
dv,th,fw=retune(a,b,st,tr,q0,ends(w["time"]),W)
tg=w["time"]+pd.Timedelta(hours=24)
t0,t1=pd.Timestamp("2022-02-03 08:00"),pd.Timestamp("2022-02-05 11:00")
sel=((tg>=t0)&(tg<t1)).to_numpy()&~np.isnan(st)
al=dv>=th
c=score(st[sel],al[sel])
cnt={"TP":c["TP"],"FN":c["FN"],"FP":c["FP"],"TN":c["TN"]}
res={"Data from":str(w["time"].iloc[0]),"Data to":str(w["time"].iloc[-1]),"Method":"Optuna (seed 42, 1000 trials) on all data before 1 January 2022 for the initial parameters, then hourly re-tuning on the past 720 labelled hours, horizon 24 h","OMNI file":lst.name,"Initial parameters":dict(zip(["i1","i2","tau","d_th"],q0)),"s1_max":mo.s1_max,"s2_max":mo.s2_max,"Hours forecast in the storm period":int(sel.sum()),"Storm hours":int(st[sel].sum()),**{k:(round(v,4) if isinstance(v,float) else v) for k,v in c.items()},"Mean D_th in the week":round(float(th[sel].mean()),4),"Min D_th in the week":float(th[sel].min()),"Max D_th in the week":float(th[sel].max())}
print(json.dumps(res,indent=1),flush=True)
x=((tg-pd.Timestamp("2022-01-31"))/pd.Timedelta(days=1)).to_numpy()
ob=o[(o["time"]>=t0)&(o["time"]<t1)]
xo=((ob["time"]-pd.Timestamp("2022-01-31"))/pd.Timedelta(days=1)).to_numpy()
storm_x=xo[(ob["dst"]<=-30).to_numpy()]
BLUE="#1f7a99";CORAL="#f4796b";SLATE="#4f5b66";GREY="#9aa0a6";SHADE="#edf0f2"
def style(a,c):
    for s in ("top","right"): a.spines[s].set_visible(False)
    a.spines["left"].set_color(c);a.spines["left"].set_linewidth(1.1)
    a.spines["bottom"].set_color(GREY)
    a.tick_params(axis="y",colors=c,labelcolor=c,length=3)
    a.tick_params(axis="x",colors=GREY,labelcolor="#555555",length=3)
    a.yaxis.label.set_color(c)
def title(a,t,c):
    a.text(0.0,1.04,t,transform=a.transAxes,color=c,fontsize=9.5,fontweight="bold",va="bottom")
def draw(xo,vv,bzv,dstv,xd,dd,storm_x,xlim,xt_pos,xt_lab):
    fig,ax=plt.subplots(4,1,figsize=(7.0,5.0),sharex=True,gridspec_kw={"height_ratios":[1,1,1.25,1.25],"hspace":0.5})
    for a in ax:
        for s0 in storm_x: a.axvspan(s0,s0+1/24,color=SHADE,lw=0,zorder=0)
    ax[0].plot(xo,vv,color=SLATE,lw=1.4,zorder=3)
    ax[0].set_ylabel("$V$ (km/s)")
    title(ax[0],"Solar wind speed $V$",SLATE)
    style(ax[0],SLATE)
    ax[1].plot(xo,bzv,color=SLATE,lw=1.4,zorder=3)
    ax[1].fill_between(xo,bzv,0,where=bzv<0,interpolate=True,color=SLATE,alpha=0.35,lw=0,zorder=2)
    ax[1].axhline(0,color=GREY,lw=0.7,zorder=1)
    ax[1].set_ylabel("$B_z$ (nT)")
    title(ax[1],"IMF $B_z$ (GSM)",SLATE)
    style(ax[1],SLATE)
    ax[2].plot(xo,dstv,color=CORAL,lw=1.6,zorder=3)
    ax[2].fill_between(xo,dstv,-30,where=dstv<=-30,interpolate=True,color=CORAL,alpha=0.3,lw=0,zorder=2)
    ax[2].axhline(-30,color=CORAL,lw=0.7,zorder=1)
    ax[2].set_ylabel("Dst (nT)");ax[2].set_yticks([0,-30,-60]);ax[2].set_ylim(15,-75)
    title(ax[2],"Observed Dst (inverted axis)",CORAL)
    style(ax[2],CORAL)
    ax[3].plot(xd,dd,color=BLUE,lw=1.6,zorder=3)
    ax[3].set_ylabel("$D(t)$")
    title(ax[3],"Sol disturbance $D(t)$",BLUE)
    style(ax[3],BLUE)
    ax[3].set_xlim(*xlim);ax[3].set_xticks(xt_pos,xt_lab);ax[3].set_xlabel("Time (UTC)",color="#555555")
    for k,l in enumerate("abcd"): ax[k].text(-0.11,1.04,f"({l})",transform=ax[k].transAxes,fontweight="bold",va="bottom")
    fig.legend(handles=[Patch(color=SHADE,label="Storm hour"),Patch(color=SLATE,alpha=0.35,lw=0,label="Southward $B_z$"),Patch(color=CORAL,alpha=0.3,lw=0,label="Dst \u2264 \u221230 nT")],loc="upper center",bbox_to_anchor=(0.53,1.0),ncol=3,frameon=False,fontsize=8.5,handlelength=1.4,columnspacing=1.6,borderaxespad=0.2)
    fig.subplots_adjust(left=0.1,right=0.97,top=0.91,bottom=0.09)
    return fig
m=((tg>=t0)&(tg<t1)).to_numpy()
fig=draw(xo,ob["speed"].to_numpy(),ob["bz_gsm"].to_numpy(),ob["dst"].to_numpy(),x[m],dv[m],storm_x,(3+8/24,5+11/24),[3.5,4.0,4.5,5.0],["3 Feb 12:00","4 Feb 00:00","4 Feb 12:00","5 Feb 00:00"])
out=D/"starlink_figure"
shutil.rmtree(out,ignore_errors=True)
out.mkdir()
fig.savefig(out/"case24_wide.pdf")
fig.savefig(out/"case24_wide.png",dpi=200)
(out/"starlink_result.json").write_text(json.dumps(res,indent=1,default=str))
with zipfile.ZipFile(D/"starlink_figure.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.iterdir()):
        z.write(p,p.name)
shutil.rmtree(out)
print("Saved",D/"starlink_figure.zip")
