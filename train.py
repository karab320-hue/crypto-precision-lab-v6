from engine import *
from pathlib import Path
import glob,json,sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
root=Path(sys.argv[1]); models={}
for coin in COINS:
 files=sorted(f for f in glob.glob(str(root/(coin+'USDT-1m-*'))) if f.endswith(('.csv','.zip')) and '(' not in f)
 d=pd.concat([pd.read_csv(f,header=None,usecols=[0,1,2,3,4,5,9]) for f in files]);d.columns=['t','o','h','l','c','v','buy'];d=d.drop_duplicates('t').sort_values('t');d.index=pd.to_datetime(d.t,unit='us',utc=True)+pd.Timedelta(minutes=1);d=d.asfreq('min');x,base=features(d)
 for h in [5,15]:
  z=x.assign(future=d.c.shift(-h),current=d.c);z=z[z.index.minute%h==0].replace([np.inf,-np.inf],np.nan).dropna();y=(z.future>z.current).astype(int);X=z.drop(columns=['future','current']);a=int(len(z)*.8)
  for name,cols in [('baseline',base),('elite',list(X.columns))]:
   scaler=StandardScaler().fit(X[cols].iloc[:a-1]);m=LogisticRegression(max_iter=200).fit(scaler.transform(X[cols].iloc[:a-1]),y.iloc[:a-1]);cal=LogisticRegression(C=100).fit(m.decision_function(scaler.transform(X[cols].iloc[a:])).reshape(-1,1),y.iloc[a:]);models[f'{coin}/{h}/{name}']=dict(cols=cols,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),calcoef=float(cal.coef_[0,0]),calintercept=float(cal.intercept_[0]))
 print(coin,flush=True)
Path(__file__).with_name('models.json').write_text(json.dumps(models))
