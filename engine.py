import pandas as pd,numpy as np
COINS=["BTC","ETH","SOL","XRP","DOGE","ZEC"]
BOTS=["Precision AI","Precision Reversal","Precision Trend","Precision Time","Precision Cross","Precision Elite"]
def features(d):
 c=d.c;r=c.pct_change(fill_method=None);x=pd.DataFrame(index=d.index)
 for n in [1,5,9,15,20,30,60]:
  x[f'ret{n}']=c.pct_change(n,fill_method=None);x[f'ema{n}']=c/c.ewm(span=n,adjust=False).mean()-1
 for n in [5,15,30]:
  x[f'vol{n}']=r.rolling(n).std();x[f'volume{n}']=d.v/d.v.rolling(n).mean()
 base=list(x.columns)
 for n in [1,5,15,30]:
  o=d.o.shift(n-1);hi=d.h.rolling(n).max();lo=d.l.rolling(n).min();span=(hi-lo).replace(0,np.nan)
  x[f'body{n}']=(c-o)/span;x[f'upper{n}']=(hi-np.maximum(c,o))/span;x[f'lower{n}']=(np.minimum(c,o)-lo)/span;x[f'buy{n}']=d.buy.rolling(n).sum()/d.v.rolling(n).sum();x[f'position{n}']=(c-lo)/span
 for n in [15,30,60]:
  x[f'resistance{n}']=c/d.h.shift(1).rolling(n).max()-1;x[f'support{n}']=c/d.l.shift(1).rolling(n).min()-1
 x['cross']=x.ema20-x.ema5;x['crosschange']=x.cross-x.cross.shift(5)
 return x,base
def predict(x,btc,models,coin,h):
 out=[]
 for bot in BOTS:
  m=models[f'{coin}/{h}/'+('elite' if bot=='Precision Elite' else 'baseline')]; v=x[m['cols']].to_numpy(dtype=float); p=None; reason='missing features'; signal=0
  if np.isfinite(v).all():
   z=((v-np.array(m['mean']))/np.array(m['scale']))@np.array(m['coef'])+m['intercept']; p=float(1/(1+np.exp(-np.clip(z*m['calcoef']+m['calintercept'],-700,700)))); direction=1 if p>=.5 else -1; threshold=.55 if bot=='Precision AI' else .60
   checks={'Precision AI':True,'Precision Elite':True,'Precision Reversal':direction==(-1 if x.ret5>0 else 1) and x.ret5!=0,'Precision Trend':abs(x.ret30)>=x.vol30*np.sqrt(30) and direction==np.sign(x.ret30),'Precision Time':not 9<=x.name.tz_convert('America/New_York').hour<16,'Precision Cross':coin!='BTC' and btc is not None and np.isfinite(btc) and btc!=0 and direction==-np.sign(btc)}
   if not checks[bot]:reason='filter not met'
   elif max(p,1-p)<threshold:reason='below confidence threshold'
   else:signal=direction;reason='passed filter'
  out.append((bot,signal,p,reason))
 return out
