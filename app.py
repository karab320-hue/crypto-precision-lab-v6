import streamlit as st
import requests,sqlite3,time,json
from pathlib import Path
from engine import *
ROOT=Path(__file__).parent
MODELS=json.loads((ROOT/'models.json').read_text())
st.set_page_config(page_title='Crypto Precision Lab V6',layout='wide')
st.title('Crypto Precision Lab V6')
st.caption('Paper research only • Binance USDT spot direction • Eastern time • Frozen models V6.0')
st.warning('No real trades. Keep this tab open for recording; sleeping or restarted hosting may miss intervals or erase local history. Export regularly.')
@st.cache_data(ttl=8)
def feed(coin):
 r=requests.get('https://data-api.binance.vision/api/v3/klines',params={'symbol':coin+'USDT','interval':'1m','limit':1000},timeout=5);r.raise_for_status();d=pd.DataFrame(r.json()).iloc[:,[0,1,2,3,4,5,9]].astype(float);d.columns=['t','o','h','l','c','v','buy'];d.index=pd.to_datetime(d.t,unit='ms',utc=True)+pd.Timedelta(minutes=1);d=d[d.index<=pd.Timestamp.now(tz='UTC')];return d.drop(columns='t').asfreq('min')
@st.fragment(run_every='10s')
def panel():
 feeds={}; feats={}
 for coin in COINS:
  try:
   d=feed(coin);feeds[coin]=d;feats[coin]=features(d)[0]
  except Exception as e:st.warning(f'{coin}: feed unavailable ({e})')
 with sqlite3.connect(ROOT/'precision.sqlite',timeout=20) as db:
  db.execute('create table if not exists history(coin text,horizon integer,start integer,created real,bot text,signal integer,p_up real,reason text,start_price real,end_price real,actual integer,settled_at real,primary key(coin,horizon,start,bot))')
  for coin,d in feeds.items():
   for h,start in db.execute('select distinct horizon,start from history where coin=? and actual is null',(coin,)).fetchall():
    end=pd.Timestamp(start+h*60,unit='s',tz='UTC')
    if end in d.index and pd.notna(d.loc[end,'c']):
     price=float(d.loc[end,'c']);db.execute('update history set end_price=?,actual=case when ?>start_price then 1 else 0 end,settled_at=? where coin=? and horizon=? and start=? and actual is null',(price,price,time.time(),coin,h,start))
   for h in [5,15]:
    now=time.time();start=int(now)//(h*60)*(h*60);stamp=pd.Timestamp(start,unit='s',tz='UTC')
    if now-start>=45 or stamp not in d.index or d.loc[:stamp].tail(120).isna().any().any() or len(d.loc[:stamp])<120:continue
    btc=feats.get('BTC');br=btc.loc[stamp,'ret5'] if btc is not None and stamp in btc.index else None
    for bot,s,p,reason in predict(feats[coin].loc[stamp],br,MODELS,coin,h):
     created=time.time()
     if created-start>=45:break
     db.execute('insert or ignore into history values(?,?,?,?,?,?,?,?,?,NULL,NULL,NULL)',(coin,h,start,created,bot,s,p,reason,float(d.loc[stamp,'c'])))
  history=pd.read_sql_query('select * from history',db)
 now=int(time.time())
 for h in [15,5]:
  start=now//(h*60)*(h*60);remain=start+h*60-now;st.subheader(f'{h}-minute predictions');st.caption(f"Start ET: {pd.Timestamp(start,unit='s',tz='UTC').tz_convert('America/New_York'):%I:%M %p} • Remaining {remain//60}:{remain%60:02d}")
  st.caption('UP / DOWN: model-estimated probabilities recorded at interval start; filters may still produce NO TRADE. Not guaranteed accuracy.')
  part=history[(history.horizon==h)&(history.start==start)]
  for coin in ['Coin']+COINS:
   cols=st.columns(7);cols[0].write('**'+coin+'**')
   for col,bot in zip(cols[1:],BOTS):
    if coin=='Coin':col.write('**'+bot+'**');continue
    m=part[(part.coin==coin)&(part.bot==bot)]
    if m.empty:col.caption('Not recorded');continue
    r=m.iloc[0];col.markdown({1:':green[**UP**]',-1:':red[**DOWN**]',0:'**NO TRADE**'}[r.signal])
    if pd.notna(r.p_up):
     up=float(r.p_up)
     col.markdown(f':green[**UP {up:.1%}**]  \n:red[**DOWN {1-up:.1%}**]')
    else:col.caption('UP / DOWN unavailable')
    col.caption(r.reason)
 st.subheader('Forward accuracy'); settled=history[history.actual.notna()].copy();settled['active']=settled.signal!=0;settled['correct']=settled.active & ((settled.signal>0)==settled.actual);settled['side']=settled.signal.map({1:'UP',-1:'DOWN',0:'NO TRADE'});settled['hour ET']=pd.to_datetime(settled.start,unit='s',utc=True).dt.tz_convert('America/New_York').dt.hour;settled['confidence band']=pd.cut(np.maximum(settled.p_up,1-settled.p_up),[.49,.55,.60,.65,.70,1.01],right=False).astype(str)
 def summary(keys):
  a=settled.groupby(keys).agg(intervals=('signal','size'),signals=('active','sum'),correct=('correct','sum')).reset_index();a['accuracy %']=100*a.correct/a.signals.replace(0,np.nan);a['coverage %']=100*a.signals/a.intervals;return a
 a=summary(['coin','horizon','bot']);st.dataframe(a,hide_index=True);st.download_button('Download forward accuracy CSV',a.to_csv(index=False),'v6_forward_accuracy.csv',key='accuracy')
 for label,keys in [('By direction',['horizon','bot','side']),('By hour',['horizon','bot','hour ET']),('By confidence',['horizon','bot','confidence band'])]:
  with st.expander(label):st.dataframe(summary(keys),hide_index=True)
 st.caption(f'{len(history)} recorded bot rows • {len(history)-len(settled)} pending rows (including any missed settlement data). Ties count as DOWN.')
 st.download_button('Download complete prediction history CSV',history.to_csv(index=False),'v6_research_history.csv',key='history')
panel()
