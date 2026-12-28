"""SchistoGuard AI V9 — English presentation edition."""
from io import StringIO
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone

SOURCE = 'Assaré et al. (2020), Parasites & Vectors 13:337, DOI 10.1186/s13071-020-04188-x, Tables 1, 6, 7, 8.'
URL = 'https://doi.org/10.1186/s13071-020-04188-x'
ZIM = 'https://doi.org/10.1186/s44263-026-00301-x'
WHO = 'https://www.who.int/news-room/fact-sheets/detail/schistosomiasis'
DATA = '''site,country,survey_year,examined,prevalence,safe_water,home_latrine,school_latrine,open_defecation,freshwater_activity_last_month,water_contact_sites,biomphalaria_count
Gbadrou,Cote d'Ivoire,2016,44,13.6,86.4,61.4,4.5,90.9,68.2,19,0
Mona,Cote d'Ivoire,2016,46,4.3,65.2,69.6,76.1,19.6,36.9,10,77
Ziondrou,Cote d'Ivoire,2016,44,22.7,72.7,65.9,81.8,6.8,61.4,12,12
Zoukougbeu,Cote d'Ivoire,2016,49,4.1,65.3,89.8,34.7,40.8,28.6,12,0
Tobly Bangolo,Cote d'Ivoire,2016,46,8.7,71.7,76.1,19.6,76.1,36.9,9,3
Zê,Cote d'Ivoire,2016,45,4.4,82.2,80.0,91.1,8.9,73.3,14,0'''
LABEL = {'safe_water':'Respondents using a safe water source (%)','home_latrine':'Respondents with a household latrine (%)','school_latrine':'Respondents with a school latrine (%)','open_defecation':'Respondents practising open defecation (%)','freshwater_activity_last_month':'Freshwater activity in the past month (%)','water_contact_sites':'Number of surveyed water contact sites','biomphalaria_count':'B. pfeifferi collected','prevalence':'Observed prevalence (%)','site':'School / village','examined':'Number examined','survey_year':'Survey year'}
ENV = ['water_contact_sites','biomphalaria_count']
FEAT = ENV + ['safe_water','home_latrine','freshwater_activity_last_month']

def builtin():
    return pd.read_csv(StringIO(DATA))

def forest():
    return RandomForestRegressor(n_estimators=100, max_depth=3, min_samples_leaf=1, random_state=42, n_jobs=1)

def cv_predict(x, y, groups, model):
    n = len(np.unique(groups))
    if n < 3: raise ValueError('At least three independent validation groups are required.')
    cv = LeaveOneGroupOut() if n <= 10 else GroupKFold(n_splits=5)
    out = np.full(len(y), np.nan)
    for a,b in cv.split(x,y,groups):
        fitted = clone(model).fit(x.iloc[a],y.iloc[a]); out[b]=fitted.predict(x.iloc[b])
    return out

def evaluate(df, features, groups, env=None):
    y=df['prevalence']; x=df[features]
    pred=cv_predict(x,y,groups,forest())
    base=cv_predict(x,y,groups,DummyRegressor(strategy='mean'))
    models={'Random Forest (combined)':pred,'Training mean baseline':base}
    if env: models['Random Forest (ecological variables)']=cv_predict(df[env],y,groups,forest())
    metrics=pd.DataFrame([{'Model':k,'MAE (%p)':mean_absolute_error(y,v),'RMSE (%p)':np.sqrt(mean_squared_error(y,v)),'R²':r2_score(y,v)} for k,v in models.items()])
    return pred,metrics,forest().fit(x,y)

def builtin_check():
    d=builtin(); assert len(d)==6 and d.examined.sum()==274 and d.biomphalaria_count.sum()==92 and d.water_contact_sites.sum()==76
    pred,metrics,m=evaluate(d,FEAT,d.site,ENV)
    assert np.isfinite(pred).all() and ((pred>=0)&(pred<=100)).all()
    assert len(pred)==6
    print(metrics.to_string(index=False)); print(pd.DataFrame({'site':d.site,'observed':d.prevalence,'out_of_group_prediction':pred}).to_string(index=False))
    if len(FEAT)>1:
        for f in FEAT: cv_predict(d[[i for i in FEAT if i!=f]],d.prevalence,d.site,forest())
    print('CORE SELF TEST OK')


STYLE = """
<style>
.block-container {max-width: 1060px; padding-top: 2rem; padding-bottom: 3rem;}
.sg-hero {background:linear-gradient(135deg,#dff4e8,#d9eff9); color:#123c38; border:1px solid #b9ddcc; padding:24px 28px;border-radius:24px;margin:12px 0 18px;}
.sg-hero h1 {font-size:clamp(1.55rem,4.5vw,2.4rem);line-height:1.22;margin:6px 0;color:#123c38;}
.sg-hero p {font-size:1.06rem;margin:10px 0;color:#244d45;}
.sg-icon {font-size:32px;line-height:1.1;}
[data-testid="stForm"] {border-radius:20px; padding:20px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;}
.stButton button,.stFormSubmitButton button,.stDownloadButton button {border-radius:12px;min-height:44px;font-weight:600;}
.stFormSubmitButton button[kind="primary"],.stButton button[kind="primary"] {background:#087e68;border-color:#087e68;color:white;}
[data-testid="stMetric"] {border:1px solid #9bc8b6;border-radius:16px;padding:14px;}
[data-testid="stRadio"] label {font-size:1rem;}
@media(max-width:640px){.block-container{padding:1rem;} .sg-hero{padding:20px;} [data-testid="stForm"] {padding:12px;}}
</style>
"""

import os, json, sqlite3, time, tempfile, hmac, math
from pathlib import Path
from datetime import datetime, timezone
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB=Path(__file__).resolve().with_name('schistoguard_v9_en_local.sqlite3')
LABEL.update({'water_contact_sites':'Freshwater access sites','biomphalaria_count':'B. pfeifferi observed'})
# Approximate public locality centres, not precise school/sample coordinates.
LOCATIONS={
 'Gbadrou':(7.36093,-7.46920,'https://mapcarta.com/fr/37721766'),
 'Mona':(6.53493,-7.54322,'https://mapcarta.com/fr/16914188'),
 'Ziondrou':(7.35311,-7.45514,'https://mapcarta.com/fr/N13160887453'),
 'Zoukougbeu':(6.76299,-6.86427,'https://mapcarta.com/16904106'),
 'Tobly Bangolo':(6.74246,-7.18711,'https://mapcarta.com/28042660'),
 # Zê has a possible near-homonymous locality Zé; left unmapped until verified.
}
HELP={
 'Water contact sites':'Distinct access points identified by the survey team around each village, such as riverbanks, ponds or streams used for bathing, washing or farming. This is not the number of visits or people. Counts depend on survey coverage and effort.',
 'Snail count':'B. pfeifferi is a potential intermediate host of S. mansoni. The count does not represent infected snails and is difficult to compare unless collection methods and duration are consistent. A count of zero does not establish safety.',
 'Observed prevalence':'Number of people testing positive divided by number examined, multiplied by 100. This may not equal prevalence among all village residents.',
 'Validation estimate':'The model estimates prevalence for an area excluded during training, using its environmental variables. This allows comparison with observed prevalence.',
 'User-input estimate':'Random Forest averages the outputs of several small decision trees trained on observed prevalence. New inputs generate an estimate but do not automatically enter the training data because their true prevalence is unknown.',
 'Feature importance':'Relative use of each variable by the trees when splitting training prevalence values. The total is 100%, but these are not fixed weights, causal proportions or policy effects.',
 'Feature removal experiment':'Repeat the same area-level cross-validation after removing one variable. An increase in error suggests the feature helped prediction; a decrease suggests it may have hindered it. This does not establish causality.',
 'Condition comparison':'A hypothetical experiment changing one input while holding the other inputs constant. This is not a forecast or a measured policy effect.',
 'MAE':'The mean absolute difference between predicted and observed prevalence. For example, 20% observed and 25% predicted gives 5 percentage points of error. Lower is better.',
 'RMSE':'The square root of the mean squared error. It is more sensitive to large errors. Lower is better.',
 'R²':'Indicates how much observed variation the predictions explain. Values closer to 1 are better; zero or negative values are possible. A negative value means squared error exceeds that of the overall observed mean baseline.',
 'Mean baseline model':'Uses the mean prevalence of the training areas as the prediction. This checks whether AI performs better than a simple baseline.',
 'Sample':'Observations are area-level aggregates. The original study examined 274 children in six schools; there are six independent school-level training records.'
}
def explain(st,*keys):
    for k in keys:
        with st.expander('🔍 '+k+' — what does this mean?'):
            st.write(HELP[k])

def conn(path=None):
    c=sqlite3.connect(str(path or DB),timeout=15)
    c.execute('PRAGMA busy_timeout=15000')
    c.execute('CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, stamp TEXT NOT NULL, kind TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0, payload TEXT NOT NULL)')
    c.execute('CREATE TABLE IF NOT EXISTS hidden7(record_id INTEGER PRIMARY KEY)')
    return c

def add_record(row,kind,path=None):
    if kind not in ('scenario','observation'): raise ValueError('Record type')
    validate_record(row,kind)
    with conn(path) as c:
        cur=c.execute('INSERT INTO records(stamp,kind,payload) VALUES(?,?,?)',(datetime.now(timezone.utc).isoformat(timespec='seconds'),kind,json.dumps(row,ensure_ascii=False,allow_nan=False)))
        return cur.lastrowid

def get_records(path=None):
    with conn(path) as c:
        out=c.execute('SELECT id,stamp,kind,approved,payload FROM records WHERE id NOT IN (SELECT record_id FROM hidden7) ORDER BY id DESC').fetchall()
    return pd.DataFrame([{**json.loads(r[4]),'record_id':r[0],'stamp':r[1],'kind':r[2],'approved':bool(r[3])} for r in out])

def approve_record(id,path=None):
    with conn(path) as c:
        c.execute("UPDATE records SET approved=1 WHERE id=? AND kind='observation'",(int(id),))

def validate_record(row,kind):
    for k in ['site','country','source']:
        if not str(row.get(k,'')).strip() or len(str(row[k]))>300: raise ValueError(k+': please check')
    for f in FEAT:
        if f=='biomphalaria_count' and row.get('snail_taxon') and row['snail_taxon']!=HOSTS[0] and row[f] is None: continue
        x=float(row[f]); hi=100 if f not in ENV else 1000000
        if not math.isfinite(x) or not 0<=x<=hi: raise ValueError(LABEL[f]+': check range')
        if f in ENV and x!=int(x): raise ValueError(LABEL[f]+' must be an integer')
    for key,limit in [('latitude',90),('longitude',180)]:
        value=row.get(key)
        if value is not None and (not math.isfinite(float(value)) or abs(float(value))>limit): raise ValueError('Coordinate range')
    if (row.get('latitude') is None)!=(row.get('longitude') is None): raise ValueError('Enter latitude and longitude together.')
    if kind=='observation':
        n=int(row['examined']); p=int(row['positive'])
        if not 0<=p<=n or n<1: raise ValueError('Check the examined and positive counts.')
        if abs(float(row['prevalence'])-100*p/n)>1e-6: raise ValueError('Prevalence calculation mismatch.')
        for k in ['species','method','age_group','survey_year','survey_protocol']:
            if not str(row.get(k,'')).strip(): raise ValueError(k+' is required.')

def baseline():
    d=builtin(); d['source']=URL; d['species']='S. mansoni'; d['kind']='published'; d['approved']=True
    d['latitude']=d.site.map(lambda x:LOCATIONS.get(x,(np.nan,np.nan,''))[0]); d['longitude']=d.site.map(lambda x:LOCATIONS.get(x,(np.nan,np.nan,''))[1])
    d['location_source']=d.site.map(lambda x:LOCATIONS.get(x,(None,None,'Unverified'))[2])
    return d

def get_training(records,include=False):
    base=baseline()
    if not include or records.empty: return base
    good=records[(records.kind=='observation') & records.approved].copy()
    required=['species','age_group','method','survey_protocol','survey_year']
    if good.empty or not all(k in good for k in required): return base
    good=good[(good.survey_protocol==STANDARD) & good.species.eq('S. mansoni') & ~good.method.isin(['Other / unknown','Unverified'])]
    good=good[good.age_group!='Unverified'].copy()
    if 'snail_taxon' in good: good=good[good.snail_taxon.fillna(HOSTS[0]).eq(HOSTS[0])]
    good=good.dropna(subset=FEAT)
    if len(good):
        good['survey_year']=pd.to_numeric(good.survey_year,errors='coerce')
        good=good[good.survey_year>=2020].copy()
        groups=[]
        for _,z in good.groupby(['species','age_group','method','survey_protocol','country'],dropna=True):
            if z.site.astype(str).str.casefold().nunique()>=3:
                groups.append(z)
        if groups:
            return max(groups,key=lambda z:(int(z.survey_year.max()),len(z))).reset_index(drop=True)
    return base

def training_notice(d):
    if 'kind' in d and (d.kind=='published').all():
        return "The current training data cover six schools in the 2016 Côte d'Ivoire study. When there are at least three verified distinct areas from surveys since 2020 with the same country, age group and S. mansoni examination method, the model switches to the new dataset only."
    r=d.iloc[0]
    return f"Field training data: {r['country']} / {r['species']} / {r['age_group']} / {r['method']} / {int(d.survey_year.min())}~{int(d.survey_year.max())}, {len(d)} records. Exploratory model; not clinically validated."

def model_pack(d):
    groups=d.country.astype(str).str.casefold()+'|'+d.site.astype(str).str.strip().str.casefold()
    p,m,model=evaluate(d,FEAT,groups,ENV)
    return p,m,model,groups

def estimate(model,training,values):
    xx=pd.DataFrame([values],columns=FEAT)
    if not np.isfinite(xx.to_numpy()).all(): raise ValueError('Enter finite numbers only.')
    outside=[f for f in FEAT if values[f]<training[f].min() or values[f]>training[f].max()]
    return float(model.predict(xx)[0]),outside

def geocode_public_place(site,country,path=None):
    # Single-server, user-triggered search; persistent cache and global rate limit.
    import urllib.parse, urllib.request
    query=site.strip()+', '+country.strip()
    if len(query)>250 or not site.strip() or not country.strip(): raise ValueError('Check the public locality name and country.')
    endpoint=os.environ.get('SCHISTO_GEOCODER_URL','https://nominatim.openstreetmap.org/search')
    if not endpoint.startswith('https://'): raise ValueError('Only HTTPS geocoders are allowed.')
    cache_key=endpoint+'|'+query.casefold()
    with conn(path) as c:
        c.execute('CREATE TABLE IF NOT EXISTS geocache(q TEXT PRIMARY KEY, data TEXT NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS georate(id INTEGER PRIMARY KEY, started REAL)')
        c.execute('BEGIN IMMEDIATE')
        old=c.execute('SELECT data FROM geocache WHERE q=?',(cache_key,)).fetchone()
        if old: return json.loads(old[0])
        previous=c.execute('SELECT started FROM georate WHERE id=1').fetchone()
        if previous: time.sleep(max(0,1.1-(time.time()-previous[0])))
        c.execute('INSERT OR REPLACE INTO georate VALUES(1,?)',(time.time(),))
        url=endpoint+'?'+urllib.parse.urlencode({'q':query,'format':'jsonv2','limit':5,'addressdetails':1})
        req=urllib.request.Request(url,headers={'User-Agent':'SchistoGuard-AI-Student-Research/5.0 (manual place lookup)','Accept':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=8) as res: raw=json.loads(res.read(1000000))
            result=[{'name':str(i['display_name'])[:350],'lat':float(i['lat']),'lon':float(i['lon'])} for i in raw]
        except Exception as e:
            c.commit()
            raise RuntimeError('Automatic search failed. Enter coordinates manually or use the map search link.') from e
        c.execute('INSERT OR REPLACE INTO geocache VALUES(?,?)',(cache_key,json.dumps(result,ensure_ascii=False)))
        return result


# V5 — shared field workflow, demo only. No direct personal identifiers or home locations.
import hashlib, secrets, argparse, contextlib, html
from io import BytesIO
from datetime import date, timedelta
from urllib.parse import urlencode

HELP['Water contact sites']='Distinct freshwater access sites identified during the survey. Example: river washing area A, bathing area B, pond C = three sites. Ten visits to the same washing area still count as one site. Record survey scope, timing and method for comparison.'
COUNTRIES={'Uganda':(1.37,32.29),'Côte d’Ivoire':(7.54,-5.55),'Kenya':(0.02,37.9),'Tanzania':(-6.37,34.89),'Ghana':(7.95,-1.02),'Rwanda':(-1.94,29.87),'Other':(0,20)}
ROLE_NAMES={'admin':'Administrator','research':'Field health worker','health':'Field health worker'}
PUBLIC=os.environ.get("SCHISTO_PUBLIC_DEMO")=="1"
ADMIN_CODE="DemoAccess2026" if PUBLIC else "21"
CLASSROOM=True  # Local-only presentation; do not expose through a tunnel.
HOSTS=['B. pfeifferi (Biomphalaria)','Other Biomphalaria','Bulinus','Oncomelania','Neotricula','Other / species unknown']
HOST_URL='https://iris.who.int/handle/10665/254641'
CLASS_ADMIN='Demo Administrator'
STANDARD='Common survey items and methods documented'
CLIN_STATUS=['New consultation request','Under review','Arranging a visit with the resident','Field review completed','Referred to a health facility']
CDC_PREVENT='https://www.cdc.gov/schistosomiasis/prevention/'
CDC_TEST='https://www.cdc.gov/schistosomiasis/hcp/diagnosis-testing/'
CDC_TREAT='https://www.cdc.gov/schistosomiasis/hcp/treatment/'
CDC_WATER='https://www.cdc.gov/water-emergency/about/'

def db5(path=None):
    p=Path(path or DB); p.parent.mkdir(parents=True,exist_ok=True)
    c=conn(p)
    c.row_factory=sqlite3.Row
    c.executescript("\n    CREATE TABLE IF NOT EXISTS staff(name TEXT PRIMARY KEY COLLATE NOCASE,role TEXT NOT NULL,salt TEXT NOT NULL,digest TEXT NOT NULL,active INTEGER NOT NULL DEFAULT 1);\n    CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,stamp TEXT,actor TEXT,action TEXT,ref TEXT);\n    CREATE TABLE IF NOT EXISTS attempts(name TEXT PRIMARY KEY,number INTEGER,started REAL);\n    CREATE TABLE IF NOT EXISTS snail5(id INTEGER PRIMARY KEY,stamp TEXT,country TEXT,region TEXT,lat REAL,lon REAL,photo BLOB,status TEXT NOT NULL DEFAULT 'Pending review');\n    CREATE TABLE IF NOT EXISTS referral5(id INTEGER PRIMARY KEY,stamp TEXT,ticket TEXT UNIQUE,assignee TEXT COLLATE NOCASE,country TEXT,region TEXT,summary TEXT,photo BLOB,status TEXT);\n    CREATE TABLE IF NOT EXISTS facilities5(id INTEGER PRIMARY KEY,name TEXT,country TEXT,region TEXT,lat REAL,lon REAL,source TEXT,actor TEXT);\n    CREATE TABLE IF NOT EXISTS resident8(id INTEGER PRIMARY KEY,alias TEXT UNIQUE COLLATE NOCASE,salt TEXT NOT NULL,digest TEXT NOT NULL,created TEXT NOT NULL);\n    CREATE TABLE IF NOT EXISTS resident_case8(ticket TEXT PRIMARY KEY,resident_id INTEGER NOT NULL);\n    CREATE TABLE IF NOT EXISTS removed_staff8(name TEXT PRIMARY KEY COLLATE NOCASE,stamp TEXT NOT NULL,actor TEXT NOT NULL);\n    CREATE TABLE IF NOT EXISTS snail_location8(id INTEGER PRIMARY KEY,source TEXT NOT NULL);\n    ")
    return c

def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
@contextlib.contextmanager
def db_session(path=None):
    c=db5(path)
    try:
        with c: yield c
    finally: c.close()

def valid_name(name): return isinstance(name,str) and 1<=len(name.strip())<=70 and not any(ord(ch)<32 for ch in name)
def digest(code,salt): return hashlib.pbkdf2_hmac('sha256',code.encode(),bytes.fromhex(salt),240000).hex()
def audit(c,actor,action,ref=''): c.execute('INSERT INTO audit(stamp,actor,action,ref) VALUES(?,?,?,?)',(now(),actor,action,str(ref)))
def create_staff(name,role,code=None,path=None):
    name=name.strip()
    if not valid_name(name) or role not in ROLE_NAMES: raise ValueError('Check the name or role.')
    code=code or secrets.token_urlsafe(15)
    if len(code)<12 or len(code)>200: raise ValueError('Access codes must be 12–200 characters.')
    salt=secrets.token_hex(16)
    with db_session(path) as c:
        c.execute('INSERT INTO staff(name,role,salt,digest) VALUES(?,?,?,?)',(name,role,salt,digest(code,salt)))
        audit(c,'Administrator','Account created',name)
    return code

def setup_classroom(path=None):
    if not CLASSROOM: return
    with db_session(path) as c:
        c.execute('CREATE TABLE IF NOT EXISTS settings6(k TEXT PRIMARY KEY,v TEXT)')
        c.execute('BEGIN IMMEDIATE')
        if c.execute("SELECT v FROM settings6 WHERE k='classroom_initialized'").fetchone(): return
        salt=secrets.token_hex(16)
        c.execute("INSERT INTO staff(name,role,salt,digest,active) VALUES(?,?,?,?,1) ON CONFLICT(name) DO UPDATE SET role=excluded.role,salt=excluded.salt,digest=excluded.digest,active=1",(CLASS_ADMIN,'admin',salt,digest(ADMIN_CODE,salt)))
        c.execute("UPDATE staff SET active=0 WHERE name='Admin' COLLATE NOCASE")
        c.execute("DELETE FROM attempts WHERE name=?",(CLASS_ADMIN.casefold(),))
        c.execute("INSERT INTO settings6 VALUES('classroom_initialized','yes')")
        audit(c,CLASS_ADMIN,'Local demonstration administrator setup')

def init_admin(path=None):
    # No cloud environment variables are consulted in the English presentation edition.
    # Initialize the local database once without deleting any existing records.
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        c.execute('CREATE TABLE IF NOT EXISTS settings6(k TEXT PRIMARY KEY,v TEXT)')
        row=c.execute('SELECT role,salt,digest,active FROM staff WHERE name=?',(CLASS_ADMIN,)).fetchone()
        valid=bool(row and row['role']=='admin' and row['active'] and hmac.compare_digest(digest(ADMIN_CODE,row['salt']),row['digest']))
        if not valid:
            salt=secrets.token_hex(16)
            c.execute("INSERT INTO staff(name,role,salt,digest,active) VALUES(?,?,?,?,1) ON CONFLICT(name) DO UPDATE SET role=excluded.role,salt=excluded.salt,digest=excluded.digest,active=1",(CLASS_ADMIN,'admin',salt,digest(ADMIN_CODE,salt)))
            c.execute('DELETE FROM attempts WHERE name=?',(CLASS_ADMIN.casefold(),))
            audit(c,CLASS_ADMIN,'V9 local administrator initialized')
        c.execute("INSERT OR IGNORE INTO settings6 VALUES('v9_local_initialized','yes')")

def staff_list(role=None,path=None):
    with db_session(path) as c:
        q='SELECT name,role,active FROM staff WHERE active=1'
        return [dict(x) for x in c.execute(q+(' AND role=?' if role else ''),(role,) if role else ()).fetchall()]

def login(name,code,path=None):
    if not valid_name(name) or len(code)>200: return None
    if PUBLIC and len(code)<12: return None
    if name.strip().casefold()==CLASS_ADMIN.casefold() and code==ADMIN_CODE and not CLASSROOM: return None
    key=name.strip().casefold()
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        a=c.execute('SELECT number,started FROM attempts WHERE name=?',(key,)).fetchone()
        t=time.time(); n=a[0] if a and t-a[1]<300 else 0; start=a[1] if n else t
        if n>=8: return None
        row=c.execute('SELECT * FROM staff WHERE name=? AND active=1',(name.strip(),)).fetchone()
        calc=digest(code,row['salt'] if row else '00'*16)
        if row and hmac.compare_digest(calc,row['digest']):
            c.execute('DELETE FROM attempts WHERE name=?',(key,)); audit(c,row['name'],'Sign in')
            return {'name':row['name'],'role':row['role']}
        c.execute('INSERT OR REPLACE INTO attempts VALUES(?,?,?)',(key,n+1,start))
        return None

def authorized(user,roles,path=None):
    if not user or user.get('role') not in roles: return False
    if user.get('name')==CLASS_ADMIN and not CLASSROOM and not PUBLIC: return False
    with db_session(path) as c:
        r=c.execute('SELECT role FROM staff WHERE name=? AND active=1',(user.get('name'),)).fetchone()
        return bool(r and r[0]==user['role'])

def rows5(query,args=(),path=None):
    with db_session(path) as c: return [dict(r) for r in c.execute(query,args).fetchall()]

def valid_loc(country,region,point):
    if not country.strip() or not region.strip() or len(country)>100 or len(region)>160: raise ValueError('Enter the country and a public locality name.')
    if point is None: raise ValueError('Choose a public location on the map.')
    lat,lon=map(float,point)
    if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat)>90 or abs(lon)>180: raise ValueError('Check the map location.')
    return round(lat,3),round(lon,3)

def clean_photo(raw):
    from PIL import Image,ImageOps
    if not raw: return None
    if len(raw)>8*1024*1024: raise ValueError('Attach a photo of 8 MB or less.')
    with Image.open(BytesIO(raw)) as im:
        if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>20000000: raise ValueError('Unsupported photo format or size.')
        im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((1000,1000))
        out=BytesIO(); im.save(out,format='JPEG',quality=84); return out.getvalue()

def add_snail(country,region,point,photo,path=None,location_source='Public sighting location'):
    if not country.strip() or not region.strip() or len(region)>160 or len(country)>100: raise ValueError('Enter the country and sighting location.')
    lat,lon=valid_loc(country,region,point) if point is not None else (None,None)
    pic=clean_photo(photo)
    if not pic: raise ValueError('Attach a snail photo.')
    with db_session(path) as c:
        cur=c.execute('INSERT INTO snail5(stamp,country,region,lat,lon,photo) VALUES(?,?,?,?,?,?)',(now(),country,region,lat,lon,pic))
        c.execute('INSERT INTO snail_location8 VALUES(?,?)',(cur.lastrowid,location_source if point else 'No coordinates'))
        return cur.lastrowid

def review_snail(user,rid,status,path=None):
    if not authorized(user,('admin','research','health'),path): raise PermissionError('Permission denied')
    if status not in ('Publicly reviewed','Dismissed'): raise ValueError('Invalid status')
    with db_session(path) as c:
        cur=c.execute('UPDATE snail5 SET status=? WHERE id=? AND status="Pending review"',(status,rid))
        if not cur.rowcount: raise ValueError('This report has already been reviewed.')
        audit(c,user['name'],'Snail '+status,rid)

def add_referral(assignee,country,region,summary,photo=None,path=None,resident_id=None):
    if not valid_name(assignee) or not country or not region or len(region)>160 or len(country)>100: raise ValueError('Check country, area and assigned worker.')
    if assignee not in [a['name'] for a in staff_list(path=path) if a['role'] in ('health','admin','research') and (CLASSROOM or PUBLIC or a['name']!=CLASS_ADMIN)]: raise ValueError('Select a registered health worker.')
    if PUBLIC and (photo or summary.get('guidance')): raise ValueError('The public demo does not store personal specimen photos or individual symptom questionnaires.')
    pic=clean_photo(photo); ticket=secrets.token_hex(8).upper()
    with db_session(path) as c:
        c.execute('INSERT INTO referral5(stamp,ticket,assignee,country,region,summary,photo,status) VALUES(?,?,?,?,?,?,?,?)',(now(),ticket,assignee,country,region,json.dumps(summary,ensure_ascii=False),pic,CLIN_STATUS[0]))
        if resident_id is not None:
            if not c.execute('SELECT 1 FROM resident8 WHERE id=?',(resident_id,)).fetchone(): raise ValueError('Resident account not found.')
            c.execute('INSERT INTO resident_case8 VALUES(?,?)',(ticket,resident_id))
    return ticket

def referrals(user,path=None):
    # Only specifically assigned health staff can see a private case, even admin/researcher cannot.
    if not authorized(user,('health','admin','research'),path): return []
    return rows5('SELECT id,stamp,ticket,assignee,country,region,summary,photo,status FROM referral5 WHERE assignee=? ORDER BY id DESC',(user['name'],),path)

def update_referral(user,rid,status,path=None):
    if not authorized(user,('health','admin','research'),path): raise PermissionError('Permission denied')
    if status not in CLIN_STATUS: raise ValueError('Invalid status')
    with db_session(path) as c:
        cur=c.execute('UPDATE referral5 SET status=? WHERE id=? AND assignee=?',(status,rid,user['name']))
        if not cur.rowcount: raise PermissionError('Not authorized for this case.')
        audit(c,user['name'],'Consultation status updated',rid)

def ticket_status(ticket,path=None):
    ticket=ticket.strip().upper()
    if len(ticket)!=16: return None
    with db_session(path) as c:
        r=c.execute('SELECT status FROM referral5 WHERE ticket=?',(ticket.strip().upper(),)).fetchone()
        return r[0] if r else None

def resident_create(alias,path=None):
    alias=alias.strip()
    if not valid_name(alias) or len(alias)>40: raise ValueError('Enter a unique alias of 40 characters or fewer.')
    code=secrets.token_urlsafe(12); salt=secrets.token_hex(16)
    with db_session(path) as c:
        cur=c.execute('INSERT INTO resident8(alias,salt,digest,created) VALUES(?,?,?,?)',(alias,salt,digest(code,salt),now()))
        return {'id':cur.lastrowid,'alias':alias},code

def resident_auth(alias,code,path=None):
    alias=alias.strip()
    if not valid_name(alias) or not 1<=len(code)<=200: return None
    key='resident8:'+alias.casefold()
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        a=c.execute('SELECT number,started FROM attempts WHERE name=?',(key,)).fetchone()
        t=time.time(); n=a[0] if a and t-a[1]<300 else 0; start=a[1] if n else t
        if n>=8: return None
        row=c.execute('SELECT id,alias,salt,digest FROM resident8 WHERE alias=?',(alias,)).fetchone()
        calc=digest(code,row['salt'] if row else '00'*16)
        if row and hmac.compare_digest(calc,row['digest']):
            c.execute('DELETE FROM attempts WHERE name=?',(key,))
            return {'id':row['id'],'alias':row['alias']}
        c.execute('INSERT OR REPLACE INTO attempts VALUES(?,?,?)',(key,n+1,start))
        return None

def resident_cases(resident_id,path=None):
    return rows5('SELECT r.stamp,r.ticket,r.region,r.status FROM referral5 r JOIN resident_case8 q ON r.ticket=q.ticket WHERE q.resident_id=? ORDER BY r.id DESC',(int(resident_id),),path)

def resident_link(resident_id,ticket,path=None):
    ticket=ticket.strip().upper()
    if len(ticket)!=16: raise ValueError('Check the existing reference number.')
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        if not c.execute('SELECT 1 FROM resident8 WHERE id=?',(resident_id,)).fetchone(): raise ValueError('Resident account not found.')
        if not c.execute('SELECT 1 FROM referral5 WHERE ticket=?',(ticket,)).fetchone(): raise ValueError('No matching reference number.')
        owner=c.execute('SELECT resident_id FROM resident_case8 WHERE ticket=?',(ticket,)).fetchone()
        if owner and owner[0]!=resident_id: raise ValueError('This reference number is already linked to another account.')
        c.execute('INSERT OR IGNORE INTO resident_case8 VALUES(?,?)',(ticket,resident_id))

def resident_account_ui(st):
    user=st.session_state.get('resident8_user')
    if user and time.time()-st.session_state.get('resident8_time',0)>3600:
        st.session_state.pop('resident8_user',None); st.session_state.pop('resident8_code',None); user=None
    with st.expander('👤 My consultation account (optional)',expanded=bool(user)):
        if user:
            st.write('Signed in as: '+user['alias'])
            if st.session_state.get('resident8_code'):
                st.success('Save the personal access code below. You can sign in again with the same alias and code while this demonstration database is available.')
                st.code(st.session_state['resident8_code'])
                st.download_button('Save my access information',user['alias']+'\n'+st.session_state['resident8_code'],'my_access_information.txt')
            if st.button('Resident sign out'):
                for k in ('resident8_user','resident8_time','resident8_code','ticket5','guidance5'): st.session_state.pop(k,None)
                st.rerun()
        else:
            st.caption('Use a unique alias rather than your real name, and a personal access code to return. A reference number can also be checked without an account.')
            action=st.radio('Account options',['Sign in to an existing account','Create a new account'],horizontal=True,key='resident8_action')
            alias=st.text_input('Resident alias (not a real name)',key='resident8_alias',placeholder='Example: Resident018')
            if action=='Sign in to an existing account':
                code=st.text_input('My personal access code',type='password',key='resident8_pass')
                if st.button('Sign in to my consultation account'):
                    result=resident_auth(alias,code)
                    if result:
                        st.session_state['resident8_user']=result; st.session_state['resident8_time']=time.time(); st.rerun()
                    else: st.error('Check the alias and code. If repeated attempts fail, try again after five minutes.')
            elif st.button('Create resident account'):
                try:
                    check_resident_access(st)
                    result,code=resident_create(alias)
                    st.session_state['resident8_user']=result; st.session_state['resident8_time']=time.time(); st.session_state['resident8_code']=code; st.rerun()
                except sqlite3.IntegrityError: st.error('This alias is already registered. Choose another alias or use your existing access code.')
                except Exception as e: st.error(str(e))
    return user

def symptom_advice(s):
    out=[]
    if set(s)&{'Abdominal pain','Diarrhoea','Blood in stool'}: out.append(('Assessment for intestinal schistosomiasis needed','A stool egg examination may be considered. Other intestinal infections, haemorrhoids and other bowel conditions can also cause these symptoms.'))
    if set(s)&{'Blood in urine','Pain when urinating'}: out.append(('Assessment for urogenital schistosomiasis needed','A urine egg examination may be considered. Urinary tract infection, stones and other causes also need assessment.'))
    if set(s)&{'Fever or chills','Muscle pain or cough','Skin rash or itching'}: out.append(('Assessment for acute schistosomiasis or another infection needed','Tell the health worker when freshwater exposure occurred. Fever may also result from malaria or other conditions and requires assessment.'))
    if 'Abdominal swelling or oedema' in s: out.append(('Assessment for possible liver or spleen complications','Seek care as soon as possible. Clinical examination and, if indicated, ultrasound may be considered.'))
    if not out: out.append(('Symptoms alone cannot establish a diagnosis','Asymptomatic infection is possible. If you have had freshwater exposure in an endemic area, consult a health facility.'))
    return out

def reverse_public_place(point,path=None):
    import urllib.parse, urllib.request
    lat,lon=map(float,point)
    endpoint=os.environ.get('SCHISTO_REVERSE_URL','https://nominatim.openstreetmap.org/reverse')
    if not endpoint.startswith('https://'): raise ValueError('HTTPS map service required')
    key=endpoint+f'|{lat:.3f},{lon:.3f}'
    with conn(path) as c:
        c.execute('CREATE TABLE IF NOT EXISTS geocache(q TEXT PRIMARY KEY,data TEXT NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS georate(id INTEGER PRIMARY KEY,started REAL)')
        c.execute('BEGIN IMMEDIATE')
        old=c.execute('SELECT data FROM geocache WHERE q=?',(key,)).fetchone()
        if old: return json.loads(old[0])
        old=c.execute('SELECT started FROM georate WHERE id=1').fetchone()
        if old: time.sleep(max(0,1.1-(time.time()-old[0])))
        c.execute('INSERT OR REPLACE INTO georate VALUES(1,?)',(time.time(),))
        url=endpoint+'?'+urllib.parse.urlencode({'lat':round(lat,3),'lon':round(lon,3),'format':'jsonv2','zoom':13,'addressdetails':1,'accept-language':'en'})
        req=urllib.request.Request(url,headers={'User-Agent':'SchistoGuard-AI-Classroom/6.0 (public locality lookup)','Accept':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=5) as res: raw=json.loads(res.read(1000000))
            a=raw.get('address',{})
            name=next((a[k] for k in ('village','town','city','municipality','suburb','county','state') if a.get(k)),None)
            result={'name':str(name or raw.get('name') or '')[:140], 'country':str(a.get('country',''))}
        except Exception:
            c.commit(); return {'name':'','country':''}
        c.execute('INSERT OR REPLACE INTO geocache VALUES(?,?)',(key,json.dumps(result,ensure_ascii=False)))
        return result

def location_ui(st,key,country,region):
    import folium
    from folium.plugins import LocateControl
    from streamlit_folium import st_folium
    # Changing the search text must not erase an existing location selection.
    if st.session_state.get(key+'_country')!=country:
        for suffix in ('_results','_center','_point','_maprev','_last','_name'): st.session_state.pop(key+suffix,None)
        st.session_state[key+'_country']=country
    st.caption('Search or select only public villages, riverbanks or ponds. Do not select a home address.')
    if st.button('🔎 Search locality',key=key+'_search'):
        try:
            if not region.strip() or not country.strip(): raise ValueError('Enter a locality name first.')
            cand=geocode_public_place(region,country); st.session_state[key+'_results']=cand
            if not cand: st.warning('No search results. Select the map directly or enter the locality name.')
        except Exception as e: st.warning(str(e))
    candidates=st.session_state.get(key+'_results',[])
    if candidates:
        i=st.selectbox('Search results',range(len(candidates)),format_func=lambda i:candidates[i]['name'],key=key+'_pick')
        if st.button('Select this locality',key=key+'_centerbtn'):
            p=candidates[i]; pt=(p['lat'],p['lon'])
            st.session_state[key+'_center']=pt; st.session_state[key+'_point']=pt
            st.session_state[key+'_name']=p['name'].split(',')[0].strip()[:140]
            st.session_state[key+'_maprev']=st.session_state.get(key+'_maprev',0)+1
            st.session_state.pop(key+'_last',None)
    center=st.session_state.get(key+'_center',COUNTRIES.get(country,(0,20)))
    point=st.session_state.get(key+'_point')
    m=folium.Map(location=center,zoom_start=13 if key+'_center' in st.session_state else (6 if country in COUNTRIES else 3),tiles='OpenStreetMap',control_scale=True)
    LocateControl(auto_start=False,flyTo=True,strings={'title':'Go to current location (GPS)'}).add_to(m)
    if point: folium.Marker(point,tooltip='Selected location').add_to(m)
    event=st_folium(m,key=key+'_map_'+str(st.session_state.get(key+'_maprev',0)),height=340,use_container_width=True,returned_objects=['last_clicked'])
    click=event.get('last_clicked') if event else None
    if click:
        val=(float(click['lat']),float(click['lng']))
        if val!=st.session_state.get(key+'_last'):
            st.session_state[key+'_last']=val; st.session_state[key+'_point']=val; point=val
            info=reverse_public_place(val)
            st.session_state[key+'_name']=info['name'] or ''
            if info.get('country') and info['country'].casefold()!=country.casefold():
                st.warning('Map search returned '+info['country']+'. Check that it matches the selected country.')
    if point:
        found=st.session_state.get(key+'_name','')
        st.success('📍 '+(found or 'Location selected. Confirm the locality name below.'))
    else: st.info('Click the map or use the locality search.')
    st.caption('© OpenStreetMap contributors · Nominatim public locality search')
    with st.expander('If the map cannot connect'):
        st.markdown('[Search in OpenStreetMap](https://www.openstreetmap.org/search?'+urlencode({'query':region+', '+country})+')')
        if st.checkbox('Enter coordinates manually (optional)',key=key+'_manual'):
            lat=st.number_input('Latitude',-90.,90.,float((point or center)[0]),format='%.5f',key=key+'_lat')
            lon=st.number_input('Longitude',-180.,180.,float((point or center)[1]),format='%.5f',key=key+'_lon')
            if st.button('Apply coordinates',key=key+'_apply'):
                point=(lat,lon); st.session_state[key+'_point']=point
                st.session_state[key+'_name']=reverse_public_place(point)['name']
    return point

def confirmed_region(st,key,search,point=None,label='Survey locality name'):
    found=st.session_state.get(key+'_name','')
    suggested=found or search
    sig=(suggested,point)
    if st.session_state.get(key+'_region_sig')!=sig:
        st.session_state[key+'_region_sig']=sig
        st.session_state[key+'_confirmed']=suggested
    return st.text_input(label,key=key+'_confirmed',placeholder='Select on map or enter manually').strip()

def pick_country(st,key):
    country=st.selectbox('Country',list(COUNTRIES),key=key+'country')
    return st.text_input('Other country name',key=key+'other').strip() if country=='Other' else country

def shared_entries(path=None):
    sn=rows5('SELECT s.id,s.country,s.region,s.lat,s.lon,s.status,s.stamp,l.source AS location_source FROM snail5 s LEFT JOIN snail_location8 l ON l.id=s.id WHERE s.status!="Dismissed" ORDER BY s.id DESC',path=path)
    records=get_records(path)
    items=[]
    for x in sn:
        items.append({'id':f"S{x['id']}",'country':x['country'],'region':x['region'],'lat':x['lat'],'lon':x['lon'],'type':'Snail sighting','status':'Sighting reviewed · infection Unverified' if x['status']=='Publicly reviewed' else 'Community report · species/infection Unverified','value':'Sighting report','date':x['stamp'][:10],'location_source':x.get('location_source') or 'Existing location record','color':'#d97706'})
    for x in records.to_dict('records'):
        actual=x['kind']=='observation'
        status=('Source verified' if x['approved'] else 'New observation · Unverified') if actual else 'Simulated condition · not actual risk'
        value=x.get('prevalence') if actual else x.get('prediction_at_submission')
        kind='Field survey submission' if actual else 'AI estimate / Simulated data'
        if not actual and pd.notna(x.get('prevalence')): kind='Simulated examination data'; value=x['prevalence']
        if pd.isna(value): value='No value available'
        else: value=f'{float(value):.1f}%'
        items.append({'id':f"R{x['record_id']}",'country':x['country'],'region':x['site'],'lat':x.get('latitude'),'lon':x.get('longitude'),'type':kind,'status':status,'value':value,'date':x['stamp'][:10],'host':str(x.get('snail_taxon','B. pfeifferi (previous record)')) if pd.notna(x.get('snail_taxon')) else 'B. pfeifferi (previous record)','year':str(x.get('survey_year','')) if pd.notna(x.get('survey_year')) else '', 'color':('#2563eb' if actual and x['approved'] else '#0d9488' if actual else '#7c3aed')})
    return sorted(items,key=lambda x:x['date'],reverse=True)

def show_public_map(st,key='public',country=None):
    import folium
    from streamlit_folium import st_folium
    items=shared_entries()
    countries=sorted({x['country'] for x in items}|({country} if country else set()))
    selection=st.selectbox('Area filter',['All areas']+countries,key=key+'_filter')
    show_scenario=st.checkbox('Include AI estimates and Simulated data',value=True,key=key+'_scenario')
    rows=[r for r in items if (selection=='All areas' or r['country']==selection) and (show_scenario or not r['type'].startswith(('AI','Simulated')))]
    st.caption('🔵 Source-verified survey · 🟢 New survey (Unverified) · 🟠 Snail report · 🟣 AI/Simulated data. Colours represent data categories, not actual risk levels.')
    coords=[(r['lat'],r['lon']) for r in rows if pd.notna(r['lat']) and pd.notna(r['lon'])]
    m=folium.Map(location=coords[0] if coords else COUNTRIES.get(country,(1.37,32.29)),zoom_start=10 if coords else 5,tiles='OpenStreetMap')
    for r in sorted(rows,key=lambda r:r['type']=='Snail sighting'):
        if pd.isna(r['lat']) or pd.isna(r['lon']): continue
        label=html.escape(f"{r['region']} · {r['type']} · {r['value']} · {r['status']}")
        if r['type']=='Snail sighting':
            folium.Marker([r['lat'],r['lon']],icon=folium.Icon(color='orange',icon='info-sign'),tooltip=label,popup=label).add_to(m)
        else: folium.CircleMarker([r['lat'],r['lon']],radius=10,color=r['color'],fill=True,fill_opacity=.82,tooltip=label,popup=label).add_to(m)
    if len(coords)>1: m.fit_bounds(coords,max_zoom=11)
    sig=hashlib.sha256(json.dumps([(r['id'],r['lat'],r['lon'],r['status']) for r in rows],default=str).encode()).hexdigest()[:12]
    st_folium(m,key=key+'_map_'+sig,height=430,use_container_width=True,returned_objects=[])
    a,b,c=st.columns(3)
    a.metric('Field survey',sum(x['type']=='Field survey submission' for x in rows))
    b.metric('Snail reports',sum(x['type']=='Snail sighting' for x in rows))
    c.metric('AI / Simulated data',sum(x['type'].startswith(('AI','Simulated')) for x in rows))
    if rows:
        st.dataframe(pd.DataFrame([{'ID':r['id'],'Country':r['country'],'Area':r['region'],'Data':r['type'],'Value':r['value'],'Survey year':r.get('year',''),'Snail taxon':r.get('host','Unverified'),'Status':r['status'],'Map location':'Displayed' if pd.notna(r['lat']) and pd.notna(r['lon']) else 'Locality name only'} for r in rows]),hide_index=True,use_container_width=True)
    else: st.info('No records yet.')
    missing=sum(pd.isna(r['lat']) or pd.isna(r['lon']) for r in rows)
    if missing: st.info(f'Records without coordinates: {missing} appear in the list. A worker may assign the public location in Shared data management.')
    st.caption('New entries are reflected immediately in the shared data. The display refreshes approximately every 10 seconds.')

def dist_km(a,b):
    p,q=map(math.radians,[a[0],b[0]]); x=q-p; y=math.radians(b[1]-a[1])
    h=math.sin(x/2)**2+math.cos(p)*math.cos(q)*math.sin(y/2)**2
    return 6371*2*math.asin(math.sqrt(min(1,h)))

def facilities_ui(st,country,region,point):
    st.subheader('🏥 Find nearby health facilities')
    fs=rows5('SELECT name,region,lat,lon,source FROM facilities5 WHERE country=?',(country,))
    if point and fs:
        fs.sort(key=lambda x:dist_km(point,(x['lat'],x['lon'])))
        for f in fs[:3]:
            with st.container(border=True):
                st.write('**'+f['name']+'**'); st.write(f['region']+' · Approximate straight-line distance: '+str(round(dist_km(point,(f['lat'],f['lon'])),1))+' km')
                st.caption('Registration source: '+f['source']+' · Verify opening status and testing availability before visiting.')
                st.link_button('View facility on map',f"https://www.openstreetmap.org/?mlat={f['lat']}&mlon={f['lon']}#map=16/{f['lat']}/{f['lon']}")
        st.caption('Registered facilities are ordered by straight-line distance, not travel distance or transport routes.')
    else: st.info('Verified facility data for this area are limited. Ask a health worker about nearby testing facilities.')
    st.link_button('Find nearby health facilities in OpenStreetMap','https://www.openstreetmap.org/search?'+urlencode({'query':'health centre, '+region+', '+country}))
    st.caption('The app does not verify hours or testing availability of external map results.')

def timing(st,label,key):
    mode=st.radio(label,['Exact date remembered','Approximate days ago','Unknown / not applicable'],horizontal=True,key=key+'mode')
    if mode=='Exact date remembered':
        d=st.date_input('Date',date.today(),min_value=date.today()-timedelta(days=3650),max_value=date.today(),key=key+'date'); return str(d)
    if mode=='Approximate days ago':
        return str(st.number_input('How many days ago?',0,3650,7,key=key+'days'))+' days ago'
    return 'Unknown / not applicable'

def prevention(st):
    st.subheader('🛡️ Prevention measures')
    for title,body in [
        ('💧 Drinking water','Prioritise safe water. Bring water obtained from rivers or lakes to a rolling boil (about 100°C at sea level) for at least one minute, or three minutes at elevations above about 1,981 metres. Cool it and store it in a clean covered container. Boiling does not remove chemical contamination.'),
        ('🛁 Bathing and washing','Use water from a safe supply. If water for bathing is unsafe, bring it to a rolling boil for at least one minute and allow it to cool sufficiently to avoid burns. Use safe water on land rather than entering freshwater.'),
        ('🚻 Sanitation','Use toilets or latrines and avoid urinating or defecating near rivers and lakes. Request improvements to shared sanitation and water facilities.'),
        ('🩺 Testing and treatment','In endemic areas, participate in local testing and preventive treatment programmes. Qualified health professionals can assess whether praziquantel is appropriate and when to use it. This app does not prescribe medication or doses.')]:
        with st.container(border=True): st.markdown('**'+title+'**'); st.write(body)
    st.markdown('[WHO schistosomiasis information]('+WHO+') · [CDC prevention guidance]('+CDC_PREVENT+') · [Boiling at altitude]('+CDC_WATER+') · [Testing]('+CDC_TEST+') · [Treatment]('+CDC_TREAT+')')

def check_resident_access(st):
    if PUBLIC and not hmac.compare_digest(str(st.session_state.get('resident_access7','')),os.environ.get('SCHISTO_ACCESS_CODE','DemoAccess2026')):
        raise ValueError('Enter the demonstration access code issued by the operator to submit reports.')

def fallback_coords(country,region):
    # Use a public named locality, never a fabricated or guessed coordinate.
    if not region.strip(): return None
    try:
        candidates=geocode_public_place(region,country)
        if len(candidates)==1 and candidates[0]['name'].split(',')[0].strip().casefold()==region.strip().casefold():
            return candidates[0]['lat'],candidates[0]['lon']
    except Exception: pass
    return None

def resident5(st):
    st.markdown('<div class="sg-hero"><h1>🏡 Our village, safe water</h1><p>Explore symptoms and ask a health worker for guidance.</p></div>',unsafe_allow_html=True)
    st.warning('Research demonstration, not field-validated. Do not enter real patient names, home addresses or personal information. Symptom guidance does not provide diagnosis or emergency contact.')
    c=pick_country(st,'resident'); region=st.text_input('Village or administrative area',key='resident_region',placeholder='Jinja')
    village_point=None
    if st.checkbox('📍 Choose a public village location (optional)'):
        village_point=location_ui(st,'village_start',c,region)
    if village_point: region=confirmed_region(st,'village_start',region,village_point,'Confirmed village name')
    names=[a['name'] for a in staff_list() if a['role'] in ('health','admin','research') and (CLASSROOM or PUBLIC or a['name']!=CLASS_ADMIN)]
    if CLASSROOM and CLASS_ADMIN in names: names=[CLASS_ADMIN]+[n for n in names if n!=CLASS_ADMIN]
    assignee=st.selectbox('Assigned health worker (not required for snail reports)',names or [None],format_func=lambda x:x or 'No health workers registered yet.',key='resident_staff6')
    if not names: st.info('Consultations become available once an administrator registers a health worker.')
    if PUBLIC: st.text_input('Demonstration access code (not required for viewing the map)',type='password',key='resident_access7',value='DemoAccess2026')
    resident_user=resident_account_ui(st)
    nav=st.radio('How can we help?',['Symptoms and prevention','Report a snail sighting','Request a health consultation','Village map','Check consultation status'],horizontal=True)
    if nav=='Symptoms and prevention':
        exposed=st.radio('Has your skin contacted a river, lake or pond?',['Yes','No','Not sure'],index=None)
        exposure=timing(st,'Last freshwater exposure','exposure') if exposed in ('Yes','Not sure') else 'None'
        suspect=st.radio('Do you have symptoms or suspect schistosomiasis?',['Yes','No','Not sure'],index=None)
        s=[]; onset='Unknown / not applicable'
        if suspect in ('Yes','Not sure'):
            s=st.multiselect('Select symptoms',['Skin rash or itching','Fever or chills','Muscle pain or cough','Abdominal pain','Diarrhoea','Blood in stool','Blood in urine','Pain when urinating','Abdominal swelling or oedema','Fatigue or weight loss'])
            onset=timing(st,'When symptoms began','onset')
        urgent=st.radio('Difficulty breathing, heavy bleeding, severe abdominal pain, altered consciousness or seizures?',['Yes','No','Not sure'],index=None)
        if urgent=='Yes': st.error('Seek immediate local emergency care. Do not wait for an app response or visit.')
        if st.button('View health guidance',type='primary',disabled=exposed is None or suspect is None or urgent is None):
            st.session_state['guidance5']={'symptoms':s,'exposure':exposure,'onset':onset,'urgent':urgent,'exposed':exposed,'suspect':suspect}
        g=st.session_state.get('guidance5')
        if g and g=={'symptoms':s,'exposure':exposure,'onset':onset,'urgent':urgent,'exposed':exposed,'suspect':suspect}:
            st.subheader('Conditions a health facility may assess')
            if set(s)&{'Blood in stool','Blood in urine','Abdominal swelling or oedema','Fever or chills'}: st.warning('Seek medical care as soon as possible. Severe bleeding, abdominal pain or breathing difficulties require urgent care.')
            st.caption('These items are based on the selected symptoms. They do not indicate an infection probability or confirmed diagnosis.')
            for title,body in symptom_advice(s):
                with st.container(border=True): st.write('**'+title+'**'); st.write(body)
            st.info('Infection may occur without symptoms after freshwater exposure. Early tests can be negative depending on timing and method; a qualified clinician can decide whether to repeat testing.')
            if urgent=='Not sure': st.warning('If unsure whether symptoms are severe, seek prompt professional advice.')
            prevention(st)
        if st.checkbox('Select my village on the map and view nearby health facilities'):
            pt=village_point or location_ui(st,'resident_center',c,region); facilities_ui(st,c,region,pt)
    elif nav=='Report a snail sighting':
        st.subheader('🐌 Freshwater snail photo')
        st.caption('A photo alone cannot confirm species or infection. Do not handle or collect snails.')
        p=st.file_uploader('Previously taken snail photo',type=['png','jpg','jpeg','webp'],key='snail_photo')
        if p:
            try: st.image(clean_photo(p.getvalue()),caption='Photo preview · species and infection Unverified',width=280)
            except Exception as e: st.error(str(e))
        if st.checkbox('Take photo from a safe distance'):
            shot=st.camera_input('Snail photo'); p=shot or p
            if shot: st.image(shot,width=280)
        pt=location_ui(st,'snail_location',c,region)
        if not pt and village_point:
            if st.checkbox('I confirm the sighting is near the public village centre. Record that approximate location.'): pt=village_point
        report_region=confirmed_region(st,'snail_location',region,pt,'Name of the village, river or pond')
        if not pt: st.warning('Choose the sighting location on the map to display a marker. Otherwise the app searches for a public locality centre; uncertain locations appear only in the list.')
        consent=st.checkbox('This is a public freshwater site, and the photo contains no faces, addresses or personal information. I agree to immediate display of the public sighting location.')
        if st.button('Submit sighting report',type='primary'):
            st.session_state.pop('last_snail6',None)
            try:
                if not p: raise ValueError('Attach a snail photo.')
                if not consent: raise ValueError('Check consent to share the photo and location.')
                check_resident_access(st)
                locsource='Public sighting location selected' if pt else 'Approximate public locality centre'
                pt=pt or fallback_coords(c,report_region)
                rid=add_snail(c,report_region,pt,p.getvalue(),location_source=locsource); st.session_state['last_snail6']=rid
                st.session_state['last_snail8_mapped']=bool(pt)
            except Exception as e: st.error(str(e))
        if st.session_state.get('last_snail6'):
            st.success('Sighting report #'+str(st.session_state['last_snail6'])+' received.')
            if st.session_state.get('last_snail8_mapped'): st.info('An orange marker appears on the shared map.')
            else: st.warning('Coordinates unverified: listed without a marker. The health worker can complete the location.')
    elif nav=='Request a health consultation':
        st.subheader('🩺 Request a testing or follow-up consultation')
        st.caption('Do not take new faecal photos or handle specimens. Only existing de-identified laboratory or demonstration images may be attached. A regular stool photo cannot identify eggs.')
        photo=None if PUBLIC else st.file_uploader('Existing de-identified specimen-related photo (optional)',type=['jpg','jpeg','png','webp'],key='clinical_img')
        if PUBLIC: st.caption('The public demonstration does not support real specimen images or transmission of individual questionnaires.')
        if photo:
            try: st.image(clean_photo(photo.getvalue()),caption='Attachment preview for assigned worker only · not an automated interpretation',width=260)
            except Exception as e: st.error(str(e))
        choice=st.radio('Request type',['Schistosomiasis testing advice','Review a suspected egg image','Discuss a follow-up visit'])
        g=st.session_state.get('guidance5')
        share_guidance=False if PUBLIC else st.checkbox("Share this session's symptom and exposure questionnaire (optional)",disabled=not bool(g))
        consent=st.checkbox('I agree to share village name, request type, photo and selected questionnaire only with the assigned worker. No real identifying information is included.')
        st.info('Home addresses and GPS are not stored for consultation requests. Give the reference number directly to the worker to arrange a visit. If medical care is needed, do not wait for an app response.')
        if st.button('Submit consultation request',type='primary'):
            st.session_state.pop('ticket5',None)
            try:
                if not assignee: raise ValueError('Select a health worker. Ask the administrator to register an account if necessary.')
                if not region.strip(): raise ValueError('Enter the village or administrative area above.')
                if not consent: raise ValueError('Check consent to share consultation information.')
                check_resident_access(st)
                code=add_referral(assignee,c,region,{'request':choice,'guidance':g if share_guidance else None},photo.getvalue() if photo else None,resident_id=resident_user['id'] if resident_user else None)
                st.session_state['ticket5']=code
            except Exception as e: st.error(str(e))
        if st.session_state.get('ticket5'):
            st.success('Request received — save the reference number and give it directly to the assigned worker.')
            st.code(st.session_state['ticket5'])
            st.download_button('Save reference number',st.session_state['ticket5'],'consultation_reference.txt')
            st.caption('Paste the number in Check consultation status. If you signed in to submit the request, it is also available in your account history.')
    elif nav=='Village map':
        @st.fragment(run_every='10s')
        def resident_live(): show_public_map(st,'resident_map',c)
        resident_live()
        st.button('Refresh map',key='resident_refresh')
    else:
        if resident_user:
            st.subheader('My consultations')
            @st.fragment(run_every='10s')
            def my_cases():
                cases=resident_cases(resident_user['id'])
                if not cases: st.info('No consultations linked to this account.')
                for r in cases:
                    with st.container(border=True):
                        st.write('**'+r['status']+'**'); st.caption(r['region']+' · '+r['stamp'][:10]); st.code(r['ticket'])
            my_cases()
            with st.expander('Link an earlier reference number to my account'):
                old=st.text_input('Previous reference number',type='password',key='resident8_old')
                if st.button('Link to my account'):
                    try: resident_link(resident_user['id'],old); st.success('Linked successfully'); st.rerun()
                    except Exception as e: st.error(str(e))
        st.subheader('Check by reference number')
        ticket=st.text_input('Reference number',value=st.session_state.get('ticket5',''),type='password',key='ticket_lookup6')
        if st.button('Check status'):
            result=ticket_status(ticket)
            if result: st.success(result)
            else: st.warning('No matching reference number.')

def show_prediction_result(st,result):
    if not result: return
    st.success('Record #' + str(result['id'])+' saved · added immediately to the shared map and list for all users.')
    if not result['mapped']: st.warning('Coordinates could not be confirmed. The record appears in the locality list. Select a location to display a map marker.')
    if result.get('observed') is not None: st.metric('Submitted test prevalence' if result['actual'] else 'Simulated test prevalence',f"{result['observed']:.1f}%")
    if result.get('pred') is None:
        st.info('No model is available for the selected snail or parasite species, so no AI estimate is displayed. The survey record has been saved.')
        return
    st.metric('Exploratory area prevalence estimate (not validated)',f"{result['pred']:.1f}%")
    if result['outside']: st.warning('Outside original training range: '+', '.join(result['outside'])+' — accuracy has not been established.')
    with st.expander('🔍 AI calculation · relative feature importance'):
        st.caption('Random Forest feature importance is expressed as a percentage of the total. It is not a percentage of infection causes or a fixed risk weight.')
        for name,weight in result['weights']:
            st.write(f'{name} · {weight:.1f}%')
            st.progress(max(0.,min(1.,weight/100)))
        st.write(result['notice'])
        st.caption('Mean absolute error in area-level cross-validation: '+f"{result['mae']:.2f} percentage points · Mean baseline {result['base_mae']:.2f}%p")
        if result['mae']>=result['base_mae']: st.warning('The model did not outperform the simple mean baseline in validation. Do not use it for real-world risk decisions.')
        else: st.caption('Cross-validation result only, not evidence from independent external field validation.')
        st.markdown('[Original published study]('+URL+') · [Feature importance explained](https://scikit-learn.org/stable/modules/permutation_importance.html)')
        explain(st,'Feature importance','MAE','User-input estimate')

def new_region(st,user):
    st.subheader('Field survey entry and AI estimate')
    c=pick_country(st,'researchnew'); search=st.text_input('Village or town name to search (optional)',key='newregion')
    pt=location_ui(st,'newregion_map',c,search)
    region=confirmed_region(st,'newregion_map',search,pt,'Survey locality name')
    kind=st.radio('Record type',['Field examination results','Simulated examination data','Environmental AI estimate'],horizontal=True)
    actual=kind.startswith('Field'); mock=kind.startswith('Simulated')
    st.caption('Entries appear immediately on the shared map. Field survey and Simulated records are displayed separately.')
    training=get_training(get_records(),True)
    with st.form('new_survey7'):
        st.markdown('**Survey environment**')
        taxon=st.selectbox('Identified snail taxon',HOSTS,help='Intermediate hosts differ by Schistosoma species. Select unknown if the species was not identified.')
        count=st.number_input('Snails observed (count)',0,1000000,0,step=1,help='Do not interpret this as a count of infected snails without identification and testing.')
        places=st.number_input('Number of river or pond access sites',0,1000000,1,step=1,help='Count each distinct washing, bathing or water collection site once.')
        vals={'water_contact_sites':float(places),'biomphalaria_count':float(count) if taxon==HOSTS[0] else None}
        for f in FEAT[2:]: vals[f]=float(st.number_input(LABEL[f],0.,100.,float(training[f].median())))
        species=st.selectbox('Target Schistosoma species',['S. mansoni','S. haematobium','S. japonicum','S. mekongi','Other / unknown'])
        if actual or mock:
            st.markdown('**Examination results**')
            year=st.number_input('Survey year',1900,date.today().year,date.today().year)
            n=st.number_input('Number examined',1,1000000,100); pos=st.number_input('Number positive',0,1000000,0)
            source=st.text_input('Reference source (optional)',placeholder='Leave blank for your own field survey.') if actual else 'Simulated data (not real)'
            coverage=st.text_input('Survey dates, sites and methods',placeholder='Example: survey at three river sites on 20 December') if actual else 'Simulated survey'
            method=st.selectbox('Examination method',['Kato-Katz','Urine egg examination','Antigen test','Other / unknown'])
            age=st.selectbox('Survey population',['All residents (mixed ages)','Children and adolescents','Adults','Older adults','Other specific age group','Unverified'])
            same=st.checkbox('The survey scope, methods and aggregate values can be verified.') if actual else False
            protocol=STANDARD if same and actual else 'Different criteria / unknown'
        agree=st.checkbox('I will register only public localities and aggregate figures without personal information.')
        submit=st.form_submit_button('Register and show on shared map',type='primary')
    with st.expander('🔍 Intermediate host snail taxa'):
        st.dataframe(pd.DataFrame({'Snail taxon':['Biomphalaria','Bulinus','Oncomelania','Neotricula'],'Associated Schistosoma':['S. mansoni','S. haematobium and related species','S. japonicum','S. mekongi']}),hide_index=True)
        st.caption('Current model scope: B. pfeifferi and S. mansoni. Other taxa can be recorded, but estimates require separate training data.')
        st.markdown('[WHO intermediate host information]('+HOST_URL+')')
    if submit:
        st.session_state.pop('result7',None)
        try:
            if not authorized(user,('admin','research','health')): raise PermissionError('Permission denied')
            if not agree: raise ValueError('Agree to registration of public data.')
            if not c.strip() or not region.strip(): raise ValueError('Check country and area name.')
            pt=pt or fallback_coords(c,region)
            la,lo=valid_loc(c,region,pt) if pt else (None,None)
            pred=None; outside=[]; weights=[]; mae=None; base_mae=None
            if taxon==HOSTS[0] and species=='S. mansoni':
                _,metrics,model,_=model_pack(training)
                pred,out=estimate(model,training,vals); outside=[LABEL[x] for x in out]
                weights=sorted([(LABEL[f],float(v)*100) for f,v in zip(FEAT,model.feature_importances_)],key=lambda x:-x[1])
                mae=float(metrics.iloc[0]['MAE (%p)']); base_mae=float(metrics.iloc[1]['MAE (%p)'])
            rec={'site':region.strip(),'country':c,'latitude':la,'longitude':lo,'source':'Entered environmental conditions (not an actual examination)','submitted_by':user['name'],**vals,'snail_taxon':taxon,'snail_count':int(count),'species':species,'prediction_at_submission':pred,'outside_range':bool(outside),'training_n':len(training) if pred is not None else 0,'feature_importance':weights}
            if actual or mock:
                if not coverage.strip() or pos>n: raise ValueError('Check examined count and survey methods.')
                if actual and not source.strip(): source="Field worker's own survey · "+str(date.today())
                rec.update(source=source,coverage=coverage,method=method,age_group=age,survey_protocol=protocol,survey_year=int(year),examined=int(n),positive=int(pos),prevalence=100*pos/n)
            rid=add_record(rec,'observation' if actual else 'scenario')
            st.session_state['result7']={'id':rid,'mapped':pt is not None,'actual':actual,'observed':rec.get('prevalence'),'pred':pred,'outside':outside,'weights':weights,'notice':training_notice(training),'mae':mae,'base_mae':base_mae}
        except Exception as e: st.error(str(e))
    show_prediction_result(st,st.session_state.get('result7'))
    if st.session_state.get('result7'):
        st.button('View shared map',on_click=lambda:st.session_state.update({'staff_nav7':'Shared map'}))

def review_observation(user,rid,path=None):
    if not authorized(user,('admin','research','health'),path): raise PermissionError('Permission denied')
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute('SELECT payload,approved FROM records WHERE id=? AND kind="observation"',(rid,)).fetchone()
        if not row or row['approved']: raise ValueError('Already approved or not found.')
        obj=json.loads(row['payload'])
        if obj.get('submitted_by','').casefold()==user['name'].casefold():
            raise PermissionError('A different worker must review your own submission.')
        validate_record(obj,'observation')
        c.execute('UPDATE records SET approved=1 WHERE id=?',(rid,)); audit(c,user['name'],'Field survey approved',rid)

def review_ui(st,user):
    st.caption('New records are already visible on the shared map. The controls below verify sources and select candidate training data.')
    rs=get_records()
    pending=[] if rs.empty else rs[(rs.kind=='observation')&~rs.approved].to_dict('records')
    sn=rows5('SELECT * FROM snail5 WHERE status="Pending review" ORDER BY id DESC')
    a,b=st.columns(2); a.metric('New field survey',len(pending)); b.metric('Report a snail sighting',len(sn))
    for r in pending:
        with st.expander(f"Field survey #{r['record_id']} · {r['site']} / {r['country']}"):
            st.write('Submitted by: '+str(r.get('submitted_by','V4 record'))); st.write('Source: '+str(r.get('source','')))
            st.write('Survey coverage: '+str(r.get('coverage','Earlier version record — original source needs verification')))
            st.write('Examined: '+str(r.get('examined'))+' / Positive: '+str(r.get('positive'))+' / Prevalence: '+str(round(float(r['prevalence']),1))+'%')
            st.json({**{LABEL.get(f,f):r.get(f) for f in FEAT},'Snail taxon':str(r.get('snail_taxon','B. pfeifferi (previous record)')),'Observed count':str(r.get('snail_count','Not recorded'))},expanded=False)
            st.write('Year, species and examination: '+str(r.get('survey_year'))+' / '+str(r.get('species'))+' / '+str(r.get('method')))
            check=st.checkbox('I checked survey records, methods, figures and public location.',key='obsok'+str(r['record_id']))
            if st.button('Source verified (training candidate)',key='obs'+str(r['record_id']),disabled=not check):
                try: review_observation(user,int(r['record_id'])); st.rerun()
                except Exception as e: st.error(str(e))
            if user['role']=='admin' and st.button('Hide erroneous record',key='hide7'+str(r['record_id'])):
                with db_session() as q: q.execute('INSERT OR IGNORE INTO hidden7 VALUES(?)',(int(r['record_id']),)); audit(q,user['name'],'Shared record hidden',r['record_id'])
                st.rerun()
    for r in sn:
        with st.expander(f"Snail report #{r['id']} · {r['region']} / {r['country']}"):
            if r['photo']: st.image(r['photo'],width=300)
            st.caption(f"Approximate public water contact location: {r['lat']}, {r['lon']} / Registered {r['stamp'][:10]}")
            if r['lat'] is not None and r['lon'] is not None: st.link_button('Confirm location',f"https://www.openstreetmap.org/?mlat={r['lat']}&mlon={r['lon']}#map=15/{r['lat']}/{r['lon']}")
            else: st.info('No location coordinates: visible in the public list but not on the map.')
            check=st.checkbox('I checked the snail sighting record and public location, and the photo contains no personal information. Neither species nor infection is confirmed.',key='sok'+str(r['id']))
            a,b=st.columns(2)
            if a.button('Confirm public report',key='sa'+str(r['id']),disabled=not check):
                review_snail(user,r['id'],'Publicly reviewed'); st.rerun()
            if b.button('Dismissed',key='sr'+str(r['id'])):
                review_snail(user,r['id'],'Dismissed'); st.rerun()

def repair_snail_location(user,rid,point,path=None):
    if not authorized(user,('admin','research','health'),path): raise PermissionError('Permission denied')
    with db_session(path) as c:
        r=c.execute('SELECT country,region,status FROM snail5 WHERE id=?',(int(rid),)).fetchone()
        if not r or r['status']=='Dismissed': raise ValueError('Public report not found.')
        lat,lon=valid_loc(r['country'],r['region'],point)
        c.execute('UPDATE snail5 SET lat=?,lon=? WHERE id=?',(lat,lon,rid))
        c.execute('INSERT OR REPLACE INTO snail_location8 VALUES(?,?)',(rid,'Public location confirmed by a worker'))
        audit(c,user['name'],'Snail sighting location updated',rid)

def delete_shared(user,ids,path=None):
    if not authorized(user,('admin','research','health'),path): raise PermissionError('Permission denied')
    changed=0
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        for item in list(dict.fromkeys(ids)):
            rid=int(item[1:]); prefix=item[0]
            if prefix=='R':
                row=c.execute('SELECT payload FROM records WHERE id=? AND id NOT IN (SELECT record_id FROM hidden7)',(rid,)).fetchone()
                if not row: continue
                owner=json.loads(row['payload']).get('submitted_by','')
                if user['role']!='admin' and owner.casefold()!=user['name'].casefold(): raise PermissionError('Only your own survey records may be deleted.')
                c.execute('INSERT INTO hidden7 VALUES(?)',(rid,)); changed+=1
            elif prefix=='S':
                if user['role']!='admin': raise PermissionError('Only an administrator may remove resident sighting reports.')
                cur=c.execute('UPDATE snail5 SET status="Dismissed" WHERE id=? AND status!="Dismissed"',(rid,))
                changed+=cur.rowcount
            else: raise ValueError('Invalid record number')
            audit(c,user['name'],'Shared record removed',item)
    return changed

def remove_staff(user,target,reassign=None,path=None):
    if not authorized(user,('admin',),path): raise PermissionError('Administrator permission is required.')
    if target.casefold()==user['name'].casefold(): raise ValueError('You cannot remove the administrator account currently signed in.')
    with db_session(path) as c:
        c.execute('BEGIN IMMEDIATE')
        r=c.execute('SELECT name,role FROM staff WHERE name=? AND active=1',(target,)).fetchone()
        if not r or r['role']=='admin': raise ValueError('Only field worker accounts can be removed.')
        n=c.execute('SELECT COUNT(*) FROM referral5 WHERE assignee=?',(target,)).fetchone()[0]
        if n:
            if not reassign or reassign.casefold()==target.casefold(): raise ValueError('Assigned consultations exist. Choose a new worker.')
            if not c.execute('SELECT 1 FROM staff WHERE name=? AND active=1',(reassign,)).fetchone(): raise ValueError('Check the replacement worker.')
            c.execute('UPDATE referral5 SET assignee=? WHERE assignee=?',(reassign,target))
        c.execute('UPDATE staff SET active=0 WHERE name=?',(target,))
        c.execute('INSERT OR REPLACE INTO removed_staff8 VALUES(?,?,?)',(target,now(),user['name']))
        audit(c,user['name'],'Field worker account removed',target)
    return n

def shared_manage_ui(st,user):
    st.subheader('Manage shared data')
    allitems=shared_entries()
    if not allitems: st.info('No shared records registered.'); return
    # All field staff may repair the location of non-private environmental reports.
    sn=rows5('SELECT id,country,region,lat,lon,status FROM snail5 WHERE status!="Dismissed" ORDER BY (lat IS NOT NULL AND lon IS NOT NULL),id DESC')
    if sn:
        with st.expander('📍 Review and correct snail report locations'):
            target=st.selectbox('Select report',sn,format_func=lambda x:f"S{x['id']} · {x['region']} / {x['country']} · "+('Location verified' if x['lat'] is not None and x['lon'] is not None else 'No map coordinates'),key='snrepair_select8')
            st.caption('Select a public sighting site, not a home address. Save only if the actual sighting location is known.')
            key='snrepair8_'+str(target['id'])
            point=location_ui(st,key,target['country'],target['region'])
            check=st.checkbox('I confirm the selected location is the public sighting site or a verified approximate location.',key=key+'_confirm')
            if st.button('Save map location',key=key+'_save'):
                try:
                    if not check: raise ValueError('Confirm location first.')
                    repair_snail_location(user,target['id'],point)
                    st.success('Map location saved. It is now visible on the shared map.'); st.rerun()
                except Exception as e: st.error(str(e))
    own=get_records()
    owners={} if own.empty else {'R'+str(x['record_id']):str(x.get('submitted_by','')).casefold() for x in own.to_dict('records')}
    eligible=[r for r in allitems if user['role']=='admin' or owners.get(r['id'])==user['name'].casefold()]
    with st.expander('🗑 Remove shared records'):
        st.caption('Administrators may remove any record; field workers may remove their own surveys from the map, list and training candidates. Records are retained to avoid accidental loss.')
        if not eligible: st.info('No records for which you have removal permission.')
        else:
            region=st.selectbox('Select area',sorted({(r['country'],r['region']) for r in eligible}),format_func=lambda x:x[0]+' / '+x[1],key='delete_region8')
            options=[r for r in eligible if (r['country'],r['region'])==region]
            ids=st.multiselect('Records to remove (multiple selections allowed)',[r['id'] for r in options],format_func=lambda x:next(f"{r['id']} · {r['type']} · {r['value']}" for r in options if r['id']==x),key='delete_items8_'+hashlib.sha256(str(region).encode()).hexdigest()[:8])
            confirm=st.checkbox('Remove selected records from the shared map and list.',key='delete_confirm8')
            if st.button('Remove selected records'):
                try:
                    if not ids or not confirm: raise ValueError('Select the records and check confirmation.')
                    n=delete_shared(user,ids); st.success(f'{n} records removed.'); st.rerun()
                except Exception as e: st.error(str(e))

def qr_ui(st):
    from urllib.parse import urlsplit
    st.subheader('Create access QR code')
    st.caption("Enter a genuinely accessible web address. A PC's localhost address cannot be used by another device.")
    url=st.text_input('App address to share',placeholder='http://192.168.0.15:8501 or https://your-app-address',key='qr_url8').strip()
    if not url: return
    try:
        parsed=urlsplit(url)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password: raise ValueError('Enter an app address beginning with http:// or https://.')
        if parsed.hostname in ('localhost','127.0.0.1','0.0.0.0','::1'): raise ValueError('Enter a server IP or HTTPS address accessible from another device.')
        import qrcode
        buf=BytesIO(); qrcode.make(url).save(buf,format='PNG')
        st.image(buf.getvalue(),width=240); st.download_button('Save QR image',buf.getvalue(),'SchistoGuard_QR.png','image/png')
    except ImportError: st.info('To enable QR generation, run python -m pip install qrcode[pil] in the command prompt.')
    except Exception as e: st.error(str(e))

def health_inbox(st,user):
    st.subheader('🔔 Health consultations assigned to me')
    st.caption('Only the assigned health worker can view this page. Contact the resident directly with the reference number and arrange a consultation with consent. The app does not send automatic notifications or initiate visits.')
    data=referrals(user); st.metric('New consultation request',sum(r['status']==CLIN_STATUS[0] for r in data))
    if not data: st.info('No assigned consultations.')
    for r in data:
        with st.expander(f"#{r['ticket']} · {r['region']} · {r['status']}",expanded=r['status']==CLIN_STATUS[0]):
            st.write(r['country']+' / '+r['region'])
            summary=json.loads(r['summary']); st.write(summary.get('request','Testing consultation'))
            if summary.get('guidance'):
                g=summary['guidance']; st.write('Symptoms: '+', '.join(g['symptoms'])); st.write('Exposure: '+g['exposure']+' / Symptom onset: '+g['onset']); st.write('Emergency symptom question: '+g['urgent'])
            if r['photo']: st.image(r['photo'],width=280,caption='De-identified attachment · professional review required')
            status=st.selectbox('Case status',CLIN_STATUS,index=CLIN_STATUS.index(r['status']),key='cs'+str(r['id']))
            if st.button('Save status',key='cb'+str(r['id'])):
                update_referral(user,r['id'],status); st.rerun()

def facility_register(st,user):
    st.subheader('Register health facilities')
    st.caption('Register public official facility information and locations to help residents find nearby testing facilities. This is not required for surveys or AI estimates.')
    c=pick_country(st,'fac'); region=st.text_input('Facility locality',key='facreg')
    name=st.text_input('Health facility name',key='facname')
    pt=location_ui(st,'facloc',c,region)
    source=st.text_input('Verification source, e.g. official facility directory')
    ok=st.checkbox('I verified the name, location and source. This is a public facility, not personal information.')
    if st.button('Register health facility',type='primary',disabled=not ok):
        try:
            if not authorized(user,('admin','health','research')): raise PermissionError('Permission denied')
            la,lo=valid_loc(c,region,pt)
            if not name.strip() or not source.strip() or len(name)>160 or len(source)>300: raise ValueError('Check name and source')
            with db_session() as q:
                cur=q.execute('INSERT INTO facilities5(name,country,region,lat,lon,source,actor) VALUES(?,?,?,?,?,?,?)',(name,c,region,la,lo,source,user['name']))
                audit(q,user['name'],'Register facility',cur.lastrowid)
            st.success('Saved in the facility directory.')
        except Exception as e: st.error(str(e))

def admin_ui(st,user):
    st.subheader('Manage worker access codes')
    st.caption('Codes are shown once at creation. Share them securely. The operator must verify worker qualifications and permissions.')
    with st.form('staffnew'):
        name=st.text_input('Worker name (unique)')
        role=st.selectbox('Permission',['health','admin'],format_func=lambda x:ROLE_NAMES[x])
        submit=st.form_submit_button('Create individual access code')
    if submit:
        try:
            if not authorized(user,('admin',)): raise PermissionError('Permission denied')
            code=create_staff(name,role); st.success('Account created. Share the access code securely.'); st.code(code)
        except Exception as e: st.error(str(e))
    st.divider()
    st.subheader('Generate worker access codes in bulk')
    raw=st.text_area('Worker names (one unique name per line)',value='\n'.join(f'Worker{i:02d}' for i in range(1,31)),height=180)
    batch_role='health'
    if st.button('Generate codes',type='primary'):
        if not authorized(user,('admin',)): st.error('Permission denied')
        else:
            created=[]; skipped=[]
            for name in list(dict.fromkeys(x.strip() for x in raw.splitlines() if x.strip()))[:100]:
                try: created.append({'Name':name,'Access code':create_staff(name,batch_role)})
                except (ValueError,sqlite3.IntegrityError): skipped.append(name)
            st.session_state['class_codes6']=created
            st.success(f'{len(created)} new codes generated')
            if skipped: st.warning('Skipped existing or invalid name: '+', '.join(skipped))
    if st.session_state.get('class_codes6'):
        frame=pd.DataFrame(st.session_state['class_codes6'])
        st.dataframe(frame,hide_index=True)
        st.download_button('Download worker code list',frame.to_csv(index=False).encode('utf-8-sig'),'worker_access_codes.csv')
        st.caption('Treat this list like passwords. Only the administrator should retain it and share each code with its intended worker.')
    people=staff_list()
    if people: st.dataframe(pd.DataFrame([{'Name':r['name'],'Role':ROLE_NAMES[r['role']]} for r in people]),hide_index=True)
    other=[r['name'] for r in people if r['name']!=user['name']]
    if other:
        reset_target=st.selectbox('Worker who lost their code',other,key='reset_target6')
        if st.button('Issue new code for selected account'):
            if not authorized(user,('admin',)): st.error('Permission denied')
            else:
                newcode=secrets.token_urlsafe(15); salt=secrets.token_hex(16)
                with db_session() as c:
                    c.execute('UPDATE staff SET salt=?,digest=? WHERE name=?',(salt,digest(newcode,salt),reset_target))
                    c.execute('DELETE FROM attempts WHERE name=?',(reset_target.casefold(),))
                    audit(c,user['name'],'Reissue code',reset_target)
                st.success('The previous code can no longer sign in. Share the new code securely.')
                st.code(newcode)
    if other:
        target=st.selectbox('Worker whose access will be suspended',other,key='disable')
        if st.button('Suspend account access'):
            with db_session() as c:
                c.execute('UPDATE staff SET active=0 WHERE name=?',(target,)); audit(c,user['name'],'Account deactivated',target)
            st.rerun()
    st.divider()
    with st.expander('🗑 Remove field worker account'):
        targets=[r['name'] for r in people if r['role']!='admin']
        if not targets: st.info('No field workers available to remove.')
        else:
            target=st.selectbox('Account to remove',targets,key='staff_remove8')
            reassign=st.selectbox('Replacement worker for existing consultations',[r['name'] for r in people if r['name']!=target],key='staff_reassign8')
            confirm=st.checkbox('Remove this account from the list and suspend login access.',key='staff_confirm8')
            if st.button('Remove field worker account'):
                try:
                    if not confirm: raise ValueError('Check removal confirmation.')
                    n=remove_staff(user,target,reassign)
                    st.success(f'Account removed · {n} consultations reassigned to a new worker.'); st.rerun()
                except Exception as e: st.error(str(e))
    with st.expander('🔗 Share access QR'):
        qr_ui(st)

def staff5(st):
    user=st.session_state.get('user5')
    if not authorized(user,tuple(ROLE_NAMES)):
        st.session_state.pop('user5',None)
        st.subheader('🔐 Health worker sign-in')
        with st.form('signin'):
            name=st.text_input('Worker name'); code=st.text_input('Individual access code',type='password')
            if st.form_submit_button('Sign in',type='primary'):
                u=login(name,code)
                if u:
                    st.session_state['user5']=u; st.session_state['login5time']=time.time(); st.rerun()
                else: st.error('Check the name and code. If attempts repeatedly fail, try again in five minutes.')
        st.caption('Enter the name and access code issued by the administrator.')
        return
    if time.time()-st.session_state.get('login5time',0)>3600:
        st.session_state.pop('user5',None); st.session_state.pop('class_codes6',None); st.session_state.pop('result7',None); st.rerun()
    st.write(f"**{user['name']}** · {ROLE_NAMES[user['role']]}")
    if st.button('Sign out'):
        st.session_state.pop('user5',None); st.session_state.pop('class_codes6',None); st.session_state.pop('result7',None); st.rerun()
    menus=['Shared map','Survey entry and AI estimate','Consultation inbox','Register health facility']
    if user['role']=='admin': menus+=['Account management']
    @st.fragment(run_every='10s')
    def badge():
        n=sum(r['status']==CLIN_STATUS[0] for r in referrals(user))
        if n: st.warning(f'🔔 New consultations: {n}')
    badge()
    nav=st.radio('Field worker menu',menus,horizontal=True,key='staff_nav7')
    if nav=='Shared map':
        @st.fragment(run_every='10s')
        def live(): show_public_map(st,'staff_map')
        live()
        with st.expander('Verify data sources (optional · AI training)'):
            review_ui(st,user)
        shared_manage_ui(st,user)
    elif nav=='Survey entry and AI estimate': new_region(st,user)
    elif nav=='Consultation inbox': health_inbox(st,user)
    elif nav=='Register health facility': facility_register(st,user)
    else: admin_ui(st,user)

def main5():
    global DB
    import streamlit as st
    st.set_page_config(page_title='SchistoGuard AI',page_icon='💧',layout='wide',initial_sidebar_state='collapsed')
    if PUBLIC:
        # Every Streamlit visitor gets an independent, temporary database. No real records.
        if "v9_demo_dir" not in st.session_state:
            st.session_state["v9_demo_dir"]=tempfile.TemporaryDirectory(prefix="schistoguard_demo_")
        DB=Path(st.session_state["v9_demo_dir"].name)/"demo.sqlite3"
    st.markdown(STYLE,unsafe_allow_html=True)
    try: init_admin(); db5().close()
    except Exception as e:
        import traceback
        traceback.print_exc()
        st.error('Unable to open the V9 local database. Check the error below.')
        st.code(f'{type(e).__name__}: {e}')
        st.stop()
    st.title('💧 SchistoGuard AI')
    if PUBLIC:
        st.warning("International research demonstration · fictional entries only. Do not enter real names, patient details, home addresses or specimen photos. Demo records are isolated by browser session and are not sent to real health workers.")
        st.caption("Demo worker sign-in: Demo Administrator / DemoAccess2026. Resident report access code: DemoAccess2026.")
    elif CLASSROOM: st.caption('V9 · Local demonstration · Do not enter real personal information.')
    mode=st.radio('Get started',['🏡 Community resident','🔬 Field health worker'],horizontal=True)
    if mode.startswith('🏡'):
        if st.session_state.get('user5'):
            st.session_state.pop('user5',None)
            st.session_state.pop('class_codes6',None)
            st.session_state.pop('result7',None)
        resident5(st)
    else:
        for k in ('resident8_user','resident8_time','resident8_code','guidance5','ticket5'): st.session_state.pop(k,None)
        staff5(st)
    st.caption('Research demonstration, not field-validated · not for personal diagnosis or prescription')

def selftest5():
    from PIL import Image
    buf=BytesIO(); Image.new('RGB',(20,20),'green').save(buf,'PNG'); photo=buf.getvalue()
    builtin_check()
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'test.db'
        a=create_staff('Admin','admin',path=path); h=create_staff('Worker','health',path=path); h2=create_staff('Other','health',path=path); r=create_staff('Research','research',path=path)
        au=login('Admin',a,path); hu=login('Worker',h,path); hu2=login('Other',h2,path); ru=login('Research',r,path)
        assert au and hu and hu2 and ru and not login('Worker','wrong',path)
        id=add_snail('Uganda','Demo river',(1,32),photo,path); review_snail(ru,id,'Publicly reviewed',path)
        assert len(rows5('SELECT id FROM snail5 WHERE status="Publicly reviewed"',path=path))==1
        ticket=add_referral('Worker','Uganda','Demo village',{'request':'demo'},photo,path)
        assert len(referrals(hu,path))==1 and not referrals(hu2,path) and not referrals(ru,path) and not referrals(au,path)
        rid=referrals(hu,path)[0]['id']
        try: update_referral(hu2,rid,CLIN_STATUS[2],path); raise AssertionError('unauthorized update')
        except PermissionError: pass
        update_referral(hu,rid,CLIN_STATUS[2],path); assert ticket_status(ticket,path)==CLIN_STATUS[2]
        assert add_snail('Uganda','No GPS',None,photo,path)>0
        ta=add_referral('Admin','Uganda','Test',{'request':'demo'},None,path)
        assert len(referrals(au,path))==1 and ticket_status(ta,path)==CLIN_STATUS[0]
        assert 'intestinal schistosomiasis' in symptom_advice(['Diarrhoea'])[0][0]
        assert 'urogenital' in symptom_advice(['Blood in urine'])[0][0]
        d=baseline(); v={f:float(d[f].median()) for f in FEAT}; v.update(water_contact_sites=12,biomphalaria_count=15)
        row={'site':'Demo survey','country':'Uganda','source':'synthetic test','latitude':1.,'longitude':32.,'submitted_by':'Research','species':'S. mansoni','method':'Kato-Katz','age_group':'9–12 years','survey_protocol':'Collection and questionnaire methods match the source data','survey_year':2026,'examined':100,'positive':20,'prevalence':20.,**v}
        oid=add_record(row,'observation',path)
        try: review_observation(ru,oid,path); raise AssertionError('self approval')
        except PermissionError: pass
        review_observation(au,oid,path); assert bool(get_records(path).iloc[0].approved)
        # Independent reopen, all data persists.
        assert Path(path).exists() and len(staff_list(path=path))==4 and len(referrals(hu,path))==1
        assert len(get_training(get_records(path),True))==6
        # New cohort takes over only when it contains 3 distinct locations.
        for i in range(3):
            rec={**row,'site':f'New location {i}','age_group':'All residents (mixed ages)','survey_protocol':STANDARD,'survey_year':2026}
            new=add_record(rec,'observation',path); review_observation(au,new,path)
        newtrain=get_training(get_records(path),True); assert len(newtrain)==3 and newtrain.survey_year.min()==2026
        # Unconfirmed, verified, and simulated entries all appear immediately in the same shared feed.
        pending=add_record({**row,'site':'New pending record'},'observation',path)
        sim=add_record({**row,'site':'Simulation','prediction_at_submission':10.5},'scenario',path)
        entries=shared_entries(path)
        assert any(e['id']==f'R{pending}' and 'Unverified' in e['status'] for e in entries)
        assert any(e['id']==f'R{sim}' and 'Simulated' in e['status'] for e in entries)
        assert any(e['type']=='Snail sighting' and 'Unverified' in e['status'] for e in entries)
        assert all('photo' not in e and 'assignee' not in e for e in entries)
        nonhost={**row,'site':'Bulinus site','snail_taxon':'Bulinus','snail_count':8,'biomphalaria_count':None,'prediction_at_submission':None}
        add_record(nonhost,'observation',path)
        # Resident can sign in on a new device, view only own cases and link an old ticket.
        resident,code=resident_create('Resident demo',path); other_resident,other_code=resident_create('Other demo',path)
        assert resident_auth('Resident demo',code,path)==resident and resident_auth('Resident demo','wrong',path) is None
        resident_link(resident['id'],ticket,path); assert len(resident_cases(resident['id'],path))==1 and not resident_cases(other_resident['id'],path)
        try: resident_link(other_resident['id'],ticket,path); raise AssertionError('linked case taken')
        except ValueError: pass
        ticket2=add_referral('Worker','Uganda','Demo village',{'request':'demo'},None,path,resident_id=resident['id'])
        rr=next(x for x in referrals(hu,path) if x['ticket']==ticket2)
        update_referral(hu,rr['id'],CLIN_STATUS[1],path)
        assert any(r['ticket']==ticket2 and r['status']==CLIN_STATUS[1] for r in resident_cases(resident['id'],path))
        missing=add_snail('Uganda','No GPS repair',None,photo,path)
        repair_snail_location(ru,missing,(1.1,32.1),path)
        assert any(x['id']==f'S{missing}' and x['lat']==1.1 for x in shared_entries(path))
        assert delete_shared(ru,[f'R{pending}'],path)==1
        assert not any(x['id']==f'R{pending}' for x in shared_entries(path))
        assert delete_shared(au,[f'S{missing}'],path)==1
        assert remove_staff(au,'Worker','Admin',path)>=2 and not login('Worker',h,path)
        assert ticket_status(ticket2,path)==CLIN_STATUS[1]
        assert any(r['ticket']==ticket2 for r in referrals(au,path))
        print('V9 resident recovery, ticket privacy, map repair, data removal, staff removal and persistence: PASS')

if __name__=='__main__':
    if '--self-test' in sys.argv: selftest5()
    elif '--init-admin' in sys.argv:
        args=argparse.ArgumentParser(); args.add_argument('--init-admin',action='store_true'); args.add_argument('--name',default='Admin'); a=args.parse_args()
        try:
            print('Administrator name:',a.name); print('Access code:',create_staff(a.name,'admin')); print('Keep this code secure.')
        except sqlite3.IntegrityError: print('An account with this name already exists. Use the existing code or specify a new name using --name.')
    else: main5()
