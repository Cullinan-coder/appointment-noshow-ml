###############################################################################
# CELL 1: VERİ YÜKLEME
###############################################################################
# ÖNEMLİ: Kaggle'da sağ tarafta Settings > Accelerator > GPU T4 x2 seç!
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import gc, warnings
warnings.filterwarnings('ignore')

def get_kaggle_path():
    for d, _, f in os.walk('/kaggle/input'):
        if 'appointments_train.csv' in f: return d
    return None

BASE_PATH = get_kaggle_path()
assert BASE_PATH, "Veri seti bulunamadi!"

train_raw = pd.read_csv(os.path.join(BASE_PATH, 'appointments_train.csv'))
test_raw  = pd.read_csv(os.path.join(BASE_PATH, 'appointments_test.csv'))
patients  = pd.read_csv(os.path.join(BASE_PATH, 'patients.csv'))
clinics   = pd.read_csv(os.path.join(BASE_PATH, 'clinics.csv'))
print(f"✅ Data | Train:{train_raw.shape} Test:{test_raw.shape} NS:{train_raw['label_noshow'].mean():.4f}")

# GPU kontrolü
import subprocess
try:
    r = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'], capture_output=True, text=True)
    print(f"🔥 GPU: {r.stdout.strip()}")
except:
    print("⚠ GPU bulunamadı — CPU ile devam edilecek")

###############################################################################
# CELL 2: V5 FEATURE ENGINEERING (aynı — değişiklik yok)
###############################################################################
def _smap(cv, tv, k, gm):
    s = pd.Series(tv).groupby(cv).agg(["mean","count"])
    return (s["count"]*s["mean"]+k*gm)/(s["count"]+k)

def kfold_te(df, cv, tcol, k, n=5, seed=42):
    istr=df["_is_train"].values; tgt=df[tcol].values
    res=np.full(len(df),np.nan); gm=float(np.nanmean(tgt[istr]))
    tr_i=np.where(istr)[0]
    kf=KFold(n_splits=n,shuffle=True,random_state=seed)
    for ftr,fva in kf.split(tr_i):
        ft,fv=tr_i[ftr],tr_i[fva]
        m=_smap(cv[ft],tgt[ft],k,gm); res[fv]=pd.Series(cv[fv]).map(m).values
    te_i=np.where(~istr)[0]
    fm=_smap(cv[tr_i],tgt[tr_i],k,gm); res[te_i]=pd.Series(cv[te_i]).map(fm).values
    return np.where(np.isnan(res),gm,res)

def build_v5(train_raw, test_raw, patients, clinics):
    print("[1] Merge...")
    tc=test_raw.copy(); tc["label_noshow"]=np.nan
    trc=train_raw.copy(); trc["_is_train"]=True; tc["_is_train"]=False
    df=pd.concat([trc,tc],ignore_index=True)
    df=df.merge(patients,on="patient_id",how="left")
    df=df.merge(clinics,on=["clinic_id","specialty"],how="left")
    df["appointment_datetime"]=pd.to_datetime(df["appointment_datetime"])
    df["booking_datetime"]=pd.to_datetime(df["booking_datetime"])
    gm=df.loc[df["_is_train"],"label_noshow"].mean()

    print("[2] Temporal...")
    df["log_lead"]=np.log1p(df["lead_time_hours"])
    df["lead_long"]=(df["lead_time_hours"]>=168).astype(np.int8)
    df["is_late"]=(df["appointment_hour"]>=16).astype(np.int8)
    df["bk_hour"]=df["booking_datetime"].dt.hour
    df["bk_dow"]=df["booking_datetime"].dt.dayofweek
    df["is_eve_bk"]=(df["bk_hour"]>=17).astype(np.int8)
    df["lead_bin3"]=pd.cut(df["lead_time_hours"],bins=[0,72,168,99999],labels=["s","m","l"]).astype(str)
    df["lead_bin4"]=pd.cut(df["lead_time_hours"],bins=[0,24,72,168,99999],labels=["xs","s","m","l"]).astype(str)

    print("[3] Distance...")
    df["log_dist"]=np.log1p(df["distance_km"])
    sd=df.loc[df["_is_train"]].groupby("specialty")["distance_km"].mean()
    df["dist_vs_spec"]=(df["distance_km"]-df["specialty"].map(sd)).fillna(0)
    pd_map=df.loc[df["_is_train"]].groupby("patient_id")["distance_km"].mean()
    df["dist_vs_patient"]=(df["distance_km"]-df["patient_id"].map(pd_map)).fillna(0)
    df["dist_hi"]=(df["distance_bucket"]>=3).astype(str)
    df["dist_bucket"]=df["distance_bucket"]

    print("[4] SMS...")
    sm=df.loc[(df["sms_sent"]==1)&df["sms_lead_hours"].notna(),"sms_lead_hours"].median()
    df["sms_lead_f"]=df["sms_lead_hours"].copy()
    df.loc[df["sms_sent"]==0,"sms_lead_f"]=0
    df.loc[(df["sms_sent"]==1)&df["sms_lead_hours"].isna(),"sms_lead_f"]=sm
    df["sms_timing"]=0.0
    sv=(df["sms_sent"]==1)&(df["sms_lead_hours"].notna())
    df.loc[sv,"sms_timing"]=df.loc[sv,"sms_lead_hours"]/(df.loc[sv,"lead_time_hours"]+1)
    mr=df.loc[sv,"sms_timing"].median()
    df.loc[(df["sms_sent"]==1)&(df["sms_lead_hours"].isna()),"sms_timing"]=mr
    df["sms_pol_dev"]=(df["sms_sent"]-df["sms_policy_prob"]).abs()

    print("[5] Patient...")
    df["prior_ns_smooth"]=(df["prior_noshow_count"]+gm*3)/(df["prior_appt_count"]+3)
    df["engagement"]=(df["has_phone"]+(df["chronic_count"]>0).astype(int)+(df["prior_appt_count"]>=3).astype(int)).astype(np.int8)
    pl=df.loc[df["_is_train"]].groupby("patient_id")["lead_time_hours"].mean()
    df["lead_vs_patient"]=(df["lead_time_hours"]-df["patient_id"].map(pl)).fillna(0)

    print("[6] Clinic...")
    df["hr_x_load"]=df["appointment_hour"]*df["clinic_load_ratio"]
    sw=df.loc[df["_is_train"]].groupby("specialty")["wait_mins_est"].mean()
    df["wait_vs_spec"]=(df["wait_mins_est"]-df["specialty"].map(sw)).fillna(0)
    df["wait_ratio"]=df["wait_mins_est"]/(df["base_wait_mins_est"]+1)
    df["clinic_day_cnt"]=df["clinic_day_appt_count"]

    print("[7] Categorical...")
    df["is_new"]=(df["appointment_type"]=="new").astype(np.int8)
    df["bk_ch_ord"]=df["booking_channel"].map({"in_person":0,"phone":1,"web":2}).astype(np.int8)
    df["is_web"]=(df["booking_channel"]=="web").astype(np.int8)

    print("[8] Interactions...")
    ll=df["log_lead"];ld=df["log_dist"]
    nosms=(1-df["sms_sent"]).astype(np.int8); nop=(1-df["has_phone"]).astype(np.int8)
    dfar=(df["distance_bucket"]>=3).astype(np.int8)
    lses=(df["ses_score"]<0.3).astype(np.int8); yng=(df["age"]<30).astype(np.int8)
    df["lead_x_dist"]=ll*ld; df["lead_x_load"]=ll*df["clinic_load_ratio"]
    df["lead_x_wait"]=ll*df["wait_mins_est"]; df["dist_x_load"]=ld*df["clinic_load_ratio"]
    df["lead_per_prior"]=ll/(df["prior_appt_count"]+1)
    df["wait_per_cap"]=df["wait_mins_est"]/(df["capacity_daily"]+1)
    df["sms_x_new"]=nosms*df["is_new"]; df["sms_x_ll"]=nosms*df["lead_long"]
    df["new_x_ll"]=df["is_new"]*df["lead_long"]; df["new_x_nop"]=df["is_new"]*nop
    df["new_x_dfar"]=df["is_new"]*dfar; df["sms_x_dfar"]=nosms*dfar
    df["pr_x_nosms"]=df["prior_noshow_rate"]*nosms
    df["pr_x_lead"]=df["prior_noshow_rate"]*ll
    df["pr_x_new"]=df["prior_noshow_rate"]*df["is_new"]
    df["sms_x_lses"]=nosms*lses; df["sms_x_yng"]=nosms*yng
    df["new_x_lses"]=df["is_new"]*lses; df["new_x_late"]=df["is_new"]*df["is_late"]
    df["ll_x_web"]=df["lead_long"]*df["is_web"]; df["nop_x_lses"]=nop*lses
    df["fu_x_sms"]=(1-df["is_new"])*df["sms_sent"]
    df["fu_x_phone"]=(1-df["is_new"])*df["has_phone"]
    df["dist_x_pr"]=ld*df["prior_noshow_rate"]

    print("[9] Risk score...")
    w={"no_sms":2.1,"is_new":2.2,"lead_long":1.5,"no_phone":1.4,"dist_far":1.4,
       "is_web":0.9,"is_late":0.7,"load_high":1.1,"wait_high":1.1,"low_ses":0.6,"young":0.5,"eve_bk":0.3}
    df["risk_score"]=(nosms.astype(float)*w["no_sms"]+df["is_new"].astype(float)*w["is_new"]
        +df["lead_long"].astype(float)*w["lead_long"]+nop.astype(float)*w["no_phone"]
        +dfar.astype(float)*w["dist_far"]+df["is_web"].astype(float)*w["is_web"]
        +df["is_late"].astype(float)*w["is_late"]+(df["clinic_load_ratio"]>1.2).astype(float)*w["load_high"]
        +(df["wait_mins_est"]>60).astype(float)*w["wait_high"]+lses.astype(float)*w["low_ses"]
        +yng.astype(float)*w["young"]+df["is_eve_bk"].astype(float)*w["eve_bk"])

    print("[10] Target encodings...")
    cold=df["is_cold_start_clinic"]==1
    df["te_clinic"]=kfold_te(df,df["clinic_id"].values,"label_noshow",10)
    te_sp=kfold_te(df,df["specialty"].values,"label_noshow",50)
    v=df["te_clinic"].values.copy();v[cold]=te_sp[cold];df["te_clinic"]=v
    df["te_area"]=kfold_te(df,df["area_id"].values,"label_noshow",20)
    ct=(df["clinic_id"].astype(str)+"_"+df["appointment_type"]).values
    df["te_ct"]=kfold_te(df,ct,"label_noshow",20)
    st=(df["specialty"]+"_"+df["appointment_type"]).values
    te_st=kfold_te(df,st,"label_noshow",20)
    v=df["te_ct"].values.copy();v[cold]=te_st[cold];df["te_ct"]=v
    at=(df["area_id"].astype(str)+"_"+df["appointment_type"]).values
    df["te_at"]=kfold_te(df,at,"label_noshow",20)
    tsl=(df["appointment_type"]+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin3"]).values
    df["te_tsl3"]=kfold_te(df,tsl,"label_noshow",20)
    tsl4=(df["appointment_type"]+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin4"]).values
    df["te_tsl4"]=kfold_te(df,tsl4,"label_noshow",20)
    tsld=(df["appointment_type"]+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin3"]+"_"+df["dist_hi"]).values
    df["te_tsld"]=kfold_te(df,tsld,"label_noshow",30)
    tld=(df["appointment_type"]+"_"+df["lead_bin3"]+"_"+df["dist_hi"]).values
    df["te_tld"]=kfold_te(df,tld,"label_noshow",20)
    tscl=(df["appointment_type"]+"_"+df["sms_sent"].astype(str)+"_"+df["booking_channel"]+"_"+df["lead_bin3"]).values
    df["te_tscl"]=kfold_te(df,tscl,"label_noshow",30)
    sld=(df["sms_sent"].astype(str)+"_"+df["lead_bin3"]+"_"+df["dist_hi"]).values
    df["te_sld"]=kfold_te(df,sld,"label_noshow",20)
    tslp=(df["appointment_type"]+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin3"]+"_"+df["has_phone"].astype(str)).values
    df["te_tslp"]=kfold_te(df,tslp,"label_noshow",30)
    csl=(df["clinic_id"].astype(str)+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin3"]).values
    df["te_csl"]=kfold_te(df,csl,"label_noshow",30)
    ssl=(df["specialty"]+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin3"]).values
    te_ssl=kfold_te(df,ssl,"label_noshow",20)
    v=df["te_csl"].values.copy();v[cold]=te_ssl[cold];df["te_csl"]=v
    tcs=(df["appointment_type"]+"_"+df["booking_channel"]+"_"+df["sms_sent"].astype(str)).values
    df["te_tcs"]=kfold_te(df,tcs,"label_noshow",20)
    cts=(df["clinic_id"].astype(str)+"_"+df["appointment_type"]+"_"+df["sms_sent"].astype(str)).values
    df["te_cts"]=kfold_te(df,cts,"label_noshow",30)
    sts=(df["specialty"]+"_"+df["appointment_type"]+"_"+df["sms_sent"].astype(str)).values
    te_sts=kfold_te(df,sts,"label_noshow",20)
    v=df["te_cts"].values.copy();v[cold]=te_sts[cold];df["te_cts"]=v
    tsldp=(df["appointment_type"]+"_"+df["sms_sent"].astype(str)+"_"+df["lead_bin3"]+"_"+df["dist_hi"]+"_"+df["has_phone"].astype(str)).values
    df["te_tsldp"]=kfold_te(df,tsldp,"label_noshow",40)

    FEATS=["log_lead","lead_long","appointment_dow","appointment_hour","is_late","is_weekend",
        "bk_hour","bk_dow","is_eve_bk","log_dist","dist_vs_spec","dist_vs_patient","dist_bucket",
        "sms_sent","sms_lead_f","sms_timing","sms_pol_dev","age","ses_score","has_phone",
        "chronic_count","prior_appt_count","prior_noshow_count","prior_ns_smooth","engagement",
        "lead_vs_patient","clinic_load_ratio","wait_mins_est","capacity_daily","sms_policy_prob",
        "hr_x_load","wait_vs_spec","wait_ratio","clinic_day_cnt","is_new","bk_ch_ord",
        "lead_x_dist","lead_x_load","lead_x_wait","dist_x_load","lead_per_prior","wait_per_cap",
        "sms_x_new","sms_x_ll","new_x_ll","new_x_nop","new_x_dfar","sms_x_dfar",
        "pr_x_nosms","pr_x_lead","pr_x_new","sms_x_lses","sms_x_yng","new_x_lses",
        "new_x_late","ll_x_web","nop_x_lses","dist_x_pr","fu_x_sms","fu_x_phone","risk_score",
        "te_clinic","te_area","te_ct","te_at","te_tsl3","te_tsl4","te_tsld","te_tld",
        "te_tscl","te_sld","te_tslp","te_csl","te_tcs","te_cts","te_tsldp"]

    tm=df["_is_train"].values
    Xtr=df.loc[tm,FEATS].values.astype(np.float32)
    ytr=df.loc[tm,"label_noshow"].values.astype(np.int8)
    Xte=df.loc[~tm,FEATS].values.astype(np.float32)
    tids=df.loc[~tm,"appointment_id"].values
    nn=np.isnan(Xtr).sum()+np.isnan(Xte).sum()
    if nn>0: Xtr=np.nan_to_num(Xtr,nan=0.0);Xte=np.nan_to_num(Xte,nan=0.0)
    print(f"\n✅ {len(FEATS)} feature | Xtr={Xtr.shape} Xte={Xte.shape}")
    return Xtr,ytr,Xte,tids,FEATS

###############################################################################
# CELL 3: ÇALIŞTIR
###############################################################################
X_train,y_train,X_test,test_ids,fn=build_v5(train_raw,test_raw,patients,clinics)
print(f"NaN:{np.isnan(X_train).sum()} NS:{y_train.mean():.4f}")

###############################################################################
# CELL 4: V6 MODEL — GPU + A+B STRATEJİ
###############################################################################
import lightgbm as lgb
import xgboost as xgb
try:
    import catboost as cb; HAS_CB=True
except: HAS_CB=False
try:
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING); HAS_OPT=True
except: HAS_OPT=False

print(f"CB:{HAS_CB} Optuna:{HAS_OPT}")
print("\n"+"="*60)
print("V6 GPU — A+B STRATEJİ")
print("="*60)

# ═══════════════════════════════════════════════
# OPTUNA: LGB (GPU) + XGB (GPU)
# ═══════════════════════════════════════════════
if HAS_OPT:
    print("\n[A1] LGB Optuna GPU (50 trial)...")
    def lgb_obj(trial):
        bt = trial.suggest_categorical("bt", ["gbdt", "dart"])
        p={"objective":"binary","metric":"binary_logloss","boosting_type":bt,
           "verbosity":-1,"device":"gpu","gpu_use_dp":False,
           "n_estimators":5000,
           "learning_rate":trial.suggest_float("lr",0.005,0.05,log=True),
           "max_depth":trial.suggest_int("md",3,8),
           "num_leaves":trial.suggest_int("nl",7,100),
           "min_child_samples":trial.suggest_int("mc",20,150),
           "subsample":trial.suggest_float("ss",0.55,0.95),
           "subsample_freq":1,
           "colsample_bytree":trial.suggest_float("cs",0.3,0.85),
           "reg_alpha":trial.suggest_float("a",1e-4,15,log=True),
           "reg_lambda":trial.suggest_float("l",1e-4,15,log=True),
           "min_split_gain":trial.suggest_float("mg",1e-5,0.5,log=True),
           "max_bin":trial.suggest_int("mb",63,511),
           "path_smooth":trial.suggest_float("ps",0,10)}
        if bt=="dart":
            p["drop_rate"]=trial.suggest_float("dr",0.01,0.3)
            p["skip_drop"]=trial.suggest_float("sd",0.3,0.9)
        skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=42); sc=[]
        for tr,va in skf.split(X_train,y_train):
            dt=lgb.Dataset(X_train[tr],label=y_train[tr])
            dv=lgb.Dataset(X_train[va],label=y_train[va])
            m=lgb.train(p,dt,valid_sets=[dv],callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(0)])
            sc.append(average_precision_score(y_train[va],m.predict(X_train[va])))
            del dt,dv,m; gc.collect()
        return np.mean(sc)
    study_lgb=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
    study_lgb.optimize(lgb_obj,n_trials=50,show_progress_bar=True)
    bp=study_lgb.best_params; print(f"  LGB Best={study_lgb.best_value:.5f} boost={bp['bt']}")
    lgb_p={"objective":"binary","metric":"binary_logloss","boosting_type":bp["bt"],
           "verbosity":-1,"device":"gpu","gpu_use_dp":False,"n_estimators":5000,
           "learning_rate":bp["lr"],"max_depth":bp["md"],"num_leaves":bp["nl"],
           "min_child_samples":bp["mc"],"subsample":bp["ss"],"subsample_freq":1,
           "colsample_bytree":bp["cs"],"reg_alpha":bp["a"],"reg_lambda":bp["l"],
           "min_split_gain":bp["mg"],"max_bin":bp["mb"],"path_smooth":bp["ps"]}
    if bp["bt"]=="dart": lgb_p["drop_rate"]=bp["dr"]; lgb_p["skip_drop"]=bp["sd"]

    print("\n[A2] XGB Optuna GPU (30 trial)...")
    def xgb_obj(trial):
        p={"objective":"binary:logistic","eval_metric":"logloss",
           "tree_method":"gpu_hist","device":"cuda","verbosity":0,
           "learning_rate":trial.suggest_float("lr",0.005,0.05,log=True),
           "max_depth":trial.suggest_int("md",3,8),
           "subsample":trial.suggest_float("ss",0.55,0.95),
           "colsample_bytree":trial.suggest_float("cs",0.3,0.85),
           "min_child_weight":trial.suggest_int("mc",20,150),
           "reg_alpha":trial.suggest_float("a",1e-4,15,log=True),
           "reg_lambda":trial.suggest_float("l",1e-4,15,log=True),
           "max_bin":trial.suggest_int("mb",64,512)}
        skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=42); sc=[]
        for tr,va in skf.split(X_train,y_train):
            dt=xgb.DMatrix(X_train[tr],label=y_train[tr])
            dv=xgb.DMatrix(X_train[va],label=y_train[va])
            m=xgb.train(p,dt,num_boost_round=5000,evals=[(dv,"v")],early_stopping_rounds=50,verbose_eval=False)
            sc.append(average_precision_score(y_train[va],m.predict(dv)))
            del dt,dv,m; gc.collect()
        return np.mean(sc)
    study_xgb=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=123))
    study_xgb.optimize(xgb_obj,n_trials=30,show_progress_bar=True)
    bpx=study_xgb.best_params; print(f"  XGB Best={study_xgb.best_value:.5f}")
    xgb_p={"objective":"binary:logistic","eval_metric":"logloss",
           "tree_method":"gpu_hist","device":"cuda","verbosity":0,
           "learning_rate":bpx["lr"],"max_depth":bpx["md"],"subsample":bpx["ss"],
           "colsample_bytree":bpx["cs"],"min_child_weight":bpx["mc"],
           "reg_alpha":bpx["a"],"reg_lambda":bpx["l"],"max_bin":bpx["mb"]}
else:
    lgb_p={"objective":"binary","metric":"binary_logloss","boosting_type":"gbdt",
           "verbosity":-1,"device":"gpu","gpu_use_dp":False,
           "n_estimators":5000,"learning_rate":0.01,"max_depth":6,"num_leaves":50,
           "min_child_samples":60,"subsample":0.8,"subsample_freq":1,"colsample_bytree":0.6,
           "reg_alpha":0.05,"reg_lambda":2.0,"min_split_gain":0.005,"max_bin":255,"path_smooth":0.5}
    xgb_p={"objective":"binary:logistic","eval_metric":"logloss",
           "tree_method":"gpu_hist","device":"cuda","verbosity":0,
           "learning_rate":0.01,"max_depth":6,"subsample":0.75,"colsample_bytree":0.55,
           "min_child_weight":70,"reg_alpha":0.1,"reg_lambda":3.0,"max_bin":512}

# ═══════════════════════════════════════════════
# LEVEL-1 ENSEMBLE: 10 seed × 5 fold × 3 model (GPU)
# ═══════════════════════════════════════════════
SEEDS=[42,2024,7,1453,99,314,777,2025,11,555]; NF=5
print(f"\n[B1] Level-1 GPU: {len(SEEDS)}s x {NF}f x 3m = {len(SEEDS)*NF*3} model")

# LGB GPU
print("\n  LGB GPU...")
oof_l=np.zeros(len(y_train));te_l=np.zeros(len(X_test))
for sd in SEEDS:
    skf=StratifiedKFold(n_splits=NF,shuffle=True,random_state=sd)
    for f,(tr,va) in enumerate(skf.split(X_train,y_train)):
        p=lgb_p.copy();p["random_state"]=sd+f
        dt=lgb.Dataset(X_train[tr],label=y_train[tr],feature_name=fn,free_raw_data=False)
        dv=lgb.Dataset(X_train[va],label=y_train[va],feature_name=fn,free_raw_data=False)
        es=150 if lgb_p.get("boosting_type")!="dart" else 50
        m=lgb.train(p,dt,valid_sets=[dv],callbacks=[lgb.early_stopping(es,verbose=False),lgb.log_evaluation(0)])
        oof_l[va]+=m.predict(X_train[va])/len(SEEDS)
        te_l+=m.predict(X_test)/(NF*len(SEEDS))
        del dt,dv,m;gc.collect()
    print(f"    sd={sd}: {average_precision_score(y_train,oof_l*len(SEEDS)/(SEEDS.index(sd)+1)):.5f}")
print(f"  → LGB: {average_precision_score(y_train,oof_l):.5f}")

# XGB GPU
print("\n  XGB GPU...")
oof_x=np.zeros(len(y_train));te_x=np.zeros(len(X_test))
for sd in SEEDS:
    skf=StratifiedKFold(n_splits=NF,shuffle=True,random_state=sd)
    for f,(tr,va) in enumerate(skf.split(X_train,y_train)):
        p=xgb_p.copy();p["random_state"]=sd+f
        dt=xgb.DMatrix(X_train[tr],label=y_train[tr],feature_names=fn)
        dv=xgb.DMatrix(X_train[va],label=y_train[va],feature_names=fn)
        dte=xgb.DMatrix(X_test,feature_names=fn)
        m=xgb.train(p,dt,num_boost_round=5000,evals=[(dv,"v")],early_stopping_rounds=150,verbose_eval=False)
        oof_x[va]+=m.predict(dv)/len(SEEDS)
        te_x+=m.predict(dte)/(NF*len(SEEDS))
        del dt,dv,dte,m;gc.collect()
    print(f"    sd={sd}: {average_precision_score(y_train,oof_x*len(SEEDS)/(SEEDS.index(sd)+1)):.5f}")
print(f"  → XGB: {average_precision_score(y_train,oof_x):.5f}")

# CatBoost GPU
if HAS_CB:
    print("\n  CB GPU...")
    oof_c=np.zeros(len(y_train));te_c=np.zeros(len(X_test))
    for sd in SEEDS:
        skf=StratifiedKFold(n_splits=NF,shuffle=True,random_state=sd)
        for f,(tr,va) in enumerate(skf.split(X_train,y_train)):
            m=cb.CatBoostClassifier(
                iterations=5000,learning_rate=0.01,depth=7,l2_leaf_reg=4.0,
                subsample=0.75,colsample_bylevel=0.55,min_child_samples=70,
                early_stopping_rounds=150,random_seed=sd+f,verbose=0,
                eval_metric="Logloss",
                task_type="GPU",           # ← GPU
                devices="0",
            )
            m.fit(X_train[tr],y_train[tr],eval_set=(X_train[va],y_train[va]))
            oof_c[va]+=m.predict_proba(X_train[va])[:,1]/len(SEEDS)
            te_c+=m.predict_proba(X_test)[:,1]/(NF*len(SEEDS))
            del m;gc.collect()
        print(f"    sd={sd}: {average_precision_score(y_train,oof_c*len(SEEDS)/(SEEDS.index(sd)+1)):.5f}")
    print(f"  → CB: {average_precision_score(y_train,oof_c):.5f}")

# ═══════════════════════════════════════════════
# LEVEL-2 STACKING
# ═══════════════════════════════════════════════
print(f"\n[B2] Level-2 stacking...")
if HAS_CB:
    meta_tr=np.column_stack([oof_l,oof_x,oof_c]); meta_te=np.column_stack([te_l,te_x,te_c])
else:
    meta_tr=np.column_stack([oof_l,oof_x]); meta_te=np.column_stack([te_l,te_x])

skf2=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
oof_stk=np.zeros(len(y_train));te_stk=np.zeros(len(X_test))
for tr,va in skf2.split(meta_tr,y_train):
    sc=StandardScaler().fit(meta_tr[tr])
    lr=LogisticRegression(C=1.0,max_iter=1000)
    lr.fit(sc.transform(meta_tr[tr]),y_train[tr])
    oof_stk[va]=lr.predict_proba(sc.transform(meta_tr[va]))[:,1]
    te_stk+=lr.predict_proba(sc.transform(meta_te))[:,1]/5
print(f"  Stack: {average_precision_score(y_train,oof_stk):.5f}")

# ═══════════════════════════════════════════════
# OPTIMAL BLEND (0.01 adım)
# ═══════════════════════════════════════════════
print(f"\n[B3] Optimal blend...")
best_s1=0;best_w1=None
if HAS_CB:
    oo={"l":oof_l,"x":oof_x,"c":oof_c}
    tt={"l":te_l,"x":te_x,"c":te_c}
    for wl in np.arange(0.20,0.80,0.01):
        for wx in np.arange(0.02,0.45,0.01):
            wc=round(1-wl-wx,2)
            if wc<0.02 or wc>0.60: continue
            sc=average_precision_score(y_train,wl*oof_l+wx*oof_x+wc*oof_c)
            if sc>best_s1: best_s1=sc;best_w1={"l":round(wl,2),"x":round(wx,2),"c":round(wc,2)}
else:
    oo={"l":oof_l,"x":oof_x}; tt={"l":te_l,"x":te_x}
    for wl in np.arange(0.30,0.90,0.01):
        wx=round(1-wl,2)
        sc=average_precision_score(y_train,wl*oof_l+wx*oof_x)
        if sc>best_s1: best_s1=sc;best_w1={"l":round(wl,2),"x":round(wx,2)}

oof_l1=sum(best_w1[k]*oo[k] for k in best_w1)
te_l1=sum(best_w1[k]*tt[k] for k in best_w1)
print(f"  L1 blend: {best_s1:.5f} w={best_w1}")

# L1 + L2 mix
best_f=0;best_a=0
for a in np.arange(0,1.01,0.01):
    sc=average_precision_score(y_train,a*oof_l1+(1-a)*oof_stk)
    if sc>best_f: best_f=sc;best_a=round(a,2)
print(f"  L1+L2: alpha={best_a} → {best_f:.5f}")

final_oof=best_a*oof_l1+(1-best_a)*oof_stk
final_test=best_a*te_l1+(1-best_a)*te_stk

# ═══════════════════════════════════════════════
# SUBMISSION
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"★ FINAL OOF PR-AUC: {best_f:.5f}")
print(f"  LGB:{average_precision_score(y_train,oof_l):.5f} XGB:{average_precision_score(y_train,oof_x):.5f}" +
      (f" CB:{average_precision_score(y_train,oof_c):.5f}" if HAS_CB else ""))
print(f"  L1 blend:{best_s1:.5f} Stack:{average_precision_score(y_train,oof_stk):.5f}")
print(f"  Kalib: tr={y_train.mean():.4f} oof={final_oof.mean():.4f} te={final_test.mean():.4f}")

sub=pd.DataFrame({"appointment_id":test_ids,"label_noshow":final_test})
ss=pd.read_csv(os.path.join(BASE_PATH,'sample_submission.csv'))
sub=sub.set_index('appointment_id').loc[ss['appointment_id']].reset_index()
sub.to_csv("submission.csv",index=False)
print(f"\n✅ submission.csv ({len(sub)} satir)")
print(sub.head())
