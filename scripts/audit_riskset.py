"""Risk-set sizes, prevalence and early unregistrations per cut-off with the strict rule (unregistered before day d);
reproduces the cohorts of Lim (2026). Usage: python -I audit_riskset.py <data_dir> [out_json]"""
import sys, json, pandas as pd
D=sys.argv[1]; KEY=["code_module","code_presentation","id_student"]
si=pd.read_csv(f"{D}/studentInfo.csv",na_values=["?"]); sr=pd.read_csv(f"{D}/studentRegistration.csv",na_values=["?"])
r=si.merge(sr,on=KEY); r["ns"]=r.final_result.isin(["Fail","Withdrawn"])
sv=pd.read_csv(f"{D}/studentVle.csv",usecols=KEY+["date","sum_click"],dtype={"code_module":"category","code_presentation":"category"})
out={}
for d in (7,14,28):
    known=r.date_unregistration.notna()&(r.date_unregistration<d); rs=r[~known]
    c=sv[sv.date<=d].groupby(KEY,observed=True).sum_click.sum().reset_index()
    z=rs.merge(c,on=KEY,how="left").sum_click.isna().sum()
    e=r[known&(r.date_unregistration>0)]
    out[d]={"excluded":int(known.sum()),"excluded_pre_start(<=0)":int((known&(r.date_unregistration<=0)).sum()),
            "risk_set":len(rs),"prev":round(rs.ns.mean(),4),"zero_clicks":int(z),
            "in_course_unreg_after_start":int(len(e)),"by_module":e.groupby("code_module").size().reindex(sorted(r.code_module.unique()),fill_value=0).to_dict(),
            "prev_by_module":rs.groupby("code_module").ns.mean().round(3).to_dict(),"n_by_module":rs.groupby("code_module").size().to_dict()}
pp=r.groupby(["code_module","code_presentation"]).ns.mean()
out["pres_nonsuccess_min"]=[str(pp.idxmin()),round(pp.min(),3)]; out["pres_nonsuccess_max"]=[str(pp.idxmax()),round(pp.max(),3)]
w=r.groupby(["code_module","code_presentation"]).final_result.apply(lambda s:(s=="Withdrawn").mean())
out["withdrawn_share_range"]=[round(w.min(),3),round(w.max(),3)]
print(json.dumps(out,indent=1))
json.dump(out,open(sys.argv[2] if len(sys.argv)>2 else "audit_riskset_lt.json","w"),indent=1)
