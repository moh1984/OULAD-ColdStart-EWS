"""Supplementary audit: risk-set boundary variants, early unregistrations per module and the pattern of exact
duplicate rows in studentVle (share by presentation, group sizes). Used for Section 3.2.
Usage: python -I audit_duplicates.py <data_dir>"""
import sys, pandas as pd
D=sys.argv[1]; KEY=["code_module","code_presentation","id_student"]
si=pd.read_csv(f"{D}/studentInfo.csv",na_values=["?"]); sr=pd.read_csv(f"{D}/studentRegistration.csv",na_values=["?"])
r=si.merge(sr,on=KEY); r["ns"]=r.final_result.isin(["Fail","Withdrawn"])
for d in (7,14,28):
    for op,name in [(lambda x:x<d,"<"),(lambda x:x<=d,"<=")]:
        known=r.date_unregistration.notna()&op(r.date_unregistration); rs=r[~known]
        print(d,name,len(rs),round(rs.ns.mean(),4))
# risk set if we also exclude unregistration-before-start but keep missing-date
print("withdrawn w/o unreg date by module:", r[(r.final_result=="Withdrawn")&r.date_unregistration.isna()].code_module.value_counts().to_dict())
# in-course early withdrawals per module available as proxy positives, split pre/post start
for d in (7,14,28):
    e=r[r.date_unregistration.notna()&(r.date_unregistration<=d)]
    print(d,"early unreg total",len(e),"after day0:",int((e.date_unregistration>0).sum()), e[e.date_unregistration>0].groupby("code_module").size().to_dict())
sv=pd.read_csv(f"{D}/studentVle.csv",dtype={"code_module":"category","code_presentation":"category"})
dup=sv.duplicated(keep=False)
print("exact-dup share by presentation (top/bottom):")
s=sv.assign(d=dup).groupby(["code_module","code_presentation"],observed=True).d.mean().sort_values()
print(s.head(3).round(3).to_dict(), s.tail(3).round(3).to_dict())
g=sv[dup].groupby(KEY+["id_site","date","sum_click"],observed=True).size()
print("dup group size dist:", g.value_counts().head(5).to_dict())
