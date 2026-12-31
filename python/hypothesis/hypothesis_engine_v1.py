from __future__ import annotations
import argparse, json, math, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, spearmanr

EXCLUDE = {"order_item_id", "id"}

def cramers_v(table):
    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    r, k = table.shape
    if n == 0 or min(r-1, k-1) <= 0: return 0.0, float(p)
    phi2 = chi2 / n
    # bias-corrected Cramer V
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1)) if n > 1 else phi2
    rcorr = r - ((r-1)**2)/(n-1) if n > 1 else r
    kcorr = k - ((k-1)**2)/(n-1) if n > 1 else k
    den = min(kcorr-1, rcorr-1)
    v = math.sqrt(phi2corr/den) if den > 0 else 0.0
    return float(v), float(p)

def epsilon_squared(groups, h, n):
    k = len(groups)
    if n <= k or k < 2: return 0.0
    return float(max(0.0, (h-k+1)/(n-k)))

def strength(effect):
    a=abs(effect)
    if a >= .5: return "LARGE"
    if a >= .3: return "MODERATE"
    if a >= .1: return "SMALL"
    return "NEGLIGIBLE"

def safe_name(s): return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s))[:100]

def load_json(p):
    with open(p, encoding="utf-8") as f: return json.load(f)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--schema-report', required=True)
    ap.add_argument('--target-report', required=False)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--output-dir', default=None)
    args=ap.parse_args()
    out=Path(args.output_dir or f"reports/hypothesis/{args.run_id}")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(args.input) if args.input.lower().endswith(('.xlsx','.xlsm','.xls')) else pd.read_csv(args.input, low_memory=False)
    schema=load_json(args.schema_report)
    target=None; target_type=None
    if args.target_report and Path(args.target_report).exists():
        tr=load_json(args.target_report)
        target=tr.get('selected_target') or tr.get('target') or tr.get('target_column')
        target_type=tr.get('target_type')
    if not target:
        cands=schema.get('target_candidates') or []
        if cands:
            c=cands[0]; target=c.get('column') if isinstance(c,dict) else c
    if target not in df.columns: target=None

    numeric=[c for c in df.select_dtypes(include=np.number).columns if c not in EXCLUDE]
    categorical=[c for c in df.columns if c not in numeric and c != target]
    # Drop obvious identifiers / high-cardinality fields.
    prof=schema.get('columns') or schema.get('column_profiles') or []
    if isinstance(prof, dict): prof=[dict(v, column=k) if isinstance(v,dict) else {'column':k} for k,v in prof.items()]
    role={str(x.get('column')):str(x.get('role','')) for x in prof if isinstance(x,dict)}
    categorical=[c for c in categorical if role.get(c,'').lower() not in {'identifier','identifier_candidate','text','sparse_text_or_feature'} and df[c].nunique(dropna=True) <= 25]
    numeric=[c for c in numeric if role.get(c,'').lower() not in {'identifier','identifier_candidate'}]

    findings=[]
    def add(kind, variables, statement, test, stat, p, effect, sample, direction=None):
        q=None
        findings.append({"hypothesis_id":f"H{len(findings)+1}","kind":kind,"variables":variables,"statement":statement,"test":test,"statistic":None if stat is None else float(stat),"p_value":None if p is None else float(p),"effect_size":None if effect is None else float(effect),"effect_strength":strength(effect or 0),"sample_size":int(sample),"direction":direction,"status":"SUPPORTED" if p is not None and p<0.05 and abs(effect or 0)>=0.10 else ("STATISTICALLY_SIGNIFICANT_BUT_SMALL" if p is not None and p<0.05 else "NOT_SUPPORTED")})

    if target:
        y=df[target]
        if target_type and str(target_type).lower().startswith('class') or y.dtype == object or y.nunique(dropna=True)<=10:
            # categorical predictors
            for c in categorical:
                x=pd.DataFrame({'x':df[c], 'y':y}).dropna()
                if len(x)<30 or x.x.nunique()<2 or x.y.nunique()<2: continue
                tab=pd.crosstab(x.x,x.y)
                if min(tab.shape)<2: continue
                v,p=cramers_v(tab)
                add('categorical_vs_target',[c,target],f"{target} varies across {c} groups.",'Chi-square / Cramer\'s V',None,p,v,len(x))
            # numeric predictors
            for c in numeric:
                x=pd.DataFrame({'x':df[c], 'y':y}).dropna()
                if len(x)<30 or x.x.nunique()<5 or x.y.nunique()<2: continue
                groups=[g['x'].to_numpy() for _,g in x.groupby('y', observed=True) if len(g)>=3]
                if len(groups)<2: continue
                h,p=kruskal(*groups)
                e=epsilon_squared(groups,h,len(x))
                add('numeric_vs_target',[c,target],f"{target} differs across levels of {c}.",'Kruskal-Wallis / epsilon-squared',h,p,e,len(x))
        else:
            for c in numeric:
                x=pd.DataFrame({'x':df[c], 'y':y}).apply(pd.to_numeric,errors='coerce').dropna()
                if len(x)<30 or x.x.nunique()<5 or x.y.nunique()<5: continue
                r,p=spearmanr(x.x,x.y)
                add('numeric_vs_target',[c,target],f"{c} is associated with {target}.",'Spearman correlation',r,p,abs(r),len(x), 'positive' if r>0 else 'negative')
            for c in categorical:
                x=pd.DataFrame({'x':df[c], 'y':pd.to_numeric(y,errors='coerce')}).dropna()
                if len(x)<30 or x.x.nunique()<2: continue
                groups=[g.y.to_numpy() for _,g in x.groupby('x', observed=True) if len(g)>=3]
                if len(groups)<2: continue
                h,p=kruskal(*groups); e=epsilon_squared(groups,h,len(x))
                add('categorical_vs_target',[c,target],f"{target} differs across {c} groups.",'Kruskal-Wallis / epsilon-squared',h,p,e,len(x))
    else:
        for i,c in enumerate(numeric):
            for d in numeric[i+1:]:
                x=df[[c,d]].apply(pd.to_numeric,errors='coerce').dropna()
                if len(x)<30: continue
                r,p=spearmanr(x[c],x[d])
                if abs(r)>=.25:
                    add('numeric_relationship',[c,d],f"{c} and {d} are associated.",'Spearman correlation',r,p,abs(r),len(x),'positive' if r>0 else 'negative')

    findings.sort(key=lambda z:(0 if z['status']=='SUPPORTED' else 1 if z['status']=='STATISTICALLY_SIGNIFICANT_BUT_SMALL' else 2, -abs(z['effect_size'] or 0), z['p_value'] if z['p_value'] is not None else 1))
    for i,f in enumerate(findings,1): f['hypothesis_id']=f'H{i}'
    findings=findings[:12]
    for f in findings:
        f['rank']=findings.index(f)+1
        f['chart_type'] = 'grouped_bar' if f['kind']=='categorical_vs_target' else ('boxplot' if f['kind']=='numeric_vs_target' and target else 'correlation')

    supported=sum(f['status']=='SUPPORTED' for f in findings)
    report={"engine_version":"V1.0","run_id":args.run_id,"rows":len(df),"columns":len(df.columns),"target":target,"target_type":target_type,"hypotheses_generated":len(findings),"supported_hypotheses":supported,"findings":findings,"governance":{"calculations_authority":"ADIS Python hypothesis engine","llm_may_calculate":False,"causal_claims_allowed":False,"statistical_significance_threshold":0.05,"practical_significance_threshold":0.10}}
    (out/'hypothesis_report.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    pd.DataFrame(findings).to_csv(out/'hypothesis_summary.csv',index=False)
    compact={"hypotheses_generated":len(findings),"supported_hypotheses":supported,"target":target,"findings":findings[:8]}
    print('ADIS HYPOTHESIS ENGINE V1.0')
    print(f'Run ID: {args.run_id}')
    print(f'Rows: {len(df)}')
    print(f'Target: {target or "NONE"}')
    print(f'Hypotheses generated: {len(findings)}')
    print(f'Supported hypotheses: {supported}')
    print('ADIS HYPOTHESIS ENGINE COMPLETE')
    print('ADIS_HYPOTHESIS_JSON='+json.dumps(compact,separators=(',',':')))

if __name__=='__main__': main()
