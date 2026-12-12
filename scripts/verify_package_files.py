#!/usr/bin/env python3
from pathlib import Path
import hashlib, json, argparse
from scipy.stats import spearmanr
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Check manuscript values and experimental provenance.')
parser.add_argument('--results', type=Path, default=ROOT/'results/archived_experiment')
parser.add_argument('--data-root', type=Path, default=ROOT/'Full Dataset-MSR')
parser.add_argument('--code', type=Path, default=ROOT/'code/TREAD_MSR.py')
parser.add_argument('--output', type=Path, default=ROOT/'verification')
args = parser.parse_args()
RES, OUT = args.results, args.output
OUT.mkdir(parents=True, exist_ok=True)
provenance_issues = []
FAMS=('aeeem','jira','promise')
records=[]

def ensure(label, observed, expected, tol=.00051):
    passed=np.isclose(float(observed),float(expected),rtol=0,atol=tol)
    records.append(dict(check=label,observed=float(observed),expected=float(expected),tolerance=tol,pass_=bool(passed)))
    if not passed: print(f'FAIL: {label}: observed {observed}, expected {expected}')

def csv(name): return pd.read_csv(RES/name)

original_code = args.code
m=json.loads((RES/'run_manifest.json').read_text())
observed_sha=hashlib.sha256(original_code.read_bytes()).hexdigest() if original_code.is_file() else None
hash_match=observed_sha is not None and observed_sha==m['script_sha256']
if not hash_match:
    provenance_issues.append('Source code hash differs from manifest or code is missing.')
expected_hashes=m['input_hashes']
input_matches=0
source_data_present=True
for key, digest in expected_hashes.items():
    family, project=key.split('/',1)
    candidates=[p for p in args.data_root.rglob('*.csv') if p.parent.name.lower()==family.lower() and p.stem.lower()==project.lower()]
    if len(candidates)!=1:
        source_data_present=False
        provenance_issues.append(f'{key}: expected one dataset CSV; found {len(candidates)}')
    elif hashlib.sha256(candidates[0].read_bytes()).hexdigest()!=digest:
        provenance_issues.append(f'{key}: dataset hash differs from manifest')
    else:
        input_matches+=1
assert m['mode']=='full'
assert m['settings']['downstream_seeds']==10
integrity=json.loads((RES/'integrity_report.json').read_text())
assert integrity['completed_ok']==19 and integrity['integrity_errors']==0

inventory=csv('dataset_inventory.csv')
profile=csv('representation_profiles.csv')
diag=csv('target_diagnoses.csv')
rq2=csv('diagnostic_associations.csv')
abl=csv('ablation_associations.csv')
ext=csv('external_diagnostic_associations.csv')
full=csv('downstream_full_metrics.csv')
sens=csv('sensitivity_results.csv')
analysis=csv('project_rq2_analysis.csv')
assert len(inventory)==len(diag)==len(analysis)==19
assert {'R0','R1','U','K0','K1'}.issubset(diag.columns)
assert not diag[['R0','R1','U']].isna().any().any()

# Table II: class-representation structure, component medians, project medians.
table2=[]
expected_t2={'aeeem':(5,5,.546,.441,.037),'jira':(1,0,.169,.365,.076),'promise':(1,5,.754,.435,.054)}
for family in FAMS:
    d=diag[diag.family==family]
    pp=profile[profile.family==family]
    vals=(int((d.K0>1).sum()),int((d.K1>1).sum()),pp.D.median(),pp.A.median(),d.U.median())
    n0,n1,med_d,med_a,med_u=vals
    for label,val,ref,tol in zip(('K0_multi','K1_multi','D_median','A_median','U_median'),vals,expected_t2[family],(0,0,.00051,.00051,.00051)):
        ensure('Table II '+family+' '+label,val,ref,tol)
    table2.append(dict(Family=family.upper(),K0_multi=f'{n0}/{len(d)}',K1_multi=f'{n1}/{len(d)}',D_median=med_d,A_median=med_a,U_median=med_u))
pd.DataFrame(table2).to_csv(OUT/'table_II_rebuilt.csv',index=False)

# Table III correlations - no module rows or seeds treated as independent.
expected_t3={'aeeem':(1.0,-.9,.9),'jira':(-.05,-1/6,11/15),'promise':(.7,.9,1.0),'overall':(.66,.33,.49)}
table3=[]
for fam in (*FAMS,'overall'):
    part=analysis if fam=='overall' else analysis[analysis.family==fam]
    def rho(diagnostic,outcome):
        d=rq2[(rq2.family==fam)&(rq2.type==('RQ2_secondary' if outcome=='full_logloss' else 'RQ2'))&(rq2.diagnostic==diagnostic)&(rq2.outcome==outcome)]
        assert len(d)==1, (fam,diagnostic,outcome)
        pairs=part[[diagnostic,outcome]].dropna()
        observed=float(spearmanr(pairs[diagnostic],pairs[outcome]).statistic)
        ensure('Table III stored '+fam+' '+diagnostic,observed,d.iloc[0].spearman_rho,1e-6)
        return observed
    r0=rho('R0','proximate_logloss_y0');r1=rho('R1','proximate_logloss_y1');u=rho('U','full_logloss')
    for label,v,ex in zip(('R0','R1','U'),(r0,r1,u),expected_t3[fam]):ensure('Table III '+fam+' '+label,v,ex,.0051)
    table3.append(dict(Family=fam.upper(),n=len(part),rho_R0=r0,rho_R1=r1,rho_U=u))
pd.DataFrame(table3).to_csv(OUT/'table_III_rebuilt.csv',index=False)

# Table IV: average learner seed results per target, then median across targets.
exp_t4={'aeeem':(.315,.629,.415,.335,.009),'jira':(.345,.517,.350,.284,.019),'promise':(.806,.258,.061,.367,.372)}
table4=[]
metrics=('full_logloss','full_auprc','full_mcc','full_recall','full_fpr')
for fam in FAMS:
    d=full[(full.family==fam)&(full.learner=='GBT')]
    assert d.groupby('target').seed.nunique().eq(10).all()
    summary=d.groupby('target')[list(metrics)].mean().median()
    for name,exp in zip(metrics,exp_t4[fam]):ensure('Table IV '+fam+' '+name,summary[name],exp,.00051)
    table4.append({'Family':fam.upper(),**summary.to_dict()})
pd.DataFrame(table4).to_csv(OUT/'table_IV_rebuilt.csv',index=False)

# Table V: class-agnostic controls versus full-target loss.
exp_t5={'aeeem':(.9,-.1,-.3,-.3),'jira':(11/15,.65,19/60,.1),'promise':(1.,-.9,.3,-.9)}
controls=('U','mean_predictive_entropy','mmd','domain_separability')
table5=[]
entropy=csv('predictive_uncertainty.csv')
control_data=analysis.merge(entropy[entropy.scope=='proximate'][['family','target','mean_predictive_entropy']],on=['family','target'],validate='one_to_one')
for fam in FAMS:
    vals=[]
    for metric in controls:
        d=ext[(ext.family==fam)&(ext.outcome=='full_logloss')&(ext.diagnostic==metric)]
        assert len(d)==1
        pairs=control_data.loc[control_data.family==fam,[metric,'full_logloss']].dropna()
        observed=float(spearmanr(pairs[metric],pairs.full_logloss).statistic)
        ensure('Table V stored '+fam+' '+metric,observed,d.iloc[0].spearman_rho,1e-6)
        vals.append(observed)
    for name,x,y in zip(controls,vals,exp_t5[fam]):ensure('Table V '+fam+' '+name,x,y,.0051)
    table5.append({'Family':fam.upper(),**dict(zip(controls,vals))})
pd.DataFrame(table5).to_csv(OUT/'table_V_rebuilt.csv',index=False)

# Table VI: q=5, alpha grid, median U across 5/9/5 target projects.
exp_t6={'aeeem':(.004,.037,.101),'jira':(.010,.076,.158),'promise':(.009,.054,.109)}
table6=[]
for fam in FAMS:
    row={'Family':fam.upper()}
    for alpha,reference in zip((.01,.05,.1),exp_t6[fam]):
        d=sens[(sens.family==fam)&(sens.dimension=='q_alpha')&(sens.q==5)&np.isclose(sens.alpha,alpha)]
        assert len(d)==len(diag[diag.family==fam]),(fam,alpha,len(d))
        med=float(d.U.median())
        ensure('Table VI '+fam+' alpha '+str(alpha),med,reference,.00051)
        row[f'alpha_{alpha:.2f}']=med
    table6.append(row)
pd.DataFrame(table6).to_csv(OUT/'table_VI_rebuilt.csv',index=False)

# Figure 5: complete ablation panels (all five variants, all three families).
expected_abl={
 0:{'TREAD':(1,-.05,.7),'source_frequency':(-.4,-.05,.7),'single_component':(-.4,-.05,.7),'transfer_only':(.5,.05,.7),'ambiguity_only':(.9,-.1,.7)},
 1:{'TREAD':(-.9,-1/6,.9),'source_frequency':(-.9,-1/6,.9),'single_component':(-1,-1/6,.9),'transfer_only':(-.6,-1/6,.9),'ambiguity_only':(-1,-.2,.7)},
}
for cls, rows in expected_abl.items():
    for variant,vals in rows.items():
        for fam,exp in zip(FAMS,vals):
            d=abl[(abl.type==f'RQ3_y{cls}')&(abl.diagnostic==variant)&(abl.family==fam)]
            assert len(d)==1
            ensure(f'Figure 5 class{cls} {fam} {variant}',float(d.iloc[0].spearman_rho),exp,.0051)

for family,n in [('aeeem',61),('jira',65),('promise',20)]:
    arr=inventory[inventory.family==family].shared_family_metrics.unique().tolist()
    assert arr==[n], (family,arr)

# Cross-check retained feature counts and component admissibility.
keys=['family','target']
retained=csv('source_feature_preprocessing.csv').groupby(keys).kept_for_this_target.sum()
reference=diag.set_index(keys).n_features_after_selection
for filename in ('project_rq2_analysis.csv','family_centered_project_data.csv','retrospective_prevalence_checks.csv'):
    observed=csv(filename).set_index(keys).n_features_after_selection
    for key,value in reference.items():
        if key not in observed.index or observed.loc[key]!=value:
            provenance_issues.append(f'{filename}: {key[0]}/{key[1]} retained feature count differs from target_diagnoses.csv')
for key,value in reference.items():
    if key not in retained.index or retained.loc[key]!=value:
        provenance_issues.append(f'{key[0]}/{key[1]} retained feature count differs from preprocessing records')
for row in profile.to_dict('records'):
    key=(row['family'],row['target'])
    minimum=max(m['settings']['component_min_floor'],int(reference.loc[key]))
    if row['n_yg']<minimum:
        provenance_issues.append(f"{key[0]}/{key[1]} class {row['class']} group {row['group']}: {row['n_yg']} observations; minimum {minimum}")

report={'paper':'Beyond Source Similarity: Diagnosing Evidence Adequacy for Defect Prediction',
        'full_recorded_targets':19,
        'recorded_script_hash_match':hash_match,
        'matching_dataset_hashes':input_matches,
        'expected_dataset_hashes':len(expected_hashes),
        'provenance_checks_pass':not provenance_issues,
        'provenance_issues':provenance_issues,
        'verified_checks':len(records),
        'all_checks_pass':all(r['pass_'] for r in records),
        'source_data_present':source_data_present,
        'scope':'Numerical checks use saved experimental outputs. Provenance checks assess recorded hashes and metadata consistency; no model retraining or independent proximity recomputation is performed.'}
(OUT/'numerical_verification_report.json').write_text(json.dumps(report,indent=2)+'\n')
pd.DataFrame(records).to_csv(OUT/'numerical_verification_checks.csv',index=False)
print('PASS' if report['all_checks_pass'] else 'FAIL', ':',sum(r['pass_'] for r in records),'of',len(records),'numeric checks passed')
for issue in provenance_issues:
    print('PROVENANCE ERROR:',issue)
print('Saved rebuilt tables and report under',OUT)
if not report['all_checks_pass'] or provenance_issues:
    raise SystemExit(1)
