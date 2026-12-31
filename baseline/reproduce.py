"""Portable current-reference replay and full-retraining entry point.

Replay uses the explicitly included historical base prediction artifact.
Full retraining rebuilds that base and all 20 subsequent CatBoost fits.
"""
from pathlib import Path
import argparse,sys,json,hashlib,platform,importlib.metadata,time
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

PACKAGE=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--mode',choices=['replay','full-retrain'],default='replay')
    args=parser.parse_args();data=args.data_dir.resolve();out=args.output_dir.resolve()
    assert not out.is_relative_to(data) and not data.is_relative_to(out),'Output and input directories must be separate'
    assert not out.exists(),'Choose a new output directory to preserve existing results'
    recipe=json.loads((PACKAGE/'recipe.json').read_text())
    manifest=json.loads((PACKAGE/'package_manifest.json').read_text())
    for n,h in manifest.items():assert sha(PACKAGE/n)==h, n
    def check_input():
        current={n:sha(data/n) for n in recipe['input_hashes']}
        assert current==recipe['input_hashes'],'Official input hash mismatch'
        return current
    before=check_input()
    expected=recipe['environment'];assert platform.python_version()==expected['python']
    for n,v in expected['packages'].items():assert importlib.metadata.version(n)==v,(n,v)
    sys.path.insert(0,str(PACKAGE/'source'))
    from screen_product_relative_context import matrices
    from reproduction_pipeline import add_relationship_block,run_full_recipe
    train=pd.read_csv(data/'train.csv');test=pd.read_csv(data/'test.csv');sample=pd.read_csv(data/'sample_submission.csv')
    assert sample.SK_ID_CURR.equals(test.SK_ID_CURR)
    y=train.TARGET.to_numpy();folds=list(StratifiedKFold(5,shuffle=True,random_state=0).split(np.zeros(len(y)),y))
    out.mkdir(parents=True);start=time.time();details={}
    try:
        historical=pd.read_csv(PACKAGE/'base_prediction.csv');assert historical.SK_ID_CURR.equals(sample.SK_ID_CURR)
        if args.mode=='replay':base=historical.TARGET.to_numpy()
        else:
            _,r=run_full_recipe(train,test,'cuda',collect_oof=True,extra_component_seeds=[0,1,2],fold_random_state=0)
            assert set(r['component_predictions'])==set(recipe['direct_weights'])
            base=sum(recipe['direct_weights'][k]*v for k,v in r['component_predictions'].items())
            details['base_iterations']=r['components']
            details['base_vs_artifact_mean_absolute_difference']=float(np.mean(abs(base-historical.TARGET.to_numpy())))
        contributions={}
        for kind in ['context','age0','age1','age2']:
            pred=np.zeros(len(test))
            for k,(tr,va) in enumerate(folds,1):
                raw=train.iloc[tr].reset_index(drop=True);valid=train.iloc[va].reset_index(drop=True)
                x,xt=matrices(raw,test)
                if kind!='context':x=add_relationship_block(x,'age_event_timing');xt=add_relationship_block(xt,'age_event_timing')
                entry=recipe['models'][kind][str(k)]
                assert list(x.columns)==list(xt.columns)==entry['features']
                if args.mode=='replay':
                    model=CatBoostClassifier();model.load_model(str(PACKAGE/entry['path']))
                else:
                    _,xv=matrices(raw,valid)
                    if kind!='context':xv=add_relationship_block(xv,'age_event_timing')
                    model=CatBoostClassifier(**entry['parameters'],cat_features=x.select_dtypes(exclude='number').columns.tolist())
                    model.fit(x,y[tr],eval_set=(xv,y[va]),use_best_model=True)
                    modeldir=out/'models';modeldir.mkdir(exist_ok=True);model.save_model(str(modeldir/f'{kind}_fold{k}.cbm'))
                    details[f'{kind}_fold{k}_best_iteration']=int(model.get_best_iteration())
                pred+=model.predict_proba(xt)[:,1]/5
                print(f'{args.mode}: {kind} fold {k}/5 complete',flush=True)
            contributions[kind]=pred;check_input()
        context=.78*base+.22*contributions['context']
        prediction=.85*context+.05*(contributions['age0']+contributions['age1']+contributions['age2'])
        assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
        selected=pd.read_csv(PACKAGE/'submission.csv');assert selected.SK_ID_CURR.equals(sample.SK_ID_CURR)
        difference=np.abs(prediction-selected.TARGET.to_numpy())
        if args.mode=='replay':assert float(difference.max())<1e-6
        pd.DataFrame({'SK_ID_CURR':sample.SK_ID_CURR,'TARGET':prediction}).to_csv(out/'submission_reproduced.csv',index=False)
        details.update(mode=args.mode,rows=len(prediction),maximum_absolute_difference=float(difference.max()),
                       mean_absolute_difference=float(difference.mean()),seconds=time.time()-start,
                       base_artifact_required=args.mode=='replay',full_retraining_executed=args.mode=='full-retrain',
                       gpu_bitwise_reproduction_guaranteed=False)
        (out/'result.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    finally:
        after=check_input();(out/'integrity.json').write_text(json.dumps({'before':before,'after':after,'unchanged':before==after},indent=2),encoding='utf-8')
    print(json.dumps(details,indent=2),flush=True)

if __name__=='__main__':main()
