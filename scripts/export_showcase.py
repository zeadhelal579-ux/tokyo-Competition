"""Export aggregate evaluation statistics; never export row-level predictions or identifiers."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("showcase-output/data.js"))
args = parser.parse_args()
root = Path.cwd()
config = json.loads((root / "configs/workspace.json").read_text())
recipe = json.loads((root / "baseline/recipe.json").read_text())
results = []
for name in ("v8_expanded_20261116","v8_ext_impute_repeat_20261119"):
    source = root / "analysis/completed_runs" / name / "RESULTS.md"
    for line in source.read_text().splitlines():
        if not line.startswith("|") or "Hypothesis" in line or "---" in line:
            continue
        fields = [item.strip() for item in line.strip("|").split("|")]
        hypothesis, seed, control, candidate, delta, wins = fields
        results.append(dict(hypothesis=hypothesis,seed=int(seed),control=float(control),candidate=float(candidate),delta=float(delta),wins=wins,run="repeat" if "repeat" in name else "expanded"))
seeds = {}
for seed in config["validation"]["split_seeds"]:
    with np.load(root / f"baseline/oof/reference_oof_seed{seed}.npz",allow_pickle=False) as saved:
        y = saved["target"].astype(int); scores=saved["reference"]; folds=saved["fold"]
    order=np.argsort(-scores,kind="stable")
    ranked=y[order]; cumulative=np.cumsum(ranked)
    positives=int(y.sum()); total=len(y)
    cutoffs=[]
    for i in range(1,101):
        count=max(1,round(total*i/100)); caught=int(cumulative[count-1]); fp=count-caught
        cutoffs.append(dict(percent=i,count=count,caught=caught,precision=caught/count,recall=caught/positives,fpr=fp/(total-positives),threshold=float(scores[order[count-1]])))
    deciles=[]
    for j in range(10):
        lo,hi=round(total*j/10),round(total*(j+1)/10)
        count=hi-lo; caught=int(ranked[lo:hi].sum())
        deciles.append(dict(decile=j+1,count=count,positives=caught,rate=caught/count,mean=float(scores[order[lo:hi]].mean())))
    seeds[str(seed)]=dict(auc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)),logLoss=float(log_loss(y,scores)),brier=float(brier_score_loss(y,scores)),folds=[float(roc_auc_score(y[folds==j],scores[folds==j])) for j in range(1,6)],rows=total,positives=positives,cutoffs=cutoffs,deciles=deciles)
frame=pd.read_csv(root/"input/train.csv")
missing=[dict(feature=str(name),missing=int(n),rate=float(n/len(frame))) for name,n in frame.drop(columns=["SK_ID_CURR","TARGET"]).isna().sum().sort_values(ascending=False).items()]
data=dict(seeds=seeds,experiments=results,public_auc=config["public_auc_user_reported"],test_rows=61500,features=32,missing=missing,weights=recipe["direct_weights"],model_families={"context":5,"age_0":5,"age_1":5,"age_2":5})
path=args.output
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text("window.TOKYO_DATA = "+json.dumps(data,separators=(",",":"))+";\n")
print(f"Aggregate report: {len(results)} comparisons, 3 seeds, {len(missing)} features")
