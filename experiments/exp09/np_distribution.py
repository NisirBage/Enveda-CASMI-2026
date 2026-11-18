import os, csv, json, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
D="data/external/pubchem/stage3"
ps=sorted(p for p in os.listdir(D) if p.endswith(".parquet"))
nps=[];ks=[]
for p in ps:
    t=pq.read_table(os.path.join(D,p),columns=["np_score","fast_ik14"])
    nps.append(t["np_score"].to_numpy(zero_copy_only=False)); ks.append(pc.drop_null(t["fast_ik14"]).combine_chunks())
v=np.concatenate(nps); ok=v[~np.isnan(v)]
out={"n":int(v.size),"nan":int(np.isnan(v).sum()),"quantiles":{q:round(float(np.percentile(ok,q)),3) for q in (5,25,50,75,95,99)},
     "count_ge":{t:int((ok>=t).sum()) for t in (-1.0,-0.5,0.0,0.5,1.0,1.5,2.0)}}
k=pa.concat_arrays(ks); u=pc.unique(k)
out["keys"]=len(k); out["unique_keys"]=len(u)
found=[r["scoring_ik14"] for r in csv.DictReader(open("experiments/exp06b/lookups.csv")) if r["status"]=="found"]
s=set(u.to_pylist()); out["gap87_key_present"]=sum(f in s for f in found); out["gap87_n"]=len(found)
print(json.dumps(out,indent=1))
json.dump(out,open("experiments/exp09/np_distribution.json","w"),indent=1)
