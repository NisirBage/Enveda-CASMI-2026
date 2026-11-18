import os,sys,csv,pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
sys.path.append("scripts"); import pubchem_stage3 as s3
D="data/external/pubchem/stage3"
found=[r["scoring_ik14"] for r in csv.DictReader(open("experiments/exp06b/lookups.csv")) if r["status"]=="found"]
fs=pa.array(found); hit=set()
for p in sorted(x for x in os.listdir(D) if x.endswith(".parquet")):
    k=pq.read_table(os.path.join(D,p),columns=["fast_ik14"])["fast_ik14"]
    hit|=set(pc.filter(fs,pc.is_in(fs,value_set=pc.drop_null(k).combine_chunks())).to_pylist())
miss=[f for f in found if f not in hit]
st=pq.read_table("data/interim/structures.parquet",columns=["scoring_ik14","normalized_smiles"]).to_pydict()
smi=dict(zip(st["scoring_ik14"],st["normalized_smiles"]))
for m in miss: print(m, s3._work(smi[m]), smi[m])
