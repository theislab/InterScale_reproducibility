import wandb,json,sys
api=wandb.Api(timeout=120)
projs=['GTLongRange_Legnini23','GTLongRange_CosmXPancreas','GTLongRange','GTLongRange_Chen22','GTLongRange_Damond19','InterScale_hyperparameter_sweep']
def flat(d,p=""):
    o={}
    for k,v in d.items():
        if isinstance(v,dict) and set(v)!={"value"}: o.update(flat(v,p+k+"."))
        else: o[p+k]=v["value"] if isinstance(v,dict) else v
    return o
out={}
for rid in ["o7wazwe2","nokz6xxu","mup84drw","o1b6yyqe","bhlsgxfu","i0ugx7s3","c04kmu1z","tae0t1p6"]:
    for p in projs:
        try:
            r=api.run(f"francesca-drummer/{p}/{rid}")
        except Exception: continue
        md=r.metadata or {}
        out[rid]=dict(project=p,name=r.name,state=r.state,cfg=flat(dict(r.config)),args=md.get("args"),
            summary={k:v for k,v in r.summary._json_dict.items() if isinstance(v,(int,float,str)) and not k.startswith("_")})
        print(rid,p,r.name,r.state,"args:"," ".join(md.get("args") or [])[-160:], "params", out[rid]["summary"].get("trainable_parameters"))
        break
    else: print(rid,"NOT FOUND")
json.dump(out,open(sys.argv[1],"w"),default=str,indent=1)
