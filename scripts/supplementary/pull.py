import wandb, json, sys, collections
EXTRA={("legnini23","graph","bjz79kcp"):("InterScale_hyperparameter_sweep","bjz79kcp"),("melton25","node","yqvyut7l"):("InterScale_hyperparameter_sweep","yqvyut7l"),("melton25","node","ppierz1l"):("InterScale_hyperparameter_sweep","ppierz1l"),("legnini23","graph","old_o7wazwe2"):("InterScale_hyperparameter_sweep","o7wazwe2"),("legnini23","node_reg","old_o1b6yyqe"):("InterScale_hyperparameter_sweep","o1b6yyqe"),("melton25","graph","old_nokz6xxu"):("InterScale_hyperparameter_sweep","nokz6xxu"),("melton25","node","old_mup84drw"):("InterScale_hyperparameter_sweep","mup84drw"),("melton25","node_reg","old_bhlsgxfu"):("InterScale_hyperparameter_sweep","bhlsgxfu"),("damond19","graph","old_i0ugx7s3"):("InterScale_hyperparameter_sweep","i0ugx7s3"),("chen22","graph","old_c04kmu1z"):("InterScale_hyperparameter_sweep","c04kmu1z"),("chen22","node","old_tae0t1p6"):("InterScale_hyperparameter_sweep","tae0t1p6")}
api = wandb.Api(timeout=120)
ENT="francesca-drummer"
SW = EXTRA if len(sys.argv)>2 else {
 # (dataset, task, model): (project, sweep)
 ("legnini23","node_reg","cell_seed"):("InterScale_hyperparameter_sweep","ze40fzaz"),
 ("legnini23","node_reg","models.yml"):("InterScale_hyperparameter_sweep","txiad640"),
 ("melton25","node_reg","models.yml"):("InterScale_hyperparameter_sweep","p5q4yr1n"),
 ("melton25","graph","GNN"):("InterScale_hyperparameter_sweep","6qip4qz4"),
 ("melton25","graph","InterScale"):("InterScale_hyperparameter_sweep","8a7ycqw7"),
 ("melton25","graph","PCATransformer"):("InterScale_hyperparameter_sweep","8v6uc6k4"),
 ("chen22","graph","GNN"):("InterScale_hyperparameter_sweep","39pecmnt"),
 ("chen22","graph","InterScale"):("InterScale_hyperparameter_sweep","tohmr60x"),
 ("chen22","graph","PCATransformer"):("InterScale_hyperparameter_sweep","3pfj292b"),
 ("chen22","node","GNN"):("InterScale_hyperparameter_sweep","8zpa634k"),
 ("chen22","node","InterScale"):("InterScale_hyperparameter_sweep","0vn9y1n5"),
 ("chen22","node","PCATransformer"):("InterScale_hyperparameter_sweep","mg6bc24j"),
 ("damond19","graph","GNN"):("InterScale_hyperparameter_sweep","pzz25qfw"),
 ("damond19","graph","InterScale"):("InterScale_hyperparameter_sweep","8jvwjnba"),
 ("damond19","graph","PCATransformer"):("InterScale_hyperparameter_sweep","463vbe99"),
 ("vannan25","graph","GCN"):("vannan25","jb3dzgzj"),
 ("vannan25","graph","PCATransformer"):("vannan25","ijhz91yi"),
 ("vannan25","graph","InterScale"):("vannan25","eafccnt9"),
 ("gabitto24","graph","GCN"):("gabitto24","q5fk8n4h"),
 ("gabitto24","graph","PCATransformer"):("gabitto24","y97h9o86"),
 ("gabitto24","graph","InterScale"):("gabitto24","vng1c3zh"),
}
def flat(d,p=""):
    o={}
    for k,v in d.items():
        if isinstance(v,dict) and not (set(v)=={"value"} ):
            o.update(flat(v,p+k+"."))
        else:
            o[p+k]= v["value"] if isinstance(v,dict) else v
    return o
out={}
for key,(proj,sid) in SW.items():
    try:
        sw=api.sweep(f"{ENT}/{proj}/{sid}"); runs=list(sw.runs); kind="sweep"
        sweepcfg=sw.config
    except Exception as e:
        try:
            runs=[api.run(f"{ENT}/{proj}/{sid}")]; kind="run"; sweepcfg=None
        except Exception as e2:
            print(key,sid,"ERR",e,e2); continue
    rs=[]
    for r in runs:
        rs.append(dict(id=r.id,name=r.name,state=r.state,cfg=flat(dict(r.config)),
                       summary={k:v for k,v in r.summary._json_dict.items() if isinstance(v,(int,float,str)) and not k.startswith("_") and ("epoch" in k or k.startswith("val_") or k.startswith("test_") or "param" in k)}))
    out["|".join(key)]=dict(project=proj,id=sid,kind=kind,sweep_params=(sweepcfg or {}).get("parameters"),runs=rs)
    print(key,sid,kind,len(rs),collections.Counter(r["state"] for r in rs))
json.dump(out,open(sys.argv[1],"w"),default=str,indent=1)
