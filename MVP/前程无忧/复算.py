"""Run with Python, pandas, openpyxl, numpy, scipy. Reads the fixed 51job snapshot."""
from pathlib import Path
import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "原始岗位.xlsx"
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == "b948d9a7d0993ff3d9f2dd7153a01acf8bc7a8090b5d561aa64af2bca071ed26"
d = pd.read_excel(SOURCE, dtype=str).fillna("").map(lambda s: unicodedata.normalize("NFKC",s).strip())
d["原表行"] = d.index + 2
flow = {"原表":len(d)}
d = d[d.公司类型.str.match(r"^(金融/投资/证券|银行|保险|信托/担保/拍卖/典当)(,|$)")].copy()
flow["首项行业为金融"] = len(d)
d = d[(d.职位信息.str.len() >= 30) & (d.公司名称 != "") & (d.职位名称 != "") & (d.地点 != "")].copy()
flow["具名有地点且正文至少30字"] = len(d)
d["城市"] = d.地点.str.split("-").str[0]
d = d[~d.职位名称.str.contains("实习|兼职")].copy()
flow["排除标题实习兼职"] = len(d)
d["标注正文"] = d.职位信息.str.split(r"职能类别[:：]|关键字[:：]|微信分享",n=1,regex=True).str[0]
d = d[d.标注正文.str.len() >= 30].copy()
flow["去除平台附带标签后有足够正文"] = len(d)
d["正文键"] = d.标注正文.str.replace(r"\s+", "",regex=True)
# Same employer, city and identical text can represent repostings under several titles.
d = d.sort_values("原表行").drop_duplicates(["公司名称","城市","职位名称","正文键"])
flow["同雇主城市标题与正文去重"] = len(d)
salary = d.薪资.str.extract(r"^(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)(千|万)/(月|年)$")
scale = salary[2].map({"千":1000,"万":10000}) / salary[3].map({"月":1,"年":12})
d["下端"] = pd.to_numeric(salary[0])*scale
d["上端"] = pd.to_numeric(salary[1])*scale
d["中点"] = (d.下端 + d.上端)/2
d["有报价"] = ((d.下端>0)&(d.上端>=d.下端)).astype(int)
patterns = {
 "SQL": r"(?<![a-z])(?:hive\s*sql|my\s*sql|postgre\s*sql|t[- ]?sql|pl/sql|sql(?:server)?)(?![a-z])",
 "Python":r"(?<![a-z])python(?:[23])?(?![a-z])",
 "办公": r"excel|office|办公软件",
 "AI":r"机器学习|深度学习|人工智能|神经网络|tensorflow|pytorch",
}
for name,pattern in patterns.items():
    d[name] = d.标注正文.str.contains(pattern,case=False,regex=True).astype(int)
sql_py = re.compile(patterns["SQL"]+"|"+patterns["Python"],re.I)
def snippet(s):
    m = sql_py.search(s)
    return s[max(0,m.start()-25):m.end()+28] if m else ""
d["证据片段"] = d.标注正文.map(snippet)
d["技术提及"] = d[["SQL","Python"]].max(axis=1)
def role(title):
    title = re.sub(r"(?:不做|不含|不带|不需|不用|不|非|无)销售", "", title)
    for name,p in [("技术开发",r"开发|算法|架构|运维|程序员|软件工程"),("销售客服",r"销售|客服|营销|理财顾问|客户经理|电销"),("风控",r"风控|风险|反欺诈|授信|征信"),("交易投研",r"交易|投研|投资研究|操盘|证券分析|量化"),("分析统计",r"分析|统计|数据"),("运营产品",r"运营|产品")]:
        if re.search(p,title):return name
    return "其他"
d["职能"] = d.职位名称.map(role)
d["高级"] = d.职位名称.str.contains("高级|资深|经理|总监|负责人|主管|首席").astype(int)
d["机构名线索"] = d.公司名称.str.contains("银行|证券|人寿|财产保险|保险股份|基金管理|信托有限|信托股份|消费金融").astype(int)
for k,p in {"投行":"投资银行|投行|保荐代表|股权承销","资管":"资产管理|(?<!投)资管|投资组合经理|基金经理","固收":"固定收益|固收|债券"}.items():
    d[k] = d.职位名称.str.contains(p).astype(int)
d.to_csv(ROOT/"岗位审计.csv",index=False,encoding="utf-8-sig")
a = d[d.有报价==1].copy()
flow["两端报价可折算月额"] = len(a)
pd.Series(flow,name="记录数").rename_axis("阶段").to_csv(ROOT/"样本流程.csv",encoding="utf-8-sig")
results=[]
def fit(label,frame,controls=(),within=False,y="中点",fe_key="公司名称"):
    z=frame.copy()
    X=pd.DataFrame({"常数":1.0,"技术提及":z.技术提及},index=z.index)
    for c in controls:
        if c in {"高级","办公","对数长度"}:X[c]=z[c]
        else:X=X.join(pd.get_dummies(z[c],prefix=c,drop_first=True,dtype=float))
    Y=np.log(z[y])
    g=z.公司名称
    effects=z[fe_key]
    if within:
        X=X.drop(columns="常数")
        X=X-X.groupby(effects).transform("mean")
        Y=Y-Y.groupby(effects).transform("mean")
    X=X.to_numpy(dtype=float)
    Y=Y.to_numpy()
    rank=np.linalg.matrix_rank(X); n=len(Y); groups=g.nunique()
    col=0 if within else 1
    if rank==np.linalg.matrix_rank(np.delete(X,col,axis=1)):raise ValueError("科技系数不可识别")
    inv=np.linalg.pinv(X)
    beta=inv@Y
    scores=pd.DataFrame((X*(Y-X@beta)[:,None])).groupby(g.to_numpy()).sum().to_numpy()
    bread=inv@inv.T
    k=rank+(effects.nunique() if within else 0)
    V=(bread@scores.T)@(scores@bread)*groups/(groups-1)*(n-1)/(n-k)
    se=np.sqrt(V[col,col]); b=beta[col]; margin=t.ppf(.975,groups-1)*se
    plusminus=100*np.expm1([b,b-margin,b+margin])
    results.append([label,n,groups,int(z.技术提及.sum()),int(z.groupby("公司名称").技术提及.nunique().eq(2).sum()),b,se,*plusminus])
a["对数长度"] = np.log(a.标注正文.str.len())
ctrl=["城市","经验","学历","职能","高级"]
fit("朴素",a)
fit("同城及可观测条件",a,ctrl)
fit("同雇主及可观测条件",a,ctrl,True)
fit("加入办公和正文长度",a,ctrl+["办公","对数长度"])
overlap=a[a.groupby("公司名称").技术提及.transform("nunique")==2]
fit("双组雇主同样本无雇主FE",overlap,ctrl)
fit("双组雇主同样本有雇主FE",overlap,ctrl,True)
fit("标题恰为数据分析师",a[a.职位名称=="数据分析师"],["城市","学历","经验"])
a["雇主职能"]=a.公司名称+"｜"+a.职能
cells=a[a.groupby("雇主职能").技术提及.transform("nunique")==2]
print("双组雇主职能单元", cells.雇主职能.nunique())
fit("双组雇主职能同样本可观测条件",cells,ctrl)
fit("双组雇主职能同样本单元FE",cells,["经验","学历","高级","城市"],True,fe_key="雇主职能")
for y in ["下端","上端"]:
    fit("报价"+y,a,ctrl,y=y)
fit("同雇主同城同正文仅留一条",a.drop_duplicates(["公司名称","城市","正文键"]),ctrl)
fit("名称有金融机构线索",a[a.机构名线索==1],ctrl)
r=pd.DataFrame(results,columns=["规格","岗位","雇主","命中","两组都有的雇主","系数","聚类SE","差异%","下界%","上界%"])
r.to_csv(ROOT/"模型结果.csv",index=False,encoding="utf-8-sig")
print(flow);print(r.round(3).to_string(index=False))
print(a.groupby("技术提及").中点.agg(["size","median"]));print(a[["投行","资管","固收"]].sum());print(d.groupby("技术提及").有报价.agg(["size","mean"]))
