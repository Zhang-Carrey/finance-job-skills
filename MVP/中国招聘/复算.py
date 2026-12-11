"""在本目录下重建分析样本、证据片段、样本筛选和全部回归。"""
from pathlib import Path
import ast
import hashlib
import re

import numpy as np
import pandas as pd
from scipy.stats import t

BASE = Path(__file__).resolve().parent
RAW = BASE / "原始数据"
OUT = BASE / "结果"
OUT.mkdir(exist_ok=True)
FILES = {"lagou_hz_2.csv": "22c70309bf8862bd04ae5f4caba269fb7ddb1aba453a09d86f8f1e89e8fa50ca",
         "position_sql.csv": "a958a27dc0df5f9d1f5f0620c415da8d19134df37f88d8f1efe3aec11f30393a"}
PATTERNS = {
    "SQL": r"(?<![a-z])(?:sql(?:\s*server)?|mysql|postgresql|pl\s*/\s*sql|tsql)(?![a-z])",
    "Python": r"(?<![a-z])python(?![a-z])",
    "Excel": r"(?<![a-z])excel(?![a-z])",
    "AI": r"人工智能|机器学习|深度学习|神经网络|(?<![a-z])(?:tensorflow|pytorch|xgboost)(?![a-z])",
}
TAG_FAMILY = {"数据库","数据仓库","ETL","DBA","建模","数据挖掘","机器学习","算法","可视化","商业智能","BI",
              "MYSQL","SQL","PYTHON","JAVA","HADOOP","SCALA","爬虫"}
counts = []
models = []
examples = []


def read_input(name, encoding):
    assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == FILES[name]
    return pd.read_csv(RAW / name, encoding=encoding, keep_default_na=False, dtype=str)


def step(source, label, df):
    counts.append({"样本": source, "步骤": label, "行数": len(df)})
    return df.copy()


def wages(df):
    ranges = df["salary"].str.extract(r"(?i)^\s*(\d+(?:\.\d+)?)k\s*[-–]\s*(\d+(?:\.\d+)?)k\s*$").astype(float) * 1000
    ranges.columns = ["low", "high"]
    out = df.join(ranges)
    out["mid"] = (out.low + out.high) / 2
    return out[(out.low > 0) & (out.high >= out.low)].copy()


def hangzhou():
    source = "杭州2018"
    d = step(source, "原始记录", read_input("lagou_hz_2.csv", "utf-8-sig"))
    d["job_id"] = d["link-href"].str.extract(r"/jobs/(\d+)\.html$")
    assert d.job_id.notna().all()
    d = step(source, "有效唯一职位ID", d.drop_duplicates("job_id"))
    d["industry"] = d.company_industry.str.split("\n").str[0]
    d = step(source, "行业含金融", d[d.industry.str.split(",").apply(lambda x: "金融" in x)])
    d = step(source, "平台工作性质全职", d[d.work_type.eq("全职")])
    d = step(source, "排除标题写实习的冲突行", d[~d.job_title.str.contains("实习")])
    d = step(source, "去除同雇主同标题同描述同报价", d.drop_duplicates(["company_name","job_title","job_desc","salary"]))
    d = step(source, "具有职位正文及双端有效报价", wages(d[d.job_desc.str.strip().ne("")]))
    d["employer"] = d.company_name.str.split("\n").str[0].str.strip()
    d["experience"] = d.work_year.str.replace(r"经验|\s|/", "", regex=True)
    d["edu"] = d.education.str.replace(r"\s|/", "", regex=True)
    d["role"] = np.select([d.job_title.str.contains("开发|工程师|数据仓库|技术总监"),d.job_title.str.contains("建模|科学家"),
                           d.job_title.str.contains("产品|需求")], ["工程开发","建模科学","产品需求"], default="分析及其他")
    for skill, pattern in PATTERNS.items():
        d[skill] = d.job_desc.str.contains(pattern, flags=re.I).astype(int)
        for row in d.itertuples():
            hit = re.search(pattern, row.job_desc, re.I)
            if hit:
                examples.append({"job_id":row.job_id, "employer":row.employer, "title":row.job_title, "skill":skill,
                                 "evidence":row.job_desc[max(0,hit.start()-32):hit.end()+40].replace("\n"," ")})
    d["SQL或Python"] = d[["SQL","Python"]].max(axis=1)
    d["高级头衔"] = d.job_title.str.contains("经理|资深|高级|专家|总监|主管|负责人").astype(int)
    d["log_text_chars"] = np.log1p(d.job_desc.str.len())
    return d


def national():
    source = "全国2017"
    d = step(source, "原始记录", read_input("position_sql.csv", "gb18030"))
    d = step(source, "有效唯一职位ID", d[d.positionId.ne("")].drop_duplicates("positionId"))
    d = step(source, "行业含金融", d[d.industryField.str.split(",").apply(lambda x: "金融" in x)])
    d["tags"] = d.positionLables.apply(lambda s: [v.upper() for v in ast.literal_eval(s or "[]")])
    d = step(source, "排除标题或标签含实习", d[~(d.positionName.str.contains("实习") | d.tags.apply(lambda x: any("实习" in v for v in x)))])
    d = step(source, "删除同雇主同城同标题同标签同经验学历报价重复", d.drop_duplicates(["companyId","city","positionName","positionLables","workYear","education","salary"]))
    d = step(source, "具有标签有效报价和控制字段", wages(d[d.tags.astype(bool) & d[["city","secondType","education","workYear","companyId"]].ne("").all(axis=1)]))
    d["技术标签"] = d.tags.apply(lambda x: int(bool(TAG_FAMILY.intersection(x))))
    return d.rename(columns={"companyId":"employer","positionId":"job_id","positionName":"job_title",
                             "workYear":"experience","education":"edu","secondType":"role"})


def fit(d, source, spec, variable, controls=(), numeric=(), wage="mid", record=True):
    cat = pd.get_dummies(d[list(controls)].astype(str), drop_first=True, dtype=float) if controls else pd.DataFrame(index=d.index)
    x = np.column_stack([np.ones(len(d)), d[variable], d[list(numeric)], cat])
    n, k = x.shape
    assert np.linalg.matrix_rank(x) == k, (source, spec, "rank")
    y = np.log(d[wage].to_numpy())
    b = np.linalg.lstsq(x,y,rcond=None)[0]
    cluster = pd.factorize(d.employer)[0]
    g = max(cluster)+1
    scores = np.zeros((g,k))
    np.add.at(scores, cluster, x * (y-x@b)[:,None])
    bread = np.linalg.inv(x.T@x)
    v = (g/(g-1))*((n-1)/(n-k)) * bread @ (scores.T @ scores) @ bread
    se = v[1,1]**0.5
    ci = b[1] + np.array([-1,1])*t.ppf(.975,g-1)*se
    if record:
        models.append(dict(样本=source,设定=spec,工资口径=wage,技能=variable,观察=n,雇主=g,命中=int(d[variable].sum()),
                           系数=b[1],聚类SE=se,差异百分比=100*np.expm1(b[1]),下限百分比=100*np.expm1(ci[0]),
                           上限百分比=100*np.expm1(ci[1]),p=2*t.sf(abs(b[1]/se),g-1),参数数=k))
    return 100*np.expm1(b[1])


def main():
    hz,cn = hangzhou(), national()
    main_ctl = ["experience","edu","role"]
    for label, ctl in [("未调整",[]),("经验学历",main_ctl[:2]),("经验学历及职能",main_ctl)]:
        fit(hz,"杭州2018",label,"SQL或Python",ctl)
    for bound in ["low","high"]:
        fit(hz,"杭州2018","经验学历及职能","SQL或Python",main_ctl,wage=bound)
    for skill in PATTERNS:
        fit(hz,"杭州2018","分技能单独调整",skill,main_ctl)
    fit(hz,"杭州2018","加高级头衔及描述长度","SQL或Python",main_ctl,["高级头衔","log_text_chars"])
    # 语义核查：这四条仅把 SQL/Python 列为“优先”；其余可能仍列多种工具备选。
    prefer_only = {"4297842", "4449454", "4504528", "4504490"}
    assert prefer_only <= set(hz.loc[hz["SQL或Python"].eq(1),"job_id"])
    hz["去仅优先"] = hz["SQL或Python"] * (~hz.job_id.isin(prefer_only))
    fit(hz,"杭州2018","仅优先归为未明确","去仅优先",main_ctl)
    hz["desc_norm"] = hz.job_desc.str.replace(r"\s+", "", regex=True)
    dedup = hz.drop_duplicates(["employer","desc_norm"])
    fit(dedup,"杭州2018","同雇主同正文仅保留原始首行","SQL或Python",main_ctl)
    analysis_roles = hz[hz.role.eq("分析及其他")]
    fit(analysis_roles,"杭州2018","仅分析及其他职能","SQL或Python",["experience","edu"])
    exact_title = hz[hz.job_title.eq("数据分析师")]
    fit(exact_title,"杭州2018","仅精确同名数据分析师（未调整）","SQL或Python")
    both = hz.groupby("employer")["SQL或Python"].transform("nunique").eq(2)
    fit(hz[both],"杭州2018","仅两类均有的雇主：雇主固定效应","SQL或Python",["employer"])
    for label,ctl in [("未调整",[]),("城市学历经验",["city","experience","edu"]),("加平台细分岗位类别",["city","experience","edu","role"])]:
        fit(cn,"全国2017",label,"技术标签",ctl)
    cn["公司内同职能"] = cn.employer + "／" + cn.role
    for key, label in [("employer","同雇主内"),("公司内同职能","同雇主同细分职能内")]:
        varies = cn.groupby(key)["技术标签"].transform("nunique").eq(2)
        fit(cn[varies], "全国2017",label,"技术标签",[key])
        if key == "公司内同职能":
            fit(cn[varies],"全国2017","严格共同样本未调整","技术标签")
            fit(cn[varies],"全国2017","严格共同样本城市学历经验及细分职能","技术标签",["city","experience","edu","role"])
            fit(cn[varies],"全国2017","同雇主同细分职能内加经验学历","技术标签",[key,"experience","edu"])
    effects = []
    for employer in hz.employer.unique():
        sub=hz[hz.employer.ne(employer)]
        effects.append({"剔除雇主":employer,"剩余岗位":len(sub),"调整差异百分比":fit(sub,"杭州2018","逐雇主剔除","SQL或Python",main_ctl,record=False)})
    hz[["job_id","job_title","employer","industry","experience","edu","role","salary","low","high","mid",*PATTERNS,"SQL或Python","高级头衔","log_text_chars","去仅优先","job_desc"]].to_csv(OUT/"杭州逐岗分析样本.csv",index=False)
    cn[["job_id","job_title","employer","city","industryField","experience","edu","role","salary","low","high","mid","positionLables","技术标签"]].to_csv(OUT/"全国逐岗分析样本.csv",index=False)
    pd.DataFrame(counts).to_csv(OUT/"样本筛选.csv",index=False)
    pd.DataFrame(models).to_csv(OUT/"回归结果.csv",index=False)
    pd.DataFrame(examples).to_csv(OUT/"杭州技能证据.csv",index=False)
    pd.DataFrame(effects).to_csv(OUT/"杭州逐雇主剔除.csv",index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(models).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
