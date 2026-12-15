import numpy as np
import pandas as pd
from scipy.stats import t
from pathlib import Path
import argparse

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="复算前程无忧报价差与遗漏变量归零阈值")
parser.add_argument(
    "--input", type=Path, default=root.parent / "MVP/前程无忧/岗位审计.csv"
)
parser.add_argument("--out", type=Path, default=root / "结果")
args = parser.parse_args()
a = pd.read_csv(args.input, keep_default_na=False).query("有报价==1").copy()


def reg(a, fe=False, omit=(), flag=False, base=False):
    a = a[~a.原表行.isin(omit)].copy()
    x = a.技术提及.to_numpy()
    y = np.log(a.中点.astype(float).to_numpy())
    d = a[["城市", "学历", "职能", "高级"] + ([] if base else ["经验"])].astype(str)
    if fe:
        d["组"] = a.公司名称 + "|" + a.职能
    if flag:
        d["个案"] = a.原表行.eq(8239).astype(str)
    z = np.column_stack(
        [np.ones(len(a)), pd.get_dummies(d, drop_first=True, dtype=float)]
    )
    xx, yy = (
        np.column_stack([x, y])
        - z @ np.linalg.lstsq(z, np.column_stack([x, y]), rcond=1e-10)[0]
    ).T
    b = xx @ yy / (xx @ xx)
    res = yy - b * xx
    n = len(a)
    g = a.公司名称.nunique()
    df = n - np.linalg.matrix_rank(z) - 1
    scores = pd.Series(xx * res).groupby(a.公司名称.to_numpy()).sum().values
    se = np.linalg.norm(scores) / (xx @ xx) * np.sqrt(g / (g - 1) * (n - 1) / df)
    m = t.ppf(0.975, g - 1) * se
    scale = np.linalg.norm(res) / np.linalg.norm(xx)
    f = abs(b) / scale
    rv = 2 * f / (np.sqrt(4 + f * f) + f)
    assert abs(rv * scale / (1 - rv) ** 0.5 - abs(b)) < 1e-9
    assert (
        abs(b - np.linalg.lstsq(np.column_stack([x, z]), y, rcond=1e-10)[0][0]) < 1e-8
    )

    return (
        xx @ xx,
        res @ res,
        100 * np.expm1(b),
        100 * np.expm1(b - m),
        100 * np.expm1(b + m),
        100 * rv,
    )


models = []
leave = []
assert len(a) == 1227 and a.原表行.is_unique
for fix in [False, True]:
    label = "修正漏标" if fix else "原编码"
    if fix:
        idx = a.原表行.isin([5, 1091, 1549, 2072, 3482, 7754, 8365, 8778])
        assert idx.sum() == 8 and a.loc[idx, "技术提及"].sum() == 0
        a.loc[idx, "技术提及"] = 1
    c = a[a.groupby(["公司名称", "职能"]).技术提及.transform("nunique") == 2]
    assert len(c) == (91 if fix else 99)
    firm = a.loc[a.原表行.eq(8239), "公司名称"].item()
    for name, data, fe in [
        ("全部", a, False),
        ("可比组", c, False),
        ("组内", c, True),
        ("组内剔除两条同名广告", c[~c.原表行.isin([8239, 8766])], True),
        ("组内剔除广发信用卡中心", c[c.公司名称 != firm], True),
    ]:
        q = reg(data, fe)
        o = reg(data, fe, base=True)
        bench = 100 * (1 - np.array(q[:2]) / o[:2])
        models.append([label, name, len(data), data.公司名称.nunique(), *q[2:], *bench])
    for k in sorted(c.公司名称.unique()):
        subset = c[c.公司名称 != k]
        leave.append([label, k, len(subset), *reg(subset, True)[2:]])
cols = ["报价差%", "95%下界", "95%上界", "归零阈值%"]
results = pd.DataFrame(
    models,
    columns=[
        "编码",
        "规格",
        "广告数",
        "雇主数",
        *cols,
        "经验对技能偏R²%",
        "经验对报价偏R²%",
    ],
)
sensitivity = pd.DataFrame(leave, columns=["编码", "剔除雇主", "剩余广告数", *cols])
np.testing.assert_allclose(
    results["报价差%"],
    [18.762, 8.600, 4.722, 7.394, 9.177, 21.669, 11.730, 8.130, 11.451, 13.994],
    atol=0.001,
)
assert len(sensitivity) == 47
args.out.mkdir(exist_ok=True, parents=True)
for name, df in [("报价与敏感性", results), ("逐家剔除", sensitivity)]:
    df.to_csv(
        args.out / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )
print(results.round(2).to_string(index=False))
print(sensitivity.groupby("编码")["报价差%"].agg(["min", "max"]))
