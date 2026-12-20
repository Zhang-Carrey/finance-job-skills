"""运行分解与复核.py和crosscheck.do后检查不同估计方法所得的数值。"""
import numpy as np,pandas as pd,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
a=pd.read_csv('两组变化.csv');b=pd.read_csv('stata_terms.csv')
c=pd.read_csv('任务对照.csv');d=pd.read_csv('stata_tasks.csv')
assert list(c.指标)==list(d.measure)
for u,v in [(a.iloc[:,2:],b.iloc[:,2:]),(c.iloc[:,4:6],d.iloc[:,1:])]:
    m=np.abs(u.to_numpy()-v.to_numpy())
    assert m.max()<1e-9
    print(m.size,m.max())
print(a.iloc[4,3+1]/a.iloc[4,5+1])
