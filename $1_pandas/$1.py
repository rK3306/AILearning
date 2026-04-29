import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 可以通过传递一个 list 对象来创建一个 Series ，pandas 会默认创建整型索引
s = pd.Series([1,3,5,np.nan,6,8])
print(s)

# 通过传递一个 numpy array ，时间索引以及列标签来创建一DataFrame

dates= pd.date_range('20130101', periods=6)
print(dates)

df = pd.DataFrame(np.random.randn(6,4), index=dates, columns=list('ABCD'))
print(df)