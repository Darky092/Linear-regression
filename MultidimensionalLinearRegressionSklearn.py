from sklearn.datasets import make_regression
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
from tools import mse, gr_mserror


x , y = make_regression(n_samples=50, n_features=4, n_informative=4, noise=10, random_state=11)

model = LinearRegression()
model.fit(X=x,y=y)

# fig = plt.figure(figsize= (10,6))
# plt.plot(x, model.coef_*x+model.intercept_, 'r')
# plt.scatter(x,y)

# plt.show()