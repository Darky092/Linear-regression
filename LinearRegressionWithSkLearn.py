from sklearn.datasets import make_regression
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np


X , y = make_regression(n_samples=50, n_features=1, n_informative=1,
                        noise=10,random_state=11)


model = LinearRegression()
model.fit(X=X,y=y)




















#visualise two
# fig = plt.figure(figsize=(10,6))
# x = np.arange(-3,3)
# model_y_sk = model.coef_[0] * x + model.intercept_

# plt.plot(x, model_y_sk, linewidth=2, c='r', label=f'linear_model = {model.coef_[0]:.2f}x + {model.intercept_:.2f}')
# plt.scatter(x=X,y=y)
# plt.plot([0,1],[model.intercept_,model.intercept_], 'y', linewidth=3)
# plt.plot([1,1],[model.intercept_,model.intercept_+model.coef_[0]], 'y', linewidth=3)
# plt.grid()
# plt.xlabel('feature')
# plt.ylabel('target')
# plt.legend(prop={'size': 16})
# plt.show()


#visualise
# fig = plt.figure(figsize=(10,6))
# plt.scatter(X,y)
# plt.xlabel('feature')
# plt.ylabel('target')
# plt.show()