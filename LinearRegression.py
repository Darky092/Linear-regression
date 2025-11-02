from sklearn.datasets import make_regression
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
from tools import mse, gr_mserror



eps = 0.0001
x, y = make_regression(n_samples=50, n_features=1, n_informative=1, noise=10, random_state=11)

w1 = 0
w0 = 0

learningRate = 0.1

next_w1 = w1
next_w0 = w0


for i in range(100):
    cur_w1 = next_w1
    cur_w0 = next_w0
    grads = gr_mserror(cur_w1, cur_w0, x, y)

    next_w0 = cur_w0 - learningRate * grads[0] 
    next_w1 = cur_w1 - learningRate * grads[1]
    if (abs(cur_w1 - next_w1) <= eps) and (abs(cur_w0 - next_w0) <= eps):
        break 

    print(f'Итерация: {i}')
    print(f'MSE: {mse(next_w1, next_w0, x, y)}')
    print(f'точка {next_w1}, {next_w0}')


pred = next_w1 * x + next_w0
fig = plt.figure(figsize=(10,6))
plt.plot(x, pred, 'r', linewidth=4, alpha=0.5, c='r')
plt.scatter(x,y)
plt.grid()
plt.show()

