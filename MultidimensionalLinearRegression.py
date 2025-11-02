import tools
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression


x,y = make_regression(n_samples=50, n_features=4, n_informative=4, noise=10, random_state=11)

x = np.column_stack([np.ones(x.shape[0]), x])

weights = np.zeros(x.shape[1])
learningRate = 0.1


nextWeights = weights

eps = 0.0001

for i in range(100):
    current_w = nextWeights
    
    
    nextWeights = current_w - learningRate * tools.gr_mseerror_mat(x=x,y=y,w=current_w)


    if np.linalg.norm(current_w - nextWeights, ord=2) <= eps:
        break
    print(f'Итерация: {i}')
    print(nextWeights)
    print(tools.mse_error_mat(x=x,y=y,w=nextWeights))

