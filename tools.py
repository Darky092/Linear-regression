import numpy as np

def mse(coef,intersect,data,answers):
    y_pred = coef * data[:,0] + intersect
    return np.mean((answers - y_pred)**2)

def parabolFunc(x):
    return x**2

def derivedFunc(x):
    return 2*x

def gr_mserror(coef,intersect,data,answers):
    _pred = coef * data[:,0] + intersect
    errors = answers - _pred
    return np.array([-2/len(data)*np.sum(errors),
                     -2/len(data)* (errors @ (data[:, 0]))])


def mse_error_mat(x,w,y):
    pred = x @ w
    return np.sum((y - pred) ** 2)/ len(pred)


def gr_mseerror_mat(x,w,y):
    pred = x @ w
    return 2/len(x) * (y - pred) @ (-x) 