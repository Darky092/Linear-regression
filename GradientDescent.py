from LinearRegressionWithSkLearn import model
from LinearRegressionWithSkLearn import X
from LinearRegressionWithSkLearn import y
from tools import  parabolFunc , derivedFunc
import numpy as np
import matplotlib.pyplot as plt

learningRate = 0.1
start_pont =5
next_point = start_pont
X = np.linspace(-10,+10, 20)
Y = parabolFunc(X)

eps = 0.0001


x = []
x.append(next_point)
while True:
    current_point = next_point    
    next_point = -derivedFunc(current_point) * learningRate + current_point
    x.append(next_point)

    if (current_point - next_point) < eps:
        break


print(x)