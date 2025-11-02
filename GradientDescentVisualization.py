from LinearRegressionWithSkLearn import model
from LinearRegressionWithSkLearn import X
from LinearRegressionWithSkLearn import y
from tools import  parabolFunc , derivedFunc
import numpy as np
import matplotlib.pyplot as plt

learningRate = 0.1
start_point = 5
grad = derivedFunc(start_point)

X = np.linspace(-10,+10, 20)
Y = parabolFunc(X)

next_point = -grad * learningRate + start_point

plt.figure(figsize=(16,6))
plt.plot(X, Y, 'r', label='y(x)')
plt.plot(start_point, parabolFunc(start_point), '*g', label='GD')
plt.plot([start_point,next_point], parabolFunc(np.array([start_point,next_point])), '*--g', label='prev')
plt.legend()


newgrad = derivedFunc(next_point)
current = -newgrad* learningRate + next_point
plt.plot([next_point,current], parabolFunc(np.array([next_point,current])), '*--b', label='antigrad')


plt.show()