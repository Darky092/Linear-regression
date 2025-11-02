from LinearRegressionWithSkLearn import model
from LinearRegressionWithSkLearn import X
from LinearRegressionWithSkLearn import y
from tools import mse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.axes3d import Axes3D



coefs_a = np.linspace(50,100, num=100)
coefs_b = np.linspace(-10,10,num=100)
w1, w0 = np.meshgrid(coefs_a,coefs_b)


fig = plt.figure(figsize=(15,10))
ax = fig.add_subplot(111,projection='3d')

zs = np.array([mse(i,j,X,y) for i, j in zip(np.ravel(w1),np.ravel(w0))])
Z = zs.reshape(w1.shape)

a = 50
b = 0.18

ax.plot_surface(w1, w0, Z, alpha=.5)
ax.scatter(model.coef_[0],model.intercept_, mse(model.coef_[0],model.intercept_,X,y), c='r', s=5)
ax.scatter(a, b, mse(a,b,X,y), c='r', s=5)

ax.set_xlabel(r'$w_1$')
ax.set_ylabel(r'$w_0$')
ax.set_zlabel('MSE')
plt.show()