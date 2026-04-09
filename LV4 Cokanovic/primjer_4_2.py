import numpy as np
import matplotlib.pyplot as plt
import sklearn.linear_model as lm
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

def non_func(x):
    y = 1.6345 - 0.6235*np.cos(0.6067*x) - 1.3501*np.sin(0.6067*x) - 1.1622 * np.cos(2*x*0.6067) - 0.9443*np.sin(2*x*0.6067)
    return y

def add_noise(y):
    np.random.seed(14)
    varNoise = np.max(y) - np.min(y)
    y_noisy = y + 0.1*varNoise*np.random.normal(0,1,len(y))
    return y_noisy
 
x = np.linspace(1,10,50)
y_true = non_func(x)
y_measured = add_noise(y_true)

x = x[:, np.newaxis]
y_measured = y_measured[:, np.newaxis]

# make polynomial features
degrees = [2, 6, 15]
MSEtrain = []
MSEtest = []

plt.figure()

for d in degrees:
    poly = PolynomialFeatures(degree=d)
    xnew = poly.fit_transform(x)

    np.random.seed(12)
    indeksi = np.random.permutation(len(xnew))
    indeksi_train = indeksi[0:int(np.floor(0.7*len(xnew)))]
    indeksi_test = indeksi[int(np.floor(0.7*len(xnew)))+1:len(xnew)]

    xtrain = xnew[indeksi_train, :]
    ytrain = y_measured[indeksi_train]

    xtest = xnew[indeksi_test, :]
    ytest = y_measured[indeksi_test]

    linearModel = lm.LinearRegression()
    linearModel.fit(xtrain, ytrain)

    ytrain_p = linearModel.predict(xtrain)
    ytest_p = linearModel.predict(xtest)

    MSEtrain.append(mean_squared_error(ytrain, ytrain_p))
    MSEtest.append(mean_squared_error(ytest, ytest_p))

    plt.plot(x, linearModel.predict(xnew), label=f'degree={d}')

plt.plot(x, y_true, 'k', label='stvarna funkcija')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

print("MSEtrain =", MSEtrain)
print("MSEtest =", MSEtest)

# razlika je u tome sto se u zadatku 1 dobivaju losiji podatci jer koristimo obicni linearni model, a u drugom zadatku su bolji podatci i grafovi jer koristimo prosireni linearni
# model s polinomskim clanovima i daje manju gresku