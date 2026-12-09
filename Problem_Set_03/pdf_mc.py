import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
import random
plt.style.use("bmh")

def Gaussian(x, mu = 0, sigma = 1):
    return (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

# PROBLEM 1

x = np.linspace(-5, 5, 5000)
g1 = Gaussian(x, 0, 1)
g2 = Gaussian(x, 1, 1)
g3 = Gaussian(x, 0, 2)

plt.figure(figsize = (10, 6))
plt.plot(x, g1, label = r"$\mu = 0$, $\sigma = 1$")
plt.plot(x, g2, label = r"$\mu = 1$, $\sigma = 1$")
plt.plot(x, g3, label = r"$\mu = 0$, $\sigma = 2$")
plt.xlim(-5, 5)
plt.title("Gaussian Distribution PDF")
plt.xlabel(r"$x$")
plt.ylabel("Probability")
plt.legend()
plt.savefig("plot1.png", dpi = 450)
plt.show()

# P(M >= 205 GeV)
p1 = integrate.quad(Gaussian, 205, np.inf, args = (200, 2))[0]
print("P(M >= 205 GeV) = ", p1 * 100, "%")

# P(199 GeV <= M <= 201 GeV)
p2 = integrate.quad(Gaussian, 199, 201, args = (200, 2))[0]
print("P(199 GeV <= M <= 201 GeV) = ", p2 * 100, "%")

# P(2 Independent Particles with M >= 203 GeV)
p3 = (integrate.quad(Gaussian, 203, np.inf, args = (200, 2))[0]) ** 2
print("P(2 Independent Particles with M >= 203 GeV) = ", p3 * 100, "%")

# PROBLEM 2

def pdf(x):
    return Gaussian(x, 0, 1)

def cdf_(pdf, Xmin = -5, Xmax = 5, Nsteps = 10000):
    cdf = np.zeros(Nsteps)
    for i, xi in enumerate(np.linspace(Xmin, Xmax, Nsteps)):
        cdf[i] = integrate.quad(pdf, Xmin, xi)[0]
    return cdf

pdf_vals = pdf(x)
cdf_vals = cdf_(pdf, -5, 5, 5000)

plt.figure(figsize = (10, 6))
plt.plot(x, pdf_vals, label = "PDF")
plt.plot(x, cdf_vals, label = "CDF")
plt.xlim(-5, 5)
plt.title("Gaussian Distribution PDF and CDF")
plt.xlabel(r"$x$")
plt.ylabel("Probability")
plt.legend()
plt.savefig("plot2.png", dpi = 450)
plt.show()    

# PROBLEM 3

def acc_rej_method(pdf, Xmin, Xmax, N):
    x_accepted = []
    tries = 0
    rng = random.uniform
    
    domain = np.linspace(Xmin, Xmax, 10000)
    F_max = np.max(pdf(domain))
    
    while len(x_accepted) < N:
        x_try = rng(Xmin, Xmax)
        u_try = rng(0, F_max)
        if u_try < pdf(x_try):
            x_accepted.append(x_try)
        tries += 1
        
    print("Acceptance-Rejection Method:")    
    print("Number of tries:", tries)
    print("Number of accepted samples:", len(x_accepted))
    print("Acceptance ratio:", len(x_accepted) / tries)
    return x_accepted

N = 1e4
x_samples = acc_rej_method(pdf, -5, 5, int(N))

plt.figure(figsize = (10, 6))
plt.hist(x_samples, bins = 25, density = True, label = "Acceptance-Rejection Method")
plt.plot(x, pdf_vals, label = "PDF")
plt.title("Acceptance-Rejection Sampling")
plt.xlabel(r"$x$")
plt.ylabel("Probability Density")
plt.legend()
plt.savefig("plot3.png", dpi = 450)
plt.show()

# PROBLEM 5

def inversion_method(pdf, Xmin, Xmax, N):
    x_accepted = []
    tries = 0
    rng = random.uniform

    domain = np.linspace(Xmin, Xmax, 10000)
    cdf = cdf_(pdf, Xmin, Xmax, 10000)
    cdf /= cdf[-1]

    while len(x_accepted) < N:
        u_try = rng(0, 1)
        x_try = np.interp(u_try, cdf, domain)
        x_accepted.append(x_try)
        tries += 1
    print("Inversion Method:")
    print("Number of random numbers generated:", tries)
    return x_accepted

N = 1e4
x_samples = inversion_method(pdf, -5, 5, int(N))

plt.figure(figsize = (10, 6))
plt.hist(x_samples, bins = 25, density = True, label = "Inversion Method")
plt.plot(x, pdf_vals, label = "PDF")
plt.title("Inversion Method Sampling")
plt.xlabel(r"$x$")
plt.ylabel("Probability Density")
plt.legend()
plt.savefig("plot4.png", dpi = 450)
plt.show()

