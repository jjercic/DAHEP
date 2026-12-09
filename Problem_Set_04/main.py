import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
plt.style.use("bmh")

data = np.loadtxt("decay.txt")

# PROBLEM 1

plt.figure(figsize = (10, 6))
plt.hist(data, bins = 50, color = "steelblue")
plt.xlim(0)
plt.xlabel("t [s]")
plt.ylabel("# events")
plt.savefig("plot1.png", dpi = 450)
plt.show()

# PROBLEM 2

def pdf_th(t, tau = 2):
    return (1 / tau) * np.exp(-t / tau)

t = np.linspace(0, 10, 1000)
pdf1 = pdf_th(t, tau = 0.5)
pdf2 = pdf_th(t, tau = 2)
pdf3 = pdf_th(t, tau = 1)
plt.figure(figsize = (10, 6))
plt.plot(t, pdf1, color = "firebrick", label = r"$\tau = 0.5$")
plt.plot(t, pdf2, color = "darkorange", label = r"$\tau = 2$")
plt.plot(t, pdf3, color = "steelblue", label = r"$\tau = 1$")
plt.xlabel("t [s]")
plt.ylabel(r"$f\;(t, \tau)$")
plt.legend()
plt.savefig("plot2.png", dpi = 450)
plt.show()

print("Probability to measure value t = 1 s or less with tau = 2:", 100 * integrate.quad(pdf_th, 0, 1, args = (2))[0], "%")

# PROBLEM 3

taus = np.linspace(0, 3, 1000)
taus = np.delete(taus, 0)
pdf = pdf_th(t = 1, tau = taus)
plt.figure(figsize = (10, 6))
plt.plot(taus, pdf, color = "steelblue", label = r"$t = 1$")
plt.xlabel(r"$\tau$ [s]")
plt.ylabel(r"$L(\tau)$")
plt.xlim(0, 3)
plt.legend()
plt.savefig("plot3.png", dpi = 450)
plt.show()

# PROBLEM 4

# -2ln(L)
def logL(tau, N, t):
    return 2 * N * np.log(tau) + (2 / tau) * np.sum(t)

taus = np.linspace(0.1, 3, 1000)
#taus = np.linspace(1.0, 1.5, 1000)
logL_vals = logL(taus, len(data), data)
plt.figure(figsize = (10, 6))
plt.plot(taus, logL_vals, color = "steelblue")
plt.xlabel(r"$\tau$ [s]")
plt.ylabel(r"$-2\log L(\tau)$")
plt.xlim(0.5, 1.5)
plt.ylim(20000, 40000)
plt.savefig("plot4.png", dpi = 450)
plt.show()

idx_min = np.argmin(logL_vals)
tau_min = taus[idx_min]

print("ML estimator for mean lifetime:", tau_min, "s")
print("Exact mean lifetime:", np.mean(data), "s")

N = len(data)
h = 1e-5

d2_logL = (logL(tau_min + h, N, data) - 2 * logL(tau_min, N, data) + logL(tau_min - h, N, data)) / (h**2)
sigma = np.sqrt(2.0 / d2_logL)
print(f"Numerical:  +/- {sigma:.5f} s")

# PROBLEM 5

from iminuit import Minuit
from iminuit.cost import UnbinnedNLL

cost = UnbinnedNLL(data, pdf_th) # AS PROBLEM 4
m = Minuit(cost, tau = 1) # MINIMIZER OBJECT
m.limits["tau"] = (0.5, 5) 
m.migrad() # MINIMIZING UnbinnedNLL
m.hesse()  # CALCULATES STD. SYM. ERR. AT MIN FOUND BY migrad()
m.minos()  # CALCULATES STD. ASYM. ERR.

print(f"Minuit estimation: tau = {m.values['tau']:.5f} +/- {m.errors['tau']:.5f} s")
print(f"Minuit asymmetric: +{m.merrors['tau'].upper:.5f} / {m.merrors['tau'].lower:.5f} s")