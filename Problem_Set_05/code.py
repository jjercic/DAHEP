import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from scipy.optimize import brentq
plt.style.use("bmh")

# PROBLEM 1
F = [1, 2, 3, 4, 5]
a = [9.8, 21.2, 34.5, 39.9, 48.5]
a_unc = [1.0, 1.9, 3.1, 3.9, 5.1]

def pdf(F, m):
    return F / m

est, err = optimize.curve_fit(pdf, F, a, sigma = a_unc, absolute_sigma = True)
m_est = est[0]
m_unc = np.sqrt(err[0][0])

print(f"Curve_fit mass: {m_est} ± {m_unc} kg")

F_fit = np.linspace(min(F) * 0.75, max(F) * 1.25, 1000)
a_fit = pdf(F_fit, m_est)

plt.figure(figsize = (10, 6))
plt.plot(F_fit, a_fit, color = "firebrick", label = rf"Fit: $m = {m_est:.4f} \pm {m_unc:.4f}$ kg")
plt.errorbar(F, a, yerr = a_unc, fmt = "o", color = "steelblue", label = "Data")
plt.xlabel("F [N]")
plt.ylabel(r"a [m/s$^2$]")
plt.xlim(min(F) * 0.75, max(F) * 1.25)
plt.legend()
plt.savefig("plot1.png", dpi = 450)
plt.show()

# PROBLEM 2
def chi2(theta, a, F, sigma_a):
    a, F, sigma_a = np.array(a), np.array(F), np.array(sigma_a)
    return np.sum(a**2 / sigma_a**2) - 2. * theta * np.sum((a * F) / sigma_a**2) + theta**2 * np.sum(F**2 / sigma_a**2)

x = np.linspace(7.5, 12.5, 100000)
chi2_vals = chi2(x, a, F, a_unc)

idx = np.argmin(chi2_vals)
theta_hat = x[idx]
chi2_min = chi2_vals[idx]

def chi2_off(theta, a, F, sigma_a):
    return chi2(theta, a, F, sigma_a) - (chi2_min + 1.0)

lower = brentq(chi2_off, 7.5, theta_hat, args = (a, F, a_unc))
upper = brentq(chi2_off, theta_hat, 12.5, args = (a, F, a_unc))

sigma_down = theta_hat - lower
sigma_up = upper - theta_hat
sigma_theta = (upper - lower) / 2.0

m_chi2 = 1.0 / theta_hat
m_chi2_unc = (1.0 / theta_hat**2) * sigma_theta

print(f"\nChi2 estimator for theta: {theta_hat} kg^-1")
print(f"Chi2 sigma_up for theta:   {sigma_up} kg^-1")
print(f"Chi2 sigma_down for theta: {sigma_down} kg^-1")
print(f"Chi2 estimator for mass:   {m_chi2} ± {m_chi2_unc} kg")

# PROBLEM 3
plt.figure(figsize = (10, 6))
plt.plot(x, chi2_vals, color = "steelblue", label = r"$\chi^2(\theta)$", lw = 0.9)

plt.axhline(y = chi2_min, color = "firebrick", linestyle = "--", lw = 0.75)
plt.axhline(y = chi2_min + 1.0, color = "firebrick", linestyle = "--", lw = 0.75)

plt.vlines(x = theta_hat, ymin = 0, ymax = chi2_min, color = "firebrick", linestyle = "--", lw = 0.75)
plt.vlines(x = lower, ymin = 0, ymax = chi2_min + 1.0, color = "firebrick", linestyle = "--", lw = 0.75)
plt.vlines(x = upper, ymin = 0, ymax = chi2_min + 1.0, color = "firebrick", linestyle = "--", lw = 0.75)

plt.xlabel(r"$\theta$ [kg$^{-1}$]")
plt.ylabel(r"$\chi^2(\theta)$")
plt.xlim(9, 11)
plt.ylim(0, 11)
plt.legend()
plt.savefig("plot2.png", dpi = 450)
plt.show()