import uproot
import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('bmh')
              
file = uproot.open("Problem_Set_02/ggH125_ZZ4lAnalysis.root")
tree = file["ZZTree/candTree"]
branches = tree.arrays(["LepPt", "LepEta", "LepPhi"])

Px = branches["LepPt"] * np.cos(branches["LepPhi"])
Py = branches["LepPt"] * np.sin(branches["LepPhi"])
Pz = branches["LepPt"] * np.sinh(branches["LepEta"])
E  = np.sqrt(Px**2 + Py**2 + Pz**2)

P4 = ak.zip({"Px": Px, "Py": Py, "Pz": Pz, "E": E})

Z = ak.zip({field: ak.sum(P4[field][:, : 2], axis = 1) for field in P4.fields})
H = ak.zip({field: ak.sum(P4[field][:, : 4], axis = 1) for field in P4.fields})

M_Z = np.sqrt(Z.E**2 - Z.Px**2 - Z.Py**2 - Z.Pz**2)
M_H = np.sqrt(H.E**2 - H.Px**2 - H.Py**2 - H.Pz**2)

plt.figure(figsize = (10, 6))

plt.hist(ak.to_numpy(M_Z), bins = 100, range = (50, 150), color = "steelblue", alpha = 0.5, label = "Z1")
plt.hist(ak.to_numpy(M_H), bins = 100, range = (50, 150), color = "firebrick",  alpha = 0.5, label = "H")

plt.xlabel(r"Mass [GeV]")
plt.ylabel(r"No. ofEvents")
plt.title(r"Invariant Mass of Z1 and H Bosons")
plt.savefig("Problem_Set_02/histogram.png", dpi = 500)
plt.show()