"""
Using MAD-CORE
==============

:Authors: Sofiia Chorna `@sofiia-chorna <https://github.com/sofiia-chorna>`_

There are many public atomistic datasets, but it is not easy to use them together. They
are computed with different DFT settings, so their energies and forces are not
consistent, and many of their structures are nearly identical. Recomputing all of them
with the same settings is too expensive, so we have to choose which structures to
compute.

To help with this choice, `MAD-CORE <https://doi.org/10.24435/materialscloud:bz-bb>`_
collects the :math:`2^{24}` most diverse structures selected from almost 1.7 billion
public ones. They are ordered in nested levels, where level :math:`k` is the first
:math:`2^k` structures. Every level covers the data in a learned metric, and the
coverage becomes finer with :math:`k`. If we have a budget of 1024 DFT calculations, we
can take the first 1024 structures, and they will uniformly cover all the others. If
later we can afford more, we continue with the next level and keep the calculations that
we already have. And if we have new structures, we can check whether they are already
covered before we compute them.

In this recipe, we take 19 crystals of copper, from strongly compressed to slightly
stretched, and find the ones that are not covered by MAD-CORE. Then we add them to
MAD-CORE with the *accretion* algorithm. At the end we show how to cite the source
datasets. The details of the method are in the `paper
<https://arxiv.org/abs/2610.21771>`_.
"""

# %%

import warnings


# hide deprecation messages of the libraries
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="metatomic")

# %%

import ase.io
import chemiscope
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from ase.build import bulk
from atomistic_cookbook_utils import download_with_retry
from coresets import accrete
from metatomic.torch import ModelOutput
from metatomic_ase import MetatomicCalculator
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA


plt.rcParams["font.size"] = 13

# %%
# Loading a level
# ---------------
#
# We download two files from the Materials Cloud record and save them in the ``tmp``
# folder. The first one has the first :math:`2^{18}` structures and is about 100 MB. The
# second one describes the source datasets, and we use it at the end.

RECORD = "https://archive.materialscloud.org/api/records/cpzn9-s0q20/files/"

for filename in ["madcore_0-2pow18.extxyz.gz", "dataset_metadata.csv"]:
    download_with_retry(RECORD + filename + "/content", "tmp/" + filename)

# %%
# The structures are stored in the MAD-CORE order, so to get a level we only need to read
# the beginning of the file. We take only level 10, which has 1024 structures, to keep
# the recipe fast, because later we compute the descriptors of all these structures on a
# CPU. For a real application you can use a deeper level in the same way.

LEVEL = 10

level = ase.io.read(
    "tmp/madcore_0-2pow18.extxyz.gz", index=f":{2**LEVEL}", format="extxyz"
)

# %%
# Every structure carries its metadata. We can see its identifier in MAD-CORE, the
# dataset it comes from and the reference to the original entry in this dataset. The
# last field, ``epsilon_sq``, is the squared distance to the closest structure among the
# ones selected before. We will need it later.

for key in [
    "configuration_id",
    "dataset_id",
    "dataset_group",
    "source_reference",
    "epsilon_sq",
]:
    print(f"{key:17s}", level[7].info[key])

# %%
# The file also has energies and forces, which are predicted by the ecumetric model that
# we introduce below. If you need DFT values, the `MAD-2.0 record
# <https://doi.org/10.24435/materialscloud:74-84>`_ has r²SCAN calculations for about
# 200 000 of the first :math:`2^{18}` structures. There, ``madcore_id`` is the same as
# ``configuration_id`` here.

# %%
# Ecumetric descriptors
# ---------------------
#
# To say if two structures are similar we need a distance between them. We could use the
# internal features of a machine-learning potential, but every potential has its own, and
# choosing one of them would bias the distance. The `ecumetric model
# <https://huggingface.co/lab-cosmo/ecumetric>`_ was built to reduce this bias. It is
# trained on r²SCAN energies and forces and, at the same time, to reproduce the features
# of five universal potentials (MACE, UMA, PET-MAD and two DPA models).
#
# The model gives 256 features for every atom. We take their mean and standard deviation
# over the atoms and divide by a global scale released with the model. This gives one
# descriptor of 512 numbers per structure, and the distance between two structures is
# the Euclidean distance between their descriptors.

MODEL = "https://huggingface.co/lab-cosmo/ecumetric/resolve/main/"

download_with_retry(MODEL + "ecumetric_model.pt", "tmp/ecumetric_model.pt")
download_with_retry(
    MODEL + "reproduce/ecumetric_scaler.npz", "tmp/ecumetric_scaler.npz"
)

calculator = MetatomicCalculator("tmp/ecumetric_model.pt", device="cpu")
scale = np.load("tmp/ecumetric_scaler.npz")["scale"].item()


def compute_descriptor(structure):
    outputs = calculator.run_model(
        structure, {"feature": ModelOutput(sample_kind="atom")}
    )
    atoms = outputs["feature"].block().values.detach().numpy().astype(np.float64)

    return np.concatenate([atoms.mean(axis=0), atoms.std(axis=0)]) / scale


level_descriptors = np.array([compute_descriptor(structure) for structure in level])

# %%
# Now we can look at what we gain with a larger level. We project the descriptors on two
# principal components. All the 1024 structures are in gray, and the first 16, 128 and
# 1024 of them are in blue.

pca = PCA(n_components=2).fit(level_descriptors)
level_map = pca.transform(level_descriptors)

fig, axes = plt.subplots(
    1, 3, figsize=(11, 4), sharex=True, sharey=True, constrained_layout=True
)

for ax, n in zip(axes, [16, 128, 1024], strict=True):
    ax.plot(level_map[:, 0], level_map[:, 1], ".", color="lightgray")
    ax.plot(level_map[:n, 0], level_map[:n, 1], ".", color="tab:blue")
    ax.text(0.95, 0.05, f"first {n}", transform=ax.transAxes, ha="right")
    ax.set_xlabel("PCA 1")

axes[0].set_ylabel("PCA 2")
plt.show()

# %%
# The first structures are the most different from each other, and we find them mostly at
# the borders of the map. The following ones gradually fill the space in between.

# %%
# Checking new structures
# -----------------------
#
# Now we take our own structures. We create the 19 copper crystals by changing the
# lattice parameter, which is 3.61 Å at equilibrium.

lattice_parameters = 3.61 * np.linspace(0.65, 1.1, 19)
copper = [bulk("Cu", "fcc", a=a, cubic=True) for a in lattice_parameters]

copper_descriptors = np.array([compute_descriptor(structure) for structure in copper])

# %%
# For every crystal we compute the distance to the closest structure of the level. To
# decide if a crystal is covered, we need the *coverage radius* of the level, which is the
# largest distance from the level to any of the structures that MAD-CORE was selected
# from. We cannot compute it here, because we only have the selected structures. But at
# each level, the *separation*, which is the smallest distance between two selected
# structures, gives an upper bound on the coverage radius. We use this bound to identify
# the copper crystals that fall outside the region covered by the level.
#
# The separation is the smallest of the distances stored in ``epsilon_sq``. We skip the
# first structure, because there is nothing before it.

distance = cdist(copper_descriptors, level_descriptors).min(axis=1)

separation = np.sqrt(min(structure.info["epsilon_sq"] for structure in level[1:]))
is_new = distance > separation

fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)

ax.plot(lattice_parameters, distance, color="lightgray", zorder=0)
ax.plot(lattice_parameters[~is_new], distance[~is_new], "o", label="covered")
ax.plot(lattice_parameters[is_new], distance[is_new], "o", label="new")
ax.axhline(separation, color="black", linestyle="--", label="separation")

ax.set_xlabel("lattice parameter of copper (Å)")
ax.set_ylabel("distance to MAD-CORE level 10")
ax.legend()
plt.show()

# %%
# Only the three most compressed crystals are new, and the other ones are covered. Note
# that this depends on the level. Level 10 has only 1024 structures, so it is coarse, and
# a covered crystal can still be quite different from its closest structure. For a real
# study we should use a deeper level. The separation is 2.73 for level 10, and it goes
# down to 0.22 for level 24.


# %%
# Accretion
# ---------
#
# We could simply add the three new crystals to the level, but they may be similar to each
# other. We could also repeat the whole selection with the new structures included, but
# this can change all the levels, and we may already have DFT calculations for them.
# Accretion merges new structures into an existing order and keeps as many initial
# structures as it can at every level.
#
# .. figure:: accrete.png
#    :width: 600px
#    :align: center
#
#    Accretion of new structures :math:`C` into an initial order :math:`A`. Figure from
#    the `MAD-CORE paper <https://arxiv.org/abs/2610.21771>`_.
#
# The new order is built level by level. We first fill a level with the structures from
# the same level of the initial order (case 1), and then with the structures from its
# deeper levels (case 2). The slots that remain are filled with farthest point sampling
# (FPS), which always picks the structure that is the farthest from the ones already
# selected, among both the initial and the new structures (case 3). The number of initial structures that we
# keep is limited by the condition that the level still covers all the structures evenly.
#
# We use the implementation from `coresets <https://github.com/sofiia-chorna/coresets>`_.
# The initial structures are called the anchor and the new ones the candidates.

new_order = accrete(
    X_anchor=torch.from_numpy(level_descriptors),
    X_candidates=torch.from_numpy(copper_descriptors),
    anchor_order=torch.arange(len(level)),
    max_level=LEVEL,
    verbose=False,
).numpy()

# %%
# The result is a list of 1024 indices, which is the updated level. The indices from 0 to
# 1023 are the structures of the initial level, and the indices from 1024 are the copper
# crystals. So we can find which crystals were added.

for i in np.sort(new_order[new_order >= len(level)]):
    print(f"added copper with a = {lattice_parameters[i - len(level)]:.2f} Å")

# %%
# Only two of the three new crystals are added, and they replace two structures of the
# initial level. The third one has a lattice parameter between them, and it is already
# covered once they are selected. So at this resolution, instead of 19 calculations we
# would run two.
#
# We can look at the updated level with `chemiscope <https://chemiscope.org>`_. Every
# point on the left is a structure, and a click on the point shows the structure on the
# right. At the beginning it shows one of the two copper crystals that we added.

structures = level + copper
descriptors = np.concatenate([level_descriptors, copper_descriptors])

new_map = pca.transform(descriptors[new_order])
origin = ["MAD-CORE" if i < len(level) else "copper" for i in new_order]

settings = chemiscope.quick_settings(
    x="PCA 1",
    y="PCA 2",
    map_color="order",
    symbol="origin",
    structure_settings={"unitCell": True},
)

if "copper" in origin:
    settings["pinned"] = [origin.index("copper")]

chemiscope.show(
    [structures[i] for i in new_order],
    properties={
        "PCA 1": new_map[:, 0],
        "PCA 2": new_map[:, 1],
        "order": np.arange(len(new_order)),
        "origin": origin,
    },
    settings=settings,
)

# %%
# Citing the sources
# ------------------
#
# If you use structures from MAD-CORE, please cite the datasets they come from. The file
# ``dataset_metadata.csv``, which we downloaded from the MAD-CORE record, maps the
# ``dataset_id`` of a structure to the data record and to the paper of its source dataset.
# Here we print them for the first five datasets of our level.

metadata = pd.read_csv("tmp/dataset_metadata.csv", index_col="dataset_id")

dataset_ids = pd.unique(
    pd.Series([structure.info["dataset_id"] for structure in level])
)
sources = metadata.loc[dataset_ids[dataset_ids != "nomad"]]

for dataset_id, source in sources.head(5).iterrows():
    print(dataset_id)
    print(f"    data   {source['upstream_url']}")
    print(f"    paper  {source['source_publication']}")

# %%
# The structures from `NOMAD <https://nomad-lab.eu>`_ are different. They come from many
# separate uploads, and not all of them have a DOI or a paper. The last part of
# ``source_reference`` is the ID of the NOMAD entry, and we use it to ask NOMAD for the
# references. If there are none, or if NOMAD does not answer, we give the link to the page
# of the entry.

NOMAD = "https://nomad-lab.eu/prod/v1/"

nomad_ids = [
    structure.info["source_reference"].split("|")[-1]
    for structure in level
    if structure.info["dataset_id"] == "nomad"
]
query = {
    "query": {"entry_id:any": nomad_ids},
    "pagination": {"page_size": len(nomad_ids)},
    "required": {"include": ["entry_id", "references", "datasets.doi"]},
}

try:
    reply = requests.post(NOMAD + "api/v1/entries/query", json=query, timeout=60)
    reply.raise_for_status()
    entries = {entry["entry_id"]: entry for entry in reply.json()["data"]}
except requests.RequestException as error:
    print(f"NOMAD is not available: {error}")
    entries = {}

nomad_links = []

for entry_id in nomad_ids:
    entry = entries.get(entry_id, {})
    dois = [dataset.get("doi") for dataset in entry.get("datasets", [])]
    links = [f"https://doi.org/{doi}" for doi in dois if doi]
    links += entry.get("references") or []
    links = links or [f"{NOMAD}gui/search/entries/entry/id/{entry_id}"]

    print(f"NOMAD entry {entry_id}", *links, sep="\n    ")
    nomad_links += links

# %%
# Please also cite `NOMAD <https://doi.org/10.21105/joss.05388>`_ itself. A few datasets
# have additional conditions, which are listed in `LICENSES.md
# <https://archive.materialscloud.org/records/cpzn9-s0q20/preview/LICENSES.md>`_ of the
# MAD-CORE record.
#
# Most of the links are DOIs, and https://doi.org can return them in the BibTeX format.
# This is how to save the references with a DOI to ``sources.bib``, and the other links to
# ``sources.txt``:
#
# .. code-block:: python
#
#     links = {*sources["upstream_url"], *sources["source_publication"], *nomad_links}
#     dois = {link for link in links if link.startswith("https://doi.org/")}
#
#     with open("sources.bib", "w") as file:
#         for doi in sorted(dois):
#             reply = requests.get(doi, headers={"Accept": "application/x-bibtex"})
#             reply.raise_for_status()
#             file.write(reply.text.strip() + "\n\n")
#
#     with open("sources.txt", "w") as file:
#         file.write("\n".join(sorted(links - dois)) + "\n")
