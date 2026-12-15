"""
Long-stride trajectories with a universal FlashMD model
=======================================================

:Authors: Michele Ceriotti `@ceriottm <https://github.com/ceriottm>`_

For a quickstart on how to use FlashMD with ASE,
you can go `here <https://github.com/lab-cosmo/flashmd>`_.

This example demonstrates how to run long-stride molecular dynamics using the
universal FlashMD model. FlashMD predicts directly positions and momenta of atoms
at a later time based on the current positions and momenta, and you can
read about the architecture in 
`this paper <https://papers.nips.cc/paper_files/paper/2025/file/7ffade093764c9a59a777c3cbe346b97-Paper-Conference.pdf>`

The model used in this example is trained to reproduce MD trajectories at the
r2SCAN level of theory, computed with the 
`PET-MAD-1.5-S universal model <https://arxiv.org/html/2603.02089v1>`.
You can read more about the model, its limitations and how to overcome them in
`this preprint <http://arxiv.org/abs/2612.20905>`_.
"""

# sphinx_gallery_thumbnail_path = '../../examples/flashmd/flashmd-scheme.png'

# %%
#
# Start by importing the required libraries. You will need
# `FlashMD <https://github.com/lab-cosmo/flashmd>`_
# and a recent version of `i-PI <http://ipi-code.org>`_.
#
# .. code-block:: bash
#
#     pip install flashmd ipi
#

import chemiscope
from flashmd import get_pretrained
from flashmd.ipi import get_npt_stepper, get_nvt_stepper
from ipi.scripting import InteractiveSimulation, read_output, read_trajectory


# %%
# A rough schematic of the architecture of FlashMD is shown below.
# Each model is trained for a specific stride length, aiming to
# reproduce the trajectories obtained with a traditional velocity
# Verlet integrator.
#
# .. image:: flashmd-scheme.png
#    :align: center


# %%
# We start by getting the FlashMD models from the ``flashmd`` package.
# We will also use a PET-MAD-S v1.5 model as the accompanying energy
# model

device = "cpu"  # change to "cuda" if you have a GPU; don't forget to change it in the
# i-PI xml input files as well!

mlip_model, flashmd_model_16 = get_pretrained("pet-mad-s-v1.5", 16)
mlip_model, flashmd_model_64 = get_pretrained("pet-mad-s-v1.5", 64)

# We save the MLIP model to disk, since i-PI needs to read it from a file
mlip_model.save("pet-mad-s-v1.5.pt")


# %%
# Al(110) surface dynamics
# ------------------------
#
# The (110) surface of aluminum exhibits `an interesting dynamical behavior
# <https://doi.org/10.1103/PhysRevLett.82.3296>`_ well below the bulk melting
# temperature. This manifests itself in the spontaneous formation of surface
# defects, with mobile adatoms emerging at the surface.
#
# We run a FlashMD simulation with 64 fs strides (as opposed to 1 or 2 fs) at
# 600 K, observing the motion of the adatom at the surface. We use the
# ``i-PI`` scripting API to set up the simulation and run it interactively.

# %%
# The starting point is a "base" XML file that contains the setup for a traditional
# MD simulation in i-PI. It contains the MLIP as the potential energy calculator
# (needed for the optional energy rescaling filter), and the only difference is
# the use of a much larger large time step than conventional MD.

with open("data/input-al110-base.xml", "r") as input_xml:
    sim = InteractiveSimulation(input_xml)

# %%
# To run FlashMD, we set up a custom step, using the ``get_nvt_stepper``
# utility function from the `flashmd.ipi` module. Note the filters
# ``rescale_energy=False`` and ``random_rotation=True``. You can turn the former on to
# ensure that the total energy of the system is conserved, at the cost of one extra
# energy evaluation per step, while the latter is inexpensive and allows for random
# rotations of the system, which is useful to correct for the fact that the model is not
# exactly equivariant with respect to rotations. Note that the ``xml`` input uses
# the option ``non-conservative:True``: only the energy is needed to monitor and
# correct for energy drift, and given that i-PI always evaluates also forces for good
# measure, using a non-conservative model reduces the overead associated with the
# potential energy evaluations that would occur when using ``rescale_energy=True``.

sim.set_motion_step(
    get_nvt_stepper(
        sim, flashmd_model_64, device, rescale_energy=False, random_rotation=True
    )
)

# We run for 16 steps -- this is a large box, and it's rather slow on CPU...
# ...but it's equivalent to more than 1 ps with FlashMD's 64 fs time steps!
sim.run(16)

# %%
# The trajectory is stable, and one can check that the mean fluctuations
# of the adatom are qualitatively correct, by comparing with a (much slower)
# MLIP simulation.

data, info = read_output("al110-nvt-flashmd.out")
trj = read_trajectory("al110-nvt-flashmd.pos_0.extxyz")

chemiscope.show(
    structures=trj,
    properties={
        "time": data["time"],
        "potential": data["potential"],
        "temperature": data["temperature"],
    },
    mode="default",
    settings=chemiscope.quick_settings(
        map_settings={
            "x": {"property": "time", "scale": "linear"},
            "y": {"property": "potential", "scale": "linear"},
        },
        structure_settings={
            "unitCell": True,
        },
        trajectory=True,
    ),
)

# %%
# Solvated alanine dipeptide
# --------------------------
#
# As a second example, we run a constant-pressure simulation of explicitly
# solvated alanine dipeptide, using the FlashMD universal model with 16 fs
# time steps (note that normal MD would require 0.5 fs steps). The setup
# is very similar to the previous example, but we use an input template
# that contains a NpT setup, and we use the ``get_npt_stepper`` utility
# function to set up a stepper that combines the FlashMD velocity-Verlet
# step with cell updates.
#
# Note that the MLIP is now also used to
# obtain stresses by backpropagation (and not only energies to enforce
# energy conservation). Therefore, compared to the NVT run, we disable
# non-conservative mode for the MLIP in the xml file. As long as the cell
# degrees of freedom are thermostatted, like in this case, disabling
# non-conservative mode wouldn't strictly be necessary to obtain a stable
# run.

with open("data/input-ala2-base.xml", "r") as input_xml:
    sim = InteractiveSimulation(input_xml)

sim.set_motion_step(
    get_npt_stepper(
        sim, flashmd_model_16, device, rescale_energy=True, random_rotation=True
    )
)

# only run 2 steps: as for all modern MLIPs, serious simulations require a GPU
sim.run(2)

# %%
# The cell fluctuates around the equilibrium volume, in a way that
# is consistent with the correct NpT ensemble. The trajectory is stable
# and the alanine molecule explores the different conformations
# (obviously when running for a reasonably long time).

data, info = read_output("ala2-npt-flashmd.out")
trj = read_trajectory("ala2-npt-flashmd.pos_0.extxyz")

chemiscope.show(
    structures=trj,
    properties={
        "time": data["time"],
        "volume": data["volume"],
        "potential": data["potential"],
        "pressure": data["pressure_md"],
        "temperature": data["temperature"],
    },
    mode="default",
    settings=chemiscope.quick_settings(
        map_settings={
            "x": {"property": "time", "scale": "linear"},
            "y": {"property": "volume", "scale": "linear"},
        },
        structure_settings={
            "unitCell": True,
        },
        trajectory=True,
    ),
)

# %%
# Liquid sulfur with a GLE thermostat
# -----------------------------------
#
# Since FlashMD is not exactly symplectic, energy can leak between vibrational
# modes. In long runs this leads to violations of equipartition and distorted
# structural and dynamical properties. A
# `generalized Langevin equation (GLE) thermostat <https://gle4md.org>`_ can
# keep all modes at the target temperature at the same time, while disturbing
# the dynamics much less than a strong white-noise Langevin thermostat. See
# `this preprint <https://arxiv.org/abs/2612.20905>`_ for a detailed discussion,
# including how to recover undisturbed vibrational spectra from GLE trajectories.
#
# Using a GLE with FlashMD only requires changing the thermostat section in the
# i-PI input. Here we use a GLE generated on
# `gle4md.org <https://gle4md.org/index.html?page=matrix&kind=smart&tslow=64&utslow=ps&smrange=6-3&outmode=ipi&aunits=ps>`_
# for a 200-atom liquid sulfur box at 430 K. It is optimized for frequencies
# up to about 521 cm\ :sup:`-1`, which covers the vibrations of sulfur. The
# ``A`` matrix is given in the ``<thermostat mode='gle'>`` block of
# ``data/input-sulfur-gle.xml``, and the ``get_nvt_stepper`` function applies
# it before and after each FlashMD step, just like the other thermostats.

with open("data/input-sulfur-gle.xml", "r") as input_xml:
    sim = InteractiveSimulation(input_xml)

sim.set_motion_step(
    get_nvt_stepper(
        sim, flashmd_model_16, device, rescale_energy=False, random_rotation=True
    )
)

# 64 steps of 16 fs, i.e. about 1 ps of liquid sulfur dynamics
sim.run(64)

# %%
# The temperature fluctuates around the target value. For a meaningful
# comparison of vibrational spectra you would need much longer runs;
# the `thermostats recipe <https://atomistic-cookbook.org/examples/thermostats/thermostats.html>`_
# shows how to compute and post-process (deconvolute) the
# vibrational density of states from GLE trajectories.

data, info = read_output("sulfur-gle-flashmd.out")
trj = read_trajectory("sulfur-gle-flashmd.pos_0.extxyz")

chemiscope.show(
    structures=trj,
    properties={
        "time": data["time"],
        "potential": data["potential"],
        "temperature": data["temperature"],
    },
    mode="default",
    settings=chemiscope.quick_settings(
        map_settings={
            "x": {"property": "time", "scale": "linear"},
            "y": {"property": "temperature", "scale": "linear"},
        },
        structure_settings={
            "unitCell": True,
        },
        trajectory=True,
    ),
)
# %%
