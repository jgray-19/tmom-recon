API reference
=============

Generated from the docstrings with Sphinx autodoc. Everything exported from
``tmom_recon`` is listed first; the module pages follow.

Public entry points
-------------------

.. autosummary::

   tmom_recon.reconstruction.calculate_pz
   tmom_recon.reconstruction.calculate_acd_pz
   tmom_recon.kicker.core.calculate_kicker_pz
   tmom_recon.reconstruction.PzGenerator
   tmom_recon.reconstruction.ACDipolePzGenerator
   tmom_recon.kicker.core.KickerPzGenerator
   tmom_recon.model.ModelDetails
   tmom_recon.acd.integration.ACDipoleConfig
   tmom_recon.kicker.core.KickerConfig
   tmom_recon.kicker.core.Kick
   tmom_recon.optics.OpticsInput
   tmom_recon.optics.ModelOpticsErrors
   tmom_recon.optics.ResolvedOptics
   tmom_recon.optics.resolve_optics
   tmom_recon.physics.pt_calculation.estimate_closed_orbit_pt
   tmom_recon.physics.pt_calculation.estimate_pt_from_orbit
   tmom_recon.measurements.twiss_from_measurement.build_twiss_from_measurements
   tmom_recon.lattice.core.inject_noise_xy

.. toctree::
   :maxdepth: 1
   :caption: Modules

   reconstruction
   model_optics
   acd
   kicker
   physics
   measurements
   lattice
   data
