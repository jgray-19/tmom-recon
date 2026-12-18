tmom-recon
==========

Momentum reconstruction from turn-by-turn BPM data.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: All-BPM reconstruction
      :link: usage
      :link-type: doc

      ``calculate_pz`` and ``PzGenerator``: transverse and dispersive
      momenta from every BPM pair.

   .. grid-item-card:: AC-dipole reconstruction
      :link: api/acd
      :link-type: doc

      ``calculate_acd_pz`` and ``ACDipolePzGenerator``: driven kick and
      adjacent BPM states around an AC dipole.

   .. grid-item-card:: Kicker reconstruction
      :link: api/kicker
      :link-type: doc

      ``calculate_kicker_pz`` and ``KickerPzGenerator``: single-turn kick
      from the undisturbed pre-kick window.

   .. grid-item-card:: Closed-orbit handling
      :link: closed_orbit_handling
      :link-type: doc

      ``closed_orbit_at_zero`` and ``orbit_mode`` shared by every entry point.

.. toctree::
   :hidden:
   :caption: Getting started

   installation
   usage

.. toctree::
   :hidden:
   :caption: User guide

   closed_orbit_handling
   measurement_pipeline

.. toctree::
   :hidden:
   :caption: Reference

   api/index

.. toctree::
   :hidden:
   :caption: Development

   testing
   test_inventory
