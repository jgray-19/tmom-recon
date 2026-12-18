Measurement pipeline
====================

The ``tmom_recon.measurements`` modules prepare measured turn-by-turn BPM data
for reconstruction. :func:`~tmom_recon.measurements.reconstruction.process_single_dataframe`
chains them for one bunch.

Steps of ``process_single_dataframe``
-------------------------------------

1. Optional trim to the kick with
   :func:`~tmom_recon.measurements.preprocessing.trim_measurement_to_kick`.
2. Keep the BPMs present in the model twiss.
3. Assign ``var_x``/``var_y`` from the packaged noise table, or one uniform
   value when ``use_uniform_vars`` is set.
4. Clean with :func:`~tmom_recon.svd.weighted_svd_clean_measurements`.
5. Scale ``var_x``/``var_y`` by ``svd_rank / (2 * n_bpms)``.
6. Take ``pt`` from ``machine_deltap`` when given, else from
   :func:`~tmom_recon.physics.pt_calculation.estimate_closed_orbit_pt`.
7. Run :func:`~tmom_recon.reconstruction.calculate_pz` with phase, beta and
   alpha from the omc3 measurement directory (dispersion from the model).
8. Drop rows with NaN ``px``/``py`` and store ``PT_EST`` and ``DPP_EST`` in
   ``attrs``.

Raw BPM positions go to ``calculate_pz``; the orbit is not subtracted by the
wrapper. For AC-dipole data,
:func:`~tmom_recon.measurements.reconstruction.append_acd_marker_rows` appends
the ``<acd>_before`` / ``<acd>_after`` marker rows of an ACD result to a frame.

Orbit frame
-----------

:func:`~tmom_recon.measurements.reference.reconstruction_frame` returns a
:class:`~tmom_recon.measurements.reference.ReconstructionFrame` holding
``closed_orbit_at_zero`` and ``orbit_mode`` (see :doc:`closed_orbit_handling`).

.. list-table::
   :header-rows: 1

   * - ``dynamic_planes``
     - ``orbit_mode``
   * - ``("x", "y")``
     - ``"dynamic"``
   * - empty
     - ``"absolute"``
   * - one plane only
     - ``ValueError``

BPM noise tables
----------------

Two tables ship with the package in ``tmom_recon/measurements/noise_files``:
``lhc_bpm_noise.txt`` and ``psb_bpm_noise.txt``. Standard deviations are read
in mm and converted to m; variance is the square, and a zero standard
deviation gives an infinite variance. ``noise_file`` overrides the table in
every function that takes it.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Result
   * - :func:`~tmom_recon.measurements.noise.assign_bpm_variances`
     - ``var_x``/``var_y`` from the table; ``bad_bpms`` get ``inf``; LHC
       ``BPMCS.`` rows are dropped
   * - :func:`~tmom_recon.measurements.variances.assign_known_noise_variances`
     - As above, plus ``NaN`` variance for names matching
       ``nan_variance_patterns``
   * - :func:`~tmom_recon.measurements.variances.assign_uniform_variances`
     - One value (default ``1e-8`` m²) for all coordinates; ``bad_bpms`` get ``inf``
   * - :func:`~tmom_recon.measurements.noise.apply_bpm_noise`
     - Gaussian noise on ``x``/``y`` with the table variances (simulated data)

AC-dipole data
--------------

``process_single_dataframe`` takes ``ac_dipole_inputs_factory``: a callable that
receives the dataframe index and returns ``(ModelDetails, ACDipoleConfig, barrier_s)``
for that bunch, or ``None`` for a free-kick bunch.
:func:`~tmom_recon.measurements.reconstruction.append_acd_marker_rows` then adds the
``<acd>_before`` / ``<acd>_after`` rows, which ``sgd-magnet-tuner``'s
``ACDTrackingPlan`` uses as initial conditions.

The driven and compensated optics come from omc3, run on the same turn-by-turn data.
omc3 derives its phase errors from the spread across acquisitions: a single
acquisition gives ``ERRPHASEX``/``ERRPHASEY`` of exactly 0. Pass at least two
acquisitions whenever the phase errors are used.
