Installation
============

This page covers the Python package and its extras.

Requirements
------------

- Python 3.11 or newer
- ``numpy``, ``pandas``, ``scipy``, ``tfs-pandas``, ``omc3``, ``pymadng-utils``

Base install
------------

Use this when you only need the library and its default runtime dependencies.

.. code-block:: bash

   uv sync

Test dependencies
-----------------

This installs pytest and coverage-related tooling used by the local test suite.

.. code-block:: bash

   uv sync --extra test

Development dependencies
------------------------

This is the usual working environment for editing code in the repository.
It installs the development and test extras, but not the docs toolchain.

.. code-block:: bash

   uv sync --extra dev --extra test

Documentation dependencies
--------------------------

Install this extra when building the Sphinx site locally.

.. code-block:: bash

   uv sync --extra docs

MAD-NG and tracking tools
-------------------------

Model generation and AC-dipole state transport run through ``pymadng-utils``
(MAD-NG), a base dependency. The ``test`` extra adds ``cpymad`` and
``xtrack-tools`` for the tracking-based integration tests.

Documentation builds mock ``omc3`` and ``pymadng_utils`` imports.

Local docs build
----------------

Once the docs extra is installed, build the HTML site with:

.. code-block:: bash

   uv sync --extra docs
   uv run sphinx-build -b html docs docs/_build/html

The generated site is written to ``docs/_build/html``.
