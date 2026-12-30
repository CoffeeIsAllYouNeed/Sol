==================
Sol Python Package
==================

|PyPI version|

Installation
============

From `PyPI <https://pypi.org/project/geomagcast>`_
--------------------------------------------------

For a stable version, install using ``pip``::

    pip install geomagcast[tuning]

From `GitHub <https://github.com/CoffeeIsAllYouNeed/Sol>`_
----------------------------------------------------------

For the latest version, install using ``pip``::

    pip install "geomagcast[tuning] @ git+https://github.com/CoffeeIsAllYouNeed/Sol#subdirectory=python-package"

For the hourly re-tuning, the plots and the scikit-learn interface, add the ``retuning``, ``plotting`` and ``scikit-learn`` extras.

Usage
=====

.. code-block:: python

    from geomagcast import Sol

    model = Sol(horizon=24).fit(X, y)
    storms = model.predict(X_new)

``X`` holds the hourly solar wind ``speed``, ``bz_gsm``, ``bt`` and ``theta_gsm`` (or ``bx_gsm`` and ``by_gsm`` instead of ``theta_gsm``), and ``y`` the hourly Dst.

For the method, see the `repository <https://github.com/CoffeeIsAllYouNeed/Sol>`_.

.. |PyPI version| image:: https://img.shields.io/pypi/v/geomagcast
   :target: https://pypi.org/project/geomagcast/
