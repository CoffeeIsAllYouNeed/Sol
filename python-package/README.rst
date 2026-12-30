==================
Sol Python Package
==================

|PyPI version|

Installation
============

From `GitHub <https://github.com/CoffeeIsAllYouNeed/Sol>`_
----------------------------------------------------------

For the current version, install using ``pip``::

    pip install "sol-algorithm[tuning] @ git+https://github.com/CoffeeIsAllYouNeed/Sol#subdirectory=python-package"

For the hourly re-tuning, the plots and the scikit-learn interface, add the ``retuning``, ``plotting`` and ``scikit-learn`` extras.

Usage
=====

.. code-block:: python

    from sol import Sol

    model = Sol(horizon=24).fit(X, y)
    storms = model.predict(X_new)

``X`` holds the hourly solar wind ``speed``, ``bz_gsm``, ``bt`` and ``theta_gsm`` (or ``bx_gsm`` and ``by_gsm`` instead of ``theta_gsm``), and ``y`` the hourly Dst.

For the method, see the `repository <https://github.com/CoffeeIsAllYouNeed/Sol>`_.

.. |PyPI version| image:: https://img.shields.io/pypi/v/sol-algorithm
   :target: https://pypi.org/project/sol-algorithm/
