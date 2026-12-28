Core concepts
=============

For more information about DEME's design concepts, see the
`DEM-Engine paper in Computer Physics Communications (2024)
<https://doi.org/10.1016/j.cpc.2024.109196>`_. This page summarizes the concepts
used by the current API; the paper provides the background on the solver's
design and computational approach.

Setup and runtime
-----------------

DEME caches materials, templates, geometry, family prescriptions, output
choices, and force-model inputs before ``DEMSolver::Initialize``. Initialization
allocates device state and prepares runtime-compiled kernels. Avoid rebuilding
setup data in high-frequency dynamics calls.

Dynamic and kinematic workers
-----------------------------

DEME uses two cooperating workers:

``dT``
   Integrates body state and evaluates contact forces.

``kT``
   Performs collision detection and supplies potential contact pairs.

Their asynchronous handoff is part of the solver's performance model. User code
should use the public solver API rather than directly synchronizing worker data.

Synchronized mode
~~~~~~~~~~~~~~~~~

Use ``DEMSolver::SetSynchronizedMode()`` before ``Initialize()`` to configure
zero future drift and disable adaptive contact-detection update frequency:

.. code-block:: cpp

   DEMSim.SetSynchronizedMode();
   DEMSim.Initialize();

This is equivalent to ``SetCDUpdateFreq(0)`` followed by
``DisableAdaptiveUpdateFreq()``. Both workers remain active, but dynamics cannot
drift ahead of the contact-detection update budget. Before each force evaluation,
dT waits for and installs the kT contact result
computed from that same dynamics state. No next-step work order is sent until
the preceding integration completes. This trades asynchronous overlap for
synchronized stepping, including across consecutive ``DoDynamics()`` calls.

The collaboration statistic "Average steps contact detection lags behind"
measures the age of an incoming result when dT consumes it, averaged over valid
consumptions. It is zero in synchronized mode. "Average steps per dynamic update"
is an update interval, so it approaches one rather than zero. Startup and
explicit synchronization can add extra contact-detection work orders.

For an initialized solver, first synchronize with ``DoDynamicsThenSync(0.0)``,
then call ``SetSynchronizedMode()`` and ``UpdateSimParams()``. The mode setter
does not itself wait for outstanding work; continue to use
``DoDynamicsThenSync()`` where host-side synchronization is required.

Owners and members
------------------

An owner represents a simulated body. Members are the collision geometries
belonging to that owner. Clumps, analytical objects, meshes, and combined owners
have different setup and tracking behavior. A combined owner preserves rigid
relative motion among its members.

Families and prescriptions
--------------------------

Families group owners for contact rules and prescribed motion. Prescriptions
can constrain position, velocity, orientation, or acceleration. Their order
relative to integration and user-added acceleration matters.

Frames and quaternions
----------------------

User-facing positions and linear velocities are generally in the global frame.
Some angular quantities are stored in the owner's local principal frame.
Quaternion values use ``(x, y, z, w)`` ordering. Check each API description
before combining local and global quantities.

Gyroscopic motion
~~~~~~~~~~~~~~~~~~

DEME includes gyroscopic coupling by default. In the local principal frame,
the angular velocity :math:`\boldsymbol{\omega}` satisfies Euler's equation

.. math::

   I \dot{\boldsymbol{\omega}} =
   \boldsymbol{\tau} - \boldsymbol{\omega} \times (I\boldsymbol{\omega}).

For a freely tumbling body, angular velocity can change even as global
angular momentum and rotational energy remain constant. The coupling
vanishes for equal principal moments or spin about a single principal
axis. Use positive principal moments and orient the local axes accordingly.
Combined bodies use the equivalent diagonal inertia in the master's frame.

The solver evaluates the gyroscopic term at the implicit midpoint of
the step, holding applied accelerations fixed over that step. Prescribed
spin components drive the other axes while retaining their prescribed
values. The gyroscopic term never enters ``ContactAngAccLocal()`` or
``ContactAngAccGlobal()``. All three integrators include the coupling.
For free rotation, the default ``extended_taylor`` scheme also uses the
midpoint spin for the quaternion update, which helps conserve global
angular momentum. Choose a step that resolves the rotation. If the
midpoint solve fails, check the inertia and reduce the step size.

To reproduce the previous angular velocity update, call
``solver.SetUseGyroscopicTerm(false)`` in C++ or
``solver.SetUseGyroscopicTerm(False)`` in Python before ``Initialize()``.
This setting applies to the entire solver and is compiled into the
integration kernel.

Runtime CUDA compilation
------------------------

DEME uses NVRTC and Jitify to compile kernels and user force models at runtime.
An installed package therefore needs compatible CUDA headers, NVRTC, packaged
kernel sources, and a supported NVIDIA driver—not merely a loadable Python
extension.
