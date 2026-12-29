OPTCON-RL 2026/2027 - Course Project #2
Optimal Control of a Planar Quadrotor (Parameter Set #3)
========================================================

Group XX: Name Surname, Name Surname, Name Surname

The project generates optimal trajectories for a planar quadrotor with Newton's
method, and tracks them with LQR and with nonlinear MPC with bounds on the thrusts.


Requirements
------------
Python 3 with numpy, scipy, matplotlib, sympy and control:

    pip install numpy scipy matplotlib sympy control

Tested with Python 3.14, numpy 2.5, scipy 1.18, matplotlib 3.11, sympy 1.14,
control 0.10.


How to run
----------
From this folder, in this order:

    python main_task1.py
    python main_task2.py
    python main_task3.py
    python main_task4.py
    python main_task5.py

- Task 1 is independent of the others. Tasks 3 and 4 need the trajectory saved by
  Task 2, and Task 5 needs the closed loop saved by Task 4.
- The figures (.pdf), the trajectories (.npy) and the animation (.gif) are saved in
  the folder results/, created automatically.
- The figures are also shown on the screen: close the windows to end the script.
  Set show_plots = False in parameters.py to only save them.
- Task 4 and Task 5 take about one minute each, the others about ten seconds.


System
------
State  x = [y, z, phi, y_dot, z_dot, phi_dot]   position, roll angle, velocities
Input  u = [F1, F2]                             thrusts of the two propellers

    m  y_ddot   = - (F1 + F2) sin(phi) - f y_dot
    m  z_ddot   =   (F1 + F2) cos(phi) - m g - f z_dot
    J  phi_ddot =   d (F1 - F2) - f phi_dot

    m = 1.5 kg,  J = 0.04 kg m^2,  d = 0.25 m,  f = 0.1,  g = 9.81 m/s^2

Discretization: Runge-Kutta of order 4, dt = 0.01 s. The horizon is 10 s.
Hovering: phi = 0, zero velocities, F1 = F2 = m g / 2 = 7.3575 N.


Tasks
-----
Task 1  Optimal transition between the hovering equilibria (y, z) = (0, 1) and
        (1.5, 0), with a step as reference curve. Newton's method in closed-loop
        form, Gauss-Newton approximation of the Hessian, Armijo stepsize selection.
Task 2  The same method on a smooth reference curve: an infinity sign, 2 m wide and
        0.8 m high, that starts and ends hovering at (0, 1).
Task 3  Tracking of the trajectory of Task 2 with LQR on the linearization along the
        trajectory, from three perturbed initial conditions.
Task 4  Tracking of the reference curve of Task 2 with nonlinear MPC, from three
        perturbed initial conditions, compared with the LQR. Prediction horizon of
        50 samples (0.5 s). The bounds 0 <= F1, F2 <= 14.715 N are imposed through a
        relaxed logarithmic barrier in the cost.
Task 5  Animation of the MPC of Task 4 from the largest perturbation.


Files
-----
parameters.py          all the choices: references, weights, Newton, Armijo, MPC, plots
dynamics.py            model of the quadrotor: discrete-time dynamics and gradients
reference_curve.py     step reference (Task 1) and smooth reference (Task 2)

main_task1.py ... main_task5.py    one script for each task

algo_newton_optcon.py  Newton's method for optimal control (closed-loop version)
armijo.py              Armijo stepsize selection and its plot
solver_LQR.py          affine LQR solver (Riccati equation)
cost.py                stage and terminal cost, terminal weight, barrier on the inputs
tracking_LQR.py        trajectory tracking with LQR
tracking_MPC.py        tracking with nonlinear MPC
plots.py               figures
common.py              saving, loading and showing the results


Conventions
-----------
- Trajectories are stored by columns: xx (6, TT), uu (2, TT). The last column of uu
  is not used.
- dynamics(xx, uu) returns the next state and the gradients dfx, dfu. The matrices of
  the linearization are A = dfx.T and B = dfu.T.
