#
# OPTCON-RL 2026/2027
# Parameters File
#
# All the choices of the project are collected here.
# The model (dimensions, sampling time, physical parameters) is in dynamics.py.
#

import numpy as np

#######################################
# Reference curve
#######################################

tf = 10.0                           # final time in seconds

# Positions (y, z) of the two hovering equilibria of Task 1 (Parameter Set #3). The other
# components of the state and the inputs are given by dynamics.hovering_equilibrium
position_initial = np.array([0.0, 1.0])
position_final = np.array([1.5, 0.0])

transition_fraction = 0.2           # fraction of the horizon used by the smooth transition

#######################################
# Optimal trajectory generation
#######################################

# Quadratic cost, x = [y, z, phi, y_dot, z_dot, phi_dot], u = [F1, F2]
QQt = np.diag([10.0, 10.0, 1.0, 1.0, 1.0, 0.1])
RRt = 0.1 * np.eye(2)

# Method for the trajectory generation: 'newton' or 'sqp'
solver = 'newton'

# Newton's method / SQP
max_iters = 100
term_cond = 1e-5                    # below this the decrease of the cost (about the square of the norm)
                                    # is at the level of roundoff, and the Armijo test is meaningless

# Armijo parameters
armijo_stepsize0 = 1.0
armijo_c = 0.1                      # below 1/2: the full Newton step on a quadratic cost decreases it
                                    # by exactly 1/2 |slope|, so with 1/2 it is accepted or not by roundoff
armijo_beta = 0.7
armijo_max_iters = 30

#######################################
# Trajectory tracking
#######################################

QQt_reg = np.diag([1e2, 1e2, 1e1, 1e1, 1e1, 1.0])
RRt_reg = np.eye(2)
QQT_reg = np.diag([1e2, 1e2, 1e1, 1e1, 1e1, 1.0])

# added to the initial state of the trajectory
tracking_x0_perturbation = np.array([0.2, -0.2, 0.1, 0.0, 0.0, 0.0])

# MPC
mpc_T_pred = 50               # prediction horizon (samples)
mpc_solver = 'newton'         # method used to solve the problem at each time: 'newton' or 'sqp'
mpc_max_iters = 3             # maximum number of iterations of the method at each time

# Box constraint on the input of the MPC, through a relaxed log barrier (cost.input_barrier)
# None: no constraint. The input of the reference curve must be strictly inside the box.
# The propellers only push (F >= 0). With the upper bound m*g the box is centered at the hovering
# thrust m*g/2 = 7.3575 N, where the gradient of the barrier is then zero: no bias at hovering.
mpc_u_min = np.array([0.0, 0.0])        # None: no constraint; one entry per input
mpc_u_max = np.array([14.715, 14.715])
mpc_barrier_eps = 0.1         # weight of the barrier
mpc_barrier_delta = 1.5e-2    # below this distance from a bound the log is continued by a quadratic of
                              # curvature eps/delta^2: keep it small (about 1e-3 of the width of the box)
                              # so that the continuation is stiff with respect to the tracking weights

#######################################
# Visualization
#######################################

show_plots = True
show_descent_plot = False           # True: Armijo plot at every iteration
save_dir = 'results'                # folder for the generated trajectory and the figures
