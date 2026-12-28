#
# OPTCON-RL 2026/2027
# Dynamics of the system: planar quadrotor (Parameter Set #3)
# Discrete-time nonlinear dynamics (Runge-Kutta 4) and its gradients
#
#

import numpy as np
import sympy as sp

ns = 6    # number of states
ni = 2    # number of inputs

# Labels of the plots
state_labels = [r'$y$ [m]', r'$z$ [m]', r'$\phi$ [rad]',
                r'$\dot{y}$ [m/s]', r'$\dot{z}$ [m/s]', r'$\dot{\phi}$ [rad/s]']
input_labels = [r'$F_1$ [N]', r'$F_2$ [N]']

dt = 1e-2 # discretization stepsize - Runge-Kutta 4

# Dynamics parameters (Set #3)
mm = 1.5  # mass [kg]
JJ = 0.04 # moment of inertia [kg*m^2]
dd = 0.25 # propeller arm length [m]
ff = 0.1  # linear drag coefficient
gg = 9.81 # gravity [m/s^2]


def _continuous_dynamics(xx, uu):
  """Continuous-time planar quadrotor equations f_c(x, u)."""
  _, _, phi, y_dot, z_dot, phi_dot = xx
  F1, F2 = uu

  return sp.Matrix([
    y_dot,
    z_dot,
    phi_dot,
    (- (F1 + F2) * sp.sin(phi) - ff * y_dot) / mm,
    ((F1 + F2) * sp.cos(phi) - mm * gg - ff * z_dot) / mm,
    (dd * (F1 - F2) - ff * phi_dot) / JJ,
  ])


def _build_functions():
  """Compile RK4 step and transposed Jacobians into numerical functions."""
  xx = sp.Matrix(sp.symbols('y z phi y_dot z_dot phi_dot', real=True))
  uu = sp.Matrix(sp.symbols('F1 F2', real=True))

  k1 = _continuous_dynamics(xx, uu)
  k2 = _continuous_dynamics(xx + dt / 2 * k1, uu)
  k3 = _continuous_dynamics(xx + dt / 2 * k2, uu)
  k4 = _continuous_dynamics(xx + dt * k3, uu)

  xxp = xx + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  # Transpose to match template gradient layout (dfx = A.T, dfu = B.T)
  dfx = xxp.jacobian(xx).T
  dfu = xxp.jacobian(uu).T

  args = [*xx, *uu]
  step_fn = sp.lambdify(args, list(xxp), modules='math', cse=True)
  gradients_fn = sp.lambdify(args, [list(xxp), dfx.tolist(), dfu.tolist()], modules='math', cse=True)

  return step_fn, gradients_fn


_step_fn, _gradients_fn = _build_functions()


def hovering_equilibrium(yy, zz):
  """
    Hovering equilibrium at position (yy, zz):
    phi = 0, zero velocities, and F1 = F2 = m*g/2.

    Return
- xx_eq (ns,), uu_eq (ni,)
  """
  xx_eq = np.array([yy, zz, 0.0, 0.0, 0.0, 0.0])
  uu_eq = np.full((ni,), mm * gg / 2)

  return xx_eq, uu_eq


def dynamics(xx, uu, jac=True):
  """
    Discrete-time nonlinear dynamics of a planar quadrotor

      x_{t+1} = f(x_t, u_t),   x = [y, z, phi, y_dot, z_dot, phi_dot],   u = [F1, F2]

    Args
- xx \\in \\R^ns state at time t
- uu \\in \\R^ni input at time t
- jac: if False, the gradients are not computed

    Return
- next state xx_{t+1}                        shape (ns,)
- gradient of f wrt x, at xx,uu   (dfx)      shape (ns, ns)
- gradient of f wrt u, at xx,uu   (dfu)      shape (ni, ns)
        (dfx and dfu are None if jac is False)

    Note: dfx and dfu are gradients, i.e., the linearization is
      A = dfx.T,   B = dfu.T

    Example
      xxp, dfx, dfu = dyn.dynamics(xx[:,tt], uu[:,tt])
      At, Bt = dfx.T, dfu.T
      xxp = dyn.dynamics(xx[:,tt], uu[:,tt], jac=False)[0]
  """
  args = np.asarray(xx, dtype=float).tolist() + np.asarray(uu, dtype=float).tolist()

  try:
    if not jac:
      return np.array(_step_fn(*args)), None, None

    xxp, dfx, dfu = _gradients_fn(*args)
  except (ValueError, OverflowError):
    # Return NaNs instead of math domain errors if the state diverges
    nans = np.full((ns,), np.nan)
    if not jac:
      return nans, None, None
    return nans, np.full((ns, ns), np.nan), np.full((ni, ns), np.nan)

  return np.array(xxp), np.array(dfx, dtype=float), np.array(dfu, dtype=float)
