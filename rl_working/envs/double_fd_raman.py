# Standard Imports
from typing import Tuple, Optional, List
from dataclasses import field
import matplotlib.pyplot as plt
from scipy.signal.windows import blackman
import time
import os
import matplotlib.pyplot as plt

# JAX Imports
import jax
import jax.numpy as jnp
from jax import lax, config, vmap, block_until_ready
import jax.numpy as jnp
from jax.scipy.integrate import trapezoid
from jax.nn import relu
from gymnax.environments import spaces
from flax import struct
import chex
from diffrax import (backward_hermite_coefficients, CubicInterpolation,
                     LinearInterpolation, SaveAt, AbstractERK,
                     AbstractRungeKutta, Dopri5, Euler, AbstractSolver,
                     PIDController, ConstantStepSize, RESULTS
                     # AbastractAdaptiveSolver
                     )

# Custom Imports
from environment_template import SingleStepEnvironment
from utils.wrappers import VecEnv
from utils.noise_functions import generate_ou_noise_samples, generate_zero_noise_samples, generate_gaussian_noise_samples
from utils.signal_functions import gen_gauss_kernel, SignalToolClass

# Quantum Imports
from utils.shared_quantum_functions import (
    fidelity,
    statevector_to_rho,
    pure_state_fidelity,
    mixed_pure_state_fidelity,
)
from hamiltonian.far_detuned_lambda import get_hamiltonian_operators
from qiskit_dynamics import Solver, Signal

# Check if GPU is available
if "cuda" in str(jax.devices()):
    print("Connected to a GPU")
    processor_array_type = "jax"
    processor = "gpu"
else:
    jax.config.update("jax_platform_name", "cpu")
    print("Not connected to a GPU")
    processor_array_type = "jax_sparse"
    jax.config.update("jax_enable_x64", True)
    processor = "cpu"


@struct.dataclass
class EnvState:
    """
    Flax Dataclass used to store Dynamic Environment State
    All relevant params that get updated each step should be stored here
    """

    reward: float
    fid: float
    smoothness_s_real: float
    smoothness_s_phase: float
    smoothness_p_real: float
    smoothness_p_phase: float
    area_s_real: float
    area_s_phase: float
    area_p_real: float
    area_p_phase: float
    env_s_real: jnp.ndarray
    env_s_phase: jnp.ndarray
    env_p_real: jnp.ndarray
    env_p_phase: jnp.ndarray
    max_steps_reached: bool
    num_steps: int
    noise_amp: jnp.ndarray
    noise_freq: jnp.ndarray
    timestep: int


@struct.dataclass
class EnvParams:
    """
    Flax Dataclass used to store Static Environment Params
    All static env params should be kept here, though they can be equally kept
    in the Jax class as well
    """

    args: List
    tf: float = 1.0
    min_action: Optional[float] = -1.0
    max_action: Optional[float] = 1.0


class DoubleFDRaman(SingleStepEnvironment):

    def __init__(
            self,
            omega_scaling: float,
            mxstep: int,
            effective_omega_scaling_1: float,
            effective_omega_scaling_2: float,
            effective_omega_scaling_3: float,
            effective_omega_scaling_4: float,
            delta_1: float,
            delta_2: float,
            delta_3: float,
            delta_4: float,
            det_centre: float,
            t_total: float = 0.25,
            fid_factor: float = 1.0,
            log_fidelity: int = 1,
            pulse_area_penalty: float = 0.0,
            smoothness_calc_amp: str = "second_derivative",
            smoothness_calc_det: str = "second_derivative",
            convolution_std_amp: float = 4,
            convolution_std_freq: float = 4,
            smoothness_cutoff_freq: float = 5,
            smoothness_penalty_env: float = 0.1,
            smoothness_penalty_det: float = 0.1,
            mx_step_penalty: float = 25,
            fixed_endpoints: int = 1,
            gaussian_kernel_window_length=[50,
                                           25],  # amplitude, amplitude_imag
            phase_scaling: float = jnp.pi,
            initial_state: jnp.ndarray = [0, 1, 0, -1],  # g1P, g2, g1M, g2MM
            final_state: jnp.ndarray = [1, 0, 0, -1],
            n_action_steps: int = 50,
            n_sim_steps: int = 1000,
            dim: int = 4,
            noise: str = "None",  #None or ou or g
            gaussian_noise_scaling: jnp.ndarray = [0.05,
                                                   0.01],  # phase, amplitude
            ou_noise_params: jnp.ndarray = [
                0,
                0,
                0.1,
                0.1,
                0.5,
                0.5,
            ],  # mu_freq, mu_amp, alpha_freq, alpha_amp, sigma_freq, sigma_amp
    ):
        """input args:
        mxstep: maximum number of steps for the ODE solver
        t_total: total time of the simulation
        x_penalty: penalty for excited state population
        fid_factor: reward factor for fidelity
        pulse_area_penalty: penalty for pulse area
        smoothness_penalty_env: penalty for smoothness of the envelope
        smoothness_penalty_det: penalty for smoothness of the detuning
        fixed_endpoints: whether to fix the endpoints of the amplitudes of the pulses
        gaussian_kernel_window_length: length of the gaussian kernel for smoothing
        initial_state: initial state of the system
        final_state: desired final state of the system
        n_action_steps: number of steps in the action array
        dissipator: whether to include a dissipator in the simulation
        dim: dimension of the state space
        noise: type of noise to add to the system as a string
        gaussian_noise_scaling: scaling of the gaussian noise
        ou_noise_params: parameters for the OU noise
        """

        # Coupling strengths etc... in 2piMHz (angular frequency)
        self.omega_scaling = omega_scaling
        self.phase_scaling = phase_scaling
        self.det_centre = det_centre

        self.delta_1 = (delta_1 - delta_2) * 2 * jnp.pi
        self.Delta_1 = 2 * jnp.pi * (delta_1 + delta_2) / 2

        self.delta_2 = (delta_3 - delta_4) * 2 * jnp.pi
        self.Delta_2 = 2 * jnp.pi * (delta_3 + delta_4) / 2
        self.omega_scaling_1 = effective_omega_scaling_1 * self.omega_scaling
        self.omega_scaling_2 = effective_omega_scaling_2 * self.omega_scaling
        self.omega_scaling_3 = effective_omega_scaling_3 * self.omega_scaling
        self.omega_scaling_4 = effective_omega_scaling_4 * self.omega_scaling

        self._resolution = 10
        self._n_steps = n_action_steps
        self.dim = dim
        self.noise = noise
        self.gaussian_noise_scaling_amp = gaussian_noise_scaling[0]
        self.gaussian_noise_scaling_phase = gaussian_noise_scaling[1]
        self.ou_noise_params = ou_noise_params
        self.noise_over_sampling_rate = 4
        self.fixed_endpoints = fixed_endpoints
        self.log_fidelity = log_fidelity
        self.smoothness_method_amp = smoothness_calc_amp
        self.smoothness_method_det = smoothness_calc_det
        self.smoothness_cutoff_freq = smoothness_cutoff_freq * 2 * jnp.pi
        self.log_fidelity = log_fidelity
        self.mx_step_penalty = mx_step_penalty
        self.convolution_std_amp = convolution_std_amp
        self.convolution_std_freq = convolution_std_freq

        assert noise in ["ou", "g", "None"], "Noise must be either 'ou' or 'g'"
        assert smoothness_calc_amp in [
            "lowpass_filter", "second_derivative"
        ], "Smoothness calculation method must be either 'low_pass' or 'second_derivative"
        assert smoothness_calc_det in [
            "lowpass_filter", "second_derivative"
        ], "Smoothness calculation method must be either 'low_pass' or 'second_derivative'"

        # Time in microseconds
        self._t_total = t_total

        #if mxstep == -1:
        #    self.mxstep = jnp.inf
        #else:
        self.mxstep = mxstep

        # dict of values to log, along with their types
        self.log_vals = {
            "fid":
            0,
            "area-s-real":
            0,
            "area-s-phase":
            0,
            "area-p-real":
            0,
            "area-p-phase":
            0,
            "smoothness-s-real":
            0,
            "smoothness-s-phase":
            0,
            "smoothness-p-real":
            0,
            "smoothness-p-phase":
            0,
            "env-s-real":
            jnp.zeros(self._n_steps),
            "env-p-real":
            jnp.zeros(self._n_steps),
            "env-s-phase":
            jnp.zeros(self._n_steps),
            "env-p-phase":
            jnp.zeros(self._n_steps),
            "max-steps-reached":
            0,
            "num-steps":
            0,
            "noise-pump":
            jnp.zeros(self._n_steps * self.noise_over_sampling_rate),
            "noise-stokes":
            jnp.zeros(self._n_steps * self.noise_over_sampling_rate),
        }

        # dtype
        if processor == "gpu":
            self.float_dtype = jnp.float32
            self.complex_dtype = jnp.complex64
        else:
            self.float_dtype = jnp.float64
            self.complex_dtype = jnp.complex128

        # sim steps finer than action steps
        self.sim_steps = n_sim_steps
        self.ts_sim = jnp.linspace(0.0, self._t_total, self.sim_steps)
        self.ts_action = jnp.linspace(0.0, self._t_total, self._n_steps)
        self.dt = self._t_total / len(self.ts_sim - 1)

        #load hamiltonian
        self.ham_ops = get_hamiltonian_operators(self.dim,
                                                 _dtype=self.complex_dtype)

        # define initial/final states
        if self.dim == 4:

            # define initial state (pure state in case of no dissipator)
            self.psi0 = (jnp.array([
                initial_state[0], initial_state[1], initial_state[2],
                initial_state[3]
            ],
                                   dtype=self.complex_dtype))
            #normalize initial state
            self.psi0 = self.psi0 / jnp.linalg.norm(self.psi0)

            self.psi_des = (jnp.array([
                final_state[0], final_state[1], final_state[2], final_state[3]
            ],
                                      dtype=self.complex_dtype))
            #normalize initial state
            self.psi_des = self.psi_des / jnp.linalg.norm(self.psi_des)

        else:
            raise ValueError("State Space must be 4 dimensional")

        self.solver = Solver(
            hamiltonian_operators=self.ham_ops,
            validate=False,
            array_library=processor_array_type,
            # vectorized=True,
        )

        # reward for achieving good fidelity
        self.fid_factor = fid_factor
        # penalty for inducing excited state population
        # penalty for pulse area & smoothness
        self.pulse_area_penalty = pulse_area_penalty
        self.smoothness_penalty_env = smoothness_penalty_env
        self.smoothness_penalty_det = smoothness_penalty_det

        # define gaussian kernel for smoothing
        self.window_length_amp = gaussian_kernel_window_length[0]
        self.gauss_kernel_amp = gen_gauss_kernel(
            self.window_length_amp, gauss_std=self.convolution_std_amp)
        self.gauss_kernel_freq = gen_gauss_kernel(
            gaussian_kernel_window_length[1],
            gauss_std=self.convolution_std_freq)

        #def blackman waveform for baseline
        self.bm_waveform = self.omega_scaling * jnp.array(
            jnp.abs(blackman(self._n_steps)), dtype=self.float_dtype)
        self.bm_waveform_phase = self.phase_scaling * jnp.array(
            jnp.abs(blackman(self._n_steps)), dtype=self.float_dtype)
        self.signal_tools = SignalToolClass(self.gauss_kernel_amp,
                                            self.gauss_kernel_freq,
                                            self._t_total, self.bm_waveform)
        self.baseline_area = trapezoid(self.bm_waveform, self.ts_action)
        self.baseline_smoothness_amp_real = self.signal_tools.get_baseline_smoothness(
            self.bm_waveform,
            method=self.smoothness_method_amp,
            _f_sampling=self._n_steps,
            _f_cutoff=self.smoothness_cutoff_freq)
        self.baseline_smoothness_amp_phase = self.signal_tools.get_baseline_smoothness(
            self.bm_waveform_phase,
            _amp_kernel=False,
            method=self.smoothness_method_det,
            _f_sampling=self._n_steps,
            _f_cutoff=self.smoothness_cutoff_freq)

    @property
    def default_params(self) -> EnvParams:
        """
        IMPORTANT Retrieving the Default Env Params
        """
        return EnvParams(
            args=jnp.array(
                [self.omega_scaling],
                dtype=self.float_dtype,
            ),
            tf=self._t_total,
        )

    def test_sim_step(self, action: chex.Array) -> chex.Array:
        """input args:
        key: random key
        action: action tensor
        """
        # params = self.default_params
        # Carries out a full episode of system dynamics for a single action sample within a batch

        omega_1_real = action[0:self._n_steps]
        omega_1_phase = action[self._n_steps:2 * self._n_steps]
        omega_2_real = action[2 * self._n_steps:3 * self._n_steps]
        omega_2_phase = action[3 * self._n_steps:4 * self._n_steps]

        # LINEAR INTERPOLATION
        # chirp_stokes = LinearInterpolation(ts=self.ts_action, ys=delta_s)
        # chirp_pump = LinearInterpolation(ts=self.ts_action, ys=delta_p)
        # env_stokes = LinearInterpolation(ts=self.ts_action, ys=omega_s)
        # env_pump = LinearInterpolation(ts=self.ts_action, ys=omega_p)

        # CUBIC INTERPOLATION
        chirp_stokes_coeff = backward_hermite_coefficients(
            self.ts_action, omega_1_real)
        chirp_pump_coeff = backward_hermite_coefficients(
            self.ts_action, omega_1_phase)
        env_stokes_coeff = backward_hermite_coefficients(
            self.ts_action, omega_2_real)
        env_pump_coeff = backward_hermite_coefficients(self.ts_action,
                                                       omega_2_phase)

        interpolated_omega_1_real = CubicInterpolation(
            ts=self.ts_action, coeffs=chirp_stokes_coeff)
        interpolated_omega_1_phase = CubicInterpolation(
            ts=self.ts_action, coeffs=chirp_pump_coeff)
        interpolated_omega_2_real = CubicInterpolation(ts=self.ts_action,
                                                       coeffs=env_stokes_coeff)
        interpolated_omega_2_phase = CubicInterpolation(ts=self.ts_action,
                                                        coeffs=env_pump_coeff)

        def im_re_interpolated_omega_1(t):
            return interpolated_omega_1_real.evaluate(t) * jnp.exp(
                1j * interpolated_omega_1_phase.evaluate(t))

        def im_re_interpolated_omega_2(t):
            return interpolated_omega_2_real.evaluate(t) * jnp.exp(
                1j * interpolated_omega_2_phase.evaluate(t))

        def amplitude_envelope_omega_sp_1(t):
            return (self.omega_scaling_1 * self.omega_scaling_2 *
                    im_re_interpolated_omega_1(t) *
                    jnp.conj(im_re_interpolated_omega_2(t)) /
                    (2 * self.Delta_1))

        def phase_omega_sp_1(t):
            omega_1_abs_sq = (self.omega_scaling_1 *
                              jnp.abs(im_re_interpolated_omega_1(t)))**2
            omega_2_abs_sq = (self.omega_scaling_2 *
                              jnp.abs(im_re_interpolated_omega_2(t)))**2
            phase = (-2 * self.delta_1 + (omega_2_abs_sq - omega_1_abs_sq) /
                     (2 * self.Delta_1))
            return jnp.exp(-1j / 2 * phase * t)

        def f_omega_sp_1_plus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_1(t) * phase_omega_sp_1(t))

        def f_omega_sp_1_plus_im(t):
            return jnp.imag(
                amplitude_envelope_omega_sp_1(t) * phase_omega_sp_1(t))

        def f_omega_sp_1_minus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_1(t) * phase_omega_sp_1(t))

        def f_omega_sp_1_minus_im(t):
            return jnp.imag(
                jnp.conj(
                    amplitude_envelope_omega_sp_1(t) * (phase_omega_sp_1(t))))

        def amplitude_envelope_omega_sp_2(t):
            return (self.omega_scaling_3 * self.omega_scaling_4 *
                    im_re_interpolated_omega_1(t) *
                    jnp.conj(im_re_interpolated_omega_2(t)) /
                    (2 * self.Delta_2))

        def phase_omega_sp_2(t):
            omega_1_abs_sq = (self.omega_scaling_3 *
                              jnp.abs(im_re_interpolated_omega_1(t)))**2
            omega_2_abs_sq = (self.omega_scaling_4 *
                              jnp.abs(im_re_interpolated_omega_2(t)))**2
            phase = (-2 * self.delta_2 + (omega_2_abs_sq - omega_1_abs_sq) /
                     (2 * self.Delta_2))
            return jnp.exp(-1j / 2 * phase * t)

        def f_omega_sp_2_plus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_2(t) * phase_omega_sp_2(t))

        def f_omega_sp_2_plus_im(t):
            return jnp.imag(
                amplitude_envelope_omega_sp_2(t) * phase_omega_sp_2(t))

        def f_omega_sp_2_minus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_2(t) * phase_omega_sp_2(t))

        def f_omega_sp_2_minus_im(t):
            return jnp.imag(
                jnp.conj(
                    amplitude_envelope_omega_sp_2(t) * (phase_omega_sp_2(t))))

        vec_f_omega_sp_1_plus_re = jnp.vectorize(f_omega_sp_1_plus_re)
        vec_f_omega_sp_1_plus_im = jnp.vectorize(f_omega_sp_1_plus_im)
        vec_f_omega_sp_1_minus_re = jnp.vectorize(f_omega_sp_1_minus_re)
        vec_f_omega_sp_1_minus_im = jnp.vectorize(f_omega_sp_1_minus_im)
        vec_f_omega_sp_2_plus_re = jnp.vectorize(f_omega_sp_2_plus_re)
        vec_f_omega_sp_2_plus_im = jnp.vectorize(f_omega_sp_2_plus_im)
        vec_f_omega_sp_2_minus_re = jnp.vectorize(f_omega_sp_2_minus_re)
        vec_f_omega_sp_2_minus_im = jnp.vectorize(f_omega_sp_2_minus_im)

        if self.dim == 4:
            # define signals
            signal_list = [
                Signal(vec_f_omega_sp_1_plus_re),
                Signal(vec_f_omega_sp_1_plus_im),
                Signal(vec_f_omega_sp_1_minus_re),
                Signal(vec_f_omega_sp_1_minus_im),
                Signal(vec_f_omega_sp_2_plus_re),
                Signal(vec_f_omega_sp_2_plus_im),
                Signal(vec_f_omega_sp_2_minus_re),
                Signal(vec_f_omega_sp_2_minus_im)
            ]

        else:
            AssertionError("State Space must be 4 dim")

        stepsize_controller = PIDController(rtol=1e-6, atol=1e-6)
        # stepsize_controller = ConstantStepSize()
        sol = self.solver.solve(
            t_span=[self.ts_sim[0], self.ts_sim[-1]],
            signals=signal_list,
            y0=self.psi0,
            t_eval=self.ts_sim,
            convert_results=False,
            #method="jax_odeint",
            method=Dopri5(),
            # method=Euler(),
            # dt0=1/50,
            max_steps=self.mxstep,
            throw=False,
            stepsize_controller=stepsize_controller
            # max_dt = 1/350,
        )
        max_steps_reached = (sol.result == RESULTS.max_steps_reached)
        num_steps = sol.stats["num_steps"]

        return sol.y[0:len(self.ts_sim)], max_steps_reached, num_steps

    def calc_step(self, key: chex.PRNGKey, action: chex.Array) -> chex.Array:
        """input args:
        key: random key
        action: action tensor
        """
        # params = self.default_params
        # Carries out a full episode of system dynamics for a single action sample within a batch

        rng, rng_noise = jax.random.split(key)

        omega_1_real = action[0:self._n_steps]
        omega_1_phase = action[self._n_steps:2 * self._n_steps]
        omega_2_real = action[2 * self._n_steps:3 * self._n_steps]
        omega_2_phase = action[3 * self._n_steps:4 * self._n_steps]

        # LINEAR INTERPOLATION
        # chirp_stokes = LinearInterpolation(ts=self.ts_action, ys=delta_s)
        # chirp_pump = LinearInterpolation(ts=self.ts_action, ys=delta_p)
        # env_stokes = LinearInterpolation(ts=self.ts_action, ys=omega_s)
        # env_pump = LinearInterpolation(ts=self.ts_action, ys=omega_p)

        # CUBIC INTERPOLATION
        chirp_stokes_coeff = backward_hermite_coefficients(
            self.ts_action, omega_1_real)
        chirp_pump_coeff = backward_hermite_coefficients(
            self.ts_action, omega_1_phase)
        env_stokes_coeff = backward_hermite_coefficients(
            self.ts_action, omega_2_real)
        env_pump_coeff = backward_hermite_coefficients(self.ts_action,
                                                       omega_2_phase)

        interpolated_omega_1_real = CubicInterpolation(
            ts=self.ts_action, coeffs=chirp_stokes_coeff)
        interpolated_omega_1_phase = CubicInterpolation(
            ts=self.ts_action, coeffs=chirp_pump_coeff)
        interpolated_omega_2_real = CubicInterpolation(ts=self.ts_action,
                                                       coeffs=env_stokes_coeff)
        interpolated_omega_2_phase = CubicInterpolation(ts=self.ts_action,
                                                        coeffs=env_pump_coeff)

        # generate markovian noise
        if self.noise == "ou":
            (ou_noise_chirp_pump, ou_noise_chirp_stokes, ou_noise_env_pump,
             ou_noise_env_stokes, noise_samples_env_pump,
             noise_samples_chirp_pump) = generate_ou_noise_samples(
                 rng_noise,
                 self._n_steps,
                 self.noise_over_sampling_rate,
                 self.ou_noise_params,
                 self._t_total,
                 _dtype=self.float_dtype,
                 n_signals=2)
        elif self.noise == "g":
            (g_noise_env_p, g_noise_det_p, g_noise_env_s, g_noise_det_s,
             noise_samples_env_pump,
             noise_samples_chirp_pump) = generate_gaussian_noise_samples(
                 rng_noise,
                 self._n_steps * self.noise_over_sampling_rate,
                 self.omega_scaling,
                 self.omega_scaling,
                 self.phase_scaling,
                 self.phase_scaling,
                 self.gaussian_noise_scaling_amp,
                 self.gaussian_noise_scaling_phase,
                 n_signals=2)
        else:
            (
                noise_samples_env_pump,
                noise_samples_chirp_pump,
            ) = generate_zero_noise_samples(
                self._n_steps,
                self.noise_over_sampling_rate,
                _dtype=self.float_dtype,
                n_signals=1,
            )

        def im_re_interpolated_omega_1(t):
            if self.noise == "g":
                return jnp.abs(
                    interpolated_omega_1_real.evaluate(t) + g_noise_env_p
                ) * jnp.exp(
                    1j *
                    (interpolated_omega_1_phase.evaluate(t) + g_noise_det_p))
            elif self.noise == "ou":
                return (interpolated_omega_1_real.evaluate(t) +
                        ou_noise_env_pump.evaluate(t)) * jnp.exp(
                            1j * (interpolated_omega_1_phase.evaluate(t) +
                                  ou_noise_chirp_pump.evaluate(t)))
            else:
                return (interpolated_omega_1_real.evaluate(t) *
                        jnp.exp(1j * interpolated_omega_1_phase.evaluate(t)))

        def im_re_interpolated_omega_2(t):
            if self.noise == "g":
                return jnp.abs(
                    interpolated_omega_2_real.evaluate(t) + g_noise_env_s
                ) * jnp.exp(
                    1j *
                    (interpolated_omega_2_phase.evaluate(t) + g_noise_det_s))
            elif self.noise == "ou":
                return (interpolated_omega_2_real.evaluate(t) +
                        ou_noise_env_stokes.evaluate(t)) * jnp.exp(
                            1j * (interpolated_omega_2_phase.evaluate(t) +
                                  ou_noise_chirp_stokes.evaluate(t)))
            else:
                return (interpolated_omega_2_real.evaluate(t) *
                        jnp.exp(1j * interpolated_omega_2_phase.evaluate(t)))

        def amplitude_envelope_omega_sp_1(t):
            return (self.omega_scaling_1 * self.omega_scaling_2 *
                    im_re_interpolated_omega_1(t) *
                    jnp.conj(im_re_interpolated_omega_2(t)) /
                    (2 * self.Delta_1))

        def phase_omega_sp_1(t):
            omega_1_abs_sq = (self.omega_scaling_1 *
                              jnp.abs(im_re_interpolated_omega_1(t)))**2
            omega_2_abs_sq = (self.omega_scaling_2 *
                              jnp.abs(im_re_interpolated_omega_2(t)))**2
            phase = (-2 * self.delta_1 + (omega_2_abs_sq - omega_1_abs_sq) /
                     (2 * self.Delta_1))
            return jnp.exp(-1j / 2 * phase * t)

        def f_omega_sp_1_plus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_1(t) * phase_omega_sp_1(t))

        def f_omega_sp_1_plus_im(t):
            return jnp.imag(
                amplitude_envelope_omega_sp_1(t) * phase_omega_sp_1(t))

        def f_omega_sp_1_minus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_1(t) * phase_omega_sp_1(t))

        def f_omega_sp_1_minus_im(t):
            return jnp.imag(
                jnp.conj(
                    amplitude_envelope_omega_sp_1(t) * (phase_omega_sp_1(t))))

        def amplitude_envelope_omega_sp_2(t):
            return (self.omega_scaling_3 * self.omega_scaling_4 *
                    im_re_interpolated_omega_1(t) *
                    jnp.conj(im_re_interpolated_omega_2(t)) /
                    (2 * self.Delta_2))

        def phase_omega_sp_2(t):
            omega_1_abs_sq = (self.omega_scaling_3 *
                              jnp.abs(im_re_interpolated_omega_1(t)))**2
            omega_2_abs_sq = (self.omega_scaling_4 *
                              jnp.abs(im_re_interpolated_omega_2(t)))**2
            phase = (-2 * self.delta_2 + (omega_2_abs_sq - omega_1_abs_sq) /
                     (2 * self.Delta_2))
            return jnp.exp(-1j / 2 * phase * t)

        def f_omega_sp_2_plus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_2(t) * phase_omega_sp_2(t))

        def f_omega_sp_2_plus_im(t):
            return jnp.imag(
                amplitude_envelope_omega_sp_2(t) * phase_omega_sp_2(t))

        def f_omega_sp_2_minus_re(t):
            return jnp.real(
                amplitude_envelope_omega_sp_2(t) * phase_omega_sp_2(t))

        def f_omega_sp_2_minus_im(t):
            return jnp.imag(
                jnp.conj(
                    amplitude_envelope_omega_sp_2(t) * (phase_omega_sp_2(t))))

        vec_f_omega_sp_1_plus_re = jnp.vectorize(f_omega_sp_1_plus_re)
        vec_f_omega_sp_1_plus_im = jnp.vectorize(f_omega_sp_1_plus_im)
        vec_f_omega_sp_1_minus_re = jnp.vectorize(f_omega_sp_1_minus_re)
        vec_f_omega_sp_1_minus_im = jnp.vectorize(f_omega_sp_1_minus_im)
        vec_f_omega_sp_2_plus_re = jnp.vectorize(f_omega_sp_2_plus_re)
        vec_f_omega_sp_2_plus_im = jnp.vectorize(f_omega_sp_2_plus_im)
        vec_f_omega_sp_2_minus_re = jnp.vectorize(f_omega_sp_2_minus_re)
        vec_f_omega_sp_2_minus_im = jnp.vectorize(f_omega_sp_2_minus_im)

        if self.dim == 4:
            # define signals
            signal_list = [
                Signal(vec_f_omega_sp_1_plus_re),
                Signal(vec_f_omega_sp_1_plus_im),
                Signal(vec_f_omega_sp_1_minus_re),
                Signal(vec_f_omega_sp_1_minus_im),
                Signal(vec_f_omega_sp_2_plus_re),
                Signal(vec_f_omega_sp_2_plus_im),
                Signal(vec_f_omega_sp_2_minus_re),
                Signal(vec_f_omega_sp_2_minus_im)
            ]

        else:
            AssertionError("State Space must be 4 dim")

        stepsize_controller = PIDController(rtol=1e-6, atol=1e-6)
        # stepsize_controller = ConstantStepSize()
        sol = self.solver.solve(
            t_span=[self.ts_sim[0], self.ts_sim[-1]],
            signals=signal_list,
            y0=self.psi0,
            t_eval=self.ts_sim,
            convert_results=False,
            #method="jax_odeint",
            method=Dopri5(),
            # method=Euler(),
            # dt0=1/50,
            max_steps=self.mxstep,
            throw=False,
            stepsize_controller=stepsize_controller
            # max_dt = 1/350,
        )

        max_steps_reached = (sol.result == RESULTS.max_steps_reached)
        num_steps = sol.stats["num_steps"]

        # NOTE if we want to return the full state history JAX can't jit the function
        rho_f = sol.y[-1]

        noise_samples_env_pump = noise_samples_env_pump.astype(
            self.float_dtype)
        noise_samples_chirp_pump = noise_samples_chirp_pump.astype(
            self.float_dtype)

        return sol.y[
            -1], max_steps_reached, num_steps, noise_samples_env_pump, noise_samples_chirp_pump

    def step_env(
        self, key: chex.PRNGKey, state: EnvState, action: chex.Array,
        params: EnvParams
    ) -> Tuple[chex.Array, EnvState, chex.Array, bool, dict]:
        """
        IMPORTANT Perform Single Episode State Transition
        - key is for RNG, needs to be handled properly if used
        - state is the input state, will be modified to produce new state
        - action is an array corresponding to action space shape
        - params is the appropriate Env Params, this argument shouldn't change during training runs

        Returns Observation, New State, Reward, Dones Signal, and Info based on State
        In this particular task, the observation is always fixed, and the Dones is
        always True since its a single-step environment.
        input args:
        key: random key
        state: environment state
        action: action tensor
        params: environment parameters
        """
        new_timestep = state.timestep + 1

        # Preparing Action for Simulation
        action_omega_1_real = action[0:self._n_steps]
        action_omega_1_phase = action[self._n_steps:2 * self._n_steps]
        action_omega_2_real = action[2 * self._n_steps:3 * self._n_steps]
        action_omega_2_phase = action[3 * self._n_steps:4 * self._n_steps]

        # Clip Amplitudes
        # While the amplitude and mean action values from the NN will vary
        # between -1 and 1, we want them to be positive values

        action_omega_1_real = action_omega_1_real.at[:].set(
            action_omega_1_real[:] * 0.5 + 0.5)
        action_omega_1_real = action_omega_1_real.at[:].set(
            jnp.clip(action_omega_1_real[:], a_min=0.0,
                     a_max=2.0))  # Clipping Amplitudes

        action_omega_2_real = action_omega_2_real.at[:].set(
            action_omega_2_real[:] * 0.5 + 0.5)
        action_omega_2_real = action_omega_2_real.at[:].set(
            jnp.clip(action_omega_2_real[:], a_min=0.0,
                     a_max=2.0))  # Clipping Amplitudes

        #clip phase between -pi and pi
        action_omega_1_phase = action_omega_1_phase.at[:].set(
            jnp.clip(action_omega_1_phase[:], a_min=-1, a_max=1))
        action_omega_2_phase = action_omega_2_phase.at[:].set(
            jnp.clip(action_omega_2_phase[:], a_min=-1, a_max=1))

        omega_1_real, omega_1_phase = action_omega_1_real.astype(
            self.float_dtype), action_omega_1_phase.astype(self.float_dtype)

        omega_2_real, omega_2_phase = action_omega_2_real.astype(
            self.float_dtype), action_omega_2_phase.astype(self.float_dtype)
        
        omega_1_real = self.signal_tools.drive_smoother(omega_1_real)
        #omega_1_imag = self.signal_tools.drive_smoother(omega_1_imag)
        omega_2_real = self.signal_tools.drive_smoother(omega_2_real)

        if self.fixed_endpoints:
            omega_1_real = omega_1_real.at[0].set(0).at[-1].set(0)
            #omega_1_imag = omega_1_imag.at[0].set(0).at[-1].set(0)
            omega_2_real = omega_2_real.at[0].set(0).at[-1].set(0)
            #omega_2_imag = omega_2_imag.at[0].set(0).at[-1].set(0)

        omega_1_real = self.signal_tools.drive_smoother(omega_1_real)
        #omega_1_imag = self.signal_tools.drive_smoother(omega_1_imag)
        omega_2_real = self.signal_tools.drive_smoother(omega_2_real)
        #omega_2_imag = self.signal_tools.drive_smoother(omega_2_imag)
        omega_1_phase = self.signal_tools.drive_smoother(omega_1_phase, False)
        omega_2_phase = self.signal_tools.drive_smoother(omega_2_phase, False)

        omega_1_real *= self.omega_scaling
        #omega_1_imag *= self.omega_scaling
        omega_1_phase *= self.phase_scaling

        omega_2_real *= self.omega_scaling
        #omega_2_imag *= self.omega_scalin
        omega_2_phase *= self.phase_scaling

        if self.fixed_endpoints:
            omega_1_real = omega_1_real.at[0].set(0).at[-1].set(0)
            #omega_1_imag = omega_1_imag.at[0].set(0).at[-1].set(0)
            omega_2_real = omega_2_real.at[0].set(0).at[-1].set(0)
            #omega_2_imag = omega_2_imag.at[0].set(0).at[-1].set(0)

        # Simulation and Obtaining Reward + Params for New State
        action_concatenated = jnp.concatenate(
            (omega_1_real, omega_1_phase, omega_2_real, omega_2_phase))
        single_result = self.calc_step(key, action_concatenated)
        reward, updated_state_floats, noise_a, noise_freq, mx_steps, num_steps = self.calc_reward_and_state(
            single_result, action_concatenated)

        # Setting New State with Updated State Array,
        # New Optimal Action (for logging),
        # and New Timestep

        omega_1_real = omega_1_real.astype(self.float_dtype)
        omega_1_phase = omega_1_phase.astype(self.float_dtype)
        omega_2_real = omega_2_real.astype(self.float_dtype)
        omega_2_phase = omega_2_phase.astype(self.float_dtype)
        noise_a = noise_a.astype(self.float_dtype)
        noise_freq = noise_freq.astype(self.float_dtype)

        updated_state = EnvState(
            *updated_state_floats,
            omega_1_real,
            omega_1_phase,
            omega_2_real,
            omega_2_phase,
            mx_steps,
            num_steps,
            noise_a,
            noise_freq,
            new_timestep,
        )

        done = True
        return (
            lax.stop_gradient(self.get_obs()),
            lax.stop_gradient(updated_state),
            reward,
            done,
            lax.stop_gradient(self.get_info(updated_state)),
        )

    def extract_values(self, results: chex.Array, actions: chex.Array):
        """Takes in values from simulation and returns fidelity and smoothness
        input args:
        results: density matrix of final timestep from simulation
        actions: action tensor"""

        # Extracting Fidelity and Smoothness Values

        rho_f = results
        max_fid = pure_state_fidelity(self.psi_des, rho_f)

        omega_1_real = actions[0:self._n_steps]
        omega_1_phase = actions[self._n_steps:2 * self._n_steps]
        omega_2_real = actions[2 * self._n_steps:3 * self._n_steps]
        omega_2_phase = actions[3 * self._n_steps:4 * self._n_steps]

        smoothness_omega_1_real = self.signal_tools.calculate_smoothness(
            omega_1_real,
            method=self.smoothness_method_amp,
            _f_sampling=self._n_steps,
            _f_cutoff=self.smoothness_cutoff_freq)
        smoothness_omega_1_phase = self.signal_tools.calculate_smoothness(
            omega_1_phase,
            method=self.smoothness_method_amp,
            _f_sampling=self._n_steps,
            _f_cutoff=self.smoothness_cutoff_freq)
        # penalise the smoothness of the amplitude envelope
        smoothness_omega_2_real = self.signal_tools.calculate_smoothness(
            omega_2_real,
            method=self.smoothness_method_amp,
            _f_sampling=self._n_steps,
            _f_cutoff=self.smoothness_cutoff_freq)
        smoothness_omega_2_phase = self.signal_tools.calculate_smoothness(
            omega_2_phase,
            method=self.smoothness_method_amp,
            _f_sampling=self._n_steps,
            _f_cutoff=self.smoothness_cutoff_freq)

        area_1 = self.signal_tools.area_of_pulse(omega_1_real)
        area_2 = self.signal_tools.area_of_pulse(omega_1_phase)
        area_3 = self.signal_tools.area_of_pulse(omega_2_real)
        area_4 = self.signal_tools.area_of_pulse(omega_2_phase)

        return (
            max_fid,
            smoothness_omega_1_real,
            smoothness_omega_1_phase,
            smoothness_omega_2_real,
            smoothness_omega_2_phase,
            area_1,
            area_2,
            area_3,
            area_4,
        )

    def calc_reward_and_state(
        self,
        result: Tuple,
        action: chex.Array,
    ) -> Tuple[chex.Array, chex.Array]:
        """Function holding Reward Calculation and State Param Calculations
        input args:
        result: array of simulation results from extract_values
        action: input actions"""

        (
            fid_state_transfer,
            smoothness_omega_1_real,
            smoothness_omega_1_phase,
            smoothness_omega_2_real,
            smoothness_omega_2_phase,
            area_1,
            area_2,
            area_3,
            area_4,
        ) = self.extract_values(result[0], action)

        mx_steps_reached = result[1]
        num_steps = result[2]

        noise_amp = result[3]
        noise_freq = result[4]

        if self.log_fidelity:
            eps = 1e-8  # or 1e-12, depending on numerical precision
            safe_fid = jnp.clip(fid_state_transfer, 0.0, 1.0 - eps)

            fid_reward = jnp.log(1 / (1 - safe_fid))
        else:
            fid_reward = fid_state_transfer

        def true_fun(_):
            mx_reward = 1
            fid_reward = 0.0
            fid_state_transfer = 0.0
            return mx_reward, fid_reward, fid_state_transfer

        # Modify the false_fun to keep fid_reward and excited_population unchanged
        def false_fun(_):
            mx_reward = 0
            # Since we do not modify fid_reward and excited_population in false_fun,
            # they will remain unchanged.
            return mx_reward, fid_reward, fid_state_transfer

        # Use lax.cond to conditionally execute either true_fun or false_fun
        mx_reward, fid_reward, fid_state_transfer = lax.cond(mx_steps_reached,
                                                             true_fun,
                                                             false_fun,
                                                             operand=None)

        reward = (
            self.fid_factor * fid_reward - -self.pulse_area_penalty *
            (area_1 / self.baseline_area + area_2 / self.baseline_area +
             area_3 / self.baseline_area + area_4 / self.baseline_area) / 4 -
            self.smoothness_penalty_env *
            (relu((smoothness_omega_1_real + smoothness_omega_2_real) /
                  (2 * self.baseline_smoothness_amp_real) - 1)) -
            self.smoothness_penalty_env *
            (relu((smoothness_omega_1_phase + smoothness_omega_2_phase) /
                  (2 * self.baseline_smoothness_amp_phase) - 1)) +
            self.mx_step_penalty * mx_reward)

        state = jnp.array(
            [
                reward,
                fid_state_transfer,
                smoothness_omega_1_real,
                smoothness_omega_1_phase,
                smoothness_omega_2_real,
                smoothness_omega_2_phase,
                area_1,
                area_2,
                area_3,
                area_4,
            ],
            dtype=self.float_dtype,
        )

        return reward, state, noise_amp, noise_freq, mx_steps_reached, num_steps

    def reset(self, key: chex.PRNGKey,
              params: EnvParams) -> Tuple[chex.Array, EnvState]:
        """IMPORTANT Reset Environment, in this case nothing needs to be done
        so default obs and info are returned"""
        # self.precompile()
        state = EnvState(
            reward=0.0,
            fid=0.0,
            smoothness_s_real=0.0,
            smoothness_s_phase=0.0,
            smoothness_p_real=0.0,
            smoothness_p_phase=0.0,
            area_s_real=0.0,
            area_s_phase=0.0,
            area_p_real=0.0,
            area_p_phase=0.0,
            env_s_real=jnp.zeros(self._n_steps, dtype=self.float_dtype),
            env_s_phase=jnp.zeros(self._n_steps, dtype=self.float_dtype),
            env_p_real=jnp.zeros(self._n_steps, dtype=self.float_dtype),
            env_p_phase=jnp.zeros(self._n_steps, dtype=self.float_dtype),
            max_steps_reached=False,
            num_steps=0,
            noise_amp=jnp.zeros(self._n_steps * self.noise_over_sampling_rate,
                                dtype=self.float_dtype),
            noise_freq=jnp.zeros(self._n_steps * self.noise_over_sampling_rate,
                                 dtype=self.float_dtype),
            timestep=0,
        )
        return self.get_obs(params), state

    def get_obs(self, params: Optional[EnvParams] = EnvParams) -> chex.Array:
        """IMPORTANT Function to get observation at a given state, as this is a single-step
        episode environment, the observation can be left fixed"""
        return jnp.zeros((1, ), dtype=self.float_dtype)

    def get_info(self, env_state: EnvState) -> dict:
        """IMPORTANT Function to get info for a given env state"""
        info_dict = {
            "reward": env_state.reward,
            "fid": env_state.fid,
            "smoothness-s-real": env_state.smoothness_s_real,
            "smoothness-s-phase": env_state.smoothness_s_phase,
            "smoothness-p-real": env_state.smoothness_p_real,
            "smoothness-p-phase": env_state.smoothness_p_phase,
            "area-s-real": env_state.area_s_real,
            "area-s-phase": env_state.area_s_phase,
            "area-p-real": env_state.area_p_real,
            "area-p-phase": env_state.area_p_phase,
            "env-s-real": env_state.env_s_real,
            "env-s-phase": env_state.env_s_phase,
            "env-p-real": env_state.env_p_real,
            "env-p-phase": env_state.env_p_phase,
            "max-steps-reached": env_state.max_steps_reached,
            "num-steps": env_state.num_steps,
            "noise-pump": env_state.noise_amp,
            "noise-stokes": env_state.noise_freq,
            "timestep": env_state.timestep,
        }

        assert set(info_dict.keys()) == set(
            ["reward", "timestep"] + list(self.log_vals.keys())
        ), "Info Dict Keys Mismatch -- this is necessary for logging wrapper to work properly"

        return info_dict

    @property
    def name(self) -> str:
        """IMPORTANT name of environment"""
        return "Amplitude & Phase Modulated 4lvl STIRAP"

    @property
    def num_actions(self, params: Optional[EnvParams] = EnvParams) -> int:
        """IMPORTANT number of actions"""
        return int(4 * self._n_steps)

    def action_space(self, params: Optional[EnvParams] = None) -> spaces.Box:
        """IMPORTANT action space shape"""
        if params is None:
            params = self.default_params

        return spaces.Box(
            low=params.min_action,
            high=params.max_action,
            shape=(int(4 * self._n_steps), ),
            dtype=self.float_dtype,
        )

    def observation_space(self,
                          params: Optional[EnvParams] = None) -> spaces.Box:
        """IMPORTANT observation space shape"""
        return spaces.Box(0, 1.0, shape=(1, ), dtype=self.float_dtype)


# Test the environment
if __name__ == "__main__":
    env = DoubleFDRaman(
        effective_omega_scaling_1=300.0,
        effective_omega_scaling_2=300.0,
        effective_omega_scaling_3=500.0,
        effective_omega_scaling_4=300.0,
        det_centre=-20000,
        delta_1=-20000,
        delta_2=-20000,
        delta_3=-20130,
        delta_4=-20000,
        omega_scaling=4.0,
        mxstep=4096,
        dim=4,
        n_action_steps=50,
        noise="g",
    )

    # Seeding
    seed = 0
    rng = jax.random.PRNGKey(seed)
    rng, _rng = jax.random.split(rng)
    init_obs, init_state = env.reset(_rng, env.default_params)
    input_action = jax.random.uniform(_rng, (4 * env._n_steps, ),
                                      minval=-1.0,
                                      maxval=1.0)
    env_params = env.default_params

    obs, state, reward, done, info = env.step(_rng, init_state, input_action,
                                              env_params)
    print(state)

    jit_step = jax.jit(env.step)
    obs, state, reward, done, info = jit_step(_rng, init_state, input_action,
                                              env_params)

    start = time.time()
    obs, state, reward, done, info = block_until_ready(
        jit_step(_rng, init_state, input_action, env_params))
    end = time.time()
    print(
        f"Time for Single Jitted env.step: {jnp.round((end - start)/1e-6)}us")

    ### Testing vmapped evaluation
    vec_env = VecEnv(env)
    vec_env_params = env.default_params

    ### init env
    timings_noise_free = []

    for num_envs in [
            #       1, 64, 256, 512, 1024, 2048, 4096, 8192, 8192 * 2, 4 * 8192
            1,
            64,
            256
    ]:
        rng, _rng = jax.random.split(rng)
        rng_reset = jax.random.split(_rng, num_envs)
        _, vec_env_state = vec_env.reset(rng_reset, vec_env_params)

        # making the action
        rng, _rng, _rng_act = jax.random.split(rng, 3)
        rng_step = jax.random.split(_rng, num_envs)

        vectorised_action = jax.random.uniform(_rng_act,
                                               (num_envs, 4 * env._n_steps),
                                               minval=-1.0,
                                               maxval=1.0)

        jit_vmap_step = jax.jit(vec_env.step)
        returned_obsv, new_env_state, reward, done, info = jit_vmap_step(
            rng_step, vec_env_state, vectorised_action, vec_env_params)

        start = time.time()
        returned_obsv, new_env_state, reward, done, info = block_until_ready(
            jit_vmap_step(rng_step, vec_env_state, vectorised_action,
                          vec_env_params))
        end = time.time()

        total_time = end - start

        print(
            f"Time taken for batch of {num_envs} steps in vmap: {total_time*1000}ms"
        )
        print(f"Time taken per env step: {total_time / num_envs *1000}ms")
        timings_noise_free.append(total_time / num_envs * 1000)

    print(timings_noise_free)