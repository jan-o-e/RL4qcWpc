import jax.numpy as jnp


def get_hamiltonian_operators(dim, _dtype):
    if dim == 4:

        def projector_four(i, j):
            ret_array = jnp.zeros((4, 4), _dtype)
            ret_array = ret_array.at[i, j].set(1)
            return ret_array

        #H_0_1 = -1 / 2 * (projector_four(1, 1) * -2 * _delta_1)
        H_sp_1_plus = -0.5 * (projector_four(1, 0))
        H_sp_1_plus_imag = -0.5 * 1j * (projector_four(1, 0))
        H_sp_1_minus = -0.5 * (projector_four(0, 1))
        H_sp_1_minus_imag = -0.5 * 1j * (projector_four(0, 1))
        #H_s_1_diag = -0.5 * projector_four(1, 1) * 1 / (2 * _Delta_1)

        #H_0_2 = -1 / 2 * (projector_four(3, 3) * -2 * _delta_2)
        H_sp_2_plus = -0.5 * (projector_four(3, 2))
        H_sp_2_plus_imag = -0.5 * 1j * (projector_four(3, 2))
        H_sp_2_minus = -0.5 * (projector_four(2, 3))
        H_sp_2_minus_imag = -0.5 * 1j * (projector_four(2, 3))
        #H_s_2_diag = -0.5 * projector_four(3, 3) * 1 / (2 * _Delta_2)

        ham_ops = jnp.array([
            H_sp_1_plus, H_sp_1_plus_imag, H_sp_1_minus, H_sp_1_minus_imag, H_sp_2_plus, H_sp_2_plus_imag,
            H_sp_2_minus, H_sp_2_minus_imag
        ],
                            dtype=_dtype)
    else:
        raise ValueError(f"Unsupported dimension: {dim}")

    return ham_ops
