from multiprocessing import shared_memory
from numba import jit
import numba
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from scipy.special import j0, k0, j1, k1
from scipy.integrate import simpson, cumulative_trapezoid
from gmsh_mesh import GmshMesh, Arg
from scipy.optimize import newton


import time
from functools import wraps

from scipy.sparse import coo_matrix

def timeit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Function '{func.__name__}' executed in {end_time - start_time:.6f} seconds")
        return result
    return wrapper

class TransmissionResult:
    def __init__(self, input_trapz, input_simps, output_trapz, output_simps):
        self.input_trapz = input_trapz
        self.input_simps = input_simps
        self.output_trapz = output_trapz
        self.output_simps = output_simps

        self.transmission_trapz = 100 * output_trapz / input_trapz if input_trapz != 0 else float('inf')
        self.transmission_simps = 100 * output_simps / input_simps if input_simps != 0 else float('inf')

    def as_dict(self):
        return {
            "input_trapz": self.input_trapz,
            "input_simps": self.input_simps,
            "output_trapz": self.output_trapz,
            "output_simps": self.output_simps,
            "transmission_trapz": self.transmission_trapz,
            "transmission_simps": self.transmission_simps,
        }

    def __repr__(self):
        return (
            f"TransmissionResult(\n"
            f"  input_trapz={self.input_trapz:.5g}, input_simps={self.input_simps:.5g},\n"
            f"  output_trapz={self.output_trapz:.5g}, output_simps={self.output_simps:.5g},\n"
            f"  transmission_trapz={self.transmission_trapz:.2f}%, transmission_simps={self.transmission_simps:.2f}%\n"
            f")"
        )



from scipy.sparse.linalg import spsolve
from scipy.sparse import lil_matrix

class FEM:
    n_coefficients: np.ndarray
    sigma_coefficients: np.ndarray
    sx_coefficients: np.ndarray
    sy_coefficients: np.ndarray

    dNds = np.array(
        [
            [-1, 1, 0],
            [-1, 0, 1],
        ]
    )

    num_vertices_elem = 3
    gauss = np.array([[1/6, 2/3, 1/6], [1/6, 1/6, 2/3]]).T
    weights = np.array([1/6, 1/6, 1/6])

    def __init__(self, mesh: GmshMesh,
                 n_core: float, n_clad: float, n_coat: float,
                 n_0: float, wavelength: float,
                 absorption_left: float, absorption_right: float, absorption_updown: float):
        self.mesh = mesh
        self.length = 0
        for i in self.mesh.CORE_TAPERINGS:
            self.length += i["length"]

        self.n_0 = n_0
        self.k_0 = 2 * np.pi / wavelength
        self.wavelength = wavelength

        self.n_core = n_core
        self.n_clad = n_clad
        self.n_coat = n_coat
        self.loss_left_x = absorption_left
        self.loss_right_x = absorption_right
        self.loss_y = absorption_updown

    @timeit
    def prepare_coefficients(self):
        num_triangles = self.mesh.simplices.shape[0]

        self.n_coefficients = np.zeros(num_triangles, dtype=float)
        self.sigma_coefficients = np.ones(num_triangles, dtype=float)
        self.sx_coefficients = np.ones(num_triangles, dtype=complex)
        self.sy_coefficients = np.ones(num_triangles, dtype=complex)

        coating_set = set(self.mesh.indices_triangle_coating)
        cladding_set = set(self.mesh.indices_triangle_cladding)
        core_set = set(self.mesh.indices_triangle_core)
        left_pml_set = set(self.mesh.indices_triangle_left_PML)
        right_pml_set = set(self.mesh.indices_triangle_right_PML)

        centroids = self.mesh.points[self.mesh.simplices].mean(axis=1)
        x_centroids = centroids[:, 0]
        y_centroids_abs = np.abs(centroids[:, 1])

        self.n_coefficients[list(coating_set)] = self.n_coat
        self.n_coefficients[list(cladding_set)] = self.n_clad
        self.n_coefficients[list(core_set)] = self.n_core

        self.sigma_coefficients[list(left_pml_set)] = -1

        x_0 = self.length / self.mesh.PART_COUNT * self.mesh.PART_INDEX
        x_e = self.length / self.mesh.PART_COUNT * (self.mesh.PART_INDEX + 1)

        if left_pml_set:
            left_indices = np.array(list(left_pml_set))
            distance_left = x_centroids[left_indices] - x_0
            self.sx_coefficients[left_indices] = 1 - 1j * (distance_left / self.mesh.PML_THICKNESS) ** 2 * self.loss_left_x

        if right_pml_set:
            right_indices = np.array(list(right_pml_set))
            distance_right = x_centroids[right_indices] - x_e
            self.sx_coefficients[right_indices] = 1 - 1j * (distance_right / self.mesh.PML_THICKNESS) ** 2 * self.loss_right_x

        mask_y = y_centroids_abs >= self.mesh.RADIUS
        distance_y = y_centroids_abs[mask_y] - self.mesh.RADIUS
        self.sy_coefficients[mask_y] = 1 - 1j * (distance_y / self.mesh.HORIZONTAL_PML) ** 2 * self.loss_y
    
    @staticmethod
    def shapes_triangle(xi, eta):
        return np.array([1-xi-eta, xi, eta]).reshape((3, 1))
    
    @timeit
    def prepare_global_matrices(self):
        num_points = len(self.mesh.points)
        num_elements = len(self.mesh.simplices)
        k0 = self.k_0
        n0 = self.n_0
        k0_n0_sigma = 1j * k0 * n0

        num_entries = num_elements * 3 * 3
        K_rows = np.empty(num_entries, dtype=np.int64)
        K_cols = np.empty(num_entries, dtype=np.int64)
        K_data = np.empty(num_entries, dtype=np.complex128)
        M_rows = np.empty(num_entries, dtype=np.int64)
        M_cols = np.empty(num_entries, dtype=np.int64)
        M_data = np.empty(num_entries, dtype=np.complex128)

        dNds = np.array(self.dNds, dtype=np.float64)
        gauss = np.array(self.gauss, dtype=np.float64)
        weights = np.array(self.weights, dtype=np.float64)

        @numba.njit
        def compute_local(triangle_points, n_elem, sx_elem, sy_elem, sigma_elem):
            triangle_points = triangle_points.astype(np.float64)
            K_local = np.zeros((3,3), dtype=np.complex128)
            M_local = np.zeros((3,3), dtype=np.complex128)

            sigma_k0 = sigma_elem * k0_n0_sigma
            k0_sq_n2_sx_sy = (k0**2) * (n_elem**2) * sx_elem * sy_elem

            for i_vert in range(weights.shape[0]):
                xi, eta = gauss[i_vert]
                N = np.zeros((3,1), dtype=np.complex128)
                N[0,0] = 1 - xi - eta
                N[1,0] = xi
                N[2,0] = eta

                Jac = dNds @ triangle_points
                detJ = np.linalg.det(Jac)
                invJ = np.linalg.inv(Jac)
                dNdx_dy = invJ @ dNds
                dNdx = dNdx_dy[0,:].reshape((3,1))
                dNdy = dNdx_dy[1,:].reshape((3,1))
                weight_det = detJ * weights[i_vert]

                K_local += sx_elem / sy_elem * (dNdy @ dNdy.T) * weight_det
                K_local += sy_elem / sx_elem * (dNdx + sigma_k0*N) @ (dNdx.T - sigma_k0*N.T) * weight_det
                M_local += k0_sq_n2_sx_sy * (N @ N.T) * weight_det

            return K_local, M_local

        @numba.njit(parallel=True)
        def assemble_matrices(simplices, points, n_coeff, sx_coeff, sy_coeff, sigma_coeff):
            K_rows_local = np.empty(num_entries, dtype=np.int64)
            K_cols_local = np.empty(num_entries, dtype=np.int64)
            K_data_local = np.empty(num_entries, dtype=np.complex128)
            M_rows_local = np.empty(num_entries, dtype=np.int64)
            M_cols_local = np.empty(num_entries, dtype=np.int64)
            M_data_local = np.empty(num_entries, dtype=np.complex128)

            for e in numba.prange(num_elements):
                triangle = simplices[e]
                pts = points[triangle].astype(np.float64)
                n_elem = n_coeff[e]
                sx_elem = sx_coeff[e]
                sy_elem = sy_coeff[e]
                sigma_elem = sigma_coeff[e]

                K_local, M_local = compute_local(pts, n_elem, sx_elem, sy_elem, sigma_elem)

                base = e * 9  # 3x3 per element
                idx = 0
                for i_local in range(3):
                    i_global = triangle[i_local]
                    for j_local in range(3):
                        j_global = triangle[j_local]

                        K_rows_local[base + idx] = i_global
                        K_cols_local[base + idx] = j_global
                        K_data_local[base + idx] = K_local[i_local, j_local]

                        M_rows_local[base + idx] = i_global
                        M_cols_local[base + idx] = j_global
                        M_data_local[base + idx] = M_local[i_local, j_local]

                        idx += 1

            return K_rows_local, K_cols_local, K_data_local, M_rows_local, M_cols_local, M_data_local

        K_rows, K_cols, K_data, M_rows, M_cols, M_data = assemble_matrices(
            np.array(self.mesh.simplices),
            np.array(self.mesh.points),
            np.array(self.n_coefficients),
            np.array(self.sx_coefficients),
            np.array(self.sy_coefficients),
            np.array(self.sigma_coefficients)
        )

        self.K_matrix = coo_matrix((K_data, (K_rows, K_cols)), shape=(num_points,num_points), dtype=complex).tocsr()
        self.M_matrix = coo_matrix((M_data, (M_rows, M_cols)), shape=(num_points,num_points), dtype=complex).tocsr()

    @timeit
    def prepare_input_distribution(self):
        radius_core = self.mesh.RADIUS_CORE
        beta_lm = self.k_0 * self.n_0

        beta_core = self.k_0 * self.n_core
        beta_clad = self.k_0 * self.n_clad

        indices_point_input = self.mesh.indices_point_input
        radiuses_gamma = np.abs(self.mesh.points[indices_point_input, 1])

        F_core = j0(np.sqrt(self.k_0**2 * self.n_core**2 - beta_lm**2) * radiuses_gamma[radiuses_gamma <= radius_core])
        F_clad = k0(np.sqrt(beta_lm**2 - self.k_0**2 * self.n_clad**2) * radiuses_gamma[radiuses_gamma > radius_core])

        A = 1.0
        B = A * j0(np.sqrt(beta_core**2 - beta_lm**2) * radius_core) / k0(np.sqrt(beta_lm**2 - beta_clad**2) * radius_core)

        u_insert = np.zeros_like(radiuses_gamma)
        u_insert[radiuses_gamma <= radius_core] =  np.abs(A * F_core)
        u_insert[radiuses_gamma > radius_core] =  np.abs(B * F_clad)

        psi_array = np.zeros_like(self.mesh.points[:, 0], dtype=complex)
        psi_array[indices_point_input] = -2j * u_insert
        self.psi_array = psi_array
  
    @timeit
    def calculate(self):
        P_matrix = self.K_matrix - self.M_matrix

        u_0 = self.psi_array.copy()
        u_0[self.mesh.indices_point_boundary] = 0
        self.phi = spsolve(P_matrix, u_0)
    
    def plot_finished(self, grid_res=(800, 400)):
        x = self.mesh.points[:,0]
        y = self.mesh.points[:,1]
        z = np.nan_to_num(np.abs(self.phi).ravel(), nan=0.0) # type: ignore

        triang = mtri.Triangulation(x, y, self.mesh.simplices)
        interp = mtri.LinearTriInterpolator(triang, z)

        nx, ny = grid_res
        xi = np.linspace(x.min(), x.max(), nx)
        yi = np.linspace(y.min(), y.max(), ny)
        Xi, Yi = np.meshgrid(xi, yi)
        Zi = interp(Xi, Yi)

        fig, ax = plt.subplots(figsize=(12,5))
        ax.axis('equal')
        im = ax.imshow(Zi, origin="lower", extent=(xi[0], xi[-1], yi[0], yi[-1]), aspect="auto")
        fig.colorbar(im, ax=ax, label="Normalized field amplitude")
        fig.tight_layout()
        return fig, ax

    def _prepare_transmission_data(self):
        if getattr(self, "_transmission_data_prepared", False):
            return


        inds_input = self.mesh.indices_point_input
        sorted_input = np.argsort(self.mesh.points[inds_input, 1])
        sorted_points_input = self.mesh.points[inds_input][sorted_input]
        sorted_phi_input = np.abs(self.phi[inds_input][sorted_input]) ** 2 # type: ignore

        inds_output = self.mesh.indices_point_output
        sorted_output = np.argsort(self.mesh.points[inds_output, 1])
        sorted_points_output = self.mesh.points[inds_output][sorted_output]
        sorted_phi_output = np.abs(self.phi[inds_output][sorted_output]) ** 2 # type: ignore

        self._sorted_points_input = sorted_points_input
        self._sorted_phi_input = sorted_phi_input
        self._sorted_points_output = sorted_points_output
        self._sorted_phi_output = sorted_phi_output

        self._transmission_data_prepared = True

    def get_transmission(self) -> TransmissionResult:
        self._prepare_transmission_data()

        x_input = self._sorted_points_input[:, 1]
        y_input = self._sorted_phi_input
        x_output = self._sorted_points_output[:, 1]
        y_output = self._sorted_phi_output

        integral_input_trapz = np.trapezoid(y_input, x_input) # type: ignore
        integral_input_simps = simpson(y_input, x=x_input)

        integral_output_trapz = np.trapezoid(y_output, x_output) # type: ignore
        integral_output_simps = simpson(y_output, x=x_output)

        return TransmissionResult(
            input_trapz=integral_input_trapz,
            input_simps=integral_input_simps,
            output_trapz=integral_output_trapz,
            output_simps=integral_output_simps
        )

    def get_transmission_plot(self):
        self._prepare_transmission_data()

        sorted_points_input = self._sorted_points_input
        sorted_phi_input = self._sorted_phi_input
        sorted_points_output = self._sorted_points_output
        sorted_phi_output = self._sorted_phi_output

        fig, axes = plt.subplots(1, 1, figsize=(12, 5))

        axes.set_title('Input and Output')
        axes.plot(sorted_points_input[:, 1], sorted_phi_input, c="b", label="Input")
        axes.plot(sorted_points_output[:, 1], sorted_phi_output, c="r", label="Output")

        axes.legend()
        fig.tight_layout()

        print(self.get_transmission())
        return fig, axes


@timeit
def main():

    kwargs = {
        Arg.RADIUS: 64.0,
        Arg.RADIUS_CORE: 4.5,
        Arg.LC_CORE: 1,
        Arg.LC_CLADDING: 1,
        Arg.LC_SHELL: 1,
        Arg.LC_CORE_OUT: 1,
        Arg.LC_CLADDING_OUT: 1,
        Arg.LC_SHELL_OUT: 1,
        Arg.LC_TAPERING_MIDDLE: 5,
        Arg.LC_INTERSECTION: 2137,
        Arg.HORIZONTAL_PML: 20,
        Arg.PML_THICKNESS: 20,
        Arg.LC_PML_CORE: 1,
        Arg.LC_PML_CLAD: 1,
        Arg.LC_PML_BORDER: 1,
        Arg.PART_INDEX: 0,
        Arg.PART_COUNT: 1,
        Arg.LC_CONTROL_POINTS: 5,
        Arg.PROFILE: "sinusoidal",
        Arg.POWER: 5,
        Arg.CLAD_TAPERINGS: [
            {"length": 1000.0, "percent": 0},
            {"length": 500.0, "percent": 0.85},
            {"length": 100.0, "percent": 0},
            {"length": 500.0, "percent": 0.95},
            {"length": 100.0, "percent": 0},
            {"length": 500.0, "percent": 0.85},
            {"length": 1000.0, "percent": 0},
        ],
        Arg.CORE_TAPERINGS: [
            {"length": 1000.0, "percent": 0},
            {"length": 500.0, "percent": 0.85},
            {"length": 100.0, "percent": 0},
            {"length": 500.0, "percent": 0.95},
            {"length": 100.0, "percent": 0},
            {"length": 500.0, "percent": 0.85},
            {"length": 1000.0, "percent": 0},
        ],
    }

    length = 0
    for i in kwargs[Arg.CORE_TAPERINGS]:
        length += i["length"]

    kwargs.update({Arg.LENGTH: length})
    mesh = GmshMesh(
        **kwargs
    )

    mesh.main(run_gui=True)
    mesh.test_post()
    
    n_core, n_clad = 1.492, 1.487
    n_coat = 1.2
    
    ncore, nclad = 100, 93
    n_0 = np.sqrt((ncore * n_core ** 2 + nclad * n_clad ** 2) / (ncore + nclad))
    wavelength = 1.555
    absorption_left = 1
    absorption_right = 1
    absorption_updown = 1

    fem = FEM(mesh, n_core, n_clad, n_coat, n_0, wavelength, absorption_left, absorption_right, absorption_updown)
    fem.prepare_input_distribution()
    fem.prepare_coefficients()
    fem.prepare_global_matrices()
    fem.calculate()
    return fem



if __name__ == "__main__":
    fem = main()
    fem.get_transmission_plot()
    fig, ax = fem.plot_finished()
    plt.show()