import numpy as np
from scipy.sparse import spdiags, lil_matrix, csr_matrix
from scipy.fftpack import dst, idst



import numpy as np

def trilinear_interpolation(g, x0, x1, y0, y1, z0, z1):
    r"""
    Construct a trilinear interpolant inside a box given boundary data on the six faces.
    
    This is standard in finite element methods, known as Gordon-Hall interpolation.
    
    The analytic expression implemented is:
    $$
        \phi(x, y, z) = (1 - u) F_{x0}(y,z) + u F_{x1}(y,z) + (1 - v) F_{y0}(x,z) + v F_{y1}(x,z) + (1 - w) F_{z0}(x,y) + w F_{z1}(x,y)
        - (1 - u)(1 - v) E_{z,x0y0}(z) - (1 - u)v E_{z,x0y1}(z) - u(1 - v) E_{z,x1y0}(z) - uv E_{z,x1y1}(z)
        - (1 - u)(1 - w) E_{y,x0z0}(y) - (1 - u)w E_{y,x0z1}(y) - u(1 - w) E_{y,x1z0}(y) - uw E_{y,x1z1}(y)
        - (1 - v)(1 - w) E_{x,y0z0}(x) - (1 - v)w E_{x,y0z1}(x) - v(1 - w) E_{x,y1z0}(x) - vw E_{x,y1z1}(x)
        + (1 - u)(1 - v)(1 - w) P_{000} + (1 - u)(1 - v)w P_{001} + (1 - u)v(1 - w) P_{010} + (1 - u)vw P_{011}
        + u(1 - v)(1 - w) P_{100} + u(1 - v)w P_{101} + uv(1 - w) P_{110} + uvw P_{111}
    $$
    where
    $u = \frac{x - x_0}{x_1 - x_0}$, $v = \frac{y - y_0}{y_1 - y_0}$, $w = \frac{z - z_0}{z_1 - z_0}$
    and $F_{x0}(y,z) = g(x_0, y, z)$, etc. are the face values, 
    $E_{z,x0y0}(z) = g(x_0, y_0, z)$, etc. are the edge values,
    and $P_{000} = g(x_0, y_0, z_0)$, etc. are the corner values.
    
    The function is not truly trilinear, so it is not harmonic ...
    
    
    
    
    Parameters
    ----------
    g : callable
        Boundary data callable: g(x, y, z) -> potential at that point.
        It should be valid on the boundary faces (and thus on edges/corners).
        Assumed vectorized.
        
    x0,x1,y0,y1,z0,z1 : float
        Box limits.

    Returns
    -------
    phi : callable
        Interpolant phi(x, y, z) that matches g on all six faces.
    """
    Lx = x1 - x0
    Ly = y1 - y0
    Lz = z1 - z0
    if Lx == 0 or Ly == 0 or Lz == 0:
        raise ValueError("Box lengths must be nonzero.")

    def phi(x, y, z):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z = np.asarray(z, dtype=float)

        u = (x - x0) / Lx
        v = (y - y0) / Ly
        w = (z - z0) / Lz

        # --- Face values (depend on two parameters) ---
        Fx0 = g(x0, y,  z)   # face x=x0
        Fx1 = g(x1, y,  z)   # face x=x1
        Fy0 = g(x,  y0, z)   # face y=y0
        Fy1 = g(x,  y1, z)   # face y=y1
        Fz0 = g(x,  y,  z0)  # face z=z0
        Fz1 = g(x,  y,  z1)  # face z=z1

        # --- Edge values (depend on one parameter) ---
        # edges parallel to z (vary w): (x,y) at corners of xy
        Ez_x0y0 = g(x0, y0, z)
        Ez_x0y1 = g(x0, y1, z)
        Ez_x1y0 = g(x1, y0, z)
        Ez_x1y1 = g(x1, y1, z)

        # edges parallel to y (vary v): (x,z) at corners of xz
        Ey_x0z0 = g(x0, y,  z0)
        Ey_x0z1 = g(x0, y,  z1)
        Ey_x1z0 = g(x1, y,  z0)
        Ey_x1z1 = g(x1, y,  z1)

        # edges parallel to x (vary u): (y,z) at corners of yz
        Ex_y0z0 = g(x,  y0, z0)
        Ex_y0z1 = g(x,  y0, z1)
        Ex_y1z0 = g(x,  y1, z0)
        Ex_y1z1 = g(x,  y1, z1)

        # --- Corner values ---
        P000 = g(x0, y0, z0); P001 = g(x0, y0, z1)
        P010 = g(x0, y1, z0); P011 = g(x0, y1, z1)
        P100 = g(x1, y0, z0); P101 = g(x1, y0, z1)
        P110 = g(x1, y1, z0); P111 = g(x1, y1, z1)

        # Inclusion–exclusion:
        # + blended faces
        val = (1 - u) * Fx0 + u * Fx1 \
            + (1 - v) * Fy0 + v * Fy1 \
            + (1 - w) * Fz0 + w * Fz1

        # - blended edges (each edge was added twice via faces)
        val -= (1 - u) * (1 - v) * Ez_x0y0 + (1 - u) * v * Ez_x0y1 + u * (1 - v) * Ez_x1y0 + u * v * Ez_x1y1
        val -= (1 - u) * (1 - w) * Ey_x0z0 + (1 - u) * w * Ey_x0z1 + u * (1 - w) * Ey_x1z0 + u * w * Ey_x1z1
        val -= (1 - v) * (1 - w) * Ex_y0z0 + (1 - v) * w * Ex_y0z1 + v * (1 - w) * Ex_y1z0 + v * w * Ex_y1z1

        # + blended corners (each corner was subtracted too many times)
        val += (1 - u) * (1 - v) * (1 - w) * P000 \
             + (1 - u) * (1 - v) * w       * P001 \
             + (1 - u) * v       * (1 - w) * P010 \
             + (1 - u) * v       * w       * P011 \
             + u       * (1 - v) * (1 - w) * P100 \
             + u       * (1 - v) * w       * P101 \
             + u       * v       * (1 - w) * P110 \
             + u       * v       * w       * P111

        return val

    return phi


def check_faces(phi, g, x0,x1,y0,y1,z0,z1, n=5, atol=1e-12):
    ys = np.linspace(y0,y1,n)
    zs = np.linspace(z0,z1,n)
    xs = np.linspace(x0,x1,n)

    # x-faces
    X = x0; Y,Z = np.meshgrid(ys,zs, indexing="ij")
    err_x0 = np.max(np.abs(phi(X,Y,Z) - g(X,Y,Z)))
    X = x1
    err_x1 = np.max(np.abs(phi(X,Y,Z) - g(X,Y,Z)))

    # y-faces
    Y = y0; X,Z = np.meshgrid(xs,zs, indexing="ij")
    err_y0 = np.max(np.abs(phi(X,Y,Z) - g(X,Y,Z)))
    Y = y1
    err_y1 = np.max(np.abs(phi(X,Y,Z) - g(X,Y,Z)))

    # z-faces
    Z = z0; X,Y = np.meshgrid(xs,ys, indexing="ij")
    err_z0 = np.max(np.abs(phi(X,Y,Z) - g(X,Y,Z)))
    Z = z1
    err_z1 = np.max(np.abs(phi(X,Y,Z) - g(X,Y,Z)))

    return dict(x0=err_x0, x1=err_x1, y0=err_y0, y1=err_y1, z0=err_z0, z1=err_z1)



def laplace_stencil_1d(order=2):
    # Construct the 1D Laplacian operator stencil
    
    if order == 2:
        data = np.zeros((3,1))
        data[0, :] = 1
        data[1, :] = -2
        data[2, :] = 1
        offsets = [-1, 0, 1]
    elif order == 4:
        data = np.zeros((5,1))
        data[0, :] = -1 / 12
        data[1, :] = 16 / 12
        data[2, :] = -30 / 12
        data[3, :] = 16 / 12
        data[4, :] = -1 / 12
        offsets = [-2, -1, 0, 1, 2]
    elif order == 6:
        data = np.zeros((7,1))
        data[0, :] = 1 / 90
        data[1, :] = -3 / 20
        data[2, :] = 3 / 2
        data[3, :] = -49 / 18
        data[4, :] = 3 / 2
        data[5, :] = -3 / 20
        data[6, :] = 1 / 90
        offsets = [-3, -2, -1, 0, 1, 2, 3]
    else:
        raise ValueError("Invalid order of FDM.")
    
    return data, offsets   

    

def fdm_laplacian_1d(x_min, x_max, n_inner, order=2):
    """Construct a 1D discretization of the Laplacian operator, using 2, 4 or 6 order FDM, and n_inner inner grid points.
    
    Parameters
    ----------
    x_min : float
        The left boundary value.
    x_max : float
        The right boundary value.
    n_inner : int
        The number of inner grid points.
    order : int, optional
        The order of the FDM. The default is 2.

    Returns
    -------
    scipy.sparse.csr_matrix
        The 1D Laplacian operator.
    numpy.ndarray
        The grid points, including end points.
    """

    # # Grid spacing
    # dx = (x_max - x_min) / (n_inner + 1)

    # Grid points
    x = np.linspace(x_min, x_max, n_inner + 2)
    dx = x[1] - x[0]

    # Construct the 1D Laplacian operator
    data, offsets = laplace_stencil_1d(order=order)
    data = np.repeat(data, n_inner+2, axis=1)
    
    # Construct CSR matrix    
    L = spdiags(data, offsets, n_inner+2, n_inner+2) / dx**2

    return L, x



class DSTPoissonSolver3D:
    """ Class for fast poisson solves using cartesian coordinates,
    and FFTs. Dirichlet boundary conditions are used."""
    
    def __init__(self, x0, x1, y0, y1, z0, z1, nx, ny, nz):
        r""" Initialize the FFTPoissonSolver3D
        The laplace operator is separable in x, y, and z directions:
        $$
            \nabla^2 = L_x \otimes I_y \otimes I_z + I_x \otimes L_y \otimes I_z + I_x \otimes I_y \otimes L_z
        $$
        where $L_x$, $L_y$, and $L_x$ are the 1D laplace components in x, y, and z directions respectively,
        and $I_x$, $I_y$, and $I_z$ are identity matrices of appropriate sizes.
        
        We will solve
        $$
            -\nabla^2 V(\mathbf{r}) = 4 \pi \rho(\mathbf{r})
        $$
        wtih Dirichlet boundary conditions
        $$
            V(\mathbf{r}) = g \quad \text{on } \partial \Omega
        $$
        
        We do this by first finding a function $V_0$ that satisfies the boundary conditions,
        and then solving for the correction $V_1$ with homogenous Dirichlet BCs:
        $$
            -\nabla^2 V_1(\mathbf{r}) = 4 \pi \rho(\mathbf{r}) + \nabla^2 V_0(\mathbf{r}) \quad \text{in } \Omega
        $$
        $$
            V_1(\mathbf{r}) = 0 \quad \text{on } \partial \Omega
        $$
        Then the total potential is given by
        $$
            V(\mathbf{r}) = V_0(\mathbf{r}) + V_1(\mathbf{r})
        $$
        We find $V_0$ using trilinear interpolation (Gordon-Hall).
        Params:
        x0,x1,y0,y1,z0,z1 : float
            Box limits.
        nx, ny, nz : int
            Number of grid points in each direction, **excluding** boundaries.
        """

        assert x0 < x1, "x0 must be less than x1"
        assert y0 < y1, "y0 must be less than y1"
        assert z0 < z1, "z0 must be less than z1"
        assert nx > 0, "nx must be positive"
        assert ny > 0, "ny must be positive"
        assert nz > 0, "nz must be positive"
        
        self.x0 = x0
        self.x1 = x1
        self.y0 = y0
        self.y1 = y1
        self.z0 = z0
        self.z1 = z1
        self.nx = nx
        self.ny = ny
        self.nz = nz
        
        
        # Grid points
        self.x = np.linspace(x0, x1, nx+2)
        self.y = np.linspace(y0, y1, ny+2)
        self.z = np.linspace(z0, z1, nz+2)
    
        # eigenvalues for 1d laplacians
        # eigenfunctions are sin(pi*k*x/L), where k=1,2,...,n and L is the box length
        Lx = x1 - x0
        Ly = y1 - y0
        Lz = z1 - z0
        self.omega_x = (np.pi * np.arange(1, nx+1) / Lx)
        self.omega_y = (np.pi * np.arange(1, ny+1) / Ly)
        self.omega_z = (np.pi * np.arange(1, nz+1) / Lz)
        self.lambda_x = -self.omega_x**2
        self.lambda_y = -self.omega_y**2
        self.lambda_z = -self.omega_z**2
        
        self.Laplacian_diag = np.add.outer(
            np.add.outer(self.lambda_x, self.lambda_y),
            self.lambda_z
        )
        self.Laplacian_inverse_diag = 1.0 / self.Laplacian_diag
        
        
    def solve(self, rho, g: callable):
        r""" Solve the Poisson equation for a given charge density rho.
        
        $$
            -\nabla^2 V(\mathbf{r}) = 4 \pi \rho(\mathbf{r})  
        $$
        with Dirichlet boundary conditions
        $$
            V(\mathbf{r}) = g \quad \text{on } \partial \Omega
        $$
        
        Params:
            rho : np.ndarray
                3D array of shape (nx, ny, nz) representing the charge density.
            g : callable
                Boundary conditions callable: g(x, y, z) -> potential at that point.
                It should be valid on the boundary faces (and thus on edges/corners

        Returns:
            V : np.ndarray
                3D array of shape (nx+2, ny+2, nz+2) representing the potential,
                including boundary points.
        """
        
        assert(rho.shape == (self.nx, self.ny, self.nz)), "rho must have shape (nx, ny, nz)"
        dtype = rho.dtype
        # Step 1: Find V0 that satisfies boundary conditions
        V0_func = trilinear_interpolation(g, self.x0, self.x1, self.y0, self.y1, self.z0, self.z1)
        Xb, Yb, Zb = np.meshgrid(self.x, self.y, self.z, indexing='ij')
        V0_full = V0_func(Xb, Yb, Zb).astype(dtype)
        
        # check_faces_result = check_faces(V0_func, g, self.x0, self.x1, self.y0, self.y1, self.z0, self.z1, n=5, atol=1e-10)
        # for face, err in check_faces_result.items():
        #     assert err < 1e-10, f"Boundary condition check failed on face {face} with error {err}"
        
        # Compute Laplacian of V0 inside the domain
        V0_inner = V0_full[1:-1, 1:-1, 1:-1]
        dst3 = lambda f: dst(dst(dst(f, type=1, axis=0), type=1, axis=1), type=1, axis=2)
        idst3 = lambda F: idst(idst(idst(F, type=1, axis=0), type=1, axis=1), type=1, axis=2) / (2*(self.nx+1)) / (2*(self.ny+1)) / (2*(self.nz+1))
        
        #Laplace_V0 = idst3(self.Laplacian_diag * dst3(V0_inner))
        # Apply FDM laplacian to V0_full
        Laplace_V0 = np.zeros_like(rho, dtype=dtype)
        Laplace_V0 += (V0_full[2:, 1:-1, 1:-1] - 2 * V0_inner + V0_full[0:-2, 1:-1, 1:-1]) / ((self.x[1] - self.x[0])**2)
        Laplace_V0 += (V0_full[1:-1, 2:, 1:-1] - 2 * V0_inner + V0_full[1:-1, 0:-2, 1:-1]) / ((self.y[1] - self.y[0])**2)
        Laplace_V0 += (V0_full[1:-1, 1:-1, 2:] - 2 * V0_inner + V0_full[1:-1, 1:-1, 0:-2]) / ((self.z[1] - self.z[0])**2)
        
        
        # Step 2: Solve for V1 with homogenous Dirichlet BCs
        b = 4 * np.pi * rho + Laplace_V0
        V1 = -idst3(self.Laplacian_inverse_diag * dst3(b))
        V = V0_full
        V[1:-1, 1:-1, 1:-1] += V1
        return V
    
        

    

class FastPoissonSolver3D:
    """ Class for fast poisson solves using cartesian coordinates,
    and generic 1d laplace components. Dirichlet boundary conditions are used."""
    
    def __init__(self, Lx, Ly, Lz):
        r""" Initialize the FastPoissonSolver3D with given laplace components.
        The laplace operator is assumed to be separable in x, y, and z directions:
        $$
            \nabla^2 = L_x \otimes I_y \otimes I_z + I_x \otimes L_y \otimes I_z + I_x \otimes I_y \otimes L_z
        $$
        where $L_x$, $L_y$, and $L_x$ are the 1D laplace components in x, y, and z directions respectively,
        and $I_x$, $I_y$, and $I_z$ are identity matrices of appropriate sizes.
        
        The $L_x$, $L_y$, and $L_z$ matrices should be square and real-valued.
        Hermiticity is checked and used to optimize the eigen decomposition.
 
        The $L_x$, $L_y$, and $L_z$ matrices are expected to be provided with Dirichlet boundary conditions,
        meaning that the first and last rows/columns correspond to boundary points.       
        
        
        """
        assert Lx.shape[0] == Lx.shape[1], "Lx must be square"
        assert Ly.shape[0] == Ly.shape[1], "Ly must be square"
        assert Lz.shape[0] == Lz.shape[1], "Lz must be square"
        
        assert Lx.dtype == np.float64, "Lx must be real"
        assert Ly.dtype == np.float64, "Ly must be real"
        assert Lz.dtype == np.float64, "Lz must be real"
        
        # Store laplace components
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.Lx_inner = Lx[1:-1, 1:-1]
        self.Ly_inner = Ly[1:-1, 1:-1]
        self.Lz_inner = Lz[1:-1, 1:-1]
        
        # Dimensions
        self.nx = Lx.shape[0]
        self.ny = Ly.shape[0]
        self.nz = Lz.shape[0]
        
        # Overall shape
        self.shape = (self.nx, self.ny, self.nz)
    
        # Check for hermiticity
        Lx_herm = np.allclose(self.Lx_inner, self.Lx_inner.conj().T)
        Ly_herm = np.allclose(self.Ly_inner, self.Ly_inner.conj().T)
        Lz_herm = np.allclose(self.Lz_inner, self.Lz_inner.conj().T)
        if Lx_herm and Ly_herm and Lz_herm:
            self.is_hermitian = True
        else:
            self.is_hermitian = False
        
        # Precompute eigenvalues and eigenvectors for each dimension.
        # These are used in the solve step.
        if self.is_hermitian:
            print("Laplace components are Hermitian. Using eigh for eigen decomposition.")
            self.omega_x, self.U_x = np.linalg.eigh(self.Lx_inner)
            self.omega_y, self.U_y = np.linalg.eigh(self.Ly_inner)
            self.omega_z, self.U_z = np.linalg.eigh(self.Lz_inner)
            self.U_x_inv = self.U_x.conj().T
            self.U_y_inv = self.U_y.conj().T
            self.U_z_inv = self.U_z.conj().T
        else:
            raise NotImplementedError("Non-Hermitian laplace components are not implemented yet.")
            # print("Laplace components are non-Hermitian. Using eig for eigen decomposition.")
            # self.omega_x, self.U_x = np.linalg.eig(self.Lx_inner)
            # self.omega_y, self.U_y = np.linalg.eig(self.Ly_inner)
            # self.omega_z, self.U_z = np.linalg.eig(self.Lz_inner)
            # self.U_x_inv = np.linalg.inv(self.U_x)
            # self.U_y_inv = np.linalg.inv(self.U_y)
            # self.U_z_inv = np.linalg.inv(self.U_z)
            
        # Compute diagonal representation of the inverse of the Laplace operator
        # $$
        #     \nabla^2 = \sum_{i,j,k} (\omega_x[i] + \omega_y[j] + \omega_z[k]) |i,j,k\rangle \langle i,j,k|
        # $$
        
        self.Laplacian_inverse_diag = 1.0 / np.add.outer(
            np.add.outer(self.omega_x, self.omega_y),
            self.omega_z
        )
        
        temp = np.zeros((self.nx-2, self.ny-2, self.nz-2))
        for i in range(self.nx-2):
            for j in range(self.ny-2):
                for k in range(self.nz-2):
                    omega_tot = self.omega_x[i] + self.omega_y[j] + self.omega_z[k]
                    a = 1/omega_tot
                    temp[i, j, k] = a
     
        
        assert np.allclose(self.Laplacian_inverse_diag, temp), "Laplacian inverse diag computation mismatch"
        
        print("FastPoissonSolver3D initialized.")
        
            
            
    def solve(self, rho, bc: callable = None):
        r""" Solve the Poisson equation for a given charge density rho.
        
        $$
            -\nabla^2 V(\mathbf{r}) = 4 \pi \rho(\mathbf{r})
        $$
        where :math:`\nabla^2` is discretized using the provided laplace components.
        $$
            \nabla^2 = L_x \otimes I_y \otimes I_z + I_x \otimes L_y \otimes I_z + I_x \otimes I_y \otimes L_z
        $$
        
        
        
        
        Parameters:
            rho : np.ndarray
                3D array of shape (nx-2, ny-2, nz-2) representing the charge density.
            bc : optional
                Boundary conditions. If not provided, homogenous Dirichlet BCs are assumed.
                If provided, it is assume that it is a callable that takes (i, j, k) indices and returns the boundary value at that point.
        """
        
        assert(rho.shape == (self.nx-2, self.ny-2, self.nz-2)), "rho must have shape (nx-2, ny-2, nz-2)"
        dtype = rho.dtype
        
        # Prepare the right-hand side
        b = -4 * np.pi * rho
        
        # Apply boundary conditions if provided
        if bc is not None:
            raise NotImplementedError("Non-homogenous boundary conditions are not implemented yet.")
        
        # Transform to eigenbasis
        b_tilde = np.einsum('ijk,ai,bj,ck->abc', b, self.U_x_inv, self.U_y_inv, self.U_z_inv)
        # Solve in eigenbasis
        V_tilde = self.Laplacian_inverse_diag * b_tilde
        # Transform back to real space
        V_inner = np.einsum('abc,ia,jb,kc->ijk', V_tilde, self.U_x, self.U_y, self.U_z)
        
        # Prepare full potential array with boundaries
        V = np.zeros(self.shape, dtype=dtype)
        V[1:-1, 1:-1, 1:-1] = V_inner
        return V




if __name__ == "__main__":
    from scipy.special import erf
    
    # Set finite difference laplace operator in 1D
    # For this example, we cannot have a grid point at the origin
    #Lx, x = fdm_laplacian_1d(-15.0, 15.0, 40, order=4)
    #Ly, y = fdm_laplacian_1d(-15.0, 15.0, 40, order=4)
    #Lz, z = fdm_laplacian_1d(-15.0, 15.0, 40, order=4)
    
    # Set up fast poisson solver
    nx, ny, nz = 50, 50, 50
    L = 10
    x0, x1 = -L, L
    y0, y1 = -L, L
    z0, z1 = -L, L
    x = np.linspace(x0, x1, nx+2)
    y = np.linspace(y0, y1, ny+2)
    z = np.linspace(z0, z1, nz+2)
    poisson_solver = DSTPoissonSolver3D(x0, x1, y0, y1, z0, z1, nx, ny, nz)

    alpha = 1.0
    def rho_analytic_fun(x,y,z):
        return np.exp(-alpha * (x**2 + y**2 + z**2))
    
    def V_analytic_fun(x, y, z):
        R = np.sqrt(x*x + y*y + z*z)
        pref = (np.pi / alpha)**1.5
        out = np.empty_like(R, dtype=float)
        mask = (R > 0)
        out[mask] = pref * (erf(np.sqrt(alpha)*R[mask]) / R[mask])
        out[~mask] = pref * (2*np.sqrt(alpha)/np.sqrt(np.pi))  # limit erf(aR)/R -> 2a/sqrt(pi)
        return out
    
    # Define a test charge density (Gaussian)
    X, Y, Z = np.meshgrid(x[1:-1], y[1:-1], z[1:-1], indexing='ij')
    rho = rho_analytic_fun(X, Y, Z)
    # Solve for potential
    V = poisson_solver.solve(rho, g=V_analytic_fun)
#    V = poisson_solver.solve(rho, g=lambda x,y,z: 0.0)
    
    # analytic solution for comparison
    
    V_analytic = V_analytic_fun(X, Y, Z)

    error = np.linalg.norm(V[1:-1, 1:-1, 1:-1] - V_analytic) / np.linalg.norm(V_analytic)
    print(f"Relative error in potential: {error:.2e}")
    
    import matplotlib.pyplot as plt
    plt.figure()
    V_plot = V[1:-1, 1:-1, 1:-1][:, V.shape[1]//2, V.shape[2]//2]
    V_analytic_plot = V_analytic[:, V.shape[1]//2, V.shape[2]//2]
    rho_plot = rho[:, V.shape[1]//2, V.shape[2]//2]
    
    #plt.plot(r_plot, V_plot, label='Numerical')
    plt.plot(x[1:-1], V_analytic_plot, label='Analytic')
    plt.plot(x[1:-1], V_plot, label='Numerical', linestyle='dashed')
    plt.plot(x[1:-1], rho_plot, label='Charge Density')
    plt.xlabel('r')
    plt.ylabel('V(r)')
    plt.legend()
    plt.title('Poisson Solver: Numerical vs Analytic Potential')
    plt.show()
    
    

    
