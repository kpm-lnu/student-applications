import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import roots_jacobi
from numpy.polynomial.legendre import leggauss


def triangle_quadrature(order=5):
    q, w = leggauss(order)
    q, w = (q+1)/2, w/2
    r, t = np.meshgrid(q, q, indexing="ij")
    weights = (w[:, None]*w[None, :]*(1-r)).ravel()
    r, t = r.ravel(), t.ravel()
    phi = np.column_stack(((1-r)*(1-t), r, (1-r)*t))
    return phi, weights


def triangle_geometry(mesh):
    p = mesh.base_vertices[mesh.triangles]
    x, z = p[:, :, 0], p[:, :, 1]
    det = (x[:,1]-x[:,0])*(z[:,2]-z[:,0])-(x[:,2]-x[:,0])*(z[:,1]-z[:,0])
    if np.any(det <= 0):
        raise ValueError("Base triangles must be nondegenerate and counterclockwise")
    gradients = np.stack((np.stack((z[:,1]-z[:,2], z[:,2]-z[:,0], z[:,0]-z[:,1]),axis=1),
                          np.stack((x[:,2]-x[:,1], x[:,0]-x[:,2], x[:,1]-x[:,0]),axis=1)),axis=-1)/det[:,None,None]
    return p, det, gradients


def assemble_base(mesh, source):
    p, det, gradients = triangle_geometry(mesh)
    local_k = det[:,None,None]/2 * np.einsum("tik,tjk->tij", gradients, gradients)
    local_m = det[:,None,None]/24 * (np.ones((3,3))+np.eye(3))
    rows = np.repeat(mesh.triangles, 3, axis=1).ravel()
    cols = np.tile(mesh.triangles, (1,3)).ravel()
    shape = (len(mesh.base_vertices),)*2
    K = coo_matrix((local_k.ravel(), (rows,cols)), shape=shape).tocsr()
    M = coo_matrix((local_m.ravel(), (rows,cols)), shape=shape).tocsr()
    phi, weights = triangle_quadrature()
    points = np.einsum("qi,tic->tqc", phi, p)
    f = np.broadcast_to(source(points[:,:,0], points[:,:,1]), points.shape[:2])
    if not np.all(np.isfinite(f)):
        raise ValueError("Source returned non-finite values")
    local_b = det[:,None]*np.einsum("q,tq,qi->ti", weights, f, phi)
    b = np.zeros(len(mesh.base_vertices))
    np.add.at(b, mesh.triangles.ravel(), local_b.ravel())
    return K, M, b


def assemble_vertical(y, alpha, order=16):
    if not -1 < alpha < 1:
        raise ValueError("alpha must be between -1 and 1")
    rows, cols, kvals, mvals = [], [], [], []
    q, w = leggauss(order)
    t_regular, w_regular = (q+1)/2, w/2
    for j, (a,b) in enumerate(zip(y[:-1],y[1:])):
        h = b-a
        if j == 0:
            qj, wj = roots_jacobi(3, 0, alpha)
            t = (qj+1)/2
            weighted = wj * h**(alpha+1) / 2**(alpha+1)
        else:
            t = t_regular
            weighted = w_regular*h*(a+h*t)**alpha
        phi = np.column_stack((1-t,t))
        mass = np.einsum("q,qi,qj->ij", weighted, phi, phi)
        integral = (b**(alpha+1)/(alpha+1) if a == 0 else
                    a**(alpha+1)*np.expm1((alpha+1)*np.log1p(h/a))/(alpha+1))
        stiff = integral/h**2 * np.array([[1.,-1.],[-1.,1.]])
        for r in range(2):
            for c in range(2):
                rows.append(j+r); cols.append(j+c)
                kvals.append(stiff[r,c]); mvals.append(mass[r,c])
    shape = (len(y),len(y))
    return (coo_matrix((kvals,(rows,cols)),shape=shape).tocsr(),
            coo_matrix((mvals,(rows,cols)),shape=shape).tocsr())
