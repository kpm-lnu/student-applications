from pathlib import Path
import numpy as np


class PlotterService:
    @staticmethod
    def plot(solution, problem, rows, output, show=False):
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        output = Path(output)
        mesh = solution.mesh
        x1, x2 = mesh.base_vertices.T
        tri = mtri.Triangulation(x1,x2,mesh.triangles)
        fig = plt.figure(figsize=(12,5))
        ax = fig.add_subplot(121,projection="3d")
        surf = ax.plot_trisurf(tri,solution.trace,cmap="viridis",linewidth=0)
        ax.set(xlabel="x1",ylabel="x2",zlabel="u_h",title="FEM trace: U(x1, x2, 0)")
        fig.colorbar(surf,ax=ax,shrink=.6,pad=.12)
        ax = fig.add_subplot(122)
        if problem.has_exact:
            field = solution.trace-problem.exact_solution(x1,x2)
            title, cmap = "Nodal error: u_h - u", "coolwarm"
        else:
            field, title, cmap = solution.trace, "FEM trace", "viridis"
        surf = ax.tripcolor(tri,field,shading="gouraud",cmap=cmap)
        ax.set(xlabel="x1",ylabel="x2",title=title,aspect="equal")
        fig.colorbar(surf,ax=ax,shrink=.8)
        fig.tight_layout(); fig.savefig(output/"trace.png",dpi=170,bbox_inches="tight")

        fig, axes = plt.subplots(1,2,figsize=(12,5))
        U = solution.values.reshape(len(mesh.y),mesh.n2+1,mesh.n1+1)
        j = mesh.n2//2
        cut = U[:,j,:] if mesh.n2%2 == 0 else (U[:,j,:]+U[:,j+1,:])/2
        X,Y = np.meshgrid(np.linspace(0,problem.config.L1,mesh.n1+1),mesh.y)
        surf = axes[0].pcolormesh(X,Y,cut,shading="gouraud",cmap="viridis")
        axes[0].set(xlabel="x1",ylabel="y (extension)",title="U at x2 = L2/2")
        fig.colorbar(surf,ax=axes[0])
        axes[1].plot(X.T,Y.T,color="steelblue",lw=.5)
        axes[1].plot(X,Y,color="steelblue",lw=.5)
        axes[1].set(xlabel="x1",ylabel="y (extension)",title="Graded mesh: vertical section")
        fig.tight_layout(); fig.savefig(output/"extension.png",dpi=170,bbox_inches="tight")

        if rows[0]["l2_error"] is not None:
            fig, ax = plt.subplots(figsize=(7,5))
            h = np.array([r["h"] for r in rows])
            l2 = np.array([r["l2_error"] for r in rows])
            h1 = np.array([r["h1_error"] for r in rows])
            ax.loglog(h,l2,"o-",label="L2 trace error")
            ax.loglog(h,h1,"s-",label="H1 trace error (full norm)")
            ax.loglog(h,l2[-1]*(h/h[-1])**2,"--",label="Reference h^2")
            ax.loglog(h,h1[-1]*(h/h[-1]),"--",label="Reference h")
            ax.set(xlabel="h (maximum base triangle diameter)",ylabel="Error",title="Trace convergence")
            ax.grid(True,which="both",alpha=.3); ax.legend()
            fig.tight_layout(); fig.savefig(output/"convergence.png",dpi=170,bbox_inches="tight")
        if show:
            plt.show()
        plt.close("all")


def export_vtu(solution, path):
    from xml.etree.ElementTree import Element, SubElement, ElementTree
    mesh = solution.mesh
    vertices, prisms = mesh.vertices, mesh.prisms
    root = Element("VTKFile",type="UnstructuredGrid",version="0.1",byte_order="LittleEndian")
    piece = SubElement(SubElement(root,"UnstructuredGrid"),"Piece",
                       NumberOfPoints=str(len(vertices)),NumberOfCells=str(len(prisms)))
    def array(parent,name,values,dtype="Float64",components=None):
        attrs = dict(type=dtype,Name=name,format="ascii")
        if components is not None:
            attrs["NumberOfComponents"] = str(components)
        el = SubElement(parent,"DataArray",**attrs)
        fmt = "%d" if dtype.startswith("Int") or dtype == "UInt8" else "%.16g"
        el.text = "\n" + " ".join(fmt % v for v in np.asarray(values).ravel()) + "\n"
    array(SubElement(piece,"Points"),"Points",vertices,components=3)
    cells = SubElement(piece,"Cells")
    array(cells,"connectivity",prisms,"Int64")
    array(cells,"offsets",6*np.arange(1,len(prisms)+1),"Int64")
    array(cells,"types",np.full(len(prisms),13),"UInt8")
    array(SubElement(piece,"PointData",Scalars="U"),"U",solution.values.ravel())
    ElementTree(root).write(path,encoding="utf-8",xml_declaration=True)
