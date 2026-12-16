import argparse
from src.app.convergence_app import ConvergenceApplication
from src.problem.fractional_problem import FractionalProblemConfig


def main():
    p = argparse.ArgumentParser(description="3D extension FEM for a 2D spectral fractional Laplacian")
    p.add_argument("--s",type=float,default=.75)
    p.add_argument("--sizes",type=int,nargs="+",default=[8,16,32])
    p.add_argument("--lengths",type=float,nargs=2,default=[1.,1.],metavar=("L1","L2"))
    p.add_argument("--height",type=float,default=5.)
    p.add_argument("--grading",type=float,default=None)
    p.add_argument("--modes",type=int,nargs=2,default=[1,1])
    p.add_argument("--output",default="results")
    p.add_argument("--show",action="store_true",help="Open interactive Matplotlib windows")
    p.add_argument("--no-plots",action="store_true")
    p.add_argument("--no-vtu",action="store_true")
    args = p.parse_args()
    try:
        c = FractionalProblemConfig(s=args.s,L1=args.lengths[0],L2=args.lengths[1],
            Y=args.height,gamma_mesh=args.grading,mesh_sizes=tuple(args.sizes),modes=tuple(args.modes))
    except ValueError as exc:
        p.error(str(exc))
    ConvergenceApplication(c).run(args.output,args.show,not args.no_plots,not args.no_vtu)


if __name__ == "__main__":
    main()
