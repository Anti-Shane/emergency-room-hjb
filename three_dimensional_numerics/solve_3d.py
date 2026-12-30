#!/usr/bin/env python3
"""Numerical HJB benchmark for the three-dimensional joint-survival problem.
Requires numpy, scipy, pyamg, matplotlib. Run with OPENBLAS_NUM_THREADS=1.
The PDE is on [0,L]^d with exact 2D benchmark or sub/super bounds on high faces.
Discrete drift uses central differences (monotone for h <= 1); results approximate, not certify,
the continuous boundary-value problems. See numerical_summary.txt for interpretation.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import bicgstab, LinearOperator
from scipy.interpolate import RegularGridInterpolator
import pyamg

OUT=Path(__file__).resolve().parent

def v2(a,b,budget=1.0):
 m=np.minimum(a,b)
 return -np.expm1(-2*budget*m)-2*budget*m*np.exp(-budget*(a+b))

def boundary(d,L,M,kind):
 x=np.linspace(0,L,M+1); coords=np.meshgrid(*([x]*d),indexing='ij')
 result=np.zeros((M+1,)*d)
 if d==2:
  val=v2(coords[0],coords[1]);
  for axis in range(d):
   ix=[slice(None)]*d;ix[axis]=-1;result[tuple(ix)]=val[tuple(ix)]
 elif d==3:
  for axis in range(d):
   ix=[slice(None)]*d;ix[axis]=-1; ix=tuple(ix)
   p,q=[j for j in range(3) if j!=axis]; a,b=coords[p][ix],coords[q][ix]
   if kind=='upper': face=v2(a,b)
   elif kind=='lower':
    face=np.zeros_like(a)
    for c in np.linspace(0,1,201):
     face=np.maximum(face,v2(a,b,1-c)*(-np.expm1(-2*c*L)))
   result[ix]=face
 for axis in range(d):
  ix=[slice(None)]*d;ix[axis]=0;result[tuple(ix)]=0
 return result

def solve(d,L,h,kind='upper'):
 start=time.time(); M=round(L/h); assert abs(M*h-L)<1e-10
 n=M-1; shape=(n,)*d; size=n**d; ij=np.indices(shape).reshape(d,-1); rows=np.arange(size); strides=np.array([n**(d-k-1) for k in range(d)])
 bd=boundary(d,L,M,kind); interior=tuple(slice(1,M) for _ in range(d))
 diffusion=1/(2*h*h); rr=[rows];cc=[rows];data=[np.full(size,2*d*diffusion)]; rhs0=np.zeros(size)
 neighbor_info={}
 for a in range(d):
  for sign in (-1,1):
   ok=(ij[a]+sign>=0)&(ij[a]+sign<n); nbr=rows[ok]+sign*strides[a]
   rr.append(rows[ok]);cc.append(nbr);data.append(np.full(len(nbr),-diffusion))
   edge=~ok; bcoords=[ij[k,edge]+1 for k in range(d)];bcoords[a]=np.full(edge.sum(),0 if sign<0 else M)
   rhs0[edge]+=diffusion*bd[tuple(bcoords)]
   bvec=np.zeros(size);bvec[edge]=bd[tuple(bcoords)];neighbor_info[(a,sign)]=(ok,bvec)
 base=sp.coo_matrix((np.concatenate(data),(np.concatenate(rr),np.concatenate(cc))),shape=(size,size)).tocsr()
 amg=pyamg.smoothed_aggregation_solver(base,symmetry='symmetric',max_coarse=30)
 pre=amg.aspreconditioner(cycle='V')
 # Start with the minimum-coordinate policy; tie-break by smallest index.
 policy=np.argmin(ij,axis=0); oldsol=None
 for it in range(30):
  rr=[];cc=[];data=[];rhs=rhs0.copy()
  for a in range(d):
   selected=(policy==a)
   for sign in (-1,1):
    ok,bvec=neighbor_info[(a,sign)];both=selected & ok
    rr.append(rows[both]);cc.append(rows[both]+sign*strides[a]);data.append(np.full(both.sum(),-sign/(2*h)))
    rhs+=selected*sign*bvec/(2*h)
  A=base+sp.coo_matrix((np.concatenate(data),(np.concatenate(rr),np.concatenate(cc))),shape=(size,size)).tocsr()
  sol,info=bicgstab(A,rhs,x0=oldsol,M=pre,rtol=2e-10,atol=1e-11,maxiter=500)
  if info!=0: raise RuntimeError(f'linear solve failed: {info}')
  full=bd.copy();full[interior]=sol.reshape(shape)
  shifts=[]
  for a in range(d):
   plus=[slice(1,M)]*d;minus=plus.copy();plus[a]=slice(2,M+1);minus[a]=slice(0,M-1);shifts.append((full[tuple(plus)].ravel()-full[tuple(minus)].ravel())/(2*h))
  grad=np.stack(shifts); new=np.argmax(grad,axis=0)
  chosen=grad[policy,rows];best=np.max(grad,axis=0); improvement=best-chosen
  change=improvement>1e-9
  print(f'd={d} L={L} h={h} {kind} iteration={it} changes={change.sum()} max_gain={improvement.max():.3g}',flush=True)
  oldsol=sol
  if not np.any(change): break
  policy=np.where(change,new,policy)
 else: raise RuntimeError('policy iteration did not converge')
 # physical residual and greedy policy comparison, permitting ties.
 grad=np.stack(shifts); hamiltonian=np.max(grad,axis=0); chosen=grad[policy,rows]
 residual=np.max(np.abs(base@sol-rhs0-hamiltonian))
 min_policy=np.argmin(ij,axis=0); min_gain=np.max(grad,axis=0)-grad[min_policy,rows]
 points=np.array([[.5,.5,.5],[1,1,1],[2,2,2],[3,3,3],[.5,1,2],[1,1,3],[1,2,3],[2,3,4]],dtype=float)[:,:d]
 unique=[]
 for p in points:
  if tuple(p) not in unique and np.all(p<L):unique.append(tuple(p))
 points=np.array(unique)
 interp=RegularGridInterpolator(tuple([np.linspace(0,L,M+1)]*d),full)
 vals=interp(points)
 print('FINISHED',d,L,h,kind,'seconds',round(time.time()-start,2),'residual',residual,'min_policy_gain',float(np.max(min_gain)),'violations>1e-7',int((min_gain>1e-7).sum()),flush=True)
 name=f'd{d}_L{L:g}_h{h:g}_{kind}'
 np.savez_compressed(OUT/(name+'.npz'),grid=full,points=points,values=vals,policy=policy.reshape(shape),residual=residual,min_policy_gain_max=min_gain.max(),min_policy_gain_count=(min_gain>1e-7).sum(),L=L,h=h,kind=kind,d=d)
 return full,points,vals

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dimension',type=int,default=3);ap.add_argument('--L',type=float,default=8);ap.add_argument('--h',type=float,default=.25);ap.add_argument('--kind',choices=['lower','upper','exact'],default='upper');a=ap.parse_args();solve(a.dimension,a.L,a.h,a.kind)
