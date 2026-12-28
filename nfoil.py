#-------------------------------------------------------------------------------
# nfoil.py: a Numba-accelerated class and methods for subsonic airfoil analysis
#
# Original work Copyright (C) 2023 Krzysztof J. Fidkowski
# Modified work Copyright (C) 2026 Cayetano Martínez-Muriel
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#-------------------------------------------------------------------------------

import copy
import os
from math import atan2, exp, log, pi, sqrt, tanh
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from matplotlib import gridspec
from numba import njit

__version__ = '2.0.0'

# Written at the top of every text file that NFoil exports
CREDIT = ('Extracted with NFoil %s, by Cayetano Martínez-Muriel' % __version__,
          'If you use these data, please cite:',
          'Martínez-Muriel, C. NFoil (2026), GitHub repository, https://github.com/cayetanomarmur/NFoil')


def credit(mark='#'):
    """Authorship and citation of NFoil, as comment lines for a text file."""
    return ''.join('%s %s\n' % (mark, l) for l in CREDIT)


# The systems solved here are small: BLAS threads only slow them down
try:
    from threadpoolctl import ThreadpoolController
    _blas = ThreadpoolController()
    def blas_limit(): return _blas.limit(limits=1, user_api='blas')
except ImportError:
    from contextlib import nullcontext as blas_limit


#===============================================================================
# KERNELS: compiled, allocation-free functions
#
#   closures    : blvar, amp_rate          (boundary-layer correlations)
#   residuals   : bldif, transition, assemble
#   marching    : march                    (direct/inverse start-up, mixed-mode sweep)
#   coupling    : eliminate                (BL elimination -> N x N dense system)
#   panels      : inviscid influence coefficients
#
# The boundary-layer correlations are those of mfoil/NFoil (P[BLM]=0) or, where
# the two differ, those of XFOIL 6.99 (P[BLM]=1).
#
# State vector at a node: U = [theta, delta*, sa, ue], where sa is the
# amplification factor n (laminar) or sqrt(ctau) (turbulent).
#===============================================================================

OPTS = dict(cache=True, nogil=True, error_model='numpy', fastmath={'contract', 'nsz', 'arcp'})
jit = njit(**OPTS)
# The largest kernels have their argument types fixed.  Otherwise Numba compiles them again for each
# combination of constant True, False or integer arguments, which doubles the compilation time
_v, _m = 'f8[::1]', 'f8[:,::1]'

# parameter vector indices
VINF, MU0, RHO0, H0, TSRAT, GAM, KTL, MINF, SLAGK, DLR, CUQ, NCRIT, CTAUC, CTAUE, \
    GA, GB, GC, BLM, KLM, XCT = range(20)
NP = 20

# secondary-variable indices (rows of V); columns are value, d/dth, d/dds, d/dsa, d/due
HK, RET, HS, CF, CDI, US, CTEQ, DE, M2, HSS, H, UK = range(12)
NV = 12

LN10 = 2.302585092994046
HKW = 1.00005   # lower limit of Hk in the wake


# ============ CLOSURES ==============

@jit
def cf_lam(Hk, Ret):
    if Hk < 5.5:
        t = (5.5-Hk)**3/(Hk+1)
        n = .0727*t - .07
        n_Hk = -.0727*(3*(5.5-Hk)**2/(Hk+1) + t/(Hk+1))
    else:
        t = 1-1./(Hk-4.5)
        n = .015*t*t - .07
        n_Hk = .03*t/(Hk-4.5)**2
    cf = n/Ret
    return cf, n_Hk/Ret, -cf/Ret


@jit
def cf_turb(Hk, Ret, Ms, gam, blm):
    # Coles skin friction; returns cf and d/dHk, d/dRet, d/dM2
    g = 0.5*(gam-1)
    Fc = sqrt(1+g*Ms); Fc_M = 0.5*g/Fc
    aa = -1.33*Hk; aa_Hk = -1.33
    if blm == 1.:
        if aa < -20.: aa, aa_Hk = -20., 0.
    elif aa < -17.:
        e = 3*exp((aa+17.)/3.)
        aa = -20.+e; aa_Hk *= e/3.
    bb = log(Ret/Fc); bb_R = 1/Ret; bb_M = -Fc_M/Fc
    if bb < 3.: bb, bb_R, bb_M = 3., 0., 0.
    bl = bb/LN10; cc = -1.74-0.31*Hk
    th = tanh(4.0-Hk/0.875)
    c0 = 0.3*exp(aa)*bl**cc
    cf = (c0 + 1.1e-4*(th-1))/Fc
    cf_Hk = (c0*(aa_Hk - 0.31*log(bl)) - 1.1e-4*(1-th*th)/0.875)/Fc
    t = c0*cc/bb/Fc
    return cf, cf_Hk, t*bb_R, t*bb_M - cf/Fc*Fc_M


@jit
def Hs_lam(Hk):
    a = Hk-4.35
    if Hk < 4.35:
        n = 0.0111*a**2 - 0.0278*a**3
        Hs = n/(Hk+1) + 1.528 - 0.0002*(a*Hk)**2
        Hs_Hk = (0.0222*a - 0.0834*a**2)/(Hk+1) - n/(Hk+1)**2 - 0.0004*a*Hk*(Hk+a)
    else:
        Hs = 0.015*a**2/Hk + 1.528
        Hs_Hk = 0.03*a/Hk - 0.015*a**2/Hk**2
    return Hs, Hs_Hk


@jit
def Hs_turb(Hk, Ret, Ms):
    Hsmin, dHsinf = 1.5, 0.015
    if Ret > 400.: Ho, Ho_R = 3.+400./Ret, -400./Ret**2
    else: Ho, Ho_R = 4., 0.
    if Ret > 200.: Rb, Rb_R = Ret, 1.
    else: Rb, Rb_R = 200., 0.
    if Hk < Ho:
        Hr = (Ho-Hk)/(Ho-1); Hr_Hk = -1/(Ho-1); Hr_R = (1-Hr)/(Ho-1)*Ho_R
        c = 2-Hsmin-4./Rb; f = 1.5/(Hk+0.5)
        Hs = c*Hr**2*f + Hsmin + 4./Rb
        Hs_Hk = -c*Hr**2*f/(Hk+0.5) + 2*c*Hr*f*Hr_Hk
        Hs_R = 2*c*Hr*f*Hr_R + (Hr**2*f-1)*4./Rb**2*Rb_R
    else:
        lr = log(Rb); lr_R = Rb_R/Rb
        d = Hk-Ho; a = d+4./lr; a_R = -Ho_R-4./lr**2*lr_R
        b = 0.007*lr/a**2 + dHsinf/Hk
        b_Hk = -0.014*lr/a**3 - dHsinf/Hk**2
        b_R = 0.007*lr_R/a**2 - 0.014*lr/a**3*a_R
        Hs = Hsmin + 4./Rb + d*d*b
        Hs_Hk = 2*d*b + d*d*b_Hk
        Hs_R = -4./Rb**2*Rb_R - 2*d*b*Ho_R + d*d*b_R
    den = 1+0.014*Ms
    Hs = (Hs+0.028*Ms)/den
    return Hs, Hs_Hk/den, Hs_R/den, (0.028-0.014*Hs)/den


@jit
def cDi_lam(Hk, Ret):
    if Hk < 4.:
        t = (4.-Hk)**4.5
        n = .00205*t*(4.-Hk) + .207; n_Hk = -.00205*5.5*t
    else:
        a = Hk-4.; d = 1+.02*a*a
        n = -.0016*a*a/d + .207; n_Hk = -.0032*a/(d*d)
    c = n/Ret
    return c, n_Hk/Ret, -c/Ret


@njit(f'none({_m},f8,f8,f8,b1,{_v})', **OPTS)
def kinematics(V, th, ds, ue, wake, P):
    # sets uk, M2, H, Hk, Ret rows of V.  ds excludes the wake gap
    for r in (UK, M2, H, HK, RET):
        for k in range(5): V[r, k] = 0.
    Vinf = P[VINF]
    h = ds/th
    V[H, 0] = h; V[H, 1] = -h/th; V[H, 2] = 1/th
    if P[MINF] > 0.:
        l = P[KTL]; g1 = P[GAM]-1
        den = 1-l*(ue/Vinf)**2; den_u = -2*l*ue/Vinf**2
        uk = ue*(1-l)/den; uk_u = (1-l)/den - uk/den*den_u
        c2 = g1*(P[H0]-0.5*uk*uk)
        Ms = uk*uk/c2; Ms_u = (2*uk/c2 + Ms/c2*g1*uk)*uk_u
        dk = 1+0.113*Ms
        Hk = (h-0.29*Ms)/dk; Hk_H = 1/dk
        V[HK, 4] = (-0.29-0.113*Hk)/dk*Ms_u
        Tr = 1-0.5*uk*uk/P[H0]; Tr_u = -uk/P[H0]*uk_u
        Ts = P[TSRAT]
        f = Tr**1.5*(1+Ts)/(Tr+Ts); f_u = (1.5*f/Tr-f/(Tr+Ts))*Tr_u
        dr = 1+0.5*g1*Ms
        rho = P[RHO0]/dr**(1/g1); rho_u = -rho/dr*0.5*Ms_u
        mu = P[MU0]*f
        Ret = rho*uk*th/mu
        V[RET, 1] = rho*uk/mu
        V[RET, 4] = Ret*(rho_u/rho + uk_u/uk - f_u/f)
    else:
        uk, uk_u, Ms, Ms_u, Hk, Hk_H = ue, 1., 0., 0., h, 1.
        Ret = P[RHO0]*th*ue/P[MU0]
        V[RET, 1] = P[RHO0]*ue/P[MU0]; V[RET, 4] = P[RHO0]*th/P[MU0]
    V[UK, 0] = uk; V[UK, 4] = uk_u
    V[M2, 0] = Ms; V[M2, 4] = Ms_u
    V[HK, 0] = Hk; V[HK, 1] = -Hk_H*h/th; V[HK, 2] = Hk_H/th
    V[RET, 0] = Ret


@njit(f'none({_m},f8,f8,f8,f8,b1,b1,{_v})', **OPTS)
def blvar(V, th, ds, sa, ue, turb, wake, P):
    # all secondary variables and their derivatives at a node
    kinematics(V, th, ds, ue, wake, P)
    Hkmin = HKW if wake else 1.05
    if V[HK, 0] < Hkmin: V[HK, 0] = Hkmin
    Hk, Ret, Ms, h = V[HK, 0], V[RET, 0], V[M2, 0], V[H, 0]
    blm = P[BLM]

    if turb: Hs, Hs_Hk, Hs_R, Hs_M = Hs_turb(Hk, Ret, Ms)
    else:
        Hs, Hs_Hk = Hs_lam(Hk); Hs_R = Hs_M = 0.
    V[HS, 0] = Hs
    n = 0.064/(Hk-0.8)+0.251
    V[HSS, 0] = Ms*n; Hss_Hk = -0.064*Ms/(Hk-0.8)**2
    for k in range(1, 5):
        V[HS, k] = Hs_Hk*V[HK, k] + Hs_R*V[RET, k] + Hs_M*V[M2, k]
        V[HSS, k] = Hss_Hk*V[HK, k] + n*V[M2, k]

    if not turb:
        cf, cf_Hk, cf_R = cf_lam(Hk, Ret)
        cd, cd_Hk, cd_R = cDi_lam(Hk, Ret)
        V[CF, 0] = cf; V[CDI, 0] = cd
        for k in range(1, 5):
            V[CF, k] = cf_Hk*V[HK, k] + cf_R*V[RET, k]
            V[CDI, k] = cd_Hk*V[HK, k] + cd_R*V[RET, k]
        return

    # slip velocity
    bi = 1/P[GB]
    t = 1-bi*(Hk-1)/h
    Us = 0.5*Hs*t
    a = 0.5*t; b = -0.5*Hs*bi/h; c = 0.5*Hs*bi*(Hk-1)/h**2
    for k in range(1, 5): V[US, k] = a*V[HS, k] + b*V[HK, k] + c*V[H, k]
    lim = 0.99995 if wake else 0.95
    if (not wake) and Us > 0.95:
        Us = 0.98
        for k in range(1, 5): V[US, k] = 0.
    elif wake and blm == 1. and Us > 0.99995:
        Us = 0.99995
        for k in range(1, 5): V[US, k] = 0.
    V[US, 0] = Us

    # equilibrium shear stress
    if wake: Hkc, Hkc_Hk, Hkc_R = Hk-1, 1., 0.
    else:
        Hkc, Hkc_Hk, Hkc_R = Hk-1-P[GC]/Ret, 1., P[GC]/Ret**2
        if Hkc < 0.01: Hkc, Hkc_Hk, Hkc_R = 0.01, 0., 0.
    CC = 0.5/(P[GA]**2*P[GB])
    ce = sqrt(CC*Hs*(Hk-1)*Hkc**2/((1-Us)*h*Hk**2))
    V[CTEQ, 0] = ce
    q = 0.5*ce
    a = q/Hs; b = q/(1-Us); c = -q/h
    d = q*(1/(Hk-1) + 2*Hkc_Hk/Hkc - 2/Hk); e = q*2*Hkc_R/Hkc
    for k in range(1, 5):
        V[CTEQ, k] = a*V[HS, k] + b*V[US, k] + c*V[H, k] + d*V[HK, k] + e*V[RET, k]
    if wake and P[XCT] != 1.:   # larger equilibrium shear stress in the wake
        for k in range(5): V[CTEQ, k] *= sqrt(P[XCT])

    # skin friction
    if wake:
        for k in range(5): V[CF, k] = 0.; V[CDI, k] = 0.
    else:
        cf, cf_Hk, cf_R, cf_M = cf_turb(Hk, Ret, Ms, P[GAM], blm)
        # wall dissipation
        lr = log(Ret); Hm = 2.1/lr; Hm_R = -2.1/lr**2/Ret
        z = tanh((Hk-1)/Hm); fac = 0.5+0.5*z; dz = 0.5*(1-z*z)
        fac_Hk = dz/Hm; fac_R = -dz*(Hk-1)/Hm**2*Hm_R
        cd = cf*Us/Hs*fac
        a = Us/Hs*fac; b = cf/Hs*fac; c = -cd/Hs; d = cf*Us/Hs
        V[CDI, 0] = cd; V[CF, 0] = cf
        for k in range(1, 5):
            V[CF, k] = cf_Hk*V[HK, k] + cf_R*V[RET, k] + cf_M*V[M2, k]
            V[CDI, k] = a*V[CF, k] + b*V[US, k] + c*V[HS, k] + d*(fac_Hk*V[HK, k]+fac_R*V[RET, k])
        if blm == 1.:  # XFOIL: laminar cf is a lower bound for the turbulent one
            cl, cl_Hk, cl_R = cf_lam(Hk, Ret)
            if cl > cf:
                V[CF, 0] = cl
                for k in range(1, 5): V[CF, k] = cl_Hk*V[HK, k] + cl_R*V[RET, k]

    # outer-layer and laminar-stress dissipation
    w = 0.995-Us
    d1 = sa*sa*w*2/Hs; d2 = 0.3*w*w/(Hs*Ret)
    V[CDI, 0] += d1+d2
    a = -2*sa*sa/Hs - 0.6*w/(Hs*Ret); b = -(d1+d2)/Hs; c = -d2/Ret
    for k in range(1, 5): V[CDI, k] += a*V[US, k] + b*V[HS, k] + c*V[RET, k]
    V[CDI, 3] += 4*sa*w/Hs
    if wake:
        Hl, Hl_Hk = Hs_lam(Hk)
        r = 1-1/Hk; nu = 2.2*r*r/Hk
        nu_Hk = 2.2*(2*r/Hk**3 - r*r/Hk**2)
        cl = nu/(Hl*Ret); cl_Hk = nu_Hk/(Hl*Ret)-cl/Hl*Hl_Hk; cl_R = -cl/Ret
    else:
        cl, cl_Hk, cl_R = cDi_lam(Hk, Ret)
    if cl > V[CDI, 0]:
        V[CDI, 0] = cl
        for k in range(1, 5): V[CDI, k] = cl_Hk*V[HK, k]+cl_R*V[RET, k]
    if wake:
        for k in range(5): V[CDI, k] *= 2.

    # thickness measure
    aa = 3.15+1.72/(Hk-1); de = th*aa+ds
    if de > 12.*th:
        V[DE, 0] = 12.*th; V[DE, 1] = 12.; V[DE, 2] = V[DE, 3] = V[DE, 4] = 0.
    else:
        V[DE, 0] = de; b = -1.72*th/(Hk-1)**2
        for k in range(1, 5): V[DE, k] = b*V[HK, k]
        V[DE, 1] += aa; V[DE, 2] += 1.


@jit
def damp_env(Hk, Ret, th, blm):
    # envelope amplification rate; returns value, d/dHk, d/dRet, d/dth
    h = 1/(Hk-1); h_Hk = -h*h
    aa = 2.492*h**0.43
    bb = tanh(14*h-9.24)
    lrc = aa+0.7*(bb+1); lrc_h = 0.43*aa/h + 0.7*14*(1-bb*bb)
    dl = 0.08 if blm == 1. else 0.1
    lr = log(Ret)/LN10
    if lr < lrc-dl: return 0., 0., 0., 0.
    rn = (lr-(lrc-dl))/(2*dl)
    if rn >= 1.: rf, rf_h, rf_R = 1., 0., 0.
    else:
        rf = rn*rn*(3-2*rn); d = 6*rn*(1-rn)/(2*dl)
        rf_h = -d*lrc_h; rf_R = d/(LN10*Ret)
    ar = 3.87*h-2.52; ex = exp(-ar*ar)
    da = 0.028*(Hk-1)-0.0345*ex
    da_Hk = 0.028+0.0345*ex*2*ar*3.87*h_Hk
    af = -0.05+2.7*h-5.5*h*h+3*h**3; af_h = 2.7-11*h+9*h*h
    if blm != 1.:
        e = 0.1*exp(-20*h); af += e; af_h -= 20*e
    v = rf*af*da/th
    return v, ((rf_h*af+rf*af_h)*h_Hk*da + rf*af*da_Hk)/th, rf_R*af*da/th, -v/th


@jit
def amp_rate(Hk1, R1, t1, n1, Hk2, R2, t2, n2, P):
    # average amplification rate over an interval and its derivatives:
    # (value, [Hk1,R1,t1,n1], [Hk2,R2,t2,n2])
    nc, blm = P[NCRIT], P[BLM]
    a, a_H, a_R, a_t = damp_env(Hk1 if Hk1 > 1.05 else 1.05, R1, t1, blm)
    b, b_H, b_R, b_t = damp_env(Hk2 if Hk2 > 1.05 else 1.05, R2, t2, blm)
    if blm == 1.:
        s = sqrt(0.5*(a*a+b*b))
        wa, wb = (0.5*a/s, 0.5*b/s) if s > 0 else (0., 0.)
        g = 20*(nc-0.5*(n1+n2)); g_n = 0.
        if g > 20.: g = 20.     # (derivative is kept, as in XFOIL; negligible)
        if g <= 0.: e, e_n = 1., 0.
        else: e = exp(-g); e_n = 10*e
        q = 0.002/(t1+t2)
        return (s+e*q, wa*a_H, wa*a_R, wa*a_t-e*q/(t1+t2), e_n*q,
                wb*b_H, wb*b_R, wb*b_t-e*q/(t1+t2), e_n*q)
    x1 = tanh(5*(n1-nc)); x2 = tanh(5*(n2-nc))
    e1 = 0.001*(1+x1)/t1; e2 = 0.001*(1+x2)/t2
    return (0.5*(a+b+e1+e2), 0.5*a_H, 0.5*a_R, 0.5*(a_t-e1/t1), 0.0025*(1-x1*x1)/t1,
            0.5*b_H, 0.5*b_R, 0.5*(b_t-e2/t2), 0.0025*(1-x2*x2)/t2)


@jit
def shear_lag(Hk, P):
    # shear lag constant K and dK/dHk.  Constant in XFOIL; RFOIL reduces it from 5.6 to about
    # 3.65 as the flow separates, so that the shear stress responds more slowly
    if P[KLM] == 1.: a, b, c, d = 4.65, 0.95, 0.275, 3.5        # original RFOIL
    elif P[KLM] == 2.: a, b, c, d = 4.625, 0.975, 0.8, 4.48     # RFOIL, TNO 2025 R12861
    elif P[KLM] == 3.: a, b, c, d = 4.65, 0.95, 0.5, 1.75       # QFoil (QBlade)
    else: return P[SLAGK], 0.
    t = tanh(c*Hk-d)
    return a-b*t, -b*c*(1-t*t)


# ============ RESIDUALS ==============

@njit(f'none({_v},{_m},{_m},{_m},{_m},{_m},{_v},{_v},f8,f8,f8,f8,b1,b1,b1,{_v},{_m})', **OPTS)
def bldif(R, A1, A2, Rx, V1, V2, U1, U2, x1, x2, g1, g2, turb, wake, simi, P, W):
    # residuals (momentum, shape, amplification/lag) over an interval.
    # A1,A2 : 3x4 Jacobians wrt U1, U2;  Rx : 3x2 Jacobian wrt x1, x2
    # U = [th, ds, sa, ue], with ds excluding the wake gap g.  W : work array
    th1, th2 = U1[0], U2[0]
    Hk1, Hk2 = V1[HK, 0], V2[HK, 0]
    # upwinding weight
    C = (1. if wake else 5.)/Hk2**2
    la = log(abs((Hk2-1)/(Hk1-1))); ls = la*la
    if ls > 15.: ls, dl = 15., 0.
    else: dl = 2*la
    ex = 0.5*exp(-ls*C)
    upw = 1-ex
    upw1 = -ex*C*dl/(Hk1-1)             # d/dHk1
    upw2 = ex*(C*dl/(Hk2-1) - 2*ls*C/Hk2)   # d/dHk2
    um = 1-upw

    Hs1, Hs2 = V1[HS, 0], V2[HS, 0]
    uk1, uk2 = V1[UK, 0], V2[UK, 0]
    if simi:
        thlog, hslog, uelog, xlog, dd = 0., 0., 1., 1., 0.
        dx = 0.5*(x1+x2); dx1 = dx2 = 0.5
    else:
        thlog, hslog, uelog, xlog, dd = log(th2/th1), log(Hs2/Hs1), log(uk2/uk1), log(x2/x1), 1.
        dx = x2-x1; dx1 = -1.; dx2 = 1.
    ha = 0.5*(V1[H, 0]+V2[H, 0]); hw1 = g1/th1; hw2 = g2/th2; hw = 0.5*(hw1+hw2)
    ma = 0.5*(V1[M2, 0]+V2[M2, 0])

    # midpoint skin friction
    if wake: cfm = 0.; m1 = m2 = 0.
    else:
        if P[BLM] == 1.:   # closure at averaged Hk, Ret, M2
            Hka, Ra, Ma = 0.5*(Hk1+Hk2), 0.5*(V1[RET, 0]+V2[RET, 0]), ma
            c, c_H, c_R = cf_lam(Hka, Ra); c_M = 0.
            if turb:
                ct, ct_H, ct_R, ct_M = cf_turb(Hka, Ra, Ma, P[GAM], 1.)
                if ct >= c: c, c_H, c_R, c_M = ct, ct_H, ct_R, ct_M
            cfm = c
            for k in range(4):
                W[HS, k+1] = 0.5*(c_H*V1[HK, k+1]+c_R*V1[RET, k+1]+c_M*V1[M2, k+1])
                W[CF, k+1] = 0.5*(c_H*V2[HK, k+1]+c_R*V2[RET, k+1]+c_M*V2[M2, k+1])
        else:              # closure at the averaged state
            kinematics(W, 0.5*(th1+th2), 0.5*(U1[1]+U2[1]), 0.5*(U1[3]+U2[3]), wake, P)
            Hka = max(W[HK, 0], 1.05)
            if turb: cfm, c_H, c_R, c_M = cf_turb(Hka, W[RET, 0], W[M2, 0], P[GAM], 0.)
            else:
                cfm, c_H, c_R = cf_lam(Hka, W[RET, 0]); c_M = 0.
            for k in range(1, 5):
                W[CF, k] = 0.5*(c_H*W[HK, k]+c_R*W[RET, k]+c_M*W[M2, k])
                W[HS, k] = W[CF, k]
    xa = 0.5*(x1+x2); ta = 0.5*(th1+th2)
    cf1, cf2 = V1[CF, 0], V2[CF, 0]
    r1, r2, ra = x1/th1, x2/th2, xa/ta
    cfx = 0.5*cfm*ra + 0.25*(cf1*r1+cf2*r2)

    # momentum
    b = 2+ha+hw-ma
    R[0] = thlog + b*uelog - 0.5*xlog*cfx
    z = -0.5*xlog
    for k in range(4):
        A1[0, k] = 0.5*uelog*(V1[H, k+1]-V1[M2, k+1]) + 0.25*z*r1*V1[CF, k+1]
        A2[0, k] = 0.5*uelog*(V2[H, k+1]-V2[M2, k+1]) + 0.25*z*r2*V2[CF, k+1]
        if not wake:
            A1[0, k] += 0.5*z*ra*W[HS, k+1]
            A2[0, k] += 0.5*z*ra*W[CF, k+1]
    c = -0.25*z*cfm*ra/ta
    A1[0, 0] += -dd/th1 - 0.25*z*cf1*r1/th1 + c - 0.5*uelog*hw1/th1
    A2[0, 0] += dd/th2 - 0.25*z*cf2*r2/th2 + c - 0.5*uelog*hw2/th2
    A1[0, 3] -= dd*b*V1[UK, 4]/uk1
    A2[0, 3] += dd*b*V2[UK, 4]/uk2
    Rx[0, 0] = dd*0.5*cfx/x1 + z*0.25*(cf1/th1+cfm/ta)
    Rx[0, 1] = -dd*0.5*cfx/x2 + z*0.25*(cf2/th2+cfm/ta)

    # shape parameter
    di1, di2 = V1[CDI, 0], V2[CDI, 0]
    q1, q2 = (0.5*cf1-di1)*r1, (0.5*cf2-di2)*r2
    hsa = 0.5*(Hs1+Hs2); hca = 0.5*(V1[HSS, 0]+V2[HSS, 0])
    b = 2*hca/hsa+1-ha-hw
    q = um*q1+upw*q2
    R[1] = hslog + b*uelog + xlog*q
    zu = xlog*(q2-q1); zh = -hca*uelog/hsa**2; zc = uelog/hsa
    for k in range(4):
        A1[1, k] = ((zh-dd/Hs1)*V1[HS, k+1] + zc*V1[HSS, k+1] - 0.5*uelog*V1[H, k+1]
                    + zu*upw1*V1[HK, k+1] + xlog*um*r1*(0.5*V1[CF, k+1]-V1[CDI, k+1]))
        A2[1, k] = ((zh+dd/Hs2)*V2[HS, k+1] + zc*V2[HSS, k+1] - 0.5*uelog*V2[H, k+1]
                    + zu*upw2*V2[HK, k+1] + xlog*upw*r2*(0.5*V2[CF, k+1]-V2[CDI, k+1]))
    A1[1, 0] += -xlog*um*q1/th1 + 0.5*uelog*hw1/th1
    A2[1, 0] += -xlog*upw*q2/th2 + 0.5*uelog*hw2/th2
    A1[1, 3] -= dd*b*V1[UK, 4]/uk1
    A2[1, 3] += dd*b*V2[UK, 4]/uk2
    Rx[1, 0] = -dd*q/x1 + xlog*um*q1/x1
    Rx[1, 1] = dd*q/x2 + xlog*upw*q2/x2

    # amplification or shear lag
    if simi:
        R[2] = U1[2]+U2[2]
        for k in range(4): A1[2, k] = 0.; A2[2, k] = 0.
        A1[2, 2] = A2[2, 2] = 1.
        Rx[2, 0] = Rx[2, 1] = 0.
    elif not turb:
        a, a1, b1, c1, d1, a2, b2, c2, d2 = amp_rate(Hk1, V1[RET, 0], th1, U1[2],
                                                    Hk2, V2[RET, 0], th2, U2[2], P)
        R[2] = U2[2]-U1[2]-a*dx
        for k in range(4):
            A1[2, k] = -dx*(a1*V1[HK, k+1]+b1*V1[RET, k+1])
            A2[2, k] = -dx*(a2*V2[HK, k+1]+b2*V2[RET, k+1])
        A1[2, 0] -= dx*c1; A2[2, 0] -= dx*c2
        A1[2, 2] = -1-dx*d1; A2[2, 2] = 1-dx*d2
        Rx[2, 0] = a; Rx[2, 1] = -a
    else:
        s1, s2 = U1[2], U2[2]
        sl = log(s2/s1); s = um*s1+upw*s2
        ce1, ce2 = V1[CTEQ, 0], V2[CTEQ, 0]; ce = um*ce1+upw*ce2
        cf = um*cf1+upw*cf2; Hk = um*Hk1+upw*Hk2
        Us = 0.5*(V1[US, 0]+V2[US, 0]); Ra = 0.5*(V1[RET, 0]+V2[RET, 0])
        de = 0.5*(V1[DE, 0]+V2[DE, 0]); da = 0.5*(U1[1]+U2[1])
        ald = P[DLR] if wake else 1.
        if wake: hc, hc_H, hc_R = Hk-1, 1., 0.
        else:
            hc, hc_H, hc_R = Hk-1-P[GC]/Ra, 1., P[GC]/Ra**2
            if hc < 0.01: hc, hc_H, hc_R = 0.01, 0., 0.
        f = P[GA]*ald*Hk
        hr = hc/f; hr_H = hc_H/f-hr/Hk; hr_R = hc_R/f
        gd = 1/(P[GB]*da)
        uq = (0.5*cf-hr*hr)*gd
        Kl, Kl_H = shear_lag(Hk, P)
        Cl = Kl*(1.333 if P[BLM] == 1. else 1/P[GB])/(1+Us)
        e = Cl*(ce-ald*s); t = 2*de
        R[2] = e*dx - t*sl + t*P[CUQ]*(uq*dx-uelog)
        zq = t*P[CUQ]*dx
        zcf = zq*0.5*gd; zhk = -2*zq*hr*hr_H*gd + e*dx*Kl_H/Kl; zr = -zq*hr*hr_R*gd; zd = -0.5*zq*uq/da
        zce = Cl*dx; zs = -zce*ald; zus = -0.5*e*dx/(1+Us)
        zde = P[CUQ]*(uq*dx-uelog)-sl
        zu = zce*(ce2-ce1)+zs*(s2-s1)+zcf*(cf2-cf1)+zhk*(Hk2-Hk1)
        for k in range(4):
            A1[2, k] = ((zu*upw1+um*zhk)*V1[HK, k+1] + zde*V1[DE, k+1] + zus*V1[US, k+1]
                        + um*(zce*V1[CTEQ, k+1]+zcf*V1[CF, k+1]) + zr*V1[RET, k+1])
            A2[2, k] = ((zu*upw2+upw*zhk)*V2[HK, k+1] + zde*V2[DE, k+1] + zus*V2[US, k+1]
                        + upw*(zce*V2[CTEQ, k+1]+zcf*V2[CF, k+1]) + zr*V2[RET, k+1])
        A1[2, 1] += zd; A2[2, 1] += zd
        A1[2, 2] += um*zs+t/s1; A2[2, 2] += upw*zs-t/s2
        A1[2, 3] += t*P[CUQ]*V1[UK, 4]/uk1; A2[2, 3] -= t*P[CUQ]*V2[UK, 4]/uk2
        ex = e+t*P[CUQ]*uq
        Rx[2, 0] = ex*dx1; Rx[2, 1] = ex*dx2


@jit
def ctau_init(V, P):
    # sqrt(ctau) just after transition, from turbulent secondary variables
    # returns value and d/dHk contribution factor: ct_U = c*cteq_U + f*Hk_U
    Hk = V[HK, 0]
    c = P[CTAUC]*exp(-P[CTAUE]/(Hk-1))
    return c*V[CTEQ, 0], c, c*P[CTAUE]/(Hk-1)**2*V[CTEQ, 0]


@jit
def interval_amp(V1, U1, V2, U2, dx, P):
    # solves the implicit amplification equation for n at the end of an interval.
    # Returns (n2, tran); tran is True if n reaches ncrit inside the interval.
    nc = P[NCRIT]; n1 = U1[2]
    if n1 >= nc: return nc, True
    f = nc-n1-dx*amp_rate(V1[HK, 0], V1[RET, 0], U1[0], n1, V2[HK, 0], V2[RET, 0], U2[0], nc, P)[0]
    if f <= 0.: return nc, True
    lo, hi = n1, nc
    n = n1
    for it in range(60):
        r = amp_rate(V1[HK, 0], V1[RET, 0], U1[0], n1, V2[HK, 0], V2[RET, 0], U2[0], n, P)
        f = n-n1-dx*r[0]; fn = 1-dx*r[8]
        if f > 0: hi = n
        else: lo = n
        if abs(f) < 1e-13*(1+abs(n)): break
        nn = n-f/fn if fn != 0. else 0.5*(lo+hi)
        if not (nn >= lo and nn <= hi): nn = 0.5*(lo+hi)
        if hi-lo < 1e-14: break
        n = nn
    return n, False


@jit
def amp_gap(w, V1, U1, U2, Ut, Vl, dx, P):
    # ncrit - n at a fraction w of the interval, and its derivative w.r.t. w
    nc = P[NCRIT]
    for k in (0, 1, 3): Ut[k] = (1-w)*U1[k]+w*U2[k]
    kinematics(Vl, Ut[0], Ut[1], Ut[3], False, P)
    r = amp_rate(V1[HK, 0], V1[RET, 0], U1[0], U1[2], Vl[HK, 0], Vl[RET, 0], Ut[0], nc, P)
    s = 0.
    for k in (0, 1, 3):
        g = r[5]*Vl[HK, k+1]+r[6]*Vl[RET, k+1]
        if k == 0: g += r[7]
        s += g*(U2[k]-U1[k])
    return nc-U1[2]-w*dx*r[0], -dx*r[0]-w*dx*s


@jit
def first_crossing(V1, U1, U2, Ut, Vl, dx, P):
    # fraction of the interval at which the amplification first reaches ncrit; -1 if never.
    # If the downstream state is turbulent the discrete equation can have several roots;
    # always taking the first one keeps the transition location continuous.
    if U1[2] >= P[NCRIT]: return 0.
    n = 24; lo = 0.; hi = -1.
    for i in range(1, n+1):
        f, _ = amp_gap(i/n, V1, U1, U2, Ut, Vl, dx, P)
        if f <= 0.: hi = i/n; break
        lo = i/n
    if hi < 0.: return -1.
    w = 0.5*(lo+hi)
    for it in range(60):
        f, fw = amp_gap(w, V1, U1, U2, Ut, Vl, dx, P)
        if f > 0: lo = w
        else: hi = w
        if abs(f) < 1e-14*P[NCRIT] or hi-lo < 1e-15: break
        wn = w-f/fw if fw != 0. else 0.5*(lo+hi)
        if not (wn > lo and wn < hi): wn = 0.5*(lo+hi)
        w = wn
    return w


@jit
def transition(R, A1, A2, Rx, V1, V2, U1, U2, x1, x2, xt, P, WK):
    # Equations over the interval that contains transition, with the transition
    # location xt as an additional unknown.
    #   R  : [momentum, shape, lag, ncrit - n(xt)]
    #   A1 : 4x4 d/dU1;  A2 : 4x5 d/d(U2, xt);  Rx : 4x2 d/d(x1, x2)
    # V1: laminar, V2: turbulent secondary variables.  WK: (6, NV, 5) work array
    # Keeping xt (instead of eliminating it) avoids the singularity where the
    # amplification equation, taken alone, has a double root in xt.
    Vl, Vt, W = WK[0], WK[1], WK[2]
    Ut, Utt = WK[4, 0], WK[4, 1]
    Rt = WK[4, 2]
    B1, B2, Bx = WK[4, 3:6], WK[4, 6:9], WK[4, 9:12]
    gt, dt = WK[5, 0], WK[5, 1]
    dx = x2-x1; nc = P[NCRIT]
    w = (xt-x1)/dx; v = 1-w
    for k in (0, 1, 3): Ut[k] = v*U1[k]+w*U2[k]; dt[k] = (U2[k]-U1[k])/dx
    Ut[2] = nc; dt[2] = 0.
    blvar(Vl, Ut[0], Ut[1], nc, Ut[3], False, False, P)
    # amplification
    r = amp_rate(V1[HK, 0], V1[RET, 0], U1[0], U1[2], Vl[HK, 0], Vl[RET, 0], Ut[0], nc, P)
    R[3] = nc-U1[2]-(xt-x1)*r[0]
    s = 0.
    for k in range(4):
        h = r[1]*V1[HK, k+1]+r[2]*V1[RET, k+1]
        g = r[5]*Vl[HK, k+1]+r[6]*Vl[RET, k+1]
        if k == 0: h += r[3]; g += r[7]
        if k == 2: h = r[4]; g = 0.
        A1[3, k] = -(xt-x1)*(h+v*g); A2[3, k] = -(xt-x1)*w*g
        s += g*dt[k]
    A1[3, 2] -= 1.
    A2[3, 4] = -r[0]-(xt-x1)*s
    Rx[3, 0] = r[0]+(xt-x1)*s*v; Rx[3, 1] = (xt-x1)*s*w
    # laminar part (momentum, shape)
    bldif(R, A1, B2, Rx, V1, Vl, U1, Ut, x1, xt, 0., 0., False, False, False, P, W)
    for i in range(2):
        a = 0.
        for m in (0, 1, 3):
            a += B2[i, m]*dt[m]
            A1[i, m] += v*B2[i, m]; A2[i, m] = w*B2[i, m]
        A2[i, 2] = 0.
        A2[i, 4] = Rx[i, 1]+a
        Rx[i, 0] -= v*a; Rx[i, 1] = -w*a
    R[2] = 0.
    for j in range(4): A1[2, j] = 0.; A2[2, j] = 0.
    A2[2, 4] = 0.; Rx[2, 0] = Rx[2, 1] = 0.
    # turbulent part
    for k in range(4): Utt[k] = Ut[k]
    blvar(Vt, Ut[0], Ut[1], 0.03, Ut[3], True, False, P)
    ct, c, f = ctau_init(Vt, P)
    Utt[2] = ct
    blvar(Vt, Ut[0], Ut[1], ct, Ut[3], True, False, P)
    for m in range(4): gt[m] = c*Vt[CTEQ, m+1]+f*Vt[HK, m+1]
    bldif(Rt, B1, B2, Bx, Vt, V2, Utt, U2, xt, x2, 0., 0., True, False, False, P, W)
    for i in range(3):
        R[i] += Rt[i]
        a = 0.
        for m in (0, 1, 3):
            q = B1[i, m]+B1[i, 2]*gt[m]
            a += q*dt[m]
            A1[i, m] += v*q; A2[i, m] += w*q
        for m in range(4): A2[i, m] += B2[i, m]
        A2[i, 4] += Bx[i, 0]+a
        Rx[i, 0] -= v*a
        Rx[i, 1] += Bx[i, 1]-w*a


# ============ SMALL LINEAR ALGEBRA ==============

@njit(f'b1({_m},{_v},i8)', **OPTS)
def gauss(A, b, n):
    # solves A x = b in place (partial pivoting, row equilibration); returns False if singular
    for i in range(n):
        s = 0.
        for j in range(n): s = max(s, abs(A[i, j]))
        if not s > 0.: return False
        s = 1/s
        for j in range(n): A[i, j] *= s
        b[i] *= s
    for k in range(n):
        p = k
        for i in range(k+1, n):
            if abs(A[i, k]) > abs(A[p, k]): p = i
        if not abs(A[p, k]) > 1e-300: return False
        if p != k:
            for j in range(n): A[p, j], A[k, j] = A[k, j], A[p, j]
            b[p], b[k] = b[k], b[p]
        for i in range(k+1, n):
            f = A[i, k]/A[k, k]
            for j in range(k, n): A[i, j] -= f*A[k, j]
            b[i] -= f*b[k]
    for i in range(n-1, -1, -1):
        for j in range(i+1, n): b[i] -= A[i, j]*b[j]
        b[i] /= A[i, i]
    return True


@njit(f'b1({_m},i8,i8,{_v},i8[::1],b1[::1])', **OPTS)
def free_elim(T, m, n, scale, piv, used):
    # Gauss-Jordan with complete pivoting on the m equations, n unknowns system
    # [A | I_m] stored in T.  On return row r gives unknown piv[r]:
    #   x[piv[r]] = sum_k T[r, n+k]*rhs[k] - sum_free T[r, j]*x[j]
    # The unknowns left free are the ones that keep the pivots largest, so the
    # elimination does not break down at separation, where ue cannot be prescribed.
    for i in range(m):
        s = 0.
        for j in range(n): s = max(s, abs(T[i, j])*scale[j])
        s = 1/s if s > 0 else 1.
        for j in range(n+m): T[i, j] = 1.*(j == n+i)*s if j >= n else T[i, j]*s
    for j in range(n): used[j] = False
    for r in range(m):
        best = -1.; pi = pj = -1
        for i in range(r, m):
            for j in range(n):
                if not used[j]:
                    v = abs(T[i, j])*scale[j]
                    if v > best: best, pi, pj = v, i, j
        if not best > 1e-300: return False
        if pi != r:
            for j in range(n+m): T[pi, j], T[r, j] = T[r, j], T[pi, j]
        used[pj] = True; piv[r] = pj
        f = 1/T[r, pj]
        for j in range(n+m): T[r, j] *= f
        for i in range(m):
            if i != r:
                f = T[i, pj]
                if f != 0.:
                    for j in range(n+m): T[i, j] -= f*T[r, j]
    return True


# ============ BOUNDARY-LAYER MARCH ==============

@jit
def stag_state(U1, U2, x1, x2, Ust, w):
    # stagnation state extrapolated from the first two nodes.
    # w: weights and derivatives [w1,w2,wk1,wk2, dK/dx1,dK/dx2, w1x1,w1x2,w2x1,w2x2]
    dx = x2-x1; rx = x2/x1; xst = 1e-6
    w1 = x2/dx; w2 = -x1/dx
    k1 = rx/dx; k2 = -1/(rx*dx)
    k1x1 = -rx/x1/dx+k1/dx; k1x2 = 1/(x1*dx)-k1/dx
    k2x1 = -k2*(-1/x1-1/dx); k2x2 = -k2*(1/x2+1/dx)
    for i in range(3): Ust[i] = w1*U1[i]+w2*U2[i]
    Ust[3] = (k1*U1[3]+k2*U2[3])*xst
    w[0] = w1; w[1] = w2; w[2] = k1*xst; w[3] = k2*xst
    w[4] = (k1x1*U1[3]+k2x1*U2[3])*xst; w[5] = (k1x2*U1[3]+k2x2*U2[3])*xst
    w[6] = w1/dx; w[7] = -w1/dx+1/dx; w[8] = w2/dx-1/dx; w[9] = -w2/dx
    return xst


@jit
def limit_Hk(U, gap, wake, P, V):
    # keeps Hk above its physical minimum by raising delta*
    lim = HKW if wake else 1.02
    kinematics(V, U[0], U[1]-gap, U[3], wake, P)
    if V[HK, 0] < lim: U[1] += (lim-V[HK, 0])/(V[HK, 2])


@jit
def pair_system(U1, U2, x1, x2, P, R6, J, Rx6, WK, V1, V2, sgn):
    # similarity + first interval: 6 equations in the states of the first two nodes
    Vs, W = WK[0], WK[1]
    Ust, w = WK[4, 0], WK[4, 1:3].reshape(10)
    R, A1, A2, Rx = WK[4, 3], WK[4, 4:7], WK[4, 7:10], WK[5, 0:3]
    xst = stag_state(U1, U2, x1, x2, Ust, w)
    blvar(Vs, Ust[0], Ust[1], Ust[2], Ust[3], False, False, P)
    bldif(R, A1, A2, Rx, Vs, Vs, Ust, Ust, xst, xst, 0., 0., False, False, True, P, W)
    for i in range(3):
        R6[i] = R[i]
        rx = 0.
        for k in range(4):
            a = A1[i, k]+A2[i, k]
            if k < 3:
                J[i, k] = a*w[0]; J[i, 4+k] = a*w[1]
                rx += a*(U1[k]*(w[6]+w[7])+U2[k]*(w[8]+w[9]))
            else:
                J[i, 3] = a*w[2]; J[i, 7] = a*w[3]
                rx += a*(w[4]+w[5])
        Rx6[i] = sgn*rx
    blvar(V1, U1[0], U1[1], U1[2], U1[3], False, False, P)
    blvar(V2, U2[0], U2[1], U2[2], U2[3], False, False, P)
    bldif(R, A1, A2, Rx, V1, V2, U1, U2, x1, x2, 0., 0., False, False, False, P, W)
    for i in range(3):
        R6[3+i] = R[i]
        for k in range(4): J[3+i, k] = A1[i, k]; J[3+i, 4+k] = A2[i, k]
        Rx6[3+i] = sgn*(Rx[i, 0]+Rx[i, 1])


@jit
def march(U, xi, gap, turb, nl, nu, nw, hTE, xf, P, mixed, xt, lim):
    # Marches the boundary layers and the wake, station by station.
    #   U    : states in march order (lower, upper, wake), modified in place
    #   turb : turbulent flag at each station, modified in place
    #   mixed: False = start-up from a given ue (direct, or prescribed Hk past
    #          separation); True = sweep that satisfies all BL equations while
    #          staying close to the current ue-Hk (XFOIL's quasi-normal relation)
    #   xt   : [2] transition locations (xi), or -1 if laminar to the TE; on input,
    #          the current estimates (mixed mode)
    #   lim  : output flags of wake stations held at the lower limit of Hk, where the
    #          equations have no solution (thick bases at high Re)
    # Returns the number of stations that failed to converge.
    V1 = np.zeros((NV, 5)); V2 = np.zeros((NV, 5)); WK = np.zeros((6, NV, 5)); W = np.zeros((NV, 5))
    R = np.zeros(6); A1 = np.zeros((3, 4)); A2 = np.zeros((3, 4)); Rx = np.zeros((3, 2))
    R4 = np.zeros(4); T1 = np.zeros((4, 4)); T2 = np.zeros((4, 5)); Tx = np.zeros((4, 2))
    S4 = np.zeros((5, 5)); b4 = np.zeros(5); S6 = np.zeros((6, 6)); J = np.zeros((6, 8)); Rx6 = np.zeros(6)
    Ua = np.zeros(4); Ub = np.zeros(4); Uold = np.zeros(4)
    nfail = 0
    for si in range(3):
        wake = si == 2
        o = 0 if si == 0 else (nl if si == 1 else nl+nu)
        n = nl if si == 0 else (nu if si == 1 else nw)
        tb = wake
        if not wake:
            xg = xt[si] if mixed else -1.; xt[si] = -1.
            nu0 = P[MU0]/P[RHO0]
            if not mixed:
                # Thwaites estimate at the first two stations
                K = U[o, 3]/xi[o]
                th = sqrt(0.45*nu0/(6*K))
                for i in range(2):
                    U[o+i, 0] = th; U[o+i, 1] = 2.2*th; U[o+i, 2] = 0.
            ok = False
            for it in range(30):
                pair_system(U[o], U[o+1], xi[o], xi[o+1], P, R, J, Rx6, WK, V1, V2, 1.)
                for i in range(6):
                    for k in range(3): S6[i, k] = J[i, k]; S6[i, 3+k] = J[i, 4+k]
                    R[i] = -R[i]
                if not gauss(S6, R, 6): break
                dm = 0.
                for i in range(2):
                    for k in range(2): dm = max(dm, abs(R[3*i+k]/U[o+i, k]))
                    dm = max(dm, abs(R[3*i+2])/10)
                w = 0.3/dm if dm > 0.3 else 1.
                for i in range(2):
                    for k in range(3): U[o+i, k] += w*R[3*i+k]
                if dm < 1e-8: ok = True; break
                if not dm < 1e10: break
            if not ok: nfail += 1
            blvar(V1, U[o+1, 0], U[o+1, 1], U[o+1, 2], U[o+1, 3], False, False, P)
            turb[o] = False; turb[o+1] = False
            i0 = 2
        else:
            # first wake station: sums of the two trailing-edge states
            Ul, Uu, Uw = U[nl-1], U[nl+nu-1], U[o]
            cl, cu = Ul[2], Uu[2]
            if not turb[nl-1]: blvar(V2, Ul[0], Ul[1], 0.03, Ul[3], True, False, P); cl = ctau_init(V2, P)[0]
            if not turb[nl+nu-1]: blvar(V2, Uu[0], Uu[1], 0.03, Uu[3], True, False, P); cu = ctau_init(V2, P)[0]
            Uw[0] = Ul[0]+Uu[0]; Uw[1] = Ul[1]+Uu[1]+hTE
            Uw[2] = (cl*Ul[0]+cu*Uu[0])/Uw[0]
            turb[o] = True
            blvar(V1, Uw[0], Uw[1]-gap[o], Uw[2], Uw[3], True, True, P)
            xg = -1.; i0 = 1

        sens = 0.
        for i in range(i0, n):
            j = o+i
            lim[j] = False; nlow = 0
            x1, x2, g1, g2 = xi[j-1], xi[j], gap[j-1], gap[j]
            for k in range(4): Ua[k] = U[j-1, k]
            Ua[1] -= g1
            u = U[j]
            was_turb = turb[j]
            if not mixed:
                ue = u[3]
                for k in range(3): u[k] = U[j-1, k]
                u[1] += g2-g1
            limit_Hk(u, g2, wake, P, V2)
            for k in range(4): Uold[k] = u[k]
            kinematics(V2, u[0], u[1]-g2, u[3], wake, P)
            Hkref, uref = V2[HK, 0], u[3]; Hk0 = Hkref
            trip = (not wake) and (not tb) and xf[si] <= x2
            isct = tb or (mixed and was_turb)
            tran = (not tb) and (trip or (mixed and was_turb and xg > x1 and xg <= x2))
            wt = (xg-x1)/(x2-x1) if tran and not trip else -1.
            near = tran or (xg > x2 and xg < 2*x2-x1)
            nflip = 0; nout = 0
            if not isct: u[2] = U[j-1, 2]
            direct = True; Hktgt = 0.; dm = 1.; xtr = 0.; ok = False
            for it in range(40):
                for k in range(4): Ub[k] = u[k]
                Ub[1] -= g2
                if not tb:
                    if not tran:
                        blvar(V2, Ub[0], Ub[1], 0., Ub[3], False, False, P)
                        n2, tran = interval_amp(V1, Ua, V2, Ub, x2-x1, P)
                    # a station that has just become laminar takes the upstream Hk as reference,
                    # unless transition has merely crossed the node
                    Hkref = V1[HK, 0] if was_turb and not tran and not near else Hk0
                    if tran:
                        if wt < 0.:
                            wt = first_crossing(V1, Ua, Ub, WK[4, 0], WK[0], x2-x1, P)
                            if wt < 0.: wt = 1.
                            wt = min(max(wt, 1e-6), 1-1e-6)
                        if not isct:
                            blvar(V2, Ub[0], Ub[1], 0.03, Ub[3], True, False, P)
                            u[2] = Ub[2] = ctau_init(V2, P)[0]; isct = True
                        blvar(V2, Ub[0], Ub[1], Ub[2], Ub[3], True, False, P)
                        xtr = x1+wt*(x2-x1)
                        transition(R4, T1, T2, Tx, V1, V2, Ua, Ub, x1, x2, xtr, P, WK)
                        if trip:
                            # forced transition, unless it happens naturally before the trip
                            wf = min(max((xf[si]-x1)/(x2-x1), 1e-6), 1-1e-6)
                            wn = first_crossing(V1, Ua, Ub, WK[4, 0], WK[0], x2-x1, P)
                            if wn < 0. or wn > wf:
                                for k in range(4): T2[3, k] = 0.
                                T2[3, 4] = 1.; R4[3] = xtr-(x1+wf*(x2-x1))
                        for a in range(3):
                            R[a] = R4[a]
                            for k in range(4): A2[a, k] = T2[a, k]
                    else:
                        isct = False
                        u[2] = Ub[2] = n2
                        bldif(R, A1, A2, Rx, V1, V2, Ua, Ub, x1, x2, 0., 0., False, False, False, P, W)
                else:
                    blvar(V2, Ub[0], Ub[1], Ub[2], Ub[3], True, wake, P)
                    bldif(R, A1, A2, Rx, V1, V2, Ua, Ub, x1, x2, g1, g2, True, wake, False, P, W)
                    if lim[j]:
                        R[1] = V2[HK, 0]-HKW
                        for k in range(4): A2[1, k] = V2[HK, k+1]
                nq = 5 if tran else 4       # xt is an unknown at the transition station
                if mixed:
                    # sensitivity of ue to Hk along the BL characteristic
                    for a in range(3):
                        for k in range(4): S4[a, k] = A2[a, k]
                        b4[a] = 0.
                    for k in range(4): S4[3, k] = V2[HK, k+1]
                    b4[3] = 1.
                    if tran:
                        for a in range(3): S4[a, 4] = T2[a, 4]
                        for k in range(5): S4[4, k] = T2[3, k]
                        S4[3, 4] = 0.; b4[4] = 0.
                    if gauss(S4, b4, nq) and it < 15:
                        sn = 1000.*b4[3]*Hkref/uref
                        sens = sn if it < 5 else 0.5*(sens+sn)
                for a in range(3):
                    for k in range(4): S4[a, k] = A2[a, k]
                    b4[a] = -R[a]
                for k in range(4): S4[3, k] = 0.
                if tran:
                    for a in range(3): S4[a, 4] = T2[a, 4]
                    for k in range(5): S4[4, k] = T2[3, k]
                    S4[3, 4] = 0.; b4[4] = -R4[3]
                if mixed:
                    for k in range(4): S4[3, k] = V2[HK, k+1]*Hkref
                    S4[3, 3] += sens/uref
                    b4[3] = -Hkref*(V2[HK, 0]-Hkref)-sens*(u[3]/uref-1)
                    if lim[j]:
                        for k in range(3): S4[3, k] = 0.
                        S4[3, 3] = 1./uref; b4[3] = 1.-u[3]/uref
                elif direct or lim[j]: S4[3, 3] = 1.; b4[3] = 0.
                else:
                    for k in range(4): S4[3, k] = V2[HK, k+1]
                    b4[3] = Hktgt-V2[HK, 0]
                if not gauss(S4, b4, nq): break
                dm = max(abs(b4[0]/u[0]), abs(b4[1]/u[1]), abs(b4[3]/u[3]))
                if isct: dm = max(dm, abs(b4[2]/u[2])*(0.1 if mixed else 1.))
                if tran:
                    dw = b4[4]/(x2-x1)
                    dm = max(dm, abs(dw))
                if not dm < 1e12: break
                w = 0.3/dm if dm > 0.3 else 1.
                if (not mixed) and direct:
                    Hmax = 2.5 if (tb or tran) else 3.8
                    kinematics(V2, u[0]+w*b4[0], u[1]+w*b4[1]-g2, u[3], wake, P)
                    if V2[HK, 0] > Hmax or it > 15:
                        # separation: prescribe a plausible Hk instead of ue
                        direct = False
                        H1 = V1[HK, 0]; r = (x2-x1)/Ua[0]
                        if wake:
                            c = 0.03*r; Hktgt = H1
                            for q in range(6): Hktgt -= (Hktgt+c*(Hktgt-1)**3-H1)/(1+3*c*(Hktgt-1)**2)
                            Hktgt = max(Hktgt, 1.01)
                        else:
                            if tran: Hktgt = H1+(0.03*(xtr-x1)-0.15*(x2-xtr))/Ua[0]
                            elif tb: Hktgt = H1-0.15*r
                            else: Hktgt = H1+0.03*r
                            Hktgt = max(Hktgt, Hmax)
                        if it > 15:
                            for k in range(3): u[k] = U[j-1, k] if k < 2 else u[k]
                            u[1] += g2-g1; u[3] = ue
                        continue
                for k in (0, 1, 3): u[k] += w*b4[k]
                if isct: u[2] = min(max(u[2]+w*b4[2], 1e-7), 0.3)
                limit_Hk(u, g2, wake, P, V2)
                if wake and mixed and not lim[j]:
                    if V2[HK, 0] <= HKW: nlow += 1
                    if nlow > 6: lim[j] = True; continue
                if tran:
                    wt += w*dw
                    if wt >= 1. and not trip:
                        # transition leaves through the downstream node: back to laminar
                        nout += 1
                        if nout > 2 and nflip < 3: tran = False; nflip += 1; nout = 0; wt = -1.
                    wt = min(max(wt, 1e-6), 1-1e-6) if wt != -1. else wt
                if dm < 1e-8: ok = True; break
            if not ok:
                nfail += 1
                if mixed and tran and was_turb and xg > x1 and xg < x2:
                    # no solution near the current ue-Hk: leave it to the coupled Newton step
                    for k in range(4): u[k] = Uold[k]
                    wt = (xg-x1)/(x2-x1)
                elif not dm < 0.1:
                    # unusable: extrapolate (start-up) or keep the previous state (sweep)
                    if mixed and isct == was_turb:
                        for k in range(4): u[k] = Uold[k]
                    else:
                        r = sqrt(x2/x1)
                        if wake:
                            q = (x2-x1)/(10*U[j-1, 1])
                            u[0] = U[j-1, 0]; u[1] = (U[j-1, 1]+u[0]*q)/(1+q)
                        else: u[0] = U[j-1, 0]*r; u[1] = U[j-1, 1]*r
                        u[3] = Uold[3]
                        if tb: u[2] = U[j-1, 2]
                        elif isct: u[2] = 0.05
            for k in range(4): Ub[k] = u[k]
            Ub[1] -= g2
            if not tb and not tran:
                blvar(V2, Ub[0], Ub[1], 0., Ub[3], False, False, P)
                if not ok:
                    n2, t2 = interval_amp(V1, Ua, V2, Ub, x2-x1, P)
                    u[2] = n2 if not t2 else P[NCRIT]-1e-6
            if tran: tb = True; xt[si] = x1+wt*(x2-x1)
            turb[j] = tb
            blvar(V1, Ub[0], Ub[1], u[2] if tb else 0., Ub[3], tb, wake, P)
    return nfail


@jit
def assemble(U, xi, gap, turb, nl, nu, nw, hTE, xf, P, R, A, B, C, Jp, Bu, xt, jt, Rt, At, Bt, Ct, lim):
    # Boundary-layer residuals and Jacobians at every station.
    #   R[j]: residual, A[j]: d/dU[j], B[j]: d/dU[j-1], C[j]: d/d(sstag)
    #   Jp[si]: 6x8 Jacobian of the first two stations of each surface
    #   xt: transition locations; jt: transition stations (-1 if none), whose systems,
    #   including xt and the amplification equation, are Rt, At, Bt, Ct
    #   B, Bu at the first wake station: d/dU at the lower/upper trailing edge
    V1 = np.zeros((NV, 5)); V2 = np.zeros((NV, 5)); WK = np.zeros((6, NV, 5)); W = np.zeros((NV, 5))
    Tx = np.zeros((4, 2)); R6 = np.zeros(6); C6 = np.zeros(6); Rx = np.zeros((3, 2)); Ua = np.zeros(4); Ub = np.zeros(4)
    for si in range(3):
        wake = si == 2
        o = 0 if si == 0 else (nl if si == 1 else nl+nu)
        n = nl if si == 0 else (nu if si == 1 else nw)
        sg = 1. if si == 0 else -1.
        if wake:
            Ul, Uu, Uw = U[nl-1], U[nl+nu-1], U[o]
            ts = Ul[0]+Uu[0]
            ct = 0.
            for q in range(2):
                Ut = Ul if q == 0 else Uu
                D = B[o] if q == 0 else Bu
                for a in range(3):
                    for k in range(4): D[a, k] = 0.
                D[0, 0] = -1.; D[1, 1] = -1.
                if turb[(nl if q == 0 else nl+nu)-1]: c = Ut[2]; D[2, 2] = -Ut[0]/ts
                else:
                    blvar(V2, Ut[0], Ut[1], 0.03, Ut[3], True, False, P)
                    c, e, f = ctau_init(V2, P)
                    for k in range(4): D[2, k] = -Ut[0]/ts*(e*V2[CTEQ, k+1]+f*V2[HK, k+1])
                ct += c*Ut[0]/ts
                Rx[q, 0] = c
            B[o, 2, 0] -= (Rx[0, 0]-ct)/ts; Bu[2, 0] -= (Rx[1, 0]-ct)/ts
            R[o, 0] = Uw[0]-ts; R[o, 1] = Uw[1]-(Ul[1]+Uu[1]+hTE); R[o, 2] = Uw[2]-ct
            for a in range(3):
                for k in range(4): A[o, a, k] = 1.*(a == k)
                C[o, a] = 0.
            i0 = 1
        else:
            jt[si] = -1
            pair_system(U[o], U[o+1], xi[o], xi[o+1], P, R6, Jp[si], C6, WK, V1, V2, sg)
            for a in range(3):
                R[o, a] = R6[a]; R[o+1, a] = R6[3+a]; C[o, a] = C6[a]; C[o+1, a] = C6[3+a]
            i0 = 2
        for k in range(4): Ua[k] = U[o+i0-1, k]
        Ua[1] -= gap[o+i0-1]
        blvar(V1, Ua[0], Ua[1], Ua[2], Ua[3], wake, wake, P)
        for i in range(i0, n):
            j = o+i
            for k in range(4): Ub[k] = U[j, k]
            Ub[1] -= gap[j]
            blvar(V2, Ub[0], Ub[1], Ub[2], Ub[3], turb[j], wake, P)
            if turb[j] and not turb[j-1]:
                x1, x2 = xi[j-1], xi[j]; dx = x2-x1
                jt[si] = j
                xt[si] = min(max(xt[si], x1+1e-6*dx), x2-1e-6*dx)
                transition(Rt[si], Bt[si], At[si], Tx, V1, V2, Ua, Ub, x1, x2, xt[si], P, WK)
                for a in range(4): Ct[si, a] = sg*(Tx[a, 0]+Tx[a, 1])
                if xf[si] <= x2:
                    wf = min(max((xf[si]-x1)/dx, 1e-6), 1-1e-6)
                    wn = first_crossing(V1, Ua, Ub, WK[4, 0], WK[0], dx, P)
                    if wn < 0. or wn > wf:
                        for k in range(4): Bt[si, 3, k] = 0.; At[si, 3, k] = 0.
                        At[si, 3, 4] = 1.; Rt[si, 3] = xt[si]-(x1+wf*dx); Ct[si, 3] = -sg
                for a in range(3):
                    R[j, a] = Rt[si, a]
                for k in range(4): Ua[k] = Ub[k]
                V1, V2 = V2, V1
                continue
            else:
                bldif(R[j], B[j], A[j], Rx, V1, V2, Ua, Ub, xi[j-1], xi[j], gap[j-1], gap[j],
                      turb[j], wake, False, P, W)
            for a in range(3): C[j, a] = sg*(Rx[a, 0]+Rx[a, 1])
            if lim[j]:      # Hk at its limit instead of the shape parameter equation
                R[j, 1] = V2[HK, 0]-HKW; C[j, 1] = 0.
                for k in range(4): A[j, 1, k] = V2[HK, k+1]; B[j, 1, k] = 0.
            V1, V2 = V2, V1
            for k in range(4): Ua[k] = Ub[k]


# ============ VISCOUS-INVISCID COUPLING ==============

@jit
def eliminate(U, turb, xi, nl, nu, nw, R, A, B, C, Jp, Bu, jt, Rt, At, Bt, Ct, D, Rue, st0, st1, ua):
    # Newton step of the coupled system.  The three BL equations at each station
    # are eliminated by a forward sweep that keeps one well-conditioned local
    # unknown per station, leaving a dense system of size N+1 for the ue equation.
    #   D   : d(ue)/d(mass), march order;  Rue : ue residual
    #   st0, st1 : d(sstag)/d(ue) at the first lower/upper station
    #   ua  : d(ueinv)/d(alpha)
    # Returns dU, dU/d(alpha) (N x 4), dxt, dxt/d(alpha) (2), success flag
    N = nl+nu+nw; nf = nl+nu
    # S[j, k, c]: dU[j,k] as a linear function of the retained unknowns c.  For a station j on a
    # surface starting at o only c = o..j and the last two columns are set (0..j in the wake)
    S = np.empty((N, 4, N+2))
    T = np.zeros((6, 14)); Q = np.zeros((3, 4))
    scale = np.zeros(8); piv = np.zeros(6, np.int64); used = np.zeros(8, np.bool_)
    ks, kc = N, N+1     # columns of d(sstag) and of the constant term
    dU = np.zeros((N, 4)); dUa = np.zeros((N, 4)); dx = np.zeros((2, 2)); Sx = np.zeros((2, N+2))
    q4 = np.zeros(4)
    for si in range(3):
        o = 0 if si == 0 else (nl if si == 1 else nf)
        n = nl if si == 0 else (nu if si == 1 else nw)
        c0 = 0 if si == 2 else o    # first active column
        for j in range(o, o+n):
            for k in range(4):
                if si == 2 or j < o+2:
                    for c in range(c0, max(j, o+1)+1): S[j, k, c] = 0.
                S[j, k, j] = 0.; S[j, k, ks] = 0.; S[j, k, kc] = 0.
        if si < 2:
            for i in range(6):
                for k in range(8): T[i, k] = Jp[si, i, k]
            for i in range(2):
                scale[4*i] = U[o+i, 0]; scale[4*i+1] = U[o+i, 1]; scale[4*i+2] = 1.; scale[4*i+3] = U[o+i, 3]
            if not free_elim(T, 6, 8, scale, piv, used): return dU, dUa, dx, False
            c = o
            for k in range(8):
                if not used[k]:
                    S[o+k//4, k % 4, c] = 1.
                    for r in range(6): S[o+piv[r]//4, piv[r] % 4, c] = -T[r, k]
                    c += 1
            for r in range(6):
                a = b = 0.
                for m in range(6):
                    a -= T[r, 8+m]*C[o+m//3, m % 3]; b -= T[r, 8+m]*R[o+m//3, m % 3]
                S[o+piv[r]//4, piv[r] % 4, ks] = a; S[o+piv[r]//4, piv[r] % 4, kc] = b
            i0 = 2
        else:
            for a in range(3):
                for k in range(4):
                    f, g = B[o, a, k], Bu[a, k]
                    if f != 0.:
                        for c in range(nl): S[o, a, c] -= f*S[nl-1, k, c]
                    if g != 0.:
                        for c in range(nl, nf): S[o, a, c] -= g*S[nf-1, k, c]
                    for c in (ks, kc): S[o, a, c] -= f*S[nl-1, k, c]+g*S[nf-1, k, c]
                S[o, a, kc] -= R[o, a]
            S[o, 3, o] = 1.
            i0 = 1
        for i in range(i0, n):
            j = o+i
            if si < 2 and j == jt[si]:
                # transition station: 4 equations, unknowns U and xt
                for a in range(4):
                    for k in range(5): T[a, k] = At[si, a, k]
                scale[0] = U[j, 0]; scale[1] = U[j, 1]; scale[2] = U[j, 2]; scale[3] = U[j, 3]
                scale[4] = xi[j]-xi[j-1]
                if not free_elim(T, 4, 5, scale, piv, used): return dU, dUa, dx, False
                fr = 4
                for k in range(4):
                    if not used[k]: fr = k
                if fr < 4:
                    for c in range(c0, j): S[j, fr, c] = 0.
                    S[j, fr, j] = 1.
                else: Sx[si, j] = 1.
                for r in range(4):
                    p = piv[r]
                    row = S[j, p] if p < 4 else Sx[si]
                    for k in range(4):
                        q4[k] = 0.
                        for m in range(4): q4[k] -= T[r, 5+m]*Bt[si, m, k]
                    for c in range(c0, j):
                        row[c] = q4[0]*S[j-1, 0, c]+q4[1]*S[j-1, 1, c]+q4[2]*S[j-1, 2, c]+q4[3]*S[j-1, 3, c]
                    for c in (ks, kc):
                        row[c] = q4[0]*S[j-1, 0, c]+q4[1]*S[j-1, 1, c]+q4[2]*S[j-1, 2, c]+q4[3]*S[j-1, 3, c]
                    for m in range(4): row[ks] -= T[r, 5+m]*Ct[si, m]; row[kc] -= T[r, 5+m]*Rt[si, m]
                    row[j] = -T[r, fr]
                continue
            for a in range(3):
                for k in range(4): T[a, k] = A[j, a, k]
            scale[0] = U[j, 0]; scale[1] = U[j, 1]; scale[2] = U[j, 2] if turb[j] else 1.; scale[3] = U[j, 3]
            if not free_elim(T, 3, 4, scale, piv, used): return dU, dUa, dx, False
            f = 0
            for k in range(4):
                if not used[k]: f = k
            for c in range(c0, j): S[j, f, c] = 0.
            S[j, f, j] = 1.
            for r in range(3):
                p = piv[r]
                for k in range(4):
                    q = 0.
                    for m in range(3): q -= T[r, 4+m]*B[j, m, k]
                    Q[r, k] = q
                q0, q1, q2, q3 = Q[r, 0], Q[r, 1], Q[r, 2], Q[r, 3]
                for c in range(c0, j):
                    S[j, p, c] = q0*S[j-1, 0, c]+q1*S[j-1, 1, c]+q2*S[j-1, 2, c]+q3*S[j-1, 3, c]
                for c in (ks, kc):
                    S[j, p, c] = q0*S[j-1, 0, c]+q1*S[j-1, 1, c]+q2*S[j-1, 2, c]+q3*S[j-1, 3, c]
                for m in range(3):
                    S[j, p, ks] -= T[r, 4+m]*C[j, m]; S[j, p, kc] -= T[r, 4+m]*R[j, m]
                S[j, p, j] = -T[r, f]
    # dense system: d(ue) - D*d(mass) = -Rue, d(mass) = ds*d(ue) + ue*d(ds)
    G = np.zeros((N+1, N+1)); rhs = np.zeros((N+1, 2)); X = np.zeros((N, 2))
    for i in range(N):
        d, u = U[i, 1], U[i, 3]
        for q in range(2): X[i, q] = d*S[i, 3, ks+q]+u*S[i, 1, ks+q]
    DX = np.dot(D, X)
    for i in range(N):
        G[i, N] = S[i, 3, ks]-DX[i, 0]
        rhs[i, 0] = -Rue[i]-(S[i, 3, kc]-DX[i, 1])
        rhs[i, 1] = ua[i]
        a = nl if (i >= nl and i < nf) else 0
        for c in range(a, max(i, a+1)+1): G[i, c] = S[i, 3, c]
    # D*d(mass), in blocks that follow the triangular structure
    for (a, b) in ((0, nl), (nl, nf), (nf, N)):
        if b == N: cuts = (a, b, b)
        else: cuts = (a, (a+b)//2, b)
        for q in range(2):
            r0, r1 = cuts[q], cuts[q+1]
            if r1 <= r0: continue
            cl = 0 if a == nf else a
            W = np.zeros((r1-r0, r1-cl))
            for j in range(r0, r1):
                d, u = U[j, 1], U[j, 3]
                for c in range(cl, max(j, cl+1)+1): W[j-r0, c-cl] = d*S[j, 3, c]+u*S[j, 1, c]
            Y = np.dot(np.ascontiguousarray(D[:, r0:r1]), W)
            for i in range(N):
                for c in range(r1-cl): G[i, cl+c] -= Y[i, c]
    for c in range(2): G[N, c] = -st0*S[0, 3, c]; G[N, nl+c] = -st1*S[nl, 3, nl+c]
    G[N, N] = -st0*S[0, 3, ks]-st1*S[nl, 3, ks]
    G[N, N] += 1.
    rhs[N, 0] = st0*S[0, 3, kc]+st1*S[nl, 3, kc]
    for i in range(N+1):
        s = 0.
        for c in range(N+1): s = max(s, abs(G[i, c]))
        if not (s > 0. and s < 1e300): return dU, dUa, dx, False
    y = np.linalg.solve(G, rhs)
    y0 = y[:, 0].copy(); y1 = y[:, 1].copy()
    for j in range(N):
        c0 = 0 if (j < nl or j >= nf) else nl
        c1 = max(j, c0+1)+1
        for k in range(4):
            a = S[j, k, kc]+S[j, k, ks]*y0[N]; b = S[j, k, ks]*y1[N]
            a += np.dot(S[j, k, c0:c1], y0[c0:c1]); b += np.dot(S[j, k, c0:c1], y1[c0:c1])
            dU[j, k] = a; dUa[j, k] = b
    for si in range(2):
        if jt[si] >= 0:
            for c in range(N+1): dx[si, 0] += Sx[si, c]*y0[c]; dx[si, 1] += Sx[si, c]*y1[c]
            dx[si, 0] += Sx[si, kc]
    return dU, dUa, dx, True


@jit
def step_limit(U, dU, turb, w):
    # under-relaxation factor (same limits as XFOIL)
    for j in range(U.shape[0]):
        r = dU[j, 2]/U[j, 2] if turb[j] else dU[j, 2]/10.
        for q in (r, dU[j, 0]/U[j, 0], dU[j, 1]/U[j, 1], abs(dU[j, 3])/0.25):
            if w*q > 1.5: w = 1.5/q
            if w*q < -0.5: w = -0.5/q
    return w


@jit
def apply_step(U, dU, w, turb, gap, nf, P):
    V = np.zeros((NV, 5))
    for j in range(U.shape[0]):
        for k in range(4): U[j, k] += w*dU[j, k]
        if turb[j]: U[j, 2] = min(max(U[j, 2], 1e-7), 0.25)
        limit_Hk(U[j], gap[j], j >= nf, P, V)


# ============ PANEL METHOD ==============

@jit
def _panel(x1, z1, x2, z2, xi, zi):
    tx = x2-x1; tz = z2-z1
    d = sqrt(tx*tx+tz*tz)
    if d < 1e-15: return 1., 0., 0., 0., 0., 0., 0., 0., 0.
    tx /= d; tz /= d
    a = xi-x1; b = zi-z1
    x = a*tx+b*tz; z = -a*tz+b*tx
    r1 = sqrt(x*x+z*z); r2 = sqrt((x-d)**2+z*z)
    t1 = atan2(z, x); t2 = atan2(z, x-d)
    l1 = l2 = 0.
    if r1 < 1e-9: t1 = t2 = pi
    else: l1 = log(r1)
    if r2 < 1e-9: t1 = t2 = 0.
    else: l2 = log(r2)
    return tx, tz, x, z, d, l1, l2, t1, t2


@jit
def vortex_velocity(x1, z1, x2, z2, xi, zi):
    # linear-vortex panel: velocity per unit strength at each end (a, b)
    tx, tz, x, z, d, l1, l2, t1, t2 = _panel(x1, z1, x2, z2, xi, zi)
    if d == 0.: return 0., 0., 0., 0.
    dt = t2-t1; dl = l1-l2
    u2 = -(2*z*dl-2*x*dt)/(4*pi*d); u1 = dt/(2*pi)-u2
    w2 = -(x*dl-d+z*dt)/(2*pi*d); w1 = -dl/(2*pi)-w2
    return u1*tx-w1*tz, u1*tz+w1*tx, u2*tx-w2*tz, u2*tz+w2*tx


@jit
def source_velocity(x1, z1, x2, z2, xi, zi):
    # constant-source panel
    tx, tz, x, z, d, l1, l2, t1, t2 = _panel(x1, z1, x2, z2, xi, zi)
    if d == 0.: return 0., 0.
    u = (l1-l2)/(2*pi); w = (t2-t1)/(2*pi)
    return u*tx-w*tz, u*tz+w*tx


@jit
def linsource_velocity(x1, z1, x2, z2, xi, zi):
    # linear-source panel: velocity per unit strength at each end
    tx, tz, x, z, d, l1, l2, t1, t2 = _panel(x1, z1, x2, z2, xi, zi)
    if d == 0.: return 0., 0., 0., 0.
    a = (l1-l2)/(2*pi); u2 = (x*(l1-l2)-d+z*(t2-t1))/(2*pi*d); u1 = a-u2
    a = (t2-t1)/(2*pi); w2 = (-z*(l1-l2)+x*(t2-t1))/(2*pi*d); w1 = a-w2
    return u1*tx-w1*tz, u1*tz+w1*tx, u2*tx-w2*tz, u2*tz+w2*tx


@jit
def airfoil_influence(X, tcp, tdp):
    # streamfunction influence at the airfoil nodes of
    #   A : linear vortices on the airfoil, TE panel and surface psi  (N+1)x(N+1)
    #   B : constant sources on the airfoil panels                    (N+1)x(N-1)
    N = X.shape[1]
    A = np.zeros((N+1, N+1)); B = np.zeros((N+1, N-1))
    c = 0.5/pi
    for i in range(N):
        xi, zi = X[0, i], X[1, i]
        for j in range(N):
            k = j+1 if j < N-1 else 0
            tx, tz, x, z, d, l1, l2, t1, t2 = _panel(X[0, j], X[1, j], X[0, k], X[1, k], xi, zi)
            if d == 0.: continue
            r1 = x*x+z*z; r2 = (x-d)**2+z*z
            p1 = c*(z*(t2-t1)-d+x*l1-(x-d)*l2)
            p2 = (x*p1+c*(0.5*r2*l2-0.5*r1*l1-0.25*r2+0.25*r1))/d
            ps = c*(x*(t1-t2)+d*t2+z*l1-z*l2)
            ps = ps-0.25*d if t1+t2 > pi else ps+0.75*d
            if j < N-1:
                A[i, j] += p1-p2; A[i, j+1] += p2
                B[i, j] = ps
            else:   # trailing-edge panel: constant source and vortex
                q = 0.5*tcp*ps-0.5*tdp*p1
                A[i, 0] -= q; A[i, N-1] += q
        A[i, N] = -1.
    return A, B


@jit
def linsource_stream(x1, z1, x2, z2, xi, zi):
    tx, tz, x, z, d, l1, l2, t1, t2 = _panel(x1, z1, x2, z2, xi, zi)
    if d == 0.: return 0., 0.
    if t1 < 0: t1 += 2*pi
    if t2 < 0: t2 += 2*pi
    r1 = x*x+z*z; r2 = (x-d)**2+z*z
    c = 0.5/pi
    p1 = c*(x*(t1-t2)+t2*d+z*(l1-l2))
    p2 = (x*p1+c*(0.5*r2*t2-0.5*r1*t1-0.5*z*d))/d
    return p1-p2, p2


@jit
def wake_source_stream(X, Xw):
    # streamfunction at the airfoil nodes due to the wake sources, (N+1)x(Nw-1).
    # Two-piece linear sources: half panels around each wake node
    N, Nw = X.shape[1], Xw.shape[1]
    B = np.zeros((N+1, Nw-1))
    for i in range(N):
        xi, zi = X[0, i], X[1, i]
        for j in range(Nw-1):
            xa, za, xb, zb = Xw[0, j], Xw[1, j], Xw[0, j+1], Xw[1, j+1]
            xm, zm = 0.5*(xa+xb), 0.5*(za+zb)
            if j == Nw-2: xb = 2*xb-xm; zb = 2*zb-zm    # ghost extension
            a, b = linsource_stream(xa, za, xm, zm, xi, zi)
            if j > 0: B[i, j] += 0.5*a+b; B[i, j-1] += 0.5*a
            else: B[i, j] += a+b     # up to the trailing edge, the strength of the first interval
            a, b = linsource_stream(xm, zm, xb, zb, xi, zi)
            B[i, j] += a+0.5*b
            if j < Nw-2: B[i, j+1] += 0.5*b
            else: B[i, j] += 0.5*b
    return B


@jit
def gamma_velocity(X, tcp, tdp, x, z, Vg):
    # velocity at (x,z) per unit airfoil vortex strength, Vg (2xN)
    N = X.shape[1]
    Vg[:] = 0.
    for j in range(N-1):
        a, b, c, d = vortex_velocity(X[0, j], X[1, j], X[0, j+1], X[1, j+1], x, z)
        Vg[0, j] += a; Vg[1, j] += b; Vg[0, j+1] += c; Vg[1, j+1] += d
    u, w = source_velocity(X[0, N-1], X[1, N-1], X[0, 0], X[1, 0], x, z)
    a, b, c, d = vortex_velocity(X[0, N-1], X[1, N-1], X[0, 0], X[1, 0], x, z)
    f = -0.5*tcp*u+0.5*tdp*(a+c); g = -0.5*tcp*w+0.5*tdp*(b+d)
    Vg[0, 0] += f; Vg[1, 0] += g; Vg[0, N-1] -= f; Vg[1, N-1] -= g


@jit
def trace_wake(X, gam, tcp, tdp, Vx, Vz, x0, z0, sv):
    # wake trajectory by a predictor-corrector march along the inviscid streamline.
    # Returns points, unit tangents, and Cgam = d(wake ue)/d(gamma)
    N, Nw = X.shape[1], len(sv)
    Xw = np.zeros((2, Nw)); T = np.zeros((2, Nw)); C = np.zeros((Nw, N)); Vg = np.zeros((2, N))
    Xw[0, 0] = x0; Xw[1, 0] = z0
    for i in range(Nw-1):
        for q in range(2):
            j = i+q
            gamma_velocity(X, tcp, tdp, Xw[0, j], Xw[1, j], Vg)
            u, w = Vx, Vz
            for k in range(N): u += Vg[0, k]*gam[k]; w += Vg[1, k]*gam[k]
            v = sqrt(u*u+w*w)
            T[0, j] = u/v; T[1, j] = w/v
            ds = sv[i+1]-sv[i]
            if q == 0:
                Xw[0, i+1] = Xw[0, i]+ds*T[0, i]; Xw[1, i+1] = Xw[1, i]+ds*T[1, i]
            else:
                Xw[0, i+1] = Xw[0, i]+ds*0.5*(T[0, i]+T[0, i+1])
                Xw[1, i+1] = Xw[1, i]+ds*0.5*(T[1, i]+T[1, i+1])
    for i in range(Nw):
        gamma_velocity(X, tcp, tdp, Xw[0, i], Xw[1, i], Vg)
        for k in range(N): C[i, k] = Vg[0, k]*T[0, i]+Vg[1, k]*T[1, i]
    return Xw, T, C


@jit
def wake_source_velocity(X, Xw, T):
    # tangential velocity at the wake nodes due to all sources, Nw x (N+Nw-2)
    N, Nw = X.shape[1], Xw.shape[1]
    C = np.zeros((Nw, N+Nw-2))
    c0 = 0.5/pi
    for i in range(Nw):
        xi, zi, tx, tz = Xw[0, i], Xw[1, i], T[0, i], T[1, i]
        e = 1 if i == 0 else 0
        for j in range(e, N-1-e):
            u, w = source_velocity(X[0, j], X[1, j], X[0, j+1], X[1, j+1], xi, zi)
            C[i, j] = u*tx+w*tz
        for j in range(Nw):
            jm, jp = max(j-1, 0), min(j+1, Nw-1)
            xc, zc = Xw[0, j], Xw[1, j]
            xl, zl = 0.5*(Xw[0, jm]+xc), 0.5*(Xw[1, jm]+zc)
            xr, zr = 0.5*(Xw[0, jp]+xc), 0.5*(Xw[1, jp]+zc)
            if j == Nw-1: xr, zr = 2*xc-xl, 2*zc-zl
            if i == j:
                d1 = sqrt((xc-xl)**2+(zc-zl)**2); d2 = sqrt((xr-xc)**2+(zr-zc)**2)
                if j == 0:
                    dl = sqrt((X[0, 1]-X[0, 0])**2+(X[1, 1]-X[1, 0])**2)
                    du = sqrt((X[0, N-1]-X[0, N-2])**2+(X[1, N-1]-X[1, N-2])**2)
                    C[i, 0] += c0*(log(dl/d2)+1); C[i, N-2] += c0*(log(du/d2)+1)
                    C[i, N-1] -= c0
                elif j < Nw-1:
                    a = 0.5*c0*log(d1/d2)
                    C[i, N-2+j] += a+c0; C[i, N-1+j] += a-c0
            elif j == 0:
                a, b, c, d = linsource_velocity(xc, zc, xr, zr, xi, zi)
                C[i, N-1] += c*tx+d*tz
                a = a*tx+b*tz
                C[i, 0] += a; C[i, N-2] += a
            elif j == Nw-1:
                u, w = source_velocity(xl, zl, xr, zr, xi, zi)
                C[i, N+Nw-3] += u*tx+w*tz
            else:
                a, b, c, d = linsource_velocity(xl, zl, xc, zc, xi, zi)
                p, q = a*tx+b*tz, c*tx+d*tz
                # the source strength at the node is the average of both panels
                C[i, N-2+j] += p+0.5*q; C[i, N-1+j] += 0.5*q
                a, b, c, d = linsource_velocity(xc, zc, xr, zr, xi, zi)
                p, q = a*tx+b*tz, c*tx+d*tz
                C[i, N-2+j] += 0.5*p; C[i, N-1+j] += 0.5*p+q
    return C


@jit
def sharp_te_rows(X, xi, zi, cx, cz):
    # velocity along (cx,cz) at an interior point (xi,zi) due to the airfoil vortices (N)
    # and airfoil sources (N-1); used to close the system at a sharp trailing edge
    N = X.shape[1]
    Vg = np.zeros((2, N)); a = np.zeros(N); b = np.zeros(N-1)
    gamma_velocity(X, 0., 0., xi, zi, Vg)
    for j in range(N): a[j] = Vg[0, j]*cx+Vg[1, j]*cz
    for j in range(N-1):
        u, w = source_velocity(X[0, j], X[1, j], X[0, j+1], X[1, j+1], xi, zi)
        b[j] = u*cx+w*cz
    return a, b


@jit
def sharp_te_wake_row(Xw, xi, zi, cx, cz):
    # same, due to the wake sources (Nw-1)
    Nw = Xw.shape[1]; r = np.zeros(Nw-1)
    for j in range(Nw-1):
        xa, za, xb, zb = Xw[0, j], Xw[1, j], Xw[0, j+1], Xw[1, j+1]
        xm, zm = 0.5*(xa+xb), 0.5*(za+zb)
        if j == Nw-2: xb = 2*xb-xm; zb = 2*zb-zm
        a, b, c, d = linsource_velocity(xa, za, xm, zm, xi, zi)
        p, q = a*cx+b*cz, c*cx+d*cz
        if j > 0: r[j] += 0.5*p+q; r[j-1] += 0.5*p
        else: r[j] += p+q
        a, b, c, d = linsource_velocity(xm, zm, xb, zb, xi, zi)
        p, q = a*cx+b*cz, c*cx+d*cz
        r[j] += p+0.5*q
        if j < Nw-2: r[j+1] += 0.5*q
        else: r[j] += 0.5*q
    return r


#===============================================================================
# AIRFOIL, SOLVER AND POST-PROCESSING
#===============================================================================

#-------------------------------------------------------------------------------
class Geom:   # geometry
    def __init__(S):
        S.chord = 1.                  # chord length
        S.wakelen = 1.                # wake extent length, in chords
        S.npoint = 1                  # number of geometry representation points
        S.name = 'noname'             # airfoil name, e.g. NACA XXXX
        S.xpoint = []                 # point coordinates, [2 x npoint]
        S.xref = np.array([0.25, 0])  # moment reference point

#-------------------------------------------------------------------------------
class Panel:   # paneling
    def __init__(S):
        S.N = 0            # number of nodes
        S.x = []           # node coordinates, [2 x N]
        S.s = []           # arclength values at nodes
        S.t = []           # dx/ds, dy/ds tangents at nodes

#-------------------------------------------------------------------------------
class Oper:   # operating conditions and flags
    def __init__(S):
        S.Vinf = 1.          # velocity magnitude
        S.alpha = 0.         # angle of attack, in degrees
        S.rho = 1.           # density
        S.cltgt = 0.         # lift coefficient target
        S.givencl = False    # True if cl is given instead of alpha
        S.initbl = True      # True to initialize the boundary layer
        S.viscous = False    # True to do viscous
        S.redowake = False   # True to rebuild wake after alpha changes
        S.Re = 1e5           # viscous Reynolds number
        S.Ma = 0.            # Mach number
  
#-------------------------------------------------------------------------------
class Isol:   # inviscid solution variables
    def __init__(S):
        S.AIC = []                   # aero influence coeff matrix
        S.LU = None                  # its LU factorization
        S.Bp = []                    # d(gamma)/d(airfoil source); depends on the geometry only
        S.gamref = []                # 0,90-deg alpha vortex strengths at airfoil nodes
        S.gam = []                   # vortex strengths at airfoil nodes (for current alpha)
        S.sstag = 0.                 # s location of stagnation point
        S.sstag_ue = np.array([0,0]) # lin of sstag w.r.t. adjacent ue values
        S.Istag = [0,0]              # node indices before/after stagnation
        S.sgnue = []                 # +/- 1 on upper/lower surface nodes
        S.xi = []                    # distance from the stagnation at all points
        S.uewi = []                  # inviscid edge velocity in wake
        S.uewiref = []               # 0,90-deg alpha inviscid ue solutions on wake
        S.onnode = None              # node on which the stagnation point lies, if any
        S.alpha_wake = None          # angle of attack (deg) for which the wake was built

#-------------------------------------------------------------------------------
class Vsol:   # viscous solution variables
    def __init__(S):
        S.Is = []               # 3 arrays of surface indices
        S.wgap = []             # wake gap over wake points
        S.ue_mu = []            # d(ue)/d(mass) for unsigned ue, mass (all nodes)
        S.dsource = None        # panel lengths used by sigma_m
        S.turb = []             # flag over nodes indicating if turbulent (1) or lam (0)
        S.Xt = np.zeros((2,2))  # transition xi/x for lower and upper surfaces
        S.sgn = []              # +/- 1 on all nodes, sign of ue
        S.str = np.full(2, np.nan) # transition arclength s, lower/upper (nan if laminar)

    @property
    def sigma_m(S):
        # d(source)/d(mass) matrix, sparse
        sa, sw = S.dsource; N, Nw = len(sa)+1, len(sw)+1
        i = np.arange(N+Nw-2); j = np.r_[np.arange(N-1), N+np.arange(Nw-1)]
        v = 1./np.r_[sa, sw]
        return sparse.csr_matrix((np.r_[-v*S.sgn[j], v*S.sgn[j+1]], (np.r_[i,i], np.r_[j,j+1])),
                                 shape=(N+Nw-2, N+Nw))

    @property
    def ue_m(S):
        # d(ue)/d(mass) matrix, all nodes
        return S.sgn[:,None]*S.ue_mu*S.sgn

#-------------------------------------------------------------------------------
class Glob:    # global parameters
    def __init__(S):
        S.Nsys = 0      # number of equations and states
        S.U = []        # primary states (th,ds,sa,ue) [4 x Nsys]
        S.dUda = None   # sensitivity of the states to angle of attack [4 x Nsys], per degree
        S.dxda = np.zeros(2)    # sensitivity of the transition locations
        S.alpha = 0.    # angle of attack of the stored solution
        S.retrip = 0.   # minimum Re_theta used for forced transition (see Param.Retrip)
        S.conv = False  # converged flag
        S.nlim = 0      # number of wake stations held at the lower limit of Hk
        S.niter = 0     # Newton iterations used by the last solve
        S.Rnorm = 0.    # final residual norm (boundary-layer + edge-velocity equations)

#-------------------------------------------------------------------------------
class Post:    # post-processing outputs, distributions
    def __init__(S):
        S.cp = []       # cp distribution
        S.cpi = []      # inviscid cp distribution
        S.cl = 0        # lift coefficient
        S.cl_ue = []    # linearization of cl w.r.t. ue [N, airfoil only]
        S.cl_alpha = 0  # linearization of cl w.r.t. alpha
        S.cm = 0        # moment coefficient
        S.cdpi = 0      # near-field pressure drag coefficient
        S.cd = 0        # total drag coefficient
        S.cd_U = []     # linearization of cd w.r.t. last wake state [4]
        S.cdf = 0       # skin friction drag coefficient
        S.cdp = 0       # pressure drag coefficient
        S.rfile = None  # results output file name

        # distributions
        S.th = []       # theta = momentum thickness distribution
        S.ds = []       # delta* = displacement thickness distribution
        S.sa = []       # amplification factor/shear lag coeff distribution
        S.ue = []       # edge velocity (compressible) distribution
        S.uei = []      # inviscid edge velocity (compressible) distribution
        S.cf = []       # skin friction distribution
        S.Ret = []      # Re_theta distribution
        S.Hk = []       # kinematic shape parameter distribution

#-------------------------------------------------------------------------------
class Param:    # parameters
    def __init__(S):
        S.verb   = 1     # printing verbosity level (higher -> more verbose)
        S.rtol   = 1e-10 # residual tolerance for Newton
        S.autocont = True # if a point fails, approach it from easier angles of attack
        S.niglob = 50    # maximum number of global iterations
        S.doplot = False  # set True to plot results after each solution
        S.axplot = []    # plotting axes (for more control of where plots go)

        # viscous parameters
        S.blmodel = 'nfoil' # 'nfoil': original closures; 'xfoil': exactly those of XFOIL 6.99
        S.ncrit  = 9.0   # critical amplification factor
        S.Cuq    = 1.0   # scales the uq term in the shear lag equation
        S.Dlr    = 0.9   # wall/wake dissipation length ratio
        S.SlagK  = 5.6   # shear lag constant

        # optional model upgrades for thick airfoils; the defaults are the XFOIL model
        S.klag     = 'const' # shear lag: 'const' (SlagK), 'rfoil', 'rfoil2025', 'qfoil' (depend on Hk)
        S.xctwake  = 1.      # multiplies the equilibrium shear stress in the wake (4 in RFOIL)
        S.lwgap    = 2.5     # length of the dead-air region behind a blunt TE, in base heights
        S.dragcorr = 0.      # drag correction factor g (Ramanujam et al. 2016), or 'auto'; 0 = none

        # initial Ctau after transition
        S.CtauC  = 1.8   # Ctau constant
        S.CtauE  = 3.3   # Ctau exponent

        # G-beta locus: G = GA*sqrt(1+GB*beta) + GC/(H*Rt*sqrt(cf/2))
        S.GA     = 6.7   # G-beta A constant
        S.GB     = 0.75  # G-beta B constant
        S.GC     = 18.0  # G-beta C constant

        # operating conditions and thermodynamics
        S.Minf   = 0.    # freestream Mach number
        S.Vinf   = 0.    # freestream speed
        S.muinf  = 0.    # freestream dynamic viscosity
        S.mu0    = 0.    # stagnation dynamic viscosity
        S.rho0   = 1.    # stagnation density
        S.H0     = 0.    # stagnation enthalpy
        S.Tsrat  = 0.35  # Sutherland Ts/Tref
        S.gam    = 1.4   # ratio of specific heats
        S.KTb    = 1.    # Karman-Tsien beta = sqrt(1-Minf^2)
        S.KTl    = 0.    # Karman-Tsien lambda = Minf^2/(1+KTb)^2
        S.cps    = 0.    # sonic cp

        # forced transition x/c locations (1.0 = natural transition only, 0 = fully turbulent)
        S.Retrip = 100.  # forced transition acts only where Re_theta is at least this (200 if fully
                         # turbulent). If a point fails, 200 and 320 are tried; M.glob.retrip: value used
        S.xftu   = 1.0   # upper surface forced transition x/c
        S.xftl   = 1.0   # lower surface forced transition x/c

    def upgrade(S):
        # model recommended for wind-turbine sections: RFOIL's G-beta constants, shear lag that
        # depends on Hk, and drag correction.  See the README for the comparison with measurements
        S.GA, S.GB, S.klag, S.dragcorr = 6.75, 0.83, 'rfoil2025', 'auto'


#-------------------------------------------------------------------------------
class nfoil:
    def __init__(M, coords=None, naca='0012', npanel=199):
        M.version = '2026-12-27'   # version
        M.geom = Geom()            # geometry
        M.foil = Panel()           # airfoil panels
        M.wake = Panel()           # wake panels
        M.oper = Oper()            # operating conditions
        M.isol = Isol()            # inviscid solution variables
        M.vsol = Vsol()            # viscous solution variables
        M.glob = Glob()            # global system variables
        M.post = Post()            # post-processing quantities
        M.param = Param()          # parameters
        if coords is not None:
            set_coords(M, coords)
        else: 
            naca_points(M, naca)
        make_panels(M, npanel, None)

    # set operating conditions
    def setoper(M, alpha=None, cl=None, Re=None, Ma=None, visc=None):
        if alpha is not None:
            M.oper.alpha = alpha
            if cl is None: M.oper.givencl = False
        if cl is not None: 
            M.oper.cltgt = cl
            M.oper.givencl = True
        if Re is not None:
            M.oper.Re = Re
            M.oper.viscous = True
        if Ma is not None:
            M.oper.Ma = Ma
        if visc is not None:
            if (visc is not M.oper.viscous): clear_solution(M)
            M.oper.viscous = visc

    # solve a sequence of angles of attack; returns a dictionary of arrays
    def polar(M, alphas, **kw):
        return solve_polar(M, alphas, **kw)

    # solve current point
    def solve(M):
        with blas_limit():
            if M.oper.viscous:
                solve_viscous(M)
            else:
                solve_inviscid(M)
        if (M.param.doplot): plot_results(M)

    # geometry functions
    def geom_flap(M, xzhinge, eta):
        mgeom_flap(M, xzhinge, eta) # add a flap
    def geom_addcamber(M, zcamb):
        mgeom_addcamber(M, zcamb) # increment camber
    def geom_derotate(M):
        mgeom_derotate(M) # derotate: make chordline horizontal
    


# ============ INPUT, OUTPUT, UTILITY ==============

#-------------------------------------------------------------------------------
def vprint(param, verb, *args):
    if (verb <= param.verb): print(*args)

#-------------------------------------------------------------------------------
@njit(cache=True)
def sind(alpha):
    return np.sin(alpha*np.pi/180.)

#-------------------------------------------------------------------------------
@njit(cache=True)
def cosd(alpha):
    return np.cos(alpha*np.pi/180.)

#-------------------------------------------------------------------------------
@njit(cache=True)
def norm2(x):
    return np.linalg.norm(x)

#-------------------------------------------------------------------------------
@njit(cache=True)
def dist(a,b):
    return np.sqrt(a**2 + b**2)

#-------------------------------------------------------------------------------
@njit(cache=True)
def atan2(y, x):
    return np.arctan2(y,x)


# ============ PLOTTING AND POST-PROCESSING  ==============


#-------------------------------------------------------------------------------
def plot_cpplus(ax, M):
    # makes a cp plot with outputs printed
    # INPUT
    #   M : nfoil structure
    # OUTPUT
    #   cp plot on current axes
    
    chord = M.geom.chord
    x = M.foil.x[0,:].copy()
    N = M.foil.N
    xrng = np.array([-.1,1.4])*chord;
    if (M.oper.viscous):
        x = np.concatenate((x, M.wake.x[0,:]))
        colors = ['red', 'blue', 'black']
        for si in range(3):
            Is = M.vsol.Is[si]
            ax.plot(x[Is], M.post.cp[Is], '-', color=colors[si], linewidth=2)
            ax.plot(x[Is], M.post.cpi[Is], '--', color=colors[si], linewidth=2) 
    else:
        ax.plot(x, M.post.cp, '-', color='blue', linewidth=2)

    if (M.oper.Ma > 0) and (M.param.cps > (min(M.post.cp)-.2)):
        ax.plot([xrng[0], chord], M.param.cps*[1,1], '--', color='black', linewidth=2)
        ax.text(0.8*chord, M.param.cps-0.1, r'sonic $c_p$', fontsize=18)
    
    ax.set_xlim(xrng)
    ax.invert_yaxis()
    ax.set_ylabel(r'$c_p$', fontsize=18)
    ax.tick_params(labelsize=14)
    ax.spines['bottom'].set_position('zero')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # output text box
    textstr = '\n'.join((
        r'\underline{%s}'%(M.geom.name),
        r'$\textrm{Ma} = %.4f$'%(M.oper.Ma),
        r'$\alpha = %.2f^{\circ}$'%(M.oper.alpha),
        r'$c_{\ell} = %.4f$'%(M.post.cl),
        r'$c_{m} = %.4f$'%(M.post.cm),
        r'$c_{d} = %.6f$'%(M.post.cd)))
    ax.text(0.74, 0.97, textstr, transform=ax.transAxes, fontsize=16,
            verticalalignment='top')

    if (M.oper.viscous):
        textstr = '\n'.join((
            r'$\textrm{Re} = %.1e$'%(M.oper.Re),
            r'$c_{df} = %.5f$'%(M.post.cdf),
            r'$c_{dp} = %.5f$'%(M.post.cdp)))
        ax.text(0.74, 0.05, textstr, transform=ax.transAxes, fontsize=16,
                verticalalignment='top')


#-------------------------------------------------------------------------------
def plot_airfoil(ax, M):
    # makes an airfoil plot
    # INPUT
    #   ax : axes on which to plot
    #   M : nfoil structure
    # OUTPUT
    #   airfoil plot on given axes

    chord = M.geom.chord;
    xz = M.foil.x.copy()
    if (M.oper.viscous): xz = np.hstack((xz, M.wake.x))
    xrng = np.array([-.1,1.4])*chord;
    ax.plot(xz[0,:], xz[1,:], '-', color='black', linewidth=1)
    ax.axis('equal'); ax.set_xlim(xrng); ax.axis('off')  

#-------------------------------------------------------------------------------
def mplot_boundary_layer(ax, M):
    # makes a plot of the boundary layer
    # INPUT
    #   ax : axes on which to plot
    #   M : nfoil structure
    # OUTPUT
    #   boundary layer plot on given axes
    if (not M.oper.viscous): return
    xz = np.hstack((M.foil.x, M.wake.x))
    x = xz[0,:]; N = M.foil.N
    ds = M.post.ds  # displacement thickness
    rl = 0.5*(1+(ds[0]-ds[N-1])/ds[N]); ru = 1-rl
    t = np.hstack((M.foil.t, M.wake.t))  # tangents
    n = np.vstack((-t[1,:], t[0,:])) # outward normals
    for i in range(n.shape[1]): n[:,i] /= norm2(n[:,i])
    xzd = xz + n*ds; # airfoil + delta*
    ctype = ['red', 'blue', 'black']
    for i in range(4):
        si = i;
        if (si==2): xzd = xz + n*ds*ru
        if (si==3): xzd, si = xz - n*ds*rl, 2
        Is = M.vsol.Is[si]
        ax.plot(xzd[0,Is], xzd[1,Is], '-', color=ctype[si], linewidth=2)

#-------------------------------------------------------------------------------
def boundary_layer(M, side='upper'):
    # boundary layer of one side, from the leading to the trailing edge
    # INPUT
    #   M    : nfoil class with a viscous solution
    #   side : 'upper' or 'lower'
    # OUTPUT
    #   object with arrays x, z, theta, dstar, delta (thickness), Hk, Ret, cf, ue, turb, the unit
    #   vectors t (along the flow) and n (outwards), 2xn, and xsep, the x at which the
    #   turbulent layer separates (None if it does not)
    assert M.oper.viscous and len(M.post.th), 'no viscous solution'
    up = side == 'upper'; I = np.array(M.vsol.Is[1 if up else 0]); I = I[np.argmin(M.foil.x[0, I]):]
    p = M.post; B = SimpleNamespace(x=M.foil.x[0, I], z=M.foil.x[1, I], theta=p.th[I], dstar=p.ds[I], Hk=p.Hk[I],
                                    Ret=p.Ret[I], cf=p.cf[I], ue=p.ue[I], turb=np.asarray(M.vsol.turb)[I].astype(bool))
    B.delta = np.minimum(B.theta*(3.15+1.72/(B.Hk-1))+B.dstar, 12*B.theta)
    t = M.foil.t[:, I]; t = t/np.hypot(*t); B.n = np.array([-t[1], t[0]]); B.t = t if up else -t
    k = np.flatnonzero(B.turb[:-1] & (B.cf[:-1] > 0) & (B.cf[1:] <= 0))
    B.xsep = float(np.interp(0, [B.cf[k[0]+1], B.cf[k[0]]], [B.x[k[0]+1], B.x[k[0]]])) if len(k) else None
    return B


#-------------------------------------------------------------------------------
def velocity_profile(Hk, Ret, cf):
    # turbulent velocity profile with a given shape parameter, Re_theta and cf (based on ue).
    # The method does not compute it: it is that of Swafford (AIAA J. 21, 1983), with the two
    # constants of its outer part that give the displacement and momentum thicknesses
    # OUTPUT: y/theta, u/ue (None if there is no solution)
    y = np.append(0, np.geomspace(1e-4, 80, 900)); ly = np.log(np.maximum(y, 1e-99))
    ut = np.sqrt(abs(cf)/2); wall = np.sign(cf)*ut/0.09
    def u(q):
        outer = np.sqrt(np.tanh(np.exp(np.minimum(np.exp(min(q[1], 5.))*(ly-q[0]), 3.))))     # tanh((y/a)^b)^(1/2)
        return wall*np.arctan(0.09*Ret*ut*y)+(1-wall*np.pi/2)*outer
    def error(q): return trapezoid(1-u(q), y)-Hk, trapezoid(u(q)*(1-u(q)), y)-1
    q, info, ok, _ = fsolve(error, (log(Hk+2), log(3)), full_output=True)
    return y, u(q) if ok == 1 and np.abs(error(q)).max() < 1e-6 else None


#-------------------------------------------------------------------------------
def plot_profiles(ax, M, side='upper', stations=(0.2, 0.35, 0.5, 0.62, 0.73, 0.82, 0.91, 1), scale=0.075):
    # draws the airfoil with the edge of the boundary layer, delta* and velocity profiles.
    # The profiles are assumed, not computed: see velocity_profile
    # INPUT
    #   ax, M    : axes and nfoil class with a viscous solution
    #   side     : 'upper' or 'lower'
    #   stations : x/c of the profiles.  Those in laminar flow are not drawn
    #   scale    : length of u = ue, in chords
    B = boundary_layer(M, side); c = M.geom.chord; xz = np.array([B.x, B.z]); x0 = M.foil.x[0].min()
    ax.fill(*M.foil.x, color='0.85', ec='k', lw=0.8)
    edge = xz+B.n*B.delta
    ax.plot(*edge, '-', color='C0', label=r'$\delta$')
    ax.plot(*(xz+B.n*B.dstar), '--', color='C2', label=r'$\delta^*$')
    label = r'$u$ (assumed)'
    for s in stations:
        k = np.argmin(abs(B.x-x0-s*c))
        if not B.turb[k]: continue
        y, u = velocity_profile(B.Hk[k], B.Ret[k], B.cf[k]*(M.param.Vinf/B.ue[k])**2)
        if u is None: continue
        m = y*B.theta[k] <= B.delta[k]; y = y[m]
        foot = xz[:, [k]]+B.n[:, [k]]*B.theta[k]*y; vel = scale*c*B.t[:, [k]]*u[m]
        ax.plot(*foot, 'k-', lw=0.5); ax.plot(*(foot+vel), '-', color='C1', lw=1.2, label=label); label = None
        j = [np.argmin(abs(y-h)) for h in np.linspace(0.08, 1, 7)*y[-1]]
        ax.quiver(*foot[:, j], *vel[:, j], angles='xy', scale_units='xy', scale=1, width=0.0012,
                  headwidth=5, headlength=6, color='C1')
    lo, hi = min(M.foil.x[1].min(), edge[1].min())-0.04*c, max(M.foil.x[1].max(), edge[1].max())+0.04*c
    if B.xsep is not None:                     # the label goes on the other side of the airfoil
        up = side == 'upper'; O = boundary_layer(M, 'lower' if up else 'upper'); d = -0.05*c if up else 0.05*c
        zt = np.interp(B.xsep, O.x, O.z+O.n[1]*O.delta)+d; lo, hi = min(lo, zt-0.05*c), max(hi, zt+0.05*c)
        ax.annotate('separation', (B.xsep, np.interp(B.xsep, B.x, B.z)), (B.xsep, zt), fontsize='small',
                    ha='center', va='center', arrowprops={'arrowstyle': '->', 'lw': 0.7})
    ax.set(xlabel='$x/c$' if c == 1 else '$x$', ylabel='$z/c$' if c == 1 else '$z$', aspect='equal',
           xlim=(x0-0.03*c, x0+1.13*c), ylim=(lo, hi))
    for a in (ax.xaxis, ax.yaxis): a.set_major_locator(plt.MultipleLocator(0.1*c))     # square grid


#-------------------------------------------------------------------------------
def plot_results(M):
    # makes a summary results plot with cp, airfoil, BL delta, outputs
    # INPUT
    #   M : nfoil structure
    # OUTPUT
    #   summary results plot as a new figure  
    
    assert M.post.cp is not None, 'no cp for results plot'
 
    # figure parameters
    plt.rcParams["figure.figsize"] = [8, 7]
    plt.rcParams["figure.autolayout"] = True
    plt.rcParams['text.usetex'] = True

    # figure
    f = plt.figure()
    ax1 = f.add_subplot(111)
    gs = gridspec.GridSpec(4, 1)
    ax1.set_position(gs[0:3].get_position(f))
    ax1.set_subplotspec(gs[0:3])
    ax2 = f.add_subplot(gs[3])
    f.tight_layout()
    plt.show(block = M.post.rfile is None)
  
    # cp plot
    plot_cpplus(ax1, M)

    # airfoil plot
    plot_airfoil(ax2, M)
    
    # # BL thickness
    mplot_boundary_layer(ax2, M)

    if (M.post.rfile is not None): plt.savefig(M.post.rfile)


#-------------------------------------------------------------------------------
@njit(cache=True)
def _calc_force_inviscid_jit(foil_x, cp, cp_ue, xref, alpha, chord, N):
    sa = np.sin(alpha * np.pi / 180.0)
    ca = np.cos(alpha * np.pi / 180.0)
    cl = 0.0; cm = 0.0; cdpi = 0.0; cl_alpha = 0.0
    cl_ue = np.zeros(N)
    for i0 in range(1, N+1):
        if i0 == N:
            i, ip = 0, N-1
        else:
            i, ip = i0, i0-1
        x1_0, x1_1 = foil_x[0, ip], foil_x[1, ip]
        x2_0, x2_1 = foil_x[0, i],  foil_x[1, i]
        dxv0 = x2_0 - x1_0; dxv1 = x2_1 - x1_1
        dx1_0 = x1_0 - xref[0]; dx1_1 = x1_1 - xref[1]
        dx2_0 = x2_0 - xref[0]; dx2_1 = x2_1 - xref[1]
        dx1nds = dxv0*dx1_0 + dxv1*dx1_1
        dx2nds = dxv0*dx2_0 + dxv1*dx2_1
        dx = -dxv0*ca - dxv1*sa
        dz =  dxv1*ca - dxv0*sa
        cp1, cp2 = cp[ip], cp[i]
        cpbar = 0.5*(cp1 + cp2)
        cl += dx*cpbar
        cl_ue[ip] += dx*0.5*cp_ue[ip]
        cl_ue[i]  += dx*0.5*cp_ue[i]
        cl_alpha += cpbar*(sa*dxv0 - ca*dxv1)*np.pi/180.0
        cm += cp1*dx1nds/3.0 + cp1*dx2nds/6.0 + cp2*dx1nds/6.0 + cp2*dx2nds/3.0
        cdpi += dz*cpbar
    cl /= chord; cm /= chord**2; cdpi /= chord
    return cl, cm, cdpi, cl_alpha, cl_ue

def calc_force(M):
    # calculates force and moment coefficients
    # INPUT
    #   M : nfoil structure with solution (inviscid or viscous)
    # OUTPUT
    #   M.post values are filled in
    # DETAILS
    #   lift/moment are computed from a panel pressure integration
    #   the cp distribution is stored as well

    chord = M.geom.chord; xref = M.geom.xref  # chord and ref moment point
    Vinf = M.param.Vinf; rho = M.oper.rho; alpha = M.oper.alpha
    qinf = 0.5*rho*Vinf**2  # dynamic pressure
    N = M.foil.N  # number of points on the airfoil

    # calculate the pressure coefficient at each node
    K = (Vinf, M.param.Minf, M.param.KTl, M.param.KTb)
    uei = get_ueinv(M)
    ue = M.glob.U[3,:] if M.oper.viscous else uei
    cp, cp_ue = get_cp(ue, *K); M.post.cp = cp
    M.post.cpi, _ = get_cp(uei, *K)  # inviscid cp

    # lift, moment, near-field pressure cd coefficients by cp integration
    M.post.cl, M.post.cm, M.post.cdpi, M.post.cl_alpha, M.post.cl_ue = _calc_force_inviscid_jit(
        M.foil.x, cp, cp_ue, xref, alpha, chord, N)

    # viscous contributions
    cd, cdf = 0, 0
    if (M.oper.viscous):
        # Squire-Young relation for total drag (extrapolates theta from end of wake)
        th, ds, _, uw = M.glob.U[:,M.vsol.Is[2][-1]] # state at the end of the wake
        uk = get_uk(uw, *K[:3])
        r = uk/Vinf; V = secondary(M); g = drag_factor(M); thinf = th
        if g > 0. and r < 1.:
            # momentum thickness referred to Vinf instead of ue (eqs. 7-10 of the same paper):
            # with H1 = (delta-ds)/th, thinf/th = r*H1 - r^2*(H1-1), and H1 scaled by g
            H1 = 3.15 + 1.72/(max(V[HK][-1], 1.001)-1.)
            thinf = th*(1. + (1.-r)*(r*(g*H1-1.)-1.))
        cd = 2.0*thinf/chord*r**((5.0+ds/th)/2.0)
        # skin friction drag
        t = np.array([cosd(alpha), sind(alpha)])
        uk = V[UK]
        tau = 0.5*density(M, V[M2])*V[CF]*uk**2
        Df = 0.
        for si in range(2):
            Is = np.array(M.vsol.Is[si])
            x = np.vstack((M.isol.xstag, M.foil.x[:,Is].T)) @ t
            tw = np.r_[0., tau[Is]]
            Df += 0.5*np.sum((tw[1:]+tw[:-1])*np.diff(x))
        cdf = Df/(qinf*chord)

    # store results
    M.post.cd, M.post.cdf, M.post.cdp = cd, cdf, cd-cdf

    # print out current values
    vprint(M.param, 1, '  alpha=%.2fdeg, cl=%.6f, cm=%.6f, cdpi=%.6f, cd=%.6f, cdf=%.6f, cdp=%.6f'%(
        M.oper.alpha, M.post.cl, M.post.cm, M.post.cdpi, M.post.cd, M.post.cdf, M.post.cdp))


#-------------------------------------------------------------------------------
@njit(cache=True)
def _secondary(U, wgap, turb, N, P):
    n = U.shape[1]; V = np.zeros((NV,5)); out = np.zeros((NV,n))
    for j in range(n):
        g = wgap[j-N] if j >= N else 0.
        blvar(V, U[0,j], U[1,j]-g, U[2,j], U[3,j], turb[j], j >= N, P)
        out[:,j] = V[:,0]
        # report the actual (unlimited) shape parameter
        kinematics(V, U[0,j], U[1,j]-g, U[3,j], j >= N, P)
        out[HK,j] = V[HK,0]
    return out

def secondary(M):
    # secondary boundary-layer variables at all nodes; rows as indexed by HK, RET...
    return _secondary(M.glob.U, M.vsol.wgap, M.vsol.turb.astype(bool), M.foil.N, param_vector(M))

def density(M, M2):
    g1 = M.param.gam-1
    return M.param.rho0/(1+0.5*g1*M2)**(1/g1)

#-------------------------------------------------------------------------------
def get_cp(u, Vinf, Minf, KTl, KTb):
    # pressure coefficient (Karman-Tsien) and its derivative w.r.t. u
    cp = 1.0 - (u/Vinf)**2; cp_u = -2.0*u/Vinf**2
    if Minf > 0.0:
        c = 0.5*KTl*(1.0+KTb); den = KTb + c*cp
        cp = cp/den; cp_u = cp_u*(1.0-cp*c)/den
    return cp, cp_u

#-------------------------------------------------------------------------------
def get_uk(u, Vinf, Minf, KTl):
    # Karman-Tsien corrected speed
    return u*(1.0-KTl)/(1.0-KTl*(u/Vinf)**2) if Minf > 0.0 else u


#-------------------------------------------------------------------------------
def get_distributions(M):
    # computes various distributions (quantities at nodes) and stores them in M.post
    # INPUT
    #   M  : nfoil class with a valid solution in M.glob.U
    # OUTPUT
    #   M.post : distribution quantities calculated
    # DETAILS
    #   Relevant for viscous solutions

    assert M.glob.U is not None, 'no global solution'
    p = M.param
    M.post.th = M.glob.U[0,:].copy()   # theta
    M.post.ds = M.glob.U[1,:].copy()   # delta*
    M.post.sa = M.glob.U[2,:].copy()   # amp or ctau
    V = secondary(M)
    M.post.ue = V[UK].copy()  # compressible edge velocity
    M.post.uei = get_ueinv(M)      # inviscid edge velocity
    M.post.cf = V[CF]*(V[UK]/p.Vinf)**2  # free-stream-based cf
    M.post.Ret = V[RET].copy()  # Re_theta
    M.post.Hk = V[HK].copy()    # kinematic shape factor



# ============ INVISCID FUNCTIONS ==============


#-------------------------------------------------------------------------------
def clear_solution(M):
    # clears inviscid/viscous solutions by re-initializing structures
    # INPUT
    #   M : nfoil structure
    # OUTPUT
    #   M : nfoil structure without inviscid or viscous solution
    # DETAILS

    M.isol = Isol()
    M.vsol = Vsol()
    M.glob = Glob()
    M.post = Post()
    M.wake.N = 0;
    M.wake.x = []
    M.wake.s = []
    M.wake.t = []


#-------------------------------------------------------------------------------
def solve_inviscid(M):
    # solves the inviscid system; the 0,90deg solutions are kept while the geometry is the same
    # INPUT
    #   M : nfoil structure
    # OUTPUT
    #   inviscid vorticity distribution is computed

    assert M.foil.N>0, 'No panels'
    M.oper.viscous = False
    init_thermo(M)
    build_gamma(M, M.oper.alpha)
    if M.oper.givencl: cltrim_inviscid(M)
    M.isol.sgnue = np.ones(M.foil.N)  # do not distinguish sign of ue if inviscid
    calc_force(M)
    M.glob.conv = True # no coupled system ... convergence is guaranteed

#-------------------------------------------------------------------------------
def cltrim_inviscid(M):
    # trims the angle of attack to match the target cl, inviscid flow
    sgn, M.isol.sgnue = M.isol.sgnue, np.ones(M.foil.N)
    P = param_vector(M)
    for it in range(30):
        q = M.isol.gam
        cp, cp_ue = get_cp(q, M.param.Vinf, M.param.Minf, M.param.KTl, M.param.KTb)
        cl, _, _, cl_a, cl_ue = _calc_force_inviscid_jit(M.foil.x, cp, cp_ue, M.geom.xref,
                                                         M.oper.alpha, M.geom.chord, M.foil.N)
        if abs(cl-M.oper.cltgt) < 1e-10: break
        a = M.oper.alpha
        q_a = (-M.isol.gamref[:,0]*sind(a) + M.isol.gamref[:,1]*cosd(a))*pi/180
        da = (M.oper.cltgt-cl)/(cl_a + cl_ue @ q_a)
        M.oper.alpha += min(max(da, -5.), 5.)
        set_gam(M)
    M.isol.sgnue = sgn

#-------------------------------------------------------------------------------
def set_gam(M):
    # combines the 0,90deg vortex strengths for the current angle of attack
    a = M.oper.alpha
    M.isol.gam = M.isol.gamref[:,0]*cosd(a) + M.isol.gamref[:,1]*sind(a)

#-------------------------------------------------------------------------------
def get_ueinv(M):
    # computes invicid tangential velocity at every node
    # INPUT
    #   M : nfoil structure
    # OUTPUT
    #   ueinv : inviscid velocity at airfoil and wake (if exists) points
    # DETAILS
    #   The airfoil velocity is computed directly from gamma
    #   The tangential velocity is measured + in the streamwise direction

    assert len(M.isol.gam) > 0, 'No inviscid solution'
    alpha = M.oper.alpha; cs = np.array([cosd(alpha), sind(alpha)])
    uea = M.isol.sgnue * np.dot(M.isol.gamref, cs)  # airfoil
    if (M.oper.viscous) and (M.wake.N > 0):
        uew = np.dot(M.isol.uewiref, cs)  # wake
        uew[0] = uea[-1]   # ensures continuity of upper surface and wake ue
    else:
        uew = np.array([])
    ueinv = np.concatenate((uea, uew))  # airfoil/wake edge velocity
    return ueinv.transpose()

#-------------------------------------------------------------------------------
def build_gamma(M, alpha):
    # builds and solves the inviscid linear system for alpha=0,90,input
    # INPUT
    #   M     : nfoil structure
    #   alpha : angle of attack (degrees)
    # OUTPUT
    #   M.isol.gamref : 0,90deg vorticity distributions at each node (Nx2)
    #   M.isol.gam    : gamma for the particular input angle, alpha
    #   M.isol.AIC,LU : aerodynamic influence coefficient matrix and its factorization
    # DETAILS
    #   Uses streamfunction approach: constant psi at each node
    #   Continuous linear vorticity distribution on the airfoil panels
    #   Enforces the Kutta condition at the TE
    #   Accounts for TE gap through const source/vorticity panels
    #   Accounts for sharp TE through a zero internal velocity condition on the bisector
    #   Everything but gam depends on the geometry only and is computed once

    if M.isol.LU is None:
        vprint(M.param,1, '\n <<< Solving the inviscid problem >>> \n')
        N, X = M.foil.N, M.foil.x
        t,hTE,dtdx,tcp,tdp = TE_info(X) # trailing-edge info
        nogap = (abs(hTE) < 1e-10*M.geom.chord) # indicates no TE gap
        A, B = airfoil_influence(X, tcp, tdp)
        rhs = np.zeros((N+1,2)); rhs[:N,0] = -X[1,:]; rhs[:N,1] = X[0,:]
        # sharp TE: the first and last nodes coincide, and so do their equations.  As in XFOIL,
        # replace the last one by zero internal velocity on the bisector, just inside the TE
        if (nogap):
            ds = min(norm2(X[:,1]-X[:,0]), norm2(X[:,-1]-X[:,-2]))
            M.isol.bis = np.r_[0.5*(X[:,0]+X[:,-1]) - 0.1*ds*t, t]
            a, B[N-1,:] = sharp_te_rows(X, *M.isol.bis)
            A[N-1,:] = np.r_[a, 0.]; rhs[N-1,:] = -t
        # Kutta condition
        A[N,  0] = 1
        A[N,N-1] = 1
        # Solve system for unknown vortex strengths
        M.isol.AIC, M.isol.LU, M.isol.nogap = A, lu_factor(A), nogap
        g = lu_solve(M.isol.LU, np.hstack((rhs, -B)))
        M.isol.gamref = g[:N,:2].copy() # last value is surf streamfunction
        M.isol.Bp = g[:N,2:]
    set_gam(M)


#-------------------------------------------------------------------------------
def build_wake(M):
    # builds wake panels from the inviscid solution, and the influence of all sources
    # INPUT
    #   M     : nfoil class with a valid inviscid solution (gam)
    # OUTPUT
    #   M.wake.N  : Nw, the number of wake points
    #   M.wake.x  : coordinates of the wake points (2xNw)
    #   M.wake.s  : s-values of wake points (continuation of airfoil) (1xNw)
    #   M.wake.t  : tangent vectors at wake points (2xNw)
    #   M.vsol.ue_mu : d(ue)/d(mass), unsigned ue and mass
    # DETAILS
    #   Constructs the wake path with a predictor-corrector method
    #   Point spacing is geometric; prescribed wake length and number of points
    #   airfoil panel sources are constant strength; wake panel sources are two-piece linear

    N, X, S = M.foil.N, M.foil.x, M.foil.s
    chord, Vinf, alpha = M.geom.chord, M.oper.Vinf, M.oper.alpha
    Nw = int(np.ceil(N/10 + 10*M.geom.wakelen)) # number of points on wake
    t,hTE,dtdx,tcp,tdp = TE_info(X)
    ds1 = 0.5*(S[1]-S[0] + S[N-1]-S[N-2])  # first nominal wake panel size
    sv = space_geom(ds1, M.geom.wakelen*chord, Nw) # geometrically-spaced points
    xy1, xyN = X[:,0], X[:,N-1] # airfoil TE points
    n = xyN-xy1; tw = np.array([n[1], -n[0]]) # normal and tangent
    if M.isol.nogap: tw = t
    assert tw[0] > 0, 'Wrong wake direction; ensure airfoil points are CCW'
    x0 = 0.5*(xy1 + xyN) + 1e-5*tw*chord  # first wake point, just behind TE
    ca, sa = cosd(alpha), sind(alpha)
    M.wake.x, M.wake.t, Cgam = trace_wake(X, M.isol.gam, tcp, tdp, Vinf*ca, Vinf*sa,
                                               x0[0], x0[1], sv)
    M.wake.N = Nw
    M.wake.s = S[N-1] + sv  # s-values on wake, measured as continuation of the airfoil
    # inviscid ue in the wake at 0,90deg
    M.isol.uewiref = Cgam @ M.isol.gamref + Vinf*M.wake.t.T
    M.isol.uewi = M.isol.uewiref @ np.array([ca, sa])
    M.isol.alpha_wake, M.isol.wakelen = alpha, M.geom.wakelen

    # ue_sigma = d(unsigned ue)/d(source) [(N+Nw) x (N+Nw-2)]
    Bw = wake_source_stream(X, M.wake.x)
    if M.isol.nogap: Bw[N-1,:] = sharp_te_wake_row(M.wake.x, *M.isol.bis)
    Bp = np.hstack((M.isol.Bp, -lu_solve(M.isol.LU, Bw)[:N,:]))
    Dw = Cgam @ Bp + wake_source_velocity(X, M.wake.x, M.wake.t)
    Dw[0,:] = Bp[-1,:]  # ensure first wake point has same ue as TE
    ue_sigma = np.vstack((Bp, Dw))
    # ue_mu = ue_sigma * d(source)/d(mass), source = dm/ds on each panel
    sa, sw = np.diff(S), np.diff(sv)
    M.vsol.dsource = (sa, sw)
    F = ue_sigma/np.r_[sa, sw]
    D = np.zeros((N+Nw, N+Nw))
    D[:,:N-1] -= F[:,:N-1];   D[:,1:N] += F[:,:N-1]
    D[:,N:-1] -= F[:,N-1:];   D[:,N+1:] += F[:,N-1:]
    M.vsol.ue_mu = D


#-------------------------------------------------------------------------------
def set_stag(M, Istag, u0, u1):
    # sets the stagnation point between nodes Istag and Istag+1, where the (positive)
    # edge velocities are u0 and u1, and all quantities that depend on it
    # OUTPUT
    #   M.isol.sstag, xstag : stagnation point location
    #   M.isol.sstag_ue     : linearization of sstag w.r.t. u0,u1
    #   M.isol.Istag, sgnue : adjacent nodes, sign of ue w.r.t. clockwise velocity
    #   M.isol.xi           : distance from the stagnation point
    #   M.vsol.Is           : node indices of the lower, upper, wake surfaces
    N, S = M.foil.N, M.foil.s
    I = [Istag, Istag+1]
    if I != M.isol.Istag or len(M.vsol.sgn) != N+M.wake.N:
        M.isol.Istag = I
        M.isol.sgnue = np.where(np.arange(N) <= Istag, -1., 1.)
        M.vsol.sgn = np.concatenate((M.isol.sgnue, np.ones(M.wake.N)))
        M.vsol.Is = [range(Istag,-1,-1), range(Istag+1,N), range(N,N+M.wake.N)]
    den = u0+u1; w1, w2 = u1/den, u0/den
    M.isol.sstag = w1*S[I[0]] + w2*S[I[1]]
    M.isol.xstag = w1*M.foil.x[:,I[0]] + w2*M.foil.x[:,I[1]]
    M.isol.sstag_ue = np.array([u1, -u0])*(S[I[1]]-S[I[0]])/(den*den)
    M.isol.xi = np.concatenate((abs(S-M.isol.sstag), M.wake.s-M.isol.sstag))


#-------------------------------------------------------------------------------
def stagpoint_find(M):
    # finds the LE stagnation point on the airfoil (using inviscid solution)
    g = M.isol.gam
    j = np.argmax(g > 0)
    assert 1 < j < M.foil.N-2, 'no stagnation point'
    set_stag(M, j-1, max(-g[j-1], 1e-6), max(g[j], 1e-6))


# ============ PANELING  ==============


#-------------------------------------------------------------------------------
def make_panels(M, npanel, stgt):
    # places panels on the current airfoil, as described by M.geom.xpoint
    # INPUT
    #   M      : nfoil class
    #   npanel : number of panels
    #   stgt   : optional target s values (e.g. for adaptation), or None
    # OUTPUT
    #   M.foil.N : number of panel points
    #   M.foil.x : coordinates of panel nodes (2xN)
    #   M.foil.s : arclength values at nodes (1xN)
    #   M.foil.t : tangent vectors, not normalized, dx/ds, dy/ds (2xN)
    # DETAILS
    #   Uses curvature-based point distribution on a spline of the points

    clear_solution(M) # clear any existing solution
    Ufac = 2;  # uniformity factor (higher, more uniform paneling)
    TEfac = 0.1; # Trailing-edge factor (higher, more TE resolution)
    M.foil.x, M.foil.s, M.foil.t = spline_curvature(M.geom.xpoint, npanel+1, Ufac, TEfac, stgt)
    M.foil.N = M.foil.x.shape[1]


#-------------------------------------------------------------------------------
@njit(cache=True)
def TE_info(X):
    # returns trailing-edge information for an airfoil with node coords X
    # INPUT
    #   X : node coordinates, ordered clockwise (2xN)
    # OUTPUT
    #   t    : bisector vector = average of upper/lower tangents, normalized
    #   hTE  : trailing edge gap, measured as a cross-section
    #   dtdx : thickness slope = d(thickness)/d(wake x)
    #   tcp  : |t cross p|, used for setting TE source panel strength
    #   tdp  : t dot p, used for setting TE vortex panel strength
    # DETAILS
    #   p refers to the unit vector along the TE panel (from lower to upper)

    t1 = X[:,  0]-X[:, 1]; t1 = t1/norm2(t1) # lower tangent vector
    t2 = X[:, -1]-X[:,-2]; t2 = t2/norm2(t2) # upper tangent vector
    t = 0.5*(t1+t2); t = t/norm2(t)  # average tangent; gap bisector
    s = X[:,-1]-X[:,0]  # lower to upper connector vector
    hTE = -s[0]*t[1] + s[1]*t[0]  # TE gap
    dtdx = t1[0]*t2[1] - t2[0]*t1[1] # sin(theta between t1,t2) approx dt/dx
    
    snorm = norm2(s)
    if snorm < 1e-15:
        p = np.array([-t[1], t[0]]) # arbitrary normal if zero gap
        tcp = 0.0
        tdp = 1.0
    else:
        p = s/snorm; # unit vector along TE panel
        tcp = abs(t[0]*p[1]-t[1]*p[0]); tdp = np.dot(t,p)

    return t, hTE, dtdx, tcp, tdp


#-------------------------------------------------------------------------------
def mgeom_flap(M, xzhinge, eta):
    # deploys a flap at hinge location xzhinge, with flap angle eta 
    # INPUTS
    #   M       : nfoil class containing an airfoil
    #   xzhinge : flap hinge location (x,z) as numpy array
    #   eta     : flap angle, positive = down, degrees
    # OUTPUTS
    #   M.foil.x : modified airfoil coordinates

    X = M.geom.xpoint; N = X.shape[1] # airfoil points
    xh = xzhinge[0]  # x hinge location

    # identify points on flap
    If = np.nonzero(X[0,:]>xh)[0]

    # rotate flap points
    R = np.array([[cosd(eta), sind(eta)], [-sind(eta), cosd(eta)]])
    for i in range(len(If)):
        X[:,If[i]] = xzhinge + R@(X[:,If[i]]-xzhinge)
  
    # remove flap points to left of hinge
    I = If[X[0,If]<xh]; I = np.setdiff1d(np.arange(N),I)
  
    # re-assemble the airfoil; note, chord length is *not* redefined
    M.geom.xpoint = X[:,I]; M.geom.npoint = M.geom.xpoint.shape[1] 
    
    # repanel
    if (M.foil.N > 0): make_panels(M, M.foil.N-1,None)
  
    # clear the solution
    clear_solution(M)


#-------------------------------------------------------------------------------
def mgeom_addcamber(M, xzcamb):
    # adds camber to airfoil from given coordinates
    # INPUTS
    #   M       : nfoil class containing an airfoil
    #   xzcamb  : (x,z) points on camberline increment, 2 x Nc
    # OUTPUTS
    #   M.foil.x : modified airfoil coordinates

    if (xzcamb.shape[0] > xzcamb.shape[1]): xzcamb = np.transpose(xzcamb)  

    X = M.geom.xpoint # airfoil points

    # interpolate camber delta, add to X
    dz = interp1d(xzcamb[0,:], xzcamb[1,:], 'cubic', )(X[0,:])
    X[1,:] += dz;
    
    # store back in M.geom
    M.geom.xpoint = X; M.geom.npoint = M.geom.xpoint.shape[1] 

    # repanel
    if (M.foil.N > 0): make_panels(M, M.foil.N-1,None)
  
    # clear the solution
    clear_solution(M)


#-------------------------------------------------------------------------------
def mgeom_derotate(M):
    # derotates airfoil about leading edge to make chordline horizontal
    # INPUTS
    #   M       : nfoil class containing an airfoil
    # OUTPUTS
    #   M.foil.x : modified airfoil coordinates

    X = M.geom.xpoint; N = X.shape[1] # airfoil points
  
    xLE = X[:,np.argmin(X[0,:])] # LE point
    xTE = 0.5*(X[:,0] + X[:,N-1])  # TE "point"
  
    theta = atan2(xTE[1]-xLE[1], xTE[0]-xLE[0]) # rotation angle
    R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    for i in range(N):
        X[:,i] = xLE + R@(X[:,i]-xLE)

    # store back in M.geom
    M.geom.xpoint = X; M.geom.npoint = M.geom.xpoint.shape[1] 

    # repanel
    if (M.foil.N > 0): make_panels(M, M.foil.N-1,None)
  
    # clear the solution
    clear_solution(M)


#-------------------------------------------------------------------------------
def space_geom(dx0, L, Np):
    # spaces Np points geometrically from [0,L], with dx0 as first interval
    # INPUTS
    #   dx0 : first interval length
    #   L   : total domain length
    #   Np  : number of points, including endpoints at 0,L
    # OUTPUTS
    #   x   : point locations (1xN)
    
    assert Np>1, 'Need at least two points for spacing.'
    N = Np - 1 # number of intervals
    # L = dx0 * (1 + r + r^2 + ... r^{N-1}) = dx0*(r^N-1)/(r-1)
    # let d = L/dx0, and for a guess, consider r = 1 + s
    # The equation to solve becomes d*s  = (1+s)^N - 1
    # Initial guess: (1+s)^N ~ 1 + N*s + N*(N-1)*s^2/2 + N*(N-1)*(N-2)*s^3/3
    d = L/dx0; a = N*(N-1.)*(N-2.)/6.; b = N*(N-1.)/2.; c = N-d
    disc = max(b*b-4.*a*c, 0.); r = 1 + (-b+np.sqrt(disc))/(2*a)
    for k in range(10):
        R = r**N -1-d*(r-1); R_r = N*r**(N-1)-d; dr = -R/R_r
        if (abs(dr)<1e-6): break
        r -= R/R_r
    return np.r_[0,np.cumsum(dx0*r**(np.array(range(N))))]
  

#-------------------------------------------------------------------------------
def open_base(X):
    # removes points that lie on a blunt trailing-edge base
    # INPUT/OUTPUT
    #   X : coordinates from the lower to the upper trailing edge, 2 x npoint
    # DETAILS
    #   Coordinate files of blunt (e.g. wind-turbine) airfoils often close the contour with
    #   points on the base.  The solver models the base with a trailing-edge panel, so the
    #   contour must start and end at the corners.

    c = max(X[0,:]) - min(X[0,:]); xte = max(X[0,:])
    def corner(Y):
        k = 0
        while k < Y.shape[1]//4 and Y[0,k] > xte-0.02*c:
            dx, dz = abs(Y[:,k+1]-Y[:,k])
            if dz <= 2.*dx: break   # no longer on the base
            k += 1
        return k
    i, j = corner(X), corner(X[:,::-1])
    Y = X[:,i:X.shape[1]-j]
    return Y if (i or j) and np.hypot(*(Y[:,-1]-Y[:,0])) > 1e-3*c else X

#-------------------------------------------------------------------------------
def set_coords(M, X):
    # sets geometry from coordinate matrix
    # INPUTS
    #   M : nfoil class
    #   X : matrix whose rows or columns are (x,z) points, CW or CCW
    # OUTPUTS
    #   M.geom.npoint : number of points
    #   M.geom.xpoint : point coordinates (2 x npoint)
    #   M.geom.chord  : chord length
    # DETAILS
    #   Coordinates should start and end at the trailing edge
    #   Trailing-edge point must be repeated if sharp
    #   Points can be clockwise or counter-clockwise (will detect and make CW)

    if (X.shape[0] > X.shape[1]): X = X.transpose()

    # ensure CCW
    A = 0.;
    for i in range(X.shape[1]-1): A += (X[0,i+1]-X[0,i])*(X[1,i+1]+X[1,i])
    if (A<0): X = np.fliplr(X)
    X = open_base(np.array(X, dtype=float))

    # store points in M
    M.geom.npoint = X.shape[1]
    M.geom.xpoint = X;
    M.geom.chord = max(X[0,:]) - min(X[0,:])


#-------------------------------------------------------------------------------
def naca_points(M, digits):
    # calculates coordinates of a NACA 4-digit airfoil, stores in M.geom
    # INPUTS
    #   M      : nfoil class
    #   digits : character array containing NACA digits
    # OUTPUTS
    #   M.geom.npoint : number of points
    #   M.geom.xpoint : point coordinates (2 x npoint)
    #   M.geom.chord  : chord length
    # DETAILS
    #   Uses analytical camber/thickness formulas

    M.geom.name = 'NACA ' + digits
    N, te = 100, 1.5  # points per side and trailing-edge bunching factor
    f = np.linspace(0,1,N+1)  # linearly-spaced points between 0 and 1
    x = 1 - (te+1)*f*(1-f)**te - (1-f)**(te+1)  # bunched points, x, 0 to 1

    # normalized thickness, gap at trailing edge (use -.1035*x**4 for no gap)
    t = .2969*np.sqrt(x) - .126*x - .3516*x**2 + .2843*x**3 - .1015*x**4;
    tmax = float(digits[-2:])*.01 # max thickness
    t = t*tmax/.2;
  
    if (len(digits)==4):
        # 4-digit series
        m, p = float(digits[0])*.01, float(digits[1])*.1
        c = m/(1-p)**2 * ((1-2.*p)+2.*p*x-x**2)
        for i in range(len(x)): 
            if x[i] < p: c[i] = m/p**2*(2*p*x[i]-x[i]**2)
    elif (len(digits)==5):
        # 5-digit series
        n = float(digits[1])
        valid = digits[0]=='2' and digits[2]=='0' and n>0 and n<6
        assert valid, '5-digit NACA must begin with 2X0, X in 1-5'
        mv = [.058, .126, .2025, .29, .391]; m = mv[int(n)-1];
        cv = [361.4, 51.64, 15.957, 6.643, 3.23]; cc = cv[int(n)-1];
        c = (cc/6.)*(x**3 - 3*m*x**2 + m**2*(3-m)*x);
        for i in range(len(x)): 
            if x[i] > m: c[i] = (cc/6.)*m**3*(1-x[i]);
    else:
        raise ValueError('Provide 4 or 5 NACA digits')
    
    zu = c + t; zl = c - t  # upper and lower surfaces
    xs = np.concatenate((np.flip(x), x[1:])) # x points
    zs = np.concatenate((np.flip(zl), zu[1:])) # z points

    # store points in M
    M.geom.npoint = len(xs)
    M.geom.xpoint = np.vstack((xs,zs))
    M.geom.chord = max(xs) - min(xs)


#-------------------------------------------------------------------------------
def spline_curvature(Xin, N, Ufac, TEfac, stgt):
    # Splines 2D points in Xin and samples using curvature-based spacing 
    # INPUT
    #   Xin   : points to spline
    #   N     : number of points = one more than the number of panels
    #   Ufac  : uniformity factor (1 = normal; > 1 means more uniform distribution)
    #   TEfac : trailing-edge resolution factor (1 = normal; > 1 = high; < 1 = low)
    #   stgt  : optional target s values
    # OUTPUT
    #   X  : new points (2xN)
    #   S  : spline s values (N)
    #   XS : spline tangents (2xN)
  
    # min/max of given points (x-coordinate)
    xmin, xmax = min(Xin[0,:]), max(Xin[0,:])
  
    # spline given points
    PP = spline2d(Xin)

    # curvature-based spacing on geom
    nfine = 501
    s = np.linspace(0,PP['X'].x[-1],nfine)
    xyfine = splineval(PP, s)
    PPfine = spline2d(xyfine)
  
    if (stgt is None):
        s = PPfine['X'].x
        sk = np.zeros(nfine)
        xq, wq = quadseg()
        ds = np.diff(s)
        st = xq[:,None]*ds
        px, py = PPfine['X'].c, PPfine['Y'].c
        xss = 6.0*px[0]*st + 2.0*px[1]
        yss = 6.0*py[0]*st + 2.0*py[1]
        skint = 0.01*Ufac + 0.5*(wq @ np.sqrt(xss*xss + yss*yss))*ds
        # force TE resolution
        xx = (0.5*(xyfine[0,:-1]+xyfine[0,1:])-xmin)/(xmax-xmin) # close to 1 means at TE
        skint = skint + TEfac*0.5*np.exp(-100*(1.0-xx))
        sk[1:] = np.cumsum(skint)

        # offset by fraction of average to avoid problems with zero curvature
        sk = sk + 2.0*sum(sk)/nfine
    
        # arclength values at points
        skl = np.linspace(min(sk), max(sk), N)
        s = interp1d(sk, s, 'cubic')(skl)
    else:
        s = stgt
    
    # new points
    X, S, XS  = splineval(PPfine, s), s, splinetan(PPfine, s)

    return X, S, XS


#-------------------------------------------------------------------------------
def spline2d(X):
    # splines 2d points
    # INPUT
    #   X : points to spline (2xN)
    # OUTPUT
    #   PP : two-dimensional spline structure 
  
    N = X.shape[1]; S = np.zeros(N)

    # estimate the arclength and spline x, y
    S[1:] = np.cumsum(np.hypot(np.diff(X[0,:]), np.diff(X[1,:])))
    PPX, PPY = CubicSpline(S,X[0,:]), CubicSpline(S,X[1,:])
  
    # re-integrate to true arclength via several passes
    xq, wq = quadseg()
    for ipass in range(10):
        ds = np.diff(S); st = xq[:,None]*ds
        px, py = PPX.c, PPY.c
        xs = 3.0*px[0]*st*st + 2.0*px[1]*st + px[2]
        ys = 3.0*py[0]*st*st + 2.0*py[1]*st + py[2]
        sint = (wq @ np.sqrt(xs*xs + ys*ys))*ds
        S[1:] = np.cumsum(sint)
        PPX, PPY = CubicSpline(S,X[0,:]), CubicSpline(S,X[1,:])
        if max(abs(sint-ds)) < 1e-13*S[-1]: break

    return {'X':PPX, 'Y':PPY}
  
  
#-------------------------------------------------------------------------------
def splineval(PP, S):
    # evaluates 2d spline at given S values
    # INPUT
    #   PP : two-dimensional spline structure 
    #   S  : arclength values at which to evaluate the spline
    # OUTPUT
    #   XY : coordinates on spline at the requested s values (2xN)

    return np.vstack((PP['X'](S), PP['Y'](S)))


#-------------------------------------------------------------------------------
def splinetan(PP, S):
    # evaluates 2d spline tangent (not normalized) at given S values
    # INPUT
    #   PP  : two-dimensional spline structure 
    #   S   : arclength values at which to evaluate the spline tangent
    # OUTPUT
    #   XYS : dX/dS and dY/dS values at each point (2xN)
    
    DPX = PP['X'].derivative()
    DPY = PP['Y'].derivative()
    return np.vstack((DPX(S), DPY(S)))
  

#-------------------------------------------------------------------------------
def quadseg():
    # Returns quadrature points and weights for a [0,1] line segment
    # INPUT
    # OUTPUT
    #   x : quadrature point coordinates (1d)
    #   w : quadrature weights
    
    x = np.array([ 0.046910077030668, 0.230765344947158, 0.500000000000000,
                   0.769234655052842, 0.953089922969332])
    w = np.array([ 0.118463442528095, 0.239314335249683, 0.284444444444444,
                   0.239314335249683, 0.118463442528095])

    return x, w



# ============ VISCOUS FUNCTIONS ==============

#-------------------------------------------------------------------------------
def init_thermo(M):
    # initializes thermodynamics variables in param structure
    # INPUT
    #   M  : nfoil class with oper structure set
    # OUTPUT
    #   M.param fields filled in based on M.oper
    #   Gets ready for compressibilty corrections if M.oper.Ma > 0

    g = M.param.gam; gmi = g-1
    rhoinf = M.oper.rho  # freestream density
    Vinf = M.oper.Vinf; M.param.Vinf = Vinf # freestream speed
    M.param.muinf = rhoinf*Vinf*M.geom.chord/M.oper.Re # freestream dyn viscosity 
    Minf = M.oper.Ma; M.param.Minf = Minf # freestream Mach
    if (Minf > 0):
        M.param.KTb = np.sqrt(1-Minf**2)  # Karman-Tsien beta
        M.param.KTl = Minf**2/(1+M.param.KTb)**2 # Karman-Tsien lambda
        M.param.H0 = (1+0.5*gmi*Minf**2)*Vinf**2/(gmi*Minf**2) # stagnation enthalpy
        Tr = 1-0.5*Vinf**2/M.param.H0  # freestream/stagnation temperature ratio
        finf = Tr**1.5*(1+M.param.Tsrat)/(Tr + M.param.Tsrat)  # Sutherland's ratio
        M.param.cps = 2/(g*Minf**2)*(((1+0.5*gmi*Minf**2)/(1+0.5*gmi))**(g/gmi) - 1)
    else:
        finf = 1  # incompressible case

    M.param.mu0 = M.param.muinf/finf   # stag visc (Sutherland ref temp is stag)
    M.param.rho0 = rhoinf*(1+0.5*gmi*Minf**2)**(1/gmi)  # stag density

#-------------------------------------------------------------------------------
def set_wake_gap(M):
    # sets height (delta*) of dead air in wake
    # INPUT
    #   M  : nfoil class with wake built and stagnation point found
    # OUTPUT
    #   M.vsol.wgap : wake gap at each wake point
    # DETAILS
    #   Uses cubic function to extrapolate the TE gap into the wake
    #   See Drela, IBL for Blunt Trailing Edges, 1989, 89-2166-CP
  
    t,hTE,dtdx,tcp,tdp = TE_info(M.foil.x) # trailing-edge info
    flen = M.param.lwgap # length-scale factor
    if M.param.blmodel == 'xfoil': dtdx = dtdx/sqrt(max(1.-dtdx**2, 1e-12)) # tangent, not sine
    dtdx = min(max(dtdx,-3./flen), 3./flen)  # clip TE thickness slope
    Lw = flen*hTE
    wgap = np.zeros(M.wake.N)
    if Lw > 0.:
      for i in range(M.wake.N):
        xib = (M.wake.s[i] - M.wake.s[0])/Lw
        if (xib <= 1): wgap[i] = hTE*(1+(2+flen*dtdx)*xib)*(1-xib)**2
    M.vsol.wgap = wgap


#-------------------------------------------------------------------------------
KLAG = {'const':0, 'rfoil':1, 'rfoil2025':2, 'qfoil':3}

def drag_factor(M):
    # factor g of the drag correction.  'auto' scales the value fitted for XFOIL, 0.4, with the
    # equilibrium shear stress: J. Aircraft 53(6), 2016, eq. 25
    p = M.param
    return p.GA**2*p.GB/(42.0841*(1+p.xctwake)) if p.dragcorr == 'auto' else float(p.dragcorr)

def param_vector(M):
    # packs the parameters used by the compiled kernels
    p = M.param
    assert p.blmodel in ('nfoil', 'xfoil'), "param.blmodel must be 'nfoil' or 'xfoil'"
    assert p.klag in KLAG, 'param.klag must be one of %s'%(list(KLAG))
    return np.array([p.Vinf, p.mu0, p.rho0, p.H0, p.Tsrat, p.gam, p.KTl, p.Minf, p.SlagK, p.Dlr,
                     p.Cuq, p.ncrit, p.CtauC, p.CtauE, p.GA, p.GB, p.GC, p.blmodel == 'xfoil', KLAG[p.klag], p.xctwake], float)

#-------------------------------------------------------------------------------
def trip_locations(M):
    # arclength s of the forced transition points on the lower/upper surface (nan if none)
    X, S = M.foil.x, M.foil.s
    ile = np.argmin(X[0,:]); xc = (X[0,:]-X[0,ile])/M.geom.chord
    st = np.full(2, np.nan)
    if M.param.xftl < 1.: st[0] = np.interp(M.param.xftl, xc[ile::-1], S[ile::-1])
    if M.param.xftu < 1.: st[1] = np.interp(M.param.xftu, xc[ile:], S[ile:])
    # 0: fully turbulent, wherever the stagnation point is
    if M.param.xftl <= 0.: st[0] = np.inf
    if M.param.xftu <= 0.: st[1] = -np.inf
    return st

def effective_trip(M, strip):
    # A trip cannot make the boundary layer turbulent where it is too thin, close to the stagnation
    # point: there the turbulent equations have no solution.  It is moved downstream to where the
    # laminar momentum thickness (Thwaites, inviscid flow) reaches Re_theta = M.param.Retrip
    Rmin = M.glob.retrip if M.glob.retrip > 0 else M.param.Retrip
    a = M.oper.alpha; q = M.isol.gamref[:M.foil.N] @ np.array([cosd(a), sind(a)]); s = M.foil.s
    i = int(np.argmax((q[:-1] < 0) & (q[1:] >= 0)))       # q changes sign at stagnation
    s0 = s[i] - q[i]*(s[i+1]-s[i])/(q[i+1]-q[i]); nu = M.param.mu0/M.param.rho0
    st = np.array(strip, float)
    for k in range(2):
        if np.isnan(st[k]): continue
        if k == 0: x, u = s0-s[i::-1], -q[i::-1]
        else: x, u = s[i+1:]-s0, q[i+1:]
        x, u = np.r_[0., x], np.r_[0., np.maximum(u, 1e-9)]
        if np.isfinite(st[k]) and (s0-st[k] if k == 0 else st[k]-s0) <= 0.:
            st[k] = np.nan; continue                      # behind the stagnation point
        I = np.cumsum(np.r_[0., 0.5*(u[1:]**5+u[:-1]**5)*np.diff(x)])
        I[1:] += u[1]**5*x[1]*(1/6-1/2)                   # exact in the first interval, u ~ x
        Rt = np.r_[0., np.sqrt(0.45*I[1:]/(nu*u[1:]**4))]
        Rk = max(Rmin, 200.) if np.isinf(strip[k]) else Rmin
        j = int(np.argmax(Rt >= Rk))
        if j == 0: st[k] = np.nan; continue               # never reached
        xm = x[j-1]+(Rk-Rt[j-1])/(Rt[j]-Rt[j-1])*(x[j]-x[j-1])
        st[k] = min(st[k], s0-xm) if k == 0 else max(st[k], s0+xm)
    return st

#-------------------------------------------------------------------------------
class NewtonState:
    # working arrays of the coupled solver, with nodes in marching order
    # (lower surface, upper surface, wake), refreshed when the stagnation point moves
    def __init__(S, M):
        S.M, S.P, S.strip = M, param_vector(M), trip_locations(M)
        S.hTE = TE_info(M.foil.x)[1]
        S.N, S.Nw = M.foil.N, M.wake.N
        S.Istag = None
        n = S.N + S.Nw
        S.R, S.C = np.zeros((n,3)), np.zeros((n,3))
        S.A, S.B = np.zeros((n,3,4)), np.zeros((n,3,4))
        S.Jp, S.Bu, S.xt = np.zeros((2,6,8)), np.zeros((3,4)), np.zeros(2)
        S.jt, S.Rt, S.At = np.zeros(2,int), np.zeros((2,4)), np.zeros((2,4,5))
        S.Bt, S.Ct = np.zeros((2,4,4)), np.zeros((2,4))
        S.lim = np.zeros(n, bool)
        S.set_order()

    def set_order(S):
        M = S.M; I0 = M.isol.Istag[0]
        if S.Istag != I0:
            S.ord = np.concatenate([np.array(I) for I in M.vsol.Is])
            S.nl, S.nu = I0+1, S.N-I0-1
            S.Istag = I0
            S.set_D()
        S.xi = M.isol.xi[S.ord]
        S.gap = np.concatenate((np.zeros(S.N), M.vsol.wgap))
        if np.isnan(S.strip).all(): S.xf = np.full(2, 1e30); return
        st = effective_trip(M, S.strip)
        xf = np.array([M.isol.sstag-st[0], st[1]-M.isol.sstag])
        S.xf = np.where(xf > 0, xf, 1e30)   # ignored if none, or behind the stagnation point

    def set_D(S):
        sg = S.M.vsol.sgn[S.ord]
        S.D = sg[:,None]*S.M.vsol.ue_mu[np.ix_(S.ord, S.ord)]*sg

    def load(S):
        S.U = S.M.glob.U[:,S.ord].T.copy()
        S.turb = S.M.vsol.turb[S.ord].astype(bool)
        d = S.M.vsol.str - S.M.isol.sstag     # nan if there is no transition
        S.xt = np.nan_to_num(np.array([-d[0], d[1]]), nan=-1.)

    def store(S):
        M = S.M
        M.glob.U[:,S.ord] = S.U.T
        M.vsol.turb[S.ord] = S.turb
        xt = np.where(S.xt > 0, S.xt, np.nan)
        M.vsol.str = M.isol.sstag + np.array([-xt[0], xt[1]])

    def march(S, mixed):
        return march(S.U, S.xi, S.gap, S.turb, S.nl, S.nu, S.Nw, S.hTE, S.xf, S.P, mixed, S.xt,
                          S.lim)

    def residual(S, uei, pinned=False):
        assemble(S.U, S.xi, S.gap, S.turb, S.nl, S.nu, S.Nw, S.hTE, S.xf, S.P,
                      S.R, S.A, S.B, S.C, S.Jp, S.Bu, S.xt,
                      S.jt, S.Rt, S.At, S.Bt, S.Ct, S.lim)
        S.Ru = S.U[:,3] - uei[S.ord] - S.D @ (S.U[:,1]*S.U[:,3])
        if pinned: S.Ru[0] = 0.
        # equations in the transition intervals, including n(xt) = ncrit
        rt = sum(S.Rt[i,3]**2 for i in range(2) if S.jt[i] >= 0)
        return sqrt(np.sum(S.R**2) + np.sum(S.Ru**2) + rt)

    def solve(S, ua, pinned=False):
        st = S.M.isol.sstag_ue; D, ua = S.D, ua[S.ord]
        if pinned: D = D.copy(); D[0,:] = 0.; ua[0] = 0.
        return eliminate(S.U, S.turb, S.xi, S.nl, S.nu, S.Nw, S.R, S.A, S.B, S.C, S.Jp, S.Bu,
                              S.jt, S.Rt, S.At, S.Bt, S.Ct, D, S.Ru, st[0], st[1], ua)

#-------------------------------------------------------------------------------
def solve_viscous(M):
    # solves the viscous system (BL + outer flow concurrently)
    # INPUT
    #   M  : nfoil class with an airfoil
    # OUTPUT
    #   M.glob.U : global solution
    #   M.post   : post-processed quantities
    # DETAILS
    #   With M.oper.initbl = False, starts from the current solution if there is one.
    #   If Newton fails, the point is approached from easier angles of attack
    #   (unless M.param.autocont = False).

    oper = M.oper
    oper.viscous = True
    warm = (not oper.initbl) and M.glob.conv and has_bl(M)
    target, M.glob.niter = oper.alpha, 0
    M.glob.retrip = M.param.Retrip
    ok = solve_point(M, warm)
    if not ok and warm:
        oper.alpha = target
        ok = solve_point(M, False)
    trips = [x for x in (M.param.xftu, M.param.xftl) if x < 1.]
    if not ok and M.param.autocont and trips:
        # the turbulent layer started too close to the stagnation point: 320 is Preston's
        # limit for a turbulent layer on a flat plate
        for Rmin in (200., 320.):
            if ok or Rmin <= max(M.param.Retrip, 200. if max(trips) <= 0. else 0.): continue
            oper.alpha, M.glob.retrip = target, Rmin
            ok = solve_point(M, False)
    if not ok and M.param.autocont:
        ok = continuation(M, target)
    M.glob.conv = ok
    if not ok: vprint(M.param, 1, '\n** Global Newton NOT CONVERGED **\n')
    calc_force(M)
    get_distributions(M)

def has_bl(M):
    return isinstance(M.glob.U, np.ndarray) and M.wake.N > 0 and \
        M.glob.U.shape[1] == M.foil.N+M.wake.N

#-------------------------------------------------------------------------------
def solve_point(M, warm):
    # one attempt at the current operating point; returns True if converged
    init_thermo(M)
    build_gamma(M, M.oper.alpha)
    if not warm and M.oper.givencl: cltrim_inviscid(M)
    if M.isol.alpha_wake is None or abs(M.isol.alpha_wake-M.oper.alpha) > 1e-9 \
       or M.isol.wakelen != M.geom.wakelen:
        build_wake(M)
    set_wake_gap(M)
    M.glob.conv = False
    M.glob.Nsys = M.foil.N + M.wake.N
    try:
        if warm:
            vprint(M.param,1, '\n <<< Starting with current boundary layer >>> \n')
            predict(M)
        else:
            vprint(M.param,1, '\n <<< Initializing the boundary layer >>> \n')
            init_boundary_layer(M)
        return solve_coupled(M)
    except (np.linalg.LinAlgError, ZeroDivisionError, AssertionError) as e:
        vprint(M.param, 1, '** solver stopped: %s **'%(e))
        return False

#-------------------------------------------------------------------------------
def continuation(M, target):
    # approaches a difficult angle of attack through easier ones, with adaptive steps
    if M.oper.givencl: return False
    vprint(M.param, 1, '\n <<< Approaching the operating point by continuation >>> \n')
    a = None
    for f in (0.7, 0.4, 0.1, -0.2):     # find a starting point that converges
        M.oper.alpha = f*target
        if solve_point(M, False): a = M.oper.alpha; break
    if a is None:
        M.oper.alpha = target
        return False
    good = save_state(M)
    da = target-a; h = np.sign(da)*min(abs(da), 1.)
    for k in range(60):
        M.oper.alpha = target if abs(target-a) <= abs(h) else a+h
        if solve_point(M, True):
            a = M.oper.alpha
            if a == target: return True
            good = save_state(M); h *= 1.5
        else:
            restore_state(M, good); h *= 0.35
            if abs(h) < 0.02: break
    M.oper.alpha = target   # report the last attempt at the target
    solve_point(M, True)
    return M.glob.conv

def save_state(M):
    return copy.deepcopy((M.isol.Istag, M.vsol.str, M.glob.dxda, M.vsol.turb, M.vsol.Xt,
                          M.glob.U, M.glob.dUda, M.glob.alpha, M.isol.uref))

def restore_state(M, s):
    Istag, M.vsol.str, M.glob.dxda, turb, Xt, U, dUda, alpha, uref = copy.deepcopy(s)
    u0, u1 = uref
    set_stag(M, Istag[0], u0, u1)
    M.vsol.turb, M.vsol.Xt, M.glob.U, M.glob.dUda, M.glob.alpha = turb, Xt, U, dUda, alpha
    M.glob.conv = True

#-------------------------------------------------------------------------------
def predict(M):
    # first-order prediction of the solution after a change in angle of attack
    da = M.oper.alpha - M.glob.alpha
    if M.glob.dUda is None or da == 0.: return
    S = NewtonState(M); S.load()
    dU = M.glob.dUda[:,S.ord].T*da
    w = step_limit(S.U, dU, S.turb, 1.)
    apply_step(S.U, dU, w, S.turb, S.gap, S.N, S.P)
    S.xt = np.where(S.xt > 0, np.maximum(S.xt + w*da*M.glob.dxda, 1e-9), -1.)
    S.store()
    move_stag(M)

#-------------------------------------------------------------------------------
def move_stag(M, pin=None):
    # moves the stagnation point to match the edge velocities in M.glob.U
    # OUTPUT
    #   M.isol : stagnation point location and everything that depends on it
    #   M.glob.U : ue changes sign on the nodes that have changed surface
    N = M.foil.N; ue = M.glob.U[3,:]
    q = M.isol.sgnue*ue[:N]     # clockwise velocity
    j = M.isol.Istag[0]
    if ue[j+1] < 0:             # move to larger s
        k = np.nonzero(q[j+1:] > 0)[0]
        assert len(k) > 0, 'no stagnation point found'
        j = j+k[0]
    elif ue[j] < 0:             # move to smaller s
        k = np.nonzero(q[:j+1] < 0)[0]
        assert len(k) > 0, 'no stagnation point found'
        j = k[-1]
    assert 0 < j < N-3, 'stagnation point at the trailing edge'
    ue[:j+1] = -q[:j+1]; ue[j+1:N] = q[j+1:]
    umin = 1e-6*M.oper.Vinf
    # no islands of negative ue away from the stagnation point
    for i in np.nonzero(ue < umin)[0]:
        ue[i] = umin if i in (j, j+1) else max(abs(ue[i]), umin)
    if pin is not None:
        # stagnation point held just next to node pin (see solve_coupled)
        j = pin
        ue[:j+1] = abs(q[:j+1]); ue[j+1:N] = abs(q[j+1:])
        S = M.foil.s; e = 1e-3
        ue[j] = ue[j-1]*e*(S[j+1]-S[j])/(S[j]-S[j-1])
        M.isol.uref = (e, 1-e)
        set_stag(M, j, e, 1-e)
        M.isol.sstag_ue = np.zeros(2)
        return
    if j != M.isol.Istag[0]: vprint(M.param, 2, '  New stagnation panel = %d %d'%(j, j+1))
    # node adjacent to the stagnation point whose ue is at the lower limit, if any
    M.isol.onnode = j if ue[j] <= umin else (j+1 if ue[j+1] <= umin else None)
    M.isol.uref = (ue[j], ue[j+1])
    set_stag(M, j, ue[j], ue[j+1])

#-------------------------------------------------------------------------------
def init_boundary_layer(M):
    # initializes BL solution on foil and wake by marching with the inviscid edge velocity
    # OUTPUT
    #   The state in M.glob.U is filled in for each point
    stagpoint_find(M)
    ue = get_ueinv(M)
    ue = np.maximum(ue, 1e-6*max(abs(ue)))
    M.glob.U = np.zeros((4,M.glob.Nsys)); M.glob.U[3,:] = ue
    M.vsol.turb = np.zeros(M.glob.Nsys, dtype=int) # node flag: 0 = lam, 1 = turb
    M.vsol.str = np.full(2, np.nan)
    S = NewtonState(M); S.load()
    n = S.march(False)
    if n > 0: vprint(M.param, 2, '  BL init: %d stations not converged'%(n))
    S.store()
    move_stag(M)

#-------------------------------------------------------------------------------
def solve_coupled(M):
    # Solves the coupled inviscid and viscous system
    # INPUT
    #   M  : nfoil class with an inviscid solution, and an initial BL state
    # OUTPUT
    #   M.glob.U : global coupled solution
    #   returns True if converged
    # DETAILS
    #   The unknowns are [th, ds, sa, ue] at every node: momentum thickness, displacement
    #   thickness, amplification factor or sqrt(ctau), and edge velocity.
    #   Each iteration
    #     1. sweeps the BL equations at (nearly) fixed ue-Hk, so that they are satisfied
    #        station by station, with the transition location found along the way
    #     2. takes a Newton step on the coupled system: the BL equations are eliminated
    #        locally, and a dense N x N system remains for the edge velocity equation
    #            ue = uinv(alpha) + D*(ue*ds)

    p, oper = M.param, M.oper
    docl = oper.givencl
    S = NewtonState(M)
    vprint(p,1, '\n <<< Beginning coupled solver iterations >>>')
    dUa = None; nwake = 0; dmax = 1.; pin = None; Ist = []
    for it in range(p.niglob):
        S.set_order(); S.load()
        S.march(True)
        uei = get_ueinv(M)
        Rnorm = S.residual(uei, pin is not None)
        S.store()
        if docl:
            force_cl(M)
            Rnorm = sqrt(Rnorm**2 + (M.post.cl-oper.cltgt)**2)
        M.glob.Rnorm = Rnorm
        vprint(p,1, 'Newton iteration %d, Rnorm = %.4e'%(M.glob.niter, Rnorm))
        if not np.isfinite(Rnorm): return False
        conv = Rnorm < p.rtol or (dmax < 1e-9 and Rnorm < 1e-7)
        if conv and docl and abs(oper.alpha-M.isol.alpha_wake) > 1e-3 and nwake < 4:
            # the angle of attack has changed: rebuild the wake and continue
            nwake += 1; dmax = 1.
            build_wake(M); set_wake_gap(M); set_stag(M, S.Istag, *M.isol.uref); S.set_D()
            continue
        if conv:
            M.glob.conv = True
            break

        # Newton step
        M.glob.niter += 1
        ua = get_ueinv_alpha(M)
        dU, dUa, dxt, ok = S.solve(ua, pin is not None)
        if not ok or not np.all(np.isfinite(dU)): return False
        w = 1.; da = 0.
        if docl:
            I = np.argsort(S.ord)[:S.N]
            cu = M.post.cl_ue
            da = (oper.cltgt - M.post.cl - cu @ dU[I,3])/(cu @ dUa[I,3] + M.post.cl_alpha*180/pi)
            dU = dU + da*dUa
            if abs(da) > 2*pi/180: w = 2*pi/180/abs(da)
        w = step_limit(S.U, dU, S.turb, w)
        dmax = np.max(np.abs(dU[:,:2]/S.U[:,:2])) if w == 1. else 1.
        if it > 15 and dmax > 1e-3: w *= 0.6 if it % 10 < 5 else 0.9    # break limit cycles
        vprint(p,3, '  under-relaxation = %.4f'%(w))
        apply_step(S.U, dU, w, S.turb, S.gap, S.N, S.P)
        S.xt = np.where(S.xt > 0, np.maximum(S.xt + w*(dxt[:,0]+da*dxt[:,1]), 1e-9), -1.)
        S.store()
        if docl:
            oper.alpha += w*da*180/pi
            set_gam(M)
        move_stag(M, pin)
        # The discrete equations have a small jump when the stagnation point crosses a node.
        # If the solution lies on it, the stagnation panel alternates forever: hold the
        # stagnation point at the node, whose ue then follows from stagnation-point flow.
        Ist.append(M.isol.Istag[0]); L = Ist[-5:]
        if pin is None and it > 6:
            if L[0] == L[2] == L[4] and L[1] == L[3] and abs(L[0]-L[1]) == 1: pin = max(L[0], L[1])
            elif M.isol.onnode is not None: pin = M.isol.onnode
            if pin is not None:
                vprint(p, 2, '  stagnation point held at node %d'%(pin))
                move_stag(M, pin)
    if M.glob.conv:
        store_transition(M, S)
        M.glob.nlim = int(np.sum(S.lim))
        if M.glob.nlim: vprint(p, 1, '  note: Hk held at its lower limit at %d wake stations'%(M.glob.nlim))
        M.glob.alpha = oper.alpha
        if dUa is not None:
            M.glob.dUda = np.zeros_like(M.glob.U); M.glob.dUda[:,S.ord] = dUa.T*pi/180
            M.glob.dxda = dxt[:,1]*pi/180
    return M.glob.conv

#-------------------------------------------------------------------------------
def get_ueinv_alpha(M):
    # derivative of the inviscid edge velocity w.r.t. the angle of attack (per radian)
    a = M.oper.alpha; t = np.array([-sind(a), cosd(a)])
    ua = M.isol.sgnue*(M.isol.gamref @ t)
    uw = M.isol.uewiref @ t; uw[0] = ua[-1]
    return np.concatenate((ua, uw))

def force_cl(M):
    # cl and its derivatives only
    p = M.param
    cp, cp_ue = get_cp(M.glob.U[3,:], p.Vinf, p.Minf, p.KTl, p.KTb)
    M.post.cl, _, _, M.post.cl_alpha, M.post.cl_ue = _calc_force_inviscid_jit(
        M.foil.x, cp, cp_ue, M.geom.xref, M.oper.alpha, M.geom.chord, M.foil.N)

#-------------------------------------------------------------------------------
def store_transition(M, S):
    # stores xi and x/c transition locations; the trailing edge if laminar
    for si in range(2):
        xt = S.xt[si]
        if xt < 0: xt = M.isol.xi[M.vsol.Is[si][-1]]
        M.vsol.Xt[si,0] = xt
        s = M.isol.sstag + (xt if si else -xt)
        M.vsol.Xt[si,1] = np.interp(s, M.foil.s, M.foil.x[0,:])
        vprint(M.param,1, '  transition on %s side at x=%.5f'%(('lower','upper')[si], M.vsol.Xt[si,1]))

#-------------------------------------------------------------------------------
def describe(M):
    # operating conditions and boundary-layer options, as text
    p, o = M.param, M.oper
    t = 'Ma = %g, %d panels' % (o.Ma, M.foil.N-1)
    if not o.viscous: return 'inviscid, '+t
    d, u = Param(), Param(); u.upgrade()
    same = lambda q: all(getattr(p, k) == getattr(q, k) for k in ('GA', 'GB', 'klag', 'dragcorr', 'xctwake', 'SlagK', 'lwgap'))
    model = 'default' if same(d) else 'upgraded' if same(u) else 'user-defined'
    if p.xftu >= 1 and p.xftl >= 1: tr = 'free'
    elif p.xftu <= 0 and p.xftl <= 0: tr = 'none, fully turbulent'
    else: tr = 'free, or fixed at x/c = %g (upper) and %g (lower)' % (p.xftu, p.xftl)
    return 'Re = %g, %s, Ncrit = %g, transition: %s, boundary-layer model: %s%s' % (
        o.Re, t, p.ncrit, tr, model, ' with the closures of XFOIL' if p.blmodel == 'xfoil' else '')


def solve_polar(M, alphas, callback=None):
    # solves a sequence of angles of attack, starting from the one nearest zero lift
    # and working outwards; each point starts from the previous converged one
    # INPUT
    #   alphas   : angles of attack, degrees
    #   callback : if given, called as callback(M, i) after point i, converged or not;
    #              if it returns True, the remaining points are skipped (conv False, values nan)
    # OUTPUT
    #   dictionary of arrays: alpha, conv, cl, cd, cdf, cdp, cm, xtu, xtl, niter, retrip, and the
    #   operating conditions and options used, as text: conditions
    alphas = np.atleast_1d(np.asarray(alphas, float))
    keys = ('conv','cl','cd','cdf','cdp','cm','xtu','xtl','niter','retrip')
    out = {k: np.full(len(alphas), np.nan) for k in keys}
    order = np.argsort(alphas); a = alphas[order]
    i0 = int(np.argmin(abs(a)))
    initbl, givencl = M.oper.initbl, M.oper.givencl
    M.oper.givencl = False
    start, stop = None, False
    for seq in (range(i0, len(a)), range(i0-1, -1, -1)):
        if start is not None: restore_state(M, start)
        good = start
        for i in seq:
            if stop: break
            M.oper.alpha = a[i]; M.oper.initbl = good is None
            M.solve()
            k = order[i]
            out['conv'][k], out['niter'][k], out['retrip'][k] = M.glob.conv, M.glob.niter, M.glob.retrip
            if M.glob.conv:
                P = M.post
                for q,v in zip(keys[1:], (P.cl,P.cd,P.cdf,P.cdp,P.cm,M.vsol.Xt[1,1],M.vsol.Xt[0,1])):
                    out[q][k] = v
                if M.oper.viscous:
                    good = save_state(M)
                    if start is None: start = good
            if callback is not None and callback(M, int(k)): stop = True
            if not M.glob.conv and good is not None: restore_state(M, good)
    out['conv'] = out['conv'] == 1
    out['alpha'] = alphas
    out['conditions'] = describe(M)
    M.oper.initbl, M.oper.givencl = initbl, givencl
    return out


#===============================================================================
# POLARS FROM -180 TO 180 DEGREES
#
# The computed part of the polar is kept up to shortly after stall.  Beyond that the flow is
# fully separated and the solver does not apply, so that empirical models are used:
#   'plate'    normal force of an inclined plate (Hoerner), scaled to the maximum drag
#   'viterna'  Viterna and Corrigan (1982), completed as in NREL's AirfoilPrep
# The maximum drag, at +-90 degrees, comes from the leading-edge thickness and trailing-edge
# angle (Timmer 2020, J. Phys. Conf. Ser. 1618, 052068).
#===============================================================================

POLAR_METHODS = ('plate', 'viterna')


def max_drag(X):
    """Two-dimensional maximum drag coefficients at +90 and -90 degrees.
    X: 2 x n coordinates from the trailing edge, lower surface first (M.foil.x, M.geom.xpoint)."""
    X = np.asarray(X, float); i = int(np.argmin(X[0]))
    te = 0.5*(X[:, 0]+X[:, -1]); c = te-X[:, i]; L = np.hypot(*c)
    R = np.array([[c[0], c[1]], [-c[1], c[0]]])/L**2          # chord line along x
    Y = R @ (X-X[:, i:i+1]); out = []
    for side, S in ((1, Y[:, i::-1]), (-1, Y[:, i:])):          # upwind surface: lower at +90
        k = np.argsort(S[0], kind='stable')
        z = lambda x: np.interp(x, S[0, k], S[1, k])
        y = abs(z(0.0125)); xe = S[0, k[-1]]
        b = side*np.degrees(np.arctan2(z(xe)-z(0.95), xe-0.95))    # > 0 if it points to leeward
        out.append(1.976-5.366*y-(0.05815*y+0.00246)*b)
    return tuple(out)


def _plate(a, cdmax):
    # lift and drag of an inclined plate, 0 < a < 180 degrees; its shape is Hoerner's normal force
    s = np.sin(np.radians(a)); cn = cdmax*0.505*s/(0.222*s+0.283)
    return cn*np.cos(np.radians(a)), cn*s


def _side(a, cl, cd, xcp, cdmax, method, astep, cl180, cd180):
    # extends one side of the polar; angles, lift and separation measured towards that side.
    # Returns angles beyond the last point given, cl, cd and centre of pressure
    aj, clj, cdj = a[-1], cl[-1], cd[-1]
    n = np.arange(np.floor(aj/astep)*astep+astep, 180+0.5*astep, astep); n = n[(n > aj+0.25*astep) & (n < 180)]
    n = np.r_[n, 180.]
    r = np.radians(n); rj = np.radians(aj)
    d = 180-n; w = 1/(1+(d/10)**4)                              # attached reversed flow near 180
    if method == 'viterna':
        A2 = (clj-cdmax*np.sin(rj)*np.cos(rj))*np.sin(rj)/np.cos(rj)**2
        B2 = (cdj-cdmax*np.sin(rj)**2)/np.cos(rj)
        def vit(q):
            q = np.maximum(q, 1e-3)
            return 0.5*cdmax*np.sin(2*q)+A2*np.cos(q)**2/np.sin(q), cdmax*np.sin(q)**2+B2*np.cos(q)
        L, Dr = vit(r); L2, D2 = vit(np.maximum(np.pi-r, rj))
        back = n > 90
        L = np.where(back, -0.7*L2, L); Dr = np.where(back, D2, Dr)
        rev = n > 180-aj                                        # linear lift down to zero at 180
        L = np.where(rev, -0.7*clj*(180-n)/aj, L)
        Dr = np.where(rev, cd180+(cdj-cd180)*np.sin(np.pi-r)**2/np.sin(rj)**2, Dr)
    else:
        L, Dr = _plate(n, cdmax)
        att = -2*np.pi*np.sin(np.radians(d))*np.cos(np.radians(d))*cl180
        L = w*att+(1-w)*L; Dr = Dr+w*cd180
        # smooth transition from the last computed points to the plate
        a1 = max(30., aj+10.); far = n >= a1
        k = slice(max(0, len(a)-4), None)
        for q, v in ((L, cl), (Dr, cd)):
            f = PchipInterpolator(np.r_[a[k], n[far]], np.r_[v[k], q[far]]); q[~far] = f(n[~far])
    Dr = np.maximum(Dr, min(cd.min(), cd180)); L[-1] = 0.
    # centre of pressure: from its last computed value to that of a plate at a1, and to 3/4 of
    # the chord when the reversed flow is attached
    p = 0.5+0.175*(n-90)/90; p = w*0.75+(1-w)*p
    a1 = max(30., aj+10.); t = np.clip((n-aj)/(a1-aj), 0, 1); t = t*t*(3-2*t)
    return n, L, Dr, (1-t)*xcp[-1]+t*p


def _stall(a, cl):
    # index of the first maximum of cl at positive lift, and whether there is one
    s = np.where(cl > 0.3*cl.max())[0]
    for i in s:
        if 0 < i < len(cl)-1 and cl[i] >= cl[i-1] and cl[i] > cl[i+1]: return i, True
    return len(cl)-1, False


def extend_polar(P, coords=None, cdmax=None, method='plate', margin=3., join=None, step=2., xref=0.25):
    """Extends a polar to -180...180 degrees.

    P       dictionary with alpha, cl, cd, cm and, optionally, conv, as returned by M.polar()
    coords  airfoil coordinates, to estimate the maximum drag
    cdmax   maximum drag: a number, or a pair for +90 and -90 degrees; replaces the estimate.
            For a finite blade, Viterna's value is 1.11+0.018*AR
    method  'plate' or 'viterna'
    margin  degrees kept after positive and negative stall
    join    (negative, positive) last angles to keep; replaces margin
    step    spacing of the added points, degrees
    xref    moment reference point, x/c
    Returns alpha, cl, cd, cm, computed (False for added points), and stall, cdmax, join: pairs for
    the negative and positive sides.
    """
    assert method in POLAR_METHODS, 'method must be one of %s' % (POLAR_METHODS,)
    a, cl, cd, cm = (np.asarray(P[k], float) for k in ('alpha', 'cl', 'cd', 'cm'))
    ok = np.isfinite(cl+cd+cm)
    if 'conv' in P: ok &= np.asarray(P['conv']) == 1
    o = np.where(ok)[0]; o = o[np.unique(a[o], return_index=True)[1]]
    a, cl, cd, cm = a[o], cl[o], cd[o], cm[o]
    if len(a) < 5 or a[0] > -2 or a[-1] < 6:
        raise ValueError('The computed polar must include converged points from -2 to 6 degrees at least')
    if cdmax is None:
        if coords is None: raise ValueError('Give coords or cdmax')
        cdmax = max_drag(coords)
    cdp, cdn = (float(cdmax),)*2 if np.ndim(cdmax) == 0 else (float(q) for q in cdmax)
    i, foundp = _stall(a, cl)
    m, foundn = _stall(-a[::-1], -cl[::-1]) if cl[0] < 0 else (len(a)-1, False)
    m = len(a)-1-m
    lo, hi = join if join is not None else (a[m]-margin, a[i]+margin)
    k = (a >= lo-1e-9) & (a <= hi+1e-9); ka, kl, kd, km = a[k], cl[k], cd[k], cm[k]
    if len(ka) < 4 or ka[-1] <= 0 or ka[0] >= 0: raise ValueError('Too few computed points between the joins')
    r = np.radians(ka); cn = kl*np.cos(r)+kd*np.sin(r)
    xcp = np.clip(xref-km/np.where(abs(cn) < 0.05, np.nan, cn), 0., 0.6)
    xcp = np.where(np.isnan(xcp), 0.25, xcp)
    c180 = 2*kd.min()                 # twice the minimum, as measured by Critzos et al., NACA TN 3361
    ap, lp, dp, xp = _side(ka, kl, kd, xcp, cdp, method, step, 0.9, c180)
    an, ln, dn, xn = _side(-ka[::-1], -kl[::-1], kd[::-1], xcp[::-1], cdn, method, step, 0.9, c180)
    # one value at +-180
    d180 = 0.5*(dp[-1]+dn[-1]); dp[-1] = dn[-1] = d180
    A = np.r_[-an[::-1], ka, ap]; L = np.r_[-ln[::-1], kl, lp]; Dr = np.r_[dn[::-1], kd, dp]
    r = np.radians(ap); mp = -(lp*np.cos(r)+dp*np.sin(r))*(xp-xref)
    r = np.radians(-an); mn = -(-ln*np.cos(r)+dn*np.sin(r))*(xn-xref)
    mp[-1] = mn[-1] = 0.
    return dict(alpha=A, cl=L+0., cd=Dr, cm=np.r_[mn[::-1], km, mp]+0.,
                computed=np.r_[np.zeros(len(an), bool), np.ones(len(ka), bool), np.zeros(len(ap), bool)],
                stall=(a[m] if foundn else np.nan, a[i] if foundp else np.nan),
                join=(ka[0], ka[-1]), cdmax=(cdp, cdn), method=method, xref=xref,
                coords=None if coords is None else np.array(coords, float), conditions=P.get('conditions'))


def write_aerodyn(filename, P, Re, name='airfoil', shape=True):
    """Writes an extended polar as an AeroDyn (OpenFAST) airfoil file.

    P is the result of extend_polar. If it was given the coordinates, and shape is True, they are
    written in a second file, <filename>_coords.txt, which the first one includes: keep them together.
    Unsteady parameters are not written: OpenFAST calculates them from the polar.
    Returns the names of the files written.
    """
    a = np.asarray(P['alpha'])
    if abs(a[0]+180) > 1e-6 or abs(a[-1]-180) > 1e-6: raise ValueError('AeroDyn needs -180 to 180 degrees')
    name = ' '.join(str(name).split()); filename = os.fspath(filename); files = [filename]
    X, xref = P.get('coords') if shape else None, P.get('xref', 0.25)
    rule = '! '+78*'-'+'\n'
    ncoords = 0
    if X is not None:
        X = np.asarray(X, float)[:, ::-1]                      # upper side first, from the trailing edge
        c = X[0].max()-X[0].min(); x = (X[0]-X[0].min())/c; z = X[1]/c
        files.append(os.path.splitext(filename)[0]+'_coords.txt')
        ncoords = '@"%s"' % os.path.basename(files[1])
        with open(files[1], 'w', encoding='utf-8') as f:
            f.write('%-20d%-12s! %s\n' % (len(x)+1, 'NumCoords', 'Number of coordinates, including the reference point'))
            f.write(rule+credit('!')+rule)
            f.write('! Reference point of the airfoil: x/c, y/c\n%14.8f %14.8f\n' % (xref, 0))
            f.write('! %s: x/c, y/c, from the trailing edge along the upper side and back along the lower side\n' % name)
            for q in zip(x, z): f.write('%14.8f %14.8f\n' % q)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('! ------------ AirfoilInfo v1.01.x Input File ----------------------------------\n')
        f.write(credit('!')+rule)
        f.write('! %s\n' % name)
        if P.get('conditions'): f.write('! Conditions: %s\n' % P['conditions'])
        f.write('! Computed from %.2f to %.2f deg. The rest is an empirical extrapolation (%s)\n' % (tuple(P['join'])+(P['method'],)))
        f.write('! Maximum drag used in it: %.3f at 90 deg and %.3f at -90 deg\n' % tuple(P['cdmax']))
        f.write('! Moments about x/c = %g. Unsteady parameters not included: OpenFAST calculates them\n' % xref)
        f.write(rule)
        for v, k, t in (('DEFAULT', 'InterpOrd', 'Interpolation order {1=linear; 3=cubic spline; "default"}'),
                        (1, 'NonDimArea', 'The non-dimensional area of the airfoil (area/chord^2)'),
                        (ncoords, 'NumCoords', 'Number of coordinates in the airfoil shape file, or that file'),
                        ('unused', 'BL_file', 'File with the boundary layer characteristics'),
                        (1, 'NumTabs', 'Number of airfoil tables in this file')):
            f.write('%-26s %-11s ! %s\n' % (v, k, t))
        f.write(rule+'! data for table 1\n'+rule)
        for v, k, t in (('%.6f' % (Re/1e6), 'Re', 'Reynolds number in millions'), (0, 'Ctrl', 'Control setting'),
                        ('False', 'InclUAdata', 'Is unsteady aerodynamics data included in this table?'),
                        (len(a), 'NumAlf', 'Number of data lines in the following table')):
            f.write('%-26s %-11s ! %s\n' % (v, k, t))
        f.write('!    Alpha      Cl      Cd        Cm\n!    (deg)      (-)     (-)       (-)\n')
        for q in zip(a, P['cl'], P['cd'], P['cm']): f.write('%14.6f %14.6f %14.6f %14.6f\n' % q)
    return files


#-------------------------------------------------------------------------------
def main():
    # make a NACA 2412 airfoil
    m = nfoil(naca='0012', npanel=199)
    print('NACA geom name =', m.geom.name, '  num. panels =', m.foil.N)
    # add a flap
    #m.geom_flap(np.r_[0.8,0],5)
    # derotate the geometry
    #m.geom_derotate()
    # add camber
    #m.geom_addcamber(np.array([[0,0.3,0.7,1],[0,-.03,.01,0]]))
    # set up a compressible viscous run (note, alpha is in degrees)
    m.setoper(alpha=6, Re=1*10**6, Ma=0.0)
    # request plotting, specify the output file for the plot
    m.param.doplot, m.post.rfile = True, 'results.pdf'
    # set the verbosity (higher -> more output to stdout)
    m.param.verb = 1
    # run the solver
    print('Running the solver.')
    m.solve()
    # run the derivative ping check
    #print('Derivative ping check.')
    #m.ping()


if __name__ == "__main__":
    main()
