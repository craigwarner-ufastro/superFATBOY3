#!/usr/bin/python -u
## 2-D echelle wavelength calibration (wavelengthCalibrate option wavecal_echelle_2d = yes)
#
# One global fit for all orders:  m*lambda = sum_ij c_ij u^i n^j,  u = (y - y_center)/y_scale,
# n = (m - order_center)/order_scale, where y is the pixel along the dispersion direction and m the echelle
# order number (m = order_zero + order_sign*slitlet).  The grating equation makes m*lambda a smooth function
# of position, so lines in every order constrain every other order and an order with few lines still gets a
# good solution.  Starts from a stored reference solution (a text file in data/config): a global shift
# search, then arc peaks are matched to the line list with a shrinking tolerance, refitting each round.
import math
import numpy as np
from scipy.ndimage import median_filter, maximum_filter
from scipy.optimize import curve_fit

REQUIRED_KEYS = ["order_zero", "order_sign", "y_center", "y_scale", "order_center", "order_scale", "degree_y", "degree_order"]

## Read a reference solution file: "keyword value" lines and "i j c_ij" coefficient lines, # comments.
def readReferenceSolution(filename):
    ref = dict()
    coeffs = dict()
    for line in open(filename):
        line = line.split('#')[0].strip()
        if (line == ''):
            continue
        tokens = line.split()
        if (len(tokens) == 2):
            ref[tokens[0]] = float(tokens[1])
        elif (len(tokens) == 3):
            coeffs[(int(tokens[0]), int(tokens[1]))] = float(tokens[2])
    for key in REQUIRED_KEYS:
        if (key not in ref):
            raise ValueError("echelle reference solution "+filename+" has no "+key)
    for key in ["order_zero", "order_sign", "degree_y", "degree_order"]:
        ref[key] = int(ref[key])
    ref['coeffs'] = np.array([coeffs.get((i, j), 0.) for i in range(ref['degree_y']+1) for j in range(ref['degree_order']+1)])
    return ref
#end readReferenceSolution

## Write a solution in the format readReferenceSolution reads.  header = list of comment lines.
def writeReferenceSolution(filename, ref, header=[]):
    f = open(filename, 'w')
    for line in header:
        f.write('#'+line+'\n')
    for key in REQUIRED_KEYS:
        f.write(key+' '+str(ref[key])+'\n')
    f.write('#i j c_ij (u^i n^j)\n')
    k = 0
    for i in range(ref['degree_y']+1):
        for j in range(ref['degree_order']+1):
            f.write(str(i)+' '+str(j)+' '+repr(float(ref['coeffs'][k]))+'\n')
            k += 1
    f.close()
#end writeReferenceSolution

## Design matrix of the model for pixel y and order number m
def design(ref, y, m, du=None, dn=None):
    if (du is None):
        du = ref['degree_y']
    if (dn is None):
        dn = ref['degree_order']
    u = (np.asarray(y, dtype=np.float64)-ref['y_center'])/ref['y_scale']
    n = (np.asarray(m, dtype=np.float64)-ref['order_center'])/ref['order_scale']
    return np.vstack([u**i*n**j for i in range(du+1) for j in range(dn+1)]).T
#end design

## Wavelength and dispersion (wavelength units per pixel, signed) of the model at y, m
def evaluate(ref, coeffs, y, m, du=None, dn=None):
    y = np.asarray(y, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    lam = design(ref, y, m, du, dn)@coeffs/m
    dsp = (design(ref, y+0.5, m, du, dn)@coeffs-design(ref, y-0.5, m, du, dn)@coeffs)/m
    return (lam, dsp)
#end evaluate

## Order number of slitlet index j (0-based) - slitlet j+1
def orderNumber(ref, j, orderOffset=0):
    return ref['order_zero']+ref['order_sign']*(j+1)+orderOffset
#end orderNumber

## Arc line peaks in one 1-d cut: (positions, amplitudes, sigmas).  The continuum (a running median) is
## subtracted, peaks are local maxima above sigma*noise (robust), centroided with a Gaussian fit.
def findPeaks(cut, sigma=8., saturation=None, edge=10, window=7, medianWidth=51):
    cut = np.asarray(cut, dtype=np.float64)
    npix = len(cut)
    good = np.isfinite(cut)
    cut = np.where(good, cut, 0.)
    resid = cut-median_filter(cut, medianWidth)
    if (good.sum() < 2*medianWidth):
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    noise = 1.4826*np.median(np.abs(resid[good]-np.median(resid[good])))
    if (noise <= 0):
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    yy = np.arange(npix)
    cands = np.where((resid == maximum_filter(resid, window)) & (resid > sigma*noise) & (yy >= edge) & (yy < npix-edge-1) & good)[0]
    pos = []
    amp = []
    sig = []
    gauss = lambda x, a, x0, s, b: a*np.exp(-0.5*((x-x0)/s)**2)+b
    for c in cands:
        if (saturation is not None and cut[c-4:c+5].max() >= saturation):
            continue
        x = np.arange(c-4, c+5, dtype=np.float64)
        try:
            p, cov = curve_fit(gauss, x, resid[c-4:c+5], p0=[resid[c], c, 1.7, 0.], maxfev=2000)
        except Exception:
            continue
        if (abs(p[1]-c) < 1.5 and 0.8 < abs(p[2]) < 4 and p[0] > 0):
            pos.append(p[1])
            amp.append(p[0])
            sig.append(abs(p[2]))
    return (np.array(pos), np.array(amp), np.array(sig))
#end findPeaks

def _nearest(sortedWave, lam):
    j = np.searchsorted(sortedWave, lam).clip(1, len(sortedWave)-1)
    return np.where(np.abs(sortedWave[j-1]-lam) < np.abs(sortedWave[j]-lam), j-1, j)

def _robustSigma(x):
    if (len(x) == 0):
        return 0.
    return 1.4826*np.median(np.abs(x-np.median(x)))

## Least-squares coefficients for lines at (y, m) with wavelengths w: all of them, or reference + a low-order
## correction (correction = (du, dn))
def fitCoeffs(ref, y, m, w, correction=None):
    if (correction is None):
        return np.linalg.lstsq(design(ref, y, m), m*w, rcond=None)[0]
    (cdu, cdn) = correction
    target = m*w-design(ref, y, m)@ref['coeffs']
    corr = np.linalg.lstsq(design(ref, y, m, cdu, cdn), target, rcond=None)[0]
    coeffs = ref['coeffs'].copy()
    k = 0
    for i in range(cdu+1):
        for j in range(cdn+1):
            coeffs[i*(ref['degree_order']+1)+j] += corr[k]
            k += 1
    return coeffs
#end fitCoeffs

## Solve.  peaks = list per slitlet of (positions, amplitudes) or None; lineWave = line list wavelengths
## (sorted, blends already removed).  Returns a dict with the coefficients, the order offset and shift found,
## per-line arrays (slitlet index, y, list wavelength, residual in px, used) and per-round log messages.
## correction = None: fit all the reference's coefficients (needs lines in every order).  correction = (du, dn): fit
## only a low-order correction to the reference, so orders without lines keep the reference's shape.
def solve(ref, peaks, lineWave, shiftRange=20., orderOffsets=[0], tolerances=[1.0, 0.6, 0.4, 0.4], clipSigma=3., minClip=0.15, correction=None):
    lineWave = np.sort(np.asarray(lineWave, dtype=np.float64))
    msgs = []
    jj = []
    yy = []
    aa = []
    for j in range(len(peaks)):
        if (peaks[j] is None or len(peaks[j][0]) == 0):
            continue
        jj.extend([j]*len(peaks[j][0]))
        yy.extend(peaks[j][0])
        aa.extend(peaks[j][1])
    jj = np.array(jj, dtype=np.int64)
    yy = np.array(yy, dtype=np.float64)
    aa = np.array(aa, dtype=np.float64)
    if (len(yy) == 0):
        return None
    #1) order offset and shift along the dispersion: maximize peaks within 0.5 px of a list line
    best = (-1, 0, 0.)
    for dk in orderOffsets:
        m = orderNumber(ref, jj, dk).astype(np.float64)
        (lam0, dsp0) = evaluate(ref, ref['coeffs'], yy, m)
        for s in np.arange(-shiftRange, shiftRange+0.01, 0.25):
            lam = lam0+s*dsp0
            nmatch = int(np.sum(np.abs(lineWave[_nearest(lineWave, lam)]-lam) < 0.5*np.abs(dsp0)))
            if (nmatch > best[0]):
                best = (nmatch, dk, s)
    (nmatch, dk, shift) = best
    msgs.append("shift search: order offset "+str(dk)+", shift "+str(shift)+" px ("+str(nmatch)+" of "+str(len(yy))+" peaks within 0.5 px of a line)")
    m = orderNumber(ref, jj, dk).astype(np.float64)
    coeffs = ref['coeffs'].copy()
    (lam, dsp) = evaluate(ref, coeffs, yy+shift, m)
    #2) shrinking tolerance: match, fit, clip
    use = np.zeros(len(yy), dtype=bool)
    sg = 0.
    for tol in tolerances:
        idx = _nearest(lineWave, lam)
        resid = (lineWave[idx]-lam)/np.abs(dsp)
        use = np.abs(resid) < tol
        for it in range(5):
            if (use.sum() < 2*(len(coeffs) if correction is None else (correction[0]+1)*(correction[1]+1))):
                msgs.append("tolerance "+str(tol)+" px: only "+str(int(use.sum()))+" lines matched - too few for the fit")
                return None
            coeffs = fitCoeffs(ref, yy[use], m[use], lineWave[idx[use]], correction)
            (lam, dsp) = evaluate(ref, coeffs, yy, m)
            resid = (lineWave[idx]-lam)/np.abs(dsp)
            sg = _robustSigma(resid[use])
            use = use & (np.abs(resid) < max(clipSigma*sg, minClip))
        msgs.append("tolerance "+str(tol)+" px: "+str(int(use.sum()))+" of "+str(len(yy))+" peaks used in "+str(len(np.unique(jj[use])))+" orders, robust rms "+str(round(sg, 4))+" px, rms "+str(round(float(np.std(resid[use])), 4))+" px")
    idx = _nearest(lineWave, lam)
    resid = (lineWave[idx]-lam)/np.abs(dsp)
    return {"coeffs": coeffs, "order_offset": dk, "shift": shift, "slitlet": jj, "y": yy, "amp": aa, "m": m, "wave": lineWave[idx], "resid": resid, "dsp": dsp, "use": use, "rms": sg, "messages": msgs}
#end solve

## The 2-D solution restricted to one order as a polynomial in pixel y: lambda(y) = sum_k p_k y^k
## (exact: m*lambda is a polynomial of degree degree_y in y for fixed m)
def orderPolynomial(ref, coeffs, m):
    du = ref['degree_y']
    dn = ref['degree_order']
    n = (m-ref['order_center'])/ref['order_scale']
    #coefficients in u
    cu = np.zeros(du+1)
    k = 0
    for i in range(du+1):
        for j in range(dn+1):
            cu[i] += coeffs[k]*n**j
            k += 1
    cu /= m
    #u = (y - yc)/ys  ->  polynomial in y
    poly = np.polynomial.polynomial
    py = np.zeros(1)
    base = np.array([-ref['y_center']/ref['y_scale'], 1./ref['y_scale']])
    term = np.ones(1)
    for i in range(du+1):
        py = poly.polyadd(py, cu[i]*term)
        term = poly.polymul(term, base)
    out = np.zeros(du+1)
    out[:len(py)] = py
    return out
#end orderPolynomial

## Median shift in px of solution coeffs1 relative to coeffs0 (same reference geometry) over a grid of pixels along
## the dispersion and the orders of slitlets 0..nslits-1: (lambda1 - lambda0)/dispersion0
def medianShift(ref, coeffs0, coeffs1, nslits, npix=None):
    if (npix is None):
        npix = 2*ref['y_center']
    yy = np.linspace(0.05*npix, 0.95*npix, 19)
    ms = orderNumber(ref, np.arange(nslits)).astype(np.float64)
    (Y, M) = np.meshgrid(yy, ms)
    (l0, d0) = evaluate(ref, coeffs0, Y.ravel(), M.ravel())
    (l1, d1) = evaluate(ref, coeffs1, Y.ravel(), M.ravel())
    return float(np.median((l1-l0)/d0))
#end medianShift
