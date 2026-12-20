#!/usr/bin/python -u
"""2-D echelle wavelength calibration (wavelengthCalibrate option wavecal_echelle_2d = yes), superFATBOY 2.5.11.

One global fit for all orders:  m*lambda = sum_ij c_ij u^i n^j,  u = (y - y_center)/y_scale,
n = (m - order_center)/order_scale, where y is the pixel along the dispersion direction and m the echelle
order number (m = order_zero + order_sign*slitlet).  The grating equation makes m*lambda a smooth function
of position, so lines in every order constrain every other order and an order with few lines still gets a
good solution (EXPERT: 94 orders, 15-40 ThAr lines in most, none in the 19 reddest).

The solution starts from a stored reference (a text file in data/config, readReferenceSolution): a global
shift search (solve), then the arc peaks (findPeaks) are matched to the line list with a shrinking tolerance,
refitting each round.  By default only a low-order correction to the reference is fit (fitCoeffs), so orders
without lines keep the reference's shape.  orderPolynomial turns the result into the per-slitlet polynomial
that wavelengthCalibrate stores in the header (PCFk_Sxx); medianShift measures a solution against another.
Pure numpy/scipy; no pipeline state (wavelengthCalibrateProcess.echelle2DCalibrate drives it).
"""
import math
import numpy as np
from scipy.ndimage import median_filter, maximum_filter
from scipy.optimize import curve_fit

REQUIRED_KEYS = ["order_zero", "order_sign", "y_center", "y_scale", "order_center", "order_scale", "degree_y", "degree_order"]

def readReferenceSolution(filename):
    """Read a stored reference 2-D echelle solution (for EXPERT: data/config/wc_expert_ehr_2d.dat).

    File format: '#' comments; 'keyword value' lines for order_zero, order_sign, y_center, y_scale, order_center,
    order_scale, degree_y, degree_order; and 'i j c_ij' lines (power of u, power of n, coefficient).  Missing
    c_ij are 0.

    Args:
        filename: path of the solution file.
    Returns:
        dict with the keywords (order_zero, order_sign, degree_y, degree_order as int, the rest float) and
        'coeffs', the c_ij flattened with i (power of u) outer and j (power of n) inner, length
        (degree_y+1)*(degree_order+1).
    Raises:
        ValueError if a required keyword is missing.
    """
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

def writeReferenceSolution(filename, ref, header=[]):
    """Write a solution in the format readReferenceSolution reads.

    Args:
        filename: output path (overwritten).
        ref: dict as returned by readReferenceSolution, with 'coeffs' set to the solution to store.
        header: comment lines to put at the top (without the leading '#').
    """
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

def design(ref, y, m, du=None, dn=None):
    """Design matrix of the 2-D model for pixels y in orders m.

    Columns are u^i n^j (i = 0..du outer, j = 0..dn inner, the order of ref['coeffs']) with
    u = (y - y_center)/y_scale and n = (m - order_center)/order_scale, so both are about -1..1 (raw pixels would
    make the high powers of u ill conditioned).

    Args:
        ref: reference dict (centers, scales, degrees).
        y: pixel positions along the dispersion (scalar or array).
        m: echelle order number of each y (scalar or array, broadcast with y).
        du, dn: highest powers to include (default: the reference's degrees; smaller values give the design matrix
            of a low-order correction).
    Returns:
        array (len(y), (du+1)*(dn+1)).
    """
    if (du is None):
        du = ref['degree_y']
    if (dn is None):
        dn = ref['degree_order']
    u = (np.asarray(y, dtype=np.float64)-ref['y_center'])/ref['y_scale']
    n = (np.asarray(m, dtype=np.float64)-ref['order_center'])/ref['order_scale']
    return np.vstack([u**i*n**j for i in range(du+1) for j in range(dn+1)]).T
#end design

def evaluate(ref, coeffs, y, m, du=None, dn=None):
    """Wavelength and dispersion of the model at pixel y in order m.

    The model fits m*lambda, so lambda = (design @ coeffs)/m.  The dispersion is the central difference of
    lambda over +/-0.5 px, signed (negative for EXPERT, where wavelength decreases with y).

    Returns:
        (wavelength, dispersion in wavelength units per pixel), arrays shaped like y.
    """
    y = np.asarray(y, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    lam = design(ref, y, m, du, dn)@coeffs/m
    dsp = (design(ref, y+0.5, m, du, dn)@coeffs-design(ref, y-0.5, m, du, dn)@coeffs)/m
    return (lam, dsp)
#end evaluate

def orderNumber(ref, j, orderOffset=0):
    """Echelle order number of slitlet index j (0-based, slitlet j+1): order_zero + order_sign*(j+1) + orderOffset.

    For EXPERT order_zero = 162 and order_sign = -1, so slitlet k is order 162 - k.  orderOffset shifts every
    order by a constant (searched by solve in case the slitlet numbering moved by a whole order).  j may be an array.
    """
    return ref['order_zero']+ref['order_sign']*(j+1)+orderOffset
#end orderNumber

def findPeaks(cut, sigma=8., saturation=None, edge=10, window=7, medianWidth=51):
    """Arc line peaks in one 1-d cut.

    The continuum (running median of width medianWidth) is subtracted; candidates are local maxima (window
    pixels) above sigma times the robust noise (1.4826 MAD), at least 'edge' pixels from the ends, not saturated;
    each is centroided with a Gaussian + constant fit over 9 pixels and kept if the center moves by < 1.5 px, sigma
    is 0.8-4 px and the amplitude is positive.

    Args:
        cut: 1-d array (NaN allowed).
        sigma: detection threshold in noise units.
        saturation: reject peaks whose neighborhood reaches this level (None = no check).
        edge: pixels ignored at each end.
        window: local-maximum window (pixels).
        medianWidth: width of the continuum median filter (pixels).
    Returns:
        (positions, amplitudes, sigmas) arrays of the accepted peaks (empty if the cut has too few good pixels
        or no noise).
    """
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
    """Index in the sorted array sortedWave of the value nearest to each element of lam."""
    j = np.searchsorted(sortedWave, lam).clip(1, len(sortedWave)-1)
    return np.where(np.abs(sortedWave[j-1]-lam) < np.abs(sortedWave[j]-lam), j-1, j)

def _robustSigma(x):
    """Robust standard deviation 1.4826 x median absolute deviation (0 for an empty array)."""
    if (len(x) == 0):
        return 0.
    return 1.4826*np.median(np.abs(x-np.median(x)))

def fitCoeffs(ref, y, m, w, correction=None):
    """Least-squares coefficients of the 2-D model for lines at pixel y in order m with list wavelengths w.

    Args:
        ref: reference dict.
        y, m, w: line pixel positions, order numbers and wavelengths.
        correction: None = fit every coefficient (needs lines in all orders, or the unlit orders extrapolate wildly);
            (du, dn) = keep the reference solution and fit only a correction of those degrees to it
            (EXPERT default (2, 1): 6 coefficients, low-order terms in y (shift, scale, curvature) and in
            order number, so orders with no lines keep the reference's shape).
    Returns:
        full coefficient vector (same layout as ref['coeffs']).
    """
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

def solve(ref, peaks, lineWave, shiftRange=20., orderOffsets=[0], tolerances=[1.0, 0.6, 0.4, 0.4], clipSigma=3., minClip=0.15, correction=None):
    """Solve for the 2-D wavelength solution from the arc peaks of every order.

    Steps: (1) a search over the order offsets and a shift along the dispersion (+/-shiftRange px in 0.25 px
    steps), keeping the combination that puts most peaks within 0.5 px of a line-list line; (2) for each
    tolerance in tolerances (pixels): pair every peak with the nearest list line, keep pairs closer than the
    tolerance, fit (fitCoeffs), and iterate 5 times clipping at max(clipSigma x robust sigma, minClip) px.  The
    tolerance shrinks round by round (default 1.0, 0.6, 0.4, 0.4) because the first rounds only have to be right
    near where the reference is already good, and each fit pulls the order ends in for the next round.

    Args:
        ref: reference dict (readReferenceSolution).
        peaks: per slitlet j, (positions, amplitudes) from findPeaks, or None.
        lineWave: line list wavelengths (blends already removed), same units as the solution.
        shiftRange, orderOffsets, tolerances, clipSigma, minClip: search/matching parameters.
        correction: None or (du, dn), see fitCoeffs.
    Returns:
        None if there are no peaks or too few lines matched (fewer than twice the number of free
        coefficients) at some tolerance; otherwise a dict: coeffs, order_offset, shift (px), per-peak arrays
        (slitlet index 'slitlet', 'y', 'amp', order 'm', matched list 'wave', 'resid' in px, 'dsp', 'use'
        flag), 'rms' (robust, px) and 'messages' (one log line per round).
    Note:
        The returned 'wave'/'resid' use the match made with the FINAL coefficients, while 'use' is the mask of the
        last tolerance round, so a used peak whose nearest line changed in the final refit shows a large residual.
    """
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

def orderPolynomial(ref, coeffs, m):
    """The 2-D solution restricted to one order as a polynomial in pixel y: lambda(y) = sum_k p_k y^k.

    For fixed m, m*lambda is a polynomial of degree degree_y in u, hence in y, so the conversion is exact:
    the n-dependence is collapsed first, the result divided by m, and u = (y - y_center)/y_scale expanded.  The
    pipeline stores this per slitlet as PCFk_Sxx (degree 6 for EXPERT).

    Args:
        ref: reference dict.
        coeffs: full coefficient vector.
        m: echelle order number.
    Returns:
        array of degree_y+1 coefficients p_0..p_degree_y (lowest power first).
    """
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

def medianShift(ref, coeffs0, coeffs1, nslits, npix=None):
    """Median shift in pixels of solution coeffs1 relative to coeffs0, (lambda1 - lambda0)/dispersion0, over a grid
    of 19 positions (5%-95% of npix) in each of the orders of slitlets 0..nslits-1.

    Used to report how far the nightly solution is from the reference (and in the drift code, a drift from the
    master).  npix defaults to 2*y_center.
    """
    if (npix is None):
        npix = 2*ref['y_center']
    yy = np.linspace(0.05*npix, 0.95*npix, 19)
    ms = orderNumber(ref, np.arange(nslits)).astype(np.float64)
    (Y, M) = np.meshgrid(yy, ms)
    (l0, d0) = evaluate(ref, coeffs0, Y.ravel(), M.ravel())
    (l1, d1) = evaluate(ref, coeffs1, Y.ravel(), M.ravel())
    return float(np.median((l1-l0)/d0))
#end medianShift
