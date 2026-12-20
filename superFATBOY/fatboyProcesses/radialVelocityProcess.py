from superFATBOY.fatboyDataUnit import fatboyDataUnit
from superFATBOY.fatboyLibs import *
from superFATBOY.fatboyLog import fatboyLog
from superFATBOY.fatboyProcess import fatboyProcess

import numpy as np
import math
import fnmatch
import superFATBOY
import inspect
import os
import re
import traceback
from scipy.optimize import leastsq

usePlot = True
try:
    import matplotlib
    import matplotlib.pyplot as plt
except Exception as ex:
    print("Warning: Could not import matplotlib!")
    usePlot = False

SPEED_OF_LIGHT = 299792.458 #km/s

class radialVelocityProcess(fatboyProcess):
    """Radial velocities of extracted spectra by cross-correlation with a line mask (superFATBOY 2.5.13).

    Where it sits: after extractSpectra (and wavelengthCalibrate, whose per-slitlet polynomial solutions in the
    header it uses).  Each extracted spectrum (one echelle order or slitlet) is continuum normalized and
    cross-correlated with a weighted box mask.  A Gaussian fit to each order's CCF gives that order's RV; the
    frame RV is a Gaussian fit to the inverse-variance weighted SUM of the order CCFs.  The photon-noise error is
    Bouchy et al. (2001) from the CCF slope and the extraction noise map.  The velocity correction is the
    barycentric correction (astropy) or, for daytime sky / solar frames, the Sun's velocity relative to the site.

    Inputs: the FDU's extracted spectra (shape (nspec, npix)), the noise map 'noisemap' if present, the
    wavelength solution in the header (PORDERxx and PCFi_Sxx, or PORDER and PCOEFF_i), SPEC_nn keywords
    ('Slitlet N: [ylo:yhi]') to map spectra to slitlets, and a time keyword, RA/DEC (or rv_target_file) and
    rv_site for the correction.  Outputs: radialVelocities/rv_<frame>.fits (primary header = frame header + RV
    keywords; image extension CCF = one row per spectrum plus the summed CCF; table extension ORDERS = per-order
    results with a NOTE saying why an order was not used), radialVelocities/rv_summary.txt (one line per frame),
    optionally ccf_<frame>.png, and the RV keywords (see rvKeys) in the frame header.

    Design choices (EXPERT, 2019 data; see CHANGELOG 2.5.13 and docs/processes/spectroscopy.md):
      * The mask boxes are integrated EXACTLY over fractional pixels with cumulative sums, and the line set is
        fixed across the whole velocity grid, so the CCF does not jump as lines move across pixel boundaries.
      * The frame RV uses inverse-variance weights per order.  Weighting by line count let a few noisy blue
        orders pull the RV by up to 0.5 km/s.
      * Wavelengths are evaluated in float64 from the header coefficients; fatboyLibs.getWavelengthSolution is
        float32, which rounds 6000 A to ~18 m/s.
      * The order-mean RV (RVWMEAN) is only a consistency check; outliers are clipped in velocity (5 x MAD).

    Failure behavior: execute() never fails the pipeline.  A frame with no usable order, no mask lines or a
    failed summed fit logs an ERROR and gets no RV (and no rv_ file); frames with fewer than rv_min_orders orders
    get RVQUAL = poor (on EXPERT these were S/N 1-3 per pixel frames, where the coarse search can lock onto a
    noise peak).  All options are documented by superFatboy3.py -list.
    """
    _modeTags = ["spectroscopy"]
    _datadir = os.path.dirname(inspect.getfile(superFATBOY))+"/data"

    ## OVERRIDE execute
    def execute(self, fdu, prevProc=None):
        """Measure the RV of one frame and write rv_<frame>.fits, the summary line and (write_plots) the CCF plot.

        Skips (returns True, writes nothing) objects matching rv_skip_objects (e.g. thar_*) and frames without
        extracted spectra.  If the rv_ file already exists and overwrite_files = no, its RV keywords are read back
        into the frame header instead of remeasuring.  Any exception in measureRV is logged with a traceback and the
        frame continues through the pipeline without an RV.

        Args:
            fdu: fatboyDataUnit of an extracted spectrum frame.
            prevProc: unused (kept for the process interface).
        Returns:
            True always (a missing RV is not a pipeline failure).
        """
        print("Radial Velocity")
        print(fdu._identFull)

        if (self.matchesAny(fdu._id, self.getOption("rv_skip_objects", fdu.getTag()))):
            print("radialVelocityProcess::execute> Skipping "+fdu.getFullId()+" (rv_skip_objects).")
            self._log.writeLog(__name__, "Skipping "+fdu.getFullId()+" (rv_skip_objects).")
            return True
        if (not fdu.hasProperty("extracted")):
            print("radialVelocityProcess::execute> Warning: "+fdu.getFullId()+" has no extracted spectra.  Run extractSpectra first.  Skipping.")
            self._log.writeLog(__name__, fdu.getFullId()+" has no extracted spectra.  Run extractSpectra first.  Skipping.", type=fatboyLog.WARNING)
            return True

        #Output exists: read its RV keywords into the header and move on (the data stay the extracted spectra)
        outdir = str(self._fdb.getParam("outputdir", fdu.getTag()))
        rvfile = outdir+"/radialVelocities/rv_"+fdu.getFullId()
        if (os.access(rvfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "no"):
            hdr = pyfits.getheader(rvfile)
            fdu.updateHeader(dict((k, hdr[k]) for k in self.rvKeys() if k in hdr))
            return True

        try:
            result = self.measureRV(fdu)
        except Exception as ex:
            print("radialVelocityProcess::execute> ERROR: RV measurement failed for "+fdu.getFullId()+": "+str(ex))
            self._log.writeLog(__name__, "RV measurement failed for "+fdu.getFullId()+": "+str(ex), type=fatboyLog.ERROR)
            traceback.print_exc()
            return True
        if (result is None):
            return True
        try:
            #Files first, frame header last: a failed write must not leave RV keywords in the header with no rv_ file or summary row behind them
            self.writeRVFile(fdu, rvfile, result)
            self.updateSummary(fdu, outdir, result)
            if (self.getOption("write_plots", fdu.getTag()).lower() == "yes" and usePlot):
                self.plotCCF(fdu, outdir, result)
            fdu.updateHeader(result['header'])
        except Exception as ex:
            #A failed write must not disable the frame and lose its extracted spectrum
            print("radialVelocityProcess::execute> ERROR: could not write the RV results for "+fdu.getFullId()+": "+str(ex))
            self._log.writeLog(__name__, "could not write the RV results for "+fdu.getFullId()+": "+str(ex), type=fatboyLog.ERROR)
            traceback.print_exc()
        return True
    #end execute

    def rvKeys(self):
        """Names of the header keywords this process writes (used to restore them when an existing rv_ file is reused)."""
        return ['RV', 'RVERR', 'RVRAW', 'BERV', 'RVBCTYPE', 'BJD_TDB', 'RVTIME', 'RVTKEY', 'RVFWHM', 'RVCONTR', 'RVNORD', 'RVQUAL', 'RVWMEAN', 'RVWERR', 'RVEFF', 'RVCHI2', 'RVMASK', 'RVSITE']
    #end rvKeys

    def matchesAny(self, name, patterns):
        """Does name match any of a comma separated list of fnmatch patterns (case insensitive)?

        Args:
            name: object name.
            patterns: 'thar_*,sky' style string, or None / empty.
        Returns:
            True if any pattern matches; False for an empty or None list.
        """
        if (patterns is None or str(patterns).strip() == ''):
            return False
        for p in str(patterns).split(','):
            if (p.strip() != '' and fnmatch.fnmatch(str(name).lower(), p.strip().lower())):
                return True
        return False
    #end matchesAny

    ## OVERRIDE set default options here
    def setDefaultOptions(self):
        """Register the rv_* options (and write_plots) with their defaults and _optioninfo text for superFatboy3.py -list."""
        self._options.setdefault('rv_mask', 'rv_mask_solar_R80k.dat')
        self._optioninfo.setdefault('rv_mask', 'CCF line mask: a file of wavelength (same units as the wavelength\nsolution) and weight; looked up in data/linelists if not a path.\nrv_mask_solar_R80k.dat = solar flux atlas lines at R=80000 (FGK stars).')
        self._options.setdefault('rv_mask_width', '1.0')
        self._optioninfo.setdefault('rv_mask_width', 'Width of each mask box in km/s (about one pixel at R=80000).')
        self._options.setdefault('rv_guess', None)
        self._optioninfo.setdefault('rv_guess', 'Starting RV (km/s, topocentric, i.e. as observed).  Default: found by\na coarse CCF over +/- rv_search_range.')
        self._options.setdefault('rv_search_range', '200')
        self._optioninfo.setdefault('rv_search_range', 'Half-range (km/s) of the coarse search when rv_guess is not given.')
        self._options.setdefault('rv_window', '25')
        self._optioninfo.setdefault('rv_window', 'Half-width (km/s) of the fine CCF around the guess.')
        self._options.setdefault('rv_step', '0.25')
        self._optioninfo.setdefault('rv_step', 'Velocity step (km/s) of the fine CCF.')
        self._options.setdefault('rv_trim_pixels', '100')
        self._optioninfo.setdefault('rv_trim_pixels', 'Pixels ignored at each end of every extracted spectrum (low blaze, flat edges).')
        self._options.setdefault('rv_continuum_order', '5')
        self._optioninfo.setdefault('rv_continuum_order', 'Polynomial order of the upper-envelope continuum fit per spectrum.')
        self._options.setdefault('rv_min_lines', '5')
        self._optioninfo.setdefault('rv_min_lines', 'Minimum number of mask lines for an order to be used.')
        self._options.setdefault('rv_min_ccf_snr', '5')
        self._optioninfo.setdefault('rv_min_ccf_snr', 'Minimum CCF contrast / CCF noise for an order RV to be accepted.')
        self._options.setdefault('rv_min_orders', '10')
        self._optioninfo.setdefault('rv_min_orders', 'Frames with fewer accepted orders get RVQUAL = poor and a warning\n(faint frames, where the coarse search can lock onto noise).')
        self._options.setdefault('rv_orders', None)
        self._optioninfo.setdefault('rv_orders', 'Slitlets/orders to use (1-based, e.g. 10-75,80).  Default: all.')
        self._options.setdefault('rv_telluric_windows', '5880:5990,6270:6330,6860:6960,7160:7340,7590:7720,8110:8350,8900:9400')
        self._optioninfo.setdefault('rv_telluric_windows', 'Observed-frame wavelength ranges lo:hi (comma separated) where mask lines\nare dropped (O2, H2O bands).  none = keep all.')
        self._options.setdefault('rv_skip_objects', None)
        self._optioninfo.setdefault('rv_skip_objects', 'Objects to skip (comma separated, wildcards allowed), e.g. thar_* for arc\nframes reduced as objects.')
        self._options.setdefault('rv_solar_objects', 'sun,solar,sky')
        self._optioninfo.setdefault('rv_solar_objects', 'Objects that are (scattered) sunlight: corrected with the Sun\'s velocity\nrelative to the observer instead of the barycentric correction, so RV ~ 0.')
        self._options.setdefault('rv_site', None)
        self._optioninfo.setdefault('rv_site', 'Observatory latitude,longitude(east+),altitude_m for the barycentric\ncorrection (e.g. 32.4420,-110.7890,2791).  Not set = no correction.')
        self._options.setdefault('rv_time_keyword', 'FCJD,MJD-OBS,JD,DATE-OBS')
        self._optioninfo.setdefault('rv_time_keyword', 'Header keywords for the observation time, first present wins (JD,\nMJD or ISO date).  Keywords in rv_midpoint_keywords are used as is;\nothers are taken as the start and EXPTIME/2 is added.')
        self._options.setdefault('rv_midpoint_keywords', 'FCJD,MJD-MID,JD-MID,BJD-MID')
        self._optioninfo.setdefault('rv_midpoint_keywords', 'Time keywords that already give the (flux-weighted) exposure midpoint.')
        self._options.setdefault('rv_ra_keyword', 'RA')
        self._optioninfo.setdefault('rv_ra_keyword', 'Header keyword for the target RA (degrees or hh:mm:ss).')
        self._options.setdefault('rv_dec_keyword', 'DEC')
        self._optioninfo.setdefault('rv_dec_keyword', 'Header keyword for the target Dec (degrees or dd:mm:ss).')
        self._options.setdefault('rv_target_file', None)
        self._optioninfo.setdefault('rv_target_file', 'Optional table: object ra_deg dec_deg [pmra pmdec (mas/yr) epoch\n(yr) parallax (mas)].  Overrides the header coordinates and applies\nproper motion (tau Ceti moves 30" in 20 yr: ~4 m/s in the correction).')
        self._options.setdefault('rv_error_floor', '5')
        self._optioninfo.setdefault('rv_error_floor', 'Floor (m/s) for the reported error RVEFF = max(RVERR photon, RVWERR order scatter, floor).\nEXPERT repeat observations scatter 3-30 x the photon error on faint stars and ~3-5 m/s on bright ones.')
        self._options.setdefault('write_plots', 'no')
        self._optioninfo.setdefault('write_plots', 'Write radialVelocities/ccf_<frame>.png (summed CCF and order RVs).')
    #end setDefaultOptions

    def readMask(self, fdu):
        """Read the CCF line mask (once per file; cached on the process).

        The mask is a text file of wavelength and weight (second column; 1 if absent), '#' comments, in the same
        units as the wavelength solution (Angstrom for EXPERT).  A name that is not an existing path is looked up in
        superFATBOY/data/linelists.  Lines are returned sorted by wavelength, float64.

        Args:
            fdu: used only for its tag (option lookup).
        Returns:
            ((wavelengths, weights), basename of the mask file).
        """
        mask = self.getOption("rv_mask", fdu.getTag())
        if (not os.access(mask, os.F_OK) and os.access(self._datadir+"/linelists/"+mask, os.F_OK)):
            mask = self._datadir+"/linelists/"+mask
        if (not hasattr(self, '_maskCache')):
            self._maskCache = dict()
        if (mask not in self._maskCache):
            m = np.loadtxt(mask, comments='#', ndmin=2)
            w = m[:, 1] if m.shape[1] > 1 else np.ones(m.shape[0])
            idx = np.argsort(m[:, 0])
            self._maskCache[mask] = (m[idx, 0].astype(np.float64), w[idx].astype(np.float64))
            print("radialVelocityProcess::readMask> Read "+str(m.shape[0])+" lines from "+mask)
            self._log.writeLog(__name__, "Read "+str(m.shape[0])+" mask lines from "+mask)
        return self._maskCache[mask], os.path.basename(mask)
    #end readMask

    def hval(self, fdu, key):
        """Header value for key from the wavelength-calibration header first (property 'wcHeader'), then the frame header.

        Returns None if neither has it.
        """
        if (fdu.hasProperty("wcHeader") and key in fdu.getProperty("wcHeader")):
            return fdu.getProperty("wcHeader")[key]
        if (fdu.hasHeaderValue(key)):
            return fdu.getHeaderValue(key)
        return None
    #end hval

    def spectrumSlitIndex(self, fdu, j):
        """0-based slitlet index of extracted spectrum j.

        Reads the SPEC_nn keyword ('Slitlet N: [ylo:yhi]', written by extractSpectra) so that spectra extracted
        from only some slitlets still pair with the right wavelength solution; falls back to j if it is missing.
        """
        v = self.hval(fdu, 'SPEC_%02d' % (j+1))
        if (v is not None):
            m = re.match(r'Slitlet (\d+):', str(v))
            if (m is not None):
                return int(m.group(1))-1
        return j
    #end spectrumSlitIndex

    def wavelengths(self, fdu, islit, npix):
        """Double precision wavelengths of every pixel of slitlet islit, from the header polynomial.

        Uses PORDERxx and PCFi_Sxx (per-slitlet solutions), or a single PORDER / PCOEFF_i solution.  Evaluated with
        np.polyval in float64 (fatboyLibs.getWavelengthSolution is float32, which rounds 6000 A to ~18 m/s).

        Args:
            fdu: frame with the wavelength keywords.
            islit: 0-based slitlet index.
            npix: number of pixels along the dispersion.
        Returns:
            float64 array of length npix, or None if the slitlet has no (complete) solution.
        """
        xs = np.arange(npix, dtype=np.float64)
        s = '%02d' % (islit+1)
        porder = self.hval(fdu, 'PORDER'+s)
        if (porder is not None):
            coeffs = [self.hval(fdu, 'PCF'+str(i)+'_S'+s) for i in range(int(porder)+1)]
        elif (self.hval(fdu, 'PORDER') is not None):
            coeffs = [self.hval(fdu, 'PCOEFF_'+str(i)) for i in range(int(self.hval(fdu, 'PORDER'))+1)]
        else:
            return None
        if (any(c is None for c in coeffs)):
            return None
        return np.polyval(np.array(coeffs[::-1], dtype=np.float64), xs)
    #end wavelengths

    def continuum(self, x, s, good, order):
        """Upper-envelope polynomial continuum of one spectrum.

        Fits a polynomial of the given order to the good pixels and iterates, rejecting absorption (residual below
        -1 sigma) and spikes (above +3 sigma) with sigma = 1.4826 MAD, up to 8 times or until the selection stops
        changing.  The fit is done on x scaled to about -1..1 so high orders stay well conditioned.

        Args:
            x: pixel coordinates.
            s: flux (values at bad pixels are ignored).
            good: boolean mask of pixels to fit.
            order: polynomial order (rv_continuum_order).
        Returns:
            The continuum at every x, or None if fewer than order+3 good pixels remain.
        """
        g = good.copy()
        xn = (x-x.mean())/(0.5*(x.max()-x.min()))
        p = None
        for it in range(8):
            if (g.sum() < order+3):
                return None
            p = np.polyfit(xn[g], s[g], order)
            r = s-np.polyval(p, xn)
            sd = 1.4826*np.median(np.abs(r[g]-np.median(r[g])))
            gnew = good & (r > -1.0*sd) & (r < 3.0*sd)
            if (np.array_equal(gnew, g)):
                break
            g = gnew
        return np.polyval(p, xn)
    #end continuum

    def prepareOrder(self, flux, noise, lam, trim, cont_order):
        """Continuum normalize one extracted spectrum and build its variance and increasing wavelength axis.

        Reverses the arrays if the wavelengths decrease (EXPERT orders do), masks non-finite and zero pixels and
        rv_trim_pixels at each end, divides by the continuum, and scales the extraction noise by the same continuum.
        Without a noise map the variance is a rough stand-in: the robust scatter (1.4826 x median absolute residual,
        times 1.2) of the normalized spectrum about its 5-pixel running mean.

        Args:
            flux: extracted flux (npix).
            noise: extraction noise (npix) or None.
            lam: wavelength of each pixel (npix, float64).
            trim: pixels ignored at each end.
            cont_order: continuum polynomial order.
        Returns:
            (lam, normalized flux, variance, good mask), all increasing in wavelength, or None if fewer than a quarter
            of the pixels are good or the continuum fit fails or is not positive.
        """
        npix = len(flux)
        if (lam[-1] < lam[0]):
            flux = flux[::-1]
            lam = lam[::-1]
            if (noise is not None):
                noise = noise[::-1]
        x = np.arange(npix, dtype=np.float64)
        good = np.isfinite(flux) & (flux != 0)
        good[:trim] = False
        good[npix-trim:] = False
        if (good.sum() < npix//4):
            return None
        cont = self.continuum(x, np.where(good, flux, 0), good, cont_order)
        if (cont is None or np.any(cont[good] <= 0)):
            return None
        norm = np.where(good, flux/np.where(cont > 0, cont, 1), 0)
        if (noise is not None and np.any(noise[good] > 0)):
            var = np.where(good, (noise/np.where(cont > 0, cont, 1))**2, 0)
        else:
            #No noise map: scatter of the normalized spectrum about a 5-pixel running median
            hp = norm-np.convolve(norm, np.ones(5)/5., mode='same')
            sd = 1.4826*np.median(np.abs(hp[good]))*1.2
            var = np.where(good, sd**2, 0)
        return (lam, norm, var, good)
    #end prepareOrder

    def orderCCF(self, prep, lamL, wL, v, width_kms):
        """CCF of one prepared order with the mask at the velocities v, as sums that can be combined across orders.

        Each mask line is a box of width width_kms (rest wavelength shifted by the Doppler factor 1 + v/c), whose
        flux is integrated exactly over fractional pixels using the cumulative sum of the normalized spectrum.  The
        set of lines is fixed for the whole velocity grid: a line is kept only if it falls inside the good wavelength
        range and its box never touches a bad pixel at any velocity in v, so the CCF does not change character from
        step to step.  The CCF value is num/den, a weighted mean of the flux in the boxes (a dip at the true RV).

        Args:
            prep: output of prepareOrder.
            lamL, wL: mask wavelengths and weights.
            v: velocities (km/s, topocentric) at which to evaluate.
            width_kms: box width in km/s.
        Returns:
            (num, vnum, den, nlines): num = sum_l w_l F_l, vnum = sum_l w_l^2 Var_l, den = sum_l w_l (box width
            in pixels), each of length len(v), and the number of lines used; or None if no line qualifies.
            Summing num, vnum and den over orders (with weights) gives the summed CCF and its variance.
        """
        lam, norm, var, good = prep
        npix = len(lam)
        pix = np.arange(npix, dtype=np.float64)
        lo = lam[good].min()
        hi = lam[good].max()
        dop = 1.0+v/SPEED_OF_LIGHT
        sel = (lamL*dop.min() > lo) & (lamL*dop.max() < hi)
        if (sel.sum() == 0):
            return None
        lamL = lamL[sel]
        wL = wL[sel]
        #pixel position of each line at each velocity and box half-width in pixels
        dlam = np.gradient(lam)
        p = np.interp(np.outer(dop, lamL), lam, pix) #(nv, nlines)
        hw = 0.5*width_kms/SPEED_OF_LIGHT*lamL/np.interp(lamL, lam, dlam)
        a = p-hw[None, :]+0.5 #edge coordinates
        b = p+hw[None, :]+0.5
        #drop lines whose box ever touches a bad pixel
        badcum = np.concatenate([[0], np.cumsum(~good)])
        ia = np.floor(a.min(0)).astype(int).clip(0, npix)
        ib = np.ceil(b.max(0)).astype(int).clip(0, npix)
        ok = (badcum[ib]-badcum[ia] == 0) & (ia > 0) & (ib < npix)
        if (ok.sum() == 0):
            return None
        a = a[:, ok]
        b = b[:, ok]
        wL = wL[ok]
        edges = np.arange(npix+1, dtype=np.float64)
        cf = np.concatenate([[0], np.cumsum(norm)])
        cv = np.concatenate([[0], np.cumsum(var)])
        F = np.interp(b, edges, cf)-np.interp(a, edges, cf)
        V = np.interp(b, edges, cv)-np.interp(a, edges, cv)
        num = (F*wL[None, :]).sum(1)
        vnum = (V*wL[None, :]**2).sum(1)
        den = ((b-a)*wL[None, :]).sum(1)
        return (num, vnum, den, int(ok.sum()))
    #end orderCCF

    def fitGaussian(self, v, ccf, err):
        """Fit an absorption Gaussian c0 - A exp(-(v - v0)^2 / (2 s^2)) to a CCF by least squares (scipy leastsq).

        Starting values: v0 at the minimum, A from the median of the outer eighths of the CCF (c0), s from the
        half-depth width.  The fit is rejected (None) if it does not converge, is non-finite, has a non-positive
        depth, a width larger than half the velocity range, or a center outside v.

        Args:
            v: velocities (km/s).
            ccf: CCF values.
            err: 1-sigma error of each CCF value (scalar or array); weights the fit.
        Returns:
            array [v0, s, A, c0] (s > 0), or None.
        """
        nedge = max(len(ccf)//8, 1)
        c0 = np.median(np.r_[ccf[:nedge], ccf[-nedge:]])
        i = np.argmin(ccf)
        A = c0-ccf[i]
        if (not np.isfinite(A) or A <= 0):
            return None
        half = np.where(ccf < c0-0.5*A)[0]
        s0 = max((v[half].max()-v[half].min())/2.3548 if len(half) > 1 else 3.0, 1.0)
        def resid(p):
            return (ccf-(p[3]-p[2]*np.exp(-(v-p[0])**2/(2*p[1]**2))))/err
        p, ier = leastsq(resid, [v[i], s0, A, c0])
        if (ier not in (1, 2, 3, 4) or not np.all(np.isfinite(p)) or p[2] <= 0 or abs(p[1]) > (v[-1]-v[0])/2):
            return None
        if (p[0] < v[0] or p[0] > v[-1]):
            return None
        p[1] = abs(p[1])
        return p
    #end fitGaussian

    def ccfError(self, v, ccf, err, pixel_kms):
        """Photon-noise RV error from the CCF slope (Bouchy et al. 2001): sigma = 1/sqrt(sum (dCCF/dv / err)^2).

        The CCF is oversampled (step much smaller than a pixel) but independent points are about one pixel apart,
        so the sum is scaled by step/pixel_kms.

        Args:
            v: velocities, ccf: CCF values, err: their 1-sigma errors (all the same length).
            pixel_kms: pixel size in km/s (c * median(dlambda/lambda)).
        Returns:
            Error in km/s (inf if the slope is zero).
        """
        step = v[1]-v[0]
        d = np.gradient(ccf, step)
        q = np.sum((d/err)**2)*step/pixel_kms
        if (q <= 0):
            return np.inf
        return 1.0/math.sqrt(q)
    #end ccfError

    def parseOrders(self, s):
        """Parse an order list such as '10-75,80' (1-based, inclusive ranges) into a set of 0-based slitlet indices.

        Returns None for an empty or None string (meaning all orders).
        """
        if (s is None or str(s).strip() == ''):
            return None
        out = set()
        for part in str(s).split(','):
            part = part.strip()
            if ('-' in part):
                a, b = part.split('-')
                out.update(range(int(a)-1, int(b)))
            elif (part != ''):
                out.add(int(part)-1)
        return out
    #end parseOrders

    def obsTime(self, fdu):
        """Observation time of the frame as an astropy Time (UTC), and the keyword it came from.

        Tries the keywords of rv_time_keyword in order; the first one present wins.  A number above 2400000 is read
        as a JD, a smaller number as an MJD, anything else as an ISO date.  Keywords listed in rv_midpoint_keywords
        (FCJD, the PMT flux-weighted mid exposure, for EXPERT) are used as is; any other keyword is taken as the
        exposure start and EXPTIME/2 is added.

        Returns:
            (Time, keyword), or (None, None) if no keyword is present.
        """
        from astropy.time import Time
        mids = [k.strip().upper() for k in str(self.getOption("rv_midpoint_keywords", fdu.getTag())).split(',')]
        for key in str(self.getOption("rv_time_keyword", fdu.getTag())).split(','):
            key = key.strip()
            val = self.hval(fdu, key)
            if (val is None or str(val).strip() == ''):
                continue
            try:
                fv = float(val)
                if (fv > 2400000):
                    t = Time(fv, format='jd', scale='utc')
                else:
                    t = Time(fv, format='mjd', scale='utc')
            except ValueError:
                t = Time(str(val).strip(), scale='utc')
            if (key.upper() not in mids):
                exptime = self.hval(fdu, 'EXPTIME')
                if (exptime is None):
                    exptime = fdu.exptime if hasattr(fdu, 'exptime') else 0
                t = t+0.5*float(exptime)/86400.
            return t, key
        return None, None
    #end obsTime

    def targetCoord(self, fdu, t):
        """Target coordinates as an astropy SkyCoord, and a short description of where they came from.

        If rv_target_file is set (a path, or a name in data/config) and lists the object: columns are
        name ra_deg dec_deg [pmra_cosdec pmdec (mas/yr) epoch (Julian year) [parallax (mas)]].  With proper motion
        the position is moved to the observation time t (apply_space_motion); a missing parallax is replaced by
        1 mas, which only matters for the (tiny) parallax part of the motion.  An object missing from the file
        logs a warning and falls back to the header RA/DEC (rv_ra_keyword / rv_dec_keyword; degrees, or
        hh:mm:ss / dd:mm:ss strings).

        Args:
            fdu: frame (object name, header).
            t: observation Time (for the proper-motion epoch).
        Returns:
            (SkyCoord, 'target file + proper motion' | 'target file' | 'header'), or (None, None) if no coordinates.
        """
        from astropy.coordinates import SkyCoord, Distance
        from astropy.time import Time
        import astropy.units as u
        tfile = self.getOption("rv_target_file", fdu.getTag())
        if (tfile is not None and not os.access(str(tfile), os.F_OK)):
            if (os.access(self._datadir+"/config/"+str(tfile), os.F_OK)):
                tfile = self._datadir+"/config/"+str(tfile)
            else:
                print("radialVelocityProcess::targetCoord> Warning: rv_target_file "+str(tfile)+" not found; using header coordinates.")
                self._log.writeLog(__name__, "rv_target_file "+str(tfile)+" not found; using header coordinates.", type=fatboyLog.WARNING)
                tfile = None
        if (tfile is not None):
            for line in open(str(tfile)):
                f = line.split('#')[0].split()
                if (len(f) >= 3 and f[0].lower() == str(fdu._id).lower()):
                    ra = float(f[1])
                    dec = float(f[2])
                    if (len(f) >= 6):
                        plx = float(f[6]) if len(f) >= 7 else 1.0
                        c = SkyCoord(ra*u.deg, dec*u.deg, pm_ra_cosdec=float(f[3])*u.mas/u.yr, pm_dec=float(f[4])*u.mas/u.yr,
                                     distance=Distance(parallax=max(plx, 1e-3)*u.mas), obstime=Time(float(f[5]), format='jyear'))
                        return c.apply_space_motion(new_obstime=t), 'target file + proper motion'
                    return SkyCoord(ra*u.deg, dec*u.deg), 'target file'
            print("radialVelocityProcess::targetCoord> Warning: "+str(fdu._id)+" is not in "+str(tfile)+"; using header coordinates.")
            self._log.writeLog(__name__, str(fdu._id)+" is not in "+str(tfile)+"; using header coordinates.", type=fatboyLog.WARNING)
        ra = self.hval(fdu, self.getOption("rv_ra_keyword", fdu.getTag()))
        dec = self.hval(fdu, self.getOption("rv_dec_keyword", fdu.getTag()))
        if (ra is None or dec is None or str(ra).strip() == '' or str(dec).strip() == ''):
            return None, None
        try:
            return SkyCoord(float(ra)*u.deg, float(dec)*u.deg), 'header'
        except ValueError:
            return SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg)), 'header'
    #end targetCoord

    def velocityCorrection(self, fdu):
        """Velocity correction for a frame: barycentric, or the Sun's motion for solar frames.

        The returned correction is ADDED to the measured RV (relativistically: rv = rvraw + corr + rvraw*corr/c).
          * Frames of objects matching rv_solar_objects (sky, solar): minus the rate of change of the Sun's
            distance from the site (astropy get_body, light-time corrected, +/-30 s), which is the velocity scattered
            sunlight shows, so the corrected RV is ~0.
          * Other objects: astropy's barycentric radial_velocity_correction for the coordinates from targetCoord and
            the site (rv_site = lat,lon(east +),alt_m), plus BJD_TDB (time + light travel time).
        No site, no time or no coordinates: a warning is logged and the RV is left topocentric (correction 0).

        Returns:
            (correction km/s, BJD_TDB or None, type string, Time or None, time keyword, site string).
        """
        import astropy.units as u
        from astropy.coordinates import EarthLocation, get_body
        from astropy.utils import iers
        iers.conf.auto_download = False
        t, tkey = self.obsTime(fdu)
        site = self.getOption("rv_site", fdu.getTag())
        if (t is None or site is None):
            msg = "no rv_site" if site is None else "no time keyword"
            print("radialVelocityProcess::velocityCorrection> Warning: "+msg+" for "+fdu.getFullId()+": RV is not corrected (topocentric).")
            self._log.writeLog(__name__, msg+" for "+fdu.getFullId()+": RV is not corrected (topocentric).", type=fatboyLog.WARNING)
            return (0.0, None, 'none', t, tkey, '')
        lat, lon, alt = [float(x) for x in str(site).split(',')]
        loc = EarthLocation.from_geodetic(lon*u.deg, lat*u.deg, alt*u.m)
        t = t.__class__(t, location=loc)
        if (self.matchesAny(fdu._id, self.getOption("rv_solar_objects", fdu.getTag()))):
            #Distance rate of the Sun as seen from the site (light-time corrected): what scattered sunlight shows
            dt = 30*u.s
            d1 = get_body('sun', t-dt, loc).distance.to(u.km).value
            d2 = get_body('sun', t+dt, loc).distance.to(u.km).value
            vsun = (d2-d1)/60.0
            return (-vsun, None, 'sun', t, tkey, str(site))
        c, src = self.targetCoord(fdu, t)
        if (c is None):
            print("radialVelocityProcess::velocityCorrection> Warning: no coordinates for "+fdu.getFullId()+": RV is not corrected (topocentric).")
            self._log.writeLog(__name__, "no coordinates for "+fdu.getFullId()+": RV is not corrected (topocentric).", type=fatboyLog.WARNING)
            return (0.0, None, 'none', t, tkey, str(site))
        berv = c.radial_velocity_correction('barycentric', obstime=t).to(u.km/u.s).value
        bjd = (t.tdb+t.light_travel_time(c)).jd
        return (float(berv), float(bjd), 'barycentric ('+src+')', t, tkey, str(site))
    #end velocityCorrection

    def measureRV(self, fdu):
        """Measure the RV of one frame.

        Steps: (1) continuum-normalize every extracted spectrum with a wavelength solution (prepareOrder), noting
        why any are dropped; (2) unless rv_guess is given, a coarse CCF summed over all orders over +/- rv_search_range
        km/s in 1 km/s steps gives the starting velocity (its minimum); (3) a fine CCF of every order over
        +/- rv_window km/s in steps of rv_step, with mask lines inside rv_telluric_windows removed at every velocity;
        (4) per order a Gaussian fit, accepted if the line count >= rv_min_lines and the contrast/noise >=
        rv_min_ccf_snr; accepted orders enter the summed CCF with weight 1/median(err)^2; (5) a Gaussian fit to the
        summed CCF gives the frame RV (RVRAW) and the Bouchy error; (6) the order RVs are also averaged (clipped at
        5 x MAD about the median, never tighter than 3 x the order's own error) as a check (RVWMEAN, RVWERR,
        RVCHI2); (7) the velocity correction is applied.

        Orders that do not reach the CCF are kept as rows with a NOTE (not in rv_orders, no wavelength solution,
        too few good pixels, no mask lines, too few lines, failed fit, low CCF S/N) so the ORDERS table always has
        one row per extracted spectrum.  USED = 1 in the summed CCF and the order mean, 2 in the summed CCF but
        clipped from the order mean.

        Returns:
            dict(header = RV keywords as (value, comment), v = velocities, ccfs = per-spectrum CCFs, tccf/terr = summed
            CCF and error, rows = per-spectrum results, fit = [v0, s, A, c0] of the summed CCF, corr = correction),
            or None (after logging an ERROR) if there is no usable order, no mask line, no order with a significant
            CCF, or the summed fit fails.
        """
        (lamM, wM), maskName = self.readMask(fdu)
        width = float(self.getOption("rv_mask_width", fdu.getTag()))
        step = float(self.getOption("rv_step", fdu.getTag()))
        window = float(self.getOption("rv_window", fdu.getTag()))
        trim = int(self.getOption("rv_trim_pixels", fdu.getTag()))
        cont_order = int(self.getOption("rv_continuum_order", fdu.getTag()))
        min_lines = int(self.getOption("rv_min_lines", fdu.getTag()))
        min_snr = float(self.getOption("rv_min_ccf_snr", fdu.getTag()))
        useOrders = self.parseOrders(self.getOption("rv_orders", fdu.getTag()))

        data = np.asarray(fdu.getData(force_cpu=True), dtype=np.float64)
        if (data.ndim == 1):
            data = data.reshape((1, -1))
        noise = None
        if (fdu.hasProperty("noisemap")):
            noise = np.asarray(fdu.getData(tag="noisemap", force_cpu=True), dtype=np.float64).reshape(data.shape)
        nspec, npix = data.shape

        #telluric windows (observed frame): drop mask lines inside them
        tw = self.getOption("rv_telluric_windows", fdu.getTag())
        tellurics = []
        if (tw is not None and str(tw).strip().lower() not in ('', 'none')):
            for part in str(tw).split(','):
                a, b = part.split(':')
                tellurics.append((float(a), float(b)))

        #prepare every order
        #rejected[j] = (slit, central wavelength, reason) for spectra that never reach the CCF
        preps = []
        rejected = dict()
        for j in range(nspec):
            islit = self.spectrumSlitIndex(fdu, j)
            if (useOrders is not None and islit not in useOrders):
                rejected[j] = (islit, np.nan, 'not in rv_orders')
                continue
            lam = self.wavelengths(fdu, islit, npix)
            if (lam is None or not np.all(np.isfinite(lam))):
                rejected[j] = (islit, np.nan, 'no wavelength solution')
                continue
            prep = self.prepareOrder(data[j], None if noise is None else noise[j], lam, trim, cont_order)
            if (prep is None):
                rejected[j] = (islit, float(np.median(lam)), 'too few good pixels or no continuum')
                continue
            preps.append((j, islit, prep))
        if (len(preps) == 0):
            print("radialVelocityProcess::measureRV> ERROR: no usable spectra with a wavelength solution in "+fdu.getFullId())
            self._log.writeLog(__name__, "no usable spectra with a wavelength solution in "+fdu.getFullId(), type=fatboyLog.ERROR)
            return None

        def maskFor(vlo, vhi):
            keep = np.ones(len(lamM), bool)
            for (a, b) in tellurics:
                keep &= ~((lamM*(1+vhi/SPEED_OF_LIGHT) > a) & (lamM*(1+vlo/SPEED_OF_LIGHT) < b))
            return lamM[keep], wM[keep]

        #coarse search for the guess
        guess = self.getOption("rv_guess", fdu.getTag())
        if (guess is None):
            sr = float(self.getOption("rv_search_range", fdu.getTag()))
            vc = np.arange(-sr, sr+0.5, 1.0)
            lamC, wC = maskFor(vc[0], vc[-1])
            tot = np.zeros(len(vc))
            totd = np.zeros(len(vc))
            for (j, islit, prep) in preps:
                r = self.orderCCF(prep, lamC, wC, vc, width)
                if (r is not None and r[3] >= min_lines):
                    tot += r[0]
                    totd += r[2]
            if (totd.max() <= 0):
                print("radialVelocityProcess::measureRV> ERROR: no mask lines fall on "+fdu.getFullId())
                self._log.writeLog(__name__, "no mask lines fall on "+fdu.getFullId(), type=fatboyLog.ERROR)
                return None
            cc = tot/np.where(totd > 0, totd, 1)
            guess = float(vc[np.argmin(cc)])
        else:
            guess = float(guess)

        v = guess+np.arange(-window, window+step/2, step)
        lamF, wF = maskFor(v[0], v[-1])
        rows = []
        ccfs = []
        tnum = np.zeros(len(v))
        tvar = np.zeros(len(v))
        tden = np.zeros(len(v))
        pixkms = []
        for (j, islit, prep) in preps:
            lam = prep[0]
            pk = SPEED_OF_LIGHT*np.median(np.gradient(lam)/lam)
            r = self.orderCCF(prep, lamF, wF, v, width)
            row = dict(spec=j+1, slit=islit+1, lammid=float(np.median(lam)), nlines=0, rv=np.nan, rverr=np.nan, fwhm=np.nan, contrast=np.nan, ccfsnr=np.nan, used=0, note='no mask lines (telluric windows or none in range)')
            ccf = np.full(len(v), np.nan)
            if (r is not None):
                num, vnum, den, nl = r
                row['nlines'] = nl
                ccf = num/den
                row['note'] = 'fewer than rv_min_lines mask lines'
                if (nl >= min_lines):
                    err = np.sqrt(vnum)/den
                    p = self.fitGaussian(v, ccf, err)
                    row['note'] = 'Gaussian fit to the CCF failed'
                    if (p is not None):
                        row['ccfsnr'] = p[2]/np.median(err)
                        row['note'] = 'CCF contrast below rv_min_ccf_snr'
                    if (p is not None and p[2]/np.median(err) >= min_snr):
                        row['rv'] = p[0]
                        row['fwhm'] = 2.3548*p[1]
                        row['contrast'] = p[2]/p[3]
                        row['rverr'] = self.ccfError(v, ccf, err, pk)
                        row['used'] = 1
                        row['note'] = 'ok'
                        #inverse-variance weight of this order in the summed CCF
                        wo = 1.0/np.median(err)**2
                        tnum += wo*ccf
                        tvar += wo**2*err**2
                        tden += wo
                        pixkms.append(pk)
            rows.append(row)
            ccfs.append(ccf)
        for j, (islit, lmid, why) in rejected.items():
            rows.append(dict(spec=j+1, slit=islit+1, lammid=lmid, nlines=0, rv=np.nan, rverr=np.nan, fwhm=np.nan, contrast=np.nan, ccfsnr=np.nan, used=0, note=why))
            ccfs.append(np.full(len(v), np.nan))
        order = np.argsort([r['spec'] for r in rows])
        rows = [rows[i] for i in order]
        ccfs = [ccfs[i] for i in order]
        used = [r for r in rows if r['used']]
        if (len(used) == 0):
            print("radialVelocityProcess::measureRV> ERROR: no order gave a significant CCF for "+fdu.getFullId())
            self._log.writeLog(__name__, "no order gave a significant CCF for "+fdu.getFullId(), type=fatboyLog.ERROR)
            return None
        tccf = tnum/tden
        terr = np.sqrt(tvar)/tden
        p = self.fitGaussian(v, tccf, terr)
        if (p is None):
            print("radialVelocityProcess::measureRV> ERROR: Gaussian fit to the summed CCF failed for "+fdu.getFullId())
            self._log.writeLog(__name__, "Gaussian fit to the summed CCF failed for "+fdu.getFullId(), type=fatboyLog.ERROR)
            return None
        rvraw = float(p[0])
        rverr = self.ccfError(v, tccf, terr, float(np.median(pixkms)))
        #weighted mean of the order RVs and its scatter-based error.  Outliers are clipped in velocity about
        #the median (5 x MAD, never tighter than 3 x the order's own error): a chi-based clip fails when a few
        #orders have tiny formal errors and wild RVs.
        orv = np.array([r['rv'] for r in used])
        oerr = np.array([r['rverr'] for r in used])
        keep = np.ones(len(orv), bool)
        for it in range(5):
            med = np.median(orv[keep])
            mad = 1.4826*np.median(np.abs(orv[keep]-med))
            knew = np.abs(orv-med) < np.maximum(5*mad, 3*oerr)
            if (np.array_equal(knew, keep) or knew.sum() < 2):
                break
            keep = knew
        w = 1.0/oerr[keep]**2
        wm = float(np.sum(w*orv[keep])/np.sum(w))
        chi2 = float(np.sum(((orv[keep]-wm)/oerr[keep])**2)/max(keep.sum()-1, 1))
        werr = float(math.sqrt(1.0/np.sum(w))*math.sqrt(max(chi2, 1.0)))

        corr, bjd, ctype, t, tkey, site = self.velocityCorrection(fdu)
        rv = rvraw+corr+rvraw*corr/SPEED_OF_LIGHT
        hdr = dict()
        hdr['RV'] = (rv, 'radial velocity (km/s), '+ctype)
        hdr['RVERR'] = (rverr, 'photon-noise RV error (km/s)')
        hdr['RVRAW'] = (rvraw, 'measured RV before correction (km/s)')
        hdr['BERV'] = (corr, 'velocity correction applied (km/s)')
        hdr['RVBCTYPE'] = (ctype, 'kind of velocity correction')
        if (bjd is not None):
            hdr['BJD_TDB'] = (bjd, 'barycentric Julian date (TDB) of the RV time')
        if (t is not None):
            hdr['RVTIME'] = (float(t.utc.jd), 'JD (UTC) used for the correction')
            hdr['RVTKEY'] = (str(tkey), 'header keyword the time came from')
        hdr['RVFWHM'] = (float(2.3548*p[1]), 'FWHM of the summed CCF (km/s)')
        hdr['RVCONTR'] = (float(p[2]/p[3]), 'contrast of the summed CCF')
        hdr['RVNORD'] = (len(used), 'orders in the summed CCF')
        min_orders = int(self.getOption("rv_min_orders", fdu.getTag()))
        hdr['RVQUAL'] = ('good' if len(used) >= min_orders else 'poor', 'poor = fewer than rv_min_orders orders')
        hdr['RVWMEAN'] = (wm+corr+wm*corr/SPEED_OF_LIGHT, 'weighted mean of the order RVs (km/s)')
        hdr['RVWERR'] = (werr, 'its error, scaled by sqrt(reduced chi2) (km/s)')
        floor = float(self.getOption("rv_error_floor", fdu.getTag()))/1000.0
        hdr['RVEFF'] = (max(rverr, werr, floor) if (np.isfinite(rverr) and np.isfinite(werr)) else 99.0, 'adopted error: max(RVERR, RVWERR, rv_error_floor) (km/s)')
        hdr['RVCHI2'] = (chi2, 'reduced chi2 of the order RVs')
        hdr['RVMASK'] = (maskName, 'CCF line mask')
        if (site != ''):
            hdr['RVSITE'] = (site, 'lat,lon,alt of the site')
        msg = ("RV of %s: %+.4f +/- %.4f km/s (raw %+.4f, correction %+.4f, %s); %d/%d orders, FWHM %.2f km/s, contrast %.3f; "
               "order mean %+.4f +/- %.4f (chi2 %.1f, %d clipped)") % (fdu.getFullId(), rv, rverr, rvraw, corr, ctype, len(used), len(rows),
               2.3548*p[1], p[2]/p[3], hdr['RVWMEAN'][0], werr, chi2, int((~keep).sum()))
        print("radialVelocityProcess::measureRV> "+msg)
        self._log.writeLog(__name__, msg)
        if (hdr['RVQUAL'][0] == 'poor'):
            print("radialVelocityProcess::measureRV> Warning: only "+str(len(used))+" orders for "+fdu.getFullId()+" (rv_min_orders = "+str(min_orders)+"): RVQUAL = poor, the RV may be a noise peak.")
            self._log.writeLog(__name__, "only "+str(len(used))+" orders for "+fdu.getFullId()+" (rv_min_orders = "+str(min_orders)+"): RVQUAL = poor, the RV may be a noise peak.", type=fatboyLog.WARNING)
        for r, k in zip(used, keep):
            if (not k):
                r['used'] = 2 #in the summed CCF but clipped from the order mean
                r['note'] = 'clipped from the order mean (outlier)'
        return dict(header=hdr, v=v, ccfs=ccfs, tccf=tccf, terr=terr, rows=rows, fit=p, corr=corr)
    #end measureRV

    def writeRVFile(self, fdu, rvfile, result):
        """Write radialVelocities/rv_<frame>.fits.

        Primary HDU: the frame's header (structural cards dropped) plus the RV keywords.  Extension CCF: a 2-D image,
        one row per extracted spectrum and a last row with the summed CCF, velocity axis in CRVAL1/CDELT1 (km/s,
        as observed, before the correction).  Extension ORDERS: the per-spectrum table (SPEC, SLIT, LAMMID, NLINES,
        RV, RVERR, FWHM, CONTRAST, CCFSNR, USED, NOTE).  An existing file is replaced.
        """
        outdir = os.path.dirname(rvfile)
        if (not os.access(outdir, os.F_OK)):
            os.mkdir(outdir, 0o755)
        if (os.access(rvfile, os.F_OK)):
            os.unlink(rvfile)
        phdr = pyfits.Header()
        src = fdu._header
        cards = src.cards if isinstance(src, pyfits.Header) else [pyfits.Card(k, src[k]) for k in src]
        for card in cards:
            if (card.keyword in ('SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'EXTEND', 'XTENSION', 'PCOUNT', 'GCOUNT')):
                continue
            try:
                phdr.append(card)
            except Exception:
                pass
        for k, val in result['header'].items():
            phdr[k] = val
        prim = pyfits.PrimaryHDU(header=phdr)
        img = np.vstack(result['ccfs']+[result['tccf']]).astype(np.float64)
        ccfhdu = pyfits.ImageHDU(img, name='CCF')
        v = result['v']
        ccfhdu.header['CRPIX1'] = 1
        ccfhdu.header['CRVAL1'] = float(v[0])
        ccfhdu.header['CDELT1'] = float(v[1]-v[0])
        ccfhdu.header['CTYPE1'] = 'VELO-TOP'
        ccfhdu.header['CUNIT1'] = 'km/s'
        ccfhdu.header['COMMENT'] = 'Rows: one per extracted spectrum (see ORDERS), last row = summed CCF of the used orders.'
        ccfhdu.header['COMMENT'] = 'Velocities are as observed (before the velocity correction BERV).'
        rows = result['rows']
        cols = [pyfits.Column(name='SPEC', format='J', array=np.array([r['spec'] for r in rows])),
                pyfits.Column(name='SLIT', format='J', array=np.array([r['slit'] for r in rows])),
                pyfits.Column(name='LAMMID', format='D', array=np.array([r['lammid'] for r in rows])),
                pyfits.Column(name='NLINES', format='J', array=np.array([r['nlines'] for r in rows])),
                pyfits.Column(name='RV', format='D', unit='km/s', array=np.array([r['rv'] for r in rows])),
                pyfits.Column(name='RVERR', format='D', unit='km/s', array=np.array([r['rverr'] for r in rows])),
                pyfits.Column(name='FWHM', format='D', unit='km/s', array=np.array([r['fwhm'] for r in rows])),
                pyfits.Column(name='CONTRAST', format='D', array=np.array([r['contrast'] for r in rows])),
                pyfits.Column(name='CCFSNR', format='D', array=np.array([r['ccfsnr'] for r in rows])),
                pyfits.Column(name='USED', format='J', array=np.array([r['used'] for r in rows])),
                pyfits.Column(name='NOTE', format='48A', array=np.array([r['note'][:48] for r in rows]))]
        tab = pyfits.BinTableHDU.from_columns(cols, name='ORDERS')
        tab.header['COMMENT'] = 'RV = order RV as observed (km/s, no correction).  USED: 1 = in the summed CCF and the order mean,'
        tab.header['COMMENT'] = '2 = in the summed CCF but clipped from the order mean, 0 = not used; NOTE says why.'
        pyfits.HDUList([prim, ccfhdu, tab]).writeto(rvfile, output_verify='silentfix')
    #end writeRVFile

    def updateSummary(self, fdu, outdir, result):
        """Add or replace this frame's line in radialVelocities/rv_summary.txt (sorted by frame name).

        Columns: frame, object, BJD_TDB (or the JD (UTC) of the time if there is no barycentric correction), RV, RVERR,
        RVEFF, RVRAW, BERV, FWHM, number of orders, quality, correction type.
        """
        sfile = outdir+"/radialVelocities/rv_summary.txt"
        h = result['header']
        def g(k):
            return h[k][0] if k in h else float('nan')
        line = "%-32s %-14s %16.6f %12.5f %9.5f %9.5f %12.5f %10.5f %8.3f %4d %-4s %-s\n" % (fdu.getFullId(), str(fdu._id), g('BJD_TDB') if 'BJD_TDB' in h else g('RVTIME'),
                g('RV'), g('RVERR'), g('RVEFF'), g('RVRAW'), g('BERV'), g('RVFWHM'), g('RVNORD'), h['RVQUAL'][0], h['RVBCTYPE'][0])
        lines = []
        if (os.access(sfile, os.F_OK)):
            for l in open(sfile):
                if (l.strip() == '' or l.startswith('#') or l.split()[0] == fdu.getFullId()):
                    continue
                fields = l.split()
                if (len(fields) == 11):
                    #Rows written before 2.5.21 have no RVEFF column: insert nan after RVERR so the columns line up
                    l = " ".join(fields[:5]+['nan']+fields[5:])+"\n"
                lines.append(l)
        lines.append(line)
        lines.sort()
        f = open(sfile, 'w')
        f.write("#frame object BJD_TDB(or JD_UTC if uncorrected) RV(km/s) RVERR RVEFF RVRAW BERV FWHM norders quality correction\n")
        f.writelines(lines)
        f.close()
    #end updateSummary

    def plotCCF(self, fdu, outdir, result):
        """Write radialVelocities/ccf_<frame>.png: the summed CCF with its Gaussian fit (left) and each used order's RV
        minus the frame RV against its central wavelength (right).  Failures only log a warning.
        """
        try:
            matplotlib.use('Agg')
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            v = result['v']
            p = result['fit']
            ax[0].plot(v, result['tccf'], 'k-', lw=1)
            ax[0].plot(v, p[3]-p[2]*np.exp(-(v-p[0])**2/(2*p[1]**2)), 'r--', lw=1)
            ax[0].set_xlabel('velocity as observed (km/s)')
            ax[0].set_ylabel('summed CCF')
            u = [r for r in result['rows'] if r['used']]
            ax[1].errorbar([r['lammid'] for r in u], [(r['rv']-p[0])*1000 for r in u], yerr=[r['rverr']*1000 for r in u], fmt='o', ms=3)
            ax[1].axhline(0, color='gray', lw=0.5)
            ax[1].set_xlabel('order central wavelength')
            ax[1].set_ylabel('order RV - frame RV (m/s)')
            fig.suptitle(fdu.getFullId()+': RV %+.4f +/- %.4f km/s' % (result['header']['RV'][0], result['header']['RVERR'][0]))
            fig.tight_layout()
            fig.savefig(outdir+"/radialVelocities/ccf_"+fdu.getFullId().replace('.fits', '')+".png", dpi=90)
            plt.close(fig)
        except Exception as ex:
            print("radialVelocityProcess::plotCCF> Warning: could not write plot: "+str(ex))
    #end plotCCF
