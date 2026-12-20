from superFATBOY.fatboyDataUnit import fatboyDataUnit
from superFATBOY.fatboyLibs import *
from superFATBOY.fatboyLog import fatboyLog
from superFATBOY.fatboyProcess import fatboyProcess
from superFATBOY.datatypeExtensions.fatboySpecCalib import fatboySpecCalib
from superFATBOY import gpu_drihizzle, drihizzle
from superFATBOY import echelleWavecal
import numpy as np
import math
import traceback
from scipy.optimize import leastsq
import inspect

# ... (Need to replace all occurrences of numpy functions)

usePlot = True
try:
    import matplotlib.pyplot as plt
except Exception as ex:
    print("Warning: Could not import matplotlib!")
    usePlot = False

block_size = 512

class wavelengthCalibrateProcess(fatboyProcess):
    _modeTags = ["spectroscopy", "miradas"]
    _datadir = os.path.dirname(inspect.getfile(superFATBOY))+"/data/"

    ## Just apply a wavelength calibration from an existing lamp/clean sky
    def applyWavelengthCalibration(self, skyFDU, fdu, calibs, drift=None):
        ###*** For purposes of wavelengthCalibrate algorithm, X = dispersion direction and Y = cross-dispersion direction ***###
        print("wavelengthCalibrateProcess::applyWavelengthCalibration> APPLYING previous wavelength calibration from "+skyFDU.getFullId()+" to "+fdu.getFullId()+"...")
        self._log.writeLog(__name__, "APPLYING previous wavelength calibration from "+skyFDU.getFullId()+" to "+fdu.getFullId()+"...")
        #Read options
        doIndividualSlitlets = False
        if (self.getOption("calibrate_slitlets_individually", fdu.getTag()).lower() == "yes"):
            doIndividualSlitlets = True
        resampleCommonScale = False
        if (self.getOption("resample_to_common_scale", fdu.getTag()).lower() == "yes"):
            resampleCommonScale = True
        writeCalibs = False
        if (self.getOption("write_calib_output", fdu.getTag()).lower() == "yes"):
            writeCalibs = True

        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            xsize = fdu.getShape()[1]
            ysize = fdu.getShape()[0]
        elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
            ##xsize should be size across dispersion direction
            xsize = fdu.getShape()[0]
            ysize = fdu.getShape()[1]

        headerVals = dict()
        headerVals['grism_keyword'] = fdu.grism
        fdu.addMaskMatch(headerVals)
        properties = dict()
        properties['specmode'] = fdu.getProperty("specmode")
        properties['dispersion'] = fdu.getProperty("dispersion")

        #Create output dir if it doesn't exist
        outdir = str(self._fdb.getParam("outputdir", fdu.getTag()))
        if (not os.access(outdir+"/wavelengthCalibrated", os.F_OK)):
            os.mkdir(outdir+"/wavelengthCalibrated",0o755)

        #Defaults for longslit - treat whole image as 1 slit
        nslits = 1
        ylos = [0]
        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            yhis = [fdu.getShape()[0]]
        else:
            yhis = [fdu.getShape()[1]]
        slitmask = None

        if (fdu._specmode != fdu.FDU_TYPE_LONGSLIT and (fdu.hasProperty('slitmask') or 'slitmask' in calibs)):
            ###MOS/IFU data -- get slitmask
            #Use new fdu.getSlitmask method
            slitmask = fdu.getSlitmask(pname=None, properties=properties, headerVals=headerVals)
            if (doIndividualSlitlets):
                #Find nslits and regions
                if (not fdu.hasProperty("nslits")):
                    fdu.setProperty("nslits", int(slitmask.getData(force_cpu=True).max()))
                nslits = fdu.getProperty("nslits")
                if (fdu.hasProperty("regions")):
                    (ylos_data, yhis_data, slitx_data, slitw_data) = fdu.getProperty("regions")
                else:
                    #Use helper method to all ylo, yhi for each slit in each frame
                    (ylos_data, yhis_data, slitx_data, slitw_data) = findRegions(slitmask.getData(), nslits, fdu, gpu=self._fdb.getGPUMode(), log=self._log)
                    fdu.setProperty("regions", (ylos_data, yhis_data, slitx_data, slitw_data))
            else:
                #doIndividualSlitlets = False - treat MOS data as 1 slit
                nslits = 1
                b = np.where(slitmask.getData() != 0)
                if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                    ylos_data = [b[0].min()]
                    yhis_data = [b[0].max()]
                else:
                    ylos_data = [b[1].min()]
                    yhis_data = [b[1].max()]

        wcHeader = dict()
        wcHeader['CTYPE'] = 'WAVE-PLY'
        minLambda = None
        minLambdaList = []
        maxLambdaList = []
        fitParams = []
        for j in range(nslits):
            #Add new list of fitParams for this slitlet
            fitParams.append([])
            slitStr = str(j+1)
            if (j+1 < 10):
                slitStr = '0'+slitStr
            nseg = 1
            multseg = False
            if (skyFDU.hasHeaderValue('NSEG_'+slitStr)):
                nseg = skyFDU.getHeaderValue('NSEG_'+slitStr)
                wcHeader['NSEG_'+slitStr] = nseg
            if (nseg > 1):
                multseg = True
            if (multseg):
                for seg in range(nseg):
                    if (skyFDU.hasHeaderValue("PORDER"+slitStr+"_SEG"+str(seg))):
                        fit_order = skyFDU.getHeaderValue("PORDER"+slitStr+"_SEG"+str(seg))
                        coeffs = []
                        wcHeader["HIERARCH PORDER"+slitStr+"_SEG"+str(seg)] = fit_order
                        for i in range(fit_order+1):
                            term = skyFDU.getHeaderValue("PCF"+str(i)+"_S"+slitStr+"_SEG"+str(seg))
                            coeffs.append(term)
                            wcHeader["HIERARCH PCF"+str(i)+"_S"+slitStr+"_SEG"+str(seg)] = term
                        fitParams[j].append(coeffs)
                    else:
                        fitParams[j].append([])
            elif (nslits == 1 and skyFDU.hasHeaderValue("PORDER")):
                fit_order = skyFDU.getHeaderValue("PORDER")
                coeffs = []
                wcHeader["PORDER"] = fit_order
                for i in range(fit_order+1):
                    term = skyFDU.getHeaderValue("PCOEFF_"+str(i))
                    coeffs.append(term)
                    wcHeader["PCOEFF_"+str(i)] = term
                fitParams[j].append(coeffs)
            elif (skyFDU.hasHeaderValue("PORDER"+slitStr)):
                fit_order = skyFDU.getHeaderValue("PORDER"+slitStr)
                coeffs = []
                wcHeader["PORDER"+slitStr] = fit_order
                for i in range(fit_order+1):
                    term = skyFDU.getHeaderValue("PCF"+str(i)+"_S"+slitStr)
                    coeffs.append(term)
                    wcHeader["PCF"+str(i)+"_S"+slitStr] = term
                fitParams[j].append(coeffs)
            else:
                fitParams[j].append([])

        if (drift is not None):
            #wavecal_drift_arcs: each order's polynomial from the drift-corrected 2-D solution
            (sol, dcoeffs, dhdr) = drift
            for j in range(nslits):
                if (len(fitParams[j]) != 1 or len(fitParams[j][0]) == 0):
                    continue
                slitStr = str(j+1)
                if (j+1 < 10):
                    slitStr = '0'+slitStr
                coeffs = [float(c) for c in echelleWavecal.orderPolynomial(sol, dcoeffs, float(echelleWavecal.orderNumber(sol, j)))]
                if (len(coeffs) != len(fitParams[j][0])):
                    continue
                fitParams[j][0] = coeffs
                for i in range(len(coeffs)):
                    if (nslits == 1 and "PCOEFF_"+str(i) in wcHeader):
                        wcHeader["PCOEFF_"+str(i)] = coeffs[i]
                    else:
                        wcHeader["PCF"+str(i)+"_S"+slitStr] = coeffs[i]
            wcHeader.update(dhdr)

        #Update header
        fdu.setProperty("wcHeader", wcHeader)
        #fdu.updateHeader(wcHeader)

        #Now loop over fitParams and find min/max lambda for resampling
        for j in range(nslits):
            nseg = len(fitParams[j])
            for seg in range(nseg):
                #Use xstride to split into equal length segments here
                if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                    xstride = skyFDU.getShape()[1]//nseg
                    sxlo = xstride*seg
                    sxhi = xstride*(seg+1)
                elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
                    xstride = skyFDU.getShape()[0]//nseg
                    sxlo = xstride*seg
                    sxhi = xstride*(seg+1)
                coeffs = fitParams[j][seg]
                if (len(coeffs) == 0):
                    #No solution to this segment
                    continue
                scale = coeffs[1]
                fit_order = len(coeffs)-1
                if (minLambda is None):
                    #First pass
                    if (scale > 0):
                        minLambda = polyFunction(coeffs, 0, fit_order)
                        maxLambda = polyFunction(coeffs, xstride-1, fit_order)
                    else:
                        maxLambda = polyFunction(coeffs, 0, fit_order)
                        minLambda = polyFunction(coeffs, xstride-1, fit_order)
                    minLambdaList.append(minLambda)
                    maxLambdaList.append(maxLambda)
                else:
                    if (scale > 0):
                        localMinLambda = polyFunction(coeffs, 0, fit_order)
                        localMaxLambda = polyFunction(coeffs, xstride-1, fit_order)
                        minLambda = min(minLambda, polyFunction(coeffs, sxlo, fit_order))
                        maxLambda = max(maxLambda, polyFunction(coeffs, sxhi-1, fit_order))
                    else:
                        localMaxLambda = polyFunction(coeffs, 0, fit_order)
                        localMinLambda = polyFunction(coeffs, xstride-1, fit_order)
                    minLambda = min(minLambda,  localMinLambda)
                    maxLambda = max(maxLambda,  localMaxLambda)
                    minLambdaList.append(localMinLambda)
                    maxLambdaList.append(localMaxLambda)

        if (minLambda is None):
            #If minLambda is None here than no slits were wavlength calibrated
            print("wavelengthCalibrateProcess::applyWavelengthCalibration> ERROR: Could not calibrate any slitlets for "+fdu.getFullId()+"! Discarding Image!")
            self._log.writeLog(__name__, "Could not calibrate any slitlets for "+fdu.getFullId()+"! Discarding Image!", type=fatboyLog.ERROR)
            #disable this FDU
            fdu.disable()
            return

        xout_data = np.zeros(fdu.getShape(), dtype=np.float32)
        #Linear wavelength scale
        scale_data = (maxLambda-minLambda)/xsize
        xs_data = np.arange(xsize, dtype=np.float32)
        #New header keywords for resampled data
        resampHeader = dict()
        resampHeader['RESAMPLD'] = 'YES'
        resampHeader['CRVAL1'] = minLambda
        if (scale_data < 0):
            resampHeader['CRVAL1'] = maxLambda
        resampHeader['CDELT1'] = scale_data
        resampHeader['CRPIX1'] = 1
        if (skyFDU.hasHeaderValue('CRVAL1') and skyFDU.hasHeaderValue('CDELT1')):
            resampHeader['CRVAL1'] = skyFDU.getHeaderValue('CRVAL1')
            resampHeader['CDELT1'] = skyFDU.getHeaderValue('CDELT1')
            scale = skyFDU.getHeaderValue('CDELT1')
            scale_data = skyFDU.getHeaderValue('CDELT1')
        elif (skyFDU.hasProperty("resampledHeader")):
            resampHeader['CRVAL1'] = skyFDU.getProperty("resampledHeader")['CRVAL1']
            resampHeader['CDELT1'] = skyFDU.getProperty("resampledHeader")['CDELT1']
            scale = skyFDU.getProperty("resampledHeader")['CDELT1']
            scale_data = skyFDU.getProperty("resampledHeader")['CDELT1']

        for j in range(nslits):
            n_segments = len(fitParams[j])
            #mult_seg = True if multiple segments
            mult_seg = (n_segments > 1)

            if (not resampleCommonScale):
                #Use min/max wavelength from this input slitlet for all segments
                maxLambda = np.max(maxLambdaList[j*n_segments:(j+1)*n_segments])
                minLambda = np.min(minLambdaList[j*n_segments:(j+1)*n_segments])
                scale_data = (maxLambda-minLambda)/(float)(xsize)

            #Now loop over segments.  If n_segments == 1, this loop will only be done once (most data)
            for seg in range(n_segments):
                pass_name = " for order "+str(j+1)+" of "
                if (mult_seg):
                    pass_name = " for order "+str(j+1)+", segment "+str(seg+1)+" of "
                if (len(fitParams[j][seg]) == 0):
                    print("wavelengthCalibrateProcess::applyWavelengthCalibration> Warning: Could not find wavelength solution"+pass_name+fdu.getFullId()+". Skipping.")
                    self._log.writeLog(__name__, "Could not find wavelength solution"+pass_name+fdu.getFullId()+". Skipping.", type=fatboyLog.WARNING)
                    #WC failed!
                    continue

                xstride_data = xsize//n_segments
                sxlo_data = xstride_data*seg
                sxhi_data = xstride_data*(seg+1)
                xs_data = np.arange(xstride_data, dtype=np.float32)

                #Calculate wavelength input scale
                lambdaIn_data = polyFunction(fitParams[j][seg], xs_data, len(fitParams[j][seg])-1)

                if (not resampleCommonScale):
                    #Use min/max wavelength from this input slitlet and segment
                    #maxLambda = lambdaIn_data.max()
                    #minLambda = lambdaIn_data.min()
                    #scale_data = (maxLambda-minLambda)/(float)(xstride_data)
                    #Use CRVALSxx and CDELTSxx for header keywords
                    slitStr = str(j+1)
                    if (j+1 < 10):
                        slitStr = '0'+slitStr
                    if (not mult_seg):
                        resampHeader['CRVALS'+slitStr] = minLambda
                        if (scale_data < 0):
                            resampHeader['CRVALS'+slitStr] = maxLambda
                        resampHeader['CDELTS'+slitStr] = scale_data
                    else:
                        #Multiple segments, use hierarchical keywords CRVALS_xx_SEGy and CDELTS_xx_SEGy
                        slitStr += '_SEG' + str(seg)
                        resampHeader['HIERARCH CRVALS'+slitStr] = minLambda
                        if (scale_data < 0):
                            resampHeader['HIERARCH CRVALS'+slitStr] = maxLambda
                        resampHeader['HIERARCH CDELTS'+slitStr] = scale_data

                if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                    if (slitmask is not None):
                        #MOS data - add to xout np.array, mutiply input by currMask
                        #Apply mask to slit - based on if individual slitlets are being calibrated or not
                        if (doIndividualSlitlets):
                            currMask = slitmask.getData()[int(ylos_data[j]):int(yhis_data[j]+1),sxlo_data:sxhi_data] == (j+1)
                        else:
                            currMask = slitmask.getData()[int(ylos_data[j]):int(yhis_data[j]+1),sxlo_data:sxhi_data] != 0
                        xout_data[int(ylos_data[j]):int(yhis_data[j]+1),sxlo_data:sxhi_data] += ((lambdaIn_data-minLambda)/scale_data+xstride*seg)*currMask
                    else:
                        #Longslit data, calculate entire xout frame at once
                        xout_data[:,sxlo_data:sxhi_data] = (lambdaIn_data-minLambda)/scale_data+xstride*seg
                elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
                    if (slitmask is not None):
                        #Use this FDU's slitmask to calculate currMask for xout_data
                        #Apply mask to slit - based on if individual slitlets are being calibrated or not
                        if (doIndividualSlitlets):
                            currMask = slitmask.getData()[sxlo_data:sxhi_data,int(ylos_data[j]):int(yhis_data[j]+1)] == (j+1)
                        else:
                            currMask = slitmask.getData()[sxlo_data:sxhi_data,int(ylos_data[j]):int(yhis_data[j]+1)] != 0
                        xout_data[sxlo_data:sxhi_data,int(ylos_data[j]):int(yhis_data[j]+1)] += ((lambdaIn_data.reshape((len(lambdaIn_data), 1))-minLambda)/scale_data+xstride*seg)*currMask
                    else:
                        #Longslit data, calculate entire xout frame at once
                        xout_data[sxlo_data:sxhi_data,:] = (lambdaIn_data.reshape((len(lambdaIn_data), 1))-minLambda)/scale+xstride*seg

        #Add header as property of FDU since it won't be written out until writeOutput
        fdu.setProperty("resampledHeader", resampHeader)
        #Select cpu/gpu option
        drihizzle_method = gpu_drihizzle.drihizzle
        if (not self._fdb.getGPUMode()):
            drihizzle_method = drihizzle.drihizzle
        #Resampled frames should be in cps not counts!
        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            #Use drihizzle to resample with xtrans=xout_data
            inMask = (xout_data != 0).astype(np.int32)
            (resampData, header, expmap, pixmap) = drihizzle_method(fdu, None, None, inmask=inMask, kernel="turbo", dropsize=1, xtrans=xout_data, inunits="counts", outunits="cps", log=self._log, mode=gpu_drihizzle.MODE_FDU)
            #Save as data tag "resampled"
            expmap[expmap == 0] = 1
            fdu.tagDataAs("resampled", resampData)
        elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
            #ytrans = xout_data
            inMask = (xout_data != 0).astype(np.int32)
            (resampData, header, expmap, pixmap) = drihizzle_method(fdu, None, None, inmask=inMask, kernel="turbo", dropsize=1, ytrans=xout_data, inunits="counts", outunits="cps", log=self._log, mode=gpu_drihizzle.MODE_FDU)
            expmap[expmap == 0] = 1
            fdu.tagDataAs("resampled", resampData)
    #end applyWavelengthCalibration

    def checkFinalRejectionCriteria(self, fdu, mcor, refbox, diff, wlines, currWave, reflines, currLine, scale, delta):
        if (abs(mcor-refbox) > max(0.05*diff,  2)):
            #Rejection 9: Max difference between initial guess and fitted
            #value is greater than 5% of the distance between this line and
            #the reference line in the reference slitlet (or 2 pixels, whichever is greater)

            #Also check with delta added in - delta is the difference in mcor position if
            #linear scale from nearest 2 lines instead of overall scale is used to calculate
            #guess at position
            if (abs(mcor+delta-refbox) > max(0.05*diff,  2)):
                if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                    print("FAIL 9 - diff between initial guess and fit value "+str(abs(mcor-refbox))+" is > 5% of distance between this line and ref line ("+str(diff)+")")
                return False

        if (wlines.count(currWave) != 0):
            #Rejection 10: Do not use a line from the line list that has already been used!!
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 10 - line has already been used")
            return False

        #11/6/19 new criteria 11 - check std of residuals with and without new line
        #If they are >= 5x bigger, reject
        rl = np.array(reflines)
        wl = np.array(wlines)
        nlines = len(rl)
        if (nlines < 8):
            fit_order = 1
        else:
            fit_order = 2
        #Fit polynomial of order fit_order to lines
        p = np.zeros(fit_order+1, dtype=np.float32)
        p[1] = scale
        try:
            lsq = leastsq(polyResiduals, p, args=(rl, wl, fit_order))
        except Exception as ex:
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("Least squares failed with exception "+str(ex))
            return False
        #Calculate residuals
        residLines = polyFunction(lsq[0], rl, fit_order)-wl
        sd_old = residLines.std()

        #Append new lines
        rl = np.append(reflines, currLine)
        wl = np.append(wlines, currWave)
        try:
            lsq = leastsq(polyResiduals, p, args=(rl, wl, fit_order))
        except Exception as ex:
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("Least squares failed with exception "+str(ex))
            return False
        #Calculate residuals
        residLines = polyFunction(lsq[0], rl, fit_order)-wl
        sd_new = residLines.std()

        #print "SD NEW", sd_new, "SD OLD", sd_old, "FAC", sd_new/sd_old, "THIS LINE", abs(residLines[-1])
        if (sd_new / sd_old >= 5 and nlines > 4):
            #Rejection 11: Line increases residuals in fit by 5x or more!
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 11 - std dev increasted 5x", currLine, currWave, sd_new, sd_old)
            return False
        elif (sd_new / sd_old >= 4 and nlines > 4 and diff < 100):
            #For difference of < 100 pixels, limit to 4x increase
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 11A - std dev increased 4x", currLine, currWave, sd_new, sd_old)
            return False
        elif (sd_new / sd_old >= 2 and nlines > 8 and diff < 30):
            #Within 30 pixels of another line and > 8 lines - second order,
            #should never more than double residuals std.
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 11B - std dev increased 2x", currLine, currWave, sd_new, sd_old)
            return False
        elif (nlines > 8 and abs(residLines[-1]) > 15*sd_old):
            #This line is > 15 sigma of old fit
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 11C - std dev of this line is 15 * old std dev", currLine, currWave, sd_new, sd_old, abs(residLines[-1]))
            return False

        #passed rejection criteria 9 and 10
        return True
    #end checkFinalRejectionCriteria

    def checkPostfitRejectionCriteria(self, fdu, lsq, obsFlag, blref, ccor):
        if (lsq[1] == 5):
            #Rejection 7: Exceeded max # of calls
            #Blank out line
            obsFlag[blref-3:blref+4] = 0
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 7 - least squares failed to converge")
            return False

        if (np.abs(np.where(ccor == np.max(ccor))[0][0] - lsq[0][1]) > 2):
            #Rejection 8: should be within +/- 2 pixels from guess
            #Blank out line
            obsFlag[blref-3:blref+4] = 0
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 8 - fit to cross correlation not within 2 pixels of guess")
            return False
        #Passed criteria 7 and 8
        return True
    #end checkPostfitRejectionCriteria

    def checkPrefitRejectionCriteria(self, fdu, blref, resid, reflines, wlines, obsFlag, inloop, refbox, searchbox, nlines, dummyWave, dummyFlux, min_threshold):
        success = True
        templines = np.array(reflines)
        #Find closest line in pixel space to this one to use for initial guesses
        refline = np.where(np.abs(templines-blref) == np.min(np.abs(templines-blref)))[0][0]
        #Find index of dummyWave closest to actual wavelength of refline
        refIdx = np.where(np.abs(dummyWave-wlines[refline]) == np.min(np.abs(dummyWave-wlines[refline])))[0][0]
        #Guess at index offset between oned cut and dummyFlux cut
        xoffGuess = int(refIdx-reflines[refline])
        refCut = resid[blref-refbox:blref+refbox+1]

        #Rejection 0: Out of range - at edge of image
        if (blref+xoffGuess <= 5 or blref+xoffGuess > len(dummyFlux)-5):
            obsFlag[blref-3:blref+4] = 0
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 0 - out of range - edge of image")
                print("\tindex guess = ",blref+xoffGuess, "dummy spectrum length = ", len(dummyFlux))
            return (False, inloop, 0)

        #Rejection 1: If current line is within 3 pixels of a previous line
        if (abs(reflines[refline]-blref) < 4):
            #Too close!  Blank out 3 pixels and try again
            obsFlag[blref-1:blref+2] = 0
            inloop+=1
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 1 - within 3 pixels of a previous line")
            return (False, inloop, 0)

        #Rejection 2: If there is more than one zeroed out value
        #within +/- 3 pixels of line's center in oned cut
        if (len(np.where(refCut[refbox-3:refbox+4] == 0)[0]) > 1):
            obsFlag[blref-1:blref+2] = 0
            if (nlines > 3):
                inloop+=1
            else:
                inloop+=0.1
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 2 - more than 1 zero value within +/- 3 pixels")
            return (False, inloop, 0)

        #Rejection 3: If there is not a nonzero value within +/- 3
        #pixels of guess at line's center in dummy cut
        if (len(np.where(dummyFlux[blref+xoffGuess-3:blref+xoffGuess+4] != 0)[0]) == 0):
            obsFlag[blref-3:blref+4] = 0
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 3 - no nonzero values within 3 pixels of guess in dummy spectrum")
            return (False, inloop, 0)

        #Find nonzero points within +/- 2*search box but excluding +/- 5 points from line center
        leftpts = np.where(resid[blref-2*searchbox:blref-5] != 0)[0]+blref-2*searchbox
        rightpts = np.where(resid[blref+6:blref+2*searchbox+1] != 0)[0]+blref+6
        sigpts = np.concatenate((leftpts, rightpts))
        #Rejection 4: If there are 3 or less such nonzero points on either the left or right side
        if (len(np.where(sigpts < blref)[0]) <= 3 or len(np.where(sigpts > blref)[0]) <= 3):
            obsFlag[blref-1:blref+2] = 0
            if (nlines > 3):
                inloop+=1
            else:
                inloop+=0.1
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 4 - 3 or less nonzero points in stats area")
            return (False, inloop, 0)

        #Calculate local sigma using median and std dev of sigpts.
        #Since all sigpts are nonzero, no need to pass nonzero=True.
        lsigma = (resid[blref]-gpu_arraymedian(resid[sigpts]))/resid[sigpts].std()
        #Rejection 5: If local sigma < min_threshold
        if (lsigma < min_threshold):
            obsFlag[blref-1:blref+2] = 0
            if (nlines > 3):
                inloop+=1
            else:
                inloop+=0.1
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 5 - local sigma", lsigma, "< threshold", min_threshold)
            return (False, inloop, lsigma)

        #Rejection 6: out of range
        if (blref-searchbox+xoffGuess < 0 or blref+(0.75*searchbox)+xoffGuess > len(dummyFlux)):
            obsFlag[blref-1:blref+2] = 0
            if (nlines > 3):
                inloop+=1
            else:
                inloop+=0.1
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("FAIL 6 - out of range")
            return (False, inloop, lsigma)
        return (success, inloop, lsigma)
    #end checkPrefitRejectionCriteria

    ## OVERRIDE execute
    def execute(self, fdu, prevProc=None):
        print("Wavelength Calibrate")
        print(fdu._identFull)

        #Check if output exists first and update from disk
        wcfile = "wavelengthCalibrated/wc_"+fdu.getFullId()
        if (self.checkOutputExists(fdu, wcfile, headerTag="wcHeader")):
            #Also check if "cleanFrame" exists
            cleanfile = "wavelengthCalibrated/clean_wc_"+fdu.getFullId()
            self.checkOutputExists(fdu, cleanfile, tag="cleanFrame")
            #Also check if "noisemap" exists
            nmfile = "wavelengthCalibrated/NM_wc_"+fdu.getFullId()
            self.checkOutputExists(fdu, nmfile, tag="noisemap")
            #Also check if "resampled" exists
            resampfile = "wavelengthCalibrated/resamp_wc_"+fdu.getFullId()
            self.checkOutputExists(fdu, resampfile, tag="resampled", headerTag="resampledHeader")
            #Also check if "resampled_slitmask" exists
            resampfile =  "wavelengthCalibrated/resamp_slitmask_"+fdu.getFullId()
            self.checkOutputExists(fdu, resampfile, tag="resampled_slitmask", headerTag="resampledHeader")

            #Need to get calibration frames - cleanSky, masterLamp, and slitmask to update from disk too
            calibs = dict()
            headerVals = dict()
            headerVals['grism_keyword'] = fdu.grism
            fdu.addMaskMatch(headerVals)
            properties = dict()
            properties['specmode'] = fdu.getProperty("specmode")
            properties['dispersion'] = fdu.getProperty("dispersion")
            skyShape = None
            if (not 'cleanSky' in calibs):
                #Check for an already created clean sky frame frame matching specmode/filter/grism/ident
                #cleanSky = self._fdb.getMasterCalib(ident = "cleanSky_"+fdu._id, filter=fdu.filter, obstype="master_clean_sky", properties=properties, headerVals=headerVals, tag=fdu.getTag())
                cleanSky = self._fdb.getMasterCalib(ident = "cleanSky_ds_"+fdu._id, filter=fdu.filter, section=fdu.section, obstype="master_clean_sky", properties=properties, headerVals=headerVals, tag=fdu.getTag())
                if (cleanSky is not None):
                    #add to calibs for rectification below
                    calibs['cleanSky'] = cleanSky
                    skyShape = cleanSky.getShape()
                    if (cleanSky.hasProperty("presampled_shape")):
                        skyShape = cleanSky.getProperty("presampled_shape")

            if (not 'masterLamp' in calibs):
                #1) Check for an already created master arclamp frame matching specmode/filter/grism and TAGGED for this object
                masterLamp = self._fdb.getTaggedMasterCalib(ident=fdu._id, obstype="master_arclamp", filter=fdu.filter, section=fdu.section, properties=properties, headerVals=headerVals)
                if (masterLamp is None):
                    #2) Check for an already created master arclamp frame frame matching specmode/filter/grism
                    masterLamp = self._fdb.getMasterCalib(obstype="master_arclamp", filter=fdu.filter, section=fdu.section, properties=properties, headerVals=headerVals, tag=fdu.getTag())
                if (masterLamp is not None):
                    #add to calibs for rectification below
                    calibs['masterLamp'] = masterLamp
                    skyShape = masterLamp.getShape()
                    if (masterLamp.hasProperty("presampled_shape")):
                        skyShape = masterLamp.getProperty("presampled_shape")

            if (fdu._specmode != fdu.FDU_TYPE_LONGSLIT and not 'slitmask' in calibs):
                #Use new fdu.getSlitmask method
                slitmask = fdu.getSlitmask(pname=None, shape=skyShape, properties=properties, headerVals=headerVals)
                if (slitmask is not None):
                    #Found slitmask
                    calibs['slitmask'] = slitmask

            #Check for cleanSky and masterLamp frames to update from disk too
            if ('cleanSky' in calibs and not calibs['cleanSky'].hasProperty("wavelengthCalibrated")):
                #Check if output exists
                wcfile = "wavelengthCalibrated/wc_"+calibs['cleanSky']._id+".fits"
                if (self.checkOutputExists(calibs['cleanSky'], wcfile)):
                    #output file already exists and overwrite = no.  Update data from disk and set "wavelengthCalibrated" = True
                    calibs['cleanSky'].setProperty("wavelengthCalibrated", True)
                    #Also check if "resampled" exists
                    resampfile = "wavelengthCalibrated/resamp_wc_"+calibs['cleanSky']._id+".fits"
                    self.checkOutputExists(calibs['cleanSky'], resampfile, tag="resampled", headerTag="resampledHeader")

            if ('masterLamp' in calibs and not calibs['masterLamp'].hasProperty("wavelengthCalibrated")):
                #Check if output exists first
                wcfile = "wavelengthCalibrated/wc_"+calibs['masterLamp'].getFullId()
                if (self.checkOutputExists(calibs['masterLamp'], wcfile)):
                    #output file already exists and overwrite = no.  Update data from disk and set "wavelengthCalibrated" = True
                    calibs['masterLamp'].setProperty("wavelengthCalibrated", True)
                    #Also check if "resampled" exists
                    resampfile = "wavelengthCalibrated/resamp_wc_"+calibs['masterLamp']._id+".fits"
                    self.checkOutputExists(calibs['masterLamp'], resampfile, tag="resampled", headerTag="resampledHeader")

            if ('slitmask' in calibs):
                #Check if output exists first
                resampfile = "wavelengthCalibrated/resamp_wc_"+calibs['slitmask'].getFullId()
                self.checkOutputExists(calibs['slitmask'], resampfile, tag="resampled", headerTag="resampledHeader")
            return True

        #Call get calibs to return dict() of calibration frames.
        #For wavelengthCalibrated, this dict should have cleanSky and/or masterLamp
        #and optionally slitmask if this is not a property of the FDU at this point.
        #These are obtained by tracing slitlets using the master flat
        calibs = self.getCalibs(fdu, prevProc)

        if (not 'masterLamp' in calibs and not 'cleanSky' in calibs):
            #Failed to obtain master lamp or cleanSky
            #Issue error message and disable this FDU
            print("wavelengthCalibrateProcess::execute> ERROR: Wavelength solution not calibrated for "+fdu.getFullId()+" (filter="+str(fdu.filter)+").  Discarding Image!")
            self._log.writeLog(__name__, "Wavelength solution not calibrated for "+fdu.getFullId()+" (filter="+str(fdu.filter)+").  Discarding Image!", type=fatboyLog.ERROR)
            #disable this FDU
            fdu.disable()
            return False

        ##Check here if wavelength solution already exists in calibration frame and just needs to be applied
        useArclamps = False
        if (self.getOption("use_arclamps", fdu.getTag()).lower() == "yes"):
            useArclamps = True
        if ('masterLamp' in calibs and useArclamps):
            if (calibs['masterLamp'].hasHeaderValue('CTYPE') and calibs['masterLamp'].getHeaderValue('CTYPE') == 'WAVE-PLY'):
                self.applyWavelengthCalibration(calibs['masterLamp'], fdu, calibs, drift=self.driftFor(fdu, calibs['masterLamp'], calibs, prevProc))
                return True
        elif ('cleanSky' in calibs and not useArclamps):
            if (calibs['cleanSky'].hasHeaderValue('CTYPE') and calibs['cleanSky'].getHeaderValue('CTYPE') == 'WAVE-PLY'):
                self.applyWavelengthCalibration(calibs['cleanSky'], fdu, calibs, drift=self.driftFor(fdu, calibs['cleanSky'], calibs, prevProc))
                return True

        #call wavelengthCalibrate helper function to do gpu/cpu calibration
        self.wavelengthCalibrate(fdu, calibs)
        if (len(self.driftArcNames(fdu)) > 0 and fdu.inUse):
            #wavecal_drift_arcs: the master solution now exists; recalibrate this frame with it corrected for drift
            skyFDU = calibs.get('masterLamp') if (useArclamps and 'masterLamp' in calibs) else calibs.get('cleanSky')
            if (skyFDU is not None and skyFDU.hasHeaderValue('CTYPE') and skyFDU.getHeaderValue('CTYPE') == 'WAVE-PLY'):
                drift = self.driftFor(fdu, skyFDU, calibs, prevProc)
                if (drift is not None):
                    self.applyWavelengthCalibration(skyFDU, fdu, calibs, drift=drift)
        return True
    #end execute

    ## OVERRIDE getCalibs
    def getCalibs(self, fdu, prevProc = None):
        calibs = dict()

        #Look for each calib passed from XML
        smfilename = self.getCalib("slitmask", fdu.getTag())
        if (smfilename is not None):
            #passed from XML with <calib> tag.  Use fdu as source header
            if (os.access(smfilename, os.F_OK)):
                print("wavelengthCalibrateProcess::getCalibs> Using slitmask "+smfilename+"...")
                self._log.writeLog(__name__, "Using slitmask "+smfilename+"...")
                calibs['slitmask'] = fatboySpecCalib(self._pname, "slitmask", fdu, filename=smfilename, log=self._log)
            else:
                print("wavelengthCalibrateProcess::getCalibs> Warning: Could not find slitmask "+smfilename+"...")
                self._log.writeLog(__name__, "Could not find slitmask "+smfilename+"...", type=fatboyLog.WARNING)
        #Look for each master calib passed from XML
        csfilename = self.getCalib("master_clean_sky", fdu.getTag())
        if (csfilename is not None):
            #passed from XML with <calib> tag.  Use fdu as source header
            if (os.access(csfilename, os.F_OK)):
                print("wavelengthCalibrateProcess::getCalibs> Using master clean sky frame "+csfilename+"...")
                self._log.writeLog(__name__, "Using master clean sky frame "+csfilename+"...")
                calibs['cleanSky'] = fatboySpecCalib(self._pname, "master_clean_sky", fdu, filename=csfilename, log=self._log)
            else:
                print("wavelengthCalibrateProcess::getCalibs> Warning: Could not find master clean sky frame "+csfilename+"...")
                self._log.writeLog(__name__, "Could not find master clean sky frame "+csfilename+"...", type=fatboyLog.WARNING)
        #Look for each master calib passed from XML
        mlfilename = self.getCalib("master_arclamp", fdu.getTag())
        if (mlfilename is not None):
            #passed from XML with <calib> tag.  Use fdu as source header
            if (os.access(mlfilename, os.F_OK)):
                print("wavelengthCalibrateProcess::getCalibs> Using master arclamp frame "+mlfilename+"...")
                self._log.writeLog(__name__, "Using master arclamp frame "+mlfilename+"...")
                calibs['masterLamp'] = fatboySpecCalib(self._pname, "master_arclamp", fdu, filename=mlfilename, log=self._log)
            else:
                print("wavelengthCalibrateProcess::getCalibs> Warning: Could not find master arclamp frame "+mlfilename+"...")
                self._log.writeLog(__name__, "Could not find master arclamp frame "+mlfilename+"...", type=fatboyLog.WARNING)

        #Look for matching grism_keyword, specmode, and dispersion
        headerVals = dict()
        headerVals['grism_keyword'] = fdu.grism
        fdu.addMaskMatch(headerVals)

        properties = dict()
        properties['specmode'] = fdu.getProperty("specmode")
        properties['dispersion'] = fdu.getProperty("dispersion")

        skyShape = None
        if (not 'cleanSky' in calibs):
            #Check for an already created clean sky frame frame matching specmode/filter/grism/ident
            #cleanSky = self._fdb.getMasterCalib(ident = "cleanSky_"+fdu._id, filter=fdu.filter, obstype="master_clean_sky", properties=properties, headerVals=headerVals, tag=fdu.getTag())
            cleanSky = self._fdb.getMasterCalib(ident = "cleanSky_ds_"+fdu._id, filter=fdu.filter, section=fdu.section, obstype="master_clean_sky", properties=properties, headerVals=headerVals, tag=fdu.getTag())
            if (cleanSky is not None):
                #add to calibs for rectification below
                calibs['cleanSky'] = cleanSky
                skyShape = cleanSky.getShape()
                if (cleanSky.hasProperty("presampled_shape")):
                    skyShape = cleanSky.getProperty("presampled_shape")

        if (not 'masterLamp' in calibs):
            #1) Check for an already created master arclamp frame matching specmode/filter/grism and TAGGED for this object
            masterLamp = self._fdb.getTaggedMasterCalib(ident=fdu._id, obstype="master_arclamp", filter=fdu.filter, section=fdu.section, properties=properties, headerVals=headerVals)
            if (masterLamp is None):
                #2) Check for an already created master arclamp frame frame matching specmode/filter/grism
                masterLamp = self._fdb.getMasterCalib(obstype="master_arclamp", filter=fdu.filter, section=fdu.section, properties=properties, headerVals=headerVals, tag=fdu.getTag())
            if (masterLamp is not None):
                #add to calibs for rectification below
                calibs['masterLamp'] = masterLamp
                skyShape = masterLamp.getShape()
                if (masterLamp.hasProperty("presampled_shape")):
                    skyShape = masterLamp.getProperty("presampled_shape")

        if (fdu._specmode != fdu.FDU_TYPE_LONGSLIT and not 'slitmask' in calibs):
            #Use new fdu.getSlitmask method
            slitmask = fdu.getSlitmask(pname=None, shape=skyShape, properties=properties, headerVals=headerVals)
            if (slitmask is not None):
                #Found slitmask
                calibs['slitmask'] = slitmask
        return calibs
    #end getCalibs

    #parse wcinfo data structure correctly for this slitidx and optionally segment
    def getWCParam(self, wcinfo, keyword, slitidx, mult_seg=False, segidx=0):
        if (not mult_seg):
            return wcinfo[keyword][slitidx]
        elif (not isinstance(wcinfo[keyword][slitidx], list)):
            #multiple segments but no overriding lines in XML file for individual segments
            return wcinfo[keyword][slitidx]
        else:
            if (keyword == "wavelength_scale_guess" and not isinstance(wcinfo[keyword][slitidx][0], list)):
                return wcinfo[keyword][slitidx]
            return wcinfo[keyword][slitidx][segidx]
    #end getWCParam

    #Match 3 brightest lines in data (out of n) to lines from linelist (out of m)
    #Default n = 5, m = 14
    def match3BrightestLines(self, coeffs, dlines, dpeak, dwave, dummyFlux, dummyOrder, dummyWave, fdu, oned, nonlinear, scale, usePlot, wccentroids, wclines):
        currLines = []
        #read option
        max_separation = self.getOption("max_bright_line_separation", fdu.getTag())
        if (max_separation is not None):
            max_separation = int(max_separation)
        #Get all combinations of 3 brightest out of n lines - [0,1,2], [0,1,3],...
        combs = []
        for ix in range(len(wclines)-2):
            for iy in range(ix+1, len(wclines)-1):
                for iz in range(iy+1, len(wclines)):
                    combs.append([ix, iy, iz])
        dumPeak = np.max(dpeak) #Set a default
        for c in combs:
            #Match up 3 lines in image with corresponding lines in template
            curr_wclines = np.array(wclines)[c]
            curr_wccentroids = np.array(wccentroids)[c]
            #Sort 3 lines by wavelength so no confusion as to < > comparisons with pos/neg values
            idx = np.array(c)[curr_wclines.argsort()]
            curr_wclines.sort()
            curr_wccentroids.sort()
            #Check max_separation
            if (max_separation is not None):
                #lines are sorted so if 2-0 < max, all 3 deltas are < max
                if (curr_wccentroids[2]-curr_wccentroids[0] > max_separation):
                    print("wavelengthCalibrateProcess::match3BrightestLines> Skipping combination "+str(curr_wclines)+" - over max separation "+str(max_separation))
                    self._log.writeLog(__name__, "Skipping combination "+str(curr_wclines)+" - over max separation "+str(max_separation))
                    continue
            print("wavelengthCalibrateProcess::match3BrightestLines> Trying lines "+str(curr_wclines))
            self._log.writeLog(__name__, "Trying lines "+str(curr_wclines))
            #delta wavelengths reference frame
            deltaWref = []
            for i in range(1,len(curr_wclines)):
                for k in range(i-1,-1,-1):
                    #Guess at wavelength separation betweeen each pair of lines, 1-0, 2-1, 2-0
                    if (not nonlinear):
                        deltaWref.append(scale*(curr_wclines[i]-curr_wclines[k]))
                    else:
                        #Use coeffs not scale
                        deltaWref.append(polyFunction(coeffs, curr_wclines[i], dummyOrder)-polyFunction(coeffs, curr_wclines[k], dummyOrder))

            if (usePlot and self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("Data line pixels, deltaLambdas: ", curr_wclines, deltaWref)
                print("Dummy line pixels: ", dlines)
                print("Dummy line wavlengths: ", dummyWave[dlines].tolist())
                plt.plot(oned, '#1f77b4', linewidth=2.0)
                plt.plot(dummyFlux, '#ff7f0e', linewidth=2.0)
                plt.show()
                plt.close()
            maxCor = 0
            currLines = []
            sign = (scale > 0)*2-1 #sign = 1 | -1

            #Triple loop to look at all potential 3-line combinations
            for l in range(len(dlines)):
                for k in range(len(dlines)):
                    #Look at each possible pairing of lines in dummy spectrum, 1-0, 2-1, 2-0, 3-2, etc.
                    if (l == k):
                        #Same line
                        continue
                    #Rejection 1: not within +/- 25% of initial guess at scale
                    deltaWdum = [dwave[k]-dwave[l]]
                    #deltaWdum = [dummyWave[dlines[k]]-dummyWave[dlines[l]]]
                    #Calculate linear wavelength scale based on wavelength separation between these
                    #two lines in dummy spectrum (known wavelengths) and pixel separation of
                    #brightest 2 lines in image
                    #1/29/16 Use centroids and actual wavelengths not rounded values
                    tempScale = [deltaWdum[0]/(curr_wccentroids[1]-curr_wccentroids[0])]
                    if (sign*deltaWdum[0] < sign*0.75*deltaWref[0] or sign*deltaWdum[0] > sign*1.25*deltaWref[0]):
                        continue
                    #Passed 1 -- look for potential 3rd lines
                    for i in range(len(dlines)):
                        #Reset lists at each iteration through potential 3rd lines
                        deltaWdum = [deltaWdum[0]]
                        tempScale = [tempScale[0]]
                        if (i == l or i == k):
                            #This is one of the first two lines
                            continue
                        #Rejection 2: Check delta12 and delta02 ... reject if not
                        #within +/- 25% of initial guess at scale
                        #deltaWdum.append(dummyWave[dlines[i]]-dummyWave[dlines[k]])
                        deltaWdum.append(dwave[i]-dwave[k])
                        tempScale.append(deltaWdum[1]/(curr_wccentroids[2]-curr_wccentroids[1]))
                        if (sign*deltaWdum[1] < sign*0.75*deltaWref[1] or sign*deltaWdum[1] > sign*1.25*deltaWref[1]):
                            continue
                        #deltaWdum.append(dummyWave[dlines[i]]-dummyWave[dlines[l]])
                        deltaWdum.append(dwave[i]-dwave[l])
                        tempScale.append(deltaWdum[2]/(curr_wccentroids[2]-curr_wccentroids[0]))
                        if (sign*deltaWdum[2] < sign*0.75*deltaWref[2] or sign*deltaWdum[2] > sign*1.25*deltaWref[2]):
                            continue
                        #Rejection 3: Compare calculated linear wavelength scales based on each
                        #pairing and if any is not within +/- 10% of others, reject this trio
                        if (sign*tempScale[1] < sign*0.9*tempScale[0] or sign*tempScale[1] > sign*1.1*tempScale[0]):
                            continue
                        if (sign*tempScale[2] < sign*0.9*tempScale[0] or sign*tempScale[2] > sign*1.1*tempScale[0]):
                            continue
                        if (sign*tempScale[2] < sign*0.9*tempScale[1] or sign*tempScale[2] > sign*1.1*tempScale[1]):
                            continue
                        if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                            print("Passed Rejection 3.  Indices ", l, k, i, " Dummy pixels ", dlines[l], dlines[k], dlines[i])
                            print("\tWavelengths ", dwave[l], dwave[k], dwave[i])
                        #These 3 lines have passed the first 3 rejection criteria
                        tempLines = [dlines[l], dlines[k], dlines[i]]
                        tempPeak = dpeak[l]+dpeak[k]+dpeak[i]
                        #cross correlate +/- 100 px box around each line in refCut and dumCut to find shifts
                        #Rejection 4: max ccor should be right near 100, in middle of search box.
                        #Since lines are sorted, lambda0 < lambda1 < lambda2 for wclines
                        #and lambd l < lambda k < lambda i
                        isValid = True
                        for r in range(3):
                            dumCut = dummyFlux[tempLines[r]-100:tempLines[r]+101].copy()
                            refCut = oned[curr_wclines[r]-100:curr_wclines[r]+101].copy()
                            #Handle edge cases np.where a brighter line might be in the refCut
                            #That was ignored as a bright line because its near the edge
                            if (curr_wclines[r] < 200):
                                refCut[:200-curr_wclines[r]] = 0
                                dumCut[:200-curr_wclines[r]] = 0
                            elif (len(oned)-curr_wclines[r] < 200):
                                refCut[len(oned)-curr_wclines[r]:] = 0
                                dumCut[len(oned)-curr_wclines[r]:] = 0
                            ccor = np.correlate(refCut, dumCut, mode='same')
                            mcor = np.where(ccor == np.max(ccor))[0][0]
                            if (mcor < 90 or mcor > 110):
                                isValid = False
                        if (not isValid):
                            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                                print("Failed Rejection 4.  Indices ", l, k, i, " Dummy pixels ", dlines[l], dlines[k], dlines[i])
                                print("\tWavelengths ", dwave[l], dwave[k], dwave[i])
                            #At least one line failed Rejection test #4.
                            continue
                        #cross correlate sections of refCut and dumCut spanning entire range of 3 lines
                        #and 50 pixels beyond each (after subtracting median values of cuts)
                        dumCut = dummyFlux[np.min(tempLines)-50:np.max(tempLines)+51].copy()
                        dumCut -= gpu_arraymedian(dumCut)
                        refCut = oned[np.min(curr_wclines)-50:np.max(curr_wclines)+51].copy()
                        refCut -= gpu_arraymedian(refCut)
                        ccor = np.correlate(refCut, dumCut, mode='same')
                        mcor = np.where(ccor == np.max(ccor))[0][0]
                        #Rejection 5: check max of ccor function.  Must be higher than
                        #previous max and also be within central 10% of search box.
                        if (np.max(ccor) > 1.001*maxCor and mcor > len(ccor)//2*0.9 and mcor < len(ccor)//2*1.1):
                            currLines = tempLines
                            dumPeak = tempPeak
                            maxCor = np.max(ccor)
                            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                                print("New Match")
                                print(l,k,i,dlines[l],dlines[k],dlines[i], np.max(ccor), np.where(ccor == np.max(ccor)), len(refCut), len(dumCut), len(ccor))
                                print("\tWavelengths ", dwave[l], dwave[k], dwave[i])
                        else:
                            if (np.max(ccor) > 1.001*maxCor):
                                #Try second highest peak
                                ccor[mcor-5:mcor+6] = 0
                                mcor = np.where(ccor == np.max(ccor))[0][0]
                                if (np.max(ccor) > 1.001*maxCor and mcor > len(ccor)//2*0.9 and mcor < len(ccor)//2*1.1):
                                    currLines = tempLines
                                    dumPeak = tempPeak
                                    maxCor = np.max(ccor)
                                    if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                                        print("New Match 2nd pass")
                                        print(l,k,i,dlines[l],dlines[k],dlines[i], np.max(ccor), np.where(ccor == np.max(ccor)), len(refCut), len(dumCut), len(ccor))
                                        print("\tWavelengths ", dwave[l], dwave[k], dwave[i])
                                else:
                                    if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                                        print("Failed Rejection 5.  Indices ", l, k, i, " Dummy pixels ", dlines[l], dlines[k], dlines[i])
                                        print("\tWavelengths ", dwave[l], dwave[k], dwave[i])
                            else:
                                if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                                    print("Failed Rejection 5.  Indices ", l, k, i, " Dummy pixels ", dlines[l], dlines[k], dlines[i])
                                    print("\tWavelengths ", dwave[l], dwave[k], dwave[i])
            if (len(currLines) == 3):
                #Matched 3 brightest lines
                print("wavelengthCalibrateProcess::match3BrightestLines> Successfully matched with "+str(currLines))
                self._log.writeLog(__name__, "Successfully matched with "+str(currLines))
                return (True, currLines, dumPeak, idx)
        return (False, currLines, dumPeak, np.array([0,1,2]))
    #end match3BrightestLines

    #Add gaussians for each line in line list
    def populateDummyFlux(self, masterFlux, masterWave, dummyWave, dummyFlux, scale, gaussWidth, wlines=[]):
        #Set up boolean arrays to find lines that are > 5 pixels out of wavelength regime
        out_of_regime_low = np.array(masterWave) < np.min(dummyWave)-5*scale
        out_of_regime_high = np.array(masterWave) > np.max(dummyWave)+5*scale
        idx_range = max(50, int(gaussWidth*10)) #index range for creating Gaussians
        for i in range(len(masterFlux)):
            if (masterFlux[i] < 0):
                continue
            #Skip lines out of wavelength regime
            if (out_of_regime_low[i] or out_of_regime_high[i]):
                continue
            #Skip lines within 2*scale of lines that have been fit
            #As pixels will be blanked out in obsFlag
            skip = False
            for k in range(len(wlines)):
                if (abs(wlines[k]-masterWave[i]) < 2*abs(scale)):
                    skip = True
            if (skip):
                continue
            p = np.zeros(4)
            p[0] = masterFlux[i]
            p[1] = masterWave[i]
            p[2] = gaussWidth*abs(scale)
            #Find index nearest this wavelength as fast as possible
            if (scale < 0):
                if (masterWave[i] < dummyWave.min()):
                    idx = 0
                else:
                    idx = np.where(dummyWave < masterWave[i])[0][0]
            else:
                if (masterWave[i] > dummyWave.max()):
                    idx = dummyWave.size-1
                else:
                    idx = np.where(dummyWave > masterWave[i])[0][0]
            #Indices to take a subarray of dummyWave to use to create Gaussian
            #Saves 10x time and Gaussian contributions out of this range are
            #effectively 0
            idx1 = max(0,  idx-idx_range)
            idx2 = min(dummyWave.size,  idx+idx_range)
            currLine = gaussFunction(p, dummyWave[idx1:idx2])
            dummyFlux[idx1:idx2] += currLine
        return dummyFlux
    #endPopulateDummyFlux

    #read a line list and return a tuple of arrays
    def readLineList(self, line_list):
        if (not os.access(line_list, os.F_OK) and os.access(self._datadir+"/linelists/"+line_list, os.F_OK)):
            line_list = self._datadir+"/linelists/"+line_list
        #Read in line list
        lines = readFileIntoList(line_list)

        #Parse line list into masterWave, masterFlux, and masterFlag arrays
        masterWave = []
        masterFlux = []
        #0 = use for fit, nonzero = don't use for fit
        masterFlag = []
        for line in lines:
            if (line[0] == '#'):
                #Comment line
                continue
            temp = line.split()
            masterWave.append(float(temp[0]))
            masterFlux.append(float(temp[1]))
            if (len(temp) > 2 and temp[2][0] != '#'):
                masterFlag.append(int(temp[2]))
            else:
                masterFlag.append(0)
        #Convert lists to arrays
        masterWave = np.array(masterWave)
        masterFlux = np.array(masterFlux)
        masterFlag = np.array(masterFlag)
        return (masterWave, masterFlux, masterFlag)
    #endreadLineList

    #read an XML style region file
    def readWavelengthCalibrationFile(self, wcfile, nslits, fdu):
        #Set defaults
        def_fit_order = int(self.getOption("fit_order", fdu.getTag()))
        def_line_list = self.getOption("line_list", fdu.getTag())
        def_max_wavelength = float(self.getOption("max_wavelength", fdu.getTag()))
        def_min_wavelength = float(self.getOption("min_wavelength", fdu.getTag()))
        def_min_threshold = float(self.getOption("min_threshold", fdu.getTag()))
        def_wavelength_scale_guess = self.getOption("wavelength_scale_guess", fdu.getTag())
        if (def_wavelength_scale_guess is None):
            try:
                lambda1 = float(self.getOption("wavelength_line_1", fdu.getTag()))
                lambda2 = float(self.getOption("wavelength_line_2", fdu.getTag()))
                delta = float(self.getOption("wavelength_line_separation", fdu.getTag()))
                def_wavelength_scale_guess = abs(lambda1-lambda2)/delta
            except Exception as ex:
                def_wavelength_scale_guess = None
        else:
            def_wavelength_scale_guess = def_wavelength_scale_guess.split()
            for j in range(len(def_wavelength_scale_guess)):
                def_wavelength_scale_guess[j] = float(def_wavelength_scale_guess[j])
        def_n_segments = int(self.getOption("n_segments", fdu.getTag()))
        def_min_lines_nonlinear = int(self.getOption("min_lines_to_refine_nonlinear_guess", fdu.getTag()))

        #Path
        currPath = ""
        if (wcfile.find('/') != -1):
            currPath = wcfile[:wcfile.rfind('/')+1]

        #Check if in config dir
        if (not os.access(wcfile, os.F_OK) and os.access(self._datadir+"/config/"+wcfile, os.F_OK)):
            wcfile = self._datadir+"/config/"+wcfile

        wcinfo = dict()
        #doc = xml config file
        try:
            doc = xml.dom.minidom.parse(wcfile)
        except Exception as ex:
            print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Error parsing XML config file "+wcfile+": "+str(ex))
            self._log.writeLog(__name__, "Error parsing XML config file "+wcfile+": "+str(ex), type=fatboyLog.ERROR)
            return None

        #get top level dataset node (should only be 1)
        datasetNodes = doc.getElementsByTagName('dataset')
        for node in datasetNodes:
            if (node.hasAttribute("fit_order")):
                try:
                    def_fit_order = int(node.getAttribute("fit_order"))
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing fit_order.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing fit_order.", type=fatboyLog.WARNING)
                    def_fit_order = 3
            if (node.hasAttribute("line_list")):
                def_line_list = currPath+node.getAttribute("line_list")
                if (not os.access(def_line_list, os.F_OK) and not os.access(self._datadir+"/linelists/"+def_line_list, os.F_OK)):
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: could not find line list "+def_line_list)
                    self._log.writeLog(__name__, "could not find line list "+def_line_list, type=fatboyLog.WARNING)
                    def_list_list = None
            if (node.hasAttribute("max_wavelength")):
                try:
                    def_max_wavelength = float(node.getAttribute("max_wavelength"))
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing max_wavelength.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing max_wavelength.", type=fatboyLog.WARNING)
                    def_max_wavelength = 18500
            if (node.hasAttribute("min_wavelength")):
                try:
                    def_min_wavelength = float(node.getAttribute("min_wavelength"))
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing min_wavelength.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing min_wavelength.", type=fatboyLog.WARNING)
                    def_min_wavelength = 10000
            if (node.hasAttribute("min_threshold")):
                try:
                    def_min_threshold = float(node.getAttribute("min_threshold"))
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing min_threshold.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing min_threshold.", type=fatboyLog.WARNING)
                    def_min_threshold = 3
            if (node.hasAttribute("wavelength_scale_guess")):
                try:
                    def_wavelength_scale_guess = node.getAttribute("wavelength_scale_guess").split()
                    for j in range(len(def_wavelength_scale_guess)):
                        def_wavelength_scale_guess[j] = float(def_wavelength_scale_guess[j])
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing wavelength_scale_guess.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing wavelength_scale_guess.", type=fatboyLog.WARNING)
                    def_wavelength_scale_guess = None
            elif (node.hasAttribute("wavelength_line_1") and node.hasAttribute("wavelength_line_2") and node.hasAttribute("wavelength_line_separation")):
                try:
                    lambda1 = float(node.getAttribute("wavelength_line_1"))
                    lambda2 = float(node.getAttribute("wavelength_line_2"))
                    delta = float(node.getAttribute("wavelength_line_separation"))
                    def_wavelength_scale_guess = abs(lambda1-lambda2)/delta
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error calculating wavelength_scale_guess.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error calculating wavelength_scale_guess.", type=fatboyLog.WARNING)
                    def_wavelength_scale_guess = None
            else:
                print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: Could not find wavelength_scale_guess or wavelength_line_1, wavelength_line_2, and wavelength_line_separation.")
                self._log.writeLog(__name__, "Could not find wavelength_scale_guess or wavelength_line_1, wavelength_line_2, and wavelength_line_separation.", type=fatboyLog.WARNING)
            if (node.hasAttribute("n_segments")):
                try:
                    def_n_segments = int(node.getAttribute("n_segments"))
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing n_segments.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing n_segments.", type=fatboyLog.WARNING)
                    def_n_segments = 1
            if (node.hasAttribute("min_lines_to_refine_nonlinear_guess")):
                try:
                    def_min_lines_nonlinear = int(node.getAttribute("min_lines_to_refine_nonlinear_guess"))
                except Exception as ex:
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing min_lines_to_refine_nonlinear_guess.")
                    self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing min_lines_to_refine_nonlinear_guess.", type=fatboyLog.WARNING)
                    def_min_lines_nonlinear = 12
            #Now create list entries nslits long in wcinfo dict
            wcinfo['fit_order'] = [def_fit_order]*nslits
            wcinfo['line_list'] = [def_line_list]*nslits
            wcinfo['max_wavelength'] = [def_max_wavelength]*nslits
            wcinfo['min_wavelength'] = [def_min_wavelength]*nslits
            wcinfo['min_threshold'] = [def_min_threshold]*nslits
            wcinfo['wavelength_scale_guess'] = [def_wavelength_scale_guess]*nslits
            wcinfo['n_segments'] = [def_n_segments]*nslits
            wcinfo['min_lines_nonlinear'] = [def_min_lines_nonlinear]*nslits

            #Now loop over child nodes
            if (not node.hasChildNodes()):
                break
            islit = 0
            for orderNode in node.childNodes:
                #Ignore non element nodes and nodes not named <order>
                if (orderNode.nodeType != Node.ELEMENT_NODE):
                    continue
                if (orderNode.nodeName != 'order'):
                    continue
                #This is an order node look for slitlet attribute
                if (orderNode.hasAttribute("slitlet")):
                    #This node has a slitlet attribute.  Use this as the index.
                    #Subtract 1 from index to make it zero-ordered
                    try:
                        idx = int(orderNode.getAttribute("slitlet"))-1
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing slitlet index")
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing slitlet index", type=fatboyLog.WARNING)
                        idx = islit
                else:
                    #Use islit as index, assume orders are in order
                    idx = islit
                if (idx >= nslits):
                    print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: index "+str(idx+1)+" is greater than the number of slitlets! Skipping this line!")
                    self._log.writeLog(__name__, "index "+str(idx+1)+" is greater than the number of slitlets! Skipping this line!", type=fatboyLog.WARNING)
                    islit += 1
                    continue
                #Now parse options
                segment = -1
                if (orderNode.hasAttribute("segment")):
                    #This node has a segment attribute.  Use this as the secondary index.
                    #Subtract 1 from index to make it zero-ordered
                    try:
                        segment = int(orderNode.getAttribute("segment"))-1
                        if (not isinstance(wcinfo['fit_order'][idx], list)):
                            #Update wcinfo structure to have lists for each slitidx
                            wcinfo['fit_order'][idx] = [wcinfo['fit_order'][idx]]*wcinfo['n_segments'][idx]
                            wcinfo['line_list'][idx] = [wcinfo['line_list'][idx]]*wcinfo['n_segments'][idx]
                            wcinfo['max_wavelength'][idx] = [wcinfo['max_wavelength'][idx]]*wcinfo['n_segments'][idx]
                            wcinfo['min_wavelength'][idx] = [wcinfo['min_wavelength'][idx]]*wcinfo['n_segments'][idx]
                            wcinfo['min_threshold'][idx] = [wcinfo['min_threshold'][idx]]*wcinfo['n_segments'][idx]
                            wcinfo['wavelength_scale_guess'][idx] = [wcinfo['wavelength_scale_guess'][idx]]*wcinfo['n_segments'][idx]
                            wcinfo['min_lines_nonlinear'][idx] = [wcinfo['min_lines_nonlinear'][idx]]*wcinfo['n_segments'][idx]
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing segment for slitlet "+str(idx+1)+" - "+str(ex))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing segment for slitlet "+str(idx+1)+" - "+str(ex), type=fatboyLog.WARNING)
                    if (segment >= wcinfo['n_segments'][idx]):
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: segment "+str(segment+1)+" is greater than the number of segments!  Skipping this segment!")
                        self._log.writeLog(__name__, "segment "+str(segment+1)+" is greater than the number of segments!  Skipping this segment!", type=fatboyLog.WARNING)
                        islit += 1
                        continue
                if (orderNode.hasAttribute("fit_order")):
                    try:
                        if (segment == -1):
                            wcinfo['fit_order'][idx] = int(orderNode.getAttribute("fit_order"))
                        else:
                            wcinfo['fit_order'][idx][segment] = int(orderNode.getAttribute("fit_order"))
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing fit_order for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing fit_order for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                if (orderNode.hasAttribute("line_list")):
                    currList = currPath+orderNode.getAttribute("line_list")
                    if (os.access(currList, os.F_OK) or os.access(self._datadir+"/linelists/"+currList, os.F_OK)):
                        if (segment == -1):
                            wcinfo['line_list'][idx] = currList
                        else:
                            wcinfo['line_list'][idx][segment] = currList
                    else:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: could not find line list "+currList+" for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "could not find line list "+currList+" for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                if (orderNode.hasAttribute("max_wavelength")):
                    try:
                        if (segment == -1):
                            wcinfo['max_wavelength'][idx] = float(orderNode.getAttribute("max_wavelength"))
                        else:
                            wcinfo['max_wavelength'][idx][segment] = float(orderNode.getAttribute("max_wavelength"))
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing max_wavelength for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing max_wavelength for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                if (orderNode.hasAttribute("min_wavelength")):
                    try:
                        if (segment == -1):
                            wcinfo['min_wavelength'][idx] = float(orderNode.getAttribute("min_wavelength"))
                        else:
                            wcinfo['min_wavelength'][idx][segment] = float(orderNode.getAttribute("min_wavelength"))
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing min_wavelength for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing min_wavelength for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                if (orderNode.hasAttribute("min_threshold")):
                    try:
                        if (segment == -1):
                            wcinfo['min_threshold'][idx] = float(orderNode.getAttribute("min_threshold"))
                        else:
                            wcinfo['min_threshold'][idx][segment] = float(orderNode.getAttribute("min_threshold"))
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing min_threshold for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing min_threshold for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                if (orderNode.hasAttribute("wavelength_scale_guess")):
                    try:
                        curr_scale_guess = orderNode.getAttribute("wavelength_scale_guess").split()
                        for j in range(len(curr_scale_guess)):
                            curr_scale_guess[j] = float(curr_scale_guess[j])
                        if (segment == -1):
                            wcinfo['wavelength_scale_guess'][idx] = curr_scale_guess
                        else:
                            wcinfo['wavelength_scale_guess'][idx][segment] = curr_scale_guess
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing wavelength_scale_guess for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing wavelength_scale_guess for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                elif (orderNode.hasAttribute("wavelength_line_1") and orderNode.hasAttribute("wavelength_line_2") and orderNode.hasAttribute("wavelength_line_separation")):
                    try:
                        lambda1 = float(orderNode.getAttribute("wavelength_line_1"))
                        lambda2 = float(orderNode.getAttribute("wavelength_line_2"))
                        delta = float(orderNode.getAttribute("wavelength_line_separation"))
                        if (segment == -1):
                            wcinfo['wavelength_scale_guess'][idx] = abs(lambda1-lambda2)/delta
                        else:
                            wcinfo['wavelength_scale_guess'][idx][segment] = abs(lambda1-lambda2)/delta
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error calculating wavelength_scale_guess for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error calculating wavelength_scale_guess for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                if (orderNode.hasAttribute("min_lines_to_refine_nonlinear_guess")):
                    try:
                        if (segment == -1):
                            wcinfo['min_lines_nonlinear'][idx] = float(orderNode.getAttribute("min_lines_to_refine_nonlinear_guess"))
                        else:
                            wcinfo['min_lines_nonlinear'][idx][segment] = float(orderNode.getAttribute("min_lines_to_refine_nonlinear_guess"))
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::readWavelengthCalibrationFile> Warning: misformatted line in "+wcfile+": error parsing min_lines_to_refine_nonlinear_guess for slitlet "+str(idx+1))
                        self._log.writeLog(__name__, "misformatted line in "+wcfile+": error parsing min_lines_to_refine_nonlinear_guess for slitlet "+str(idx+1), type=fatboyLog.WARNING)
                #Update islit
                islit += 1
            #There should be only one <dataset> tag so break here
            break
        return wcinfo
    #end readWavelengthCalibrationFile

    def refineWavelengthScale(self, npass, nlines, nonlinear, reflines, wlines, scale, min_wavelength, max_wavelength, dummySize, min_lines_nonlinear, coeffs=[]):
        success = True
        if ((npass == 1 or nlines < 8) and not nonlinear):
            #Use linear scale for first pass until range is wide enough / and enough lines to use 2nd order solution
            #Unless nonlinear = True
            p = np.zeros(2, dtype=np.float32)
            p[0] = wlines[0]-scale*reflines[0]
            p[1] = scale
            try:
                lsq = leastsq(linResiduals, p, args=(np.array(reflines), np.array(wlines)))
                scale = lsq[0][1]
                print("\t\tGuess at wavelength scale (units/pixel): "+formatNum(scale))
                self._log.writeLog(__name__, "Guess at wavelength scale (units/pixel): "+formatNum(scale), printCaller=False, tabLevel=2)
            except Exception:
                #Print error statement back in wavelengthCalibrate when result obtained
                success = False
            dummySize = int((max_wavelength-min_wavelength)/abs(scale))
            dummyWave = np.arange(dummySize, dtype=np.float32)*scale+min_wavelength
            if (scale < 0):
                #Negative scale, need wavelenghts descending
                dummyWave = np.arange(dummySize, dtype=np.float32)*scale+max_wavelength
        elif (not nonlinear):
            #Fit order 2 polynomial to current data
            p =  np.zeros(3, dtype=np.float32)
            p[0] = wlines[0]-scale*reflines[0]
            p[1] = scale
            try:
                lsq = leastsq(polyResiduals, p, args=(np.array(reflines), np.array(wlines), len(p)-1))
                scale = lsq[0][1]
                print("\t\tGuess at 2nd order solution: "+formatList(lsq[0]))
                self._log.writeLog(__name__, "Guess at 2nd order solution: "+formatList(lsq[0]), printCaller=False, tabLevel=2)
            except Exception:
                #Print error statement back in wavelengthCalibrate when result obtained
                success = False
            #Refine dummy arrays with new 2nd order solution
            #conservative starting point
            dummySize = int(dummySize//2)
            while (min_wavelength+abs(lsq[0][1]*dummySize+lsq[0][2]*dummySize**2) < max_wavelength):
                dummySize += 1
            xs = np.arange(dummySize, dtype=np.float32)
            dummyWave = min_wavelength+lsq[0][1]*xs+lsq[0][2]*xs**2
            if (dummyWave[-1] < dummyWave[0]):
                #Negative scale, need wavelenghts descending
                dummyWave = max_wavelength+lsq[0][1]*xs+lsq[0][2]*xs**2
        elif (npass > 1 and nlines >= min_lines_nonlinear):
            #Found at least min_lines_nonlinear and not first pass
            #Try calculating solution from current data
            dummyOrder = len(coeffs)-1
            p = np.array(coeffs, dtype=np.float32)
            p[0] = wlines[0]-scale*reflines[0]
            try:
                lsq = leastsq(polyResiduals, p, args=(np.array(reflines), np.array(wlines), dummyOrder))
                coeffs[1:] = lsq[0][1:]
                #coeffs = lsq[0]
                #coeffs[0] = 0
                print("\t\tGuess at order "+str(dummyOrder)+" solution: "+formatList(lsq[0]))
                self._log.writeLog(__name__, "Guess at order "+str(dummyOrder)+" solution: "+formatList(lsq[0]), printCaller=False, tabLevel=2)
            except Exception:
                #Print error statement back in wavelengthCalibrate when result obtained
                success = False
            #Refine dummy arrays with higher order solution
            #conservative starting point
            dummySize = int(dummySize//2)
            while (min_wavelength+abs(polyFunction(coeffs, dummySize, dummyOrder)) < max_wavelength):
                #Higher order terms can do wonky stuff
                if (abs(polyFunction(coeffs, dummySize, dummyOrder)) < abs(polyFunction(coeffs, dummySize-10, dummyOrder))):
                    break
                dummySize += 10
            xs = np.arange(dummySize, dtype=np.float32)
            dummyWave = min_wavelength+polyFunction(coeffs, xs, dummyOrder)
            if (polyFunction(coeffs, dummySize, dummyOrder) < 0):
                #Negative scale, need wavelengths descending
                dummyWave = max_wavelength+polyFunction(coeffs, xs, dummyOrder)
        else:
            dummyOrder = len(coeffs)-1
            xs = np.arange(dummySize, dtype=np.float32)
            dummyWave = min_wavelength+polyFunction(coeffs, xs, dummyOrder)
            if (polyFunction(coeffs, dummySize, dummyOrder) < 0):
                #Negative scale, need wavelengths descending
                dummyWave = max_wavelength+polyFunction(coeffs, xs, dummyOrder)
        #Create new dummyFlux np.array.
        dummyFlux = np.zeros(dummySize, dtype=np.float32)
        #Coeffs should be updated without returning
        return (success, scale, dummySize, dummyWave, dummyFlux)
    #end refineWavelengthScale

    ## OVERRRIDE set default options here
    #QA for one wavelength fit: RMS in wavelength units, RMS in pixels (each residual divided by the local
    #dispersion d(lambda)/dx at that line), its grade from wavecal_quality_thresholds, and the fraction of
    #the 1-d cut spanned by the fitted lines (a low fraction means the solution is extrapolated)
    def wavecalQuality(self, coeffs, order, reflines, residLines, npix, fdu):
        reflines = np.asarray(reflines, dtype=np.float64)
        resid = np.asarray(residLines, dtype=np.float64)
        rmsWave = math.sqrt(np.mean(resid**2))
        disp = np.zeros(len(reflines))
        for i in range(1, order+1):
            disp += i*coeffs[i]*reflines**(i-1)
        disp[disp == 0] = np.nan
        rmsPix = math.sqrt(np.nanmean((resid/disp)**2))
        labels = ["excellent", "good", "satisfactory", "marginal", "poor"]
        try:
            thresholds = [float(t) for t in str(self.getOption("wavecal_quality_thresholds", fdu.getTag())).split(",")]
        except Exception:
            thresholds = [0.1, 0.2, 0.3, 0.4]
        quality = labels[-1]
        for k in range(min(len(thresholds), len(labels)-1)):
            if (rmsPix < thresholds[k]):
                quality = labels[k]
                break
        coverage = (reflines.max()-reflines.min())/float(npix)
        return (rmsWave, rmsPix, quality, coverage)
    #end wavecalQuality

    #Build the line-list template ("dummy" spectrum) over [min_wavelength, max_wavelength] for a linear
    #scale, or the polynomial coeffs if nonlinear.  Returns (dummySize, dummyFlux, dummyWave, dummyOrder).
    def buildDummySpectrum(self, min_wavelength, max_wavelength, scale, nonlinear, coeffs, masterFlux, masterWave, gaussWidth):
        #Create 1st guess at dummy 1-d cuts
        dummySize = int((max_wavelength-min_wavelength)/abs(scale))
        dummyFlux = np.zeros(dummySize, dtype=np.float32)
        dummyWave = np.arange(dummySize, dtype=np.float32)*scale+min_wavelength
        if (scale < 0):
            #Negative scale, need wavelengths descending
            dummyWave = np.arange(dummySize, dtype=np.float32)*scale+max_wavelength

        dummyOrder = 1
        if (nonlinear):
            dummyOrder = len(coeffs)-1
            #Refine dummy arrays with higher order solution
            #conservative starting point
            dummySize = int(dummySize//2)
            while (min_wavelength+abs(polyFunction(coeffs, dummySize, dummyOrder)) < max_wavelength):
                dummySize += 10
            dummyFlux = np.zeros(dummySize, dtype=np.float32)
            xs = np.arange(dummySize, dtype=np.float32)
            dummyWave = min_wavelength+polyFunction(coeffs, xs, dummyOrder)
            if (polyFunction(coeffs, dummySize, dummyOrder) < 0):
            #Negative scale, need wavelengths descending
                dummyWave = max_wavelength+polyFunction(coeffs, xs, dummyOrder)

        #Add gaussians for each line in line list
        dummyFlux = self.populateDummyFlux(masterFlux, masterWave, dummyWave, dummyFlux, scale, gaussWidth)
        return (dummySize, dummyFlux, dummyWave, dummyOrder)
    #end buildDummySpectrum

    #Find the n_brightest_lines brightest lines in the template and their line-list wavelengths.
    #Returns (dlines, dpeak, dwave).
    def findTemplateLines(self, dummyFlux, dummyWave, masterWave, n_brightest_lines, gaussWidth):
        #Find n_brightest_lines (default 14) brightest lines in "dummy" template
        dlines = []
        dpeak = []
        dwave = [] #Keep track of actual wavelengths from line lists
        dumCut = dummyFlux.copy()
        #Only look from 100 to length-100
        dumCut[0:100] = 0
        dumCut[-100:] = 0
        #Use n_brightest_lines (default 14) passes to find and fit brightest line in dumCut
        #Then zero out 21 pixels centered around line
        for i in range(n_brightest_lines):
            blref = np.where(dumCut == np.max(dumCut))[0][0]
            if (blref < 100 or blref > len(dumCut)-100):
                dumCut[blref] = dumCut.min()-1
                continue
            #Centroid line for subpixel accuracy
            #Square data to ensure bright line dominates fit
            tempCut = dumCut[max(blref-10,0):blref+11]**2
            p = np.zeros(4, dtype=np.float64)
            p[0] = np.max(tempCut)
            p[1] = 10
            p[2] = gaussWidth/math.sqrt(2)
            p[3] = gpu_arraymedian(tempCut)
            try:
                lsq = leastsq(gaussResiduals, p, args=(np.arange(len(tempCut), dtype=np.float64), tempCut))
            except Exception as ex:
                #Error centroiding, continue to next line
                dumCut -= gaussFunction(p, np.arange(len(dumCut), dtype=np.float32))
                dumCut[dumCut < 0] = 0
                continue
            mcor = lsq[0][1]
            #blref = line center rounded to nearest pixel
            blref = int(blref+mcor-9.5)
            dlines.append(blref)
            #Append flux peak to dpeak list
            dpeak.append(math.sqrt(lsq[0][0]))
            #Get wavelgnth from masterWave -- dummyWave is now an approximation
            #Find closest wavelength in masterWave
            dwave.append(masterWave[np.where(np.abs(masterWave-dummyWave[blref]) == np.min(np.abs(masterWave-dummyWave[blref])))][0])
            #subtract Gaussian fitted to line rather than zeroing out 21 pixel
            #box 1/9/20.  Also ensure no negative points
            p = np.zeros(4)
            p[0] = math.sqrt(abs(lsq[0][0]))
            p[1] = lsq[0][1]+blref-10
            p[2] = abs(lsq[0][2]*math.sqrt(2))
            #subtract Gaussian fitted to line rather than zeroing out 21 pixel
            #box 8/29/19.  Also ensure no negative points
            dumCut -= gaussFunction(p, np.arange(len(dumCut), dtype=np.float32))
            dumCut[dumCut < 0] = 0
            #zero out 21 pixel box centered at this line
            #dumCut[max(blref-10,0):blref+11] = 0
        return (dlines, dpeak, dwave)
    #end findTemplateLines

    #Blind search for a linear solution when the configured scale and range don't match: for each scale on a
    #log grid within wavecal_blind_scale_range times the guess, cross-correlate the cut with the line list
    #(intensities compressed to the 1/4 power, since line-list intensities are often unreliable) to find the
    #best zero point, then verify the best few candidates by how many of the brightest peaks land within 1.5 px
    #of a line-list line, judged against chance coincidences (lineMatchSignificance).  Not limited to
    #min/max_wavelength.  Returns a guess dict or None.
    def blindWavelengthSearch(self, oned, masterWave, masterFlux, scaleGuess, gaussWidth, fdu, label=""):
        from scipy.signal import fftconvolve
        try:
            (rlo, rhi) = [float(v) for v in str(self.getOption("wavecal_blind_scale_range", fdu.getTag())).split(",")]
        except Exception:
            (rlo, rhi) = (0.5, 2.0)
        y = np.asarray(oned, dtype=np.float64).copy()
        y[y < 0] = 0
        npix = len(y)
        if (y.std() == 0):
            return None
        yn = (y-y.mean())/y.std()
        good = np.asarray(masterFlux) > 0
        lines = np.asarray(masterWave, dtype=np.float64)[good]
        weights = np.asarray(masterFlux, dtype=np.float64)[good]**0.25
        if (len(lines) < 5):
            return None
        #brightest peaks in the cut, for verification
        (peaks, heights) = self.findCutPeaks(y, 15)
        if (len(peaks) < 5):
            return None
        sortedLines = np.sort(lines)
        width = max(gaussWidth, 1.0)
        kern = np.exp(-0.5*(np.arange(-int(5*width), int(5*width)+1)/width)**2)
        sign = 1.0 if (scaleGuess > 0) else -1.0
        scales = sign*abs(scaleGuess)*np.exp(np.linspace(math.log(rlo), math.log(rhi), 600))
        results = []
        for sc in scales:
            a = abs(sc)
            lo = lines.min()-npix*a
            hi = lines.max()+npix*a
            n = int((hi-lo)/a)+1
            t = np.zeros(n)
            np.add.at(t, np.round((lines-lo)/a).astype(int), weights)
            t = np.convolve(t, kern, mode='same')
            if (sc < 0):
                t = t[::-1]
            if (t.std() == 0):
                continue
            t = (t-t.mean())/t.std()
            #c[m] = correlation of the data with template[m:m+npix]
            c = fftconvolve(t, yn[::-1], mode='valid')/npix
            m = int(np.argmax(c))
            lam0 = lo+m*a if (sc > 0) else hi-m*a
            results.append((c[m], sc, lam0))
        if (len(results) == 0):
            return None
        results.sort(key=lambda r: -r[0])
        #verify the best distinct candidates by line-list matches of the brightest peaks
        tried = []
        verified = []
        for (cmax, sc, lam0) in results:
            if (any(abs(sc-ts) < 0.01*abs(sc) and abs(lam0-tl) < 10*abs(sc) for (ts, tl) in tried)):
                continue
            tried.append((sc, lam0))
            (nmatch, z) = self.scoreLinearCandidate(peaks, lam0, sc, sortedLines)
            if (nmatch >= 3 and z >= 4):
                verified.append((z, nmatch, sc, lam0))
            if (len(tried) >= 8):
                break
        if (len(verified) == 0):
            print("wavelengthCalibrateProcess::blindWavelengthSearch> No convincing solution"+label)
            self._log.writeLog(__name__, "No convincing blind solution"+label)
            return None
        #the most significant few; the full match and fit decide
        guesses = []
        for (z, nmatch, sc, lam0) in sorted(verified, key=lambda v: -v[0])[:3]:
            lam = lam0+sc*np.array([0, npix-1], dtype=np.float64)
            glabel = "blind search ("+str(nmatch)+" matches, significance "+formatNum(z)+")"+label
            guesses.append({"lamLo": min(lam), "lamHi": max(lam), "scale": sc, "label": glabel, "pad": 0.15})
        return guesses
    #end blindWavelengthSearch

    #Find the n_brightest_data brightest lines in the 1-d cut (Gaussian centroids, widths and peaks).
    #Returns (wclines, wccentroids, lineParams, lineWidths, linePeaks).
    def findDataLines(self, oned, gaussWidth, n_brightest_data, bl_min, bl_max, min_separation):
        #Find n_brightest_data (default 3) brightest lines in image, n_brightest_lines (default 14) brightest in template
        wclines = []
        wccentroids = [] #Keep track of actual centroids of lines for calculating wavelength scale
        lineParams = [] #Keep track of Gaussian parameters for each line
        refCut = oned.copy()
        lineWidths = []
        linePeaks = []
        #Only look from 100 to length-100
        #Only look from search_min to search_max - defaults 100, -100
        refCut[0:bl_min] = 0
        refCut[bl_max:] = 0
        #Use 3 passes to find and fit brightest line in refCut
        #Then zero out 21 pixels centered around line
        for i in range(n_brightest_data):
            blref = np.where(refCut == np.max(refCut))[0][0]
            if (blref < bl_min or blref >= bl_max % len(refCut)):
                refCut[blref] = refCut.min()-1
                continue
            keepLine = False
            while (not keepLine):
                keepLine = True
                for k in range(len(wclines)):
                    if (abs(blref-wclines[k]) < min_separation):
                        #Too close to another line
                        keepLine = False
                if (not keepLine):
                    #Fit Gaussian and remove line 8/29/19
                    tempCut = refCut[max(blref-10,0):blref+11]**2
                    p = np.zeros(4, dtype=np.float64)
                    p[0] = np.max(tempCut)
                    p[1] = 10
                    p[2] = gaussWidth/math.sqrt(2)
                    p[3] = gpu_arraymedian(tempCut)
                    try:
                        lsq = leastsq(gaussResiduals, p, args=(np.arange(len(tempCut), dtype=np.float64), tempCut))
                    except Exception as ex:
                        #Should not happen; use initial guess
                        lsq = [p]
                    p = np.zeros(4)
                    p[0] = math.sqrt(abs(lsq[0][0]))
                    p[1] = lsq[0][1]+blref-10
                    p[2] = abs(lsq[0][2]*math.sqrt(2))
                    refCut -= gaussFunction(p, np.arange(len(refCut), dtype=np.float32))
                    refCut[refCut < 0] = 0
                    #refCut[blref-2:blref+3] = 0
                    blref = np.where(refCut == np.max(refCut))[0][0]

            #Centroid line for subpixel accuracy
            #Square data to ensure bright line dominates fit
            tempCut = refCut[max(blref-10,0):blref+11]**2
            p = np.zeros(4, dtype=np.float64)
            p[0] = np.max(tempCut)
            p[1] = 10
            p[2] = gaussWidth/math.sqrt(2)
            p[3] = gpu_arraymedian(tempCut)
            try:
                lsq = leastsq(gaussResiduals, p, args=(np.arange(len(tempCut), dtype=np.float64), tempCut))
            except Exception as ex:
                #Error centroiding, continue to next line
                refCut -= gaussFunction(p, np.arange(len(refCut), dtype=np.float32))
                refCut[refCut < 0] = 0
                continue
            mcor = lsq[0][1]
            wccentroids.append(blref+mcor-10) #Actual centroid
            wclines.append(int(blref+mcor-9.5)) #Rounded to nearest pixel
            #Check each component's width rather than the average
            currWidth = abs(lsq[0][2]*math.sqrt(2))
            if (currWidth > 2.5):
                currWidth = 1.5
            elif (currWidth > 2):
                currWidth = 1.75
            lineWidths.append(currWidth)
            #Add line to lineParams
            p = np.zeros(4)
            p[0] = math.sqrt(abs(lsq[0][0]))
            p[1] = lsq[0][1]+blref-10
            p[2] = abs(lsq[0][2]*math.sqrt(2))
            #subtract Gaussian fitted to line rather than zeroing out 21 pixel
            #box 8/29/19.  Also ensure no negative points
            refCut -= gaussFunction(p, np.arange(len(refCut), dtype=np.float32))
            refCut[refCut < 0] = 0
            p[2] = currWidth
            linePeaks.append(math.sqrt(abs(lsq[0][0])))
            #Keep track of Gaussian params for line
            lineParams.append(p)
            #zero out 21 pixel box centered at this line
            #refCut[max(blref-10,0):blref+11] = 0
        return (wclines, wccentroids, lineParams, lineWidths, linePeaks)
    #end findDataLines

    #Starting from 3 matched lines, find the other lines in the cut by cross-correlating with the template,
    #then fit the wavelength solution with iterative sigma clipping.  Returns a dict with the matched lines
    #(reflines = pixel centroids, wlines = wavelengths, lineParams), the fit (coeffs, fit_order, residLines,
    #norig) and the refined gaussWidth, fluxScale, scale and obsSpec.  coeffs (a nonlinear guess) is refined in place.
    def solveFromMatch(self, fdu, oned, currLines, dumPeak, idx, wclines, wccentroids, lineParams, lineWidths, linePeaks, dummySize, dummyFlux, dummyWave, dummyOrder, fluxScale, masterWave, masterFlux, masterFlag, gaussWidth, scale, nonlinear, coeffs, min_wavelength, max_wavelength, min_lines_nonlinear, min_threshold, min_intensity_pct, use_tolerance, shift_tol, fit_order, pass_name, matchedWaves=None):
        #reflines = pixel value in image, wlines = wavelength taken from masterWave
        reflines = []
        wlines = []
        #idx is already sorted for wavelength so confusion as to < > comparisons with pos/neg values
        wclines = np.array(wclines)[idx]
        wccentroids = np.array(wccentroids)[idx]
        lineParams = np.array(lineParams)[idx].tolist()
        sumWidth = np.array(lineWidths)[idx].sum()
        sumPeak = np.array(linePeaks)[idx].sum()

        #oned = one-d cut of image; obsSpec = gaussians of found lines;
        #obsFlag = flagged pixels; resid = used for finding next line
        obsSpec = np.zeros(len(oned))
        resid = np.zeros(len(oned))
        obsFlag = np.ones(len(oned))
        #Add actual wavelengths of 3 lines to wlines np.array
        for i in range(len(currLines)):
            if (matchedWaves is not None):
                #Line-list wavelengths already identified (wavecal_initial_method = vote)
                wlines.append(matchedWaves[i])
                continue
            #Get wavelgnth from masterWave -- dummyWave is now an approximation
            #Find closest wavelength in masterWave
            currWave =  masterWave[np.where(np.abs(masterWave-dummyWave[currLines[i]]) == np.min(np.abs(masterWave-dummyWave[currLines[i]])))][0]
            wlines.append(currWave)
        #Add pixel centroid of 3 lines to reflines np.array
        for i in range(len(wclines)):
            reflines.append(wccentroids[i])
            #Add line to obsSpec
            obsSpec += gaussFunction(lineParams[i], np.arange(len(obsSpec), dtype=np.float32))
        #Refine Gaussian width, flux scale by taking average from 3 lines
        gaussWidth = sumWidth/3.
        maxPeak = sumPeak/3.
        fluxScale *= sumPeak/dumPeak
        #Refine scale, dummy arrays
        #With 3 datapoints, use linear approximation
        scale = (wlines[2]-wlines[0])/(reflines[2]-reflines[0])
        p = np.zeros(2, dtype=np.float32)
        p[0] = wlines[0]-scale*reflines[0]
        p[1] = scale
        try:
            lsq = leastsq(linResiduals, p, args=(np.array(reflines), np.array(wlines)))
            scale = lsq[0][1]
        except Exception as ex:
            print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: exception "+str(ex)+" while doing least squares fit to linear scale.")
            self._log.writeLog(__name__, "exception "+str(ex)+" while doing least squares fit to linear scale.", type=fatboyLog.WARNING)

        #Print and write to log the wavelengths and pixel values of these 3 lines
        print("wavelengthCalibrateProcess::wavelengthCalibrate> Matched up brightest 3 lines "+pass_name+fdu.getFullId())
        self._log.writeLog(__name__, "Matched up brightest 3 lines "+pass_name+fdu.getFullId())
        for i in range(len(reflines)):
            print("\tLine ("+str(i)+"): pixel="+formatNum(reflines[i])+", wavelength="+formatNum(wlines[i]))
            self._log.writeLog(__name__, "Line ("+str(i)+"): pixel="+formatNum(reflines[i])+", wavelength="+formatNum(wlines[i]), printCaller=False, tabLevel=1)
        nlines = 3

        #Force arrays to be updated on first pass
        oldnlines = 0
        findLines = True
        inloop = 0
        xlo = int(max(min(reflines)-200, 50))
        xhi = int(min(max(reflines)+200, len(oned)-51))
        #Loop over other lines in +/- 200 px area

        while (findLines and inloop < 20):
            #Refine scale with linear approximation if new line found
            #Do not update if nonlinear until range expands below and at least min_lines_to_refine_nonlinear_guess lines found
            if (nlines > oldnlines):
                #Use helper method refineWavelengthScale.  npass = 1.
                (success, scale, dummySize, dummyWave, dummyFlux) = self.refineWavelengthScale(1, nlines, nonlinear, reflines, wlines, scale, min_wavelength, max_wavelength, dummySize, min_lines_nonlinear, coeffs)
                if (not success):
                    print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Unable to refine wavelength solution "+pass_name+fdu.getFullId())
                    self._log.writeLog(__name__, "Unable to refine wavelength solution "+pass_name+fdu.getFullId(), type=fatboyLog.WARNING)
                #Add gaussians for each line in line list
                dummyFlux = self.populateDummyFlux(masterFlux, masterWave, dummyWave, dummyFlux, scale, gaussWidth, wlines)
                #Scale template
                dummyFlux *= fluxScale
            oldnlines = nlines

            #Set up resid np.array = residuals of (oned - found lines) * obsFlag
            resid = (oned-obsSpec)*obsFlag
            #If peak in resid np.array is <= 2*min_intensity_pct (default 1%) of peak of brightest line, break out of loop
            if (resid[xlo+5:xhi-4].max() <= maxPeak*min_intensity_pct*2):
                findLines = False
                break
            #blref = line center of brightest line remaining in resid, rounded to nearest pixel
            blref = np.where(resid[xlo:xhi+1] == np.max(resid[xlo+5:xhi-4]))[0][0]+xlo
            #Edge cases - ensure peak of line found
            if (blref-xlo < 10):
                blref = np.where(resid[blref-5:blref+1] == np.max(resid[blref-5:blref+1]))[0][0]+blref-5
            if (xhi-blref < 10):
                blref = np.where(resid[blref:blref+6] == np.max(resid[blref:blref+6]))[0][0]+blref
            if (blref-xlo < 30):
                resid[blref-50:blref-30] = 0
            elif (xhi-blref < 30):
                resid[blref+30:blref+50] = 0
            refbox = 25
            searchbox = 25
            templines = np.array(reflines)
            #Find closest line in pixel space to this one to use for initial guesses
            refline = np.where(np.abs(templines-blref) == np.min(np.abs(templines-blref)))[0][0]
            #Find index of dummyWave closest to actual wavelength of refline
            refIdx = np.where(np.abs(dummyWave-wlines[refline]) == np.min(np.abs(dummyWave-wlines[refline])))[0][0]
            #Guess at index offset between oned cut and dummyFlux cut
            xoffGuess = int(refIdx-reflines[refline])
            refCut = resid[blref-refbox:blref+refbox+1]

            if (nonlinear):
                waveguess = polyFunction(coeffs, blref, dummyOrder)-polyFunction(coeffs, reflines[refline], dummyOrder)+dummyWave[refIdx]
                guessIdx = np.where(np.abs(dummyWave-waveguess) == np.min(np.abs(dummyWave-waveguess)))[0][0]
                xoffGuess = guessIdx-blref
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("Line at ref pixel BLREF ", blref, "nearest line", reflines[refline], "wavelength=",wlines[refline])
                print("\tguess at offset=", xoffGuess)

            #Rejection criteria 0-6 now use helper method
            (success, inloop, lsigma) = self.checkPrefitRejectionCriteria(fdu, blref, resid, reflines, wlines, obsFlag, inloop, refbox, searchbox, nlines, dummyWave, dummyFlux, min_threshold)
            if (success == False):
                continue

            #Cross-correlate
            dumCut = dummyFlux[blref-searchbox+xoffGuess:blref+searchbox+1+xoffGuess]
            n = min(len(refCut),len(dumCut))
            #Make sure refCut and dumCut are same length
            refCut = refCut[:n]
            dumCut = dumCut[:n]
            ccor = np.correlate(refCut, dumCut, mode='same')
            #plt.plot(refCut)
            #plt.plot(dumCut)
            #plt.show()
            #plt.plot(ccor)
            #plt.show()
            #Fit cross correlation function with a Gaussian
            p = np.zeros(4, dtype=np.float64)
            p[0] = np.max(ccor)
            p[1] = np.where(ccor == np.max(ccor))[0][0]
            if (use_tolerance and abs(p[1]-len(ccor)//2) > shift_tol):
                #Maybe a line in list that is not in the data?
                #Zero out 5 pixels around max
                ccor[max(int(p[1])-2, 0):min(int(p[1])+3, len(ccor))] = 0
                #Examine second highest peak
                cmax2 = np.max(ccor)
                peak2 = np.where(ccor == np.max(ccor))[0][0]
                if (cmax2 >= p[0]*0.25 and abs(peak2-len(ccor)//2) <= shift_tol):
                    p[0] = cmax2
                    p[1] = peak2
            p[2] = gaussWidth
            p[3] = gpu_arraymedian(ccor)
            llo = max(0, int(p[1]-5))
            lhi = min(len(ccor), int(p[1]+6))
            try:
                lsq = leastsq(gaussResiduals, p, args=(np.arange(lhi-llo, dtype=np.float64)+llo, ccor[llo:lhi]))
            except Exception as ex:
                #Flag and continue
                obsFlag[blref-1:blref+2] = 0
                continue
            if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                print("\tleast squares fit to ccor pixel value=",lsq[0][1],"guess param=",p[1])
            inloop += 1

            success = self.checkPostfitRejectionCriteria(fdu, lsq, obsFlag, blref, ccor)
            if (success == False):
                continue

            mcor = lsq[0][1]
            #Centroided position in dummyFlux, dummyWave arrays
            currDummy = blref+xoffGuess-mcor+searchbox
            if (currDummy > len(dummyWave)-3 or currDummy < 2):
                #Flag and continue
                obsFlag[blref-1:blref+2] = 0
                continue
            #Centroid line for subpixel accuracy
            #Square data to ensure bright line dominates fit
            refCut = resid[max(blref-10,0):blref+11]**2
            p = np.zeros(4, dtype=np.float64)
            p[0] = np.max(refCut)
            p[1] = 10
            p[2] = gaussWidth/math.sqrt(2)
            p[3] = gpu_arraymedian(refCut)
            try:
                lsq = leastsq(gaussResiduals, p, args=(np.arange(len(refCut), dtype=np.float64), refCut))
            except Exception as ex:
                #Flag and continue
                obsFlag[blref-1:blref+2] = 0
                continue
            #Actual centroid of line in image, in pixel space
            currLine = blref+lsq[0][1]-10
            #Add line to obsSpec
            p = np.zeros(4)
            p[0] = math.sqrt(abs(lsq[0][0]))
            p[1] = currLine
            p[2] = abs(lsq[0][2]*math.sqrt(2))
            #Common sense check of paramaters
            if (p[0] > 1.5*np.max(resid[blref-5:blref+6]) or p[2] > 5*gaussWidth):
                #If width or height seems weird, use actual peak vaule and gaussWidth from 3 brightest lines
                p[0] = np.max(resid[blref-5:blref+6])
                p[1] = blref
                p[2] = gaussWidth
            obsSpec += gaussFunction(p, np.arange(len(obsSpec), dtype=np.float32))
            #Get wavelength from masterWave np.array.  Use int(currDummy) as index
            #and find wavelength from line list closest to wavelength of dummyWave at this index.
            currWave =  masterWave[np.where(np.abs(masterWave-dummyWave[int(currDummy)]) == np.min(np.abs(masterWave-dummyWave[int(currDummy)])))][0]
            diff = abs(reflines[refline] - currLine)

            closestLinesIndices = np.argsort(abs(templines-blref))[:2]
            #scale from closest 2 lines
            slocal = (wlines[closestLinesIndices[1]]-wlines[closestLinesIndices[0]])/(reflines[closestLinesIndices[1]]-reflines[closestLinesIndices[0]])
            delta = (wlines[refline]-currWave)/slocal - (wlines[refline]-currWave)/scale

            success = self.checkFinalRejectionCriteria(fdu, mcor, refbox, diff, wlines, currWave, reflines, currLine, scale, delta)
            if (success == False):
                obsFlag[blref-1:blref+2] = 0
                continue

            #Reset inloop np.array
            inloop = 0
            #Append this line's pixel centroid to reflines and wavelength to wlines and its parameters to lineParams.
            reflines.append(currLine)
            wlines.append(currWave)
            lineParams.append(p)
            print("\tLine found ("+str(nlines)+"): pixel="+formatNum(currLine)+", wavelength="+formatNum(currWave)+" (sigma = "+formatNum(lsigma)+")")
            self._log.writeLog(__name__, "Line ("+str(nlines)+"): pixel="+formatNum(currLine)+", wavelength="+formatNum(currWave)+" (sigma = "+formatNum(lsigma)+")", printCaller=False, tabLevel=1)
            #Increment nlines
            nlines+=1
            #If peak in resid np.array is <= 2*min_intensity_pct (default 1%) of peak of brightest line, break out of loop
            if (resid[xlo+5:xhi-4].max() <= maxPeak*min_intensity_pct*2):
                findLines = False

        if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
            print("Expanding search box...")
        #Expand search range out incrementally until entire image reached
        npass = 0
        #oldnlines = nlines-1
        while (xlo > 25 or xhi < len(oned)-26):
            findLines = True
            inloop = 0
            #Incrementally expand range by 50 pixels per pass
            xlo = int(max(min(reflines)-(250+npass*50), 25))
            xhi = int(min(max(reflines)+(250+npass*50), len(oned)-26))
            npass+=1
            #Within each pass, loop over current range until found all lines in area
            while (findLines and inloop < 25):
                #Refine wavelength scale
                if (nlines > oldnlines):
                    #Use helper method refineWavelengthScale
                    (success, scale, dummySize, dummyWave, dummyFlux) = self.refineWavelengthScale(npass, nlines, nonlinear, reflines, wlines, scale, min_wavelength, max_wavelength, dummySize, min_lines_nonlinear, coeffs)
                    if (not success):
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Unable to refine wavelength solution "+pass_name+fdu.getFullId())
                        self._log.writeLog(__name__, "Unable to refine wavelength solution "+pass_name+fdu.getFullId(), type=fatboyLog.WARNING)
                    #Add gaussians for each line in line list
                    dummyFlux = self.populateDummyFlux(masterFlux, masterWave, dummyWave, dummyFlux, scale, gaussWidth, wlines)
                    #Scale template
                    dummyFlux *= fluxScale
                oldnlines = nlines

                #Set up resid np.array = residuals of (oned - found lines) * obsFlag
                resid = (oned-obsSpec)*obsFlag
                #If peak in resid np.array is <= min_intensity_pct (default 0.5%) of peak of brightest line, break out of loop
                #continue to next pass in expanding range
                if (resid[xlo+5:xhi-4].max() <= maxPeak*min_intensity_pct):
                    findLines = False
                    break
                blref = np.where(resid[xlo:xhi+1] == np.max(resid[xlo+5:xhi-4]))[0][0]+xlo
                #Edge cases - ensure peak of line found
                if (blref-xlo < 10):
                    blref = np.where(resid[blref-5:blref+1] == np.max(resid[blref-5:blref+1]))[0][0]+blref-5
                if (xhi-blref < 10):
                    blref = np.where(resid[blref:blref+6] == np.max(resid[blref:blref+6]))[0][0]+blref
                if (xlo == 25 and blref < 75):
                    resid[:20] = 0
                elif (xhi == len(oned)-26 and blref > len(oned)-76):
                    resid[-20:] = 0
                elif (blref-xlo < 30):
                    resid[blref-50:blref-30] = 0
                elif (xhi-blref < 30):
                    resid[blref+30:blref+50] = 0
                refbox = 25
                searchbox = 25
                templines = np.array(reflines)
                #Find closest line in pixel space to this one to use for initial guesses
                refline = np.where(np.abs(templines-blref) == np.min(np.abs(templines-blref)))[0][0]
                #Find index of dummyWave closest to actual wavelength of ref line
                refIdx = np.where(np.abs(dummyWave-wlines[refline]) == np.min(np.abs(dummyWave-wlines[refline])))[0][0]
                #Guess at index offset between oned cut and dummyFlux cut
                xoffGuess = int(refIdx-reflines[refline])
                refCut = resid[blref-refbox:blref+refbox+1]
                if (nonlinear):
                    waveguess = polyFunction(coeffs, blref, dummyOrder)-polyFunction(coeffs, reflines[refline], dummyOrder)+dummyWave[refIdx]
                    guessIdx = np.where(np.abs(dummyWave-waveguess) == np.min(np.abs(dummyWave-waveguess)))[0][0]
                    xoffGuess = guessIdx-blref
                elif ((abs(reflines[refline]-blref) > 200 and nlines >= 8) or (abs(reflines[refline]-blref) > 100 and nlines >= 32)):
                    #Try 2nd order guess if > 200 pixels from closest matched line and at least 8 lines matched
                    p = np.zeros(3, dtype=np.float32)
                    p[1] = scale
                    lsq = leastsq(polyResiduals, p, args=(np.array(reflines), np.array(wlines), 2))
                    waveguess = polyFunction(lsq[0], blref, 2)-polyFunction(lsq[0], reflines[refline], 2)+dummyWave[refIdx]
                    #Find nearest line
                    guessIdx = np.where(np.abs(dummyWave-waveguess) == np.min(np.abs(dummyWave-waveguess)))[0][0]
                    xoffGuess = guessIdx-blref
                    if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                        print("2nd order XOFF guess", lsq[0], waveguess, guessIdx, xoffGuess)
                if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                    print("Line at ref pixel BLREF ", blref, "nearest line", reflines[refline], "wavelength=",wlines[refline])
                    print("\tguess at offset=", xoffGuess)

                #Rejection criteria 0-6 now use helper method
                (success, inloop, lsigma) = self.checkPrefitRejectionCriteria(fdu, blref, resid, reflines, wlines, obsFlag, inloop, refbox, searchbox, nlines, dummyWave, dummyFlux, min_threshold)
                if (success == False):
                    continue

                if (blref-searchbox+xoffGuess < 0):
                    #Too close to edge!  Blank out 3 pixels and try again
                    obsFlag[blref-1:blref+2] = 0
                    inloop+=1
                    continue

                #Cross-correlate
                dumCut = dummyFlux[blref-searchbox+xoffGuess:blref+searchbox+1+xoffGuess]
                n = min(len(refCut),len(dumCut))
                #Make sure refCut and dumCut are same length
                refCut = refCut[:n]
                dumCut = dumCut[:n]
                ccor = np.correlate(refCut, dumCut, mode='same')
                #if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                #  plt.plot(refCut, 'r')
                #  plt.plot(dumCut, 'g')
                #  plt.show()
                #  plt.plot(ccor)
                #  plt.show()
                #Fit cross correlation function with a Gaussian
                p = np.zeros(4, dtype=np.float64)
                p[0] = np.max(ccor)
                p[1] = np.where(ccor == np.max(ccor))[0][0]
                p[2] = gaussWidth
                p[3] = gpu_arraymedian(ccor)
                llo = max(0, int(p[1]-5))
                lhi = min(len(ccor), int(p[1]+6))
                try:
                    lsq = leastsq(gaussResiduals, p, args=(np.arange(lhi-llo, dtype=np.float64)+llo, ccor[llo:lhi]))
                except Exception as ex:
                    #Flag and continue
                    obsFlag[blref-1:blref+2] = 0
                    continue
                if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                    print("\tleast squares fit to ccor pixel value=",lsq[0][1],"guess param=",p[1])
                inloop += 1

                success = self.checkPostfitRejectionCriteria(fdu, lsq, obsFlag, blref, ccor)
                if (success == False):
                    continue

                mcor = lsq[0][1]
                #Centroided position in dummyFlux, dummyWave arrays
                currDummy = blref+xoffGuess-mcor+searchbox
                #Centroid line for subpixel accuracy
                #Square data to ensure bright line dominates fit
                refCut = resid[max(blref-10,0):blref+11]**2
                p = np.zeros(4, dtype=np.float64)
                p[0] = np.max(refCut)
                p[1] = 10
                p[2] = gaussWidth/math.sqrt(2)
                p[3] = gpu_arraymedian(refCut)
                try:
                    lsq = leastsq(gaussResiduals, p, args=(np.arange(len(refCut), dtype=np.float64), refCut))
                except Exception as ex:
                    #Flag and continue
                    obsFlag[blref-1:blref+2] = 0
                    continue
                currLine = blref+lsq[0][1]-10
                #Add line to obsSpec
                p = np.zeros(4)
                p[0] = math.sqrt(abs(lsq[0][0]))
                p[1] = currLine
                p[2] = abs(lsq[0][2]*math.sqrt(2))
                #Common sense check of paramaters
                if (p[0] > 1.5*np.max(resid[blref-5:blref+6]) or p[2] > 5*gaussWidth):
                    #If width or height seems weird, use actual peak vaule and gaussWidth from 3 brightest lines
                    p[0] = np.max(resid[blref-5:blref+6])
                    p[1] = blref
                    p[2] = gaussWidth
                obsSpec += gaussFunction(p, np.arange(len(obsSpec))+0.)
                if (int(currDummy-1) < 0 or int(currDummy+1) > len(dummyWave)):
                    #Out of range!
                    if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                        print("FAIL X - out of range")
                    continue
                #Get wavelength from masterWave np.array.  Use int(currDummy) as index
                #and find wavelength from line list closest to wavelength of dummyWave at this index.
                currWave =  masterWave[np.where(np.abs(masterWave-dummyWave[int(currDummy)]) == np.min(np.abs(masterWave-dummyWave[int(currDummy)])))][0]
                diff = abs(reflines[refline] - currLine)

                closestLinesIndices = np.argsort(np.abs(templines-blref))[:2]
                #scale from closest 2 lines
                slocal = (wlines[closestLinesIndices[1]]-wlines[closestLinesIndices[0]])/(reflines[closestLinesIndices[1]]-reflines[closestLinesIndices[0]])
                delta = (wlines[refline]-currWave)/slocal - (wlines[refline]-currWave)/scale

                success = self.checkFinalRejectionCriteria(fdu, mcor, refbox, diff, wlines, currWave, reflines, currLine, scale, delta)
                if (success == False):
                    obsFlag[blref-1:blref+2] = 0
                    continue

                #Reset inloop np.array
                inloop = 0
                #Append this line's pixel centroid to reflines and wavelength to wlines and its parameters to lineParams.
                reflines.append(currLine)
                wlines.append(currWave)
                lineParams.append(p)
                print("\tLine found ("+str(nlines)+"): pixel="+formatNum(currLine)+", wavelength="+formatNum(currWave)+" (sigma = "+formatNum(lsigma)+")")
                self._log.writeLog(__name__, "Line ("+str(nlines)+"): pixel="+formatNum(currLine)+", wavelength="+formatNum(currWave)+" (sigma = "+formatNum(lsigma)+")", printCaller=False, tabLevel=1)
                #Increment nlines
                nlines+=1
                #If peak in resid np.array is <= min_intensity_pct (default 0.5%) of peak of brightest line, break out of loop
                if (resid[xlo+5:xhi-4].max() <= maxPeak*min_intensity_pct):
                    findLines = False

        #Fit polynomial to find wavelength solution
        #Convert lists to arrays
        reflines = np.array(reflines)
        wlines = np.array(wlines)
        lineParams = np.array(lineParams)
        #Throw out flagged lines to not use in fit
        flags = np.zeros(len(wlines))
        for i in range(len(wlines)):
            b = np.where(masterWave == wlines[i])
            #0 = use for fit, nonzero = don't use for fit
            flags[i] = masterFlag[b[0][0]]
        if ((flags == 0).sum() > 3):
            nflagged = (flags != 0).sum()
            print("\tThrowing out "+str(nflagged)+" flagged lines.")
            self._log.writeLog(__name__, "Throwing out "+str(nflagged)+" flagged lines.", printCaller=False, tabLevel=1)
            #good = lines to use in fit, subscript arrays
            good = (flags == 0)
            reflines = reflines[good]
            wlines = wlines[good]
            lineParams = lineParams[good]
        else:
            print("\tWarning: Could not throw out flagged lines because not enough lines would remain to perform fit.")
            self._log.writeLog(__name__, "Could not throw out flagged lines because not enough lines would remain to perform fit.", type=fatboyLog.WARNING, printCaller=False, tabLevel=1)

        #Fit polynomial of order fit_order to lines
        p = np.zeros(fit_order+1, dtype=np.float32)
        p[1] = scale
        if (len(reflines) <= fit_order):
            print("\tWarning: Only found "+str(len(reflines))+" lines.  Using fit order = 1.")
            self._log.writeLog(__name__, "Only found "+str(len(reflines))+" lines.  Using fit order = 1.", type=fatboyLog.WARNING, printCaller=False, tabLevel=1)
            fit_order = 1
            p = p[:2]
        #wavelength_fit_function: lsq[0] is always the power series; lsq[1] the native coefficients if not polynomial
        fitFunction = str(self.getOption("wavelength_fit_function", fdu.getTag())).lower()
        if (fitFunction not in ["polynomial", "legendre", "chebyshev"]):
            fitFunction = "polynomial"
        lsq = self.fitWavelengthFunction(reflines, wlines, fit_order, p, fitFunction, len(oned))
        #Calculate residuals
        residLines = polyFunction(lsq[0], reflines, fit_order)-wlines
        print("\t\tFound "+str(len(reflines))+" datapoints.  Fit: "+formatList(lsq[0]))
        print("\t\tData - fit mean: "+formatNum(residLines.mean())+"\tsigma: "+formatNum(residLines.std()))
        self._log.writeLog(__name__, "Found "+str(len(reflines))+" datapoints.  Fit: "+formatList(lsq[0]), printCaller=False, tabLevel=2)
        self._log.writeLog(__name__, "Data - fit mean: "+formatNum(residLines.mean())+"\tsigma: "+formatNum(residLines.std()), printCaller=False, tabLevel=2)

        #Every matched line (before sigma clipping), for the per-line offsets in measured_lines
        allReflines = np.array(reflines)
        allWlines = np.array(wlines)
        #Throw away outliers starting at 2 sigma significance
        sigThresh = 2
        niter = 0
        norig = len(reflines)
        bad = np.where(np.abs(residLines-residLines.mean())/residLines.std() > sigThresh)
        print("\t\tPerforming iterative sigma clipping to throw away outliers...")
        self._log.writeLog(__name__, "Performing iterative sigma clipping to throw away outliers...", printCaller=False, tabLevel=2)
        #Iterative sigma clipping
        while (len(bad[0]) > 0):
            niter += 1
            good = np.where(np.abs(residLines-residLines.mean())/residLines.std() <= sigThresh)
            if (len(good[0]) < fit_order):
                break
            reflines = reflines[good]
            wlines = wlines[good]
            lineParams = lineParams[good]
            #Refit, use last actual fit coordinates as input guess
            p = lsq[0]
            try:
                lastLsq = lsq
                lsq = self.fitWavelengthFunction(reflines, wlines, fit_order, p, fitFunction, len(oned))
            except Exception as ex:
                lsq = lastLsq
                break
            #Calculate residuals
            residLines = polyFunction(lsq[0], reflines, fit_order)-wlines
            if (niter > 2):
                #Gradually increase sigma threshold
                sigThresh += 0.2
            bad = np.where(np.abs(residLines-residLines.mean())/residLines.std() > sigThresh)
        print("\t\tAfter "+str(niter)+" passes, kept "+str(len(reflines))+" of "+str(norig)+" datapoints.  Fit: "+formatList(lsq[0]))
        print("\t\tData - fit mean: "+formatNum(residLines.mean())+"\tsigma: "+formatNum(residLines.std()))
        self._log.writeLog(__name__, "After "+str(niter)+" passes, kept "+str(len(reflines))+" of "+str(norig)+" datapoints.  Fit: "+formatList(lsq[0]), printCaller=False, tabLevel=2)
        self._log.writeLog(__name__, "Data - fit mean: "+formatNum(residLines.mean())+"\tsigma: "+formatNum(residLines.std()), printCaller=False, tabLevel=2)
        return {"reflines": reflines, "wlines": wlines, "lineParams": lineParams, "coeffs": lsq[0], "native": lsq[1], "fit_order": fit_order, "residLines": residLines, "norig": norig, "obsSpec": obsSpec, "gaussWidth": gaussWidth, "fluxScale": fluxScale, "scale": scale, "allReflines": allReflines, "allWlines": allWlines}
    #end solveFromMatch

    #Fit the wavelength solution of order fit_order to (x, wavelength) with wavelength_fit_function.  polynomial =
    #the original least squares fit; legendre / chebyshev = a linear least squares fit in that basis over
    #[0, npix-1].  Returns a tuple whose element 0 is the equivalent power series (PCOEFF convention) and element 1
    #the (function, native coefficients) or None for a polynomial.
    def fitWavelengthFunction(self, x, w, fit_order, p, fitFunction, npix):
        if (fitFunction == "polynomial"):
            lsq = leastsq(polyResiduals, p, args=(x, w, fit_order))
            return (lsq[0], None)
        from numpy.polynomial import Legendre, Chebyshev, Polynomial
        basis = Legendre
        if (fitFunction == "chebyshev"):
            basis = Chebyshev
        series = basis.fit(np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64), fit_order, domain=[0, npix-1])
        power = series.convert(kind=Polynomial).coef
        if (len(power) < fit_order+1):
            power = np.append(power, np.zeros(fit_order+1-len(power)))
        return (power, (fitFunction, series.coef.copy()))
    #end fitWavelengthFunction

    #Measure the relative intensities of the line-list lines in a calibrated 1-d cut: the peak of the cut within
    #+/-2 px of each line's position, put on the line list's scale by the median measured/list ratio of the lines used
    #in the fit (lines closer than 2 line widths share their peak in proportion to the list intensities).  Lines
    #that are not in the data come out near 0.  Returns {index in masterWave: intensity}.
    def measureLineIntensities(self, oned, coeffs, order, masterWave, masterFlux, wlines, gaussWidth):
        npix = len(oned)
        xs = np.arange(npix, dtype=np.float64)
        lam = polyFunction(coeffs, xs, order)
        if (lam[-1] < lam[0]):
            lam = lam[::-1]
            xs = xs[::-1]
        if (np.any(np.diff(lam) <= 0)):
            #not monotonic - don't trust it
            return dict()
        y = np.asarray(oned, dtype=np.float64)
        nz = np.where(y != 0)[0]
        if (len(nz) < 100):
            return dict()
        #stay clear of the zeroed and filtered ends of the cut
        (plo, phi) = (nz.min()+20, nz.max()-20)
        idx = [i for i in range(len(masterWave)) if lam[0] < masterWave[i] < lam[-1] and masterFlux[i] > 0]
        peaks = dict()
        for i in idx:
            x = np.interp(masterWave[i], lam, xs)
            if (x < plo or x > phi):
                continue
            k = int(round(x))
            peaks[i] = max(float(y[k-2:k+3].max()), 0.0)
        if (len(peaks) == 0):
            return dict()
        #share the peak of lines closer than 2 line widths
        disp = abs(lam[-1]-lam[0])/npix
        keys = sorted(peaks, key=lambda i: masterWave[i])
        groups = [[keys[0]]]
        for i in keys[1:]:
            if (masterWave[i]-masterWave[groups[-1][-1]] < 2*gaussWidth*disp):
                groups[-1].append(i)
            else:
                groups.append([i])
        for g in groups:
            if (len(g) > 1):
                pk = max(peaks[i] for i in g)
                tot = sum(masterFlux[i] for i in g)
                for i in g:
                    peaks[i] = pk*masterFlux[i]/tot
        #scale to the line list using the lines that were fit
        fitted = [i for i in peaks if peaks[i] > 0 and np.min(np.abs(np.asarray(wlines)-masterWave[i])) < 1.e-6]
        if (len(fitted) < 3):
            return dict()
        k = np.median([masterFlux[i]/peaks[i] for i in fitted])
        return dict((i, peaks[i]*k) for i in peaks)
    #end measureLineIntensities

    #Line-list intensities learned from the calibrated slitlets: the median measured intensity of each line that was
    #measured in at least one slitlet, the list intensity otherwise.  measures = {index: [(j, seg, value), ...]}.
    def learnedLineFlux(self, masterFlux, measures):
        flux = np.array(masterFlux, dtype=np.float64)
        for i in measures:
            if (len(measures[i]) > 0):
                flux[i] = max(np.median([m[2] for m in measures[i]]), 0.0)
        return flux
    #end learnedLineFlux

    #Offsets of the matched lines from a solution: the solution's wavelength at each line's pixel minus the line-list
    #wavelength, in wavelength units and pixels (divided by the local dispersion), for every line matched before sigma
    #clipping.  A line whose offset has the same sign and size in every slitlet has a wrong wavelength in the list (or is
    #an unresolved blend).  Returns {index in masterWave: (offset, offset in px)}.
    def measureLineOffsets(self, coeffs, order, reflines, wlines, masterWave):
        out = dict()
        x = np.asarray(reflines, dtype=np.float64)
        w = np.asarray(wlines, dtype=np.float64)
        if (len(x) == 0):
            return out
        disp = np.zeros(len(x))
        for i in range(1, order+1):
            disp += i*coeffs[i]*x**(i-1)
        off = polyFunction(coeffs, x, order)-w
        for k in range(len(x)):
            b = np.where(masterWave == w[k])[0]
            if (len(b) == 0 or disp[k] == 0):
                continue
            out[int(b[0])] = (float(off[k]), float(off[k]/abs(disp[k])))
        return out
    #end measureLineOffsets

    #How convincingly a linear solution lam0 + sc*x matches the peaks (pixel positions) with line-list lines.  From
    #the peaks' side: n of N peaks within tol px of a line, against the chance p that a random position is (p = the
    #fraction of the range within tol px of some line, high for a dense list): z = (n - N p)/sqrt(N p (1-p)).  For a
    #sparse list (fewer lines in range than peaks) the same from the lines' side.  Returns (matches, z).
    def lineMatchSignificance(self, peaks, lam0, sc, lines, tol=1.5):
        lam = np.sort(lam0+sc*np.asarray(peaks, dtype=np.float64))
        n = len(lam)
        if (n < 2 or lam[-1] <= lam[0]):
            return (0, 0.0)
        width = tol*abs(sc)
        (wlo, whi) = (lam[0], lam[-1])
        inr = lines[(lines > wlo) & (lines < whi)]

        #number of points in a that are within width of a point in (sorted) b, and the fraction of [wlo, whi]
        #within width of a point in b
        def matched(a, b):
            if (len(b) == 0):
                return (0, 0.0)
            j = np.searchsorted(b, a)
            dist = np.full(len(a), np.inf)
            for off in (-1, 0):
                jj = np.clip(j+off, 0, len(b)-1)
                dist = np.minimum(dist, np.abs(b[jj]-a))
            covered = 0.0
            last = wlo
            for x in b:
                lo = max(x-width, last)
                hi = min(x+width, whi)
                if (hi > lo):
                    covered += hi-lo
                    last = hi
            return (int((dist < width).sum()), covered/(whi-wlo))

        def zscore(k, N, p):
            p = min(max(p, 1.e-3), 0.999)
            return (k-N*p)/math.sqrt(N*p*(1-p))
        (k, p) = matched(lam, lines)
        z = zscore(k, n, p)
        if (len(inr) >= 3 and len(inr) < n):
            (k2, p2) = matched(inr, lam)
            z2 = zscore(k2, len(inr), p2)
            if (z2 > z):
                return (k2, z2)
        return (k, z)
    #end lineMatchSignificance

    #Score a linear candidate lam0 + sc*x with lineMatchSignificance at a tight (1.5 px) and a loose (4 px) tolerance,
    #keeping the more significant: the loose one allows for curvature across the cut (a linear guess is off by several
    #px at the ends of a strongly nonlinear cut), and the chance probability grows with the tolerance, so no free
    #parameters are fit to chance coincidences.  Returns (matches, z).
    def scoreLinearCandidate(self, peaks, lam0, sc, lines):
        best = (0, -np.inf)
        for tol in (1.5, 4.0):
            (nmatch, z) = self.lineMatchSignificance(peaks, lam0, sc, lines, tol=tol)
            if (z > best[1]):
                best = (nmatch, z)
        return best
    #end scoreLinearCandidate

    #Emission peaks in a 1-d cut above 5 sigma (MAD) of the cut, centroided with a 3-point parabola, at least 3 px
    #apart; the nmax brightest, sorted by position.  Returns (positions, heights).
    def findCutPeaks(self, oned, nmax=30):
        y = np.asarray(oned, dtype=np.float64)
        nz = y[y != 0]
        if (len(nz) < 50):
            return (np.array([]), np.array([]))
        noise = 1.4826*np.median(np.abs(nz-np.median(nz)))
        if (noise <= 0):
            noise = nz.std()
        cand = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 5*noise))[0]+1
        cand = cand[np.argsort(y[cand])[::-1]]
        keep = []
        for c in cand:
            if (all(abs(c-k) >= 3 for k in keep)):
                keep.append(c)
            if (len(keep) >= nmax):
                break
        keep = np.sort(np.array(keep, dtype=int))
        if (len(keep) == 0):
            return (np.array([]), np.array([]))
        (a, b, c) = (y[keep-1], y[keep], y[keep+1])
        den = a-2*b+c
        shift = np.where(den != 0, 0.5*(a-c)/np.where(den != 0, den, 1), 0)
        return (keep+np.clip(shift, -0.5, 0.5), b)
    #end findCutPeaks

    #Guess the wavelength range of this 1-d cut from an already calibrated slitlet/segment: cross-correlate the
    #two cuts to find the pixel shift between them and map the neighbor's solution across.  Only calibrated cuts whose
    #wavelength range overlaps at least half of this cut's configured range are used (MIRADAS: each slitlet is a
    #different order with different lines).  Returns a guess dict or None.
    def neighborWavelengthGuess(self, oned, solvedCuts, j, seg, window=None):
        best = None
        a = np.asarray(oned, dtype=np.float64)
        a = a-np.median(a)
        na = math.sqrt(np.sum(a*a))
        if (na == 0):
            return None
        npix = len(a)
        for (sj, sseg, scut, scoeffs, sorder) in sorted(solvedCuts, key=lambda t: (abs(t[0]-j), abs(t[1]-seg))):
            if (sj == j and sseg == seg):
                continue
            b = np.asarray(scut, dtype=np.float64)
            if (len(b) != npix):
                continue
            if (window is not None):
                lam = polyFunction(scoeffs, np.array([0, npix-1], dtype=np.float64), sorder)
                overlap = min(max(lam), window[1])-max(min(lam), window[0])
                if (overlap < 0.5*min(max(lam)-min(lam), window[1]-window[0])):
                    continue
            b = b-np.median(b)
            nb = math.sqrt(np.sum(b*b))
            if (nb == 0):
                continue
            ccor = np.correlate(a, b, mode='full')/(na*nb)
            k = int(np.argmax(ccor))
            if (best is None or ccor[k] > best[0]):
                best = (ccor[k], k-(npix-1), scoeffs, sorder, sj, sseg)
        if (best is None or best[0] < 0.3):
            return None
        (cmax, lag, scoeffs, sorder, sj, sseg) = best
        #feature at pixel x here sits at x-lag in the calibrated cut: the neighbor's polynomial, shifted
        xs = np.linspace(0, npix-1, 9)
        poly = np.polyfit(xs, polyFunction(scoeffs, xs-lag, sorder), min(sorder, 3))[::-1]
        label = "calibrated slitlet "+str(sj+1)+" (shift "+str(lag)+" px, correlation "+formatNum(cmax)+")"
        return {"poly": poly, "label": label, "pad": 0.03}
    #end neighborWavelengthGuess

    #Predict this slitlet's solution from the trend of the calibrated slitlets with the same segment index: the
    #wavelength at 9 pixels along the cut is fit against slitlet index (robust line, or parabola with 5+ slitlets,
    #using the 6 nearest) and the prediction refit with a cubic.  Works for orders (MIRADAS: wavelengths change
    #smoothly from order to order) and for slitlets that share a range.  Needs 3 calibrated slitlets.
    def trendWavelengthGuess(self, j, seg, npix, solvedCuts):
        same = [s for s in solvedCuts if s[1] == seg and s[0] != j and len(s[2]) == npix]
        if (len(same) < 3):
            return None
        same = sorted(same, key=lambda s: abs(s[0]-j))[:6]
        xs = np.linspace(0, npix-1, 9)
        jj = np.array([s[0] for s in same], dtype=np.float64)
        lams = np.array([polyFunction(s[3], xs, s[4]) for s in same])
        deg = 1
        if (len(same) >= 5):
            deg = 2
        pred = np.zeros(len(xs))
        spread = 0.0
        for k in range(len(xs)):
            use = np.ones(len(jj), dtype=bool)
            for it in range(2):
                c = np.polyfit(jj[use], lams[use,k], deg)
                r = lams[:,k]-np.polyval(c, jj)
                mad = 1.4826*np.median(np.abs(r[use]))
                if (mad == 0 or use.sum() <= deg+2):
                    break
                use = np.abs(r) < 3*mad
                if (use.sum() < deg+2):
                    use = np.ones(len(jj), dtype=bool)
                    break
            pred[k] = np.polyval(c, j)
            spread = max(spread, 1.4826*np.median(np.abs(r)))
        c3 = np.polyfit(xs, pred, 3)[::-1]
        deriv = c3[1]+2*c3[2]*xs+3*c3[3]*xs**2
        if (np.any(deriv == 0) or np.any(np.sign(deriv) != np.sign(deriv[0]))):
            return None
        label = "trend of calibrated slitlets "+",".join(str(int(s)+1) for s in sorted(jj))+" (scatter "+formatNum(spread)+")"
        return {"poly": c3, "label": label, "pad": 0.03}
    #end trendWavelengthGuess

    #Intensity-free pattern match: for triplets of neighboring bright peaks in the cut, the ratio of their spacings
    #is independent of the wavelength scale, so each triplet is compared with all triplets of line-list lines spanning
    #wavelength_scale_guess times wavecal_blind_scale_range.  Every match votes for a (scale, central wavelength); the
    #best vote peaks are verified with scoreLinearCandidate.  Linear, so run on the central half of the cut first.
    #Works well for sparse and moderately dense lists; for very dense lists (OH, ThAr) triplet ratios are not
    #distinctive enough and the vote peak can be chance.  Returns up to 3 guess dicts, most significant first, or None.
    def patternWavelengthGuess(self, oned, masterWave, masterFlux, scaleGuess, fdu, label=""):
        try:
            (rlo, rhi) = [float(v) for v in str(self.getOption("wavecal_blind_scale_range", fdu.getTag())).split(",")]
        except Exception:
            (rlo, rhi) = (0.5, 2.0)
        (peaks, heights) = self.findCutPeaks(oned, 25)
        if (len(peaks) < 5):
            return None
        sign = 1.0 if (scaleGuess > 0) else -1.0
        #work with positions increasing along wavelength
        xp = np.sort(sign*peaks)
        lines = np.unique(np.asarray(masterWave, dtype=np.float64)[np.asarray(masterFlux) > 0])
        if (len(lines) < 5):
            return None
        if (len(lines) > 2000):
            lines = np.sort(np.asarray(masterWave)[np.argsort(np.asarray(masterFlux))[::-1][:2000]])
        (smin, smax) = (rlo*abs(scaleGuess), rhi*abs(scaleGuess))
        xref = np.median(xp)
        votes = []
        n = len(xp)
        for i in range(n-2):
            for jx in range(i+1, min(i+4, n-1)):
                for kx in range(jx+1, min(jx+4, n)):
                    s = xp[kx]-xp[i]
                    if (s < 10):
                        continue
                    r = (xp[jx]-xp[i])/s
                    clo = np.searchsorted(lines, lines+s*smin)
                    chi = np.searchsorted(lines, lines+s*smax)
                    cnt = chi-clo
                    if (cnt.sum() == 0):
                        continue
                    A = np.repeat(np.arange(len(lines)), cnt)
                    C = np.concatenate([np.arange(clo[q], chi[q]) for q in np.where(cnt > 0)[0]])
                    span = lines[C]-lines[A]
                    target = lines[A]+r*span
                    tol = 1.5/s*span
                    ib = np.clip(np.searchsorted(lines, target), 1, len(lines)-1)
                    d = np.minimum(np.abs(lines[ib]-target), np.abs(lines[ib-1]-target))
                    ok = d < tol
                    if (ok.sum() == 0):
                        continue
                    sc = span[ok]/s
                    lref = lines[A[ok]]+sc*(xref-xp[i])
                    votes.append(np.column_stack((np.log(sc), lref, sc)))
        if (len(votes) == 0):
            return None
        votes = np.concatenate(votes)
        #2-d histogram: 1% in scale, 6 px in central wavelength
        lsb = 0.01
        wb = 6*abs(scaleGuess)
        ki = np.floor((votes[:,0]-np.log(smin))/lsb).astype(np.int64)
        kj = np.floor((votes[:,1]-votes[:,1].min())/wb).astype(np.int64)
        key = ki*(kj.max()+2)+kj
        (ukeys, counts) = np.unique(key, return_counts=True)
        verified = []
        for uk in ukeys[np.argsort(counts)[::-1][:10]]:
            sel = (key == uk)
            sc = np.median(votes[sel,2])
            lref = np.median(votes[sel,1])
            lam0 = lref-sc*xref
            (nmatch, z) = self.scoreLinearCandidate(xp, lam0, sc, lines)
            if (nmatch >= 3 and z >= 4 and all(abs(sc-v[2]) > 0.01*sc or abs(lam0-v[3]) > 5*sc for v in verified)):
                verified.append((z, nmatch, sc, lam0))
        if (len(verified) == 0):
            print("wavelengthCalibrateProcess::patternWavelengthGuess> No convincing solution"+label)
            self._log.writeLog(__name__, "No convincing pattern-match solution"+label)
            return None
        #the most significant few; the full match and fit decide.  Back to pixels: lam = lam0+sc*(sign*x)
        guesses = []
        for (z, nmatch, sc, lam0) in sorted(verified, key=lambda v: -v[0])[:3]:
            lamEnds = lam0+sc*sign*np.array([0, len(oned)-1], dtype=np.float64)
            glabel = "pattern match ("+str(nmatch)+" matches, significance "+formatNum(z)+")"+label
            guesses.append({"lamLo": lamEnds.min(), "lamHi": lamEnds.max(), "scale": sign*sc, "label": glabel, "pad": 0.15})
        return guesses
    #end patternWavelengthGuess

    #Line-identification vote (wavecalVote.voteSolutions): intensity-free starting solutions from how the cut's peaks line
    #up with line-list lines, searched over wavecal_vote_scale_range times the guessed dispersion, with the middle of the
    #cut inside min/max_wavelength.  A solution is used only if its matches are improbable by chance after the look-elsewhere
    #correction (significance >= wavecal_vote_min_significance).  Returns up to 3 polynomial guesses carrying the identified
    #lines (tryWavelengthGuess starts from them instead of the template's 3 brightest lines), or None.
    def voteWavelengthGuess(self, oned, masterWave, masterFlux, scaleGuess, configGuess, fit_order, fdu, label=""):
        from superFATBOY import wavecalVote
        try:
            (rlo, rhi) = [float(v) for v in str(self.getOption("wavecal_vote_scale_range", fdu.getTag())).split(",")]
        except Exception:
            (rlo, rhi) = (1/3.0, 3.0)
        minSig = float(self.getOption("wavecal_vote_min_significance", fdu.getTag()))
        (min_wavelength, max_wavelength, scale, nonlinear, coeffs) = configGuess
        npix = len(oned)
        shape = None
        if (nonlinear and len(coeffs) > 2):
            #mean dispersion of the configured polynomial; its shape straightens the cut
            scale = (polyFunction(coeffs, float(npix-1), len(coeffs)-1)-polyFunction(coeffs, 0.0, len(coeffs)-1))/float(npix-1)
            if (str(self.getOption("wavecal_vote_use_guess_shape", fdu.getTag())).lower() == "yes"):
                shape = list(coeffs[1:])
        if (scale == 0):
            scale = scaleGuess
        lines = np.asarray(masterWave, dtype=np.float64)[np.asarray(masterFlux) > 0]
        sols = wavecalVote.voteSolutions(oned, lines, scale, window=(min_wavelength, max_wavelength), shape=shape, scaleRange=(rlo, rhi), maxOrder=max(1, min(int(fit_order), 3)))
        good = [r for r in sols if r["significance"] >= minSig]
        if (len(sols) > 0):
            best = sols[0]
            msg = "Line vote"+label+": best solution matches "+str(best["nmatched"])+" of "+str(best["npeaks"])+" peaks within "+str(best["tol"])+" px (chance "+formatNum(best["chance"])+" per peak), significance "+formatNum(best["significance"])
            print("wavelengthCalibrateProcess::voteWavelengthGuess> "+msg)
            self._log.writeLog(__name__, msg)
        if (len(good) == 0):
            print("wavelengthCalibrateProcess::voteWavelengthGuess> No significant solution (need "+formatNum(minSig)+")"+label)
            self._log.writeLog(__name__, "No significant line-vote solution (need "+formatNum(minSig)+")"+label)
            return None
        guesses = []
        for r in good[:3]:
            glabel = "line vote ("+str(r["nmatched"])+" of "+str(r["npeaks"])+" peaks, significance "+formatNum(r["significance"])+")"+label
            guesses.append({"poly": np.asarray(r["coeffs"], dtype=np.float64), "ids": r["ids"], "label": glabel, "pad": 0.03})
        return guesses
    #end voteWavelengthGuess

    #Build the template for one guess, match the 3 brightest lines and, if they match, find the other lines and
    #fit (solveFromMatch).  guess: {"config": (min_wavelength, max_wavelength, scale, nonlinear, coeffs)}, a linear
    #{"lamLo", "lamHi", "scale"} or a polynomial {"poly": power coefficients}, plus "pad" (fraction of the range added
    #at each end), "label" and optionally "flux" (line intensities to use instead of the list's).  ctx holds the cut,
    #its bright lines and the fit settings.  Returns a candidate (the solveFromMatch dict plus the guess, template
    #settings and QA) or None.
    def tryWavelengthGuess(self, guess, ctx):
        fdu = ctx["fdu"]
        oned = ctx["oned"]
        npix = len(oned)
        flux = guess.get("flux", ctx["masterFlux"])
        if ("config" in guess):
            (min_wavelength, max_wavelength, scale, nonlinear, coeffs) = guess["config"]
            coeffs = list(coeffs)
        elif ("poly" in guess):
            c = np.asarray(guess["poly"], dtype=np.float64)
            lamEnds = polyFunction(c, np.array([0, npix-1], dtype=np.float64), len(c)-1)
            pad = guess.get("pad", 0.05)*abs(lamEnds[1]-lamEnds[0])
            scale = 0.0
            mid = (npix-1)/2.0
            for i in range(1, len(c)):
                scale += i*c[i]*mid**(i-1)
            nonlinear = True
            coeffs = [0]+list(c[1:])
            if (scale > 0):
                min_wavelength = c[0]-pad
                max_wavelength = lamEnds[1]+pad
            else:
                max_wavelength = c[0]+pad
                min_wavelength = lamEnds[1]-pad
        else:
            pad = guess.get("pad", 0.05)*(guess["lamHi"]-guess["lamLo"])
            min_wavelength = guess["lamLo"]-pad
            max_wavelength = guess["lamHi"]+pad
            scale = guess["scale"]
            nonlinear = False
            coeffs = []
        if (scale == 0 or max_wavelength <= min_wavelength):
            return None
        label = guess["label"]
        print("wavelengthCalibrateProcess::tryWavelengthGuess> Trying"+ctx["pass_name"]+fdu.getFullId()+" with "+label+": "+formatNum(min_wavelength, 1)+"-"+formatNum(max_wavelength, 1)+", scale "+formatNum(scale))
        self._log.writeLog(__name__, "Trying"+ctx["pass_name"]+fdu.getFullId()+" with "+label+": "+formatNum(min_wavelength, 1)+"-"+formatNum(max_wavelength, 1)+", scale "+formatNum(scale))
        (dummySize, dummyFlux, dummyWave, dummyOrder) = self.buildDummySpectrum(min_wavelength, max_wavelength, scale, nonlinear, coeffs, flux, ctx["masterWave"], ctx["gaussWidth"])
        if (len(dummyFlux) <= 200 or dummyFlux[100:-100].max() == 0):
            return None
        fluxScale = oned[100:-100].max()/dummyFlux[100:-100].max()
        dummyFlux *= fluxScale
        dummyFlux[dummyFlux == 0] = 1.e-6
        dummyFlux[np.where(dummyFlux < -100)] = 1.e-6
        matchedWaves = None
        seeded = None
        if ("ids" in guess):
            #The guess identified lines itself (vote): start from the 3 brightest of them, no template intensities
            seeded = self.seedFromIdentifiedLines(guess["ids"], ctx, dummyWave, dummyFlux)
        if (seeded is not None):
            (currLines, dumPeak, idx, matchedWaves) = seeded
        else:
            (dlines, dpeak, dwave) = self.findTemplateLines(dummyFlux, dummyWave, ctx["masterWave"], ctx["n_brightest_lines"], ctx["gaussWidth"])
            if (len(dlines) < 3):
                return None
            (success, currLines, dumPeak, idx) = self.match3BrightestLines(coeffs, dlines, dpeak, dwave, dummyFlux, dummyOrder, dummyWave, fdu, oned, nonlinear, scale, usePlot, ctx["wccentroids"], ctx["wclines"])
            if (not success):
                return None
        cand = self.solveFromMatch(fdu, oned, currLines, dumPeak, idx, ctx["wclines"], ctx["wccentroids"], ctx["lineParams"], ctx["lineWidths"], ctx["linePeaks"], dummySize, dummyFlux, dummyWave, dummyOrder, fluxScale, ctx["masterWave"], flux, ctx["masterFlag"], ctx["gaussWidth"], scale, nonlinear, coeffs, min_wavelength, max_wavelength, ctx["min_lines_nonlinear"], ctx["min_threshold"], ctx["min_intensity_pct"], ctx["use_tolerance"], ctx["shift_tol"], ctx["fit_order"], ctx["pass_name"], matchedWaves)
        (rmsWave, rmsPix, quality, coverage) = self.wavecalQuality(cand["coeffs"], cand["fit_order"], cand["reflines"], cand["residLines"], npix, fdu)
        if ("config" in guess):
            #what primaryRejection needs to judge the configured guess (wavecal_vote_guess_gate)
            cand.update({"guessScale": scale, "nx": npix, "fdu": fdu})
        cand.update({"label": label, "min_wavelength": min_wavelength, "max_wavelength": max_wavelength, "nonlinear": nonlinear, "coeffsGuess": coeffs, "dummySize": dummySize, "dummyOrder": dummyOrder, "masterFlux": flux, "rmsWave": rmsWave, "rmsPix": rmsPix, "quality": quality, "coverage": coverage})
        print("wavelengthCalibrateProcess::tryWavelengthGuess> Solution from "+label+": RMS "+formatNum(rmsPix)+" px ("+quality+"), "+str(len(cand["reflines"]))+" lines")
        self._log.writeLog(__name__, "Solution"+ctx["pass_name"]+fdu.getFullId()+" from "+label+": RMS "+formatNum(rmsPix)+" px ("+quality+"), "+str(len(cand["reflines"]))+" lines")
        return cand
    #end tryWavelengthGuess

    #Start the match from lines a guess has already identified (ids = (pixels, wavelengths), from the vote): the 3
    #brightest bright data lines (findDataLines) that lie within 1.5 px of an identified peak, in pixel order, with
    #their template pixels and wavelengths.  Returns (currLines, dumPeak, idx, wavelengths) or None.
    def seedFromIdentifiedLines(self, ids, ctx, dummyWave, dummyFlux):
        (xs, lams) = (np.asarray(ids[0], dtype=np.float64), np.asarray(ids[1], dtype=np.float64))
        if (len(xs) < 3):
            return None
        wcc = np.asarray(ctx["wccentroids"], dtype=np.float64)
        sel = []
        waves = []
        for i in range(len(wcc)):
            k = int(np.argmin(np.abs(xs-wcc[i])))
            if (abs(xs[k]-wcc[i]) < 1.5 and lams[k] not in waves):
                sel.append(i)
                waves.append(lams[k])
            if (len(sel) == 3):
                break
        if (len(sel) < 3):
            return None
        order = np.argsort(wcc[sel])
        idx = np.array(sel)[order]
        waves = [waves[k] for k in order]
        dw = np.asarray(dummyWave, dtype=np.float64)
        if (min(waves) < dw.min() or max(waves) > dw.max()):
            return None
        currLines = [int(np.argmin(np.abs(dw-w))) for w in waves]
        dumPeak = float(sum(dummyFlux[c] for c in currLines))
        #solveFromMatch rescales the template by (data peaks / template peaks): leave it alone when the list's
        #intensities put almost nothing at these lines
        dataPeak = float(np.sum(np.asarray(ctx["linePeaks"])[idx]))
        if (dumPeak < 0.05*dataPeak):
            dumPeak = dataPeak
        return (currLines, dumPeak, idx, waves)
    #end seedFromIdentifiedLines

    #Guesses for a slitlet whose 3 brightest lines did not match, or whose solution is poor (see wavecal_fallback),
    #in the order given.  Each guess uses the line intensities measured in the calibrated slitlets (learnedFlux) when
    #there are any.  Yields candidates from tryWavelengthGuess.
    def fallbackCandidates(self, ctx, methods, j, seg, solvedCuts, configGuess, learnedFlux, scaleGuess):
        oned = ctx["oned"]
        npix = len(oned)
        fdu = ctx["fdu"]
        window = (configGuess[0], configGuess[1])
        for method in methods:
            guesses = []
            if (method == "learned"):
                if (learnedFlux is not None):
                    guesses.append({"config": configGuess, "flux": learnedFlux, "label": "the configured guess and line intensities measured in the calibrated slitlets"})
            elif (method == "neighbor"):
                if (len(solvedCuts) > 0):
                    guesses.append(self.neighborWavelengthGuess(oned, solvedCuts, j, seg, window))
            elif (method == "trend"):
                guesses.append(self.trendWavelengthGuess(j, seg, npix, solvedCuts))
            elif (method == "guess"):
                guesses.append({"config": configGuess, "label": "the configured guess"})
            elif (method == "vote"):
                g = self.voteWavelengthGuess(oned, ctx["masterWave"], ctx["masterFlux"], scaleGuess, configGuess, ctx["fit_order"], fdu)
                if (g is not None):
                    guesses.extend(g)
            elif (method == "pattern" or method == "blind"):
                #central half first: a linear solution describes it well even when the dispersion is strongly
                #nonlinear across the whole cut; then the whole cut
                flux = ctx["masterFlux"] if learnedFlux is None else learnedFlux
                (c0, c1) = (npix//4, npix-npix//4)
                for (lo, hi, what) in ((c0, c1, " on the central half"), (0, npix, "")):
                    if (method == "pattern"):
                        g = self.patternWavelengthGuess(oned[lo:hi], ctx["masterWave"], flux, scaleGuess, fdu, what)
                    else:
                        g = self.blindWavelengthSearch(oned[lo:hi], ctx["masterWave"], flux, scaleGuess, ctx["gaussWidth"], fdu, what)
                    if (g is not None):
                        #ranges refer to the sub-cut: shift to the whole cut
                        for gg in g:
                            lam0 = (gg["lamLo"] if gg["scale"] > 0 else gg["lamHi"])-gg["scale"]*lo
                            lamEnds = [lam0, lam0+gg["scale"]*(npix-1)]
                            gg["lamLo"] = min(lamEnds)
                            gg["lamHi"] = max(lamEnds)
                            guesses.append(gg)
                        break
            for g in guesses:
                if (g is None):
                    continue
                #with the measured intensities first, then (if that gives nothing good enough) the list's
                variants = [g]
                if (learnedFlux is not None and "flux" not in g):
                    variants = [dict(g, flux=learnedFlux, label=g["label"]+" with measured line intensities"), g]
                for v in variants:
                    try:
                        cand = self.tryWavelengthGuess(v, ctx)
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::fallbackCandidates> Warning: "+type(ex).__name__+": "+str(ex)+" trying "+v["label"])
                        self._log.writeLog(__name__, type(ex).__name__+": "+str(ex)+" trying "+v["label"], type=fatboyLog.WARNING)
                        cand = None
                    if (cand is not None):
                        cand["method"] = method
                        cand["tag"] = fdu.getTag()
                        yield cand
                        if (self.acceptableFallback(cand)):
                            break
    #end fallbackCandidates

    #A solution from a fallback guess must be good to be trusted (a wrong guess can still match 3 lines in a dense
    #line list): satisfactory or better, with at least max(2*(fit_order+1), 8) lines
    #With wavecal_initial_method = vote and wavecal_vote_guess_gate = primary, the configured guess tried after a failed
    #vote is held to the same standard as with wavecal_initial_method = guess (primaryRejection: enough lines, dispersion
    #near the guess) instead of this one, so a marginal solution that guess mode would keep is not thrown away.
    def acceptableFallback(self, cand):
        minLines = int(self.getOption("wavecal_min_lines", cand.get("tag")))
        if (minLines <= 0):
            minLines = max(2*(cand["fit_order"]+1), 8)
        if (cand["quality"] in ["excellent", "good", "satisfactory"] and len(cand["reflines"]) >= minLines):
            return True
        if (cand.get("method") == "guess" and cand.get("guessScale") is not None and cand.get("fdu") is not None
                and str(self.getOption("wavecal_initial_method", cand.get("tag"))).lower() == "vote"
                and str(self.getOption("wavecal_vote_guess_gate", cand.get("tag"))).lower() == "primary"):
            return (self.primaryRejection(cand, cand["guessScale"], cand["nx"], cand["fdu"]) is None)
        return False
    #end acceptableFallback

    #Reason a solution found with the configured guess is not trusted (too few lines for the fit, or a dispersion far
    #from the guess), or None
    def primaryRejection(self, cand, guessScale, nx, fdu):
        nlines = len(cand["reflines"])
        minLines = int(self.getOption("wavecal_min_lines", fdu.getTag()))
        if (minLines <= 0):
            minLines = max(2*(cand["fit_order"]+1), 8)
        if (nlines < minLines):
            return "only "+str(nlines)+" lines for the fit (need "+str(minLines)+")"
        maxDev = float(self.getOption("wavecal_max_scale_deviation", fdu.getTag()))
        if (maxDev > 0 and guessScale is not None and guessScale != 0):
            mean = (polyFunction(cand["coeffs"], float(nx-1), cand["fit_order"])-polyFunction(cand["coeffs"], 0.0, cand["fit_order"]))/float(nx-1)
            if (abs(mean/guessScale-1) > maxDev):
                return "dispersion "+formatNum(mean)+" differs from the guess "+formatNum(guessScale)+" by more than "+str(int(round(maxDev*100)))+"%"
        return None
    #end primaryRejection

    #Is solution new better than old?  Clearly lower RMS with nearly as many lines, or many more lines with no worse RMS.
    def betterSolution(self, new, old):
        if (old is None):
            return True
        (nn, no) = (len(new["reflines"]), len(old["reflines"]))
        if (new["rmsPix"] < 0.8*old["rmsPix"] and nn >= 0.9*no):
            return True
        if (nn >= 1.5*no and new["rmsPix"] <= old["rmsPix"]):
            return True
        return False
    #end betterSolution

    #Write measured_lines_<frame>.dat: for each line-list line measured in the calibrated slitlets, the median measured
    #intensity (on the list's scale; the list's own if not measured), the list's flag, and after the comment mark the
    #list intensity, number of slitlets, and the mean offset of the line in the fits (wavelength units and px), the
    #standard deviation of the offsets in px and the number of fits - "-" for lines not used in a fit.  makeLineList.py
    #--clean flags (or corrects) lines with a consistent offset.
    def writeMeasuredLines(self, fileBase, line_list, measures, offsets, addListName, frameName):
        if (len(measures) == 0 and len(offsets) == 0):
            return
        (listWave, listFlux, listFlag) = self.readLineList(line_list)
        mfile = fileBase
        if (addListName):
            mfile += "_"+os.path.basename(str(line_list)).split(".")[0]
        mfile += ".dat"
        f = open(mfile, 'w')
        f.write("#Lines measured in the calibrated slitlets of "+frameName+", line list "+str(line_list)+"\n")
        f.write("#Intensity: median over slitlets, on the list's scale (near 0 = in range but not seen).  Offset: solution - list\n")
        f.write("#wavelength at the line, mean over the fits (before sigma clipping); a consistent offset means a wrong list wavelength\n")
        f.write("#or an unresolved blend.  Columns: wavelength, intensity, flag, #list intensity, n slitlets, offset, offset px, std px, n fits\n")
        for i in sorted(set(list(measures.keys())+list(offsets.keys())), key=lambda k: listWave[k]):
            m = measures.get(i, [])
            o = offsets.get(i, [])
            if (len(m) == 0 and len(o) == 0):
                continue
            inten = listFlux[i]
            if (len(m) > 0):
                inten = np.median([v[2] for v in m])
            line = str(listWave[i])+"\t"+formatNum(inten, 1)+"\t"+str(listFlag[i])+"\t#"+formatNum(listFlux[i], 1)+"\t"+str(len(m))
            if (len(o) > 0):
                offA = np.array([v[2] for v in o])
                offP = np.array([v[3] for v in o])
                sd = 0.0
                if (len(o) > 1):
                    sd = offP.std(ddof=1)
                line += "\t"+formatNum(offA.mean(), 4)+"\t"+formatNum(offP.mean(), 3)+"\t"+formatNum(sd, 3)+"\t"+str(len(o))
            else:
                line += "\t-\t-\t-\t0"
            f.write(line+"\n")
        f.close()
    #end writeMeasuredLines

    def driftFor(self, fdu, skyFDU, calibs, prevProc):
        """Drift-corrected 2-D echelle solution for this frame (wavecal_drift_arcs), or None.

        Returns None at once if wavecal_drift_arcs is not set.  Otherwise gets the number of slitlets from the
        slitmask (property 'nslits', else its maximum) and calls echelleDriftSolution; any exception is logged with a
        traceback and None is returned, so the frame is then calibrated with the master solution instead.

        Args:
            fdu: frame being calibrated.
            skyFDU: the arclamp frame whose master solution is being used.
            calibs: calibration dict (needs 'slitmask').
            prevProc: process before this one in the chain (used to reduce the arc frames if needed).
        Returns:
            (solution reference dict, coefficient vector, header keywords) or None.
        """
        if (len(self.driftArcNames(fdu)) == 0):
            return None
        nslits = 1
        if ('slitmask' in calibs):
            sm = calibs['slitmask']
            if (not sm.hasProperty("nslits")):
                sm.setProperty("nslits", int(sm.getData(force_cpu=True).max()))
            nslits = sm.getProperty("nslits")
        try:
            return self.echelleDriftSolution(fdu, skyFDU, calibs, nslits, prevProc)
        except Exception as ex:
            print("wavelengthCalibrateProcess::driftFor> ERROR: drift correction failed for "+fdu.getFullId()+" ("+str(ex)+"): using the master solution.")
            self._log.writeLog(__name__, "drift correction failed for "+fdu.getFullId()+" ("+str(ex)+"): using the master solution.", type=fatboyLog.ERROR)
            traceback.print_exc()
            return None
    #end driftFor

    def driftArcNames(self, fdu):
        """Object names listed in wavecal_drift_arcs (comma separated), the arc frames taken through the night; [] if
        the option is unset or 'none'.
        """
        names = self.getOption("wavecal_drift_arcs", fdu.getTag())
        if (names is None or str(names).strip().lower() in ["", "none"]):
            return []
        return [n.strip() for n in str(names).split(",") if n.strip() != ""]
    #end driftArcNames

    def masterEchelleSolution(self, skyFDU):
        """The master 2-D echelle solution (reference-format dict) of the arclamp frame the wavelength solution came from.

        echelle2DCalibrate keeps it as the frame property 'echelle2d_solution'; on a resumed run (the master
        wavelength solution is not recomputed) it is read back from wavelengthCalibrated/echelle2d_<id>.dat.
        Returns None, with a warning, if neither exists.
        """
        if (skyFDU.hasProperty("echelle2d_solution")):
            return skyFDU.getProperty("echelle2d_solution")
        solfile = str(self._fdb.getParam("outputdir", skyFDU.getTag()))+"/wavelengthCalibrated/echelle2d_"+skyFDU._id+".dat"
        if (os.access(solfile, os.F_OK)):
            try:
                sol = echelleWavecal.readReferenceSolution(solfile)
                skyFDU.setProperty("echelle2d_solution", sol)
                return sol
            except Exception as ex:
                print("wavelengthCalibrateProcess::masterEchelleSolution> Warning: could not read "+solfile+": "+str(ex))
                self._log.writeLog(__name__, "could not read "+solfile+": "+str(ex), type=fatboyLog.WARNING)
        return None
    #end masterEchelleSolution

    def driftTime(self, frames, tag):
        """Times of the given frames for the drift interpolation: the first keyword in wavecal_drift_time_keyword
        (FCJD, MJD-OBS, JD) that is present, and a number, in ALL the frames.

        Returns:
            (keyword, list of float times) or (None, None).  The unit is whatever the keyword has (days).
        """
        for key in str(self.getOption("wavecal_drift_time_keyword", tag)).split(","):
            key = key.strip()
            if (key != "" and all([f.hasHeaderValue(key) for f in frames])):
                try:
                    return (key, [float(f.getHeaderValue(key)) for f in frames])
                except Exception:
                    continue
        return (None, None)
    #end driftTime

    def measureArcDrift(self, arc, sol, lineWave, nslits, calibs):
        """Refit the master 2-D solution to one arc frame with a low-order correction (wavecal_drift_degree, default
        a constant 0,0 = a uniform shift).  Cached per frame, including failures.

        Uses the arc's own slitmask (or the calibs' if the shapes match), builds one cut per order with echelleOrderCuts
        (wavecal_drift_cut: the MEAN across the order by default, which is what a summed extraction sees; the median
        moves tilted ThAr lines by ~0.005 px relative to the extracted spectrum) and runs echelleWavecal.solve with
        tolerances 0.4, 0.3 px and a +/-wavecal_drift_shift_range px search.  Rejected (None, warning) if fewer than
        wavecal_echelle_min_fraction of the peaks are used or the robust rms exceeds wavecal_echelle_max_rms.

        Args:
            arc: arc frame.  sol: master solution (reference dict).  lineWave: sorted line-list wavelengths.
            nslits: number of orders.  calibs: calibration dict (fallback slitmask).
        Returns:
            (full coefficient vector, lines used, robust rms px) or None.  The median shift from the master solution is
            printed and logged.
        """
        if (arc.getFullId() in self._driftCache):
            return self._driftCache[arc.getFullId()]
        tag = arc.getTag()
        self._driftCache[arc.getFullId()] = None
        properties = dict()
        properties['specmode'] = arc.getProperty("specmode")
        properties['dispersion'] = arc.getProperty("dispersion")
        headerVals = dict()
        headerVals['grism_keyword'] = arc.grism
        slitmask = None
        if (arc.hasProperty("slitmask")):
            slitmask = arc.getSlitmask(pname=None, shape=arc.getShape(), properties=properties, headerVals=headerVals)
        if (slitmask is None or slitmask.getShape() != arc.getShape()):
            slitmask = calibs.get('slitmask')
        if (slitmask is None or slitmask.getShape() != arc.getShape()):
            print("wavelengthCalibrateProcess::measureArcDrift> Warning: no slitmask matching arc frame "+arc.getFullId()+": not used for the drift.")
            self._log.writeLog(__name__, "no slitmask matching arc frame "+arc.getFullId()+": not used for the drift.", type=fatboyLog.WARNING)
            return None
        if (slitmask.hasProperty("regions")):
            (ylos, yhis, slitx, slitw) = slitmask.getProperty("regions")
        else:
            (ylos, yhis, slitx, slitw) = findRegions(slitmask.getData(), nslits, arc, gpu=self._fdb.getGPUMode(), log=self._log)
            slitmask.setProperty("regions", (ylos, yhis, slitx, slitw))
        (cuts, peaks) = self.echelleOrderCuts(arc, arc, slitmask, nslits, ylos, yhis, float(self.getOption("wavecal_echelle_peak_sigma", tag)), statistic=str(self.getOption("wavecal_drift_cut", tag)).lower())
        npeaks = sum([len(p[0]) for p in peaks if p is not None])
        degree = tuple([int(x) for x in str(self.getOption("wavecal_drift_degree", tag)).split(",")])
        result = echelleWavecal.solve(sol, peaks, lineWave, shiftRange=float(self.getOption("wavecal_drift_shift_range", tag)), orderOffsets=[0], tolerances=[0.4, 0.3], correction=degree)
        minFraction = float(self.getOption("wavecal_echelle_min_fraction", tag))
        maxRms = float(self.getOption("wavecal_echelle_max_rms", tag))
        if (result is None or result["use"].sum() < minFraction*npeaks or result["rms"] > maxRms):
            why = "the fit failed"
            if (result is not None):
                why = str(int(result["use"].sum()))+" of "+str(npeaks)+" peaks used, robust rms "+formatNum(result["rms"])+" px"
            print("wavelengthCalibrateProcess::measureArcDrift> Warning: drift of arc frame "+arc.getFullId()+" not measured ("+why+"): not used.")
            self._log.writeLog(__name__, "drift of arc frame "+arc.getFullId()+" not measured ("+why+"): not used.", type=fatboyLog.WARNING)
            return None
        shift = echelleWavecal.medianShift(sol, sol["coeffs"], result["coeffs"], nslits)
        print("wavelengthCalibrateProcess::measureArcDrift> Arc frame "+arc.getFullId()+": "+str(int(result["use"].sum()))+" lines, robust rms "+formatNum(result["rms"])+" px, shift from the master solution "+formatNum(shift, ndec=4)+" px")
        self._log.writeLog(__name__, "Arc frame "+arc.getFullId()+": "+str(int(result["use"].sum()))+" lines, robust rms "+formatNum(result["rms"])+" px, shift from the master solution "+formatNum(shift, ndec=4)+" px")
        self._driftCache[arc.getFullId()] = (result["coeffs"], int(result["use"].sum()), result["rms"])
        return self._driftCache[arc.getFullId()]
    #end measureArcDrift

    def echelleDriftSolution(self, fdu, skyFDU, calibs, nslits, prevProc):
        """The master 2-D solution corrected for the drift at the time of this frame (wavecal_drift_arcs).

        Each frame of every arc object (e.g. thar_0038 ... thar_2244, one object per THAR block) is measured with
        measureArcDrift, first running unprocessed arc frames through the previous processes (recursivelyExecute).
          * An arc frame uses its own fit (header WCDRARC1 = WCDRARC2 = itself, WCDRWT2 = 0).
          * Any other frame is interpolated linearly in time between the arc objects before and after it; each arc
            object is represented by the median coefficients and mean time of its measured frames, so a block of 5-8
            frames averages down the ~0.0013 px frame-to-frame scatter.  A frame before the first or after the last arc
            uses that arc alone, with a warning.
        Header keywords returned: WCDRTKEY (time keyword), WCDRARC1/WCDRARC2 (the arcs used), WCDRWT2 (weight of the
        second), WCDRIFT (median shift in pixels from the master solution, over 19 positions in every order).

        Args:
            fdu: frame to correct.  skyFDU: arclamp frame of the master solution.  calibs: calibration dict.
            nslits: number of orders.  prevProc: process before this one.
        Returns:
            (reference dict, coefficient vector, header dict), or None (with a warning) if there is no 2-D master
            solution, no common time keyword, or no arc frame could be measured.
        """
        tag = fdu.getTag()
        if (not hasattr(self, "_driftCache")):
            self._driftCache = dict()
            self._driftLineWave = None
        names = self.driftArcNames(fdu)
        sol = self.masterEchelleSolution(skyFDU)
        if (sol is None):
            print("wavelengthCalibrateProcess::echelleDriftSolution> Warning: wavecal_drift_arcs needs the 2-D echelle solution (wavecal_echelle_2d = yes) of "+skyFDU.getFullId()+": "+fdu.getFullId()+" is not corrected for drift.")
            self._log.writeLog(__name__, "wavecal_drift_arcs needs the 2-D echelle solution (wavecal_echelle_2d = yes) of "+skyFDU.getFullId()+": "+fdu.getFullId()+" is not corrected for drift.", type=fatboyLog.WARNING)
            return None
        if (self._driftLineWave is None):
            line_list = self.getOption("line_list", tag)
            wcfile = self.getOption("wavelength_calibration_file", tag)
            if (wcfile is not None):
                wcinfo = self.readWavelengthCalibrationFile(wcfile, nslits, fdu)
                if (wcinfo is not None):
                    line_list = self.getWCParam(wcinfo, 'line_list', 0)
            (masterWave, masterFlux, masterFlag) = self.readLineList(line_list)
            self._driftLineWave = np.sort(masterWave[masterFlag == 0])
        lineWave = self._driftLineWave
        #measure every arc frame (once)
        arcsByName = dict()
        for name in names:
            frames = self._fdb.getFDUs(ident=name)
            todo = [f for f in frames if f.getFullId() not in self._driftCache and f.getFullId() != fdu.getFullId()]
            if (len(todo) > 0):
                self.recursivelyExecute(todo, prevProc)
            frames = [f for f in self._fdb.getFDUs(ident=name)]
            if (fdu._id == name and fdu not in frames):
                frames.append(fdu)
            arcsByName[name] = frames
            for f in frames:
                self.measureArcDrift(f, sol, lineWave, nslits, calibs)
        allFrames = [fdu]+[f for name in names for f in arcsByName[name]]
        (timeKey, times) = self.driftTime(allFrames, tag)
        if (timeKey is None):
            print("wavelengthCalibrateProcess::echelleDriftSolution> Warning: none of wavecal_drift_time_keyword = "+str(self.getOption("wavecal_drift_time_keyword", tag))+" is in all frames: "+fdu.getFullId()+" is not corrected for drift.")
            self._log.writeLog(__name__, "none of wavecal_drift_time_keyword = "+str(self.getOption("wavecal_drift_time_keyword", tag))+" is in all frames: "+fdu.getFullId()+" is not corrected for drift.", type=fatboyLog.WARNING)
            return None
        timeOf = dict(zip([f.getFullId() for f in allFrames], times))
        t = timeOf[fdu.getFullId()]
        hdr = dict()
        hdr['WCDRTKEY'] = timeKey
        if (fdu._id in names and self._driftCache.get(fdu.getFullId()) is not None):
            #an arc frame: its own fit
            coeffs = self._driftCache[fdu.getFullId()][0]
            hdr['WCDRARC1'] = fdu.getFullId()
            hdr['WCDRARC2'] = fdu.getFullId()
            hdr['WCDRWT2'] = 0.
            how = "its own fit"
        else:
            #arc objects: median coefficients and mean time of their measured frames
            arcs = []
            for name in names:
                good = [f for f in arcsByName[name] if self._driftCache.get(f.getFullId()) is not None]
                if (len(good) == 0):
                    continue
                arcs.append((np.mean([timeOf[f.getFullId()] for f in good]), name, np.median(np.array([self._driftCache[f.getFullId()][0] for f in good]), 0), len(good)))
            if (len(arcs) == 0):
                print("wavelengthCalibrateProcess::echelleDriftSolution> Warning: no arc frame of wavecal_drift_arcs = "+",".join(names)+" could be measured: "+fdu.getFullId()+" is not corrected for drift.")
                self._log.writeLog(__name__, "no arc frame of wavecal_drift_arcs = "+",".join(names)+" could be measured: "+fdu.getFullId()+" is not corrected for drift.", type=fatboyLog.WARNING)
                return None
            arcs.sort(key=lambda a: a[0])
            before = [a for a in arcs if a[0] <= t]
            after = [a for a in arcs if a[0] > t]
            if (len(before) > 0 and len(after) > 0):
                (a1, a2) = (before[-1], after[0])
                w2 = (t-a1[0])/(a2[0]-a1[0])
                coeffs = (1.-w2)*a1[2]+w2*a2[2]
                how = "interpolated between "+a1[1]+" ("+str(a1[3])+" frames, "+formatNum(t-a1[0])+" "+timeKey+" units before) and "+a2[1]+" ("+str(a2[3])+" frames, "+formatNum(a2[0]-t)+" after)"
            else:
                a1 = (before+after)[-1 if len(before) > 0 else 0]
                a2 = a1
                w2 = 0.
                coeffs = a1[2]
                side = "after the last" if len(before) > 0 else "before the first"
                how = "from "+a1[1]+" only ("+side+" arc, "+formatNum(abs(t-a1[0]))+" "+timeKey+" units away)"
                print("wavelengthCalibrateProcess::echelleDriftSolution> Warning: "+fdu.getFullId()+" was taken "+side+" arc of wavecal_drift_arcs: its drift is not interpolated.")
                self._log.writeLog(__name__, fdu.getFullId()+" was taken "+side+" arc of wavecal_drift_arcs: its drift is not interpolated.", type=fatboyLog.WARNING)
            hdr['WCDRARC1'] = a1[1]
            hdr['WCDRARC2'] = a2[1]
            hdr['WCDRWT2'] = float(w2)
        shift = echelleWavecal.medianShift(sol, sol["coeffs"], coeffs, nslits)
        hdr['WCDRIFT'] = float(shift)
        print("wavelengthCalibrateProcess::echelleDriftSolution> Drift correction for "+fdu.getFullId()+": "+formatNum(shift, ndec=4)+" px from the master solution of "+skyFDU.getFullId()+", "+how)
        self._log.writeLog(__name__, "Drift correction for "+fdu.getFullId()+": "+formatNum(shift, ndec=4)+" px from the master solution of "+skyFDU.getFullId()+", "+how)
        return (sol, coeffs, hdr)
    #end echelleDriftSolution

    def echelleOrderCuts(self, fdu, frame, slitmask, nslits, ylos, yhis, peakSigma, statistic="median"):
        """One 1-d cut per order of a frame, and its arc peaks (wavecal_echelle_2d and the drift fits).

        For each slitlet j (one echelle order) the pixels with slitmask == j+1 are combined across the order at every
        position along the dispersion: the median (default), or with statistic = 'mean' the mean (what a summed
        extraction sees).  Horizontal dispersion is transposed first so the dispersion runs along axis 0.
        Peaks come from echelleWavecal.findPeaks at peakSigma.

        Args:
            fdu: frame (for the dispersion direction).  frame: frame holding the data to cut (e.g. the arc).
            slitmask: slitmask FDU.  nslits, ylos, yhis: slitlet count and ranges (from findRegions).
            peakSigma: peak detection threshold (noise units).  statistic: 'median' or 'mean'.
        Returns:
            (cuts, peaks): lists of length nslits; None for an order with no pixels in the slitmask.
        """
        data = frame.getData(force_cpu=True)
        sm = slitmask.getData(force_cpu=True)
        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            #make the dispersion run down the rows, as for vertical dispersion
            data = data.transpose()
            sm = sm.transpose()
        peaks = []
        cuts = []
        for j in range(nslits):
            lo = max(int(ylos[j]), 0)
            hi = int(yhis[j])+1
            msk = (sm[:,lo:hi] == j+1)
            if (msk.sum() == 0):
                peaks.append(None)
                cuts.append(None)
                continue
            sub = np.where(msk, data[:,lo:hi], np.nan).astype(np.float64)
            rows = msk.any(1)
            cut = np.full(sub.shape[0], np.nan)
            if (statistic == "mean"):
                cut[rows] = np.nanmean(sub[rows], 1)
            else:
                cut[rows] = np.nanmedian(sub[rows], 1)
            cuts.append(cut)
            peaks.append(echelleWavecal.findPeaks(cut, sigma=peakSigma))
        return (cuts, peaks)
    #end echelleOrderCuts

    def echelle2DCalibrate(self, fdu, skyFDU, slitmask, nslits, ylos, yhis, doIndividualSlitlets, line_list):
        """One 2-D solution m*lambda(y, m) for all orders of an echelle arc (wavecal_echelle_2d = yes), returned as
        per-slitlet candidate solutions in the format wavelengthCalibrate's slitlet loop uses.

        Needs a MOS slitmask with one slitlet per order and calibrate_slitlets_individually = yes.  Reads the
        reference solution (wavecal_echelle_reference, a path or a name in data/config) and the line list, cuts every
        order (echelleOrderCuts), and runs echelleWavecal.solve with the wavecal_echelle_* options (by default only a
        (2,1) correction to the reference is fit, so the unlit red orders keep the reference's shape).  The solution is
        accepted only if at least wavecal_echelle_min_fraction of the peaks are used and the robust rms is below
        wavecal_echelle_max_rms px.  This night's solution is kept as the frame property 'echelle2d_solution' (for the
        drift fits) and written to wavelengthCalibrated/echelle2d_<id>.dat in the reference format.

        Each order's candidate holds its lines, the exact per-order power series in pixel y (orderPolynomial), and
        the usual QA (rms, grade, coverage).  Orders with fewer than wavecal_echelle_min_order_lines lines get the
        2-D solution but are graded at best 'marginal' ('poor' if a full fit extrapolates to them).

        Args:
            fdu: frame being calibrated.  skyFDU: the arc frame.  slitmask: slitmask FDU.  nslits, ylos, yhis: slitlets.
            doIndividualSlitlets: calibrate_slitlets_individually.  line_list: line list file.
        Returns:
            {slitlet index: candidate dict}, or None (after an ERROR) if the preconditions fail, the reference or
            line list cannot be read, or the fit is rejected; the caller then calibrates the orders one by one.
        """
        tag = fdu.getTag()
        if (slitmask is None or not doIndividualSlitlets or nslits < 2):
            print("wavelengthCalibrateProcess::echelle2DCalibrate> ERROR: wavecal_echelle_2d needs MOS data with calibrate_slitlets_individually = yes (one slitlet per order) for "+fdu.getFullId()+"!  Calibrating the orders one by one.")
            self._log.writeLog(__name__, "wavecal_echelle_2d needs MOS data with calibrate_slitlets_individually = yes (one slitlet per order) for "+fdu.getFullId()+"!  Calibrating the orders one by one.", type=fatboyLog.ERROR)
            return None
        refFile = self.getOption("wavecal_echelle_reference", tag)
        if (refFile is not None and not os.access(refFile, os.F_OK) and os.access(self._datadir+"/config/"+refFile, os.F_OK)):
            refFile = self._datadir+"/config/"+refFile
        try:
            ref = echelleWavecal.readReferenceSolution(refFile)
        except Exception as ex:
            print("wavelengthCalibrateProcess::echelle2DCalibrate> ERROR: Could not read wavecal_echelle_reference "+str(refFile)+" ("+str(ex)+") for "+fdu.getFullId()+"!  Calibrating the orders one by one.")
            self._log.writeLog(__name__, "Could not read wavecal_echelle_reference "+str(refFile)+" ("+str(ex)+") for "+fdu.getFullId()+"!  Calibrating the orders one by one.", type=fatboyLog.ERROR)
            return None
        if (line_list is None):
            print("wavelengthCalibrateProcess::echelle2DCalibrate> ERROR: No line_list for "+fdu.getFullId()+"!  Calibrating the orders one by one.")
            self._log.writeLog(__name__, "No line_list for "+fdu.getFullId()+"!  Calibrating the orders one by one.", type=fatboyLog.ERROR)
            return None
        (masterWave, masterFlux, masterFlag) = self.readLineList(line_list)
        lineWave = np.sort(masterWave[masterFlag == 0])
        fitMode = str(self.getOption("wavecal_echelle_fit", tag)).lower()
        correction = None
        if (fitMode == "correction"):
            correction = tuple([int(x) for x in str(self.getOption("wavecal_echelle_correction_degree", tag)).split(",")])
        tolerances = [float(x) for x in str(self.getOption("wavecal_echelle_tolerances", tag)).split(",")]
        maxOffset = int(self.getOption("wavecal_echelle_order_offsets", tag))
        shiftRange = float(self.getOption("wavecal_echelle_shift_range", tag))
        peakSigma = float(self.getOption("wavecal_echelle_peak_sigma", tag))
        minFraction = float(self.getOption("wavecal_echelle_min_fraction", tag))
        maxRms = float(self.getOption("wavecal_echelle_max_rms", tag))
        minOrderLines = int(self.getOption("wavecal_echelle_min_order_lines", tag))

        (cuts, peaks) = self.echelleOrderCuts(fdu, skyFDU, slitmask, nslits, ylos, yhis, peakSigma)
        npeaks = sum([len(p[0]) for p in peaks if p is not None])
        print("wavelengthCalibrateProcess::echelle2DCalibrate> 2-D echelle solution for "+fdu.getFullId()+" from "+skyFDU.getFullId()+": "+str(npeaks)+" arc peaks in "+str(nslits)+" orders, reference "+refFile)
        self._log.writeLog(__name__, "2-D echelle solution for "+fdu.getFullId()+" from "+skyFDU.getFullId()+": "+str(npeaks)+" arc peaks in "+str(nslits)+" orders, reference "+refFile)
        result = echelleWavecal.solve(ref, peaks, lineWave, shiftRange=shiftRange, orderOffsets=list(range(-maxOffset, maxOffset+1)), tolerances=tolerances, correction=correction)
        if (result is not None):
            for msg in result["messages"]:
                print("\t"+msg)
                self._log.writeLog(__name__, msg, printCaller=False, tabLevel=1)
        if (result is None or result["use"].sum() < minFraction*npeaks or result["rms"] > maxRms):
            if (result is None):
                why = "the fit failed"
            else:
                why = str(int(result["use"].sum()))+" of "+str(npeaks)+" peaks used (wavecal_echelle_min_fraction = "+str(minFraction)+"), robust rms "+formatNum(result["rms"])+" px (wavecal_echelle_max_rms = "+str(maxRms)+")"
            print("wavelengthCalibrateProcess::echelle2DCalibrate> ERROR: 2-D echelle solution rejected for "+fdu.getFullId()+": "+why+".  Calibrating the orders one by one.")
            self._log.writeLog(__name__, "2-D echelle solution rejected for "+fdu.getFullId()+": "+why+".  Calibrating the orders one by one.", type=fatboyLog.ERROR)
            return None
        self.reportLine(fdu, "2-D echelle wavelength solution: "+str(int(result["use"].sum()))+" lines in "+str(len(np.unique(result["slitlet"][result["use"]])))+" of "+str(nslits)+" orders, robust rms "+formatNum(result["rms"])+" px", status="ok")

        #This night's solution in the reference format: a reference for later nights
        outdir = str(self._fdb.getParam("outputdir", tag))
        solref = dict(ref)
        solref["coeffs"] = result["coeffs"]
        solref["order_zero"] = ref["order_zero"]+result["order_offset"]
        #kept for wavecal_drift_arcs
        skyFDU.setProperty("echelle2d_solution", solref)
        try:
            echelleWavecal.writeReferenceSolution(outdir+"/wavelengthCalibrated/echelle2d_"+skyFDU._id+".dat", solref, ["2-D echelle solution from "+skyFDU.getFullId()+" (wavelengthCalibrate, reference "+refFile+"): "+str(int(result["use"].sum()))+" lines, robust rms "+formatNum(result["rms"])+" px"])
        except Exception as ex:
            print("wavelengthCalibrateProcess::echelle2DCalibrate> Warning: could not write the 2-D solution: "+str(ex))
            self._log.writeLog(__name__, "could not write the 2-D solution: "+str(ex), type=fatboyLog.WARNING)

        #Per-order candidates
        cands = dict()
        lastLit = -1
        firstLit = nslits
        for j in range(nslits):
            if ((result["use"] & (result["slitlet"] == j)).sum() >= minOrderLines):
                firstLit = min(firstLit, j)
                lastLit = max(lastLit, j)
        fit_order = ref["degree_y"]
        gradeRank = {"excellent": 0, "good": 1, "satisfactory": 2, "marginal": 3, "poor": 4}
        for j in range(nslits):
            if (cuts[j] is None):
                continue
            m = float(echelleWavecal.orderNumber(ref, j, result["order_offset"]))
            coeffs = echelleWavecal.orderPolynomial(ref, result["coeffs"], m)
            b = result["use"] & (result["slitlet"] == j)
            reflines = result["y"][b]
            wlines = result["wave"][b]
            npix = len(cuts[j])
            xs = np.arange(npix, dtype=np.float64)
            lineParams = []
            obsSpec = np.zeros(npix)
            for (yc, a) in zip(reflines, result["amp"][b]):
                lp = np.array([a, yc, 1.7, 0.])
                lineParams.append(lp)
                obsSpec += gaussFunction(lp, xs)
            residLines = polyFunction(coeffs, reflines, fit_order)-wlines
            if (len(reflines) > 0):
                (rmsWave, rmsPix, quality, coverage) = self.wavecalQuality(coeffs, fit_order, reflines, residLines, npix, fdu)
            else:
                (rmsWave, rmsPix, quality, coverage) = (0., 0., "marginal", 0.)
            if (len(reflines) < minOrderLines):
                #The solution comes from the other orders: at best marginal; poor if a full fit extrapolates to it
                if (correction is not None):
                    why = "the reference solution with this arc's low-order correction"
                elif (j > lastLit or j < firstLit):
                    why = "extrapolated from the 2-D fit of the other orders"
                    quality = "poor"
                else:
                    why = "the 2-D fit of the neighboring orders"
                if (gradeRank[quality] < gradeRank["marginal"]):
                    quality = "marginal"
                print("wavelengthCalibrateProcess::echelle2DCalibrate> Warning: order "+str(int(m))+" (slitlet "+str(j+1)+") has "+str(len(reflines))+" arc lines: its solution is "+why+" ("+quality+")")
                self._log.writeLog(__name__, "order "+str(int(m))+" (slitlet "+str(j+1)+") has "+str(len(reflines))+" arc lines: its solution is "+why+" ("+quality+")", type=fatboyLog.WARNING)
            #dispersion at the center of the cut
            scale = float(np.polynomial.polynomial.polyval(npix/2., np.polynomial.polynomial.polyder(coeffs)))
            cands[j] = {"reflines": reflines, "wlines": wlines, "lineParams": lineParams, "coeffs": coeffs, "native": None, "fit_order": fit_order, "residLines": residLines, "norig": int((result["slitlet"] == j).sum()), "obsSpec": obsSpec, "gaussWidth": 1.7, "fluxScale": 1.0, "scale": scale, "allReflines": reflines, "allWlines": wlines, "rmsWave": rmsWave, "rmsPix": rmsPix, "quality": quality, "coverage": coverage, "label": None, "method": "echelle_2d", "order": m}
        return cands
    #end echelle2DCalibrate

    def setDefaultOptions(self):
        self._options.setdefault('bright_line_searchbox_max', '-100')
        self._optioninfo.setdefault('bright_line_searchbox_max', 'Max pixel value of search box, negative notation allowed.')
        self._options.setdefault('bright_line_searchbox_min', '100')
        self._optioninfo.setdefault('bright_line_searchbox_min', 'Min pixel value of search box.')
        self._options.setdefault('calibrate_slitlets_individually', 'no')
        self._optioninfo.setdefault('calibrate_slitlets_individually', 'Set to yes to handle each slitlet individually if image has not been "jailbarred"')
        self._options.setdefault('debug_mode', 'no')
        self._optioninfo.setdefault('debug_mode', 'Show plots of each slitlet and print out debugging information.')
        self._options.setdefault('fit_order', '3')
        self._optioninfo.setdefault('fit_order', 'Order of polynomial to use to fit wavelength solution.\nRecommended value = 3.')
        self._options.setdefault('line_list', None)
        self._optioninfo.setdefault('line_list', 'ASCII file containing line wavelengths and relative intensities.\nOptional 3rd column contains flag of -1 for blended lines\nthat should not be used in final fit.')
        self._options.setdefault('max_bright_line_separation', None)
        self._optioninfo.setdefault('max_bright_line_separation', 'Maximum separation in pixels for any two bright lines\nto be used in matching up 3 brightest.\nUsed when data is nonlinear.')
        self._options.setdefault('max_shift_tolerance', None)
        self._optioninfo.setdefault('max_shift_tolerance', 'Maximum tolerance in pixels for the shift between the initial\nguess as to a lines position and the peak of the cross-correlation\nbetween data and dummy spectrum. Cross-correlation\nwindow is 50 pixels wide for reference. Suggested value\n15 to 20 if extraneous lines in\nline list')
        self._options.setdefault('max_wavelength', '18500')
        self._optioninfo.setdefault('max_wavelength', 'Maximum wavelength of data coverage, for use in\nconstructing "dummy" spectrum.')
        self._options.setdefault('min_bright_line_separation', '15')
        self._optioninfo.setdefault('min_bright_line_separation', 'Minimum separation in pixels for two bright lines\nto be used in matching up 3 brightest.')
        self._options.setdefault('min_intensity_percent', '0.5')
        self._optioninfo.setdefault('min_intensity_percent', 'Minimum intensity as a percent of the brightest line\nfor a line to be detected')
        self._options.setdefault('min_lines_to_refine_nonlinear_guess', '12')
        self._optioninfo.setdefault('min_lines_to_refine_nonlinear_guess', 'Minimum number of lines that must be matched\nbefore refining a nonlinear initial guess.')
        self._options.setdefault('min_threshold', '3')
        self._optioninfo.setdefault('min_threshold', 'Minimum local sigma threshold compared to noise for line\nto be detected')
        self._options.setdefault('min_wavelength', '10000')
        self._optioninfo.setdefault('min_wavelength', 'Minimum wavelength of data coverage, for use in\nconstructing "dummy" spectrum.')
        self._options.setdefault('n_brightest_data', '5')
        self._optioninfo.setdefault('n_brightest_data', 'If the 3 brightest lines in the image cannot be matched,\ntry permutations of up to the n brightest.\nShould rarely need to be changed.\nUseful if line is missing from line list\nor scaling is vastly off for a line.')
        self._options.setdefault('n_brightest_lines', '14')
        self._optioninfo.setdefault('n_brightest_lines', 'Use the n brightest lines in the line list to compare\nto the 3 brightest in the image.\nShould rarely need to be changed.')
        self._options.setdefault('n_segments', '1')
        self._optioninfo.setdefault('n_segments', 'Number of piecewise functions to fit.  Should be 2 for MIRADAS, 1 for most other cases.')
        self._options.setdefault('resample_to_common_scale', 'yes')
        self._optioninfo.setdefault('resample_to_common_scale', 'Resample all slitlets to common scale for MOS data.\nIf set to no, each slitlet will be resampled to an\nindependent linear scale.')
        self._options.setdefault('slitlets_to_debug', None)
        self._optioninfo.setdefault('slitlets_to_debug', 'Set to a list - 3,5,7 - to debug only certain slitlets')
        self._options.setdefault('slitlets_to_write_plots', None)
        self._optioninfo.setdefault('slitlets_to_write_plots', 'Set to a list - 3,5,7 - to plot only certain slitlets')
        self._options.setdefault('use_arclamps', 'no')
        self._optioninfo.setdefault('use_arclamps', 'no = use master "clean sky", yes = use master arclamp')
        self._options.setdefault('use_initial_guess_on_fail', 'no')
        self._optioninfo.setdefault('use_initial_guess_on_fail', 'Use the initial guess to the wavelength solution if\na solution cannot be found.')
        self._options.setdefault('wavelength_calibration_file', None)
        self._optioninfo.setdefault('wavelength_calibration_file', 'An XML file with wavelength calibration info for the image as a whole\nor for each order individually.\nAny options can be passed as attributes of <dataset> tag\nAnd <order> subtag, which also has optional attribute "slitlet",\nwhich refers to index in slitmask')
        self._options.setdefault('wavelength_line_1', None)
        self._optioninfo.setdefault('wavelength_line_1', 'The wavelength (in output units) of a particular line,\nfor use in constructing "dummy" spectrum.')
        self._options.setdefault('wavelength_line_2', None)
        self._optioninfo.setdefault('wavelength_line_2', 'The wavelength (in output units) of a particular line,\nfor use in constructing "dummy" spectrum.')
        self._options.setdefault('wavelength_line_separation', None)
        self._optioninfo.setdefault('wavelength_line_separation', 'The separation in pixels between line_1 and line_2,\nfor use in constructing "dummy" spectrum.')
        self._options.setdefault('wavelength_scale_guess', None)
        self._optioninfo.setdefault('wavelength_scale_guess', 'Initial guess of linear wavelength scale,\nfor use in constructing "dummy" spectrum.\nCan also be space delmited list of\npolynomail coefficients, starting with linear term.')
        self._options.setdefault('wavecal_echelle_2d', 'no')
        self._optioninfo.setdefault('wavecal_echelle_2d', 'yes = echelle data, one slitlet per order (calibrate_slitlets_individually = yes):\nfit one 2-D solution m*lambda = sum c_ij u^i n^j to the arc lines of ALL orders at once,\nstarting from the stored wavecal_echelle_reference (shift search, then shrinking-tolerance\nline matching).  Orders with few lines get their solution from the other orders.  If the fit\nfails the quality gate (wavecal_echelle_min_fraction, wavecal_echelle_max_rms), the orders are\ncalibrated one by one as with no.  Writes wavelengthCalibrated/echelle2d_<arc>.dat, usable as\na reference for later nights.')
        self._options.setdefault('wavecal_echelle_reference', None)
        self._optioninfo.setdefault('wavecal_echelle_reference', 'wavecal_echelle_2d: the reference 2-D solution (a file in data/config or a path), e.g.\nwc_expert_ehr_2d.dat.  It also defines the order numbers: m = order_zero + order_sign*slitlet.')
        self._options.setdefault('wavecal_echelle_fit', 'correction')
        self._optioninfo.setdefault('wavecal_echelle_fit', 'wavecal_echelle_2d: correction = fit a low-order correction (wavecal_echelle_correction_degree)\nto the reference, so orders without arc lines (e.g. EXPERT THAR in the 19 reddest orders) keep\nthe reference shape (0.1 px there vs up to 3 px for a full fit); full = refit every coefficient\n(for an arc that lights every order, e.g. to make a new reference).')
        self._options.setdefault('wavecal_echelle_correction_degree', '2,1')
        self._optioninfo.setdefault('wavecal_echelle_correction_degree', 'wavecal_echelle_fit = correction: degree of the correction along the dispersion, across orders.')
        self._options.setdefault('wavecal_echelle_tolerances', '1.0,0.6,0.4,0.4')
        self._optioninfo.setdefault('wavecal_echelle_tolerances', 'wavecal_echelle_2d: matching tolerance (px) of each round; every round refits and clips at\n3 sigma (robust).')
        self._options.setdefault('wavecal_echelle_shift_range', '20')
        self._optioninfo.setdefault('wavecal_echelle_shift_range', 'wavecal_echelle_2d: search +/- this many pixels along the dispersion for the shift of the arc\nfrom the reference.')
        self._options.setdefault('wavecal_echelle_order_offsets', '3')
        self._optioninfo.setdefault('wavecal_echelle_order_offsets', 'wavecal_echelle_2d: also try order numbers offset by up to this many orders (findSlitlets\nfound more or fewer orders at the ends than for the reference).')
        self._options.setdefault('wavecal_echelle_peak_sigma', '8')
        self._optioninfo.setdefault('wavecal_echelle_peak_sigma', 'wavecal_echelle_2d: arc peaks are local maxima above this many (robust) sigma over a\n51-px running median.')
        self._options.setdefault('wavecal_echelle_min_fraction', '0.4')
        self._optioninfo.setdefault('wavecal_echelle_min_fraction', 'wavecal_echelle_2d quality gate: at least this fraction of the arc peaks used in the fit.')
        self._options.setdefault('wavecal_echelle_max_rms', '0.2')
        self._optioninfo.setdefault('wavecal_echelle_max_rms', 'wavecal_echelle_2d quality gate: robust rms of the fit at most this many pixels.')
        self._options.setdefault('wavecal_drift_arcs', None)
        self._optioninfo.setdefault('wavecal_drift_arcs', 'wavecal_echelle_2d: comma-separated names of the objects whose frames are arcs taken through the\nnight (e.g. thar_0043,thar_0657,...).  Each arc frame gets the master 2-D solution refit with a\nlow-order correction (wavecal_drift_degree); every other frame gets that correction interpolated\nlinearly in time between the arc objects before and after it.  Default None = no drift correction.')
        self._options.setdefault('wavecal_drift_cut', 'mean')
        self._optioninfo.setdefault('wavecal_drift_cut', 'wavecal_drift_arcs: how each order of an arc frame is collapsed to a cut, mean | median across the\norder.  mean measures the lines as a summed extraction does (EXPERT lines tilt across the fiber\nslices: the median moves THAR lines by 0.005 px).')
        self._options.setdefault('wavecal_drift_degree', '0,0')
        self._optioninfo.setdefault('wavecal_drift_degree', 'wavecal_drift_arcs: degree (along the dispersion, in order number) of the drift correction fitted\nto each arc frame.  0,0 = a constant in m*lambda (about a uniform shift in pixels).')
        self._options.setdefault('wavecal_drift_shift_range', '2')
        self._optioninfo.setdefault('wavecal_drift_shift_range', 'wavecal_drift_arcs: shift search range (px) of an arc frame from the master solution')
        self._options.setdefault('wavecal_drift_time_keyword', 'FCJD,MJD-OBS,JD')
        self._optioninfo.setdefault('wavecal_drift_time_keyword', 'wavecal_drift_arcs: header keywords for the time of a frame, the first one found in the frame and\nall the arc frames is used (FCJD = EXPERT flux-weighted mid-exposure JD)')
        self._options.setdefault('wavecal_echelle_min_order_lines', '5')
        self._optioninfo.setdefault('wavecal_echelle_min_order_lines', 'wavecal_echelle_2d: an order with fewer lines than this is graded marginal at best (its\nsolution comes from the other orders), poor if a full fit extrapolates to it.')
        self._options.setdefault('wavecal_fallback', 'learned,neighbor,trend,pattern,blind')
        self._optioninfo.setdefault('wavecal_fallback', 'If the 3 brightest lines cannot be matched with wavelength_scale_guess and\nmin/max_wavelength (or the solution is graded wavecal_retry_grade or worse), try these guesses,\nin order (comma-separated, or none).  Each uses line intensities measured in the calibrated\nslitlets when there are any.  learned = the configured guess with those measured intensities;\nneighbor = the solution of a calibrated slitlet covering the same range, shifted by\ncross-correlating the 1-d cuts; trend = predicted from the calibrated slitlets on either side\n(orders, e.g. MIRADAS); pattern = matching the spacing ratios of neighboring bright lines\n(no intensities); blind = cross-correlation over scales and zero points; vote = the\nline-identification vote (see wavecal_initial_method).  A solution from a\nfallback is kept only if graded satisfactory or better with enough lines.')
        self._options.setdefault('wavecal_retry_grade', 'poor')
        self._optioninfo.setdefault('wavecal_retry_grade', 'Once all slitlets have been tried, try the wavecal_fallback guesses again for slitlets that\nfailed or were graded this or worse (excellent, good, satisfactory, marginal, poor, or none = only\nfailures); a new solution replaces the old one only if it is clearly better.')
        self._options.setdefault('wavelength_fit_function', 'polynomial')
        self._optioninfo.setdefault('wavelength_fit_function', 'Function fit to the lines: polynomial, legendre or chebyshev (of order fit_order).  The same\nfunctions of pixel, so PORDER/PCOEFF still hold the equivalent polynomial; legendre/chebyshev also\nwrite WCFUNC and their own coefficients NCOEFF_i (MOS: WCFUNxx, NCFi_Sxx), pixels 0..WCXMAX mapped to [-1,1].')
        self._options.setdefault('wavecal_blind_scale_range', '0.5,2')
        self._optioninfo.setdefault('wavecal_blind_scale_range', 'Range of scales searched by the pattern and blind fallbacks, as factors of wavelength_scale_guess')
        self._options.setdefault('wavecal_min_lines', 0)
        self._optioninfo.setdefault('wavecal_min_lines', 'Fewest lines a wavelength solution may be fit with and still be accepted (also for the first-guess match;\nfallback solutions always need at least this many).  0 = automatic, max(8, 2*(fit_order+1)): a fit with\nonly fit_order+1 lines has zero residual and is graded excellent even when wrong.')
        self._options.setdefault('wavecal_initial_method', 'guess')
        self._optioninfo.setdefault('wavecal_initial_method', 'How the first solution of each slitlet is found.  guess = the configured guess (wavelength_scale_guess,\nmin/max_wavelength) and the 3 brightest lines matched against the line-list template;\nvote = the line-identification vote (no reliable scale or line intensities needed; see\nwavecal_vote_*), then the configured guess judged like a fallback, then the\nwavecal_fallback methods.  Recipes: guess only = guess + wavecal_fallback none; vote only = vote +\nwavecal_vote_guess_gate none + wavecal_fallback none; guess, vote on a failure = guess + wavecal_fallback vote\n(or learned,neighbor,trend,vote,pattern,blind).')
        self._options.setdefault('wavecal_vote_scale_range', '0.33,3')
        self._optioninfo.setdefault('wavecal_vote_scale_range', 'Range of mean dispersions searched by the vote, as factors of wavelength_scale_guess')
        self._options.setdefault('wavecal_vote_min_significance', 10)
        self._optioninfo.setdefault('wavecal_vote_min_significance', 'A vote solution is used only if -log10 of the chance of matching that many peaks with list lines,\ntimes the number of hypotheses searched, is at least this')
        self._options.setdefault('wavecal_vote_guess_gate', 'fallback')
        self._optioninfo.setdefault('wavecal_vote_guess_gate', 'With wavecal_initial_method = vote: how the configured guess, tried after a vote that finds nothing, is judged.\nfallback = like every fallback (graded satisfactory or better, enough lines); primary = like wavecal_initial_method = guess\n(enough lines and a dispersion near the guess, any grade), which keeps the marginal and poor solutions guess mode would keep; none = vote only, the configured guess is not tried after the vote.\nSee also wavecal_initial_method / wavecal_fallback for guess only, vote only and guess-then-vote.')
        self._options.setdefault('wavecal_vote_use_guess_shape', 'yes')
        self._optioninfo.setdefault('wavecal_vote_use_guess_shape', 'If wavelength_scale_guess is a polynomial, the vote uses its shape (not its scale) to straighten\nthe cut before searching')
        self._options.setdefault('wavecal_max_scale_deviation', 0.5)
        self._optioninfo.setdefault('wavecal_max_scale_deviation', 'A solution found with the configured guess whose mean dispersion differs from the guess by more than\nthis fraction is rejected (and the wavecal_fallback guesses tried) - it matched the wrong lines.  0 = no check.')
        self._options.setdefault('wavecal_quality_thresholds', '0.1,0.2,0.3,0.4')
        self._optioninfo.setdefault('wavecal_quality_thresholds', 'RMS of each wavelength fit in PIXELS separating excellent, good, satisfactory,\nmarginal and poor (printed per slitlet, in the qa_*.dat file and the WCQUAL header keyword)')
        self._options.setdefault('write_noisemaps', 'no')
        self._options.setdefault('write_plots', 'no')
    #end setDefaultOptions

    ## Wavelength Calibrate data
    def wavelengthCalibrate(self, fdu, calibs):
        ###*** For purposes of wavelengthCalibrate algorithm, X = dispersion direction and Y = cross-dispersion direction ***###
        #Read options
        doIndividualSlitlets = False
        if (self.getOption("calibrate_slitlets_individually", fdu.getTag()).lower() == "yes"):
            doIndividualSlitlets = True
        useArclamps = False
        if (self.getOption("use_arclamps", fdu.getTag()).lower() == "yes"):
            useArclamps = True
        n_brightest_lines = int(self.getOption("n_brightest_lines", fdu.getTag()))
        n_brightest_data = int(self.getOption("n_brightest_data", fdu.getTag()))
        min_separation = int(self.getOption("min_bright_line_separation", fdu.getTag()))
        bl_min = int(self.getOption("bright_line_searchbox_min", fdu.getTag()))
        bl_max = int(self.getOption("bright_line_searchbox_max", fdu.getTag()))
        min_intensity_pct = float(self.getOption("min_intensity_percent", fdu.getTag()))/100.0
        use_tolerance = False
        if (self.getOption("max_shift_tolerance", fdu.getTag()) is not None):
            use_tolerance = True
            shift_tol = int(self.getOption("max_shift_tolerance", fdu.getTag()))
        resampleCommonScale = False
        if (self.getOption("resample_to_common_scale", fdu.getTag()).lower() == "yes"):
            resampleCommonScale = True
        writeCalibs = False
        if (self.getOption("write_calib_output", fdu.getTag()).lower() == "yes"):
            writeCalibs = True
        useInitialOnFail = False
        if (self.getOption("use_initial_guess_on_fail", fdu.getTag()).lower() == "yes"):
            useInitialOnFail = True
        debugSlitlets = False
        if (self.getOption("slitlets_to_debug", fdu.getTag()) is not None):
            debugSlitlets = True
            slitletsToDebug = self.getOption("slitlets_to_debug", fdu.getTag()).split(",")
            try:
                for j in range(len(slitletsToDebug)):
                    slitletsToDebug[j] = int(slitletsToDebug[j].strip())
            except Exception as ex:
                print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Misformatted option slitlets_to_debug: "+self.getOption("slitlets_to_debug", fdu.getTag()))
                self._log.writeLog(__name__, "Misformatted option slitlets_to_debug: "+self.getOption("slitlets_to_debug", fdu.getTag()), type=fatboyLog.WARNING)
        plotSlitlets = False
        if (self.getOption("slitlets_to_write_plots", fdu.getTag()) is not None):
            plotSlitlets = True
            slitletsToPlot = self.getOption("slitlets_to_write_plots", fdu.getTag()).split(",")
            try:
                for j in range(len(slitletsToPlot)):
                    slitletsToPlot[j] = int(slitletsToPlot[j].strip())
            except Exception as ex:
                print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Misformatted option slitlets_to_write_plots: "+self.getOption("slitlets_to_write_plots", fdu.getTag()))
                self._log.writeLog(__name__, "Misformatted option slitlets_to_write_plots: "+self.getOption("slitlets_to_write_plots", fdu.getTag()), type=fatboyLog.WARNING)

        #Defaults for longslit - treat whole image as 1 slit
        nslits = 1
        ylos = [0]
        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            yhis = [fdu.getShape()[0]]
        else:
            yhis = [fdu.getShape()[1]]
        slitmask = None
        if (fdu._specmode != fdu.FDU_TYPE_LONGSLIT and 'slitmask' in calibs):
            ###MOS/IFU data -- get slitmask
            #Use calibration frame slitmask, which corresponds to master lamp and clean sky
            #And not "slitmask" property of each FDU which has been shifted and added and has different shape
            slitmask = calibs['slitmask']
            if (doIndividualSlitlets):
                if (not slitmask.hasProperty("nslits")):
                    slitmask.setProperty("nslits", int(slitmask.getData(force_cpu=True).max()))
                nslits = slitmask.getProperty("nslits")
                if (slitmask.hasProperty("regions")):
                    (ylos, yhis, slitx, slitw) = slitmask.getProperty("regions")
                else:
                    #Use helper method to all ylo, yhi for each slit in each frame
                    (ylos, yhis, slitx, slitw) = findRegions(slitmask.getData(), nslits, fdu, gpu=self._fdb.getGPUMode(), log=self._log)
                    slitmask.setProperty("regions", (ylos, yhis, slitx, slitw))
            else:
                #doIndividualSlitlets = False - treat MOS data as 1 slit
                nslits = 1
                b = np.where(slitmask.getData() != 0)
                if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                    ylos = [b[0].min()]
                    yhis = [b[0].max()]
                else:
                    ylos = [b[1].min()]
                    yhis = [b[1].max()]

        useWCfile = False
        wcfile = self.getOption("wavelength_calibration_file", fdu.getTag())
        if (fdu.hasProperty("wavelength_calibration_file")):
            #If this individual fdu has a property wavelength_calibration_file, it overrides option
            wcfile = fdu.getProperty("wavelength_calibration_file")
        if (wcfile is not None):
            if (os.access(wcfile, os.F_OK) or os.access(self._datadir+"/config/"+wcfile, os.F_OK)):
                wcinfo = self.readWavelengthCalibrationFile(wcfile, nslits, fdu)
                if (wcinfo is not None):
                    useWCfile = True
            else:
                print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Could not find wavelength_calibration_file "+wcfile+" for "+fdu.getFullId()+"!")
                self._log.writeLog(__name__, "Could not find wavelength_calibration_file "+wcfile+" for "+fdu.getFullId()+"!", type=fatboyLog.WARNING)

        if (not useWCfile):
            #Read other options only if not using a wc file!
            fit_order = int(self.getOption("fit_order", fdu.getTag()))
            max_wavelength = float(self.getOption("max_wavelength", fdu.getTag()))
            min_wavelength = float(self.getOption("min_wavelength", fdu.getTag()))
            min_threshold = float(self.getOption("min_threshold", fdu.getTag()))
            n_segments = int(self.getOption("n_segments", fdu.getTag()))
            min_lines_nonlinear = int(self.getOption("min_lines_to_refine_nonlinear_guess", fdu.getTag()))
            line_list = self.getOption("line_list", fdu.getTag())
            if (line_list is None):
                print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: No line_list given for "+fdu.getFullId()+"! Discarding Image!")
                self._log.writeLog(__name__, "No line_list given for "+fdu.getFullId()+"! Discarding Image!", type=fatboyLog.ERROR)
                #disable this FDU
                fdu.disable()
                return
            if (not os.access(line_list, os.F_OK) and not os.access(self._datadir+"/linelists/"+line_list, os.F_OK)):
                print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: Could not find line_list "+line_list+" for "+fdu.getFullId()+"! Discarding Image!")
                self._log.writeLog(__name__, "Could not find line_list "+line_list+" for "+fdu.getFullId()+"! Discarding Image!", type=fatboyLog.ERROR)
                #disable this FDU
                fdu.disable()
                return
            wavelength_scale_guess = self.getOption("wavelength_scale_guess", fdu.getTag())
            if (wavelength_scale_guess is None):
                try:
                    lambda1 = float(self.getOption("wavelength_line_1", fdu.getTag()))
                    lambda2 = float(self.getOption("wavelength_line_2", fdu.getTag()))
                    delta = float(self.getOption("wavelength_line_separation", fdu.getTag()))
                    #Allow to be negative
                    wavelength_scale_guess = (lambda1-lambda2)/delta
                except Exception as ex:
                    print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: No wavelength_scale_guess or (wavelength_line_1, wavelength_line_2, and wavelength_line_separation) found for "+fdu.getFullId()+"! Discarding Image!")
                    self._log.writeLog(__name__, "No wavelength_scale_guess or (wavelength_line_1, wavelength_line_2, and wavelength_line_separation) found for "+fdu.getFullId()+"! Discarding Image!", type=fatboyLog.ERROR)
                    #disable this FDU
                    fdu.disable()
                    return
            else:
                wavelength_scale_guess = wavelength_scale_guess.split()
                for j in range(len(wavelength_scale_guess)):
                    wavelength_scale_guess[j] = float(wavelength_scale_guess[j])

        #Next check for master arclamp frame or clean sky frame to rectify skylines
        #These should have been found above and added to calibs dict
        skyFDU = None
        if (useArclamps):
            if ('masterLamp' in calibs):
                skyFDU = calibs['masterLamp']
                print("wavelengthCalibrateProcess::wavelengthCalibrate> Using master ARCLAMP "+skyFDU.getFullId())
                self._log.writeLog(__name__, "Using master ARCLAMP "+skyFDU.getFullId())
            else:
                print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Could not find master arclamp associated with "+fdu.getFullId()+"! Attempting to use clean sky frame for wavelength calibration!")
                self._log.writeLog(__name__, "Could not find master arclamp associated with "+fdu.getFullId()+"! Attempting to use clean sky frame for wavelength calibration!", type=fatboyLog.WARNING)
                useArclamps = False
        if (skyFDU is None and 'cleanSky' in calibs):
            #Either use_arclamps = no or master arclamp not found
            skyFDU = calibs['cleanSky']
            print("wavelengthCalibrateProcess::wavelengthCalibrate> Using master CLEAN SKY "+skyFDU.getFullId())
            self._log.writeLog(__name__, "Using master CLEAN SKY "+skyFDU.getFullId())
        if (skyFDU is None):
            print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: Could not find clean sky frame associated with "+fdu.getFullId()+"! Discarding Image!")
            self._log.writeLog(__name__, "Could not find clean sky frame associated with "+fdu.getFullId()+"! Discarding Image!", type=fatboyLog.ERROR)
            #disable this FDU
            fdu.disable()
            return

        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            xsize = fdu.getShape()[1]
            ysize = fdu.getShape()[0]
        elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
            ##xsize should be size across dispersion direction
            xsize = fdu.getShape()[0]
            ysize = fdu.getShape()[1]

        #Create output dir if it doesn't exist
        outdir = str(self._fdb.getParam("outputdir", fdu.getTag()))
        if (not os.access(outdir+"/wavelengthCalibrated", os.F_OK)):
            os.mkdir(outdir+"/wavelengthCalibrated",0o755)

        #Create new header dict
        wcHeader = dict()
        #Get sky data for qadata
        qadata = skyFDU.getData().copy()
        #Create fitParams list to store fit parameters for resampling data
        fitParams = []
        #Create qaParams list to store qa data on nlines fit and sigma
        qaParams = []
        minLambda = None #set minLambda to None here so it can be checked later in case first slit is not fit
        minLambdaList = []
        maxLambdaList = []
        coeffs = []

        #Auto-trim for longslit data
        if (fdu._specmode == fdu.FDU_TYPE_LONGSLIT):
            if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                y = skyFDU.getData().copy().sum(1)
            elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
                y = skyFDU.getData().copy().sum(0)
            #illumination_profile: the illuminated slit usually covers most of a longslit sky cut
            trimsec = extractSpectra(y, sigma=5, width=5, nspec=1, illumination_profile=True)
            if (trimsec is not None and (trimsec[0][1]-trimsec[0][0]) > ysize/10):
                ylos = [trimsec[0][0]]
                yhis = [trimsec[0][1]]
                print("wavelengthCalibrateProcess::wavelengthCalibrate> Auto-trimmed to use section "+str(trimsec[0]))
                self._log.writeLog(__name__, "Auto-trimmed to use section "+str(trimsec[0]))

        #Calibrated 1-d cuts and their solutions, used to guess the range of slitlets that fail to match
        solvedCuts = []
        #Second pass: once every slitlet has been tried, slitlets that failed or were graded wavecal_retry_grade or
        #worse are tried again with guesses from all the calibrated slitlets.  segState[(j, seg)] remembers the first
        #pass: its solution (or None), its grade and the positions of its entries in fitParams, minLambdaList and qaParams.
        segState = dict()
        #Intensities of line-list lines measured in the calibrated slitlets, per line list: {index: [(j, seg, value)]}
        lineMeasures = dict()
        #Offsets of the matched lines from the solutions, per line list: {index: [(j, seg, offset, offset in px)]}
        lineOffsets = dict()
        fallbackMethods = [m.strip().lower() for m in str(self.getOption("wavecal_fallback", fdu.getTag())).split(",") if m.strip().lower() not in ["", "none"]]
        #wavecal_initial_method = vote: the vote comes first, then the configured guess (judged like a fallback), then
        #the fallbacks
        initialVote = (str(self.getOption("wavecal_initial_method", fdu.getTag())).lower() == "vote")
        if (initialVote):
            #wavecal_vote_guess_gate = none: vote only, the configured guess is not tried at all
            if (str(self.getOption("wavecal_vote_guess_gate", fdu.getTag())).lower() == "none"):
                fallbackMethods = ["vote"]+[m for m in fallbackMethods if m not in ["vote", "guess"]]
            else:
                fallbackMethods = ["vote", "guess"]+[m for m in fallbackMethods if m not in ["vote", "guess"]]
        retryGrade = str(self.getOption("wavecal_retry_grade", fdu.getTag())).lower()
        gradeRank = {"excellent": 0, "good": 1, "satisfactory": 2, "marginal": 3, "poor": 4}
        retrySet = set()
        nchanged = 0
        scaleAfterFirstPass = None
        schedule = [(j, 1) for j in range(nslits)]
        ischedule = 0
        #wavecal_echelle_2d: solve all orders at once; each slitlet then takes its order's solution instead of matching
        echelleCands = None
        if (str(self.getOption("wavecal_echelle_2d", fdu.getTag())).lower() == "yes"):
            if (useWCfile):
                echelleList = self.getWCParam(wcinfo, 'line_list', 0)
            else:
                echelleList = line_list
            echelleCands = self.echelle2DCalibrate(fdu, skyFDU, slitmask, nslits, ylos, yhis, doIndividualSlitlets, echelleList)
            if (echelleCands is not None):
                #no second pass: every order has its solution
                fallbackMethods = []
        #A fallback match narrows the wavelength range for its own slitlet only; restore it for the next one
        if (not useWCfile):
            origMinWavelength = min_wavelength
            origMaxWavelength = max_wavelength
        #Loop over nslits (passNum 1), then the slitlets scheduled for a second pass (passNum 2)
        while (ischedule < len(schedule)):
            (j, passNum) = schedule[ischedule]
            ischedule += 1
            #Reset scale to original wavelength_scale_guess in each iteration
            if (not useWCfile):
                scale = wavelength_scale_guess[0]
                fit_order = int(self.getOption("fit_order", fdu.getTag()))
                nonlinear = False
                if (len(wavelength_scale_guess) > 1):
                    nonlinear = True
                    #Create coeffs list with 0 constant term
                    coeffs = [0]
                    coeffs.extend(wavelength_scale_guess)
            else:
                n_segments = self.getWCParam(wcinfo, 'n_segments', j)
            #mult_seg = True if multiple segments
            mult_seg = (n_segments > 1)
            if (passNum == 1):
                fitParams.append([]) #Append new np.empty list for this order

            #Check slitlets_to_debug
            if (debugSlitlets):
                if ((j+1) in slitletsToDebug):
                    self.setOption("debug_mode", "yes")
                else:
                    self.setOption("debug_mode", "no")
            #Check slitlets_to_write_plots
            if (plotSlitlets):
                if ((j+1) in slitletsToPlot):
                    self.setOption("write_plots", "yes")
                else:
                    self.setOption("write_plots", "no")

            #Now loop over segments.  If n_segments == 1, this loop will only be done once (most data)
            for seg in range(n_segments):
                if (passNum == 2 and (j, seg) not in retrySet):
                    continue
                #Fail cleanly: an unexpected error in one slitlet/segment is logged and that order skipped,
                #keeping the per-segment lists aligned so the other slitlets and the header are unaffected
                segFitStart = len(fitParams[j])
                segLambdaStart = len(minLambdaList)
                segQaStart = len(qaParams)
                if (passNum == 1):
                    segState[(j, seg)] = {"cand": None, "quality": "failed", "pos": (segFitStart, segLambdaStart, segQaStart)}
                pass_name = " for order "+str(j+1)+" of "
                if (not useWCfile):
                    min_wavelength = origMinWavelength
                    max_wavelength = origMaxWavelength
                usedFallback = False
                try:
                    pass_name = " for order "+str(j+1)+" of "
                    #define output specfile, residfile
                    specfile = outdir+"/wavelengthCalibrated/spec_"+fdu._id
                    residfile = outdir+"/wavelengthCalibrated/resid_"+fdu._id
                    if (nslits > 1):
                        #Append slit number
                        specfile += "_slitlet_"+str(j+1)
                        residfile += "_slitlet_"+str(j+1)
                    if (mult_seg):
                        pass_name = " for order "+str(j+1)+", segment "+str(seg+1)+" of "
                        #Append segment number
                        specfile += "_segment_"+str(seg+1)
                        residfile += "_segment_"+str(seg+1)
                    specfile += ".dat"
                    residfile += ".dat"

                    if (useWCfile):
                        #Update options for this slit (or entire image) if using wc file
                        fit_order = self.getWCParam(wcinfo, 'fit_order', j, mult_seg, seg)
                        max_wavelength = self.getWCParam(wcinfo, 'max_wavelength', j, mult_seg, seg)
                        min_wavelength = self.getWCParam(wcinfo, 'min_wavelength', j, mult_seg, seg)
                        min_threshold = self.getWCParam(wcinfo, 'min_threshold', j, mult_seg, seg)
                        min_lines_nonlinear = self.getWCParam(wcinfo, 'min_lines_nonlinear', j, mult_seg, seg)
                        line_list = self.getWCParam(wcinfo, 'line_list', j, mult_seg, seg)
                        scale_guess = self.getWCParam(wcinfo, 'wavelength_scale_guess', j, mult_seg, seg)

                        scale = scale_guess[0]
                        nonlinear = False
                        if (len(scale_guess) > 1):
                            nonlinear = True
                        #Create coeffs list with 0 constant term
                        coeffs = [0]
                        coeffs.extend(scale_guess)
                        if (line_list is None):
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: Could not find line_list "+line_list+pass_name+fdu.getFullId()+"! Skipping order!")
                            self._log.writeLog(__name__, "Could not find line_list "+line_list+pass_name+fdu.getFullId()+"! Skipping order!", type=fatboyLog.ERROR)
                            if (passNum == 1):
                                fitParams[j].append([])
                                minLambdaList.append(0)
                                maxLambdaList.append(xsize-1)
                                qaParams.append(str(j+1)+"\t"+str(seg+1)+"\t0\t0\t-\t-\t-\t[]\t-\t-\tfailed: no line list\t-")
                            continue
                        if (scale is None):
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: No wavelength_scale_guess "+pass_name+fdu.getFullId()+"! Skipping order!")
                            self._log.writeLog(__name__, "No wavelength_scale_guess "+pass_name+fdu.getFullId()+"! Skipping order!", type=fatboyLog.ERROR)
                            if (passNum == 1):
                                fitParams[j].append([])
                                minLambdaList.append(0)
                                maxLambdaList.append(xsize-1)
                                qaParams.append(str(j+1)+"\t"+str(seg+1)+"\t0\t0\t-\t-\t-\t[]\t-\t-\tfailed: no wavelength_scale_guess\t-")
                            continue

                    (masterWave, masterFlux, masterFlag) = self.readLineList(line_list)
                    if (nslits > 1):
                        if (mult_seg):
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> Finding wavelength solution to slitlet "+str(j+1)+", segment "+str(seg+1)+"...")
                            self._log.writeLog(__name__, "Finding wavelength solution to slitlet "+str(j+1)+", segment "+str(seg+1)+"...")
                        else:
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> Finding wavelength solution to slitlet "+str(j+1)+"...")
                            self._log.writeLog(__name__, "Finding wavelength solution to slitlet "+str(j+1)+"...")

                    #Take 1-d cut of skyFDU (cleanSky or masterLamp) data
                    #Ensure no negative index values
                    if (ylos[j] < 0):
                        ylos[j] = 0
                    currMask = None

                    #Select kernel for 2d median
                    kernel2d = fatboyclib.median2d
                    if (self._fdb.getGPUMode()):
                        #Use GPU for medians
                        kernel2d=gpumedian2d

                    #Use xstride to split into equal length segments here
                    if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                        xstride = skyFDU.getShape()[1]//n_segments
                        sxlo = xstride*seg
                        sxhi = xstride*(seg+1)
                        slit = skyFDU.getData()[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi].copy()
                        if (slitmask is not None):
                            #Apply mask to slit - based on if individual slitlets are being calibrated or not
                            if (doIndividualSlitlets):
                                currMask = slitmask.getData()[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi] == (j+1)
                            else:
                                currMask = slitmask.getData()[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi] != 0
                            #Match the mask to the slit's array type; cp only exists (and is only needed) in GPU mode
                            if (isinstance(slit, np.ndarray)):
                                if (not isinstance(currMask, np.ndarray)):
                                    currMask = cp.asnumpy(currMask)
                                slit *= currMask
                            else:
                                slit *= cp.asarray(currMask)
                        if (int(ylos[j]) == int(yhis[j])):
                            oned = slit.ravel()
                        elif (self._fdb.getGPUMode()):
                            #Use GPU
                            oned = gpu_arraymedian(slit, axis="Y", nonzero=True, kernel2d=kernel2d, even=True)
                        else:
                            #Use CPU
                            oned = kernel2d(slit.transpose().copy(), nonzero=True, even=True)
                    elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
                        xstride = skyFDU.getShape()[0]//n_segments
                        sxlo = xstride*seg
                        sxhi = xstride*(seg+1)
                        slit = skyFDU.getData()[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)].copy()
                        if (slitmask is not None):
                            #Apply mask to slit - based on if individual slitlets are being calibrated or not
                            if (doIndividualSlitlets):
                                currMask = slitmask.getData()[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)] == (j+1)
                            else:
                                currMask = slitmask.getData()[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)] != 0
                            #Match the mask to the slit's array type; cp only exists (and is only needed) in GPU mode
                            if (isinstance(slit, np.ndarray)):
                                if (not isinstance(currMask, np.ndarray)):
                                    currMask = cp.asnumpy(currMask)
                                slit *= currMask
                            else:
                                slit *= cp.asarray(currMask)
                        if (int(ylos[j]) == int(yhis[j])):
                            oned = slit.ravel()
                        else:
                            oned = gpu_arraymedian(slit, axis="X", nonzero=True, kernel2d=kernel2d)

                    #Filter the 1-d cut!
                    #Use quartile instead of median to get better estimate of background levels!
                    #Use 2 passes of quartile filter
                    badpix = oned == 0 #First find bad pixels
                    #Correct for big negative values
                    oned[np.where(oned < -100)] = 1.e-6
                    for i in range(2):
                        tempcut = np.zeros(len(oned))
                        nh = 25-badpix[:51].sum()//2 #Instead of defaulting to 25 for quartile, use median of bottom half of *nonzero* pixels
                        for k in range(25):
                            #tempcut[k] = oned[k] - gpu_arraymedian(oned[:51],nonzero=True,nhigh=25)
                            tempcut[k] = oned[k] - gpu_arraymedian(oned[:51],nonzero=True,nhigh=nh)
                        for k in range(25,len(oned)-25):
                            nh = 25-badpix[k-25:k+26].sum()//2
                            tempcut[k] = oned[k] - gpu_arraymedian(oned[k-25:k+26],nonzero=True,nhigh=nh)
                        nh = 25-badpix[len(oned)-50:].sum()//2
                        for k in range(len(oned)-25,len(oned)):
                            tempcut[k] = oned[k] - gpu_arraymedian(oned[len(oned)-50:],nonzero=True,nhigh=nh)
                        #Set zero values to small positive number to avoid being flagged
                        tempcut[tempcut == 0] = 1.e-6
                        #Correct for big negative values
                        tempcut[np.where(tempcut < -100)] = 1.e-6
                        oned = tempcut
                    #Set bad pixels back to 0
                    oned[badpix] = 0
                    oned[:10] = 0
                    oned[-10:] = 0

                    #Find brightest line in image
                    blref = np.where(oned == np.max(oned))[0][0]
                    maxPeak = np.max(oned)
                    #Fit a Gaussian to find shape.  Square data first to ensure that
                    #bright line dominates fit
                    refCut = oned[max(blref-10,0):blref+11]**2
                    p = np.zeros(4, dtype=np.float64)
                    p[0] = np.max(refCut)
                    p[1] = 10
                    p[2] = 2
                    p[3] = gpu_arraymedian(refCut, nonzero=True)
                    try:
                        lsq = leastsq(gaussResiduals, p, args=(np.arange(len(refCut), dtype=np.float64), refCut))
                        #Multiply by sqrt(2) because we fit squared data.  This will
                        #give us the width of the emission lines.
                        gaussWidth = abs(lsq[0][2]*math.sqrt(2))
                    except Exception as ex:
                        #(used to fall through to lsq from the previous slitlet, or a NameError on the first)
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> WARNING: leastsq fit failed at pixel "+str(blref)+"; Using gaussWidth=1.5.")
                        self._log.writeLog(__name__, "leastsq fit failed at pixel "+str(blref)+"; Using gaussWidth=1.5.", type=fatboyLog.WARNING)
                        gaussWidth = 1.5
                    if (gaussWidth > 2.5):
                        gaussWidth = 1.5
                        #If its a broad line for some reason, use 1.5 as default
                    elif (gaussWidth > 2):
                        gaussWidth = 1.75

                    if (min_wavelength > max_wavelength):
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> WARNING: min wavelength "+str(min_wavelength)+" is greater than max wavelength "+str(max_wavelength)+"!  Flipping them and proceeding...")
                        self._log.writeLog(__name__, "min wavelength "+str(min_wavelength)+" is greater than max wavelength "+str(max_wavelength)+"!  Flipping them and proceeding...", type=fatboyLog.WARNING)
                        tmp = min_wavelength
                        min_wavelength = max_wavelength
                        max_wavelength = tmp

                    echelleCand = None
                    if (echelleCands is not None and not mult_seg):
                        echelleCand = echelleCands.get(j)
                    if (echelleCand is not None):
                        #The template below spans this order's 2-D solution
                        lamEnds = polyFunction(echelleCand["coeffs"], np.array([0., len(oned)-1.]), echelleCand["fit_order"])
                        min_wavelength = float(np.min(lamEnds))
                        max_wavelength = float(np.max(lamEnds))
                        scale = echelleCand["scale"]
                        nonlinear = False
                        coeffs = [0, scale]
                    #Create 1st guess at dummy 1-d cuts and add gaussians for each line in line list
                    (dummySize, dummyFlux, dummyWave, dummyOrder) = self.buildDummySpectrum(min_wavelength, max_wavelength, scale, nonlinear, coeffs, masterFlux, masterWave, gaussWidth)
                    if (passNum == 1 and dummyFlux[100:-100].max() == 0):
                        #If this happened, no lines were found in the given wavelength range!  Print error and skip slitlet
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: No lines found in wavelength range ["+str(min_wavelength)+":"+str(max_wavelength)+"] "+pass_name+fdu.getFullId()+"! Skipping order!")
                        self._log.writeLog(__name__, "No lines found in wavelength range ["+str(min_wavelength)+":"+str(max_wavelength)+"] "+pass_name+fdu.getFullId()+"! Skipping order!", type=fatboyLog.ERROR)
                        qaParams.append(str(j+1)+"\t"+str(seg+1)+"\t0\t0\t-\t-\t-\t[]\t-\t-\tfailed: no lines in range\t-")
                        if (useInitialOnFail):
                            #Update header info
                            if (len(coeffs) == 0):
                                coeffs = [0]
                            coeff_order = len(coeffs)-1
                            coeffs[0] = min_wavelength
                            if (scale < 0):
                                coeffs[0] = max_wavelength
                            if ((j == 0 and seg == 0) or minLambda is None):
                                #Update CTYPE on first pass
                                wcHeader['CTYPE'] = 'WAVE-PLY'
                                if (scale > 0):
                                    minLambda = polyFunction(coeffs, 0, coeff_order)
                                    maxLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                else:
                                    maxLambda = polyFunction(coeffs, 0, coeff_order)
                                    minLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                minLambdaList.append(minLambda)
                                maxLambdaList.append(maxLambda)
                            else:
                                if (scale > 0):
                                    localMinLambda = polyFunction(coeffs, 0, coeff_order)
                                    localMaxLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                else:
                                    localMaxLambda = polyFunction(coeffs, 0, coeff_order)
                                    localMinLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                minLambda = min(minLambda,  localMinLambda)
                                maxLambda = max(maxLambda,  localMaxLambda)
                                minLambdaList.append(localMinLambda)
                                maxLambdaList.append(localMaxLambda)

                            if (nslits == 1 and not mult_seg):
                                #If only one slit, use PORDER and PCOEFF_i
                                wcHeader['PORDER'] = coeff_order
                                wcHeader['NSEG_01'] = 1
                                for i in range(coeff_order+1):
                                    wcHeader['PCOEFF_'+str(i)] = coeffs[i]
                            else:
                                #Use PORDERxx and PCFi_Sxx
                                slitStr = str(j+1)
                                if (j+1 < 10):
                                    slitStr = '0'+slitStr
                                wcHeader['NSEG_'+slitStr] = n_segments
                                if (not mult_seg):
                                    wcHeader['PORDER'+slitStr] = coeff_order
                                    for i in range(coeff_order+1):
                                        wcHeader['PCF'+str(i)+'_S'+slitStr] = coeffs[i]
                                else:
                                    #Multiple segments, use hierarchical keywords PORDER_xx_SEGy and PCFi_Sxx_SEGy
                                    slitStr += '_SEG' + str(seg)
                                    wcHeader['HIERARCH PORDER'+slitStr] = coeff_order
                                    for i in range(coeff_order+1):
                                        wcHeader['HIERARCH PCF'+str(i)+'_S'+slitStr] = coeffs[i]
                            fitParams[j].append(coeffs) #Use initial guess
                        else:
                            #Add np.empty list to fitParams
                            fitParams[j].append([])
                            minLambdaList.append(0)
                            maxLambdaList.append(xsize-1)
                        continue

                    #Scale template
                    if (passNum == 1 or (len(dummyFlux) > 200 and dummyFlux[100:-100].max() > 0)):
                        fluxScale = oned[100:-100].max()/dummyFlux[100:-100].max()
                    else:
                        fluxScale = 1.0
                    dummyFlux *= fluxScale
                    #Set zero values to small positive number so they're not considered flagged
                    dummyFlux[dummyFlux == 0] = 1.e-6
                    #Correct for big negative values
                    dummyFlux[np.where(dummyFlux < -100)] = 1.e-6

                    #Find n_brightest_data (default 3) brightest lines in image, n_brightest_lines (default 14) brightest in template
                    (wclines, wccentroids, lineParams, lineWidths, linePeaks) = self.findDataLines(oned, gaussWidth, n_brightest_data, bl_min, bl_max, min_separation)

                    #Find n_brightest_lines (default 14) brightest lines in "dummy" template
                    (dlines, dpeak, dwave) = self.findTemplateLines(dummyFlux, dummyWave, masterWave, n_brightest_lines, gaussWidth)


                    #This cut and the fit settings, for trying other guesses (wavecal_fallback)
                    ctx = {"fdu": fdu, "oned": oned, "wclines": wclines, "wccentroids": wccentroids, "lineParams": lineParams, "lineWidths": lineWidths, "linePeaks": linePeaks, "masterWave": masterWave, "masterFlux": masterFlux, "masterFlag": masterFlag, "gaussWidth": gaussWidth, "n_brightest_lines": n_brightest_lines, "fit_order": fit_order, "min_lines_nonlinear": min_lines_nonlinear, "min_threshold": min_threshold, "min_intensity_pct": min_intensity_pct, "use_tolerance": use_tolerance, "shift_tol": (shift_tol if use_tolerance else None), "pass_name": pass_name}
                    configGuess = (min_wavelength, max_wavelength, scale, nonlinear, list(coeffs))
                    learnedFlux = None
                    if (line_list in lineMeasures and len(lineMeasures[line_list]) > 0):
                        learnedFlux = self.learnedLineFlux(masterFlux, lineMeasures[line_list])
                    cand = None
                    failReason = "3 brightest lines not matched"
                    if (echelleCand is not None):
                        #wavecal_echelle_2d
                        cand = echelleCand
                        print("\tOrder "+str(int(cand["order"]))+": solution from the 2-D echelle fit, "+str(len(cand["reflines"]))+" lines in this order")
                        self._log.writeLog(__name__, "Order "+str(int(cand["order"]))+": solution from the 2-D echelle fit, "+str(len(cand["reflines"]))+" lines in this order", printCaller=False, tabLevel=1)
                    elif (passNum == 1):
                        success = False
                        if (initialVote):
                            failReason = "fallback: no significant line vote"
                        else:
                            #Use helper method to match 3 brightest lines in image with
                            #corresponding lines in template
                            (success, currLines, dumPeak, idx) = self.match3BrightestLines(coeffs, dlines, dpeak, dwave, dummyFlux, dummyOrder, dummyWave, fdu, oned, nonlinear, scale, usePlot, wccentroids, wclines)
                            if (success):
                                #oned = one-d cut of image; match the remaining lines and fit the solution
                                cand = self.solveFromMatch(fdu, oned, currLines, dumPeak, idx, wclines, wccentroids, lineParams, lineWidths, linePeaks, dummySize, dummyFlux, dummyWave, dummyOrder, fluxScale, masterWave, masterFlux, masterFlag, gaussWidth, scale, nonlinear, coeffs, min_wavelength, max_wavelength, min_lines_nonlinear, min_threshold, min_intensity_pct, use_tolerance, (shift_tol if use_tolerance else None), fit_order, pass_name)
                                (cand["rmsWave"], cand["rmsPix"], cand["quality"], cand["coverage"]) = self.wavecalQuality(cand["coeffs"], cand["fit_order"], cand["reflines"], cand["residLines"], len(oned), fdu)
                                cand["label"] = None
                                reject = self.primaryRejection(cand, scale, len(oned), fdu)
                                if (reject is not None):
                                    msg = "Rejecting the solution from the configured guess"+pass_name+fdu.getFullId()+" ("+cand["quality"]+"): "+reject
                                    print("wavelengthCalibrateProcess::wavelengthCalibrate> "+msg)
                                    self._log.writeLog(__name__, msg, type=fatboyLog.WARNING)
                                    cand = None
                                    failReason = "fallback solution rejected: "+reject
                                    success = False
                        if (not success):
                            #Fallbacks for a bad initial guess (wavecal_fallback): the best good-enough solution from the
                            #first method that gives one
                            for alt in self.fallbackCandidates(ctx, fallbackMethods, j, seg, solvedCuts, configGuess, learnedFlux, scale):
                                if (cand is not None and alt["method"] != cand["method"]):
                                    break
                                if (self.acceptableFallback(alt)):
                                    if (self.betterSolution(alt, cand)):
                                        cand = alt
                                    continue
                                #A wrong guess can still match 3 lines in a dense line list
                                print("wavelengthCalibrateProcess::wavelengthCalibrate> Rejecting the solution from "+alt["label"]+pass_name+fdu.getFullId()+" ("+alt["quality"]+", "+str(len(alt["reflines"]))+" lines)")
                                self._log.writeLog(__name__, "Rejecting the solution from "+alt["label"]+pass_name+fdu.getFullId()+" ("+alt["quality"]+", "+str(len(alt["reflines"]))+" lines)", type=fatboyLog.WARNING)
                                failReason = "fallback solution "+alt["quality"]
                    else:
                        #Second pass: try the fallbacks with what all the calibrated slitlets tell us now, and keep a
                        #solution only if it is better than the first pass's (see betterSolution)
                        prev = segState[(j, seg)]["cand"]
                        others = [sc for sc in solvedCuts if not (sc[0] == j and sc[1] == seg)]
                        for alt in self.fallbackCandidates(ctx, fallbackMethods, j, seg, others, configGuess, learnedFlux, scale):
                            if (self.acceptableFallback(alt) and self.betterSolution(alt, (cand if cand is not None else prev))):
                                cand = alt
                                if (gradeRank[cand["quality"]] <= gradeRank["good"]):
                                    break
                        if (cand is None):
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> Second pass: no better solution"+pass_name+fdu.getFullId())
                            self._log.writeLog(__name__, "Second pass: no better solution"+pass_name+fdu.getFullId())
                            continue
                        prevText = "failed slitlet"
                        if (prev is not None):
                            prevText = prev["quality"]+" solution ("+formatNum(prev["rmsPix"])+" px, "+str(len(prev["reflines"]))+" lines)"
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> Second pass: replacing the "+prevText+pass_name+fdu.getFullId()+" with the solution from "+cand["label"])
                        self._log.writeLog(__name__, "Second pass: replacing the "+prevText+pass_name+fdu.getFullId()+" with the solution from "+cand["label"], type=fatboyLog.WARNING)
                        nchanged += 1
                    if (cand is None):
                        #Could not match 3 brightest lines
                        if (failReason.startswith("fallback")):
                            why = "3 brightest lines not matched with the configured guess"
                            if (initialVote):
                                why = "no significant line vote"
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: No acceptable solution "+pass_name+fdu.getFullId()+" ("+why+"; fallback solutions not good enough)! Skipping order!")
                            self._log.writeLog(__name__, "No acceptable solution "+pass_name+fdu.getFullId()+" ("+why+"; fallback solutions not good enough)! Skipping order!", type=fatboyLog.ERROR)
                        else:
                            print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: Could not match 3 brightest lines "+pass_name+fdu.getFullId()+"! Skipping order!")
                            self._log.writeLog(__name__, "Could not match 3 brightest lines "+pass_name+fdu.getFullId()+"! Skipping order!", type=fatboyLog.ERROR)
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> Check "+specfile+" for data.")
                        qaParams.append(str(j+1)+"\t"+str(seg+1)+"\t0\t0\t-\t-\t-\t[]\t-\t-\tfailed: "+failReason+"\t-")
                        self._log.writeLog(__name__, "Check "+specfile+" for data.")
                        #Output "spec" file
                        xs = np.arange(len(oned), dtype=np.float32)*scale+min_wavelength
                        if (scale < 0):
                            #Negative scale, need wavelenghts descending
                            xs = np.arange(len(oned), dtype=np.float32)*scale+max_wavelength
                        if (nonlinear):
                            xs = min_wavelength+polyFunction(coeffs, np.arange(len(oned), dtype=np.float32), dummyOrder)
                            if (polyFunction(coeffs, dummySize, dummyOrder) < 0):
                                #Negative scale, need wavelengths descending
                                xs = max_wavelength+polyFunction(coeffs, np.arange(len(oned), dtype=np.float32), dummyOrder)

                        dummyFlux = np.zeros(len(oned), dtype=np.float32)
                        dummyWave = xs
                        dummyFlux = self.populateDummyFlux(masterFlux, masterWave, dummyWave, dummyFlux, scale, gaussWidth)
                        #Scale template
                        dummyFlux *= fluxScale
                        f = open(specfile,'w')
                        f.write("#lambda\t1-d cut\tref\tfit\n")
                        for i in range(len(oned)):
                            f.write(str(xs[i])+'\t'+str(oned[i])+'\t'+str(dummyFlux[i])+'\t0.0\n')
                        f.close()
                        if (useInitialOnFail):
                            #Update header info
                            if (len(coeffs) == 0):
                                coeffs = [0]
                            coeff_order = len(coeffs)-1
                            coeffs[0] = min_wavelength
                            if (scale < 0):
                                coeffs[0] = max_wavelength
                            if ((j == 0 and seg == 0) or minLambda is None):
                                #Update CTYPE on first pass
                                wcHeader['CTYPE'] = 'WAVE-PLY'
                                if (scale > 0):
                                    minLambda = polyFunction(coeffs, 0, coeff_order)
                                    maxLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                else:
                                    maxLambda = polyFunction(coeffs, 0, coeff_order)
                                    minLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                minLambdaList.append(minLambda)
                                maxLambdaList.append(maxLambda)
                            else:
                                if (scale > 0):
                                    localMinLambda = polyFunction(coeffs, 0, coeff_order)
                                    localMaxLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                else:
                                    localMaxLambda = polyFunction(coeffs, 0, coeff_order)
                                    localMinLambda = polyFunction(coeffs, xstride-1, coeff_order)
                                minLambda = min(minLambda,  localMinLambda)
                                maxLambda = max(maxLambda,  localMaxLambda)
                                minLambdaList.append(localMinLambda)
                                maxLambdaList.append(localMaxLambda)

                            if (nslits == 1 and not mult_seg):
                                #If only one slit, use PORDER and PCOEFF_i
                                wcHeader['PORDER'] = coeff_order
                                wcHeader['NSEG_01'] = 1
                                for i in range(coeff_order+1):
                                    wcHeader['PCOEFF_'+str(i)] = coeffs[i]
                            else:
                                #Use PORDERxx and PCFi_Sxx
                                slitStr = str(j+1)
                                if (j+1 < 10):
                                    slitStr = '0'+slitStr
                                wcHeader['NSEG_'+slitStr] = n_segments
                                if (not mult_seg):
                                    wcHeader['PORDER'+slitStr] = coeff_order
                                    for i in range(coeff_order+1):
                                        wcHeader['PCF'+str(i)+'_S'+slitStr] = coeffs[i]
                                else:
                                    #Multiple segments, use hierarchical keywords PORDER_xx_SEGy and PCFi_Sxx_SEGy
                                    slitStr += '_SEG' + str(seg)
                                    wcHeader['HIERARCH PORDER'+slitStr] = coeff_order
                                    for i in range(coeff_order+1):
                                        wcHeader['HIERARCH PCF'+str(i)+'_S'+slitStr] = coeffs[i]
                            fitParams[j].append(coeffs) #Use initial guess
                        else:
                            #Add np.empty list to fitParams
                            fitParams[j].append([])
                            minLambdaList.append(0)
                            maxLambdaList.append(xsize-1)
                        continue

                    usedFallback = (cand["label"] is not None)
                    masterFluxUsed = masterFlux
                    if (usedFallback):
                        retryLabel = cand["label"]
                        min_wavelength = cand["min_wavelength"]
                        max_wavelength = cand["max_wavelength"]
                        nonlinear = cand["nonlinear"]
                        coeffs = cand["coeffsGuess"]
                        dummySize = cand["dummySize"]
                        dummyOrder = cand["dummyOrder"]
                        masterFluxUsed = cand["masterFlux"]
                    reflines = cand["reflines"]
                    wlines = cand["wlines"]
                    lineParams = cand["lineParams"]
                    lsq = [cand["coeffs"]]
                    fit_order = cand["fit_order"]
                    residLines = cand["residLines"]
                    norig = cand["norig"]
                    obsSpec = cand["obsSpec"]
                    gaussWidth = cand["gaussWidth"]
                    fluxScale = cand["fluxScale"]
                    scale = cand["scale"]

                    #QA: RMS in wavelength units and pixels, grade, and how much of the cut the lines span
                    (rmsWave, rmsPix, quality, coverage) = (cand["rmsWave"], cand["rmsPix"], cand["quality"], cand["coverage"])
                    qamsg = "RMS = "+formatNum(rmsWave)+" (wavelength units) = "+formatNum(rmsPix)+" px: "+quality.upper()+"; "+str(len(reflines))+" of "+str(norig)+" lines used, spanning pixels "+str(int(np.min(reflines)))+"-"+str(int(np.max(reflines)))+" ("+str(int(round(coverage*100)))+"% of the cut)"
                    print("\t\t"+qamsg)
                    self._log.writeLog(__name__, qamsg, printCaller=False, tabLevel=2)
                    if (coverage < 0.5):
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> WARNING: lines span only "+str(int(round(coverage*100)))+"% of the cut"+pass_name+fdu.getFullId()+"; the solution is extrapolated beyond them.")
                        self._log.writeLog(__name__, "lines span only "+str(int(round(coverage*100)))+"% of the cut"+pass_name+fdu.getFullId()+"; the solution is extrapolated beyond them.", type=fatboyLog.WARNING)
                    if (usedFallback):
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> Solution"+pass_name+fdu.getFullId()+" found with "+retryLabel)
                        self._log.writeLog(__name__, "Solution"+pass_name+fdu.getFullId()+" found with "+retryLabel, type=fatboyLog.WARNING)

                    #Output "spec" file
                    xs = polyFunction(lsq[0], np.arange(len(oned), dtype=np.float32), fit_order)
                    dummyFlux = np.zeros(len(oned), dtype=np.float32)
                    #Add gaussians for each line in line list
                    dummyFlux = self.populateDummyFlux(masterFluxUsed, masterWave, xs, dummyFlux, lsq[0][1], gaussWidth)
                    #Scale template
                    dummyFlux *= fluxScale
                    f = open(specfile,'w')
                    f.write("#lambda\t1-d cut\tref\tfit\n")
                    for i in range(len(oned)):
                        f.write(str(xs[i])+'\t'+str(oned[i])+'\t'+str(dummyFlux[i])+'\t'+str(obsSpec[i])+'\n')
                    f.close()
                    #Output "resid" file with reference wavelength and residuals
                    f = open(residfile,'w')
                    f.write("#Ref wavelength\tresidual\n")
                    for i in range(len(wlines)):
                        f.write(str(wlines[i])+'\t\t'+str(residLines[i])+'\n')
                    f.close()

                    #Update qadata data to show np.where lines were found
                    if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                        slit[:5,:] = 0.
                        slit[-5:,:] = 0.
                        for i in range(len(reflines)):
                            slit[:5,:] += gaussFunction(lineParams[i], np.arange(len(obsSpec), dtype=np.float32))
                            slit[-5:,:] += gaussFunction(lineParams[i], np.arange(len(obsSpec), dtype=np.float32))
                        if (currMask is None):
                            qadata[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi] = slit
                        else:
                            qadata[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi][currMask] = slit[currMask]
                    elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
                        slit[:,:5] = 0.
                        slit[:,-5:] = 0.
                        for i in range(len(reflines)):
                            slit[:,:5] += gaussFunction(lineParams[i], np.arange(len(obsSpec), dtype=np.float32).reshape((len(obsSpec), 1)))
                            slit[:,-5:] += gaussFunction(lineParams[i], np.arange(len(obsSpec), dtype=np.float32).reshape((len(obsSpec), 1)))
                        if (currMask is None):
                            qadata[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)] = slit
                        else:
                            qadata[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)][currMask] = slit[currMask]

                    if (usePlot and (self.getOption("debug_mode", fdu.getTag()).lower() == "yes" or self.getOption("write_plots", fdu.getTag()).lower() == "yes")):
                        plt.plot(oned, '#1f77b4', linewidth=2.0)
                        plt.plot(dummyFlux, '#ff7f0e', linewidth=2.0)
                        plt.plot(obsSpec, '#2ca02c', linewidth=2.0)
                        plt.legend(['Data', 'Line list', 'Fit'], loc=2)
                        plt.xlabel('Pixel')
                        plt.ylabel('Flux')
                        if (self.getOption("write_plots", fdu.getTag()).lower() == "yes"):
                            pltfile = outdir+"/wavelengthCalibrated/qa_"+skyFDU._id+"_slit_"+str(j+1)
                            if (mult_seg):
                                pltfile += "_seg_"+str(seg+1)
                            pltfile += ".png"
                            plt.savefig(pltfile, dpi=200)
                        if (self.getOption("debug_mode", fdu.getTag()).lower() == "yes"):
                            plt.show()
                        plt.close()

                    #Update header info
                    if ((j == 0 and seg == 0) or minLambda is None):
                        #Update CTYPE on first pass
                        wcHeader['CTYPE'] = 'WAVE-PLY'
                        if (scale > 0):
                            minLambda = polyFunction(lsq[0], 0, fit_order)
                            maxLambda = polyFunction(lsq[0], xstride-1, fit_order)
                        else:
                            maxLambda = polyFunction(lsq[0], 0, fit_order)
                            minLambda = polyFunction(lsq[0], xstride-1, fit_order)
                        minLambdaList.append(minLambda)
                        maxLambdaList.append(maxLambda)
                    else:
                        if (scale > 0):
                            localMinLambda = polyFunction(lsq[0], 0, fit_order)
                            localMaxLambda = polyFunction(lsq[0], xstride-1, fit_order)
                        else:
                            localMaxLambda = polyFunction(lsq[0], 0, fit_order)
                            localMinLambda = polyFunction(lsq[0], xstride-1, fit_order)
                        minLambda = min(minLambda,  localMinLambda)
                        maxLambda = max(maxLambda,  localMaxLambda)
                        minLambdaList.append(localMinLambda)
                        maxLambdaList.append(localMaxLambda)

                    if (nslits == 1 and not mult_seg):
                        #If only one slit, use PORDER and PCOEFF_i
                        wcHeader['PORDER'] = fit_order
                        wcHeader['NSEG_01'] = 1
                        for i in range(fit_order+1):
                            wcHeader['PCOEFF_'+str(i)] = lsq[0][i]
                        #QA: RMS (wavelength units, pixels), grade, number of lines
                        wcHeader['WCRMS'] = rmsWave
                        wcHeader['WCRMSPX'] = rmsPix
                        wcHeader['WCQUAL'] = quality
                        wcHeader['WCNLINES'] = len(reflines)
                        if (cand["native"] is not None):
                            #legendre/chebyshev: the native coefficients, with pixels 0..WCXMAX mapped to [-1, 1]
                            wcHeader['WCFUNC'] = cand["native"][0]
                            wcHeader['WCXMAX'] = len(oned)-1
                            for i in range(len(cand["native"][1])):
                                wcHeader['NCOEFF_'+str(i)] = cand["native"][1][i]
                    else:
                        #Use PORDERxx and PCFi_Sxx
                        slitStr = str(j+1)
                        if (j+1 < 10):
                            slitStr = '0'+slitStr
                        wcHeader['NSEG_'+slitStr] = n_segments
                        if (not mult_seg):
                            wcHeader['PORDER'+slitStr] = fit_order
                            for i in range(fit_order+1):
                                wcHeader['PCF'+str(i)+'_S'+slitStr] = lsq[0][i]
                            wcHeader['WCRMS'+slitStr] = rmsWave
                            wcHeader['WCRPX'+slitStr] = rmsPix
                            wcHeader['WCQUL'+slitStr] = quality
                            wcHeader['WCNLN'+slitStr] = len(reflines)
                            if (cand["native"] is not None):
                                wcHeader['WCFUN'+slitStr] = cand["native"][0]
                                wcHeader['WCXMX'+slitStr] = len(oned)-1
                                for i in range(len(cand["native"][1])):
                                    wcHeader['NCF'+str(i)+'_S'+slitStr] = cand["native"][1][i]
                        else:
                            #Multiple segments, use hierarchical keywords PORDER_xx_SEGy and PCFi_Sxx_SEGy
                            slitStr += '_SEG' + str(seg)
                            wcHeader['HIERARCH PORDER'+slitStr] = fit_order
                            for i in range(fit_order+1):
                                wcHeader['HIERARCH PCF'+str(i)+'_S'+slitStr] = lsq[0][i]
                            wcHeader['HIERARCH WCRMS'+slitStr] = rmsWave
                            wcHeader['HIERARCH WCRPX'+slitStr] = rmsPix
                            wcHeader['HIERARCH WCQUL'+slitStr] = quality
                            wcHeader['HIERARCH WCNLN'+slitStr] = len(reflines)
                            if (cand["native"] is not None):
                                wcHeader['HIERARCH WCFUN'+slitStr] = cand["native"][0]
                                wcHeader['HIERARCH WCXMX'+slitStr] = len(oned)-1
                                for i in range(len(cand["native"][1])):
                                    wcHeader['HIERARCH NCF'+str(i)+'_S'+slitStr] = cand["native"][1][i]
                    #Append fit params to list
                    fitParams[j].append(lsq[0])
                    #Keep this cut and solution as a guess for slitlets that fail to match later - unless it is poor
                    #(possibly a wrong match, which would mislead the neighbor and trend guesses)
                    solvedCuts = [sc for sc in solvedCuts if not (sc[0] == j and sc[1] == seg)]
                    if (quality != "poor"):
                        solvedCuts.append((j, seg, oned.copy(), np.array(lsq[0], dtype=np.float64), fit_order))
                    #Append qa params - slitlet, segment, norig, n lines used in fit, sigma
                    #Format as string
                    qaParams.append(str(j+1)+"\t"+str(seg+1)+"\t"+str(norig)+"\t"+str(len(reflines))+"\t"+formatNum(residLines.std())+"\t"+formatNum(minLambdaList[-1], 0)+"\t"+formatNum(maxLambdaList[-1],0)+"\t"+formatList(lsq[0])+"\t"+formatNum(rmsWave)+"\t"+formatNum(rmsPix)+"\t"+quality+"\t"+str(int(round(coverage*100))))
                    if (passNum == 2):
                        #Replace the first pass's entries for this slitlet/segment
                        (pf, pl, pq) = segState[(j, seg)]["pos"]
                        fitParams[j][pf] = fitParams[j].pop()
                        minLambdaList[pl] = minLambdaList.pop()
                        maxLambdaList[pl] = maxLambdaList.pop()
                        qaParams[pq] = qaParams.pop()
                    segState[(j, seg)]["cand"] = cand
                    segState[(j, seg)]["quality"] = quality
                    #Measure the line intensities in this cut, for the templates of slitlets that need a fallback
                    try:
                        lm = lineMeasures.setdefault(line_list, dict())
                        for i in lm:
                            lm[i] = [m for m in lm[i] if not (m[0] == j and m[1] == seg)]
                        lo = lineOffsets.setdefault(line_list, dict())
                        for i in lo:
                            lo[i] = [m for m in lo[i] if not (m[0] == j and m[1] == seg)]
                        if (quality != "poor"):
                            measured = self.measureLineIntensities(oned, lsq[0], fit_order, masterWave, masterFlux, wlines, gaussWidth)
                            for i in measured:
                                lm.setdefault(i, []).append((j, seg, measured[i]))
                            offsets = self.measureLineOffsets(lsq[0], fit_order, cand["allReflines"], cand["allWlines"], masterWave)
                            for i in offsets:
                                lo.setdefault(i, []).append((j, seg, offsets[i][0], offsets[i][1]))
                    except Exception as ex:
                        print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: could not measure line intensities"+pass_name+fdu.getFullId()+": "+str(ex))
                        self._log.writeLog(__name__, "could not measure line intensities"+pass_name+fdu.getFullId()+": "+str(ex), type=fatboyLog.WARNING)
                except Exception as ex:
                    print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: "+type(ex).__name__+": "+str(ex)+pass_name+fdu.getFullId()+"! Skipping order!")
                    self._log.writeLog(__name__, type(ex).__name__+": "+str(ex)+pass_name+fdu.getFullId()+"! Skipping order!", type=fatboyLog.ERROR)
                    self._log.writeLog(__name__, traceback.format_exc(), printCaller=False, tabLevel=1)
                    del fitParams[j][segFitStart:]
                    del minLambdaList[segLambdaStart:]
                    del maxLambdaList[segLambdaStart:]
                    del qaParams[segQaStart:]
                    if (passNum == 2):
                        #keep the first pass's result
                        continue
                    fitParams[j].append([])
                    minLambdaList.append(0)
                    maxLambdaList.append(xsize-1)
                    qaParams.append(str(j+1)+"\t"+str(seg+1)+"\t0\t0\t-\t-\t-\t[]\t-\t-\tfailed\t-")

            if (passNum == 1 and ischedule == nslits):
                #Every slitlet has been tried: schedule a second pass for those that failed or were graded
                #wavecal_retry_grade or worse, now that guesses from all the calibrated slitlets are available
                scaleAfterFirstPass = scale
                if (len(fallbackMethods) > 0 and len(solvedCuts) > 0):
                    for key in sorted(segState):
                        q = segState[key]["quality"]
                        if (q == "failed" or (retryGrade in gradeRank and gradeRank[q] >= gradeRank[retryGrade])):
                            retrySet.add(key)
                if (len(retrySet) > 0):
                    print("wavelengthCalibrateProcess::wavelengthCalibrate> Second pass for "+str(len(retrySet))+" slitlets/segments that failed or were graded "+retryGrade+" or worse"+" for "+fdu.getFullId())
                    self._log.writeLog(__name__, "Second pass for "+str(len(retrySet))+" slitlets/segments that failed or were graded "+retryGrade+" or worse"+" for "+fdu.getFullId())
                    for jj in sorted(set(key[0] for key in retrySet)):
                        schedule.append((jj, 2))

        if (scaleAfterFirstPass is not None and len(retrySet) > 0):
            #The second pass reuses the per-slitlet variables; the resampling below uses the first pass's scale
            scale = scaleAfterFirstPass
            if (nchanged > 0):
                #Overall wavelength range from the final solutions
                lams = [(minLambdaList[segState[key]["pos"][1]], maxLambdaList[segState[key]["pos"][1]]) for key in segState if len(fitParams[key[0]][segState[key]["pos"][0]]) > 0]
                if (len(lams) > 0):
                    minLambda = min(l[0] for l in lams)
                    maxLambda = max(l[1] for l in lams)
            print("wavelengthCalibrateProcess::wavelengthCalibrate> Second pass improved "+str(nchanged)+" of "+str(len(retrySet))+" slitlets/segments for "+fdu.getFullId())
            self._log.writeLog(__name__, "Second pass improved "+str(nchanged)+" of "+str(len(retrySet))+" slitlets/segments for "+fdu.getFullId())


        #Update header
        fdu.setProperty("wcHeader", wcHeader)
        skyFDU.setProperty("wcHeader", wcHeader)
        #fdu.updateHeader(wcHeader)
        ##8/6/18 use updateHeader for sky/lamp
        skyFDU.updateHeader(wcHeader)
        #Write out qadata
        qafile = outdir+"/wavelengthCalibrated/qa_"+skyFDU.getFullId()
        #Remove existing files if overwrite = yes
        if (self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
            if (os.access(qafile, os.F_OK)):
                os.unlink(qafile)
        #Write out qa file
        if (not os.access(qafile, os.F_OK)):
            skyFDU.tagDataAs("wcqa", qadata)
            skyFDU.writeTo(qafile, tag="wcqa")
            skyFDU.removeProperty("wcqa")
        del qadata
        #Output qa file with stats about each slitlet/segment
        qafile = outdir+"/wavelengthCalibrated/qa_"+skyFDU._id+".dat"
        f = open(qafile,'w')
        f.write("Slitlet\tSegment\tn lines\tn used\tsigma\tmin\tmax\tfit\tRMS\tRMS px\tquality\tcoverage %\n")
        for i in range(len(qaParams)):
            f.write(qaParams[i]+"\n")
        f.close()
        #Line intensities measured in the calibrated slitlets and the offsets of the lines used in the fits, in the
        #line-list format (wavelength, intensity, flag), for building a line list that matches this lamp/sky and instrument
        for line_list in sorted(set(list(lineMeasures.keys())+list(lineOffsets.keys()))):
            self.writeMeasuredLines(outdir+"/wavelengthCalibrated/measured_lines_"+skyFDU._id, line_list, lineMeasures.get(line_list, dict()), lineOffsets.get(line_list, dict()), len(lineMeasures) > 1, skyFDU.getFullId())
        #Summary: how many slitlets/segments got each grade, and the median RMS of those that were fit
        grades = [q.split("\t")[10] for q in qaParams if len(q.split("\t")) > 10]
        fitRms = [(float(q.split("\t")[8]), float(q.split("\t")[9])) for q in qaParams if len(q.split("\t")) > 10 and not q.split("\t")[10].startswith("failed")]
        summary = "Wavelength calibration summary for "+fdu.getFullId()+": "+str(len(fitRms))+" of "+str(len(grades))+" slitlets/segments fit"
        for label in ["excellent", "good", "satisfactory", "marginal", "poor"]:
            if (grades.count(label) > 0):
                summary += ", "+str(grades.count(label))+" "+label
        nfail = len([g for g in grades if g.startswith("failed")])
        if (nfail > 0):
            summary += ", "+str(nfail)+" FAILED"
        if (len(fitRms) > 0):
            summary += "; median RMS = "+formatNum(np.median([r[0] for r in fitRms]))+" (wavelength units) = "+formatNum(np.median([r[1] for r in fitRms]))+" px"
        print("wavelengthCalibrateProcess::wavelengthCalibrate> "+summary)
        self._log.writeLog(__name__, summary)
        #QA for the run summary: the fit RMS in pixels and its grade for every slitlet/segment, and the coverage of the cut by the lines
        for q in qaParams:
            cols = q.split("\t")
            if (len(cols) <= 10):
                continue
            if (cols[10].startswith("failed")):
                self.reportQA(fdu, "fit RMS (px)", None, grade="failed", detail=cols[10])
                continue
            self.reportQA(fdu, "fit RMS (px)", float(cols[9]), grade=cols[10])
            if (len(cols) > 11):
                try:
                    self.reportQA(fdu, "line coverage of the cut (%)", float(cols[11]), status="ok")
                except ValueError:
                    pass

        #Resample data for both master lamp / clean sky and FDU
        #Calculate ylo, yhi for FDU if different from skyFDU
        if (doIndividualSlitlets):
            if (fdu.hasProperty("slitmask")):
                if (fdu.hasProperty("regions")):
                    (ylos_data, yhis_data, slitx_data, slitw_data) = fdu.getProperty("regions")
                else:
                    #Use helper method to all ylo, yhi for each slit in each frame
                    (ylos_data, yhis_data, slitx_data, slitw_data) = findRegions(fdu.getSlitmask().getData(), nslits, fdu, gpu=self._fdb.getGPUMode(), log=self._log)
                    fdu.setProperty("regions", (ylos_data, yhis_data, slitx_data, slitw_data))
            else:
                ylos_data = ylos
                yhis_data = yhis
        else:
            #doIndividualSlitlets = False - treat MOS data as 1 slit
            nslits = 1
            if (fdu.hasProperty("slitmask")):
                b = np.where(fdu.getSlitmask().getData() != 0)
                if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                    ylos_data = [b[0].min()]
                    yhis_data = [b[0].max()]
                else:
                    ylos_data = [b[1].min()]
                    yhis_data = [b[1].max()]
            else:
                ylos_data = ylos
                yhis_data = yhis

        if (minLambda is None):
            #If minLambda is None here than no slits were wavlength calibrated
            print("wavelengthCalibrateProcess::wavelengthCalibrate> ERROR: Could not calibrate any slitlets for "+fdu.getFullId()+"! Discarding Image!")
            self._log.writeLog(__name__, "Could not calibrate any slitlets for "+fdu.getFullId()+"! Discarding Image!", type=fatboyLog.ERROR)
            #disable this FDU
            fdu.disable()
            return

        #Output x-pixels
        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            sky_xsize = skyFDU.getShape()[1]
        elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
            ##xsize should be size across dispersion direction
            sky_xsize = skyFDU.getShape()[0]
        xout = np.zeros(skyFDU.getShape(), dtype=np.float32)
        xout_data = np.zeros(fdu.getShape(), dtype=np.float32)
        #Linear wavelength scale
        #scale = (maxLambda-minLambda)/sky_xsize
        #scale_data = (maxLambda-minLambda)/xsize
        scale_data = scale
        xs = np.arange(sky_xsize, dtype=np.float32)
        xs_data = np.arange(xsize, dtype=np.float32)
        #New header keywords for resampled data
        resampHeader = dict()
        resampHeader['RESAMPLD'] = 'YES'
        resampHeader['CRVAL1'] = minLambda
        if (scale < 0):
            resampHeader['CRVAL1'] = maxLambda
        resampHeader['CDELT1'] = scale
        resampHeader['CRPIX1'] = 1

        for j in range(nslits):
            if (useWCfile):
                n_segments = self.getWCParam(wcinfo, 'n_segments', j)
            #mult_seg = True if multiple segments
            mult_seg = (n_segments > 1)

            if (not resampleCommonScale):
                #Use min/max wavelength from this input slitlet for all segments
                maxLambda = np.max(maxLambdaList[j*n_segments:(j+1)*n_segments])
                minLambda = np.min(minLambdaList[j*n_segments:(j+1)*n_segments])
                scale = (maxLambda-minLambda)/(float)(sky_xsize)
                scale_data = (maxLambda-minLambda)/(float)(xsize)

            #Now loop over segments.  If n_segments == 1, this loop will only be done once (most data)
            for seg in range(n_segments):
                pass_name = " for order "+str(j+1)+" of "
                if (mult_seg):
                    pass_name = " for order "+str(j+1)+", segment "+str(seg+1)+" of "
                if (len(fitParams[j][seg]) == 0):
                    print("wavelengthCalibrateProcess::wavelengthCalibrate> Warning: Could not fit wavelength solution"+pass_name+fdu.getFullId()+". Skipping.")
                    self._log.writeLog(__name__, "Could not fit wavelength solution"+pass_name+fdu.getFullId()+". Skipping.", type=fatboyLog.WARNING)
                    #WC failed!
                    continue

                xstride = sky_xsize//n_segments
                xstride_data = xsize//n_segments
                sxlo = xstride*seg
                sxhi = xstride*(seg+1)
                sxlo_data = xstride_data*seg
                sxhi_data = xstride_data*(seg+1)
                xs = np.arange(xstride, dtype=np.float32)
                xs_data = np.arange(xstride_data, dtype=np.float32)

                #Calculate wavelength input scale
                lambdaIn = polyFunction(fitParams[j][seg], xs, len(fitParams[j][seg])-1)
                lambdaIn_data = polyFunction(fitParams[j][seg], xs_data, len(fitParams[j][seg])-1)

                if (not resampleCommonScale):
                    #Use min/max wavelength from this input slitlet and segment
                    #maxLambda = lambdaIn.max()
                    #minLambda = lambdaIn.min()
                    #scale = (maxLambda-minLambda)/(float)(xstride)
                    #scale_data = (maxLambda-minLambda)/(float)(xstride_data)
                    #Use CRVALSxx and CDELTSxx for header keywords
                    slitStr = str(j+1)
                    if (j+1 < 10):
                        slitStr = '0'+slitStr
                    if (not mult_seg):
                        resampHeader['CRVALS'+slitStr] = minLambda
                        if (scale < 0):
                            resampHeader['CRVALS'+slitStr] = maxLambda
                        resampHeader['CDELTS'+slitStr] = scale
                    else:
                        #Multiple segments, use hierarchical keywords CRVALS_xx_SEGy and CDELTS_xx_SEGy
                        slitStr += '_SEG' + str(seg)
                        resampHeader['HIERARCH CRVALS'+slitStr] = minLambda
                        if (scale < 0):
                            resampHeader['HIERARCH CRVALS'+slitStr] = maxLambda
                        resampHeader['HIERARCH CDELTS'+slitStr] = scale

                if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
                    if (slitmask is not None):
                        #MOS data - add to xout np.array, mutiply input by currMask
                        #Apply mask to slit - based on if individual slitlets are being calibrated or not
                        if (doIndividualSlitlets):
                            currMask = slitmask.getData()[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi] == (j+1)
                        else:
                            currMask = slitmask.getData()[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi] != 0
                        xout[int(ylos[j]):int(yhis[j]+1),sxlo:sxhi] += ((lambdaIn-minLambda)/scale)*currMask
                        if (fdu.hasProperty("slitmask")):
                            #Use this FDU's slitmask to calculate currMask for xout_data
                            #Apply mask to slit - based on if individual slitlets are being calibrated or not
                            if (doIndividualSlitlets):
                                currMask = fdu.getSlitmask().getData()[int(ylos_data[j]):int(yhis_data[j]+1),sxlo_data:sxhi_data] == (j+1)
                            else:
                                currMask = fdu.getSlitmask().getData()[int(ylos_data[j]):int(yhis_data[j]+1),sxlo_data:sxhi_data] != 0
                        xout_data[int(ylos_data[j]):int(yhis_data[j]+1),sxlo_data:sxhi_data] += ((lambdaIn_data-minLambda)/scale_data)*currMask
                    else:
                        #Longslit data, calculate entire xout frame at once
                        xout[:,sxlo:sxhi] = (lambdaIn-minLambda)/scale
                        xout_data[:,sxlo_data:sxhi_data] = (lambdaIn_data-minLambda)/scale_data
                elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
                    if (slitmask is not None):
                        #Apply mask to slit - based on if individual slitlets are being calibrated or not
                        if (doIndividualSlitlets):
                            currMask = slitmask.getData()[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)] == (j+1)
                        else:
                            currMask = slitmask.getData()[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)] != 0
                        #Use reshape to broadcast 1-d np.array to (n, 1) shape
                        xout[sxlo:sxhi,int(ylos[j]):int(yhis[j]+1)] += ((lambdaIn.reshape((len(lambdaIn), 1))-minLambda)/scale)*currMask
                        if (fdu.hasProperty("slitmask")):
                            #Use this FDU's slitmask to calculate currMask for xout_data
                            #Apply mask to slit - based on if individual slitlets are being calibrated or not
                            if (doIndividualSlitlets):
                                currMask = fdu.getSlitmask().getData()[sxlo_data:sxhi_data,int(ylos_data[j]):int(yhis_data[j]+1)] == (j+1)
                            else:
                                currMask = fdu.getSlitmask().getData()[sxlo_data:sxhi_data,int(ylos_data[j]):int(yhis_data[j]+1)] != 0
                        xout_data[sxlo_data:sxhi_data,int(ylos_data[j]):int(yhis_data[j]+1)] += ((lambdaIn_data.reshape((len(lambdaIn_data), 1))-minLambda)/scale)*currMask
                    else:
                        #Longslit data, calculate entire xout frame at once
                        xout[sxlo:sxhi,:] = (lambdaIn.reshape((len(lambdaIn), 1))-minLambda)/scale
                        xout_data[sxlo_data:sxhi_data,:] = (lambdaIn_data.reshape((len(lambdaIn_data), 1))-minLambda)/scale

        #Add header as property of FDU since it won't be written out until writeOutput
        fdu.setProperty("resampledHeader", resampHeader)
        skyFDU.setProperty("resampledHeader", resampHeader)
        #Select cpu/gpu option
        drihizzle_method = gpu_drihizzle.drihizzle
        if (not self._fdb.getGPUMode()):
            drihizzle_method = drihizzle.drihizzle
        #Resampled frames should be in cps not counts!
        hasResampledSlitmask = False
        smprops = dict()
        smprops["resampled"] = True
        if (fdu.dispersion == fdu.DISPERSION_HORIZONTAL):
            #Use drihizzle to resample with xtrans=xout_data
            inMask = (xout_data != 0).astype(np.int32)
            (resampData, header, expmap, pixmap) = drihizzle_method(fdu, None, None, inmask=inMask, kernel="turbo", dropsize=1, xtrans=xout_data, inunits="counts", outunits="cps", log=self._log, mode=gpu_drihizzle.MODE_FDU)
            #Save as data tag "resampled"
            expmap[expmap == 0] = 1
            fdu.tagDataAs("resampled", resampData)
            #Resample this FDU's slitmask
            if (fdu.hasProperty("slitmask")):
                (resampsm, header, expmap, pixmap) = drihizzle_method(fdu.getSlitmask(), None, None, inmask=inMask, kernel="uniform", xtrans=xout_data, log=self._log, mode=gpu_drihizzle.MODE_FDU)
                fdu.setSlitmask(resampsm, pname=self._pname, tagname="resampled_slitmask", properties=smprops)
            #Use drihizzle to resample "sky" with xtrans=xout
            inMask = (xout != 0).astype(np.int32)
            (resampSky, header, expmap, pixmap) = drihizzle_method(skyFDU, None, None, inmask=inMask, kernel="turbo", dropsize=1, xtrans=xout, inunits="counts", outunits="cps", log=self._log, mode=gpu_drihizzle.MODE_FDU)
            expmap[expmap == 0] = 1
            skyFDU.tagDataAs("resampled", resampSky)
            #Resample main slitmask
            if (slitmask is not None):
                (resampsm, header, expmap, pixmap) = drihizzle_method(slitmask, None, None, inmask=inMask, kernel="uniform", xtrans=xout, log=self._log, mode=gpu_drihizzle.MODE_FDU)
                resampSlitmask = self._fdb.addNewSlitmask(slitmask, resampsm, self._pname)
                resampSlitmask.updateHeader(header)
                hasResampledSlitmask = True
        elif (fdu.dispersion == fdu.DISPERSION_VERTICAL):
            #ytrans = xout_data
            inMask = (xout_data != 0).astype(np.int32)
            (resampData, header, expmap, pixmap) = drihizzle_method(fdu, None, None, inmask=inMask, kernel="turbo", dropsize=1, ytrans=xout_data, inunits="counts", outunits="cps", log=self._log, mode=gpu_drihizzle.MODE_FDU)
            expmap[expmap == 0] = 1
            fdu.tagDataAs("resampled", resampData)
            #Resample this FDU's slitmask
            if (fdu.hasProperty("slitmask")):
                (resampsm, header, expmap, pixmap) = drihizzle_method(fdu.getSlitmask(), None, None, inmask=inMask, dataTag="slitmask", kernel="uniform", ytrans=xout_data, log=self._log, mode=gpu_drihizzle.MODE_FDU)
                fdu.setSlitmask(resampsm, pname=self._pname, tagname="resampled_slitmask", properties=smprops)
            #ytrans = xout
            inMask = (xout != 0).astype(np.int32)
            (resampSky, header, expmap, expmap) = drihizzle_method(skyFDU, None, None, inmask=inMask, kernel="turbo", dropsize=1, ytrans=xout, inunits="counts", outunits="cps", log=self._log, mode=gpu_drihizzle.MODE_FDU)
            expmap[expmap == 0] = 1
            skyFDU.tagDataAs("resampled", resampSky)
            #Resample main slitmask
            if (slitmask is not None):
                (resampsm, header, expmap, pixmap) = drihizzle_method(slitmask, None, None, inmask=inMask, kernel="uniform", ytrans=xout, log=self._log, mode=gpu_drihizzle.MODE_FDU)
                resampSlitmask = self._fdb.addNewSlitmask(slitmask, resampsm, self._pname)
                resampSlitmask.updateHeader(header)
                hasResampledSlitmask = True

##TODO
        fdu.tagDataAs("xout_data", xout_data)
        fdu.writeTo(outdir+"/wavelengthCalibrated/xout_data_"+fdu.getFullId(), tag="xout_data")

        #Write out resampled sky/arclamp if requested
        if (writeCalibs):
            if (useArclamps):
                resampfile = outdir+"/wavelengthCalibrated/resamp_wc_"+calibs['masterLamp']._id+".fits"
                skyfile = outdir+"/wavelengthCalibrated/wc_"+calibs['masterLamp']._id+".fits"
            else:
                resampfile = outdir+"/wavelengthCalibrated/resamp_wc_"+calibs['cleanSky']._id+".fits"
                skyfile = outdir+"/wavelengthCalibrated/wc_"+calibs['cleanSky']._id+".fits"
            #Remove existing files if overwrite = yes
            if (os.access(skyfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                os.unlink(skyfile)
            if (os.access(resampfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                os.unlink(resampfile)
            #Write to disk
            if (not os.access(skyfile, os.F_OK)):
                skyFDU.writeTo(skyfile, headerExt=fdu.getProperty("wcHeader"))
            if (not os.access(resampfile, os.F_OK)):
                #Write with resampHeader as header extension
                skyFDU.writeTo(resampfile, tag="resampled", headerExt=resampHeader)
            #slitmasks
            if (slitmask is not None):
                if (hasResampledSlitmask):
                    resampfile = outdir+"/wavelengthCalibrated/resamp_wc_"+slitmask._id+".fits"
                    if (os.access(resampfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                        os.unlink(resampfile)
                    #Write to disk
                    if (not os.access(resampfile, os.F_OK)):
                        resampSlitmask.writeTo(resampfile, headerExt=resampHeader)
            if (fdu.hasProperty("resampled_slitmask")):
                resampfile =  outdir+"/wavelengthCalibrated/resamp_slitmask_"+fdu.getFullId()
                if (os.access(resampfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                    os.unlink(resampfile)
                #Write to disk
                if (not os.access(resampfile, os.F_OK)):
                    fdu.getProperty("resampled_slitmask").writeTo(resampfile, headerExt=resampHeader)
    #end wavelengthCalibrate

    ## OVERRRIDE write output here
    def writeOutput(self, fdu):
        #make directory if necessary
        outdir = str(self._fdb.getParam("outputdir", fdu.getTag()))
        if (not os.access(outdir+"/wavelengthCalibrated", os.F_OK)):
            os.mkdir(outdir+"/wavelengthCalibrated",0o755)
        #Create output filename
        wcfile = outdir+"/wavelengthCalibrated/wc_"+fdu.getFullId()
        #Check to see if it exists
        if (os.access(wcfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
            os.unlink(wcfile)
        if (not os.access(wcfile, os.F_OK)):
            #Use fatboyDataUnit writeTo method to write
            fdu.writeTo(wcfile, headerExt=fdu.getProperty("wcHeader"))
        #Write out clean frame if it exists
        if (fdu.hasProperty("cleanFrame")):
            cleanfile = outdir+"/wavelengthCalibrated/clean_wc_"+fdu.getFullId()
            #Check to see if it exists
            if (os.access(cleanfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                os.unlink(cleanfile)
            if (not os.access(cleanfile, os.F_OK)):
                #Use fatboyDataUnit writeTo method to write
                fdu.writeTo(cleanfile, tag="cleanFrame")
        #Write out exposure map if it exists
        if (fdu.hasProperty("exposure_map")):
            expfile = outdir+"/wavelengthCalibrated/exp_wc_"+fdu.getFullId()
            #Check to see if it exists
            if (os.access(expfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                os.unlink(expfile)
            if (not os.access(expfile, os.F_OK)):
                #Use fatboyDataUnit writeTo method to write
                fdu.writeTo(expfile, tag="exposure_map", headerExt=fdu.getProperty("wcHeader"))
        #Write noisemap for spectrocsopy data if requested
        if (self.getOption("write_noisemaps", fdu.getTag()).lower() == "yes" and fdu.hasProperty("noisemap")):
            nmfile = outdir+"/wavelengthCalibrated/NM_wc_"+fdu.getFullId()
            #Check to see if it exists
            if (os.access(nmfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                os.unlink(nmfile)
            if (not os.access(nmfile, os.F_OK)):
                #Use fatboyDataUnit writeTo method to write
                fdu.writeTo(nmfile, tag="noisemap", headerExt=fdu.getProperty("wcHeader"))
        #Write out resampled data if it exists
        if (fdu.hasProperty("resampled")):
            resampfile = outdir+"/wavelengthCalibrated/resamp_wc_"+fdu.getFullId()
            #Check to see if it exists
            if (os.access(resampfile, os.F_OK) and self._fdb.getParam('overwrite_files', fdu.getTag()).lower() == "yes"):
                os.unlink(resampfile)
            if (not os.access(resampfile, os.F_OK)):
                #Use fatboyDataUnit writeTo method to write
                #Write with resampHeader as header extension
                fdu.writeTo(resampfile, tag="resampled", headerExt=fdu.getProperty("resampledHeader"))
    #end writeOutput
