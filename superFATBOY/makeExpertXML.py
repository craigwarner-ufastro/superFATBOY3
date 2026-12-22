#!/usr/bin/env python3
## makeExpertXML.py - write a superFATBOY XML for one night of EXPERT3 data.
##
## It reads the primary header of every EXPERT3.<UT>.fits.fz file in a directory (EXPTYPE, OBJECT, EXPTIME), sorts the
## frames into the objects and calibrations the EXPERT template needs, and fills them into
## data/templates/EXPERT_echelle_template.xml (all EXPERT processing options stay as they are in the template):
##   * one <object> per star (STAR frames grouped by OBJECT; exact frame timestamps),
##   * the daytime sky (SKY frames) as the object "solar": the 2 frames in the middle of the sequence (-n changes the
##     number); they are also the order_extrapolate_frame,
##   * the THAR blocks (frames closer than 30 minutes) as objects thar_HHMM, and wavecal_drift_arcs listing them,
##   * calibs: bias (BIAS), tung14 (TUNG frames of 14 s; the 280 s flats saturate orders ~51-73), thar_ref (THAR_REF),
##   * outputdir, quick_start_file, the mos_continua_frames path and gpumode.
##
## Example:
##   makeExpertXML.py /data/EXPERT/2019-10-11 /data/out/2019-10-11 -o night_2019-10-11.xml
##   makeExpertXML.py /data/EXPERT/2019-10-11 /data/out/2019-10-11 --cpu       (gpumode = no)
## Then check the object list at the top of the XML (it is printed too), mkdir the output directory and run
## superFatboy3.py on the XML.
import argparse, glob, os, re, sys
from datetime import datetime
from xml.sax.saxutils import quoteattr
from astropy.io import fits

FMT = '%Y-%m-%dT%H:%M:%S'
PROPS = '      <property name="specmode" value="mos"/>\n      <property name="dispersion" value="vertical"/>\n'

def readFrames(datadir):
    """Return a list of (UT timestamp string, EXPTYPE, OBJECT, EXPTIME) for every EXPERT3 file in datadir, in time order."""
    frames = []
    files = sorted(glob.glob(os.path.join(datadir, 'EXPERT3.*.fits.fz')))
    for f in files:
        ts = os.path.basename(f)[len('EXPERT3.'):-len('.fits.fz')]
        try:
            datetime.strptime(ts, FMT)
            h = fits.getheader(f, 0)
            frames.append((ts, str(h['EXPTYPE']).strip().upper(), str(h.get('OBJECT', '')).strip(), float(h.get('EXPTIME', 0))))
        except Exception as e:
            print('WARNING: skipping %s (%s: %s)' % (f, type(e).__name__, e), file=sys.stderr)
    return frames

def node(tag, name, times, extra='', props=PROPS):
    """One <object> or <calib> node whose frames are listed as exact timestamps (start = stop = the first, plus <value> list)."""
    vals = ''.join('<value>%s</value>' % t for t in times)
    s = '    <%s%s name=%s prefix="EXPERT3.">\n' % (tag, extra, quoteattr(name))
    s += '      <timestamp start="%s" stop="%s" format="%s">%s</timestamp>\n' % (times[0], times[-1], FMT, vals)
    return s + props + '    </%s>\n' % tag

def tharBlocks(times, gap=1800):
    """Group sorted THAR timestamps into blocks: a new block starts after a gap of more than `gap` seconds."""
    blocks = [[times[0]]]
    for t in times[1:]:
        if (datetime.strptime(t, FMT) - datetime.strptime(blocks[-1][-1], FMT)).total_seconds() > gap:
            blocks.append([t])
        else:
            blocks[-1].append(t)
    return blocks

def buildXML(template, datadir, outdir, frames, nsolar, gpu, drift):
    """Fill the template with this night's frames.  Returns (xml text, summary lines)."""
    of = lambda kind: [f[0] for f in frames if f[1] == kind]
    notes = []
    bias, tref, thar, sky = of('BIAS'), of('THAR_REF'), of('THAR'), of('SKY')
    tung14 = [f[0] for f in frames if f[1] == 'TUNG' and abs(f[3]-14.0) < 1.0]
    stars = {}
    for f in frames:
        if f[1] == 'STAR':
            stars.setdefault(re.sub(r'\s+', '', f[2]) or 'unknown', []).append(f[0])
    for name, lst in (('BIAS', bias), ('14 s TUNG', tung14), ('THAR_REF', tref), ('SKY', sky)):
        if not lst:
            notes.append('WARNING: no %s frames found, the XML will be incomplete' % name)
    if not stars:
        notes.append('WARNING: no STAR frames found')
    q = '  <dataset dir=%s datatype="spectrum">\n' % quoteattr(os.path.abspath(datadir).rstrip('/') + '/')
    solar = []
    if sky:
        mid = len(sky)//2
        solar = sky[max(mid-nsolar//2, 0):max(mid-nsolar//2, 0)+nsolar]
        q += '    <!-- daytime sky (solar spectrum, the radial velocity check: Sun = 0 km/s): %d mid-sequence frames -->\n' % len(solar)
        q += node('object', 'solar', solar, ' type="object"')
    q += '    <!-- stars: one object per OBJECT name, exact frame timestamps -->\n'
    for name in sorted(stars, key=lambda n: stars[n][0]):
        q += node('object', name, stars[name], ' type="object"')
    blocks = tharBlocks(thar) if thar else []
    names = ['thar_' + b[0][11:13] + b[0][14:16] for b in blocks]
    if blocks:
        q += '    <!-- THAR blocks, reduced like the stars: they give the wavelength drift through the night -->\n'
        for n, b in zip(names, blocks):
            q += node('object', n, b, ' type="object"')
    q += '\n'
    if bias:
        q += node('calib', 'bias', bias, ' type="bias"', '')
    if tung14:
        q += '    <!-- 14 s tungsten flats (the 280 s ones saturate orders ~51-73) -->\n'
        q += node('calib', 'tung14', tung14, ' type="flat"', '      <property name="flat_type" value="lamp_on"/>\n' + PROPS)
    if tref:
        q += '    <!-- THAR_REF lights all 94 orders: the master arclamp for wavelengthCalibrate -->\n'
        q += node('calib', 'thar_ref', tref, ' type="arclamp"', PROPS)
    q += '  </dataset>\n'
    x, n = re.subn(r'  <dataset .*?</dataset>\n', lambda m: q, template, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError('template has no <dataset> block')
    # paths and mode
    out = os.path.abspath(outdir).rstrip('/')
    x = x.replace('/path/to/output', out)
    x = re.sub(r'(<param name="quick_start_file" value=")[^"]*', lambda m: m.group(1) + 'qs_expert.dat', x)
    x = re.sub(r'(<param name="gpumode" value=")[^"]*', lambda m: m.group(1) + ('yes' if gpu else 'no'), x)
    if solar:
        ext = ','.join('%s/EXPERT3.%s.fits.fz' % (os.path.abspath(datadir).rstrip('/'), t) for t in solar)
        x = re.sub(r'<!-- (<option name="order_extrapolate_frame" value=")[^"]*("/>) -->', lambda m: m.group(1) + ext + m.group(2), x)
    if drift and names:
        # the template has the drift option inside an XML comment: take it out and name this night's blocks
        x, n = re.subn(r'(<!-- Drift through the night[^\n]*\n(?:[^\n]*\n)*?)\s*<option name="wavecal_drift_arcs" value="[^"]*"/> -->',
                       lambda m: m.group(1).rstrip('\n') + ' -->\n    <option name="wavecal_drift_arcs" value="%s"/>' % ','.join(names), x)
        if n != 1:
            notes.append('WARNING: could not switch on wavecal_drift_arcs in the template; edit it by hand')
    notes.insert(0, '%s: %d frames; %d stars %s; solar %d; bias %d; tung14 %d; thar_ref %d; THAR blocks %s' % (
        os.path.basename(os.path.abspath(datadir)), len(frames), len(stars), sorted(stars), len(solar), len(bias), len(tung14), len(tref), names))
    return x, notes

def main():
    ap = argparse.ArgumentParser(description='Write a superFATBOY XML for one night of EXPERT3 data.')
    ap.add_argument('datadir', help='directory with the night\'s EXPERT3.<UT>.fits.fz files')
    ap.add_argument('outdir', help='superFATBOY output directory (not created here: mkdir it before the run)')
    ap.add_argument('-o', '--output', help='XML file to write (default: expert_<night>.xml in the current directory)')
    ap.add_argument('-t', '--template', help='template XML (default: the one installed with superFATBOY)')
    ap.add_argument('-n', '--nsolar', type=int, default=2, help='number of SKY frames in the solar object (default 2)')
    ap.add_argument('--cpu', action='store_true', help='set gpumode = no')
    ap.add_argument('--no-drift', action='store_true', help='do not switch on wavecal_drift_arcs')
    a = ap.parse_args()
    tpl = a.template or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'templates', 'EXPERT_echelle_template.xml')
    frames = readFrames(a.datadir)
    if not frames:
        sys.exit('ERROR: no EXPERT3.*.fits.fz files found in %s' % a.datadir)
    x, notes = buildXML(open(tpl).read(), a.datadir, a.outdir, frames, a.nsolar, not a.cpu, not a.no_drift)
    night = os.path.basename(os.path.abspath(a.datadir))
    fn = a.output or 'expert_%s.xml' % night
    open(fn, 'w').write(x)
    print('\n'.join(notes))
    print('wrote %s; now: mkdir -p %s && superFatboy3.py %s' % (fn, a.outdir, fn))

if __name__ == '__main__':
    main()
