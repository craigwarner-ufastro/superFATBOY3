## @package superFATBOY
#  The run summary: replaces the old short log.  Collects what was done, how long each process took, QA numbers
#  reported by the processes, calibration provenance and the warnings/errors per object, and writes them as a
#  FATBOYSummary log (plus a JSON twin) that is rewritten after every frame.
#
from datetime import datetime
import json
import os
import re
import time

## Status levels, in increasing severity
OK = "ok"
WARN = "warn"
BAD = "bad"
_SEVERITY = {OK: 0, WARN: 1, BAD: 2}
#QA grades that count as warnings/failures in the checks
_WARN_GRADES = ["marginal", "warn", "warning"]
_BAD_GRADES = ["poor", "failed", "bad", "fail"]

_OBSTYPES = {"0": "undefined", "1": "derived frame", "2": "dark", "3": "flat", "4": "sky flat", "5": "sky", "6": "master calibration", "7": "bad pixel mask", "8": "arclamp", "9": "bias"}

def _fmtTime(seconds):
    seconds = max(0.0, float(seconds))
    if (seconds < 60):
        return "%.1f s" % seconds
    h = int(seconds // 3600)
    m = int((seconds - 3600*h) // 60)
    s = int(round(seconds - 3600*h - 60*m))
    if (s == 60):
        s = 0
        m += 1
    if (h > 0):
        return "%d:%02d:%02d" % (h, m, s)
    return "%d:%02d" % (m, s)
#end _fmtTime

def _fmtNum(x):
    if (isinstance(x, int)):
        return str(x)
    if (x == 0):
        return "0"
    if (abs(x) >= 1000 or abs(x) < 0.01):
        return "%.3g" % x
    return "%.3g" % x if abs(x) < 10 else "%.1f" % x
#end _fmtNum

## Documentation for fatboySummary
#
# One per fatboyDatabase.  Processes report through fatboyProcess.reportQA/reportLine; the database and
# fatboyProcess.recursivelyExecute wrap every process execution in startProcess/endProcess so that the time
# spent in the process's own code (not in the processes it triggered for calibrations) is attributed to it.
class fatboySummary:
    ## The constructor.  filename None = make one in logdir
    def __init__(self, filename=None, logdir=None, xmlName="No XML file given!", info=None):
        self._start = time.time()
        self._date = datetime.now()
        self._dir = os.getcwd()
        self._xmlName = xmlName
        self._info = info if info is not None else dict()
        if (logdir is None):
            logdir = "flogs"
        if (not os.access(logdir, os.F_OK)):
            os.makedirs(logdir)
        if (filename is None):
            stem = "FATBOYSummary."
            if (xmlName.endswith('.xml')):
                stem += xmlName[xmlName.rfind('/')+1:xmlName.rfind('.xml')]
            filename = logdir+"/"+stem+self._date.strftime("%Y-%m-%d.%H:%M:%S")+".log"
        self._filename = filename
        self._jsonname = filename[:-4]+".json" if filename.endswith(".log") else filename+".json"
        self._procOrder = []        #process names in chain order
        self._procStats = dict()    #pname -> dict(frames, calibs, time, failed)
        self._stack = []            #active executions: dict(pname, fduid, kind, t0, child)
        self._qa = dict()           #pname -> list of dict(fdu, metric, value, grade, status, detail)
        self._lines = dict()        #pname -> list of dict(fdu, text, status)
        self._messages = dict()     #key -> dict(type, process, fdu, text, count)
        self._msgOrder = []
        self._calibs = []           #calibration provenance records
        self._disabled = []         #dict(fdu, process, reason)
        self._progress = []         #stage progress lines
        self._counts = dict()       #header counts
        self._lastError = dict()    #fdu id -> last error text (reason for disabling)
        self._finished = False
        self._interrupted = False
        self._lastWrite = 0.0
    #end __init__

    def getFilename(self):
        return self._filename
    #end getFilename

    ## Process chain, in order, so section 1 lists processes in the order they run
    def setProcessNames(self, names):
        for name in names:
            if (name not in self._procOrder):
                self._procOrder.append(name)
    #end setProcessNames

    def setInfo(self, **kwargs):
        self._info.update(kwargs)
    #end setInfo

    def setCounts(self, **kwargs):
        self._counts.update(kwargs)
    #end setCounts

    ############## timing ##############

    ## Start timing an execution of a process on an FDU.  kind is "frame" (an object going down the chain) or "calib"
    ## (a calibration frame processed recursively).  Returns a token for endProcess.
    def startProcess(self, pname, fduid=None, kind="frame"):
        if (pname not in self._procOrder):
            self._procOrder.append(pname)
        entry = dict(pname=pname, fdu=fduid, kind=kind, t0=time.time(), child=0.0)
        self._stack.append(entry)
        return entry
    #end startProcess

    ## Stop timing.  The time is the elapsed time minus the time spent in executions nested inside (those are
    ## attributed to the processes that ran them).
    def endProcess(self, token, success=True):
        t = time.time() - token["t0"]
        if (token in self._stack):
            #Remove token and anything above it (left over if an exception skipped an endProcess)
            while (len(self._stack) > 0):
                top = self._stack.pop()
                if (top is token):
                    break
        own = max(0.0, t - token["child"])
        if (len(self._stack) > 0):
            self._stack[-1]["child"] += t
        st = self._procStats.setdefault(token["pname"], dict(frames=0, calibs=0, time=0.0, failed=0))
        if (token["kind"] == "calib"):
            st["calibs"] += 1
        else:
            st["frames"] += 1
        st["time"] += own
        if (not success):
            st["failed"] += 1
        return own
    #end endProcess

    def currentProcess(self):
        if (len(self._stack) > 0):
            return self._stack[-1]["pname"]
        return None
    #end currentProcess

    def currentFDU(self):
        for entry in reversed(self._stack):
            if (entry["fdu"] is not None):
                return entry["fdu"]
        return None
    #end currentFDU

    ############## QA reports ##############

    ## Record a QA number.  grade is an optional label (excellent/good/satisfactory/marginal/poor/failed ...),
    ## status ok/warn/bad (derived from the grade if not given).
    def reportQA(self, pname, fduid, metric, value=None, grade=None, status=None, detail=None):
        if (status is None):
            status = OK
            if (grade is not None and str(grade).split(" ")[0].lower() in _WARN_GRADES):
                status = WARN
            elif (grade is not None and str(grade).split(" ")[0].lower() in _BAD_GRADES):
                status = BAD
        self._qa.setdefault(pname, []).append(dict(fdu=fduid, metric=metric, value=value, grade=grade, status=status, detail=detail))
    #end reportQA

    ## Record a free-text verdict line for a process (and a status that feeds the checks in section 4)
    def reportLine(self, pname, fduid, text, status=OK):
        self._lines.setdefault(pname, []).append(dict(fdu=fduid, text=text, status=status))
    #end reportLine

    ## Record a warning or error message (called from fatboyLog).  Repeats of the same message with different
    ## numbers are grouped.
    def addMessage(self, mtype, text, process=None):
        fduid = self.currentFDU()
        if (process is None):
            process = self.currentProcess()
        key = (mtype, process, fduid, re.sub(r"\d+(\.\d+)?", "#", text)[:200])
        if (key in self._messages):
            self._messages[key]["count"] += 1
            return
        self._messages[key] = dict(type=mtype, process=process, fdu=fduid, text=text.strip(), count=1)
        self._msgOrder.append(key)
        if (mtype == "error" and fduid is not None):
            self._lastError[fduid] = text.strip()
    #end addMessage

    ## A frame was disabled (rejected or failed)
    def frameDisabled(self, fduid, reason=None, process=None, benign=False):
        for rec in self._disabled:
            if (rec["fdu"] == fduid):
                return
        if (reason is None):
            reason = self._lastError.get(fduid)
        self._disabled.append(dict(fdu=fduid, process=process if process is not None else self.currentProcess(), reason=reason, benign=benign))
    #end frameDisabled

    ## Record the provenance of a master calibration frame
    def addCalib(self, name, obstype=None, shape=None, process=None, source="built", ninputs=None, inputs=None, extra=None):
        rec = dict(name=name, obstype=obstype, shape=shape, process=process if process is not None else self.currentProcess(),
                   source=source, ninputs=ninputs, inputs=inputs, for_fdu=self.currentFDU(), extra=extra)
        self._calibs.append(rec)
    #end addCalib

    ############## stage progress ##############

    ## Add a stage progress line
    def progress(self, text, level=0):
        self._progress.append((time.time() - self._start, level, text))
    #end progress

    ## Compatibility with the old short log interface (a few processes wrote warnings to it)
    def writeLog(self, name, message, type=0, tabLevel=0, printCaller=True, prependSeperator=False, appendSeperator=False, verbosity=None, callerLevel=1):
        if (type == 1):
            self.addMessage("warning", message)
        elif (type == 2):
            self.addMessage("error", message)
    #end writeLog

    ############## report ##############

    def markFinished(self, interrupted=False):
        self._finished = True
        self._interrupted = interrupted
    #end markFinished

    def _procVerdicts(self, pname):
        """Lines of verdict text for a process, and its worst status"""
        out = []
        worst = OK
        qa = self._qa.get(pname, [])
        metrics = []
        for rec in qa:
            if (rec["metric"] not in metrics):
                metrics.append(rec["metric"])
        for metric in metrics:
            recs = [r for r in qa if r["metric"] == metric]
            grades = [r["grade"] for r in recs if r["grade"] is not None]
            vals = [r["value"] for r in recs if r["value"] is not None]
            text = metric+": "
            parts = []
            if (len(vals) > 0):
                vals_s = sorted(vals)
                med = vals_s[len(vals_s)//2] if len(vals_s) % 2 == 1 else 0.5*(vals_s[len(vals_s)//2-1]+vals_s[len(vals_s)//2])
                parts.append("median "+_fmtNum(med)+" (range "+_fmtNum(vals_s[0])+" - "+_fmtNum(vals_s[-1])+", n="+str(len(vals_s))+")")
            if (len(grades) > 0):
                order = []
                for g in grades:
                    g0 = str(g)
                    if (g0 not in order):
                        order.append(g0)
                rank = ["excellent", "good", "satisfactory", "marginal", "poor", "failed"]
                order.sort(key=lambda g: rank.index(g.split(" ")[0]) if g.split(" ")[0] in rank else 99)
                parts.append(", ".join(str(grades.count(g))+" "+g for g in order))
            if (len(parts) == 0):
                parts.append("n="+str(len(recs)))
            out.append(text+"; ".join(parts))
            for r in recs:
                if (_SEVERITY[r["status"]] > _SEVERITY[worst]):
                    worst = r["status"]
        for rec in self._lines.get(pname, []):
            out.append(rec["text"])
            if (_SEVERITY[rec["status"]] > _SEVERITY[worst]):
                worst = rec["status"]
        return out, worst
    #end _procVerdicts

    def _checks(self):
        """Pass/warn/fail checks: list of (status, text)"""
        checks = []
        nerr = len([m for m in self._messages.values() if m["type"] == "error"])
        nwarn = len([m for m in self._messages.values() if m["type"] == "warning"])
        nerrTot = sum(m["count"] for m in self._messages.values() if m["type"] == "error")
        nwarnTot = sum(m["count"] for m in self._messages.values() if m["type"] == "warning")
        #A benign disabled frame (e.g. an odd frame with no partner) is not a process failure
        nfailed = dict()
        for p in self._procOrder:
            nbenign = len([d for d in self._disabled if d.get("benign") and d["process"] == p])
            nfailed[p] = self._procStats.get(p, dict()).get("failed", 0) - nbenign
        failedProcs = [p for p in self._procOrder if nfailed[p] > 0]
        if (len(failedProcs) == 0):
            checks.append((OK, "No process failed on any frame"))
        else:
            for p in failedProcs:
                checks.append((BAD, "Process "+p+" failed on "+str(nfailed[p])+" execution(s)"))
        if (len(self._disabled) == 0):
            checks.append((OK, "No frame was disabled"))
        else:
            checks.append((WARN, str(len(self._disabled))+" frame(s) disabled (see section 3)"))
        if (nerr == 0):
            checks.append((OK, "No errors logged"))
        else:
            checks.append((BAD, str(nerrTot)+" error message(s) logged ("+str(nerr)+" distinct)"))
        if (nwarn == 0):
            checks.append((OK, "No warnings logged"))
        else:
            checks.append((WARN, str(nwarnTot)+" warning message(s) logged ("+str(nwarn)+" distinct)"))
        for p in self._procOrder:
            if (p not in self._qa and p not in self._lines):
                continue
            verdicts, worst = self._procVerdicts(p)
            qa = self._qa.get(p, [])
            nbad = len([r for r in qa if r["status"] == BAD])
            nwarn_q = len([r for r in qa if r["status"] == WARN])
            if (len(qa) > 0):
                if (nbad > 0):
                    checks.append((BAD, p+": "+str(nbad)+" of "+str(len(qa))+" QA measurements are poor or failed"))
                elif (nwarn_q > 0):
                    checks.append((WARN, p+": "+str(nwarn_q)+" of "+str(len(qa))+" QA measurements are marginal"))
                else:
                    checks.append((OK, p+": all "+str(len(qa))+" QA measurements are acceptable"))
            for rec in self._lines.get(p, []):
                if (rec["status"] != OK):
                    checks.append((rec["status"], p+": "+rec["text"]))
        return checks
    #end _checks

    def _overallStatus(self):
        checks = self._checks()
        worst = max([_SEVERITY[c[0]] for c in checks]) if len(checks) > 0 else 0
        label = {0: "OK", 1: "COMPLETED WITH WARNINGS", 2: "PROBLEMS FOUND"}[worst]
        if (not self._finished):
            label = "IN PROGRESS ("+label+" so far)"
        elif (self._interrupted):
            label = "INTERRUPTED ("+label+" so far)"
        return label
    #end _overallStatus

    ## Compose the text of the summary
    def composeText(self):
        w = []
        now = time.time()
        w.append("superFATBOY Summary of "+self._xmlName)
        w.append("\trun at "+self._date.strftime("%Y-%m-%d.%H:%M:%S")+" in directory "+self._dir)
        ver = self._info.get("version")
        mode = self._info.get("mode")
        w.append("\t"+("superFATBOY v"+str(ver) if ver else "superFATBOY")+(", "+str(mode) if mode else ""))
        if (len(self._counts) > 0):
            w.append("\tData: "+", ".join(str(k).replace("_", " ")+" "+str(v) for k, v in self._counts.items()))
        w.append("\tStatus: "+self._overallStatus())
        w.append("\tWall time: "+_fmtTime(now - self._start)+("" if self._finished else " so far"))
        w.append("")
        #Section 1
        w.append("1. PROCESSES  (time = time in the process itself, not in processes it ran to make its calibrations)")
        total = sum(st["time"] for st in self._procStats.values())
        w.append("\t%-28s %6s %6s %10s  %s" % ("process", "frames", "calibs", "time", "verdict"))
        for p in self._procOrder:
            st = self._procStats.get(p)
            if (st is None):
                continue
            verdicts, worst = self._procVerdicts(p)
            mark = {OK: "", WARN: "  [!]", BAD: "  [!!]"}[worst]
            nbenign = len([d for d in self._disabled if d.get("benign") and d["process"] == p])
            if (st["failed"] - nbenign > 0):
                verdicts.insert(0, "FAILED on "+str(st["failed"] - nbenign)+" execution(s)")
                mark = "  [!!]"
            if (nbenign > 0):
                verdicts.insert(0, str(nbenign)+" odd frame(s) with no partner discarded (no effect on other frames)")
                if (mark == ""):
                    mark = "  [!]"
            first = verdicts[0] if len(verdicts) > 0 else ""
            w.append("\t%-28s %6d %6d %10s  %s%s" % (p, st["frames"], st["calibs"], _fmtTime(st["time"]), first, mark))
            for v in verdicts[1:]:
                w.append("\t%-28s %6s %6s %10s  %s" % ("", "", "", "", v))
        w.append("\t%-28s %6s %6s %10s" % ("total in processes", "", "", _fmtTime(total)))
        w.append("\t%-28s %6s %6s %10s  (start-up, initial reading and preprocessing, bookkeeping)" % ("everything else", "", "", _fmtTime(max(0.0, now - self._start - total))))
        w.append("")
        #Section 2
        w.append("2. CALIBRATIONS")
        if (len(self._calibs) == 0):
            w.append("\t(none recorded)")
        seenCalibs = dict()
        for rec in self._calibs:
            ck = (rec["name"], rec["process"], rec["source"], str(rec["shape"]))
            if (ck in seenCalibs):
                seenCalibs[ck] += 1
                continue
            seenCalibs[ck] = 1
        done = set()
        for rec in self._calibs:
            ck = (rec["name"], rec["process"], rec["source"], str(rec["shape"]))
            if (ck in done):
                continue
            done.add(ck)
            line = "\t"+str(rec["name"])+"  ["+_OBSTYPES.get(str(rec["obstype"]), str(rec["obstype"]))+"]  "+str(rec["source"])
            if (rec["process"]):
                line += " by "+str(rec["process"])
            if (rec["ninputs"] is not None and str(rec["obstype"]) in ("6", "7")):
                line += " from "+str(rec["ninputs"])+" frame(s)"
            if (rec["shape"] is not None):
                line += ", shape "+str(rec["shape"])
            if (seenCalibs[ck] > 1):
                line += " (x"+str(seenCalibs[ck])+")"
            if (rec["extra"]):
                line += "; "+str(rec["extra"])
            w.append(line)
        w.append("")
        #Section 3
        w.append("3. OBJECTS  (warnings and errors per frame; a message repeated with different numbers is grouped)")
        byFdu = dict()
        order = []
        #A message that occurs for three or more frames is listed once, with the frames
        common = dict()
        for key in self._msgOrder:
            common.setdefault((key[0], key[1], key[3]), []).append(key)
        shown = set()
        for ck, keys in common.items():
            frames = [self._messages[k]["fdu"] for k in keys if self._messages[k]["fdu"] is not None]
            if (len(set(frames)) >= 3):
                m0 = self._messages[keys[0]]
                n = sum(self._messages[k]["count"] for k in keys)
                tag = "ERROR  " if m0["type"] == "error" else "warning"
                w.append("\tOn "+str(len(set(frames)))+" frames ("+str(frames[0])+" ... "+str(frames[-1])+"):")
                w.append("\t\t"+tag+(" ["+str(m0["process"])+"] " if m0["process"] else " ")+m0["text"].replace("\n", " ")[:200]+(" (x"+str(n)+")" if n > 1 else ""))
                shown.update(keys)
        for key in self._msgOrder:
            if (key in shown):
                continue
            m = self._messages[key]
            f = m["fdu"] if m["fdu"] is not None else "(no frame)"
            if (f not in byFdu):
                byFdu[f] = []
                order.append(f)
            byFdu[f].append(m)
        for d in self._disabled:
            if (d["fdu"] not in byFdu):
                byFdu[d["fdu"]] = []
                order.append(d["fdu"])
        if (len(order) == 0 and len(shown) == 0):
            w.append("\tNo warnings, errors or disabled frames.")
        for f in order:
            disabled = [d for d in self._disabled if d["fdu"] == f]
            w.append("\t"+str(f)+(" -- DISABLED"+((" in "+str(disabled[0]["process"])) if disabled[0]["process"] else "")+((": "+str(disabled[0]["reason"])[:150]) if disabled[0]["reason"] else "") if len(disabled) > 0 else ""))
            for m in byFdu[f]:
                text = m["text"].replace("\n", " ")
                if (len(text) > 220):
                    text = text[:217]+"..."
                tag = "ERROR  " if m["type"] == "error" else "warning"
                w.append("\t\t"+tag+(" ["+str(m["process"])+"] " if m["process"] else " ")+text+(" (x"+str(m["count"])+")" if m["count"] > 1 else ""))
        w.append("")
        #Section 4
        w.append("4. CHECKS")
        for status, text in self._checks():
            w.append("\t%-5s %s" % ({OK: "PASS", WARN: "WARN", BAD: "FAIL"}[status], text))
        w.append("")
        #Section 5
        w.append("5. STAGE PROGRESS")
        for (t, level, text) in self._progress:
            w.append("\t"+"\t"*level+("[%s] " % _fmtTime(t))+text)
        return "\n".join(w)+"\n"
    #end composeText

    ## The JSON twin, for programs (e.g. an online pipeline) that read the summary
    def composeDict(self):
        procs = []
        for p in self._procOrder:
            st = self._procStats.get(p)
            if (st is None):
                continue
            verdicts, worst = self._procVerdicts(p)
            procs.append(dict(process=p, frames=st["frames"], calibs=st["calibs"], seconds=round(st["time"], 3), failed=st["failed"], status=worst, verdict=verdicts,
                              qa=self._qa.get(p, []), lines=self._lines.get(p, [])))
        return dict(xml=self._xmlName, directory=self._dir, started=self._date.strftime("%Y-%m-%d %H:%M:%S"), wall_seconds=round(time.time()-self._start, 3),
                    status=self._overallStatus(), finished=self._finished, info=self._info, counts=self._counts, processes=procs, calibrations=self._calibs,
                    messages=[self._messages[k] for k in self._msgOrder], disabled=self._disabled,
                    checks=[dict(status=s, text=t) for s, t in self._checks()])
    #end composeDict

    ## Write the summary (and JSON copy).  Writes to a temporary file first so a reader never sees half a file.
    def write(self):
        try:
            tmp = self._filename+".tmp"
            f = open(tmp, 'w')
            f.write(self.composeText())
            f.close()
            os.replace(tmp, self._filename)
            tmp = self._jsonname+".tmp"
            f = open(tmp, 'w')
            json.dump(self.composeDict(), f, indent=1, default=str)
            f.close()
            os.replace(tmp, self._jsonname)
        except Exception as ex:
            print("fatboySummary::write> Could not write summary: "+str(ex))
        self._lastWrite = time.time()
    #end write
#end fatboySummary
