# The run summary (`FATBOYSummary`)

Every run writes a summary next to the full log, in `logdir` (default `flogs/`):
`FATBOYSummary.<xml name><date>.log`, and the same content as `FATBOYSummary.<xml name><date>.json` for programs that read it.
It replaces the old short log, which only traced which process ran on which frame. The summary is rewritten after every
frame, so it is complete and readable while a run is still going, and after a crash or Ctrl-C (its status then says
`INTERRUPTED`).

The full log (`FATBOYLog.…`) keeps every detail. At `verbosity=verbose` it also holds the recursion trace (which calibration
frame was processed by which process while building a master calibration) that used to be in the short log.

## What is in it

**Header.** The XML name, version, GPU or CPU mode, how many object and calibration frames there are, an overall status
(`OK`, `COMPLETED WITH WARNINGS`, `PROBLEMS FOUND`, or the same with `IN PROGRESS` / `INTERRUPTED`) and the wall time.

**1. Processes.** One row per process, in the order they run: how many object frames and calibration frames it
processed, the time spent in the process itself, and a verdict with QA numbers the process reported (for example the
wavelength-fit RMS in pixels with a count per grade, or how many slitlets were rectified). `[!]` marks a warning and `[!!]` a
failure. The time is the time in the process's own code: when a process makes a calibration by running other processes on
calibration frames, that work is counted under those processes, so the times add up to the wall time. The row
"everything else" is start-up, the initial reading and preprocessing, and bookkeeping.

**2. Calibrations.** Each master calibration that was built or read: its name and type, the process that built it, the
number of input frames when the process says so, its shape, and the frame that first needed it.

**3. Objects.** Warnings and errors per frame, and the frames that were disabled and why. A message that repeats with
different numbers is shown once with `(xN)`. A message that occurs on three or more frames is listed once, with the range
of frames. A frame can be discarded legitimately (the odd frame of an ABBA sequence, say), so read this section with the
checks.

**4. Checks.** PASS / WARN / FAIL lines: did any process fail, was any frame disabled, were errors or warnings logged,
and for each process that reports QA, whether its measurements are acceptable (grades `marginal` count as WARN, `poor`
and `failed` as FAIL).

**5. Stage progress.** The processes and frames in the order they ran, with times.

## Reporting QA from a process

A process reports through two methods of `fatboyProcess`; both only record, so they cannot change a reduction.

```python
# a measurement for the verdict (value and/or grade; grade drives the status)
self.reportQA(fdu, "fit RMS (px)", 0.12, grade="good")
# a sentence for the verdict, with a status that feeds the checks ("ok", "warn" or "bad")
self.reportLine(fdu, "continuum rectification: all 24 slit/segment(s) rectified", status="ok")
```

Currently `wavelengthCalibrate` reports the fit RMS in pixels with its grade and the line coverage for every
slitlet/segment, `rectify` reports how many slit/segments or sky lines were used, `alignStack` how many frames were registered and the range of the shifts, and `findSlitlets` each slitlet's trace scatter (px) and coverage (%) plus the slitlet count. A frame discarded only because it has no partner (an odd A-B frame) is a warning, not a failure. Every process gets timing,
warnings and errors without doing anything. Warnings and errors written with `type=fatboyLog.WARNING` or `ERROR` are
collected automatically.

## Parameters

| Parameter | Default | |
|---|---|---|
| `summarylog` | auto | File name for the summary (`shortlog` is still accepted as a synonym) |
| `logdir` | `flogs` | Directory for the summary, its JSON copy and the full log |
