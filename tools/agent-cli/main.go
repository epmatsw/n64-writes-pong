// agent-cli: one place for the build / run / gate commands of this repo.
// Standard library only. Build: cd tools/agent-cli && go build -o ../../bin/agent-cli .
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// toolchain is $N64_INST, or <repo>/toolchain (where scripts/build-sdk.sh installs libdragon).
var toolchain string
const stockGopher = "/Applications/Gopher64.app/Contents/MacOS/gopher64"

// isViewerMax: stock gopher64 maps IS-Viewer (debugf) only for ROMs up to this size.
const isViewerMax = 0x3FF0000

// emulator returns the binary and extra arguments to run, and whether it is our patched build
// (bin/gopher64-llm or a copy of it), which takes the GOPHER64_* options used for parallel runs.
// GOPHER64 (a path) and GOPHER64_ARGS (space-separated, placed before the ROM) override the
// default: <repo>/bin/gopher64-llm if it exists, else the stock app.
func emulator() (string, []string, bool) {
	bin := os.Getenv("GOPHER64")
	if bin == "" {
		bin = filepath.Join(root, "bin", "gopher64-llm")
		if _, err := os.Stat(bin); err != nil {
			bin = stockGopher
		}
	}
	return bin, strings.Fields(os.Getenv("GOPHER64_ARGS")), bin != stockGopher
}

// Emulator run options (flags shared by run, gate and bench).
var (
	jobs     = 1    // emulator instances at once
	realtime bool   // keep gopher64's speed limiter (wall time == emulated time)
	window   bool   // show the emulator window (default: hidden, patched build only)
	rngSeed  string // GOPHER64_RNG_SEED for the PI/SI jitter ("" = from the OS, as stock)
	hwTiming bool   // GOPHER64_HW_TIMING: PI/SD timing calibrated on the real N64 + SummerCart64
	keepInst bool   // keep build/inst/<run>/ after the run
	slack    = 3.0  // timeout multiplier for fast runs (a loaded host can fall below real time)
	jobSem   chan struct{}
	instSeq  atomic.Int64
	children sync.Map // pid -> instance dir: process groups to kill (and dirs to drop) on a signal
)

func emuFlags(fs *flag.FlagSet) {
	fs.IntVar(&jobs, "jobs", 1, "emulator instances to run at once (patched build only)")
	fs.BoolVar(&realtime, "realtime", false, "keep the speed limiter: wall time == emulated time (default: as fast as the host allows)")
	fs.BoolVar(&window, "window", false, "show the emulator window (default: hidden window, no audio)")
	fs.StringVar(&rngSeed, "rng-seed", "", "seed gopher64's PI/SI interrupt jitter for a bit-reproducible run (default: OS random, as stock; ticks-seeded samplers then give one story per seed)")
	fs.BoolVar(&hwTiming, "hw-timing", false, "patched build: timing calibrated on the real N64 + SummerCart64 (PI DMA +2.4%, SD reads 22.3 MB/s + 0.4 ms that hold off during cartridge DMAs; GOPHER64_HW_* tune it)")
	fs.BoolVar(&keepInst, "keep", false, "keep the per-run directory build/inst/<run>/ (ROM snapshot, data dir, raw emulator output)")
}

// setupJobs checks --jobs against the emulator and installs the signal handler that kills
// every emulator this process started (and nothing else).
func setupJobs() {
	if jobs < 1 {
		jobs = 1
	}
	if _, _, patched := emulator(); !patched && jobs > 1 {
		die("--jobs > 1 needs the patched build (bin/gopher64-llm or GOPHER64=<copy of it>): the stock app has no per-instance data dir and shares one container ROM path")
	}
	jobSem = make(chan struct{}, jobs)
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
	go func() {
		s := <-sig
		killChildren()
		fmt.Fprintf(os.Stderr, "agent-cli: %v: killed its emulators\n", s)
		os.Exit(130)
	}()
}

func killChildren() {
	children.Range(func(k, v any) bool {
		syscall.Kill(-k.(int), syscall.SIGKILL)
		if d, _ := v.(string); d != "" && !keepInst {
			os.RemoveAll(d)
		}
		return true
	})
}

// lockFile takes an exclusive flock on build/<name>.lock (shared by every agent-cli process in
// this checkout) and returns the unlock function.
func lockFile(name string) func() {
	p := filepath.Join(root, "build", name+".lock")
	os.MkdirAll(filepath.Dir(p), 0o755)
	f, err := os.OpenFile(p, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		die("lock %s: %v", p, err)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		die("flock %s: %v", p, err)
	}
	return func() { syscall.Flock(int(f.Fd()), syscall.LOCK_UN); f.Close() }
}

var root string
var asJSON bool

// sdImage, when set, is given to the patched emulator as its SD card (GOPHER64_SD_IMAGE): the gate
// of the SD-card ROM sets it for its runs (one global: don't run smolsd side by side with gates that
// should see no card).
var sdImage string

func die(f string, a ...any) {
	killChildren() // reachable from parallel runs: don't leave their emulators behind
	fmt.Fprintf(os.Stderr, f+"\n", a...)
	os.Exit(1)
}

func emit(v map[string]any, text string) {
	if asJSON {
		b, _ := json.Marshal(v)
		fmt.Println(string(b))
	} else {
		fmt.Print(text)
		if !strings.HasSuffix(text, "\n") {
			fmt.Println()
		}
	}
}

func findRoot() string {
	out, err := exec.Command("git", "rev-parse", "--show-toplevel").Output()
	if err != nil {
		die("not in a git repo")
	}
	return strings.TrimSpace(string(out))
}

func env() []string {
	e := os.Environ()
	e = append(e, "N64_INST="+toolchain, "PATH="+toolchain+"/bin:/opt/homebrew/bin:"+os.Getenv("HOME")+"/.bun/bin:"+os.Getenv("PATH"))
	return e
}

func sh(dir string, name string, args ...string) (string, error) {
	c := exec.Command(name, args...)
	c.Dir = dir
	c.Env = env()
	out, err := c.CombinedOutput()
	return string(out), err
}

// snapBuild builds under the checkout's build lock and snapshots the given ROMs (paths relative to
// root) before the next build can overwrite them; hook (if set) runs under the lock before the build
// and again after the snapshot. Returns the snapshot paths in the order given.
func snapBuild(dir, cflags string, args []string, hook func(), roms ...string) ([]string, error) {
	unlock := lockFile("make")
	defer unlock()
	if hook != nil {
		hook()
	}
	if err := build(dir, cflags, args); err != nil {
		return nil, err
	}
	var snaps []string
	for _, r := range roms {
		s, err := snapshot(filepath.Join(root, r))
		if err != nil {
			return nil, err
		}
		snaps = append(snaps, s)
	}
	if hook != nil {
		hook()
	}
	return snaps, nil
}

// snapshot clones rom (APFS clonefile: no copy, no space) into a fresh build/inst/<name>-<pid>-<n>/
// and returns the clone's path; runROM runs it there with its own data dir.
func snapshot(rom string) (string, error) {
	name := strings.TrimSuffix(filepath.Base(rom), filepath.Ext(rom))
	dir := filepath.Join(root, "build", "inst", fmt.Sprintf("%s-%d-%d", name, os.Getpid(), instSeq.Add(1)))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	dst := filepath.Join(dir, filepath.Base(rom))
	if out, err := exec.Command("cp", "-c", rom, dst).CombinedOutput(); err != nil {
		return "", fmt.Errorf("snapshot %s: %v %s", rom, err, out)
	}
	return dst, nil
}

// build: drop objects (make does not track flag changes), run make.
// Callers that run what they build use snapBuild, which holds the checkout's build lock.
func build(dir string, cflags string, args []string) error {
	if _, err := os.Stat(filepath.Join(toolchain, "include", "n64.mk")); err != nil {
		return fmt.Errorf("no libdragon toolchain in %s: run scripts/build-sdk.sh or set N64_INST", toolchain)
	}
	objs, _ := filepath.Glob(filepath.Join(root, dir, "build", "*.o"))
	for _, o := range objs {
		os.Remove(o)
	}
	// Apple's make 3.81 compares mtimes to the second: a ROM written in the same second as the next
	// build's relinked .elf (back-to-back builds, as parallel gates do) counts as up to date and keeps
	// the previous build's code. So start a build only once the clock is past the newest ROM's second.
	roms, _ := filepath.Glob(filepath.Join(root, dir, "*.z64"))
	var newest time.Time
	for _, r := range roms {
		if st, err := os.Stat(r); err == nil && st.ModTime().After(newest) {
			newest = st.ModTime()
		}
	}
	if d := time.Until(newest.Truncate(time.Second).Add(time.Second + 10*time.Millisecond)); d > 0 {
		time.Sleep(d)
	}
	a := append([]string{"-C", dir}, args...)
	if cflags != "" {
		a = append(a, "EXTRA_CFLAGS="+cflags)
	}
	out, err := sh(root, "make", a...)
	if err != nil {
		lines := strings.Split(out, "\n")
		if len(lines) > 40 {
			lines = lines[len(lines)-40:]
		}
		return fmt.Errorf("make failed:\n%s", strings.Join(lines, "\n"))
	}
	return nil
}

// runROM boots a ROM in gopher64 and returns its debugf lines. It stops at the first line
// matching until (if set) or after secs (real-time seconds; fast runs get slack times that).
// gopher64 ignores SIGTERM, so its process group gets SIGKILL; no other emulator is touched.
// With the patched build, each run gets its own directory build/inst/<rom>-<pid>-<n>/ holding a
// snapshot of the ROM (unless rom is already one), the data dir (config, saves, cache) and
// emu.log (raw output); it is deleted afterwards unless --keep. At most --jobs runs at once.
func runROM(rom string, secs int, until string) (string, bool) {
	return runROMSeed(rom, secs, until, rngSeed, nil)
}

// runROMSeed is runROM with its own jitter seed; started (if set) gets the time the run got its
// --jobs slot.
func runROMSeed(rom string, secs int, until string, seed string, started *time.Time) (string, bool) {
	return runROMOpt(rom, secs, until, seed, started, sdImage, os.Getenv("GOPHER64_SD_WRITE") == "1")
}

// runROMImg runs rom with img as its SD card (written through when write: GOPHER64_SD_WRITE), both
// fixed at the call: gates that run side by side each pass their own (the sdImage global is shared)
func runROMImg(rom string, secs int, until, img string, write bool) (string, bool) {
	return runROMOpt(rom, secs, until, rngSeed, nil, img, write)
}

func runROMOpt(rom string, secs int, until string, seed string, started *time.Time, img string, write bool) (string, bool) {
	if jobSem == nil {
		setupJobs()
	}
	jobSem <- struct{}{}
	defer func() { <-jobSem }()
	if started != nil {
		*started = time.Now()
	}
	gopher, gargs, patched := emulator()
	st, err := os.Stat(rom)
	if err != nil {
		die("read %s: %v", rom, err)
	}
	var dst, inst string
	var e []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "GOPHER64_SD_WRITE=") && !strings.HasPrefix(kv, "GOPHER64_SD_IMAGE=") {
			e = append(e, kv)
		}
	}
	if patched && write {
		e = append(e, "GOPHER64_SD_WRITE=1")
	}
	if patched {
		inst = filepath.Dir(rom)
		if filepath.Dir(inst) != filepath.Join(root, "build", "inst") {
			s, err := snapshot(rom)
			if err != nil {
				die("%v", err)
			}
			rom, inst = s, filepath.Dir(s)
		}
		if !keepInst {
			defer os.RemoveAll(inst)
		}
		dst = rom
		e = append(e, "GOPHER64_DATA_DIR="+filepath.Join(inst, "data"), "GOPHER64_EXIT_WITH_PARENT=1")
		if !realtime {
			e = append(e, "GOPHER64_NO_SPEED_LIMIT=1")
			secs = int(float64(secs)*slack) + 30
		}
		if !window {
			e = append(e, "GOPHER64_HEADLESS=1")
		}
		if seed != "" {
			e = append(e, "GOPHER64_RNG_SEED="+seed)
		}
		if img != "" {
			e = append(e, "GOPHER64_SD_IMAGE="+img)
		}
		if hwTiming {
			e = append(e, "GOPHER64_HW_TIMING=1")
		}
		if st.Size() > isViewerMax {
			e = append(e, "GOPHER64_FORCE_IS_VIEWER=1")
		}
	} else {
		// the stock app is sandboxed: it only reads ROMs in its container
		box := filepath.Join(os.Getenv("HOME"), "Library/Containers/io.github.gopher64.gopher64/Data/roms")
		os.MkdirAll(box, 0o755)
		dst = filepath.Join(box, filepath.Base(rom))
		if out, err := exec.Command("cp", rom, dst).CombinedOutput(); err != nil {
			die("copy rom: %v %s", err, out)
		}
		if st.Size() > isViewerMax {
			fmt.Fprintf(os.Stderr, "warning: %s is %d MB; stock gopher64 shows no debugf output for ROMs past %d bytes (use bin/gopher64-llm)\n", filepath.Base(rom), st.Size()>>20, isViewerMax)
		}
	}
	c := exec.Command(gopher, append(gargs, dst)...)
	c.Env = e
	c.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	pr, pw := io.Pipe()
	c.Stdout = pw
	c.Stderr = pw
	if err := c.Start(); err != nil {
		die("start gopher64: %v", err)
	}
	pid := c.Process.Pid
	children.Store(pid, inst)
	var raw *os.File
	if inst != "" {
		raw, _ = os.Create(filepath.Join(inst, "emu.log"))
	}
	var re *regexp.Regexp
	if until != "" {
		re = regexp.MustCompile(until)
	}
	lines := make(chan string, 1024)
	go func() {
		r := bufio.NewReaderSize(pr, 1<<20)
		for {
			l, err := r.ReadString('\n')
			if l != "" {
				if raw != nil {
					raw.WriteString(l)
				}
				lines <- l
			}
			if err != nil {
				close(lines)
				return
			}
		}
	}()
	var sb strings.Builder
	hit := false
	timer := time.After(time.Duration(secs) * time.Second)
	noise := regexp.MustCompile(`^\[(INFO|WARN|ERROR)\]:`)
loop:
	for {
		select {
		case l, ok := <-lines:
			if !ok {
				break loop
			}
			if noise.MatchString(l) {
				continue
			}
			sb.WriteString(l)
			if re != nil && re.MatchString(l) {
				hit = true
				break loop
			}
		case <-timer:
			break loop
		}
	}
	go func() {
		for range lines {
		}
	}()
	syscall.Kill(-pid, syscall.SIGKILL)
	c.Process.Kill()
	pw.Close()
	c.Wait()
	children.Delete(pid)
	if raw != nil {
		raw.Close()
	}
	return sb.String(), hit
}

func grepLines(log, pat string) []string {
	re := regexp.MustCompile(pat)
	var r []string
	for _, l := range strings.Split(log, "\n") {
		if re.MatchString(l) {
			r = append(r, l)
		}
	}
	return r
}

func commonPrefix(a, b string) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

func saveLog(name, log string) string {
	p := filepath.Join(root, "build", "logs", name+".log")
	os.MkdirAll(filepath.Dir(p), 0o755)
	os.WriteFile(p, []byte(log), 0o644)
	return p
}

func cmdVersion() {
	rev, dirty := "unknown", false
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, s := range bi.Settings {
			if s.Key == "vcs.revision" {
				rev = s.Value
			}
			if s.Key == "vcs.modified" {
				dirty = s.Value == "true"
			}
		}
	}
	head, _ := sh(root, "git", "rev-parse", "HEAD")
	head = strings.TrimSpace(head)
	stale := rev != head
	emit(map[string]any{"revision": rev, "dirty": dirty, "head": head, "stale": stale},
		fmt.Sprintf("agent-cli %s dirty=%v head=%s stale=%v", rev, dirty, head, stale))
}

func cmdRun(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	secs := fs.Int("secs", 30, "stop after this many seconds (real-time seconds; fast runs get --slack times that)")
	until := fs.String("until", `\[gm\] done|ASSERT`, "stop at the first debugf line matching this regexp ('' = run for --secs)")
	grep := fs.String("grep", "", "print only lines matching this regexp")
	repeat := fs.Int("repeat", 1, "boot each ROM this many times (with --rng-seed, copy i gets seed+i)")
	fs.Float64Var(&slack, "slack", 3, "timeout multiplier for fast runs")
	fs.StringVar(&sdImage, "sd-image", "", "patched build: raw SD card image for the SummerCart64 (e.g. src/llm/fsgemma/gemma-sd.img)")
	emuFlags(fs)
	fs.BoolVar(&asJSON, "json", false, "JSON output")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: agent-cli run [flags] ROM [ROM...]
Boot ROMs in gopher64 and print their debugf output. Default emulator: bin/gopher64-llm, as fast as
the host allows, hidden window, one data dir per run (build/inst/<rom>-<pid>-<n>/); GOPHER64 /
GOPHER64_ARGS pick another build. Full log in build/logs/<rom>.log (<rom>-<i>.log with --repeat or
several ROMs). With several runs (ROMs x --repeat), up to --jobs at once, and a summary per run:
wall seconds, the "[gm] done" line, and runs/hour.`)
		fs.PrintDefaults()
	}
	fs.Parse(args)
	if fs.NArg() < 1 {
		fs.Usage()
		os.Exit(2)
	}
	setupJobs()
	type job struct {
		rom  string
		i    int
		name string
	}
	var js []job
	for _, r := range fs.Args() {
		for i := 0; i < *repeat; i++ {
			n := strings.TrimSuffix(filepath.Base(r), ".z64")
			if fs.NArg() > 1 || *repeat > 1 {
				n = fmt.Sprintf("%s-%d", n, len(js))
			}
			js = append(js, job{r, i, n})
		}
	}
	if len(js) == 1 {
		log, hit := runROM(js[0].rom, *secs, *until)
		p := saveLog(js[0].name, log)
		out := log
		if *grep != "" {
			out = strings.Join(grepLines(log, *grep), "\n")
		}
		emit(map[string]any{"log": p, "matched": hit, "output": out}, out)
		return
	}
	type res struct {
		Name     string  `json:"name"`
		ROM      string  `json:"rom"`
		Seed     string  `json:"seed,omitempty"`
		Matched  bool    `json:"matched"`
		Wall     float64 `json:"wall_s"`
		Emulated string  `json:"emulated,omitempty"`
		Log      string  `json:"log"`
		Output   string  `json:"output,omitempty"`
	}
	rs := make([]res, len(js))
	t0 := time.Now()
	var wg sync.WaitGroup
	base, _ := strconv.Atoi(rngSeed)
	for k, j := range js {
		wg.Add(1)
		go func() {
			defer wg.Done()
			seed := ""
			if rngSeed != "" {
				seed = fmt.Sprint(base + j.i)
			}
			var t time.Time
			log, hit := runROMSeed(j.rom, *secs, *until, seed, &t)
			r := res{Name: j.name, ROM: j.rom, Seed: seed, Matched: hit, Wall: time.Since(t).Seconds(), Log: saveLog(j.name, log)}
			r.Emulated = strings.Join(grepLines(log, `\[gm\] done`), " ")
			if *grep != "" {
				r.Output = strings.Join(grepLines(log, *grep), "\n")
			}
			rs[k] = r
		}()
	}
	wg.Wait()
	total := time.Since(t0).Seconds()
	var sb strings.Builder
	ok := 0
	for _, r := range rs {
		if r.Matched {
			ok++
		}
		fmt.Fprintf(&sb, "%s matched=%v wall=%.1fs %s %s\n", r.Name, r.Matched, r.Wall, r.Emulated, r.Log)
		if r.Output != "" {
			sb.WriteString(r.Output + "\n")
		}
	}
	fmt.Fprintf(&sb, "%d runs (%d matched) in %.1fs with --jobs %d: %.1f runs/hour", len(rs), ok, total, jobs, float64(len(rs))*3600/total)
	emit(map[string]any{"runs": rs, "wall_s": total, "jobs": jobs, "runs_per_hour": float64(len(rs)) * 3600 / total}, sb.String())
}

func cmdBuild(args []string) {
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	dir := fs.String("dir", "src/llm", "directory to make in")
	cflags := fs.String("cflags", "", "EXTRA_CFLAGS")
	fs.BoolVar(&asJSON, "json", false, "JSON output")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: agent-cli build [flags] [make args: targets, VAR=value]\nDelete build/*.o (make does not track flags), run make.")
		fs.PrintDefaults()
	}
	fs.Parse(args)
	err := build(*dir, *cflags, fs.Args())
	if err != nil {
		die("%v", err)
	}
	emit(map[string]any{"ok": true}, "ok")
}

type result struct {
	Name   string `json:"name"`
	Pass   bool   `json:"pass"`
	Detail string `json:"detail"`
}

func report(rs []result) {
	ok := true
	var sb strings.Builder
	for _, r := range rs {
		s := "PASS"
		if !r.Pass {
			s = "FAIL"
			ok = false
		}
		fmt.Fprintf(&sb, "%s %s: %s\n", s, r.Name, r.Detail)
	}
	emit(map[string]any{"ok": ok, "results": rs}, sb.String())
	if !ok {
		os.Exit(1)
	}
}

func perf(log string) string {
	return strings.Join(grepLines(log, `tok / |profile:|heap:|pstat|pinned|prefill:|\] sd: `), " | ")
}

func cmdGate(args []string) {
	fs := flag.NewFlagSet("gate", flag.ExitOnError)
	cflags := fs.String("cflags", "", "extra EXTRA_CFLAGS")
	steps := fs.Int("steps", 0, "tokens to generate (default: per gate)")
	emuFlags(fs)
	fs.BoolVar(&asJSON, "json", false, "JSON output")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, `usage: agent-cli gate [flags] GATE[,GATE...] [make VAR=value ...]
  GATE: gemman64t|gemman64|gemmaspec|gemmackpt|gemmabitexact|gemmadyn|gemmatail|gemmafault|gemmaalarm; a comma
  list runs the gates side by side with --jobs emulators at once (default 1: one emulator at a time).
  Every gate builds the host engine (build/gemma) and the exported files in src/llm/fsgemma first
  (GEMMA_GGUF: the Q8_0 GGUF; GEMMA_MTP_GGUF: the drafter's; GEMMA_DIR: where the 1.9 GB file goes).
  gemman64  llmgemma.z64 with the full model on an SD card image (src/llm/fsgemma/gemma-sd.img): the
        greedy tokens (--steps, default 4) == the host engine on the same file (a first difference
        only at a host near-tie, gap < 0.1), mean relative logprob difference < 2 (the masked tail moves
        that much between float builds); reports emulated s/token. About 30 minutes.
  gemman64t  the same on the file cut to 2 layers (fsgemma/gemma-l2.bin, 8 steps): a few minutes
  gemmaspec  draft-and-verify == one token per pass: host -k 4 (MTP drafter) == -k 0 on the Pong
        prompt, greedy and sampled; N64 on the 2-layer file: K=4 with oracle drafts (accepting 0-4
        per pass) and with the real drafter == K=0, greedy and sampled (--steps, default 12)
  gemmackpt  SD-card checkpoints on the 2-layer file (image clones written through, GOPHER64_SD_WRITE):
        checkpoints on == off; power lost halfway through checkpoint 9 resumes from 8 with the
        same tokens (--steps, default 24)
  gemmabitexact  host build == N64 ROM bit for bit: the 2-layer file sampled with K 3, logits hashes
        (-DGM_LOGHASH), tokens, top 5 and pass lines equal (--steps, default 24); GEMMA_PONG_LOG=LOG
        also replays a Pong run's log on the host (build/gemma-fence) and compares every logged step
  gemmadyn  the Pong ROM's configuration (cache sized from the heap, window 384, 12 positions per pass:
        prompt batches of 12, up to 11 drafts) on the full model, "max" prompt, sampled: the first
        --steps (default 40) tokens == build/gemma bit for bit (hashes, top 5, pass lines). ~30 min
  gemmatail  batch slots borrowed from the cache's tail to the very end: fsgemma/gemma-l5.bin (5 layers,
        one global), cache GEMMA_TAIL_CTX (224) in segments of 16, window 64, 12 per pass with oracle
        drafts: K falls 11 -> 0, ROM == host bit for bit; checkpoints in the tail resume exactly
  gemmafault  SD faults on the 2-layer file: failed and late reads, failed writes, a checkpoint and an output
        write that land wrong, dead and stuck cards, another build's checkpoint, damaged checkpoints
  gemmaalarm  the divergence alarm (rom:/hashes.bin) on the 2-layer file: match, flipped hashes, a flipped weight bit, resume
Rebuilds what it runs (objects are deleted first); builds take turns (build/make.lock, shared by all
agent-cli processes in this checkout) and each ROM is snapshotted before the next build. Emulators
run as fast as the host allows in hidden windows, --jobs at once (default 1; --realtime, --window).`)
		fs.PrintDefaults()
	}
	fs.Parse(args)
	if fs.NArg() < 1 {
		fs.Usage()
		os.Exit(2)
	}
	st := func(def int) int {
		if *steps > 0 {
			return *steps
		}
		return def
	}
	setupJobs()
	one := func(name string, extra []string) []result {
		var rs []result
		switch name {
		case "gemman64":
			rs = gateGemmaN64(name, st(4), *cflags, extra)
		case "gemman64t":
			rs = gateGemmaN64(name, st(8), *cflags, extra)
		case "gemmaspec":
			rs = gateGemmaSpec(st(12), *cflags, extra)
		case "gemmackpt":
			rs = gateGemmaCkpt(st(24), *cflags, extra)
		case "gemmabitexact":
			rs = gateGemmaBitExact(st(24), *cflags, extra)
		case "gemmadyn":
			rs = gateGemmaDyn(st(40), *cflags, extra)
		case "gemmafault":
			rs = gateGemmaFault(*cflags, extra)
		case "gemmaalarm":
			rs = gateGemmaAlarm(*cflags, extra)
		case "gemmatail":
			rs = gateGemmaTail(*cflags, extra)
		}
		return rs
	}
	known := map[string]bool{"gemman64": true, "gemman64t": true, "gemmaspec": true, "gemmackpt": true, "gemmabitexact": true, "gemmadyn": true, "gemmatail": true, "gemmafault": true, "gemmaalarm": true}
	var names []string
	for _, n := range strings.Split(fs.Arg(0), ",") {
		if known[n] {
			names = append(names, n)
		} else {
			fs.Usage()
			os.Exit(2)
		}
	}
	out := make([][]result, len(names))
	parallel(len(names), func(i int) { out[i] = one(names[i], fs.Args()[1:]) })
	var rs []result
	for i, r := range out {
		if len(names) > 1 {
			for k := range r {
				r[k].Name = names[i] + ": " + r[k].Name
			}
		}
		rs = append(rs, r...)
	}
	report(rs)
}

// parallel runs f(0..n-1) side by side and waits; emulator runs inside are capped by --jobs.
func parallel(n int, f func(i int)) {
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); f(i) }()
	}
	wg.Wait()
}

func main() {
	root = findRoot()
	toolchain = os.Getenv("N64_INST")
	if toolchain == "" {
		toolchain = filepath.Join(root, "toolchain")
	}
	if len(os.Args) < 2 || os.Args[1] == "--help" || os.Args[1] == "-h" || os.Args[1] == "help" {
		fmt.Println(`agent-cli: build, run and gate commands for n64-llm (each takes --help and --json)
  version            revision this binary was built from; flags a stale or dirty build
  build [targets]    drop objects, make (--dir, --cflags)
  run ROM [ROM...]   boot ROMs in gopher64, print debugf output (--secs, --until, --grep, --sd-image)
  play build|test    the page's in-browser player (docs/play/): build = bun tools/play-build.ts (n64js at
                     a pinned commit + our patch, the ROM, hashes); test = bun tools/play-test.ts
                     (headless Chrome: frames, speed, keyboard and touch input, pause, reset, fallback)
  gate G[,G...]      correctness gates: the N64 ROM in the emulator against the host build of the same
                     engine (gemman64t|gemman64|gemmaspec|gemmackpt|gemmabitexact|gemmadyn|gemmatail|
                     gemmafault|gemmaalarm)
Toolchain: $N64_INST, else <repo>/toolchain (scripts/build-sdk.sh).
Emulator: bin/gopher64-llm (gopher64 with emu/gopher64-n64-llm.patch, scripts/build-emu.sh): as fast
as the host allows, hidden window, no audio, own data dir and ROM snapshot per run in build/inst/;
only its own children are ever killed. run and gate take --jobs N (default 1), --realtime, --window,
--rng-seed N, --keep, --hw-timing (timing calibrated on a real console and cart).
Env: GOPHER64=<emulator binary> GOPHER64_ARGS="<flags>" pick another build.`)
		return
	}
	switch os.Args[1] {
	case "version":
		for _, a := range os.Args[2:] {
			if a == "--json" {
				asJSON = true
			}
		}
		cmdVersion()
	case "build":
		cmdBuild(os.Args[2:])
	case "run":
		cmdRun(os.Args[2:])
	case "gate":
		cmdGate(os.Args[2:])
	case "play":
		cmdPlay(os.Args[2:])
	default:
		die("unknown subcommand %q (try --help)", os.Args[1])
	}
}
