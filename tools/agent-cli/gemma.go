package main

// Gemma-4-E2B (docs/engine.md): the N64 ROM in the emulator against the host build of the same engine.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
)

func gemmaPaths() (dir, gguf string) {
	dir = os.Getenv("GEMMA_DIR")
	if dir == "" { // keep the directory src/llm/fsgemma already points at (a checkout may have its own)
		if t, err := os.Readlink(filepath.Join(root, "src/llm/fsgemma")); err == nil {
			dir = t
		}
	}
	if dir == "" {
		dir = filepath.Join(root, "build", "gemma-data")
	}
	gguf = os.Getenv("GEMMA_GGUF")
	if gguf == "" {
		gguf = filepath.Join(root, "models", "gemma-4-E2B-it-Q8_0.gguf")
	}
	return
}

// gemmaPrep makes src/llm/fsgemma (a link to GEMMA_DIR) and fsgemma/model.gguf (a link to the
// GGUF), then builds the prompts, the exported file and the host engine.
func gemmaPrep(extra []string) error {
	dir, gguf := gemmaPaths()
	if _, err := os.Stat(gguf); err != nil {
		return fmt.Errorf("no GGUF at %s: set GEMMA_GGUF to gemma-4-E2B-it-Q8_0.gguf", gguf)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	link := filepath.Join(root, "src/llm/fsgemma")
	if t, err := os.Readlink(link); err != nil || t != dir {
		os.Remove(link)
		if err := os.Symlink(dir, link); err != nil {
			return err
		}
	}
	ml := filepath.Join(link, "model.gguf")
	if t, err := os.Readlink(ml); err != nil || t != gguf {
		os.Remove(ml)
		if err := os.Symlink(gguf, ml); err != nil {
			return err
		}
	}
	unlock := lockFile("make")
	defer unlock()
	out, err := sh(root, "make", append([]string{"-C", "src/llm", "gemma-host"}, extra...)...)
	if err != nil {
		return fmt.Errorf("make gemma-host: %v\n%s", err, out)
	}
	return nil
}

func execCmd(name string, args ...string) *exec.Cmd {
	c := exec.Command(name, args...)
	c.Dir = root
	c.Env = env()
	return c
}

func lastLine(s string) string {
	ls := strings.Split(strings.TrimSpace(s), "\n")
	return ls[len(ls)-1]
}

func trunc(s string, n int) string {
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}

type gmStep struct {
	id  int
	top [][2]float64 // (id, logprob)
}

// hostGemma runs build/gemma on file with the prompt's ids: the greedy tokens and each step's top 5.
func hostGemma(file, prompt string, steps int, extra ...string) ([]gmStep, error) {
	var pr struct {
		Prompts []struct {
			Name string
			Ids  []int
		}
	}
	b, err := os.ReadFile(filepath.Join(root, "src/llm/fsgemma/prompts.json"))
	if err != nil {
		return nil, err
	}
	json.Unmarshal(b, &pr)
	var ids []string
	for _, p := range pr.Prompts {
		if p.Name == prompt {
			for _, id := range p.Ids {
				ids = append(ids, strconv.Itoa(id))
			}
		}
	}
	if ids == nil {
		return nil, fmt.Errorf("no prompt %s", prompt)
	}
	args := append([]string{file, "-i", strings.Join(ids, ","), "-n", strconv.Itoa(steps), "-t", "5", "-b", "4"}, extra...)
	c := execCmd(filepath.Join(root, "build/gemma"), args...)
	out, err := c.Output()
	if err != nil {
		return nil, fmt.Errorf("build/gemma: %v", err)
	}
	ls := strings.Split(string(out), "\n")
	var st []gmStep
	for i, s := range strings.Split(ls[0], ",") {
		id, _ := strconv.Atoi(s)
		st = append(st, gmStep{id: id, top: parseTop(strings.Fields(ls[1+i]))})
	}
	return st, nil
}

func parseTop(f []string) [][2]float64 {
	var t [][2]float64
	for i := 0; i+1 < len(f); i += 2 {
		a, _ := strconv.ParseFloat(f[i], 64)
		b, _ := strconv.ParseFloat(f[i+1], 64)
		t = append(t, [2]float64{a, b})
	}
	return t
}

// n64Gemma parses the ROM's "[gm] tok STEP ID MS ms top ID LP ..." lines.
func n64Gemma(log string) ([]gmStep, []float64) {
	re := regexp.MustCompile(`^\[gm\] tok (\d+) (\d+) (\d+) ms top (.*)$`)
	var st []gmStep
	var ms []float64
	for _, l := range strings.Split(log, "\n") {
		if m := re.FindStringSubmatch(strings.TrimSpace(l)); m != nil {
			id, _ := strconv.Atoi(m[2])
			t, _ := strconv.ParseFloat(m[3], 64)
			st = append(st, gmStep{id: id, top: parseTop(strings.Fields(m[4]))})
			ms = append(ms, t)
		}
	}
	return st, ms
}

// gate gemman64 / gemman64t: llmgemma.z64 with the weights on an SD card image gives the host
// engine's greedy tokens on the same file (gemman64t: the file cut to 2 layers, fast), or parts
// from them only at a host near-tie (top two within 0.1), and close logprobs.
func gateGemmaN64(name string, steps int, cflags string, extra []string) []result {
	if _, _, patched := emulator(); !patched {
		return []result{{"emulator", false, "needs the patched gopher64 (bin/gopher64-llm) for its SD card image"}}
	}
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	file := "gemma.bin"
	if name == "gemman64t" {
		file = "gemma-l2.bin"
	}
	img := strings.TrimSuffix(file, ".bin") + "-sd.img"
	prompt := "max"
	vars := append([]string{"fsgemma/" + file, "fsgemma/" + img, "llmgemma.z64", "GEMMA_PROMPT=" + prompt,
		"GEMMA_STEPS=" + strconv.Itoa(steps), "GEMMA_CTX=256"}, extra...)
	snaps, err := snapBuild("src/llm", cflags, vars, nil, "src/llm/llmgemma.z64")
	if err != nil {
		return []result{{"build " + file + ", " + img + ", llmgemma.z64", false, err.Error()}}
	}
	host, err := hostGemma(filepath.Join(root, "src/llm/fsgemma", file), prompt, steps)
	if err != nil {
		return []result{{"host engine", false, err.Error()}}
	}
	sdimg := filepath.Join(root, "src/llm/fsgemma", img)
	secs := 300
	if name == "gemman64" {
		secs = 900 + 300*steps
	}
	log, hit := runROMImg(snaps[0], secs, `\[gm\] done|ASSERTION`, sdimg, false)
	saveLog("llmgemma-"+name, log)
	got, ms := n64Gemma(log)
	var rs []result
	rs = append(rs, result{"ROM ran to the end", hit && strings.Contains(log, "[gm] done"), strings.Join(grepLines(log, `^\[gm\] (ctx|prefill|done|profile)`), " | ")})
	// logprobs: relative to the chosen token, for the tokens in both top-5 lists within 15 nats. The
	// tail of the masked distribution moves by about a nat between two float builds of the same
	// code (host -O2 against -O2 -ffast-math), so the bound is loose; the tokens are the check.
	same, first, pairs, sumd, maxd := 0, -1, 0, 0.0, 0.0
	for i := 0; i < len(got) && i < len(host); i++ {
		if got[i].id != host[i].id {
			first = i
			break
		}
		same++
		hm, gm := map[int]float64{}, map[int]float64{}
		for _, t := range host[i].top {
			hm[int(t[0])] = t[1] - host[i].top[0][1]
		}
		for _, t := range got[i].top {
			gm[int(t[0])] = t[1] - got[i].top[0][1]
		}
		for id, v := range gm {
			if h, ok := hm[id]; ok && id != got[i].id && v > -15 && h > -15 {
				dd := math.Abs(v - h)
				sumd += dd
				maxd = math.Max(maxd, dd)
				pairs++
			}
		}
	}
	mean := 0.0
	if pairs > 0 {
		mean = sumd / float64(pairs)
	}
	d := fmt.Sprintf("%d/%d greedy tokens equal, relative logprob diff mean %.3f max %.3f (%d pairs)", same, len(host), mean, maxd, pairs)
	pass := same == len(host) && mean < 2.0
	if first >= 0 && len(host[first].top) > 1 {
		gap := host[first].top[0][1] - host[first].top[1][1]
		d += fmt.Sprintf(" (part at %d, host top-2 gap %.4f)", first, gap)
		pass = gap < 0.1 && mean < 2.0
	}
	var sum float64
	for _, m := range ms {
		sum += m
	}
	if len(ms) > 0 {
		d += fmt.Sprintf("; emulated %.1f s/token", sum/float64(len(ms))/1000)
	}
	rs = append(rs, result{"N64 == host engine on " + file + ", prompt " + prompt, pass, d})
	return rs
}

// gate gemmaspec: draft-and-verify gives exactly the tokens of one-at-a-time decoding.
// Host (build/gemma, the full file, the Pong prompt at window 384): -k 4 with the MTP drafter ==
// -k 0, greedy and sampled (temperature 0.7, top-p 0.9, seed 1); reports tokens per pass.
// N64 (llmgemma.z64 on the 2-layer file, where the drafter's guesses never match): K=4 with
// GM_ORACLE drafts (the K=0 run's own tokens, one wrong every third pass, so passes accept 0 to 4)
// == K=0, greedy and sampled; and K=4 with the real drafter == K=0 greedy.
func gateGemmaSpec(steps int, cflags string, extra []string) []result {
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	var rs []result
	// host
	var pr struct {
		Prompts []struct {
			Name string
			Ids  []int
		}
	}
	b, _ := os.ReadFile(filepath.Join(root, "src/llm/fsgemma/prompts.json"))
	json.Unmarshal(b, &pr)
	var ids []string
	for _, p := range pr.Prompts {
		if p.Name == "pong" {
			for _, id := range p.Ids {
				ids = append(ids, strconv.Itoa(id))
			}
		}
	}
	hn := 64
	host := func(a ...string) (string, string) {
		args := append([]string{"src/llm/fsgemma/gemma.bin", "-i", strings.Join(ids, ","), "-n", strconv.Itoa(hn), "-b", "8", "-w", "384"}, a...)
		c := execCmd(filepath.Join(root, "build/gemma"), args...)
		var so, se strings.Builder
		c.Stdout, c.Stderr = &so, &se
		c.Run()
		return so.String(), strings.TrimSpace(se.String())
	}
	mtp := []string{"-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", "4"}
	smp := []string{"-T", "0.7", "-P", "0.9", "-S", "1"}
	type hr struct{ out, stat string }
	hres := make([]hr, 4)
	var wg sync.WaitGroup
	for i, a := range [][]string{nil, mtp, smp, append(append([]string{}, smp...), mtp...)} { // one at a time: the host is shared
		o, s := host(a...)
		hres[i] = hr{o, s}
	}
	for i, nm := range []string{"greedy", "sampled"} {
		a, d := hres[2*i], hres[2*i+1]
		ok := a.out != "" && a.out == d.out
		rs = append(rs, result{fmt.Sprintf("host, Pong prompt, %d tokens %s: drafts (k 4) == none", hn, nm), ok, d.stat})
	}
	// N64 on the 2-layer file
	if _, _, patched := emulator(); !patched {
		return append(rs, result{"emulator", false, "needs the patched gopher64 (bin/gopher64-llm) for its SD card image"})
	}
	vars := []string{"fsgemma/gemma-l2.bin", "fsgemma/gemma-l2-sd.img", "fsgemma/gemma-mtp.bin", "llmgemma.z64", "GEMMA_FILE=gemma-l2.bin", "GEMMA_PROMPT=max",
		"GEMMA_STEPS=" + strconv.Itoa(steps), "GEMMA_CTX=256", "GEMMA_BATCH=5", "GEMMA_NOUT=5"}
	sm := " -DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=7"
	build := func(k, cf string) (string, error) {
		s, err := snapBuild("src/llm", strings.TrimSpace(cflags+" "+cf), append(append([]string{}, vars...), append([]string{"GEMMA_K=" + k}, extra...)...), nil, "src/llm/llmgemma.z64")
		if err != nil {
			return "", err
		}
		return s[0], nil
	}
	sdimg := filepath.Join(root, "src/llm/fsgemma/gemma-l2-sd.img")
	run := func(rom, tag string) []gmStep {
		log, _ := runROMImg(rom, 600, `\[gm\] done|ASSERTION`, sdimg, false)
		saveLog("llmgemma-gemmaspec-"+tag, log)
		st, _ := n64Gemma(log)
		return st
	}
	same := func(a, b []gmStep) bool {
		if len(a) != len(b) || len(a) == 0 {
			return false
		}
		for i := range a {
			if a[i].id != b[i].id || fmt.Sprint(a[i].top) != fmt.Sprint(b[i].top) {
				return false
			}
		}
		return true
	}
	r0, err := build("0", "")
	if err != nil {
		return append(rs, result{"build K=0", false, err.Error()})
	}
	base := run(r0, "k0")
	var orc []string
	for _, s := range base {
		orc = append(orc, strconv.Itoa(s.id))
	}
	if len(orc) == 0 {
		return append(rs, result{"N64 K=0 run", false, "no tokens"})
	}
	o := " -DGM_ORACLE=" + strings.Join(orc, ",")
	roms := map[string]string{}
	for _, c := range [][3]string{{"k4orc", "4", o}, {"k0s", "0", sm}, {"k4orcs", "4", o + sm}, {"k4", "4", ""}} {
		r, err := build(c[1], c[2])
		if err != nil {
			return append(rs, result{"build " + c[0], false, err.Error()})
		}
		roms[c[0]] = r
	}
	got := map[string][]gmStep{}
	var mu sync.Mutex
	sem := make(chan bool, 2) // two emulators at a time
	for tag, rom := range roms {
		wg.Add(1)
		go func(tag, rom string) {
			defer wg.Done()
			sem <- true
			st := run(rom, tag)
			<-sem
			mu.Lock()
			got[tag] = st
			mu.Unlock()
		}(tag, rom)
	}
	wg.Wait()
	acc := grepLines(readLog("llmgemma-gemmaspec-k4orc"), `^\[gm\] pass `)
	rs = append(rs,
		result{"N64, 2 layers, greedy: oracle drafts (K 4) == none", same(base, got["k4orc"]), fmt.Sprintf("%d tokens; %s", len(base), lastOf(acc))},
		result{"N64, 2 layers, sampled 0.7/0.9: oracle drafts == none", same(got["k0s"], got["k4orcs"]), fmt.Sprintf("%d tokens", len(got["k0s"]))},
		result{"N64, 2 layers, greedy: MTP drafter (K 4) == none", same(base, got["k4"]), fmt.Sprintf("%d tokens", len(got["k4"]))})
	return rs
}

func lastOf(s []string) string {
	if len(s) == 0 {
		return ""
	}
	return s[len(s)-1]
}

func readLog(name string) string {
	b, _ := os.ReadFile(filepath.Join(root, "build/logs", name+".log"))
	return string(b)
}

// gate gemmackpt: SD-card checkpoints (-DGM_CKPT) on the 2-layer file, sampled with drafts, a
// checkpoint every 8 emulated seconds, on APFS clones of the image written through
// (GOPHER64_SD_WRITE=1, an option of emu/gopher64-n64-llm.patch). A run with
// checkpoints == one without; a run that loses power halfway through checkpoint 9 (-DGM_CKPT_TORN:
// header first, then half the payload) resumes from checkpoint 8 when booted again and finishes
// with the same tokens and logprobs.
func gateGemmaCkpt(steps int, cflags string, extra []string) []result {
	if _, _, patched := emulator(); !patched {
		return []result{{"emulator", false, "needs the patched gopher64 (bin/gopher64-llm)"}}
	}
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	dir := filepath.Join(root, "src/llm/fsgemma")
	img := filepath.Join(dir, "gemma-l2-sd.img")
	vars := []string{"fsgemma/gemma-l2.bin", "fsgemma/gemma-l2-sd.img", "fsgemma/gemma-mtp.bin", "llmgemma.z64", "GEMMA_FILE=gemma-l2.bin", "GEMMA_PROMPT=max",
		"GEMMA_STEPS=" + strconv.Itoa(steps), "GEMMA_CTX=256", "GEMMA_BATCH=4", "GEMMA_NOUT=4", "GEMMA_K=3"}
	sm := "-DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=7"
	build := func(cf string) (string, error) {
		s, err := snapBuild("src/llm", strings.TrimSpace(cflags+" "+sm+" "+cf), append(append([]string{}, vars...), extra...), nil, "src/llm/llmgemma.z64")
		if err != nil {
			return "", err
		}
		return s[0], nil
	}
	none, err := build("")
	if err != nil {
		return []result{{"build", false, err.Error()}}
	}
	ref, err := build("-DGM_CKPT -DGM_CKPT_SECS=8")
	if err != nil {
		return []result{{"build", false, err.Error()}}
	}
	torn, err := build("-DGM_CKPT -DGM_CKPT_SECS=8 -DGM_CKPT_TORN=9")
	if err != nil {
		return []result{{"build", false, err.Error()}}
	}
	ref2, err := build("-DGM_CKPT -DGM_CKPT_SECS=8") // a run's snapshot is removed after it, so the resume gets its own
	if err != nil {
		return []result{{"build", false, err.Error()}}
	}
	clone := func(name string) string {
		p := filepath.Join(dir, name)
		os.Remove(p)
		exec.Command("cp", "-c", img, p).Run()
		return p
	}
	a, b := clone("ckgate-a.img"), clone("ckgate-b.img")
	defer os.Remove(a)
	defer os.Remove(b)
	until := `\[gm\] done|ASSERTION|power lost`
	lnone, _ := runROMImg(none, 600, until, img, false)
	lref, _ := runROMImg(ref, 600, until, a, true)
	ltorn, _ := runROMImg(torn, 600, until, b, true)
	lres, _ := runROMImg(ref2, 600, until, b, true)
	saveLog("llmgemma-gemmackpt-resume", lres)
	snone, _ := n64Gemma(lnone)
	sref, _ := n64Gemma(lref)
	sres, _ := n64Gemma(lres)
	var ids []string
	for _, l := range grepLines(lres, `^\[gm\] resumed ids `) {
		f := strings.Fields(l)
		ids = append(ids, strings.Split(f[len(f)-1], ",")...)
	}
	same := func(x, y []gmStep) bool { return len(x) > 0 && fmt.Sprint(x) == fmt.Sprint(y) }
	hostSteps, _, herr := hostRun("build/gemma", []string{"src/llm/fsgemma/gemma-l2.bin", "-i", promptIds("max"), "-n", strconv.Itoa(steps), "-t", "5", "-b", "4", "-c", "256",
		"-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", "3", "-T", "0.7", "-P", "0.9", "-S", "7"})
	ook, od := false, "host run failed"
	if herr == nil {
		ook, od = outFileCheck("gemmackpt", lres, b, filepath.Join(dir, "gemma-l2.bin"), hostSteps)
	}
	full := len(ids)+len(sres) == len(sref)
	for i := range ids {
		if full && ids[i] != strconv.Itoa(sref[i].id) {
			full = false
		}
	}
	full = full && len(sres) > 0 && same(sres, sref[len(sref)-len(sres):])
	return []result{
		{"checkpoints on == off", same(snone, sref), fmt.Sprintf("%d tokens; %d checkpoints written", len(sref), len(grepLines(lref, `^\[gm\] checkpoint \d+: slot`)))},
		{"power lost in checkpoint 9: resumes from 8 with the same tokens", strings.Contains(ltorn, "power lost") && full,
			strings.Join(grepLines(lres, `^\[gm\] (checkpoint .*(loaded|mismatch)|resumed:)`), " | ")},
		{"output file after the power loss and resume == host program", ook, od},
	}
}

// gate gemmabitexact: the host build of gemma.c (build/gemma, -ffp-contract=off, newlib's float math,
// denormals flushed) computes what the N64 ROM does, bit for bit. llmgemma.z64 on the 2-layer file,
// sampled (temperature 0.7, top-p 0.9, seed 7) with the MTP drafter (K 3, 4-token passes) and
// -DGM_LOGHASH, against build/gemma on the same file and settings: every logits row's hash, every
// token and its top 5, and every pass (position, tokens emitted, drafted, accepted) equal.
// GEMMA_PONG_LOG=LOG[,LOG...] also checks a Pong run's log (tools/gemma-decode.ts reads the same
// lines): build/gemma-fence with the log's settings (seed, ctx, window, drafts) must give the same
// token ids and top 5 at every step the log has and the same pass lines.
type gmPass struct{ pass, pos, emitted, drafted, accepted int }

func passLines(log, pre string) []gmPass {
	re := regexp.MustCompile(pre + `pass (\d+): pos (\d+), (\d+) emitted[^;]*; (\d+) drafted, (\d+) accepted`)
	var ps []gmPass
	for _, l := range strings.Split(log, "\n") {
		if m := re.FindStringSubmatch(strings.TrimSpace(l)); m != nil {
			a := make([]int, 5)
			for i := range a {
				a[i], _ = strconv.Atoi(m[i+1])
			}
			ps = append(ps, gmPass{a[0], a[1], a[2], a[3], a[4]})
		}
	}
	return ps
}

// kdynEnv: the ROM's drafts-per-pass rule as the host's GM_KDYN (from its "[gm] ctx C," and "[gm] cache: CA
// positions + N segments of S" lines); nil for a ROM without extra segments
func kdynEnv(log string) []string {
	c := regexp.MustCompile(`\[gm\] ctx (\d+),`).FindStringSubmatch(log)
	s := regexp.MustCompile(`\[gm\] cache: \d+ positions \+ (\d+) segments of (\d+)`).FindStringSubmatch(log)
	if c == nil || s == nil || s[1] == "0" {
		return nil
	}
	return []string{"GM_KDYN=" + c[1] + "," + s[2]}
}

func lhashLines(log, pre string) map[int]string {
	re := regexp.MustCompile(pre + `lhash (\d+) ([0-9a-f]+)`)
	h := map[int]string{}
	for _, l := range strings.Split(log, "\n") {
		if m := re.FindStringSubmatch(strings.TrimSpace(l)); m != nil {
			s, _ := strconv.Atoi(m[1])
			h[s] = m[2]
		}
	}
	return h
}

// hostRun runs a host engine binary; returns its steps (ids and top 5) and its stderr.
func hostRun(bin string, args []string, env ...string) ([]gmStep, string, error) {
	c := execCmd(filepath.Join(root, bin), args...)
	c.Env = append(c.Env, env...)
	var so, se strings.Builder
	c.Stdout, c.Stderr = &so, &se
	if err := c.Run(); err != nil {
		return nil, se.String(), fmt.Errorf("%s: %v %s", bin, err, se.String())
	}
	ls := strings.Split(so.String(), "\n")
	var st []gmStep
	for i, s := range strings.Split(ls[0], ",") {
		id, _ := strconv.Atoi(s)
		st = append(st, gmStep{id: id, top: parseTop(strings.Fields(ls[1+i]))})
	}
	return st, se.String(), nil
}

func promptIds(name string) string {
	var pr struct {
		Prompts []struct {
			Name string
			Ids  []int
		}
	}
	b, _ := os.ReadFile(filepath.Join(root, "src/llm/fsgemma/prompts.json"))
	json.Unmarshal(b, &pr)
	var ids []string
	for _, p := range pr.Prompts {
		if p.Name == name {
			for _, id := range p.Ids {
				ids = append(ids, strconv.Itoa(id))
			}
		}
	}
	return strings.Join(ids, ",")
}

// cmpSteps: the number of equal leading steps of a (N64) against b (host), and a description
func cmpSteps(a, b []gmStep) (int, string) {
	for i := range a {
		if i >= len(b) {
			return i, fmt.Sprintf("host stopped after %d tokens", len(b))
		}
		if a[i].id != b[i].id || fmt.Sprint(a[i].top) != fmt.Sprint(b[i].top) {
			return i, fmt.Sprintf("first difference at token %d: N64 %d %v, host %d %v", i, a[i].id, a[i].top, b[i].id, b[i].top)
		}
	}
	return len(a), ""
}

func cmpPasses(a, b []gmPass) (int, string) {
	for i := range a {
		if i >= len(b) {
			return i, fmt.Sprintf("host has %d passes", len(b))
		}
		if a[i] != b[i] {
			return i, fmt.Sprintf("first pass difference: N64 %+v, host %+v", a[i], b[i])
		}
	}
	return len(a), ""
}

func gateGemmaBitExact(steps int, cflags string, extra []string) []result {
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	var rs []result
	if _, _, patched := emulator(); !patched {
		rs = append(rs, result{"emulator", false, "needs the patched gopher64 (bin/gopher64-llm)"})
	} else {
		// GEMMA_BITEXACT: which files (default both; the full one takes about 40 minutes emulated)
		which := os.Getenv("GEMMA_BITEXACT")
		if which == "" {
			which = "l2,full"
		}
		for _, w := range strings.Split(which, ",") {
			if w != "l2" && w != "full" {
				continue // GEMMA_BITEXACT=none: only the Pong log
			}
			file, img, n, secs := "gemma-l2.bin", "gemma-l2-sd.img", steps, 900
			if w == "full" {
				file, img, n, secs = "gemma.bin", "gemma-sd.img", 6, 7200
			}
			vars := []string{"fsgemma/" + file, "fsgemma/" + img, "fsgemma/gemma-mtp.bin", "llmgemma.z64", "GEMMA_FILE=" + file, "GEMMA_PROMPT=max",
				"GEMMA_STEPS=" + strconv.Itoa(n), "GEMMA_CTX=256", "GEMMA_BATCH=4", "GEMMA_NOUT=4", "GEMMA_K=3"}
			snaps, err := snapBuild("src/llm", strings.TrimSpace(cflags+" -DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=7 -DGM_LOGHASH"), append(vars, extra...), nil, "src/llm/llmgemma.z64")
			if err != nil {
				rs = append(rs, result{"build llmgemma.z64 on " + file, false, err.Error()})
				continue
			}
			log, _ := runROMImg(snaps[0], secs, `\[gm\] done|ASSERTION`, filepath.Join(root, "src/llm/fsgemma", img), false)
			saveLog("llmgemma-gemmabitexact-"+w, log)
			n64, _ := n64Gemma(log)
			host, herr, err := hostRun("build/gemma", []string{"src/llm/fsgemma/" + file, "-i", promptIds("max"), "-n", strconv.Itoa(n), "-t", "5", "-b", "4", "-c", "256",
				"-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", "3", "-T", "0.7", "-P", "0.9", "-S", "7"}, append(kdynEnv(log), "GM_LOGHASH=1", "GM_PASSLOG=1")...)
			if err != nil {
				rs = append(rs, result{"host engine on " + file, false, err.Error()})
				continue
			}
			nh, hh := lhashLines(log, `\[gm\] `), lhashLines(herr, "")
			same := 0
			for s := 0; s < len(nh); s++ {
				if nh[s] == "" || nh[s] != hh[s] {
					break
				}
				same++
			}
			ns, sd := cmpSteps(n64, host)
			pp := passLines(log, `\[gm\] `)
			np, pd := cmpPasses(pp, passLines(herr, ""))
			acc := 0
			if len(pp) > 0 {
				acc = pp[len(pp)-1].accepted
			}
			ok := len(n64) == n && len(host) == n && ns == n && same == n && pd == ""
			rs = append(rs, result{"N64 == host bit for bit on " + file + ", sampled, K 3", ok,
				fmt.Sprintf("%d/%d logits hashes, %d/%d tokens with top 5, %d passes (%d drafts accepted) equal %s %s", same, len(nh), ns, len(n64), np, acc, sd, pd)})
		}
	}
	if pl := os.Getenv("GEMMA_PONG_LOG"); pl != "" {
		var log strings.Builder
		for _, f := range strings.Split(pl, ",") {
			b, err := os.ReadFile(f)
			if err != nil {
				return append(rs, result{"Pong log", false, err.Error()})
			}
			log.Write(b)
		}
		lg := log.String()
		num := func(pat string, def int) int {
			if m := regexp.MustCompile(pat).FindStringSubmatch(lg); m != nil {
				v, _ := strconv.Atoi(m[1])
				return v
			}
			return def
		}
		seed, ctx, win, k := num(`seed (\d+)`, -1), num(`\[gm\] ctx (\d+),`, 0), num(`window (\d+), batch`, 0), num(`(\d+) drafts per pass`, 0)
		gen := num(`up to (\d+) tokens to generate`, 0)
		// tok lines by their step number (a resumed log may repeat steps; the last one counts)
		bystep := map[int]gmStep{}
		maxs := -1
		tre := regexp.MustCompile(`^\[gm\] tok (\d+) (\d+) \d+ ms top (.*)$`)
		for _, l := range strings.Split(lg, "\n") {
			if m := tre.FindStringSubmatch(strings.TrimSpace(l)); m != nil {
				s, _ := strconv.Atoi(m[1])
				id, _ := strconv.Atoi(m[2])
				bystep[s] = gmStep{id: id, top: parseTop(strings.Fields(m[3]))}
				if s > maxs {
					maxs = s
				}
			}
		}
		// the steps before a resume are in "resumed ids" lines (ids only)
		var resumed []int
		for _, l := range grepLines(lg, `^\[gm\] resumed ids `) {
			f := strings.Fields(l)
			for _, s := range strings.Split(f[len(f)-1], ",") {
				v, _ := strconv.Atoi(s)
				resumed = append(resumed, v)
			}
		}
		temp := regexp.MustCompile(`temperature ([\d.]+)`).FindStringSubmatch(lg)
		topp := regexp.MustCompile(`top-p ([\d.]+)`).FindStringSubmatch(lg)
		if seed < 0 || ctx == 0 || temp == nil || topp == nil || maxs < 0 {
			return append(rs, result{"Pong log", false, "no sampling / ctx / tok lines in " + pl})
		}
		// the steps the log has: resumed ids (no top 5), then tok lines numbered from len(resumed)
		host, herr, err := hostRun("build/gemma-fence", []string{"src/llm/fsgemma/gemma.bin", "-i", promptIds("pong"), "-n", strconv.Itoa(gen), "-t", "5", "-b", "4",
			"-c", strconv.Itoa(ctx), "-w", strconv.Itoa(win), "-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", strconv.Itoa(k), "-T", temp[1], "-P", topp[1], "-S", strconv.Itoa(seed)}, "GM_PASSLOG=1", "GM_THREADS=4")
		if err != nil {
			return append(rs, result{"host Pong run", false, err.Error()})
		}
		d := ""
		for i, id := range resumed {
			if i >= len(host) || host[i].id != id {
				d = fmt.Sprintf("resumed id %d differs", i)
				break
			}
		}
		ns, nlog, sd := 0, 0, ""
		for s := 0; s <= maxs; s++ {
			a, ok := bystep[s]
			if !ok {
				continue
			}
			nlog++
			if s >= len(host) || a.id != host[s].id || fmt.Sprint(a.top) != fmt.Sprint(host[s].top) {
				if sd == "" {
					sd = fmt.Sprintf("first difference at token %d: N64 %d %v", s, a.id, a.top)
					if s < len(host) {
						sd += fmt.Sprintf(", host %d %v", host[s].id, host[s].top)
					}
				}
				continue
			}
			if sd == "" {
				ns++
			}
		}
		ps := passLines(lg, `\[gm\] `)
		hp := passLines(herr, "")
		np, pd := 0, ""
		for _, p := range ps { // the log's passes are numbered as the host's (the counts were restored from the checkpoint)
			if p.pass < 1 || p.pass > len(hp) || hp[p.pass-1] != p {
				pd = fmt.Sprintf("first pass difference: N64 %+v", p)
				if p.pass >= 1 && p.pass <= len(hp) {
					pd += fmt.Sprintf(", host %+v", hp[p.pass-1])
				}
				break
			}
			np++
		}
		ok := d == "" && sd == "" && pd == "" && np > 0
		rs = append(rs, result{fmt.Sprintf("Pong run (seed %d, ctx %d, window %d, K %d) == host", seed, ctx, win, k), ok,
			fmt.Sprintf("%d resumed ids, %d/%d logged tokens with top 5, %d/%d logged passes equal; host made %d tokens %s %s %s", len(resumed), ns, nlog, np, len(ps), len(host), d, sd, pd)})
	}
	return rs
}
