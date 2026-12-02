package main

// Gates for the hardware-run hardening: SD faults, bad checkpoints, foreign checkpoints (gemmafault)
// and the divergence alarm (gemmaalarm), all on the 2-layer file with checkpoints on image clones.

import (
	"crypto/sha256"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const faultSteps = 24

func l2Build(cflags, cf string, seed int, extra ...string) (string, error) {
	vars := []string{"fsgemma/gemma-l2.bin", "fsgemma/gemma-l2-sd.img", "fsgemma/gemma-mtp.bin", "llmgemma.z64", "GEMMA_FILE=gemma-l2.bin", "GEMMA_PROMPT=max",
		"GEMMA_STEPS=" + strconv.Itoa(faultSteps), "GEMMA_CTX=256", "GEMMA_BATCH=4", "GEMMA_NOUT=4", "GEMMA_K=3"}
	s, err := snapBuild("src/llm", strings.TrimSpace(fmt.Sprintf("%s -DLLM_PI_FAST -DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=%d -DGM_CKPT -DGM_CKPT_SECS=8 %s", cflags, seed, cf)), append(vars, extra...), nil, "src/llm/llmgemma.z64")
	if err != nil {
		return "", err
	}
	return s[0], nil
}

func l2Host() ([]gmStep, string, error) {
	return hostRun("build/gemma", []string{"src/llm/fsgemma/gemma-l2.bin", "-i", promptIds("max"), "-n", strconv.Itoa(faultSteps), "-t", "5", "-b", "4", "-c", "256",
		"-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", "3", "-T", "0.7", "-P", "0.9", "-S", "7"}, "GM_LOGHASH=1")
}

func l2Clone(name string) string {
	p := filepath.Join(root, "src/llm/fsgemma", name)
	os.Remove(p)
	exec.Command("cp", "-c", filepath.Join(root, "src/llm/fsgemma/gemma-l2-sd.img"), p).Run()
	return p
}

// imgBytes: n bytes of the image at the sector a log line names
func imgBytes(log, pat, img string, n int) []byte {
	m := regexp.MustCompile(pat).FindStringSubmatch(log)
	if m == nil {
		return nil
	}
	sec, _ := strconv.ParseInt(m[1], 10, 64)
	f, err := os.Open(img)
	if err != nil {
		return nil
	}
	defer f.Close()
	b := make([]byte, n)
	f.ReadAt(b, sec*512)
	return b
}

func num(log, pat string) int { return logInt(log, pat) }

const ckptSect = `\[gm\] checkpoint file: sector (\d+)`

func gateGemmaFault(cflags string, extra []string) []result {
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	host, _, err := l2Host()
	if err != nil {
		return []result{{"host run", false, err.Error()}}
	}
	// all ROMs first, one build at a time
	cfg := map[string]string{
		"read":   "-DSDF_FAULT -DSDF_SLOW_S=2 -DSDF_HARD_S=20 -DSDF_F_RERR=7 -DSDF_F_RHANG=40",
		"write":  "-DSDF_FAULT -DSDF_F_WERR=4 -DSDF_F_WERR_TO=22",
		"badck":  "-DGM_FAULT_CKPT=4 -DGM_CKPT_TORN=5",
		"torn1":  "-DGM_CKPT_TORN=1",
		"plain":  "",
		"badout": "-DGM_FAULT_OUT=3",
		"dead":   "-DSDF_FAULT -DSDF_F_RDEAD=60",
		"stuck":  "-DSDF_FAULT -DSDF_SLOW_S=2 -DSDF_HARD_S=20 -DSDF_F_RSTUCK=60",
	}
	rom := map[string]string{}
	for k, cf := range cfg {
		if rom[k], err = l2Build(cflags, cf, 7, extra...); err != nil {
			return []result{{"build " + k, false, err.Error()}}
		}
	}
	plain2, err := l2Build(cflags, "", 7, extra...)
	if err != nil {
		return []result{{"build", false, err.Error()}}
	}
	other, err := l2Build(cflags, "", 8, extra...)
	if err != nil {
		return []result{{"build", false, err.Error()}}
	}
	until := `\[gm\] done|ASSERTION|power lost|STOPPED:`
	run := func(k, rom, img string) string {
		l, _ := runROMImg(rom, 900, until, img, true)
		saveLog("llmgemma-gemmafault-"+k, l)
		return l
	}
	okTokens := func(l string) bool {
		s, _ := n64Gemma(l)
		n, _ := cmpSteps(s, host)
		return n == faultSteps && len(s) == faultSteps
	}
	sd := func(l string) string { return lastOf(grepLines(l, `^\[gm\] sd: `)) }
	var rs []result
	img := map[string]string{}
	for _, k := range []string{"read", "write", "badck", "badout", "dead", "stuck"} {
		img[k] = l2Clone("fault-" + k + ".img")
		defer os.Remove(img[k])
	}
	logs := map[string]string{}
	names := []string{"read", "write", "badck", "badout", "dead", "stuck"}
	out := make([]string, len(names))
	parallel(len(names), func(i int) { out[i] = run(names[i], rom[names[i]], img[names[i]]) })
	for i, k := range names {
		logs[k] = out[i]
	}
	l := logs["read"]
	rs = append(rs, result{"every 7th read fails, one is late: same tokens, retried, no command while busy",
		okTokens(l) && num(l, `(\d+) retries`) > 3 && num(l, `(\d+) timeouts`) >= 1 && strings.Contains(l, "0 commands issued while the cart was busy"), sd(l)})
	l = logs["write"]
	bad := len(grepLines(l, `^\[gm\] checkpoint \d+: .*BAD`))
	good := len(grepLines(l, `^\[gm\] checkpoint \d+: .*read back OK`))
	ok, d := outFileCheck("gemmafault-write", l, img["write"], filepath.Join(root, "src/llm/fsgemma/gemma-l2.bin"), host)
	rs = append(rs, result{"a stretch of failed writes: the run goes on, same tokens, later checkpoints and the output file good",
		okTokens(l) && bad > 0 && good > 0 && num(l, `(\d+) write errors`) > 3 && ok, fmt.Sprintf("%d checkpoints BAD, %d OK; %s; %s", bad, good, sd(l), d)})
	// checkpoint 4 lands wrong, power lost in 5: 3 is loaded; the resumed run loses power in its first
	// checkpoint: 3 must still be there; then it ends with the host's tokens
	l = logs["badck"]
	l2 := run("torn1", rom["torn1"], img["badck"])
	l3 := run("plain", rom["plain"], img["badck"])
	s3, _ := n64Gemma(l3)
	tail := len(s3) > 0 && len(s3) <= len(host) && fmt.Sprint(s3) == fmt.Sprint(host[len(host)-len(s3):])
	ok, d = outFileCheck("gemmafault-badck", l3, img["badck"], filepath.Join(root, "src/llm/fsgemma/gemma-l2.bin"), host)
	rs = append(rs, result{"a checkpoint that lands wrong is seen and never costs the good one (two power losses)",
		strings.Contains(l, "checkpoint 4: slot 0") && len(grepLines(l, `checkpoint 4: .*BAD`)) == 1 && strings.Contains(l2, "checkpoint 3 (slot 1") && strings.Contains(l2, "power lost") &&
			strings.Contains(l3, "checkpoint 3 (slot 1") && tail && ok,
		strings.Join(append(grepLines(l, `checkpoint 4: `), append(grepLines(l2, `loaded`), grepLines(l3, `loaded|resumed: `)...)...), " | ") + "; " + d})
	l = logs["badout"]
	rs = append(rs, result{"an output write that lands wrong is seen, the run goes on", okTokens(l) && num(l, `(\d+) bad output writes`) == 1, sd(l)})
	rs = append(rs, result{"reads that keep failing stop with a screen", strings.Contains(logs["dead"], "STOPPED: SD ERROR POWER OFF: SC64 SD read failed 4 times"), lastOf(grepLines(logs["dead"], `STOPPED:`))})
	rs = append(rs, result{"a card that stays busy stops with a screen (bounded wait)", strings.Contains(logs["stuck"], "STOPPED: SD ERROR POWER OFF: SC64 SD read still busy after 20 s"), lastOf(grepLines(logs["stuck"], `STOPPED:`))})
	// a finished run's card in another build's hands: it stops and nothing on the card changes
	h0 := sha256.Sum256(imgBytes(l3, ckptSect, img["badck"], 16<<20))
	lo := run("other", other, img["badck"])
	h1 := sha256.Sum256(imgBytes(lo, ckptSect, img["badck"], 16<<20))
	rs = append(rs, result{"a checkpoint of another configuration stops the run and is not touched", strings.Contains(lo, "STOPPED: OTHER RUN ON CARD") && h0 == h1 && h0 != sha256.Sum256(nil), lastOf(grepLines(lo, `STOPPED:`))})
	// a valid header whose payload does not read back must not start over
	m := regexp.MustCompile(ckptSect).FindStringSubmatch(l3)
	if m != nil {
		sec, _ := strconv.ParseInt(m[1], 10, 64)
		if f, err := os.OpenFile(img["badck"], os.O_RDWR, 0); err == nil {
			for s := int64(0); s < 2; s++ {
				b := make([]byte, 1)
				f.ReadAt(b, sec*512+s*(8<<20)+512+3000)
				b[0] ^= 4
				f.WriteAt(b, sec*512+s*(8<<20)+512+3000)
			}
			f.Close()
		}
	}
	lb := run("both", plain2, img["badck"])
	rs = append(rs, result{"both checkpoints damaged: stops instead of starting over", strings.Contains(lb, "STOPPED: CKPT BAD POWER OFF"), lastOf(grepLines(lb, `STOPPED:`))})
	return rs
}

// gate gemmaalarm: the divergence alarm (rom:/hashes.bin): all hashes match; a flipped token or prompt-pass hash is
// reported at exactly that place and counted once, with the tokens unchanged; one flipped weight bit on the card
// diverges in the first prompt pass; a resumed run keeps counting; without a table the alarm is off.
func gateGemmaAlarm(cflags string, extra []string) []result {
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	host, herr, err := l2Host()
	if err != nil {
		return []result{{"host run", false, err.Error()}}
	}
	np := len(strings.Split(promptIds("max"), ","))
	ef := filepath.Join(root, "build/logs/gemmaalarm-host.err")
	os.WriteFile(ef, []byte(herr), 0o644)
	table := func(name string, flip ...string) string {
		p := filepath.Join(root, "build/logs/gemmaalarm-"+name+".bin")
		out, err := sh(root, "bun", append([]string{"tools/gemma-hashes.ts", ef, p, "--np", strconv.Itoa(np), "--ctx", "256", "--seed", "7", "--batch", "4"}, flip...)...)
		if err != nil {
			fmt.Fprintln(os.Stderr, out)
		}
		return p
	}
	type cs struct{ name, hashes, cf string }
	cases := []cs{{"good", table("good"), ""}, {"token", table("token", "--flip-token", "10"), ""}, {"pass", table("pass", "--flip-pass", "2"), ""}, {"weight", table("good"), ""}, {"torn", table("good"), "-DGM_CKPT_TORN=9"}, {"resume", table("good"), ""}, {"off", "", ""}, {"seed", table("good"), ""}}
	rom := map[string]string{}
	for _, c := range cases {
		ex := append([]string{}, extra...)
		if c.hashes != "" {
			ex = append(ex, "GEMMA_HASHES="+c.hashes)
		}
		seed := 7
		if c.name == "seed" {
			seed = 8
		}
		if rom[c.name], err = l2Build(cflags, c.cf, seed, ex...); err != nil {
			return []result{{"build " + c.name, false, err.Error()}}
		}
	}
	until := `\[gm\] done|ASSERTION|power lost|STOPPED:`
	img := map[string]string{}
	for _, k := range []string{"good", "token", "pass", "weight", "torn", "off", "seed"} {
		img[k] = l2Clone("alarm-" + k + ".img")
		defer os.Remove(img[k])
	}
	run := func(k, im string) string {
		l, _ := runROMImg(rom[k], 900, until, im, true)
		saveLog("llmgemma-gemmaalarm-"+k, l)
		return l
	}
	hc := func(l string) string { return lastOf(grepLines(l, `^\[gm\] host comparison: `)) }
	same := func(l string) bool { s, _ := n64Gemma(l); n, _ := cmpSteps(s, host); return n == faultSteps }
	np5 := (np - 1 + 3) / 4
	var rs []result
	lg := run("good", img["good"])
	rs = append(rs, result{"all hashes match", same(lg) && strings.Contains(hc(lg), fmt.Sprintf("MATCH %d (%d match, 0 do not)", np5+faultSteps, np5+faultSteps)), hc(lg)})
	// one bit of a layer-0 weight on the card
	if m := regexp.MustCompile(`\[gm\] weights file: sector (\d+)`).FindStringSubmatch(lg); m != nil {
		sec, _ := strconv.ParseInt(m[1], 10, 64)
		if f, err := os.OpenFile(img["weight"], os.O_RDWR, 0); err == nil {
			h := make([]byte, 4096+512)
			f.ReadAt(h, sec*512)
			t0 := 4 * 512 // tensor table: kind, layer, off, ...
			to := int64(uint32(h[t0+8])<<24 | uint32(h[t0+9])<<16 | uint32(h[t0+10])<<8 | uint32(h[t0+11]))
			b := make([]byte, 1)
			f.ReadAt(b, sec*512+to+1000)
			b[0] ^= 0x40
			f.WriteAt(b, sec*512+to+1000)
			f.Close()
		}
	}
	names := []string{"token", "pass", "weight", "off", "seed", "torn"}
	out := make([]string, len(names))
	parallel(len(names), func(i int) { out[i] = run(names[i], img[names[i]]) })
	l := map[string]string{}
	for i, k := range names {
		l[k] = out[i]
	}
	rs = append(rs,
		result{"a flipped token hash: DIVERGED AT token 10, the rest still compared, tokens unchanged", same(l["token"]) && strings.Contains(hc(l["token"]), fmt.Sprintf("DIVERGED AT token 10 (%d match, 1 do not)", np5+faultSteps-1)), hc(l["token"])},
		result{"a flipped prompt-pass hash: DIVERGED AT prompt 8", same(l["pass"]) && strings.Contains(hc(l["pass"]), fmt.Sprintf("DIVERGED AT prompt 8 (%d match, 1 do not)", np5+faultSteps-1)), hc(l["pass"])},
		result{"one flipped weight bit on the card: seen in the first prompt pass, the run goes on", strings.Contains(hc(l["weight"]), "DIVERGED AT prompt 0") && strings.Contains(l["weight"], "[gm] done"), hc(l["weight"])},
		result{"no table: alarm off, same tokens", same(l["off"]) && strings.Contains(hc(l["off"]), "off"), hc(l["off"])},
		result{"a table made for another seed stops at boot", strings.Contains(l["seed"], "STOPPED: BAD ROM HASHES"), lastOf(grepLines(l["seed"], `STOPPED:`))})
	lr := run("resume", img["torn"])
	rs = append(rs, result{"resumed after a power loss: the count goes on to the end", strings.Contains(lr, "resumed:") && strings.Contains(hc(lr), fmt.Sprintf("MATCH %d (%d match, 0 do not)", np5+faultSteps, np5+faultSteps)), hc(lr)})
	return rs
}
