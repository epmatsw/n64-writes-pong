package main

// Gates for dynamic drafts per pass (batch slots borrowed from the cache's unused tail, gemma.c
// kv_reach / gm_kcap) and batched prefill: the N64 ROM against the host build, bit for bit.

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// bitCompare: the ROM's log against a host run's steps and stderr (GM_LOGHASH, GM_PASSLOG): logits
// hashes, tokens with top 5, pass lines; ok when all n steps and every pass are equal
func bitCompare(log string, host []gmStep, herr string, n int) (bool, string) {
	n64, _ := n64Gemma(log)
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
	acc, drf := 0, 0
	if len(pp) > 0 {
		acc, drf = pp[len(pp)-1].accepted, pp[len(pp)-1].drafted
	}
	ok := len(n64) == n && ns == n && same == n && pd == "" && np > 0
	return ok, fmt.Sprintf("%d/%d logits hashes, %d/%d tokens with top 5, %d/%d passes equal (%d drafted, %d accepted) %s %s", same, len(nh), ns, len(n64), np, len(pp), drf, acc, sd, pd)
}

func logInt(log, pat string) int {
	if m := regexp.MustCompile(pat).FindStringSubmatch(log); m != nil {
		v, _ := strconv.Atoi(m[1])
		return v
	}
	return -1
}

// gate gemmadyn: the Pong ROM's configuration on the full model: the cache sized from the heap
// (GEMMA_CTX=0), window 384, 12 positions per pass (prompt batches of 12, up to 11 MTP drafts per
// generation pass, as many as the rule allows), sampled (seed 2), LLM_PI_FAST, on the short "max"
// prompt: the first --steps (default 40) tokens == build/gemma with the ROM's cache and rule, bit for
// bit (logits hashes, tokens, top 5, pass lines). Reports the boot's RDRAM lines. About 30 minutes.
func gateGemmaDyn(steps int, cflags string, extra []string) []result {
	if _, _, patched := emulator(); !patched {
		return []result{{"emulator", false, "needs the patched gopher64 (bin/gopher64-llm)"}}
	}
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	vars := []string{"fsgemma/gemma.bin", "fsgemma/gemma-sd.img", "fsgemma/gemma-mtp.bin", "llmgemma.z64", "GEMMA_FILE=gemma.bin", "GEMMA_PROMPT=max",
		"GEMMA_STEPS=" + strconv.Itoa(steps), "GEMMA_CTX=0", "GEMMA_WIN=384", "GEMMA_BATCH=12", "GEMMA_NOUT=12", "GEMMA_K=11"}
	snaps, err := snapBuild("src/llm", strings.TrimSpace(cflags+" -DLLM_PI_FAST -DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=2 -DGM_LOGHASH"), append(vars, extra...), nil, "src/llm/llmgemma.z64")
	if err != nil {
		return []result{{"build llmgemma.z64", false, err.Error()}}
	}
	log, _ := runROMImg(snaps[0], 3600+400*steps, `\[gm\] done|ASSERTION`, filepath.Join(root, "src/llm/fsgemma/gemma-sd.img"), false)
	saveLog("llmgemma-gemmadyn", log)
	rs := []result{{"ROM ran to the end", strings.Contains(log, "[gm] done"), strings.Join(grepLines(log, `^\[gm\] (heap KB|KV sizing|ctx|cache:|prefill|done)`), " | ")}}
	ctx := logInt(log, `\[gm\] ctx (\d+),`)
	if ctx <= 0 {
		return rs
	}
	host, herr, err := hostRun("build/gemma", []string{"src/llm/fsgemma/gemma.bin", "-i", promptIds("max"), "-n", strconv.Itoa(steps), "-t", "5", "-b", "12", "-c", strconv.Itoa(ctx),
		"-w", "384", "-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", "11", "-T", "0.7", "-P", "0.9", "-S", "2"}, append(kdynEnv(log), "GM_LOGHASH=1", "GM_PASSLOG=1", "GM_THREADS=4")...)
	if err != nil {
		return append(rs, result{"host engine", false, err.Error()})
	}
	ok, d := bitCompare(log, host, herr, steps)
	pp := len(grepLines(log, `^\[gm\] pstat prompt`))
	return append(rs, result{fmt.Sprintf("N64 == host bit for bit, full model, cache %d, K up to 11, prompt in %d passes", ctx, pp), ok, d})
}

// gate gemmatail: batch slots borrowed from the cache's tail all the way to its end. The file cut to
// 5 layers (fsgemma/gemma-l5.bin: layer 4 has global attention, so the extra cache segments hold
// real keys and values), a cache of GEMMA_TAIL_CTX (default 224) positions in segments of 16, window
// 64, 12 positions per pass: drafts per pass fall from 11 to 0 as the cache fills and the run ends at
// its last position. The drafts are the host's own tokens (GM_ORACLE, one wrong every third pass), so
// passes accept many. The ROM == build/gemma (same oracle, same rule) bit for bit over the whole run;
// then the same run with SD checkpoints every 40 emulated seconds, power lost in checkpoint
// GEMMA_TAIL_TORN (default 12), resumes and ends with the same tokens.
func gateGemmaTail(cflags string, extra []string) []result {
	if _, _, patched := emulator(); !patched {
		return []result{{"emulator", false, "needs the patched gopher64 (bin/gopher64-llm)"}}
	}
	if err := gemmaPrep(extra); err != nil {
		return []result{{"build gemma host engine and file", false, err.Error()}}
	}
	ctx := 224
	if v, err := strconv.Atoi(os.Getenv("GEMMA_TAIL_CTX")); err == nil {
		ctx = v
	}
	torn := "12"
	if v := os.Getenv("GEMMA_TAIL_TORN"); v != "" {
		torn = v
	}
	np := len(strings.Split(promptIds("max"), ","))
	n := ctx - np
	file := "src/llm/fsgemma/gemma-l5.bin"
	kd := fmt.Sprintf("GM_KDYN=%d,16", ctx)
	hargs := func() []string {
		return []string{file, "-i", promptIds("max"), "-n", strconv.Itoa(n), "-t", "5", "-b", "12", "-c", strconv.Itoa(ctx), "-w", "64",
			"-m", "src/llm/fsgemma/gemma-mtp.bin", "-k", "11", "-T", "0.7", "-P", "0.9", "-S", "7"}
	}
	// the host's own tokens (real drafter): the oracle's list
	base, _, err := hostRun("build/gemma", hargs(), kd, "GM_SEGS=16,11", "GM_ALIAS=1")
	if err != nil {
		return []result{{"host run", false, err.Error()}}
	}
	var orc []string
	for _, s := range base {
		orc = append(orc, strconv.Itoa(s.id))
	}
	host, herr, err := hostRun("build/gemma", hargs(), kd, "GM_ORACLE="+strings.Join(orc, ","), "GM_LOGHASH=1", "GM_PASSLOG=1")
	if err != nil {
		return []result{{"host run with the oracle", false, err.Error()}}
	}
	rs := []result{{"host: tail segments in the batch slots (GM_ALIAS) == plain cache", fmt.Sprint(base) == fmt.Sprint(host), fmt.Sprintf("%d tokens", len(base))}}
	vars := []string{"fsgemma/gemma-l5.bin", "fsgemma/gemma-l5-sd.img", "fsgemma/gemma-mtp.bin", "llmgemma.z64", "GEMMA_FILE=gemma-l5.bin", "GEMMA_PROMPT=max",
		"GEMMA_STEPS=" + strconv.Itoa(n), "GEMMA_CTX=" + strconv.Itoa(ctx), "GEMMA_WIN=64", "GEMMA_BATCH=12", "GEMMA_NOUT=12", "GEMMA_K=11"}
	cf := strings.TrimSpace(cflags + " -DLLM_PI_FAST -DGM_SEG=16 -DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=7 -DGM_ORACLE=" + strings.Join(orc, ","))
	build := func(more string) (string, error) {
		s, err := snapBuild("src/llm", strings.TrimSpace(cf+" "+more), append(append([]string{}, vars...), extra...), nil, "src/llm/llmgemma.z64")
		if err != nil {
			return "", err
		}
		return s[0], nil
	}
	rom, err := build("-DGM_LOGHASH")
	if err != nil {
		return append(rs, result{"build", false, err.Error()})
	}
	rck, err := build("-DGM_CKPT -DGM_CKPT_SECS=40")
	if err != nil {
		return append(rs, result{"build", false, err.Error()})
	}
	rtorn, err := build("-DGM_CKPT -DGM_CKPT_SECS=40 -DGM_CKPT_TORN=" + torn)
	if err != nil {
		return append(rs, result{"build", false, err.Error()})
	}
	rres, err := build("-DGM_CKPT -DGM_CKPT_SECS=40")
	if err != nil {
		return append(rs, result{"build", false, err.Error()})
	}
	img := filepath.Join(root, "src/llm/fsgemma/gemma-l5-sd.img")
	until := `\[gm\] done|ASSERTION|power lost`
	log, _ := runROMImg(rom, 3600, until, img, false)
	saveLog("llmgemma-gemmatail", log)
	ok, d := bitCompare(log, host, herr, n)
	kline := ""
	if pl := passLines(log, `\[gm\] `); len(pl) > 0 {
		kline = fmt.Sprintf("; last pass at position %d", pl[len(pl)-1].pos)
	}
	rs = append(rs, result{fmt.Sprintf("N64 == host bit for bit, 5 layers, cache %d (16 + 11 x 16 tail segments... to the end), K 11 -> 0", ctx), ok, d + kline})
	// checkpoints in the tail
	clone := func(name string) string {
		p := filepath.Join(root, "src/llm/fsgemma", name)
		os.Remove(p)
		exec.Command("cp", "-c", img, p).Run()
		return p
	}
	a, b := clone("tailgate-a.img"), clone("tailgate-b.img")
	defer os.Remove(a)
	defer os.Remove(b)
	lck, _ := runROMImg(rck, 3600, until, a, true)
	ltorn, _ := runROMImg(rtorn, 3600, until, b, true)
	lres, _ := runROMImg(rres, 3600, until, b, true)
	saveLog("llmgemma-gemmatail-resume", lres)
	sck, _ := n64Gemma(lck)
	sres, _ := n64Gemma(lres)
	var ids []string
	for _, l := range grepLines(lres, `^\[gm\] resumed ids `) {
		f := strings.Fields(l)
		ids = append(ids, strings.Split(f[len(f)-1], ",")...)
	}
	full := len(ids)+len(sres) == len(host)
	for i := range ids {
		if full && ids[i] != strconv.Itoa(host[i].id) {
			full = false
		}
	}
	for i, s := range sres {
		if full && (s.id != host[len(ids)+i].id || fmt.Sprint(s.top) != fmt.Sprint(host[len(ids)+i].top)) {
			full = false
		}
	}
	same := len(sck) == len(host)
	for i := range sck {
		if same && (sck[i].id != host[i].id || fmt.Sprint(sck[i].top) != fmt.Sprint(host[i].top)) {
			same = false
		}
	}
	ook, od := outFileCheck("gemmatail", lres, b, filepath.Join(root, file), host)
	return append(rs,
		result{"output file after the kill and resume == host program", ook, od},
		result{"checkpoints on == host", same, fmt.Sprintf("%d tokens; %d checkpoints written", len(sck), len(grepLines(lck, `^\[gm\] checkpoint \d+: slot`)))},
		result{"power lost in checkpoint " + torn + " (tail in use): resumes with the same tokens", strings.Contains(ltorn, "power lost") && full,
			strings.Join(grepLines(lres, `^\[gm\] (checkpoint .*(loaded|mismatch)|resumed:)`), " | ")})
}
