package main

// The ROM's output file (sd:/n64-llm/gemma-out.txt, rewritten in place at every checkpoint and at the
// end): read it back from an SD image written through, and check it against the host's tokens.

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// outFileCheck: the output file in img (located by the ROM's "[gm] output file" boot line in log) says
// DONE, lists exactly want's token ids, and its program is tools/gemma-decode.ts --c of those ids.
func outFileCheck(name, log, img, model string, want []gmStep) (bool, string) {
	m := regexp.MustCompile(`\[gm\] output file \S+: (\d+) bytes at sector (\d+) \((\d+) extent`).FindStringSubmatch(log)
	if m == nil {
		return false, "no output file line in the log"
	}
	size, _ := strconv.Atoi(m[1])
	sec, _ := strconv.ParseInt(m[2], 10, 64)
	if m[3] != "1" {
		return false, "output file in " + m[3] + " extents (the check reads one)"
	}
	f, err := os.Open(img)
	if err != nil {
		return false, err.Error()
	}
	b := make([]byte, size)
	_, err = f.ReadAt(b, sec*512)
	f.Close()
	if err != nil {
		return false, err.Error()
	}
	out := filepath.Join(root, "build/logs", name+"-gemma-out.txt")
	os.MkdirAll(filepath.Dir(out), 0o755)
	os.WriteFile(out, b, 0o644)
	txt := string(b)
	var wantIds []string
	for _, s := range want {
		wantIds = append(wantIds, strconv.Itoa(s.id))
	}
	im := regexp.MustCompile(`(?m)^=== token ids \((\d+)\) ===\n([0-9,]*)\n`).FindStringSubmatch(txt)
	if im == nil {
		return false, "no token ids in " + out
	}
	idsOK := im[2] == strings.Join(wantIds, ",")
	done := strings.Contains(txt, "\nstatus: DONE")
	// the program the host tool makes of the host's ids
	fake := filepath.Join(root, "build/logs", name+"-host-ids.log")
	os.WriteFile(fake, []byte("[gm] resumed ids "+strings.Join(wantIds, ",")+"\n"), 0o644)
	c := exec.Command("bun", "tools/gemma-decode.ts", model, fake, "--c")
	c.Dir, c.Env = root, env()
	prog, err := c.Output()
	if err != nil {
		return false, "gemma-decode: " + err.Error()
	}
	i, j := strings.Index(txt, "\n=== program ===\n"), strings.Index(txt, "\n=== end ===\n")
	progOK := i >= 0 && j > i && txt[i+len("\n=== program ===\n"):j] == string(prog)
	return idsOK && done && progOK, fmt.Sprintf("%s: DONE %v, %s of %d token ids equal %v, program (%d bytes) == gemma-decode --c of the host's ids %v",
		filepath.Base(out), done, im[1], len(want), idsOK, len(prog), progOK)
}
