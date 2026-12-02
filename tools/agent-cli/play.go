package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// cmdPlay builds or tests the in-browser player under docs/play/ (see tools/play-build.ts and
// tools/play-test.ts). With --json: {"ok":..,"output":..}, and for test also the test's report.
func cmdPlay(args []string) {
	what := ""
	for _, a := range args {
		switch a {
		case "--json":
			asJSON = true
		case "--help", "-h":
			fmt.Println("agent-cli play build|test [--json]\n  build  rebuild docs/play/ (needs git, bun, network access to github.com)\n  test   play the page in headless Chrome (CHROME=<binary>); screenshots and report.json in build/play/test/")
			return
		default:
			what = a
		}
	}
	script := map[string]string{"build": "tools/play-build.ts", "test": "tools/play-test.ts"}[what]
	if script == "" {
		die("play: expected build or test (try play --help)")
	}
	out, err := sh(root, "bun", script)
	if asJSON {
		r := map[string]any{"ok": err == nil, "output": strings.TrimSpace(out)}
		if what == "test" {
			if b, e := os.ReadFile(filepath.Join(root, "build", "play", "test", "report.json")); e == nil {
				var rep any
				if json.Unmarshal(b, &rep) == nil {
					r["report"] = rep
				}
			}
		}
		b, _ := json.Marshal(r)
		fmt.Println(string(b))
	} else {
		fmt.Print(out)
	}
	if err != nil {
		os.Exit(1)
	}
}
