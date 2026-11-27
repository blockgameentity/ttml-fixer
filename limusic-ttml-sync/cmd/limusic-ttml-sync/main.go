// Command limusic-ttml-sync applies the TTML Fixer integration to a fresh
// limusic checkout: pull the pinned upstream revision, copy the overlay, run
// the anchor-checked hook ops, and verify the result builds.
//
// Run from this directory (limusic-ttml-sync/):
//
//	go run ./cmd/limusic-ttml-sync pull
//	go run ./cmd/limusic-ttml-sync apply        # add -check for a dry run
//	go run ./cmd/limusic-ttml-sync verify      # add -fast to skip cargo/bun
//	go run ./cmd/limusic-ttml-sync status
//
// Every command writes a machine-readable *-report.json (gitignored) and exits
// non-zero on drift or a failed verification step.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"limusic-ttml-sync/internal/apply"
)

const manifestPath = "patches/manifest.json"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cmd, args := os.Args[1], os.Args[2:]
	var err error
	switch cmd {
	case "pull":
		err = runPull(args)
	case "apply":
		err = runApply(args)
	case "deps":
		err = runDeps(args)
	case "all":
		err = runAll(args)
	case "verify":
		err = runVerify(args)
	case "status":
		err = runStatus(args)
	case "help", "-h", "--help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n", cmd)
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "\nlimusic-ttml-sync %s: %v\n", cmd, err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `usage: limusic-ttml-sync <pull|apply|verify|status> [flags]

  pull    clone/update the limusic checkout at the pinned revision
  apply   copy the overlay and apply the anchor-checked hook ops
  deps    fetch pinned Windows build prerequisites (libmpv DLL)
  verify  assert the integration markers, then build and check everything
  status  show the checkout revision and per-op marker state
  all     pull + deps + apply + verify in one go

flags (per command):
  pull:    -dir <checkout>
  apply:   -dir <checkout> -check -report <file>
  deps:    -dir <checkout>
  verify:  -dir <checkout> -fast -report <file>
  status:  -dir <checkout>
  all:     -dir <checkout> -fast
`)
}

// runAll chains the whole workflow, stopping at the first failure.
func runAll(args []string) error {
	fs := flag.NewFlagSet("all", flag.ExitOnError)
	dir := fs.String("dir", "limusic-src", "limusic checkout directory")
	fast := fs.Bool("fast", false, "skip cargo check and the bun UI checks")
	fs.Parse(args)
	steps := []struct {
		name string
		fn   func([]string) error
		args []string
	}{
		{"pull", runPull, []string{"-dir", *dir}},
		{"deps", runDeps, []string{"-dir", *dir}},
		{"apply", runApply, []string{"-dir", *dir}},
		{"verify", runVerify, append([]string{"-dir", *dir}, boolFlag("-fast", *fast)...)},
	}
	for _, s := range steps {
		fmt.Printf("=== %s ===\n", s.name)
		if err := s.fn(s.args); err != nil {
			return err
		}
	}
	return nil
}

func boolFlag(name string, on bool) []string {
	if on {
		return []string{name}
	}
	return nil
}

type stepReport struct {
	Name    string `json:"name"`
	Ok      bool   `json:"ok"`
	Detail  string `json:"detail,omitempty"`
	Elapsed string `json:"elapsed,omitempty"`
}

type commandReport struct {
	Command   string           `json:"command"`
	StartedAt time.Time        `json:"started_at"`
	Checkout  string           `json:"checkout"`
	Pin       string           `json:"pin"`
	Ok        bool             `json:"ok"`
	Steps     []stepReport     `json:"steps,omitempty"`
	Overlay   []string         `json:"overlay,omitempty"`
	Ops       []apply.OpResult `json:"ops,omitempty"`
	Drift     []apply.OpResult `json:"drift,omitempty"`
}

func writeReport(path string, rep commandReport) error {
	raw, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(raw, '\n'), 0o644)
}

func loadManifest() (apply.Manifest, error) {
	return apply.LoadManifest(manifestPath)
}

// run executes a command from the current directory, returning combined output.
func run(name string, args ...string) (string, error) {
	cmd := exec.Command(name, args...)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// runIn executes a command from dir, returning combined output.
func runIn(dir, name string, args ...string) (string, error) {
	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// pristineFrom reads a file as the pinned upstream revision has it, ignoring any
// edits apply made to the working tree.
func pristineFrom(dir, pin string) func(string) (string, error) {
	return func(file string) (string, error) {
		return run("git", "-C", dir, "show", pin+":"+file)
	}
}

func runPull(args []string) error {
	fs := flag.NewFlagSet("pull", flag.ExitOnError)
	dir := fs.String("dir", "limusic-src", "limusic checkout directory")
	fs.Parse(args)
	m, err := loadManifest()
	if err != nil {
		return err
	}
	rep := commandReport{Command: "pull", StartedAt: time.Now(), Checkout: *dir, Pin: m.Pin}
	step := func(name string, ok bool, detail string) {
		rep.Steps = append(rep.Steps, stepReport{Name: name, Ok: ok, Detail: detail})
	}

	if _, err := os.Stat(filepath.Join(*dir, ".git")); err != nil {
		out, err := run("git", "clone", m.Upstream, *dir)
		step("clone", err == nil, tail(out, err))
		if err != nil {
			return finish(rep, "limusic-ttml-pull-report.json")
		}
	} else {
		step("clone", true, "checkout exists")
	}
	out, err := run("git", "-C", *dir, "fetch", "origin")
	step("fetch", err == nil, tail(out, err))
	if err != nil {
		return finish(rep, "limusic-ttml-pull-report.json")
	}
	out, err = run("git", "-C", *dir, "checkout", "--detach", m.Pin)
	step("checkout-pin", err == nil, tail(out, err))
	if err != nil {
		return finish(rep, "limusic-ttml-pull-report.json")
	}
	out, _ = run("git", "-C", *dir, "rev-parse", "HEAD")
	head := strings.TrimSpace(out)
	rep.Ok = head == m.Pin
	step("head-matches-pin", rep.Ok, "HEAD="+head)
	return finish(rep, "limusic-ttml-pull-report.json")
}

func runApply(args []string) error {
	fs := flag.NewFlagSet("apply", flag.ExitOnError)
	dir := fs.String("dir", "limusic-src", "limusic checkout directory")
	check := fs.Bool("check", false, "dry run: report ops without writing")
	report := fs.String("report", "limusic-ttml-apply-report.json", "report file")
	fs.Parse(args)
	m, err := loadManifest()
	if err != nil {
		return err
	}
	rep := commandReport{Command: "apply", StartedAt: time.Now(), Checkout: *dir, Pin: m.Pin}

	// A marker that upstream's own text already contains would report its op as
	// applied without ever applying it: refuse before touching the checkout.
	if bad := apply.MarkerCollisions(m, pristineFrom(*dir, m.Pin)); len(bad) > 0 {
		rep.Drift = bad
		return finish(rep, *report)
	}

	// The overlay source lives beside the tool (tool-relative); it is copied
	// into the checkout root.
	overlay := filepath.FromSlash(m.OverlayDir)
	if *check {
		rep.Overlay = []string{"(dry run)"}
	} else {
		copied, err := apply.CopyOverlay(*dir, overlay)
		rep.Overlay = copied
		if err != nil {
			return fmt.Errorf("copy overlay: %w", err)
		}
	}
	res := apply.Apply(*dir, m, !*check)
	rep.Ops, rep.Drift, rep.Ok = res.Ops, res.Drift, res.Ok
	return finish(rep, *report)
}

// runDeps fetches the pinned Windows build prerequisites into the checkout.
// limusic's own gitignore documents "libmpv is fetched at build time"; upstream
// pins the exact archive in windows-release.yml and this mirrors that pin, so
// the fetch is deterministic and tamper-evident (SHA-256).
func runDeps(args []string) error {
	fs := flag.NewFlagSet("deps", flag.ExitOnError)
	dir := fs.String("dir", "limusic-src", "limusic checkout directory")
	fs.Parse(args)
	m, err := loadManifest()
	if err != nil {
		return err
	}
	rep := commandReport{Command: "deps", StartedAt: time.Now(), Checkout: *dir, Pin: m.Pin}
	for name, dep := range m.WindowsDeps {
		dest := filepath.Join(*dir, filepath.FromSlash(dep.Dest))
		if _, err := os.Stat(dest); err == nil {
			rep.Steps = append(rep.Steps, stepReport{Name: name, Ok: true, Detail: "already present"})
			continue
		}
		detail, err := fetchDep(dep, dest)
		rep.Steps = append(rep.Steps, stepReport{Name: name, Ok: err == nil, Detail: detail})
	}
	return finish(rep, "limusic-ttml-deps-report.json")
}

func fetchDep(dep apply.DepSpec, dest string) (string, error) {
	tmp, err := os.MkdirTemp("", "limusic-deps-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)

	archive := filepath.Join(tmp, "dep.bin")
	resp, err := http.Get(dep.URL)
	if err != nil {
		return "download failed: " + err.Error(), err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Sprintf("download failed: HTTP %d", resp.StatusCode), fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	out, err := os.Create(archive)
	if err != nil {
		return "", err
	}
	_, err = io.Copy(out, resp.Body)
	out.Close()
	if err != nil {
		return "download failed: " + err.Error(), err
	}

	raw, err := os.ReadFile(archive)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); got != dep.SHA256 {
		err := fmt.Errorf("sha256 mismatch: got %s want %s", got, dep.SHA256)
		return err.Error(), err
	}

	// The archives carry the member at their root. Windows ships bsdtar as
	// `tar` (reads 7z); fall back to 7-Zip when present.
	extractDir := filepath.Join(tmp, "out")
	if err := os.MkdirAll(extractDir, 0o755); err != nil {
		return "", err
	}
	extracted := false
	for _, attempt := range [][]string{
		{"tar", "-xf", archive, "-C", extractDir, dep.Member},
		{"7zz", "x", "-o" + extractDir, archive, dep.Member},
		{"7z", "x", "-o" + extractDir, archive, dep.Member},
	} {
		if _, err := run(attempt[0], attempt[1:]...); err == nil {
			extracted = true
			break
		}
	}
	if !extracted {
		err := fmt.Errorf("could not extract %s (tar/7zz/7z all failed)", dep.Member)
		return err.Error(), err
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return "", err
	}
	data, err := os.ReadFile(filepath.Join(extractDir, dep.Member))
	if err != nil {
		return "extracted member missing: " + err.Error(), err
	}
	if err := os.WriteFile(dest, data, 0o644); err != nil {
		return "", err
	}
	return fmt.Sprintf("fetched and verified %s (%d bytes)", dep.Member, len(data)), nil
}

func runVerify(args []string) error {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	dir := fs.String("dir", "limusic-src", "limusic checkout directory")
	fast := fs.Bool("fast", false, "skip cargo check and the bun UI checks")
	report := fs.String("report", "limusic-ttml-verify-report.json", "report file")
	fs.Parse(args)
	m, err := loadManifest()
	if err != nil {
		return err
	}
	rep := commandReport{Command: "verify", StartedAt: time.Now(), Checkout: *dir, Pin: m.Pin}

	timeStep := func(name string, fn func() (string, error)) bool {
		start := time.Now()
		out, err := fn()
		ok := err == nil
		rep.Steps = append(rep.Steps, stepReport{
			Name: name, Ok: ok, Detail: tail(out, err),
			Elapsed: time.Since(start).Round(time.Millisecond).String(),
		})
		return ok
	}

	// 1. Every hook op must be applied (or already applied): nothing drifted,
	// and no marker is satisfied by upstream's own text.
	if bad := apply.MarkerCollisions(m, pristineFrom(*dir, m.Pin)); len(bad) > 0 {
		rep.Drift = bad
		rep.Steps = append(rep.Steps, stepReport{Name: "markers-unique-to-overlay", Ok: false})
		return finish(rep, *report)
	}
	res := apply.Apply(*dir, m, false)
	rep.Ops, rep.Drift = res.Ops, res.Drift
	hooksOk := res.Ok
	for _, r := range res.Ops {
		if r.Status == "drift" {
			hooksOk = false
		}
	}
	rep.Steps = append(rep.Steps, stepReport{Name: "hooks-applied", Ok: hooksOk})
	if !hooksOk {
		return finish(rep, *report)
	}

	// 2. The overlay must be present in the checkout.
	markers := []string{
		"crates/ttmlfixer/src/lib.rs",
		"crates/ttmlfixer/src/ttml.rs",
		"crates/ttmlfixer/src/convert.rs",
		"crates/ttmlfixer/src/policy.rs",
		"crates/ttmlfixer/src/jobs.rs",
		"crates/ttmlfixer/src/client.rs",
		"src-tauri/src/ttml_fixer.rs",
		"ui/src/lib/ttmlfixer.ts",
		"ui/src/lib/components/TtmlFixerSettings.svelte",
	}
	overlayOk := true
	for _, rel := range markers {
		if _, err := os.Stat(filepath.Join(*dir, filepath.FromSlash(rel))); err != nil {
			overlayOk = false
			rep.Steps = append(rep.Steps, stepReport{
				Name: "overlay-present", Ok: false, Detail: "missing " + rel,
			})
		}
	}
	if overlayOk {
		rep.Steps = append(rep.Steps, stepReport{Name: "overlay-present", Ok: true})
	} else {
		return finish(rep, *report)
	}

	// 3. The crate's own tests.
	if !timeStep("cargo-test-ttmlfixer", func() (string, error) {
		return runIn(*dir, "cargo", "test", "--locked", "-p", "ttmlfixer")
	}) {
		return finish(rep, *report)
	}
	if *fast {
		return finish(rep, *report)
	}

	// 4. The whole limusic workspace must compile with the integration.
	if !timeStep("cargo-check-workspace", func() (string, error) {
		return runIn(*dir, "cargo", "check", "--workspace", "--locked")
	}) {
		if s := lastStep(&rep); s != nil && strings.Contains(s.Detail, "libmpv") {
			s.Detail += " | hint: run `limusic-ttml-sync deps` to fetch the pinned libmpv DLL"
		}
		return finish(rep, *report)
	}

	// 5. The UI must type-check with the injected components, and upstream's own
	// self-checks (settings search, locales, ...) must still pass with them.
	// limusic uses pnpm (ui/pnpm-lock.yaml); bun is only a fallback.
	ui := filepath.Join(*dir, "ui")
	pm := "pnpm"
	if _, err := exec.LookPath("pnpm"); err != nil {
		pm = "bun"
	}
	install := []string{"install", "--frozen-lockfile"}
	if pm == "bun" {
		install = []string{"install"}
	}
	if !timeStep(pm+"-install-ui", func() (string, error) {
		return runIn(ui, pm, install...)
	}) {
		return finish(rep, *report)
	}
	if !timeStep(pm+"-check-ui", func() (string, error) {
		return runIn(ui, pm, "run", "check")
	}) {
		return finish(rep, *report)
	}
	timeStep(pm+"-test-ui", func() (string, error) {
		return runIn(ui, pm, "run", "test")
	})
	return finish(rep, *report)
}

func runStatus(args []string) error {
	fs := flag.NewFlagSet("status", flag.ExitOnError)
	dir := fs.String("dir", "limusic-src", "limusic checkout directory")
	fs.Parse(args)
	m, err := loadManifest()
	if err != nil {
		return err
	}
	rep := commandReport{Command: "status", StartedAt: time.Now(), Checkout: *dir, Pin: m.Pin}
	out, _ := run("git", "-C", *dir, "rev-parse", "HEAD")
	head := strings.TrimSpace(out)
	rep.Ok = head == m.Pin
	rep.Steps = append(rep.Steps, stepReport{
		Name: "head", Ok: rep.Ok, Detail: "HEAD=" + head + " pin=" + m.Pin,
	})
	res := apply.Apply(*dir, m, false)
	rep.Ops, rep.Drift = res.Ops, res.Drift
	if !res.Ok {
		rep.Ok = false
	}
	return finish(rep, "limusic-ttml-status-report.json")
}

// finish prints a short summary, writes the report, and returns an error when
// the run was not ok so the process exits non-zero. Ok is derived from the
// recorded steps and drift so every command reports it consistently.
func finish(rep commandReport, reportPath string) error {
	rep.Ok = len(rep.Drift) == 0
	for _, s := range rep.Steps {
		if !s.Ok {
			rep.Ok = false
		}
	}
	for _, s := range rep.Steps {
		status := "ok "
		if !s.Ok {
			status = "FAIL"
		}
		fmt.Printf("[%s] %-24s %s\n", status, s.Name, firstLine(s.Detail))
	}
	for _, d := range rep.Drift {
		fmt.Printf("[FAIL] drift %-16s %s (%s: %s)\n", d.Op, d.File, d.Op, d.Detail)
	}
	if err := writeReport(reportPath, rep); err != nil {
		return err
	}
	fmt.Printf("report: %s\n", reportPath)
	if !rep.Ok {
		return fmt.Errorf("not ok — see %s", reportPath)
	}
	return nil
}

// lastStep returns the most recently recorded step, or nil.
func lastStep(rep *commandReport) *stepReport {
	if len(rep.Steps) == 0 {
		return nil
	}
	return &rep.Steps[len(rep.Steps)-1]
}

func tail(out string, err error) string {
	if err != nil {
		return firstLine(out) + " | " + err.Error()
	}
	return firstLine(out)
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i] + " …"
	}
	return s
}
