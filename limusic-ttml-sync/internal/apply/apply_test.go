package apply

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readFile(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func testManifest() Manifest {
	return Manifest{
		Schema:   1,
		Upstream: "https://example.invalid/limusic.git",
		Pin:      "0123456789abcdef",
		Hooks: []Hook{
			{
				File:        "main.rs",
				Description: "module line and provider arm",
				Ops: []Op{
					{
						Op:     "insert-after",
						Anchor: "mod tray;\n",
						Text:   "mod ttml_fixer;\n",
						Marker: "mod ttml_fixer;",
					},
					{
						Op:     "insert-before",
						Anchor: "// tail\n",
						Text:   "// injected\n",
						Marker: "// injected",
					},
				},
			},
			{
				File:        "list.rs",
				Description: "grow the provider list",
				Ops: []Op{
					{
						Op:     "replace",
						Anchor: "pub const P: [&str; 1] = [\"a\"];",
						Text:   "pub const P: [&str; 2] = [\"t\", \"a\"];",
						Marker: "pub const P: [&str; 2]",
					},
				},
			},
		},
	}
}

func TestApplyThenIdempotent(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "main.rs"), "mod tray;\nfn main() {}\n// tail\n")
	writeFile(t, filepath.Join(root, "list.rs"), "pub const P: [&str; 1] = [\"a\"];")

	res := Apply(root, testManifest(), true)
	if !res.Ok {
		t.Fatalf("first apply drifted: %+v", res.Drift)
	}
	got := readFile(t, filepath.Join(root, "main.rs"))
	want := "mod tray;\nmod ttml_fixer;\nfn main() {}\n// injected\n// tail\n"
	if got != want {
		t.Fatalf("main.rs mismatch:\n got %q\nwant %q", got, want)
	}
	got = readFile(t, filepath.Join(root, "list.rs"))
	if got != "pub const P: [&str; 2] = [\"t\", \"a\"];" {
		t.Fatalf("replace failed: %q", got)
	}

	// Second run: markers short-circuit every op; nothing changes.
	res = Apply(root, testManifest(), true)
	for _, op := range res.Ops {
		if op.Status != "already-applied" {
			t.Fatalf("re-run op not idempotent: %+v", op)
		}
	}
	if !res.Ok {
		t.Fatalf("re-run drifted: %+v", res.Drift)
	}
}

func TestDryRunDoesNotWrite(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "main.rs"), "mod tray;\n// tail\n")
	writeFile(t, filepath.Join(root, "list.rs"), "pub const P: [&str; 1] = [\"a\"];")

	res := Apply(root, testManifest(), false)
	if !res.Ok {
		t.Fatalf("dry run drifted: %+v", res.Drift)
	}
	if got := readFile(t, filepath.Join(root, "main.rs")); strings.Contains(got, "ttml_fixer") {
		t.Fatalf("dry run wrote to disk: %q", got)
	}
}

func TestMissingAnchorIsDrift(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "main.rs"), "fn main() {}\n// tail\n")
	writeFile(t, filepath.Join(root, "list.rs"), "pub const P: [&str; 1] = [\"a\"];")

	res := Apply(root, testManifest(), true)
	if res.Ok {
		t.Fatal("expected drift for missing anchor")
	}
	if len(res.Drift) != 1 || res.Drift[0].File != "main.rs" {
		t.Fatalf("unexpected drift report: %+v", res.Drift)
	}
	// The other file still applies: drift is per-op, not per-run.
	if got := readFile(t, filepath.Join(root, "list.rs")); !strings.Contains(got, "[&str; 2]") {
		t.Fatalf("unrelated op should have applied: %q", got)
	}
}

func TestAmbiguousAnchorIsDrift(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "main.rs"), "mod tray;\nmod tray;\n// tail\n")
	writeFile(t, filepath.Join(root, "list.rs"), "pub const P: [&str; 1] = [\"a\"];")

	res := Apply(root, testManifest(), true)
	if res.Ok {
		t.Fatal("expected drift for ambiguous anchor")
	}
	if !strings.Contains(res.Drift[0].Detail, "ambiguous") {
		t.Fatalf("unexpected detail: %q", res.Drift[0].Detail)
	}
}

func TestMissingFileIsDrift(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "list.rs"), "pub const P: [&str; 1] = [\"a\"];")

	res := Apply(root, testManifest(), true)
	if res.Ok {
		t.Fatal("expected drift for missing file")
	}
}

func TestCRLFCheckoutMatchesAndPreservesLineEndings(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "main.rs"), "mod tray;\r\nfn main() {}\r\n// tail\r\n")
	writeFile(t, filepath.Join(root, "list.rs"), "pub const P: [&str; 1] = [\"a\"];")

	res := Apply(root, testManifest(), true)
	if !res.Ok {
		t.Fatalf("CRLF apply drifted: %+v", res.Drift)
	}
	got := readFile(t, filepath.Join(root, "main.rs"))
	want := "mod tray;\r\nmod ttml_fixer;\r\nfn main() {}\r\n// injected\r\n// tail\r\n"
	if got != want {
		t.Fatalf("CRLF endings not preserved:\n got %q\nwant %q", got, want)
	}
	// LF file in the same run stays LF.
	if got := readFile(t, filepath.Join(root, "list.rs")); strings.Contains(got, "\r") {
		t.Fatalf("LF file gained CR: %q", got)
	}
}

func TestCopyOverlay(t *testing.T) {
	root := t.TempDir()
	overlay := t.TempDir()
	writeFile(t, filepath.Join(overlay, "crates", "t", "src", "lib.rs"), "pub struct T;\n")
	writeFile(t, filepath.Join(overlay, "ui", "a.ts"), "export const a = 1;\n")

	copied, err := CopyOverlay(root, overlay)
	if err != nil {
		t.Fatal(err)
	}
	if len(copied) != 2 {
		t.Fatalf("copied %v", copied)
	}
	if got := readFile(t, filepath.Join(root, "crates", "t", "src", "lib.rs")); got != "pub struct T;\n" {
		t.Fatalf("overlay copy mismatch: %q", got)
	}
	// Idempotent refresh.
	if _, err := CopyOverlay(root, overlay); err != nil {
		t.Fatal(err)
	}
}

func TestMarkerCollisionsCatchesAMarkerUpstreamAlreadyContains(t *testing.T) {
	m := Manifest{Hooks: []Hook{{
		File: "lyrics.rs",
		Ops: []Op{
			// Upstream later grew the same list length itself: the marker is now
			// part of pristine text and would mask the missing edit.
			{Op: "replace", Anchor: "[&str; 9]", Text: "[&str; 9]", Marker: "PROVIDERS: [&str; 9]"},
			{Op: "insert-after", Anchor: "a\n", Text: "b\n", Marker: "injected-b"},
		},
	}}}
	pristine := func(file string) (string, error) {
		if file != "lyrics.rs" {
			t.Fatalf("unexpected file %q", file)
		}
		return "pub const PROVIDERS: [&str; 9] = [];\na\n", nil
	}
	got := MarkerCollisions(m, pristine)
	if len(got) != 1 || got[0].Status != "drift" || !strings.Contains(got[0].Detail, "PROVIDERS: [&str; 9]") {
		t.Fatalf("want exactly the PROVIDERS marker flagged, got %+v", got)
	}
}

func TestMarkerCollisionsIgnoresMissingFilesAndCRLF(t *testing.T) {
	m := Manifest{Hooks: []Hook{
		{File: "new.rs", Ops: []Op{{Op: "replace", Anchor: "x", Text: "y", Marker: "y"}}},
		{File: "old.rs", Ops: []Op{{Op: "replace", Anchor: "x", Text: "y", Marker: "one\ntwo"}}},
	}}
	pristine := func(file string) (string, error) {
		if file == "new.rs" {
			return "", os.ErrNotExist
		}
		return "one\r\ntwo\r\n", nil
	}
	got := MarkerCollisions(m, pristine)
	if len(got) != 1 || got[0].File != "old.rs" {
		t.Fatalf("want only old.rs flagged (CRLF-normalized), got %+v", got)
	}
}
