// Package apply is the deterministic overlay engine behind limusic-ttml-sync.
//
// Two mechanisms, both idempotent and both failing loudly:
//
//  1. Overlay copy: files under the overlay directory are copied verbatim into
//     the limusic checkout. Additive files never conflict with upstream.
//  2. Hook ops: small anchor-checked edits to upstream files. Every op names
//     the exact text it anchors on; the anchor must appear exactly once or the
//     op reports drift instead of guessing. A marker string short-circuits an
//     op that is already applied, so re-running is always safe.
//
// The outcome is deterministic: either every op applies (or is already
// applied) and the result compiles, or the caller gets a drift report naming
// the exact anchor that moved upstream.
package apply

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Op is one anchor-checked edit against a single upstream file.
type Op struct {
	// Op is "insert-after", "insert-before", or "replace".
	Op string `json:"op"`
	// Anchor is the exact text the op positions on. It must occur exactly
	// once in the target file, or the op is drift (never a guess).
	Anchor string `json:"anchor"`
	// Text is the inserted (or replacement) text.
	Text string `json:"text"`
	// Marker, when non-empty and already present in the file, marks the op
	// as already applied (idempotency without touching the anchor again).
	Marker string `json:"marker"`
}

// Hook groups the ops against one upstream file.
type Hook struct {
	File        string `json:"file"`
	Description string `json:"description"`
	Ops         []Op   `json:"ops"`
}

// Manifest pins the upstream revision and lists every hook.
type Manifest struct {
	Schema      int                `json:"schema"`
	Upstream    string             `json:"upstream"`
	Pin         string             `json:"pin"`
	OverlayDir  string             `json:"overlayDir"`
	WindowsDeps map[string]DepSpec `json:"windowsDeps"`
	Hooks       []Hook             `json:"hooks"`
}

// DepSpec is a pinned Windows build prerequisite (mirrors limusic's own
// windows-release.yml pins: a 7z archive with the member at its root).
type DepSpec struct {
	URL    string `json:"url"`
	SHA256 string `json:"sha256"`
	Member string `json:"member"`
	Dest   string `json:"dest"`
}

// LoadManifest reads and decodes a manifest file.
func LoadManifest(path string) (Manifest, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Manifest{}, err
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return Manifest{}, fmt.Errorf("manifest %s: %w", path, err)
	}
	if m.Pin == "" || m.Upstream == "" {
		return Manifest{}, fmt.Errorf("manifest %s: upstream and pin are required", path)
	}
	return m, nil
}

// OpResult is the outcome of one op (or one whole-file operation).
type OpResult struct {
	File   string `json:"file"`
	Op     string `json:"op"`
	Status string `json:"status"` // applied | already-applied | drift
	Detail string `json:"detail,omitempty"`
}

// Result aggregates an apply run. Ok is false when any op drifted.
type Result struct {
	Ops   []OpResult `json:"ops"`
	Drift []OpResult `json:"drift"`
	Ok    bool       `json:"ok"`
}

// Apply runs every hook op against the checkout at root. With write=false it
// only reports what would happen (the `apply -check` / `verify` dry run).
//
// Matching is line-ending agnostic: the content is normalized to LF before the
// anchors are matched (a Windows checkout may carry CRLF), and the original
// line-ending style is restored when writing back.
func Apply(root string, m Manifest, write bool) Result {
	var res Result
	for _, hook := range m.Hooks {
		path := filepath.Join(root, filepath.FromSlash(hook.File))
		raw, err := os.ReadFile(path)
		if err != nil {
			res.Ops = append(res.Ops, OpResult{hook.File, "read", "drift", err.Error()})
			continue
		}
		hadCRLF := strings.Contains(string(raw), "\r\n")
		content := strings.ReplaceAll(string(raw), "\r\n", "\n")
		changed := false
		for _, op := range hook.Ops {
			if op.Marker != "" && strings.Contains(content, op.Marker) {
				res.Ops = append(res.Ops, OpResult{hook.File, op.Op, "already-applied", ""})
				continue
			}
			switch count := strings.Count(content, op.Anchor); {
			case count == 0:
				res.Ops = append(res.Ops, OpResult{
					hook.File, op.Op, "drift",
					"anchor not found (upstream changed?)",
				})
			case count > 1:
				res.Ops = append(res.Ops, OpResult{
					hook.File, op.Op, "drift",
					fmt.Sprintf("anchor ambiguous (%d matches)", count),
				})
			default:
				content = applyOp(op, content)
				changed = true
				res.Ops = append(res.Ops, OpResult{hook.File, op.Op, "applied", ""})
			}
		}
		if changed && write {
			if hadCRLF {
				content = strings.ReplaceAll(content, "\n", "\r\n")
			}
			if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
				res.Ops = append(res.Ops, OpResult{hook.File, "write", "drift", err.Error()})
			}
		}
	}
	for _, r := range res.Ops {
		if r.Status == "drift" {
			res.Drift = append(res.Drift, r)
		}
	}
	res.Ok = len(res.Drift) == 0
	return res
}

func applyOp(op Op, content string) string {
	switch op.Op {
	case "insert-after":
		return strings.Replace(content, op.Anchor, op.Anchor+op.Text, 1)
	case "insert-before":
		return strings.Replace(content, op.Anchor, op.Text+op.Anchor, 1)
	case "replace":
		return strings.Replace(content, op.Anchor, op.Text, 1)
	default:
		return content
	}
}

// CopyOverlay copies every file under overlay into root, preserving relative
// paths. Returns the copied file list (slash-separated). Idempotent: copies
// overwrite, which also refreshes overlay files after an upstream pull.
func CopyOverlay(root, overlay string) ([]string, error) {
	var copied []string
	err := filepath.WalkDir(overlay, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(overlay, path)
		if err != nil {
			return err
		}
		dst := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return err
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if err := os.WriteFile(dst, data, 0o644); err != nil {
			return err
		}
		copied = append(copied, filepath.ToSlash(rel))
		return nil
	})
	return copied, err
}

// MarkerCollisions returns the ops whose idempotency marker already appears in
// the *pristine* upstream file. Such a marker would report the op "already
// applied" without ever applying it. This really happened: upstream grew its
// own `PROVIDERS: [&str; 9]` and the old marker for the provider-list edit
// silently matched it, so the provider would never have been registered.
//
// pristine returns the unmodified upstream content of a file (for a git
// checkout: `git show <pin>:<file>`); an error means the file is new or
// unreadable and cannot collide.
func MarkerCollisions(m Manifest, pristine func(file string) (string, error)) []OpResult {
	var out []OpResult
	for _, hook := range m.Hooks {
		raw, err := pristine(hook.File)
		if err != nil {
			continue
		}
		content := strings.ReplaceAll(raw, "\r\n", "\n")
		for _, op := range hook.Ops {
			if op.Marker != "" && strings.Contains(content, op.Marker) {
				out = append(out, OpResult{
					hook.File, op.Op, "drift",
					fmt.Sprintf("marker %q already appears in pristine upstream text", op.Marker),
				})
			}
		}
	}
	return out
}
