from __future__ import annotations

from pathlib import Path

from benchflow.provisioning import WorkspaceMount, collect_workspace


def test_collect_workspace_excludes_js_cache_dirs(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    source = runtime_root / "workspace"
    (source / "src").mkdir(parents=True)
    (source / "src" / "app.ts").write_text("export const ok = true;\n")
    (source / "package.json").write_text('{"name":"demo"}\n')

    # Excluded at root and nested inside subdirectories
    for rel in (
        "node_modules/pkg/index.js",
        "apps/web/node_modules/pkg/index.js",
        ".next/cache/chunk.js",
        "apps/web/.next/BUILD_ID",
        ".npm/_cacache/index",
    ):
        p = source / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("heavy cache\n")

    # Symlinks inside excluded dirs should not break collection either
    bin_dir = source / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "tool").symlink_to("../pkg/index.js")

    rollout_dir = tmp_path / "rollout"
    mount = WorkspaceMount(
        source=source,
        target="/workspace",
        runtime_root=runtime_root,
        workspace_hash="sha256:test",
    )

    dest = collect_workspace(mount, rollout_dir)

    assert (dest / "package.json").read_text() == '{"name":"demo"}\n'
    assert (dest / "src" / "app.ts").read_text() == "export const ok = true;\n"
    assert not (dest / "node_modules").exists()
    assert not (dest / ".next").exists()
    assert not (dest / ".npm").exists()
    assert not (dest / "apps" / "web" / "node_modules").exists()
    assert not (dest / "apps" / "web" / ".next").exists()
