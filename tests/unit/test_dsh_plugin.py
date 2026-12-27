"""Static contract checks for the DSH Host-only bundle."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "dsh-plugin"


def test_dsh_bundle_manifest_and_metadata() -> None:
    package = json.loads((PLUGIN / "package.json").read_text(encoding="utf-8"))
    assert package["name"] == "dsh-plugin-ant-nest"
    assert package["version"] == "0.4.0"
    assert package["type"] == "module"
    assert package["exports"]["."] == "./index.js"
    assert package["dsh"]["bundle"]["patch"] == "./cordis.patch.yml"
    assert package["engines"]["dsh"] == "^0.3.0-rc.5"
    assert "index.js" in package["files"]
    assert "icon.svg" in package["files"]

    patch = (PLUGIN / "cordis.patch.yml").read_text(encoding="utf-8")
    assert "- insert:" in patch
    assert "id: ant-nest-dsh" in patch
    assert "name: dsh-plugin-ant-nest" in patch

    for locale in ("en.json", "zh.json"):
        meta = json.loads((PLUGIN / "locale" / locale).read_text(encoding="utf-8"))["meta"]
        assert meta["title"] == "鱼群"
        assert meta["description"]
        assert "ant_nest_run" in meta["description"]

    icon = (PLUGIN / "icon.svg").read_text(encoding="utf-8")
    assert icon.lstrip().startswith("<svg")
    assert "#4D6BFE" not in icon or "#2E7BFF" in icon
    assert "<use href=\"#fish\"" in icon
    assert "<image" not in icon and "href=\"http" not in icon and "href=\"https" not in icon
    assert (PLUGIN / "README.md").is_file()


def test_dsh_bundle_exposes_expected_tools() -> None:
    source = (PLUGIN / "index.js").read_text(encoding="utf-8")
    for tool_name in (
        "ant_nest_run",
        "ant_nest_demo",
        "ant_nest_status",
        "ant_nest_export",
        "ant_nest_resume",
        "ant_nest_usage",
        "ant_nest_setup",
    ):
        assert f"name: '{tool_name}'" in source
    assert "inject = ['tools']" in source
    assert "ctx.tools.register(tool)" in source
    assert "execFile(" in source
    assert "ANT_LOG_TO_CONSOLE: 'false'" in source
    assert "'--mode'" in source and "'--api-call-budget'" in source
    assert "'--add-api-calls'" in source and "'--api-calls-unlimited'" in source
    assert "args.mode ?? 'fast'" in source
    assert "ensureBackend" in source

    bootstrap = PLUGIN / "bootstrap.js"
    assert bootstrap.is_file()
    bootstrap_source = bootstrap.read_text(encoding="utf-8")
    assert ".venv" in bootstrap_source and "pip" in bootstrap_source
    assert ".env.example" in bootstrap_source
    assert "DEEPSEEK_API_KEY" in bootstrap_source

    root_package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    nested_package = json.loads((PLUGIN / "package.json").read_text(encoding="utf-8"))
    assert root_package["name"] == "dsh-plugin-ant-nest"
    assert root_package["version"] == nested_package["version"]
    assert root_package["exports"]["."] == "./dsh-plugin/index.js"
    assert root_package["dsh"]["bundle"]["patch"] == "./dsh-plugin/cordis.patch.yml"
    assert "dsh-plugin" in root_package["files"]
    assert "src" in root_package["files"]
    assert ".env.example" in root_package["files"]
