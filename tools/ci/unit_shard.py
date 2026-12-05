"""Write a pytest argument file for the items selected by pytest-split."""

from collections import Counter
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--write-shard-args", type=Path, metavar="FILE")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    destination = config.getoption("write_shard_args")
    if destination is None:
        yield
        return

    if not config.option.collectonly:
        raise pytest.UsageError("--write-shard-args requires --collect-only")
    collected = Counter(item.path for item in items)
    yield
    selected = Counter(item.path for item in items)
    # Pass a whole file once where possible. At a shard boundary workers
    # need individual node IDs, or adjacent shards would run the same cases.
    args = dict.fromkeys(
        item.nodeid.partition("::")[0]
        if selected[item.path] == collected[item.path]
        else item.nodeid
        for item in items
    )
    destination.write_text("".join(f"{arg}\n" for arg in args), encoding="utf-8")
