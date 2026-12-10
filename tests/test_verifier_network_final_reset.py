"""A TCP connect the every-process rules refuse is refused at once.

The rules ended with a plain ``-j REJECT``. Its ICMP answer reaches a TCP
socket while ``connect()`` still holds it, so Linux keeps it as a soft error
and the connect fails only when the SYN sent again after 1 s is refused: each
proof connect to TEST-NET-1 took about 1 s and counted 2 packets (#1263).
A ``-p tcp`` REJECT with a reset now sits right above it. The same packets
are refused and counted; a refused TCP connect sends one SYN.

Guards the fix from PR #1265 against the 1 s wait per proof connect.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from benchflow.sandbox import verifier_network as vn

TCP_RESET = "-p tcp -j REJECT --reject-with tcp-reset"

# iptables and ip6tables over a chain kept in a file per tool and table (one
# rule spec a line): -C finds a rule, -I <n> and -A add one, -S lists them.
CHAIN = r"""#!/bin/sh
chain="$CHAINS/$(basename "$0")"; table=filter
while [ $# -gt 0 ]; do
  case "$1" in -w) shift;; -t) table=$2; shift 2;; *) break;; esac
done
chain="$chain.$table"; touch "$chain"
op=$1; shift; [ "$op" = -S ] || shift
rule="$*"
case "$op" in
  -S) echo "-P OUTPUT ACCEPT"; sed 's/^/-A OUTPUT /' "$chain";;
  -C) grep -qxF -- "$rule" "$chain";;
  -A) printf '%s\n' "$rule" >> "$chain";;
  -I) n=$1; shift; rule="$*"
      awk -v n="$n" -v r="$rule" 'NR == n { print r } { print } END { if (NR < n) print r }' \
        "$chain" > "$chain.new" && mv "$chain.new" "$chain";;
  *) exit 1;;
esac
"""


@pytest.fixture
def chains(tmp_path: Path) -> Path:
    folder = tmp_path / "bin"
    folder.mkdir()
    for tool in ("iptables", "ip6tables"):
        (folder / tool).write_text(CHAIN)
        (folder / tool).chmod(0o755)
    (tmp_path / "chains").mkdir()
    return tmp_path


def _run(script: str, root: Path) -> str:
    done = subprocess.run(
        ["sh", "-c", script],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{root / 'bin'}:/usr/bin:/bin",
            "CHAINS": str(root / "chains"),
        },
        timeout=60,
    )
    return done.stdout


def _chain(root: Path, tool: str = "iptables") -> list[str]:
    return (root / "chains" / f"{tool}.filter").read_text().splitlines()


@pytest.mark.parametrize("mode", ["no-network", "allowlist", "denylist"])
def test_the_every_process_rules_end_with_a_tcp_reset_above_the_final_reject(mode):
    v4, v6, nat = vn.everyone_rules(
        mode,
        subnets=("172.30.0.0/16",),
        gateways=("172.30.0.1",),
        allow_networks=("203.0.113.0/24",),
    )
    for rules in (v4, v6, *vn.NO_ROUTE_RULES):
        assert rules[-2:] == [TCP_RESET, "-j REJECT"], rules
        assert rules.count(TCP_RESET) == 1
    assert TCP_RESET not in nat


def test_the_final_rules_go_below_every_rule_another_phase_holds(chains):
    """Appended, as the final REJECT is: what an earlier phase's rules at
    the end of OUTPUT admit stays admitted, so nothing more is refused."""
    held = ["-d 10.9.0.0/16 -j ACCEPT"]
    for tool in ("iptables", "ip6tables"):
        (chains / "chains" / f"{tool}.filter").write_text("\n".join(held) + "\n")
    v4, v6, nat = vn.everyone_rules("denylist", subnets=("172.30.0.0/16",))

    out = _run(vn.rules_cmd(v4, v6, nat), chains)

    assert "BF verifier-network status=0" in out, out
    for tool, rules in (("iptables", v4), ("ip6tables", v6)):
        chain = _chain(chains, tool)
        assert chain[-3:] == [*held, TCP_RESET, "-j REJECT"], chain
        assert chain[: len(rules) - 2] == rules[:-2]


def test_a_phase_whose_final_rules_are_in_already_adds_no_second_copy(chains):
    v4, v6, nat = vn.everyone_rules("no-network", subnets=("172.30.0.0/16",))
    _run(vn.rules_cmd(v4, v6, nat), chains)
    again, again6, _ = vn.everyone_rules("no-network", subnets=("172.31.0.0/16",))

    _run(vn.rules_cmd(again, again6), chains)

    chain = _chain(chains)
    assert chain[-2:] == [TCP_RESET, "-j REJECT"]
    assert chain.count(TCP_RESET) == chain.count("-j REJECT") == 1
    assert "-d 172.31.0.0/16 -j ACCEPT" in chain


def test_the_no_route_rules_end_with_the_tcp_reset_too(chains):
    (chains / "bin" / "ip").write_text("#!/bin/sh\nexit 0\n")
    (chains / "bin" / "ip").chmod(0o755)

    out = _run(vn._no_route_rules_cmd(), chains)

    assert "BF verifier-network status=0" in out, out
    assert _chain(chains)[-2:] == [TCP_RESET, "-j REJECT"]


def test_the_count_adds_the_tcp_resets_packets_to_the_final_rejects(tmp_path):
    """Only the final rules' own lines count: the cloud metadata resets, the
    handover hold's and an owner-matched reset are not the policy's count."""
    fake = tmp_path / "iptables"
    fake.write_text(
        "#!/bin/sh\ncat <<'EOF'\n"
        "-P OUTPUT ACCEPT -c 0 0\n"
        "-A OUTPUT -d 169.254.169.254/32 -p tcp -m tcp ! --dport 53 -c 5 300 "
        "-j REJECT --reject-with tcp-reset\n"
        "-A OUTPUT ! -o lo -p tcp -m comment --comment bf-verifier-handover -c 7 420 "
        "-j REJECT --reject-with tcp-reset\n"
        "-A OUTPUT -p tcp -m owner --uid-owner 1000 -c 11 660 "
        "-j REJECT --reject-with tcp-reset\n"
        "-A OUTPUT -o lo -c 8 680 -j ACCEPT\n"
        "-A OUTPUT -p tcp -c 2 120 -j REJECT --reject-with tcp-reset\n"
        "-A OUTPUT -c 3 180 -j REJECT --reject-with icmp-port-unreachable\n"
        "EOF\n"
    )
    fake.chmod(0o755)
    done = subprocess.run(
        ["sh", "-c", vn.count_cmd()],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin"},
        timeout=60,
    )

    assert "BF verifier-network refused 5 status=0" in done.stdout, done
