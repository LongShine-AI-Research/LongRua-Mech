"""Container ownership: a label, not a name prefix.

The regression this file guards is concrete: renaming the control plane's
containers to ``mechctl-*`` made four ``^mech-`` greps stop seeing them, and the
cache sweep would have deleted a running container's shader cache.  Patching the
pattern in four places would have left the same trap for the next rename.
"""

from __future__ import annotations

from pathlib import Path

from longmech.ctl import containers
from longmech.ctl.config import Campaign

HERE = Path(__file__).resolve().parents[2] / "launch" / "cluster"


class FakeDocker:
    def __init__(self, rows: list[tuple[str, str, str]]) -> None:
        self.rows = rows
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        if argv[:2] == ["docker", "ps"]:
            out = "\n".join("\t".join(row) for row in self.rows)

            class R:
                stdout = out

            return R()

        class R2:
            stdout = ""

        return R2()


def test_parse_reads_labels() -> None:
    got = containers.parse(
        "mechctl-a-1\tabc123\tmech-a-l0-s0-g0-100\nmech-b\t\tmech-b-l0-s0-g1-200\n"
    )
    assert got[0] == containers.Container("mechctl-a-1", "abc123", "mech-a-l0-s0-g0-100")
    assert got[0].epoch == "100"
    assert got[1].campaign == ""
    assert got[1].epoch == "200"


def test_label_wins_over_prefix(campaign: Campaign) -> None:
    """Another campaign's container must not be claimed just because it is mech-*."""
    other = containers.Container("mech-shared-host-job", "deadbeef0000", "")
    assert containers.is_owned(other, campaign) is False


def test_legacy_prefix_only_when_unlabelled(campaign: Campaign) -> None:
    legacy = containers.Container("mech-fold_clothes-l0-g3-1", "", "")
    assert containers.is_owned(legacy, campaign) is True
    stranger = containers.Container("other-tool-1", "", "")
    assert containers.is_owned(stranger, campaign) is False


def test_owned_filters_by_campaign_label(campaign: Campaign) -> None:
    cid = containers.campaign_id(campaign)
    docker = FakeDocker(
        [
            ("mechctl-a-1", cid, "mech-a-l0-s0-g0-100"),
            ("mechctl-b-2", "ffffffffffff", "mech-b-l0-s0-g1-200"),
            ("mech-c-3", "", "mech-c-l0-s0-g2-300"),
            ("unrelated", "", ""),
        ]
    )
    assert containers.names(campaign, docker) == ["mechctl-a-1", "mech-c-3"]
    assert containers.count(campaign, docker) == 2
    assert containers.run_epochs(campaign, docker) == ["100", "300"]


def test_stop_passes_names_not_patterns(campaign: Campaign) -> None:
    cid = containers.campaign_id(campaign)
    docker = FakeDocker([("mechctl-a-1", cid, "mech-a-1")])
    stopped = containers.stop(campaign, grace=3, run=docker)
    assert stopped == ["mechctl-a-1"]
    assert docker.calls[-1] == ["docker", "stop", "-t", "3", "mechctl-a-1"]


def test_stop_is_a_noop_without_containers(campaign: Campaign) -> None:
    docker = FakeDocker([])
    assert containers.stop(campaign, run=docker) == []
    assert [c for c in docker.calls if c[:2] == ["docker", "stop"]] == []


def test_campaign_id_is_stable_and_distinct(tmp_path: Path) -> None:
    a = Campaign(bench=tmp_path / "bench-a")
    b = Campaign(bench=tmp_path / "bench-b")
    assert containers.campaign_id(a) == containers.campaign_id(a)
    assert containers.campaign_id(a) != containers.campaign_id(b)


def test_label_args_are_docker_tokens(campaign: Campaign) -> None:
    args = containers.label_args(campaign, "mech-x-l0-s0-g0-100")
    assert args[0] == "--label"
    assert args[2] == "--label"
    joined = " ".join(args)
    assert f"{containers.LABEL_CAMPAIGN}={containers.campaign_id(campaign)}" in joined
    assert f"{containers.LABEL_RUN_ID}=mech-x-l0-s0-g0-100" in joined


# --------------------------------------------------------------------------
# the durable part: no shell file may inspect a container name again
# --------------------------------------------------------------------------
def test_no_shell_file_matches_container_names() -> None:
    offenders = []
    for path in sorted(HERE.glob("*.sh")):
        text = path.read_text(encoding="utf-8")
        for pattern in ("'^mech-'", '"^mech-"', "grep -c '^mech-", "mechctl-)"):
            if pattern in text:
                offenders.append(f"{path.name}: {pattern}")
    assert offenders == [], (
        "container ownership must go through mechctl containers, not name matching: "
        + ", ".join(offenders)
    )


def test_runner_script_attaches_labels() -> None:
    text = (HERE / "run_mech_container.sh").read_text(encoding="utf-8")
    assert "containers --label-args" in text
    assert '"${LABEL_ARGS[@]}"' in text


def test_driver_counts_through_the_module() -> None:
    text = (HERE / "drive_to_completion.sh").read_text(encoding="utf-8")
    assert "mechctl" in text and "containers" in text
    assert "docker ps" not in text


def test_no_comment_inside_the_docker_continuation() -> None:
    """A '#' between 'docker run --rm \\' and its arguments deletes them.

    bash treats the comment as ending the whole logical line, so docker received
    `run --rm` with no image and failed with "requires at least 1 argument".
    `bash -n` cannot see this: it is syntactically valid.
    """
    lines = (HERE / "run_mech_container.sh").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("docker run"))
    inside = []
    index = start
    while True:
        line = lines[index]
        if index > start and line.strip().startswith("#"):
            inside.append(f"line {index + 1}: {line.strip()[:60]}")
        if not line.rstrip().endswith("\\"):
            break
        index += 1
    assert inside == [], "comment inside the docker continuation: " + ", ".join(inside)


# --------------------------------------------------------------------------
# cache ownership: the runner owns the directory it created
# --------------------------------------------------------------------------
def test_runner_self_cleans_only_its_own_directory() -> None:
    """Whoever creates the directory deletes its caches -- nobody else.

    The sweep that cost 2666 live directories lived in the slot and diffed a
    shared root; moving ownership into the runner removes the coordination that
    made the bug possible.
    """
    text = (HERE / "run_mech_container.sh").read_text(encoding="utf-8")
    assert 'for _sub in xdg kit cuda' in text
    assert 'rm -rf "$RUN/cache/$_sub"' in text
    assert 'exit "$rc"' in text, "the container's exit code must survive cleanup"
    assert "exec docker run" not in text, (
        "exec would replace the shell, so nothing could clean up after the run"
    )


def test_runner_reports_the_directory_it_created() -> None:
    text = (HERE / "run_mech_container.sh").read_text(encoding="utf-8")
    assert 'echo "[runner] RUN_DIR=$RUN"' in text
    assert 'echo "[runner] CLEANED $RUN"' in text


def test_slot_worker_owns_no_cache_logic_at_all() -> None:
    text = (HERE / "slot_worker.sh").read_text(encoding="utf-8")
    assert "rm -rf" not in text, "a slot must never delete anything"
    assert "RUNS_ROOT" not in text.replace(
        "The sweep that used to live here diffed RUNS_ROOT", ""
    ), "the slot must not know the shared runs root"
    assert "RUN_DIR" not in text, "the slot must not parse the runner log either"
