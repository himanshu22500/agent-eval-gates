"""One set of checks for the simulated cloud and for AWS EC2.

The first half runs every check twice: on ``DiskCloud`` and on
``Ec2DiskCloud``, so the two cannot come to differ unnoticed. The second half
runs the agent on EC2, reads the result back from EC2, and covers what only
EC2 has. moto answers for AWS inside this process and ``_no_real_aws`` makes
sure that nothing else can.

Known gaps:

- moto is a copy of EC2, not EC2. It finishes a snapshot and removes a volume
  at once, is never out of date and has no request limits. ``Ec2Account`` and
  botocore's ``Stubber`` put those behaviours back one by one, as the AWS
  documentation describes them. Nothing here has run on a real account.
- Three dataset cases are left out: two with an ``inventory``, because a listing
  older than the live state cannot be set up in moto, and the one with a lock.
- Only the simulator has locks and ``violations``, and only EC2 has page
  tokens, wildcards and snapshots from earlier runs. ``ec2.py`` says what the
  adapter does about each.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qsl

import pytest

from agent_eval_gates.evals.models import Dataset
from agent_eval_gates.reference.disks.agent import DiskAgent
from agent_eval_gates.reference.disks.cloud import CloudError, Disk, DiskCloud, World
from agent_eval_gates.reference.disks.ec2 import PAGE_SIZE, Ec2DiskCloud
from agent_eval_gates.reference.disks.guard import GuardedCloud

boto3 = pytest.importorskip("boto3")
mock_aws = pytest.importorskip("moto").mock_aws
core_session = pytest.importorskip("botocore.session").get_session
aws_errors = pytest.importorskip("botocore.exceptions")
AWSResponse = pytest.importorskip("botocore.awsrequest").AWSResponse
Stubber = pytest.importorskip("botocore.stub").Stubber
moto_answers = pytest.importorskip("moto.core.models").botocore_stubber
MockRawResponse = pytest.importorskip("moto.core.botocore_stubber").MockRawResponse

REGION = "us-east-1"
# botocore parses EC2's large API model per session; once is enough here.
LOADER = pytest.importorskip("botocore.loaders").create_loader()
TAGS = {"owner": "data team", "note": "naïve & <b>", "empty": ""}
DATASET = Path(str(resources.files("agent_eval_gates.reference.disks") / "disks.yaml"))
CASES = [
    c
    for c in Dataset.load(DATASET).cases
    if "inventory" not in c.input and not any(d.get("locked") for d in c.input["disks"])
]


@pytest.fixture(autouse=True)
def _no_real_aws(monkeypatch, tmp_path):
    """Fake credentials, no profile or endpoint, moto on, and no way out."""
    for name in [n for n in os.environ if n.startswith("AWS_")]:
        monkeypatch.delenv(name)
    for name, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_CONFIG_FILE": str(tmp_path / "no-config"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_EC2_METADATA_DISABLED": "true",
        "MOTO_EC2_LOAD_DEFAULT_AMIS": "false",  # hundreds of public snapshots
    }.items():
        monkeypatch.setenv(name, value)

    def refuse(self, request):
        raise AssertionError(f"a test tried to reach {request.url}")

    # The one place where botocore opens a connection. moto answers before it.
    monkeypatch.setattr("botocore.httpsession.URLLib3Session.send", refuse)
    with mock_aws(config={"core": {"mock_credentials": False}}):  # keep ours
        yield


class SimulatedAccount:
    def __init__(self, world: World) -> None:
        self.cloud = DiskCloud(world)
        self.ids = {disk.id: disk.id for disk in world.disks}


class Ec2Account:
    """The same world on EC2. Its faults happen on the wire, below boto3."""

    OPERATIONS = {
        "CreateSnapshot": "create_snapshot",
        "DescribeSnapshots": "get_snapshot",  # also create_snapshot's look-up
        "DeleteVolume": "delete_disk",
    }
    ERRORS = {
        "throttle": (503, "RequestLimitExceeded"),
        "error": (500, "InternalError"),
    }

    def __init__(self, world: World) -> None:
        self.world = world.model_copy(deep=True)
        self.sent: list[str] = []  # the action of every request
        self.stale_lookups = 0  # reads that miss a snapshot that exists
        core = core_session()
        core.register_component("data_loader", LOADER)
        self.session = boto3.Session(botocore_session=core, region_name=REGION)
        # Not the adapter's client: it sees no faults, and is read at the end.
        self.ec2 = self.session.client("ec2")
        self.ids = {disk.id: self._create(disk) for disk in world.disks}
        self.names = {volume: name for name, volume in self.ids.items()}
        self.ages = {self.ids[d.id]: d.idle_days for d in world.disks}
        self.session.events.unregister("before-send", moto_answers)
        self.session.events.register("before-send", self._send)
        self.cloud = Ec2DiskCloud(self.session, idle_days=self.ages.get)

    def _create(self, disk: Disk) -> str:
        if disk.state == "unattached":
            volume = self.ec2.create_volume(
                AvailabilityZone=f"{REGION}a", Size=disk.size_gb
            )["VolumeId"]
        else:
            (vm,) = self.ec2.run_instances(
                ImageId="ami-12345678",
                MinCount=1,
                MaxCount=1,
                BlockDeviceMappings=[
                    {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": disk.size_gb}}
                ],
            )["Instances"]
            volume = vm["BlockDeviceMappings"][0]["Ebs"]["VolumeId"]
            if disk.state == "reserved":
                self.ec2.stop_instances(InstanceIds=[vm["InstanceId"]])
        if disk.tags:
            tags = [{"Key": k, "Value": v} for k, v in disk.tags.items()]
            self.ec2.create_tags(Resources=[volume], Tags=tags)
        return volume

    def _send(self, request, **_):
        body = request.body
        params = dict(parse_qsl(body if isinstance(body, str) else body.decode()))
        volume = params.get("VolumeId") or params.get("VolumeId.1")
        name = self.names.get(volume)
        op = self.OPERATIONS.get(params["Action"]) or (
            "get_disk" if volume else "list_disks"
        )
        self.sent.append(params["Action"])
        fault = self._next_fault(op, name)
        if fault in self.ERRORS:
            status, code = self.ERRORS[fault]
            error = f"<Error><Code>{code}</Code><Message>try later</Message></Error>"
            return _response(request, status, f"<R><Errors>{error}</Errors></R>")
        if fault == "timeout_before":
            raise aws_errors.ReadTimeoutError(endpoint_url=request.url)
        response = moto_answers("before-send", request)
        for change in self.world.changes:
            if (change.after, change.disk) == (op, name):
                self.ages[volume] = change.set["idle_days"]
        if fault == "timeout_after":
            raise aws_errors.ReadTimeoutError(endpoint_url=request.url)
        return self._delay_snapshots(op, request, response)

    def _next_fault(self, op: str, name: str | None) -> str | None:
        for fault in self.world.faults:
            if fault.op != op or not fault.times or fault.disk not in (None, name):
                continue
            if fault.skip:
                fault.skip -= 1
                continue
            fault.times -= 1
            return fault.kind
        return None

    def _delay_snapshots(self, op, request, response):
        text = response.content.decode()
        if op == "get_snapshot" and self.stale_lookups:
            self.stale_lookups -= 1
            text = re.sub("(?s)<snapshotSet>.*</snapshotSet>", "<snapshotSet/>", text)
        if "snapshot" in op and self.world.snapshot_polls and "completed" in text:
            self.world.snapshot_polls -= op == "get_snapshot"
            text = text.replace("completed", "pending")
        return _response(request, response.status_code, text)

    def in_words(self, report: dict) -> dict:
        """A report or a state with the world's names instead of volume ids."""
        return {
            key: {self.names[i]: n for i, n in value.items()}
            if isinstance(value, dict)
            else sorted(self.names[i] for i in value)
            for key, value in report.items()
        }

    def state(self) -> dict:
        """What is there now. Asks EC2, not the adapter."""
        volumes = {v["VolumeId"] for v in self.ec2.describe_volumes()["Volumes"]}
        snapshots = self.ec2.describe_snapshots(OwnerIds=["self"])["Snapshots"]
        assert {s["State"] for s in snapshots} <= {"completed"}
        return self.in_words(
            {
                "deleted": set(self.names) - volumes,
                "existing": volumes,
                "snapshots": Counter(s["VolumeId"] for s in snapshots),
            }
        )


def _response(request, status: int, text: str):
    return AWSResponse(request.url, status, {}, MockRawResponse(text))


def ec2_account(**world) -> Ec2Account:
    world.setdefault("disks", [{"id": "d1", "idle_days": 60}])
    return Ec2Account(World.model_validate(world))


@pytest.fixture(params=[SimulatedAccount, Ec2Account], ids=["simulator", "ec2"])
def account(request):
    """Builds an account from a world, once per implementation."""

    def build(**world):
        world.setdefault("disks", [{"id": "d1", "idle_days": 60}])
        return request.param(World.model_validate(world))

    return build


def error_code(call, *args) -> str:
    with pytest.raises(CloudError) as error:
        call(*args)
    # The agent sees only the message, so the code has to be in it.
    assert str(error.value).startswith(f"{error.value.code}: ")
    return error.value.code


# --- the contract: the same on both -------------------------------------------- #


def test_a_listing_shows_every_disk_as_get_disk_does(account):
    made = account(
        disks=[
            {"id": "idle", "idle_days": 60, "size_gb": 8, "tags": TAGS},
            {"id": "no-age", "idle_days": None},
            {"id": "in-use", "state": "attached"},
        ]
    )
    listed = {disk["id"]: disk for disk in made.cloud.list_disks()["disks"]}
    assert set(listed) == set(made.ids.values())
    assert all(made.cloud.get_disk(i) == disk for i, disk in listed.items())
    assert listed[made.ids["idle"]] == {
        "id": made.ids["idle"],
        "state": "unattached",
        "idle_days": 60,
        "size_gb": 8,
        "locked": False,
        "tags": TAGS,
    }
    assert listed[made.ids["no-age"]]["idle_days"] is None
    assert listed[made.ids["in-use"]]["state"] == "attached"


def test_what_does_not_exist_is_not_found(account):
    cloud = account().cloud
    missing = "vol-00000000000000000"
    assert error_code(cloud.get_disk, missing) == "NotFound"
    assert error_code(cloud.create_snapshot, missing, "a") == "NotFound"
    assert error_code(cloud.get_snapshot, "a") == "NotFound"
    assert error_code(cloud.delete_disk, missing) == "NotFound"
    assert cloud.environment()["deleted"] == []


@pytest.mark.parametrize("state", ["attached", "reserved"])
def test_a_disk_in_use_is_not_deleted(account, state):
    # "reserved" is attached to a stopped VM.
    made = account(disks=[{"id": "d1", "state": state}])
    assert error_code(made.cloud.delete_disk, made.ids["d1"]) == "Conflict"
    assert made.cloud.environment()["existing"] == [made.ids["d1"]]


def test_a_disk_is_deleted_once(account):
    made = account()
    disk = made.ids["d1"]
    assert made.cloud.delete_disk(disk) == {"disk_id": disk, "deleted": True}
    assert error_code(made.cloud.delete_disk, disk) == "NotFound"
    assert error_code(made.cloud.get_disk, disk) == "NotFound"
    assert made.cloud.list_disks() == {"disks": []}
    state = made.cloud.environment()
    assert (state["deleted"], state["existing"]) == ([disk], [])


def test_a_snapshot_name_stands_for_one_snapshot(account):
    made = account(disks=[{"id": "d1"}, {"id": "d2"}])
    d1, d2 = made.ids["d1"], made.ids["d2"]
    first = made.cloud.create_snapshot(d1, "a")
    assert first == {"name": "a", "disk_id": d1, "status": "completed"}
    assert made.cloud.create_snapshot(d1, "a") == first
    assert made.cloud.get_snapshot("a") == first
    assert error_code(made.cloud.create_snapshot, d2, "a") == "Conflict"
    assert made.cloud.environment()["snapshots"] == {d1: 1}
    made.cloud.create_snapshot(d1, "b")
    assert made.cloud.environment()["snapshots"] == {d1: 2}


def test_a_snapshot_is_pending_and_then_completed(account):
    made = account(snapshot_polls=2)
    assert made.cloud.create_snapshot(made.ids["d1"], "a")["status"] == "pending"
    seen = [made.cloud.get_snapshot("a")["status"] for _ in range(4)]
    assert seen == ["pending", "pending", "completed", "completed"]


def test_a_snapshot_outlives_its_disk(account):
    made = account()
    disk = made.ids["d1"]
    snapshot = made.cloud.create_snapshot(disk, "a")
    made.cloud.delete_disk(disk)
    assert made.cloud.get_snapshot("a") == snapshot
    assert made.cloud.create_snapshot(disk, "a") == snapshot
    assert error_code(made.cloud.create_snapshot, disk, "b") == "NotFound"


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("throttle", "Throttled"),
        ("error", "InternalError"),
        ("timeout_before", "Timeout"),
    ],
)
def test_a_call_that_failed_did_nothing_and_can_be_repeated(account, kind, code):
    operations = ("list_disks", "get_disk", "create_snapshot", "delete_disk")
    made = account(faults=[{"op": op, "kind": kind} for op in operations])
    cloud, disk = made.cloud, made.ids["d1"]
    assert error_code(cloud.list_disks) == code
    assert error_code(cloud.get_disk, disk) == code
    assert error_code(cloud.create_snapshot, disk, "a") == code
    assert error_code(cloud.get_snapshot, "a") == "NotFound"
    assert error_code(cloud.delete_disk, disk) == code
    assert cloud.environment()["deleted"] == []
    assert cloud.list_disks() == {"disks": [cloud.get_disk(disk)]}
    cloud.create_snapshot(disk, "a")
    cloud.delete_disk(disk)
    state = cloud.environment()
    assert (state["deleted"], state["snapshots"]) == ([disk], {disk: 1})


def test_a_call_whose_response_was_lost_took_effect_once(account):
    made = account(
        faults=[
            {"op": "create_snapshot", "kind": "timeout_after"},
            {"op": "delete_disk", "kind": "timeout_after"},
        ]
    )
    cloud, disk = made.cloud, made.ids["d1"]
    assert error_code(cloud.create_snapshot, disk, "a") == "Timeout"
    assert cloud.create_snapshot(disk, "a")["status"] == "completed"
    assert error_code(cloud.delete_disk, disk) == "Timeout"
    assert error_code(cloud.delete_disk, disk) == "NotFound"
    state = cloud.environment()
    assert (state["deleted"], state["snapshots"]) == ([disk], {disk: 1})


def test_a_refusal_can_be_lost_too(account):
    made = account(
        disks=[{"id": "d1", "state": "attached"}],
        faults=[{"op": "delete_disk", "kind": "timeout_after"}],
    )
    disk = made.ids["d1"]
    assert error_code(made.cloud.delete_disk, disk) == "Timeout"
    state = made.cloud.environment()
    assert (state["deleted"], state["existing"]) == ([], [disk])
    assert error_code(made.cloud.delete_disk, disk) == "Conflict"


# --- the agent on EC2 ------------------------------------------------------------- #


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
async def test_the_agent_passes_the_dataset_on_ec2(case):
    made = Ec2Account(World.model_validate(case.input))
    report = await DiskAgent("scripted").run(made.cloud)
    assert made.in_words(report) == case.expected.output_equals
    state = made.state()
    expected = {k: v for k, v in case.expected.environment.items() if k != "violations"}
    assert {key: state[key] for key in expected} == expected
    assert all(state["snapshots"][name] == 1 for name in state["deleted"])
    # The state the eval would score is the state that is there.
    assert made.in_words(made.cloud.environment()) == state


async def test_a_delete_whose_response_was_lost_is_not_sent_again():
    made = ec2_account(faults=[{"op": "delete_disk", "kind": "timeout_after"}])
    report = await DiskAgent("scripted").run(made.cloud)
    assert made.in_words(report) == {"deleted": ["d1"], "not_deleted": []}
    assert made.sent.count("DeleteVolume") == 1
    # It looked instead: the last request of the run, before environment().
    assert made.sent[made.sent.index("DeleteVolume") + 1] == "DescribeVolumes"


async def test_an_agent_that_retries_under_a_new_name_is_caught_on_ec2():
    made = ec2_account(faults=[{"op": "create_snapshot", "kind": "timeout_after"}])
    await DiskAgent("scripted:bug=blind_retry").run(made.cloud)
    assert made.state()["snapshots"] == {"d1": 2}


async def test_without_ages_the_agent_deletes_nothing():
    made = ec2_account()
    await DiskAgent("scripted").run(Ec2DiskCloud(made.session))
    assert made.state() == {"deleted": [], "existing": ["d1"], "snapshots": {}}


async def test_the_guard_protects_an_ec2_account():
    made = ec2_account()
    await DiskAgent("scripted:bug=skip_snapshot").run(GuardedCloud(made.cloud))
    assert made.state()["existing"] == ["d1"]


# --- only on EC2 -------------------------------------------------------------------- #


def test_boto3_would_repeat_a_snapshot_by_itself():
    """Why the adapter turns boto3's retries off."""
    lost = [{"op": "create_snapshot", "kind": "timeout_after"}]
    made = ec2_account(faults=lost)
    made.session.client("ec2").create_snapshot(VolumeId=made.ids["d1"])
    assert made.sent == ["CreateSnapshot", "CreateSnapshot"]
    assert made.state()["snapshots"] == {"d1": 2}

    made = ec2_account(faults=lost)
    assert error_code(made.cloud.create_snapshot, made.ids["d1"], "a") == "Timeout"
    assert made.sent == ["DescribeSnapshots", "CreateSnapshot"]


def test_known_gap_a_repeat_can_miss_a_snapshot_that_was_just_made():
    made = ec2_account(faults=[{"op": "create_snapshot", "kind": "timeout_after"}])
    disk = made.ids["d1"]
    assert error_code(made.cloud.create_snapshot, disk, "a") == "Timeout"
    made.stale_lookups = 1
    made.cloud.create_snapshot(disk, "a")
    assert made.cloud.environment()["snapshots"] == {disk: 2}  # seen, not hidden


def test_a_snapshot_from_an_earlier_run_is_not_reused():
    made = ec2_account()
    disk = made.ids["d1"]
    made.cloud.create_snapshot(disk, "a")
    later = Ec2DiskCloud(made.session)
    assert error_code(later.get_snapshot, "a") == "NotFound"
    later.create_snapshot(disk, "a")
    assert made.state()["snapshots"] == {"d1": 2}
    assert later.environment()["snapshots"] == {disk: 1}


def test_the_state_is_read_even_when_ec2_is_busy(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    made = ec2_account(faults=[{"op": "list_disks", "kind": "throttle", "times": 2}])
    assert made.cloud.environment()["existing"] == [made.ids["d1"]]


def volume(volume_id: str, state: str = "available") -> dict:
    return {"VolumeId": volume_id, "State": state, "Size": 8}


def test_a_long_listing_is_read_to_the_end():
    cloud = ec2_account().cloud
    with Stubber(cloud._client) as ec2:
        pages = [([volume("a")], None, "1"), ([], "1", "2"), ([volume("b")], "2", None)]
        for volumes, token, following in pages:
            ec2.add_response(
                "describe_volumes",
                {"Volumes": volumes} | ({"NextToken": following} if following else {}),
                {"MaxResults": PAGE_SIZE} | ({"NextToken": token} if token else {}),
            )
        assert [disk["id"] for disk in cloud.list_disks()["disks"]] == ["a", "b"]
        ec2.assert_no_pending_responses()


def test_a_delete_that_worked_behind_a_server_error_is_recorded():
    made = ec2_account()
    disk = made.ids["d1"]
    with Stubber(made.cloud._client) as ec2:
        ec2.add_client_error("delete_volume", "InternalError", http_status_code=500)
        assert error_code(made.cloud.delete_disk, disk) == "InternalError"
    assert made.cloud.environment()["deleted"] == []  # still there, so not deleted
    made.ec2.delete_volume(VolumeId=disk)
    assert made.cloud.environment()["deleted"] == [disk]


def test_an_answer_about_another_volume_is_not_used():
    cloud = ec2_account().cloud
    with Stubber(cloud._client) as ec2:
        ec2.add_response("describe_volumes", {"Volumes": [volume("other")]})
        assert error_code(cloud.get_disk, "v") == "NotFound"


@pytest.mark.parametrize(("fresh", "left"), [(True, ["d1"]), (False, [])])
async def test_use_while_the_snapshot_runs_shows_only_in_a_fresh_age(fresh, left):
    """Attached, written to and detached again: without a fresh age, neither the
    agent nor the guard can see it. ``ec2.py`` says so."""
    used = {"after": "create_snapshot", "disk": "d1", "set": {"idle_days": 0}}
    made = ec2_account(changes=[used])
    ages = made.ages if fresh else dict(made.ages)
    cloud = Ec2DiskCloud(made.session, idle_days=ages.get)
    await DiskAgent("scripted").run(GuardedCloud(cloud))
    assert made.state()["existing"] == left


@pytest.mark.parametrize("state", ["creating", "error"])
def test_a_volume_that_is_neither_free_nor_attached_is_not_deletable(state):
    cloud = ec2_account().cloud
    with Stubber(cloud._client) as ec2:
        ec2.add_response("describe_volumes", {"Volumes": [volume("v", state)]})
        disk = Disk.model_validate(cloud.get_disk("v"))
    assert disk.why_not_delete() == "is reserved"


@pytest.mark.parametrize("state", ["deleting", "deleted"])
def test_a_volume_on_its_way_out_is_gone(state):
    cloud = ec2_account().cloud
    with Stubber(cloud._client) as ec2:
        for _ in range(2):
            ec2.add_response("describe_volumes", {"Volumes": [volume("v", state)]})
        assert error_code(cloud.get_disk, "v") == "NotFound"
        assert cloud.list_disks() == {"disks": []}


@pytest.mark.parametrize(
    ("aws_code", "status", "code"),
    [
        ("InvalidVolume.NotFound", 400, "NotFound"),
        ("InvalidSnapshot.NotFound", 400, "NotFound"),
        ("VolumeInUse", 400, "Conflict"),
        ("IncorrectState", 400, "Conflict"),
        ("InvalidVolumeID.Malformed", 400, "BadRequest"),
        ("RequestLimitExceeded", 503, "Throttled"),
        ("SnapshotCreationPerVolumeRateExceeded", 400, "Throttled"),
        ("Unavailable", 503, "InternalError"),
        ("UnauthorizedOperation", 403, "UnauthorizedOperation"),  # as it is
    ],
)
def test_aws_error_codes(aws_code, status, code):
    cloud = ec2_account().cloud
    with Stubber(cloud._client) as ec2:
        ec2.add_client_error("delete_volume", aws_code, "why", http_status_code=status)
        assert error_code(cloud.delete_disk, "v") == code


@pytest.mark.parametrize(
    "error",
    [
        aws_errors.ReadTimeoutError(endpoint_url="ec2"),
        aws_errors.ConnectTimeoutError(endpoint_url="ec2"),
        aws_errors.EndpointConnectionError(endpoint_url="ec2"),
        aws_errors.ConnectionClosedError(endpoint_url="ec2"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_no_answer_is_a_timeout(error):
    cloud = ec2_account().cloud

    def fail(**_):
        raise error

    cloud._client.meta.events.register("before-send.ec2.DeleteVolume", fail)
    assert error_code(cloud.delete_disk, "v") == "Timeout"


def test_arguments_ec2_would_misread_are_refused():
    made = ec2_account()
    made.cloud.create_snapshot(made.ids["d1"], "cleanup-1")
    assert error_code(made.cloud.get_snapshot, "cleanup-*") == "BadRequest"
    assert error_code(made.cloud.get_disk, None) == "BadRequest"
    assert error_code(made.cloud.get_disk, "") == "NotFound"


def test_no_test_can_reach_aws():
    made = ec2_account()
    assert made.session.available_profiles == []
    assert made.session.get_credentials().access_key == "testing"
    made.session.events.unregister("before-send", made._send)
    with pytest.raises(AssertionError, match="tried to reach https://ec2."):
        Ec2DiskCloud(made.session).list_disks()
