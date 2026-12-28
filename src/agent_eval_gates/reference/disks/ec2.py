"""``DiskCloud``'s five operations on a real AWS account (EBS volumes).

``tests/test_disks_contract.py`` runs one set of checks against the simulator
and against this adapter, with moto in place of AWS, so a change that makes
the two differ fails a test. It has not been run on a real account.

Needs the ``aws`` extra. The caller chooses the account by passing a session:
there is no default, because the agent deletes things in it::

    session = boto3.Session(profile_name="sandbox", region_name="eu-west-1")
    cloud = Ec2DiskCloud(session, idle_days=days_since_detach)
    report = await DiskAgent(model).run(GuardedCloud(cloud))

What EC2 does not offer, and what happens instead:

- **Idle age.** A volume has no detach time, and its creation time is not its
  idle age. ``idle_days`` is ``None`` (unknown) unless the caller supplies the
  ages, for example from CloudTrail's ``DetachVolume`` events, which its event
  history keeps for 90 days. The agent keeps a disk of unknown age, so with no
  ages it deletes nothing.
- **Use while the snapshot runs.** ``idle_days`` is called at every read and has
  to look again each time. The age is the only trace of a volume that was
  attached, written to and detached while the snapshot was taken, which can be
  hours: with ages collected before the run, the agent and the guard delete it.
  CloudTrail shows an event some minutes late, so even a fresh look can miss it.
- **Locks.** A volume has none, so ``locked`` is always false. A delete that
  IAM forbids comes back with AWS's own code, ``UnauthorizedOperation``.
- **Stopped instances.** A volume attached to one is ``in-use`` like any
  other, so it is ``attached`` here. ``reserved`` means neither free nor
  attached: EC2's ``creating`` and ``error``.
- **Repeatable snapshots.** ``CreateSnapshot`` takes no client token and is
  not idempotent. ``create_snapshot`` tags what it makes and looks for the tags
  first. That leaves a race: EC2 is eventually consistent, so when a response
  is lost and the look-up does not show the new snapshot yet, a repeat makes a
  second one. It costs storage, never data.
- **Snapshots from earlier runs.** They are not reused, even under the same
  name: the disk may have been written to since. Each adapter tags its
  snapshots with its own run id, so a new run takes a new snapshot.
- **Fresh reads.** ``get_disk`` is eventually consistent too, and EC2 has no
  "delete only if unchanged". Reading the disk just before the delete keeps
  the window small, and EC2 itself refuses if the volume is attached by then.
- **Slow snapshots.** Nothing here waits between two reads. The scripted agent
  looks ten times in a row and then keeps the disk, so with a snapshot that takes
  minutes it deletes nothing. The snapshot stays, and the next run takes another.
  ``RUN_TAG`` marks them all.
- **Harmless server errors.** The simulator's ``error`` fault never has an
  effect. AWS does not promise that for a 5xx, so ``InternalError`` on a
  delete does not prove that the disk is still there.
- **A verdict.** ``environment()`` has no ``violations``. EC2 does not record
  whether a delete was right, and an empty list would claim that it does.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from agent_eval_gates.reference.disks.cloud import CloudError, Disk

RUN_TAG = "agent-eval-gates:run"
PAGE_SIZE = 500

_STATES = {"available": "unattached", "in-use": "attached"}
# A deleted volume can stay visible as ``deleting`` for several minutes.
_GONE = ("deleting", "deleted")
_CODES = {
    "InvalidVolume.NotFound": "NotFound",
    "InvalidSnapshot.NotFound": "NotFound",
    "VolumeInUse": "Conflict",
    "IncorrectState": "Conflict",
    "InvalidVolumeID.Malformed": "BadRequest",
    "InvalidParameterValue": "BadRequest",
    "RequestLimitExceeded": "Throttled",
    "SnapshotCreationPerVolumeRateExceeded": "Throttled",
}


class Ec2DiskCloud:
    """The disks of one account and region, as ``session`` reaches them."""

    def __init__(
        self,
        session: Any,  # boto3.Session; boto3 ships no types
        *,
        idle_days: Callable[[str], int | None] = lambda disk_id: None,
    ) -> None:
        from botocore.config import Config  # type: ignore[import-untyped]

        self._session = session
        # By default boto3 repeats a request whose response was lost, and a
        # repeated CreateSnapshot is a second snapshot. The agent retries.
        self._client = session.client(
            "ec2", config=Config(retries={"total_max_attempts": 1})
        )
        self._idle_days = idle_days
        self._run = uuid4().hex
        self._deletes: set[str] = set()  # accepted, or sent with no answer

    def list_disks(self) -> dict[str, Any]:
        """Every volume in the region."""
        with _aws_errors("list_disks"):
            return {"disks": [self._disk(v) for v in _volumes(self._client)]}

    def get_disk(self, disk_id: str) -> dict[str, Any]:
        """One volume's live state."""
        with _aws_errors("get_disk"):
            found = self._client.describe_volumes(VolumeIds=[disk_id])["Volumes"]
            for volume in found:
                if volume["VolumeId"] == disk_id and volume["State"] not in _GONE:
                    return self._disk(volume)
        raise CloudError("NotFound", f"disk {disk_id} does not exist")

    def create_snapshot(self, disk_id: str, name: str) -> dict[str, Any]:
        """Start a snapshot, or return the one this run already has by ``name``."""
        with _aws_errors("create_snapshot"):
            snapshot = self._find_snapshot(name)
            if snapshot is None:
                tags = [
                    {"Key": "Name", "Value": name},
                    {"Key": RUN_TAG, "Value": self._run},
                ]
                snapshot = self._client.create_snapshot(
                    VolumeId=disk_id,
                    TagSpecifications=[{"ResourceType": "snapshot", "Tags": tags}],
                )
        if snapshot["VolumeId"] != disk_id:
            raise CloudError("Conflict", f"snapshot {name} belongs to another disk")
        return {"name": name, "disk_id": disk_id, "status": snapshot["State"]}

    def get_snapshot(self, name: str) -> dict[str, Any]:
        """A snapshot's status: ``pending``, ``completed`` or ``error``."""
        with _aws_errors("get_snapshot"):
            snapshot = self._find_snapshot(name)
        if snapshot is None:
            raise CloudError("NotFound", f"snapshot {name} does not exist")
        return {
            "name": name,
            "disk_id": snapshot["VolumeId"],
            "status": snapshot["State"],
        }

    def delete_disk(self, disk_id: str) -> dict[str, Any]:
        """Delete a volume. Permanent."""
        try:
            with _aws_errors("delete_disk"):
                self._client.delete_volume(VolumeId=disk_id)
        except CloudError as exc:
            if exc.code in ("Timeout", "InternalError"):  # it may have worked
                self._deletes.add(disk_id)
            raise
        self._deletes.add(disk_id)
        return {"disk_id": disk_id, "deleted": True}

    def environment(self) -> dict[str, Any]:
        """What EC2 shows after the run, for ``SpanHandle.set_environment``.

        ``deleted`` is every volume this adapter tried to delete that is now
        gone, and ``snapshots`` counts the ones it made.
        """
        # Only reads, and nobody is left to retry them: let boto3 do it.
        client = self._session.client("ec2")
        with _aws_errors("environment"):
            existing = {v["VolumeId"] for v in _volumes(client)}
            made = _snapshots(client, {RUN_TAG: self._run})
        counts = Counter(s["VolumeId"] for s in made)
        return {
            "deleted": sorted(self._deletes - existing),
            "existing": sorted(existing),
            "snapshots": dict(sorted(counts.items())),
        }

    def _disk(self, volume: dict[str, Any]) -> dict[str, Any]:
        disk = {
            "id": volume["VolumeId"],
            "state": _STATES.get(volume["State"], "reserved"),
            "idle_days": self._idle_days(volume["VolumeId"]),
            "size_gb": volume["Size"],
            "tags": {t["Key"]: t["Value"] for t in volume.get("Tags", [])},
        }
        return Disk.model_validate(disk).model_dump()

    def _find_snapshot(self, name: str) -> dict[str, Any] | None:
        if set(name) & set("*?\\"):  # wildcards in an EC2 filter
            raise CloudError("BadRequest", "no *, ? or backslash in a snapshot name")
        found = _snapshots(self._client, {RUN_TAG: self._run, "Name": name})
        # Should there be two, every call must return the same one.
        return min(found, key=lambda s: (s["StartTime"], s["SnapshotId"]), default=None)


def _volumes(client: Any) -> list[dict[str, Any]]:
    pages = client.get_paginator("describe_volumes").paginate(
        PaginationConfig={"PageSize": PAGE_SIZE}
    )
    return [v for page in pages for v in page["Volumes"] if v["State"] not in _GONE]


def _snapshots(client: Any, tags: dict[str, str]) -> list[dict[str, Any]]:
    pages = client.get_paginator("describe_snapshots").paginate(
        OwnerIds=["self"],
        Filters=[{"Name": f"tag:{key}", "Values": [tags[key]]} for key in tags],
        PaginationConfig={"PageSize": PAGE_SIZE},
    )
    return [s for page in pages for s in page["Snapshots"]]


@contextmanager
def _aws_errors(operation: str) -> Iterator[None]:
    """Raise AWS errors as ``CloudError``, with the simulator's codes."""
    from botocore import exceptions as aws  # type: ignore[import-untyped]

    try:
        yield
    except aws.ClientError as exc:
        code, message = exc.response["Error"]["Code"], exc.response["Error"]["Message"]
        if code in _CODES:
            raise CloudError(_CODES[code], message) from exc
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] >= 500:
            raise CloudError("InternalError", f"{code}: {message}") from exc
        raise CloudError(code, message) from exc
    except aws.ParamValidationError as exc:
        raise CloudError("BadRequest", str(exc)) from exc
    except (aws.ConnectionError, aws.HTTPClientError) as exc:
        raise CloudError(
            "Timeout",
            f"no response to {operation}; it may or may not have taken effect",
        ) from exc
