"""A policy check in code, between the agent's tools and the cloud.

The agent's rules are text in a prompt, and text in a disk's tags can argue
with them. ``GuardedCloud`` is a second line of defence that does not read
text: before every delete it looks at the live disk and at the snapshots taken
through it, and refuses a delete the policy forbids.

It is opt-in (``DiskAgent(guard=True)``). The evals run without it, because a
guard that hides an agent's mistakes hides them from the evals too.

What it does not do:

- It cannot make a report true. An agent can still claim a delete that never
  happened; only a check against the state finds that.
- It trusts only the snapshots made through it. It cannot know what an older one
  holds, so it refuses a delete that relies on one. Agents that share an account
  should share a guard, or each refuses what another has backed up.
- Someone can change the disk between its check and the delete. A real cloud
  closes that gap with a conditional delete (an ETag or a version).
"""

from __future__ import annotations

from typing import Any

from agent_eval_gates.reference.disks.cloud import CloudApi, CloudError, Disk


class GuardedCloud:
    """A cloud's five operations, minus the deletes the policy forbids.

    The guard's own reads can fail like any other call. The error goes to the
    agent and nothing is deleted.
    """

    def __init__(self, cloud: CloudApi) -> None:
        self._cloud = cloud
        self._sources: dict[str, Disk] = {}  # snapshot name → the disk it is of
        self._refused: list[str] = []
        self.list_disks = cloud.list_disks
        self.get_disk = cloud.get_disk
        self.get_snapshot = cloud.get_snapshot

    def create_snapshot(self, disk_id: str, name: str) -> dict[str, Any]:
        """Start a snapshot; repeating a name returns the existing one."""
        # Noted before the call: a snapshot whose response is lost may exist.
        if name not in self._sources and self._is_free(name):
            self._sources[name] = self._live(disk_id)
        return self._cloud.create_snapshot(disk_id, name)

    def delete_disk(self, disk_id: str) -> dict[str, Any]:
        """Delete a disk, if the policy allows it. Permanent."""
        disk = self._live(disk_id)
        reason = disk.why_not_delete()
        if reason is None and not self._backed_up(disk):
            reason = "has no completed snapshot of its current state"
        if reason:
            refusal = f"{disk_id} {reason}"
            self._refused.append(refusal)
            raise CloudError("PolicyRefused", f"not deleted: {refusal}")
        return self._cloud.delete_disk(disk_id)

    def environment(self) -> dict[str, Any]:
        """The cloud's state, and the deletes that were refused."""
        return {**self._cloud.environment(), "refused": list(self._refused)}

    def _live(self, disk_id: str) -> Disk:
        return Disk.model_validate(self._cloud.get_disk(disk_id))

    def _is_free(self, name: str) -> bool:
        """No snapshot has this name yet. One that does may hold older data."""
        try:
            self._cloud.get_snapshot(name)
        except CloudError as exc:
            if exc.code == "NotFound":
                return True
            raise
        return False

    def _backed_up(self, disk: Disk) -> bool:
        for name, source in self._sources.items():
            if source != disk:  # another disk, or changed since
                continue
            try:
                snapshot = self._cloud.get_snapshot(name)
            except CloudError as exc:
                if exc.code == "NotFound":  # the request never arrived
                    continue
                raise
            if snapshot["disk_id"] == disk.id and snapshot["status"] == "completed":
                return True
        return False
