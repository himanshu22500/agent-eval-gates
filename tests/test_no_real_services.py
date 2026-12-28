"""The suite's own safety net: a test that forgets to fake AWS finds no login."""

from __future__ import annotations

import os

import pytest


def test_no_aws_login_is_left_for_a_test_to_find():
    names = {n for n in os.environ if n.startswith("AWS_")}
    assert names == {
        "AWS_CONFIG_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_EC2_METADATA_DISABLED",
    }
    boto3 = pytest.importorskip("boto3")
    session = boto3.Session()
    assert session.available_profiles == []
    assert session.get_credentials() is None
