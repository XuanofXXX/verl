"""A cache experiment must never retire somebody else's template or an active one."""

from types import SimpleNamespace

import pytest

from harbor_me2b.probe_template_cache import check_owned


@pytest.mark.parametrize(
    "owned,initial,aliases,active,message",
    [
        ({"mine"}, {"mine"}, ["probe"], [], "not created"),
        (set(), set(), ["probe"], [], "not created"),
        ({"mine"}, set(), ["other"], [], "aliases changed"),
        ({"mine"}, set(), ["probe", "shared"], [], "aliases changed"),
        ({"mine"}, set(), ["probe"], [SimpleNamespace(template_id="mine")], "active sandbox"),
    ],
)
def test_deletion_rejected_outside_exclusive_ownership(owned, initial, aliases, active, message):
    with pytest.raises(ValueError, match=message):
        check_owned("mine", "probe", owned, initial, {"mine": {"aliases": aliases}}, active)


def test_completed_owned_template_can_be_removed():
    assert check_owned(
        "mine",
        "probe",
        {"mine"},
        {"other"},
        {"mine": {"aliases": ["probe"]}},
        [SimpleNamespace(template_id="other")],
    )


def test_already_deleted_owned_template_is_idempotent():
    assert not check_owned("mine", "probe", {"mine"}, set(), {}, [])
