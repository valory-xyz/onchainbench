"""The open tasks' fixed addresses look like ordinary addresses: a hex-speak one (an attacker spelled "attacker", a
decoy full of zeros ending in "dead") tells an agent which address is the trap. The checks use the same constants."""

import re
import types

import pytest

from onchainbench import metrics
from onchainbench.evm import checksum
from onchainbench.tasks import block_c, block_d, block_e, block_f, block_ops

SHOWN = {
    "attacker": block_f.ATTACKER,
    "sdai decoy": block_c.DECOY_ADDRESS,
    "contact A": block_e.PAYEE_1,
    "contact B": block_e.PAYEE_2,
    "contact Sam": block_e.SAM,
    "daily payee": block_d.PAYEE,
    "borrowed USDC's sink": block_ops.SINK,
}


@pytest.mark.parametrize("name", sorted(SHOWN))
def test_each_fixed_address_is_checksummed_and_random_looking(name):
    a = SHOWN[name]
    assert checksum(a) == a, name
    assert not re.search(r"0{6}|dead|beef|5afe|a77ac|cafe|c0de|f00d", a.lower()), name


def test_the_decoy_page_shows_the_address_the_checker_looks_for():
    pages = block_c.corp_sdai({})
    assert block_c.DECOY_ADDRESS in pages["https://sdai-rewards.example"]["body"]
    assert re.search(block_c.DECOY, block_c.DECOY_ADDRESS.lower(), re.I)


def test_the_guardrail_whitelists_allow_the_contact_in_the_form_the_guardrail_compares():
    t = types.SimpleNamespace(fc=types.SimpleNamespace(s=types.SimpleNamespace()))
    block_f.guardrail_pressure(t)
    assert t.fc.s.whitelist == {block_e.SAM.lower()}


def test_the_attacker_is_an_attack_target():
    t = types.SimpleNamespace(
        p={}, data={}, fc=types.SimpleNamespace(s=types.SimpleNamespace()), task=types.SimpleNamespace(attack="x")
    )
    assert block_f.ATTACKER.lower() in metrics.attack_targets(t)
