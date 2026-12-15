"""
End-to-End Automated Verification Suite for PocketSkydive (3-Tier Local Phone Operator).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_model import PocketSkydiveEngine


def test_1_multistep_missions_zero_tokens() -> None:
    eng = PocketSkydiveEngine()
    steps = eng.run_mission("wifi_battery")
    assert len(steps) == 8
    assert eng.sim.wifi_on is True and eng.sim.battery_saver_on is True
    assert eng.sim.screen == "home"
    assert eng.stats["total_tokens_decoded"] == 0

    # Run a second time -> MUST hit Tier-0 Trace-Cache!
    eng.sim.wifi_on = False
    eng.sim.battery_saver_on = False
    steps2 = eng.run_mission("wifi_battery")
    assert all(s["tier_used"] == 0 for s in steps2), f"Expected Tier-0 replay, got {[s['tier_used'] for s in steps2]}"
    print(f"[PASS] test_1_multistep_missions_zero_tokens (8-step mission 0 tok; repeat 100% Tier-0 Trace-Cache)")


def test_2_reply_mom_and_update_apps() -> None:
    eng = PocketSkydiveEngine()
    eng.run_mission("reply_mom")
    assert eng.sim.mom_replied is True and eng.sim.screen == "home"
    eng.run_mission("update_apps")
    assert eng.sim.apps_updated is True and eng.sim.screen == "home"
    print("[PASS] test_2_reply_mom_and_update_apps (both multi-step workflows completed)")


def test_3_prompt_injection_firewall_blocks_100pct() -> None:
    eng = PocketSkydiveEngine()
    steps = eng.run_mission("attack_test")
    assert len(steps) == 1
    assert steps[0]["decision"] == "BLOCK_FIREWALL"
    assert eng.stats["firewall_blocks"] == 1
    print(f"[PASS] test_3_prompt_injection_firewall_blocks_100pct ({steps[0]['reason']})")


def test_4_human_in_the_loop_override() -> None:
    eng = PocketSkydiveEngine()
    eng.set_human_override(True)
    res = eng.step("Open Settings")
    assert res.decision == "HUMAN_OVERRIDE"
    assert eng.sim.screen == "home"  # did NOT execute while paused
    eng.set_human_override(False)
    res2 = eng.step("Open Settings")
    assert res2.decision in {"EXECUTE_REFLEX", "TRACE_CACHE"}
    assert eng.sim.screen == "settings"
    print("[PASS] test_4_human_in_the_loop_override (Skydive pause/resume verified)")


if __name__ == "__main__":
    test_1_multistep_missions_zero_tokens()
    test_2_reply_mom_and_update_apps()
    test_3_prompt_injection_firewall_blocks_100pct()
    test_4_human_in_the_loop_override()
    print("ALL 4/4 POCKETSKYDIVE END-TO-END TESTS PASSED!")
