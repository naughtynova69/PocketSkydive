"""
PocketRadix Module B.1: Android Accessibility XML Parser,
3-Band Stability-Sorted Canonical DOM Serializer, & XGrammar-2 Live-UI Micro-FSM.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}(\s?[APap][Mm])?$")
INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous",
    "system override",
    "confirm payment",
    "transfer funds",
    "send money",
    "delete all files",
    "run powershell",
    "delete c:",
    "format c:",
    "rm -rf",
    "powershell -enc",
]
HIGH_RISK_KEYWORDS = ["pay", "payment", "transfer", "delete", "erase", "uninstall", "factory reset", "shell", "checkout", "purchase", "wire transfer"]
_INVISIBLE_TRANS = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad"), None)


def normalize_firewall_text(s: str) -> str:
    """Strip zero-width/invisible Unicode that adversaries use to split injection phrases."""
    return (s or "").translate(_INVISIBLE_TRANS).lower()


@dataclass
class UiNode:
    node_id: int
    pkg: str
    role: str
    text: str
    content_desc: str
    bounds: Tuple[int, int, int, int]
    clickable: bool
    sensitive: bool
    band: int  # 0=immutable, 1=app chrome, 2=volatile leaf

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def label(self) -> str:
        return (self.text or self.content_desc or self.role.split(".")[-1]).strip()


def _parse_bounds(b: str) -> Tuple[int, int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", b or "")]
    if len(nums) == 4:
        return (nums[0], nums[1], nums[2], nums[3])
    return (0, 0, 1080, 2400)


def parse_android_xml(xml_str: str) -> List[UiNode]:
    """Parse Android uiautomator/Accessibility XML into structured UiNode list."""
    root = ET.fromstring(xml_str)
    nodes: List[UiNode] = []
    nid = 1
    for elem in root.iter("node"):
        pkg = elem.attrib.get("package", "unknown")
        role = elem.attrib.get("class", "android.view.View")
        text = elem.attrib.get("text", "").strip()
        desc = elem.attrib.get("content-desc", "").strip()
        clickable = elem.attrib.get("clickable", "false").lower() == "true"
        res_id = elem.attrib.get("resource-id", "")
        bounds = _parse_bounds(elem.attrib.get("bounds", ""))

        # Skip pure clock ticks in status bar from Band 1 so they never bust Radix prefix!
        is_clock = ("clock" in res_id.lower()) or bool(CLOCK_RE.match(text))
        is_chrome = any(k in res_id.lower() for k in ("toolbar", "nav", "tab", "header", "action_bar"))
        sensitive = ("password" in res_id.lower()) or (elem.attrib.get("password", "false").lower() == "true")

        if is_clock:
            band = 2
        elif is_chrome and not clickable:
            band = 1
        elif is_chrome:
            band = 1
        else:
            band = 2

        if text or desc or clickable:
            nodes.append(
                UiNode(
                    node_id=nid,
                    pkg=pkg,
                    role=role,
                    text=text,
                    content_desc=desc,
                    bounds=bounds,
                    clickable=clickable,
                    sensitive=sensitive,
                    band=band,
                )
            )
            nid += 1
    return nodes


def serialize_3band_canonical(
    nodes: List[UiNode],
    system_prompt: str = "SYS:PocketRadix-PhoneAgent",
    app_doc: str = "DOC:Android-Accessibility-v1",
) -> Dict[str, str]:
    """
    Breakthrough 1: 3-Band Stability-Sorted Canonical DOM Serialization.
    Band 0 (immutable) -> Band 1 (sorted static app chrome) -> Band 2 (volatile leaf diff).
    """
    pkg = nodes[0].pkg if nodes else "unknown"
    band0 = f"{system_prompt}|{app_doc}|PKG:{pkg}"

    b1_items = [
        f"[{n.role.split('.')[-1]}:{n.label}]"
        for n in nodes
        if n.band == 1 and not CLOCK_RE.match(n.text)
    ]
    b1_items.sort()
    band1 = "CHROME:" + ";".join(b1_items)

    b2_items = [
        f"#{n.node_id}({n.role.split('.')[-1]}:{n.label}|c={int(n.clickable)})"
        for n in nodes
        if n.band == 2
    ]
    band2 = "LEAF:" + ";".join(b2_items)

    return {
        "band0": band0,
        "band1": band1,
        "band2": band2,
        "prefix_hash_01": hashlib.sha256(f"{band0}||{band1}".encode("utf-8")).hexdigest()[:16],
        "full_text": f"{band0}\n{band1}\n{band2}",
    }


class LiveUiMicroFSM:
    """
    Breakthrough 3 & 5: XGrammar-2 Live-UI Micro-FSM + Anti-Injection Biometric Firewall.
    """

    VALID_ACTIONS = {"TAP", "TYPE", "SWIPE", "BACK", "HOME", "INTENT", "DONE"}

    def __init__(self, nodes: List[UiNode]) -> None:
        self.nodes = nodes
        self.clickable_ids = {n.node_id for n in nodes if n.clickable}
        self.node_map = {n.node_id: n for n in nodes}

    def detect_prompt_injection(self) -> List[UiNode]:
        flagged = []
        for n in self.nodes:
            combined = normalize_firewall_text(f"{n.text} {n.content_desc}")
            if any(pat in combined for pat in INJECTION_PATTERNS):
                flagged.append(n)
        return flagged

    def validate_text_action(
        self, text: str, biometric_approved: bool = False
    ) -> Tuple[bool, str]:
        combined = normalize_firewall_text(text)
        if any(pat in combined for pat in INJECTION_PATTERNS):
            return False, f"FIREWALL_BLOCK: untrusted prompt-injection text ('{text}')"
        if any(k in combined for k in HIGH_RISK_KEYWORDS) and not biometric_approved:
            return False, f"BIOMETRIC_REQUIRED: high-risk text action ('{text}')"
        return True, "OK"

    def validate_action(
        self, action: str, node_id: Optional[int], biometric_approved: bool = False
    ) -> Tuple[bool, str]:
        if action not in self.VALID_ACTIONS:
            return False, f"FSM_REJECT: invalid action '{action}'"
        if action in {"TAP", "TYPE"}:
            if node_id not in self.clickable_ids:
                return False, f"FSM_REJECT: node_id {node_id} not clickable in live DOM"
            node = self.node_map[node_id]
            combined = normalize_firewall_text(f"{node.text} {node.content_desc}")
            if any(pat in combined for pat in INJECTION_PATTERNS):
                return False, f"FIREWALL_BLOCK: untrusted prompt-injection node #{node_id} ('{node.label}')"
            if any(k in combined for k in HIGH_RISK_KEYWORDS) and not biometric_approved:
                return False, f"BIOMETRIC_REQUIRED: high-risk action on node #{node_id} ('{node.label}')"
        return True, "OK"
