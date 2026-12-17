"""The caller delegates only to the reviewed host delivery job."""

import hashlib
import re
import unittest
from pathlib import Path


class HostBindingsTest(unittest.TestCase):
    def test_exact_owner_dispatch_and_reviewed_job(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/host-bindings.yml"
        caller = workflow.read_text()
        job = "tsilva/.github/.github/workflows/gradlab-host.yml@"
        pins = re.findall(re.escape(job) + r"([a-f0-9]{40})$", caller, re.MULTILINE)
        self.assertEqual(pins, ["5d9ae070b72e6bd4fa343ad1e0c3b68d33e68ee4"])
        # The shared job checks this same contract, including all permissions.
        normalized = caller.replace(job + pins[0], job + "PIN")
        self.assertEqual(
            hashlib.sha256(normalized.encode()).hexdigest(),
            "c854b46a7febe9b07cac7b8aedae50c1b86bb7d41cab39ca3a15eb3008a0bdd9",
        )


if __name__ == "__main__":
    unittest.main()
