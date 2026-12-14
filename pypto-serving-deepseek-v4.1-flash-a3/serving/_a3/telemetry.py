# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Sample allocated-device HBM without treating scheduler reservations as usage."""

import json
from pathlib import Path
import re
import subprocess
import threading
import time


def parse_hbm(text, devices):
    result = {}
    for line in text.splitlines():
        # npu-smi's second chip row: Chip, Phy-ID | Bus-ID | ... HBM used / total.
        match = re.match(r"^\|\s*\d+\s+(\d+)\s*\|\s*[0-9A-Fa-f]+:", line)
        if match and int(match[1]) in devices:
            quantities = re.findall(r"(\d+)\s*/\s*(\d+)", line)
            if quantities:
                used, total = map(int, quantities[-1])
                result[int(match[1])] = dict(used_bytes=used * 2**20, total_bytes=total * 2**20)
    if set(result) != set(devices):
        raise ValueError("npu-smi output did not cover every allocated physical ID")
    return result


class HBMSampler:
    """Device-wide measurements include the pre-existing baseline and other owners."""

    def __init__(self, devices, directory):
        self.devices = tuple(devices)
        self.path = Path(directory) / "hbm-samples.jsonl"
        self.baseline, self.peak, self.error = {}, {}, None
        self.stop = threading.Event()
        self.sample()
        self.thread = threading.Thread(target=self._loop, name="a3-hbm-sampler", daemon=True)
        self.thread.start()

    def sample(self):
        try:
            text = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
            rows = parse_hbm(text, self.devices)
            if not self.baseline:
                self.baseline = rows
            for device, values in rows.items():
                self.peak[device] = max(self.peak.get(device, 0), values["used_bytes"])
            row = dict(unix_seconds=time.time(), devices=rows)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.error = str(error)
            row = dict(unix_seconds=time.time(), error=self.error)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def _loop(self):
        while not self.stop.wait(10):
            self.sample()

    def summary(self):
        return dict(scope="Device-wide sampled HBM, including baseline; not process allocation accounting",
                    interval_seconds=10, baseline=self.baseline, peak_bytes=self.peak, error=self.error)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=12)
        self.sample()
        self.path.with_name("hbm-summary.json").write_text(json.dumps(self.summary(), indent=2) + "\n")
