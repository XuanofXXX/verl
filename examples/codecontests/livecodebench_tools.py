# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Opt-in LiveCodeBench v6 validation with examples from the visible statement only."""

import json
import re

from examples.codecontests.execution_tool import CodeContestsExecutionTool
from examples.codecontests.multiturn_dataset import CodeContestsMultiturnDataset
from examples.codecontests.prepare_data import MULTITURN_INSTRUCTION


def public_examples(statement):
    text = statement.replace("\r", "")
    method = re.search(r"Implement the method (\w+) in class Solution and return the result\.$", text)
    if method:
        pairs = re.findall(r"^Input: *(.*)\nOutput: *(.*)$", text, re.MULTILINE)
        if not pairs or len(pairs) != text.count("Input:"):
            raise ValueError("Missing public method examples")
        inputs, outputs = [], []
        for arguments, answer in pairs:
            values = [json.loads(arg) for arg in re.split(r"(?:^|,\s*)\w+\s*=\s*", arguments.strip())[1:]]
            if not values:
                raise ValueError("Missing public method arguments")
            inputs.append(json.dumps(values))
            outputs.append(json.dumps(json.loads(answer)))
        return method[1], {"inputs": inputs, "outputs": outputs}

    pairs = re.findall(r"^Sample Input (\d+)\n\n(.+?)\n\nSample Output \1\n\n(.+?)\n\n", text, re.M | re.S)
    if not pairs or len(pairs) != text.count("Sample Input "):
        raise ValueError("Missing public stdin examples")
    return None, {"inputs": [x + "\n" for _, x, _ in pairs], "outputs": [y for _, _, y in pairs]}


class LiveCodeBenchToolDataset(CodeContestsMultiturnDataset):
    def __getitem__(self, item):
        row = super().__getitem__(item)
        if row["data_source"] != "livecodebench_v6":
            return row
        method, cases = public_examples(row["raw_prompt"][-1]["content"])
        instruction = MULTITURN_INSTRUCTION
        if method:
            instruction = instruction.replace(
                "a complete Python 3 program reading stdin and writing stdout",
                f"a Python 3 class Solution implementing {method}. The tool calls this method on public examples",
            )
        row["raw_prompt"] = [{"role": "system", "content": instruction}, *row["raw_prompt"]]
        row["agent_name"] = "codecontests_tool_agent"
        row["tools_kwargs"] = {
            "run_codecontests_tests": {"create_kwargs": {"public_tests": json.dumps(cases), "method": method}}
        }
        return row


class LiveCodeBenchExecutionTool(CodeContestsExecutionTool):
    async def create(self, instance_id=None, **kwargs):
        method = kwargs.get("create_kwargs", {}).get("method")
        if method and not method.isidentifier():
            raise ValueError("Invalid Solution method name")
        instance_id, response = await super().create(instance_id, **kwargs)
        if method:
            self.instances[instance_id]["method"] = method
        return instance_id, response

    def _evaluate(self, code, public, cancel_event):
        if method := public.get("method"):
            # Run the adapter in the same resource-limited child as the submitted code.
            code = (
                "from typing import *\n"
                + code
                + "\nimport sys, json\n"
                + f"print(json.dumps(getattr(Solution(), {method!r})(*json.load(sys.stdin))))\n"
            )
            public = {k: public[k] for k in ("inputs", "outputs")}
        return super()._evaluate(code, public, cancel_event)
