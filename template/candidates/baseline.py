"""Starting baseline harness for the Meta-Harness template.

Replace `Harness.predict` with your domain's starting harness logic.
"""


class Harness:
    def predict(self, task: dict) -> str:
        text = task["text"].lower()
        if "invoice" in text or "refund" in text:
            return "billing"
        return "general"
