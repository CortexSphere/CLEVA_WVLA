import os
import json
import time

class BenchmarkLogger:
    def __init__(self, save_dir="results"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.report_path = os.path.join(self.save_dir, f"evaluation_report_{int(time.time())}.json")
        self.results = []

    def log_trial(self, trial_info, success: bool, steps: int):
        record = {
            **trial_info,
            "success": success,
            "steps_taken": steps,
            "timestamp": time.time()
        }
        self.results.append(record)
        self._save_to_json()

    def _save_to_json(self):
        """将评估结果（成功率、按任务分类的统计信息）导出为 JSON 报告"""
        summary = {}
        total_trials = len(self.results)
        total_success = sum(1 for r in self.results if r["success"])
        
        for r in self.results:
            cat = r["category"]
            if cat not in summary:
                summary[cat] = {"trials": 0, "successes": 0}
            summary[cat]["trials"] += 1
            if r["success"]:
                summary[cat]["successes"] += 1

        report = {
            "overall_success_rate": total_success / total_trials if total_trials > 0 else 0,
            "category_summary": {k: v["successes"]/v["trials"] for k, v in summary.items()},
            "raw_trials": self.results
        }
        
        with open(self.report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4)
        print(f"\n[Logger] Saved evaluation report to {self.report_path}")