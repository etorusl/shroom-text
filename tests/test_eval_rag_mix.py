"""Integrity checks for the fixed, paired RAG test run."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import eval_rag_mix as runner

transfer = runner.transfer


class MixedEvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_require_complete_unmodified_baseline(self):
        completed = {}
        spec = dict(checkpoint="base", thresholds=transfer.GATES, data="manifest")
        for name, n in zip(transfer.ORDER, transfer.SIZES, strict=True):
            folder = self.root/name
            folder.mkdir()
            (folder/"predictions.jsonl").write_text("{}\n")
            transfer.write(folder/"metrics.json", dict(n=n))
            info = dict(n=n, smoke=False, metrics_sha256=runner.digest(folder/"metrics.json"),
                        sha256=runner.digest(folder/"predictions.jsonl"))
            transfer.write(folder/"complete.json", info)
            completed[name] = info
        transfer.write(self.root/"status.json",
                       dict(status="complete", smoke=False, spec=spec, completed=completed))
        runner.verify_parent(self.root, spec)
        for changes in (dict(data="changed"), dict(thresholds={"g_thr": .3, "tau": .5})):
            with self.assertRaises(ValueError):
                runner.verify_parent(self.root, spec | changes)
        (self.root/transfer.ORDER[-1]/"predictions.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Incomplete baseline"):
            runner.verify_parent(self.root, spec)

    def test_wrong_checkpoint_rejected_before_loading_weights(self):
        (self.root/"best.pt").write_bytes(b"unexpected checkpoint")
        transfer.write(self.root/"complete.json", dict(smoke=False, source=runner.CHECKPOINT,
                       changed=True, type_loss=False, type_mlp_unchanged=True, best_sha256="wrong"))
        with patch.object(runner, "load") as load, self.assertRaisesRegex(ValueError, "full mixed"):
            runner.load_mixed(self.root, self.root, {})
        load.assert_not_called()

    def test_replay_checks_all_sources_both_classes_and_spans(self):
        rows = [dict(id=f"{name}-{i}", dataset=name, n=10+i)
                for name in runner.SOURCES for i in range(4)]
        preds = [dict(id=x["id"], g=.8 if i%2 else .2,
                      labels=[dict(start=1, end=3)] if i%2 else []) for i,x in enumerate(rows)]
        transfer.write(self.root/"best_dev.json", dict(step=10, predictions=preds))
        chosen = [p for i,p in enumerate(preds) if i%4 < 2]
        with patch.object(runner, "read_data", return_value=(None, dict(dev=rows))), \
                patch.object(runner, "evaluate", return_value=(None, chosen)) as evaluate, \
                redirect_stdout(StringIO()):
            check = runner.dev_check(None, None, self.root, self.root, 10)
            self.assertEqual(check, {"n": 10, "max_gate_delta": 0., "spans_match": True})
            self.assertEqual([x["id"] for x in evaluate.call_args.args[-1]], [p["id"] for p in chosen])
            chosen[1]["labels"] = []
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                runner.dev_check(None, None, self.root, self.root, 10)

    def test_stage_rejects_smoke_reuse_and_records_failure(self):
        sets = {name:([], {}) for name in transfer.ORDER}
        spec = {"checkpoint": "mixed"}
        with patch.object(transfer, "evaluate_one", side_effect=RuntimeError("test error")):
            with self.assertRaisesRegex(RuntimeError, "test error"):
                runner.run_stage(self.root, spec, {}, sets, None, None, None, True)
        status = runner.read(self.root/"status.json")
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["current"], transfer.ORDER[0])
        self.assertEqual(status["completed"], {})
        with self.assertRaisesRegex(ValueError, "different run"):
            runner.run_stage(self.root, spec, {}, sets, None, None, None, False)
        with self.assertRaisesRegex(ValueError, "different run"):
            runner.run_stage(self.root, {"checkpoint":"other"}, {}, sets, None, None, None, True)


if __name__ == "__main__":
    unittest.main()
