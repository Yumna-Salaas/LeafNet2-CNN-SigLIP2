"""Frozen-feature classifier comparisons for the selected LeafNet2 encoders."""

import copy
import hashlib
import json
import math
import platform
import time
import types
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.nn import functional as F


FORMAT = "leafnet2_frozen_head_v1"
METHODS = ("taskres", "linear_text", "linear_random", "linear_text_anchor")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_identity(code):
    def item(value):
        if isinstance(value, types.CodeType):
            return code_identity(value)
        if isinstance(value, tuple):
            return [item(x) for x in value]
        if isinstance(value, frozenset):
            return sorted([item(x) for x in value], key=lambda x: json.dumps(x, sort_keys=True))
        return repr(value)
    return {"bytecode": code.co_code.hex(), "constants": [item(x) for x in code.co_consts],
            "names": code.co_names, "variables": code.co_varnames,
            "arguments": code.co_argcount, "keyword_arguments": code.co_kwonlyargcount}


def callable_identity(value):
    if isinstance(value, type):
        return {name: code_identity(method.__code__) for name, method in value.__dict__.items()
                if hasattr(method, "__code__")}
    value = getattr(value, "__wrapped__", value)
    return code_identity(value.__code__)


def cpu_state(model):
    return {name: value.detach().clone().cpu() for name, value in model.state_dict().items()}


class FrozenFeatureHead(nn.Module):
    def __init__(self, prototypes, logit_scale, method, alpha=0.5):
        super().__init__()
        if method not in METHODS or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Unknown classifier or residual scale.")
        self.method, self.alpha = method, float(alpha)
        self.register_buffer("prototypes", prototypes.detach().clone().float())
        self.register_buffer("logit_scale", logit_scale.detach().clone().reshape(()).float())
        initial = self.prototypes * self.scale()
        self.register_buffer("initial_weight", initial.detach().clone())
        if method == "taskres":
            self.residual = nn.Parameter(torch.zeros_like(self.prototypes))
        else:
            self.weight = nn.Parameter(initial.detach().clone())
            self.bias = nn.Parameter(torch.zeros(len(prototypes), dtype=torch.float32,
                                                 device=prototypes.device))
            if method == "linear_random":
                bound = 1 / math.sqrt(prototypes.shape[1])
                nn.init.uniform_(self.weight, -bound, bound)
                nn.init.uniform_(self.bias, -bound, bound)

    def scale(self):
        return self.logit_scale.clamp(-5, math.log(100)).exp()

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            values = F.normalize(features.float(), dim=-1)
            if self.method == "taskres":
                weights = F.normalize(self.prototypes + self.alpha * self.residual, dim=-1)
                return self.scale() * (values @ weights.T)
            return F.linear(values, self.weight, self.bias)

    def anchor_penalty(self, coefficient):
        if coefficient == 0:
            return self.prototypes.new_zeros(())
        if self.method != "linear_text_anchor":
            raise ValueError("An anchor penalty is only defined for the anchored linear head.")
        return coefficient * (self.weight - self.initial_weight).square().sum() / (2 * len(self.prototypes))

    def folded(self):
        if self.method == "taskres":
            weight = self.scale() * F.normalize(self.prototypes + self.alpha * self.residual, dim=-1)
            bias = weight.new_zeros(len(weight))
        else:
            weight, bias = self.weight, self.bias
        return weight.detach().clone().cpu(), bias.detach().clone().cpu()


class FrozenImageClassifier(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent, self.head = parent.requires_grad_(False).eval(), head

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def forward(self, pixels):
        features = self.parent.backbone(pixel_values=pixels, return_dict=True).pooler_output
        return self.head(features)


class FrozenHeadStudy:
    REQUIRED = (
        "file_sha", "atomic_json", "persistent_json", "ensure_protocol", "read_remote_json",
        "checked_artifact", "artifact_record", "sync_file", "sync_energy_history", "energy_total",
        "combined_attempt_energy", "measured", "check_space", "tensor_sha", "seed_training",
        "class_weights", "prediction_metrics", "assignment_digest", "load_taskres_features",
        "verify_parent_assets", "reconstruct_parent", "prepare_pretrained_source", "LeafImages",
        "EpochBatches", "rng_state", "restore_rng", "sealed_torch_save", "recovery_manifest",
        "prune_local_recovery", "publish_recovery", "prune_best", "drive_path", "progress", "source_spec",
        "checked_part", "validate_knowledge_bank", "MountedStore", "copy_verified",
        "load_trainable_state", "load_pretrained_vision", "Siglip2KnowledgeClassifier",
        "TextPrototypeHead", "checked_feature_part", "raw_image_bytes", "verify_pretrained_file")

    def __init__(self, context, settings, pins):
        missing = [name for name in self.REQUIRED if not callable(context.get(name))]
        if missing:
            raise ValueError("Load the notebook definitions first: " + ", ".join(missing))
        self.c = context
        self.settings, self.pins = copy.deepcopy(settings), copy.deepcopy(pins)
        self.project = Path(context["local_project"])
        self.data_dir = Path(context["data_dir"])
        self.device = torch.device(context["device"])
        self.ready = False
        self.caches, self.parents = {}, {}
        self.validate_settings()
        self.module_sha = self.c["file_sha"](Path(__file__))
        self.dependencies_sha = digest({name: callable_identity(context[name]) for name in self.REQUIRED})
        self.run = self.project / "runs/siglip2_heads" / self.settings["run_version"]
        protocol = {"format": FORMAT, "method": "frozen_head_validation_search",
            "settings": self.settings, "sources": self.pins,
            "module_sha256": self.module_sha, "notebook_dependencies_sha256": self.dependencies_sha,
            "dataset_assignment_digest": context["assignment_digest_expected"],
            "expected_counts": context["expected_counts"],
            "published_source": context["source_spec"](),
            "runtime": self.runtime(), "calibration_or_test_scored": False,
            "selection": "Common configuration across seeds, ranked by mean validation macro F1; parent is eligible.",
            "inference_energy_measured": False}
        self.c["ensure_protocol"](self.run / "protocol.json", protocol)
        self.signature = self.c["file_sha"](self.run / "protocol.json")
        self.c["sync_energy_history"](self.run)

    def runtime(self):
        return {"torch": torch.__version__, "python": platform.python_version(),
            "device": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU",
            "head_precision": "float32", "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}

    def validate_settings(self):
        s = self.settings
        if s["seeds"] != [42, 1] or set(map(int, self.pins["caches"])) != {42, 1}:
            raise ValueError("Both seeds 42 and 1 are required.")
        if not s["run_version"] or any(x not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for x in s["run_version"]):
            raise ValueError("Use a simple new experiment version.")
        for key in ("taskres_learning_rates", "linear_learning_rates"):
            if not s[key] or len(set(s[key])) != len(s[key]) or any(not math.isfinite(x) or x <= 0 for x in s[key]):
                raise ValueError("Learning-rate lists must contain distinct positive values.")
        if not 0 < s["patience"] <= s["max_epochs"] or not 0 <= s["warmup_epochs"] < s["max_epochs"]:
            raise ValueError("Invalid stopping or warmup settings.")
        if s["batch_size"] < 1 or s["validation_batch_size"] < 1 or s["checkpoint_batches"] < 1:
            raise ValueError("Batch and checkpoint intervals must be positive.")
        if s["validation_batch_size"] != 32:
            raise ValueError("Keep the original 32-image validation batches for reconstruction.")
        if not 0 <= s["label_smoothing"] < 1 or not 0 < s["class_balance_beta"] < 1:
            raise ValueError("Invalid training objective settings.")
        for key in ("alpha", "anchor_coefficient"):
            if not math.isfinite(s[key]) or s[key] <= 0:
                raise ValueError("Residual scale and anchor coefficient must be positive.")
        if s["weight_decay"] < 0 or s["min_improvement"] < 0:
            raise ValueError("Negative regularization or stopping threshold.")

    def trials(self, family=None):
        result = []
        for method in METHODS:
            if family == "taskres" and method != "taskres":
                continue
            if family == "linear" and method == "taskres":
                continue
            rates = self.settings["taskres_learning_rates"] if method == "taskres" else self.settings["linear_learning_rates"]
            for lr in rates:
                result.append({"method": method, "learning_rate": float(lr),
                    "alpha": self.settings["alpha"],
                    "anchor_coefficient": self.settings["anchor_coefficient"] if method == "linear_text_anchor" else 0.0})
        return result

    def artifact(self, path):
        return self.c["artifact_record"](self.project, Path(path))

    def checked(self, item):
        return self.c["checked_artifact"](self.project, item)

    def bootstrap(self):
        with self.c["measured"](self.run, "frozen_head_data_and_parent_verification"):
            ready = json.loads((self.data_dir / "ready.json").read_text())
            if ready["index_sha256"] != self.pins["index_sha256"]:
                raise ValueError("The selected frozen dataset index differs.")
            manifest_path = self.data_dir / "dataset_manifest.json"
            index_path = self.data_dir / "dataset_split_index.parquet"
            if self.c["file_sha"](manifest_path) != ready["dataset_manifest_sha256"] or self.c["file_sha"](index_path) != ready["index_sha256"]:
                raise ValueError("The frozen dataset manifest or index differs.")
            manifest = json.loads(manifest_path.read_text())
            if not manifest["complete"] or manifest["counts"] != self.c["expected_counts"] or manifest["index_sha256"] != ready["index_sha256"]:
                raise ValueError("The frozen dataset counts or identity differ.")
            self.index = pd.read_parquet(index_path)
            if not self.index.id.is_unique or self.index.split.value_counts().to_dict() != self.c["expected_counts"]:
                raise ValueError("Frozen image coverage differs.")
            if self.c["assignment_digest"](self.index) != self.c["assignment_digest_expected"]:
                raise ValueError("Frozen image assignments differ.")
            if self.index.groupby("image_group").split.nunique().max() != 1:
                raise ValueError("An image family crosses frozen splits.")
            self.classes = pd.read_csv(self.data_dir / "classes.csv", keep_default_na=False)
            expected = self.index[["class_id", "label", "crop", "condition"]].drop_duplicates().sort_values("class_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(self.classes, expected, check_dtype=False)
            if len(self.classes) != 173 or self.classes.class_id.tolist() != list(range(173)):
                raise ValueError("All 173 classes must remain available.")
            self.index_sha = ready["index_sha256"]
            self.train_rows = self.index.loc[self.index.split.eq("train")].reset_index(drop=True)
            self.val_rows = self.index.loc[self.index.split.eq("validation")].reset_index(drop=True)
            self.weights = self.c["class_weights"](self.train_rows.class_id, len(self.classes), self.settings["class_balance_beta"]).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=self.weights,
                label_smoothing=self.settings["label_smoothing"], reduction="sum")
            for seed in self.settings["seeds"]:
                pin = self.pins["caches"][str(seed)]
                path = self.checked({"path": pin["run_path"] + "/complete.json", "sha256": pin["complete_sha256"]})
                completed = json.loads(path.read_text())
                cache = {"run_path": pin["run_path"], "protocol_sha256": completed["protocol_sha256"],
                         "parent": completed["parent"], "seed": seed}
                parent = cache["parent"]
                if completed["status"] != "complete" or cache["protocol_sha256"] != pin["protocol_sha256"]:
                    raise ValueError("The selected feature cache differs.")
                if parent["seed"] != seed or parent["index_sha256"] != self.index_sha or parent["checkpoint"]["sha256"] != pin["parent_checkpoint_sha256"]:
                    raise ValueError("Cached features refer to another encoder, seed or split.")
                if parent["selected_epoch"] != pin["parent_epoch"] or parent["text_bank"]["sha256"] != pin["text_bank_sha256"]:
                    raise ValueError("Selected parent or text-bank identity differs.")
                if parent["classes"] != self.classes.label.tolist() or parent["class_ids"] != self.classes.class_id.tolist():
                    raise ValueError("Parent class order differs.")
                self.c["verify_parent_assets"](self.project, parent)
                bank = torch.load(self.checked(parent["text_bank"]), map_location="cpu", weights_only=False)
                parent_protocol = json.loads(self.checked(parent["protocol"]).read_text())
                manifest = dict(parent_protocol["description_bank"])
                manifest.pop("bank_file_sha256", None)
                self.c["validate_knowledge_bank"](bank, manifest, len(self.classes), 1152)
                self.check_bank(bank, parent)
                self.caches[seed], self.parents[seed] = cache, parent
                scores = self.load_scores(parent["validation_logits"])
                f1 = self.c["prediction_metrics"](scores["class_ids"], scores["predictions"], len(self.classes))["macro_f1"]
                if abs(f1 - parent["baseline_macro_f1"]) > 1e-12:
                    raise ValueError("Parent F1 differs from its saved predictions.")
            self.previous_energy = json.loads(self.checked(self.pins["previous_workflow_energy"]).read_text())
            if self.previous_energy.get("physical_colab_region_verified") is not False:
                raise ValueError("The prior energy reporting scope differs.")
            self.c["persistent_json"](self.run / "verified_sources.json", {
                "index_sha256": self.index_sha, "parents": self.parents,
                "frozen_features_reused": True, "encoder_training_started": False,
                "calibration_or_test_scored": False})
        self.ready = True
        return pd.DataFrame([{"seed": s, "parent_epoch": p["selected_epoch"],
            "parent_macro_f1": p["baseline_macro_f1"], "trials": len(self.trials())}
            for s, p in self.parents.items()])

    def check_bank(self, bank, parent):
        p = bank["prototypes"]
        if p.dtype != torch.float32 or p.shape != (len(self.classes), 1152) or not torch.isfinite(p).all():
            raise ValueError("Text prototypes have unexpected content.")
        if not torch.allclose(p.norm(dim=-1), torch.ones(len(p)), atol=1e-5):
            raise ValueError("Text prototypes are not unit vectors.")
        if self.c["tensor_sha"](p) != parent["prototypes_sha256"]:
            raise ValueError("The prototype checksum differs.")

    def load_scores(self, item):
        with np.load(self.checked(item), allow_pickle=False) as z:
            if z["class_names"].tolist() != self.classes.label.tolist():
                raise ValueError("Prediction class order differs.")
            ids, labels, logits = z["image_ids"], z["class_ids"], z["logits"]
        if len(np.unique(ids)) != len(self.val_rows) or set(ids.tolist()) != set(self.val_rows.id.tolist()):
            raise ValueError("Prediction image coverage differs.")
        positions = {int(v): k for k, v in enumerate(ids)}
        order = [positions[int(v)] for v in self.val_rows.id]
        labels, logits = labels[order], logits[order]
        if logits.shape != (len(self.val_rows), len(self.classes)) or not np.isfinite(logits).all():
            raise ValueError("Validation scores have unexpected dimensions or values.")
        if not np.array_equal(labels, self.val_rows.class_id.to_numpy()):
            raise ValueError("Prediction targets differ from the frozen index.")
        return {"image_ids": self.val_rows.id.to_numpy(), "class_ids": labels,
                "logits": logits, "predictions": logits.argmax(1)}

    def make_head(self, trial, seed):
        self.c["seed_training"](seed)
        bank = torch.load(self.checked(self.parents[seed]["text_bank"]), map_location="cpu", weights_only=False)
        head = FrozenFeatureHead(bank["prototypes"], torch.tensor(self.parents[seed]["frozen_logit_scale"]),
                                 trial["method"], trial["alpha"]).to(self.device)
        expected = len(self.classes) * head.prototypes.shape[1]
        if trial["method"] != "taskres":
            expected += len(self.classes)
        if sum(p.numel() for p in head.parameters() if p.requires_grad) != expected:
            raise ValueError("Unexpected trainable parameter count.")
        return head

    def preflight(self):
        if not self.ready:
            raise ValueError("Verify the cached sources first.")
        records = []
        with self.c["measured"](self.run, "classifier_gradient_and_parent_preflight"):
            for seed in self.settings["seeds"]:
                features = torch.randn(12, 1152, device=self.device)
                for method in METHODS:
                    trial = dict(method=method, alpha=self.settings["alpha"],
                                 anchor_coefficient=self.settings["anchor_coefficient"] if method == "linear_text_anchor" else 0)
                    head = self.make_head(trial, seed)
                    frozen = {n: self.c["tensor_sha"](v) for n, v in head.named_buffers()}
                    actual = head(features)
                    expected = head.scale() * (F.normalize(features.float(), dim=-1) @ head.prototypes.T)
                    if method != "linear_random":
                        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
                        if not torch.equal(actual.argmax(1), expected.argmax(1)):
                            raise ValueError("The text-initialized head changed parent predictions.")
                    loss = F.cross_entropy(actual, torch.arange(len(features), device=self.device) % len(self.classes))
                    loss = loss + head.anchor_penalty(trial["anchor_coefficient"])
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
                        raise ValueError("The classifier did not receive finite gradients.")
                    if frozen != {n: self.c["tensor_sha"](v) for n, v in head.named_buffers()}:
                        raise ValueError("A frozen classifier buffer changed.")
                    reloaded = self.make_head(trial, seed)
                    reloaded.load_state_dict(cpu_state(head), strict=True)
                    torch.testing.assert_close(reloaded(features), actual, atol=0, rtol=0)
                    weight, bias = head.folded()
                    folded = F.linear(F.normalize(features.float(), dim=-1), weight.to(self.device), bias.to(self.device))
                    torch.testing.assert_close(folded, actual, atol=3e-5, rtol=3e-5)
                    if not torch.equal(folded.argmax(1), actual.argmax(1)):
                        raise ValueError("Classifier folding changed predictions.")
                    records.append({"seed": seed, "method": method, "gradients_verified": True,
                        "trainable_parameters": sum(p.numel() for p in head.parameters()),
                        "parent_initialization_checked": method != "linear_random",
                        "save_reload_and_folding_checked": True})
                    del head, reloaded
            self.c["persistent_json"](self.run / "preflight.json", {"checks": records})
        return pd.DataFrame(records)

    def trial_config(self, trial, seed):
        return dict(trial, seed=seed, max_epochs=self.settings["max_epochs"],
            patience=self.settings["patience"], min_improvement=self.settings["min_improvement"],
            batch_size=self.settings["batch_size"], validation_batch_size=self.settings["validation_batch_size"],
            warmup_epochs=self.settings["warmup_epochs"], weight_decay=self.settings["weight_decay"],
            label_smoothing=self.settings["label_smoothing"], class_balance_beta=self.settings["class_balance_beta"],
            checkpoint_batches=self.settings["checkpoint_batches"])

    def trial_path(self, trial, seed):
        return self.run / ("seed" + str(seed)) / (trial["method"] + "_" + digest(self.trial_config(trial, seed))[:16])

    def protocol(self, trial, seed):
        return {"format": FORMAT, "config": self.trial_config(trial, seed),
            "workflow_protocol_sha256": self.signature, "parent": self.parents[seed],
            "cache": self.caches[seed], "classes": self.classes.label.tolist(),
            "index_sha256": self.index_sha, "module_sha256": self.module_sha,
            "input": "unnormalized cached features; L2 normalization inside the classifier",
            "optimizer": "AdamW, one parameter group", "scheduler": "ReduceLROnPlateau initialized with epoch-zero validation macro F1",
            "anchor_penalty": "lambda * sum((W-W0)^2)/(2*classes); bias is not anchored",
            "epoch_zero": "parent-equivalent" if trial["method"] != "linear_random" else "random initialization; parent remains eligible in workflow selection",
            "runtime": self.runtime(), "calibration_or_test_scored": False}

    def evaluate(self, head, values, health=None):
        head.eval()
        parts, numerator, denominator = [], 0.0, 0.0
        batch = self.settings["validation_batch_size"]
        with torch.inference_mode():
            for start in range(0, len(values["features"]), batch):
                if health:
                    health()
                targets = values["targets"][start:start + batch]
                logits = head(values["features"][start:start + batch])
                loss = self.criterion(logits, targets)
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise ValueError("Classifier evaluation produced a non-finite value.")
                numerator += float(loss)
                denominator += float(self.weights[targets].sum())
                parts.append(logits.cpu().numpy())
        scores = np.concatenate(parts)
        labels = values["targets"].cpu().numpy()
        metrics = self.c["prediction_metrics"](labels, scores.argmax(1), len(self.classes))
        metrics["loss"] = numerator / denominator
        return metrics, {"image_ids": values["image_ids"], "class_ids": labels,
                         "logits": scores, "predictions": scores.argmax(1)}

    def payload(self, head, config, signature, state):
        return {"format": FORMAT, "protocol_sha256": signature, "workflow_protocol_sha256": self.signature,
            "parent": self.parents[config["seed"]], "cache": self.caches[config["seed"]],
            "classes": self.classes.label.tolist(), "config": config, "head_state": cpu_state(head),
            "trainable_names": [n for n, p in head.named_parameters() if p.requires_grad],
            "state": copy.deepcopy(state)}

    def load_payload(self, head, payload, config, signature):
        if payload["format"] != FORMAT or payload["protocol_sha256"] != signature or payload["workflow_protocol_sha256"] != self.signature:
            raise ValueError("Classifier checkpoint format or experiment differs.")
        if payload["config"] != config or payload["classes"] != self.classes.label.tolist():
            raise ValueError("Classifier checkpoint settings or class order differ.")
        seed = config["seed"]
        if payload["parent"] != self.parents[seed] or payload["cache"] != self.caches[seed]:
            raise ValueError("Classifier checkpoint parent or feature cache differs.")
        if payload["trainable_names"] != [n for n, p in head.named_parameters() if p.requires_grad]:
            raise ValueError("Classifier trainable parameter names differ.")
        expected = head.state_dict()
        if set(payload["head_state"]) != set(expected):
            raise ValueError("Classifier checkpoint keys differ.")
        for name, value in payload["head_state"].items():
            if value.dtype != torch.float32 or value.shape != expected[name].shape or not torch.isfinite(value).all():
                raise ValueError("Classifier tensor content differs: " + name)
        for name, value in head.named_buffers():
            if not torch.equal(value.cpu(), payload["head_state"][name]):
                raise ValueError("A frozen prototype, scale or anchor changed: " + name)
        head.load_state_dict(payload["head_state"], strict=True)

    def save_recovery(self, run, signature, head, config, state, optimizer, scheduler, durable=False):
        folder = run / "checkpoints"
        local = self.c["recovery_manifest"](folder / "local_latest.json", signature)
        remote = self.c["recovery_manifest"](folder / "latest.json", signature)
        state["generation"] = max([state["generation"], *[r["generation"] for r in local["records"]],
                                   *[r["generation"] for r in remote["records"]]]) + 1
        payload = self.payload(head, config, signature, state)
        payload.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=self.c["rng_state"]())
        self.c["check_space"](run)
        path = folder / ("state_%06d_%s.pt" % (state["generation"], uuid.uuid4().hex[:8]))
        seal = self.c["sealed_torch_save"](path, payload, {"protocol_sha256": signature,
            "generation": state["generation"], "best_path": state["best"]["path"] if state["best"] else None})
        seal.update(size=path.stat().st_size, md5=hashlib.md5(path.read_bytes()).hexdigest())
        self.c["atomic_json"](path.with_suffix(".json"), seal)
        retained = [seal, *local["records"][:1]]
        self.c["atomic_json"](folder / "local_latest.json", {"protocol_sha256": signature, "records": retained})
        self.c["prune_local_recovery"](folder, retained)
        if durable:
            self.c["publish_recovery"](run, signature, seal)

    def recovery(self, run, signature, head, config):
        folder = run / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        manifests = [self.c["recovery_manifest"](folder / "local_latest.json", signature)]
        remote = self.c["read_remote_json"](folder / "latest.json")
        if remote is not None:
            if remote["protocol_sha256"] != signature:
                raise ValueError("Recovery belongs to another classifier experiment.")
            self.c["atomic_json"](folder / "latest.json", remote)
            manifests.append(remote)
        records = {}
        for manifest in manifests:
            for rec in manifest["records"]:
                if rec["file"] in records and records[rec["file"]]["sha256"] != rec["sha256"]:
                    raise ValueError("Local and Drive classifier recoveries conflict.")
                records[rec["file"]] = rec
        errors = []
        for rec in sorted(records.values(), key=lambda r: r["generation"], reverse=True):
            try:
                path = self.checked({"path": str((folder / rec["file"]).relative_to(self.project)), "sha256": rec["sha256"]})
                payload = torch.load(path, map_location="cpu", weights_only=False)
                self.load_payload(head, payload, config, signature)
                best = payload["state"]["best"]
                if best:
                    self.checked({"path": str((run / best["path"]).relative_to(self.project)), "sha256": best["sha256"]})
                return payload
            except (OSError, ValueError, RuntimeError, KeyError, EOFError) as exc:
                errors.append(str(exc))
        if records:
            raise RuntimeError("No valid classifier recovery was found: " + "; ".join(errors))
        return None

    def save_best(self, run, signature, head, config, state, metrics, epoch):
        path = run / "best" / ("epoch_%03d_%s.pt" % (epoch, uuid.uuid4().hex[:8]))
        payload = self.payload(head, config, signature, state)
        payload.update(epoch=epoch, metrics=metrics)
        seal = self.c["sealed_torch_save"](path, payload, {"protocol_sha256": signature, "epoch": epoch})
        self.c["sync_file"](path)
        self.c["sync_file"](path.with_suffix(".json"))
        return {"path": str(path.relative_to(run)), "sha256": seal["sha256"], "epoch": epoch}

    def step(self, head, features, targets, optimizer, coefficient):
        optimizer.zero_grad(set_to_none=True)
        logits = head(features)
        numerator = self.criterion(logits, targets)
        denominator = self.weights[targets].sum()
        penalty = head.anchor_penalty(coefficient)
        loss = numerator / denominator + penalty
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise ValueError("Classifier optimization produced a non-finite value.")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
            raise ValueError("Trainable classifier parameters have missing or invalid gradients.")
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return {"numerator": float(numerator.detach()), "denominator": float(denominator),
            "penalty": float(penalty.detach()), "correct": int(logits.detach().argmax(1).eq(targets).sum()),
            "seen": len(targets), "gradient_norm": float(norm)}

    def train_trial(self, trial, seed, values):
        config, run = self.trial_config(trial, seed), self.trial_path(trial, seed)
        self.c["ensure_protocol"](run / "protocol.json", self.protocol(trial, seed))
        signature = self.c["file_sha"](run / "protocol.json")
        self.c["sync_energy_history"](run)
        completed = self.c["read_remote_json"](run / "complete.json")
        if completed is not None:
            with self.c["measured"](run, "completed_classifier_verification"):
                if completed["protocol_sha256"] != signature:
                    raise ValueError("Completed classifier settings differ.")
                for item in completed["exports"]:
                    self.checked(item)
                self.checked(completed["checkpoint"])
            return completed
        self.c["progress"]().set_run("%s · Seed %s · LR %g" % (trial["method"], seed, trial["learning_rate"]))
        with self.c["measured"](run, "classifier_preparation"):
            head = self.make_head(trial, seed)
            frozen = {n: self.c["tensor_sha"](v) for n, v in head.named_buffers()}
            optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                patience=1, threshold=config["min_improvement"], threshold_mode="abs", min_lr=1e-8)
            state = {"epoch": 0, "phase": "zero", "next_batch": 0, "generation": 0,
                "optimizer_updates": 0, "numerator": 0.0, "denominator": 0.0, "penalty_sum": 0.0,
                "train_correct": 0, "train_seen": 0, "best_f1": -1.0, "stopping_f1": -1.0,
                "bad_epochs": 0, "best": None, "history": []}
            recovered = self.recovery(run, signature, head, config)
            if recovered is not None:
                optimizer.load_state_dict(recovered["optimizer"])
                scheduler.load_state_dict(recovered["scheduler"])
                state = recovered["state"]
                self.c["restore_rng"](recovered["rng"])
                self.c["progress"]().note("Resume epoch %s, %s, batch %s" % (state["epoch"], state["phase"], state["next_batch"]))
            else:
                self.save_recovery(run, signature, head, config, state, optimizer, scheduler, durable=True)
        safe = True
        try:
            if state["phase"] == "zero":
                with self.c["measured"](run, "epoch_000_classifier_validation") as health:
                    metrics, scores = self.evaluate(head, values["validation"], health)
                    if trial["method"] != "linear_random":
                        expected = self.load_scores(self.parents[seed]["validation_logits"])
                        if not np.allclose(scores["logits"], expected["logits"], atol=3e-5, rtol=3e-5) or not np.array_equal(scores["predictions"], expected["predictions"]):
                            raise ValueError("Epoch zero did not reproduce the selected parent.")
                    scheduler.step(metrics["macro_f1"])
                    state["best"] = self.save_best(run, signature, head, config, state, metrics, 0)
                    state["best_f1"] = state["stopping_f1"] = metrics["macro_f1"]
                    state["history"].append(dict(epoch=0, **metrics, head_lr=0.0,
                        best_macro_f1=metrics["macro_f1"], epochs_without_meaningful_improvement=0))
                    state["epoch"], state["phase"] = 1, "train"
                    self.save_recovery(run, signature, head, config, state, optimizer, scheduler, durable=True)
                    self.c["progress"]().summary(state["history"], config["patience"])
            while state["phase"] != "complete":
                epoch = state["epoch"]
                with self.c["measured"](run, "epoch_%03d_classifier_training_validation" % epoch) as health:
                    started = time.monotonic()
                    total = math.ceil(len(values["train"]["features"]) / config["batch_size"])
                    if state["phase"] == "train":
                        head.train()
                        sampler = self.c["EpochBatches"](len(values["train"]["features"]), config["batch_size"], seed, epoch, state["next_batch"])
                        self.c["progress"]().start("Epoch %s/%s · Training" % (epoch, config["max_epochs"]), total, state["next_batch"])
                        for batch_number, entries in enumerate(sampler, state["next_batch"] + 1):
                            health()
                            positions = torch.tensor([pos for _, pos in entries], device=self.device, dtype=torch.long)
                            if epoch <= config["warmup_epochs"]:
                                optimizer.param_groups[0]["lr"] = config["learning_rate"] * ((epoch - 1) * total + batch_number) / (config["warmup_epochs"] * total)
                            safe = False
                            result = self.step(head, values["train"]["features"][positions], values["train"]["targets"][positions], optimizer, config["anchor_coefficient"])
                            state["optimizer_updates"] += 1
                            state["numerator"] += result["numerator"]
                            state["denominator"] += result["denominator"]
                            state["penalty_sum"] += result["penalty"]
                            state["train_correct"] += result["correct"]
                            state["train_seen"] += result["seen"]
                            state["next_batch"] = batch_number
                            safe = True
                            self.c["progress"]().update(batch_number, state["numerator"] / state["denominator"])
                            if batch_number % config["checkpoint_batches"] == 0:
                                self.save_recovery(run, signature, head, config, state, optimizer, scheduler)
                        if state["train_seen"] != len(values["train"]["features"]):
                            raise ValueError("Classifier epoch image coverage differs.")
                        state["phase"] = "validation"
                        self.save_recovery(run, signature, head, config, state, optimizer, scheduler)
                    metrics, scores = self.evaluate(head, values["validation"], health)
                    if frozen != {n: self.c["tensor_sha"](v) for n, v in head.named_buffers()}:
                        raise ValueError("A frozen classifier prototype, scale or anchor changed.")
                    safe = False
                    if metrics["macro_f1"] > state["best_f1"]:
                        state["best"] = self.save_best(run, signature, head, config, state, metrics, epoch)
                        state["best_f1"] = metrics["macro_f1"]
                    if metrics["macro_f1"] > state["stopping_f1"] + config["min_improvement"]:
                        state["stopping_f1"], state["bad_epochs"] = metrics["macro_f1"], 0
                    else:
                        state["bad_epochs"] += 1
                    used_lr = optimizer.param_groups[0]["lr"]
                    scheduler.step(metrics["macro_f1"])
                    state["history"].append(dict(epoch=epoch, **metrics,
                        train_loss=state["numerator"] / state["denominator"],
                        train_anchor_penalty=state["penalty_sum"] / total,
                        train_accuracy=state["train_correct"] / state["train_seen"], head_lr=used_lr,
                        next_head_lr=optimizer.param_groups[0]["lr"], optimizer_updates=state["optimizer_updates"],
                        best_macro_f1=state["best_f1"], epochs_without_meaningful_improvement=state["bad_epochs"],
                        epoch_attempt_wall_seconds=time.monotonic() - started))
                    state["epoch"] += 1
                    state["phase"] = "complete" if epoch >= config["max_epochs"] or state["bad_epochs"] >= config["patience"] else "train"
                    state["next_batch"] = state["train_correct"] = state["train_seen"] = 0
                    state["numerator"] = state["denominator"] = state["penalty_sum"] = 0.0
                    self.save_recovery(run, signature, head, config, state, optimizer, scheduler, durable=True)
                    pd.DataFrame(state["history"]).to_csv(run / "history.csv", index=False)
                    self.c["sync_file"](run / "history.csv")
                    self.c["persistent_json"](run / "best.json", state["best"])
                    self.c["prune_best"](run, state)
                    safe = True
                    self.c["progress"]().summary(state["history"], config["patience"])
        except BaseException as exc:
            if safe:
                try:
                    with self.c["measured"](run, "classifier_interruption_recovery"):
                        self.save_recovery(run, signature, head, config, state, optimizer, scheduler, durable=True)
                except BaseException as error:
                    exc.add_note("Additional recovery save failed; existing checkpoints remain: " + str(error))
            raise
        with self.c["measured"](run, "selected_classifier_export") as health:
            best = state["best"]
            item = {"path": str((run / best["path"]).relative_to(self.project)), "sha256": best["sha256"]}
            selected = torch.load(self.checked(item), map_location="cpu", weights_only=False)
            self.load_payload(head, selected, config, signature)
            metrics, scores = self.evaluate(head, values["validation"], health)
            if abs(metrics["macro_f1"] - selected["metrics"]["macro_f1"]) > 1e-12:
                raise ValueError("Reloaded classifier F1 differs.")
            output = self.project / "results/siglip2_heads" / self.settings["run_version"] / run.parent.name / run.name
            output.mkdir(parents=True, exist_ok=True)
            weight, bias = head.folded()
            for start in range(0, len(values["validation"]["features"]), config["validation_batch_size"]):
                health()
                features = values["validation"]["features"][start:start + config["validation_batch_size"]]
                with torch.inference_mode():
                    expected = head(features)
                    actual = F.linear(F.normalize(features.float(), dim=-1), weight.to(self.device), bias.to(self.device))
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
                if not torch.equal(actual.argmax(1), expected.argmax(1)):
                    raise ValueError("Folding the selected classifier changed predictions.")
            self.c["sealed_torch_save"](output / "folded_classifier.pt", {
                "format": "folded_frozen_head_v1", "parent": self.parents[seed], "config": config,
                "weight": weight, "bias": bias, "feature_normalization": "l2", "classes": self.classes.label.tolist()},
                {"protocol_sha256": signature})
            np.savez_compressed(output / "validation_logits.npz", **scores, class_names=np.asarray(self.classes.label.tolist()))
            rows = self.val_rows[["id", "label", "class_id", "image_group"]].copy()
            if not np.array_equal(rows.id.to_numpy(), scores["image_ids"]) or not np.array_equal(rows.class_id.to_numpy(), scores["class_ids"]):
                raise ValueError("Selected classifier image identities differ.")
            rows["predicted_class_id"] = scores["predictions"]
            rows.to_parquet(output / "validation_predictions.parquet", index=False)
            self.c["atomic_json"](output / "metrics.json", dict(metrics, best_epoch=best["epoch"],
                parent_macro_f1=self.parents[seed]["baseline_macro_f1"], config=config, scope="validation"))
            self.c["atomic_json"](output / "classification_report.json", classification_report(scores["class_ids"], scores["predictions"],
                labels=np.arange(len(self.classes)), target_names=self.classes.label.tolist(), output_dict=True, zero_division=0))
            self.c["atomic_json"](output / "verification.json", {
                "reload_macro_f1_equal": True, "folded_predictions_equal": True,
                "frozen_buffers_unchanged": True, "parent_equivalent_epoch_zero": trial["method"] != "linear_random",
                "all_validation_image_ids_aligned": True, "full_image_reconstruction_checked": False})
            pd.DataFrame(state["history"]).to_csv(output / "history.csv", index=False)
            exports = []
            for path in sorted(output.iterdir()):
                if path.is_file():
                    self.c["sync_file"](path)
                    exports.append(self.artifact(path))
            completed = {"status": "complete", "seed": seed, "trial": trial, "run_path": str(run.relative_to(self.project)),
                "protocol_sha256": signature, "checkpoint": item, "best_epoch": best["epoch"],
                "validation_macro_f1": metrics["macro_f1"], "epochs_completed": len(state["history"]) - 1,
                "parent": self.parents[seed], "exports": exports, "calibration_or_test_scored": False}
            for export in exports:
                if self.c["file_sha"](self.c["drive_path"](self.project / export["path"])) != export["sha256"]:
                    raise ValueError("A selected classifier export failed Drive verification.")
            self.c["persistent_json"](run / "complete.json", completed)
        del head, optimizer, scheduler
        self.c["progress"]().finish("Selected classifier and validation exports verified on Drive")
        return completed

    def run_trials(self, family):
        if not self.ready:
            raise ValueError("Verify the cached sources first.")
        if family not in ("taskres", "linear"):
            raise ValueError("Use taskres or linear.")
        results = []
        for seed in self.settings["seeds"]:
            trials = self.trials(family)
            pending = [t for t in trials if self.c["read_remote_json"](self.trial_path(t, seed) / "complete.json") is None]
            values = None
            try:
                if pending:
                    with self.c["measured"](self.run, "feature_cache_loading_seed%d_%s" % (seed, family)):
                        arrays = self.c["load_taskres_features"](self.project, self.caches[seed], self.index)
                        values = {}
                        for split in ("train", "validation"):
                            rows = self.train_rows if split == "train" else self.val_rows
                            part = arrays[split]
                            if not np.array_equal(part["image_ids"], rows.id.to_numpy()) or not np.array_equal(part["class_ids"], rows.class_id.to_numpy()):
                                raise ValueError("Cached classifier features differ from frozen rows.")
                            if part["features"].dtype != np.float32 or not np.isfinite(part["features"]).all():
                                raise ValueError("Cached classifier features are invalid.")
                            values[split] = {"features": torch.from_numpy(part["features"]).to(self.device),
                                "targets": torch.from_numpy(part["class_ids"]).to(self.device), "image_ids": part["image_ids"]}
                        del arrays
                for trial in trials:
                    results.append(self.train_trial(trial, seed, values))
            finally:
                del values
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        self.energy_summary()
        return pd.DataFrame([{**r["trial"], "seed": r["seed"], "best_epoch": r["best_epoch"],
            "epochs_completed": r["epochs_completed"], "validation_macro_f1": r["validation_macro_f1"]} for r in results])

    def completed_trials(self):
        result = []
        for seed in self.settings["seeds"]:
            for trial in self.trials():
                run = self.trial_path(trial, seed)
                completed = self.c["read_remote_json"](run / "complete.json")
                if completed is None or completed["status"] != "complete":
                    raise ValueError("Finish all classifier trials before comparison: " + run.name)
                saved_protocol = self.c["read_remote_json"](run / "protocol.json")
                if saved_protocol != self.protocol(trial, seed):
                    raise ValueError("A completed classifier protocol differs.")
                self.checked({"path": str((run / "protocol.json").relative_to(self.project)),
                              "sha256": completed["protocol_sha256"]})
                self.checked(completed["checkpoint"])
                result.append(completed)
        return result

    def reference_scores(self, family, seed):
        if family == "siglip2_image_only":
            run = self.project / "runs/siglip2_baseline" / ("siglip2_so400m_image_only_seed%d_lora_v3" % seed)
        else:
            run = self.project / "runs/vision" / (family + "_seed%d_v2" % seed)
        completion = self.c["read_remote_json"](run / "complete.json")
        protocol = self.c["read_remote_json"](run / "protocol.json")
        if completion is None or protocol is None or completion["status"] != "complete":
            raise ValueError("The requested validation reference is missing: " + family)
        self.checked({"path": str((run / "protocol.json").relative_to(self.project)), "sha256": completion["protocol_sha256"]})
        if protocol["seed"] != seed or protocol["index_sha256"] != self.index_sha or protocol["classes"] != self.classes.label.tolist():
            raise ValueError("Reference seed, split or class order differs.")
        item = next(x for x in completion["exports"] if x["path"].endswith("/validation_logits.npz"))
        return self.load_scores(item)

    def compare(self):
        completed = self.completed_trials()
        output = self.project / "results/siglip2_heads" / self.settings["run_version"]
        output.mkdir(parents=True, exist_ok=True)
        rows, errors = [], []
        with self.c["measured"](self.run, "classifier_comparison_and_selection") as health:
            parent_scores, references = {}, {}
            for seed in self.settings["seeds"]:
                parent_scores[seed] = self.load_scores(self.parents[seed]["validation_logits"])
                scores = parent_scores[seed]
                metrics = self.c["prediction_metrics"](scores["class_ids"], scores["predictions"], len(self.classes))
                rows.append(dict(seed=seed, method="parent", configuration="parent", learning_rate=0.0, anchor_coefficient=0.0,
                    best_epoch=self.parents[seed]["selected_epoch"], **metrics, macro_f1_change_from_parent=0.0))
                references[seed] = {family: self.reference_scores(family, seed)
                    for family in ("mobilenet_v3_small", "efficientnet_b0", "siglip2_image_only")}
                for family, base in references[seed].items():
                    correct = base["predictions"] == base["class_ids"]
                    parent_correct = scores["predictions"] == scores["class_ids"]
                    errors.append({"seed": seed, "method": "parent", "configuration": "parent",
                        "reference": family, "reference_errors": int((~correct).sum()),
                        "errors_corrected": int((~correct & parent_correct).sum()),
                        "correct_predictions_harmed": int((correct & ~parent_correct).sum()),
                        "both_wrong": int((~correct & ~parent_correct).sum()),
                        "corrections_change_from_parent": 0, "harm_change_from_parent": 0,
                        "scope": "validation_complementarity_not_routed_performance"})
            for item in completed:
                health()
                seed, trial = item["seed"], item["trial"]
                artifact = next(x for x in item["exports"] if x["path"].endswith("/validation_logits.npz"))
                scores = self.load_scores(artifact)
                metrics = self.c["prediction_metrics"](scores["class_ids"], scores["predictions"], len(self.classes))
                if abs(metrics["macro_f1"] - item["validation_macro_f1"]) > 1e-12:
                    raise ValueError("Classifier comparison differs from exported F1.")
                configuration = digest(trial)[:16]
                rows.append(dict(seed=seed, method=trial["method"], configuration=configuration,
                    learning_rate=trial["learning_rate"], anchor_coefficient=trial["anchor_coefficient"],
                    best_epoch=item["best_epoch"], **metrics,
                    macro_f1_change_from_parent=metrics["macro_f1"] - self.parents[seed]["baseline_macro_f1"]))
                for family, base in references[seed].items():
                    correct = base["predictions"] == base["class_ids"]
                    chosen = scores["predictions"] == scores["class_ids"]
                    parent_correct = parent_scores[seed]["predictions"] == scores["class_ids"]
                    errors.append({"seed": seed, "method": trial["method"], "configuration": configuration,
                        "reference": family, "reference_errors": int((~correct).sum()),
                        "errors_corrected": int((~correct & chosen).sum()),
                        "correct_predictions_harmed": int((correct & ~chosen).sum()),
                        "both_wrong": int((~correct & ~chosen).sum()),
                        "corrections_change_from_parent": int((~correct & chosen).sum()) - int((~correct & parent_correct).sum()),
                        "harm_change_from_parent": int((correct & ~chosen).sum()) - int((correct & ~parent_correct).sum()),
                        "scope": "validation_complementarity_not_routed_performance"})
            frame = pd.DataFrame(rows)
            grouped = frame.groupby(["method", "configuration"], as_index=False).agg(
                mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"),
                seeds=("seed", "nunique"), mean_accuracy=("accuracy", "mean"))
            if not grouped.seeds.eq(2).all():
                raise ValueError("Every configuration must have both seeds.")
            grouped["parent_tie_priority"] = grouped.method.ne("parent").astype(int)
            grouped = grouped.sort_values(["mean_macro_f1", "parent_tie_priority", "configuration"], ascending=[False, True, True]).reset_index(drop=True)
            winner = grouped.iloc[0]
            chosen = {"method": winner["method"], "configuration": winner["configuration"],
                "mean_validation_macro_f1": float(winner["mean_macro_f1"]),
                "selection": "One common configuration across seeds; validation only; original parent wins exact ties.",
                "per_seed_parent_fallback": True, "seeds": {}}
            for seed in self.settings["seeds"]:
                candidate = None if winner["method"] == "parent" else next(x for x in completed
                    if x["seed"] == seed and digest(x["trial"])[:16] == winner["configuration"])
                if candidate is None or candidate["validation_macro_f1"] <= self.parents[seed]["baseline_macro_f1"]:
                    chosen["seeds"][str(seed)] = {"source": "parent", "parent": self.parents[seed],
                        "validation_macro_f1": self.parents[seed]["baseline_macro_f1"]}
                else:
                    chosen["seeds"][str(seed)] = {"source": "trained_head", "completion": candidate,
                        "validation_macro_f1": candidate["validation_macro_f1"]}
            frame.to_csv(output / "all_validation_trials.csv", index=False)
            grouped.to_csv(output / "configuration_ranking.csv", index=False)
            pd.DataFrame(errors).to_csv(output / "reference_error_comparison.csv", index=False)
            reference_rows = []
            for seed, families in references.items():
                for family, scores in families.items():
                    reference_rows.append(dict(seed=seed, method=family,
                        **self.c["prediction_metrics"](scores["class_ids"], scores["predictions"], len(self.classes))))
            pd.DataFrame(reference_rows).to_csv(output / "reference_validation_metrics.csv", index=False)
            self.c["atomic_json"](output / "selected_classifier.json", chosen)
            self.c["atomic_json"](output / "scope.json", {"selection_split": "validation", "calibration_or_test_scored": False,
                "search_trials": len(completed), "encoder_frozen": True, "image_features_reused": True,
                "linear_probe_on_knowledge_trained_encoder": True, "description_benefit_not_established": True,
                "inference_energy_measured": False})
            for path in sorted(output.iterdir()):
                if path.is_file():
                    self.c["sync_file"](path)
        self.selection = chosen
        self.energy_summary()
        return {"trials": frame, "ranking": grouped, "selection": chosen, "errors": pd.DataFrame(errors)}

    def reconstruct_images(self):
        if not self.ready:
            raise ValueError("Verify the cached sources first.")
        output = self.project / "results/siglip2_heads" / self.settings["run_version"]
        chosen = self.c["read_remote_json"](output / "selected_classifier.json")
        if chosen is None:
            raise ValueError("Run the validation comparison first.")
        checks = []
        with self.c["measured"](self.run, "selected_image_classifier_reconstruction") as health:
            count = min(64, len(self.val_rows))
            records, offset = [], 0
            manifest = json.loads((self.data_dir / "dataset_manifest.json").read_text())
            from datasets import Image as HFImage, concatenate_datasets
            for entry in (p for p in manifest["parts"] if p["split"] == "validation"):
                if offset >= count:
                    break
                health()
                folder = self.data_dir / entry["folder"]
                rows = self.val_rows.iloc[offset:offset + entry["rows"]]
                part = self.c["checked_part"](folder, rows, entry["seal_sha256"], manifest["protocol_sha256"])
                take = min(len(part), count - offset)
                records.append(part.select(range(take)).select_columns(["image", "id", "class_id"]))
                offset += take
            if offset != count:
                raise ValueError("The original validation image batches are incomplete.")
            images = concatenate_datasets(records).cast_column("image", HFImage(decode=True))
            pretrained = self.c["prepare_pretrained_source"](self.c["drive_project"])
            for seed in self.settings["seeds"]:
                health()
                choice = chosen["seeds"][str(seed)]
                parent = self.c["reconstruct_parent"](self.project, self.parents[seed], pretrained, self.device)
                model = None
                try:
                    if choice["source"] == "parent":
                        expected = self.load_scores(self.parents[seed]["validation_logits"])
                        model = parent
                    else:
                        item = choice["completion"]
                        config = self.trial_config(item["trial"], seed)
                        head = self.make_head(item["trial"], seed)
                        payload = torch.load(self.checked(item["checkpoint"]), map_location="cpu", weights_only=False)
                        self.load_payload(head, payload, config, item["protocol_sha256"])
                        model = FrozenImageClassifier(parent, head)
                        artifact = next(x for x in item["exports"] if x["path"].endswith("/validation_logits.npz"))
                        expected = self.load_scores(artifact)
                    model.requires_grad_(False).eval()
                    dataset = self.c["LeafImages"](images, seed, False)
                    loader = torch.utils.data.DataLoader(dataset, batch_size=self.settings["validation_batch_size"],
                        shuffle=False, num_workers=0, generator=torch.Generator().manual_seed(seed + 8000000))
                    parts, ids, labels = [], [], []
                    with torch.inference_mode():
                        for pixels, targets, image_ids in loader:
                            health()
                            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                                logits = model(pixels.to(self.device))
                            parts.append(logits.float().cpu().numpy())
                            ids.extend(image_ids.tolist())
                            labels.extend(targets.tolist())
                    actual = np.concatenate(parts)
                    if ids != expected["image_ids"][:count].tolist() or labels != expected["class_ids"][:count].tolist():
                        raise ValueError("Reconstructed image IDs or labels differ.")
                    if not np.allclose(actual, expected["logits"][:count], atol=3e-5, rtol=3e-5) or not np.array_equal(actual.argmax(1), expected["predictions"][:count]):
                        raise ValueError("The image classifier did not reproduce the selected cached predictions.")
                    checks.append({"seed": seed, "source": choice["source"], "image_ids": ids,
                        "predictions_equal": True, "batches": len(loader),
                        "max_absolute_logit_difference": float(np.max(np.abs(actual - expected["logits"][:count]))),
                        "scope": "first_two_original_validation_batches; not an inference benchmark"})
                finally:
                    del model, parent
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
            self.c["persistent_json"](output / "image_reconstruction.json", {"checks": checks})
        self.energy_summary()
        return pd.DataFrame(checks)

    def energy_summary(self):
        runs = [self.run]
        for seed in self.settings["seeds"]:
            for trial in self.trials():
                path = self.trial_path(trial, seed)
                if self.c["read_remote_json"](path / "protocol.json") is not None:
                    runs.append(path)
        current = self.c["combined_attempt_energy"](self.project, runs)
        previous = getattr(self, "previous_energy", None)
        if previous is None:
            previous = json.loads(self.checked(self.pins["previous_workflow_energy"]).read_text())
        if set(current["attempt_ids"]) & set(previous["attempt_ids"]):
            raise ValueError("The head search and previous workflow double-count an energy attempt.")
        result = {"head_search_incremental_energy_kwh": current["energy_kwh"],
            "previous_recorded_workflow_energy_kwh": previous["combined_recorded_energy_kwh"],
            "combined_recorded_energy_kwh": previous["combined_recorded_energy_kwh"] + current["energy_kwh"],
            "current_attempts": current, "previous_energy_artifact": self.pins["previous_workflow_energy"],
            "unknown_or_incomplete_attempts": sorted(set(current["unknown_or_incomplete_attempts"] + previous["unknown_or_incomplete_attempts"])),
            "unreadable_records": current["unreadable_records"] + previous["unreadable_records"],
            "reference_carbon_intensity_g_per_kwh": 470.783, "physical_colab_region_verified": False,
            "parent_training_and_original_feature_extraction_counted_once": True,
            "cached_feature_training_is_not_end_to_end_cascade_inference": True,
            "all_prespecified_trials_included": True,
            "scope": "Previous measured workflow plus new verification, head trials, comparison and reconstruction. Idle and installation excluded."}
        result["reference_emissions_kg"] = result["combined_recorded_energy_kwh"] * 0.470783
        output = self.project / "results/siglip2_heads" / self.settings["run_version"] / "workflow_energy.json"
        self.c["persistent_json"](output, result)
        return result
