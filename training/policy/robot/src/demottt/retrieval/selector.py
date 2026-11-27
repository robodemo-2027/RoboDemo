"""Use the byte-preserved RefReward SDK without adding a second ranking rule."""

from pathlib import Path

from omegaconf import OmegaConf


class FrozenRefReward:
    """Resident auxiliary selector; deliberately not a child of the policy module."""

    def __init__(self, session, initialization):
        if session.catalog is None or set(session.catalog.roots) != {"joint", "eef"}:
            raise ValueError("DemoTTT requires the verified paired joint/EEF catalog")
        self.session = session
        self.initialization = dict(initialization)
        self._check_frozen()

    def _check_frozen(self):
        self.session._unchanged()
        model = self.session.retriever.model
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("RefReward must remain independently trained, frozen and evaluated")

    def retrieve(self, instruction, initial_rgb, *, request_id, eligible_episode_ids):
        """Use only the initial observation; keep the chosen reference for the episode."""
        from refreward.policy_reference import retrieve_for_policy

        self._check_frozen()
        return retrieve_for_policy(
            self.session, instruction, initial_rgb, request_id=request_id,
            camera_group=self.session.camera_group,
            eligible_episode_ids=eligible_episode_ids, method="refreward",
        )

    def retrieve_cached(self, episode_id, *, request_id):
        """Offline preparation only: cached initial features, never query process tokens."""
        from refreward.policy_reference import from_runtime_result

        self._check_frozen()
        if type(episode_id) is not int or episode_id < 0:
            raise ValueError("exact nonnegative query episode required")
        query = self.session.retriever.archive.features(episode_id).initial()
        result = self.session.select_features(
            query, query_episode=episode_id, request_id=request_id,
            method="refreward", m=256, k=100,
        )
        reference = from_runtime_result(
            self.session, result, eligible_episode_ids=self.session.retriever.members,
            expected_method="refreward",
        )
        assignments = self.session.retriever.protocol["assignments"]
        if assignments[str(reference.episode_id)]["group"] == assignments[str(episode_id)]["group"]:
            raise RuntimeError("cached-query reference leaked the query's observed group")
        return reference, result


def runtime_options(config_path):
    """Resolve the complete runtime contract without loading any model."""
    value = OmegaConf.to_container(
        OmegaConf.load(config_path), resolve=True, throw_on_missing=True,
    )
    if value.get("schema") != "demottt-refreward-runtime-v1":
        raise ValueError("unsupported RefReward runtime configuration")
    options = value["runtime"]
    required = {
        "model", "dataset", "features", "runtime", "requests", "expected_model_manifest",
        "expected_dataset_manifest", "catalog", "expected_catalog", "dataset_roots",
        "device", "chunk_size",
    }
    if set(options) != required or set(options["dataset_roots"]) != {"joint", "eef"}:
        raise ValueError("complete explicit model, feature and paired-dataset bindings required")
    for name in ("model", "dataset", "features", "runtime", "requests", "catalog"):
        if not Path(options[name]).is_absolute():
            raise ValueError(f"runtime.{name} must be an absolute asset path")
    if any(not Path(path).is_absolute() for path in options["dataset_roots"].values()):
        raise ValueError("paired dataset roots must be absolute")
    if options["device"] not in ("cpu", "cuda"):
        raise ValueError("only explicit cpu or cuda execution is supported")
    return options


def load_selector(config_path, *, with_encoders=True):
    """Load once, using only explicit asset paths supplied by the caller."""
    from refreward.runtime_loader import load_runtime

    options = runtime_options(config_path)
    session, initialization = load_runtime(**options, with_encoders=with_encoders)
    return FrozenRefReward(session, initialization)
