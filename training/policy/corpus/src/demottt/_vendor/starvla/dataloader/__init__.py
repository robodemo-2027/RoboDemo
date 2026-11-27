"""Explicit dataset factories; benchmark protocols are never interchanged."""


def build_dataloader(cfg, dataset_py="demottt_robodojo"):
    if dataset_py == "demottt_imitationgame":
        from demottt.data.imitationgame import build_imitationgame_dataloader
        return build_imitationgame_dataloader(cfg)
    if dataset_py != "demottt_robodojo":
        raise ValueError(f"Unsupported DemoTTT dataset: {dataset_py!r}")
    from demottt.data.robodojo import build_demottt_dataloader
    return build_demottt_dataloader(cfg)
