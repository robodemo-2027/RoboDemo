"""Select the explicitly configured dataset backend; never perform a fallback."""

from pathlib import Path


def load_reference_index(config, frame_dataset):
    data = config.datasets.vla_data
    selector = str(config.components.selector)
    if selector == "refreward":
        from .selections import load_training_selections
        return load_training_selections(
            config, eef_root=frame_dataset.single_dataset.dataset_path,
            joint_root=data.backbone_joint_dataset_path,
        )
    if selector == "legacy_initial":
        from demottt._vendor.starvla.retrieval.robodojo_index import RoboDojoRetrievalIndex
        path = Path(data.retrieval_index_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing legacy retrieval index: {path}")
        return RoboDojoRetrievalIndex.load(path, dataset_root=frame_dataset.single_dataset.dataset_path)
    raise ValueError(f"Unknown reference selector: {selector}")
