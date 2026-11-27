"""Episode-order batching tests for DemoTTT TBPTT."""

from demottt.data.robodojo import EpisodeTBPTTBatchSampler


def test_tbptt_sampler_keeps_full_rank_batches_and_episode_order() -> None:
    episodes = [
        [0, 1, 2, 3],
        [10, 11, 12, 13],
        [20, 21, 22, 23],
        [30, 31, 32, 33],
    ]
    sampler = EpisodeTBPTTBatchSampler(
        episodes,
        per_device_batch_size=2,
        world_size=2,
        seed=17,
    )
    batches = list(sampler)

    assert len(batches) % 2 == 0
    assert all(len(batch) == 2 for batch in batches)
    for rank in range(2):
        rank_batches = batches[rank::2]
        for lane in range(2):
            values = [batch[lane] for batch in rank_batches]
            assert values == list(range(values[0], values[0] + len(values)))


def test_tbptt_sampler_never_splits_one_episode_across_rank_lanes() -> None:
    episodes = [
        [episode * 100 + step for step in range(3 + episode % 3)]
        for episode in range(12)
    ]
    sampler = EpisodeTBPTTBatchSampler(
        episodes,
        per_device_batch_size=2,
        world_size=2,
        seed=23,
    )
    batches = list(sampler)
    owner_by_episode = {}
    for raw_batch_index, batch in enumerate(batches):
        rank = raw_batch_index % 2
        for value in batch:
            episode = value // 100
            previous = owner_by_episode.setdefault(episode, rank)
            assert previous == rank
