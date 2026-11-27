import torch


def pytest_sessionstart(session):
    # Tiny numerical tests are faster and less disruptive with bounded CPU work.
    torch.set_num_threads(1)
