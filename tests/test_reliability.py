from src.common.reliability import profile_for_client, DEFAULT_PROFILES


def test_profile_assignment_cycles_categories():
    # client 0,3 -> stable ; 1,4 -> moderate ; 2 -> fragile (cycle of 3)
    p0 = profile_for_client(0, num_clients=5, seed=42)
    p1 = profile_for_client(1, num_clients=5, seed=42)
    p2 = profile_for_client(2, num_clients=5, seed=42)
    p3 = profile_for_client(3, num_clients=5, seed=42)

    stable = DEFAULT_PROFILES["stable"]
    moderate = DEFAULT_PROFILES["moderate"]
    fragile = DEFAULT_PROFILES["fragile"]

    assert (p0.drop_prob, p0.straggler_prob) == (stable[0], stable[1])
    assert (p1.drop_prob, p1.straggler_prob) == (moderate[0], moderate[1])
    assert (p2.drop_prob, p2.straggler_prob) == (fragile[0], fragile[1])
    assert (p3.drop_prob, p3.straggler_prob) == (stable[0], stable[1])


def test_sample_round_outcome_keys():
    profile = profile_for_client(0, num_clients=5, seed=1)
    outcome = profile.sample_round_outcome()
    assert set(outcome.keys()) == {"dropped", "is_straggler", "simulated_delay"}
    assert outcome["simulated_delay"] >= 0


def test_fragile_drops_more_than_stable_over_many_samples():
    stable = profile_for_client(0, num_clients=5, seed=1)
    fragile = profile_for_client(2, num_clients=5, seed=1)

    n = 2000
    stable_drops = sum(stable.sample_round_outcome()["dropped"] for _ in range(n))
    fragile_drops = sum(fragile.sample_round_outcome()["dropped"] for _ in range(n))

    assert fragile_drops > stable_drops
