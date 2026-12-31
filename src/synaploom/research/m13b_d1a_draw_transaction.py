"""D1-A one-shot rank custody. No entropy or production entry point before freeze."""
from synaploom.research import m13b_d1a_cpu_supervisor_journal as io
from synaploom.research import m13b_d1a_local_journal as journal
from synaploom.research import m13b_d1a_supervisor_contract as contract
from synaploom.research.m13b_d1a_runner_control_cpu import N, digest
from synaploom.research.m13b_d1a_seed_population import checked_population


def _commitment(population, population_sha256, protocol_sha256):
    reviewed = checked_population(population)
    if (reviewed["record_sha256"] != population_sha256
            or not contract._sha(protocol_sha256)):
        raise ValueError("unbound protocol or population")
    return dict(protocol_sha256=protocol_sha256, population_sha256=population_sha256,
                count=N, upper=reviewed["population_count"], replacement=True)


def _record_once(parent, population, *, population_sha256, protocol_sha256, rank_source):
    """Internal transaction for injected fixture ranks. An interrupted claim is permanent."""
    claim = _commitment(population, population_sha256, protocol_sha256)
    journal._private(parent)
    root = parent / "d1a-ranks-v1"
    root.mkdir(mode=0o700)
    io._sync_dir(parent)
    head = io._write_new(root, "claim", claim)
    ranks = [rank_source(claim["upper"]) for _ in range(N)]
    registry = contract.registry_from_ordinals(
        ranks, population=population, expected_population_sha256=population_sha256)
    body = io._write_new(root, "ranks", dict(claim_sha256=head, ordinals=ranks))
    # Preserve all slots in two bounded canonical records.
    parts = [io._write_new(root, f"part-{i}", dict(slots=registry["slots"][i*N:(i+1)*N]))
             for i in range(2)]
    return io._write_new(root, "closed", dict(ranks_sha256=body, parts=parts,
                                              registry_sha256=digest(registry)))


def verify_transaction(parent, population, *, population_sha256, protocol_sha256, closure_sha256):
    expected = _commitment(population, population_sha256, protocol_sha256)
    root = parent / "d1a-ranks-v1"
    journal._private(parent)
    journal._private(root)
    claim, head = journal._read(root, "claim")
    record, body = journal._read(root, "ranks")
    closed, observed = journal._read(root, "closed")
    if (observed != closure_sha256 or digest(expected) != digest(claim)
            or record["claim_sha256"] != head):
        raise ValueError("transaction binding mismatch")
    registry = contract.registry_from_ordinals(
        record["ordinals"], population=population, expected_population_sha256=population_sha256)
    parts = []
    for i in range(2):
        part, checksum = journal._read(root, f"part-{i}")
        if digest(part) != digest(dict(slots=registry["slots"][i*N:(i+1)*N])):
            raise ValueError("registry partition mismatch")
        parts.append(checksum)
    if digest(closed) != digest(dict(ranks_sha256=body, parts=parts,
                                      registry_sha256=digest(registry))):
        raise ValueError("registry closure mismatch")
    return registry


NUMERIC_DESIGN_SHA256 = "fcaa2393bb99ce9a72b4e64958f10379b4374961bf16ed7bda6bedc09ba6a5de"


def verify_admission(parent, commitments):
    """Join separately committed protocol, population and ordered transaction."""
    keys = {"protocol_sha256", "population_sha256", "closure_sha256", "registry_sha256"}
    if (type(commitments) is not dict or set(commitments) != keys
            or not all(contract._sha(value) for value in commitments.values())):
        raise ValueError("missing external commitment")
    journal._private(parent)
    if parent.resolve() != parent:
        raise ValueError("aliased custody path")
    protocol, checksum = journal._read(parent, "protocol")
    if checksum != commitments["protocol_sha256"]:
        raise ValueError("changed protocol")
    population, _ = journal._read(parent, "population")
    if set(protocol) != {"population_sha256", "design_sha256", "execution"} or (
            protocol["population_sha256"] != commitments["population_sha256"]
            or protocol["design_sha256"] != NUMERIC_DESIGN_SHA256):
        raise ValueError("unbound study design")
    execution = protocol["execution"]
    if type(execution) is not dict or set(execution) != {
            "pins", "runtime", "device_uuid", "launcher_sha256", "guard_sha256",
            "cleanup_commit_margin_ms", "close_reserve_ms"}:
        raise ValueError("invalid execution fields")
    registry = verify_transaction(parent, population, protocol_sha256=checksum,
                                  population_sha256=commitments["population_sha256"],
                                  closure_sha256=commitments["closure_sha256"])
    if digest(registry) != commitments["registry_sha256"]:
        raise ValueError("ordered registry mismatch")
    return dict(execution, registry=registry, population=population, **commitments)
